"""README 3.3: four three-input scorers, shared data, five GPU folds each."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.run_phase_count_ablation import (
    expected_inputs, file_digest, inspect_entropy, inspect_generation, jsonl, layout,
)
from ablation.ablation_2.run_prob_32gpu import baseline_parameters

REFERENCE = "Qwen3-8B_5000_12_0.8_8192_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1"
LEGACY = "Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1"
FEATURES = ("conf", "local_conf_std", "local_conf_slope", "normalized_position")
TASKS = ("aime", "math", "gpqa_diamond", "calendar", "meeting", "logical_deduction_five_objects", "causal_judgement")
METHODS = ("product", "min", "mean", "last")
COUNTS = (2, 10, 4, 4, 6, 3, 3)
MARKER = ".feature_ablation.json"


def configuration(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "preflight", "prepare", "train", "eval", "report"), default="all")
    parser.add_argument("--dry_run", "--dry-run", action="store_true")
    parser.add_argument("--variants", nargs="+", choices=FEATURES, default=list(FEATURES), help="Names of the removed features")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--model_path", default=os.environ.get("MODEL_PATH", "/mnt/wangchenglong/models/Qwen3-8B"))
    parser.add_argument("--input_file", type=Path, default=ROOT / "data/train/deepscaler_phases_12_0.8_8192/Qwen3-8B/steps_labeled_1-5040.jsonl")
    parser.add_argument("--reference_train_dir", type=Path, default=ROOT / "results/train/phase_predict/12_0.8_8192/Qwen3-8B" / REFERENCE)
    parser.add_argument("--train_root", type=Path, default=ROOT / "results/train/ablation_4/12_0.8_8192/Qwen3-8B")
    parser.add_argument("--eval_root", type=Path, default=ROOT / "results/eval/ablation_4/Qwen3-8B")
    parser.add_argument("--cache_root", type=Path, default=ROOT / "results/eval/best_of_n_prms/Qwen3-8B")
    parser.add_argument("--source_folder", default=None, help="Explicit common candidate folder; otherwise prefer the main model then the legacy cache folder")
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args(argv)
    if len(set(args.variants)) != len(args.variants) or len(set(args.tasks)) != len(args.tasks):
        parser.error("Duplicate variants/tasks are not allowed")
    for name in ("input_file", "reference_train_dir", "train_root", "eval_root", "cache_root"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    return args


def model_name(feature):
    return "Qwen3-8B_5000_12_0.8_8192_transformer_without_" + feature


def train_directory(args, feature):
    return args.train_root / model_name(feature)


def eval_directory(args, feature, task):
    return args.eval_root / (task + "_12_0.8") / model_name(feature)


def baseline(args, required=True):
    metadata = baseline_parameters(args, required=required)
    if not metadata:
        return {}
    if metadata["model"].get("input_dim") != 4 or metadata["model"].get("max_len") != 2048:
        raise ValueError("Reference must be the original four-input main model with max_len=2048")
    if metadata.get("normalization", {}).get("feature_names") != list(FEATURES):
        raise ValueError("Reference feature names/order differ from the four main-experiment inputs")
    return metadata


def train_job(args, feature, metadata):
    index = FEATURES.index(feature)
    physical = [str(index * 5 + j) for j in range(5)]
    output = train_directory(args, feature)
    training = metadata.get("training", {})
    configuration = {}
    resume_config = args.reference_train_dir / "resume_config.json"
    if resume_config.is_file():
        configuration = json.loads(resume_config.read_text(encoding="utf8"))["config"]
    command = [args.python, "-u", str(HERE / ("1_train_transformer_without_" + feature + ".py")),
               "--input_files", str(args.input_file), "--source_names", "Qwen3-8B",
               "--sampling_strategy", "proportional", "--selection_metric", "loss", "--loss_aggregation", "original",
               "--use_group_kfold", "--num_folds", "5", "--fold_gpu_ids", "0", "1", "2", "3", "4",
               "--refit_gpu_id", "0", "--split_manifest", str(args.reference_train_dir / "split_manifest.json"),
               "--output_dir", str(output), "--d_model", "384", "--nhead", "12", "--num_layers", "8",
               "--dim_feedforward", "1536", "--max_len", "2048", "--transformer_type", "causal",
               "--weight_decay", "1e-3", "--dropout", "0.25", "--lr", "1e-6", "--batch_size", "1"]
    defaults = dict(group_by="problem", test_size=.2, valid_size=.1, random_state=42,
                    position_mode="relative", max_epochs=200, patience=30, min_delta=1e-5,
                    grad_clip=1., warmup_ratio=.05, num_workers=0,
                    low_confidence_gap_threshold=.2, short_step_token_threshold=6,
                    zero_label_ratio_threshold=.8, filtered_sample_keep_ratio=0., filter_scope="train_only",
                    permutation_repeats=5)
    for key, default in defaults.items():
        value = configuration.get(key, training.get(key, metadata.get(key, default)))
        command += ["--" + key, str(value)]
    for key in ("use_warmup", "remove_short_low_confidence_steps", "remove_zero_dominated_samples"):
        if configuration.get(key, training.get(key, False)):
            command.append("--" + key)
    if (output / "resume_config.json").exists():
        command.append("--resume")
    return dict(name=feature, gpus=physical, command=command, output=output)


def evaluation_jobs(args, feature):
    jobs, start = [], 0
    for task, count in zip(TASKS, COUNTS):
        physical = [str(j) for j in range(start, start + count)]
        start += count
        if task not in args.tasks:
            continue
        output = eval_directory(args, feature, task)
        train = train_directory(args, feature)
        data = ROOT / "deepscaler/data/test" / (task + ".json")
        shared = task not in ("aime", "math", "calendar", "meeting")
        prefix = "bon_" if shared else ""
        if task in ("aime", "math"):
            command = [args.python, "-u", str(HERE / "3_best_of_n_feature_ablation.py"), "--input_json", str(data)]
        elif task in ("calendar", "meeting"):
            entry = "evaluate_calendar_scheduling.py" if task == "calendar" else "evaluate_meeting_planning.py"
            command = [args.python, "-u", str(ROOT / "NaturalPlan" / entry), "--input_json", str(data),
                       "--legacy_script_path", str(HERE / "runtime.py")]
        else:
            entry = "GPQA/baselines/run_transformer_bon.py" if task == "gpqa_diamond" else "BBH/run_transformer_bon.py"
            command = [args.python, "-u", str(ROOT / entry), "--bon_legacy_script_path", str(HERE / "runtime.py")]
            if task == "gpqa_diamond":
                command += ["--dataset_source", "local", "--local_dataset_path", str(data)]
            else:
                command += ["--data_dir", str(data.parent), "--description_dir", str(ROOT / "BBH/cot_zeroshot"), "--tasks", task]
        for key, value in dict(model_path=args.model_path, checkpoint_path=train / "best_model.pt",
            training_metrics_json=train / "metrics.json", output_dir=output, transformer_type="causal",
            value_device=";".join(str(j) for j in range(count)), scoring_batch_size=128,
            max_tokens=40960, max_model_len=40960, gpus=";".join(physical), tensor_parallel_size=1,
            gpu_memory_utilization=.98, phase_partition_algorithm="original", num_segments=12,
            entropy_threshold=.8, entropy_chunk_size=16, enable_thinking="true").items():
            command += ["--" + prefix + key, str(value)]
        command += ["--" + prefix + ("N" if shared or task in ("aime", "math") else "BoN_N"), "8"]
        command += ["--" + prefix + ("candidate_batch_size" if shared else "batch_size"), "1" if task == "aime" else "8"]
        command += ["--" + prefix + "vllm_enforce_eager", "--" + prefix + "resume", "--ns", "1", "2", "4", "8"]
        jobs.append(dict(name=task, gpus=physical, command=command, output=output))
    return jobs


def inspect_sources(args):
    sources = {}
    for task in args.tasks:
        inputs = expected_inputs(ROOT, task)
        names = [args.source_folder] if args.source_folder else [REFERENCE, LEGACY]
        directory = next((args.cache_root / (task + "_12_0.8") / name for name in names
                          if all((args.cache_root / (task + "_12_0.8") / name / p).is_file() for p in layout(task))), None)
        if directory is None:
            raise FileNotFoundError(f"Complete existing generation AND entropy caches required for {task}: {names}")
        generation, entropy = [directory / p for p in layout(task)]
        signatures, entropy_keys = inspect_generation(generation, inputs)
        inspect_entropy(entropy, entropy_keys)
        sources[task] = dict(directory=directory, generation=generation, entropy=entropy, inputs=inputs,
                             signatures=signatures, generation_sha256=file_digest(generation), entropy_sha256=file_digest(entropy))
        print(f"Checked {task}: {len(inputs)} questions, {len(signatures)} cached candidates", flush=True)
    return sources


def entropy_signatures(path):
    signatures = {}
    for row in jsonl(path):
        key = int(row["sample_idx"]), int(row["sequence_idx"])
        value = hashlib.sha256(json.dumps([row["token_fingerprint"], row["token_entropies"]], separators=(",", ":")).encode()).hexdigest()
        if key in signatures and signatures[key] != value:
            raise ValueError(f"Conflicting entropy values for candidate {key}: {path}")
        signatures[key] = value
    return signatures


def prepare(args, sources):
    copies, markers = [], []
    for feature in args.variants:
        for task in args.tasks:
            source = sources[task]
            directory = eval_directory(args, feature, task)
            marker = directory / MARKER
            identity = dict(version=1, removed_feature=feature, model_path=str(Path(args.model_path).resolve()),
                train_directory=str(train_directory(args, feature)), num_segments=12, entropy_threshold=.8,
                phase_partition_algorithm="original", max_tokens=40960, n=8,
                generation_sha256=source["generation_sha256"], entropy_sha256=source["entropy_sha256"])
            if marker.exists():
                if json.loads(marker.read_text(encoding="utf8")) != identity:
                    raise ValueError(f"Cache/model identity changed; use a new --eval_root: {directory}")
            elif directory.exists() and any(directory.iterdir()):
                raise FileExistsError(f"Unrecognized existing evaluation directory: {directory}")
            for key, relative in zip(("generation", "entropy"), layout(task)):
                destination = directory / relative
                if destination.is_file():
                    # Candidate/entropy caches are immutable in this cache-only workflow.
                    if file_digest(destination) != source[key + "_sha256"]:
                        # Existing loaders can normalize line formatting/order on resume.
                        if key == "generation":
                            found, _ = inspect_generation(destination, source["inputs"])
                            if found != source["signatures"]:
                                raise ValueError(f"Candidates differ from the common source: {destination}")
                        else:
                            _, entropy_keys = inspect_generation(source["generation"], source["inputs"])
                            inspect_entropy(destination, entropy_keys)
                            if entropy_signatures(destination) != entropy_signatures(source["entropy"]):
                                raise ValueError(f"Entropy values differ from the common source: {destination}")
                else:
                    copies.append((source[key], destination))
            markers.append((marker, identity))
    required = sum(source.stat().st_size for source, _ in copies)
    existing = args.eval_root
    while not existing.exists():
        existing = existing.parent
    if shutil.disk_usage(existing).free < required:
        raise OSError(f"Need {required / 2**30:.2f} GiB for independent cache copies")
    print(f"Preparing {len(markers)} evaluation directories, {len(copies)} cache files, {required / 2**30:.2f} GiB", flush=True)
    for marker, identity in markers:
        marker.parent.mkdir(parents=True, exist_ok=True)
        if not marker.exists():
            marker.write_text(json.dumps(identity, indent=2) + "\n", encoding="utf8")
    for source, destination in copies:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".copying")
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)


def check_training_result(args, feature, metadata):
    directory = train_directory(args, feature)
    path = directory / "metrics.json"
    if not (directory / "best_model.pt").is_file() or not path.is_file():
        raise FileNotFoundError(f"Complete trained ablation checkpoint required: {directory}")
    result = json.loads(path.read_text(encoding="utf8"))
    expected = [name for name in FEATURES if name != feature]
    if result["model"]["input_dim"] != 3 or result["normalization"]["feature_names"] != expected:
        raise ValueError(f"Checkpoint has the wrong removed feature: {directory}")
    if metadata:
        for key in ("d_model", "nhead", "num_layers", "dim_feedforward", "dropout", "max_len"):
            if result["model"][key] != metadata["model"][key]:
                raise ValueError(f"Ablation model.{key} differs from main experiment: {directory}")
        for key in ("lr", "batch_size", "weight_decay", "use_warmup", "warmup_ratio", "max_epochs", "patience", "min_delta", "grad_clip", "loss_weights"):
            if result["training"][key] != metadata["training"][key]:
                raise ValueError(f"Ablation training.{key} differs from main experiment: {directory}")
    reference = json.loads((args.reference_train_dir / "split_manifest.json").read_text(encoding="utf8"))
    actual = json.loads((directory / "split_manifest.json").read_text(encoding="utf8"))
    if reference["samples"] != actual["samples"]:
        raise ValueError(f"Ablation splits differ from main experiment: {directory}")


def stop(process):
    if os.name != "nt":
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    elif process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        if os.name != "nt":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        process.wait()


def run_jobs(jobs, logs):
    processes = []
    try:
        for job in jobs:
            log_path = logs / (job["name"] + ".log")
            log = log_path.open("w", encoding="utf8")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(job["gpus"]), TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
            try:
                process = subprocess.Popen(job["command"], cwd=ROOT.parent, env=env,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=os.name != "nt")
            except BaseException:
                log.close()
                raise
            processes.append((process, log, job["name"]))
            print(f"Started {job['name']} on GPUs {','.join(job['gpus'])}: {log_path}", flush=True)
        while any(p.poll() is None for p, _, _ in processes):
            failed = [name for p, _, name in processes if p.poll() not in (None, 0)]
            if failed:
                raise RuntimeError(f"Failed jobs: {failed}; see {logs}")
            time.sleep(.2)
        failed = [name for p, _, name in processes if p.returncode != 0]
        if failed:
            raise RuntimeError(f"Failed jobs: {failed}; see {logs}")
    finally:
        for process, log, _ in processes:
            stop(process)
            log.close()


def metric_rows(path):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            for method in METHODS:
                if row.get("aggregation") and row["aggregation"] != method:
                    continue
                value = row.get("accuracy") if row.get("aggregation") else row.get(method + "_accuracy")
                if value is None:
                    raise ValueError(f"Unrecognized metric columns: {path}")
                key = int(row["n"]), method
                accuracy = float(value)
                if key in rows or key[0] not in (1, 2, 4, 8) or not math.isfinite(accuracy) or not 0 <= accuracy <= 1:
                    raise ValueError(f"Invalid/duplicate metric in {path}: {key}, {value}")
                rows[key] = accuracy
    if set(rows) != {(n, method) for n in (1, 2, 4, 8) for method in METHODS}:
        raise ValueError(f"Incomplete N/aggregation results: {path}")
    return rows


def report(args, sources):
    rows, comparisons, training_rows, missing = [], [], [], []
    for feature, directory in [("none", args.reference_train_dir)] + [(f, train_directory(args, f)) for f in args.variants]:
        path = directory / "metrics.json"
        try:
            metadata = json.loads(path.read_text(encoding="utf8"))
            test = metadata["test_metrics"]
            training_rows.append(dict(removed_feature=feature, input_dim=metadata["model"]["input_dim"],
                **{key: test.get(key) for key in ("rmse", "mae", "spearman", "within_response_spearman", "pairwise_ranking_accuracy")},
                metrics_path=str(path)))
        except (OSError, ValueError, KeyError, TypeError) as error:
            missing.append(f"training/{feature}: {error}")
    for task in args.tasks:
        main = args.cache_root / (task + "_12_0.8") / REFERENCE
        baseline_values = {}
        try:
            signatures, _ = inspect_generation(main / layout(task)[0], sources[task]["inputs"])
            if signatures != sources[task]["signatures"]:
                raise ValueError("Main model used different candidates")
            baseline_values = metric_rows(main / "metrics.csv")
        except (OSError, ValueError, KeyError, TypeError) as error:
            missing.append(f"{task}/full: {error}")
        for (n, method), accuracy in baseline_values.items():
            rows.append(dict(dataset=task, removed_feature="none", n=n, aggregation=method, accuracy=accuracy, metrics_path=str(main / "metrics.csv")))
        for feature in args.variants:
            path = eval_directory(args, feature, task) / "metrics.csv"
            try:
                marker = json.loads((path.parent / MARKER).read_text(encoding="utf8"))
                if (marker["removed_feature"] != feature
                        or marker["generation_sha256"] != sources[task]["generation_sha256"]):
                    raise ValueError("Evaluation cache provenance mismatch")
                values = metric_rows(path)
            except (OSError, ValueError, KeyError, TypeError) as error:
                missing.append(f"{task}/{feature}: {error}")
                continue
            for (n, method), accuracy in values.items():
                rows.append(dict(dataset=task, removed_feature=feature, n=n, aggregation=method, accuracy=accuracy, metrics_path=str(path)))
                full = baseline_values.get((n, method))
                comparisons.append(dict(dataset=task, removed_feature=feature, n=n, aggregation=method,
                    full_accuracy=full, ablated_accuracy=accuracy,
                    ablated_minus_full_percentage_points=None if full is None else (accuracy - full) * 100))
    destination = args.eval_root / "feature_ablation_comparison"
    destination.mkdir(parents=True, exist_ok=True)
    for name, records, columns in [
        ("best_of_n.csv", rows, ["dataset", "removed_feature", "n", "aggregation", "accuracy", "metrics_path"]),
        ("accuracy_comparison.csv", comparisons, ["dataset", "removed_feature", "n", "aggregation", "full_accuracy", "ablated_accuracy", "ablated_minus_full_percentage_points"]),
        ("training_comparison.csv", training_rows, ["removed_feature", "input_dim", "rmse", "mae", "spearman", "within_response_spearman", "pairwise_ranking_accuracy", "metrics_path"]),
    ]:
        with (destination / name).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(records)
    (destination / "status.json").write_text(json.dumps(dict(complete=not missing, rows=len(rows), missing=missing), ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(f"Saved {len(rows)} metric rows: {destination}", flush=True)
    if missing:
        raise ValueError(f"Comparison incomplete; missing results are listed in {destination / 'status.json'} and are not counted as zero")


def preflight(args):
    metadata = baseline(args)
    for path in (args.input_file, args.reference_train_dir / "split_manifest.json", args.reference_train_dir / "best_model.pt"):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not Path(args.model_path).is_dir():
        raise FileNotFoundError(args.model_path)
    count = sum(1 for line in args.input_file.open(encoding="utf8") if line.strip())
    if count != 5040:
        raise ValueError(f"Expected the main experiment's 5040 existing trajectories, found {count}")
    return metadata


def main(argv=None):
    args = configuration(argv)
    if args.dry_run:
        metadata = baseline(args, required=False)
        if args.stage in ("all", "train", "preflight"):
            for feature in args.variants:
                job = train_job(args, feature, metadata)
                print("TRAIN", feature, "physical GPUs", ",".join(job["gpus"]), "folds=one GPU each; refit=" + job["gpus"][0])
                print("CUDA_VISIBLE_DEVICES=" + ",".join(job["gpus"]) + " " + shlex.join(job["command"]))
        if args.stage in ("all", "eval", "preflight"):
            for feature in args.variants:
                for job in evaluation_jobs(args, feature):
                    print("EVAL", feature, job["name"], "physical GPUs", ",".join(job["gpus"]), "TP=1; cached candidates only")
                    print("CUDA_VISIBLE_DEVICES=" + ",".join(job["gpus"]) + " " + shlex.join(job["command"]))
        return
    metadata = preflight(args) if args.stage in ("all", "preflight", "train") else baseline(args)
    sources = inspect_sources(args) if args.stage != "train" else None
    if args.stage == "preflight":
        print("Checked existing 5040 training trajectories, main metadata/splits, and complete evaluation caches; no GPU jobs started")
        return
    logs = ROOT / "results/eval/logs/ablation_4" / (datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}")
    if args.stage in ("all", "train", "eval"):
        logs.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "train"):
        jobs = []
        for feature in args.variants:
            directory = train_directory(args, feature)
            if (directory / "metrics.json").is_file() and (directory / "best_model.pt").is_file():
                check_training_result(args, feature, metadata)
                print("Preserving complete training:", feature)
            else:
                jobs.append(train_job(args, feature, metadata))
        run_jobs(jobs, logs)
        for feature in args.variants:
            check_training_result(args, feature, metadata)
    if args.stage in ("all", "prepare", "eval"):
        if args.stage != "prepare":
            for feature in args.variants:
                check_training_result(args, feature, metadata)
        prepare(args, sources)
    if args.stage in ("all", "eval"):
        for feature in args.variants:
            directory = logs / feature
            directory.mkdir(exist_ok=True)
            run_jobs(evaluation_jobs(args, feature), directory)
    if args.stage in ("all", "eval", "report"):
        report(args, sources)


if __name__ == "__main__":
    main()
