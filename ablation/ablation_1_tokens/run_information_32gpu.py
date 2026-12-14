"""Orchestrate token information ablations on GPUs 0-37 by default.

The historical module name is retained for existing imports and entry points.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
import contextlib
import copy
import csv
from datetime import datetime
import hashlib
import importlib
from itertools import zip_longest
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from ablation.ablation_2 import run_prob_32gpu as previous

HERE = Path(__file__).resolve().parent
DATASETS = previous.DATASETS
REFERENCE_NAME = previous.REFERENCE_NAME
SIGNALS = ("text", "hidden_states")


def records(path):
    with Path(path).open(encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def model_name(signal):
    return REFERENCE_NAME.replace("transformer_prob_", f"transformer_token_{signal}_")


def configuration(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "preflight", "forward", "train", "eval", "report"), default="all")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--pipeline_plan", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--pipeline_preview", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--pipeline_dir", type=Path, default=None, help="Shared coordination directory for overlapping Bash stages")
    parser.add_argument("--reserved_training_gpus", default="", help=argparse.SUPPRESS)
    parser.add_argument("--mark_pipeline", choices=("hidden_trained",), help=argparse.SUPPRESS)
    parser.add_argument("--signals", nargs="+", choices=SIGNALS, default=list(SIGNALS))
    parser.add_argument("--model_path", default=os.environ.get("MODEL_PATH", "/mnt/wangchenglong/models/Qwen3-8B"))
    parser.add_argument("--input_root", default=str(ROOT / "data/train/deepscaler_phases_12_0.8_8192/Qwen3-8B"))
    parser.add_argument("--reference_train_dir", default=str(ROOT / "results/train/phase_predict/12_0.8_8192/Qwen3-8B" / REFERENCE_NAME))
    parser.add_argument("--hidden_root", default=str(ROOT / "data/train/deepscaler_phases_12_0.8_8192_token_hidden_states/Qwen3-8B"))
    parser.add_argument("--train_root", default=str(ROOT / "results/train/ablation_1_tokens/12_0.8_8192/Qwen3-8B"))
    parser.add_argument("--eval_root", default=str(ROOT / "results/eval/ablation_1_tokens/Qwen3-8B"))
    parser.add_argument("--cache_root", default=str(ROOT / "results/eval/best_of_n_prms/Qwen3-8B"))
    parser.add_argument("--gpus", default=",".join(map(str, range(38))))
    parser.add_argument("--eval_gpu_counts", default="2,12,5,5,7,4,3")
    parser.add_argument("--cache_mode", choices=("auto", "required", "off"), default="auto")
    parser.add_argument("--compression", choices=("balanced", "smallest"), default="balanced")
    parser.add_argument("--compression_workers", type=int, default=2, help="Compression threads per extraction worker")
    parser.add_argument("--scoring_batch_size", type=int, default=1)
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args(argv)
    args.gpu_ids = args.gpus.split(",")
    args.gpu_counts = [int(value) for value in args.eval_gpu_counts.split(",")]
    if not all(value.isdigit() for value in args.gpu_ids):
        parser.error("Supply numeric physical GPU indices")
    args.gpu_ids = [str(int(value)) for value in args.gpu_ids]
    args.gpus = ",".join(args.gpu_ids)
    if len(args.gpu_ids) < 5 or len(set(args.gpu_ids)) != len(args.gpu_ids):
        parser.error("Supply at least five distinct physical GPU indices")
    if len(args.gpu_counts) != 7 or min(args.gpu_counts) < 1 or (
            args.stage in ("all", "preflight", "eval") and sum(args.gpu_counts) != len(args.gpu_ids)):
        parser.error("Seven positive --eval_gpu_counts must sum to the number of GPUs")
    if min(args.scoring_batch_size, args.compression_workers) < 1 or len(set(args.signals)) != len(args.signals):
        parser.error("scoring_batch_size must be positive and signals must be distinct")
    # Text is evaluated first so hidden evaluation can reuse its completed
    # candidates even when the baseline had missing generation records.
    args.signals = [signal for signal in SIGNALS if signal in args.signals]
    for name in ("model_path", "input_root", "reference_train_dir", "hidden_root", "train_root", "eval_root", "cache_root"):
        setattr(args, name, Path(getattr(args, name)).expanduser().resolve())
    if args.pipeline_dir:
        args.pipeline_dir = args.pipeline_dir.expanduser().resolve()
    args.reserved_gpu_ids = [value for value in args.reserved_training_gpus.split(",") if value]
    if any(not value.isdigit() for value in args.reserved_gpu_ids):
        parser.error("reserved_training_gpus must contain numeric physical GPU IDs")
    args.reserved_gpu_ids = [str(int(value)) for value in args.reserved_gpu_ids]
    return args


def replace_option(command, option, value):
    index = command.index(option)
    command[index + 1] = str(value)


def normalize_partition_gpus(identity, prefix):
    # Physical placement may change on resume; all semantic settings still match.
    normalized = {**identity, "command": list(identity["command"])}
    replace_option(normalized["command"], "--" + prefix + "gpus", "assigned_by_launcher")
    return normalized


def forward_jobs(args):
    jobs, start = [], 0
    for shard in range(5):
        count = len(args.gpu_ids) // 5 + int(shard < len(args.gpu_ids) % 5)
        physical = args.gpu_ids[start:start + count]
        start += count
        source = args.input_root / f"shard{shard}_total40"
        output = args.hidden_root / source.name
        command = [args.python, "-u", str(HERE / "1_forward_token_hidden_states.py"),
                   "--summary_jsonl", str(source / "summary.jsonl"), "--step_jsonl", str(source / "steps_labeled.jsonl"),
                   "--model_path", str(args.model_path), "--output_dir", str(output),
                   "--gpus", ";".join(physical), "--tensor_parallel_size", "1", "--dtype", "bfloat16",
                   "--compression", args.compression, "--compression_workers", str(args.compression_workers), "--resume"]
        jobs.append(dict(name=f"forward_shard{shard}", gpus=physical, output=output, command=command))
    return jobs


def merge_hidden(args, expected_per_shard=1008):
    destination = args.hidden_root / "samples.jsonl"
    manifests, sources = [], []
    for shard in range(5):
        folder = args.hidden_root / f"shard{shard}_total40"
        manifests.append(json.loads((folder / "manifest.json").read_text(encoding="utf-8")))
        sources.append(folder / "samples.jsonl")
    identity_keys = ("schema", "model_identity", "model_path", "dtype", "trust_remote_code", "enable_thinking", "prompt_format", "hidden_definition")
    definition = {key: manifests[0][key] for key in identity_keys}
    if any({key: manifest[key] for key in identity_keys} != definition for manifest in manifests):
        raise ValueError("Hidden shards use different feature models or extraction definitions")
    temporary = destination.with_name(".samples_merge.jsonl")
    with temporary.open("w", encoding="utf-8") as handle:
        for shard, source in enumerate(sources):
            count = 0
            for row in records(source):
                if row["source_row"] != count:
                    raise ValueError(f"Unexpected source row/order in {source}")
                for chunk in row["hidden"]["chunks"]:
                    original = (source.parent / chunk["file"]).resolve()
                    relative = original.relative_to(args.hidden_root.resolve())
                    if not original.is_file() or original.stat().st_size < chunk["offset"] + chunk["length"]:
                        raise ValueError(f"Missing/truncated hidden chunk {original}")
                    chunk["file"] = relative.as_posix()
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                count += 1
            if count != expected_per_shard:
                raise ValueError(f"Expected {expected_per_shard} samples in {source}, found {count}")
    write_json(args.hidden_root / "manifest.json", {**definition, "merged_from": [str(path) for path in sources]})
    os.replace(temporary, destination)
    print(f"Merged hidden index: {destination}; compressed tensors stay in their original shards", flush=True)


def training_jobs(args, metadata):
    jobs = []
    for index, signal in enumerate(args.signals):
        physical = args.gpu_ids[index * 5:(index + 1) * 5]
        if len(physical) < 5:
            physical = args.gpu_ids[:5]
        source = args.input_root / "steps_labeled_1-5040.jsonl" if signal == "text" else args.hidden_root / "samples.jsonl"
        output = args.train_root / model_name(signal)
        settings = copy.copy(args)
        settings.token_data, settings.train_dir = source, output
        command = previous.train_command(settings, metadata)
        command[2] = str(HERE / f"2_train_{signal}_regress_phase_correctness_with_hybrid_loss_kfold_tp.py")
        index_gpu = command.index("--cv_gpus")
        del command[index_gpu:index_gpu + 2]
        command += ["--fold_gpu_ids", *map(str, range(5))]
        replace_option(command, "--max_len", 65536)
        if signal == "text":
            command += ["--representation_model_path", str(args.model_path), "--embedding_residency", "cpu"]
        jobs.append(dict(name=f"train_{signal}", signal=signal, gpus=physical, output=output, command=command))
    return jobs


def evaluation_jobs(args, signal):
    settings = copy.copy(args)
    settings.train_dir = args.train_root / model_name(signal)
    jobs = previous.evaluation_commands(settings)
    for job in jobs:
        dataset = job["dataset"]
        command = [str(value) for value in job["command"]]
        job["command"] = command
        prefix = "bon_" if dataset not in ("aime", "math", "calendar", "meeting") else ""
        if dataset in ("aime", "math"):
            command[2] = str(HERE / f"3_best_of_n_{signal}_tokens.py")
        else:
            repository = "GPQA/baselines" if dataset == "gpqa_diamond" else "NaturalPlan" if dataset in ("calendar", "meeting") else "BBH"
            command[2] = str(ROOT / repository / f"run_{signal}_transformer_bon_ablation_1_tokens.py")
            replace_option(command, "--" + prefix + "transformer_signal", signal)
        output = args.eval_root / f"{dataset}_12_0.8" / model_name(signal)
        replace_option(command, "--" + prefix + "output_dir", output)
        job.update(signal=signal, output=output, prefix=prefix)
    return jobs


def bounds(size, parts, part):
    width, remainder = divmod(size, parts)
    start = part * width + min(part, remainder)
    return start, start + width + int(part < remainder)


def dataset_size(dataset, data):
    if dataset in ("logical_deduction_five_objects", "causal_judgement"):
        rows = data.get("examples", [data]) if isinstance(data, dict) else data
        return sum(isinstance(row, dict) for row in rows)
    return len(data)


def partition_jobs(args, job, size=None):
    count = len(job["gpus"])
    jobs = []
    for part, gpu in enumerate(job["gpus"]):
        start, end = bounds(size, count, part) if size is not None else (None, None)
        if size is not None and start == end:
            continue
        output = job["output"] / ".parts" / f"part{part:02d}"
        command = list(job["command"])
        prefix = job["prefix"]
        replace_option(command, "--" + prefix + "output_dir", output)
        replace_option(command, "--" + prefix + "gpus", gpu)
        replace_option(command, "--" + prefix + "value_device", "cuda:0")
        if job["dataset"] in ("aime", "math", "calendar", "meeting"):
            command += ["--num_input_parts", str(count), "--input_part_id", str(part)]
        jobs.append(dict(name=f"{job['signal']}_{job['dataset']}_{part:02d}", dataset=job["dataset"],
                         signal=job["signal"], gpus=[gpu], output=output, command=command,
                         part=part, parts=count, start=start, end=end))
    return jobs


def cache_paths(dataset):
    if dataset in ("aime", "math"):
        return ".generation_tmp.jsonl", ".token_entropies.jsonl"
    return (".staging/.bon_generation.jsonl" if dataset in ("calendar", "meeting") else ".bon_generation.jsonl",
            ".bon_token_entropies.jsonl")


def members(entry):
    if "record" in entry:
        return [entry["record"]]
    return entry["records"] if "records" in entry else [entry]


def math_index(row, global_index, local_index, data):
    row["sample_idx"] = local_index
    if "unique_id" in row and "unique_id" not in data[global_index]:
        row["unique_id"] = str(local_index)


def fanout_cache(source, partitions, target_name, dataset, data):
    """Read a baseline cache once, routing whole requests to their worker files."""
    available = [job for job in partitions if not (job["output"] / target_name).exists()]
    if not available or source is None:
        return
    ends = [job["end"] for job in partitions]
    handles, temporary_paths = {}, {}
    with contextlib.ExitStack() as stack:
        for job in available:
            target = job["output"] / target_name
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + ".copy_tmp")
            handles[job["part"]] = stack.enter_context(temporary.open("w", encoding="utf-8"))
            temporary_paths[temporary] = target
        for entry in records(source):
            rows = members(entry)
            if not rows:
                continue
            global_index = int(rows[0]["sample_idx"])
            part = bisect_right(ends, global_index)
            if part >= len(partitions) or any(int(row["sample_idx"]) != global_index for row in rows):
                raise ValueError(f"Invalid candidate indices in {source}")
            job = partitions[part]
            if job["part"] not in handles:
                continue
            if dataset in ("aime", "math"):
                for row in rows:
                    math_index(row, global_index, global_index - job["start"], data)
            handles[job["part"]].write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
    for temporary, target in temporary_paths.items():
        os.replace(temporary, target)


def generation_fingerprints(path):
    result = {}
    for entry in records(path):
        for row in members(entry):
            key = (str(row.get("request_id", row["sample_idx"])), int(row["sequence_idx"]))
            tokens = [row.get("prompt_token_ids"), row.get("response_token_ids"), row.get("full_output")]
            result[key] = hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()
    return result


def copy_cache(source, target, *, verify_generation=False):
    if target.exists():
        if not verify_generation:
            return
        existing, expected = generation_fingerprints(target), generation_fingerprints(source)
        if any(expected.get(key) != value for key, value in existing.items()):
            raise ValueError(f"Existing hidden candidates differ from text candidates: {target}; select a fresh eval_root")
        if existing == expected:
            return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".copy_tmp")
    if sys.platform.startswith("linux"):
        subprocess.run(["cp", "--reflink=auto", "--", str(source), str(temporary)], check=True)
    else:
        shutil.copy2(source, temporary)
    os.replace(temporary, target)


def prepare_caches(args, job, partitions, data):
    names = cache_paths(job["dataset"])
    provenance = []
    # Always share a completed text run with the hidden branch, including
    # newly generated candidates when baseline caches were incomplete/off.
    text_root = args.eval_root / f"{job['dataset']}_12_0.8" / model_name("text")
    for partition in partitions:
        text_part = text_root / ".parts" / f"part{partition['part']:02d}"
        if job["signal"] == "hidden_states" and (text_part / names[0]).is_file():
            plan = json.loads((text_part / "partition.json").read_text(encoding="utf-8"))
            if (plan["start"], plan["end"], plan["parts"]) != (partition["start"], partition["end"], partition["parts"]):
                raise ValueError("Text/hidden evaluation partitions differ; use consistent GPU counts or a new eval_root")
            for name in names:
                if (text_part / name).is_file():
                    copy_cache(text_part / name, partition["output"] / name, verify_generation=name == names[0])
            provenance.append(dict(part=partition["part"], source=str(text_part), kind="text_candidates"))
    source = previous.cache_source(args, job["dataset"]) if args.cache_mode != "off" else None
    if source is None:
        if args.cache_mode == "required" and len(provenance) != len(partitions):
            raise FileNotFoundError(f"Missing cached candidates for {job['dataset']}")
    else:
        folder, generation, entropy = source
        for original, target in zip((generation, entropy), names):
            if original is not None:
                fanout_cache(folder / original, partitions, target, job["dataset"], data)
        provenance.append(dict(source=str(folder), generation=generation, entropy=entropy, kind="baseline_candidates"))
    return provenance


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


def completion_marker(args, dataset, part):
    root = args.eval_root / f"{dataset}_12_0.8" / model_name("text")
    digest = hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:16]
    return args.pipeline_dir / "completed" / f"text_{dataset}_{part:02d}_{digest}.json"


def launch_lease(args, job, occupied):
    from ablation.ablation_1_tokens.gpu_leases import acquire
    if not getattr(args, "pipeline_dir", None):
        return job["gpus"], []
    candidates = [[gpu] for gpu in args.gpu_ids] if job.get("dynamic_gpu") else [job["gpus"]]
    reserved = set(args.reserved_gpu_ids) if not (args.pipeline_dir / "hidden_trained.ready").exists() else set()
    for candidate in candidates:
        if occupied.intersection(candidate) or job.get("dynamic_gpu") and reserved.intersection(candidate):
            continue
        handles = acquire(args.pipeline_dir, candidate)
        if handles is not None:
            return candidate, handles
    return None, []


def run_jobs(args, jobs, logs):
    """Launch only disjoint GPU jobs together; failed jobs stop their peers."""
    from ablation.ablation_1_tokens.gpu_leases import release
    pending, running, completed = list(jobs), [], set()
    try:
        while pending or running:
            occupied = {gpu for _, _, job, _ in running for gpu in job["gpus"]}
            for job in pending[:]:
                if not set(job.get("after", ())).issubset(completed) or any(not Path(path).is_file() for path in job.get("wait_files", ())):
                    continue
                if not job.get("dynamic_gpu") and occupied.intersection(job["gpus"]):
                    continue
                physical, handles = launch_lease(args, job, occupied)
                if physical is None:
                    continue
                log = None
                try:
                    if "before_start" in job:
                        job["before_start"]()
                    if job.get("dynamic_gpu"):
                        payload = json.loads(job["native_job_path"].read_text(encoding="utf-8"))
                        prefix = "bon_" if job["dataset"] not in ("aime", "math", "calendar", "meeting") else ""
                        replace_option(payload["command"], "--" + prefix + "gpus", physical[0])
                        payload["gpus"] = physical
                        write_json(job["native_job_path"], payload)
                    job["gpus"] = physical
                    log = (logs / f"{job['name']}.log").open("w", encoding="utf-8")
                    process = subprocess.Popen(job["command"], cwd=ROOT.parent,
                        env=previous.environment(job["gpus"]), stdout=log, stderr=subprocess.STDOUT,
                        start_new_session=os.name != "nt")
                except BaseException:
                    if log is not None:
                        log.close()
                    release(handles)
                    raise
                running.append((process, log, job, handles))
                pending.remove(job)
                occupied.update(job["gpus"])
                print(f"Started {job['name']} on GPUs {','.join(job['gpus'])}; {log.name}", flush=True)
            if pending and not running and not getattr(args, "pipeline_dir", None):
                raise ValueError("Unresolved job dependencies")
            if pending and not running:
                time.sleep(0.2)
            for process, log, job, handles in running[:]:
                try:
                    code = process.wait(timeout=0.2)
                except subprocess.TimeoutExpired:
                    continue
                if code:
                    raise RuntimeError(f"{job['name']} failed ({code}); inspect {log.name}")
                # A successful main process may still have child process-group
                # members. End the group before reusing any of its GPUs.
                stop(process)
                log.close()
                release(handles)
                running.remove((process, log, job, handles))
                completed.add(job["name"])
                if "done_file" in job:
                    write_json(job["done_file"], dict(output=str(job["output"]), complete=True))
    finally:
        for process, log, _, handles in running:
            try:
                stop(process)
            finally:
                log.close()
                release(handles)


def validate_training(args, signal, metadata):
    settings = copy.copy(args)
    settings.train_dir = args.train_root / model_name(signal)
    result = json.loads((settings.train_dir / "metrics.json").read_text(encoding="utf-8"))
    if result.get("signal") != signal or result.get("state_granularity") != "token":
        raise ValueError(f"Wrong representation/granularity in {settings.train_dir}")
    for key in ("d_model", "nhead", "num_layers", "dim_feedforward", "dropout"):
        if result["model"][key] != metadata["model"][key]:
            raise ValueError(f"Training model.{key} differs from the reference")
    defaults = dict(lr=1e-6, batch_size=1, weight_decay=.001, max_epochs=200, patience=30,
                    min_delta=.0001, grad_clip=1., use_warmup=False, warmup_ratio=.05)
    for key, default in defaults.items():
        if result["training"].get(key) != metadata["training"].get(key, default):
            raise ValueError(f"Training parameter {key} differs from the reference")
    weights = result["training"]["loss_weights"]
    for key, value in dict(absolute_mse=.8, pairwise_logistic=.2, pairwise_temperature=.2,
                          trajectory_mean_mse=0., centered_mse=0., adjacent_delta_smooth_l1=0.).items():
        if weights.get(key) != value:
            raise ValueError(f"Training loss weight {key} differs from the reference")
    for key in ("num_total_sequences", "num_total_groups", "random_state", "group_by", "test_size"):
        if result.get(key) != metadata.get(key):
            raise ValueError(f"Training population/split {key} differs from the reference")
    if result["model"]["max_len"] != 65536 or not (settings.train_dir / "best_model.pt").is_file():
        raise ValueError("Incomplete token checkpoint or incorrect positional capacity")
    if not result.get("cross_validation", {}).get("enabled") or result["cross_validation"]["num_folds"] != 5:
        raise ValueError("The token result must use five-fold cross-validation")


def ensure_text_input(args):
    merger = importlib.import_module("build_data.5_merge_qwen3_8b_12_0.8_8192_steps")
    path = args.input_root / "steps_labeled_1-5040.jsonl"
    if not path.exists():
        merger.merge_shards(args.input_root, path)
    original = (row for shard in range(5) for row in records(args.input_root / f"shard{shard}_total40/steps_labeled.jsonl"))
    count = 0
    for expected, actual in zip_longest(original, records(path)):
        if expected != actual:
            raise ValueError(f"Merged text differs from the five training shards at row {count}")
        count += 1
    if count != 5040:
        raise ValueError(f"Expected 5040 training trajectories, found {count}")


def preflight(args):
    previous.baseline_parameters(args)
    if not (args.model_path / "config.json").is_file():
        raise FileNotFoundError(args.model_path / "config.json")
    if not (args.reference_train_dir / "best_model.pt").is_file():
        raise FileNotFoundError(args.reference_train_dir / "best_model.pt")
    merger = importlib.import_module("build_data.5_merge_qwen3_8b_12_0.8_8192_steps")
    merger.validate_shards(args.input_root)
    for shard in range(5):
        path = args.input_root / f"shard{shard}_total40/summary.jsonl"
        if not path.is_file():
            raise FileNotFoundError(path)
    for dataset in DATASETS:
        if not (ROOT / f"deepscaler/data/test/{dataset}.json").is_file():
            raise FileNotFoundError(dataset)
        if args.cache_mode == "required" and previous.cache_source(args, dataset) is None:
            raise FileNotFoundError(f"Missing baseline candidate cache for {dataset}")
    import torch
    if not torch.cuda.is_available() or max(map(int, args.gpu_ids)) >= torch.cuda.device_count():
        raise RuntimeError("Run on the target CUDA server with all requested physical GPUs visible")
    config = json.loads((args.model_path / "config.json").read_text(encoding="utf-8"))
    tokens = sum(int(row.get("num_generated_tokens", 0)) for shard in range(5)
                 for row in records(args.input_root / f"shard{shard}_total40/summary.jsonl"))
    print(f"Input checks complete. BF16 hidden raw size estimate: {tokens * config['hidden_size'] * 2 / 2**30:.1f} GiB before compression.")


def run_evaluation(args, logs):
    from ablation.ablation_1_tokens import run_information_partition as partition
    all_parts, datasets, provenance = [], [], {}

    def share_text_candidates(part):
        source = args.eval_root / f"{part['dataset']}_12_0.8" / model_name("text") / ".parts" / f"part{part['part']:02d}"
        names = cache_paths(part["dataset"])
        if not (source / names[0]).is_file():
            raise FileNotFoundError(f"Completed text partition lacks generation token IDs: {source}")
        for name in names:
            if (source / name).is_file():
                copy_cache(source / name, part["output"] / name, verify_generation=name == names[0])
        provenance[part["name"]] = dict(source=str(source), kind="completed_text_candidates")
        write_json(logs / "candidate_cache_sources.json", provenance)

    for representation in args.signals:
        train_dir = args.train_root / model_name(representation)
        checkpoint_hash = file_hash(train_dir / "best_model.pt")
        metrics_hash = file_hash(train_dir / "metrics.json")
        for job in evaluation_jobs(args, representation):
            data = json.loads((ROOT / f"deepscaler/data/test/{job['dataset']}.json").read_text(encoding="utf-8"))
            input_hash = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
            parts = partition_jobs(args, job, dataset_size(job["dataset"], data))
            for part in parts:
                part["output"].mkdir(parents=True, exist_ok=True)
                identity = {key: part[key] for key in ("dataset", "signal", "part", "parts", "start", "end")}
                identity.update(input_sha256=input_hash, checkpoint=str(train_dir),
                                checkpoint_sha256=checkpoint_hash, metrics_sha256=metrics_hash,
                                command=part["command"])
                identity = normalize_partition_gpus(identity, job["prefix"])
                plan = part["output"] / "partition.json"
                if plan.exists() and normalize_partition_gpus(json.loads(plan.read_text(encoding="utf-8")), job["prefix"]) != identity:
                    raise ValueError(f"Evaluation partition/configuration changed: {plan}")
                write_json(plan, identity)
            paired = representation == "hidden_states" and ("text" in args.signals or args.pipeline_dir is not None)
            if not paired:
                provenance[f"{representation}_{job['dataset']}"] = prepare_caches(args, job, parts, data)
            for part in parts:
                job_file = part["output"] / "worker_job.json"
                if args.pipeline_dir and representation == "text":
                    part["ready_file"] = str(completion_marker(args, job["dataset"], part["part"]))
                write_json(job_file, {**part, "output": str(part["output"])})
                part["command"] = [args.python, "-u", str(HERE / "run_information_partition.py"), "--job_json", str(job_file)]
                if args.pipeline_dir:
                    part.update(dynamic_gpu=True, native_job_path=job_file)
                    if representation == "text":
                        part["done_file"] = completion_marker(args, job["dataset"], part["part"])
                if paired:
                    if args.pipeline_dir:
                        part["wait_files"] = [completion_marker(args, job["dataset"], part["part"])]
                    else:
                        part["after"] = [f"text_{part['dataset']}_{part['part']:02d}"]
                    part["before_start"] = lambda part=part: share_text_candidates(part)
            all_parts.extend(parts)
            datasets.append((job, parts, data))
    write_json(logs / "candidate_cache_sources.json", provenance)
    run_jobs(args, all_parts, logs)
    for job, parts, data in datasets:
        partition.merge_results(job, parts, data)
        partition.native_report(job, data)


def report(args):
    rows = []
    for representation in SIGNALS:
        for job in evaluation_jobs(args, representation):
            path = job["output"] / "metrics.csv"
            if path.is_file():
                with path.open(encoding="utf-8-sig", newline="") as handle:
                    rows.extend({**row, "dataset": job["dataset"], "signal": representation,
                                 "metrics_file": str(path)} for row in csv.DictReader(handle))
    prob_root = ROOT / "results/eval/ablation_2/Qwen3-8B"
    for dataset in DATASETS:
        path = prob_root / f"{dataset}_12_0.8" / previous.TOKEN_NAME / "metrics.csv"
        if path.is_file():
            with path.open(encoding="utf-8-sig", newline="") as handle:
                rows.extend({**row, "dataset": dataset, "signal": "prob", "metrics_file": str(path)} for row in csv.DictReader(handle))
    output = args.eval_root / "information_12_0.8_comparison"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        columns = list(dict.fromkeys(key for row in rows for key in row)) or ["dataset", "signal", "metrics_file"]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved native metric columns to {output / 'comparison.csv'}")


def main(argv=None):
    args = configuration(argv)
    if args.pipeline_plan:
        print("\n".join((args.stage, ",".join(args.signals), args.gpus, ",".join(args.gpu_ids[:5]),
                         ",".join(args.gpu_ids[5:]), ",".join(args.gpu_ids[5:10]), str(int(args.dry_run)),
                         str(args.pipeline_dir or ""), str(len(args.gpu_ids)))))
        return
    if args.mark_pipeline:
        if args.pipeline_dir is None:
            raise ValueError("mark_pipeline requires pipeline_dir")
        write_json(args.pipeline_dir / (args.mark_pipeline + ".ready"), dict(complete=True))
        return
    metadata = previous.baseline_parameters(args, required=not args.dry_run and args.stage != "report")
    if args.dry_run:
        forward_args = copy.copy(args)
        if args.pipeline_preview:
            forward_args.gpu_ids = args.gpu_ids[5:]
            print("Bash pipeline: text training overlaps hidden extraction; ready evaluations dynamically lease idle GPUs.")
        for job in forward_jobs(forward_args):
            print(f"FORWARD GPUs {','.join(job['gpus'])}\n{shlex.join(job['command'])}")
        for job in training_jobs(args, metadata):
            print(f"TRAIN GPUs {','.join(job['gpus'])}\n{shlex.join(job['command'])}")
        for representation in args.signals:
            for job in evaluation_jobs(args, representation):
                for part in partition_jobs(args, job):
                    location = "GPU assigned at launch; command template" if args.pipeline_preview else f"physical GPU {part['gpus'][0]}"
                    print(f"EVAL {part['name']} {location}\n{shlex.join(part['command'])}")
        return
    if args.stage == "report":
        report(args)
        return
    if args.stage in ("all", "preflight"):
        preflight(args)
    if args.stage == "preflight":
        return
    logs = ROOT / "results/eval/logs/ablation_1_tokens_information_32gpu" / (datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}")
    logs.mkdir(parents=True, exist_ok=True)
    if args.stage == "forward" or args.stage == "all" and "hidden_states" in args.signals:
        run_jobs(args, forward_jobs(args), logs)
        merge_hidden(args)
    if args.stage in ("all", "train"):
        ensure_text_input(args)
        jobs = []
        for job in training_jobs(args, metadata):
            if (job["output"] / "metrics.json").exists():
                validate_training(args, job["signal"], metadata)
            else:
                jobs.append(job)
        run_jobs(args, jobs, logs)
    if args.stage in ("all", "train", "eval"):
        for representation in args.signals:
            validate_training(args, representation, metadata)
    if args.stage in ("all", "eval"):
        run_evaluation(args, logs)
        report(args)
    print(f"Finished requested stages. Logs: {logs}")


if __name__ == "__main__":
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    main()
