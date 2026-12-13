"""Prepare/run the prob-only 12_0.8_8192 -> 40960 token-state comparison."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "ablation/ablation_2"
REFERENCE_NAME = "Qwen3-8B_5000_12_0.8_8192_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1"
TOKEN_NAME = REFERENCE_NAME.replace("transformer_prob_", "transformer_token_prob_")
DATASETS = ("aime", "math", "gpqa_diamond", "calendar", "meeting", "logical_deduction_five_objects", "causal_judgement")
LEGACY_CACHE_NAME = "Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1"


def configuration(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "preflight", "forward", "train", "eval", "report"), default="all")
    parser.add_argument("--dry_run", action="store_true", help="Print exact commands/GPU assignments, without reading assets or starting jobs")
    parser.add_argument("--model_path", default=os.environ.get("MODEL_PATH", "/mnt/wangchenglong/models/Qwen3-8B"))
    parser.add_argument("--input_root", default=str(ROOT / "data/train/deepscaler_phases_12_0.8_8192/Qwen3-8B"))
    parser.add_argument("--reference_train_dir", default=str(ROOT / "results/train/phase_predict/12_0.8_8192/Qwen3-8B" / REFERENCE_NAME))
    parser.add_argument("--token_data", default=str(ROOT / "data/train/deepscaler_phases_12_0.8_8192_token_prob/Qwen3-8B/tokens_labeled_1-5040_prob.jsonl.gz"))
    parser.add_argument("--train_dir", default=str(ROOT / "results/train/ablation_2/12_0.8_8192/Qwen3-8B" / TOKEN_NAME))
    parser.add_argument("--eval_root", default=str(ROOT / "results/eval/ablation_2/Qwen3-8B"))
    parser.add_argument("--cache_root", default=str(ROOT / "results/eval/best_of_n_prms/Qwen3-8B"))
    parser.add_argument("--gpus", default=",".join(map(str, range(32))))
    parser.add_argument("--eval_gpu_counts", default="2,10,4,4,6,3,3")
    parser.add_argument("--cache_mode", choices=("auto", "required", "off"), default="auto",
                        help="auto reuses existing candidates/entropy; required refuses absent baseline caches")
    parser.add_argument("--scoring_batch_size", type=int, default=1, help="Per GPU; token traces may reach 40960 positions")
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args(argv)
    args.gpu_ids = args.gpus.split(",")
    args.gpu_counts = [int(x) for x in args.eval_gpu_counts.split(",")]
    if len(args.gpu_ids) < 5 or len(set(args.gpu_ids)) != len(args.gpu_ids) or not all(x.isdigit() for x in args.gpu_ids):
        parser.error("Supply at least five distinct physical GPU indices")
    if len(args.gpu_counts) != 7 or min(args.gpu_counts) < 1 or sum(args.gpu_counts) != len(args.gpu_ids):
        parser.error("Seven positive eval GPU counts must sum to the number of --gpus")
    if args.scoring_batch_size < 1:
        parser.error("scoring_batch_size must be positive")
    for field in ("input_root", "reference_train_dir", "token_data", "train_dir", "eval_root", "cache_root"):
        setattr(args, field, Path(getattr(args, field)).resolve())
    return args


def baseline_parameters(args, required=True):
    path = args.reference_train_dir / "metrics.json"
    if not path.is_file():
        if required:
            raise FileNotFoundError(f"Missing baseline training metadata: {path}")
        return {}
    metadata = json.loads(path.read_text(encoding="utf-8"))
    expected = {"d_model": 384, "nhead": 12, "num_layers": 8, "dim_feedforward": 1536, "dropout": .25}
    for key, value in expected.items():
        if metadata["model"].get(key) != value:
            raise ValueError(f"Baseline model.{key} differs from the requested checkpoint: {metadata['model'].get(key)}")
    training = metadata["training"]
    for key, value in {"lr": 1e-6, "batch_size": 1, "weight_decay": .001}.items():
        if training.get(key) != value:
            raise ValueError(f"Baseline training.{key}={training.get(key)}, expected {value}")
    weights = training.get("loss_weights", {})
    if weights.get("absolute_mse", .8) != .8 or weights.get("pairwise_logistic", .2) != .2:
        raise ValueError("Baseline loss weights are not 0.8 MSE / 0.2 ranking")
    if weights.get("pairwise_temperature", .2) != .2 or any(weights.get(key, 0.) != 0.
            for key in ("trajectory_mean_mse", "centered_mse", "adjacent_delta_smooth_l1")):
        raise ValueError("Baseline has a different ranking temperature or additional loss terms")
    if not metadata.get("cross_validation", {}).get("enabled", False) or metadata["cross_validation"]["num_folds"] != 5:
        raise ValueError("The requested comparison requires the baseline's five-fold GroupKFold")
    return metadata


def merged_signal_paths(args):
    suffix = ".jsonl.gz" if str(args.token_data).endswith(".gz") else ".jsonl"
    name = args.token_data.name
    base = name[:-len(suffix)]
    if base.endswith("_prob"):
        base = base[:-5]
    return {signal: args.token_data if signal == "prob" else args.token_data.with_name(f"{base}_{signal}{suffix}")
            for signal in ("prob", "logit", "entropy")}


def forward_commands(args):
    """Call the unchanged original multi-signal script for each source shard."""
    jobs, start = [], 0
    for shard in range(5):
        count = len(args.gpu_ids) // 5 + int(shard < len(args.gpu_ids) % 5)
        physical = args.gpu_ids[start:start+count]
        start += count
        source = args.input_root / f"shard{shard}_total40"
        output = args.token_data.parent / f"shard{shard}_total40"
        command = [args.python, "-u", str(HERE / "1_forward_token_multi_signal.py"),
            "--summary_jsonl", str(source / "summary.jsonl"), "--step_jsonl", str(source / "steps_labeled.jsonl"),
            "--model_path", args.model_path, "--output_dir", str(output), "--gpus", ";".join(physical),
            "--tensor_parallel_size", "1", "--dtype", "bfloat16", "--temperature", "1.0", "--top_p", "1.0",
            "--top_k", "0", "--attention_threshold", "0", "--logit_chunk_size", "32", "--resume"]
        if str(args.token_data).endswith(".gz"):
            command.append("--gzip")
        jobs.append(dict(shard=shard, gpus=physical, output=output, command=command))
    return jobs


def merge_forward_outputs(args, expected_per_shard=1008):
    """Retain all three original schemas; training still reads args.token_data."""
    import gzip
    destinations = merged_signal_paths(args)
    compressed = str(args.token_data).endswith(".gz")
    suffix = ".jsonl.gz" if compressed else ".jsonl"
    opener = gzip.open if compressed else open
    for signal, destination in destinations.items():
        if destination.exists():
            print(f"Preserving existing merged {signal} data: {destination}")
            continue
        sources = [args.token_data.parent / f"shard{i}_total40/tokens_labeled_{signal}{suffix}" for i in range(5)]
        for path in sources:
            count = 0
            with opener(path, "rt", encoding="utf-8") as handle:
                for line in handle:
                    row = json.loads(line)
                    if row.get("schema") != "token_phase_v1" or row.get("signal") != signal:
                        raise ValueError(f"Unexpected token signal/schema in {path}")
                    count += 1
            if count != expected_per_shard:
                raise ValueError(f"Expected {expected_per_shard} rows in {path}, found {count}")
        temporary = destination.with_name(".merging_" + destination.name)
        # Concatenated gzip members are readable by the existing gzip loader;
        # preserve the original rows without decompress/recompress overhead.
        with temporary.open("wb") as output:
            for path in sources:
                with path.open("rb") as handle:
                    shutil.copyfileobj(handle, output, length=1024*1024)
        os.replace(temporary, destination)
        print(f"Merged {signal}: {destination}")


def run_forward(args, logs):
    if all(path.is_file() for path in merged_signal_paths(args).values()):
        print("All three merged token datasets already exist; training will use prob")
        return
    suffix = ".jsonl.gz" if str(args.token_data).endswith(".gz") else ".jsonl"
    processes = []
    try:
        for job in forward_commands(args):
            completed = [job["output"] / f"tokens_labeled_{signal}{suffix}" for signal in ("prob", "logit", "entropy")]
            if all(path.is_file() for path in completed):
                print(f"Preserving completed multi-signal shard {job['shard']}")
                continue
            if any(path.exists() for path in completed):
                raise ValueError(f"Partially merged multi-signal shard: {job['output']}; finish/repair it with the original forward script before resuming")
            log = (logs / f"forward_shard{job['shard']}.log").open("w", encoding="utf-8")
            process = subprocess.Popen(job["command"], cwd=ROOT.parent, env=environment(job["gpus"]),
                stdout=log, stderr=subprocess.STDOUT, start_new_session=os.name != "nt")
            processes.append((process, log))
            print(f"Forward shard {job['shard']} on GPUs {','.join(job['gpus'])}: {log.name}", flush=True)
        while any(process.poll() is None for process, _ in processes):
            for process, _ in processes:
                try:
                    process.wait(timeout=.2)
                except subprocess.TimeoutExpired:
                    pass
            if any(process.poll() not in (None, 0) for process, _ in processes):
                raise RuntimeError(f"Multi-signal forward failed; inspect {logs}/forward_shard*.log")
        if any(process.returncode != 0 for process, _ in processes):
            raise RuntimeError(f"Multi-signal forward failed; inspect {logs}/forward_shard*.log")
    finally:
        for process, log in processes:
            stop(process)
            log.close()
    merge_forward_outputs(args)


def train_command(args, metadata=None):
    metadata = metadata or {}
    training = metadata.get("training", {})
    command = [args.python, "-u", str(HERE / "2_train_token_prob_parallel_cv.py"),
        "--input_files", str(args.token_data), "--source_names", "Qwen3-8B",
        "--output_dir", str(args.train_dir), "--cv_gpus", ",".join(args.gpu_ids[:5]),
        "--sampling_strategy", "proportional", "--selection_metric", "loss", "--loss_aggregation", "original",
        "--use_group_kfold", "--num_folds", "5", "--group_by", metadata.get("group_by", "problem"),
        "--test_size", str(metadata.get("test_size", .2)), "--valid_size", str(metadata.get("valid_size", .1)),
        "--random_state", str(metadata.get("random_state", 42)), "--position_mode", "relative",
        "--d_model", "384", "--nhead", "12", "--num_layers", "8", "--dim_feedforward", "1536",
        "--max_len", "40960", "--transformer_type", "causal", "--dropout", "0.25", "--lr", "1e-6",
        "--batch_size", "1", "--weight_decay", "1e-3", "--tensor_parallel_size", "1",
        "--max_epochs", str(training.get("max_epochs", 200)), "--patience", str(training.get("patience", 30)),
        "--min_delta", str(training.get("min_delta", .0001)), "--grad_clip", str(training.get("grad_clip", 1.)),
        "--warmup_ratio", str(training.get("warmup_ratio", .05)), "--num_workers", "0"]
    if training.get("use_warmup", False):
        command.append("--use_warmup")
    split = args.reference_train_dir / "split_manifest.json"
    if split.exists():
        command += ["--split_manifest", str(split)]
    return command


def evaluation_commands(args):
    jobs, start = [], 0
    for dataset, count in zip(DATASETS, args.gpu_counts):
        physical = args.gpu_ids[start:start+count]
        start += count
        worker_gpus = ";".join(physical)
        value_gpus = ";".join(map(str, range(count))) if count > 1 else "cuda:0"
        output = args.eval_root / f"{dataset}_12_0.8" / TOKEN_NAME
        checkpoint = args.train_dir / "best_model.pt"
        metrics = args.train_dir / "metrics.json"
        data = ROOT / "deepscaler/data/test" / f"{dataset}.json"
        if dataset in ("aime", "math"):
            command = [args.python, "-u", str(HERE / "3_best_of_n_token_prob.py"), "--input_json", str(data),
                "--model_path", args.model_path, "--checkpoint_path", str(checkpoint), "--training_metrics_json", str(metrics),
                "--output_dir", str(output), "--N", "8", "--batch_size", "1" if dataset == "aime" else "8"]
            prefix = ""
        elif dataset in ("calendar", "meeting"):
            command = [args.python, "-u", str(ROOT / "NaturalPlan/run_transformer_bon_ablation_2_multi_signal.py"),
                "--benchmark", dataset, "--input_json", str(data), "--model_path", args.model_path,
                "--checkpoint_path", str(checkpoint), "--training_metrics_json", str(metrics), "--output_dir", str(output),
                "--BoN_N", "8", "--batch_size", "8", "--transformer_signal", "prob"]
            prefix = ""
        else:
            entry = ("GPQA/baselines/run_transformer_bon_ablation_2_multi_signal.py" if dataset == "gpqa_diamond"
                     else "BBH/run_transformer_bon_ablation_2_multi_signal.py")
            command = [args.python, "-u", str(ROOT / entry)]
            if dataset == "gpqa_diamond":
                command += ["--dataset_source", "local", "--local_dataset_path", str(data)]
            else:
                command += ["--data_dir", str(data.parent), "--description_dir", str(ROOT / "BBH/cot_zeroshot"), "--tasks", dataset]
            command += ["--bon_model_path", args.model_path, "--bon_checkpoint_path", str(checkpoint),
                "--bon_training_metrics_json", str(metrics), "--bon_output_dir", str(output), "--bon_N", "8",
                "--bon_candidate_batch_size", "8", "--bon_enable_thinking", "true", "--bon_transformer_signal", "prob"]
            prefix = "bon_"
        for key, value in (("transformer_type", "causal"), ("value_device", value_gpus),
            ("scoring_batch_size", str(args.scoring_batch_size)), ("max_tokens", "40960"), ("max_model_len", "40960"),
            ("gpus", worker_gpus), ("tensor_parallel_size", "1"), ("gpu_memory_utilization", "0.98"),
            ("phase_partition_algorithm", "original"), ("num_segments", "12"), ("entropy_threshold", "0.8")):
            command += ["--"+prefix+key, value]
        command += ["--"+prefix+"vllm_enforce_eager", "--"+prefix+"resume", "--ns", "1", "2", "4", "8"]
        jobs.append(dict(dataset=dataset, gpus=physical, command=command, output=output))
    return jobs


def cache_source(args, dataset):
    base = args.cache_root / f"{dataset}_12_0.8"
    layouts = ((".generation_tmp.jsonl", ".token_entropies.jsonl"),
               (".bon_generation.jsonl", ".bon_token_entropies.jsonl"),
               (".staging/.bon_generation.jsonl", ".bon_token_entropies.jsonl"))
    for name in (REFERENCE_NAME, LEGACY_CACHE_NAME):
        for generation, entropy in layouts:
            folder = base / name
            if (folder / generation).is_file():
                return folder, generation, entropy if (folder / entropy).is_file() else None
    return None


def copy_caches(args, job):
    if args.cache_mode == "off":
        return None
    source = cache_source(args, job["dataset"])
    if source is None:
        if args.cache_mode == "required":
            raise FileNotFoundError(f"Missing baseline generation cache for {job['dataset']}")
        return None
    folder, generation, entropy = source
    natural = job["dataset"] in ("calendar", "meeting")
    math = job["dataset"] in ("aime", "math")
    target_generation = ".generation_tmp.jsonl" if math else ".staging/.bon_generation.jsonl" if natural else ".bon_generation.jsonl"
    target_entropy = ".token_entropies.jsonl" if math else ".bon_token_entropies.jsonl"
    for source_name, target_name in ((generation, target_generation), (entropy, target_entropy)):
        if source_name is None:
            continue
        original, target = folder / source_name, job["output"] / target_name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            continue  # This run may already have appended completed candidates.
        temporary = target.with_name(target.name + ".copy_tmp")
        if sys.platform.startswith("linux"):
            subprocess.run(["cp", "--reflink=auto", "--", str(original), str(temporary)], check=True)
        else:
            shutil.copy2(original, temporary)
        os.replace(temporary, target)
    return dict(source=str(folder), generation=generation, entropy=entropy)


def preflight(args):
    baseline_parameters(args)
    if not Path(args.model_path).is_dir():
        raise FileNotFoundError(f"Qwen model not found: {args.model_path}")
    if not (args.reference_train_dir / "best_model.pt").is_file():
        raise FileNotFoundError(args.reference_train_dir / "best_model.pt")
    for i in range(5):
        for name in ("summary.jsonl", "steps_labeled.jsonl"):
            path = args.input_root / f"shard{i}_total40" / name
            if not path.is_file():
                raise FileNotFoundError(path)
    for dataset in DATASETS:
        path = ROOT / "deepscaler/data/test" / f"{dataset}.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        if args.cache_mode == "required" and cache_source(args, dataset) is None:
            raise FileNotFoundError(f"Missing cached candidates: {dataset}")
    import torch
    if not torch.cuda.is_available() or max(map(int, args.gpu_ids)) >= torch.cuda.device_count():
        raise RuntimeError("Run in the target server environment with physical GPUs 0-31 visible")
    print("Inputs and baseline parameters checked; token positional capacity is 40960, all TP sizes are 1.")


def environment(gpus):
    return dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(gpus), OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")


def run_one(command, gpus, log_path):
    print(shlex.join(command), flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT.parent, env=environment(gpus), stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=os.name != "nt")
        try:
            code = process.wait()
        finally:
            stop(process)
    if code:
        raise RuntimeError(f"Command failed ({code}); inspect {log_path}")


def stop(process):
    if os.name != "nt":
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    elif process.poll() is None:
        process.terminate()
    process.wait()


def check_train_input(args, baseline):
    import gzip
    count, groups = 0, set()
    opener = gzip.open if str(args.token_data).endswith(".gz") else open
    with opener(args.token_data, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("signal") != "prob" or row.get("schema") != "token_phase_v1":
                raise ValueError("Expected the prob-only token dataset")
            if row.get("labels") and row.get("step_baseline_eligible", True):
                count += 1
                groups.add(row.get("problem", "").strip())
    if baseline and count != baseline.get("num_total_sequences"):
        raise ValueError(f"Token valid trajectories {count} != baseline {baseline.get('num_total_sequences')}; check the five source shards")
    if baseline and baseline.get("group_by", "problem") == "problem" and len(groups) != baseline.get("num_total_groups"):
        raise ValueError("Token and baseline problem groups differ; refusing a mismatched comparison")
    print(f"Matched training input: {count} valid trajectories, {len(groups)} problem groups")


def validate_token_result(args, baseline):
    result = json.loads((args.train_dir / "metrics.json").read_text(encoding="utf-8"))
    if result.get("state_granularity") != "token" or result.get("signal") != "prob" or not (args.train_dir / "best_model.pt").is_file():
        raise ValueError("Existing training output is not a complete prob token experiment")
    for key, value in {"d_model":384, "nhead":12, "num_layers":8, "dim_feedforward":1536, "dropout":.25, "max_len":40960}.items():
        if result["model"].get(key) != value:
            raise ValueError(f"Token checkpoint model.{key} does not match this experiment")
    for key, value in {"lr":1e-6, "batch_size":1, "weight_decay":.001}.items():
        if result["training"].get(key) != value:
            raise ValueError(f"Token checkpoint training.{key} does not match this experiment")
    if baseline and result.get("num_total_sequences") != baseline.get("num_total_sequences"):
        raise ValueError("Token and baseline valid sample counts differ; inspect source shards and baseline metadata")


def report(args):
    rows = []
    for job in evaluation_commands(args):
        for model, directory in (("token", job["output"]), ("step", args.cache_root / f"{job['dataset']}_12_0.8" / REFERENCE_NAME)):
            path = directory / "metrics.csv"
            if path.exists():
                with path.open(encoding="utf-8-sig", newline="") as handle:
                    rows.extend({**row, "dataset":job["dataset"], "state_model":model, "metrics_file":str(path)} for row in csv.DictReader(handle))
    directory = args.eval_root / "prob_12_0.8_comparison"
    directory.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row)) or ["dataset", "state_model", "metrics_file"]
    with (directory / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    normalized = {}
    for row in rows:
        if row.get("aggregation"):
            values = {row["aggregation"]: row.get("accuracy")}
        else:
            values = {name: row.get(name+"_accuracy") for name in ("product", "min", "mean", "last")}
        for aggregation, value in values.items():
            if value not in (None, ""):
                normalized.setdefault((row["dataset"], int(row["n"]), aggregation), {})[row["state_model"]] = float(value)
    paired = []
    for (dataset, n, aggregation), values in sorted(normalized.items()):
        step, token = values.get("step"), values.get("token")
        paired.append(dict(dataset=dataset, n=n, aggregation=aggregation, step_accuracy=step, token_accuracy=token,
                           token_minus_step_percentage_points=(token-step)*100 if token is not None and step is not None else None))
    with (directory / "accuracy_comparison.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dataset", "n", "aggregation", "step_accuracy", "token_accuracy", "token_minus_step_percentage_points"])
        writer.writeheader()
        writer.writerows(paired)
    explanation = "本次实验比较相同概率信号下，逐 token 建模与按 step 汇总后建模的回答选择效果。\n\n" \
        "accuracy_comparison.csv 的准确率取值为0到1，最后一列是 token 准确率减去 step 准确率，单位为百分点；正数表示本次 token 结果较高。空白表示对应结果尚不存在，不能当作0。\n\n" \
        "不同数据集沿用各自原有的答案判定和候选抽样方式。脚本优先复制已有候选与熵缓存；是否找到了缓存记录在当次日志目录的 candidate_cache_sources.json。未找到缓存而重新生成的结果，不能仅凭相同随机种子认定为严格的同候选对比。\n\n" \
        "这里只汇总实际存在的结果，不把缺失结果补成0，也不自动挑选每个任务表现最好的聚合方法来声称总体提升。\n"
    (directory / "结果说明.txt").write_text(explanation, encoding="utf-8")
    print(f"Saved comparison (native benchmark metric columns): {directory / 'comparison.csv'}")


def main(argv=None):
    args = configuration(argv)
    jobs = evaluation_commands(args)
    metadata = baseline_parameters(args, required=not args.dry_run and args.stage in ("all", "preflight", "train")) if args.stage != "report" else {}
    if args.dry_run:
        print("FORWARD: original multi-signal script; retain prob, logit and entropy; TP=1")
        for job in forward_commands(args):
            print(shlex.join(job["command"]))
        print("TRAIN: five concurrent folds on", args.gpu_ids[:5], "; final refit on", args.gpu_ids[0], "; batch=1 unchanged")
        print(shlex.join(train_command(args, metadata)))
        for job in jobs:
            print(f"EVAL {job['dataset']}: physical GPUs {','.join(job['gpus'])}, TP=1")
            print(shlex.join(job["command"]))
        return
    if args.stage in ("all", "preflight"):
        preflight(args)
    if args.stage == "preflight":
        return
    if args.stage == "report":
        report(args)
        return
    logs = ROOT / "results/eval/logs/ablation_2_prob_32gpu" / (datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}")
    logs.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "forward"):
        run_forward(args, logs)
    if args.stage in ("all", "train"):
        if not args.token_data.is_file():
            raise FileNotFoundError(args.token_data)
        if not (args.train_dir / "metrics.json").is_file():
            check_train_input(args, metadata)
            run_one(train_command(args, metadata), args.gpu_ids[:1], logs / "train.log")
        else:
            print("Training already complete; preserving checkpoint")
        validate_token_result(args, metadata)
    if args.stage in ("all", "eval"):
        if not (args.train_dir / "best_model.pt").is_file():
            raise FileNotFoundError(args.train_dir / "best_model.pt")
        validate_token_result(args, baseline_parameters(args))
        provenance = {job["dataset"]: copy_caches(args, job) for job in jobs}
        (logs / "candidate_cache_sources.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
        processes = []
        try:
            for job in jobs:
                log = (logs / f"{job['dataset']}.log").open("w", encoding="utf-8")
                print(f"Started {job['dataset']} on physical GPUs {','.join(job['gpus'])}; log {log.name}", flush=True)
                process = subprocess.Popen(job["command"], cwd=ROOT.parent, env=environment(job["gpus"]), stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=os.name != "nt")
                processes.append((process, log))
            while any(p.poll() is None for p, _ in processes):
                for process, _ in processes:
                    try:
                        process.wait(timeout=.2)
                    except subprocess.TimeoutExpired:
                        pass
                if any(p.poll() not in (None, 0) for p, _ in processes):
                    raise RuntimeError(f"Evaluation failed; inspect {logs}")
            if any(p.returncode != 0 for p, _ in processes):
                raise RuntimeError(f"Evaluation failed; inspect {logs}")
        finally:
            for process, log in processes:
                stop(process)
                log.close()
        report(args)
    print(f"Finished requested stages. Logs: {logs}")


if __name__ == "__main__":
    main()
