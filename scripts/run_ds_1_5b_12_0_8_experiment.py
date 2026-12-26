"""DS-1.5B 的 1.4.6 实验：七组并行五折训练、缓存复制和七任务串行评测。

只使用标准库调度现有入口；不改变训练、划分、标签或评测算法。
"""

import argparse
import ast
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from datetime import datetime


ROOT = Path(__file__).resolve().parents[1]
TRAINER = ROOT / "scripts/1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford_dpfold.py"
LEGACY = ROOT / "scripts/3_best_of_n_via_phases_scores.py"
TASKS = ("aime", "math", "gpqa_diamond", "calendar", "meeting",
         "logical_deduction_five_objects", "causal_judgement")
# 与 README 1.4.2 的七组参数逐项对应。
CONFIGS = {
    "original": (384, 12, 1536, 2048, "0.25", "1e-6"),
    "lr2e-6": (384, 12, 1536, 2048, "0.25", "2e-6"),
    "lr5e-6": (384, 12, 1536, 2048, "0.25", "5e-6"),
    "lr5e-7": (384, 12, 1536, 2048, "0.25", "5e-7"),
    "dropout0.3": (384, 12, 1536, 2048, "0.3", "1e-6"),
    "maxlen4096": (384, 12, 1536, 4096, "0.25", "1e-6"),
    "d512": (512, 8, 2048, 2048, "0.25", "1e-6"),
}
OLD_FOLDER = "Qwen3-8B_5000_12_0.8_8192_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1"


def model_name(config):
    d, heads, ff, length, dropout, lr = CONFIGS[config]
    suffix = "_maxlen4096" if length == 4096 else ""
    return (f"DS-1.5B_5000_12_0.8_8192_transformer_prob_multi_dim_causal_hybrid_"
            f"a0.8_p0.2_l8_h{heads}_d{d}_dffn{ff}_r{dropout}_{lr}_b1{suffix}")


def output_dir(args, task, config):
    return args.eval_root / f"{task}_12_0.8" / model_name(config)


def training_command(args, config):
    d, heads, ff, length, dropout, lr = CONFIGS[config]
    cmd = [sys.executable, "-u", str(TRAINER),
           "--input_files", str(args.input_file), "--source_names", "DS-1.5B",
           "--sampling_strategy", "proportional", "--selection_metric", "loss",
           "--loss_aggregation", "original", "--use_group_kfold", "--num_folds", "5",
           "--d_model", str(d), "--nhead", str(heads), "--num_layers", "8",
           "--dim_feedforward", str(ff), "--max_len", str(length),
           "--transformer_type", "causal", "--weight_decay", "1e-3",
           "--output_dir", str(args.train_root / model_name(config)),
           "--dropout", dropout, "--lr", lr, "--batch_size", "1",
           "--fold_gpu_ids", "0", "1", "2", "3", "4", "--refit_gpu_id", "0"]
    if args.resume:
        cmd.append("--resume")
    return cmd


def evaluation_command(args, task, config):
    train = args.train_root / model_name(config)
    data = ROOT / "deepscaler/data/test"
    groups = ";".join(str(gpu) for gpu in range(32))
    prefixed = task in ("gpqa_diamond", "logical_deduction_five_objects", "causal_judgement")
    prefix = "bon_" if prefixed else ""
    if task in ("aime", "math"):
        cmd = [sys.executable, "-u", str(LEGACY), "--input_json", str(data / f"{task}.json")]
    elif task == "gpqa_diamond":
        cmd = [sys.executable, "-u", str(ROOT / "GPQA/baselines/run_transformer_bon.py"),
               "--dataset_source", "local", "--local_dataset_path", str(data / f"{task}.json")]
    elif task in ("calendar", "meeting"):
        filename = "evaluate_calendar_scheduling.py" if task == "calendar" else "evaluate_meeting_planning.py"
        cmd = [sys.executable, "-u", str(ROOT / "NaturalPlan" / filename),
               "--input_json", str(data / f"{task}.json"), "--qwen3_model", "false"]
    else:
        cmd = [sys.executable, "-u", str(ROOT / "BBH/run_transformer_bon.py"),
               "--data_dir", str(data), "--description_dir", str(ROOT / "BBH/cot_zeroshot"),
               "--tasks", task]
    values = {
        "model_path": str(args.model_path), "checkpoint_path": str(train / "best_model.pt"),
        "training_metrics_json": str(train / "metrics.json"),
        "output_dir": str(output_dir(args, task, config)),
        "transformer_type": "causal", "value_device": "cuda:0", "scoring_batch_size": "128",
        "max_tokens": "40960", "max_model_len": "40960", "tensor_parallel_size": "1",
        "gpus": groups, "gpu_memory_utilization": "0.98", "phase_partition_algorithm": "original",
        "num_segments": "12", "entropy_threshold": "0.8", "entropy_chunk_size": "16",
        "temperature": "0.7", "top_p": "0.95",
    }
    if prefixed:
        values.update(N="8", candidate_batch_size="8", chat_template="deepseek_r1_distill_qwen",
                      legacy_script_path=str(LEGACY))
    elif task in ("calendar", "meeting"):
        values.update(BoN_N="8", batch_size="8", legacy_script_path=str(LEGACY))
    else:
        values.update(N="8", batch_size="1" if task == "aime" else "8", project_root=str(ROOT))
    for name, value in values.items():
        cmd.extend([f"--{prefix}{name}", value])
    cmd.extend(["--ns", "1", "2", "4", "8", f"--{prefix}vllm_enforce_eager", f"--{prefix}resume"])
    return cmd


def cache_layout(task):
    if task in ("aime", "math"):
        return (".generation_tmp.jsonl", ".token_entropies.jsonl")
    if task in ("calendar", "meeting"):
        return (".staging/.bon_generation.jsonl", ".bon_token_entropies.jsonl")
    return (".bon_generation.jsonl", ".bon_token_entropies.jsonl")


def source_dir(args, task):
    base = args.source_root / f"{task}_12_0.8"
    # 兼容用户将文件直接放在数据集目录中或保留 1.4.4 的 checkpoint 子目录。
    if args.source_folder:
        base = base / args.source_folder
    elif not all((base / name).is_file() for name in cache_layout(task)):
        base = base / OLD_FOLDER
    missing = [str(base / name) for name in cache_layout(task) if not (base / name).is_file()]
    if missing:
        raise FileNotFoundError("缺少已有 DS-1.5B 缓存：\n" + "\n".join(missing))
    for name in cache_layout(task):
        if (base / name).stat().st_size == 0:
            raise ValueError(f"缓存为空：{base / name}")
    return base


def copy_jobs(args):
    jobs = []
    for task in args.tasks:
        source = source_dir(args, task)
        for config in args.configs:
            destination = output_dir(args, task, config)
            for name in cache_layout(task):
                src, dst = source / name, destination / name
                if src.resolve() == dst.resolve():
                    raise ValueError(f"源目录不能是本次结果目录：{src}")
                if dst.exists():
                    raise FileExistsError(f"目标缓存已存在：{dst}。已复制过则直接运行 eval；不要重复 prepare。")
                jobs.append((src, dst))
    return jobs


def prepare(args):
    jobs = copy_jobs(args)  # 全部检查后才开始复制。
    total = sum(src.stat().st_size for src, _ in jobs)
    ancestor = args.eval_root.resolve()
    while not ancestor.exists():
        ancestor = ancestor.parent
    if shutil.disk_usage(ancestor).free < total:
        raise OSError(f"复制缓存至少需要 {total / 2**30:.2f} GiB 空间，当前空间不足")
    print(f"复制 {len(jobs)} 个文件，约 {total / 2**30:.2f} GiB；不复制旧评分、prepared 或 metrics。", flush=True)
    for src, dst in jobs:
        dst.parent.mkdir(parents=True, exist_ok=True)
        temporary = dst.with_name(dst.name + ".copying")
        try:
            shutil.copy2(src, temporary)
            os.replace(temporary, dst)
        finally:
            if temporary.exists():
                temporary.unlink()
        print(f"{src} -> {dst}", flush=True)


def check_loss_weights():
    values = {}
    for node in ast.parse(TRAINER.read_text(encoding="utf-8-sig")).body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id.startswith("HYBRID_"):
                    values[target.id] = node.value.value
    expected = {"HYBRID_ABSOLUTE_WEIGHT": 0.8, "HYBRID_PAIRWISE_WEIGHT": 0.2,
                "HYBRID_TRAJECTORY_MEAN_WEIGHT": 0.0, "HYBRID_CENTERED_WEIGHT": 0.0,
                "HYBRID_DELTA_WEIGHT": 0.0}
    if any(values.get(name) != value for name, value in expected.items()):
        raise ValueError(f"训练代码的损失权重与 1.4 不一致：{values}，应为 {expected}")


def require_files(paths):
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("缺少文件：\n" + "\n".join(missing))


def run(args, cmd, label, environment):
    print(f"[{label}] {shlex.join(cmd)}", flush=True)
    if args.dry_run:
        return
    log = args.log_root / (label + ".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"日志：{log}", flush=True)
    with log.open("w", encoding="utf-8") as stream:
        subprocess.run(cmd, cwd=ROOT.parent, env=environment, stdout=stream,
                       stderr=subprocess.STDOUT, check=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("check", "train", "prepare", "eval"), required=True)
    parser.add_argument("--configs", nargs="+", choices=tuple(CONFIGS), default=list(CONFIGS))
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--model-path", type=Path, default=Path("/mnt/wangchenglong/models/DeepSeek-R1-Distill-Qwen-1.5B"))
    parser.add_argument("--input-file", type=Path, default=ROOT / "data/train/deepscaler_phases_12_0.8_8192/DS-1.5B/steps_labeled_1-5040.jsonl")
    parser.add_argument("--train-root", type=Path, default=ROOT / "results/train/phase_predict/12_0.8_8192/DS-1.5B")
    parser.add_argument("--source-root", type=Path, default=ROOT / "results/eval/best_of_n_prms/DS-1.5B")
    parser.add_argument("--source-folder", default=None, help="缓存位于其他共同子文件夹时指定其名称；默认识别直接目录或 1.4.4 原始目录")
    parser.add_argument("--eval-root", type=Path, default=ROOT / "results/eval/best_of_n_prms/DS-1.5B")
    parser.add_argument("--log-root", type=Path, default=ROOT / "results/eval/logs/ds_1_5b_12_0_8" / (datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}"))
    parser.add_argument("--resume", action="store_true", help="恢复训练；评测始终启用 resume")
    parser.add_argument("--dry-run", action="store_true", help="只打印训练或评测命令，不检查服务器模型、checkpoint 或启动 GPU 任务")
    args = parser.parse_args(argv)
    if len(set(args.tasks)) != len(args.tasks) or len(set(args.configs)) != len(args.configs):
        parser.error("tasks 和 configs 不应重复")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        if args.stage in ("train", "check"):
            check_loss_weights()
        if args.stage == "check":
            for task in args.tasks:
                print(f"{task}: {source_dir(args, task)}")
            print(f"{len(args.tasks)} 个任务的缓存文件存在且非空；这里只检查文件，不宣称每题候选和熵记录完整。")
        elif args.stage == "prepare":
            if args.dry_run:
                for src, dst in copy_jobs(args):
                    print(f"{src} -> {dst}")
            else:
                prepare(args)
        elif args.stage == "train":
            if not args.dry_run:
                require_files([args.input_file])
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="0,1,2,3,4")
            for config in args.configs:
                run(args, training_command(args, config), f"train_{config}", env)
        else:
            if not args.dry_run:
                if not args.model_path.is_dir():
                    raise FileNotFoundError(f"模型目录不存在：{args.model_path}")
                required = [ROOT / f"deepscaler/data/test/{task}.json" for task in args.tasks]
                for config in args.configs:
                    required.extend(args.train_root / model_name(config) / name for name in ("best_model.pt", "metrics.json"))
                    for task in args.tasks:
                        required.extend(output_dir(args, task, config) / name for name in cache_layout(task))
                require_files(required)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(str(i) for i in range(32)))
            for config in args.configs:
                for task in args.tasks:
                    run(args, evaluation_command(args, task, config), f"eval_{config}_{task}", env)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"实验已停止：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
