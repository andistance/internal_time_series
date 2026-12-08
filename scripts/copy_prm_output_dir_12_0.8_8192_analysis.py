"""Copy generation/entropy caches for the sixteen 12_0.8_8192 analysis models."""

import argparse
from pathlib import Path
import shutil

# 旧实验所在目录：每个数据集从 _12_0.8 下的旧 5000 条 checkpoint 目录读取缓存。
BASE_DIRS = [
    Path("internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/aime_12_0.8"),
    Path("internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/calendar_12_0.8"),
    Path("internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/causal_judgement_12_0.8"),
    Path("internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/gpqa_diamond_12_0.8"),
    Path("internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/logical_deduction_five_objects_12_0.8"),
    Path("internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/math_12_0.8"),
    Path("internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/meeting_12_0.8"),
    Path("internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/temporal_sequences_12_0.8"),
    Path("internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/tracking_shuffled_objects_five_objects_12_0.8"),
    Path("internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/trip_12_0.8"),
    Path("internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/web_of_lies_12_0.8"),
]

SOURCE_FOLDER = (
    "Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1"
)

EXPERIMENTS = {'binary_head': 'Qwen3-8B_5000_12_0.8_8192_transformer_prob_binary_head_l8_h12_d384_dffn1536_r0.25_1e-6_b1', 'scalar_head': 'Qwen3-8B_5000_12_0.8_8192_transformer_prob_scalar_head_l8_h12_d384_dffn1536_r0.25_1e-6_b1', 'a0.5_p0.5': 'Qwen3-8B_5000_12_0.8_8192_transformer_prob_a0.5_p0.5_l8_h12_d384_dffn1536_r0.25_1e-6_b1', 'a0.2_p0.8': 'Qwen3-8B_5000_12_0.8_8192_transformer_prob_a0.2_p0.8_l8_h12_d384_dffn1536_r0.25_1e-6_b1', 'logit': 'Qwen3-8B_5000_12_0.8_8192_transformer_logit_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1', 'gprob': 'Qwen3-8B_5000_12_0.8_8192_transformer_gprob_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1', 'entropy': 'Qwen3-8B_5000_12_0.8_8192_transformer_entropy_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1', 'logit_pruned_5pct': 'Qwen3-8B_5000_12_0.8_8192_transformer_logit_pruned_5pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1', 'gprob_pruned_5pct': 'Qwen3-8B_5000_12_0.8_8192_transformer_gprob_pruned_5pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1', 'entropy_pruned_5pct': 'Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_5pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1', 'logit_pruned_10pct': 'Qwen3-8B_5000_12_0.8_8192_transformer_logit_pruned_10pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1', 'gprob_pruned_10pct': 'Qwen3-8B_5000_12_0.8_8192_transformer_gprob_pruned_10pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1', 'entropy_pruned_10pct': 'Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_10pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1', 'logit_pruned_20pct': 'Qwen3-8B_5000_12_0.8_8192_transformer_logit_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1', 'gprob_pruned_20pct': 'Qwen3-8B_5000_12_0.8_8192_transformer_gprob_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1', 'entropy_pruned_20pct': 'Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1'}
TARGET_FOLDERS = list(EXPERIMENTS.values())


CACHE_LAYOUTS = [
    # NaturalPlan：calendar、meeting、trip
    (
        ".staging/.bon_generation.jsonl",
        #".staging/.bon_prepared.jsonl",
        ".bon_token_entropies.jsonl",
    ),
    # 独立评测脚本
    (
        ".generation_tmp.jsonl",
        ".token_entropies.jsonl",
        #".prepared_tmp.jsonl",
    ),
    # transformer_bon
    (
        ".bon_generation.jsonl",
        ".bon_token_entropies.jsonl",
        #".bon_prepared.jsonl",
    ),
]


def prepare_copy_jobs(base_dir, target_folders=None):
    """检查源文件和目标文件，返回需要执行的复制任务。"""
    base_dir = Path(base_dir).expanduser().resolve(strict=True)
    source = base_dir / SOURCE_FOLDER
    if not source.is_dir():
        raise NotADirectoryError(f"源文件夹不存在：{source}")

    files = next(
        (
            layout
            for layout in CACHE_LAYOUTS
            if all((source / name).is_file() for name in layout)
        ),
        None,
    )
    if files is None:
        raise FileNotFoundError(
            f"源文件夹中未找到完整的生成缓存和 token 熵缓存：{source}\n"
            f"支持的布局：{CACHE_LAYOUTS}"
        )

    jobs = []
    for folder in TARGET_FOLDERS if target_folders is None else target_folders:
        for name in files:
            destination = base_dir / folder / name
            if destination.exists():
                raise FileExistsError(f"目标文件已存在：{destination}")
            jobs.append((source / name, destination))

    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',choices=('all',*EXPERIMENTS),default='all',help='Copy all experiments or one selected checkpoint.')
    args=parser.parse_args()
    target_folders=TARGET_FOLDERS if args.experiment=='all' else [EXPERIMENTS[args.experiment]]
    # 所有指定文件夹检查通过后，再开始复制。
    jobs = []
    seen = set()

    for folder in BASE_DIRS:
        base_dir = Path(folder).expanduser().resolve(strict=True)
        if base_dir in seen:
            continue
        seen.add(base_dir)
        jobs.extend(prepare_copy_jobs(base_dir, target_folders))

    for source, destination in jobs:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        print(f"{source} -> {destination}")

    print(
        f"复制完成：{len(seen)} 个指定文件夹，"
        f"每个对应 {len(target_folders)} 个 checkpoint 评测目录，"
        f"共复制 {len(jobs)} 个文件。"
    )


if __name__ == "__main__":
    main()
