"""为 entropy 标量二分类头的混合损失和纯 BCE 两组评测复制生成与熵缓存。"""

import argparse
from pathlib import Path
import shutil

# 旧实验所在目录：每个数据集使用 0.12_500_16384 配置下的 5000 条训练数据 checkpoint 缓存。
BASE_DIRS = [
    Path("internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/aime_0.12_500_16384"),
    Path("internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/calendar_0.12_500_16384"),
    Path("internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/causal_judgement_0.12_500_16384"),
    Path("internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/gpqa_diamond_0.12_500_16384"),
    Path("internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/logical_deduction_five_objects_0.12_500_16384"),
    Path("internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/math_0.12_500_16384"),
    Path("internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/meeting_0.12_500_16384"),
    Path("internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/temporal_sequences_0.12_500_16384"),
    Path("internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/tracking_shuffled_objects_five_objects_0.12_500_16384"),
    Path("internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/trip_0.12_500_16384"),
    Path("internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/web_of_lies_0.12_500_16384"),
]

SOURCE_FOLDER = (
    "Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1"
)

TARGET_FOLDERS = [
    "Qwen3-8B_6000_transformer_entropy_multi_dim_causal_bce0.8_ranking0.2_hard_label_scalar_head_l8_h12_d384_dffn1536_r0.25_2e-6_b4",
    "Qwen3-8B_6000_transformer_entropy_multi_dim_causal_bce1.0_ranking0.0_hard_label_scalar_head_l8_h12_d384_dffn1536_r0.25_2e-6_b4",
]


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
    parser.add_argument(
        "--target", choices=("all", "hybrid", "pure_bce"), default="all",
        help="默认复制两组；hybrid 仅复制 0.8/0.2，pure_bce 仅复制 1.0/0.0。",
    )
    args = parser.parse_args()
    target_folders = (
        TARGET_FOLDERS if args.target == "all"
        else [TARGET_FOLDERS[0 if args.target == "hybrid" else 1]]
    )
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
