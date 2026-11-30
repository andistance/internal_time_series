from pathlib import Path
import re
import shutil

MODEL_DIR = (
    "Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1"
)

# 填写旧实验目录，可以添加多个。
SOURCE_DIRS = [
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


def copy_cache(source_dir):
    source_dir = Path(source_dir).expanduser().resolve(strict=True)
    if not source_dir.is_dir():
        raise NotADirectoryError(source_dir)

    match = re.fullmatch(
        r"(.+)_(\d+(?:_\d+)*)_(0\.\d+)", # 12_0.8
        source_dir.name,
    )
    if match is None:
        raise ValueError(f"无法识别目录中的高熵比例：{source_dir.name}")

    task, ratio, suffix = match.groups()
    #if ratio == "0.08":
    #    print(f"已是 0.08，跳过：{source_dir}")
    #    return

    source = source_dir / MODEL_DIR
    target = source_dir.with_name(f"{task}_steps_40960") / MODEL_DIR

    if task in {"calendar", "meeting", "trip"}:
        layouts = [
            (".staging/.bon_generation.jsonl", ".bon_token_entropies.jsonl"),
        ]
    else:
        layouts = [
            (".generation_tmp.jsonl", ".token_entropies.jsonl"),
            (".bon_generation.jsonl", ".bon_token_entropies.jsonl"),
        ]

    files = next(
        (
            pair
            for pair in layouts
            if all((source / name).is_file() for name in pair)
        ),
        None,
    )
    if files is None:
        raise FileNotFoundError(
            f"未找到完整的生成与熵缓存：{source}；预期布局：{layouts}"
        )

    # 在复制任何文件前检查，避免覆盖已有实验缓存。
    for name in files:
        if (target / name).exists():
            raise FileExistsError(f"目标文件已存在：{target / name}")

    for name in files:
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, destination)
        print(f"{source / name} -> {destination}")

    return target


if __name__ == "__main__":
    for folder in SOURCE_DIRS:
        copy_cache(folder)