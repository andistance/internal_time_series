"""合并 Qwen3-8B 6000 训练集七个分片的 12 类信号，每类 6048 条。"""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile


SHARDS = (
    ("Qwen3-8B", "shard0_total80", 504),
    ("Qwen3-8B", "shard1_total80", 504),
    ("Qwen3-8B", "shard1_total40", 1008),
    ("Qwen3-8B", "shard2_total40", 1008),
    ("Qwen3-8B", "shard3_total40", 1008),
    ("Qwen3-8B", "shard4_total40", 1008),
    ("Qwen3-8B", "shard6_total40", 1008),
)
MODEL_RANGES = {
    "Qwen3-8B": "1-5040_6049-7056",
}
FILE_NAMES = tuple(
    f"steps_labeled_{metric}{suffix}.jsonl"
    for suffix in ("", "_pruned_5pct", "_pruned_10pct", "_pruned_20pct")
    for metric in ("logit", "prob", "entropy")
)
DEFAULT_ROOT = (
    Path(__file__).resolve().parents[1]
    / "data/train/deepscaler_adaptive_phases_multi_signal"
)


def output_name(model, input_name):
    """添加原始题库样本范围，并将概率类输出命名为 gprob（几何平均概率）。"""
    category = input_name[len("steps_labeled_"):]
    if category.startswith("prob"):
        category = "gprob" + category[len("prob"):]
    return f"steps_labeled_{MODEL_RANGES[model]}_{category}"


def records(path):
    """与通用合并脚本一致跳过空行，并检查非空行是否为有效 JSON。"""
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            line = line.strip()
            if line:
                try:
                    json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"{path} 第 {line_number} 行不是有效 JSON: {exc}") from exc
                yield line


def validate_shards(input_root):
    input_root = Path(input_root)
    errors = []
    for name in FILE_NAMES:
        for model, shard, expected in SHARDS:
            path = input_root / model / shard / name
            if not path.is_file():
                errors.append(f"缺少文件: {path}")
                continue
            try:
                count = sum(1 for _ in records(path))
            except (OSError, ValueError) as exc:
                errors.append(str(exc))
                continue
            print(f"{model}/{shard}/{name}: {count} 条（预期 {expected} 条）")
            if count != expected:
                errors.append(f"{path}: 预期 {expected} 条，实际 {count} 条")
    if errors:
        raise ValueError("检查未通过，未写入合并文件：\n" + "\n".join(errors))
    for model in MODEL_RANGES:
        total = sum(count for source, _, count in SHARDS if source == model)
        print(f"检查通过：{model}，{len(FILE_NAMES)} 类，每类 {total} 条。")


def merge_shards(input_root, output_dir=None):
    input_root = Path(input_root)
    output_dir = Path(output_dir) if output_dir is not None else input_root
    input_paths = {
        (input_root / model / shard / name).resolve()
        for model, shard, _ in SHARDS for name in FILE_NAMES
    }
    output_paths = {
        (output_dir / model / output_name(model, name)).resolve()
        for model in MODEL_RANGES for name in FILE_NAMES
    }
    if output_paths & input_paths:
        raise ValueError("输出路径不能与输入文件相同")
    # All 84 inputs must pass before any existing merged output is replaced.
    validate_shards(input_root)
    staged_outputs = []
    try:
        for model in MODEL_RANGES:
            model_shards = [(shard, count) for source, shard, count in SHARDS if source == model]
            total = sum(count for _, count in model_shards)
            model_output_dir = output_dir / model
            model_output_dir.mkdir(parents=True, exist_ok=True)
            for name in FILE_NAMES:
                output_file = model_output_dir / output_name(model, name)
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", newline="\n",
                    dir=model_output_dir, prefix=output_file.name + ".", suffix=".tmp", delete=False,
                ) as output:
                    temporary_path = Path(output.name)
                    staged_outputs.append((temporary_path, output_file, total))
                    for shard, expected in model_shards:
                        count = 0
                        for line in records(input_root / model / shard / name):
                            output.write(line + "\n")
                            count += 1
                        if count != expected:
                            raise ValueError(f"{model}/{shard}/{name} 在合并时条数发生变化，未替换输出文件")
        # Stage all categories successfully before replacing final files.
        for temporary_path, output_file, total in staged_outputs:
            os.replace(temporary_path, output_file)
            print(f"合并完成：{total} 条 -> {output_file}")
    finally:
        for temporary_path, _, _ in staged_outputs:
            if temporary_path.exists():
                temporary_path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_root", type=Path, default=DEFAULT_ROOT,
                        help="包含 Qwen3-8B 子目录的 deepscaler_adaptive_phases_multi_signal 根目录")
    parser.add_argument("--output_dir", type=Path,
                        help="输出根目录，在其 Qwen3-8B 子目录下生成 12 份带样本范围的文件；默认 input_root")
    parser.add_argument("--check_only", action="store_true", help="仅检查文件及条数，不合并")
    args = parser.parse_args()
    try:
        if args.check_only:
            validate_shards(args.input_root)
        else:
            merge_shards(args.input_root, args.output_dir)
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
