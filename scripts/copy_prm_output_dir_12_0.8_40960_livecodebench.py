from pathlib import Path
import shutil


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = (
    PROJECT_ROOT
    / "results/eval/best_of_n_prms/Qwen3-8B/livecodebench_v6_12_0.8_40960"
)
SOURCE_FOLDER = (
    "Qwen3-8B_deepscaler5000_"
    "transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_"
    "l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1"
)
TARGET_FOLDERS = [
    "Qwen2.5-Math-PRM-7B_phases",
    "Qwen-2.5-7B-FoVer-PRM-2026_phases",
    "VersaPRM_phases",
    "RLHFlow-PRM-Deepseek-8B_phases",
    "RLHFlow-PRM-Mistral-8B_phases",
    "Math-Shepherd-PRM-7B_phases",
]
CACHE_FILE = ".bon_generation.jsonl"


def main() -> None:
    source = (BASE_DIR / SOURCE_FOLDER / CACHE_FILE).resolve(strict=True)
    if not source.is_file():
        raise FileNotFoundError(f"源文件不存在：{source}")

    destinations = [
        (BASE_DIR / folder / CACHE_FILE).resolve(strict=False)
        for folder in TARGET_FOLDERS
    ]
    existing = [path for path in destinations if path.exists()]
    if existing:
        raise FileExistsError(
            "以下目标文件已存在，不执行任何复制：\n"
            + "\n".join(str(path) for path in existing)
        )

    for destination in destinations:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        print(f"{source} -> {destination}")

    print(
        f"复制完成：向 {len(destinations)} 个 PRM 目录各复制一个 "
        ".bon_generation.jsonl。"
    )


if __name__ == "__main__":
    main()
