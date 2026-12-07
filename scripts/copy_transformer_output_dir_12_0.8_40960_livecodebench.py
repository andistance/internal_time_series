from pathlib import Path
import shutil


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_ROOT = PROJECT_ROOT / "results/eval/best_of_n_prms/Qwen3-8B"
MODEL_DIR = (
    "Qwen3-8B_deepscaler5000_"
    "transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_"
    "l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1"
)
CACHE_FILE = ".bon_generation.jsonl"

SOURCE = RESULT_ROOT / "livecodebench_v6" / MODEL_DIR / CACHE_FILE
DESTINATION = (
    RESULT_ROOT / "livecodebench_v6_12_0.8_40960" / MODEL_DIR / CACHE_FILE
)


def main() -> None:
    source = SOURCE.resolve(strict=True)
    if not source.is_file():
        raise FileNotFoundError(f"源文件不存在：{source}")
    destination = DESTINATION.resolve(strict=False)
    if destination.exists():
        raise FileExistsError(f"目标文件已存在：{destination}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    print(f"{source} -> {destination}")
    print("复制完成：仅复制了 .bon_generation.jsonl。")


if __name__ == "__main__":
    main()
