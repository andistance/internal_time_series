"""Original four-input Qwen scorer, with generation/entropy-model forward disabled."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    raise RuntimeError("Use scripts/3_best_of_n_pure_loss.py")
source = ROOT / "scripts/3_best_of_n_via_phases_scores_qwen.py"
exec(compile(source.read_text(encoding="utf8"), str(source), "exec"), globals())


def cached_required(*args, **kwargs):
    raise RuntimeError("Complete existing candidate and entropy caches are required; new generation/entropy forward is disabled")


load_vllm_api = cached_required
load_entropy_model = cached_required
load_entropy_model_single_gpu = cached_required
load_entropy_model_tensor_parallel = cached_required
run_data_parallel_generation = cached_required
run_single_process_generation = cached_required
run_data_parallel_entropy = cached_required
run_single_process_entropy = cached_required
