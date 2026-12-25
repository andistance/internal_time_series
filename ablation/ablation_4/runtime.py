"""Original Qwen phase scorer with metadata-driven three-column inputs.

The canonical evaluator is executed in this module's namespace so its original
functions use the normalizer/model factories below, including in GPU workers
that reload this file through --legacy_script_path. Dataset grading, phase
construction, aggregation, candidate ordering and output formats are unchanged.
Only existing candidate and entropy caches are allowed in this experiment.
"""
from pathlib import Path
import sys

_PROJECT = Path(__file__).resolve().parents[2]
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))
_SOURCE = _PROJECT / "scripts/3_best_of_n_via_phases_scores_qwen.py"
if __name__ == "__main__":
    raise RuntimeError("Use 3_best_of_n_feature_ablation.py, not runtime.py directly")
exec(compile(_SOURCE.read_text(encoding="utf-8"), str(_SOURCE), "exec"), globals())

_ALL_FEATURE_NAMES = ("conf", "local_conf_std", "local_conf_slope", "normalized_position")
_OriginalNormalizer = FeatureNormalizer
_original_build_model = build_model_from_metadata


class FeatureNormalizer(_OriginalNormalizer):
    @classmethod
    def from_dict(cls, data):
        names = data.get("feature_names")
        if (not isinstance(names, list) or len(names) != 3
                or names != [name for name in _ALL_FEATURE_NAMES if name in names]):
            raise ValueError("Expected three retained feature names in their original order")
        normalizer = cls()
        normalizer.feature_names = names.copy()
        normalizer.indices = [_ALL_FEATURE_NAMES.index(name) for name in names]
        normalizer.mean = np.asarray(data.get("mean"), dtype=np.float32)
        normalizer.std = np.asarray(data.get("std"), dtype=np.float32)
        if (normalizer.mean.shape != (3,) or normalizer.std.shape != (3,)
                or not np.isfinite(normalizer.mean).all() or not np.isfinite(normalizer.std).all()):
            raise ValueError("Expected three finite normalization means and standard deviations")
        normalizer.std = np.where(normalizer.std < 1e-8, 1.0, normalizer.std)
        return normalizer

    def transform_one(self, x):
        if x.ndim != 2 or x.shape[1] != 4:
            raise ValueError("Expected the canonical four features before selecting retained columns")
        return super().transform_one(x[:, self.indices])

    def to_dict(self):
        return dict(mean=self.mean.tolist(), std=self.std.tolist(), feature_names=self.feature_names.copy())


def build_model_from_metadata(source_metrics, transformer_type, device):
    metadata = source_metrics.get("model", {})
    if metadata.get("input_dim") != 3:
        raise ValueError("Feature-ablation inference requires input_dim=3")
    # Reuse the original defaults/configuration extraction and model factory;
    # only bypass its original four-input-only guard, then restore input shape.
    compatible = dict(source_metrics, model=dict(metadata, input_dim=4))
    model, config = _original_build_model(compatible, transformer_type, device)
    model.input_proj = nn.Linear(3, config["d_model"]).to(device)
    config["input_dim"] = 3
    return model, config


def _cached_data_required(*args, **kwargs):
    raise RuntimeError("Ablation 4 requires complete existing candidate/entropy caches; generation and entropy-model forward are disabled")


load_vllm_api = _cached_data_required
load_entropy_model = _cached_data_required
load_entropy_model_single_gpu = _cached_data_required
load_entropy_model_tensor_parallel = _cached_data_required
run_data_parallel_generation = _cached_data_required
run_single_process_generation = _cached_data_required
run_data_parallel_entropy = _cached_data_required
run_single_process_entropy = _cached_data_required
