"""Entropy-input scalar binary classifier: 0.8 BCE + 0.2 pairwise ranking.

Reuses the existing hard-label training pipeline and its unchanged CLI. The
entropy JSONL stores step mean entropy in token_avg_confidence. Run on the
server with the prepared, unpruned entropy input; no new rollout is needed.
"""
from importlib import import_module
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TRAINING_MODULE = (
    "scripts.1_train_transformer_predict_hard_phase_correctness_on_multi_dim_multi_source_"
    "trajectories_with_hybrid_loss_kford_scalar_value_head"
)
HYBRID_BCE_WEIGHT = 0.8
HYBRID_PAIRWISE_WEIGHT = 0.2


def main():
    training = import_module(TRAINING_MODULE)
    original = training.HYBRID_BCE_WEIGHT, training.HYBRID_PAIRWISE_WEIGHT
    training.HYBRID_BCE_WEIGHT = HYBRID_BCE_WEIGHT
    training.HYBRID_PAIRWISE_WEIGHT = HYBRID_PAIRWISE_WEIGHT
    try:
        return training.main()
    finally:
        training.HYBRID_BCE_WEIGHT, training.HYBRID_PAIRWISE_WEIGHT = original


if __name__ == "__main__":
    main()
