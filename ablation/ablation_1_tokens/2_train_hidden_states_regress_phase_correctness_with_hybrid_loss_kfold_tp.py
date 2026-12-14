"""Hidden-token regression with optional concurrent folds, including shared GPUs."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if __name__ == "__main__" and "--cv_worker" in sys.argv:
    from ablation.ablation_1_tokens.parallel_cv import run_worker

    run_worker(sys.argv[sys.argv.index("--cv_worker") + 1])
else:
    from ablation.ablation_1_tokens.training import initialize

    initialize(globals(), "regression", "hidden_states", parallel_folds=True)
    if __name__ == "__main__":
        main()
