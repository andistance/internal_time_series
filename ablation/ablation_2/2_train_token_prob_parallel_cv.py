"""Five independent single-GPU folds, then the original single-GPU refit."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if __name__ == "__main__" and "--cv_worker" in sys.argv:
    from ablation.ablation_2.parallel_cv import worker
    worker(sys.argv[sys.argv.index("--cv_worker") + 1])
else:
    import argparse
    from ablation.ablation_2.training import initialize
    from ablation.ablation_2.parallel_cv import install
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--cv_gpus", default="0,1,2,3,4")
    options, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]
    initialize(globals(), "regression")
    HYBRID_ABSOLUTE_WEIGHT = 0.8
    HYBRID_PAIRWISE_WEIGHT = 0.2
    PAIRWISE_TEMPERATURE = 0.2
    HYBRID_TRAJECTORY_MEAN_WEIGHT = HYBRID_CENTERED_WEIGHT = HYBRID_DELTA_WEIGHT = 0.0
    install(globals(), options.cv_gpus.split(","))
    if __name__ == "__main__":
        main()
