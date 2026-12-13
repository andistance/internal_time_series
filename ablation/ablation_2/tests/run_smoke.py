"""Reproduce tiny CV/refit/checkpoint tests for all three token training heads."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = ROOT / "ablation/ablation_2"


def main():
    jobs = [
        ("regression", "prob", "2_train_transformer_token_regress_phase_correctness_with_hybrid_loss_kfold_tp.py"),
        ("scalar", "entropy", "2_train_transformer_token_predict_hard_phase_correctness_scalar_value_head.py"),
        ("binary", "logit", "2_train_transformer_token_predict_hard_phase_correctness_binary_classification_head.py"),
    ]
    for task, signal, script in jobs:
        command = [sys.executable, str(EXPERIMENT / script), "--input_file",
            str(EXPERIMENT / "tests/fixtures" / f"{signal}.jsonl"), "--output_dir",
            str(ROOT / "tmp/ablation2_smoke" / task), "--d_model", "8", "--nhead", "2",
            "--num_layers", "1", "--dim_feedforward", "16", "--dropout", "0", "--max_len", "32",
            "--max_epochs", "1", "--patience", "1", "--batch_size", "4", "--permutation_repeats", "1",
            "--transformer_type", "causal", "--use_group_kfold", "--num_folds", "2"]
        subprocess.run(command, cwd=ROOT, check=True)
    subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "ablation/ablation_2/tests", "-v"],
                   cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
