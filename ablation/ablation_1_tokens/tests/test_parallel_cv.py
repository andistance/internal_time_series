"""Fold placement and subprocess parity for lazy token representations."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from ablation.ablation_1_tokens import parallel_cv

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "tmp/ablation1_smoke"
BASE = ROOT / "ablation/ablation_1_tokens"


class ParallelFoldTests(unittest.TestCase):
    def test_repeated_visible_gpu_ids_and_invalid_assignments(self):
        args = SimpleNamespace(use_group_kfold=True, num_folds=3)
        with patch.object(torch.cuda, "is_available", return_value=True), \
                patch.object(torch.cuda, "device_count", return_value=2):
            parallel_cv.validate_fold_gpu_ids(args, [0, 0, 1])
            parallel_cv.validate_fold_gpu_ids(args, [1, 1, 1])
            for ids in ([0, 1], [0, -1, 1], [0, 1, 2]):
                with self.assertRaises(ValueError):
                    parallel_cv.validate_fold_gpu_ids(args, ids)
            with self.assertRaises(ValueError):
                parallel_cv.validate_fold_gpu_ids(SimpleNamespace(use_group_kfold=False), [0])
        with patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(ValueError, "requires CUDA"):
                parallel_cv.validate_fold_gpu_ids(args, [0, 0, 0])

    def test_failed_fold_stops_other_workers_and_keeps_visible_mapping(self):
        class Splits:
            def __init__(self, sequences):
                self.sequences = sequences

            def split(self, X=None, groups=None):
                return iter([([1], [0]), ([0], [1])])

        class Process:
            def __init__(self, failed):
                self.failed, self.returncode = failed, None
                self.pid = 100 + int(failed)
                self.terminated = False

            def poll(self):
                return self.returncode

            def wait(self, timeout=None):
                if self.failed:
                    self.returncode = 1
                elif self.returncode is None:
                    raise subprocess.TimeoutExpired("worker", timeout)
                return self.returncode

            def terminate(self):
                self.terminated, self.returncode = True, -15

        processes = [Process(True), Process(False)]
        g = dict(SourceGroupKFold=Splits, resolve_gpu_groups=lambda args: None,
                 train_model_with_validation=lambda **kwargs: None,
                 evaluate=lambda *args: None)
        parallel_cv.install(g, [0, 0], "hidden_states", {})
        list(g["SourceGroupKFold"]([{"sample_uid": "a"}, {"sample_uid": "b"}]).split())
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "6,7"}), \
                patch.object(subprocess, "Popen", side_effect=processes) as start:
            args = SimpleNamespace(output_dir=directory, random_state=42)
            with self.assertRaisesRegex(RuntimeError, "Fold 1 failed"):
                g["train_model_with_validation"](
                    args=args, device=torch.device("cpu"), log_prefix="Fold 1 ",
                )
            self.assertEqual(start.call_count, 2)
            self.assertTrue(processes[1].terminated)
            for call in start.call_args_list:
                self.assertEqual(call.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "6,7")

    def test_parallel_training_matches_sequential_for_both_signals(self):
        if not (WORK / "hidden_native/samples.jsonl").exists():
            self.skipTest("Run tests/run_smoke.py to prepare the offline backbone and inputs")
        env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
        with tempfile.TemporaryDirectory(dir=ROOT / "tmp", prefix="representation_parallel_") as directory:
            for signal in ("text", "hidden_states"):
                outputs = []
                for parallel in (False, True):
                    output = Path(directory) / f"{signal}_{parallel}"
                    command = [sys.executable, str(Path(__file__).resolve()), "--cpu_training", signal,
                               "--input_file", str(WORK / "steps_labeled.jsonl" if signal == "text"
                                                   else WORK / "hidden_native/samples.jsonl"),
                               "--output_dir", str(output), "--d_model", "8", "--nhead", "2",
                               "--num_layers", "1", "--dim_feedforward", "16", "--max_len", "256",
                               "--max_epochs", "2", "--patience", "2", "--batch_size", "4",
                               "--permutation_repeats", "1", "--dropout", "0.1", "--use_group_kfold",
                               "--num_folds", "2", "--transformer_type", "causal"]
                    if signal == "text":
                        command += ["--representation_model_path", str(WORK / "backbone")]
                    if parallel:
                        command += ["--fold_gpu_ids", "0", "0", "--num_workers", "1"]
                    completed = subprocess.run(command, cwd=ROOT, env=env, capture_output=True,
                                               text=True, encoding="utf-8", errors="replace", timeout=240)
                    worker_logs = "\n".join(
                        path.read_text(encoding="utf-8", errors="replace")[-2000:]
                        for path in output.glob("fold_*/parallel_train.log")
                    ) if completed.returncode else ""
                    self.assertEqual(completed.returncode, 0,
                                     completed.stdout[-3000:] + completed.stderr[-3000:] + worker_logs)
                    outputs.append(output)
                    if parallel:
                        self.assertEqual(completed.stdout.count("Started fold "), 2)
                        jobs = [json.loads((output / f"fold_{fold}/parallel_job.json").read_text(encoding="utf-8"))
                                for fold in (1, 2)]
                        self.assertEqual([job["gpu_id"] for job in jobs], [0, 0])
                for relative in ("best_model.pt", "fold_1/best_model.pt", "fold_2/best_model.pt"):
                    expected = torch.load(outputs[0] / relative, map_location="cpu", weights_only=True)
                    actual = torch.load(outputs[1] / relative, map_location="cpu", weights_only=True)
                    self.assertEqual(expected.keys(), actual.keys())
                    for key in expected:
                        torch.testing.assert_close(actual[key], expected[key], atol=1e-7, rtol=1e-6)
                for name in ("cross_validation_predictions.csv", "test_predictions.csv"):
                    expected = pd.read_csv(outputs[0] / name)
                    actual = pd.read_csv(outputs[1] / name)
                    self.assertEqual(list(actual.columns), list(expected.columns))
                    np.testing.assert_allclose(actual["y_pred"], expected["y_pred"], atol=1e-7, rtol=1e-6)
                    np.testing.assert_array_equal(actual["sample_idx"], expected["sample_idx"])
                    np.testing.assert_array_equal(actual["token_index"], expected["token_index"])
                expected = json.loads((outputs[0] / "metrics.json").read_text(encoding="utf-8"))
                actual = json.loads((outputs[1] / "metrics.json").read_text(encoding="utf-8"))
                self.assertEqual(actual["training"]["best_epoch"], expected["training"]["best_epoch"])


if __name__ == "__main__" and "--cpu_training" in sys.argv:
    # Exercise the real parent and worker entry points on CPU. Only the
    # public CUDA availability validation is bypassed in this test harness.
    import runpy

    signal = sys.argv[sys.argv.index("--cpu_training") + 1]
    entry = BASE / f"2_train_{signal}_regress_phase_correctness_with_hybrid_loss_kfold_tp.py"
    sys.argv = [str(entry), *sys.argv[3:]]
    with patch.object(parallel_cv, "validate_fold_gpu_ids"):
        runpy.run_path(str(entry), run_name="__main__")
elif __name__ == "__main__":
    unittest.main()
