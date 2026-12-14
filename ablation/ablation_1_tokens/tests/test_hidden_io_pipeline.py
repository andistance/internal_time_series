"""Native-byte compatibility, bounded I/O and cross-stage GPU coordination."""
from __future__ import annotations

import copy
import gzip
import importlib
import json
from pathlib import Path
import tempfile
import threading
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from ablation.ablation_1_tokens import storage, gpu_leases
from ablation.ablation_1_tokens import run_information_32gpu as runner

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "tmp/ablation1_smoke"


def legacy_bits(raw, itemsize, inverse=False):
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))
    count = len(raw) // itemsize
    shaped = bits.reshape(itemsize * 8, count).T if inverse else bits.reshape(count, itemsize * 8).T
    return np.packbits(shaped.ravel()).tobytes()


class HiddenIOTests(unittest.TestCase):
    def test_bitshuffle_matches_legacy_bytes_in_both_directions(self):
        rng = np.random.default_rng(8)
        for itemsize in (2, 4, 8):
            for count in (1, 7, 8, 9, 40, 85, 136, 4096):
                raw = rng.integers(0, 256, count * itemsize, dtype=np.uint8).tobytes()
                expected = legacy_bits(raw, itemsize)
                self.assertEqual(storage.transform(raw, itemsize, 1, "bitshuffle"), expected)
                self.assertEqual(storage.transform(expected, itemsize, 1, "bitshuffle", True), raw)

    def test_parallel_compression_preserves_descriptors_and_native_bits(self):
        for dtype in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            tensor = torch.randn(19, 8).to(dtype)
            tensor[0, :4] = torch.tensor([float("nan"), float("inf"), -0., -float("inf")], dtype=dtype)
            with tempfile.TemporaryDirectory() as directory:
                descriptors = []
                for workers in (1, 2):
                    folder = Path(directory) / str(workers)
                    writer = storage.Writer(folder, chunk_bytes=128, shard_bytes=700, compression_workers=workers)
                    descriptor = writer.append(tensor)
                    writer.close()
                    descriptors.append(descriptor)
                    restored = storage.read(folder, descriptor)
                    self.assertTrue(torch.equal(restored.view(torch.uint8), tensor.view(torch.uint8)))
                self.assertEqual(descriptors[0], descriptors[1])

    def test_nested_index_and_direct_strided_output_buffer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tensor = torch.randn(25, 8).bfloat16()
            writer = storage.Writer(root / "shard0", chunk_bytes=64)
            descriptor = writer.append(tensor)
            writer.close()
            for chunk in descriptor["chunks"]:
                chunk["file"] = "shard0/" + chunk["file"]
            array = np.full((25, 9), -9., dtype=np.float32)
            out = torch.from_numpy(array[:, :-1])
            restored = storage.read(root, descriptor, float32=True, out=out)
            self.assertIs(restored, out)
            torch.testing.assert_close(restored, tensor.float(), rtol=0, atol=0)
            np.testing.assert_array_equal(array[:, -1], -9.)
            invalid = copy.deepcopy(descriptor)
            invalid["chunks"][0]["file"] = "../outside.hsc"
            with self.assertRaisesRegex(ValueError, "Invalid shard path"):
                storage.read(root, invalid)

    def test_writer_overlaps_the_next_forward_and_commits_complete_rows(self):
        if not (WORK / "backbone/config.json").is_file():
            self.skipTest("Run the existing offline fixture setup")
        forward = importlib.import_module("ablation.ablation_1_tokens.1_forward_token_hidden_states")
        from ablation.ablation_1_tokens import representations
        io_started, next_forward = threading.Event(), threading.Event()
        original_append = storage.Writer.append
        calls = []

        class Extractor:
            def __init__(self, *args):
                pass

            def __call__(self, prompt, response):
                calls.append(len(response))
                if len(calls) == 2:
                    if not io_started.wait(timeout=5):
                        raise AssertionError("Save worker did not start")
                    next_forward.set()
                return torch.ones(len(response), 8, dtype=torch.bfloat16)

            def close(self):
                pass

        def append(writer, hidden):
            if not io_started.is_set():
                io_started.set()
                if not next_forward.wait(timeout=5):
                    raise AssertionError("Compression blocked the next forward")
            return original_append(writer, hidden)

        with tempfile.TemporaryDirectory() as directory:
            args = dict(model_path=str(WORK / "backbone"), dtype="bfloat16", trust_remote_code=False,
                        output_dir=directory, resume=False, chunk_mib=2, shard_mib=1024, compression="balanced",
                        compression_workers=2, summary_jsonl=str(WORK / "summary.jsonl"),
                        step_jsonl=str(WORK / "steps_labeled.jsonl"), limit=3, workers=1,
                        enable_thinking=True, prompt_format="qwen")
            with patch.object(representations, "Extractor", Extractor), patch.object(storage.Writer, "append", append), \
                    patch.dict("os.environ"):
                forward.worker(0, "0", args)
            rows = [json.loads(line) for line in (Path(directory) / "samples_worker0.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["source_row"] for row in rows], [0, 1, 2])
            for row in rows:
                self.assertTrue(torch.equal(storage.read(directory, row["hidden"]), torch.ones(4, 8, dtype=torch.bfloat16)))

    def test_resume_partitions_can_use_a_smaller_gpu_pool(self):
        forward = importlib.import_module("ablation.ablation_1_tokens.1_forward_token_hidden_states")
        started = []

        class Process:
            exitcode = None

            def __init__(self, target, args):
                self.args = args

            def start(self):
                started.append(self.args[:2])

            def join(self, timeout=None):
                self.exitcode = 0

        forward.run_workers(SimpleNamespace(Process=Process), ["7"], SimpleNamespace(workers=3))
        self.assertEqual(started, [(0, "7"), (1, "7"), (2, "7")])

    def test_input_offsets_skip_other_workers_and_resume_completed_rows(self):
        forward = importlib.import_module("ablation.ablation_1_tokens.1_forward_token_hidden_states")
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ("summary.jsonl", "steps.jsonl")]
            for path in paths:
                path.write_text("\n".join(json.dumps(dict(sample_idx=index)) for index in range(9)) + "\n", encoding="utf-8")
            args = SimpleNamespace(summary_jsonl=paths[0], step_jsonl=paths[1], limit=None, workers=3)
            rows = list(forward.paired_rows(args, rank=1, done=1))
            self.assertEqual([index for index, _ in rows], [4, 7])
            self.assertEqual([pair[0]["sample_idx"] for _, pair in rows], [4, 7])
            compressed = paths[0].with_suffix(".jsonl.gz")
            with gzip.open(compressed, "wb") as handle:
                handle.write(paths[0].read_bytes())
            args.summary_jsonl = compressed
            self.assertEqual([index for index, _ in forward.paired_rows(args, rank=1, done=1)], [4, 7])

    def test_gpu_leases_and_training_reservation(self):
        with tempfile.TemporaryDirectory() as directory:
            lease = gpu_leases.acquire(directory, ["5", "6"])
            self.assertIsNotNone(lease)
            self.assertIsNone(gpu_leases.acquire(directory, ["6"]))
            args = SimpleNamespace(pipeline_dir=Path(directory), gpu_ids=["5", "7"], reserved_gpu_ids=["5"])
            physical, other = runner.launch_lease(args, dict(dynamic_gpu=True), set())
            self.assertEqual(physical, ["7"])
            gpu_leases.release(other)
            gpu_leases.release(lease)
            (Path(directory) / "hidden_trained.ready").write_text("{}")
            physical, other = runner.launch_lease(args, dict(dynamic_gpu=True), set())
            self.assertEqual(physical, ["5"])
            gpu_leases.release(other)

    def test_dynamic_evaluation_waits_for_external_completion_and_uses_a_free_gpu(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            marker, output = root / "text_done.json", root / "observed.json"
            native = root / "worker_job.json"
            native.write_text(json.dumps(dict(command=["entry", "--gpus", "5"])), encoding="utf-8")
            held = gpu_leases.acquire(root, ["7"])
            args = SimpleNamespace(pipeline_dir=root, gpu_ids=["5", "7"], reserved_gpu_ids=["5"])
            script = ("import os,json;from pathlib import Path;"
                      f"p=json.loads(Path({str(native)!r}).read_text());"
                      f"Path({str(output)!r}).write_text(json.dumps([os.environ['CUDA_VISIBLE_DEVICES'],p['command'][-1]]))")
            job = dict(name="hidden", dataset="aime", output=root, gpus=["5"], dynamic_gpu=True,
                       native_job_path=native, wait_files=[marker], done_file=root / "complete.json",
                       command=[sys.executable, "-c", script])
            def ready():
                marker.write_text("{}")
                gpu_leases.release(held)
            timer = threading.Timer(.1, ready)
            timer.start()
            try:
                runner.run_jobs(args, [job], root)
            finally:
                timer.join()
            self.assertEqual(json.loads(output.read_text()), ["7", "7"])
            self.assertTrue((root / "complete.json").is_file())

    def test_shared_inputs_are_announced_before_text_scoring(self):
        from ablation.ablation_1_tokens import run_information_partition as partition
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "ready.json"
            def original(value):
                self.assertTrue(marker.is_file())
                return value
            runtime = SimpleNamespace(score_prepared_candidates=original)
            partition.publish_inputs_before_scoring(dict(ready_file=str(marker), output=directory), runtime)
            self.assertEqual(runtime.score_prepared_candidates("scored"), "scored")


if __name__ == "__main__":
    unittest.main()
