"""GPU plans, cache-only execution, result pairing and real CPU scorer loading."""
import contextlib
import copy
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ablation.ablation_4 import run_feature_ablation as runner


def jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")


def metrics(path, long=False, value=.5):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8", newline="") as stream:
        keys = ["n", "aggregation", "accuracy"] if long else ["n"] + [m + "_accuracy" for m in runner.METHODS]
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for n in (1, 2, 4, 8):
            if long:
                writer.writerows(dict(n=n, aggregation=m, accuracy=value) for m in runner.METHODS)
            else:
                writer.writerow(dict(n=n, **{m + "_accuracy": value for m in runner.METHODS}))


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / "tmp", prefix="a4_")
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.args = runner.configuration(["--cache_root", str(root / "cache"), "--eval_root", str(root / "eval"),
            "--train_root", str(root / "train"), "--reference_train_dir", str(root / "reference"),
            "--tasks", "aime", "gpqa_diamond", "calendar"])
        self.inputs = {}
        for task in self.args.tasks:
            request_id = None if task == "aime" else task + ":0"
            self.inputs[task] = [("question", "answer", request_id)]
            generations, entropies = [], []
            for sequence in range(8):
                row = dict(sample_idx=0, sequence_idx=sequence, problem="question", gold_answer="answer",
                    prompt_token_ids=[1], response_token_ids=[2, 3], token_logprobs=[-.2, -.3],
                    full_output="answer", status="ok")
                if request_id:
                    row["request_id"] = request_id
                generations.append(row if request_id is None else dict(request_id=request_id, record=row))
                entropies.append(dict(row, schema_version=1,
                    token_fingerprint=hashlib.sha256(b"[[1],[2,3]]").hexdigest(), token_entropies=[.5, .6]))
            directory = self.args.cache_root / (task + "_12_0.8") / runner.REFERENCE
            generation, entropy = runner.layout(task)
            jsonl(directory / generation, generations)
            jsonl(directory / entropy, entropies)

    def sources(self):
        with patch.object(runner, "expected_inputs", side_effect=lambda root, task: self.inputs[task]):
            return runner.inspect_sources(self.args)

    def test_gpu_plan_and_unchanged_main_flags(self):
        args = runner.configuration([])
        outputs = set()
        for index, feature in enumerate(runner.FEATURES):
            train = runner.train_job(args, feature, {})
            self.assertEqual(train["gpus"], [str(j) for j in range(index * 5, index * 5 + 5)])
            command = train["command"]
            for key, value in dict(d_model="384", max_len="2048", lr="1e-6", batch_size="1", num_folds="5").items():
                self.assertEqual(command[command.index("--" + key) + 1], value)
            self.assertEqual(command[command.index("--fold_gpu_ids") + 1:command.index("--fold_gpu_ids") + 6], list("01234"))
            jobs = runner.evaluation_jobs(args, feature)
            self.assertEqual(len(jobs), 7)
            self.assertEqual([g for job in jobs for g in job["gpus"]], list(map(str, range(32))))
            for job in jobs:
                cmd = job["command"]
                prefix = "bon_" if "--bon_checkpoint_path" in cmd else ""
                self.assertEqual(cmd[cmd.index("--" + prefix + "tensor_parallel_size") + 1], "1")
                self.assertEqual(cmd[cmd.index("--" + prefix + "max_tokens") + 1], "40960")
                self.assertEqual(cmd[cmd.index("--" + prefix + "value_device") + 1], ";".join(str(j) for j in range(len(job["gpus"]))))
                self.assertNotIn(job["output"], outputs)
                outputs.add(job["output"])
                self.assertTrue(Path(cmd[2]).is_file())
                self.assertTrue("--bon_legacy_script_path" in cmd or "--legacy_script_path" in cmd or "3_best_of_n_feature_ablation.py" in cmd[2])

    def test_cache_copy_resume_and_reject_changed_candidates(self):
        sources = self.sources()
        runner.prepare(self.args, sources)
        for feature in self.args.variants:
            for task in self.args.tasks:
                output = runner.eval_directory(self.args, feature, task)
                for name in runner.layout(task):
                    self.assertTrue((output / name).is_file())
                self.assertFalse((output / "summary.jsonl").exists())
        output = runner.eval_directory(self.args, "conf", "aime")
        (output / "summary.jsonl").write_text("keep", encoding="utf8")
        runner.prepare(self.args, sources)
        self.assertEqual((output / "summary.jsonl").read_text(), "keep")
        generation = output / runner.layout("aime")[0]
        rows = [json.loads(line) for line in generation.read_text().splitlines()]
        rows[0]["token_logprobs"][0] = -1.
        jsonl(generation, rows)
        with self.assertRaisesRegex(ValueError, "differ"):
            runner.prepare(self.args, sources)

    def test_incomplete_source_stops_before_writing_outputs(self):
        path = self.args.cache_root / "aime_12_0.8" / runner.REFERENCE / runner.layout("aime")[0]
        jsonl(path, [json.loads(line) for line in path.read_text().splitlines()][:-1])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.sources()
        self.assertFalse(self.args.eval_root.exists())

    def test_changed_entropy_values_are_rejected_on_resume(self):
        sources = self.sources()
        runner.prepare(self.args, sources)
        path = runner.eval_directory(self.args, "conf", "aime") / runner.layout("aime")[1]
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["token_entropies"][0] = .9
        jsonl(path, rows)
        with self.assertRaisesRegex(ValueError, "Entropy values differ"):
            runner.prepare(self.args, sources)

    def test_report_pairs_identical_candidates_and_records_missing_metrics(self):
        sources = self.sources()
        runner.prepare(self.args, sources)
        for feature, directory in [("none", self.args.reference_train_dir)] + [(f, runner.train_directory(self.args, f)) for f in self.args.variants]:
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "metrics.json").write_text(json.dumps(dict(model=dict(input_dim=4 if feature == "none" else 3), test_metrics=dict(rmse=.2))), encoding="utf8")
        for task in self.args.tasks:
            metrics(self.args.cache_root / (task + "_12_0.8") / runner.REFERENCE / "metrics.csv")
            for index, feature in enumerate(self.args.variants):
                metrics(runner.eval_directory(self.args, feature, task) / "metrics.csv", long=bool(index % 2), value=.4)
        runner.report(self.args, sources)
        directory = self.args.eval_root / "feature_ablation_comparison"
        with (directory / "accuracy_comparison.csv").open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 3 * 4 * 16)
        self.assertAlmostEqual(float(rows[0]["ablated_minus_full_percentage_points"]), -10.)
        (runner.eval_directory(self.args, "conf", "aime") / "metrics.csv").unlink()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            runner.report(self.args, sources)
        self.assertFalse(json.loads((directory / "status.json").read_text())["complete"])


class RuntimeTests(unittest.TestCase):
    def test_actual_evaluation_parsers_accept_all_seven_commands(self):
        import argparse
        import importlib
        from ablation.ablation_4 import runtime
        from GPQA.baselines import run_transformer_bon as gpqa
        from BBH import run_transformer_bon as bbh
        args = runner.configuration([])
        class Parsed(Exception):
            pass
        original = argparse.ArgumentParser.parse_args
        def parse_and_stop(parser, *positional, **keywords):
            original(parser, *positional, **keywords)
            raise Parsed()
        for job in runner.evaluation_jobs(args, "conf"):
            command = job["command"][3:]
            if job["name"] in ("aime", "math"):
                with patch.object(sys, "argv", ["math"] + command):
                    parsed = runtime.parse_args()
                self.assertEqual(parsed.tensor_parallel_size, 1)
            elif job["name"] == "gpqa_diamond":
                # Parser coverage must also work in a source-only checkout.
                with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as folder:
                    dataset = Path(folder) / "gpqa.json"
                    dataset.write_text("[]", encoding="utf8")
                    command[command.index("--local_dataset_path") + 1] = str(dataset)
                    gpqa.parse_args(command)
            elif job["name"] in ("calendar", "meeting"):
                module = importlib.import_module("NaturalPlan.bon_runner_" + job["name"])
                with patch.object(argparse.ArgumentParser, "parse_args", parse_and_stop), self.assertRaises(Parsed):
                    module.run_bon(job["name"], "unused.json", command)
            else:
                bbh.parse_args(command)

    def test_real_training_checkpoints_and_shared_service_score_three_channels(self):
        import numpy as np
        import torch
        from ablation.ablation_4 import runtime
        from scripts.transformer_bon.engine import BestOfNConfig, BestOfNService
        from scripts.transformer_bon.models import BestOfNRequest
        from scripts.transformer_bon.value_features import build_value_features
        torch.set_num_threads(1)
        prepared = dict(status="ok", sequence_idx=0, full_output="answer", num_steps=4,
            num_generated_tokens=40, step_avg_confidences=[.8, .7, .6, .9], phase_ranges=[[1, 2], [3, 4]],
            steps=[dict(step="test step", token_avg_confidence=c, first_token_index=j * 10)
                   for j, c in enumerate([.8, .7, .6, .9])])
        for feature in runner.FEATURES:
            path = runner.HERE / ("1_train_transformer_without_" + feature + ".py")
            spec = importlib.util.spec_from_file_location("ablation4_pipeline_train_" + feature, path)
            trainer = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = trainer
            spec.loader.exec_module(trainer)
            with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as directory:
                directory = Path(directory)
                model = trainer.SmallTransformerEncoderValueModel(d_model=8, nhead=2, num_layers=1,
                    dim_feedforward=16, dropout=0., max_len=32, transformer_type="causal").eval()
                torch.save(model.state_dict(), directory / "best_model.pt")
                names = [name for name in runner.FEATURES if name != feature]
                metadata = dict(model=dict(input_dim=3, d_model=8, nhead=2, num_layers=1,
                    dim_feedforward=16, dropout=0., max_len=32), normalization=dict(mean=[.1]*3, std=[.7]*3, feature_names=names))
                (directory / "metrics.json").write_text(json.dumps(metadata), encoding="utf8")
                config = BestOfNConfig(model_path="not-loaded", checkpoint_path=str(directory / "best_model.pt"),
                    training_metrics_json=str(directory / "metrics.json"), n=1, transformer_type="causal",
                    value_device="cpu", enable_thinking=True, legacy_script_path=str(runner.HERE / "runtime.py"))
                args = config.legacy_args()
                loaded, normalizer, _, _ = runtime.load_value_components(args)
                full = build_value_features(runtime, prepared, "causal")
                keep = [runner.FEATURES.index(name) for name in names]
                expected = ((full[:, keep] - np.array([.1]*3, dtype=np.float32)) / np.array([.7]*3, dtype=np.float32)).astype(np.float32)
                np.testing.assert_array_equal(normalizer.transform_one(full), expected)
                tensor = torch.from_numpy(expected).unsqueeze(0)
                mask = torch.ones(1, 4, dtype=torch.bool)
                with torch.inference_mode():
                    torch.testing.assert_close(loaded(tensor, mask), model(tensor, mask), rtol=0, atol=0)
                service = BestOfNService(config)
                try:
                    request = BestOfNRequest(request_id="r0", sample_id="0", task_text="question", raw_prompt="question")
                    result = service._score(runtime, request, [copy.deepcopy(prepared)], args)
                    self.assertEqual(len(result), 1)
                    self.assertEqual(len(result[0].summary_record["phase_scores"]), 2)
                    self.assertTrue(result[0].summary_record["valid_for_selection"])
                finally:
                    service.close()
        with self.assertRaisesRegex(RuntimeError, "disabled"):
            runtime.load_vllm_api()
        with self.assertRaisesRegex(RuntimeError, "disabled"):
            runtime.load_entropy_model(None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
