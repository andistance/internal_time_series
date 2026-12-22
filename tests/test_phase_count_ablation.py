"""CPU/stdlib checks for the phase-count experiment controller (no GPU jobs)."""
import contextlib
import csv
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
SPEC = importlib.util.spec_from_file_location("phase_count_ablation_runner", ROOT / "scripts/run_phase_count_ablation.py")
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")


def complete_metrics(directory, long_format=False):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        if long_format:
            writer = csv.DictWriter(stream, fieldnames=["n", "aggregation", "accuracy"])
            writer.writeheader()
            writer.writerows(dict(n=n, aggregation=m, accuracy=0.5) for n in (1, 2, 4, 8) for m in runner.METHODS)
        else:
            writer = csv.DictWriter(stream, fieldnames=["n"] + [m + "_accuracy" for m in runner.METHODS])
            writer.writeheader()
            for n in (1, 2, 4, 8):
                writer.writerow(dict(n=n, **{m + "_accuracy": 0.5 for m in runner.METHODS}))


class PhaseCountTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="phase_count_test_", dir=ROOT / "tmp")
        self.addCleanup(self.temp.cleanup)
        self.project = Path(self.temp.name)
        self.args = runner.parse_args(["--project-root", str(self.project), "--segments", "4", "8",
                                       "--tasks", "aime", "gpqa_diamond", "calendar", "--gpus", "0,1",
                                       "--source-root", str(self.project / "c"), "--source-folder", "s",
                                       "--output-root", str(self.project / "o"), "--train-dir", str(self.project / "t")])
        data = self.project / "deepscaler/data/test"
        data.mkdir(parents=True)
        (data / "aime.json").write_text(json.dumps([dict(problem="Question", answer="4")]), encoding="utf-8")
        (data / "gpqa_diamond.json").write_text(json.dumps([dict(question="Question", answer="A")]), encoding="utf-8")
        (data / "calendar.json").write_text(json.dumps({"calendar_example": dict(prompt_0shot="Question", golden_plan="plan")}), encoding="utf-8")
        for task in self.args.tasks:
            inputs = runner.expected_inputs(self.project, task)
            problem, answer, request_id = inputs[0]
            generation, entropy = [], []
            for sequence in range(8):
                row = dict(status="ok", sample_idx=0, sequence_idx=sequence, problem=problem,
                           gold_answer=answer, prompt_token_ids=[1], response_token_ids=[2, 3],
                           token_logprobs=[-0.2, -0.3], full_output="Answer")
                if request_id:
                    row["request_id"] = request_id
                generation.append(row if task == "aime" else dict(request_id=request_id, sequence_idx=sequence, record=row))
                entropy.append(dict(row, schema_version=1,
                                    token_fingerprint=runner.digest([[1], [2, 3]]), token_entropies=[0.5, 0.6]))
            directory = self.args.source_root / (task + "_12_0.8") / self.args.source_folder
            gen_name, ent_name = runner.layout(task)
            write_jsonl(directory / gen_name, generation)
            write_jsonl(directory / ent_name, entropy)
            (directory / "old_metrics.json").write_text("{}", encoding="utf-8")
            (directory / ".bon_prepared.jsonl").write_text("old phases", encoding="utf-8")

    def sources(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return runner.inspect_sources(self.args)

    def test_grid_uses_requested_tasks_same_checkpoint_and_unique_outputs(self):
        args = runner.parse_args([])
        outputs = set()
        self.assertEqual(args.segments, [4, 8, 16, 20])
        self.assertEqual(len(list(runner.cached_targets(args))), 148)
        for count in args.segments:
            for task in args.tasks:
                for prm in (None,) + runner.PRMS:
                    cmd = runner.command(args, task, count, prm)
                    flag = "--bon_output_dir" if "--bon_output_dir" in cmd else "--output_dir"
                    out = cmd[cmd.index(flag) + 1]
                    self.assertNotIn(out, outputs); outputs.add(out)
                    self.assertIn(f"{task}_{count}_0.8_40960", out)
                    self.assertTrue(Path(cmd[1]).is_file())
                    if prm is None:
                        flag = "--bon_checkpoint_path" if "--bon_checkpoint_path" in cmd else "--checkpoint_path"
                        self.assertEqual(cmd[cmd.index(flag) + 1], str(args.train_dir / "best_model.pt"))
                        self.assertIn("12_0.8_8192", cmd[cmd.index(flag) + 1])
                    if task in ("aime", "math") and prm:
                        self.assertIn(str(runner.output_dir(args, task, count) / "steps.jsonl"), cmd)
                    else:
                        prefix = "--bon_" if "--bon_num_segments" in cmd else "--"
                        self.assertEqual(cmd[cmd.index(prefix + "num_segments") + 1], str(count))
                        self.assertEqual(cmd[cmd.index(prefix + "entropy_threshold") + 1], "0.8")
        self.assertEqual(len(outputs), 196)

    def test_all_source_layouts_are_checked_and_only_phase_independent_files_copied(self):
        sources = self.sources()
        with contextlib.redirect_stdout(io.StringIO()):
            runner.prepare(self.args, sources)
        for task, count, prm in runner.cached_targets(self.args):
            directory = runner.output_dir(self.args, task, count, prm)
            for name in runner.layout(task):
                self.assertTrue((directory / name).is_file())
            self.assertFalse((directory / ".bon_prepared.jsonl").exists())
            self.assertFalse((directory / "old_metrics.json").exists())
        original = self.args.source_root / "aime_12_0.8" / self.args.source_folder / runner.layout("aime")[0]
        copy = runner.output_dir(self.args, "aime", 4) / runner.layout("aime")[0]
        self.assertNotEqual(original.stat().st_ino, copy.stat().st_ino)

    def test_incomplete_sources_fail_before_any_output_is_written(self):
        path = self.args.source_root / "aime_12_0.8" / self.args.source_folder / runner.layout("aime")[0]
        rows = list(runner.jsonl(path))
        write_jsonl(path, rows[:-1])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.sources()
        self.assertFalse(self.args.output_root.exists())

    def test_mismatched_entropy_and_changed_dataset_are_rejected(self):
        path = self.args.source_root / "aime_12_0.8" / self.args.source_folder / runner.layout("aime")[1]
        rows = list(runner.jsonl(path)); rows[0]["token_entropies"].pop()
        write_jsonl(path, rows)
        with self.assertRaisesRegex(ValueError, "Entropy"):
            self.sources()
        generation = self.args.source_root / "aime_12_0.8" / self.args.source_folder / runner.layout("aime")[0]
        with self.assertRaisesRegex(ValueError, "identity"):
            runner.inspect_generation(generation, [("Different question", "4", None)])

    def test_wrong_generation_layout_cannot_silently_trigger_regeneration(self):
        path = self.args.source_root / "gpqa_diamond_12_0.8" / self.args.source_folder / runner.layout("gpqa_diamond")[0]
        rows = list(runner.jsonl(path))
        write_jsonl(path, rows)
        with self.assertRaisesRegex(ValueError, "layout"):
            self.sources()

    def test_resume_keeps_scores_and_rejects_changed_source(self):
        sources = self.sources()
        with contextlib.redirect_stdout(io.StringIO()):
            runner.prepare(self.args, sources)
            directory = runner.output_dir(self.args, "aime", 4)
            scores = directory / "summary.jsonl"
            scores.write_text("keep", encoding="utf-8")
            runner.prepare(self.args, sources)
        self.assertEqual(scores.read_text(encoding="utf-8"), "keep")
        sources["aime"]["generation_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "changed"):
            runner.prepare(self.args, sources)

    def test_unknown_target_or_tampered_rollout_is_rejected(self):
        sources = self.sources()
        directory = runner.output_dir(self.args, "aime", 4)
        directory.mkdir(parents=True)
        (directory / "old.txt").write_text("other experiment", encoding="utf-8")
        with self.assertRaisesRegex(FileExistsError, "Unrecognized"):
            runner.prepare(self.args, sources)
        (directory / "old.txt").unlink()
        with contextlib.redirect_stdout(io.StringIO()):
            runner.prepare(self.args, sources)
        target = directory / runner.layout("aime")[0]
        rows = list(runner.jsonl(target)); rows[0]["token_logprobs"][0] = -1
        write_jsonl(target, rows)
        with self.assertRaisesRegex(ValueError, "differ"):
            runner.prepare(self.args, sources)

    def test_summary_reads_wide_and_long_metrics_and_reports_missing_combinations(self):
        args = runner.parse_args(["--project-root", str(self.project), "--segments", "4", "--tasks", "aime",
                                  "--output-root", str(self.project / "o"), "--train-dir", str(self.project / "t")])
        for index, prm in enumerate((None,) + runner.PRMS):
            complete_metrics(runner.output_dir(args, "aime", 4, prm), long_format=bool(index % 2))
        with contextlib.redirect_stdout(io.StringIO()):
            runner.summarize(args)
        with (args.output_root / "phase_count_best_of_n.csv").open(encoding="utf-8-sig") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 7 * 4 * 4)
        path = runner.output_dir(args, "aime", 4) / "metrics.csv"
        path.write_text("n,product_accuracy,min_accuracy,mean_accuracy,last_accuracy\n1,0.5,0.5,0.5,0.5\n", encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "incomplete"):
            runner.summarize(args)
        status = json.loads((args.output_root / "phase_count_summary_status.json").read_text())
        self.assertFalse(status["complete"])

    def test_failed_job_stops_the_pipeline_and_math_transformer_precedes_prms(self):
        self.args.tasks, self.args.segments = ["aime"], [4]
        sources = self.sources()
        calls = []
        def execute(cmd, **kwargs):
            calls.append(cmd)
            directory = Path(cmd[cmd.index("--output_dir") + 1])
            complete_metrics(directory)
            if len(calls) == 1:
                for name in ("summary.jsonl", "steps.jsonl"):
                    (directory / name).write_text("{}\n", encoding="utf-8")
            return SimpleNamespace(returncode=0)
        with patch.object(runner, "model_preflight"), patch.object(runner, "inspect_sources", return_value=sources), \
             patch.object(runner.subprocess, "run", side_effect=execute), contextlib.redirect_stdout(io.StringIO()):
            runner.run(self.args)
        self.assertEqual(len(calls), 7)
        self.assertIn("3_best_of_n_via_phases_scores_qwen.py", calls[0][1])
        self.assertTrue(all("4_best_of_n" in cmd[1] for cmd in calls[1:]))
        with patch.object(runner, "model_preflight"), patch.object(runner, "inspect_sources", return_value=sources), \
             patch.object(runner.subprocess, "run", return_value=SimpleNamespace(returncode=9)) as execute, \
             contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "exit 9"):
            runner.run(self.args)
        self.assertEqual(execute.call_count, 1)


if __name__ == "__main__":
    unittest.main()
