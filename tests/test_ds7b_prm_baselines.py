"""DS-7B cache reuse and orchestration checks; no real model is executed."""
import contextlib
import csv
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_ds7b_prm_baselines as runner


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def metrics(directory, long=False):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["n", "aggregation", "accuracy"] if long else ["n"] + [method + "_accuracy" for method in runner.METHODS]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for n in (1, 2, 4, 8):
            if long:
                writer.writerows(dict(n=n, aggregation=method, accuracy=0.5) for method in runner.METHODS)
            else:
                writer.writerow(dict(n=n, **{method + "_accuracy": 0.5 for method in runner.METHODS}))


class DS7BPRMTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ds7_prm_", dir=ROOT / "tmp")
        self.addCleanup(self.temp.cleanup)
        self.project = Path(self.temp.name)
        self.args = runner.parse_args(["--project-root", str(self.project), "--source-root", str(self.project / "s"),
                                       "--source-folder", "source", "--output-root", str(self.project / "o"),
                                       "--models-root", str(self.project / "m"), "--gpus", "16,17"])
        data = self.project / "deepscaler/data/test"
        data.mkdir(parents=True)
        for task in runner.TASKS:
            if task in ("aime", "math"):
                value = [dict(problem="Question", answer="4")]
            elif task == "gpqa_diamond":
                value = [dict(question="Question", answer="A")]
            elif task in ("calendar", "meeting"):
                value = {task + "_example": dict(prompt_0shot="Question", golden_plan="plan")}
            else:
                value = dict(examples=[dict(input="Question", target="(A)" if task.startswith("logical") else "Yes")])
                prompt = self.project / "BBH/cot_zeroshot" / (task + ".yaml")
                prompt.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / "BBH/cot_zeroshot" / (task + ".yaml"), prompt)
            (data / (task + ".json")).write_text(json.dumps(value), encoding="utf-8")
            directory = runner.source_dir(self.args, task)
            directory.mkdir(parents=True)
            problem, answer, request_id = runner.expected_inputs(self.project, task)[0]
            if task in ("aime", "math"):
                summaries, steps = [], []
                for sequence in range(8):
                    common = dict(sample_idx=0, sequence_idx=sequence, problem=problem, gold_answer=answer,
                                  is_correct=True, valid_for_selection=True)
                    summaries.append(dict(common, full_output="Reason\n\nAnswer", num_steps=2,
                                          num_generated_tokens=2, phase_ranges=[[1, 2]], phase_scores=[999]))
                    steps.append(dict(common, steps=[dict(step="Reason", phase_frontier=0), dict(step="Answer", phase_frontier=2)]))
                write_jsonl(directory / "summary.jsonl", summaries)
                write_jsonl(directory / "steps.jsonl", steps)
            else:
                generations, entropies = [], []
                for sequence in range(8):
                    row = dict(status="ok", sample_idx=0, sequence_idx=sequence, request_id=request_id,
                               problem=problem, gold_answer=answer, full_output="Answer", prompt_token_ids=[1],
                               response_token_ids=[2, 3], token_logprobs=[-0.2, -0.3])
                    generations.append(dict(request_id=request_id, sequence_idx=sequence, record=row))
                    entropies.append(dict(row, schema_version=1, token_fingerprint=runner.digest([[1], [2, 3]]),
                                          token_entropies=[0.5, 0.6], entropy_model=dict(model_path=str(self.args.model_path), dtype="auto")))
                names = runner.layout(task)
                write_jsonl(directory / names[0], generations)
                write_jsonl(directory / names[1], entropies)
                (directory / ".bon_prepared.jsonl").write_text("old phase/score data", encoding="utf-8")
            metrics(directory, long=task == "gpqa_diamond" or task in runner.TASKS[-2:])

    def sources(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return runner.inspect_sources(self.args)

    def test_plan_is_only_six_prms_on_seven_ds7b_tasks(self):
        args = runner.parse_args([])
        self.assertEqual(args.gpus, [str(value) for value in range(32)])
        commands = [runner.command(args, task, prm) for task in args.tasks for prm in runner.PRMS]
        self.assertEqual(len(commands), 42)
        outputs = set()
        for cmd in commands:
            self.assertTrue(Path(cmd[1]).is_file())
            self.assertNotIn("run_transformer_bon.py", cmd[1])
            self.assertNotIn("3_best_of_n", cmd[1])
            self.assertNotIn("--checkpoint_path", cmd)
            self.assertNotIn("--bon_checkpoint_path", cmd)
            self.assertNotIn("--bon_enable_thinking", cmd)
            self.assertNotIn("--enable_thinking", cmd)
            flag = "--bon_output_dir" if "--bon_output_dir" in cmd else "--output_dir"
            output = cmd[cmd.index(flag) + 1]
            self.assertIn("DS-7B", output)
            self.assertNotIn(output, outputs); outputs.add(output)
            if "--bon_model_path" in cmd:
                self.assertEqual(cmd[cmd.index("--bon_chat_template") + 1], "deepseek_r1_distill_qwen")
                self.assertTrue(cmd[cmd.index("--bon_legacy_script_path") + 1].endswith("3_best_of_n_via_phases_scores.py"))
            if "--qwen3_model" in cmd:
                self.assertEqual(cmd[cmd.index("--qwen3_model") + 1], "false")
            if "--summary_jsonl" in cmd:
                self.assertIn(args.source_folder, cmd[cmd.index("--summary_jsonl") + 1])
        self.assertEqual(len(outputs), 42)

    def test_complete_sources_and_prepare_copy_only_sixty_independent_cache_files(self):
        sources = self.sources()
        with contextlib.redirect_stdout(io.StringIO()):
            runner.prepare(self.args, sources)
        files = []
        for task in self.args.tasks:
            for prm in runner.PRMS:
                directory = runner.output_dir(self.args, task, prm)
                self.assertTrue((directory / runner.MARKER).is_file())
                self.assertFalse((directory / ".bon_prepared.jsonl").exists())
                self.assertFalse((directory / "summary.jsonl").exists())
                if task not in ("aime", "math"):
                    for name in runner.layout(task):
                        destination = directory / name
                        self.assertTrue(destination.is_file()); files.append(destination)
                        original = runner.source_dir(self.args, task) / name
                        self.assertNotEqual(original.stat().st_ino, destination.stat().st_ino)
        self.assertEqual(len(files), 60)

    def test_math_missing_candidate_or_wrong_step_text_fails_before_prepare(self):
        path = runner.source_dir(self.args, "aime") / "steps.jsonl"
        records = list(runner.jsonl(path))
        write_jsonl(path, records[:-1])
        with self.assertRaisesRegex(ValueError, "Incomplete math"):
            self.sources()
        records[0]["steps"][0]["step"] = "Other answer"
        write_jsonl(path, records)
        with self.assertRaisesRegex(ValueError, "not from"):
            self.sources()
        self.assertFalse(self.args.output_root.exists())

    def test_shared_cache_rejects_incomplete_candidates_and_wrong_generator(self):
        path = runner.source_dir(self.args, "gpqa_diamond") / runner.layout("gpqa_diamond")[1]
        records = list(runner.jsonl(path))
        records[0]["entropy_model"]["model_path"] = "/models/Qwen3-8B"
        write_jsonl(path, records)
        with self.assertRaisesRegex(ValueError, "DS-7B model"):
            self.sources()
        records[0]["entropy_model"]["model_path"] = str(self.args.model_path)
        write_jsonl(path, records[:-1])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.sources()

    def test_resume_preserves_existing_scores_and_refuses_changed_inputs(self):
        sources = self.sources()
        with contextlib.redirect_stdout(io.StringIO()):
            runner.prepare(self.args, sources)
            path = runner.output_dir(self.args, "aime", runner.PRMS[0]) / "summary.jsonl"
            path.write_text("keep", encoding="utf-8")
            runner.prepare(self.args, sources)
        self.assertEqual(path.read_text(), "keep")
        sources["aime"]["hashes"]["summary.jsonl"] = "changed"
        with self.assertRaisesRegex(ValueError, "changed"):
            runner.prepare(self.args, sources)

    def test_summary_includes_existing_transformer_without_running_it(self):
        for task in self.args.tasks:
            for index, prm in enumerate(runner.PRMS):
                metrics(runner.output_dir(self.args, task, prm), long=bool(index % 2))
        with contextlib.redirect_stdout(io.StringIO()):
            runner.summarize(self.args)
        directory = self.args.output_root / "ds7b_prm_baselines_summary"
        status = json.loads((directory / "status.json").read_text())
        self.assertTrue(status["complete"])
        self.assertEqual(status["prm_rows"], 672)
        self.assertEqual(status["comparison_rows"], 784)
        (runner.source_dir(self.args, "aime") / "metrics.csv").unlink()
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "incomplete"):
            runner.summarize(self.args)
        status = json.loads((directory / "status.json").read_text())
        self.assertFalse(status["complete"])
        self.assertEqual(status["prm_rows"], 672)

    def test_full_mock_run_has_42_sequential_prm_calls_and_correct_gpu_environment(self):
        calls = []
        def execute(cmd, **kwargs):
            self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "16,17")
            flag = "--bon_output_dir" if "--bon_output_dir" in cmd else "--output_dir"
            metrics(Path(cmd[cmd.index(flag) + 1]))
            calls.append(cmd)
            return SimpleNamespace(returncode=0)
        with patch.object(runner, "model_preflight"), patch.object(runner.subprocess, "run", side_effect=execute), \
             contextlib.redirect_stdout(io.StringIO()):
            runner.run(self.args)
        self.assertEqual(len(calls), 42)
        for task_index, task in enumerate(self.args.tasks):
            expected = [runner.command(self.args, task, prm) for prm in runner.PRMS]
            self.assertEqual(calls[task_index * 6:(task_index + 1) * 6], expected)

    def test_failed_job_stops_later_jobs(self):
        with patch.object(runner, "model_preflight"), \
             patch.object(runner.subprocess, "run", return_value=SimpleNamespace(returncode=9)) as execute, \
             contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "exit 9"):
            runner.run(self.args)
        self.assertEqual(execute.call_count, 1)


if __name__ == "__main__":
    unittest.main()
