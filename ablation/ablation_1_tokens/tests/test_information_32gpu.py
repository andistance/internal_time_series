"""Plans, cache partition identities and native benchmark aggregation."""
import argparse
import csv
import importlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ablation.ablation_1_tokens import run_information_32gpu as runner
from ablation.ablation_1_tokens import run_information_partition as partition


class Parsed(Exception):
    pass


class InformationRunTests(unittest.TestCase):
    def test_old_partition_plan_resumes_on_new_physical_gpu(self):
        for prefix in ("", "bon_"):
            old = dict(checkpoint_sha256="same-model", input_sha256="same-data",
                       command=["python", "entry.py", "--" + prefix + "gpus", "7", "--max_tokens", "40960"])
            current = {**old, "command": list(old["command"])}
            runner.replace_option(current["command"], "--" + prefix + "gpus", "19")
            self.assertEqual(runner.normalize_partition_gpus(old, prefix),
                             runner.normalize_partition_gpus(current, prefix))
            self.assertEqual(old["command"][3], "7")
            changed_model = {**current, "checkpoint_sha256": "another-model"}
            self.assertNotEqual(runner.normalize_partition_gpus(old, prefix),
                                runner.normalize_partition_gpus(changed_model, prefix))
            runner.replace_option(current["command"], "--max_tokens", "8192")
            self.assertNotEqual(runner.normalize_partition_gpus(old, prefix),
                                runner.normalize_partition_gpus(current, prefix))

    def test_gpu_plan_and_training_parameters(self):
        args = runner.configuration(["--dry_run"])
        self.assertEqual(args.gpu_ids, list(map(str, range(38))))
        self.assertEqual(args.gpu_counts, [2, 12, 5, 5, 7, 4, 3])
        self.assertEqual([gpu for job in runner.forward_jobs(args) for gpu in job["gpus"]], list(map(str, range(38))))
        forward_args = runner.configuration(["--dry_run", "--stage", "forward", "--gpus", ",".join(map(str, range(5, 38)))])
        forward = runner.forward_jobs(forward_args)
        self.assertEqual([job["gpus"] for job in forward],
                         [list(map(str, range(start, end))) for start, end in ((5, 12), (12, 19), (19, 26), (26, 32), (32, 38))])
        train = runner.training_jobs(args, {})
        self.assertEqual([gpu for job in train for gpu in job["gpus"]], list(map(str, range(10))))
        for job in train:
            command = job["command"]
            self.assertEqual(command[command.index("--batch_size") + 1], "1")
            self.assertEqual(command[command.index("--max_len") + 1], "65536")
            self.assertEqual(command[command.index("--fold_gpu_ids") + 1:command.index("--fold_gpu_ids") + 6], ["0", "1", "2", "3", "4"])
        for signal in runner.SIGNALS:
            jobs = [part for job in runner.evaluation_jobs(args, signal) for part in runner.partition_jobs(args, job, 100)]
            self.assertEqual([part["gpus"][0] for part in jobs], list(map(str, range(38))))
            self.assertEqual([len(runner.partition_jobs(args, job, 100)) for job in runner.evaluation_jobs(args, signal)],
                             args.gpu_counts)
            for part in jobs:
                prefix = "bon_" if part["dataset"] not in ("aime", "math", "calendar", "meeting") else ""
                command = part["command"]
                self.assertEqual(command[command.index("--" + prefix + "tensor_parallel_size") + 1], "1")
                self.assertEqual(command[command.index("--" + prefix + "gpus") + 1], part["gpus"][0])
                self.assertEqual(command[command.index("--" + prefix + "value_device") + 1], "cuda:0")
        self.assertEqual(runner.dataset_size("causal_judgement", {"canary": "x", "examples": [{}, {}, {}]}), 3)

    def test_all_native_evaluation_and_training_commands_parse(self):
        args = runner.configuration(["--dry_run"])
        parse = argparse.ArgumentParser.parse_args

        def capture(parser, argv=None, namespace=None):
            parse(parser, argv, namespace)
            raise Parsed()

        for job in runner.training_jobs(args, {}):
            module = importlib.import_module("ablation.ablation_1_tokens." + Path(job["command"][2]).stem)
            with patch.object(sys, "argv", job["command"][2:]), patch.object(argparse.ArgumentParser, "parse_args", capture):
                with self.assertRaises(Parsed):
                    module.main()
        for signal in runner.SIGNALS:
            for job in runner.evaluation_jobs(args, signal):
                part = runner.partition_jobs(args, job, 100)[0]
                argv = part["command"][3:]
                dataset = job["dataset"]
                if dataset in ("aime", "math"):
                    module = importlib.import_module(f"ablation.ablation_1_tokens.transformer_bon_ablation_1_tokens.{signal}.runtime")
                    with patch.object(sys, "argv", ["test", *argv]), patch.object(argparse.ArgumentParser, "parse_args", capture):
                        with self.assertRaises(Parsed):
                            module.parse_args()
                elif dataset in ("calendar", "meeting"):
                    module = importlib.import_module(f"NaturalPlan.run_{signal}_transformer_bon_ablation_1_tokens")
                    options, remaining = module._parse_launcher_args(argv)
                    native = importlib.import_module(f"NaturalPlan.bon_runner_{dataset}")
                    with patch.object(argparse.ArgumentParser, "parse_args", capture):
                        with self.assertRaises(Parsed):
                            native.run_bon(options.benchmark, "unused", argv=remaining)
                else:
                    repository = "GPQA.baselines" if dataset == "gpqa_diamond" else "BBH"
                    module = importlib.import_module(f"{repository}.run_{signal}_transformer_bon_ablation_1_tokens")
                    parser = module.base_runner.build_parser()
                    module.add_multi_signal_arguments(parser, prefix="bon_")
                    parser.parse_args(argv)

    def test_cache_fanout_and_global_math_index_restoration(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            args = runner.configuration(["--dry_run", "--eval_root", str(folder)])
            job = runner.evaluation_jobs(args, "text")[0]
            job["output"] = folder / "aime"
            parts = runner.partition_jobs(args, job, 4)
            data = [{"problem": str(index)} for index in range(4)]
            source = folder / "source.jsonl"
            source.write_text("".join(json.dumps(dict(sample_idx=index, unique_id=str(index), sequence_idx=sequence)) + "\n"
                                      for index in range(4) for sequence in range(2)), encoding="utf-8")
            runner.fanout_cache(source, parts, ".generation_tmp.jsonl", "aime", data)
            for part in parts:
                cached = list(runner.records(part["output"] / ".generation_tmp.jsonl"))
                self.assertEqual([row["sample_idx"] for row in cached], [0, 0, 1, 1])
                for filename in ("summary.jsonl", "steps.jsonl"):
                    (part["output"] / filename).write_text("\n".join(json.dumps(row) for row in cached) + "\n", encoding="utf-8")
            partition.merge_results(job, parts, data, n=2)
            merged = list(runner.records(job["output"] / "summary.jsonl"))
            self.assertEqual([row["sample_idx"] for row in merged], [0, 0, 1, 1, 2, 2, 3, 3])
            self.assertEqual([row["unique_id"] for row in merged], list(map(str, [0, 0, 1, 1, 2, 2, 3, 3])))

    def test_hidden_index_merge_preserves_native_chunk_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            definition = dict(schema="hidden_native_chunks_v1", model_identity={"sha": "x"}, model_path="model",
                              dtype="bfloat16", trust_remote_code=False, enable_thinking=True,
                              prompt_format="qwen", hidden_definition="native")
            for shard in range(5):
                output = folder / f"shard{shard}_total40"
                output.mkdir()
                (output / "manifest.json").write_text(json.dumps(definition), encoding="utf-8")
                (output / "native.hsc").write_bytes(b"1234")
                row = dict(source_row=0, hidden=dict(chunks=[dict(file="native.hsc", offset=0, length=4)]))
                (output / "samples.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
            runner.merge_hidden(SimpleNamespace(hidden_root=folder), expected_per_shard=1)
            merged = list(runner.records(folder / "samples.jsonl"))
            self.assertEqual([row["hidden"]["chunks"][0]["file"] for row in merged],
                             [f"shard{shard}_total40/native.hsc" for shard in range(5)])

    def test_shared_candidates_fill_partial_cache_and_reject_conflicts(self):
        with tempfile.TemporaryDirectory() as temporary:
            source, target = Path(temporary) / "text.jsonl", Path(temporary) / "hidden.jsonl"
            rows = [dict(sample_idx=0, sequence_idx=sequence, prompt_token_ids=[1], response_token_ids=[sequence + 2])
                    for sequence in range(2)]
            source.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            target.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
            runner.copy_cache(source, target, verify_generation=True)
            self.assertEqual(runner.generation_fingerprints(source), runner.generation_fingerprints(target))
            rows[0]["response_token_ids"] = [999]
            target.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "differ from text"):
                runner.copy_cache(source, target, verify_generation=True)

    def test_optional_legacy_training_fields_use_the_command_defaults(self):
        defaults = dict(lr=1e-6, batch_size=1, weight_decay=.001, max_epochs=200, patience=30,
                        min_delta=.0001, grad_clip=1., use_warmup=False, warmup_ratio=.05)
        population = dict(num_total_sequences=24, num_total_groups=24, random_state=42, group_by="problem", test_size=.2)
        model = dict(d_model=384, nhead=12, num_layers=8, dim_feedforward=1536, dropout=.25)
        metadata = dict(model=model, training=dict(lr=1e-6, batch_size=1, weight_decay=.001), **population)
        output = dict(signal="text", state_granularity="token", model={**model, "max_len":65536},
                      training={**defaults, "loss_weights":dict(absolute_mse=.8, pairwise_logistic=.2, pairwise_temperature=.2,
                          trajectory_mean_mse=0., centered_mse=0., adjacent_delta_smooth_l1=0.)},
                      cross_validation=dict(enabled=True, num_folds=5), **population)
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            target = folder / "model"
            target.mkdir()
            (target / "metrics.json").write_text(json.dumps(output), encoding="utf-8")
            (target / "best_model.pt").write_bytes(b"weights")
            with patch.object(runner, "model_name", return_value="model"):
                runner.validate_training(SimpleNamespace(train_root=folder), "text", metadata)

    def test_gpu_job_dependencies_and_visible_environment(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            jobs, shared = [], []
            for signal in ("text", "hidden_states"):
                for gpu in ("6", "7"):
                    marker = folder / f"{signal}_{gpu}.txt"
                    script = f"import os; from pathlib import Path; Path({str(marker)!r}).write_text(os.environ['CUDA_VISIBLE_DEVICES'])"
                    job = dict(name=f"{signal}_{gpu}", gpus=[gpu], command=[sys.executable, "-c", script])
                    if signal == "hidden_states":
                        job["after"] = [f"text_{gpu}"]
                        def before(gpu=gpu):
                            self.assertTrue((folder / f"text_{gpu}.txt").is_file())
                            shared.append(gpu)
                        job["before_start"] = before
                    jobs.append(job)
            runner.run_jobs(SimpleNamespace(), jobs, folder)
            self.assertEqual(sorted(shared), ["6", "7"])
            self.assertEqual((folder / "hidden_states_7.txt").read_text(), "7")

    def test_complete_evaluation_orchestration_with_offline_workers(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            data_dir = folder / "deepscaler/data/test"
            data_dir.mkdir(parents=True)
            args = runner.configuration(["--gpus", "0,1,2,3,4,5,6", "--eval_gpu_counts", "1,1,1,1,1,1,1",
                                         "--cache_mode", "off", "--train_root", str(folder / "train"),
                                         "--eval_root", str(folder / "eval")])
            for dataset in runner.DATASETS:
                data = [{"problem": str(index)} for index in range(2)]
                if dataset in ("logical_deduction_five_objects", "causal_judgement"):
                    data = {"examples": data}
                (data_dir / f"{dataset}.json").write_text(json.dumps(data), encoding="utf-8")
            for signal in runner.SIGNALS:
                path = args.train_root / signal
                path.mkdir(parents=True)
                (path / "best_model.pt").write_bytes(b"weights")
                (path / "metrics.json").write_text("{}", encoding="utf-8")

            def workers(args, jobs, logs):
                for job in jobs:
                    if "before_start" in job:
                        job["before_start"]()
                    payload = json.loads(Path(job["command"][-1]).read_text(encoding="utf-8"))
                    output = Path(payload["output"])
                    rows = [dict(sample_idx=index, sequence_idx=sequence, prompt_token_ids=[1], response_token_ids=[2])
                            for index in range(2) for sequence in range(8)]
                    generation = output / runner.cache_paths(payload["dataset"])[0]
                    generation.parent.mkdir(exist_ok=True, parents=True)
                    generation.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
                    for name in ("summary.jsonl", "steps.jsonl"):
                        (output / name).write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

            with patch.object(runner, "ROOT", folder), patch.object(runner, "model_name", side_effect=lambda value: value), \
                    patch.object(runner, "run_jobs", workers), patch.object(partition, "native_report") as report:
                runner.run_evaluation(args, folder)
            self.assertEqual(report.call_count, 14)
            sources = json.loads((folder / "candidate_cache_sources.json").read_text(encoding="utf-8"))
            self.assertEqual(sum(value.get("kind") == "completed_text_candidates" for value in sources.values() if isinstance(value, dict)), 7)

    def test_partitioned_bbh_requests_keep_original_indices(self):
        module = importlib.import_module("BBH.run_text_transformer_bon_ablation_1_tokens")
        native = module.base_runner
        examples = native.load_bbh_examples(str(runner.ROOT / "deepscaler/data/test"), tasks=["causal_judgement"])[:4]
        captured = []

        def main():
            selected = native.load_bbh_examples("unused")
            captured.extend(native.build_requests(selected))

        with patch.object(module, "main", main), patch.object(native, "load_bbh_examples", return_value=examples), \
                patch.object(native, "build_requests", native.build_requests):
            partition.run_worker(dict(dataset="causal_judgement", signal="text", start=2, end=4, command=["python", "-u", "entry"]))
        self.assertEqual([request.metadata["sample_idx"] for request in captured], [2, 3])
        self.assertTrue(captured[0].request_id.endswith(examples[2].sample_id))

    def test_native_reports_recompute_complete_dataset_metrics(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            data_dir = folder / "deepscaler/data/test"
            data_dir.mkdir(parents=True)
            args = runner.configuration(["--dry_run", "--eval_root", str(folder / "eval")])
            for job in runner.evaluation_jobs(args, "text"):
                dataset = job["dataset"]
                job["output"] = folder / dataset
                prefix = job["prefix"]
                runner.replace_option(job["command"], "--" + prefix + "output_dir", job["output"])
                original = json.loads((runner.ROOT / f"deepscaler/data/test/{dataset}.json").read_text(encoding="utf-8"))
                if dataset in ("logical_deduction_five_objects", "causal_judgement"):
                    data = {"examples": original["examples"][:2]}
                else:
                    data = dict(list(original.items())[:2]) if isinstance(original, dict) else original[:2]
                source = data_dir / f"{dataset}.json"
                source.write_text(json.dumps(data), encoding="utf-8")
                if dataset == "gpqa_diamond":
                    runner.replace_option(job["command"], "--local_dataset_path", source)
                    request_ids = [f"gpqa_diamond:{index}" for index in range(2)]
                elif dataset in ("logical_deduction_five_objects", "causal_judgement"):
                    runner.replace_option(job["command"], "--data_dir", data_dir)
                    native = importlib.import_module("BBH.run_transformer_bon")
                    examples = native.load_bbh_examples(data_dir, tasks=[dataset])
                    request_ids = [request.request_id for request in native.build_requests(examples)]
                elif dataset in ("calendar", "meeting"):
                    request_ids = [f"naturalplan:{dataset}:{sample_id}" for sample_id in data]
                else:
                    request_ids = [str(index) for index in range(2)]
                job["output"].mkdir(parents=True)
                for filename in ("summary.jsonl", "steps.jsonl"):
                    with (job["output"] / filename).open("w", encoding="utf-8") as handle:
                        for index, request_id in enumerate(request_ids):
                            for sequence in range(8):
                                row = dict(sample_idx=index, sequence_idx=sequence, request_id=request_id,
                                           candidate_key=f"{request_id}:c{sequence}", status="ok", valid_for_selection=True,
                                           selected_by_bon=sequence == 7, selected_for_pass_at_k=sequence == 7,
                                           full_output="\\boxed{A}",
                                           is_correct=bool(index), num_generated_tokens=4,
                                           product_score=.5 + sequence / 100, min_score=.5, mean_score=.5, last_score=.5)
                                if dataset in ("calendar", "meeting"):
                                    row["sample_id"] = list(data)[index]
                                handle.write(json.dumps(row) + "\n")
                with patch.object(partition, "ROOT", folder):
                    partition.native_report(job, data)
                self.assertTrue((job["output"] / "metrics.csv").is_file())
                with (job["output"] / "metrics.csv").open(encoding="utf-8-sig") as handle:
                    metric = next(csv.DictReader(handle))
                self.assertEqual(int(metric.get("num_samples", metric.get("total", "0"))), 2)


if __name__ == "__main__":
    unittest.main()
