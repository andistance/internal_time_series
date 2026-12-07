from __future__ import annotations

import json
import importlib.util
import math
import sys
import tempfile
import types
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
LCB_ROOT = WORKSPACE_ROOT / "LiveCodeBench"
for path in (WORKSPACE_ROOT, LCB_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.transformer_bon.models import (
    BestOfNCandidate,
    BestOfNRequest,
    BestOfNResult,
)
from scripts.transformer_bon.engine import (
    BestOfNConfig,
    BestOfNService,
    _append_stage_records,
)
from scripts.transformer_bon.records import JsonlResultStore

from lcb_runner.benchmarks.code_generation import load_code_generation_dataset
from lcb_runner.runner.transformer_bon_adapter import (
    LiveCodeBenchCodeGenerationAdapter,
)
from lcb_runner.runner.transformer_bon_runner import TransformerBoNRunner
from lcb_runner.utils.scenarios import Scenario


PASS_K_SPEC = importlib.util.spec_from_file_location(
    "lcb_pass_k_utils",
    LCB_ROOT / "lcb_runner" / "evaluation" / "pass_k_utils.py",
)
if PASS_K_SPEC is None or PASS_K_SPEC.loader is None:
    raise RuntimeError("Unable to load LiveCodeBench Pass@K implementation")
PASS_K_MODULE = importlib.util.module_from_spec(PASS_K_SPEC)
PASS_K_SPEC.loader.exec_module(PASS_K_MODULE)
compute_metrics_from_results = PASS_K_MODULE.compute_metrics_from_results

ICPC_LOADER_SPEC = importlib.util.spec_from_file_location(
    "icpc_dataset_loader",
    WORKSPACE_ROOT / "ICPC-Eval" / "dataset_loader.py",
)
if ICPC_LOADER_SPEC is None or ICPC_LOADER_SPEC.loader is None:
    raise RuntimeError("Unable to load ICPC dataset loader")
ICPC_LOADER_MODULE = importlib.util.module_from_spec(ICPC_LOADER_SPEC)
ICPC_LOADER_SPEC.loader.exec_module(ICPC_LOADER_MODULE)


def make_problem(question_id: str = "q1"):
    return types.SimpleNamespace(
        question_id=question_id,
        question_title="Example",
        question_content="Solve the problem.",
        platform=types.SimpleNamespace(value="codeforces"),
        contest_id="contest",
        contest_date=datetime(2025, 1, 2),
        difficulty=types.SimpleNamespace(value="medium"),
        starter_code="def solve():\n    pass",
    )


def make_ranked_result(request: BestOfNRequest) -> BestOfNResult:
    scores = [0.4, 0.9, 0.9, float("-inf"), 0.2]
    candidates = []
    for sequence_idx, score in enumerate(scores):
        key = f"{request.request_id}:c{sequence_idx}"
        record_score = score if math.isfinite(score) else None
        common = {
            "request_id": request.request_id,
            "candidate_key": key,
            "sequence_idx": sequence_idx,
            "full_output": f"candidate {sequence_idx}",
            "product_score": record_score,
            "is_correct": None,
            "valid_for_selection": math.isfinite(score),
        }
        candidates.append(
            BestOfNCandidate(
                sequence_idx=sequence_idx,
                candidate_key=key,
                text=f"candidate {sequence_idx}",
                score=score,
                summary_record=dict(common),
                steps_record={**common, "steps": []},
            )
        )
    return BestOfNResult(
        request=request,
        aggregation="product",
        selected_index=1,
        selected_candidate_key=candidates[1].candidate_key,
        selected_text=candidates[1].text,
        selected_score=candidates[1].score,
        candidates=candidates,
    )


class LiveCodeBenchAdapterTests(unittest.TestCase):
    def test_uses_official_semantic_messages(self):
        adapter = LiveCodeBenchCodeGenerationAdapter("release_v6")
        problem = make_problem()

        def official_formatter(problem_arg, style):
            self.assertIs(problem_arg, problem)
            return [
                {"role": "system", "content": "official system"},
                {
                    "role": "user",
                    "content": problem_arg.question_content
                    + "\n"
                    + problem_arg.starter_code,
                },
            ]

        request = adapter.build_request(problem, official_formatter)
        self.assertEqual(
            request.request_id,
            "livecodebench:codegeneration:q1",
        )
        self.assertEqual(request.messages[0]["content"], "official system")
        self.assertIn(problem.starter_code, request.messages[1]["content"])
        self.assertEqual(request.metadata["release_version"], "release_v6")


class LocalDatasetLoaderTests(unittest.TestCase):
    def test_loads_uploaded_icpc_array(self):
        problems = ICPC_LOADER_MODULE.load_icpc_dataset(
            dataset_source="local",
            dataset_name="unused",
            dataset_config_name=None,
            dataset_split="test",
            local_dataset_path=str(
                WORKSPACE_ROOT / "deepscaler" / "data" / "test" / "icpc_eval.json"
            ),
        )
        self.assertEqual(len(problems), 9)
        self.assertIn("test_cases", problems[0])
        self.assertIsInstance(problems[0]["examples"], list)

    def test_loads_uploaded_livecodebench_array(self):
        problems = load_code_generation_dataset(
            dataset_source="local",
            local_dataset_path=str(
                WORKSPACE_ROOT
                / "deepscaler"
                / "data"
                / "test"
                / "livecodebench_v6.json"
            ),
        )
        self.assertEqual(len(problems), 175)
        self.assertEqual(problems[0].question_id, "abc387_b")
        self.assertGreater(len(problems[0].private_test_cases), 0)


class RankedTopKTests(unittest.TestCase):
    def test_stable_top_k_ranking_and_invalid_candidate_last(self):
        request = BestOfNRequest(
            request_id="livecodebench:codegeneration:q1",
            sample_id="q1",
            task_text="problem",
            messages=[{"role": "user", "content": "problem"}],
        )
        result = make_ranked_result(request)
        self.assertEqual(
            [candidate.sequence_idx for candidate in result.top_k(5)],
            [1, 2, 0, 4, 3],
        )

    def test_top_k_record_labels_align_with_official_grades(self):
        request = BestOfNRequest(
            request_id="livecodebench:codegeneration:q1",
            sample_id="q1",
            task_text="problem",
            messages=[{"role": "user", "content": "problem"}],
        )
        result = make_ranked_result(request)
        top_k = result.top_k(3)
        grades = [False, True, False]
        with tempfile.TemporaryDirectory() as directory:
            store = JsonlResultStore(directory)
            store.write_top_k_result(result, k=3)
            store.update_evaluated_candidates(
                {
                    candidate.candidate_key: grade
                    for candidate, grade in zip(top_k, grades)
                }
            )
            summaries = [
                json.loads(line)
                for line in (Path(directory) / "summary.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
        by_key = {record["candidate_key"]: record for record in summaries}
        self.assertEqual(
            [by_key[candidate.candidate_key]["is_correct"] for candidate in top_k],
            grades,
        )
        self.assertEqual(
            sum(record["selected_for_pass_at_k"] for record in summaries),
            3,
        )
        self.assertIsNone(by_key[f"{request.request_id}:c4"]["is_correct"])

    def test_official_pass_at_k_for_exactly_k_ranked_candidates(self):
        metrics = compute_metrics_from_results(
            {0: [[False], [True], [False]]},
            k_list=[3],
        )
        self.assertEqual(metrics["pass@3"], 1.0)


class LiveCodeBenchRunnerTests(unittest.TestCase):
    def test_runner_generates_n_once_and_returns_only_top_k(self):
        problem = make_problem()
        captured = {}

        class FakeService:
            def generate_and_select_many(self, requests, **kwargs):
                captured["requests"] = list(requests)
                captured["kwargs"] = kwargs
                return iter([make_ranked_result(captured["requests"][0])])

            def close(self):
                pass

        args = types.SimpleNamespace(
            bon_gpus=None,
            release_version="release_v6",
            bon_chat_template="qwen3",
            scenario=Scenario.codegeneration,
            bon_resume=False,
            bon_overwrite=False,
            bon_output_dir=None,
            bon_N=5,
            pass_k=3,
            bon_aggregation="product",
        )
        with tempfile.TemporaryDirectory() as directory:
            args.bon_output_dir = directory
            store = JsonlResultStore(directory)
            runner = TransformerBoNRunner(
                args,
                model=object(),
                service=FakeService(),
                result_store=store,
            )
            outputs = runner.run_main(
                [problem],
                lambda item, style: [
                    {"role": "user", "content": item.question_content}
                ],
            )
            summaries = (Path(directory) / "summary.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()

        self.assertEqual(len(captured["requests"]), 1)
        self.assertEqual(outputs, [["candidate 1", "candidate 2", "candidate 0"]])
        self.assertEqual(len(summaries), 5)
        metadata = runner.metadata_for_question("q1")
        self.assertEqual(metadata["N"], 5)
        self.assertEqual(metadata["K"], 3)
        self.assertEqual(
            [item["sequence_idx"] for item in metadata["ranked_selections"]],
            [1, 2, 0],
        )


class BatchServiceTests(unittest.TestCase):
    def test_batch_resume_generates_and_prepares_only_missing_rollouts(self):
        request = BestOfNRequest(
            request_id="batch:0",
            sample_id="0",
            task_text="problem",
            raw_prompt="prompt",
            metadata={"sample_idx": 0},
        )
        generated_indices = []
        prepared_indices = []
        stage_totals = {}
        stage_updates = []

        class FakeLLM:
            def __init__(self, **kwargs):
                pass

            def get_tokenizer(self):
                return object()

        fake_legacy = types.SimpleNamespace(
            LLM=FakeLLM,
            release_vllm=lambda llm: None,
            load_tokenizer_without_vllm=lambda args: object(),
            load_entropy_model=lambda args: object(),
            torch=types.SimpleNamespace(
                cuda=types.SimpleNamespace(
                    is_available=lambda: False,
                    empty_cache=lambda: None,
                )
            ),
        )
        service = BestOfNService(
            BestOfNConfig(
                model_path="model",
                checkpoint_path="checkpoint",
                n=4,
                chat_template="raw",
                candidate_batch_size=4,
            )
        )

        def fake_generate_jobs(legacy, llm, tokenizer, jobs, args, prompt_cache=None):
            records = []
            for job in jobs:
                for sequence_idx in job.sequence_indices:
                    generated_indices.append(sequence_idx)
                    records.append(
                        {
                            "status": "ok",
                            "request_id": request.request_id,
                            "sequence_idx": sequence_idx,
                        }
                    )
            return records

        def fake_prepare(
            legacy,
            records,
            args,
            tokenizer,
            entropy_model,
            on_record=None,
        ):
            prepared = []
            for record in records:
                prepared_indices.append(record["sequence_idx"])
                item = dict(record)
                prepared.append(item)
                if on_record is not None:
                    on_record(item)
            return prepared

        def fake_score(legacy, current_request, records, args):
            candidates = []
            for record in records:
                sequence_idx = int(record["sequence_idx"])
                key = f"{current_request.request_id}:c{sequence_idx}"
                common = {
                    "request_id": current_request.request_id,
                    "candidate_key": key,
                    "sequence_idx": sequence_idx,
                    "full_output": str(sequence_idx),
                    "product_score": float(sequence_idx),
                    "valid_for_selection": True,
                }
                candidates.append(
                    BestOfNCandidate(
                        sequence_idx=sequence_idx,
                        candidate_key=key,
                        text=str(sequence_idx),
                        score=float(sequence_idx),
                        summary_record=dict(common),
                        steps_record={**common, "steps": []},
                    )
                )
            return candidates

        service._generate_jobs_with_llm = fake_generate_jobs
        service._prepare_with_entropy_model = fake_prepare
        service._score = fake_score
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _append_stage_records(
                root / ".bon_generation.jsonl",
                request.request_id,
                [
                    {"status": "ok", "request_id": request.request_id, "sequence_idx": 1},
                    {"status": "ok", "request_id": request.request_id, "sequence_idx": 3},
                ],
            )
            _append_stage_records(
                root / ".bon_prepared.jsonl",
                request.request_id,
                [{"status": "ok", "request_id": request.request_id, "sequence_idx": 3}],
            )
            with mock.patch(
                "scripts.transformer_bon.engine.load_legacy_module",
                return_value=fake_legacy,
            ):
                results = list(
                    service.generate_and_select_many(
                        [request],
                        staging_dir=root,
                        resume=True,
                        on_stage_start=lambda stage, total: stage_totals.__setitem__(
                            stage, total
                        ),
                        on_rollout_complete=stage_updates.append,
                    )
                )

        self.assertEqual(generated_indices, [0, 2])
        self.assertEqual(prepared_indices, [0, 1, 2])
        self.assertEqual(stage_totals["generation"], 2)
        self.assertEqual(stage_totals["entropy"], 3)
        self.assertEqual(stage_updates.count("generation"), 2)
        self.assertEqual(stage_updates.count("entropy"), 3)
        self.assertEqual(len(results[0].candidates), 4)

    def test_batch_loads_generation_and_entropy_models_once(self):
        requests = [
            BestOfNRequest(
                request_id=f"batch:{index}",
                sample_id=str(index),
                task_text=f"problem {index}",
                messages=[{"role": "user", "content": f"problem {index}"}],
                metadata={"sample_idx": index},
            )
            for index in range(2)
        ]
        calls = {"llm": 0, "release": 0, "entropy": 0}

        class FakeLLM:
            def __init__(self, **kwargs):
                calls["llm"] += 1

            def get_tokenizer(self):
                return object()

        fake_legacy = types.SimpleNamespace(
            LLM=FakeLLM,
            release_vllm=lambda llm: calls.__setitem__(
                "release", calls["release"] + 1
            ),
            load_tokenizer_without_vllm=lambda args: object(),
            load_entropy_model=lambda args: calls.__setitem__(
                "entropy", calls["entropy"] + 1
            )
            or object(),
            torch=types.SimpleNamespace(
                cuda=types.SimpleNamespace(
                    is_available=lambda: False,
                    empty_cache=lambda: None,
                )
            ),
        )
        service = BestOfNService(
            BestOfNConfig(
                model_path="model",
                checkpoint_path="checkpoint",
                n=2,
                chat_template="qwen3",
                enable_thinking=True,
            )
        )

        def fake_generate(legacy, llm, tokenizer, request, args):
            return [
                {"status": "ok", "sequence_idx": sequence_idx}
                for sequence_idx in range(2)
            ]

        def fake_prepare(legacy, records, args, tokenizer, entropy_model):
            return [dict(record) for record in records]

        def fake_score(legacy, request, records, args):
            candidates = []
            for sequence_idx in range(2):
                key = f"{request.request_id}:c{sequence_idx}"
                common = {
                    "request_id": request.request_id,
                    "candidate_key": key,
                    "sequence_idx": sequence_idx,
                    "full_output": f"{request.sample_id}:{sequence_idx}",
                    "product_score": float(sequence_idx),
                    "valid_for_selection": True,
                }
                candidates.append(
                    BestOfNCandidate(
                        sequence_idx=sequence_idx,
                        candidate_key=key,
                        text=common["full_output"],
                        score=float(sequence_idx),
                        summary_record=dict(common),
                        steps_record={**common, "steps": []},
                    )
                )
            return candidates

        service._generate_with_llm = fake_generate
        service._prepare_with_entropy_model = fake_prepare
        service._score = fake_score
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "scripts.transformer_bon.engine.load_legacy_module",
            return_value=fake_legacy,
        ):
            results = list(
                service.generate_and_select_many(
                    requests,
                    staging_dir=directory,
                )
            )

        self.assertEqual(len(results), 2)
        self.assertEqual(calls, {"llm": 1, "release": 1, "entropy": 1})
        self.assertEqual([result.selected_index for result in results], [1, 1])


if __name__ == "__main__":
    unittest.main()
