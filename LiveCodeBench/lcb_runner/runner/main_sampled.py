from __future__ import annotations

"""LiveCodeBench entry point for explicitly selected rollout slots.

The ordinary Transformer Best-of-N path generates every slot from ``0`` to
``bon_N - 1``.  This entry point keeps the same dataset, prompt, generation,
entropy, scoring, resume, evaluation, and output-record implementations while
running only requested zero-based ``sample_idx:rollout_idx`` pairs.
"""

import argparse
import json
import math
import sys
import threading
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Sequence


WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
LCB_ROOT = Path(__file__).resolve().parents[2]
for import_root in (WORKSPACE_ROOT, LCB_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

import scripts.transformer_bon.engine as _bon_engine
from scripts.transformer_bon import BestOfNCandidate, BestOfNResult
from scripts.transformer_bon.prepared_index import PreparedIndex, PreparedSlots

from lcb_runner.evaluation import extract_instance_results
from lcb_runner.evaluation.compute_code_generation_metrics import codegen_metrics
from lcb_runner.lm_styles import LanguageModel, LMStyle
from lcb_runner.runner.parser import get_args as _get_original_args
from lcb_runner.runner.scenario_router import build_prompt_benchmark, combine_results
from lcb_runner.runner.transformer_bon_runner import (
    TransformerBoNRunner,
    update_bon_correctness,
)
from lcb_runner.utils.path_utils import get_output_path


_ENGINE_PATCH_LOCK = threading.Lock()
_SELECTION_FLAG = "--sample_rollout_pairs"


def parse_sample_rollout_pairs(
    pair_specs: Sequence[str],
    num_samples: int,
    n_candidates: int,
) -> list[tuple[int, int]]:
    """Parse and validate zero-based ``sample_idx:rollout_idx`` selectors."""

    parsed: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for spec in pair_specs:
        for raw_pair in str(spec).split(","):
            pair = raw_pair.strip()
            if not pair:
                continue
            parts = pair.split(":")
            if len(parts) != 2:
                raise ValueError(
                    f"Invalid {_SELECTION_FLAG} value {pair!r}; "
                    "expected SAMPLE_IDX:ROLLOUT_IDX"
                )
            try:
                sample_idx, rollout_idx = (int(value) for value in parts)
            except ValueError as error:
                raise ValueError(
                    f"Invalid {_SELECTION_FLAG} value {pair!r}; "
                    "both indices must be integers"
                ) from error
            if not 0 <= sample_idx < num_samples:
                raise ValueError(
                    f"sample_idx {sample_idx} is outside [0, {num_samples})"
                )
            if not 0 <= rollout_idx < n_candidates:
                raise ValueError(
                    f"rollout_idx {rollout_idx} is outside [0, {n_candidates})"
                )
            key = (sample_idx, rollout_idx)
            if key not in seen:
                seen.add(key)
                parsed.append(key)
    if not parsed:
        raise ValueError(f"{_SELECTION_FLAG} must select at least one pair")
    return parsed


def _extract_selection_args(argv: Sequence[str]) -> tuple[list[str], list[str]]:
    """Remove the sampled-only option before invoking the original parser."""

    pair_specs: list[str] = []
    remaining: list[str] = []
    index = 0
    while index < len(argv):
        token = str(argv[index])
        if token.startswith(_SELECTION_FLAG + "="):
            pair_specs.append(token.split("=", 1)[1])
            index += 1
            continue
        if token != _SELECTION_FLAG:
            remaining.append(token)
            index += 1
            continue
        index += 1
        start = index
        while index < len(argv) and not str(argv[index]).startswith("-"):
            pair_specs.append(str(argv[index]))
            index += 1
        if index == start:
            raise ValueError(f"{_SELECTION_FLAG} requires at least one pair")
    return pair_specs, remaining


def get_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Run the unchanged LiveCodeBench parser plus one sampled-only option."""

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    try:
        pair_specs, original_argv = _extract_selection_args(raw_argv)
    except ValueError as error:
        argparse.ArgumentParser(prog=Path(sys.argv[0]).name).error(str(error))
        raise AssertionError("argparse.error must exit")

    previous_argv = sys.argv
    sys.argv = [previous_argv[0], *original_argv]
    try:
        try:
            args = _get_original_args()
        except SystemExit as error:
            if error.code == 0 and any(
                token in {"-h", "--help"} for token in original_argv
            ):
                print(
                    "\nSampled rollout selection:\n"
                    "  --sample_rollout_pairs SAMPLE:ROLLOUT "
                    "[SAMPLE:ROLLOUT ...]\n"
                    "      Zero-based pairs; comma-separated pairs are also accepted."
                )
            raise
    finally:
        sys.argv = previous_argv

    if not pair_specs:
        argparse.ArgumentParser(prog=Path(previous_argv[0]).name).error(
            f"the following arguments are required: {_SELECTION_FLAG}"
        )
    args.sample_rollout_pairs = pair_specs
    return args


class _SampledService:
    """Expose selected rollout holes to either Transformer or PRM service."""

    def __init__(
        self,
        service: Any,
        rollout_indices_by_request: dict[str, set[int]],
    ) -> None:
        self._service = service
        self.config = service.config
        self._rollout_indices_by_request = {
            request_id: set(indices)
            for request_id, indices in rollout_indices_by_request.items()
        }

    def close(self) -> None:
        self._service.close()

    def _scoring_total(
        self,
        requests: Sequence[Any],
        skipped: set[str],
    ) -> int:
        checkpoint: dict[tuple[str, int], Any] = {}
        checkpoint_loader = getattr(self._service, "_load_prm_checkpoint", None)
        if checkpoint_loader is not None:
            checkpoint = checkpoint_loader()
        return sum(
            1
            for request in requests
            if request.request_id not in skipped
            for sequence_idx in self._rollout_indices_by_request[request.request_id]
            if (request.request_id, sequence_idx) not in checkpoint
            or getattr(checkpoint, "lengths", {}).get(
                (request.request_id, sequence_idx), 0
            )
            > self.config.max_tokens
        )

    def generate_and_select_many(
        self,
        requests: Sequence[Any],
        **kwargs: Any,
    ) -> Iterator[BestOfNResult]:
        request_list = list(requests)
        selected = self._rollout_indices_by_request
        unknown = {
            request.request_id for request in request_list
        }.difference(selected)
        if unknown:
            raise ValueError(
                "Missing sampled rollout selection for requests: "
                + ", ".join(sorted(unknown))
            )

        with _ENGINE_PATCH_LOCK:
            original_iter = _bon_engine._iter_stage_request_entries
            original_index = _bon_engine._stage_records_index
            original_prepared_loader = _bon_engine.load_benchmark_prepared
            had_scoring_hook = "scoring_rollout_total" in self._service.__dict__
            original_scoring_hook = self._service.__dict__.get(
                "scoring_rollout_total"
            )

            def iter_selected_stage_entries(path: Path) -> Iterator[dict[str, Any]]:
                for entry in original_iter(path):
                    request_id = str(entry["request_id"])
                    allowed = selected.get(request_id)
                    if allowed is None:
                        yield entry
                        continue
                    records = [
                        record
                        for record in entry.get("records", [])
                        if int(record["sequence_idx"]) in allowed
                    ]
                    if records:
                        yield {"request_id": request_id, "records": records}

            def sampled_stage_index(
                path: Path,
            ) -> dict[str, dict[int, dict[str, Any]]]:
                indexed = original_index(path)
                for request in request_list:
                    records = indexed.setdefault(request.request_id, {})
                    allowed = selected[request.request_id]
                    for sequence_idx in range(self.config.n):
                        if sequence_idx not in allowed:
                            records.setdefault(sequence_idx, {})
                return indexed

            class SampledPreparedSlots(PreparedSlots):
                """Make unrequested slots look complete without decoding them."""

                def __init__(self, allowed: set[int], n: int) -> None:
                    super().__init__()
                    self.allowed = set(allowed)
                    self.n = int(n)

                def __contains__(self, key: object) -> bool:
                    try:
                        sequence_idx = int(key)
                    except (TypeError, ValueError):
                        return False
                    return sequence_idx not in self.allowed or super().__contains__(
                        sequence_idx
                    )

                def __iter__(self):
                    return iter(
                        sorted(
                            set(self.locations).union(
                                set(range(self.n)).difference(self.allowed)
                            )
                        )
                    )

                def __len__(self) -> int:
                    return len(set(iter(self)))

                def read_all(self, keys):
                    return super().read_all(
                        key for key in keys if int(key) in self.allowed
                    )

            def load_sampled_prepared(*loader_args, **loader_kwargs):
                loaded = original_prepared_loader(*loader_args, **loader_kwargs)
                if not isinstance(loaded, PreparedIndex):
                    return loaded
                for request in request_list:
                    previous = loaded.get(request.request_id)
                    slots = SampledPreparedSlots(
                        selected[request.request_id], self.config.n
                    )
                    if previous is not None:
                        slots.locations.update(previous.locations)
                    loaded[request.request_id] = slots
                return loaded

            _bon_engine._iter_stage_request_entries = iter_selected_stage_entries
            _bon_engine._stage_records_index = sampled_stage_index
            _bon_engine.load_benchmark_prepared = load_sampled_prepared
            self._service.scoring_rollout_total = self._scoring_total
            try:
                yield from self._service.generate_and_select_many(
                    request_list,
                    **kwargs,
                )
            finally:
                _bon_engine._iter_stage_request_entries = original_iter
                _bon_engine._stage_records_index = original_index
                _bon_engine.load_benchmark_prepared = original_prepared_loader
                if had_scoring_hook:
                    self._service.scoring_rollout_total = original_scoring_hook
                else:
                    self._service.__dict__.pop("scoring_rollout_total", None)


def _sampled_result(
    result: BestOfNResult,
    allowed_indices: set[int],
) -> BestOfNResult:
    candidates = [
        candidate
        for candidate in result.candidates
        if candidate.sequence_idx in allowed_indices
    ]
    returned = {candidate.sequence_idx for candidate in candidates}
    if returned != allowed_indices:
        raise RuntimeError(
            f"Sampled candidates are incomplete for {result.request.request_id}; "
            f"expected={sorted(allowed_indices)}, returned={sorted(returned)}"
        )
    ranked = sorted(
        candidates,
        key=lambda candidate: (
            0 if math.isfinite(candidate.score) else 1,
            -candidate.score if math.isfinite(candidate.score) else 0.0,
            candidate.sequence_idx,
        ),
    )
    selectable = [
        candidate
        for candidate in ranked
        if math.isfinite(candidate.score)
        and candidate.summary_record.get("valid_for_selection")
    ]
    selected: BestOfNCandidate = selectable[0] if selectable else ranked[0]
    return BestOfNResult(
        request=result.request,
        aggregation=result.aggregation,
        selected_index=selected.sequence_idx,
        selected_candidate_key=selected.candidate_key,
        selected_text=selected.text,
        selected_score=selected.score,
        candidates=candidates,
    )


def _json_score(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _sampled_metadata(
    request_id: str,
    records: list[dict[str, Any]],
    bon_n: int,
) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "N": int(bon_n),
        "n": len(records),
        "K": len(records),
        "aggregation": "product",
        "sampled_rollout_indices": [
            int(record["sequence_idx"]) for record in records
        ],
        "ranked_selections": [
            {
                "bon_rank": position,
                "candidate_key": record["candidate_key"],
                "sequence_idx": int(record["sequence_idx"]),
                "score": _json_score(record.get("product_score")),
            }
            for position, record in enumerate(records, start=1)
        ],
    }


def _remove_sparse_aggregate_outputs(output_dir: str | Path) -> None:
    directory = Path(output_dir).expanduser().resolve()
    for name in ("metrics.csv", "metrics.png"):
        path = directory / name
        if path.exists():
            path.unlink()
    for path in directory.glob("details_*.csv"):
        path.unlink()


def _generate_sampled_candidates(
    args: argparse.Namespace,
    model: LanguageModel,
    benchmark: list[Any],
    format_prompt: Any,
    selected_by_sample: dict[int, set[int]],
) -> tuple[list[Any], dict[str, list[dict[str, Any]]], TransformerBoNRunner]:
    selected_sample_indices = sorted(selected_by_sample)
    selected_problems = [benchmark[index] for index in selected_sample_indices]
    runner = TransformerBoNRunner(args, model)
    try:
        requests = [
            runner.adapter.build_request(problem, format_prompt)
            for problem in selected_problems
        ]
        selected_by_request = {
            request.request_id: set(selected_by_sample[sample_idx])
            for request, sample_idx in zip(requests, selected_sample_indices)
        }
        pending_by_request = {
            request_id: set(indices)
            for request_id, indices in selected_by_request.items()
        }
        completed_requests: set[str] = set()
        if args.bon_resume:
            for request in requests:
                stored_indices = {
                    int(record["sequence_idx"])
                    for record in runner.result_store.load_request_records(
                        request.request_id
                    )
                    if int(record.get("num_generated_tokens", 0))
                    <= int(args.bon_max_tokens)
                }
                pending_by_request[request.request_id].difference_update(
                    stored_indices
                )
                if not pending_by_request[request.request_id]:
                    completed_requests.add(request.request_id)

        runner.service = _SampledService(runner.service, pending_by_request)
        try:
            for raw_result in runner.service.generate_and_select_many(
                requests,
                staging_dir=args.bon_output_dir,
                resume=args.bon_resume,
                overwrite=args.bon_overwrite,
                skip_request_ids=completed_requests,
                on_stage_start=runner._on_stage_start,
                on_rollout_complete=runner._on_rollout_complete,
            ):
                result = _sampled_result(
                    raw_result,
                    pending_by_request[raw_result.request.request_id],
                )
                runner._remember_result(result)
        finally:
            for progress in list(runner._progress.values()):
                progress.close()
            runner._progress.clear()

        records_by_question_id: dict[str, list[dict[str, Any]]] = {}
        for request in requests:
            selected_indices = selected_by_request[request.request_id]
            records = [
                record
                for record in runner.result_store.load_request_records(
                    request.request_id
                )
                if int(record["sequence_idx"]) in selected_indices
            ]
            records.sort(key=lambda record: int(record["sequence_idx"]))
            returned_indices = {
                int(record["sequence_idx"]) for record in records
            }
            if returned_indices != selected_indices:
                raise RuntimeError(
                    f"Final sampled outputs are incomplete for "
                    f"{request.request_id}; "
                    f"expected={sorted(selected_indices)}, "
                    f"returned={sorted(returned_indices)}"
                )
            records_by_question_id[str(request.sample_id)] = records
        return selected_problems, records_by_question_id, runner
    except BaseException:
        runner.close()
        raise


def _write_official_outputs(
    args: argparse.Namespace,
    model: LanguageModel,
    problems: list[Any],
    records_by_question_id: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    generated_outputs = [
        [
            str(record.get("full_output") or "")
            for record in records_by_question_id[str(problem.question_id)]
        ]
        for problem in problems
    ]
    combined_results = combine_results(
        args.scenario,
        generated_outputs,
        model,
        args.cot_code_execution,
    )
    save_results = []
    for problem, (outputs, extracted) in zip(problems, combined_results):
        records = records_by_question_id[str(problem.question_id)]
        record = problem.insert_output(outputs, extracted)
        record["best_of_n"] = _sampled_metadata(
            str(records[0]["request_id"]),
            records,
            args.bon_N,
        )
        save_results.append(record)
    save_results.sort(key=lambda row: row["question_id"])

    output_path = Path(get_output_path(model.model_repr, args))
    if args.bon_overwrite:
        for stale in (
            output_path.with_name(output_path.stem + "_eval.json"),
            output_path.with_name(output_path.stem + "_eval_all.json"),
        ):
            if stale.exists():
                stale.unlink()
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(save_results, handle, indent=4)

    result: dict[str, Any] = {
        "output_path": str(output_path),
        "eval_path": None,
        "eval_all_path": None,
    }
    if not args.evaluate:
        return result

    # The upstream evaluator assumes every problem has the same generation
    # count. Sparse selection may choose different counts per problem, so feed
    # it one rollout per flattened sample and regroup the unchanged results.
    flat_samples: list[dict[str, Any]] = []
    flat_generations: list[list[str]] = []
    flat_problem_indices: list[int] = []
    for problem_index, (problem, (_, extracted)) in enumerate(
        zip(problems, combined_results)
    ):
        evaluation_sample = problem.get_evaluation_sample()
        for code in extracted:
            flat_samples.append(evaluation_sample)
            flat_generations.append([code])
            flat_problem_indices.append(problem_index)
    metrics = codegen_metrics(
        flat_samples,
        flat_generations,
        k_list=[1],
        num_process_evaluate=args.num_process_evaluate,
        timeout=args.timeout,
    )
    flat_graded = extract_instance_results(metrics[1])
    graded: list[list[bool]] = [[] for _ in problems]
    evaluation_metadata: list[list[Any]] = [[] for _ in problems]
    for flat_index, problem_index in enumerate(flat_problem_indices):
        graded[problem_index].append(bool(flat_graded[flat_index][0]))
        evaluation_metadata[problem_index].append(metrics[2][flat_index][0])
    eval_rows = []
    for problem, (outputs, extracted), graded_list, metadata in zip(
        problems,
        combined_results,
        graded,
        evaluation_metadata,
    ):
        records = records_by_question_id[str(problem.question_id)]
        row = problem.insert_output_evaluation(
            outputs,
            extracted,
            graded_list,
            metadata=metadata,
        )
        row["best_of_n"] = _sampled_metadata(
            str(records[0]["request_id"]),
            records,
            args.bon_N,
        )
        eval_rows.append(row)
    eval_rows.sort(key=lambda row: row["question_id"])

    eval_path = output_path.with_name(output_path.stem + "_eval.json")
    eval_all_path = output_path.with_name(output_path.stem + "_eval_all.json")
    with eval_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=4)
    with eval_all_path.open("w", encoding="utf-8") as handle:
        json.dump(eval_rows, handle, indent=4)
    update_bon_correctness(args.bon_output_dir, eval_rows)
    result["eval_path"] = str(eval_path)
    result["eval_all_path"] = str(eval_all_path)
    return result


def _run_transformer_bon_sampled(
    args: argparse.Namespace,
    model: LanguageModel,
    benchmark: list[Any],
    format_prompt: Any,
) -> dict[str, Any]:
    try:
        selected_pairs = parse_sample_rollout_pairs(
            args.sample_rollout_pairs,
            len(benchmark),
            args.bon_N,
        )
    except ValueError as error:
        argparse.ArgumentParser(prog=Path(sys.argv[0]).name).error(str(error))
        raise AssertionError("argparse.error must exit")

    selected_by_sample: dict[int, set[int]] = defaultdict(set)
    for sample_idx, rollout_idx in selected_pairs:
        selected_by_sample[sample_idx].add(rollout_idx)

    args.n = max(args.ns)
    if args.bon_overwrite:
        _remove_sparse_aggregate_outputs(args.bon_output_dir)

    runner: TransformerBoNRunner | None = None
    try:
        problems, records_by_question_id, runner = _generate_sampled_candidates(
            args,
            model,
            benchmark,
            format_prompt,
            selected_by_sample,
        )
        output_paths = _write_official_outputs(
            args,
            model,
            problems,
            records_by_question_id,
        )
    finally:
        if runner is not None:
            runner.close()

    return {
        "selected_pairs": selected_pairs,
        "selected_samples": len(selected_by_sample),
        "selected_rollouts": len(selected_pairs),
        "summary_jsonl": str(
            Path(args.bon_output_dir).expanduser().resolve() / "summary.jsonl"
        ),
        "steps_jsonl": str(
            Path(args.bon_output_dir).expanduser().resolve() / "steps.jsonl"
        ),
        **output_paths,
    }


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = get_args(argv)
    if args.generation_backend != "transformer_bon":
        raise ValueError(
            "main_sampled.py requires --generation_backend transformer_bon"
        )

    model = LanguageModel(
        model_name=args.bon_model_path,
        model_repr=args.bon_effective_model_repr,
        model_style=LMStyle.OpenAIChat,
        release_date=datetime(1970, 1, 1),
    )
    benchmark, format_prompt = build_prompt_benchmark(args)
    if args.debug:
        print(f"Running with {len(benchmark)} instances in debug mode")
        benchmark = benchmark[:15]

    outputs = _run_transformer_bon_sampled(
        args,
        model,
        benchmark,
        format_prompt,
    )
    print(f"Selected samples: {outputs['selected_samples']}")
    print(f"Selected rollouts: {outputs['selected_rollouts']}")
    print(f"Summary: {outputs['summary_jsonl']}")
    print(f"Steps: {outputs['steps_jsonl']}")
    print(f"LiveCodeBench output: {outputs['output_path']}")
    return outputs


if __name__ == "__main__":
    main()
