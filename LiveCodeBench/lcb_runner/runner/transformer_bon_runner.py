from __future__ import annotations

import hashlib
import math
import random
import sys
from pathlib import Path
from typing import Any

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.transformer_bon import (  # noqa: E402
    BestOfNConfig,
    BestOfNService,
    DatasetProgress,
    JsonlResultStore,
)
from lcb_runner.runner.transformer_bon_adapter import (  # noqa: E402
    LiveCodeBenchCodeGenerationAdapter,
)
from lcb_runner.utils.scenarios import Scenario  # noqa: E402


AGGREGATIONS = ("product", "min", "mean", "last")


class TransformerBoNRunner:
    """Generate N candidates once, then evaluate nested n/aggregation views."""

    def __init__(self, args, model, *, service=None, result_store=None) -> None:
        self.args = args
        self.model = model
        # Both services share the same generation and entropy stages.  The
        # PRM service only replaces stage-three scoring and emits the same four
        # aggregate score columns, so nested selection below is unchanged.
        if service is not None:
            self.service = service
        else:
            config_kwargs = dict(
                model_path=args.bon_model_path,
                checkpoint_path=args.bon_checkpoint_path,
                n=args.bon_N,
                output_aggregation="product",
                chat_template=args.bon_chat_template,
                enable_thinking=args.bon_enable_thinking,
                training_metrics_json=args.bon_training_metrics_json,
                transformer_type=args.bon_transformer_type,
                fold_index=args.bon_fold_index,
                value_device=args.bon_value_device,
                scoring_batch_size=args.bon_scoring_batch_size,
                candidate_batch_size=args.bon_candidate_batch_size,
                max_tokens=args.bon_max_tokens,
                max_model_len=args.bon_max_model_len,
                temperature=args.bon_temperature,
                top_p=args.bon_top_p,
                logprobs=args.bon_logprobs,
                tensor_parallel_size=args.bon_tensor_parallel_size,
                gpu_memory_utilization=args.bon_gpu_memory_utilization,
                dtype=args.bon_dtype,
                trust_remote_code=args.bon_trust_remote_code,
                num_segments=args.bon_num_segments,
                entropy_threshold=args.bon_entropy_threshold,
                phase_partition_algorithm=getattr(args, "bon_phase_partition_algorithm", "original"),
                high_entropy_ratio=getattr(args, "bon_high_entropy_ratio", None),
                target_phase_tokens=getattr(args, "bon_target_phase_tokens", None),
                entropy_chunk_size=args.bon_entropy_chunk_size,
                entropy_model_path=args.bon_entropy_model_path,
                entropy_device_map=args.bon_entropy_device_map,
                save_token_entropies=not args.bon_no_save_token_entropies,
                seed=args.bon_seed,
                gpu_groups=args.bon_gpus,
                performance_profile=args.bon_performance_profile,
                reproducibility_mode=args.bon_reproducibility_mode,
                model_transition=args.bon_model_transition,
                value_residency=args.bon_value_residency,
                generation_max_active_jobs=args.bon_generation_max_active_jobs,
                staging_flush_records=args.bon_staging_flush_records,
                legacy_script_path=args.bon_legacy_script_path,
                vllm_cache_mode=args.bon_vllm_cache_mode,
                vllm_cache_root=args.bon_vllm_cache_root,
                vllm_enforce_eager=args.bon_vllm_enforce_eager,
                generation_worker_startup_timeout=args.bon_generation_worker_startup_timeout,
            )
            if args.bon_scoring_backend == "prm":
                from scripts.transformer_bon import (  # noqa: E402
                    PRMBestOfNConfig,
                    PRMBestOfNService,
                )

                config_kwargs.update(
                    # The base config keeps this field for common metadata;
                    # PRM scoring does not load a confidence-Transformer
                    # checkpoint, matching the GPQA/BBH/NaturalPlan runners.
                    checkpoint_path=(
                        args.bon_checkpoint_path or args.bon_prm_model_path
                    ),
                    prm_model_path=args.bon_prm_model_path,
                    prm_name=args.bon_prm_name,
                    prm_device=args.bon_prm_device,
                    prm_dtype=args.bon_prm_dtype,
                    prm_max_length=args.bon_prm_max_length,
                    prm_positive_token=args.bon_prm_positive_token,
                    prm_phase_marker=args.bon_prm_phase_marker,
                    prm_phase_separator=args.bon_prm_phase_separator,
                    prm_system_prompt=args.bon_prm_system_prompt,
                    prm_trust_remote_code=args.bon_prm_trust_remote_code,
                    prm_gpus=args.bon_prm_gpus,
                    prm_tensor_parallel_size=args.bon_prm_tensor_parallel_size,
                )
                self.service = PRMBestOfNService(PRMBestOfNConfig(**config_kwargs))
            else:
                self.service = BestOfNService(BestOfNConfig(**config_kwargs))
        self.result_store = result_store or JsonlResultStore(
            args.bon_output_dir,
            resume=args.bon_resume,
            overwrite=args.bon_overwrite,
        )
        self.adapter = LiveCodeBenchCodeGenerationAdapter(
            args.release_version,
            raw_prompt=args.bon_chat_template == "raw",
        )
        self._candidate_records_by_question_id: dict[str, list[dict[str, Any]]] = {}
        self._progress: dict[str, DatasetProgress] = {}

    @staticmethod
    def _json_score(score: Any) -> float | None:
        try:
            value = float(score)
        except (TypeError, ValueError):
            return None
        return value if math.isfinite(value) else None

    @staticmethod
    def _stable_seed(sample_id: str, seed: int) -> int:
        digest = hashlib.sha256(sample_id.encode("utf-8")).digest()
        return (int.from_bytes(digest[:8], byteorder="big") ^ int(seed)) & ((1 << 63) - 1)

    def _remember_result(self, result) -> None:
        # Persist every candidate so every later n/aggregation selection can be
        # labeled after the official evaluator runs.
        self.result_store.write_top_k_result(
            result,
            k=result.n,
            evaluated_candidates=None,
        )
        self._candidate_records_by_question_id[str(result.request.sample_id)] = [
            dict(candidate.summary_record) for candidate in result.candidates
        ]

    def _remember_stored_request(self, request) -> None:
        records = self.result_store.load_request_records(request.request_id)
        if len(records) != self.args.bon_N:
            raise RuntimeError(
                f"Incomplete BoN records for {request.request_id}: "
                f"expected {self.args.bon_N}, found {len(records)}"
            )
        records.sort(key=lambda record: int(record["sequence_idx"]))
        self._candidate_records_by_question_id[str(request.sample_id)] = records

    def _on_stage_start(self, stage: str, total: int) -> None:
        # Close the previous stage before showing the next one so the four
        # rollout-level bars appear sequentially instead of competing for the
        # same terminal line.
        for previous_stage, previous in list(self._progress.items()):
            if previous_stage != stage:
                previous.close()
                self._progress.pop(previous_stage, None)
        old = self._progress.pop(stage, None)
        if old is not None:
            old.close()
        descriptions = {
            "generation": "LiveCodeBench BoN generation",
            "entropy": "LiveCodeBench BoN entropy",
            "phase": "LiveCodeBench BoN phase partition",
            "scoring": "LiveCodeBench BoN scoring",
        }
        self._progress[stage] = DatasetProgress(
            total,
            description=descriptions.get(stage, f"LiveCodeBench BoN {stage}"),
            unit="rollout",
        )

    def _on_rollout_complete(self, stage: str) -> None:
        progress = self._progress.get(stage)
        if progress is not None:
            progress.update()

    def run_main(self, benchmark: list, format_prompt: callable) -> list[list[str]]:
        if self.args.scenario != Scenario.codegeneration:
            raise ValueError("Transformer BoN supports only codegeneration")
        requests = [
            self.adapter.build_request(problem, format_prompt)
            for problem in benchmark
        ]
        completed = set()
        if self.args.bon_resume:
            for request in requests:
                if self.result_store.is_request_complete(
                    request.request_id, self.args.bon_N
                ):
                    from scripts.transformer_bon.generation_prefix import within_generation_limit
                    if not within_generation_limit(self.result_store.load_request_records(request.request_id), self.args.bon_max_tokens):
                        continue
                    completed.add(request.request_id)
                    self._remember_stored_request(request)

        try:
            for result in self.service.generate_and_select_many(
                requests,
                staging_dir=self.args.bon_output_dir,
                resume=self.args.bon_resume,
                overwrite=self.args.bon_overwrite,
                skip_request_ids=completed,
                on_stage_start=self._on_stage_start,
                on_rollout_complete=self._on_rollout_complete,
            ):
                self._remember_result(result)
        finally:
            for progress in list(self._progress.values()):
                progress.close()
            self._progress.clear()

        missing = [
            str(problem.question_id)
            for problem in benchmark
            if len(self._candidate_records_by_question_id.get(str(problem.question_id), []))
            != self.args.bon_N
        ]
        if missing:
            raise RuntimeError(
                "Every sample must have exactly bon_N candidates; "
                "missing/incomplete: " + ", ".join(missing[:20])
            )

        # ``ns`` is always present when launched through the current parser.
        # Keep the original direct-runner contract for older callers/tests
        # that construct an argparse namespace themselves.
        if not hasattr(self.args, "ns"):
            return [
                [
                    str(record.get("full_output") or "")
                    for record in self._legacy_ranked_records(
                        str(problem.question_id)
                    )
                ]
                for problem in benchmark
            ]

        primary_n = max(self.args.ns)
        return [
            [self.selection_for(str(problem.question_id), "product", primary_n)["full_output"]]
            for problem in benchmark
        ]

    def selection_for(self, question_id: str, aggregation: str, n: int) -> dict[str, Any]:
        if aggregation not in AGGREGATIONS:
            raise ValueError(f"Unknown BoN aggregation: {aggregation}")
        if not 1 <= n <= self.args.bon_N:
            raise ValueError(f"n must satisfy 1 <= n <= {self.args.bon_N}")
        records = self._candidate_records_by_question_id[str(question_id)]
        by_sequence = {int(record["sequence_idx"]): record for record in records}
        missing = sorted(set(range(self.args.bon_N)).difference(by_sequence))
        if missing:
            raise RuntimeError(
                f"Missing rollout records for {question_id}: {missing}"
            )
        sequence_indices = list(range(self.args.bon_N))
        rng = random.Random(self._stable_seed(str(question_id), self.args.bon_seed))
        rng.shuffle(sequence_indices)
        subset = sequence_indices[:n]
        score_key = f"{aggregation}_score"

        def sort_key(sequence_idx: int) -> tuple[int, float, int]:
            value = self._json_score(by_sequence[sequence_idx].get(score_key))
            if value is None:
                return (1, 0.0, sequence_idx)
            return (0, -value, sequence_idx)

        selected_idx = min(subset, key=sort_key)
        selected = dict(by_sequence[selected_idx])
        selected.update(
            {
                "nested_n": int(n),
                "aggregation": aggregation,
                "nested_subset_sequence_indices": subset,
                "bon_rank": 1,
                "selected_by_bon": True,
                "selected_for_pass_at_k": True,
                "pass_at_k_position": 0,
                "selected_score": selected.get(score_key),
            }
        )
        return selected

    def metadata_for_selection(self, question_id: str, aggregation: str, n: int) -> dict[str, Any]:
        selected = self.selection_for(question_id, aggregation, n)
        return {
            "request_id": selected.get("request_id"),
            "N": self.args.bon_N,
            "n": n,
            "K": 1,
            "aggregation": aggregation,
            "nested_subset_sequence_indices": selected["nested_subset_sequence_indices"],
            "ranked_selections": [
                {
                    "bon_rank": 1,
                    "candidate_key": selected["candidate_key"],
                    "sequence_idx": int(selected["sequence_idx"]),
                    "score": self._json_score(selected.get(f"{aggregation}_score")),
                }
            ],
        }

    def metadata_for_question(self, question_id: str) -> dict[str, Any]:
        if not hasattr(self.args, "ns"):
            ranked = self._legacy_ranked_records(question_id)
            return {
                "request_id": ranked[0].get("request_id") if ranked else None,
                "N": self.args.bon_N,
                "K": len(ranked),
                "aggregation": getattr(self.args, "bon_aggregation", "product"),
                "ranked_selections": [
                    {
                        "bon_rank": rank,
                        "candidate_key": record["candidate_key"],
                        "sequence_idx": int(record["sequence_idx"]),
                        "score": self._json_score(
                            record.get(
                                f"{getattr(self.args, 'bon_aggregation', 'product')}_score"
                            )
                        ),
                    }
                    for rank, record in enumerate(ranked, start=1)
                ],
            }
        return self.metadata_for_selection(question_id, "product", max(self.args.ns))

    def _legacy_ranked_records(self, question_id: str) -> list[dict[str, Any]]:
        """Return the old top-K view for pre-``--ns`` direct callers."""
        aggregation = getattr(self.args, "bon_aggregation", "product")
        score_key = f"{aggregation}_score"

        def sort_key(record: dict[str, Any]) -> tuple[int, float, int]:
            value = self._json_score(record.get(score_key))
            valid = bool(record.get("valid_for_selection")) and value is not None
            return (
                0 if valid else 1,
                -value if valid and value is not None else 0.0,
                int(record["sequence_idx"]),
            )

        records = self._candidate_records_by_question_id[str(question_id)]
        return sorted(records, key=sort_key)[: int(self.args.pass_k)]

    def close(self) -> None:
        self.service.close()


def update_bon_correctness(output_dir: str | Path, eval_rows: list[dict]) -> None:
    store = JsonlResultStore(output_dir, resume=True)
    updates: dict[str, bool | None] = {}
    for row in eval_rows:
        metadata = row.get("best_of_n")
        if not metadata:
            continue
        selections = metadata.get("ranked_selections", [])
        grades = row.get("graded_list", [])
        if len(selections) != len(grades):
            raise ValueError(f"BoN linkage mismatch for question {row.get('question_id')}")
        for selection, grade in zip(selections, grades):
            updates[str(selection["candidate_key"])] = None if grade is None else bool(grade)
    if updates:
        store.update_evaluated_candidates(updates)
