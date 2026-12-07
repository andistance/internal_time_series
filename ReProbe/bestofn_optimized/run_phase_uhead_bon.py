"""Phase-level ReProbe UHead scoring and nested-subset Best-of-N evaluation."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence

from bestofn_optimized.phase_uhead_bon import evaluate_best_of_n
from bestofn_optimized.phase_uhead_distributed import (
    resolve_gpu_groups,
    run_forward_scoring_stage,
)
from bestofn_optimized.phase_uhead_forward import forward_scoring_worker
from bestofn_optimized.phase_uhead_io import (
    RolloutJob,
    atomic_write_jsonl,
    build_output_records,
    cache_directories,
    forward_cache_paths,
    has_forward_cache,
    load_rollout_jobs,
    read_score_cache,
    remove_forward_cache,
    score_cache_path,
    write_final_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Teacher-force saved Qwen3 rollouts, score every step with a ReProbe "
            "UHead, aggregate phase-frontier scores, and evaluate nested Best-of-N."
        )
    )
    parser.add_argument("--summary_jsonl", "--summary-jsonl", required=True)
    parser.add_argument("--steps_jsonl", "--steps-jsonl", required=True)
    parser.add_argument("--model_path", "--model-path", required=True)
    parser.add_argument("--uhead_path", "--uhead-path", required=True)
    parser.add_argument("--output_dir", "--output-dir", required=True)

    parser.add_argument("--N", type=int, default=8, help="Maximum rollout slots per sample")
    parser.add_argument("--ns", type=int, nargs="+", default=None)
    parser.add_argument("--n_trials", "--n-trials", type=int, default=1)
    parser.add_argument("--eval_seed", "--eval-seed", type=int, default=42)

    parser.add_argument(
        "--gpus",
        default=None,
        help="DP groups separated by ';', TP devices inside a group separated by ','",
    )
    parser.add_argument(
        "--tensor_parallel_size",
        "--tensor-parallel-size",
        "--tp_size",
        type=int,
        default=1,
    )
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--cache_dtype", "--cache-dtype", default="float16")
    parser.add_argument("--max_length", "--max-length", type=int, default=32768)
    parser.add_argument(
        "--attention_query_chunk_size",
        "--attention-query-chunk-size",
        type=int,
        default=64,
    )
    parser.add_argument(
        "--logit_chunk_size", "--logit-chunk-size", type=int, default=16
    )
    parser.add_argument(
        "--uhead_claim_batch_size",
        "--uhead-claim-batch-size",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--uhead_attention_query_chunk_size",
        "--uhead-attention-query-chunk-size",
        type=int,
        default=64,
        help=(
            "Query rows processed at once inside the claim UHead Transformer. "
            "All keys/values are still used; smaller values reduce peak VRAM."
        ),
    )
    parser.add_argument(
        "--trust_remote_code",
        "--trust-remote-code",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Debug: limit total rollouts")
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    positive = {
        "N": args.N,
        "n_trials": args.n_trials,
        "tensor_parallel_size": args.tensor_parallel_size,
        "max_length": args.max_length,
        "attention_query_chunk_size": args.attention_query_chunk_size,
        "logit_chunk_size": args.logit_chunk_size,
        "uhead_claim_batch_size": args.uhead_claim_batch_size,
        "uhead_attention_query_chunk_size": args.uhead_attention_query_chunk_size,
    }
    invalid = [name for name, value in positive.items() if int(value) < 1]
    if invalid:
        raise ValueError(f"These arguments must be positive: {', '.join(invalid)}")
    if args.limit is not None and args.limit < 1:
        raise ValueError("limit must be positive")


def _write_manifests(jobs: Sequence[RolloutJob], args: argparse.Namespace) -> None:
    directories = cache_directories(args.output_dir)
    forward_records: List[Dict[str, Any]] = []
    score_records: List[Dict[str, Any]] = []
    for job in sorted(jobs, key=lambda value: value.key):
        tensor_path, metadata_path = forward_cache_paths(args.output_dir, job)
        if tensor_path.exists() and metadata_path.exists():
            try:
                record = json.loads(metadata_path.read_text(encoding="utf-8"))
                if record.get("complete"):
                    forward_records.append(record)
            except (OSError, json.JSONDecodeError):
                pass
        score_path = score_cache_path(args.output_dir, job)
        if score_path.exists():
            try:
                record = json.loads(score_path.read_text(encoding="utf-8"))
                if record.get("complete"):
                    score_records.append(record)
            except (OSError, json.JSONDecodeError):
                pass
    atomic_write_jsonl(directories["root"] / "forward_manifest.jsonl", forward_records)
    atomic_write_jsonl(directories["root"] / "scoring_manifest.jsonl", score_records)


def main() -> None:
    args = parse_args()
    _validate_args(args)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir = str(output_dir)

    jobs = load_rollout_jobs(args.summary_jsonl, args.steps_jsonl, args.limit)
    gpu_groups = resolve_gpu_groups(args.gpus, int(args.tensor_parallel_size))
    print(
        "[INFO] Forward DP groups: "
        + ";".join(gpu_groups)
        + f" (requested TP size={args.tensor_parallel_size})"
    )
    print(
        "[INFO] Prompt mode: Qwen3 chat template + fixed PROMPT_SUFFIX + enable_thinking=True"
    )

    valid_jobs = [job for job in jobs if not job.input_error]
    input_errors = {
        job.key: job.input_error for job in jobs if job.input_error is not None
    }

    if args.resume:
        score_done = {
            job.key
            for job in valid_jobs
            if read_score_cache(
                args.output_dir, job, args, check_fingerprint=False
            )
            is not None
        }
    else:
        score_done = set()

    for job in valid_jobs:
        if job.key not in score_done:
            continue
        try:
            remove_forward_cache(args.output_dir, job)
        except OSError as exc:
            print(
                f"[cache cleanup] {job.key} already has a complete score but its "
                f"forward cache could not be removed: {exc!r}"
            )

    if args.resume:
        forward_done = {
            job.key
            for job in valid_jobs
            if job.key not in score_done
            and has_forward_cache(
                args.output_dir, job, args, check_fingerprint=False
            )
        }
    else:
        forward_done = set()

    scoring_pending = [job for job in valid_jobs if job.key not in score_done]
    forward_pending = [
        job for job in scoring_pending if job.key not in forward_done
    ]
    print(
        f"[resume] {len(score_done)} scored rollouts and {len(forward_done)} forward "
        f"caches reusable; {len(forward_pending)} forward rollouts pending."
    )
    forward_errors, score_errors = run_forward_scoring_stage(
        scoring_pending,
        forward_pending,
        gpu_groups,
        forward_scoring_worker,
        args,
    )
    _write_manifests(jobs, args)

    errors = []
    for key, error in sorted(input_errors.items()):
        errors.append(
            {"sample_idx": key[0], "sequence_idx": key[1], "stage": "input", "error": error}
        )
    for key, error in sorted(forward_errors.items()):
        errors.append(
            {"sample_idx": key[0], "sequence_idx": key[1], "stage": "forward", "error": error}
        )
    for key, error in sorted(score_errors.items()):
        errors.append(
            {"sample_idx": key[0], "sequence_idx": key[1], "stage": "scoring", "error": error}
        )
    atomic_write_jsonl(cache_directories(args.output_dir)["root"] / "errors.jsonl", errors)

    summaries, steps, checkpoints = build_output_records(jobs, args.output_dir, args)
    write_final_jsonl(args.output_dir, summaries, steps, checkpoints)
    valid_count = sum(bool(record.get("valid_for_selection")) for record in summaries)
    if valid_count == 0:
        raise RuntimeError(
            "No rollout received a complete ReProbe score; final JSONL files contain error records."
        )
    evaluate_best_of_n(args, summaries)
    print(
        f"Done. Scored {valid_count}/{len(jobs)} rollouts. Results: {args.output_dir}"
    )


if __name__ == "__main__":
    main()

