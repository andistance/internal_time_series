"""Input, cache, and output helpers for phase-level ReProbe evaluation.

The two source JSONL files are keyed by ``(sample_idx, sequence_idx)``.  All
checkpoint decisions in this module use that full key; no resume path assumes
that completed rollout indices form a contiguous prefix.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


CACHE_VERSION = 1
SCORE_VERSION = 1
PROMPT_SUFFIX = (
    "\nLet's reason step by step. Enclose the reasoning process within "
    "<think>...</think>, then summarize it and present the final answer "
    "within \\boxed{}."
)


@dataclass
class RolloutJob:
    sample_idx: int
    sequence_idx: int
    problem: str
    full_output: str
    is_correct: bool
    summary_record: Dict[str, Any]
    steps_record: Dict[str, Any]
    steps: List[Dict[str, Any]]
    phase_end_indices: List[int]
    phase_ranges: List[List[int]]
    source_fingerprint: str
    input_error: Optional[str] = None

    @property
    def key(self) -> Tuple[int, int]:
        return self.sample_idx, self.sequence_idx

    @property
    def cache_stem(self) -> str:
        return f"sample_{self.sample_idx}_rollout_{self.sequence_idx}"


def iter_jsonl(path: os.PathLike[str] | str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected an object at {path}:{line_no}")
            yield value


def _records_by_key(path: os.PathLike[str] | str) -> Dict[Tuple[int, int], Dict[str, Any]]:
    records: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for record in iter_jsonl(path):
        try:
            key = int(record["sample_idx"]), int(record["sequence_idx"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Record in {path} has no valid candidate key") from exc
        if key in records:
            raise ValueError(f"Duplicate candidate {key} in {path}")
        records[key] = record
    return records


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def stable_hash(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def path_signature(path_or_id: str) -> Dict[str, Any]:
    """Return a cheap signature for a local checkpoint or a remote model id."""
    path = Path(path_or_id).expanduser()
    if not path.exists():
        return {"id": str(path_or_id), "kind": "model_id"}
    if path.is_file():
        stat = path.stat()
        return {
            "path": str(path.resolve()),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
    important = []
    exact_names = {
        "config.json",
        "config.yaml",
        "generation_config.json",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "weights.pth",
    }
    weight_suffixes = (".safetensors", ".bin", ".pth")
    for child in sorted(path.iterdir(), key=lambda value: value.name):
        if not child.is_file():
            continue
        if child.name not in exact_names and not child.name.endswith(weight_suffixes):
            continue
        stat = child.stat()
        important.append((child.name, stat.st_size, stat.st_mtime_ns))
    return {"path": str(path.resolve()), "files": important}


def build_prompt(problem: str, tokenizer) -> str:
    """Reproduce the prompt used by the existing Qwen3 forward script."""
    messages = [{"role": "user", "content": str(problem) + PROMPT_SUFFIX}]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
    except TypeError as exc:
        raise RuntimeError(
            "The Qwen3 tokenizer chat template must support enable_thinking=True"
        ) from exc


def _phase_ranges_from_frontiers(
    summary_record: Mapping[str, Any], steps: Sequence[Mapping[str, Any]], phase_ends: Sequence[int]
) -> List[List[int]]:
    """Build 1-based ranges whose endpoints are exactly frontier value 2."""
    existing_by_end: Dict[int, List[int]] = {}
    for raw in summary_record.get("phase_ranges") or []:
        if isinstance(raw, (list, tuple)) and len(raw) == 2:
            try:
                start, end = int(raw[0]), int(raw[1])
            except (TypeError, ValueError):
                continue
            if 1 <= start <= end <= len(steps):
                existing_by_end[end] = [start, end]

    starts = [
        index + 1
        for index, step in enumerate(steps)
        if int(step.get("phase_frontier", 1)) == 0
    ]
    ranges: List[List[int]] = []
    previous_end = 0
    for zero_based_end in phase_ends:
        end = zero_based_end + 1
        existing = existing_by_end.get(end)
        if existing is not None and existing[0] > previous_end:
            current = existing
        else:
            possible = [value for value in starts if previous_end < value <= end]
            start = possible[-1] if possible else previous_end + 1
            current = [start, end]
        ranges.append(current)
        previous_end = end
    return ranges


def load_rollout_jobs(
    summary_jsonl: os.PathLike[str] | str,
    steps_jsonl: os.PathLike[str] | str,
    limit: Optional[int] = None,
) -> List[RolloutJob]:
    summaries = _records_by_key(summary_jsonl)
    step_records = _records_by_key(steps_jsonl)
    if not summaries:
        raise ValueError("summary_jsonl is empty")

    jobs: List[RolloutJob] = []
    keys = sorted(summaries)
    if limit is not None:
        keys = keys[: int(limit)]
    for key in keys:
        summary = copy.deepcopy(summaries[key])
        steps_record = copy.deepcopy(step_records.get(key, {}))
        steps = copy.deepcopy(steps_record.get("steps") or [])
        full_output = summary.get("full_output")
        if full_output is None:
            full_output = "\n\n".join(str(step.get("step", "")) for step in steps)
        full_output = str(full_output or "")

        phase_ends = [
            index
            for index, step in enumerate(steps)
            if int(step.get("phase_frontier", 1)) == 2
        ]
        ranges = _phase_ranges_from_frontiers(summary, steps, phase_ends)

        errors: List[str] = []
        if key not in step_records:
            errors.append("No matching steps.jsonl record")
        if not full_output:
            errors.append("Empty full_output")
        if not steps:
            errors.append("No steps")
        if steps and not phase_ends:
            errors.append("No step with phase_frontier == 2")

        source_fingerprint = stable_hash(
            {
                "sample_idx": key[0],
                "sequence_idx": key[1],
                "problem": summary.get("problem", steps_record.get("problem", "")),
                "full_output": full_output,
                "steps": [
                    {
                        "step": step.get("step"),
                        "first_token_index": step.get("first_token_index"),
                        "phase_frontier": step.get("phase_frontier"),
                    }
                    for step in steps
                ],
            }
        )
        jobs.append(
            RolloutJob(
                sample_idx=key[0],
                sequence_idx=key[1],
                problem=str(summary.get("problem", steps_record.get("problem", ""))),
                full_output=full_output,
                is_correct=bool(summary.get("is_correct", steps_record.get("is_correct", False))),
                summary_record=summary,
                steps_record=steps_record,
                steps=steps,
                phase_end_indices=phase_ends,
                phase_ranges=ranges,
                source_fingerprint=source_fingerprint,
                input_error="; ".join(errors) if errors else None,
            )
        )

    extra_steps = sorted(set(step_records) - set(summaries))
    if extra_steps:
        raise ValueError(
            f"steps_jsonl contains {len(extra_steps)} candidates absent from summary_jsonl; "
            f"first extra key: {extra_steps[0]}"
        )
    return jobs


def cache_directories(output_dir: os.PathLike[str] | str) -> Dict[str, Path]:
    root = Path(output_dir) / "_reprobe_cache"
    paths = {
        "root": root,
        "forward": root / "forward",
        "scores": root / "scores",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def forward_cache_paths(output_dir: os.PathLike[str] | str, job: RolloutJob) -> Tuple[Path, Path]:
    directory = cache_directories(output_dir)["forward"]
    return directory / f"{job.cache_stem}.pt", directory / f"{job.cache_stem}.json"


def score_cache_path(output_dir: os.PathLike[str] | str, job: RolloutJob) -> Path:
    return cache_directories(output_dir)["scores"] / f"{job.cache_stem}.json"


def forward_fingerprint(job: RolloutJob, args: Any) -> str:
    return stable_hash(
        {
            "cache_version": CACHE_VERSION,
            "source": job.source_fingerprint,
            "prompt_suffix": PROMPT_SUFFIX,
            "enable_thinking": True,
            "model": path_signature(args.model_path),
            "uhead_features": path_signature(args.uhead_path),
            "dtype": args.dtype,
            "cache_dtype": args.cache_dtype,
            "max_length": args.max_length,
            "attention_query_chunk_size": args.attention_query_chunk_size,
            "logit_chunk_size": args.logit_chunk_size,
        }
    )


def scoring_fingerprint(job: RolloutJob, args: Any) -> str:
    return stable_hash(
        {
            "score_version": SCORE_VERSION,
            "forward": forward_fingerprint(job, args),
            "uhead": path_signature(args.uhead_path),
            "quality_transform": "1-sigmoid(logit)",
        }
    )


def _read_json_if_complete(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) and value.get("complete") is True else None


def has_forward_cache(
    output_dir: os.PathLike[str] | str,
    job: RolloutJob,
    args: Any,
    *,
    check_fingerprint: bool = True,
) -> bool:
    tensor_path, metadata_path = forward_cache_paths(output_dir, job)
    metadata = _read_json_if_complete(metadata_path)
    return bool(
        tensor_path.exists()
        and metadata
        and (
            not check_fingerprint
            or metadata.get("fingerprint") == forward_fingerprint(job, args)
        )
    )


def read_score_cache(
    output_dir: os.PathLike[str] | str,
    job: RolloutJob,
    args: Any,
    *,
    check_fingerprint: bool = True,
) -> Optional[Dict[str, Any]]:
    value = _read_json_if_complete(score_cache_path(output_dir, job))
    if value and (
        not check_fingerprint
        or value.get("fingerprint") == scoring_fingerprint(job, args)
    ):
        return value
    return None


def atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_write_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def save_forward_cache(
    output_dir: os.PathLike[str] | str,
    job: RolloutJob,
    args: Any,
    tensors: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> None:
    import torch

    tensor_path, metadata_path = forward_cache_paths(output_dir, job)
    temporary = tensor_path.with_name(tensor_path.name + f".{os.getpid()}.tmp")
    torch.save(dict(tensors), temporary)
    os.replace(temporary, tensor_path)
    record = dict(metadata)
    record.update(
        {
            "complete": True,
            "fingerprint": forward_fingerprint(job, args),
            "sample_idx": job.sample_idx,
            "sequence_idx": job.sequence_idx,
            "tensor_file": tensor_path.name,
        }
    )
    # The metadata marker is written last; a tensor without this marker is an
    # interrupted cache and is deliberately ignored on resume.
    atomic_write_json(metadata_path, record)


def load_forward_cache(
    output_dir: os.PathLike[str] | str,
    job: RolloutJob,
    args: Any,
    *,
    check_fingerprint: bool = True,
):
    import torch

    if not has_forward_cache(
        output_dir, job, args, check_fingerprint=check_fingerprint
    ):
        raise FileNotFoundError(f"No complete forward cache for {job.key}")
    tensor_path, metadata_path = forward_cache_paths(output_dir, job)
    try:
        tensors = torch.load(tensor_path, map_location="cpu", weights_only=True)
    except TypeError:
        tensors = torch.load(tensor_path, map_location="cpu")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return tensors, metadata


def remove_forward_cache(output_dir: os.PathLike[str] | str, job: RolloutJob) -> None:
    """Remove a rollout's forward cache after its score cache is durable.

    The metadata completion marker is removed first so an interruption between
    the two unlinks can never make a partial forward cache look reusable.
    """

    tensor_path, metadata_path = forward_cache_paths(output_dir, job)
    metadata_path.unlink(missing_ok=True)
    tensor_path.unlink(missing_ok=True)


def save_score_cache(
    output_dir: os.PathLike[str] | str,
    job: RolloutJob,
    args: Any,
    result: Mapping[str, Any],
) -> None:
    record = dict(result)
    record.update(
        {
            "complete": True,
            "fingerprint": scoring_fingerprint(job, args),
            "sample_idx": job.sample_idx,
            "sequence_idx": job.sequence_idx,
        }
    )
    atomic_write_json(score_cache_path(output_dir, job), record)


def aggregate_phase_scores(scores: Sequence[float]) -> Dict[str, float]:
    if not scores:
        raise ValueError("No phase scores")
    values = [float(value) for value in scores]
    if any(not math.isfinite(value) for value in values):
        raise ValueError("Non-finite phase score")
    product = 1.0
    for value in values:
        product *= min(1.0, max(1e-12, value))
    return {
        "product_score": float(product),
        "min_score": float(min(values)),
        "mean_score": float(sum(values) / len(values)),
        "last_score": float(values[-1]),
    }


def _error_records(job: RolloutJob, error: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    summary = copy.deepcopy(job.summary_record)
    summary.update(
        {
            "phase_ranges": job.phase_ranges,
            "phase_scores": [],
            "product_score": None,
            "min_score": None,
            "mean_score": None,
            "last_score": None,
            "valid_for_selection": False,
            "score_source": "reprobe_uhead",
            "error": str(error),
        }
    )
    steps_record = copy.deepcopy(job.steps_record)
    steps_record.setdefault("sample_idx", job.sample_idx)
    steps_record.setdefault("sequence_idx", job.sequence_idx)
    steps_record.setdefault("steps", copy.deepcopy(job.steps))
    steps_record["valid_for_selection"] = False
    steps_record["score_source"] = "reprobe_uhead"
    steps_record["error"] = str(error)
    return summary, steps_record


def build_output_records(
    jobs: Sequence[RolloutJob], output_dir: os.PathLike[str] | str, args: Any
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    summaries: List[Dict[str, Any]] = []
    steps_output: List[Dict[str, Any]] = []
    checkpoints: List[Dict[str, Any]] = []

    for job in sorted(jobs, key=lambda value: value.key):
        result = read_score_cache(
            output_dir,
            job,
            args,
            check_fingerprint=not bool(getattr(args, "resume", False)),
        )
        if job.input_error or not result or result.get("status") != "success":
            error = job.input_error or (result or {}).get("error") or "ReProbe scoring did not complete"
            summary, step_record = _error_records(job, error)
            summaries.append(summary)
            steps_output.append(step_record)
            checkpoints.append(
                {
                    "sample_idx": job.sample_idx,
                    "sequence_idx": job.sequence_idx,
                    "expected_phase_count": len(job.phase_end_indices),
                    "phase_scores_by_index": {},
                    "status": "error",
                    "error": str(error),
                }
            )
            continue

        logits = [float(value) for value in result["step_logits"]]
        uncertainties = [float(value) for value in result["step_uncertainties"]]
        qualities = [float(value) for value in result["step_quality_scores"]]
        phase_scores = [float(value) for value in result["phase_scores"]]
        if not (len(logits) == len(uncertainties) == len(qualities) == len(job.steps)):
            error = "Cached step score count does not match input"
            summary, step_record = _error_records(job, error)
            summaries.append(summary)
            steps_output.append(step_record)
            checkpoints.append(
                {
                    "sample_idx": job.sample_idx,
                    "sequence_idx": job.sequence_idx,
                    "expected_phase_count": len(job.phase_end_indices),
                    "phase_scores_by_index": {},
                    "status": "error",
                    "error": error,
                }
            )
            continue

        final_scores = aggregate_phase_scores(phase_scores)
        summary = copy.deepcopy(job.summary_record)
        summary.pop("error", None)
        summary.update(
            {
                "phase_ranges": copy.deepcopy(job.phase_ranges),
                "phase_scores": phase_scores,
                **final_scores,
                "valid_for_selection": True,
                "score_source": "reprobe_uhead",
                "uhead_path": str(args.uhead_path),
            }
        )

        step_record = copy.deepcopy(job.steps_record)
        step_record.pop("error", None)
        step_list = copy.deepcopy(job.steps)
        for index, step in enumerate(step_list):
            step.update(
                {
                    "reprobe_uhead_logit": logits[index],
                    "reprobe_uncertainty_score": uncertainties[index],
                    "reprobe_step_score": qualities[index],
                    "trajectory_model_step_score": qualities[index],
                }
            )
        for phase_index, (end_index, score) in enumerate(zip(job.phase_end_indices, phase_scores)):
            cumulative = aggregate_phase_scores(phase_scores[: phase_index + 1])
            step_list[end_index].update(
                {
                    "phase_index": phase_index,
                    "prm_phase_score": score,
                    "reprobe_phase_score": score,
                    "phase_quality_score": score,
                    "phase_product_score": cumulative["product_score"],
                    "phase_min_score": cumulative["min_score"],
                    "phase_mean_score": cumulative["mean_score"],
                    "phase_last_score": cumulative["last_score"],
                }
            )
        step_record["steps"] = step_list
        step_record["valid_for_selection"] = True
        step_record["score_source"] = "reprobe_uhead"
        step_record["uhead_path"] = str(args.uhead_path)

        summaries.append(summary)
        steps_output.append(step_record)
        checkpoints.append(
            {
                "sample_idx": job.sample_idx,
                "sequence_idx": job.sequence_idx,
                "expected_phase_count": len(phase_scores),
                "phase_scores_by_index": {
                    str(index): score for index, score in enumerate(phase_scores)
                },
                "status": "complete",
            }
        )
    return summaries, steps_output, checkpoints


def write_final_jsonl(
    output_dir: os.PathLike[str] | str,
    summaries: Sequence[Mapping[str, Any]],
    steps: Sequence[Mapping[str, Any]],
    checkpoints: Sequence[Mapping[str, Any]],
) -> None:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    atomic_write_jsonl(directory / "summary.jsonl", summaries)
    atomic_write_jsonl(directory / "steps.jsonl", steps)
    atomic_write_jsonl(directory / "phase_scores_checkpoint.jsonl", checkpoints)

