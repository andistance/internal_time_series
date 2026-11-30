#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Best-of-N evaluation of the FoVer PRM on phase-partitioned rollouts.

The input summary.jsonl/steps.jsonl are produced by
3_best_of_n_via_phases_scores_qwen(3).py.  Every phase is scored as a growing
prefix (problem + phases through that phase); FoVer's final step score is used
for that prefix, then phase scores are aggregated with product/min/mean/last
and the highest-scoring rollout is selected.  The output file names and
JSON/CSV fields match the original evaluator.  Optional DP+TP PRM scoring is
enabled with ``--prm_tensor_parallel_size`` and
``--prm_gpu_groups`` (for example ``0,1;2,3``).  A separate
``phase_scores_checkpoint.jsonl`` stores phase-indexed intermediate scores so
out-of-order DP completion remains resumable.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing as mp
import os
import queue
import random
import traceback
import time
from contextlib import contextmanager
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


# Support both direct execution and package-based imports.
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.transformer_bon import standalone_prm as _prm_runtime
_PRM_BACKEND = 'fover'

AGGREGATIONS = ("product", "min", "mean", "last")
SCORE_KEYS = {"product": "product_score", "min": "min_score", "mean": "mean_score", "last": "last_score"}


def reap_prm_processes(
    processes: Sequence[Any],
    *,
    graceful_timeout: float = 2.0,
    terminate_timeout: float = 5.0,
) -> None:
    """Bound worker cleanup so a PRM error cannot hang the shell script."""

    for _, process in processes:
        try:
            process.join(timeout=graceful_timeout)
        except (AssertionError, OSError):
            pass
    for _, process in processes:
        try:
            if process.is_alive():
                process.terminate()
        except (AssertionError, OSError):
            pass
    for _, process in processes:
        try:
            process.join(timeout=terminate_timeout)
        except (AssertionError, OSError):
            pass
    for _, process in processes:
        try:
            if process.is_alive() and hasattr(process, "kill"):
                process.kill()
                process.join(timeout=1.0)
        except (AssertionError, OSError):
            pass


def iter_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected an object at {path}:{line_no}")
            _prm_runtime.require_success(value)
            yield value


def write_jsonl(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    for record in records:
        _prm_runtime.require_success(record)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def atomic_write_jsonl(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    """Atomically write a checkpoint so an interrupted run remains usable."""
    temporary_path = path.with_name(path.name + ".tmp")
    write_jsonl(temporary_path, records)
    os.replace(temporary_path, path)


def read_jsonl_by_candidate(path: Path) -> Dict[Tuple[int, int], Dict[str, Any]]:
    """Read candidate-keyed JSONL, tolerating an incomplete final line."""
    if not path.exists():
        return {}
    records: Dict[Tuple[int, int], Dict[str, Any]] = {}
    lines = path.read_text(encoding="utf-8").splitlines()
    for line_no, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            if line_no == len(lines):
                break
            raise ValueError(f"Invalid JSON at {path}:{line_no}")
        _prm_runtime.require_success(record)
        key = (int(record["sample_idx"]), int(record["sequence_idx"]))
        records[key] = record
    return records


def read_phase_checkpoint(path: Path) -> Dict[Tuple[int, int], Dict[str, Any]]:
    """Read the DP-safe phase checkpoint keyed by candidate identity.

    A checkpoint line is deliberately independent of its physical line order:
    workers in different DP groups finish batches at different times.  The
    latest line for a ``(sample_idx, sequence_idx)`` key wins, and each line
    stores phase scores by phase index rather than as an order-sensitive list.
    This makes interrupted DP+TP runs resumable even when results arrive out
    of order.
    """
    if not path.exists():
        return {}
    records: Dict[Tuple[int, int], Dict[str, Any]] = {}
    lines = path.read_text(encoding="utf-8").splitlines()
    for line_no, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            if line_no == len(lines):
                break
            raise ValueError(f"Invalid JSON at {path}:{line_no}")
        if not isinstance(record, dict):
            raise ValueError(f"Expected an object at {path}:{line_no}")
        _prm_runtime.require_success(record)
        try:
            key = (int(record["sample_idx"]), int(record["sequence_idx"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid candidate key at {path}:{line_no}") from exc
        raw_scores = record.get("phase_scores_by_index", {})
        if not isinstance(raw_scores, dict):
            raise ValueError(f"Invalid phase_scores_by_index at {path}:{line_no}")
        normalized_scores: Dict[str, float] = {}
        for raw_index, raw_value in raw_scores.items():
            try:
                phase_index = int(raw_index)
                value = safe_float(raw_value)
            except (TypeError, ValueError):
                continue
            if phase_index >= 0 and math.isfinite(value):
                normalized_scores[str(phase_index)] = float(value)
        normalized = dict(record)
        normalized["sample_idx"] = key[0]
        normalized["sequence_idx"] = key[1]
        normalized["phase_scores_by_index"] = normalized_scores
        try:
            normalized["expected_phase_count"] = int(record.get("expected_phase_count", 0))
        except (TypeError, ValueError):
            normalized["expected_phase_count"] = 0
        records[key] = normalized
    return records


def write_phase_checkpoint(
    path: Path,
    scores_by_key: Dict[Tuple[int, int], Dict[int, float]],
    expected_counts: Dict[Tuple[int, int], int],
    completed_keys: Optional[Sequence[Tuple[int, int]]] = None,
    errors: Optional[Dict[Tuple[int, int], str]] = None,
    *, _append: bool = False,
) -> None:
    """Atomically write a key-addressed DP/TP phase checkpoint.

    Only finite scores are persisted.  ``phase_scores_by_index`` is a JSON
    object so a batch from one worker can be merged with a batch from another
    worker without relying on arrival order.  The final summary.jsonl and
    steps.jsonl remain in their original legacy format; this file is solely a
    resumable intermediate index.
    """
    completed = set(completed_keys or ())
    errors = errors or {}
    _prm_runtime.check_errors(errors)
    records: List[Dict[str, Any]] = []
    # Do not materialize an empty line for every not-yet-started candidate.
    # Candidates enter the checkpoint only after at least one score (or an
    # error) has been observed; ``expected_counts`` is still used to annotate
    # those keyed records.
    keys = set(scores_by_key) | completed | set(errors)
    for key in sorted(keys):
        score_map = scores_by_key.get(key, {})
        finite_scores = {
            str(int(index)): float(value)
            for index, value in sorted(score_map.items())
            if math.isfinite(safe_float(value))
        }
        expected = int(expected_counts.get(key, 0))
        status = "complete" if key in completed else "partial"
        record: Dict[str, Any] = {
            "sample_idx": int(key[0]),
            "sequence_idx": int(key[1]),
            "expected_phase_count": expected,
            "phase_scores_by_index": finite_scores,
            "status": status,
        }
        records.append(record)
    if _append:
        with path.open("a", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    else:
        atomic_write_jsonl(path, records)


def record_has_complete_scores(record: Optional[Dict[str, Any]]) -> bool:
    """Whether a checkpointed summary is safe to reuse for selection."""
    if not record or not record.get("valid_for_selection", False):
        return False
    required = ("product_score", "min_score", "mean_score", "last_score")
    return all(math.isfinite(safe_float(record.get(key))) for key in required)


def aggregate_phase_scores(scores: Sequence[float]) -> Dict[str, float]:
    if not scores:
        raise ValueError("No phase scores")
    values = np.asarray(scores, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("Non-finite phase score")
    clipped = np.clip(values, 1e-12, 1.0)
    return {
        "product_score": float(np.exp(np.log(clipped).sum())),
        "min_score": float(values.min()),
        "mean_score": float(values.mean()),
        "last_score": float(values[-1]),
    }


def safe_float(value: Any, default: float = np.nan) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def split_steps(full_output: Any, separator: str = "\n\n") -> List[str]:
    text = "" if full_output is None else str(full_output)
    return [part.strip() for part in text.split(separator) if part.strip()]


def phase_prefixes(
    record: Dict[str, Any], separator: str = "\n\n", build_prefixes: bool = True
) -> Tuple[List[str], List[List[int]]]:
    parts = split_steps(record.get("full_output", ""), separator)
    ranges = record.get("phase_ranges") or []
    if not parts or not ranges:
        raise ValueError("record has no full_output steps or phase_ranges")
    prefixes: List[str] = []
    normalized: List[List[int]] = []
    for phase_range in ranges:
        if not isinstance(phase_range, (list, tuple)) or len(phase_range) != 2:
            raise ValueError(f"Invalid phase range: {phase_range!r}")
        start, end = int(phase_range[0]), int(phase_range[1])
        if not (1 <= start <= end <= len(parts)):
            raise ValueError(f"Phase range {phase_range} outside 1..{len(parts)}")
        # PRM sees the complete reasoning prefix ending at this phase.
        if build_prefixes:
            prefixes.append(separator.join(parts[:end]))
        normalized.append([start, end])
    return prefixes, normalized


class _LegacyHFPRMScorer:
    """Adapter for common HF sequence/token classification and causal PRMs.

    Qwen's process PRM is slightly different from a normal sequence
    classifier: it expects the Qwen chat template and scores the positions of
    the ``<extra_0>`` step-separator token.  The scorer therefore accepts both
    plain strings (for generic PRMs) and structured ``{"problem", "assistant"}``
    records (for Qwen process PRMs).
    """

    def __init__(self, model_path: str, device: str = "auto", dtype: str = "auto",
                 trust_remote_code: bool = True, max_length: int = 4096,
                 positive_token: Optional[str] = None,
                 system_prompt: Optional[str] = None) -> None:
        from transformers import (AutoConfig, AutoModel, AutoModelForCausalLM,
                                  AutoModelForSequenceClassification,
                                  AutoModelForTokenClassification, AutoTokenizer)
        self.max_length = int(max_length)
        self.system_prompt = system_prompt or ""
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token or self.tokenizer.unk_token
        # We use left padding so the final marker stays at the same absolute
        # position in a batch.  Do not use attention_mask.sum()-1 below: that
        # is the right-padding formula and points into the left padding.
        self.tokenizer.padding_side = "left"
        self.tokenizer.truncation_side = "left"
        self.config = AutoConfig.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        # The released Qwen2.5-Math-PRM custom config omits pad_token_id even
        # though its modeling code reads config.pad_token_id while creating
        # the embedding layer.  Fill it from the tokenizer and pass this exact
        # config object to from_pretrained instead of letting AutoModel reload
        # a fresh, incomplete Qwen2RMConfig.
        if getattr(self.config, "pad_token_id", None) is None:
            self.config.pad_token_id = self.tokenizer.pad_token_id
        configured_limit = getattr(self.config, "max_position_embeddings", None)
        if configured_limit and self.max_length > int(configured_limit):
            print(
                f"[WARN] PRM max_length={self.max_length} exceeds the checkpoint's "
                f"max_position_embeddings={configured_limit}; long inputs may be unsupported."
            )
        architecture_names = [
            str(name) for name in (getattr(self.config, "architectures", []) or [])
        ]
        architectures = " ".join(architecture_names).lower()
        is_qwen_process_reward = any(
            name.lower() == "qwen2forprocessrewardmodel"
            for name in architecture_names
        )
        classes = []
        if "tokenclassification" in architectures:
            classes.append(AutoModelForTokenClassification)
        if "sequenceclassification" in architectures:
            classes.append(AutoModelForSequenceClassification)
        if "causallm" in architectures or "forcausallm" in architectures:
            classes.append(AutoModelForCausalLM)
        classes += [AutoModelForTokenClassification, AutoModelForSequenceClassification,
                    AutoModelForCausalLM, AutoModel]
        self.model = None
        errors: List[str] = []
        kwargs: Dict[str, Any] = {"trust_remote_code": trust_remote_code}
        if dtype != "auto":
            kwargs["torch_dtype"] = getattr(torch, dtype)
        if device == "auto" and torch.cuda.is_available():
            kwargs["device_map"] = "auto"

        if is_qwen_process_reward:
            # The Qwen PRM exposes the exact custom class through auto_map.
            # AutoModel resolves and instantiates Qwen2ForProcessRewardModel.
            try:
                self.model = AutoModel.from_pretrained(
                    model_path, config=self.config, **_prm_runtime.model_load_kwargs(kwargs)
                )
                self.model_class = self.model.__class__.__name__
            except Exception as exc:
                errors.append(f"Qwen2ForProcessRewardModel: {exc}")
        else:
            seen = set()
            for cls in classes:
                if cls in seen:
                    continue
                seen.add(cls)
                try:
                    self.model = cls.from_pretrained(model_path, **_prm_runtime.model_load_kwargs(kwargs))
                    self.model_class = cls.__name__
                    break
                except Exception as exc:
                    errors.append(f"{cls.__name__}: {exc}")
        if self.model is None:
            raise RuntimeError("Could not load PRM with supported HF classes:\n" + "\n".join(errors))
        self.model.eval()
        self.device = self._resolve_device(device)
        # Without device_map, from_pretrained leaves every weight on the CPU, so
        # an explicit --prm_device (e.g. cuda:4) never actually placed the model
        # on the GPU and batches moved to self.device crashed / produced no scores.
        if "device_map" not in kwargs and self.device.type != "cpu":
            self.model.to(self.device)
        self.kind = self._infer_kind()
        self.step_separator_id: Optional[int] = None
        if self.kind == "process_reward":
            separator_ids = self.tokenizer.encode("<extra_0>", add_special_tokens=False)
            if len(separator_ids) != 1:
                raise RuntimeError(
                    "Qwen process PRM requires <extra_0> to encode as exactly one token; "
                    f"got token ids {separator_ids!r}."
                )
            self.step_separator_id = int(separator_ids[0])
        self._verify_reward_head()
        self.positive_id = self._resolve_positive_id(positive_token)
        print(f"[INFO] PRM model: {model_path} ({self.model_class}, kind={self.kind}, device={self.device})")

    def _resolve_device(self, requested: str) -> torch.device:
        if requested != "auto":
            return torch.device(requested)
        device_map = getattr(self.model, "hf_device_map", None)
        if isinstance(device_map, dict):
            for value in device_map.values():
                if isinstance(value, str) and value not in {"cpu", "disk"}:
                    return torch.device(value)
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _infer_kind(self) -> str:
        name = self.model_class.lower()
        if "qwen2forprocessrewardmodel" in name:
            return "process_reward"
        if "tokenclassification" in name:
            return "token"
        if "sequenceclassification" in name:
            return "sequence"
        if "causallm" in name:
            return "causal"
        # A base model with a classifier/score head is treated as token-level.
        return "base"

    def _verify_reward_head(self) -> None:
        """Fail loudly if the PRM reward head was NOT restored from the checkpoint.

        A warning such as "Some weights ... are newly initialized: ['score.bias',
        'score.weight']" means the local checkpoint does not contain the reward
        head, so every score would be random noise from the default initializer.
        In that situation the checkpoint directory must be re-downloaded
        completely (it must include the score.weight / score.bias tensors of the
        official Qwen2.5-Math-PRM-7B release).
        """
        if self.kind not in {"token", "sequence", "process_reward"}:
            return
        head = getattr(self.model, "score", None)
        if head is None:
            head = getattr(self.model, "classifier", None)
        weight = getattr(head, "weight", None) if head is not None else None
        if weight is None and isinstance(head, torch.nn.Sequential):
            linear_layers = [
                layer for layer in head
                if getattr(layer, "weight", None) is not None
            ]
            if linear_layers:
                weight = linear_layers[-1].weight
        if weight is None:
            raise RuntimeError(
                f"PRM reward head is missing on {self.model_class}; the checkpoint is incomplete.")
        if weight.is_meta:
            name = next(name for name, parameter in head.named_parameters() if parameter is weight)
            weight = _prm_runtime.parameter_storage(head, name)
        weight = weight.detach()
        if not torch.isfinite(weight).all():
            raise RuntimeError("PRM reward head contains non-finite values; the checkpoint is corrupted.")
        std = float(weight.float().std())
        if std <= 1e-6:
            raise RuntimeError(
                "PRM reward head looks uninitialized (near-zero variance). Re-download the full "
                "checkpoint including the score.weight/score.bias tensors.")

    def _resolve_positive_id(self, token: Optional[str]) -> Optional[int]:
        if self.kind not in {"causal", "base"}:
            return None
        if token:
            ids = self.tokenizer.encode(token, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError("--positive_token must encode to exactly one token")
            return int(ids[0])
        for candidate in ("ки", "Ġки", "✓", "correct", " positive"):
            ids = self.tokenizer.encode(candidate, add_special_tokens=False)
            if len(ids) == 1:
                return int(ids[0])
        raise ValueError("Causal PRM requires --positive_token (for example 'ки' for Math-Shepherd-style PRMs)")

    @staticmethod
    def _binary_probability(logits: torch.Tensor, positive_index: int = 1) -> torch.Tensor:
        if logits.shape[-1] == 1:
            return torch.sigmoid(logits[..., 0])
        return torch.softmax(logits, dim=-1)[..., positive_index]

    @torch.inference_mode()
    def _render_input(self, value: Any) -> str:
        if not isinstance(value, dict):
            return str(value)
        problem = "" if value.get("problem") is None else str(value.get("problem"))
        assistant = "" if value.get("assistant") is None else str(value.get("assistant"))
        if self.kind != "process_reward":
            return problem + "\n\n" + assistant

        messages: List[Dict[str, str]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.extend([
            {"role": "user", "content": problem},
            {"role": "assistant", "content": assistant},
        ])
        try:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
        except Exception as exc:
            raise RuntimeError(
                "The Qwen PRM tokenizer does not provide a usable chat template."
            ) from exc

    def _last_nonpad_positions(self, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.tokenizer.padding_side == "left":
            return torch.full(
                (attention_mask.shape[0],), attention_mask.shape[1] - 1,
                dtype=torch.long, device=attention_mask.device,
            )
        return attention_mask.sum(dim=1) - 1

    @torch.inference_mode()
    def score_batch(self, texts: Sequence[Any]) -> List[float]:
        """Score one batch while keeping inference-only temporaries short-lived.

        The process-reward model is a causal transformer.  Its default
        ``use_cache=True`` is useful for autoregressive generation, but is
        wasteful here: scoring a complete prefix does not need KV-cache
        tensors.  Those tensors can be very large at long context lengths and
        make the allocator appear to grow from batch to batch.  Explicitly
        disabling them is therefore important for PRM evaluation.
        """
        rendered = [self._render_input(value) for value in texts]
        encoded = self.tokenizer(
            rendered,
            padding=True,
            truncation=False,
            return_tensors="pt",
        )
        visible_lengths = encoded["attention_mask"].sum(dim=1)
        too_long = (visible_lengths > self.max_length).nonzero(
            as_tuple=False
        ).flatten().tolist()
        if too_long:
            lengths = [int(visible_lengths[index]) for index in too_long]
            raise RuntimeError(
                "PRM input exceeds --prm_max_length without silent truncation; "
                f"rows={too_long}, token_lengths={lengths}, limit={self.max_length}"
            )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        if self.kind == "process_reward" and self.tokenizer.padding_side == "left":
            # The released Qwen2 PRM remote code defaults to sequential
            # position_ids (0..seq_len-1) when none are supplied.  With left
            # padding that shifts the real tokens to different RoPE positions
            # depending on the other rows in the batch.  Recompute positions
            # from the attention mask so every unpadded sequence starts at 0,
            # while padded positions use the same harmless filler value as
            # Qwen's generation helper.
            position_ids = encoded["attention_mask"].long().cumsum(-1) - 1
            position_ids.masked_fill_(encoded["attention_mask"] == 0, 1)
            encoded["position_ids"] = position_ids
        selected = None
        marker_mask = None
        positions = None
        row = None
        try:
            output = self.model(
                **encoded,
                use_cache=False,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True,
            )
        except TypeError:
            # Some non-causal custom PRMs do not expose generation kwargs.
            # Retry the essential cache flag first, then fall back fully for
            # sequence/token models whose forward signature has neither.
            try:
                output = self.model(**encoded, use_cache=False)
            except TypeError:
                output = self.model(**encoded)
        logits = getattr(output, "logits", None)
        if logits is None:
            logits = getattr(output, "scores", None)
        if logits is None:
            raise RuntimeError("PRM output has neither logits nor scores")
        if self.kind == "sequence":
            probs = self._binary_probability(logits, self._positive_class_index(logits.shape[-1]))
        elif self.kind == "process_reward":
            # Qwen2ForProcessRewardModel returns [batch, seq_len, 2] logits.
            # Select the LAST <extra_0> marker, not attention_mask.sum()-1:
            # with left padding the latter points at the wrong absolute index.
            if logits.ndim == 2:
                selected = logits
            else:
                if self.step_separator_id is None:
                    raise RuntimeError("Qwen PRM separator token was not initialized")
                marker_mask = encoded["input_ids"].eq(self.step_separator_id)
                if not marker_mask.any(dim=1).all():
                    missing = (~marker_mask.any(dim=1)).nonzero(as_tuple=False).flatten().tolist()
                    raise RuntimeError(
                        "<extra_0> was truncated or missing from PRM input rows "
                        f"{missing}; increase max_length or inspect truncation."
                    )
                positions = (
                    marker_mask.shape[1] - 1
                    - marker_mask.flip(dims=[1]).float().argmax(dim=1)
                ).to(logits.device)
                row = torch.arange(logits.shape[0], device=logits.device)
                selected = logits[row, positions]
            probs = self._binary_probability(
                selected,
                self._positive_class_index(selected.shape[-1]),
            )
        elif self.kind == "token":
            positions = self._last_nonpad_positions(encoded["attention_mask"]).to(logits.device)
            row = torch.arange(logits.shape[0], device=logits.device)
            if logits.ndim == 2:
                # Some custom PRMs expose one scalar per token instead of two-class logits.
                probs = torch.sigmoid(logits[row, positions])
            else:
                selected = logits[row, positions]
                probs = self._binary_probability(selected, self._positive_class_index(selected.shape[-1]))
        else:
            # Causal PRMs score the next special positive token at the prefix end.
            positions = self._last_nonpad_positions(encoded["attention_mask"]).to(logits.device)
            row = torch.arange(logits.shape[0], device=logits.device)
            selected = logits[row, positions]
            probs = torch.softmax(selected, dim=-1)[:, self.positive_id]
        scores = [float(x) for x in probs.detach().float().cpu().tolist()]
        # Drop forward temporaries; retain the CUDA allocator cache for reuse.
        del output, logits, probs, encoded, rendered
        del selected, marker_mask, positions, row
        return scores

    def _positive_class_index(self, count: int) -> int:
        labels = getattr(self.config, "id2label", {}) or {}
        for index, label in labels.items():
            if any(word in str(label).lower() for word in ("correct", "positive", "true", "yes")):
                return int(index)
        return 1 if count > 1 else 0


class FoVerPRMScorer:
    """Scorer for ``ryokamoi/Qwen-2.5-7B-FoVer-PRM-2026``.

    FoVer is a generative process reward model.  Its official inference
    protocol (the one used in the model card) builds a multi-turn conversation
    in which every solution step is followed by a dummy assistant label
    (``correct``), then reads the logits for the ``correct``/``incorrect``
    tokens at each assistant turn.  A full solution is forwarded once and only
    the scores at the requested phase-end step indices are returned to the
    evaluator.
    """

    def __init__(self, model_path: str, device: str = "auto", dtype: str = "auto",
                 trust_remote_code: bool = True, max_length: int = 4096,
                 positive_token: Optional[str] = None,
                 system_prompt: Optional[str] = None) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        del positive_token, system_prompt  # retained for CLI compatibility
        self.max_length = int(max_length)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=trust_remote_code
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token or self.tokenizer.unk_token
        self.tokenizer.padding_side = "left"
        self.tokenizer.truncation_side = "left"

        kwargs: Dict[str, Any] = {"trust_remote_code": trust_remote_code}
        if dtype != "auto":
            kwargs["torch_dtype"] = getattr(torch, dtype)
        if device == "auto" and torch.cuda.is_available():
            kwargs["device_map"] = "auto"
        self.model = AutoModelForCausalLM.from_pretrained(model_path, **_prm_runtime.model_load_kwargs(kwargs))
        self.model.eval()
        self.device = self._resolve_device(device)
        if "device_map" not in kwargs and self.device.type != "cpu":
            self.model.to(self.device)
        self.model_type = self._infer_model_type(model_path)
        print(
            f"[INFO] FoVer PRM model: {model_path} ({self.model.__class__.__name__}, "
            f"model_type={self.model_type}, device={self.device})"
        )

    def _resolve_device(self, requested: str) -> torch.device:
        if requested != "auto":
            return torch.device(requested)
        device_map = getattr(self.model, "hf_device_map", None)
        if isinstance(device_map, dict):
            for value in device_map.values():
                if isinstance(value, str) and value not in {"cpu", "disk"}:
                    return torch.device(value)
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _infer_model_type(self, model_path: str) -> str:
        name = str(getattr(self.tokenizer, "name_or_path", model_path)).lower()
        config_type = str(getattr(getattr(self.model, "config", None), "model_type", "")).lower()
        if "qwen" in name or "qwen" in config_type:
            return "qwen"
        if "llama" in name or "llama" in config_type:
            return "llama"
        raise ValueError(
            "FoVer score extraction supports Qwen and Llama tokenizers; "
            f"could not infer the model type from {name!r}."
        )

    @staticmethod
    def _fover_input_format(problem: str, solution_steps: List[str]) -> List[Dict[str, str]]:
        if not solution_steps:
            raise ValueError("FoVer PRM requires at least one solution step")
        reference_labels = ["correct"] * len(solution_steps)
        first_step = (
            "** Problem **\n"
            f"{problem}\n\n"
            "** Task **\n"
            "Your task is to evaluate the accuracy of each step in the provided solution to the above question. "
            "For each step, respond with \"correct\" if the reasoning is logically valid and mathematically sound, "
            "or if the step is a general statement or transition that does not contain reasoning. "
            "Respond with \"incorrect\" if the step includes any errors or flawed logic.\n\n"
            "** Sotluion **\n"
            f"{solution_steps[0]}"
        )
        conversation: List[Dict[str, str]] = [
            {"role": "user", "content": first_step},
            {"role": "assistant", "content": reference_labels[0]},
        ]
        for index, step in enumerate(solution_steps[1:], start=1):
            conversation.extend([
                {"role": "user", "content": step},
                {"role": "assistant", "content": reference_labels[index]},
            ])
        return conversation

    def _tokenize_conversation(self, conversation: List[Dict[str, str]]) -> torch.Tensor:
        try:
            inputs = self.tokenizer.apply_chat_template(
                conversation,
                return_tensors="pt",
            )
        except TypeError:
            # Older transformers versions do not forward truncation kwargs from
            # apply_chat_template; preserve the official template unchanged.
            inputs = self.tokenizer.apply_chat_template(
                conversation, return_tensors="pt"
            )
        if not isinstance(inputs, torch.Tensor) or inputs.ndim != 2:
            raise RuntimeError(
                "FoVer tokenizer.apply_chat_template must return a [1, seq_len] tensor"
            )
        if inputs.shape[-1] > self.max_length:
            raise _prm_runtime.InputLengthError(
                "FoVer input exceeds --prm_max_length without silent truncation; "
                f"token_length={int(inputs.shape[-1])}, limit={self.max_length}",
                int(inputs.shape[-1]),
            )
        return inputs

    def _step_token_positions(self, tokenized_prompt: np.ndarray) -> np.ndarray:
        """Return logits positions immediately preceding each dummy label.

        FoVer's post-processing identifies the newline immediately before an
        assistant ``correct`` label.  The structural masks make this robust to
        newlines in the problem/solution text and mirror the repository's
        ``extract_fover_scores`` implementation for Qwen and Llama templates.
        """
        tokenized_prompt = np.asarray(tokenized_prompt)

        def one_token_id(text: str) -> int:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            if len(ids) != 1:
                raise RuntimeError(
                    f"FoVer tokenizer must encode {text!r} as one token; got {ids!r}."
                )
            return int(ids[0])

        candidates: List[np.ndarray] = []
        if self.model_type == "llama":
            target_token_id = one_token_id("\n\n")
            candidates.append(tokenized_prompt == target_token_id)
            assistant_token_id = one_token_id("assistant")
            ids = np.where(tokenized_prompt == assistant_token_id)[0] + 2
            mask = np.zeros_like(tokenized_prompt, dtype=bool)
            ids = ids[(ids >= 0) & (ids < len(mask))]
            mask[ids] = True
            candidates.append(mask)
            end_header_id = one_token_id("<|end_header_id|>")
            ids = np.where(tokenized_prompt == end_header_id)[0] + 1
            mask = np.zeros_like(tokenized_prompt, dtype=bool)
            ids = ids[(ids >= 0) & (ids < len(mask))]
            mask[ids] = True
            candidates.append(mask)
        else:
            target_token_id = one_token_id("\n")
            candidates.append(tokenized_prompt == target_token_id)
            assistant_token_id = one_token_id("assistant")
            ids = np.where(tokenized_prompt == assistant_token_id)[0] + 1
            mask = np.zeros_like(tokenized_prompt, dtype=bool)
            ids = ids[(ids >= 0) & (ids < len(mask))]
            mask[ids] = True
            candidates.append(mask)
            im_start_id = one_token_id("<|im_start|>")
            ids = np.where(tokenized_prompt == im_start_id)[0] + 2
            mask = np.zeros_like(tokenized_prompt, dtype=bool)
            ids = ids[(ids >= 0) & (ids < len(mask))]
            mask[ids] = True
            candidates.append(mask)
        positions = np.where(np.logical_and.reduce(candidates))[0]
        if len(positions) == 0:
            raise RuntimeError(
                "FoVer postprocessing found no assistant label positions; "
                "the chat template or max_length is incompatible with this checkpoint."
            )
        return positions

    def _extract_fover_scores(self, tokenized_prompt: np.ndarray, logits: torch.Tensor, positions=None, pair_ids=None) -> List[float]:
        if positions is None:
            positions = self._step_token_positions(tokenized_prompt)
        position_tensor = torch.as_tensor(positions, dtype=torch.long, device=logits.device)
        selected_logits = logits.index_select(0, position_tensor)
        positive_ids = [pair_ids[1]] if pair_ids is not None else self.tokenizer.encode("correct", add_special_tokens=False)
        negative_ids = [pair_ids[0]] if pair_ids is not None else self.tokenizer.encode("incorrect", add_special_tokens=False)
        if len(positive_ids) != 1 or len(negative_ids) != 1:
            raise RuntimeError(
                "FoVer requires 'correct' and 'incorrect' to each encode as one token; "
                f"got {positive_ids!r} and {negative_ids!r}."
            )
        positive_logits = selected_logits[:, int(positive_ids[0])]
        negative_logits = selected_logits[:, int(negative_ids[0])]
        logits_pair = torch.stack([negative_logits, positive_logits], dim=1)
        return torch.nn.functional.softmax(logits_pair, dim=1)[:, 1].float().cpu().tolist()

    def validate_input_lengths(self, texts: Sequence[Any]) -> None:
        """Validate complete FoVer conversations without running the model."""
        for value in texts:
            if not isinstance(value, dict):
                raise TypeError("FoVer PRM input must be a dict with problem and solution_steps")
            problem = "" if value.get("problem") is None else str(value.get("problem"))
            raw_steps = value.get("solution_steps")
            if not isinstance(raw_steps, list) or not raw_steps:
                raise ValueError("FoVer PRM input has no solution_steps")
            conversation = self._fover_input_format(
                problem, [str(step) for step in raw_steps]
            )
            self._tokenize_conversation(conversation)

    def _prepare_one(self, value):
        if not isinstance(value, dict):
            raise TypeError("FoVer PRM input must be a dict with problem and solution_steps")
        problem = "" if value.get("problem") is None else str(value.get("problem"))
        raw_steps = value.get("solution_steps")
        if not isinstance(raw_steps, list) or not raw_steps:
            raise ValueError("FoVer PRM input has no solution_steps")
        steps = [str(step) for step in raw_steps]
        conversation = self._fover_input_format(problem, steps)
        inputs = self._tokenize_conversation(conversation)
        positions = self._step_token_positions(inputs[0].numpy())
        positive = self.tokenizer.encode("correct", add_special_tokens=False)
        negative = self.tokenizer.encode("incorrect", add_special_tokens=False)
        if len(positive) != 1 or len(negative) != 1:
            raise RuntimeError("FoVer labels must each encode as one token")
        return inputs, value, positions, (negative[0], positive[0])

    @torch.inference_mode()
    def _score_prepared_one(self, prepared):
        inputs, value, positions, pair_ids = prepared
        tokenized_prompt = inputs[0].numpy()
        inputs = inputs.to(self.device)
        try:
            output = self.model(inputs, use_cache=False, return_dict=True)
        except TypeError:
            output = self.model(inputs)
        logits = getattr(output, "logits", None)
        if logits is None:
            raise RuntimeError("FoVer causal PRM output has no logits")
        scores = self._extract_fover_scores(tokenized_prompt, logits[0], positions, pair_ids)
        if not scores:
            raise RuntimeError("FoVer PRM returned no step scores")
        phase_ends = [int(index) for index in (value.get("phase_ends") or [])]
        if not phase_ends:
            return [float(score) for score in scores]
        if any(index < 1 or index > len(scores) for index in phase_ends):
            raise RuntimeError(
                f"FoVer phase end indices {phase_ends} exceed the {len(scores)} extracted step scores"
            )
        return [float(scores[index - 1]) for index in phase_ends]

    def _score_one(self, value):
        return self._score_prepared_one(self._prepare_one(value))


    def prepare_batch(self, texts):
        return [self._prepare_one(value) for value in texts]

    def score_prepared_batch(self, rows):
        return [self._score_prepared_one(row) for row in rows]

    def score_batch(self, texts):
        return self.score_prepared_batch(self.prepare_batch(texts))



# Keep all downstream worker/evaluation code unchanged: it resolves this name
# when constructing the scorer.
HFPRMScorer = FoVerPRMScorer


def build_prm_text(
    problem: Any,
    prefix: str,
    marker: str = "<extra_0>",
    separator: str = "\n\n",
) -> Dict[str, Any]:
    """Build the FoVer structured input while preserving every step boundary.

    ``prefix`` is a plain cumulative prefix separated by ``separator``.  The
    FoVer scorer renders these steps with the official multi-turn chat format.
    ``marker`` is retained in the signature so existing command lines remain
    compatible; FoVer does not use a synthetic marker token.
    """
    problem_text = "" if problem is None else str(problem)
    steps = split_steps(prefix, separator)
    if not steps:
        raise ValueError("PRM prefix is empty")
    del marker
    return {"problem": problem_text, "solution_steps": steps}


def estimate_prm_job_length(job: Tuple[Tuple[int, int], int, Any]) -> int:
    """Cheap host-side length estimate used to reduce batch padding.

    Tokenization is owned by each scoring worker, so sorting by character
    length is intentionally only a heuristic.  It nevertheless keeps very
    short and very long prefixes from sharing a batch as often, which lowers
    the padded sequence length and the corresponding peak activation memory.
    """
    value = job[2]
    if isinstance(value, dict):
        steps = value.get("solution_steps")
        if isinstance(steps, list):
            return len(str(value.get("problem", ""))) + sum(len(str(step)) for step in steps)
        return len(str(value.get("problem", ""))) + len(str(value.get("assistant", "")))
    return len(str(value))


def preflight_prm_input_lengths(
    scorer: HFPRMScorer,
    phase_jobs: Sequence[Tuple[Tuple[int, int], int, Any]],
) -> None:
    from scripts.transformer_bon.standalone_prm_lengths import preflight

    return preflight(scorer, phase_jobs, _PRM_BACKEND)




def score_prm_batch_resilient(scorer: HFPRMScorer, texts: Sequence[Any]) -> List[Any]:
    return _prm_runtime.resilient(scorer, texts)




def expand_phase_batch_scores(
    batch: Sequence[Tuple[Tuple[int, int], int, Any]],
    values: Sequence[Any],
) -> List[Tuple[int, int, int, float]]:
    """Expand one full-solution score vector into phase-indexed payload rows."""
    if len(values) != len(batch):
        raise RuntimeError(
            f"PRM returned {len(values)} results for a batch of {len(batch)}"
        )
    payload: List[Tuple[int, int, int, float]] = []
    for (key, phase_index, _), value in zip(batch, values):
        if isinstance(value, (list, tuple, np.ndarray)):
            for index, score in enumerate(value):
                payload.append((int(key[0]), int(key[1]), int(index), float(score)))
        else:
            payload.append((int(key[0]), int(key[1]), int(phase_index), float(value)))
    return payload


def score_prm_batch_with_candidate_fallback(
    scorer: HFPRMScorer,
    batch: Sequence[Tuple[Tuple[int, int], int, Any]],
) -> Tuple[List[Tuple[int, int, int, float]], List[Tuple[Tuple[int, int], str]]]:
    return _prm_runtime.score_batch(scorer, batch, expand_phase_batch_scores)




def build_phase_scored_records(
    original: Dict[str, Any],
    steps_record: Dict[str, Any],
    phase_scores: Sequence[float],
    phase_ranges: Sequence[Sequence[int]],
    separator: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build the complete legacy-format summary and steps records."""
    final_scores = aggregate_phase_scores(phase_scores)
    summary = copy.deepcopy(original)
    summary.update({
        "phase_ranges": [list(value) for value in phase_ranges],
        "phase_scores": [float(value) for value in phase_scores],
        **final_scores,
        "valid_for_selection": True,
    })

    result_steps = copy.deepcopy(steps_record)
    step_list = result_steps.get("steps") or [
        {"step": index + 1}
        for index in range(len(split_steps(original.get("full_output"), separator)))
    ]
    for phase_index, phase_range in enumerate(phase_ranges):
        if len(phase_range) != 2:
            raise ValueError(f"Invalid phase range: {phase_range!r}")
        start_step, end_step = int(phase_range[0]), int(phase_range[1])
        if not (1 <= start_step <= end_step <= len(step_list)):
            raise ValueError(f"Phase range {phase_range} outside 1..{len(step_list)}")
        score = float(phase_scores[phase_index])
        cumulative = aggregate_phase_scores(phase_scores[: phase_index + 1])
        step_list[end_step - 1].update({
            "phase_index": phase_index,
            "trajectory_model_step_score": score,
            "prm_phase_score": score,
            "phase_quality_score": score,
            "phase_product_score": cumulative["product_score"],
            "phase_min_score": cumulative["min_score"],
            "phase_mean_score": cumulative["mean_score"],
            "phase_last_score": cumulative["last_score"],
        })
    result_steps["steps"] = step_list
    result_steps["valid_for_selection"] = True
    return summary, result_steps


def build_partial_phase_checkpoint_records(
    original: Dict[str, Any],
    steps_record: Dict[str, Any],
    phase_scores: Sequence[float],
    phase_ranges: Sequence[Sequence[int]],
    separator: str,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Build temporary records containing the phase scores computed so far."""
    values = [safe_float(value) for value in phase_scores]
    if not values or any(not math.isfinite(value) for value in values):
        return None, None

    summary = copy.deepcopy(original)
    summary.update({
        "phase_ranges": [list(value) for value in phase_ranges],
        "phase_scores": [float(value) for value in values],
        **aggregate_phase_scores(values),
        "valid_for_selection": False,
    })

    result_steps = copy.deepcopy(steps_record)
    step_list = result_steps.get("steps") or [
        {"step": index + 1}
        for index in range(len(split_steps(original.get("full_output"), separator)))
    ]
    for phase_index, phase_range in enumerate(phase_ranges[: len(values)]):
        if len(phase_range) != 2:
            continue
        start_step, end_step = int(phase_range[0]), int(phase_range[1])
        if not (1 <= start_step <= end_step <= len(step_list)):
            continue
        score = float(values[phase_index])
        cumulative = aggregate_phase_scores(values[: phase_index + 1])
        step_list[end_step - 1].update({
            "phase_index": phase_index,
            "trajectory_model_step_score": score,
            "prm_phase_score": score,
            "phase_quality_score": score,
            "phase_product_score": cumulative["product_score"],
            "phase_min_score": cumulative["min_score"],
            "phase_mean_score": cumulative["mean_score"],
            "phase_last_score": cumulative["last_score"],
        })
    result_steps["steps"] = step_list
    result_steps["valid_for_selection"] = False
    return summary, result_steps


def serializable_candidate_view(sequence_idx: int, record: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if record is None:
        return {"sequence_idx": int(sequence_idx), "missing": True, "valid_for_selection": False}
    return {
        "sequence_idx": int(sequence_idx), "missing": False,
        "valid_for_selection": bool(record.get("valid_for_selection", False)),
        "product_score": record.get("product_score"), "min_score": record.get("min_score"),
        "mean_score": record.get("mean_score"), "last_score": record.get("last_score"),
        "is_correct": bool(record.get("is_correct", False)), "error": record.get("error"),
    }


def choose_by_score(candidates: Sequence[Tuple[int, Dict[str, Any]]], score_key: str):
    valid = [(i, r) for i, r in candidates if r.get("valid_for_selection", False)
             and math.isfinite(safe_float(r.get(score_key)))]
    return max(valid, key=lambda item: float(item[1][score_key])) if valid else None


def build_nested_candidate_order(
    records_by_sample: Dict[int, Dict[int, Dict[str, Any]]],
    sample_indices: Sequence[int],
    n_candidates: int,
    rng: random.Random,
) -> Dict[int, List[Tuple[int, Optional[Dict[str, Any]]]]]:
    """Create one permutation per sample whose prefixes are nested subsets.

    The permutation is generated once per trial and then reused for every n.
    Consequently, for any ``n_small <= n_large`` the exact candidate pool
    used at ``n_small`` is the prefix (and therefore a subset) of the pool used
    at ``n_large``.  Candidate indices are sorted before shuffling so DP/TP
    completion order or dictionary insertion order cannot affect evaluation.
    """
    nested: Dict[int, List[Tuple[int, Optional[Dict[str, Any]]]]] = {}
    for sample_idx in sample_indices:
        slots = [
            (sequence_idx, records_by_sample[sample_idx].get(sequence_idx))
            for sequence_idx in range(n_candidates)
        ]
        rng.shuffle(slots)
        nested[sample_idx] = slots
    return nested


def evaluate_best_of_n(args: argparse.Namespace, records_by_sample: Dict[int, Dict[int, Dict[str, Any]]],
                       sample_meta: Dict[int, Dict[str, Any]], n_candidates: int, output_dir: Path) -> None:
    ns = sorted({int(x) for x in (args.ns or [1, 2, 4, 8, 16, n_candidates]) if 1 <= int(x) <= n_candidates})
    if not ns:
        raise ValueError("No valid --ns values")
    sample_indices = sorted(sample_meta)
    trial_acc = {n: {m: [] for m in AGGREGATIONS} for n in ns}
    trial_len = {n: {m: [] for m in AGGREGATIONS} for n in ns}
    details = {n: [] for n in ns}
    for trial_idx in range(args.n_trials):
        rng = random.Random(args.eval_seed + trial_idx * 1000003)
        # One fixed per-sample permutation per trial.  Using a fresh shuffle
        # for each n would make the candidate pools incomparable; prefixes of
        # this permutation implement the required nested-subset sampling.
        shuffled = build_nested_candidate_order(
            records_by_sample, sample_indices, n_candidates, rng
        )
        for n in ns:
            counts = {m: 0 for m in AGGREGATIONS}; lengths = {m: [] for m in AGGREGATIONS}
            for sample_idx in sample_indices:
                slots = shuffled[sample_idx][0:n]
                existing = [(i, r) for i, r in slots if r is not None]
                detail = {"trial_idx": trial_idx, "n": n, "sample_idx": sample_idx,
                          "problem": sample_meta[sample_idx].get("problem"),
                          "gold_answer": sample_meta[sample_idx].get("gold_answer"),
                          "sampled_sequence_indices": json.dumps([i for i, _ in slots], ensure_ascii=False),
                          "sampled_candidates": json.dumps([serializable_candidate_view(i, r) for i, r in slots], ensure_ascii=False)}
                for method in AGGREGATIONS:
                    choice = choose_by_score(existing, SCORE_KEYS[method])
                    if choice is None:
                        detail[f"{method}_choice_sequence_idx"] = None
                        detail[f"{method}_choice_score"] = None
                        detail[f"{method}_choice_is_correct"] = False; lengths[method].append(0.0)
                    else:
                        seq, rec = choice; correct = bool(rec.get("is_correct", False))
                        detail[f"{method}_choice_sequence_idx"] = seq
                        detail[f"{method}_choice_score"] = float(rec[SCORE_KEYS[method]])
                        detail[f"{method}_choice_is_correct"] = correct
                        lengths[method].append(safe_float(rec.get("num_generated_tokens"), 0.0))
                        if correct: counts[method] += 1
                details[n].append(detail)
            denom = len(sample_indices)
            for method in AGGREGATIONS:
                trial_acc[n][method].append(counts[method] / denom if denom else 0.0)
                trial_len[n][method].append(float(np.mean(lengths[method])) if lengths[method] else 0.0)
    rows = []
    for n in ns:
        row = {"n": n, "n_trials": args.n_trials, "num_samples": len(sample_indices)}
        for method in AGGREGATIONS:
            values = np.asarray(trial_acc[n][method], dtype=float)
            row[f"{method}_accuracy"] = float(values.mean()); row[f"{method}_std"] = float(values.std())
            row[f"{method}_mean_output_length"] = float(np.asarray(trial_len[n][method]).mean())
        rows.append(row)
        pd.DataFrame(details[n]).to_csv(output_dir / f"details_{n}.csv", index=False, encoding="utf-8-sig")
    metrics = pd.DataFrame(rows).sort_values("n")
    metrics.to_csv(output_dir / "metrics.csv", index=False, encoding="utf-8-sig")
    colors = {"product": "tab:blue", "min": "tab:orange", "mean": "tab:green", "last": "tab:red"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for method in AGGREGATIONS:
        ax1.plot(metrics.n, metrics[f"{method}_accuracy"], marker="o", label=method, color=colors[method])
        ax2.plot(metrics.n, metrics[f"{method}_mean_output_length"], marker="o", label=method, color=colors[method])
    ax1.set(xlabel="n", ylabel="Mean test accuracy", title="Best-of-N accuracy by phase-score aggregation"); ax1.grid(alpha=.3); ax1.legend()
    ax2.set(xlabel="n", ylabel="Mean output length (generated tokens)", title="Mean selected output length by aggregation"); ax2.grid(alpha=.3); ax2.legend()
    fig.tight_layout(); fig.savefig(output_dir / "metrics.png", dpi=200); plt.close(fig)


def parse_prm_gpu_groups(raw_groups: Optional[str], tensor_parallel_size: int) -> List[str]:
    """Parse ``--prm_gpu_groups`` (for example ``0,1;2,3``)."""
    if raw_groups is None or not raw_groups.strip():
        return []
    if tensor_parallel_size < 1:
        raise ValueError("prm_tensor_parallel_size must be positive")
    groups: List[str] = []
    used: set[str] = set()
    for raw_group in raw_groups.split(";"):
        values = [item.strip() for item in raw_group.split(",") if item.strip()]
        if not values:
            raise ValueError("--prm_gpu_groups contains an empty group")
        normalized: List[str] = []
        for value in values:
            normalized_value = value[5:] if value.lower().startswith("cuda:") else value
            if not normalized_value.isdigit():
                raise ValueError(
                    "GPU identifiers in --prm_gpu_groups must be numeric (for example 0,1;2,3)"
                )
            normalized.append(normalized_value)
        if len(normalized) != tensor_parallel_size:
            raise ValueError(
                f"GPU group '{raw_group}' has {len(normalized)} GPUs, but "
                f"--prm_tensor_parallel_size={tensor_parallel_size}"
            )
        if len(set(normalized)) != len(normalized):
            raise ValueError(f"GPU group '{raw_group}' contains a duplicate GPU")
        duplicated = used.intersection(normalized)
        if duplicated:
            raise ValueError(
                "The same GPU cannot be assigned to multiple PRM DP groups: "
                f"{sorted(duplicated)}"
            )
        used.update(normalized)
        groups.append(",".join(normalized))
    return groups


def resolve_prm_gpu_groups(args: argparse.Namespace) -> List[str]:
    """Resolve independent DP groups, each containing one PRM TP replica."""
    raw_groups = args.prm_gpu_groups
    explicit = parse_prm_gpu_groups(raw_groups, args.prm_tensor_parallel_size)
    if explicit:
        if args.prm_device.lower() == "cpu":
            raise ValueError("--prm_device=cpu cannot be combined with --prm_gpu_groups")
        return explicit
    if args.prm_tensor_parallel_size <= 1:
        return []

    visible = [
        item.strip() for item in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if item.strip()
    ]
    if not visible and torch.cuda.is_available():
        visible = [str(index) for index in range(torch.cuda.device_count())]
    if len(visible) < args.prm_tensor_parallel_size:
        raise ValueError(
            "Not enough visible GPUs for --prm_tensor_parallel_size="
            f"{args.prm_tensor_parallel_size}"
        )
    group_count = len(visible) // args.prm_tensor_parallel_size
    return [
        ",".join(visible[index:index + args.prm_tensor_parallel_size])
        for index in range(0, group_count * args.prm_tensor_parallel_size,
                           args.prm_tensor_parallel_size)
    ]


def finite_phase_score_map(
    values: Dict[int, float],
) -> Dict[int, float]:
    return {
        int(index): float(value)
        for index, value in values.items()
        if math.isfinite(safe_float(value))
    }


def contiguous_phase_scores(
    values: Dict[int, float],
    expected_count: int,
) -> List[float]:
    """Return only the contiguous prefix usable by the legacy partial format."""
    prefix: List[float] = []
    for phase_index in range(expected_count):
        value = safe_float(values.get(phase_index))
        if not math.isfinite(value):
            break
        prefix.append(float(value))
    return prefix


def complete_score_keys(
    scores_by_key: Dict[Tuple[int, int], Dict[int, float]],
    expected_counts: Dict[Tuple[int, int], int],
) -> List[Tuple[int, int]]:
    completed: List[Tuple[int, int]] = []
    for key, expected in expected_counts.items():
        score_map = scores_by_key.get(key, {})
        if expected > 0 and all(
            phase_index in score_map and math.isfinite(safe_float(score_map[phase_index]))
            for phase_index in range(expected)
        ):
            completed.append(key)
    return completed


def prm_dp_tp_worker(
    dp_rank: int,
    gpu_group: str,
    args: argparse.Namespace,
    phase_jobs: List[Tuple[Tuple[int, int], int, Any]],
    result_queue: Any,
    preflight_ready: Any = None,
) -> None:
    return _prm_runtime.worker(
        globals(), dp_rank, gpu_group, args, phase_jobs, result_queue, preflight_ready
    )





class _ScoreUpdates(dict):
    """Track accepted batches without rescanning every pending candidate."""
    def __init__(self, values, dirty):
        super().__init__(values)
        self.dirty = dirty

    def setdefault(self, key, default=None):
        self.dirty.add(key)
        return super().setdefault(key, default)


@contextmanager
def _progress_session(args):
    previous = globals().get("_PRM_PROGRESS")
    state = {"dirty": set(), "flush": None, "batches": 0, "last": 0.0, "cost": 0.0}
    globals()["_PRM_PROGRESS"] = state
    try:
        yield state
    finally:
        try:
            if state["flush"] is not None:
                state["flush"]()
        finally:
            if previous is None:
                globals().pop("_PRM_PROGRESS", None)
            else:
                globals()["_PRM_PROGRESS"] = previous


def _persist_phase_snapshot(
    args: argparse.Namespace,
    scores_by_key: Dict[Tuple[int, int], Dict[int, float]],
    expected_counts: Dict[Tuple[int, int], int],
    pending_keys: Sequence[Tuple[int, int]],
    errors: Dict[Tuple[int, int], str],
    summary_records: Dict[Tuple[int, int], Dict[str, Any]],
    phase_ranges_by_key: Dict[Tuple[int, int], List[List[int]]],
    base_steps_record_for: Any,
    output_summary_by_key: Dict[Tuple[int, int], Dict[str, Any]],
    output_steps_by_key: Dict[Tuple[int, int], Dict[str, Any]],
    summary_output_path: Path,
    steps_output_path: Path,
    phase_checkpoint_path: Path,
) -> List[Tuple[int, int]]:
    """Persist one scoring-batch update in both new and legacy formats."""
    _prm_runtime.check_errors(errors)
    newly_completed: List[Tuple[int, int]] = []
    for key in pending_keys:
        if key in output_summary_by_key or key in errors:
            continue
        expected = expected_counts.get(key, 0)
        score_map = scores_by_key.get(key, {})
        prefix = contiguous_phase_scores(score_map, expected)
        if expected > 0 and len(prefix) == expected:
            try:
                scored_summary, scored_steps = build_phase_scored_records(
                    summary_records[key],
                    base_steps_record_for(key),
                    prefix,
                    phase_ranges_by_key[key],
                    args.phase_separator,
                )
                output_summary_by_key[key] = scored_summary
                output_steps_by_key[key] = scored_steps
                newly_completed.append(key)
            except Exception as exc:
                raise RuntimeError(
                    f"PRM phase result construction failed for {key}"
                ) from exc

    partial_summary_by_key: Dict[Tuple[int, int], Dict[str, Any]] = {}
    partial_steps_by_key: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for key in pending_keys:
        if key in output_summary_by_key or key in errors:
            continue
        expected = expected_counts.get(key, 0)
        prefix = contiguous_phase_scores(scores_by_key.get(key, {}), expected)
        if not (0 < len(prefix) < expected):
            continue
        partial_summary, partial_steps = build_partial_phase_checkpoint_records(
            summary_records[key],
            base_steps_record_for(key),
            prefix,
            phase_ranges_by_key[key],
            args.phase_separator,
        )
        if partial_summary is not None and partial_steps is not None:
            partial_summary_by_key[key] = partial_summary
            partial_steps_by_key[key] = partial_steps

    # Keep the old summary/steps checkpoint behavior and stable key ordering;
    # the new phase checkpoint below is the authoritative DP-safe index.
    atomic_write_jsonl(
        summary_output_path,
        [output_summary_by_key[key] for key in sorted(output_summary_by_key)]
        + [partial_summary_by_key[key] for key in sorted(partial_summary_by_key)],
    )
    atomic_write_jsonl(
        steps_output_path,
        [output_steps_by_key[key] for key in sorted(output_steps_by_key)]
        + [partial_steps_by_key[key] for key in sorted(partial_steps_by_key)],
    )
    expected_for_checkpoint = {
        key: int(value) for key, value in expected_counts.items()
    }
    write_phase_checkpoint(
        phase_checkpoint_path,
        scores_by_key,
        expected_for_checkpoint,
        complete_score_keys(scores_by_key, expected_counts),
        errors,
    )
    print(
        f"[checkpoint] Saved {len(output_summary_by_key)} completed candidates, "
        f"{len(partial_summary_by_key)} contiguous partial candidates, and "
        f"{sum(len(finite_phase_score_map(values)) for values in scores_by_key.values())} phase scores."
    )
    return newly_completed


def persist_phase_progress(
    args: argparse.Namespace,
    scores_by_key: Dict[Tuple[int, int], Dict[int, float]],
    expected_counts: Dict[Tuple[int, int], int],
    pending_keys: Sequence[Tuple[int, int]],
    errors: Dict[Tuple[int, int], str],
    summary_records: Dict[Tuple[int, int], Dict[str, Any]],
    phase_ranges_by_key: Dict[Tuple[int, int], List[List[int]]],
    base_steps_record_for: Any,
    output_summary_by_key: Dict[Tuple[int, int], Dict[str, Any]],
    output_steps_by_key: Dict[Tuple[int, int], Dict[str, Any]],
    summary_output_path: Path,
    steps_output_path: Path,
    phase_checkpoint_path: Path,
) -> List[Tuple[int, int]]:
    _prm_runtime.check_errors(errors)
    state = globals().get("_PRM_PROGRESS")
    if state is None:
        return _persist_phase_snapshot(args, scores_by_key, expected_counts, pending_keys, errors, summary_records, phase_ranges_by_key, base_steps_record_for, output_summary_by_key, output_steps_by_key, summary_output_path, steps_output_path, phase_checkpoint_path)

    def snapshot():
        started = time.monotonic()
        result = _persist_phase_snapshot(args, scores_by_key, expected_counts, pending_keys, errors, summary_records, phase_ranges_by_key, base_steps_record_for, output_summary_by_key, output_steps_by_key, summary_output_path, steps_output_path, phase_checkpoint_path)
        state["cost"] = time.monotonic() - started
        state["last"] = time.monotonic()
        state["batches"] = 0
        state["dirty"].clear()
        state["flush"] = None
        return result

    state["flush"] = snapshot
    state["batches"] += 1
    if not state["last"]:
        return snapshot()
    dirty = state["dirty"] or (set(scores_by_key) - set(output_summary_by_key))
    changed = {key: scores_by_key[key] for key in dirty if key in scores_by_key}
    if changed:
        write_phase_checkpoint(phase_checkpoint_path, changed, expected_counts,
                               complete_score_keys(changed, expected_counts), errors, _append=True)
    state["dirty"].clear()
    # Bound snapshot overhead as the result grows. Scores are checkpointed
    # every batch; legacy summary/steps snapshots are compacted periodically.
    if state["batches"] >= 32 and time.monotonic() - state["last"] >= max(5.0, 4 * state["cost"]):
        return snapshot()
    return []


def run_single_process_prm_scoring(
    args: argparse.Namespace,
    phase_jobs: List[Tuple[Tuple[int, int], int, Any]],
    scores_by_key: Dict[Tuple[int, int], Dict[int, float]],
    expected_counts: Dict[Tuple[int, int], int],
    pending_keys: Sequence[Tuple[int, int]],
    errors: Dict[Tuple[int, int], str],
    summary_records: Dict[Tuple[int, int], Dict[str, Any]],
    phase_ranges_by_key: Dict[Tuple[int, int], List[List[int]]],
    base_steps_record_for: Any,
    output_summary_by_key: Dict[Tuple[int, int], Dict[str, Any]],
    output_steps_by_key: Dict[Tuple[int, int], Dict[str, Any]],
    summary_output_path: Path,
    steps_output_path: Path,
    phase_checkpoint_path: Path,
) -> None:
    state = locals().copy()
    with _progress_session(args) as progress:
        tracked = _ScoreUpdates(scores_by_key, progress["dirty"])
        state["scores_by_key"] = tracked
        try:
            return _prm_runtime.run_single(globals(), state)
        finally:
            scores_by_key.update(tracked)




def run_data_parallel_prm_scoring(
    args: argparse.Namespace,
    phase_jobs: List[Tuple[Tuple[int, int], int, Any]],
    gpu_groups: Sequence[str],
    scores_by_key: Dict[Tuple[int, int], Dict[int, float]],
    expected_counts: Dict[Tuple[int, int], int],
    pending_keys: Sequence[Tuple[int, int]],
    errors: Dict[Tuple[int, int], str],
    summary_records: Dict[Tuple[int, int], Dict[str, Any]],
    phase_ranges_by_key: Dict[Tuple[int, int], List[List[int]]],
    base_steps_record_for: Any,
    output_summary_by_key: Dict[Tuple[int, int], Dict[str, Any]],
    output_steps_by_key: Dict[Tuple[int, int], Dict[str, Any]],
    summary_output_path: Path,
    steps_output_path: Path,
    phase_checkpoint_path: Path,
) -> None:
    """Run independent PRM replicas (DP) with auto-sharding (TP) per group."""
    with _progress_session(args) as _progress:
        if not gpu_groups:
            raise ValueError("run_data_parallel_prm_scoring requires at least one GPU group")
        ctx = mp.get_context("spawn")
        shards: List[List[Tuple[Tuple[int, int], int, str]]] = [[] for _ in gpu_groups]
        for position, job in enumerate(phase_jobs):
            shards[position % len(gpu_groups)].append(job)
        for shard in shards:
            shard.sort(key=estimate_prm_job_length)
        active = [(group, shard) for group, shard in zip(gpu_groups, shards) if shard]
        if not active:
            return
        result_queue = ctx.Queue(maxsize=max(8, len(active) * 2))
        preflight_ready = ctx.Event()
        preflight_results = {}
        processes: List[Tuple[int, Any]] = []
        env_keys = ["CUDA_VISIBLE_DEVICES"]
        old_env = {key: os.environ.get(key) for key in env_keys}
        try:
            for dp_rank, (gpu_group, shard) in enumerate(active):
                os.environ["CUDA_VISIBLE_DEVICES"] = gpu_group
                process = ctx.Process(
                    target=prm_dp_tp_worker,
                    args=(dp_rank, gpu_group, args, shard, result_queue, preflight_ready),
                )
                process.start()
                processes.append((dp_rank, process))
        except BaseException:
            reap_prm_processes(processes)
            try:
                result_queue.cancel_join_thread()
                result_queue.close()
            except (AttributeError, OSError):
                pass
            raise
        finally:
            for key, value in old_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

        deferred_oom = set()
        finished: set[int] = set()
        worker_errors: List[str] = []
        try:
            total_phase_scores = sum(expected_counts.get(job[0], 1) for job in phase_jobs)
            with tqdm(total=total_phase_scores, desc="Scoring PRM phases (DP+TP)") as progress:
                while len(finished) < len(processes):
                    try:
                        message_type, dp_rank, payload = result_queue.get(timeout=1.0)
                    except queue.Empty:
                        dead = [
                            rank
                            for rank, process in processes
                            if not process.is_alive() and rank not in finished
                        ]
                        if dead:
                            worker_errors.append(
                                f"DP workers exited without a completion/error message: {dead}"
                            )
                            reap_prm_processes(processes)
                            break
                        continue
                    if message_type == "preflight":
                        preflight_results[dp_rank] = payload
                        if len(preflight_results) == len(processes):
                            failures = [value for value in preflight_results.values() if value is not None]
                            if failures:
                                length, message = max(failures, key=lambda value: value[0])
                                raise _prm_runtime.InputLengthError(message, length)
                            preflight_ready.set()
                    elif message_type == "batch":
                        for sample_idx, sequence_idx, phase_index, value in payload:
                            key = (int(sample_idx), int(sequence_idx))
                            scores_by_key.setdefault(key, {})[int(phase_index)] = float(value)
                            _progress["dirty"].add(key)
                        # This is intentionally called once per worker scoring batch,
                        # matching the former single-process checkpoint trigger.
                        persist_phase_progress(
                            args, scores_by_key, expected_counts, pending_keys, errors,
                            summary_records, phase_ranges_by_key, base_steps_record_for,
                            output_summary_by_key, output_steps_by_key,
                            summary_output_path, steps_output_path, phase_checkpoint_path,
                        )
                        progress.update(len(payload))
                    elif message_type == "candidate_oom":
                        key, message = payload
                        deferred_oom.add((int(key[0]), int(key[1])))
                    elif message_type == "candidate_error":
                        raise RuntimeError(f"PRM candidate failed: {payload}")
                    elif message_type == "worker_error":
                        worker_errors.append(f"DP worker {dp_rank} failed:\n{payload}")
                        reap_prm_processes(processes)
                        break
                    elif message_type == "worker_done":
                        finished.add(int(dp_rank))
        finally:
            reap_prm_processes(processes)
            try:
                result_queue.cancel_join_thread()
                result_queue.close()
            except (AttributeError, OSError):
                pass
        abnormal = [
            (dp_rank, process.exitcode)
            for dp_rank, process in processes
            if process.exitcode != 0
        ]
        if abnormal:
            worker_errors.append(f"PRM DP+TP workers exited abnormally: {abnormal}")
        if len(finished) != len(processes):
            worker_errors.append(
                f"PRM DP+TP workers did not all finish ({len(finished)}/{len(processes)})"
            )
        if worker_errors:
            # Scores received before an error have already been checkpointed and
            # can be reused with --resume.
            raise RuntimeError(
                "DP+TP PRM scoring failed; completed phase scores remain resumable.\n"
                + "\n".join(worker_errors)
            )
        if deferred_oom:
            _prm_runtime.finish_recovery(
                globals(), locals(), ",".join(gpu_groups),
                [job for job in phase_jobs if job[0] in deferred_oom],
            )



def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hugging Face PRM phase-level Best-of-N evaluator")
    p.add_argument("--summary_jsonl", required=True); 
    p.add_argument("--steps_jsonl", default=None)
    p.add_argument("--prm_model_path", required=True); 
    p.add_argument("--output_dir", required=True)
    p.add_argument("--N", type=int, default=8, help="Candidates per sample; inferred when omitted")
    p.add_argument("--prm_device", default="auto"); 
    p.add_argument(
        "--prm_tensor_parallel_size", "--prm_tp_size", "--tensor_parallel_size",
        dest="prm_tensor_parallel_size", type=int, default=1,
        help=(
            "Number of GPUs in each independent PRM TP group. When greater than "
            "one, one complete PRM replica is auto-sharded per group."
        ),
    )
    p.add_argument(
        "--prm_gpu_groups", "--prm_gpus", "--gpus",
        dest="prm_gpu_groups", default=None,
        help=(
            "Semicolon-separated PRM DP groups and comma-separated GPUs inside "
            "each group, e.g. '0,1;2,3'. If omitted, visible GPUs are split "
            "into groups of --prm_tensor_parallel_size."
        ),
    )
    p.add_argument("--dtype", default="auto")
    # Keep the same conservative context default as the reference evaluator.
    # FoVer is a causal 7B model, so long contexts have quadratic attention
    # cost; callers can opt into a larger value after lowering batch size and
    # confirming GPU capacity.
    p.add_argument("--max_length", type=int, default=4096)
    # A 7B PRM at 4096 tokens is activation-memory heavy even in fp16.
    # Keep the safe default small; users with more VRAM can increase it.
    p.add_argument("--scoring_batch_size", type=int, default=1)
    p.add_argument("--positive_token", default=None, help="Positive token for causal PRMs (e.g. ки)")
    p.add_argument(
        "--phase_marker",
        default="",
        help="Retained for CLI compatibility; FoVer uses its official chat format",
    )
    p.add_argument(
        "--prm_system_prompt",
        default="Please reason step by step, and put your final answer within \\boxed{}.",
        help="Retained for CLI compatibility; FoVer uses its official fixed prompt",
    )
    p.add_argument("--phase_separator", default="\n\n"); 
    p.add_argument(
        "--trust_remote_code",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Allow Qwen's custom PRM implementation (default: enabled)",
    )
    p.add_argument("--ns", type=int, nargs="+", default=None); 
    p.add_argument("--n_trials", type=int, default=1); 
    p.add_argument("--eval_seed", type=int, default=42)
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume from completed or partial candidate records in output_dir.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if (
        args.scoring_batch_size < 1
        or args.n_trials < 1
        or args.max_length < 1
        or args.prm_tensor_parallel_size < 1
    ):
        raise ValueError(
            "scoring_batch_size, n_trials, max_length and "
            "prm_tensor_parallel_size must be positive"
        )
    prm_gpu_groups = resolve_prm_gpu_groups(args)
    if prm_gpu_groups:
        print(
            "[INFO] PRM DP+TP groups: "
            + ";".join(prm_gpu_groups)
            + f" (TP size={args.prm_tensor_parallel_size})"
        )

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_output_path = output_dir / "summary.jsonl"
    steps_output_path = output_dir / "steps.jsonl"
    # This is a new, key-addressed intermediate file.  It is intentionally
    # separate from the legacy summary/steps files because DP workers finish
    # out of order and a phase score cannot be identified by line position.
    phase_checkpoint_path = output_dir / "phase_scores_checkpoint.jsonl"

    summary_records = {(int(r["sample_idx"]), int(r["sequence_idx"])): r for r in iter_jsonl(args.summary_jsonl)}
    if not summary_records:
        raise ValueError("summary_jsonl is empty")
    steps_records: Dict[Tuple[int, int], Dict[str, Any]] = {}
    if args.steps_jsonl and os.path.exists(args.steps_jsonl):
        steps_records = {(int(r["sample_idx"]), int(r["sequence_idx"])): r for r in iter_jsonl(args.steps_jsonl)}
    n_candidates = int(args.N) if args.N is not None else max(k[1] for k in summary_records) + 1
    if n_candidates < 1:
        raise ValueError("N must be positive")
    records_by_sample: Dict[int, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    sample_meta: Dict[int, Dict[str, Any]] = {}
    for key, record in summary_records.items():
        sample_idx, sequence_idx = key; records_by_sample[sample_idx][sequence_idx] = copy.deepcopy(record)
        sample_meta.setdefault(sample_idx, {"problem": record.get("problem"), "gold_answer": record.get("gold_answer")})

    # On resume, reuse only complete records. Partial phase scores are restored
    # from the new key-addressed checkpoint; legacy partial summary records are
    # accepted as a backward-compatible fallback.
    checkpoint_summary: Dict[Tuple[int, int], Dict[str, Any]] = {}
    checkpoint_steps: Dict[Tuple[int, int], Dict[str, Any]] = {}
    phase_checkpoint: Dict[Tuple[int, int], Dict[str, Any]] = {}
    output_summary_by_key: Dict[Tuple[int, int], Dict[str, Any]] = {}
    output_steps_by_key: Dict[Tuple[int, int], Dict[str, Any]] = {}
    if args.resume:
        checkpoint_summary = read_jsonl_by_candidate(summary_output_path)
        checkpoint_steps = read_jsonl_by_candidate(steps_output_path)
        phase_checkpoint = read_phase_checkpoint(phase_checkpoint_path)
        for key in sorted(summary_records):
            if (
                key in checkpoint_summary
                and key in checkpoint_steps
                and record_has_complete_scores(checkpoint_summary[key])
                and checkpoint_steps[key].get("valid_for_selection", False)
                and checkpoint_summary[key].get("problem") == summary_records[key].get("problem")
            ):
                output_summary_by_key[key] = checkpoint_summary[key]
                output_steps_by_key[key] = checkpoint_steps[key]
        print(
            f"[resume] Reusing {len(output_summary_by_key)} completed candidates; "
            f"rescoring {len(summary_records) - len(output_summary_by_key)} candidates; "
            f"loaded {len(phase_checkpoint)} phase checkpoints."
        )

    pending_keys = [key for key in sorted(summary_records) if key not in output_summary_by_key]
    phase_jobs: List[Tuple[Tuple[int, int], int, Any]] = []
    phase_ranges_by_key: Dict[Tuple[int, int], List[List[int]]] = {}
    expected_counts: Dict[Tuple[int, int], int] = {}
    errors: Dict[Tuple[int, int], str] = {}
    # Scores are indexed by phase index because DP workers return batches in an
    # arbitrary order.  The list expected by the legacy output is reconstructed
    # only after all phase indices are present.
    scores_by_key: Dict[Tuple[int, int], Dict[int, float]] = {}
    for key in pending_keys:
        record = summary_records[key]
        try:
            prefixes, normalized = phase_prefixes(
                record, args.phase_separator, build_prefixes=False
            )
            phase_ranges_by_key[key] = normalized
            expected_count = len(normalized)
            expected_counts[key] = expected_count

            restored: Dict[int, float] = {}
            phase_record = phase_checkpoint.get(key)
            if (
                phase_record is not None
                and int(phase_record.get("expected_phase_count", expected_count)) == expected_count
            ):
                raw_map = phase_record.get("phase_scores_by_index", {})
                if isinstance(raw_map, dict):
                    for raw_index, raw_value in raw_map.items():
                        try:
                            phase_index = int(raw_index)
                            value = safe_float(raw_value)
                        except (TypeError, ValueError):
                            continue
                        if 0 <= phase_index < expected_count and math.isfinite(value):
                            restored[phase_index] = float(value)

            # Fallback for checkpoints produced by the previous version.
            if not restored:
                partial_record = checkpoint_summary.get(key)
                if (
                    partial_record is not None
                    and partial_record.get("problem") == record.get("problem")
                ):
                    raw_scores = partial_record.get("phase_scores")
                    if isinstance(raw_scores, list):
                        for phase_index, raw_value in enumerate(raw_scores[:expected_count]):
                            value = safe_float(raw_value)
                            if math.isfinite(value):
                                restored[phase_index] = float(value)
            if restored:
                scores_by_key[key] = restored

            missing = any(
                phase_idx not in scores_by_key.get(key, {})
                or not math.isfinite(safe_float(scores_by_key[key][phase_idx]))
                for phase_idx in range(expected_count)
            )
            if missing:
                full_solution = build_prm_text(
                    record.get("problem"),
                    args.phase_separator.join(split_steps(record.get("full_output", ""), args.phase_separator)),
                    args.phase_marker,
                    args.phase_separator,
                )
                full_solution["phase_ends"] = [int(phase_range[1]) for phase_range in normalized]
                phase_jobs.append((key, -1, full_solution))
        except Exception as exc:
            raise RuntimeError(f"PRM input construction failed for {key}") from exc

    def base_steps_record_for(key: Tuple[int, int]) -> Dict[str, Any]:
        return copy.deepcopy(
            steps_records.get(
                key,
                checkpoint_steps.get(
                    key,
                    {
                        "sample_idx": key[0],
                        "sequence_idx": key[1],
                        "problem": summary_records[key].get("problem"),
                        "gold_answer": summary_records[key].get("gold_answer"),
                        "is_correct": summary_records[key].get("is_correct", False),
                        "valid_for_selection": summary_records[key].get("valid_for_selection", False),
                        "steps": [],
                    },
                ),
            )
        )

    if phase_jobs:
        if prm_gpu_groups:
            run_data_parallel_prm_scoring(
                args,
                phase_jobs,
                prm_gpu_groups,
                scores_by_key,
                expected_counts,
                pending_keys,
                errors,
                summary_records,
                phase_ranges_by_key,
                base_steps_record_for,
                output_summary_by_key,
                output_steps_by_key,
                summary_output_path,
                steps_output_path,
                phase_checkpoint_path,
            )
        else:
            run_single_process_prm_scoring(
                args,
                phase_jobs,
                scores_by_key,
                expected_counts,
                pending_keys,
                errors,
                summary_records,
                phase_ranges_by_key,
                base_steps_record_for,
                output_summary_by_key,
                output_steps_by_key,
                summary_output_path,
                steps_output_path,
                phase_checkpoint_path,
            )

    # If every record failed PRM scoring the evaluation is meaningless (all
    # accuracies/lengths would silently collapse to 0), so stop immediately.
    if phase_jobs and not any(
        finite_phase_score_map(values) for values in scores_by_key.values()
    ):
        raise RuntimeError(
            "PRM scoring failed for every record; aborting instead of writing an all-zero evaluation. "
            f"First error:\n{next(iter(errors.values()), 'unknown error')}")
    for key in sorted(summary_records):
        if key in output_summary_by_key:
            continue
        original = summary_records[key]
        base_steps_record = base_steps_record_for(key)
        expected_count = expected_counts.get(key, len(phase_ranges_by_key.get(key, [])))
        ordered_scores = [
            safe_float(scores_by_key[key].get(index))
            for index in range(expected_count)
        ] if key in scores_by_key else []
        if (
            key not in errors
            and expected_count > 0
            and len(ordered_scores) == expected_count
            and all(math.isfinite(value) for value in ordered_scores)
        ):
            try:
                scored_summary, scored_steps = build_phase_scored_records(
                    original,
                    base_steps_record,
                    ordered_scores,
                    phase_ranges_by_key[key],
                    args.phase_separator,
                )
                output_summary_by_key[key] = scored_summary
                output_steps_by_key[key] = scored_steps
                continue
            except Exception as exc:
                raise RuntimeError(
                    f"PRM phase result construction failed for {key}"
                ) from exc
        raise RuntimeError(f"PRM scoring did not complete successfully for {key}: "
                           f"{errors.get(key, 'missing or invalid phase scores')}")

    # A fully restored append checkpoint still needs its canonical final
    # ordering, even when no model forward is required on this resume.
    if not phase_jobs and phase_checkpoint:
        atomic_write_jsonl(phase_checkpoint_path, [phase_checkpoint[key] for key in sorted(phase_checkpoint)])

    out_summary = [output_summary_by_key[key] for key in sorted(summary_records)]
    out_steps = [output_steps_by_key[key] for key in sorted(summary_records)]
    atomic_write_jsonl(summary_output_path, out_summary)
    atomic_write_jsonl(steps_output_path, out_steps)
    evaluated_records: Dict[int, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    evaluated_meta: Dict[int, Dict[str, Any]] = {}
    for record in out_summary:
        sample_idx = int(record["sample_idx"]); sequence_idx = int(record["sequence_idx"])
        evaluated_records[sample_idx][sequence_idx] = record
        evaluated_meta.setdefault(sample_idx, {"problem": record.get("problem"), "gold_answer": record.get("gold_answer")})
    evaluate_best_of_n(args, evaluated_records, evaluated_meta, n_candidates, output_dir)


if __name__ == "__main__":
    main()
