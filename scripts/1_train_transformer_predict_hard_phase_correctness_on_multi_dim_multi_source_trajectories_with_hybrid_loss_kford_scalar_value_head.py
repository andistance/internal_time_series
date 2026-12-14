#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Standalone multi-source edition. Each JSONL uses the unchanged original schema.
Use --input_files a.jsonl b.jsonl --source_names Qwen DS; source identity is
metadata only, never a model feature. Original arguments/defaults, head, labels,
loss and metric conventions are retained. Source metrics and split manifests
are additive. Single-source auto selection uses original validation loss;
multi-source auto selection uses source-equal trajectory BCE. Use
--selection_metric loss for original checkpoint selection. The learning-rate
scheduler still monitors original validation hybrid loss.
Train a Small Transformer Encoder for step-level hard-label binary
classification from full-trajectory 4D confidence dynamics sequences.

Input:
    steps.jsonl

Each line is one sample:
{
  "sample_idx": 0,
  "problem": "...",
  "gold_answer": "...",
  "difficulty": 2.0,
  "steps": [
    {
      "step": "...",
      "token_avg_confidence": 0.8157,
      "first_token_index": 1,
      "step_prospective_correctness": 1.0
    },
    ...
  ],
  "is_correct": true
}

For every step, construct 4D features:
    1. conf_t
    2. local_conf_std over [previous, current, next] in bidirectional mode,
       or [previous_previous, previous, current] in causal mode
    3. local_conf_slope over the same mode-dependent window
    4. normalized end position, where end_position is next step's first_token_index

Hard label used only for training and binary-classification metrics:
    step_prospective_correctness == 0 -> 0
    step_prospective_correctness != 0 -> 1

The original Monte Carlo soft label is retained for prediction display and
regression-style evaluation metrics.

Model:
    Small Transformer Encoder over the full trajectory:
        input:  [num_steps, 4]
        scalar logits: [num_steps]
    The sigmoid probability is the final step prediction for the positive
    (correct) class. The negative-class probability is 1 - positive_probability.
    Only steps with "step_prospective_correctness" are used for loss/evaluation.

Outputs:
    window_dataset.csv
    test_predictions.csv
    metrics.json
    feature_importance.csv
    curve.png

Usage:
    python train_small_transformer_value.py \
        --input_file steps.jsonl \
        --output_dir ./small_transformer_value \
        --group_by problem

Install:
    pip install torch numpy pandas scipy scikit-learn matplotlib tqdm
"""

import argparse
import copy
import hashlib
from collections import defaultdict
import json
import math
import os
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler


# =========================
# 1. Basic utilities
# =========================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class LinearWarmupScheduler:
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
    ):
        self.optimizer = optimizer
        self.warmup_steps = max(0, int(warmup_steps))
        self.completed_steps = 0
        self.target_lrs = [
            float(param_group["lr"])
            for param_group in optimizer.param_groups
        ]

        if self.warmup_steps > 0:
            initial_scale = 1.0 / float(self.warmup_steps)
            for param_group, target_lr in zip(
                self.optimizer.param_groups,
                self.target_lrs,
            ):
                param_group["lr"] = target_lr * initial_scale

    @property
    def is_finished(self) -> bool:
        return self.completed_steps >= self.warmup_steps

    def step(self) -> None:
        if self.is_finished:
            return

        self.completed_steps += 1
        next_scale = min(
            float(self.completed_steps + 1) / float(self.warmup_steps),
            1.0,
        )

        for param_group, target_lr in zip(
            self.optimizer.param_groups,
            self.target_lrs,
        ):
            param_group["lr"] = target_lr * next_scale


def build_warmup_scheduler(
    args: argparse.Namespace,
    optimizer: torch.optim.Optimizer,
    train_loader: DataLoader,
    num_epochs: int,
    log_prefix: str = "",
) -> Optional[LinearWarmupScheduler]:
    if not args.use_warmup or args.warmup_ratio <= 0:
        return None

    total_training_steps = max(1, int(num_epochs) * len(train_loader))
    warmup_steps = max(
        1,
        int(math.ceil(total_training_steps * args.warmup_ratio)),
    )

    print(
        f"[INFO] {log_prefix}Linear warmup enabled: "
        f"warmup_steps={warmup_steps}/{total_training_steps}, "
        f"warmup_ratio={args.warmup_ratio:.6f}"
    )

    return LinearWarmupScheduler(
        optimizer=optimizer,
        warmup_steps=warmup_steps,
    )


def safe_float(x: Any, default: float = np.nan) -> float:
    try:
        if x is None:
            return default
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return default
        return v
    except Exception:
        return default


def safe_int(x: Any, default: int = -1) -> int:
    try:
        if x is None:
            return default
        return int(x)
    except Exception:
        return default


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    samples = []

    with open(path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue

            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"[WARN] Skip invalid JSON at line {line_idx}: {e}")
                continue

            obj["_line_idx"] = line_idx
            samples.append(obj)

    return samples


def get_group_id(sample: Dict[str, Any], group_by: str) -> str:
    if group_by == "problem":
        problem = sample.get("problem", None)
        if isinstance(problem, str) and problem.strip():
            return "problem::" + problem.strip()
        return "line::" + str(sample.get("_line_idx", ""))

    if group_by == "sample_idx":
        sample_idx = sample.get("sample_idx", None)
        if sample_idx is not None:
            return "sample::" + str(sample_idx)
        return "line::" + str(sample.get("_line_idx", ""))

    if group_by == "line_idx":
        return "line::" + str(sample.get("_line_idx", ""))

    raise ValueError(f"Unknown group_by: {group_by}")


def estimate_text_token_len(text: str) -> int:
    if not isinstance(text, str) or not text.strip():
        return 1
    return max(1, len(re.findall(r"\S+", text)))


def linear_slope(values: List[float]) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]

    if len(arr) < 2:
        return 0.0

    if len(arr) == 2:
        return float(arr[-1] - arr[0])

    x = np.linspace(0.0, 1.0, len(arr))
    x_mean = x.mean()
    y_mean = arr.mean()
    denom = np.sum((x - x_mean) ** 2)

    if denom <= 0:
        return 0.0

    return float(np.sum((x - x_mean) * (arr - y_mean)) / denom)


# =========================
# 2. Feature construction
# =========================

def compute_step_start_end_positions(
    steps: List[Dict[str, Any]]
) -> Tuple[List[int], List[int]]:
    starts = []

    for step in steps:
        start = safe_int(step.get("first_token_index", None), default=-1)
        if start < 0:
            return [], []
        starts.append(start)

    ends = []

    for i, step in enumerate(steps):
        if i < len(steps) - 1:
            end_i = starts[i + 1]
        else:
            end_i = starts[i] + estimate_text_token_len(step.get("step", ""))

        if end_i <= starts[i]:
            end_i = starts[i] + 1

        ends.append(int(end_i))

    return starts, ends


def compute_local_std_and_slope(
    confidences: List[float],
    step_idx: int,
    transformer_type: str = "bidirectional",
) -> Tuple[float, float]:
    n = len(confidences)
    local_indices = []

    if transformer_type == "causal":
        window_indices = [step_idx - 2, step_idx - 1, step_idx]
    else:
        window_indices = [step_idx - 1, step_idx, step_idx + 1]

    for j in window_indices:
        if 0 <= j < n:
            local_indices.append(j)

    vals = [float(confidences[j]) for j in local_indices]

    if not vals:
        return 0.0, 0.0

    local_std = float(np.std(np.asarray(vals, dtype=float), ddof=0))
    local_slope = linear_slope(vals)

    return local_std, local_slope


def build_trajectory_sequences(
    samples: List[Dict[str, Any]],
    group_by: str,
    transformer_type: str = "bidirectional",
) -> Tuple[List[Dict[str, Any]], pd.DataFrame]:
    """
    Build one sequence per sample.

    Each sequence:
        x: [num_steps, 4]
        y: [num_steps], hard labels in {0, 1}, used for hybrid-loss training
        y_soft: [num_steps], original MC soft labels, used for display/regression metrics
        label_mask: [num_steps], True only for steps with step_prospective_correctness
        metadata
    """
    sequences = []
    csv_rows = []

    for sample in samples:
        steps = sample.get("steps", [])
        if not isinstance(steps, list) or len(steps) == 0:
            continue

        sample_idx = sample.get("sample_idx", sample.get("_line_idx", None))
        line_idx = sample.get("_line_idx", None)
        problem = sample.get("problem", "")
        gold_answer = sample.get("gold_answer", "")
        difficulty = safe_float(sample.get("difficulty", np.nan), default=np.nan)
        is_correct = sample.get("is_correct", None)
        group_id = get_group_id(sample, group_by=group_by)

        confidences = []
        valid_sample = True

        for step in steps:
            conf = safe_float(step.get("token_avg_confidence", None), default=np.nan)
            if not np.isfinite(conf):
                valid_sample = False
                break
            confidences.append(float(conf))

        if not valid_sample:
            continue

        starts, ends = compute_step_start_end_positions(steps)
        if not starts or not ends:
            continue

        final_end_position = max(ends[-1], 1)

        x_list = []
        y_list = []
        y_soft_list = []
        label_mask_list = []
        step_meta = []

        for i, step in enumerate(steps):
            conf_i = float(confidences[i])
            local_std_i, local_slope_i = compute_local_std_and_slope(
                confidences=confidences,
                step_idx=i,
                transformer_type=transformer_type,
            )
            normalized_position_i = float(ends[i] / final_end_position)
            normalized_position_i = max(0.0, min(1.0, normalized_position_i))

            features = [
                conf_i,
                local_std_i,
                local_slope_i,
                normalized_position_i,
            ]

            has_label = "step_prospective_correctness" in step
            y_i = safe_float(step.get("step_prospective_correctness", None), default=np.nan)

            if has_label and np.isfinite(y_i):
                y_soft_value = float(y_i)
                y_value = (
                    0.0
                    if np.isclose(y_soft_value, 0.0, atol=1e-12, rtol=0.0)
                    else 1.0
                )
                mask_value = True
            else:
                y_soft_value = 0.0
                y_value = 0.0
                mask_value = False

            x_list.append(features)
            y_list.append(y_value)
            y_soft_list.append(y_soft_value)
            label_mask_list.append(mask_value)

            meta_i = {
                "sample_idx": sample_idx,
                "line_idx": line_idx,
                "problem": problem,
                "gold_answer": gold_answer,
                "difficulty": difficulty,
                "is_correct": is_correct,
                "group_id": group_id,
                "step_idx": i,
                "num_steps": len(steps),
                "step_text": step.get("step", ""),
                "has_label": bool(mask_value),
                "y_true": y_soft_value if mask_value else np.nan,
                "y_true_hard": y_value if mask_value else np.nan,
                "conf": conf_i,
                "local_conf_std": local_std_i,
                "local_conf_slope": local_slope_i,
                "normalized_position": normalized_position_i,
                "first_token_index": starts[i],
                "end_token_index": ends[i],
            }

            step_meta.append(meta_i)
            csv_rows.append(meta_i.copy())

        # 没有任何 labeled step 的样本无法提供监督，直接跳过
        if not any(label_mask_list):
            continue

        seq = {
            "sequence_id": len(sequences),
            "sample_idx": sample_idx,
            "line_idx": line_idx,
            "problem": problem,
            "gold_answer": gold_answer,
            "difficulty": difficulty,
            "is_correct": is_correct,
            "group_id": group_id,
            "x": np.asarray(x_list, dtype=np.float32),
            "y": np.asarray(y_list, dtype=np.float32),
            "y_soft": np.asarray(y_soft_list, dtype=np.float32),
            "label_mask": np.asarray(label_mask_list, dtype=bool),
            "step_meta": step_meta,
        }

        sequences.append(seq)

    df = pd.DataFrame(csv_rows)
    return sequences, df


def should_drop_zero_dominated_sample(
    sequence: Dict[str, Any],
    zero_label_ratio_threshold: float,
) -> bool:
    """Apply the optional sample-level zero-label filtering rule."""
    labeled_values = sequence["y_soft"][sequence["label_mask"]]
    if labeled_values.size == 0:
        return False

    zero_mask = np.isclose(
        labeled_values,
        0.0,
        atol=1e-12,
        rtol=0.0,
    )
    first_labeled_is_zero = bool(zero_mask[0])
    zero_ratio = float(np.mean(zero_mask))

    return (
        first_labeled_is_zero
        and zero_ratio >= zero_label_ratio_threshold
    )


def remove_short_low_confidence_steps_from_sequence(
    sequence: Dict[str, Any],
    confidence_gap_threshold: float,
    short_step_token_threshold: int,
    transformer_type: str = "bidirectional",
) -> Tuple[Optional[Dict[str, Any]], int]:
    """
    Remove interior steps whose confidence is lower than both neighboring
    confidences by at least confidence_gap_threshold and whose original token
    span is strictly smaller than short_step_token_threshold.

    All qualifying steps are identified from the original sequence and removed
    simultaneously. The retained sequence features are then rebuilt.
    """
    step_meta = sequence["step_meta"]
    num_steps = len(step_meta)

    if num_steps < 3:
        return sequence, 0

    confidences = [float(meta["conf"]) for meta in step_meta]
    keep_mask = [True] * num_steps

    for step_idx in range(1, num_steps - 1):
        current_conf = confidences[step_idx]
        previous_conf = confidences[step_idx - 1]
        next_conf = confidences[step_idx + 1]

        first_token_index = safe_int(
            step_meta[step_idx].get("first_token_index", None),
            default=-1,
        )
        end_token_index = safe_int(
            step_meta[step_idx].get("end_token_index", None),
            default=-1,
        )
        token_count = max(0, end_token_index - first_token_index)

        confidence_is_low = (
            previous_conf - current_conf >= confidence_gap_threshold
            and next_conf - current_conf >= confidence_gap_threshold
        )
        step_is_short = token_count < short_step_token_threshold

        if confidence_is_low and step_is_short:
            keep_mask[step_idx] = False

    removed_steps = int(num_steps - sum(keep_mask))
    if removed_steps == 0:
        return sequence, 0

    retained_meta = [
        meta for meta, keep in zip(step_meta, keep_mask) if keep
    ]

    pseudo_steps = [
        {
            "first_token_index": meta["first_token_index"],
            "step": meta.get("step_text", ""),
        }
        for meta in retained_meta
    ]
    starts, ends = compute_step_start_end_positions(pseudo_steps)
    if not starts or not ends:
        return None, removed_steps

    retained_confidences = [float(meta["conf"]) for meta in retained_meta]
    final_end_position = max(ends[-1], 1)

    x_list = []
    y_list = []
    y_soft_list = []
    label_mask_list = []
    rebuilt_step_meta = []
    retained_num_steps = len(retained_meta)

    for new_step_idx, meta in enumerate(retained_meta):
        conf_i = retained_confidences[new_step_idx]
        local_std_i, local_slope_i = compute_local_std_and_slope(
            confidences=retained_confidences,
            step_idx=new_step_idx,
            transformer_type=transformer_type,
        )
        normalized_position_i = float(
            ends[new_step_idx] / final_end_position
        )
        normalized_position_i = max(
            0.0,
            min(1.0, normalized_position_i),
        )

        has_label = bool(meta["has_label"])
        y_soft_value = float(meta["y_true"]) if has_label else 0.0
        y_value = float(meta["y_true_hard"]) if has_label else 0.0

        x_list.append([
            conf_i,
            local_std_i,
            local_slope_i,
            normalized_position_i,
        ])
        y_list.append(y_value)
        y_soft_list.append(y_soft_value)
        label_mask_list.append(has_label)

        rebuilt_meta = meta.copy()
        rebuilt_meta.update({
            "step_idx": new_step_idx,
            "num_steps": retained_num_steps,
            "has_label": has_label,
            "y_true": y_soft_value if has_label else np.nan,
            "y_true_hard": y_value if has_label else np.nan,
            "conf": conf_i,
            "local_conf_std": local_std_i,
            "local_conf_slope": local_slope_i,
            "normalized_position": normalized_position_i,
            "first_token_index": starts[new_step_idx],
            "end_token_index": ends[new_step_idx],
        })
        rebuilt_step_meta.append(rebuilt_meta)

    if not any(label_mask_list):
        return None, removed_steps

    filtered_sequence = copy.deepcopy(sequence)
    filtered_sequence["x"] = np.asarray(x_list, dtype=np.float32)
    filtered_sequence["y"] = np.asarray(y_list, dtype=np.float32)
    filtered_sequence["y_soft"] = np.asarray(y_soft_list, dtype=np.float32)
    filtered_sequence["label_mask"] = np.asarray(
        label_mask_list,
        dtype=bool,
    )
    filtered_sequence["step_meta"] = rebuilt_step_meta

    return filtered_sequence, removed_steps


def apply_optional_sequence_filters(
    sequences: List[Dict[str, Any]],
    args: argparse.Namespace,
    split_name: str,
    transformer_type: str = "bidirectional",
) -> List[Dict[str, Any]]:
    """Apply the two optional filtering rules to one data split."""
    if (
        not args.remove_short_low_confidence_steps
        and not args.remove_zero_dominated_samples
    ):
        return sequences

    filtered_sequences = []
    removed_zero_dominated_samples = 0
    removed_no_label_samples = 0
    removed_short_low_confidence_steps = 0

    for sequence in sequences:
        if (
            args.remove_zero_dominated_samples
            and should_drop_zero_dominated_sample(
                sequence=sequence,
                zero_label_ratio_threshold=args.zero_label_ratio_threshold,
            )
        ):
            removed_zero_dominated_samples += 1
            continue

        filtered_sequence = sequence
        if args.remove_short_low_confidence_steps:
            filtered_sequence, removed_steps = (
                remove_short_low_confidence_steps_from_sequence(
                    sequence=sequence,
                    confidence_gap_threshold=(
                        args.low_confidence_gap_threshold
                    ),
                    short_step_token_threshold=(
                        args.short_step_token_threshold
                    ),
                    transformer_type=transformer_type,
                )
            )
            removed_short_low_confidence_steps += removed_steps

            if filtered_sequence is None:
                removed_no_label_samples += 1
                continue

        filtered_sequences.append(filtered_sequence)

    print(
        f"[INFO] Optional filtering on {split_name}: "
        f"sequences {len(sequences)} -> {len(filtered_sequences)}, "
        f"removed_zero_dominated_samples="
        f"{removed_zero_dominated_samples}, "
        f"removed_samples_without_labels_after_step_filter="
        f"{removed_no_label_samples}, "
        f"removed_short_low_confidence_steps="
        f"{removed_short_low_confidence_steps}"
    )

    return filtered_sequences


# =========================
# 3. Split and normalization
# =========================

def split_train_valid_test_sequences(
    sequences: List[Dict[str, Any]],
    test_size: float,
    valid_size: float,
    random_state: int,
) -> Tuple[List[int], List[int], List[int]]:
    if test_size <= 0 or test_size >= 1:
        raise ValueError("test_size must be in (0, 1).")

    if valid_size <= 0 or valid_size >= 1:
        raise ValueError("valid_size must be in (0, 1).")

    if test_size + valid_size >= 1:
        raise ValueError("test_size + valid_size must be < 1.")

    indices = np.arange(len(sequences))
    groups = np.asarray([seq["group_id"] for seq in sequences])

    splitter_test = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state,
    )

    train_valid_idx, test_idx = next(
        splitter_test.split(indices, groups=groups)
    )

    groups_train_valid = groups[train_valid_idx]
    inner_valid_size = valid_size / (1.0 - test_size)

    splitter_valid = GroupShuffleSplit(
        n_splits=1,
        test_size=inner_valid_size,
        random_state=random_state + 1,
    )

    inner_train_idx, inner_valid_idx = next(
        splitter_valid.split(
            train_valid_idx,
            groups=groups_train_valid,
        )
    )

    train_idx = train_valid_idx[inner_train_idx]
    valid_idx = train_valid_idx[inner_valid_idx]

    train_groups = set(groups[train_idx].tolist())
    valid_groups = set(groups[valid_idx].tolist())
    test_groups = set(groups[test_idx].tolist())

    if train_groups & valid_groups:
        raise RuntimeError("Data leakage: train and valid groups overlap.")
    if train_groups & test_groups:
        raise RuntimeError("Data leakage: train and test groups overlap.")
    if valid_groups & test_groups:
        raise RuntimeError("Data leakage: valid and test groups overlap.")

    return train_idx.tolist(), valid_idx.tolist(), test_idx.tolist()


class FeatureNormalizer:
    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, sequences: List[Dict[str, Any]]) -> None:
        xs = []
        for seq in sequences:
            xs.append(seq["x"])
        all_x = np.concatenate(xs, axis=0)

        self.mean = all_x.mean(axis=0)
        self.std = all_x.std(axis=0)
        self.std = np.where(self.std < 1e-8, 1.0, self.std)

    def transform_one(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)

    def transform_sequences(self, sequences: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        transformed = []
        for seq in sequences:
            new_seq = copy.deepcopy(seq)
            new_seq["x"] = self.transform_one(seq["x"])
            transformed.append(new_seq)
        return transformed

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mean": None if self.mean is None else self.mean.tolist(),
            "std": None if self.std is None else self.std.tolist(),
            "feature_names": [
                "conf",
                "local_conf_std",
                "local_conf_slope",
                "normalized_position",
            ],
        }


# =========================
# 4. Dataset and dataloader
# =========================

class TrajectoryDataset(Dataset):
    def __init__(self, sequences: List[Dict[str, Any]], split_name: str):
        self.sequences = sequences
        self.split_name = split_name

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        seq = self.sequences[idx]

        return {
            "x": torch.tensor(seq["x"], dtype=torch.float32),
            "y": torch.tensor(seq["y"], dtype=torch.float32),
            "y_soft": torch.tensor(seq["y_soft"], dtype=torch.float32),
            "label_mask": torch.tensor(seq["label_mask"], dtype=torch.bool),
            "sequence_id": seq["sequence_id"],
            "sample_idx": seq["sample_idx"],
            "line_idx": seq["line_idx"],
            "problem": seq["problem"],
            "gold_answer": seq["gold_answer"],
            "difficulty": seq["difficulty"],
            "is_correct": seq["is_correct"],
            "group_id": seq["group_id"],
            "step_meta": seq["step_meta"],
            "split": self.split_name,
        }


def collate_trajectory_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    batch_size = len(batch)
    max_len = max(item["x"].shape[0] for item in batch)
    feature_dim = batch[0]["x"].shape[1]

    x = torch.zeros(batch_size, max_len, feature_dim, dtype=torch.float32)
    y = torch.zeros(batch_size, max_len, dtype=torch.float32)
    y_soft = torch.zeros(batch_size, max_len, dtype=torch.float32)
    label_mask = torch.zeros(batch_size, max_len, dtype=torch.bool)
    attention_mask = torch.zeros(batch_size, max_len, dtype=torch.bool)

    metas = []

    for i, item in enumerate(batch):
        seq_len = item["x"].shape[0]
        x[i, :seq_len] = item["x"]
        y[i, :seq_len] = item["y"]
        y_soft[i, :seq_len] = item["y_soft"]
        label_mask[i, :seq_len] = item["label_mask"]
        attention_mask[i, :seq_len] = True
        metas.append(item)

    return {
        "x": x,
        "y": y,
        "y_soft": y_soft,
        "label_mask": label_mask,
        "attention_mask": attention_mask,
        "metas": metas,
    }


# =========================
# 5. Model
# =========================

class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()

        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)

        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len, :]


class SmallTransformerEncoderBinaryClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int = 4,
        d_model: int = 32,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.20,
        max_len: int = 2048,
        transformer_type: str = "bidirectional",
    ):
        super().__init__()

        if transformer_type not in {"bidirectional", "causal"}:
            raise ValueError(
                "transformer_type must be either 'bidirectional' or 'causal'."
            )

        self.transformer_type = transformer_type
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoder = SinusoidalPositionalEncoding(
            d_model=d_model,
            max_len=max_len,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers,
        )

        self.output_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        x:
            [batch_size, seq_len, input_dim]
        attention_mask:
            [batch_size, seq_len], True for valid token, False for padding

        return:
            scalar logits: [batch_size, seq_len]
                each value is the logit for the positive (correct) class
        """
        h = self.input_proj(x)
        h = self.pos_encoder(h)

        key_padding_mask = ~attention_mask

        if self.transformer_type == "causal":
            seq_len = h.size(1)
            causal_mask = torch.triu(
                torch.ones(
                    seq_len,
                    seq_len,
                    device=h.device,
                    dtype=torch.bool,
                ),
                diagonal=1,
            )
        else:
            causal_mask = None

        h = self.encoder(
            h,
            mask=causal_mask,
            src_key_padding_mask=key_padding_mask,
        )

        logits = self.output_head(h).squeeze(-1)
        return logits


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# =========================
# 6. Metrics
# =========================

def compute_ece(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    Expected calibration error for binary positive-class probabilities.

    For each prediction bin:
        calibration gap = |mean(predicted positive probability)
                           - empirical positive rate|

    ECE:
        weighted average of calibration gaps.
    """
    if len(y_true) == 0:
        return np.nan

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_pred = np.clip(y_pred, 0.0, 1.0)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    total = len(y_true)
    ece = 0.0

    for i in range(n_bins):
        lower = bins[i]
        upper = bins[i + 1]

        if i == n_bins - 1:
            mask = (y_pred >= lower) & (y_pred <= upper)
        else:
            mask = (y_pred >= lower) & (y_pred < upper)

        if not np.any(mask):
            continue

        bin_pred = float(np.mean(y_pred[mask]))
        bin_true = float(np.mean(y_true[mask]))
        bin_weight = float(np.sum(mask) / total)
        ece += bin_weight * abs(bin_pred - bin_true)

    return float(ece)


def compute_trajectory_metrics(
    trajectory_predictions: Dict[Any, Dict[str, List[float]]],
) -> Dict[str, float]:
    """
    Compute binary-classification metrics within each trajectory.

    Metrics:
        1. macro_trajectory_bce:
           Compute BCE separately for each trajectory, then average across
           trajectories. Every trajectory receives equal weight.

        2. within_response_roc_auc:
           Compute ROC-AUC separately within each trajectory, then average over
           trajectories containing both hard-label classes.

        3. pairwise_ranking_accuracy:
           Within each trajectory, compare every positive-negative labeled-step
           pair. A correctly ordered positive probability receives 1, an
           incorrectly ordered pair receives 0, and a predicted tie receives 0.5.
           The final score is micro-averaged over all valid pairs.
    """
    if not trajectory_predictions:
        return {
            "macro_trajectory_bce": np.nan,
            "within_response_roc_auc": np.nan,
            "pairwise_ranking_accuracy": np.nan,
        }

    trajectory_bces = []
    trajectory_roc_aucs = []
    pairwise_correct = 0.0
    pairwise_total = 0

    for record in trajectory_predictions.values():
        y_true = np.asarray(record.get("y_true", []), dtype=int)
        y_pred = np.asarray(record.get("y_pred", []), dtype=float)

        if len(y_true) == 0:
            continue

        y_pred_clipped = np.clip(y_pred, 1e-7, 1.0 - 1e-7)
        trajectory_bces.append(
            float(
                log_loss(
                    y_true,
                    y_pred_clipped,
                    labels=[0, 1],
                )
            )
        )

        if len(np.unique(y_true)) == 2:
            trajectory_roc_aucs.append(
                float(roc_auc_score(y_true, y_pred))
            )

        for i in range(len(y_true)):
            for j in range(i + 1, len(y_true)):
                true_diff = int(y_true[i] - y_true[j])

                if true_diff == 0:
                    continue

                pred_diff = float(y_pred[i] - y_pred[j])
                pairwise_total += 1

                if np.isclose(pred_diff, 0.0, atol=1e-12, rtol=0.0):
                    pairwise_correct += 0.5
                elif true_diff * pred_diff > 0:
                    pairwise_correct += 1.0

    return {
        "macro_trajectory_bce": (
            float(np.mean(trajectory_bces))
            if trajectory_bces
            else np.nan
        ),
        "within_response_roc_auc": (
            float(np.mean(trajectory_roc_aucs))
            if trajectory_roc_aucs
            else np.nan
        ),
        "pairwise_ranking_accuracy": (
            float(pairwise_correct / pairwise_total)
            if pairwise_total > 0
            else np.nan
        ),
    }


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bins: int = 10,
    threshold: float = 0.5,
) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=float)

    if len(y_true) == 0:
        return {
            "n": 0,
            "num_negative": 0,
            "num_positive": 0,
            "positive_rate": np.nan,
            "bce": np.nan,
            "roc_auc": np.nan,
            "auprc": np.nan,
            "accuracy": np.nan,
            "balanced_accuracy": np.nan,
            "precision": np.nan,
            "recall": np.nan,
            "specificity": np.nan,
            "f1": np.nan,
            "macro_f1": np.nan,
            "mcc": np.nan,
            "brier_score": np.nan,
            "ece": np.nan,
            "tn": 0,
            "fp": 0,
            "fn": 0,
            "tp": 0,
            "threshold": float(threshold),
        }

    y_pred_clipped = np.clip(y_pred, 1e-7, 1.0 - 1e-7)
    y_hat = (y_pred >= threshold).astype(int)

    num_positive = int(np.sum(y_true == 1))
    num_negative = int(np.sum(y_true == 0))
    has_both_classes = num_positive > 0 and num_negative > 0

    bce = float(
        log_loss(
            y_true,
            y_pred_clipped,
            labels=[0, 1],
        )
    )
    # ReProbe reports PR-AUC for detecting INCORRECT reasoning steps.
    # Therefore, use the incorrect class as the positive class:
    #   error_label = 1 - correctness_label
    #   error_score = 1 - P(correct)
    # This makes the saved PR-AUC directly comparable to the paper.
    y_error = 1 - y_true
    y_error_score = 1.0 - y_pred

    roc_auc = (
        float(roc_auc_score(y_error, y_error_score))
        if has_both_classes
        else np.nan
    )
    auprc = (
        float(average_precision_score(y_error, y_error_score))
        if has_both_classes
        else np.nan
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_hat,
        labels=[0, 1],
    ).ravel()

    specificity = (
        float(tn / (tn + fp))
        if (tn + fp) > 0
        else np.nan
    )

    return {
        "n": int(len(y_true)),
        "num_negative": num_negative,
        "num_positive": num_positive,
        "positive_rate": float(num_positive / len(y_true)),
        "bce": bce,
        "roc_auc": roc_auc,
        "auprc": auprc,
        "accuracy": float(accuracy_score(y_true, y_hat)),
        "balanced_accuracy": (
            float(balanced_accuracy_score(y_true, y_hat))
            if has_both_classes
            else np.nan
        ),
        "precision": float(
            precision_score(y_true, y_hat, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_hat, zero_division=0)
        ),
        "specificity": specificity,
        "f1": float(
            f1_score(y_true, y_hat, zero_division=0)
        ),
        "macro_f1": float(
            f1_score(
                y_true,
                y_hat,
                average="macro",
                zero_division=0,
            )
        ),
        "mcc": float(matthews_corrcoef(y_true, y_hat)),
        "brier_score": float(brier_score_loss(y_true, y_pred)),
        "ece": compute_ece(y_true, y_pred, n_bins=n_bins),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "threshold": float(threshold),
    }



def compute_regression_trajectory_metrics(
    trajectory_predictions: Dict[Any, Dict[str, List[float]]],
) -> Dict[str, float]:
    """Compute the original regression-style metrics against MC soft labels."""
    if not trajectory_predictions:
        return {
            "macro_trajectory_rmse": np.nan,
            "within_response_spearman": np.nan,
            "pairwise_ranking_accuracy": np.nan,
        }

    trajectory_rmses = []
    trajectory_spearmans = []
    pairwise_correct = 0.0
    pairwise_total = 0

    for record in trajectory_predictions.values():
        y_true = np.asarray(record.get("y_true", []), dtype=float)
        y_pred = np.asarray(record.get("y_pred", []), dtype=float)

        if len(y_true) == 0:
            continue

        trajectory_rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        trajectory_rmses.append(trajectory_rmse)

        if (
            len(y_true) >= 2
            and len(np.unique(y_true)) > 1
            and len(np.unique(y_pred)) > 1
        ):
            sp = spearmanr(y_true, y_pred)
            if np.isfinite(sp.statistic):
                trajectory_spearmans.append(float(sp.statistic))

        for i in range(len(y_true)):
            for j in range(i + 1, len(y_true)):
                true_diff = float(y_true[i] - y_true[j])

                if np.isclose(true_diff, 0.0, atol=1e-12, rtol=0.0):
                    continue

                pred_diff = float(y_pred[i] - y_pred[j])
                pairwise_total += 1

                if np.isclose(pred_diff, 0.0, atol=1e-12, rtol=0.0):
                    pairwise_correct += 0.5
                elif true_diff * pred_diff > 0:
                    pairwise_correct += 1.0

    return {
        "macro_trajectory_rmse": (
            float(np.mean(trajectory_rmses))
            if trajectory_rmses
            else np.nan
        ),
        "within_response_spearman": (
            float(np.mean(trajectory_spearmans))
            if trajectory_spearmans
            else np.nan
        ),
        "pairwise_ranking_accuracy": (
            float(pairwise_correct / pairwise_total)
            if pairwise_total > 0
            else np.nan
        ),
    }


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, float]:
    """Compute the original regression metrics using MC soft labels."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if len(y_true) == 0:
        return {
            "spearman": np.nan,
            "spearman_pvalue": np.nan,
            "pearson": np.nan,
            "pearson_pvalue": np.nan,
            "n": 0,
            "mae": np.nan,
            "rmse": np.nan,
            "r2": np.nan,
            "bias": np.nan,
            "ece": np.nan,
        }

    if (
        len(y_true) >= 2
        and len(np.unique(y_true)) > 1
        and len(np.unique(y_pred)) > 1
    ):
        sp = spearmanr(y_true, y_pred)
        pr = pearsonr(y_true, y_pred)
        spearman = float(sp.statistic)
        spearman_pvalue = float(sp.pvalue)
        pearson = float(pr.statistic)
        pearson_pvalue = float(pr.pvalue)
    else:
        spearman = np.nan
        spearman_pvalue = np.nan
        pearson = np.nan
        pearson_pvalue = np.nan

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else np.nan
    bias = float(np.mean(y_pred - y_true))
    ece = compute_ece(y_true, y_pred, n_bins=n_bins)

    return {
        "spearman": spearman,
        "spearman_pvalue": spearman_pvalue,
        "pearson": pearson,
        "pearson_pvalue": pearson_pvalue,
        "n": int(len(y_true)),
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "bias": bias,
        "ece": ece,
    }


def compute_binary_bce_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    label_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Binary cross-entropy over labeled steps.

    The model emits one scalar logit for the positive (correct) class.
    sigmoid(logit) is the predicted probability of the correct class, and the
    error-class probability is 1 - sigmoid(logit).
    """
    if label_mask.sum().item() == 0:
        return logits.sum() * 0.0

    return F.binary_cross_entropy_with_logits(
        logits[label_mask],
        y[label_mask],
        reduction="mean",
    )


# Hybrid loss weights are fixed intentionally so that the command-line
# interface and all existing hyperparameters remain unchanged.
HYBRID_BCE_WEIGHT = 0.8
HYBRID_PAIRWISE_WEIGHT = 0.2
PAIRWISE_TEMPERATURE = 0.20


def compute_hybrid_loss(
    logits: torch.Tensor,
    positive_probability: torch.Tensor,
    y: torch.Tensor,
    label_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Hybrid hard-label objective over labeled phase-end steps.

    Components:
        1. Binary cross-entropy with logits:
           Learns the absolute probability of the correct class for every
           labeled step.

        2. Difference-weighted pairwise logistic ranking loss:
           Orders labeled phases within the same trajectory. Pairs whose hard
           labels differ are used; equal-label pairs are ignored. For binary
           labels, every valid positive-negative pair has the same weight.

    The pairwise term is computed from the positive-class probabilities to
    match the original hybrid-loss implementation. BCE is computed from the
    raw logits for numerical stability.
    """
    if label_mask.sum().item() == 0:
        return logits.sum() * 0.0

    bce_loss = compute_binary_bce_loss(
        logits=logits,
        y=y,
        label_mask=label_mask,
    )

    pairwise_losses = []
    batch_size = positive_probability.size(0)

    for b_idx in range(batch_size):
        sample_mask = label_mask[b_idx]
        if sample_mask.sum().item() == 0:
            continue

        sample_pred = positive_probability[b_idx][sample_mask]
        sample_true = y[b_idx][sample_mask]

        if sample_pred.numel() < 2:
            continue

        # All valid unordered phase pairs within one trajectory.
        pair_indices = torch.triu_indices(
            sample_pred.numel(),
            sample_pred.numel(),
            offset=1,
            device=sample_pred.device,
        )
        pred_diff = (
            sample_pred[pair_indices[0]]
            - sample_pred[pair_indices[1]]
        )
        true_diff = (
            sample_true[pair_indices[0]]
            - sample_true[pair_indices[1]]
        )

        # Equal hard labels do not define a ranking relation.
        valid_pair_mask = true_diff.abs() > 1e-12
        if valid_pair_mask.any():
            pred_diff = pred_diff[valid_pair_mask]
            true_diff = true_diff[valid_pair_mask]

            pair_weights = true_diff.abs().detach()
            signed_margin = (
                torch.sign(true_diff)
                * pred_diff
                / PAIRWISE_TEMPERATURE
            )
            pair_loss = (
                F.softplus(-signed_margin) * pair_weights
            ).sum() / pair_weights.sum().clamp(min=1e-12)

            pairwise_losses.append(pair_loss)

    zero = bce_loss.new_zeros(())
    pairwise_loss = (
        torch.stack(pairwise_losses).mean()
        if pairwise_losses
        else zero
    )

    total_loss = (
        HYBRID_BCE_WEIGHT * bce_loss
        + HYBRID_PAIRWISE_WEIGHT * pairwise_loss
    )

    return total_loss


# =========================
# 7. Train and evaluate
# =========================

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float,
    epoch: int,
    warmup_scheduler: Optional[LinearWarmupScheduler] = None,
) -> Dict[str, float]:
    model.train()

    all_true = []
    all_soft_true = []
    all_pred = []
    trajectory_predictions = {}
    source_metrics = SourceMetricAccumulator()
    regression_trajectory_predictions = {}
    total_loss = 0.0
    total_sequences = 0

    pbar = tqdm(
        total=len(loader.dataset),
        desc=f"Train epoch {epoch}",
        dynamic_ncols=True,
    )

    for batch in loader:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        y_soft = batch["y_soft"].to(device)
        label_mask = batch["label_mask"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        batch_size = x.size(0)
        pbar.update(batch_size)

        optimizer.zero_grad(set_to_none=True)

        logits = model(x, attention_mask=attention_mask)
        positive_probability = torch.sigmoid(logits)
        negative_probability = 1.0 - positive_probability
        source_metrics.update(logits, positive_probability, y, y_soft, label_mask, batch["metas"])

        if label_mask.sum().item() == 0:
            continue

        loss = compute_hybrid_loss(
            logits=logits,
            positive_probability=positive_probability,
            y=y,
            label_mask=label_mask,
        )

        loss.backward()

        if grad_clip is not None and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()

        if warmup_scheduler is not None:
            warmup_scheduler.step()

        with torch.no_grad():
            y_true_np = y[label_mask].detach().cpu().numpy()
            y_soft_true_np = y_soft[label_mask].detach().cpu().numpy()
            y_pred_np = (
                positive_probability[label_mask]
                .detach()
                .cpu()
                .numpy()
            )

        all_true.append(y_true_np)
        all_soft_true.append(y_soft_true_np)
        all_pred.append(y_pred_np)

        metas = batch["metas"]
        for b_idx, item in enumerate(metas):
            sample_label_mask = label_mask[b_idx]
            if sample_label_mask.sum().item() == 0:
                continue

            sequence_id = unique_trajectory_draw_key(trajectory_predictions, item["sequence_id"])
            record = trajectory_predictions.setdefault(
                sequence_id,
                {"y_true": [], "y_pred": []},
            )
            record["y_true"].extend(
                y[b_idx][sample_label_mask].detach().cpu().numpy().tolist()
            )
            record["y_pred"].extend(
                positive_probability[b_idx][sample_label_mask]
                .detach()
                .cpu()
                .numpy()
                .tolist()
            )

            regression_record = regression_trajectory_predictions.setdefault(
                sequence_id,
                {"y_true": [], "y_pred": []},
            )
            regression_record["y_true"].extend(
                y_soft[b_idx][sample_label_mask]
                .detach()
                .cpu()
                .numpy()
                .tolist()
            )
            regression_record["y_pred"].extend(
                positive_probability[b_idx][sample_label_mask]
                .detach()
                .cpu()
                .numpy()
                .tolist()
            )

        total_loss += float(loss.item()) * batch_size
        total_sequences += batch_size

    pbar.close()

    if all_true:
        y_true = np.concatenate(all_true)
        y_soft_true = np.concatenate(all_soft_true)
        y_pred = np.concatenate(all_pred)
    else:
        y_true = np.asarray([])
        y_soft_true = np.asarray([])
        y_pred = np.asarray([])

    metrics = compute_metrics(y_true, y_pred)
    metrics.update(compute_trajectory_metrics(trajectory_predictions))
    regression_metrics = compute_regression_metrics(y_soft_true, y_pred)
    regression_metrics.update(
        compute_regression_trajectory_metrics(
            regression_trajectory_predictions
        )
    )
    metrics["regression_metrics"] = regression_metrics
    metrics.update(source_metrics.finalize())

    if total_sequences > 0:
        metrics["loss"] = total_loss / total_sequences
    else:
        metrics["loss"] = np.nan

    metrics["selection_score"] = selection_score(metrics)
    return metrics


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    desc: str = "Eval",
    collect_predictions: bool = False,
) -> Tuple[Dict[str, float], Optional[pd.DataFrame]]:
    model.eval()
    # Training resampling must never duplicate examples during evaluation.
    if isinstance(loader.sampler, WeightedRandomSampler):
        loader = make_data_loader(loader.dataset.sequences, loader.dataset.split_name,
                                  loader.batch_size, False, loader.num_workers)

    all_true = []
    all_soft_true = []
    all_pred = []
    trajectory_predictions = {}
    source_metrics = SourceMetricAccumulator()
    regression_trajectory_predictions = {}
    pred_rows = []
    total_loss = 0.0
    total_sequences = 0

    pbar = tqdm(
        total=len(loader.dataset),
        desc=desc,
        dynamic_ncols=True,
    )

    for batch in loader:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        y_soft = batch["y_soft"].to(device)
        label_mask = batch["label_mask"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        batch_size = x.size(0)
        pbar.update(batch_size)

        logits = model(x, attention_mask=attention_mask)
        positive_probability = torch.sigmoid(logits)
        negative_probability = 1.0 - positive_probability
        source_metrics.update(logits, positive_probability, y, y_soft, label_mask, batch["metas"])

        if label_mask.sum().item() > 0:
            loss = compute_hybrid_loss(
                logits=logits,
                positive_probability=positive_probability,
                y=y,
                label_mask=label_mask,
            )
            total_loss += float(loss.item()) * batch_size
            total_sequences += batch_size

            y_true_np = y[label_mask].detach().cpu().numpy()
            y_soft_true_np = y_soft[label_mask].detach().cpu().numpy()
            y_pred_np = (
                positive_probability[label_mask]
                .detach()
                .cpu()
                .numpy()
            )

            all_true.append(y_true_np)
            all_soft_true.append(y_soft_true_np)
            all_pred.append(y_pred_np)

            metas = batch["metas"]
            for b_idx, item in enumerate(metas):
                sample_label_mask = label_mask[b_idx]
                if sample_label_mask.sum().item() == 0:
                    continue

                sequence_id = unique_trajectory_draw_key(trajectory_predictions, item["sequence_id"])
                record = trajectory_predictions.setdefault(
                    sequence_id,
                    {"y_true": [], "y_pred": []},
                )
                record["y_true"].extend(
                    y[b_idx][sample_label_mask].detach().cpu().numpy().tolist()
                )
                record["y_pred"].extend(
                    positive_probability[b_idx][sample_label_mask]
                    .detach()
                    .cpu()
                    .numpy()
                    .tolist()
                )

                regression_record = regression_trajectory_predictions.setdefault(
                    sequence_id,
                    {"y_true": [], "y_pred": []},
                )
                regression_record["y_true"].extend(
                    y_soft[b_idx][sample_label_mask]
                    .detach()
                    .cpu()
                    .numpy()
                    .tolist()
                )
                regression_record["y_pred"].extend(
                    positive_probability[b_idx][sample_label_mask]
                    .detach()
                    .cpu()
                    .numpy()
                    .tolist()
                )

        if collect_predictions:
            pred_cpu = positive_probability.detach().cpu().numpy()
            label_mask_cpu = label_mask.detach().cpu().numpy()

            metas = batch["metas"]

            for b_idx, item in enumerate(metas):
                step_meta = item["step_meta"]

                for step_idx, meta in enumerate(step_meta):
                    if not label_mask_cpu[b_idx, step_idx]:
                        continue

                    row = meta.copy()
                    row["split"] = item["split"]
                    row["y_pred"] = float(pred_cpu[b_idx, step_idx])
                    row["y_pred_clipped"] = float(
                        np.clip(pred_cpu[b_idx, step_idx], 0.0, 1.0)
                    )
                    row["error"] = float(
                        row["y_pred_clipped"] - row["y_true"]
                    )
                    pred_rows.append(row)

    pbar.close()

    if all_true:
        y_true = np.concatenate(all_true)
        y_soft_true = np.concatenate(all_soft_true)
        y_pred = np.concatenate(all_pred)
    else:
        y_true = np.asarray([])
        y_soft_true = np.asarray([])
        y_pred = np.asarray([])

    metrics = compute_metrics(y_true, y_pred)
    metrics.update(compute_trajectory_metrics(trajectory_predictions))
    regression_metrics = compute_regression_metrics(y_soft_true, y_pred)
    regression_metrics.update(
        compute_regression_trajectory_metrics(
            regression_trajectory_predictions
        )
    )
    metrics["regression_metrics"] = regression_metrics
    metrics.update(source_metrics.finalize())

    if total_sequences > 0:
        metrics["loss"] = total_loss / total_sequences
    else:
        metrics["loss"] = np.nan

    metrics["selection_score"] = selection_score(metrics)
    pred_df = pd.DataFrame(pred_rows) if collect_predictions else None
    return metrics, pred_df


def save_curve(
    history: List[Dict[str, float]],
    output_path: Path,
) -> None:
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    valid_loss = [h["valid_loss"] for h in history]

    finite_loss = np.isfinite(np.asarray(valid_loss, dtype=float))
    if finite_loss.any():
        best_idx = int(np.nanargmin(valid_loss))
        best_metric_text = (
            f"Best valid hybrid loss = {valid_loss[best_idx]:.6f}"
        )
    else:
        best_idx = len(valid_loss) - 1
        best_metric_text = "Best valid hybrid loss = nan"

    best_epoch = epochs[best_idx]

    plt.figure(figsize=(8, 5), dpi=200)
    plt.plot(epochs, train_loss, label="Train Hybrid Loss", linewidth=2)
    plt.plot(epochs, valid_loss, label="Val Hybrid Loss", linewidth=2)
    plt.axvline(
        best_epoch,
        linestyle="--",
        linewidth=1.5,
        label=f"Best epoch = {best_epoch}",
    )
    plt.xlabel("Epoch")
    plt.ylabel("BCE + Pairwise Ranking Loss")
    plt.title(
        "Small Transformer train/val hybrid loss\n"
        f"{best_metric_text}"
    )
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


# =========================
# 8. Feature importance
# =========================

def make_permuted_sequences(
    sequences: List[Dict[str, Any]],
    channel_idx: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """
    Permute one feature channel across all valid step positions in given sequences.
    This is model-agnostic permutation importance.

    The input sequences are already normalized.
    """
    rng = np.random.default_rng(seed)

    values = []
    lengths = []

    for seq in sequences:
        x = seq["x"]
        lengths.append(x.shape[0])
        values.append(x[:, channel_idx].copy())

    flat_values = np.concatenate(values, axis=0)
    rng.shuffle(flat_values)

    new_sequences = copy.deepcopy(sequences)

    offset = 0
    for seq, length in zip(new_sequences, lengths):
        seq["x"][:, channel_idx] = flat_values[offset:offset + length]
        offset += length

    return new_sequences


def compute_permutation_feature_importance(
    model: nn.Module,
    test_sequences: List[Dict[str, Any]],
    device: torch.device,
    batch_size: int,
    num_workers: int,
    repeats: int,
    seed: int,
) -> pd.DataFrame:
    feature_names = [
        "conf",
        "local_conf_std",
        "local_conf_slope",
        "normalized_position",
    ]

    base_dataset = TrajectoryDataset(test_sequences, split_name="test")
    base_loader = DataLoader(
        base_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_trajectory_batch,
    )

    base_metrics, _ = evaluate(
        model=model,
        loader=base_loader,
        device=device,
        desc="Eval baseline for permutation importance",
        collect_predictions=False,
    )

    rows = []
    source_importance_rows = []

    for channel_idx, feature_name in enumerate(feature_names):
        bce_values = []
        roc_auc_values = []
        source_permutations = defaultdict(list)

        for r in range(repeats):
            permuted_sequences = make_permuted_sequences(
                sequences=test_sequences,
                channel_idx=channel_idx,
                seed=seed + 1000 * channel_idx + r,
            )

            perm_dataset = TrajectoryDataset(
                permuted_sequences,
                split_name="test",
            )
            perm_loader = DataLoader(
                perm_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                collate_fn=collate_trajectory_batch,
            )

            perm_metrics, _ = evaluate(
                model=model,
                loader=perm_loader,
                device=device,
                desc=f"Permutation {feature_name} repeat {r + 1}/{repeats}",
                collect_predictions=False,
            )

            bce_values.append(perm_metrics["bce"])
            roc_auc_values.append(perm_metrics["roc_auc"])
            for name, result in perm_metrics["by_source"].items():
                source_permutations[name].append(result)

        row = {
            "feature": feature_name,
            "baseline_bce": base_metrics["bce"],
            "permuted_bce_mean": float(np.nanmean(bce_values)),
            "permuted_bce_std": float(np.nanstd(bce_values)),
            "bce_delta_mean": float(
                np.nanmean(bce_values) - base_metrics["bce"]
            ),
            "baseline_roc_auc": base_metrics["roc_auc"],
            "permuted_roc_auc_mean": float(np.nanmean(roc_auc_values)),
            "permuted_roc_auc_std": float(np.nanstd(roc_auc_values)),
            "roc_auc_delta_mean": float(
                base_metrics["roc_auc"] - np.nanmean(roc_auc_values)
            ),
        }

        rows.append(row)
        for name, results in source_permutations.items():
            baseline = base_metrics["by_source"][name]
            bces = [result["bce"] for result in results]
            aucs = [result["roc_auc"] for result in results]
            source_importance_rows.append({
                "source_name": name, "feature": feature_name,
                "baseline_bce": baseline["bce"],
                "permuted_bce_mean": finite_mean(bces),
                "permuted_bce_std": float(np.nanstd(bces)),
                "bce_delta_mean": finite_mean(bces) - baseline["bce"],
                "baseline_roc_auc": baseline["roc_auc"],
                "permuted_roc_auc_mean": finite_mean(aucs),
                "permuted_roc_auc_std": float(np.nanstd(aucs)),
                "roc_auc_delta_mean": baseline["roc_auc"] - finite_mean(aucs),
            })
    SOURCE_CONTEXT["feature_importance"] = source_importance_rows

    return pd.DataFrame(rows).sort_values(
        "bce_delta_mean",
        ascending=False,
    )


# =========================
# 9. Training orchestration utilities
# =========================

def split_train_test_sequences(
    sequences: List[Dict[str, Any]],
    test_size: float,
    random_state: int,
) -> Tuple[List[int], List[int]]:
    """Create one independent test set for optional GroupKFold mode."""
    if test_size <= 0 or test_size >= 1:
        raise ValueError("test_size must be in (0, 1).")

    indices = np.arange(len(sequences))
    groups = np.asarray([seq["group_id"] for seq in sequences])

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state,
    )
    train_valid_idx, test_idx = next(
        splitter.split(indices, groups=groups)
    )

    train_valid_groups = set(groups[train_valid_idx].tolist())
    test_groups = set(groups[test_idx].tolist())

    if train_valid_groups & test_groups:
        raise RuntimeError("Data leakage: train/valid pool and test groups overlap.")

    return train_valid_idx.tolist(), test_idx.tolist()


def make_data_loader(
    sequences: List[Dict[str, Any]],
    split_name: str,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
) -> DataLoader:
    dataset = TrajectoryDataset(sequences, split_name=split_name)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_trajectory_batch,
    )


def build_model(args: argparse.Namespace, device: torch.device) -> nn.Module:
    return SmallTransformerEncoderBinaryClassifier(
        input_dim=4,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        max_len=args.max_len,
        transformer_type=args.transformer_type,
    ).to(device)


def train_model_with_validation(
    args: argparse.Namespace,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    device: torch.device,
    seed: int,
    best_model_path: Optional[Path] = None,
    log_prefix: str = "",
) -> Tuple[nn.Module, List[Dict[str, float]], int, float, float, int]:
    """Train one model with validation hybrid-loss early stopping."""
    set_seed(seed)

    model = build_model(args, device)
    num_params = count_parameters(model)
    print(f"[INFO] {log_prefix}Trainable parameters: {num_params}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    warmup_scheduler = build_warmup_scheduler(
        args=args,
        optimizer=optimizer,
        train_loader=train_loader,
        num_epochs=args.max_epochs,
        log_prefix=log_prefix,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=max(3, args.patience // 3),
        min_lr=1e-6,
    )

    best_valid_loss = float("inf")
    best_valid_selection_score = float("inf")
    best_valid_roc_auc = float("-inf")
    best_epoch = -1
    epochs_without_improvement = 0
    best_state_dict = None
    history: List[Dict[str, float]] = []

    print(f"[INFO] {log_prefix}Start training...")

    for epoch in range(1, args.max_epochs + 1):
        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            grad_clip=args.grad_clip,
            epoch=epoch,
            warmup_scheduler=warmup_scheduler,
        )

        valid_metrics, _ = evaluate(
            model=model,
            loader=valid_loader,
            device=device,
            desc=f"{log_prefix}Valid epoch {epoch}",
            collect_predictions=False,
        )

        if warmup_scheduler is None or warmup_scheduler.is_finished:
            scheduler.step(valid_metrics["loss"])
        current_lr = optimizer.param_groups[0]["lr"]

        epoch_record = {
            "epoch": int(epoch),
            "lr": float(current_lr),
            "train_loss": float(train_metrics["loss"]),
            "valid_loss": float(valid_metrics["loss"]),
            "train_roc_auc": float(train_metrics["roc_auc"]),
            "valid_roc_auc": float(valid_metrics["roc_auc"]),
            "train_auprc": float(train_metrics["auprc"]),
            "valid_auprc": float(valid_metrics["auprc"]),
            "train_accuracy": float(train_metrics["accuracy"]),
            "valid_accuracy": float(valid_metrics["accuracy"]),
            "train_balanced_accuracy": float(
                train_metrics["balanced_accuracy"]
            ),
            "valid_balanced_accuracy": float(
                valid_metrics["balanced_accuracy"]
            ),
            "train_f1": float(train_metrics["f1"]),
            "valid_f1": float(valid_metrics["f1"]),
            "train_macro_f1": float(train_metrics["macro_f1"]),
            "valid_macro_f1": float(valid_metrics["macro_f1"]),
        }
        epoch_record.update(flat_source_history(train_metrics, valid_metrics))
        history.append(epoch_record)

        print(
            f"[{log_prefix}Epoch {epoch:03d}] "
            f"lr={current_lr:.2e} | "
            f"train_hybrid_loss={train_metrics['loss']:.6f}, "
            f"val_hybrid_loss={valid_metrics['loss']:.6f}, "
            f"train_roc_auc={train_metrics['roc_auc']:.4f}, "
            f"val_roc_auc={valid_metrics['roc_auc']:.4f}, "
            f"train_f1={train_metrics['f1']:.4f}, "
            f"val_f1={valid_metrics['f1']:.4f}"
        )

        valid_loss = float(valid_metrics["loss"])
        valid_roc_auc = float(valid_metrics["roc_auc"])
        improved = (
            np.isfinite(valid_metrics["selection_score"])
            and valid_metrics["selection_score"] + args.min_delta < best_valid_selection_score
        )

        if improved:
            best_valid_selection_score = float(valid_metrics["selection_score"])
            best_valid_loss = valid_loss
            if np.isfinite(valid_roc_auc):
                best_valid_roc_auc = valid_roc_auc
            best_epoch = epoch
            epochs_without_improvement = 0
            best_state_dict = copy.deepcopy(model.state_dict())

            if best_model_path is not None:
                best_model_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(best_state_dict, best_model_path)

            print(
                f"[INFO] {log_prefix}New best model saved at epoch {epoch}: "
                f"val_hybrid_loss={best_valid_loss:.6f}, "
                f"val_roc_auc={valid_roc_auc:.6f}"
            )
        else:
            epochs_without_improvement += 1
            print(
                f"[INFO] {log_prefix}No improvement count: "
                f"{epochs_without_improvement}/{args.patience}"
            )

        if epochs_without_improvement >= args.patience:
            print(
                f"[INFO] {log_prefix}Early stopping at epoch {epoch}. "
                f"Best epoch: {best_epoch}"
            )
            break

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
    elif best_model_path is not None and best_model_path.exists():
        model.load_state_dict(torch.load(best_model_path, map_location=device))
    else:
        best_epoch = max(1, len(history))
        if history:
            best_valid_loss = float(history[-1]["valid_loss"])
            best_valid_roc_auc = float(history[-1]["valid_roc_auc"])
        best_state_dict = copy.deepcopy(model.state_dict())
        if best_model_path is not None:
            best_model_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(best_state_dict, best_model_path)

    return (
        model,
        history,
        best_epoch,
        best_valid_loss,
        best_valid_roc_auc,
        num_params,
    )


def aggregate_cv_histories(
    fold_histories: List[List[Dict[str, float]]],
) -> List[Dict[str, float]]:
    if not fold_histories:
        return []

    max_epoch = max(len(history) for history in fold_histories)
    value_keys = [
        "lr",
        "train_loss",
        "valid_loss",
        "train_roc_auc",
        "valid_roc_auc",
        "train_auprc",
        "valid_auprc",
        "train_accuracy",
        "valid_accuracy",
        "train_balanced_accuracy",
        "valid_balanced_accuracy",
        "train_f1",
        "valid_f1",
        "train_macro_f1",
        "valid_macro_f1",
    ]
    extra_keys = sorted({key for history in fold_histories for record in history
                         for key in record if key.startswith(("train_source", "valid_source", "train_selection", "valid_selection"))})
    value_keys.extend(key for key in extra_keys if key not in value_keys)
    rows: List[Dict[str, float]] = []

    for epoch in range(1, max_epoch + 1):
        records = [
            history[epoch - 1]
            for history in fold_histories
            if len(history) >= epoch
        ]

        row: Dict[str, float] = {
            "epoch": int(epoch),
            "num_active_folds": int(len(records)),
        }

        for key in value_keys:
            values = np.asarray([record.get(key, np.nan) for record in records], dtype=float)
            row[key] = float(np.nanmean(values))
            row[f"{key}_std"] = float(np.nanstd(values))

        rows.append(row)

    return rows


def summarize_fold_metrics(
    fold_metrics: List[Dict[str, Any]],
) -> Dict[str, Dict[str, float]]:
    metric_keys = [
        "loss",
        "bce",
        "roc_auc",
        "auprc",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "macro_f1",
        "mcc",
        "brier_score",
        "ece",
        "macro_trajectory_bce",
        "within_response_roc_auc",
        "pairwise_ranking_accuracy",
    ]

    summary: Dict[str, Dict[str, float]] = {}
    for key in metric_keys:
        values = np.asarray(
            [fold["valid_metrics"].get(key, np.nan) for fold in fold_metrics],
            dtype=float,
        )
        summary[key] = {
            "mean": float(np.nanmean(values)),
            "std": float(np.nanstd(values)),
        }

    return summary


def train_model_fixed_epochs(
    args: argparse.Namespace,
    train_loader: DataLoader,
    device: torch.device,
    num_epochs: int,
    seed: int,
    best_model_path: Path,
    lr_schedule: Optional[Dict[int, float]] = None,
) -> Tuple[nn.Module, List[Dict[str, float]], int]:
    """Refit on the complete non-test pool for the CV-selected epoch count."""
    set_seed(seed)

    model = build_model(args, device)
    num_params = count_parameters(model)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    history: List[Dict[str, float]] = []
    num_epochs = max(1, int(num_epochs))
    warmup_scheduler = (
        build_warmup_scheduler(
            args=args,
            optimizer=optimizer,
            train_loader=train_loader,
            num_epochs=num_epochs,
            log_prefix="Final refit ",
        )
        if lr_schedule is None
        else None
    )

    print(
        f"[INFO] Final refit on full train/valid pool for {num_epochs} epochs."
    )

    for epoch in range(1, num_epochs + 1):
        if lr_schedule is not None and epoch in lr_schedule:
            scheduled_lr = float(lr_schedule[epoch])
            for param_group in optimizer.param_groups:
                param_group["lr"] = scheduled_lr

        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            grad_clip=args.grad_clip,
            epoch=epoch,
            warmup_scheduler=warmup_scheduler,
        )

        current_lr = optimizer.param_groups[0]["lr"]
        history.append({
            "epoch": int(epoch),
            "lr": float(current_lr),
            "train_loss": float(train_metrics["loss"]),
            "train_roc_auc": float(train_metrics["roc_auc"]),
            "train_auprc": float(train_metrics["auprc"]),
            "train_accuracy": float(train_metrics["accuracy"]),
            "train_balanced_accuracy": float(
                train_metrics["balanced_accuracy"]
            ),
            "train_f1": float(train_metrics["f1"]),
            "train_macro_f1": float(train_metrics["macro_f1"]),
        })

        history[-1].update(flat_source_history(train_metrics, {}))

        print(
            f"[Final refit epoch {epoch}] "
            f"train_hybrid_loss={train_metrics['loss']:.6f}, "
            f"train_roc_auc={train_metrics['roc_auc']:.4f}, "
            f"train_f1={train_metrics['f1']:.4f}, "
            f"lr={current_lr:.2e}"
        )

    torch.save(model.state_dict(), best_model_path)
    return model, history, num_params


def build_window_dataset_df(
    sequences: List[Dict[str, Any]],
    sequence_id_to_split: Dict[int, str],
) -> pd.DataFrame:
    step_rows = []
    for seq in sequences:
        split = sequence_id_to_split[seq["sequence_id"]]
        for meta in seq["step_meta"]:
            row = meta.copy()
            row["sequence_id"] = seq["sequence_id"]
            row["split"] = split
            step_rows.append(row)
    return pd.DataFrame(step_rows)


def compute_oof_metrics(
    predictions_df: pd.DataFrame,
    fold_metrics: List[Dict[str, Any]],
) -> Dict[str, float]:
    metrics = compute_metrics(
        predictions_df["y_true_hard"].to_numpy(dtype=float),
        predictions_df["y_pred"].to_numpy(dtype=float),
    )

    trajectory_predictions: Dict[Any, Dict[str, List[float]]] = {}
    regression_trajectory_predictions: Dict[Any, Dict[str, List[float]]] = {}
    for line_idx, group_df in predictions_df.groupby("line_idx", dropna=False):
        trajectory_predictions[line_idx] = {
            "y_true": group_df["y_true_hard"].to_numpy(dtype=float).tolist(),
            "y_pred": group_df["y_pred"].to_numpy(dtype=float).tolist(),
        }
        regression_trajectory_predictions[line_idx] = {
            "y_true": group_df["y_true"].to_numpy(dtype=float).tolist(),
            "y_pred": group_df["y_pred"].to_numpy(dtype=float).tolist(),
        }
    metrics.update(compute_trajectory_metrics(trajectory_predictions))

    regression_metrics = compute_regression_metrics(
        predictions_df["y_true"].to_numpy(dtype=float),
        predictions_df["y_pred"].to_numpy(dtype=float),
    )
    regression_metrics.update(
        compute_regression_trajectory_metrics(
            regression_trajectory_predictions
        )
    )
    metrics["regression_metrics"] = regression_metrics

    valid_counts = np.asarray(
        [fold["num_valid_sequences"] for fold in fold_metrics],
        dtype=float,
    )
    valid_losses = np.asarray(
        [fold["valid_metrics"].get("loss", np.nan) for fold in fold_metrics],
        dtype=float,
    )
    finite_mask = np.isfinite(valid_losses) & (valid_counts > 0)
    if finite_mask.any():
        metrics["loss"] = float(
            np.average(valid_losses[finite_mask], weights=valid_counts[finite_mask])
        )
    else:
        metrics["loss"] = np.nan

    return metrics


# =========================
# 10. Main
# =========================

# =========================
# Multi-source support (metadata never enters the four model features)
# =========================

SOURCE_CONTEXT: Dict[str, Any] = {
    "names": [], "files": [], "selection_metric": "loss",
    "selection_source": None, "weights": {}, "sampling": "proportional",
    "loss_aggregation": "original", "manifest": None, "feature_importance": [], "raw_counts": {},
}

_single_read_jsonl = read_jsonl
_single_get_group_id = get_group_id
_single_build_sequences = build_trajectory_sequences
_single_split_three = split_train_valid_test_sequences
_single_split_two = split_train_test_sequences
_single_hybrid_loss = compute_hybrid_loss
_single_permutation = make_permuted_sequences
_single_oof_metrics = compute_oof_metrics
_single_save_curve = save_curve


def add_multi_source_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input_files", nargs="+", default=None,
                        help="D input JSONLs; each has the unchanged original schema. Overrides the default --input_file.")
    parser.add_argument("--source_names", nargs="+", default=None,
                        help="Unique metadata names, one per input file. Default: source_1, source_2, ...")
    parser.add_argument("--sampling_strategy", choices=["proportional", "balanced"], default="proportional",
                        help="Original shuffled sampling, or source-equal sampling in expectation with replacement. Training only.")
    parser.add_argument("--selection_metric", default="auto", choices=[
        "auto", "loss", "source_macro_trajectory_bce",
        "weighted_source_trajectory_bce", "source_trajectory_bce"],
        help="auto: original loss for one source; source-equal trajectory BCE for multiple sources.")
    parser.add_argument("--selection_source", default=None,
                        help="Source whose trajectory BCE selects checkpoints with source_trajectory_bce.")
    parser.add_argument("--source_weights", type=float, nargs="+", default=None,
                        help="Positive selection weights in source_names order; requires weighted_source_trajectory_bce.")
    parser.add_argument("--loss_aggregation", default="original", choices=["original", "trajectory_mean"],
                        help="Original hybrid loss unchanged by default; optionally average per-trajectory hybrid losses.")
    parser.add_argument("--split_manifest", default=None,
                        help="Reuse an existing split_manifest.json. Every run writes its own manifest in output_dir.")


def configure_sources(args: argparse.Namespace) -> None:
    if args.input_files and args.input_file != "steps.jsonl":
        raise ValueError("Use either --input_file or --input_files, not both.")
    files = list(args.input_files or [args.input_file])
    resolved = [str(Path(path).resolve()) for path in files]
    if len(set(os.path.normcase(path) for path in resolved)) != len(files):
        raise ValueError("The same input file cannot be assigned to multiple sources.")
    names = args.source_names or [f"source_{i + 1}" for i in range(len(files))]
    if len(names) != len(files) or len(set(names)) != len(names) or any(not name.strip() for name in names):
        raise ValueError("--source_names must contain one distinct nonempty name per input file.")
    metric = args.selection_metric
    if metric == "auto":
        metric = "loss" if len(files) == 1 else "source_macro_trajectory_bce"
    if args.selection_source is not None and args.selection_source not in names:
        raise ValueError("--selection_source must be one of --source_names.")
    if metric == "source_trajectory_bce" and not args.selection_source:
        raise ValueError("source_trajectory_bce requires --selection_source.")
    if args.selection_source and metric != "source_trajectory_bce":
        raise ValueError("--selection_source requires --selection_metric source_trajectory_bce.")
    weights = args.source_weights
    if weights is not None:
        if len(weights) != len(names) or any(not np.isfinite(w) or w <= 0 for w in weights):
            raise ValueError("--source_weights requires one finite positive weight per source.")
        if metric != "weighted_source_trajectory_bce":
            raise ValueError("--source_weights requires --selection_metric weighted_source_trajectory_bce.")
    if metric == "weighted_source_trajectory_bce" and weights is None:
        raise ValueError("weighted_source_trajectory_bce requires --source_weights.")
    SOURCE_CONTEXT.update(names=list(names), files=resolved, selection_metric=metric,
                          selection_source=args.selection_source,
                          weights=dict(zip(names, weights or [1.0] * len(names))),
                          sampling=args.sampling_strategy, loss_aggregation=args.loss_aggregation,
                          manifest=None, feature_importance=[], raw_counts={})
    if args.input_files:
        args.input_file = files[0]
    print(f"[INFO] Sources: {dict(zip(names, files))}")
    print(f"[INFO] Checkpoint/early-stop metric: {metric}; LR scheduler remains valid hybrid loss.")


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    files = SOURCE_CONTEXT["files"] or [str(Path(path).resolve())]
    names = SOURCE_CONTEXT["names"] or ["source_1"]
    samples = []
    occurrences = defaultdict(int)
    for name, file_path in zip(names, files):
        records = _single_read_jsonl(file_path)
        SOURCE_CONTEXT["raw_counts"][name] = len(records)
        for record in records:
            payload = {key: value for key, value in record.items() if key != "_line_idx"}
            digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                               separators=(",", ":")).encode("utf-8")).hexdigest()
            occurrence = occurrences[(name, digest)]
            occurrences[(name, digest)] += 1
            record["_source_line_idx"] = record["_line_idx"]
            record["_source_name"] = name
            record["_source_file"] = file_path
            record["_sample_uid"] = f"{name}::{digest}::{occurrence}"
            # Keep existing line_idx outputs globally unique, even if local sample_idx overlaps.
            record["_line_idx"] = len(samples) if len(files) > 1 else record["_source_line_idx"]
            samples.append(record)
    return samples


def get_group_id(sample: Dict[str, Any], group_by: str) -> str:
    group = _single_get_group_id(sample, group_by)
    # Same problem text remains a global group across files. Local sample indices do not.
    if group.startswith("sample::") and len(SOURCE_CONTEXT["names"]) > 1:
        return sample.get("_source_name", "source_1") + "::" + group
    return group


def build_trajectory_sequences(samples, group_by, transformer_type):
    sequences, frame = _single_build_sequences(samples, group_by, transformer_type)
    records = {record["_line_idx"]: record for record in samples}
    for sequence in sequences:
        record = records[sequence["line_idx"]]
        metadata = {"source_name": record["_source_name"],
                    "source_file": record["_source_file"],
                    "source_line_idx": record["_source_line_idx"],
                    "sample_uid": record["_sample_uid"]}
        sequence.update(metadata)
        for step in sequence["step_meta"]:
            step.update(metadata)
    # Match the original auxiliary DataFrame, including otherwise valid unlabeled rows.
    if not frame.empty:
        for column, record_key in [("source_name", "_source_name"), ("source_file", "_source_file"),
                                   ("source_line_idx", "_source_line_idx"), ("sample_uid", "_sample_uid")]:
            frame[column] = frame["line_idx"].map(lambda index: records[index][record_key])
    return sequences, frame


def sequence_source(sequence: Dict[str, Any]) -> str:
    return sequence.get("source_name", sequence["step_meta"][0].get("source_name", "source_1"))


def validate_source_coverage(sequences, split_name):
    names = SOURCE_CONTEXT["names"] or sorted({sequence_source(seq) for seq in sequences})
    missing = [name for name in names if not any(sequence_source(seq) == name for seq in sequences)]
    if missing:
        raise ValueError(f"{split_name} has no supervised trajectories from {missing}. "
                         "Add data, reduce num_folds, change split ratios, or relax optional filters.")


def allocate_group_partitions(sequences, fractions, seed):
    """Partition complete groups, stratifying sources without duplicating any group.

    Disjoint-source groups get exact largest-remainder group counts. If groups
    span multiple sources, use deterministic multi-start greedy allocation and
    require source coverage in every partition. Group integrity takes priority
    over exact sample proportions when several trajectories share a problem.
    """
    fractions = np.asarray(fractions, dtype=float)
    if np.any(fractions <= 0) or not np.isclose(fractions.sum(), 1.0):
        raise ValueError("Partition fractions must be positive and sum to one.")
    names = sorted({sequence_source(seq) for seq in sequences})
    source_index = {name: i for i, name in enumerate(names)}
    groups = defaultdict(list)
    for i, sequence in enumerate(sequences):
        groups[sequence["group_id"]].append(i)
    keys = sorted(groups)
    vectors = np.zeros((len(keys), len(names)), dtype=float)
    for i, key in enumerate(keys):
        for index in groups[key]:
            vectors[i, source_index[sequence_source(sequences[index])]] += 1
    num_parts = len(fractions)
    for column, name in enumerate(names):
        count = int(np.count_nonzero(vectors[:, column]))
        if count < num_parts:
            raise ValueError(f"Source {name!r} has only {count} distinct groups for {num_parts} partitions. "
                             "Reduce num_folds or provide more independent problems.")
    assignments = {}
    if np.all(np.count_nonzero(vectors, axis=1) == 1):
        for source, column in source_index.items():
            indices = np.flatnonzero(vectors[:, column] > 0)
            rng = np.random.default_rng(seed + column)
            indices = rng.permutation(indices)
            targets = fractions * len(indices)
            counts = np.floor(targets).astype(int)
            for part in np.argsort(-(targets - counts), kind="stable")[:len(indices) - counts.sum()]:
                counts[part] += 1
            for part in np.flatnonzero(counts == 0):
                donor = int(np.argmax(counts))
                counts[donor] -= 1
                counts[part] += 1
            start = 0
            for part, count in enumerate(counts):
                for index in indices[start:start + count]:
                    assignments[keys[index]] = part
                start += count
    else:
        target = fractions[:, None] * vectors.sum(axis=0)[None, :]
        rarity = (vectors > 0) / np.maximum(1, (vectors > 0).sum(axis=0))
        priority = rarity.sum(axis=1)
        best = None
        for attempt in range(48):
            rng = np.random.default_rng(seed + attempt)
            order = np.lexsort((rng.random(len(keys)), -vectors.sum(axis=1), -priority))
            actual = np.zeros_like(target)
            proposed = {}
            for index in order:
                vector = vectors[index]
                deltas = (((actual + vector - target) ** 2 - (actual - target) ** 2)
                          / np.maximum(target, 1.0)).sum(axis=1)
                part = int(np.argmin(deltas + rng.random(num_parts) * 1e-9))
                actual[part] += vector
                proposed[keys[index]] = part
            if np.any(actual == 0):
                continue
            score = float((((actual - target) ** 2) / np.maximum(target, 1.0)).sum())
            if best is None or score < best[0]:
                best = (score, proposed)
        if best is None:
            raise ValueError("Cannot allocate shared problem groups while covering every source in every partition. "
                             "Reduce num_folds, adjust ratios, or add independent problem groups.")
        assignments = best[1]
    result = [[] for _ in fractions]
    for index, sequence in enumerate(sequences):
        result[assignments[sequence["group_id"]]].append(index)
    return result


def split_train_test_sequences(sequences, test_size, random_state):
    if not 0 < test_size < 1:
        raise ValueError("test_size must be in (0, 1).")
    manifest = SOURCE_CONTEXT.get("manifest")
    if manifest is not None:
        rows = manifest["samples_by_uid"]
        return ([i for i, seq in enumerate(sequences) if rows[seq["sample_uid"]]["split"] != "test"],
                [i for i, seq in enumerate(sequences) if rows[seq["sample_uid"]]["split"] == "test"])
    if len({sequence_source(seq) for seq in sequences}) == 1:
        return _single_split_two(sequences, test_size, random_state)
    return tuple(allocate_group_partitions(sequences, [1 - test_size, test_size], random_state))


def split_train_valid_test_sequences(sequences, test_size, valid_size, random_state):
    if not 0 < valid_size < 1 or not 0 < test_size < 1 or valid_size + test_size >= 1:
        raise ValueError("test_size and valid_size must be positive and sum to less than one.")
    manifest = SOURCE_CONTEXT.get("manifest")
    if manifest is not None:
        rows = manifest["samples_by_uid"]
        return tuple([i for i, seq in enumerate(sequences)
                      if rows[seq["sample_uid"]]["split"] == split] for split in ("train", "valid", "test"))
    if len({sequence_source(seq) for seq in sequences}) == 1:
        return _single_split_three(sequences, test_size, valid_size, random_state)
    pool, test = split_train_test_sequences(sequences, test_size, random_state)
    inner_valid = valid_size / (1 - test_size)
    train_pos, valid_pos = allocate_group_partitions([sequences[i] for i in pool],
                                                    [1 - inner_valid, inner_valid], random_state + 1)
    return [pool[i] for i in train_pos], [pool[i] for i in valid_pos], test


class SourceGroupKFold:
    def __init__(self, sequences, num_folds, seed):
        self.sequences, self.num_folds, self.seed = sequences, num_folds, seed

    def split(self, X=None, groups=None):
        manifest = SOURCE_CONTEXT.get("manifest")
        if manifest is not None:
            rows = manifest["samples_by_uid"]
            folds = [[i for i, seq in enumerate(self.sequences)
                      if rows[seq["sample_uid"]]["cv_fold"] == fold]
                     for fold in range(1, self.num_folds + 1)]
        elif len({sequence_source(seq) for seq in self.sequences}) == 1:
            yield from GroupKFold(n_splits=self.num_folds).split(X, groups=groups)
            return
        else:
            folds = allocate_group_partitions(self.sequences, [1 / self.num_folds] * self.num_folds, self.seed)
        all_indices = set(range(len(self.sequences)))
        for valid in folds:
            train = sorted(all_indices - set(valid))
            yield np.asarray(train, dtype=int), np.asarray(valid, dtype=int)


def prepare_source_splits(sequences, args, output_dir):
    validate_source_coverage(sequences, "input")
    if args.split_manifest:
        manifest = json.loads(Path(args.split_manifest).read_text(encoding="utf-8"))
        if manifest.get("version") != 1 or manifest.get("group_by") != args.group_by:
            raise ValueError("Split manifest version/group_by differs from this run.")
        if bool(manifest.get("use_group_kfold")) != bool(args.use_group_kfold):
            raise ValueError("Split manifest belongs to a different validation mode.")
        if args.use_group_kfold and manifest.get("num_folds") != args.num_folds:
            raise ValueError("Split manifest num_folds differs from this run.")
        rows = {row["sample_uid"]: row for row in manifest["samples"]}
        if len(rows) != len(manifest["samples"]):
            raise ValueError("Duplicate sample_uid in split manifest.")
        for sequence in sequences:
            row = rows.get(sequence["sample_uid"])
            if row is None or row["group_id"] != sequence["group_id"] or row["source_name"] != sequence_source(sequence):
                raise ValueError("Split manifest does not match the current source names/sample contents/groups.")
            allowed = {"pool", "test"} if args.use_group_kfold else {"train", "valid", "test"}
            if row["split"] not in allowed:
                raise ValueError("Invalid split in manifest.")
            if args.use_group_kfold and row["split"] == "pool" and row.get("cv_fold") not in range(1, args.num_folds + 1):
                raise ValueError("Missing/invalid cv_fold in manifest.")
        retained_names = set(SOURCE_CONTEXT["names"])
        expected_uids = {uid for uid, row in rows.items() if row["source_name"] in retained_names}
        if expected_uids != {seq["sample_uid"] for seq in sequences}:
            raise ValueError("Input sample set changed. Manifest reuse requires identical samples for each retained source; "
                             "do not silently remove validation/test trajectories by subsampling input files.")
        SOURCE_CONTEXT["manifest"] = {**manifest, "samples_by_uid": rows}
    if args.use_group_kfold:
        pool, test = split_train_test_sequences(sequences, args.test_size, args.random_state)
        pool_sequences = [sequences[i] for i in pool]
        validate_source_coverage([sequences[i] for i in test], "test")
        validate_source_coverage(pool_sequences, "train/valid pool")
        folds = list(SourceGroupKFold(pool_sequences, args.num_folds, args.random_state).split(
            np.zeros((len(pool), 1)), np.asarray([seq["group_id"] for seq in pool_sequences])))
        assignments = {sequences[i]["sample_uid"]: ("test", None) for i in test}
        for fold, (train_pos, valid_pos) in enumerate(folds, start=1):
            validate_source_coverage([pool_sequences[i] for i in train_pos], f"fold {fold} train")
            validate_source_coverage([pool_sequences[i] for i in valid_pos], f"fold {fold} valid")
            for pos in valid_pos:
                assignments[pool_sequences[pos]["sample_uid"]] = ("pool", fold)
    else:
        train, valid, test = split_train_valid_test_sequences(sequences, args.test_size, args.valid_size, args.random_state)
        assignments = {}
        for split, indices in [("train", train), ("valid", valid), ("test", test)]:
            validate_source_coverage([sequences[i] for i in indices], split)
            for i in indices:
                assignments[sequences[i]["sample_uid"]] = (split, None)
    if len(assignments) != len(sequences):
        raise ValueError("Split assignment is incomplete or sample identities overlap.")
    group_assignments = defaultdict(set)
    rows = []
    for seq in sequences:
        split, fold = assignments[seq["sample_uid"]]
        group_assignments[seq["group_id"]].add((split, fold))
        rows.append({"sample_uid": seq["sample_uid"], "source_name": sequence_source(seq),
                     "source_line_idx": seq["source_line_idx"], "group_id": seq["group_id"],
                     "split": split, "cv_fold": fold})
    if any(len(values) != 1 for values in group_assignments.values()):
        raise ValueError("Split manifest leaks a group across splits or folds.")
    manifest = {"version": 1, "group_by": args.group_by, "random_state": args.random_state,
                "test_size": args.test_size, "valid_size": args.valid_size,
                "use_group_kfold": args.use_group_kfold, "num_folds": args.num_folds,
                "sources": dict(zip(SOURCE_CONTEXT["names"], SOURCE_CONTEXT["files"])), "samples": rows}
    if args.split_manifest:
        previous = SOURCE_CONTEXT["manifest"]
        manifest["reused_from"] = str(Path(args.split_manifest).resolve())
        manifest["split_random_state"] = previous.get("split_random_state", previous["random_state"])
        manifest["test_size"] = previous["test_size"]
        manifest["valid_size"] = previous["valid_size"]
    path = output_dir / "split_manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    SOURCE_CONTEXT["manifest"] = {**manifest, "samples_by_uid": {row["sample_uid"]: row for row in rows}}
    SOURCE_CONTEXT["manifest_path"] = str(path)
    SOURCE_CONTEXT["valid_counts"] = {name: sum(sequence_source(seq) == name for seq in sequences)
                                      for name in SOURCE_CONTEXT["names"]}
    print(f"[INFO] Saved source-stratified group split: {path}")


def compute_hybrid_loss(logits, positive_probability, y, label_mask):
    if SOURCE_CONTEXT["loss_aggregation"] == "original":
        return _single_hybrid_loss(logits, positive_probability, y, label_mask)
    losses = [_single_hybrid_loss(logits[i:i+1], positive_probability[i:i+1],
                                  y[i:i+1], label_mask[i:i+1])
              for i in range(logits.size(0)) if label_mask[i].any()]
    return torch.stack(losses).mean() if losses else logits.sum() * 0.0


def make_data_loader(sequences, split_name, batch_size, shuffle, num_workers):
    dataset = TrajectoryDataset(sequences, split_name=split_name)
    sampler = None
    if shuffle and SOURCE_CONTEXT["sampling"] == "balanced":
        counts = defaultdict(int)
        for seq in sequences:
            counts[sequence_source(seq)] += 1
        weights = [1.0 / counts[sequence_source(seq)] for seq in sequences]
        sampler = WeightedRandomSampler(weights, num_samples=len(sequences), replacement=True)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle and sampler is None,
                      sampler=sampler, num_workers=num_workers, collate_fn=collate_trajectory_batch)


def unique_trajectory_draw_key(records, sequence_id):
    if sequence_id not in records:
        return sequence_id
    occurrence = 1
    while (sequence_id, occurrence) in records:
        occurrence += 1
    return sequence_id, occurrence


def finite_mean(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(values.mean()) if values.size else float("nan")


def source_aggregates(by_source):
    aggregate = {"by_source": by_source}
    excluded = {"n", "num_sequences", "num_unique_sequences", "num_auc_trajectories", "num_spearman_trajectories"}
    keys = {key for result in by_source.values() for key, value in result.items()
            if key not in excluded and not key.endswith("_pvalue") and isinstance(value, (int, float, np.number))}
    for key in sorted(keys):
        output_key = "source_macro_trajectory_bce" if key == "macro_trajectory_bce" else f"source_macro_{key}"
        aggregate[output_key] = finite_mean([result.get(key, np.nan) for result in by_source.values()])
    soft_keys = {key for result in by_source.values() for key in result.get("regression_metrics", {})
                 if key != "n" and not key.endswith("_pvalue")}
    aggregate["source_macro_regression_metrics"] = {
        key: finite_mean([result["regression_metrics"].get(key, np.nan) for result in by_source.values()])
        for key in sorted(soft_keys)}
    values = [result["macro_trajectory_bce"] for result in by_source.values()]
    weights = [SOURCE_CONTEXT["weights"].get(name, 1.0) for name in by_source]
    aggregate["weighted_source_trajectory_bce"] = float(np.average(values, weights=weights)) if values else float("nan")
    return aggregate


def selection_score(metrics):
    metric = SOURCE_CONTEXT["selection_metric"]
    if metric == "source_trajectory_bce":
        return float(metrics.get("by_source", {}).get(SOURCE_CONTEXT["selection_source"], {}).get("macro_trajectory_bce", np.nan))
    return float(metrics.get(metric, np.nan))


class SourceMetricAccumulator:
    def __init__(self):
        self.records = defaultdict(dict)
        self.soft_records = defaultdict(dict)
        self.unique_ids = defaultdict(set)
        self.loss_sums = defaultdict(float)
        self.counts = defaultdict(int)

    @torch.no_grad()
    def update(self, logits, probability, y, y_soft, mask, metas):
        indices_by_source = defaultdict(list)
        for index, item in enumerate(metas):
            if not mask[index].any():
                continue
            name = sequence_source(item)
            key = len(self.records[name])
            prediction = probability[index][mask[index]].detach().cpu().numpy().tolist()
            self.records[name][key] = {
                "y_true": y[index][mask[index]].detach().cpu().numpy().tolist(), "y_pred": prediction}
            self.soft_records[name][key] = {
                "y_true": y_soft[index][mask[index]].detach().cpu().numpy().tolist(), "y_pred": prediction}
            self.unique_ids[name].add(item["sequence_id"])
            indices_by_source[name].append(index)
        for name, indices in indices_by_source.items():
            loss = compute_hybrid_loss(logits[indices].detach(), probability[indices].detach(), y[indices], mask[indices])
            self.loss_sums[name] += float(loss.item()) * len(indices)
            self.counts[name] += len(indices)

    def finalize(self):
        by_source = {}
        for name, records in sorted(self.records.items()):
            true = np.concatenate([record["y_true"] for record in records.values()])
            pred = np.concatenate([record["y_pred"] for record in records.values()])
            soft = np.concatenate([record["y_true"] for record in self.soft_records[name].values()])
            result = compute_metrics(true, pred)
            result.update(compute_trajectory_metrics(records))
            regression = compute_regression_metrics(soft, pred)
            regression.update(compute_regression_trajectory_metrics(self.soft_records[name]))
            result["regression_metrics"] = regression
            result["loss"] = self.loss_sums[name] / self.counts[name]
            result["num_sequences"] = self.counts[name]
            result["num_unique_sequences"] = len(self.unique_ids[name])
            result["num_auc_trajectories"] = sum(len(set(row["y_true"])) == 2 for row in records.values())
            result["num_spearman_trajectories"] = sum(
                len(row["y_true"]) >= 2 and len(set(row["y_true"])) > 1 and len(set(row["y_pred"])) > 1
                for row in self.soft_records[name].values())
            by_source[name] = result
        return source_aggregates(by_source)


def flat_source_history(train_metrics, valid_metrics):
    result = {}
    for split, metrics in [("train", train_metrics), ("valid", valid_metrics)]:
        if not metrics:
            continue
        result[f"{split}_selection_score"] = metrics["selection_score"]
        for key, value in flatten_metric_values(metrics).items():
            if key.startswith("source_macro_"):
                result[f"{split}_{key}"] = value
        for name, values in metrics.get("by_source", {}).items():
            for key, value in flatten_metric_values(values).items():
                result[f"{split}_source::{name}::{key}"] = value
    return result


def compute_oof_metrics(predictions_df, fold_metrics):
    metrics = _single_oof_metrics(predictions_df, fold_metrics)
    by_source = {}
    for name, frame in predictions_df.groupby("source_name", sort=True):
        source_folds = [{"num_valid_sequences": fold["valid_metrics"]["by_source"][name]["num_sequences"],
                         "valid_metrics": fold["valid_metrics"]["by_source"][name]} for fold in fold_metrics]
        result = _single_oof_metrics(frame, source_folds)
        result["num_sequences"] = int(frame["line_idx"].nunique())
        result["num_unique_sequences"] = result["num_sequences"]
        result["num_auc_trajectories"] = sum(part["y_true_hard"].nunique() == 2 for _, part in frame.groupby("line_idx"))
        result["num_spearman_trajectories"] = sum(
            len(part) >= 2 and part["y_true"].nunique() > 1 and part["y_pred"].nunique() > 1
            for _, part in frame.groupby("line_idx"))
        by_source[name] = result
    metrics.update(source_aggregates(by_source))
    metrics["selection_score"] = selection_score(metrics)
    return metrics


def make_permuted_sequences(sequences, channel_idx, seed):
    # Preserve every source's marginal distribution; never shuffle across models.
    result = copy.deepcopy(sequences)
    indices = defaultdict(list)
    for i, sequence in enumerate(sequences):
        indices[sequence_source(sequence)].append(i)
    for source_index, name in enumerate(sorted(indices)):
        positions = indices[name]
        permuted = _single_permutation([sequences[i] for i in positions], channel_idx, seed + 100003 * source_index)
        for i, sequence in zip(positions, permuted):
            result[i] = sequence
    return result


def save_curve(history, output_path):
    _single_save_curve(history, output_path)
    if SOURCE_CONTEXT["selection_metric"] == "loss" or not history:
        return
    epochs = [row["epoch"] for row in history]
    values = [row["valid_selection_score"] for row in history]
    plt.figure(figsize=(8, 5), dpi=200)
    plt.plot(epochs, values, label=SOURCE_CONTEXT["selection_metric"])
    plt.axvline(epochs[int(np.nanargmin(values))], linestyle="--", label="Best selection score")
    plt.xlabel("Epoch")
    plt.ylabel("Validation selection score")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path.with_name("selection_curve.png"))
    plt.close()


def attach_source_outputs(metrics, args, sequences, output_dir, train_metrics, valid_metrics, test_metrics,
                          cross_validation_info=None):
    rows = []
    for split, results in [("train", train_metrics), ("valid", valid_metrics), ("test", test_metrics)]:
        for name, result in results["by_source"].items():
            rows.append({"split": split, "source_name": name, **flatten_metric_values(result)})
    pd.DataFrame(rows).to_csv(output_dir / "source_metrics.csv", index=False, encoding="utf-8-sig")
    if cross_validation_info is not None:
        fold_rows = []
        for fold in cross_validation_info["folds"]:
            for split in ("train", "valid"):
                for name, result in fold[f"{split}_metrics"]["by_source"].items():
                    fold_rows.append({"fold": fold["fold"], "split": split,
                                      "source_name": name, **flatten_metric_values(result)})
        pd.DataFrame(fold_rows).to_csv(output_dir / "cross_validation_source_metrics.csv",
                                     index=False, encoding="utf-8-sig")
    importance = SOURCE_CONTEXT.get("feature_importance", [])
    if importance:
        pd.DataFrame(importance).to_csv(output_dir / "source_feature_importance.csv", index=False, encoding="utf-8-sig")
    metrics["input_files"] = SOURCE_CONTEXT["files"]
    metrics["test_size"] = SOURCE_CONTEXT["manifest"]["test_size"]
    metrics["valid_size"] = SOURCE_CONTEXT["manifest"]["valid_size"]
    metrics["sources"] = [{"source_name": name, "input_file": file,
                           "num_raw_samples": SOURCE_CONTEXT["raw_counts"].get(name, 0),
                           "num_valid_sequences_before_filters": SOURCE_CONTEXT["valid_counts"].get(name, 0)}
                          for name, file in zip(SOURCE_CONTEXT["names"], SOURCE_CONTEXT["files"])]
    metrics["multi_source"] = {
        "source_identity_is_model_input": False,
        "sampling_strategy": args.sampling_strategy,
        "balanced_sampling_epoch_size": "number of training trajectories; source-equal in expectation, with replacement",
        "loss_aggregation": args.loss_aggregation,
        "selection_metric": SOURCE_CONTEXT["selection_metric"],
        "selection_source": args.selection_source,
        "selection_weights": SOURCE_CONTEXT["weights"],
        "lr_scheduler_metric": "valid_hybrid_loss (unchanged)",
        "split_manifest": SOURCE_CONTEXT["manifest_path"],
        "validation_counts_kind": "out_of_fold" if args.use_group_kfold else "holdout",
        "permutation_scope": "within source",
        "source_loss_definition": "Original hybrid loss computed on each source subset within a batch, averaged by trajectory count; not a decomposition of the global batch loss.",
    }
    metrics["training"]["early_stopping_metric"] = (
        "valid_hybrid_loss" if SOURCE_CONTEXT["selection_metric"] == "loss"
        else "valid_" + SOURCE_CONTEXT["selection_metric"])
    metrics["training"]["best_valid_selection_score"] = valid_metrics["selection_score"]
    metrics["multi_source"]["counts_by_split"] = {
        split: {name: {"num_sequences": result["num_unique_sequences"], "num_labeled_steps": result["n"]}
                for name, result in results["by_source"].items()}
        for split, results in [("train", train_metrics), ("valid", valid_metrics), ("test", test_metrics)]}

def flatten_metric_values(values, prefix=""):
    result = {}
    for key, value in values.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            result.update(flatten_metric_values(value, name + "."))
        else:
            result[name] = value
    return result


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--input_file", type=str, default="steps.jsonl")
    parser.add_argument("--output_dir", type=str, default="./small_transformer_value_output")

    parser.add_argument(
        "--group_by",
        type=str,
        default="problem",
        choices=["problem", "sample_idx", "line_idx"],
    )
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--valid_size", type=float, default=0.1)
    parser.add_argument("--random_state", type=int, default=42)

    parser.add_argument(
        "--use_group_kfold",
        action="store_true",
        help=(
            "Use GroupKFold on the non-test pool. The independent test set is "
            "still created with --test_size and is evaluated only after CV."
        ),
    )
    parser.add_argument(
        "--num_folds",
        type=int,
        default=5,
        help="Number of GroupKFold folds when --use_group_kfold is enabled.",
    )

    # Model hyperparameters
    parser.add_argument("--d_model", type=int, default=32)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dim_feedforward", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--max_len", type=int, default=2048)
    parser.add_argument(
        "--transformer_type",
        type=str,
        default="bidirectional",
        choices=["bidirectional", "causal"],
    )

    # Training hyperparameters
    parser.add_argument("--max_epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--min_delta", type=float, default=1e-5)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--use_warmup",
        action="store_true",
        help="Enable linear learning-rate warmup before ReduceLROnPlateau.",
    )
    parser.add_argument(
        "--warmup_ratio",
        type=float,
        default=0.05,
        help=(
            "Fraction of the planned optimizer steps used for linear warmup "
            "when --use_warmup is enabled."
        ),
    )
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=0)

    # Optional data filtering
    parser.add_argument(
        "--remove_short_low_confidence_steps",
        action="store_true",
        help=(
            "Remove an interior step when its confidence is lower than both "
            "neighboring steps by at least --low_confidence_gap_threshold "
            "and its token span is smaller than "
            "--short_step_token_threshold."
        ),
    )
    parser.add_argument(
        "--low_confidence_gap_threshold",
        type=float,
        default=0.20,
        help=(
            "Minimum absolute confidence gap from both neighboring steps for "
            "the optional short low-confidence step removal rule."
        ),
    )
    parser.add_argument(
        "--short_step_token_threshold",
        type=int,
        default=6,
        help=(
            "A qualifying low-confidence step is removed only when its token "
            "span is strictly smaller than this value."
        ),
    )
    parser.add_argument(
        "--remove_zero_dominated_samples",
        action="store_true",
        help=(
            "Remove a sample when its first labeled step has value 0 and the "
            "fraction of labeled steps with value 0 is at least "
            "--zero_label_ratio_threshold."
        ),
    )
    parser.add_argument(
        "--zero_label_ratio_threshold",
        type=float,
        default=0.80,
        help=(
            "Minimum zero-label fraction for the optional sample-level "
            "filtering rule."
        ),
    )
    parser.add_argument(
        "--filter_scope",
        type=str,
        default="train_only",
        choices=["train_only", "train_and_test"],
        help=(
            "Apply enabled filtering rules only to the non-test training side "
            "(including validation), or to both the training side and test set."
        ),
    )

    # Feature importance
    parser.add_argument("--permutation_repeats", type=int, default=5)

    add_multi_source_arguments(parser)
    args = parser.parse_args()
    configure_sources(args)

    if args.use_group_kfold and args.num_folds < 2:
        raise ValueError("num_folds must be at least 2.")

    if not 0.0 <= args.warmup_ratio < 1.0:
        raise ValueError("warmup_ratio must be in [0, 1).")

    if args.low_confidence_gap_threshold < 0.0:
        raise ValueError(
            "low_confidence_gap_threshold must be non-negative."
        )

    if args.short_step_token_threshold <= 0:
        raise ValueError(
            "short_step_token_threshold must be greater than 0."
        )

    if not 0.0 <= args.zero_label_ratio_threshold <= 1.0:
        raise ValueError(
            "zero_label_ratio_threshold must be in [0, 1]."
        )

    set_seed(args.random_state)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_csv_path = output_dir / "window_dataset.csv"
    predictions_csv_path = output_dir / "test_predictions.csv"
    metrics_json_path = output_dir / "metrics.json"
    feature_importance_csv_path = output_dir / "feature_importance.csv"
    curve_png_path = output_dir / "curve.png"
    curve_csv_path = output_dir / "curve.csv"
    best_model_path = output_dir / "best_model.pt"

    cv_metrics_csv_path = output_dir / "cross_validation_metrics.csv"
    cv_predictions_csv_path = output_dir / "cross_validation_predictions.csv"

    print(f"[INFO] Reading: {args.input_file}")
    samples = read_jsonl(args.input_file)
    print(f"[INFO] Loaded raw samples: {len(samples)}")


    print("[INFO] Building full-trajectory 4D sequences...")
    sequences, all_steps_df = build_trajectory_sequences(
        samples=samples,
        group_by=args.group_by,
        transformer_type=args.transformer_type,
    )


    if not sequences:
        raise ValueError(
            "No valid sequence was built. Please check steps, token_avg_confidence, "
            "first_token_index, and step_prospective_correctness."
        )

    print(f"[INFO] Valid supervised sequences: {len(sequences)}")
    print(
        f"[INFO] Total labeled steps: "
        f"{sum(int(seq['label_mask'].sum()) for seq in sequences)}"
    )
    print(f"[INFO] Total groups: {len(set(seq['group_id'] for seq in sequences))}")

    prepare_source_splits(sequences, args, output_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    if not args.use_group_kfold:
        train_idx, valid_idx, test_idx = split_train_valid_test_sequences(
            sequences=sequences,
            test_size=args.test_size,
            valid_size=args.valid_size,
            random_state=args.random_state,
        )

        train_sequences_raw = [sequences[i] for i in train_idx]
        valid_sequences_raw = [sequences[i] for i in valid_idx]
        test_sequences_raw = [sequences[i] for i in test_idx]

        train_sequences_raw = apply_optional_sequence_filters(
            sequences=train_sequences_raw,
            args=args,
            split_name="train",
            transformer_type=args.transformer_type,
        )
        valid_sequences_raw = apply_optional_sequence_filters(
            sequences=valid_sequences_raw,
            args=args,
            split_name="valid",
            transformer_type=args.transformer_type,
        )
        if args.filter_scope == "train_and_test":
            test_sequences_raw = apply_optional_sequence_filters(
                sequences=test_sequences_raw,
                args=args,
                split_name="test",
                transformer_type=args.transformer_type,
            )

        if not train_sequences_raw:
            raise ValueError(
                "No training sequence remains after optional filtering."
            )
        if not valid_sequences_raw:
            raise ValueError(
                "No validation sequence remains after optional filtering."
            )
        if not test_sequences_raw:
            raise ValueError(
                "No test sequence remains after optional filtering."
            )

        train_groups = set(seq["group_id"] for seq in train_sequences_raw)
        valid_groups = set(seq["group_id"] for seq in valid_sequences_raw)
        test_groups = set(seq["group_id"] for seq in test_sequences_raw)


        print(f"[INFO] Train sequences: {len(train_sequences_raw)}")
        print(f"[INFO] Valid sequences: {len(valid_sequences_raw)}")
        print(f"[INFO] Test sequences:  {len(test_sequences_raw)}")
        print(
            f"[INFO] Train labeled steps: "
            f"{sum(int(seq['label_mask'].sum()) for seq in train_sequences_raw)}"
        )
        print(
            f"[INFO] Valid labeled steps: "
            f"{sum(int(seq['label_mask'].sum()) for seq in valid_sequences_raw)}"
        )
        print(
            f"[INFO] Test labeled steps:  "
            f"{sum(int(seq['label_mask'].sum()) for seq in test_sequences_raw)}"
        )

        sequence_id_to_split: Dict[int, str] = {}
        for seq in train_sequences_raw:
            sequence_id_to_split[seq["sequence_id"]] = "train"
        for seq in valid_sequences_raw:
            sequence_id_to_split[seq["sequence_id"]] = "valid"
        for seq in test_sequences_raw:
            sequence_id_to_split[seq["sequence_id"]] = "test"

        sequences_for_output = (
            train_sequences_raw
            + valid_sequences_raw
            + test_sequences_raw
        )
        window_dataset_df = build_window_dataset_df(
            sequences=sequences_for_output,
            sequence_id_to_split=sequence_id_to_split,
        )
        window_dataset_df.to_csv(
            dataset_csv_path,
            index=False,
            encoding="utf-8-sig",
        )
        print(f"[INFO] Saved dataset CSV: {dataset_csv_path}")

        validate_source_coverage(train_sequences_raw, "train")
        validate_source_coverage(valid_sequences_raw, "valid")
        validate_source_coverage(test_sequences_raw, "test")
        normalizer = FeatureNormalizer()
        normalizer.fit(train_sequences_raw)
        train_sequences = normalizer.transform_sequences(train_sequences_raw)
        valid_sequences = normalizer.transform_sequences(valid_sequences_raw)
        test_sequences = normalizer.transform_sequences(test_sequences_raw)

        train_loader = make_data_loader(
            train_sequences,
            "train",
            args.batch_size,
            True,
            args.num_workers,
        )
        valid_loader = make_data_loader(
            valid_sequences,
            "valid",
            args.batch_size,
            False,
            args.num_workers,
        )
        test_loader = make_data_loader(
            test_sequences,
            "test",
            args.batch_size,
            False,
            args.num_workers,
        )

        (
            model,
            history,
            best_epoch,
            best_valid_loss,
            best_valid_roc_auc,
            num_params,
        ) = train_model_with_validation(
            args=args,
            train_loader=train_loader,
            valid_loader=valid_loader,
            device=device,
            seed=args.random_state,
            best_model_path=best_model_path,
        )

        pd.DataFrame(history).to_csv(
            curve_csv_path,
            index=False,
            encoding="utf-8-sig",
        )
        save_curve(history=history, output_path=curve_png_path)
        print(f"[INFO] Saved curve CSV: {curve_csv_path}")
        print(f"[INFO] Saved curve PNG: {curve_png_path}")

        print("[INFO] Final evaluation on train/valid/test using best model...")
        train_metrics, _ = evaluate(
            model=model,
            loader=train_loader,
            device=device,
            desc="Final train eval",
            collect_predictions=False,
        )
        valid_metrics, _ = evaluate(
            model=model,
            loader=valid_loader,
            device=device,
            desc="Final valid eval",
            collect_predictions=False,
        )
        test_metrics, test_predictions_df = evaluate(
            model=model,
            loader=test_loader,
            device=device,
            desc="Final test eval",
            collect_predictions=True,
        )

        test_predictions_df.to_csv(
            predictions_csv_path,
            index=False,
            encoding="utf-8-sig",
        )
        print(f"[INFO] Saved test predictions: {predictions_csv_path}")

        print("[INFO] Computing permutation feature importance...")
        feature_importance_df = compute_permutation_feature_importance(
            model=model,
            test_sequences=test_sequences,
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            repeats=args.permutation_repeats,
            seed=args.random_state,
        )
        feature_importance_df.to_csv(
            feature_importance_csv_path,
            index=False,
            encoding="utf-8-sig",
        )
        print(f"[INFO] Saved feature importance: {feature_importance_csv_path}")

        num_train_sequences = len(train_sequences)
        num_valid_sequences = len(valid_sequences)
        num_test_sequences = len(test_sequences)
        num_train_groups = len(train_groups)
        num_valid_groups = len(valid_groups)
        num_test_groups = len(test_groups)
        num_train_labeled_steps = sum(
            int(seq["label_mask"].sum()) for seq in train_sequences_raw
        )
        num_valid_labeled_steps = sum(
            int(seq["label_mask"].sum()) for seq in valid_sequences_raw
        )
        num_test_labeled_steps = sum(
            int(seq["label_mask"].sum()) for seq in test_sequences_raw
        )
        cross_validation_info = None

    else:
        train_valid_idx, test_idx = split_train_test_sequences(
            sequences=sequences,
            test_size=args.test_size,
            random_state=args.random_state,
        )

        train_valid_sequences_raw = [
            sequences[i] for i in train_valid_idx
        ]
        test_sequences_raw = [sequences[i] for i in test_idx]

        train_valid_sequences_raw = apply_optional_sequence_filters(
            sequences=train_valid_sequences_raw,
            args=args,
            split_name="train/valid pool",
            transformer_type=args.transformer_type,
        )
        if args.filter_scope == "train_and_test":
            test_sequences_raw = apply_optional_sequence_filters(
                sequences=test_sequences_raw,
                args=args,
                split_name="test",
                transformer_type=args.transformer_type,
            )

        if not train_valid_sequences_raw:
            raise ValueError(
                "No train/valid sequence remains after optional filtering."
            )
        if not test_sequences_raw:
            raise ValueError(
                "No test sequence remains after optional filtering."
            )

        train_valid_groups_array = np.asarray([
            seq["group_id"] for seq in train_valid_sequences_raw
        ])
        unique_train_valid_groups = np.unique(train_valid_groups_array)

        if len(unique_train_valid_groups) < args.num_folds:
            raise ValueError(
                f"GroupKFold requires at least num_folds distinct groups in the "
                f"non-test pool, but got {len(unique_train_valid_groups)} groups "
                f"for num_folds={args.num_folds}."
            )

        test_groups = set(seq["group_id"] for seq in test_sequences_raw)
        train_valid_groups = set(train_valid_groups_array.tolist())


        print("[INFO] GroupKFold mode enabled.")
        print(
            f"[INFO] Train/valid pool sequences: "
            f"{len(train_valid_sequences_raw)}"
        )
        print(f"[INFO] Independent test sequences: {len(test_sequences_raw)}")
        print(f"[INFO] Train/valid pool groups: {len(train_valid_groups)}")
        print(f"[INFO] Test groups: {len(test_groups)}")
        print(f"[INFO] Number of folds: {args.num_folds}")

        group_kfold = SourceGroupKFold(train_valid_sequences_raw, args.num_folds, args.random_state)
        fold_metrics: List[Dict[str, Any]] = []
        fold_histories: List[List[Dict[str, float]]] = []
        fold_prediction_frames: List[pd.DataFrame] = []
        fold_best_epochs: List[int] = []

        split_iterator = group_kfold.split(
            X=np.zeros(
                (len(train_valid_sequences_raw), 1),
                dtype=np.float32,
            ),
            groups=train_valid_groups_array,
        )

        for fold_idx, (fold_train_pos, fold_valid_pos) in enumerate(
            split_iterator,
            start=1,
        ):
            fold_train_raw = [
                train_valid_sequences_raw[pos]
                for pos in fold_train_pos
            ]
            fold_valid_raw = [
                train_valid_sequences_raw[pos]
                for pos in fold_valid_pos
            ]
            fold_train_groups = set(seq["group_id"] for seq in fold_train_raw)
            fold_valid_groups = set(seq["group_id"] for seq in fold_valid_raw)

            if fold_train_groups & fold_valid_groups:
                raise RuntimeError(
                    f"Data leakage in fold {fold_idx}: train and valid groups overlap."
                )

            print("\n" + "=" * 70)
            print(f"[INFO] Fold {fold_idx}/{args.num_folds}")
            print(f"[INFO] Fold train sequences: {len(fold_train_raw)}")
            print(f"[INFO] Fold valid sequences: {len(fold_valid_raw)}")
            print(f"[INFO] Fold train groups: {len(fold_train_groups)}")
            print(f"[INFO] Fold valid groups: {len(fold_valid_groups)}")

            validate_source_coverage(fold_train_raw, "fold train")
            validate_source_coverage(fold_valid_raw, "fold valid")
            fold_normalizer = FeatureNormalizer()
            fold_normalizer.fit(fold_train_raw)
            fold_train = fold_normalizer.transform_sequences(fold_train_raw)
            fold_valid = fold_normalizer.transform_sequences(fold_valid_raw)

            fold_train_loader = make_data_loader(
                fold_train,
                "train",
                args.batch_size,
                True,
                args.num_workers,
            )
            fold_valid_loader = make_data_loader(
                fold_valid,
                "valid",
                args.batch_size,
                False,
                args.num_workers,
            )

            fold_dir = output_dir / f"fold_{fold_idx}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            fold_best_model_path = fold_dir / "best_model.pt"
            fold_curve_csv_path = fold_dir / "curve.csv"
            fold_curve_png_path = fold_dir / "curve.png"

            (
                fold_model,
                fold_history,
                fold_best_epoch,
                fold_best_loss,
                fold_best_roc_auc,
                fold_num_params,
            ) = train_model_with_validation(
                args=args,
                train_loader=fold_train_loader,
                valid_loader=fold_valid_loader,
                device=device,
                seed=args.random_state + fold_idx,
                best_model_path=fold_best_model_path,
                log_prefix=f"Fold {fold_idx} ",
            )

            pd.DataFrame(fold_history).to_csv(
                fold_curve_csv_path,
                index=False,
                encoding="utf-8-sig",
            )
            save_curve(fold_history, fold_curve_png_path)

            fold_train_metrics, _ = evaluate(
                model=fold_model,
                loader=fold_train_loader,
                device=device,
                desc=f"Fold {fold_idx} final train eval",
                collect_predictions=False,
            )
            fold_valid_metrics, fold_predictions_df = evaluate(
                model=fold_model,
                loader=fold_valid_loader,
                device=device,
                desc=f"Fold {fold_idx} final valid eval",
                collect_predictions=True,
            )
            fold_predictions_df["cv_fold"] = fold_idx
            fold_prediction_frames.append(fold_predictions_df)

            fold_metrics.append({
                "fold": int(fold_idx),
                "num_train_sequences": int(len(fold_train_raw)),
                "num_valid_sequences": int(len(fold_valid_raw)),
                "num_train_groups": int(len(fold_train_groups)),
                "num_valid_groups": int(len(fold_valid_groups)),
                "best_epoch": int(fold_best_epoch),
                "best_valid_loss": float(fold_best_loss),
                "best_valid_roc_auc": float(fold_best_roc_auc),
                "best_valid_selection_score": float(fold_history[fold_best_epoch - 1]["valid_selection_score"]),
                "normalization": fold_normalizer.to_dict(),
                "num_trainable_parameters": int(fold_num_params),
                "train_metrics": fold_train_metrics,
                "valid_metrics": fold_valid_metrics,
            })
            fold_histories.append(fold_history)
            fold_best_epochs.append(int(fold_best_epoch))

        cv_predictions_df = pd.concat(
            fold_prediction_frames,
            ignore_index=True,
        )
        cv_predictions_df.to_csv(
            cv_predictions_csv_path,
            index=False,
            encoding="utf-8-sig",
        )

        cv_oof_metrics = compute_oof_metrics(
            predictions_df=cv_predictions_df,
            fold_metrics=fold_metrics,
        )
        cv_fold_summary = summarize_fold_metrics(fold_metrics)

        cv_metric_rows = []
        for fold in fold_metrics:
            row = {
                "fold": fold["fold"],
                "num_train_sequences": fold["num_train_sequences"],
                "num_valid_sequences": fold["num_valid_sequences"],
                "num_train_groups": fold["num_train_groups"],
                "num_valid_groups": fold["num_valid_groups"],
                "best_epoch": fold["best_epoch"],
                "best_valid_loss": fold["best_valid_loss"],
                "best_valid_roc_auc": fold["best_valid_roc_auc"],
            }
            for key, value in fold["valid_metrics"].items():
                if isinstance(value, dict):
                    continue
                if not isinstance(value, dict):
                    row[f"valid_{key}"] = value
            cv_metric_rows.append(row)

        pd.DataFrame(cv_metric_rows).to_csv(
            cv_metrics_csv_path,
            index=False,
            encoding="utf-8-sig",
        )

        aggregate_history = aggregate_cv_histories(fold_histories)
        pd.DataFrame(aggregate_history).to_csv(
            curve_csv_path,
            index=False,
            encoding="utf-8-sig",
        )
        save_curve(aggregate_history, curve_png_path)
        print(f"[INFO] Saved aggregate curve CSV: {curve_csv_path}")
        print(f"[INFO] Saved aggregate curve PNG: {curve_png_path}")

        selected_epochs = max(
            1,
            int(round(float(np.median(np.asarray(fold_best_epochs, dtype=float))))),
        )
        best_epoch = selected_epochs
        best_valid_loss = float(cv_oof_metrics["loss"])
        best_valid_roc_auc = float(cv_oof_metrics["roc_auc"])

        averaged_lr_schedule = {
            int(row["epoch"]): float(row["lr"])
            for row in aggregate_history
            if int(row["epoch"]) <= selected_epochs
        }

        normalizer = FeatureNormalizer()
        validate_source_coverage(train_valid_sequences_raw, "final train")
        validate_source_coverage(test_sequences_raw, "test")
        normalizer.fit(train_valid_sequences_raw)
        train_sequences = normalizer.transform_sequences(train_valid_sequences_raw)
        test_sequences = normalizer.transform_sequences(test_sequences_raw)

        sequence_id_to_split = {
            seq["sequence_id"]: "train" for seq in train_valid_sequences_raw
        }
        sequence_id_to_split.update({
            seq["sequence_id"]: "test" for seq in test_sequences_raw
        })
        sequences_for_output = (
            train_valid_sequences_raw + test_sequences_raw
        )
        window_dataset_df = build_window_dataset_df(
            sequences=sequences_for_output,
            sequence_id_to_split=sequence_id_to_split,
        )
        window_dataset_df.to_csv(
            dataset_csv_path,
            index=False,
            encoding="utf-8-sig",
        )
        print(f"[INFO] Saved dataset CSV: {dataset_csv_path}")

        train_loader = make_data_loader(
            train_sequences,
            "train",
            args.batch_size,
            True,
            args.num_workers,
        )
        test_loader = make_data_loader(
            test_sequences,
            "test",
            args.batch_size,
            False,
            args.num_workers,
        )

        model, final_refit_history, num_params = train_model_fixed_epochs(
            args=args,
            train_loader=train_loader,
            device=device,
            num_epochs=selected_epochs,
            seed=args.random_state + 10000,
            best_model_path=best_model_path,
            lr_schedule=averaged_lr_schedule,
        )

        train_metrics, _ = evaluate(
            model=model,
            loader=train_loader,
            device=device,
            desc="Final refit train eval",
            collect_predictions=False,
        )
        valid_metrics = cv_oof_metrics
        test_metrics, test_predictions_df = evaluate(
            model=model,
            loader=test_loader,
            device=device,
            desc="Final independent test eval",
            collect_predictions=True,
        )

        test_predictions_df.to_csv(
            predictions_csv_path,
            index=False,
            encoding="utf-8-sig",
        )
        print(f"[INFO] Saved test predictions: {predictions_csv_path}")

        print("[INFO] Computing permutation feature importance...")
        feature_importance_df = compute_permutation_feature_importance(
            model=model,
            test_sequences=test_sequences,
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            repeats=args.permutation_repeats,
            seed=args.random_state,
        )
        feature_importance_df.to_csv(
            feature_importance_csv_path,
            index=False,
            encoding="utf-8-sig",
        )
        print(f"[INFO] Saved feature importance: {feature_importance_csv_path}")

        train_groups = train_valid_groups
        valid_groups = set()
        num_train_sequences = len(train_sequences)
        num_valid_sequences = 0
        num_test_sequences = len(test_sequences)
        num_train_groups = len(train_groups)
        num_valid_groups = 0
        num_test_groups = len(test_groups)
        num_train_labeled_steps = sum(
            int(seq["label_mask"].sum()) for seq in train_valid_sequences_raw
        )
        num_valid_labeled_steps = 0
        num_test_labeled_steps = sum(
            int(seq["label_mask"].sum()) for seq in test_sequences_raw
        )
        cross_validation_info = {
            "enabled": True,
            "num_folds": int(args.num_folds),
            "selection_rule": "rounded median of fold best epochs",
            "selected_final_refit_epochs": int(selected_epochs),
            "oof_metrics": cv_oof_metrics,
            "fold_metric_summary": cv_fold_summary,
            "folds": fold_metrics,
            "final_refit_history": final_refit_history,
            "cross_validation_metrics_csv": str(cv_metrics_csv_path),
            "cross_validation_predictions_csv": str(cv_predictions_csv_path),
        }

    metrics = {
        "input_file": args.input_file,
        "group_by": args.group_by,
        "test_size": args.test_size,
        "valid_size": args.valid_size,
        "random_state": args.random_state,
        "num_total_sequences": int(len(sequences_for_output)),
        "num_train_sequences": int(num_train_sequences),
        "num_valid_sequences": int(num_valid_sequences),
        "num_test_sequences": int(num_test_sequences),
        "num_total_groups": int(
            len(set(seq["group_id"] for seq in sequences_for_output))
        ),
        "num_train_groups": int(num_train_groups),
        "num_valid_groups": int(num_valid_groups),
        "num_test_groups": int(num_test_groups),
        "num_train_labeled_steps": int(num_train_labeled_steps),
        "num_valid_labeled_steps": int(num_valid_labeled_steps),
        "num_test_labeled_steps": int(num_test_labeled_steps),
        "feature_description": {
            "input_shape_per_sample": "[num_steps, 4]",
            "features": [
                "conf_t",
                "local_conf_std over [previous, current, next] in bidirectional mode or [previous_previous, previous, current] in causal mode",
                "local_conf_slope over the same mode-dependent window",
                "normalized end position"
            ],
            "note": "The local confidence window is mode-dependent: causal uses only current and past steps, while bidirectional uses the centered previous/current/next window."
        },
        "normalization": normalizer.to_dict(),
        "model": {
            "name": "SmallTransformerEncoderBinaryClassifier",
            "input_dim": 4,
            "d_model": args.d_model,
            "nhead": args.nhead,
            "num_layers": args.num_layers,
            "dim_feedforward": args.dim_feedforward,
            "dropout": args.dropout,
            "max_len": args.max_len,
            "num_trainable_parameters": int(num_params),
            "output_head": "one scalar logit for positive(correct) class",
            "output_activation": "sigmoid; negative probability = 1 - positive probability",
        },
        "training": {
            "optimizer": "AdamW",
            "lr": args.lr,
            "use_warmup": args.use_warmup,
            "warmup_ratio": args.warmup_ratio,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "max_epochs": args.max_epochs,
            "patience": args.patience,
            "min_delta": args.min_delta,
            "grad_clip": args.grad_clip,
            "loss": "Weighted hybrid loss over labeled steps: BCE with logits plus difference-weighted pairwise logistic ranking loss; hard labels are 0 if MC soft label is 0, otherwise 1",
            "regression_evaluation_target": "original step_prospective_correctness MC soft label",
            "early_stopping_metric": "valid_hybrid_loss",
            "best_epoch": int(best_epoch),
            "best_valid_loss": float(best_valid_loss),
            "best_valid_roc_auc": float(best_valid_roc_auc),
        },
        "train_metrics": train_metrics,
        "valid_metrics": valid_metrics,
        "test_metrics": test_metrics,
    }

    attach_source_outputs(metrics, args, sequences_for_output, output_dir,
                          train_metrics, valid_metrics, test_metrics, cross_validation_info)

    if cross_validation_info is not None:
        metrics["cross_validation"] = cross_validation_info

    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(f"[INFO] Saved metrics: {metrics_json_path}")

    print("\n========== Final Test Metrics ==========")
    for k, v in test_metrics.items():
        print(f"{k}: {v}")

    print("\n[DONE]")
    print(f"Best epoch: {best_epoch}")
    print(f"Best valid hybrid loss: {best_valid_loss}")
    print(f"Best valid ROC-AUC: {best_valid_roc_auc}")
    print(f"Test ROC-AUC: {test_metrics['roc_auc']}")
    print(f"Test AUPRC: {test_metrics['auprc']}")
    print("Test regression metrics against original MC soft labels:")
    for k, v in test_metrics["regression_metrics"].items():
        print(f"  {k}: {v}")
    print(f"Outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
