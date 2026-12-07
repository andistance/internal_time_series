"""Nested-subset Best-of-N evaluation for phase-aggregated UHead scores."""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


AGGREGATIONS = ("product", "min", "mean", "last")
SCORE_KEYS = {
    "product": "product_score",
    "min": "min_score",
    "mean": "mean_score",
    "last": "last_score",
}


def _safe_float(value: Any, default: float = float("nan")) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _candidate_view(sequence_idx: int, record: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    if record is None:
        return {
            "sequence_idx": int(sequence_idx),
            "missing": True,
            "valid_for_selection": False,
        }
    return {
        "sequence_idx": int(sequence_idx),
        "missing": False,
        "valid_for_selection": bool(record.get("valid_for_selection", False)),
        "product_score": record.get("product_score"),
        "min_score": record.get("min_score"),
        "mean_score": record.get("mean_score"),
        "last_score": record.get("last_score"),
        "is_correct": bool(record.get("is_correct", False)),
        "error": record.get("error"),
    }


def choose_by_score(
    candidates: Sequence[Tuple[int, Mapping[str, Any]]], score_key: str
) -> Optional[Tuple[int, Mapping[str, Any]]]:
    valid = [
        (sequence_idx, record)
        for sequence_idx, record in candidates
        if record.get("valid_for_selection", False)
        and math.isfinite(_safe_float(record.get(score_key)))
    ]
    if not valid:
        return None
    return max(valid, key=lambda item: float(item[1][score_key]))


def build_nested_candidate_order(
    records_by_sample: Mapping[int, Mapping[int, Mapping[str, Any]]],
    sample_indices: Sequence[int],
    n_candidates: int,
    rng: random.Random,
) -> Dict[int, List[Tuple[int, Optional[Mapping[str, Any]]]]]:
    """Shuffle once per sample so every smaller N is a prefix of larger N."""
    result: Dict[int, List[Tuple[int, Optional[Mapping[str, Any]]]]] = {}
    for sample_idx in sample_indices:
        slots = [
            (sequence_idx, records_by_sample[sample_idx].get(sequence_idx))
            for sequence_idx in range(n_candidates)
        ]
        rng.shuffle(slots)
        result[sample_idx] = slots
    return result


def evaluate_best_of_n(args: Any, summaries: Sequence[Mapping[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    output_dir = Path(args.output_dir)
    records_by_sample: Dict[int, Dict[int, Mapping[str, Any]]] = defaultdict(dict)
    sample_meta: Dict[int, Dict[str, Any]] = {}
    for record in summaries:
        sample_idx = int(record["sample_idx"])
        sequence_idx = int(record["sequence_idx"])
        records_by_sample[sample_idx][sequence_idx] = record
        sample_meta.setdefault(
            sample_idx,
            {
                "problem": record.get("problem"),
                "gold_answer": record.get("gold_answer"),
            },
        )

    n_candidates = int(args.N)
    ns = sorted(
        {
            int(value)
            for value in (args.ns or [1, 2, 4, 8, 16, n_candidates])
            if 1 <= int(value) <= n_candidates
        }
    )
    if not ns:
        raise ValueError("No valid --ns values")

    sample_indices = sorted(sample_meta)
    trial_accuracy = {n: {method: [] for method in AGGREGATIONS} for n in ns}
    trial_lengths = {n: {method: [] for method in AGGREGATIONS} for n in ns}
    details = {n: [] for n in ns}

    for trial_idx in range(int(args.n_trials)):
        rng = random.Random(int(args.eval_seed) + trial_idx * 1_000_003)
        nested = build_nested_candidate_order(
            records_by_sample, sample_indices, n_candidates, rng
        )
        for n in ns:
            correct_counts = {method: 0 for method in AGGREGATIONS}
            selected_lengths = {method: [] for method in AGGREGATIONS}
            for sample_idx in sample_indices:
                slots = nested[sample_idx][:n]
                existing = [(idx, record) for idx, record in slots if record is not None]
                detail: Dict[str, Any] = {
                    "trial_idx": trial_idx,
                    "n": n,
                    "sample_idx": sample_idx,
                    "problem": sample_meta[sample_idx].get("problem"),
                    "gold_answer": sample_meta[sample_idx].get("gold_answer"),
                    "sampled_sequence_indices": json.dumps(
                        [idx for idx, _ in slots], ensure_ascii=False
                    ),
                    "sampled_candidates": json.dumps(
                        [_candidate_view(idx, record) for idx, record in slots],
                        ensure_ascii=False,
                    ),
                }
                for method in AGGREGATIONS:
                    choice = choose_by_score(existing, SCORE_KEYS[method])
                    if choice is None:
                        detail[f"{method}_choice_sequence_idx"] = None
                        detail[f"{method}_choice_score"] = None
                        detail[f"{method}_choice_is_correct"] = False
                        selected_lengths[method].append(0.0)
                        continue
                    sequence_idx, record = choice
                    correct = bool(record.get("is_correct", False))
                    detail[f"{method}_choice_sequence_idx"] = sequence_idx
                    detail[f"{method}_choice_score"] = float(record[SCORE_KEYS[method]])
                    detail[f"{method}_choice_is_correct"] = correct
                    selected_lengths[method].append(
                        _safe_float(record.get("num_generated_tokens"), 0.0)
                    )
                    if correct:
                        correct_counts[method] += 1
                details[n].append(detail)

            denominator = len(sample_indices)
            for method in AGGREGATIONS:
                trial_accuracy[n][method].append(
                    correct_counts[method] / denominator if denominator else 0.0
                )
                values = selected_lengths[method]
                trial_lengths[n][method].append(
                    float(np.mean(values)) if values else 0.0
                )

    rows = []
    for n in ns:
        row: Dict[str, Any] = {
            "n": n,
            "n_trials": int(args.n_trials),
            "num_samples": len(sample_indices),
        }
        for method in AGGREGATIONS:
            accuracies = np.asarray(trial_accuracy[n][method], dtype=float)
            lengths = np.asarray(trial_lengths[n][method], dtype=float)
            row[f"{method}_accuracy"] = float(accuracies.mean())
            row[f"{method}_std"] = float(accuracies.std())
            row[f"{method}_mean_output_length"] = float(lengths.mean())
        rows.append(row)
        pd.DataFrame(details[n]).to_csv(
            output_dir / f"details_{n}.csv", index=False, encoding="utf-8-sig"
        )

    metrics = pd.DataFrame(rows).sort_values("n")
    metrics.to_csv(output_dir / "metrics.csv", index=False, encoding="utf-8-sig")

    colors = {
        "product": "tab:blue",
        "min": "tab:orange",
        "mean": "tab:green",
        "last": "tab:red",
    }
    figure, (accuracy_axis, length_axis) = plt.subplots(1, 2, figsize=(13, 5))
    for method in AGGREGATIONS:
        accuracy_axis.plot(
            metrics.n,
            metrics[f"{method}_accuracy"],
            marker="o",
            label=method,
            color=colors[method],
        )
        length_axis.plot(
            metrics.n,
            metrics[f"{method}_mean_output_length"],
            marker="o",
            label=method,
            color=colors[method],
        )
    accuracy_axis.set(
        xlabel="n",
        ylabel="Mean test accuracy",
        title="Best-of-N accuracy by ReProbe phase-score aggregation",
    )
    length_axis.set(
        xlabel="n",
        ylabel="Mean output length (generated tokens)",
        title="Mean selected output length by aggregation",
    )
    accuracy_axis.grid(alpha=0.3)
    length_axis.grid(alpha=0.3)
    accuracy_axis.legend()
    length_axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "metrics.png", dpi=200)
    plt.close(figure)

