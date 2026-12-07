"""Step-level selection using the existing batched trajectory transformer."""
from __future__ import annotations

import importlib.util
import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .engine import BestOfNConfig, BestOfNService


@dataclass
class StepTransformerBestOfNConfig(BestOfNConfig):
    def __post_init__(self):
        super().__post_init__()
        if self.legacy_script_path is None:
            self.legacy_script_path = str(Path(__file__).resolve().parents[1]
                                        / "3_best_of_n_via_steps_scores_qwen.py")

    def legacy_args(self):
        args = super().legacy_args()
        args.transformer_step_scoring = True
        return args


class StepTransformerBestOfNService(BestOfNService):
    """Preserve generation, batching, scheduling and result persistence."""


def as_step_record(record):
    """Accept reusable phase-prepared inputs, scoring every nonempty step."""
    steps = record.get("steps", [])
    ranges = [[i, i] for i in range(1, len(steps) + 1)]
    if record.get("phase_ranges") == ranges and all(
        step.get("phase_frontier") == (2 if i == len(steps) - 1 else 0)
        for i, step in enumerate(steps)
    ):
        return record
    return dict(record, phase_ranges=ranges, steps=[
        dict(step, phase_frontier=2 if i == len(steps) - 1 else 0)
        for i, step in enumerate(steps)])


def attach_step_scores(steps, ranges, predictions):
    """Linear prefix statistics; final reductions retain legacy semantics."""
    if list(ranges) != [[i, i] for i in range(1, len(steps) + 1)]:
        raise ValueError("Step scoring requires one singleton range per step")
    values = np.asarray(predictions, dtype=np.float64)
    if len(values) != len(steps) or not len(values) or not np.isfinite(values).all():
        raise ValueError("Missing or non-finite step predictions")
    logs = np.log(np.clip(values, 1e-12, 1.0))
    products = np.exp(np.cumsum(logs))
    minima = np.minimum.accumulate(values)
    means = np.cumsum(values) / np.arange(1, len(values) + 1)
    # Use the existing full-array reduction for the selection scores, avoiding
    # tiny cumsum rounding differences in rankings and preserving product clips.
    final = dict(product_score=float(np.exp(logs.sum())), min_score=float(values.min()),
                 mean_score=float(values.mean()), last_score=float(values[-1]))
    for i, step in enumerate(steps):
        cumulative = (final if i == len(steps) - 1 else dict(
            product_score=float(products[i]), min_score=float(minima[i]),
            mean_score=float(means[i]), last_score=float(values[i])))
        step["phase_index"] = i
        step["phase_quality_score"] = float(values[i])
        for key, value in cumulative.items():
            step["phase_" + key] = value
    return values.tolist(), final


def validate_step_resume(args):
    """Do not silently reuse completed phase scores as completed step scores."""
    if not getattr(args, "resume", getattr(args, "bon_resume", False)) or getattr(
        args, "overwrite", getattr(args, "bon_overwrite", False)
    ):
        return
    directory = getattr(args, "output_dir", getattr(args, "bon_output_dir", None))
    if directory is None:
        return
    path = Path(directory) / ("summary" + getattr(args, "result_suffix", "") + ".jsonl")
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as file:
        for line in file:
            try:
                row = json.loads(line)
            except ValueError:
                continue  # Existing resume code repairs interrupted tails.
            count = row.get("num_steps", 0)
            if row.get("valid_for_selection") and (
                row.get("phase_ranges") != [[i, i] for i in range(1, count + 1)]
                or len(row.get("phase_scores", [])) != count
            ):
                raise ValueError("Output contains completed phase scores; use a separate "
                                 "step output directory or --overwrite")


def load_step_transformer_entry(path, name):
    """Private evaluator globals keep the original phase entry unaffected."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    class StepParser(argparse.ArgumentParser):
        def parse_args(self, args=None, namespace=None):
            parsed = super().parse_args(args, namespace)
            validate_step_resume(parsed)
            return parsed

    module.argparse = SimpleNamespace(**{**vars(argparse), "ArgumentParser": StepParser})
    for symbol, value in {
        "BestOfNConfig": StepTransformerBestOfNConfig,
        "BestOfNService": StepTransformerBestOfNService,
        "_RuntimeBestOfNConfig": StepTransformerBestOfNConfig,
        "_RuntimeBestOfNService": StepTransformerBestOfNService,
    }.items():
        if hasattr(module, symbol):
            setattr(module, symbol, value)
    return module
