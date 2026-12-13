"""Compact token arrays, exact text/token alignment, and shared 4D features."""
from __future__ import annotations

import bisect
import gzip
import json
from pathlib import Path

import numpy as np

VERSION = "token_phase_v1"
SIGNALS = ("prob", "logit", "entropy")


def open_text(path, mode="rt"):
    return (gzip.open if str(path).endswith(".gz") else open)(path, mode, encoding="utf-8")


def records(path):
    with open_text(path) as handle:
        for index, line in enumerate(handle):
            if line.strip():
                value = json.loads(line)
                value.setdefault("_line_idx", index)
                yield value


def features(values, transformer_type="causal", position_mode="relative", positions=None, denominator=None):
    """Identical local-statistic conventions, with tokens replacing steps."""
    a = np.asarray(values, dtype=np.float64)
    if a.ndim != 1 or not len(a) or not np.isfinite(a).all():
        raise ValueError("A token trace must be a nonempty finite one-dimensional array")
    if transformer_type not in ("causal", "bidirectional"):
        raise ValueError("Unknown transformer_type")
    x = np.zeros((len(a), 4), dtype=np.float32)
    x[:, 0] = a
    if len(a) >= 3:
        windows = np.lib.stride_tricks.sliding_window_view(a, 3)
        target = slice(2, None) if transformer_type == "causal" else slice(1, -1)
        x[target, 1] = windows.std(axis=1)
        grid = np.array([-0.5, 0., 0.5])
        x[target, 2] = ((windows - windows.mean(axis=1)[:, None]) * grid).sum(axis=1) / 0.5
    edges = range(min(2, len(a))) if transformer_type == "causal" else sorted({0, len(a) - 1})
    for i in edges:
        w = a[max(0, i - (2 if transformer_type == "causal" else 1)):i + (1 if transformer_type == "causal" else 2)]
        x[i, 1] = w.std()
        x[i, 2] = w[-1] - w[0] if len(w) > 1 else 0.
    ends = np.arange(1, len(a) + 1) if positions is None else np.asarray(positions)
    scale = (denominator or ends[-1]) if position_mode == "relative" else 8192
    x[:, 3] = np.clip(ends / max(scale, 1), 0., 1.)
    return x


def step_token_ends(text, steps, pieces):
    """Exclusive token ends of the *same* stripped step prefixes used for MC.

    Unlike the legacy word-count fallback, the last step uses actual token
    offsets. Tokens crossing a character boundary belong to that prefix.
    Delimiters after the endpoint are excluded. No step is separately encoded.
    """
    starts = [int(p["char_start"]) for p in pieces]
    ends, cursor = [], 0
    for step in steps:
        value = step.get("step", "")
        location = text.find(value, cursor)
        if location < 0 or not value:
            raise ValueError("Step text does not match the saved response in order")
        cursor = location + len(value)
        end = bisect.bisect_left(starts, cursor)
        ends.append(end if end > 0 and starts[0] < cursor else 0)
    return ends


def training_record(base, step_record, signal, values, pieces, text, token_offset=0):
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite {signal} token: cannot silently drop a token or label")
    ends = step_token_ends(text, step_record["steps"], pieces)
    labels = []
    for i, step in enumerate(step_record["steps"]):
        if "step_prospective_correctness" not in step:
            continue
        token_index = ends[i] - 1
        if not 0 <= token_index < len(values):
            raise ValueError(f"Labeled step {i} has no aligned token")
        labels.append(dict(token_index=token_index, step_idx=i,
                           value=float(step["step_prospective_correctness"])))
    if len({row["token_index"] for row in labels}) != len(labels):
        raise ValueError("Two supervised prefixes collapsed to the same token")
    metadata = {k: v for k, v in step_record.items() if k != "steps" and not k.startswith("_")}
    return {**metadata, "schema": VERSION, "signal": signal,
            "token_offset": token_offset, "token_values": values.tolist(),
            "phase_ranges": base.get("phase_ranges", []),
            "step_token_ends": ends, "labels": labels,
            # Steps are O(S), not O(T) text dictionaries. Preserve their original format.
            "steps": step_record["steps"]}


def validate(record):
    if record.get("schema") != VERSION or record.get("signal") not in SIGNALS:
        raise ValueError("Expected a token_phase_v1 prob/logit/entropy record")
    a = np.asarray(record["token_values"], dtype=np.float32)
    if a.ndim != 1 or not len(a) or not np.isfinite(a).all():
        raise ValueError("Invalid token_values")
    seen = set()
    for row in record["labels"]:
        t, y = row["token_index"], row["value"]
        if not isinstance(t, int) or not 0 <= t < len(a) or t in seen or not 0 <= y <= 1:
            raise ValueError("Invalid/duplicate sparse endpoint label")
        seen.add(t)
    return a
