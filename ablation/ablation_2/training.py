"""Reuse the three original trainers in isolated module namespaces.

Optimizer, losses, source/group splits, CV/refit, metrics and CLI come directly
from the requested originals. Only token input, efficient attention, and sparse
diagnostic-row construction are substituted. No source file is edited.
"""
from __future__ import annotations

import ast
import collections
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import attention
from .schema import VERSION, features, records, validate

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    "regression": "1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford_tp.py",
    "scalar": "1_train_transformer_predict_hard_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford_scalar_value_head.py",
    "binary": "1_train_transformer_predict_hard_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford_binary_classification_head.py",
}


class TokenMetadata:
    """O(number of endpoints) metadata, with lazy indexed token rows."""
    def __init__(self, record, x, common, classification):
        self.x, self.common, self.classification = x, common, classification
        self.labels = {row["token_index"]: row for row in record["labels"]}
        self.step_texts = [s.get("step", "") for s in record.get("steps", [])]

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        label = self.labels.get(index)
        soft = label["value"] if label else float("nan")
        row = {**self.common, "step_idx": index, "num_steps": len(self),
               "step_text": self.step_texts[label["step_idx"]] if label else "",
               "has_label": label is not None, "y_true": soft,
               "conf": float(self.x[index, 0]), "local_conf_std": float(self.x[index, 1]),
               "local_conf_slope": float(self.x[index, 2]), "normalized_position": float(self.x[index, 3]),
               "first_token_index": index, "end_token_index": index + 1,
               "token_index": index, "original_step_idx": label["step_idx"] if label else None}
        if self.classification:
            row["y_true_hard"] = float(not np.isclose(soft, 0., atol=1e-12, rtol=0.)) if label else float("nan")
        return row

    def labeled_items(self):
        for index in sorted(self.labels):
            yield index, self[index]


def initialize(namespace, task):
    source = ROOT / "scripts" / SOURCES[task]
    text = source.read_text(encoding="utf-8")
    # Prediction CSVs already contain only labeled rows; avoid traversing T
    # Python dictionaries to discover the handful of supervised positions.
    text = text.replace("enumerate(step_meta):", "step_meta.labeled_items():")
    tree = ast.parse(text, filename=str(source))
    tree.body = [node for node in tree.body if not (isinstance(node, ast.If)
                 and isinstance(node.test, ast.Compare) and isinstance(node.test.left, ast.Name)
                 and node.test.left.id == "__name__")]
    exec(compile(tree, str(source), "exec"), namespace)
    g = namespace
    signals_seen = set()
    signal_parameters = []

    def read_jsonl(_path):
        samples, occurrences = [], collections.defaultdict(int)
        files = g["SOURCE_CONTEXT"]["files"] or [_path]
        names = g["SOURCE_CONTEXT"]["names"] or ["source_1"]
        for name, path in zip(names, files):
            count = 0
            for record in records(path):
                record["token_values"] = validate(record)
                signals_seen.add(record["signal"])
                parameters = record.get("signal_parameters")
                if parameters is not None and parameters not in signal_parameters:
                    signal_parameters.append(parameters)
                if len(signal_parameters) > 1:
                    raise ValueError("Token files use different signal extraction definitions/parameters")
                if len(signals_seen) != 1:
                    raise ValueError("Train each signal separately; mixed signal files are not a source mixture")
                digest = record.get("original_record_sha256")
                if not digest:
                    digest = hashlib.sha256(json.dumps({k: record.get(k) for k in
                        ("sample_idx", "problem", "gold_answer", "steps")},
                        sort_keys=True, ensure_ascii=False).encode()).hexdigest()
                occurrence = occurrences[(name, digest)]
                occurrences[(name, digest)] += 1
                record.update(_source_name=name, _source_file=str(path),
                              _source_line_idx=record["_line_idx"],
                              _sample_uid=f"{name}::{digest}::{occurrence}")
                if len(files) > 1:
                    record["_line_idx"] = len(samples)
                samples.append(record)
                count += 1
            g["SOURCE_CONTEXT"]["raw_counts"][name] = count
        return samples

    def build_sequences(samples, group_by, transformer_type, position_mode="relative", build_frame=True):
        sequences = []
        for record in samples:
            if not record["labels"] or not record.get("step_baseline_eligible", True):
                continue
            a = record["token_values"]
            x = features(a, transformer_type, position_mode)
            common = dict(sample_idx=record.get("sample_idx"), line_idx=record["_line_idx"],
                          problem=record.get("problem", ""), gold_answer=record.get("gold_answer", ""),
                          difficulty=g["safe_float"](record.get("difficulty")), is_correct=record.get("is_correct"),
                          group_id=g["get_group_id"](record, group_by), source_name=record["_source_name"],
                          source_file=record["_source_file"], source_line_idx=record["_source_line_idx"],
                          sample_uid=record["_sample_uid"])
            y_soft = np.zeros(len(a), dtype=np.float32)
            mask = np.zeros(len(a), dtype=bool)
            for label in record["labels"]:
                y_soft[label["token_index"]] = label["value"]
                mask[label["token_index"]] = True
            y = (y_soft > 1e-12).astype(np.float32) if task != "regression" else y_soft
            seq = {**common, "sequence_id": len(sequences), "x": x, "y": y,
                   "label_mask": mask, "step_meta": TokenMetadata(record, x, common, task != "regression")}
            if task != "regression":
                seq["y_soft"] = y_soft
            sequences.append(seq)
        return sequences, pd.DataFrame()

    def window_frame(sequences, sequence_id_to_split):
        return pd.DataFrame([{**row, "sequence_id": seq["sequence_id"],
                              "split": sequence_id_to_split[seq["sequence_id"]]}
            for seq in sequences for _, row in seq["step_meta"].labeled_items()])

    def fit(self, sequences):
        count, mean, m2 = 0, np.zeros(4), np.zeros(4)
        for seq in sequences:
            x = seq["x"].astype(np.float64)
            n, local_mean = len(x), x.mean(axis=0)
            delta = local_mean - mean
            m2 += ((x - local_mean) ** 2).sum(axis=0) + delta ** 2 * count * n / (count + n)
            mean += delta * n / (count + n)
            count += n
        self.mean, self.std = mean, np.sqrt(m2 / count)
        self.std = np.where(self.std < 1e-8, 1., self.std)

    def transform(self, sequences):
        return [{**seq, "x": self.transform_one(seq["x"])} for seq in sequences]

    original_attach = g["attach_source_outputs"]
    def attach(metrics, args, sequences, *args_, **kwargs):
        original_attach(metrics, args, sequences, *args_, **kwargs)
        metrics["state_granularity"] = "token"
        metrics["token_schema"] = VERSION
        metrics["signal"] = next(iter(signals_seen))
        metrics["signal_parameters"] = signal_parameters[0] if signal_parameters else None
        metrics["transformer_type"] = args.transformer_type
        metrics["position_mode"] = getattr(args, "position_mode", "relative")
        metrics["feature_description"]["input_shape_per_sample"] = "[num_tokens, 4]"
        metrics["feature_description"]["features"] = ["token_signal", "local_token_std", "local_token_slope", "normalized_token_end_position"]
        metrics["feature_description"]["note"] = "Same sparse phase labels; diagnostic CSV rows are supervised endpoints only."

    original_filters = g["apply_optional_sequence_filters"]
    def filters(sequences, args, split_name, **kwargs):
        if args.remove_short_low_confidence_steps:
            raise ValueError("The step-removal filter is incompatible with a token-granularity control; leave it disabled")
        return original_filters(sequences=sequences, args=args, split_name=split_name, **kwargs)

    g.update(read_jsonl=read_jsonl, build_trajectory_sequences=build_sequences,
             build_window_dataset_df=window_frame, attach_source_outputs=attach,
             apply_optional_sequence_filters=filters)
    g["FeatureNormalizer"].fit = fit
    g["FeatureNormalizer"].transform_sequences = transform
    if task == "regression":
        g["SmallTransformerEncoderValueModel"].forward = attention.regression_forward
        g["TensorParallelAttention"].forward = attention.tp_attention_forward
    else:
        g["SmallTransformerEncoderBinaryClassifier"].forward = attention.scalar_forward if task == "scalar" else attention.binary_forward
    original_main = g["main"]
    def main():
        # Capacity is not a truncation policy. Preserve the original option but
        # extend its default when absent so a token experiment can actually run.
        if not any(a == "--max_len" or a.startswith("--max_len=") for a in sys.argv):
            sys.argv += ["--max_len", "65536"]
        original_main()
    g["main"] = main
