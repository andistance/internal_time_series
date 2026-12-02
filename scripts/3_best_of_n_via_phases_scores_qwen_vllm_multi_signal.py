#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate N Qwen3 reasoning trajectories per test problem, reproduce the original
step-confidence and exact full-vocabulary entropy phase partition, score every
complete confidence trajectory with a saved SmallTransformerEncoderValueModel,
aggregate phase scores with product/min/mean/last, grade every candidate with
`grade_answer_verl`, and evaluate random-subsampled Best-of-N.

The implementation intentionally preserves the feature and phase logic of the
four source scripts supplied by the user.  The pipeline is staged so generation,
signal/phase construction, and value-model scoring can be resumed independently.
When an existing .bon_generation.jsonl or .generation_tmp.jsonl is present in
output_dir and no fresh --input_json is supplied, generation is skipped and the second stage uses the
Transformers teacher-forcing/attention implementation from
build_data/7_forward_multi_signal_time_series_based_on_existing_phases_vllm_qwen.py.

GPU syntax:
    --gpus '0,1;2,3' --tensor_parallel_size 2
means two data-parallel workers; each worker uses two GPUs for tensor parallelism.
TP+DP is applied to the large reasoning model during generation.  The small
trajectory value model is evaluated separately on
--value_device. Use --value_device '0,1;2,3' for value DP=2, TP=2
(commas join TP GPUs; semicolons separate DP replicas). Indices refer to
CUDA_VISIBLE_DEVICES. Scoring batch size is per DP replica. FP32 is retained;
attention kernels and TP reductions may introduce small rounding differences.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import multiprocessing as mp
import os
import queue
import random
import re
import socket
import tempfile
import textwrap
import sys
import time
import traceback
import warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, Future
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.transformer_bon.value_parallel import (
    ParallelValueModel, load_parallel_value_components, parse_value_devices,
)
from scripts.transformer_bon.phases import (
    add_phase_partition_arguments, select_adaptive_boundaries,
    validate_phase_partition_options,
)

os.environ.setdefault("VLLM_USE_V1", "1")
from vllm import LLM, SamplingParams

# This extension is intentionally pinned to the vLLM V1 sampler API used by
# the other online entropy scripts in this repository.  Entropy is reduced on
# GPU from the full raw log-softmax and only one scalar is transferred back to
# Python, so no Hugging Face causal-LM forward (and no [T,V] logits tensor) is
# needed in this script.
ENTROPY_SENTINEL_TOKEN_ID = -1
ENTROPY_PATCH_ENV = "INTERNAL_TS_VLLM084_MULTI_SIGNAL_PATCH"
STEP_SIGNAL_CHOICES = ("logit", "prob", "entropy")

PROMPT_SUFFIX = (
    "\nLet's reason step by step. Enclose the reasoning process within "
    "<think>...</think>, then summarize it and present the final answer within \\boxed{}."
)

AGGREGATIONS = ("product", "min", "mean", "last")
SCORE_KEYS = {
    "product": "product_score",
    "min": "min_score",
    "mean": "mean_score",
    "last": "last_score",
}


def parse_bool(value: Any) -> bool:
    """解析命令行中的布尔值，支持 true/false、1/0、yes/no、on/off。"""
    if isinstance(value, bool):
        return value

    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "y", "on"}:
        return True
    if normalized in {"false", "0", "no", "n", "off"}:
        return False

    raise argparse.ArgumentTypeError(
        f"Invalid boolean value: {value!r}. Use true or false."
    )


def parse_percentages(value: Any) -> List[float]:
    """Parse comma-separated useless-token percentages."""
    if isinstance(value, (list, tuple)):
        raw_values = value
    else:
        raw_values = str(value).split(",")
    result: List[float] = []
    for raw in raw_values:
        text = str(raw).strip()
        if text:
            result.append(float(text))
    if not result:
        raise argparse.ArgumentTypeError("percentage list must not be empty")
    # Preserve user order while avoiding duplicate preparation/scoring work.
    return list(dict.fromkeys(result))


def percentage_label(value: float) -> str:
    value = float(value)
    if value.is_integer():
        return str(int(value))
    return str(value).replace(".", "p")


def prepared_percentages(args: argparse.Namespace) -> List[float]:
    """Return 0% plus every explicitly requested pruning percentage."""
    return list(dict.fromkeys([0.0] + [float(x) for x in args.useless_token_percent]))


def generation_records_have_vllm_signals(
    generation_records: Dict[CandidateKey, Dict[str, Any]],
) -> bool:
    """Whether every saved rollout contains the complete vLLM signal trace.

    Older ``.bon_generation.jsonl``/``.generation_tmp.jsonl`` files may contain
    only text (or sampled logprobs) and therefore have no entropy sentinel.
    They must be evaluated by the Transformers forward path instead of being
    passed to ``build_prepared_record`` which requires one entropy per response
    token.
    """
    if not generation_records:
        return False
    for record in generation_records.values():
        if record.get("status") != "ok":
            return False
        token_ids = record.get("response_token_ids")
        token_logprobs = record.get("token_logprobs")
        token_entropies = record.get("token_entropies")
        if not isinstance(token_ids, list) or not token_ids:
            return False
        if not isinstance(token_logprobs, list):
            return False
        if not isinstance(token_entropies, list):
            return False
        if len(token_logprobs) != len(token_ids):
            return False
        if len(token_entropies) != len(token_ids):
            return False
    return True


def _vllm084_multi_signal_patch_source() -> str:
    """Return the small worker-side sampler patch used by vLLM V1.

    ``Sampler.gather_logprobs`` normally returns the selected token logprob.
    The replacement keeps that value and appends an out-of-vocabulary sentinel
    whose value is the exact full-vocabulary entropy.  The reduction happens
    before the result leaves the GPU and therefore has constant output size.
    """
    return textwrap.dedent(f"""\
import os
if os.environ.get("{ENTROPY_PATCH_ENV}") == "1":
    import torch
    import vllm
    if str(getattr(vllm, "__version__", "")) != "0.8.4":
        raise RuntimeError(
            "{ENTROPY_PATCH_ENV} requires vLLM 0.8.4, got "
            + str(getattr(vllm, "__version__", "unknown"))
        )
    from vllm.v1.outputs import LogprobsTensors
    from vllm.v1.sample.sampler import Sampler
    if not getattr(Sampler, "_internal_ts_multi_signal_patch", False):
        def _gather_logprobs_with_entropy(self, logprobs, num_logprobs, token_ids):
            if int(num_logprobs) != 1:
                raise RuntimeError("multi-signal patch requires logprobs=1")
            token_ids = token_ids.long()
            token_col = token_ids.unsqueeze(-1)
            sampled = logprobs.gather(-1, token_col)
            probs = logprobs.exp()
            safe_lp = torch.where(torch.isfinite(logprobs), logprobs,
                                  torch.zeros_like(logprobs))
            entropy = -(probs * safe_lp).sum(dim=-1, keepdim=True)
            sentinel = torch.full_like(token_col, {ENTROPY_SENTINEL_TOKEN_ID})
            indices = torch.cat((token_col, sentinel), dim=1).to(torch.int32)
            values = torch.cat((sampled, entropy), dim=1)
            ranks = torch.ones(token_ids.shape[0], dtype=torch.int32,
                               device=token_ids.device)
            return LogprobsTensors(indices, values, ranks)
        Sampler.gather_logprobs = _gather_logprobs_with_entropy
        Sampler._internal_ts_multi_signal_patch = True
""")


def install_vllm084_multi_signal_patch() -> str:
    """Install the sampler patch in this process and spawned vLLM workers."""
    import vllm

    if str(vllm.__version__) != "0.8.4":
        raise RuntimeError(
            "The GPU-side multi-signal implementation is pinned to vLLM 0.8.4; "
            f"found {vllm.__version__}."
        )
    patch_dir = Path(tempfile.gettempdir()) / "internal_ts_vllm084_multi_signal"
    patch_dir.mkdir(parents=True, exist_ok=True)
    runtime = patch_dir / "internal_ts_vllm084_multi_signal_runtime.py"
    sitecustomize = patch_dir / "sitecustomize.py"
    source = _vllm084_multi_signal_patch_source()
    if not runtime.exists() or runtime.read_text(encoding="utf-8") != source:
        runtime.write_text(source, encoding="utf-8")
    site_source = (
        f"import os\nif os.environ.get({ENTROPY_PATCH_ENV!r}) == '1':\n"
        "    import importlib\n"
        "    importlib.import_module('internal_ts_vllm084_multi_signal_runtime')\n"
    )
    if not sitecustomize.exists() or sitecustomize.read_text(encoding="utf-8") != site_source:
        sitecustomize.write_text(site_source, encoding="utf-8")
    os.environ[ENTROPY_PATCH_ENV] = "1"
    old_path = os.environ.get("PYTHONPATH", "")
    parts = [x for x in old_path.split(os.pathsep) if x]
    if str(patch_dir) not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([str(patch_dir)] + parts)
    if str(patch_dir) not in sys.path:
        sys.path.insert(0, str(patch_dir))
    import importlib
    importlib.import_module("internal_ts_vllm084_multi_signal_runtime")
    return str(patch_dir)


def extract_logprob_value(value: Any) -> float:
    return float(value.logprob) if hasattr(value, "logprob") else float(value)


def get_entropy_sentinel(logprob_dict: Any) -> float:
    value = logprob_dict.get(ENTROPY_SENTINEL_TOKEN_ID)
    if value is None:
        raise RuntimeError(
            "Missing vLLM GPU entropy sentinel. The vLLM 0.8.4 sampler patch "
            "was not loaded in the worker process."
        )
    result = extract_logprob_value(value)
    if not math.isfinite(result) or result < 0:
        raise RuntimeError(f"Invalid GPU entropy value: {result}")
    return result

def build_qwen3_prompt(
    problem: str,
    tokenizer: Any,
    enable_thinking: bool,
) -> str:
    """使用 Qwen3 chat template 构造生成 prompt，并控制 thinking 模式。"""
    messages = [
        {
            "role": "user",
            "content": problem + PROMPT_SUFFIX,
        }
    ]

    try:
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError as e:
        raise RuntimeError(
            "The tokenizer chat template does not support enable_thinking. "
            "Please use the Qwen3-8B tokenizer and a compatible Transformers/vLLM version."
        ) from e

    if not isinstance(prompt, str):
        raise TypeError(
            "tokenizer.apply_chat_template(..., tokenize=False) must return a string"
        )

    return prompt

def load_json_array(path: str) -> List[Dict[str, Any]]:
    """读取数组格式 JSON 数据集。"""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"Input file should be a JSON array, but got {type(data)}")

    return data


def read_bon_generation_jsonl(
    path: str,
    n_candidates: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[CandidateKey, Dict[str, Any]], int]:
    """Read the streamed ``.bon_generation.jsonl`` format.

    The producer wraps every rollout as ``{"request_id", "sequence_idx",
    "record"}``.  The evaluator historically consumed the inner record, so
    this adapter deliberately flattens only that wrapper and leaves all
    first-stage fields unchanged.  This also accepts already-flat generation
    records, which makes interrupted/compacted files resumable.
    """
    records: Dict[CandidateKey, Dict[str, Any]] = {}
    sample_meta: Dict[int, Dict[str, Any]] = {}
    max_sequence = -1
    for line_number, outer in enumerate(iter_jsonl(path), start=1):
        record = outer.get("record", outer)
        if not isinstance(record, dict):
            raise ValueError(f"Invalid record wrapper at {path}:{line_number}")
        if "sample_idx" not in record or "sequence_idx" not in record:
            raise ValueError(
                f"Generation record at {path}:{line_number} lacks sample_idx/sequence_idx"
            )
        normalized = dict(record)
        normalized["sample_idx"] = int(normalized["sample_idx"])
        normalized["sequence_idx"] = int(normalized["sequence_idx"])
        normalized.setdefault("status", "ok")
        if normalized.get("request_id") is None and outer.get("request_id") is not None:
            normalized["request_id"] = str(outer["request_id"])
        if normalized.get("gold_answer") is None and normalized.get("answer") is not None:
            normalized["gold_answer"] = normalized.get("answer")
        if normalized.get("full_output") is None:
            for text_key in ("generated_text", "text", "output"):
                if normalized.get(text_key) is not None:
                    normalized["full_output"] = str(normalized[text_key])
                    break
        if normalized.get("full_output") is None:
            raise ValueError(
                f"Generation record at {path}:{line_number} has no full_output/text"
            )
        key = candidate_key(normalized)
        records[key] = normalized
        max_sequence = max(max_sequence, key[1])
        sample_idx = key[0]
        sample_meta.setdefault(
            sample_idx,
            {
                "problem": normalized.get("problem", ""),
                "answer": normalized.get("gold_answer", normalized.get("answer")),
                "difficulty": normalized.get("difficulty"),
                "unique_id": normalized.get("unique_id", str(sample_idx)),
            },
        )

    if not records:
        raise ValueError(f"No rollout records found in {path}")
    inferred_n = max_sequence + 1
    if n_candidates is not None:
        if n_candidates < 1:
            raise ValueError("N must be at least 1")
        records = {
            key: value for key, value in records.items() if key[1] < n_candidates
        }
        if not records:
            raise ValueError("No generation records remain after applying N")
        inferred_n = int(n_candidates)

    # Keep sample_idx stable.  Placeholder entries allow the existing resume
    # validators to handle files containing a non-zero starting sample index.
    max_sample = max(sample_meta)
    data = [sample_meta.get(i, {"problem": "", "unique_id": str(i)}) for i in range(max_sample + 1)]
    for sample_idx, sample in sample_meta.items():
        data[sample_idx] = sample
    return data, records, inferred_n

def append_jsonl(path: str, obj: Dict[str, Any]) -> None:
    """追加写入一行 JSONL，并立即 flush 到磁盘。"""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def wrap_generation_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Serialize one rollout in the canonical .bon_generation.jsonl format."""
    request_id = record.get("request_id")
    if request_id is None:
        request_id = record.get("unique_id")
    if request_id is None:
        request_id = f"sample_{int(record['sample_idx'])}"
    return {
        "request_id": str(request_id),
        "sequence_idx": int(record["sequence_idx"]),
        "record": record,
    }


def append_generation_jsonl(path: str, record: Dict[str, Any]) -> None:
    """Append one rollout using the external .bon_generation wrapper."""
    append_jsonl(path, wrap_generation_record(record))

def iter_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    """逐行读取 JSONL。"""
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {e}") from e

def get_sampled_token_logprob(
    logprob_dict: Optional[Dict[int, Any]],
    token_id: int,
) -> Optional[float]:
    """
    从 vLLM 每个生成位置返回的 logprobs 字典中取出实际生成 token 的 logprob。

    vLLM 中 logprob_dict 的 value 通常是 Logprob 对象，常见字段为 .logprob。
    为了兼容不同版本，也兼容 value 本身就是 float 的情况。
    """
    if logprob_dict is None:
        return None

    if token_id not in logprob_dict:
        return None

    value = logprob_dict[token_id]

    if hasattr(value, "logprob"):
        return float(value.logprob)

    return float(value)

def build_token_pieces_with_char_spans(
    token_ids: List[int],
    tokenizer,
) -> Tuple[str, List[Dict[str, Any]]]:
    """
    将生成 token 对齐到字符区间。

    不直接 tokenizer.decode([token_id])，因为很多 tokenizer 的单 token decode
    在空格、特殊符号、byte fallback 等情况下可能和整段 decode 不完全一致。

    这里使用“增量 decode 差分”的方法：
    decode(token_ids[:i+1]) - decode(token_ids[:i])
    从而得到每个 token 在最终输出文本中的字符 span。
    """
    pieces: List[Dict[str, Any]] = []

    prev_text = ""
    prev_len = 0

    for i in range(len(token_ids)):
        cur_text = tokenizer.decode(
            token_ids[: i + 1],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        piece = cur_text[len(prev_text):]

        start = prev_len
        end = start + len(piece)

        pieces.append(
            {
                "token_index": i,
                "token_id": int(token_ids[i]),
                "text": piece,
                "char_start": start,
                "char_end": end,
            }
        )

        prev_text = cur_text
        prev_len = end

    full_text = prev_text
    return full_text, pieces

def split_text_into_steps(text: str, sep: str = "\n\n") -> List[Dict[str, Any]]:
    """
    按 sep 切分文本，返回每个 step 的文本和字符区间。
    空 step 会被过滤。
    """
    raw_parts = text.split(sep)

    steps: List[Dict[str, Any]] = []
    cursor = 0

    for part in raw_parts:
        raw_start = cursor
        raw_end = cursor + len(part)

        # 去掉 step 两端空白，但保留在原文中的准确 char span
        left_strip_len = len(part) - len(part.lstrip())
        right_strip_len = len(part) - len(part.rstrip())

        start = raw_start + left_strip_len
        end = raw_end - right_strip_len
        step_text = text[start:end]

        if step_text:
            steps.append(
                {
                    "step": step_text,
                    "char_start": start,
                    "char_end": end,
                }
            )

        cursor = raw_end + len(sep)

    return steps

def token_step_overlap(
    token_start: int,
    token_end: int,
    step_start: int,
    step_end: int,
) -> int:
    """计算 token 字符区间和 step 字符区间的重叠长度。"""
    return max(0, min(token_end, step_end) - max(token_start, step_start))

def compute_step_confidences(
    text: str,
    token_pieces: List[Dict[str, Any]],
    token_logprobs: List[Optional[float]],
    sep: str = "\n\n",
) -> Tuple[List[Optional[float]], List[Dict[str, Any]]]:
    """
    按 "\n\n" 切分 step，并计算每个 step 的 token 平均 confidence。

    confidence 定义：
        token_confidence = exp(token_logprob)

    step_confidence 定义：
        step 内所有 token confidence 的算术平均。

    同时保存：
        first_token_index:
            该 step 第一个 token 在完整生成 token 序列中的下标。
            第一个生成 token 的下标为 0。

    注意：
    - 如果某个 token 跨 step 边界，分配给重叠字符最多的 step。
    - 如果某个 step 没有有效 token logprob，则 confidence 为 None。
    - 如果某个 step 没有任何 token 被对齐到，则 first_token_index 为 None。
    """
    steps = split_text_into_steps(text, sep=sep)

    step_token_confs: List[List[float]] = [[] for _ in steps]
    step_token_indices: List[List[int]] = [[] for _ in steps]

    for piece, logprob in zip(token_pieces, token_logprobs):
        token_start = piece["char_start"]
        token_end = piece["char_end"]

        if token_end <= token_start:
            continue

        best_step_idx = None
        best_overlap = 0

        for idx, step in enumerate(steps):
            overlap = token_step_overlap(
                token_start,
                token_end,
                step["char_start"],
                step["char_end"],
            )
            if overlap > best_overlap:
                best_overlap = overlap
                best_step_idx = idx

        if best_step_idx is not None and best_overlap > 0:
            token_index = int(piece["token_index"])
            step_token_indices[best_step_idx].append(token_index)

            if logprob is not None:
                conf = math.exp(logprob)
                step_token_confs[best_step_idx].append(conf)

    step_conf_list: List[Optional[float]] = []
    step_records: List[Dict[str, Any]] = []

    for step, confs, token_indices in zip(steps, step_token_confs, step_token_indices):
        if len(confs) > 0:
            avg_conf_value: Optional[float] = float(sum(confs) / len(confs))
        else:
            avg_conf_value = None

        if len(token_indices) > 0:
            first_token_index: Optional[int] = int(min(token_indices))
        else:
            first_token_index = None

        step_conf_list.append(avg_conf_value)

        step_records.append(
            {
                "step": step["step"],
                "token_avg_confidence": avg_conf_value,
                "first_token_index": first_token_index,
            }
        )

    return step_conf_list, step_records


def compute_step_confidences_multisignal(
    text: str,
    token_pieces: List[Dict[str, Any]],
    token_logprobs: Sequence[Optional[float]],
    token_entropies: Sequence[Optional[float]],
    token_attention_scores: Optional[Sequence[Optional[float]]],
    signal: str,
    useless_token_percent: float,
    sep: str = "\n\n",
) -> Tuple[List[Optional[float]], List[Dict[str, Any]]]:
    """Map token signals to steps using the build_data/7 semantics.

    ``logit`` uses the selected-token logit returned by vLLM's raw sampler
    (the vLLM 0.8.4 logprob output is the raw selected-token score); ``prob``
    uses its geometric mean; and ``entropy`` uses arithmetic mean.  Attention
    pruning is global over valid response positions and removes the lowest
    ``ceil(N * useless_token_percent / 100)`` scores, exactly as the reference
    script does.  With the default 0%, every aligned token is retained.
    """
    if signal not in STEP_SIGNAL_CHOICES:
        raise ValueError(f"Unknown step signal: {signal}")
    if not 0.0 <= float(useless_token_percent) <= 100.0:
        raise ValueError("useless_token_percent must be in [0, 100]")
    steps = split_text_into_steps(text, sep=sep)
    buckets: List[List[int]] = [[] for _ in steps]
    for piece in token_pieces:
        start, end = int(piece["char_start"]), int(piece["char_end"])
        if end <= start:
            continue
        overlaps = [
            token_step_overlap(start, end, int(step["char_start"]), int(step["char_end"]))
            for step in steps
        ]
        if overlaps and max(overlaps) > 0:
            buckets[overlaps.index(max(overlaps))].append(int(piece["token_index"]))

    valid_attention = []
    if token_attention_scores is not None:
        valid_attention = [
            i for i, value in enumerate(token_attention_scores)
            if value is not None and math.isfinite(float(value))
        ]
    if useless_token_percent > 0 and len(valid_attention) == 0:
        raise RuntimeError(
            "--useless_token_percent > 0 requires vLLM </think>-attention scores, "
            "but this vLLM worker did not return them. Use vLLM 0.8.4 with the "
            "attention worker extension enabled."
        )
    remove_count = int(math.ceil(len(valid_attention) * float(useless_token_percent) / 100.0))
    ranked = sorted(valid_attention, key=lambda i: (float(token_attention_scores[i]), i))
    retained = set(ranked[remove_count:]) if valid_attention else set()
    if useless_token_percent <= 0:
        retained = set(range(len(token_pieces)))

    step_values: List[Optional[float]] = []
    step_records: List[Dict[str, Any]] = []
    for step, indices in zip(steps, buckets):
        indices = [i for i in indices if i in retained]
        if signal == "entropy":
            values = [token_entropies[i] for i in indices if i < len(token_entropies) and token_entropies[i] is not None]
            value = float(sum(values) / len(values)) if values else None
        elif signal == "prob":
            values = [
                math.exp(float(token_logprobs[i]))
                for i in indices if i < len(token_logprobs) and token_logprobs[i] is not None
            ]
            value = math.exp(sum(math.log(max(v, 1e-30)) for v in values) / len(values)) if values else None
        else:
            values = [
                float(token_logprobs[i])
                for i in indices if i < len(token_logprobs) and token_logprobs[i] is not None
            ]
            value = float(sum(values) / len(values)) if values else None
        step_values.append(value)
        step_records.append({
            "step": step["step"],
            "token_avg_confidence": value,
            "first_token_index": int(min(indices)) if indices else None,
        })
    return step_values, step_records

def release_vllm(llm: Any) -> None:
    """尽可能完整地释放不同版本 vLLM 的 engine 与 GPU 资源。"""
    shutdown_candidates = [
        getattr(llm, "shutdown", None),
        getattr(getattr(llm, "llm_engine", None), "shutdown", None),
        getattr(getattr(llm, "engine", None), "shutdown", None),
    ]

    for shutdown_fn in shutdown_candidates:
        if callable(shutdown_fn):
            try:
                shutdown_fn()
                break
            except Exception:
                # 不同版本的关闭接口差异较大，失败后继续尝试下一个。
                pass

    del llm
    gc.collect()

    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass

def resolve_hf_torch_dtype(dtype_name: str, torch_module: Any) -> Any:
    """将原 vLLM dtype 参数映射为 Transformers 可接受的 torch dtype。"""
    normalized = str(dtype_name).lower()

    if normalized == "auto":
        return "auto"

    mapping = {
        "half": torch_module.float16,
        "float16": torch_module.float16,
        "fp16": torch_module.float16,
        "bfloat16": torch_module.bfloat16,
        "bf16": torch_module.bfloat16,
        "float": torch_module.float32,
        "float32": torch_module.float32,
        "fp32": torch_module.float32,
    }

    if normalized not in mapping:
        raise ValueError(
            f"Unsupported dtype for entropy model: {dtype_name}. "
            f"Supported: auto, float16/half, bfloat16, float32."
        )

    return mapping[normalized]

def load_entropy_model(args: argparse.Namespace):
    """
    加载用于精确 full-vocabulary entropy 计算的 Hugging Face causal LM。

    该模型在 vLLM 释放后才加载，因此不会与 vLLM 同时占用同一份模型显存。
    """
    import torch
    from transformers import AutoModelForCausalLM

    model_path = args.entropy_model_path or args.model_path
    torch_dtype = resolve_hf_torch_dtype(args.dtype, torch)

    device_map: Optional[str]
    if args.entropy_device_map.lower() in {"none", "null", ""}:
        device_map = None
    else:
        device_map = args.entropy_device_map

    load_kwargs: Dict[str, Any] = {
        "trust_remote_code": args.trust_remote_code,
        "low_cpu_mem_usage": True,
        "torch_dtype": torch_dtype,
    }
    if device_map is not None:
        load_kwargs["device_map"] = device_map

    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    model.eval()

    if device_map is None:
        if torch.cuda.is_available():
            model = model.cuda()

    return model

def load_entropy_model_single_gpu(args: argparse.Namespace):
    import torch
    from transformers import AutoModelForCausalLM

    model_path = args.entropy_model_path or args.model_path
    torch_dtype = resolve_hf_torch_dtype(args.dtype, torch)

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=args.trust_remote_code,
        low_cpu_mem_usage=True,
        torch_dtype=torch_dtype,
        device_map={"": 0},
    )
    model.eval()
    return model

def load_entropy_model_tensor_parallel(args: argparse.Namespace):
    """在一个 DP GPU 组内使用 Transformers 原生 TP 加载 entropy 模型。"""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    model_path = args.entropy_model_path or args.model_path
    torch_dtype = resolve_hf_torch_dtype(args.dtype, torch)

    config = AutoConfig.from_pretrained(
        model_path,
        trust_remote_code=args.trust_remote_code,
    )
    if getattr(config, "base_model_tp_plan", None) is None:
        raise ValueError(
            "The entropy model does not expose base_model_tp_plan, so native "
            "Transformers tensor parallelism cannot be enabled for this model."
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=args.trust_remote_code,
        low_cpu_mem_usage=True,
        torch_dtype=torch_dtype,
        tp_plan="auto",
    )
    model.eval()
    return model

def get_model_input_device(model: Any):
    """获取输入 token 应放置的设备，兼容普通模型和 device_map 分片模型。"""
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        return next(model.parameters()).device

def compute_response_token_entropies_exact(
    model: Any,
    prompt_token_ids: List[int],
    response_token_ids: List[int],
    chunk_size: int,
) -> List[float]:
    """
    精确计算每个 response token 生成前的完整词表 next-token entropy。

    对 response token t，返回：
        H_t = -sum_v p(v | prompt, response_<t) log p(v | prompt, response_<t)

    为避免一次产生 [sequence_length, vocab_size] 的巨大 logits，本函数使用 KV cache
    按 chunk_size 分块前向，并在每个 chunk 计算完熵后立即释放 logits。
    """
    import torch

    if chunk_size < 1:
        raise ValueError("entropy_chunk_size must be at least 1")
    if len(prompt_token_ids) == 0:
        raise ValueError("prompt_token_ids is empty; cannot align response entropies")
    if len(response_token_ids) == 0:
        return []

    # 为 response 中每个 token 计算“生成前”的分布：
    # 输入只需要 prompt + response[:-1]。
    scoring_input_ids = prompt_token_ids + response_token_ids[:-1]
    target_global_start = len(prompt_token_ids) - 1
    target_global_end = target_global_start + len(response_token_ids)  # exclusive

    input_device = get_model_input_device(model)

    # Token ids are tiny compared with the model activations, so keep the whole
    # scoring sequence on the input device.  Creating a new CUDA tensor from a
    # Python list for every small chunk causes repeated host-to-device copies
    # and allocator overhead.
    scoring_ids = torch.tensor(
        scoring_input_ids,
        dtype=torch.long,
        device=input_device,
    )

    past_key_values = None
    # Keep only the one-dimensional entropy outputs on device while the next
    # chunks are being processed.  Moving every chunk to CPU with
    # .cpu().tolist() introduces a CUDA synchronization point on every loop.
    entropy_chunks: List[torch.Tensor] = []

    with torch.inference_mode():
        for chunk_start in range(0, len(scoring_input_ids), chunk_size):
            chunk_end = min(chunk_start + chunk_size, len(scoring_input_ids))
            input_ids = scoring_ids[chunk_start:chunk_end].unsqueeze(0)

            outputs = model(
                input_ids=input_ids,
                past_key_values=past_key_values,
                use_cache=True,
                return_dict=True,
            )
            past_key_values = outputs.past_key_values

            # outputs.logits[:, local_pos] 对应 scoring_input_ids 的全局位置
            # chunk_start + local_pos，并预测其下一个 token。
            logits = outputs.logits
            if hasattr(logits, "full_tensor"):
                logits = logits.full_tensor()
            logits = logits[0]
            overlap_start = max(chunk_start, target_global_start)
            overlap_end = min(chunk_end, target_global_end)

            if overlap_start < overlap_end:
                local_start = overlap_start - chunk_start
                local_end = overlap_end - chunk_start

                selected_logits = logits[local_start:local_end].float()
                log_probs = torch.log_softmax(selected_logits, dim=-1)
                entropies = -(log_probs.exp() * log_probs).sum(dim=-1)
                entropy_chunks.append(entropies.detach())

                del selected_logits, log_probs, entropies

            del input_ids, outputs, logits

    # There is one unavoidable host transfer per candidate instead of one per
    # chunk.  This preserves the exact entropy values and their ordering.
    if entropy_chunks:
        entropy_values = torch.cat(entropy_chunks, dim=0).cpu().tolist()
    else:
        entropy_values = []

    if len(entropy_values) != len(response_token_ids):
        raise RuntimeError(
            "Entropy/token alignment failed: "
            f"got {len(entropy_values)} entropies for "
            f"{len(response_token_ids)} response tokens."
        )

    del past_key_values
    return entropy_values

def select_entropy_boundary_token_positions(
    response_entropies: List[float],
    entropy_threshold: float,
    num_segments: int,
) -> Tuple[List[int], int]:
    """
    参考 math_episode_generator_with_mc_advantages_entropy.py 的逻辑，
    从完整词表 token entropy 中选择 phase 内部边界。

    response_entropies[t] 表示生成 response token t 之前的分布熵。
    返回的 boundary_token_positions 是 token t 的位置，即新 phase 从 token t 开始。

    规则：
    1. 内部边界只能位于 token 1..T-1 之前；token 0 之前是固定初始边界；
    2. H_t > entropy_threshold 的位置作为候选；
    3. 候选足够时，按候选序列排名均匀下采样为 K-1 个边界；
    4. 候选不足时，保留全部阈值候选，并以剩余位置中熵最高者补齐；
    5. 实际边界数受 response 长度限制。
    """
    entropies = np.asarray(response_entropies, dtype=np.float64)
    if entropies.ndim != 1:
        raise ValueError(
            f"response_entropies must be 1-D, got shape {entropies.shape}"
        )
    if entropy_threshold < 0:
        raise ValueError("entropy_threshold must be non-negative")
    if num_segments < 1:
        raise ValueError("num_segments/K must be at least 1")

    num_response_tokens = len(entropies)
    if num_response_tokens <= 1 or num_segments == 1:
        return [], 0

    valid_positions = np.arange(1, num_response_tokens, dtype=np.int64)
    finite_mask = np.isfinite(entropies[valid_positions])
    valid_positions = valid_positions[finite_mask]
    if len(valid_positions) == 0:
        return [], 0

    threshold_candidates = valid_positions[
        entropies[valid_positions] > entropy_threshold
    ]
    num_threshold_candidates = int(len(threshold_candidates))

    target_internal_count = min(num_segments - 1, len(valid_positions))
    if target_internal_count <= 0:
        return [], num_threshold_candidates

    if len(threshold_candidates) >= target_internal_count:
        # 按候选点在序列中的排名做分位下采样，避免所有边界聚集于局部熵峰。
        candidate_ranks = np.ceil(
            np.arange(1, target_internal_count + 1, dtype=np.float64)
            * len(threshold_candidates)
            / (target_internal_count + 1)
        ).astype(np.int64) - 1
        candidate_ranks = np.clip(
            candidate_ranks,
            0,
            len(threshold_candidates) - 1,
        )
        selected_positions = threshold_candidates[candidate_ranks]
    else:
        # 候选不足时，先保留所有真正 H_t > tau 的位置，再按熵从高到低补齐。
        selected_positions_list = threshold_candidates.tolist()
        remaining_positions = np.setdiff1d(
            valid_positions,
            threshold_candidates,
            assume_unique=True,
        )
        remaining_positions = remaining_positions[
            np.argsort(entropies[remaining_positions], kind="stable")[::-1]
        ]
        missing = target_internal_count - len(selected_positions_list)
        selected_positions_list.extend(remaining_positions[:missing].tolist())
        selected_positions = np.asarray(selected_positions_list, dtype=np.int64)

    selected_positions = np.unique(selected_positions)

    # 防御式补齐，避免未来逻辑变化导致重复位置后不足 K-1 个边界。
    if len(selected_positions) < target_internal_count:
        remaining_positions = np.setdiff1d(
            valid_positions,
            selected_positions,
            assume_unique=True,
        )
        remaining_positions = remaining_positions[
            np.argsort(entropies[remaining_positions], kind="stable")[::-1]
        ]
        missing = target_internal_count - len(selected_positions)
        selected_positions = np.concatenate(
            [selected_positions, remaining_positions[:missing]]
        )

    selected_positions = np.sort(selected_positions.astype(np.int64))
    return selected_positions.tolist(), num_threshold_candidates

def get_phase_partition_limits(
    text: str,
    token_pieces: List[Dict[str, Any]],
    sep: str = "\n\n",
) -> Tuple[int, int]:
    """
    确定参与 phase 划分的 step 数和 response token 数。

    若首次出现包含 </think> 的 step，则该 step 及之前的内容参与划分；
    其后的 step 不参与划分。若没有任何 step 包含 </think>，则保持原逻辑，
    使用完整输出参与划分。

    返回：
        phase_num_steps:
            参与 phase 划分的 step 数。
        phase_num_tokens:
            参与 entropy 边界选择的 response token 前缀长度。
    """
    steps = split_text_into_steps(text, sep=sep)
    if len(steps) == 0:
        return 0, 0

    phase_num_steps = len(steps)
    found_think_end = False

    for step_idx, step in enumerate(steps):
        if "</think>" in step["step"]:
            phase_num_steps = step_idx + 1
            found_think_end = True
            break

    # 未出现 </think> 时必须完全保持原来的全输出划分逻辑，包括尾部 token。
    if not found_think_end:
        return phase_num_steps, len(token_pieces)

    phase_char_end = int(steps[phase_num_steps - 1]["char_end"])
    phase_num_tokens = 0

    # 保留所有起始字符位置位于截止 step 结束位置之前的 token。
    # 若某个 token 跨过该字符边界，也会因其 char_start 位于边界之前而被包含。
    for piece in token_pieces:
        if int(piece["char_start"]) < phase_char_end:
            phase_num_tokens = max(
                phase_num_tokens,
                int(piece["token_index"]) + 1,
            )

    return phase_num_steps, phase_num_tokens

def locate_boundary_step_index(
    boundary_token_position: int,
    token_pieces: List[Dict[str, Any]],
    steps: List[Dict[str, Any]],
) -> Optional[int]:
    """
    将“新 phase 开始前的 token 位置 t”映射到 0-based step 序号。

    优先选择与该 token 字符区间重叠最多的 step；若 token 正好位于 "\n\n"
    分隔符或被 strip 的空白区域，则选择其后最近的 step，使该 step 成为新 phase 起点。
    """
    if boundary_token_position < 0 or boundary_token_position >= len(token_pieces):
        return None
    if len(steps) == 0:
        return None

    piece = token_pieces[boundary_token_position]
    token_start = int(piece["char_start"])
    token_end = int(piece["char_end"])

    best_step_idx: Optional[int] = None
    best_overlap = 0

    for idx, step in enumerate(steps):
        overlap = token_step_overlap(
            token_start,
            token_end,
            int(step["char_start"]),
            int(step["char_end"]),
        )
        if overlap > best_overlap:
            best_overlap = overlap
            best_step_idx = idx

    if best_step_idx is not None and best_overlap > 0:
        return best_step_idx

    # 无字符重叠时，边界位于 step 间隔中：将其归到后一个 step。
    boundary_char = token_start
    for idx, step in enumerate(steps):
        if int(step["char_start"]) >= boundary_char:
            return idx

    return None

def build_phase_ranges_and_frontiers(
    text: str,
    token_pieces: List[Dict[str, Any]],
    boundary_token_positions: List[int],
    sep: str = "\n\n",
) -> Tuple[List[List[int]], List[int]]:
    """
    将 token 级 entropy 边界映射为 step 级 phase_ranges 和 phase_frontier。

    若某个 step 包含 </think>，则 phase 只覆盖该 step 及之前的 step；
    之后的 step 保留在完整 steps 输出中，但不属于任何 phase。
    phase_ranges 中 step 序号从 1 开始。
    """
    steps = split_text_into_steps(text, sep=sep)
    num_steps = len(steps)

    if num_steps == 0:
        return [], []

    phase_num_steps, _ = get_phase_partition_limits(
        text=text,
        token_pieces=token_pieces,
        sep=sep,
    )
    phase_steps = steps[:phase_num_steps]

    # 第一个 step 固定为第一个 phase 的起点。
    phase_start_steps = {1}

    for boundary_token_position in boundary_token_positions:
        step_idx = locate_boundary_step_index(
            boundary_token_position=boundary_token_position,
            token_pieces=token_pieces,
            steps=phase_steps,
        )
        if step_idx is None:
            continue

        start_step_1based = step_idx + 1

        # step 1 已经是固定起点；边界只能落在参与划分的 step 范围内。
        if 1 < start_step_1based <= phase_num_steps:
            phase_start_steps.add(start_step_1based)

    sorted_starts = sorted(phase_start_steps)

    phase_ranges: List[List[int]] = []
    for idx, start_step in enumerate(sorted_starts):
        if idx + 1 < len(sorted_starts):
            end_step = sorted_starts[idx + 1] - 1
        else:
            end_step = phase_num_steps

        if start_step <= end_step:
            phase_ranges.append([int(start_step), int(end_step)])

    # 所有 step 仍保留 phase_frontier 字段；未参与划分的后续 step 保持非边界值 1。
    phase_frontiers = [1] * num_steps

    # 先标结束，再标开始：若某个中间 phase 只有一个 step，起点标记优先为 0。
    # 最后再强制首 step=0、参与划分的末 step=2。单 step 前缀无法用单一标量同时表达
    # “起点+终点”，此时保留首 step 的 0；phase_ranges 仍准确表达 [1, 1]。
    for start_step, end_step in phase_ranges:
        phase_frontiers[end_step - 1] = 2
    for start_step, end_step in phase_ranges:
        phase_frontiers[start_step - 1] = 0

    phase_frontiers[0] = 0
    if phase_num_steps > 1:
        phase_frontiers[phase_num_steps - 1] = 2

    return phase_ranges, phase_frontiers

def load_tokenizer_without_vllm(args: argparse.Namespace):
    """当生成阶段已完成、无需重新启动 vLLM 时，单独加载同一 tokenizer。"""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=args.trust_remote_code,
    )

def parse_gpu_groups(
    gpu_groups: Optional[str],
    tensor_parallel_size: int,
) -> List[str]:
    """解析 DP GPU 组；每个分号分隔的组内部用于 TP。"""
    if gpu_groups is None or not gpu_groups.strip():
        return []

    groups: List[str] = []
    used_gpus: set[str] = set()

    for raw_group in gpu_groups.split(";"):
        gpu_ids = [gpu_id.strip() for gpu_id in raw_group.split(",") if gpu_id.strip()]
        if not gpu_ids:
            raise ValueError("--gpus contains an empty GPU group")
        if len(gpu_ids) != tensor_parallel_size:
            raise ValueError(
                f"GPU group '{raw_group}' contains {len(gpu_ids)} GPUs, but "
                f"--tensor_parallel_size={tensor_parallel_size}."
            )

        duplicated = used_gpus.intersection(gpu_ids)
        if duplicated:
            raise ValueError(
                "The same GPU cannot be assigned to multiple DP workers: "
                f"{sorted(duplicated)}"
            )

        used_gpus.update(gpu_ids)
        groups.append(",".join(gpu_ids))

    return groups

def find_free_tcp_port() -> int:
    """为一个独立的 TP 进程组申请本机空闲端口。"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def safe_float(x: Any, default: float = np.nan) -> float:
    try:
        if x is None:
            return default
        value = float(x)
        if math.isnan(value) or math.isinf(value):
            return default
        return value
    except (TypeError, ValueError):
        return default

def safe_int(x: Any, default: int = -1) -> int:
    try:
        if x is None:
            return default
        return int(x)
    except (TypeError, ValueError):
        return default

def estimate_text_token_len(text: str) -> int:
    if not isinstance(text, str) or not text.strip():
        return 1
    return max(1, len(re.findall(r"\S+", text)))

def linear_slope(values: List[float]) -> float:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]

    if len(array) < 2:
        return 0.0

    if len(array) == 2:
        return float(array[-1] - array[0])

    x = np.linspace(0.0, 1.0, len(array))
    x_mean = x.mean()
    y_mean = array.mean()
    denominator = np.sum((x - x_mean) ** 2)

    if denominator <= 0:
        return 0.0

    return float(np.sum((x - x_mean) * (array - y_mean)) / denominator)

def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    device = torch.device(device_arg)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested device {device_arg!r}, but CUDA is not available."
        )
    return device

def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}, got {type(data).__name__}.")
    return data

def compute_step_start_end_positions(
    steps: List[Dict[str, Any]],
) -> Tuple[List[int], List[int]]:
    starts: List[int] = []

    for step in steps:
        start = safe_int(step.get("first_token_index"), default=-1)
        if start < 0:
            return [], []
        starts.append(start)

    ends: List[int] = []
    for index, step in enumerate(steps):
        if index < len(steps) - 1:
            end_index = starts[index + 1]
        else:
            end_index = starts[index] + estimate_text_token_len(step.get("step", ""))

        if end_index <= starts[index]:
            end_index = starts[index] + 1

        ends.append(int(end_index))

    return starts, ends

def compute_local_std_and_slope(
    confidences: List[float],
    step_idx: int,
    transformer_type: str = "bidirectional",
) -> Tuple[float, float]:
    num_steps = len(confidences)
    local_indices: List[int] = []

    if transformer_type == "causal":
        window_indices = [step_idx - 2, step_idx - 1, step_idx]
    else:
        window_indices = [step_idx - 1, step_idx, step_idx + 1]

    for index in window_indices:
        if 0 <= index < num_steps:
            local_indices.append(index)

    values = [float(confidences[index]) for index in local_indices]
    if not values:
        return 0.0, 0.0

    local_std = float(np.std(np.asarray(values, dtype=float), ddof=0))
    local_slope = linear_slope(values)
    return local_std, local_slope

class FeatureNormalizer:
    def __init__(self) -> None:
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FeatureNormalizer":
        normalizer = cls()

        mean = data.get("mean")
        std = data.get("std")
        if mean is None or std is None:
            raise ValueError("Normalization metadata must contain non-null mean and std.")

        normalizer.mean = np.asarray(mean, dtype=np.float32)
        normalizer.std = np.asarray(std, dtype=np.float32)

        if normalizer.mean.shape != (4,) or normalizer.std.shape != (4,):
            raise ValueError(
                "Expected four normalization values for the 4D feature input, "
                f"got mean shape {normalizer.mean.shape} and std shape {normalizer.std.shape}."
            )

        normalizer.std = np.where(normalizer.std < 1e-8, 1.0, normalizer.std)
        return normalizer

    def transform_one(self, x: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            raise RuntimeError("FeatureNormalizer has not been initialized.")
        return ((x - self.mean) / self.std).astype(np.float32)

    def transform_sequences(
        self,
        sequences: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        transformed: List[Dict[str, Any]] = []
        for sequence in sequences:
            new_sequence = copy.deepcopy(sequence)
            new_sequence["x"] = self.transform_one(sequence["x"])
            transformed.append(new_sequence)
        return transformed

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mean": None if self.mean is None else self.mean.tolist(),
            "std": None if self.std is None else self.std.tolist(),
            "feature_names": FEATURE_NAMES.copy(),
        }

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
        sequence_length = x.size(1)
        if sequence_length > self.pe.size(1):
            raise ValueError(
                f"Sequence length {sequence_length} exceeds model max_len "
                f"{self.pe.size(1)}. Use the same or a larger --max_len."
            )
        return x + self.pe[:, :sequence_length, :]

class SmallTransformerEncoderValueModel(nn.Module):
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
        hidden = self.input_proj(x)
        hidden = self.pos_encoder(hidden)

        key_padding_mask = ~attention_mask

        if self.transformer_type == "causal":
            sequence_length = hidden.size(1)
            causal_mask = torch.triu(
                torch.ones(
                    sequence_length,
                    sequence_length,
                    device=hidden.device,
                    dtype=torch.bool,
                ),
                diagonal=1,
            )
        else:
            causal_mask = None

        hidden = self.encoder(
            hidden,
            mask=causal_mask,
            src_key_padding_mask=key_padding_mask,
        )
        logits = self.output_head(hidden).squeeze(-1)
        return torch.sigmoid(logits)

def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

def infer_training_metrics_path(checkpoint_path: Path) -> Path:
    candidates = [
        checkpoint_path.parent / "metrics.json",
        checkpoint_path.parent.parent / "metrics.json",
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        "Could not automatically locate the training metrics.json. Checked:\n"
        + "\n".join(f"  - {candidate}" for candidate in candidates)
        + "\nPass the file explicitly with --training_metrics_json."
    )

def infer_fold_index_from_checkpoint(checkpoint_path: Path) -> Optional[int]:
    match = re.fullmatch(r"fold_(\d+)", checkpoint_path.parent.name)
    return int(match.group(1)) if match else None

def select_normalization_metadata(
    source_metrics: Dict[str, Any],
    checkpoint_path: Path,
    explicit_fold_index: Optional[int],
) -> Tuple[Dict[str, Any], Optional[int], str]:
    fold_index = explicit_fold_index
    if fold_index is None:
        fold_index = infer_fold_index_from_checkpoint(checkpoint_path)

    if fold_index is None:
        normalization = source_metrics.get("normalization")
        if not isinstance(normalization, dict):
            raise ValueError(
                "Root normalization metadata is missing from training metrics.json."
            )
        return normalization, None, "root/final checkpoint normalization"

    cross_validation = source_metrics.get("cross_validation")
    if not isinstance(cross_validation, dict):
        raise ValueError(
            f"Checkpoint appears to be fold_{fold_index}, but metrics.json has no "
            "cross_validation section."
        )

    folds = cross_validation.get("folds")
    if not isinstance(folds, list):
        raise ValueError("cross_validation.folds is missing or is not a list.")

    for fold in folds:
        if isinstance(fold, dict) and safe_int(fold.get("fold")) == fold_index:
            normalization = fold.get("normalization")
            if not isinstance(normalization, dict):
                raise ValueError(
                    f"Fold {fold_index} normalization metadata is missing."
                )
            return normalization, fold_index, f"fold_{fold_index} normalization"

    raise ValueError(
        f"Could not find normalization metadata for fold {fold_index}."
    )

def resolve_transformer_type(
    requested_type: str,
    source_metrics: Dict[str, Any],
) -> str:
    if requested_type != "auto":
        return requested_type

    candidates = [
        source_metrics.get("model", {}).get("transformer_type"),
        source_metrics.get("training", {}).get("transformer_type"),
        source_metrics.get("transformer_type"),
    ]
    for candidate in candidates:
        if candidate in {"bidirectional", "causal"}:
            return str(candidate)

    raise ValueError(
        "The training script's metrics.json does not record transformer_type, so "
        "it cannot be inferred from the checkpoint weights. Pass exactly the same "
        "setting used during training: --transformer_type causal or "
        "--transformer_type bidirectional."
    )

def load_checkpoint_state_dict(
    checkpoint_path: Path,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    if not isinstance(state_dict, dict):
        raise TypeError(
            "Checkpoint must contain a state_dict-like mapping, but got "
            f"{type(state_dict).__name__}."
        )

    cleaned_state_dict: Dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        cleaned_key = key[7:] if key.startswith("module.") else key
        cleaned_state_dict[cleaned_key] = value

    return cleaned_state_dict

def build_model_from_metadata(
    source_metrics: Dict[str, Any],
    transformer_type: str,
    device: torch.device,
) -> Tuple[nn.Module, Dict[str, Any]]:
    model_metadata = source_metrics.get("model", {})
    if not isinstance(model_metadata, dict):
        raise ValueError("model metadata is missing from metrics.json.")

    config = {
        "input_dim": safe_int(model_metadata.get("input_dim"), default=4),
        "d_model": safe_int(model_metadata.get("d_model"), default=32),
        "nhead": safe_int(model_metadata.get("nhead"), default=4),
        "num_layers": safe_int(model_metadata.get("num_layers"), default=2),
        "dim_feedforward": safe_int(
            model_metadata.get("dim_feedforward"),
            default=128,
        ),
        "dropout": safe_float(model_metadata.get("dropout"), default=0.20),
        "max_len": safe_int(model_metadata.get("max_len"), default=2048),
        "transformer_type": transformer_type,
    }

    if config["input_dim"] != 4:
        raise ValueError(
            f"This inference script expects the original 4D input, but metadata "
            f"reports input_dim={config['input_dim']}."
        )

    model = SmallTransformerEncoderValueModel(**config).to(device)
    return model, config


# ============================================================
# Composite candidate-key JSONL utilities
# ============================================================

CandidateKey = Tuple[int, int]


def candidate_key(record: Dict[str, Any]) -> CandidateKey:
    if "sample_idx" not in record or "sequence_idx" not in record:
        raise ValueError("Record must contain sample_idx and sequence_idx")
    return int(record["sample_idx"]), int(record["sequence_idx"])


def expected_candidate_keys(num_samples: int, n_candidates: int) -> List[CandidateKey]:
    return [
        (sample_idx, sequence_idx)
        for sample_idx in range(num_samples)
        for sequence_idx in range(n_candidates)
    ]


def read_jsonl_by_candidate(
    path: str,
    *,
    tolerate_incomplete_last_line: bool = False,
) -> Dict[CandidateKey, Dict[str, Any]]:
    records: Dict[CandidateKey, Dict[str, Any]] = {}
    if not os.path.exists(path):
        return records

    with open(path, "r", encoding="utf-8") as file:
        for zero_based_line_no, raw_line in enumerate(file):
            line_no = zero_based_line_no + 1
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                is_last = not file.read()
                if tolerate_incomplete_last_line and is_last:
                    print(f"[resume] Ignore incomplete last line at {path}:{line_no}: {error}")
                    break
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {error}") from error
            records[candidate_key(record)] = record
    return records


def read_generation_jsonl_by_candidate(
    path: str,
    *,
    tolerate_incomplete_last_line: bool = False,
) -> Dict[CandidateKey, Dict[str, Any]]:
    """Read wrapped .bon_generation records, accepting legacy flat records."""
    records: Dict[CandidateKey, Dict[str, Any]] = {}
    if not os.path.exists(path):
        return records

    with open(path, "r", encoding="utf-8") as file:
        for zero_based_line_no, raw_line in enumerate(file):
            line_no = zero_based_line_no + 1
            line = raw_line.strip()
            if not line:
                continue
            try:
                outer = json.loads(line)
            except json.JSONDecodeError as error:
                is_last = not file.read()
                if tolerate_incomplete_last_line and is_last:
                    print(f"[resume] Ignore incomplete last line at {path}:{line_no}: {error}")
                    break
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {error}") from error
            record = outer.get("record", outer)
            if not isinstance(record, dict):
                raise ValueError(f"Invalid generation record wrapper at {path}:{line_no}")
            records[candidate_key(record)] = record
    return records


def atomic_rewrite_jsonl(path: str, records: Sequence[Dict[str, Any]]) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp_path = path + ".rewrite_tmp"
    with open(tmp_path, "w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
        file.flush()
        os.fsync(file.fileno())
    os.replace(tmp_path, path)


def record_matches_input(
    record: Dict[str, Any],
    data: List[Dict[str, Any]],
    n_candidates: int,
) -> bool:
    sample_idx, sequence_idx = candidate_key(record)
    if sample_idx < 0 or sample_idx >= len(data):
        return False
    if sequence_idx < 0 or sequence_idx >= n_candidates:
        return False
    sample = data[sample_idx]
    if record.get("problem") != sample.get("problem"):
        return False
    expected_unique_id = sample.get("unique_id", str(sample_idx))
    if "unique_id" in record and record.get("unique_id") != expected_unique_id:
        return False
    return True


def compact_candidate_file(
    path: str,
    data: List[Dict[str, Any]],
    n_candidates: int,
) -> Dict[CandidateKey, Dict[str, Any]]:
    records = read_jsonl_by_candidate(path, tolerate_incomplete_last_line=True)
    valid: Dict[CandidateKey, Dict[str, Any]] = {}
    for key, record in records.items():
        if not record_matches_input(record, data, n_candidates):
            raise ValueError(
                f"Resume record {key} in {path} does not match current input/N. "
                "Use --overwrite or the original arguments."
            )
        valid[key] = record
    if os.path.exists(path):
        atomic_rewrite_jsonl(path, [valid[key] for key in sorted(valid)])
    return valid


def compact_generation_file(
    path: str,
    data: List[Dict[str, Any]],
    n_candidates: int,
) -> Dict[CandidateKey, Dict[str, Any]]:
    """Validate and compact the wrapped first-stage generation file."""
    records = read_generation_jsonl_by_candidate(
        path,
        tolerate_incomplete_last_line=True,
    )
    valid: Dict[CandidateKey, Dict[str, Any]] = {}
    for key, record in records.items():
        if not record_matches_input(record, data, n_candidates):
            raise ValueError(
                f"Resume record {key} in {path} does not match current input/N. "
                "Use --overwrite or the original arguments."
            )
        valid[key] = record
    if os.path.exists(path):
        atomic_rewrite_jsonl(
            path,
            [wrap_generation_record(valid[key]) for key in sorted(valid)],
        )
    return valid


def synchronize_final_outputs(
    summary_path: str,
    steps_path: str,
    data: List[Dict[str, Any]],
    n_candidates: int,
    max_tokens: Optional[int] = None,
    generation_records: Optional[Dict] = None,
) -> Set[CandidateKey]:
    summary = read_jsonl_by_candidate(summary_path, tolerate_incomplete_last_line=True)
    steps = read_jsonl_by_candidate(steps_path, tolerate_incomplete_last_line=True)
    completed = {
        key
        for key in set(summary).intersection(steps)
        if summary[key].get("valid_for_selection", True)
        and not summary[key].get("error")
        and steps[key].get("valid_for_selection", True)
        and not steps[key].get("error")
    }
    valid: List[CandidateKey] = []
    for key in sorted(completed):
        if not record_matches_input(summary[key], data, n_candidates):
            raise ValueError(f"Summary record {key} does not match current input/N")
        if not record_matches_input(steps[key], data, n_candidates):
            raise ValueError(f"Steps record {key} does not match current input/N")
        row = summary[key]
        if max_tokens is not None and row.get("num_generated_tokens", 0) > max_tokens:
            continue
        generation = generation_records.get(key) if generation_records is not None else None
        if generation is not None and ("_bon_source_structure" in generation or generation.get("_bon_prefix_view")) and (
                row.get("num_generated_tokens") != len(generation["response_token_ids"])
                or row.get("full_output") != generation.get("full_output")):
            continue
        valid.append(key)
    if os.path.exists(summary_path) or os.path.exists(steps_path):
        atomic_rewrite_jsonl(summary_path, [summary[key] for key in valid])
        atomic_rewrite_jsonl(steps_path, [steps[key] for key in valid])
    return set(valid)


# ============================================================
# Generation: N candidates, batched per problem, DP across groups
# ============================================================


def make_sampling_params(
    args: argparse.Namespace,
    *,
    n: int,
    seed: Optional[int],
) -> SamplingParams:
    kwargs: Dict[str, Any] = {
        "n": int(n),
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "logprobs": args.logprobs,
        "skip_special_tokens": True,
    }
    if seed is not None:
        kwargs["seed"] = int(seed)
    try:
        return SamplingParams(**kwargs)
    except TypeError:
        kwargs.pop("seed", None)
        return SamplingParams(**kwargs)


def generation_seed(
    base_seed: Optional[int],
    sample_idx: int,
    sequence_indices: Sequence[int],
    n_candidates: int,
) -> Optional[int]:
    if base_seed is None:
        return None
    return int(base_seed + sample_idx * n_candidates + min(sequence_indices))


def build_generation_record(
    request_output: Any,
    output: Any,
    tokenizer: Any,
    prompt: str,
    sample_idx: int,
    sequence_idx: int,
    sample: Dict[str, Any],
) -> Dict[str, Any]:
    token_ids = [int(token_id) for token_id in output.token_ids]
    full_output, _ = build_token_pieces_with_char_spans(token_ids, tokenizer)

    output_logprobs = output.logprobs
    if output_logprobs is None:
        raise RuntimeError(
            "output.logprobs is None; use SamplingParams(logprobs>=1)."
        )
    if len(output_logprobs) != len(token_ids):
        raise RuntimeError(
            f"logprob/token mismatch: {len(output_logprobs)} vs {len(token_ids)}"
        )

    token_logprobs: List[Optional[float]] = []
    token_entropies: List[float] = []
    for token_id, logprob_dict in zip(token_ids, output_logprobs):
        if logprob_dict is None:
            raise RuntimeError("vLLM returned a None logprob position")
        token_logprobs.append(get_sampled_token_logprob(logprob_dict, token_id))
        token_entropies.append(get_entropy_sentinel(logprob_dict))

    prompt_token_ids = getattr(request_output, "prompt_token_ids", None)
    if prompt_token_ids is None:
        prompt_token_ids = tokenizer.encode(prompt, add_special_tokens=False)

    request_id = getattr(request_output, "request_id", None)
    if request_id is None:
        request_id = sample.get("unique_id", f"sample_{sample_idx}")

    return {
        "status": "ok",
        "request_id": str(request_id),
        "sample_idx": int(sample_idx),
        "sequence_idx": int(sequence_idx),
        "problem": sample["problem"],
        "gold_answer": sample.get("answer"),
        "difficulty": sample.get("difficulty"),
        "unique_id": sample.get("unique_id", str(sample_idx)),
        "full_output": full_output,
        "prompt_token_ids": [int(value) for value in prompt_token_ids],
        "response_token_ids": token_ids,
        "token_logprobs": token_logprobs,
        # vLLM's sampler exposes the selected raw score as a log-score.  Keep
        # a dedicated alias so prepared records have an explicit logit signal
        # without duplicating another large token-level array.
        "token_logits": token_logprobs,
        "token_entropies": token_entropies,
        # vLLM's public RequestOutput does not expose attention in the stock
        # API.  A compatible worker extension may attach this optional list;
        # preserving it here makes resume deterministic.  At the default
        # pruning percentage (0) no attention tensor is materialised.
        "token_attention_scores": getattr(output, "token_attention_scores", None),
        "finish_reason": getattr(output, "finish_reason", None),
    }


def build_generation_error_record(
    sample_idx: int,
    sequence_idx: int,
    sample: Dict[str, Any],
    error: str,
) -> Dict[str, Any]:
    return {
        "status": "error",
        "request_id": str(sample.get("unique_id", f"sample_{sample_idx}")),
        "sample_idx": int(sample_idx),
        "sequence_idx": int(sequence_idx),
        "problem": sample["problem"],
        "gold_answer": sample.get("answer"),
        "difficulty": sample.get("difficulty"),
        "unique_id": sample.get("unique_id", str(sample_idx)),
        "error": error,
    }


def generate_missing_for_sample(
    llm: Any,
    tokenizer: Any,
    args: argparse.Namespace,
    sample_idx: int,
    sample: Dict[str, Any],
    pending_sequence_indices: Sequence[int],
) -> Iterable[Dict[str, Any]]:
    prompt = build_qwen3_prompt(
        problem=sample["problem"],
        tokenizer=tokenizer,
        enable_thinking=args.enable_thinking,
    )

    pending = list(sorted(int(index) for index in pending_sequence_indices))
    for start in range(0, len(pending), args.batch_size):
        sequence_batch = pending[start:start + args.batch_size]
        params = make_sampling_params(
            args,
            n=len(sequence_batch),
            seed=generation_seed(args.seed, sample_idx, sequence_batch, args.N),
        )
        try:
            request_outputs = llm.generate([prompt], params)
            if len(request_outputs) != 1:
                raise RuntimeError(
                    f"Expected one request output, got {len(request_outputs)}"
                )
            request_output = request_outputs[0]
            outputs = list(request_output.outputs)
            if len(outputs) != len(sequence_batch):
                raise RuntimeError(
                    f"Expected {len(sequence_batch)} candidates, got {len(outputs)}"
                )
            for sequence_idx, output in zip(sequence_batch, outputs):
                try:
                    yield build_generation_record(
                        request_output=request_output,
                        output=output,
                        tokenizer=tokenizer,
                        prompt=prompt,
                        sample_idx=sample_idx,
                        sequence_idx=sequence_idx,
                        sample=sample,
                    )
                except Exception:
                    yield build_generation_error_record(
                        sample_idx,
                        sequence_idx,
                        sample,
                        traceback.format_exc(),
                    )
        except Exception:
            error = traceback.format_exc()
            for sequence_idx in sequence_batch:
                yield build_generation_error_record(
                    sample_idx,
                    sequence_idx,
                    sample,
                    error,
                )


def generation_dp_worker(
    dp_rank: int,
    gpu_group: str,
    args: argparse.Namespace,
    assigned_tasks: List[Tuple[int, Dict[str, Any], List[int]]],
    result_queue: Any,
) -> None:
    llm = None
    try:
        os.environ["VLLM_USE_V1"] = "1"
        install_vllm084_multi_signal_patch()
        llm = LLM(
            model=args.model_path,
            tensor_parallel_size=args.tensor_parallel_size,
            gpu_memory_utilization=args.gpu_memory_utilization,
            dtype=args.dtype,
            trust_remote_code=args.trust_remote_code,
            max_model_len=args.max_model_len,
            max_num_seqs=args.batch_size,
        )
        tokenizer = llm.get_tokenizer()
        for sample_idx, sample, sequence_indices in assigned_tasks:
            for record in generate_missing_for_sample(
                llm, tokenizer, args, sample_idx, sample, sequence_indices
            ):
                result_queue.put(("record", dp_rank, record))
    except BaseException:
        result_queue.put(("worker_error", dp_rank, traceback.format_exc()))
    finally:
        if llm is not None:
            release_vllm(llm)
        result_queue.put(("worker_done", dp_rank, gpu_group))


def run_data_parallel_generation(
    args: argparse.Namespace,
    tasks: List[Tuple[int, Dict[str, Any], List[int]]],
    gpu_groups: List[str],
    temp_path: str,
    records_by_key: Dict[CandidateKey, Dict[str, Any]],
) -> None:
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue(maxsize=max(8, len(gpu_groups) * args.batch_size * 2))
    shards: List[List[Tuple[int, Dict[str, Any], List[int]]]] = [
        [] for _ in gpu_groups
    ]
    for position, task in enumerate(tasks):
        shards[position % len(gpu_groups)].append(task)

    processes = []
    old_cuda = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        for dp_rank, (gpu_group, shard) in enumerate(zip(gpu_groups, shards)):
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu_group
            process = ctx.Process(
                target=generation_dp_worker,
                args=(dp_rank, gpu_group, args, shard, result_queue),
            )
            process.start()
            processes.append(process)
    finally:
        if old_cuda is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = old_cuda

    total = sum(len(task[2]) for task in tasks)
    finished: Set[int] = set()
    errors: List[str] = []
    with tqdm(total=total, desc="Generating candidates") as progress:
        while len(finished) < len(processes):
            try:
                message_type, dp_rank, payload = result_queue.get(timeout=1.0)
            except queue.Empty:
                if all(not process.is_alive() for process in processes):
                    break
                continue
            if message_type == "record":
                append_generation_jsonl(temp_path, payload)
                records_by_key[candidate_key(payload)] = payload
                progress.update(1)
            elif message_type == "worker_error":
                errors.append(f"DP worker {dp_rank} failed:\n{payload}")
            elif message_type == "worker_done":
                finished.add(int(dp_rank))

    for process in processes:
        process.join()
    abnormal = [index for index, process in enumerate(processes) if process.exitcode != 0]
    if abnormal:
        errors.append(f"Generation workers exited abnormally: {abnormal}")
    if errors:
        raise RuntimeError(
            "DP generation failed; completed candidates remain resumable.\n"
            + "\n".join(errors)
        )


def run_single_process_generation(
    args: argparse.Namespace,
    tasks: List[Tuple[int, Dict[str, Any], List[int]]],
    temp_path: str,
    records_by_key: Dict[CandidateKey, Dict[str, Any]],
) -> None:
    os.environ["VLLM_USE_V1"] = "1"
    install_vllm084_multi_signal_patch()
    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype=args.dtype,
        trust_remote_code=args.trust_remote_code,
        max_model_len=args.max_model_len,
        max_num_seqs=args.batch_size,
    )
    try:
        tokenizer = llm.get_tokenizer()
        total = sum(len(task[2]) for task in tasks)
        with tqdm(total=total, desc="Generating candidates") as progress:
            for sample_idx, sample, sequence_indices in tasks:
                for record in generate_missing_for_sample(
                    llm, tokenizer, args, sample_idx, sample, sequence_indices
                ):
                    append_generation_jsonl(temp_path, record)
                    records_by_key[candidate_key(record)] = record
                    progress.update(1)
    finally:
        release_vllm(llm)


# ============================================================
# Exact entropy and phase preparation, DP across groups + TP inside group
# ============================================================


def build_prepared_error(record: Dict[str, Any], error: str) -> Dict[str, Any]:
    return {
        "status": "error",
        "sample_idx": record["sample_idx"],
        "sequence_idx": record["sequence_idx"],
        "problem": record["problem"],
        "gold_answer": record.get("gold_answer"),
        "difficulty": record.get("difficulty"),
        "unique_id": record.get("unique_id"),
        "full_output": record.get("full_output"),
        "finish_reason": record.get("finish_reason"),
        "error": error,
        "step_avg_confidences": [],
        "num_steps": 0,
        "num_generated_tokens": 0,
        "phase_ranges": [],
        "steps": [],
        "confidence_signal": record.get("confidence_signal"),
        "useless_token_percent": record.get("useless_token_percent"),
    }


def select_multisignal_phase_boundaries(text, token_pieces, entropies, args):
    phase_num_steps, phase_num_tokens = get_phase_partition_limits(
        text=text, token_pieces=token_pieces, sep="\n\n",
    )
    phase_entropies = entropies[:phase_num_tokens]
    if getattr(args, "phase_partition_algorithm", "original") == "adaptive":
        return select_adaptive_boundaries(
            response_entropies=phase_entropies,
            token_pieces=token_pieces,
            steps=split_text_into_steps(text, sep="\n\n")[:phase_num_steps],
            target_phase_tokens=args.target_phase_tokens,
            high_entropy_ratio=args.high_entropy_ratio,
            locate_boundary_step_index=locate_boundary_step_index,
        )
    return select_entropy_boundary_token_positions(
        response_entropies=phase_entropies,
        entropy_threshold=args.entropy_threshold,
        num_segments=args.num_segments,
    )


def build_prepared_record(
    generation_record: Dict[str, Any],
    tokenizer: Any,
    args: argparse.Namespace,
    signal: str,
    useless_token_percent: float,
) -> Dict[str, Any]:
    token_ids = [int(value) for value in generation_record["response_token_ids"]]
    token_logprobs = generation_record["token_logprobs"]
    token_logits = generation_record.get("token_logits", token_logprobs)
    full_output, token_pieces = build_token_pieces_with_char_spans(token_ids, tokenizer)

    response_entropies = [float(x) for x in generation_record.get("token_entropies", [])]
    if len(response_entropies) != len(token_ids):
        raise RuntimeError(
            f"Entropy/token mismatch: {len(response_entropies)} vs {len(token_ids)}"
        )
    step_confidences, step_records = compute_step_confidences_multisignal(
        text=full_output,
        token_pieces=token_pieces,
        token_logprobs=token_logits if signal == "logit" else token_logprobs,
        token_entropies=response_entropies,
        token_attention_scores=generation_record.get("token_attention_scores"),
        signal=signal,
        useless_token_percent=useless_token_percent,
        sep="\n\n",
    )
    boundary_positions, num_threshold_candidates = select_multisignal_phase_boundaries(
        full_output, token_pieces, response_entropies, args,
    )
    phase_ranges, phase_frontiers = build_phase_ranges_and_frontiers(
        text=full_output,
        token_pieces=token_pieces,
        boundary_token_positions=boundary_positions,
        sep="\n\n",
    )
    if len(phase_frontiers) != len(step_records):
        raise RuntimeError(
            f"Phase/step mismatch: {len(phase_frontiers)} vs {len(step_records)}"
        )
    for step, frontier in zip(step_records, phase_frontiers):
        step["phase_frontier"] = int(frontier)

    prepared = {
        "status": "ok",
        "sample_idx": generation_record["sample_idx"],
        "sequence_idx": generation_record["sequence_idx"],
        "problem": generation_record["problem"],
        "gold_answer": generation_record.get("gold_answer"),
        "difficulty": generation_record.get("difficulty"),
        "unique_id": generation_record.get("unique_id"),
        "full_output": full_output,
        "step_avg_confidences": step_confidences,
        "num_steps": len(step_records),
        "num_generated_tokens": len(token_ids),
        "finish_reason": generation_record.get("finish_reason"),
        "phase_ranges": phase_ranges,
        "boundary_token_positions": boundary_positions,
        "num_entropy_threshold_candidates": num_threshold_candidates,
        "steps": step_records,
        "confidence_signal": signal,
        "useless_token_percent": float(useless_token_percent),
    }
    if not args.no_save_token_entropies:
        prepared["token_entropies"] = [float(value) for value in response_entropies]
    return prepared


def build_prepared_record_or_error(
    generation_record: Dict[str, Any],
    tokenizer: Any,
    args: argparse.Namespace,
    signal: str,
    useless_token_percent: float,
) -> Dict[str, Any]:
    """在 CPU worker 中构造 prepared record，并保持原有错误输出格式。"""
    try:
        return build_prepared_record(
            generation_record,
            tokenizer,
            args,
            signal,
            useless_token_percent,
        )
    except Exception:
        return build_prepared_error(generation_record, traceback.format_exc())


def load_transformers_forward_reference() -> Any:
    """Load the reference Transformers forward implementation on demand."""
    import importlib.util

    helper_path = (
        Path(__file__).resolve().parents[1]
        / "build_data"
        / "7_forward_multi_signal_time_series_based_on_existing_phases_vllm_qwen.py"
    )
    spec = importlib.util.spec_from_file_location(
        "internal_ts_transformers_forward_reference", helper_path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load Transformers forward helper: {helper_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_transformers_forward_args(args: argparse.Namespace, tp_size: int) -> argparse.Namespace:
    """Adapt evaluator arguments to build_data/7's forward API."""
    return argparse.Namespace(
        model_path=args.entropy_model_path or args.model_path,
        trust_remote_code=args.trust_remote_code,
        dtype=args.dtype,
        tp_size=int(tp_size),
        enable_thinking=args.enable_thinking,
        temperature=float(args.forward_temperature),
        top_p=float(args.forward_top_p),
        top_k=int(args.forward_top_k),
        output_dir=getattr(args, "output_dir", None),
        generation_model_path=args.model_path,
    )


def transformer_signal_cache_path(record, args):
    """Private binary cache identity, independent of the response budget."""
    import hashlib
    from scripts.transformer_bon.phase_structure import structure_key, tokenizer_identity
    source = record.get("_bon_source_structure")
    if source is None:
        tokenizer_key = getattr(args, "_bon_signal_tokenizer_key", None)
        if tokenizer_key is None:
            tokenizer_args = copy.copy(args)
            tokenizer_args.model_path = getattr(args, "generation_model_path", args.model_path)
            tokenizer_key = tokenizer_identity(tokenizer_args)
            args._bon_signal_tokenizer_key = tokenizer_key
        source_key = "source-steps:" + structure_key(
            record, {"_phase_entropy_digest": "original-steps"}, tokenizer_key)
    else:
        source_key = source["key"]
    settings = (getattr(args, "entropy_model_path", None) or args.model_path, args.dtype,
                getattr(args, "forward_temperature", getattr(args, "temperature", 1.0)),
                getattr(args, "forward_top_p", getattr(args, "top_p", 1.0)),
                getattr(args, "forward_top_k", getattr(args, "top_k", 0)), getattr(args, "enable_thinking", False))
    identity = hashlib.sha256((source_key + repr(settings)).encode("utf-8")).hexdigest()
    return Path(args.output_dir) / ".multi_signal_token_cache" / (identity + ".npz")


def save_transformer_signal_base(base, args):
    """Persist float64 signals once; retain the longest available prefix."""
    if not getattr(args, "output_dir", None):
        return
    record = base["record"]
    if base["response_token_ids"] != record.get("response_token_ids"):
        # Historical text-only forwards can use a different tokenization.
        # Such arrays cannot safely be indexed by saved generation token IDs.
        return
    path = transformer_signal_cache_path(record, args)
    size = len(base["response_token_ids"])
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if int(saved["response_length"]) >= size:
                return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + str(os.getpid()) + ".tmp")
    values = np.asarray([[np.nan if value is None else value for value in base[name]]
                         for name in ("token_logits", "token_probs", "token_entropies", "token_attention_scores")],
                        dtype=np.float64)
    with temporary.open("wb") as file:
        # Uncompressed storage avoids repeated compression and rounding. Only
        # the current rollout's four vectors are materialised in memory.
        np.savez(file, values=values, offset=base["phase_token_offset"], response_length=size)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


def load_transformer_signal_prefix(record, args):
    from scripts.transformer_bon.phase_structure import open_arrays
    path = transformer_signal_cache_path(record, args)
    if not path.exists():
        return None
    size = len(record["response_token_ids"])
    with np.load(path, allow_pickle=False) as saved:
        if int(saved["response_length"]) < size:
            raise ValueError("Saved signal prefix is too short; refusing an extra forward")
        offset = int(saved["offset"])
        values = saved["values"]
    count = min(values.shape[1], max(0, size - offset))
    tokens, _ = open_arrays(record["_bon_source_structure"])
    result = dict(record=record, full_output=record["full_output"],
                  response_token_ids=record["response_token_ids"], phase_token_offset=offset,
                  token_pieces=[dict(token_index=i, char_start=int(tokens["start"][offset + i]),
                                     char_end=int(tokens["end"][offset + i])) for i in range(count)])
    for index, name in enumerate(("token_logits", "token_probs", "token_entropies", "token_attention_scores")):
        result[name] = [None if np.isnan(value) else float(value) for value in values[index, :count]]
    result["_prefix_attention"] = [None if np.isnan(value) else float(value) for value in values[3]]
    return result


def _find_reasoning_token_span(tokenizer: Any, token_ids: Sequence[int]) -> Tuple[int, int]:
    start_ids = tokenizer.encode("<think>", add_special_tokens=False)
    end_ids = tokenizer.encode("</think>", add_special_tokens=False)
    start = (
        next(
            (i for i in range(len(token_ids) - len(start_ids) + 1)
             if list(token_ids[i:i + len(start_ids)]) == list(start_ids)),
            0,
        )
        if start_ids else 0
    )
    end_start = (
        next(
            (i for i in range(start, len(token_ids) - len(end_ids) + 1)
             if list(token_ids[i:i + len(end_ids)]) == list(end_ids)),
            len(token_ids) - len(end_ids),
        )
        if end_ids else len(token_ids) - 1
    )
    end = min(len(token_ids) - 1, end_start + len(end_ids) - 1)
    return int(max(0, start)), int(max(-1, end))


def extract_transformer_signal_base(
    generation_record: Dict[str, Any],
    tokenizer: Any,
    model: Any,
    forward_helper: Any,
    forward_args: argparse.Namespace,
) -> Dict[str, Any]:
    """Compute all token signals once for one saved rollout.

    The helper implements the reference semantics: selected-token logits and
    probabilities are evaluated after temperature/top-p filtering, entropy is
    computed from that filtered distribution, and the ``</think>`` query row is
    averaged across heads/layers for global attention pruning.
    """
    original_tokenizer = tokenizer
    prefix = generation_record.get("_bon_source_structure")
    if prefix is not None:
        # The original entropy/signal forward is still needed when no signal
        # cache exists. Supply saved IDs to that forward, never re-tokenize the
        # response. The reference helper's forced closing marker is unchanged.
        from types import SimpleNamespace
        text = generation_record["full_output"]
        ids = generation_record["response_token_ids"]

        class SavedResponseTokenizer:
            def __getattr__(self, name):
                return getattr(original_tokenizer, name)

            def __call__(self, value, **kwargs):
                if value == text:
                    return SimpleNamespace(input_ids=list(ids))
                if value == text + "</think>":
                    return SimpleNamespace(input_ids=list(ids) + original_tokenizer.encode(
                        "</think>", add_special_tokens=False))
                return original_tokenizer(value, **kwargs)

        tokenizer = SavedResponseTokenizer()
    details, logits, probs, entropies, attention, _helper_text, _start, _end = (
        forward_helper.extract_one(
            generation_record,
            {"steps": []},
            tokenizer,
            model,
            forward_args,
        )
    )
    original_text = str(generation_record.get("full_output", ""))
    response_ids = [
        int(value)
        for value in tokenizer(original_text, add_special_tokens=False).input_ids
    ]
    if not response_ids:
        raise RuntimeError("Saved rollout has no tokenized response")
    if prefix is None:
        _, all_pieces = build_token_pieces_with_char_spans(response_ids, tokenizer)
    else:
        from scripts.transformer_bon.phase_structure import open_arrays
        source_tokens, _ = open_arrays(prefix)
        all_pieces = [dict(token_index=i, char_start=int(token["start"]), char_end=int(token["end"]))
                      for i, token in enumerate(source_tokens[:len(response_ids)])]
    start, end = _find_reasoning_token_span(tokenizer, response_ids)
    if end < start:
        start, end = 0, len(response_ids) - 1
    reasoning_pieces = []
    for local_index, piece in enumerate(all_pieces[start:end + 1]):
        copied = dict(piece)
        copied["token_index"] = int(local_index)
        reasoning_pieces.append(copied)

    token_count = len(reasoning_pieces)
    if not token_count:
        raise RuntimeError("Saved rollout has an empty <think> token span")
    arrays = {
        "token_logits": [None if x is None else float(x) for x in logits[:token_count]],
        "token_probs": [None if x is None else float(x) for x in probs[:token_count]],
        "token_entropies": [float(x) for x in entropies[:token_count]],
        "token_attention_scores": [
            None if x is None else float(x) for x in attention[:token_count]
        ],
    }
    for name, values in arrays.items():
        if len(values) != token_count:
            raise RuntimeError(
                f"Transformers signal/token mismatch for {name}: "
                f"{len(values)} vs {token_count}"
            )
    base = {
        "record": generation_record,
        "full_output": original_text,
        "response_token_ids": response_ids,
        "token_pieces": reasoning_pieces,
        **arrays,
        "phase_token_offset": int(start),
        "details": details,
    }
    save_transformer_signal_base(base, forward_args)
    return base


def build_transformer_prepared_record(
    base: Dict[str, Any],
    args: argparse.Namespace,
    signal: str,
    useless_token_percent: float,
) -> Dict[str, Any]:
    if "_bon_source_structure" in base["record"]:
        return build_transformer_prefix_record(base, args, signal, useless_token_percent)
    generation_record = base["record"]
    text = base["full_output"]
    token_pieces = base["token_pieces"]
    entropies = base["token_entropies"]
    if signal == "logit":
        signal_values = base["token_logits"]
        logprob_values = base["token_logits"]
    elif signal == "prob":
        signal_values = base["token_probs"]
        logprob_values = [
            None if value is None else math.log(max(float(value), 1e-30))
            for value in base["token_probs"]
        ]
    else:
        signal_values = entropies
        logprob_values = base["token_logits"]

    step_confidences, step_records = compute_step_confidences_multisignal(
        text=text,
        token_pieces=token_pieces,
        token_logprobs=logprob_values if signal != "logit" else signal_values,
        token_entropies=entropies,
        token_attention_scores=base["token_attention_scores"],
        signal=signal,
        useless_token_percent=float(useless_token_percent),
        sep="\n\n",
    )
    boundary_positions, num_threshold_candidates = select_multisignal_phase_boundaries(
        text, token_pieces, entropies, args,
    )
    phase_ranges, phase_frontiers = build_phase_ranges_and_frontiers(
        text=text,
        token_pieces=token_pieces,
        boundary_token_positions=boundary_positions,
        sep="\n\n",
    )
    if len(phase_frontiers) != len(step_records):
        raise RuntimeError(
            f"Phase/step mismatch: {len(phase_frontiers)} vs {len(step_records)}"
        )
    for step, frontier in zip(step_records, phase_frontiers):
        step["phase_frontier"] = int(frontier)
    prepared = {
        "status": "ok",
        "sample_idx": generation_record["sample_idx"],
        "sequence_idx": generation_record["sequence_idx"],
        "problem": generation_record.get("problem", ""),
        "gold_answer": generation_record.get("gold_answer"),
        "difficulty": generation_record.get("difficulty"),
        "unique_id": generation_record.get("unique_id"),
        "full_output": text,
        "step_avg_confidences": step_confidences,
        "num_steps": len(step_records),
        "num_generated_tokens": len(base["response_token_ids"]),
        "finish_reason": generation_record.get("finish_reason"),
        "phase_ranges": phase_ranges,
        "boundary_token_positions": boundary_positions,
        "num_entropy_threshold_candidates": num_threshold_candidates,
        "steps": step_records,
        "confidence_signal": signal,
        "useless_token_percent": float(useless_token_percent),
    }
    if not args.no_save_token_entropies:
        prepared["token_entropies"] = [float(x) for x in entropies]
    return prepared


def build_transformer_prefix_record(base, args, signal, percent):
    """Use the saved step layout after the original (uncached) signal forward."""
    from scripts.transformer_bon.phase_structure import (
        StructureCache, build_prepared, compile_prefix_structure, open_arrays, structure_key,
    )
    record = base["record"]
    source_tokens, source_steps = open_arrays(record["_bon_source_structure"])
    offset = base["phase_token_offset"]
    entropies = base["token_entropies"]
    # The reference forward exposes reasoning-local token indices. Keep that
    # public convention while looking up ownership in the original raw map.
    if "_prefix_prepared" not in base:
        values = [0.0] * len(record["response_token_ids"])
        values[offset:offset + len(entropies)] = entropies
        entropy = {"token_entropies": values}
        directory = Path(args.output_dir) / ".phase_structure_cache"
        cache = StructureCache(directory)
        key = "hf-prefix:" + structure_key(record, entropy, "saved-response-ids")
        descriptor = cache.entries.get(key)
        if descriptor is None:
            tokens, steps, metadata = compile_prefix_structure(record, entropy)
            descriptor = cache.save(key, tokens, steps, metadata)
        if getattr(args, "phase_partition_algorithm", "original") == "adaptive":
            boundaries, candidate_count = select_multisignal_phase_boundaries(
                base["full_output"], base["token_pieces"], entropies, args,
            )
        else:
            boundaries, candidate_count = select_entropy_boundary_token_positions(
                entropies, args.entropy_threshold, args.num_segments)
        template = build_prepared(record, descriptor, [offset + p for p in boundaries],
                                  candidate_count, args)
        template["boundary_token_positions"] = boundaries
        if not args.no_save_token_entropies:
            template["token_entropies"] = list(entropies)
        base["_prefix_prepared"] = template
    template = base["_prefix_prepared"]
    prepared = dict(template, steps=[dict(step) for step in template["steps"]])
    attention = base.get("_prefix_attention", base["token_attention_scores"])
    valid = [i for i, value in enumerate(attention)
             if value is not None and math.isfinite(float(value))]
    if percent > 0 and not valid:
        raise ValueError("Attention pruning requires the original forward's attention scores")
    ranked = sorted(valid, key=lambda i: (float(attention[i]), i))
    retained = set(ranked[int(math.ceil(len(valid) * percent / 100.0)):]) if percent > 0 else None
    buckets = [[] for _ in prepared["steps"]]
    for local in range(len(entropies)):
        raw = offset + local
        owner = int(source_tokens["fallback"][raw])
        if (0 <= owner < len(buckets) and source_tokens["end"][raw] > source_tokens["start"][raw]
                and (retained is None or local in retained)):
            buckets[owner].append(local)
    saved = base.get("_saved_combos", {}).get((signal, float(percent)))
    for index, (step, indices) in enumerate(zip(prepared["steps"], buckets)):
        if saved is not None and source_steps["end"][index] <= len(record["full_output"]):
            previous = saved["steps"][index]
            if previous["step"] != step["step"]:
                raise ValueError("Saved Transformers step boundary mismatch")
            step["token_avg_confidence"] = previous["token_avg_confidence"]
            step["first_token_index"] = previous["first_token_index"]
            continue
        if signal == "entropy":
            samples = [entropies[i] for i in indices if entropies[i] is not None]
            value = float(sum(samples) / len(samples)) if samples else None
        elif signal == "prob":
            samples = [math.exp(math.log(max(float(base["token_probs"][i]), 1e-30)))
                       for i in indices if base["token_probs"][i] is not None]
            value = math.exp(sum(math.log(max(v, 1e-30)) for v in samples) / len(samples)) if samples else None
        else:
            samples = [float(base["token_logits"][i]) for i in indices if base["token_logits"][i] is not None]
            value = float(sum(samples) / len(samples)) if samples else None
        step["token_avg_confidence"] = value
        step["first_token_index"] = indices[0] if indices else None
    prepared.update(step_avg_confidences=[step["token_avg_confidence"] for step in prepared["steps"]],
                    confidence_signal=signal, useless_token_percent=float(percent))
    return prepared


def build_transformer_prepared_bundle(
    generation_record: Dict[str, Any],
    tokenizer: Any,
    model: Any,
    forward_helper: Any,
    forward_args: argparse.Namespace,
    args: argparse.Namespace,
    combos: Sequence[Tuple[str, float]],
) -> Dict[Tuple[str, float], Dict[str, Any]]:
    base = extract_transformer_signal_base(
        generation_record, tokenizer, model, forward_helper, forward_args
    )
    return {
        combo: build_transformer_prepared_record(
            base, args, combo[0], float(combo[1])
        )
        for combo in combos
    }


def transformer_forward_worker(
    dp_rank: int,
    gpu_group: str,
    args_dict: Dict[str, Any],
    assigned_keys: List[CandidateKey],
    generation_records: Dict[CandidateKey, Dict[str, Any]],
    result_queue: Any,
    combos: List[Tuple[str, float]],
) -> None:
    """One resumable Transformers-forward worker; one model per GPU group."""
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_group
        args = argparse.Namespace(**args_dict)
        tp_size = len([x for x in gpu_group.split(",") if x.strip()])
        helper = load_transformers_forward_reference()
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            args.entropy_model_path or args.model_path,
            trust_remote_code=args.trust_remote_code,
        )
        forward_args = make_transformers_forward_args(args, tp_size)
        model = helper.load_model(forward_args)
        for key in assigned_keys:
            record = generation_records[key]
            try:
                if record.get("status") != "ok":
                    raise RuntimeError(record.get("error", "Generation record is not OK"))
                bundle = build_transformer_prepared_bundle(
                    record, tokenizer, model, helper, forward_args, args, combos
                )
            except Exception:
                error = traceback.format_exc()
                bundle = {}
                for combo in combos:
                    prepared = build_prepared_error(record, error)
                    prepared["confidence_signal"] = combo[0]
                    prepared["useless_token_percent"] = float(combo[1])
                    bundle[combo] = prepared
            result_queue.put(("rollout", dp_rank, key, bundle))
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except BaseException:
        result_queue.put(("worker_error", dp_rank, traceback.format_exc()))
    finally:
        result_queue.put(("worker_done", dp_rank, gpu_group))


def resolve_transformer_gpu_groups(args: argparse.Namespace) -> List[str]:
    groups = parse_gpu_groups(args.gpus, args.tensor_parallel_size)
    if groups:
        return groups
    visible = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
    if args.tensor_parallel_size > 1:
        if len(visible) >= args.tensor_parallel_size:
            return [",".join(visible[:args.tensor_parallel_size])]
        return [",".join(str(i) for i in range(args.tensor_parallel_size))]
    return [visible[0] if visible else "0"]


def run_transformers_signal_preparation(
    args: argparse.Namespace,
    generation_records: Dict[CandidateKey, Dict[str, Any]],
    prepared_temp_paths: Dict[Tuple[str, float], str],
    prepared_records_by_combo: Dict[Tuple[str, float], Dict[CandidateKey, Dict[str, Any]]],
) -> None:
    """Compute all signal/percentage files from existing rollout text."""
    combos = [
        (signal, float(percent))
        for signal in STEP_SIGNAL_CHOICES
        for percent in prepared_percentages(args)
    ]
    pending_keys = [
        key for key in sorted(generation_records)
        if any(key not in prepared_records_by_combo[combo] for combo in combos)
    ]
    if not pending_keys:
        print("[resume] Transformers signal stage complete; skip model forward.")
        return
    groups = resolve_transformer_gpu_groups(args)
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue(maxsize=max(4, len(groups) * 2))
    shards = [[] for _ in groups]
    for index, key in enumerate(pending_keys):
        shards[index % len(groups)].append(key)
    processes = []
    args_dict = vars(args).copy()
    for dp_rank, (group, shard) in enumerate(zip(groups, shards)):
        if not shard:
            continue
        process = ctx.Process(
            target=transformer_forward_worker,
            args=(
                dp_rank,
                group,
                args_dict,
                shard,
                {key: generation_records[key] for key in shard},
                result_queue,
                combos,
            ),
        )
        process.start()
        processes.append((dp_rank, process))

    finished: Set[int] = set()
    errors: List[str] = []
    with tqdm(total=len(pending_keys), desc="Transformers signals and entropy phases", unit="rollout") as progress:
        while len(finished) < len(processes):
            try:
                message = result_queue.get(timeout=1.0)
            except queue.Empty:
                if all(not process.is_alive() for _, process in processes):
                    break
                continue
            kind, dp_rank, *payload = message
            if kind == "rollout":
                key, bundle = payload
                for combo, prepared in bundle.items():
                    if key not in prepared_records_by_combo[combo]:
                        append_jsonl(prepared_temp_paths[combo], prepared)
                        prepared_records_by_combo[combo][key] = prepared
                progress.update(1)
            elif kind == "worker_error":
                errors.append(f"Transformers worker {dp_rank} failed:\n{payload[0]}")
            elif kind == "worker_done":
                finished.add(int(dp_rank))

    for _, process in processes:
        process.join()
    abnormal = [dp_rank for dp_rank, process in processes if process.exitcode != 0]
    if abnormal:
        errors.append(f"Transformers workers exited abnormally: {abnormal}")
    missing = [
        key for key in pending_keys
        if any(key not in prepared_records_by_combo[combo] for combo in combos)
    ]
    if missing:
        errors.append(f"Transformers stage missing rollouts: {missing[:20]}")
    if errors:
        raise RuntimeError(
            "Transformers signal stage failed; completed rollouts remain resumable.\n"
            + "\n".join(errors)
        )


def prepare_record_in_background(
    generation_record: Dict[str, Any],
    tokenizer: Any,
    args: argparse.Namespace,
    signal: str,
    useless_token_percent: float,
) -> Dict[str, Any]:
    """
    在 rank 0 的 CPU 线程中完成 tokenizer/phase 构造。

    entropy 的数值计算仍在 TP 主线程中执行；这里只是把原来会阻塞下一次
    GPU forward 的 CPU 后处理移到后台线程。最终记录内容与同步版本完全一致。
    """
    return build_prepared_record_or_error(
        generation_record,
        tokenizer,
        args,
        signal,
        useless_token_percent,
    )


def run_vllm_signal_preparation(
    args: argparse.Namespace,
    generation_records: Dict[CandidateKey, Dict[str, Any]],
    prepared_temp_paths: Dict[Tuple[str, float], str],
    prepared_records_by_combo: Dict[Tuple[str, float], Dict[CandidateKey, Dict[str, Any]]],
) -> None:
    """Build step signals/phases from the GPU-side vLLM trace.

    No second model is loaded here: generation already returned one sampled
    logprob and one exact full-vocabulary entropy per token.  CPU work is only
    tokenizer alignment and phase bookkeeping, so the stage is cheap, bounded
    and resumable at one rollout granularity.
    """
    tokenizer = load_tokenizer_without_vllm(args)
    expected = sorted(generation_records)
    percentages = prepared_percentages(args)
    total = len(expected) * len(STEP_SIGNAL_CHOICES) * len(percentages)
    with tqdm(total=total, desc="Step signals and entropy phases") as progress:
        for signal in STEP_SIGNAL_CHOICES:
            for percent in percentages:
                combo = (signal, float(percent))
                records = prepared_records_by_combo[combo]
                pending_keys = [key for key in expected if key not in records]
                for key in pending_keys:
                    generation_record = generation_records[key]
                    prepared = build_prepared_record_or_error(
                        generation_record,
                        tokenizer,
                        args,
                        signal,
                        float(percent),
                    )
                    append_jsonl(prepared_temp_paths[combo], prepared)
                    records[key] = prepared
                    progress.update(1)
                # Existing records also count toward the completed stage, but
                # are intentionally not re-written during resume.
                progress.update(len(expected) - len(pending_keys))


def resume_multisignal_budget(args, generations, paths, by_combo, directory, direct_mode):
    """Repartition saved prefixes without another signal-model forward.

    Complete-step means and the original global attention pruning mask remain
    fixed. Only the cut step is reduced again, in its original token order.
    Legacy Transformers means alone cannot recover a partial-step mean.
    """
    from importlib import import_module
    from scripts.transformer_bon.phase_structure import (
        StructureCache, build_prepared, compile_prefix_structure, open_arrays,
        select_cached, structure_key, tokenizer_identity,
    )
    budget = import_module("scripts.3_best_of_n_via_phases_scores")
    selected = (args.transformer_signal, float(args.transformer_useless_token_percent))
    selected_rows = by_combo[selected]
    cache = None
    changed = set()
    entropy_indexes = None

    def has_entropy(key, longer_than=None):
        nonlocal entropy_indexes
        if entropy_indexes is None:
            from scripts.transformer_bon.entropy_index import EntropyIndex
            entropy_indexes = [EntropyIndex(str(path), candidate_key)
                               for name in (".bon_token_entropies.jsonl", ".token_entropies.jsonl")
                               if (path := Path(directory) / name).exists()]
        return any(key in index and (longer_than is None
                   or len(index[key].get("response_token_ids", [])) > longer_than)
                   for index in entropy_indexes)

    for key in sorted(generations):
        original = generations[key]
        size = len(original.get("response_token_ids", []))
        if size <= args.max_tokens:
            # Preserve the original path for every untruncated rollout.
            for combo, rows in by_combo.items():
                if key in rows and rows[key].get("num_generated_tokens", 0) > args.max_tokens:
                    raise ValueError(f"Long signal cache {key} requires its original generation tokens")
            if key not in selected_rows and has_entropy(key, args.max_tokens):
                raise ValueError(
                    f"Long entropy cache {key} lacks the aligned logit/probability/attention "
                    "signals required by this runner; refusing an extra forward"
                )
            continue
        saved = {combo: rows.get(key) for combo, rows in by_combo.items()}
        # One source map is shared by all signals and pruning percentages.
        budget.normalize_resume_budget(sys.modules[__name__], args, generations,
                                       selected_rows, set(), directory, [key])
        record = generations[key]
        if "_bon_source_structure" not in record:
            # The selected prepared prefix is already complete. Preserve the
            # original rule that unselected combinations need no preparation.
            continue
        native_trace = not direct_mode and generation_records_have_vllm_signals({key: original})
        if not native_trace:
            base = load_transformer_signal_prefix(record, args)
            if base is not None:
                base["_saved_combos"] = saved
                for combo, rows in by_combo.items():
                    rows[key] = build_transformer_prefix_record(base, args, *combo)
                    changed.add(combo)
                continue
            if not any(saved.values()):
                # Generation-only resumes still perform their original signal
                # and entropy forward, now with saved response IDs. An existing
                # entropy cache must never silently cause a repeated forward.
                if not has_entropy(key):
                    continue
            # When only answer text after the reasoning region is cut, no
            # scored step or entropy boundary changes. Legacy HF caches can
            # safely be reused in that case, including their local indices.
            source_tokens, source_steps = open_arrays(record["_bon_source_structure"])
            for combo, rows in by_combo.items():
                old = saved[combo]
                if (old is not None and old.get("full_output") == record["full_output"]
                        and old.get("num_generated_tokens") == args.max_tokens):
                    rows[key] = old
                    continue
                chars = len(record["full_output"])
                count = int(np.searchsorted(source_steps["start"], chars, side="left"))
                phase_end = old.get("phase_ranges", [[0, 0]])[-1][1] if old and old.get("phase_ranges") else 0
                can_reuse = (old is not None and old.get("full_output") == original.get("full_output")
                             and old.get("num_generated_tokens") == size
                             and count > phase_end > 0
                             and len(old.get("token_entropies", [])) <= args.max_tokens)
                kept = [dict(step) for step in old["steps"][:count]] if can_reuse else []
                if can_reuse and source_steps["end"][count - 1] > chars:
                    can_reuse = kept[-1].get("token_avg_confidence") is None
                    kept[-1]["step"] = record["full_output"][int(source_steps["start"][count - 1]):].rstrip()
                    if not kept[-1]["step"]:
                        kept.pop()
                if not can_reuse:
                    # Unselected combinations are not prerequisites for the
                    # selected transformer input, as in the original runner.
                    rows.pop(key, None)
                    if combo == selected:
                        raise ValueError(
                            f"Cannot exactly truncate Transformers signal cache {key}: "
                            "per-token logits/probabilities/attention were not saved; "
                            "refusing an extra forward or response re-tokenization"
                        )
                    continue
                result = dict(old, full_output=record["full_output"], steps=kept,
                              num_steps=len(kept), num_generated_tokens=args.max_tokens,
                              finish_reason="length",
                              step_avg_confidences=[step["token_avg_confidence"] for step in kept])
                rows[key] = result
                changed.add(combo)
            continue

        if cache is None:
            cache = StructureCache(Path(directory) / ".phase_structure_cache")
            tokenizer_key = tokenizer_identity(args)
        entropy = {"token_entropies": record["token_entropies"]}
        identity = "multi-prefix:" + structure_key(record, entropy, tokenizer_key)
        descriptor = cache.entries.get(identity)
        if descriptor is None:
            tokens, steps, metadata = compile_prefix_structure(record, entropy)
            descriptor = cache.save(identity, tokens, steps, metadata)
        boundaries, candidate_count = select_cached(descriptor, args)
        common = build_prepared(record, descriptor, boundaries, candidate_count, args)
        old_tokens, old_steps = open_arrays(record["_bon_source_structure"])
        owners = old_tokens["fallback"]
        buckets = [[] for _ in old_steps]
        for position, owner in enumerate(owners):
            if owner >= 0 and old_tokens["end"][position] > old_tokens["start"][position]:
                buckets[int(owner)].append(position)
        attention = original.get("token_attention_scores")
        masks = {}
        for combo, rows in by_combo.items():
            signal, percent = combo
            old = saved[combo]
            if (old is not None and old.get("num_generated_tokens") == args.max_tokens
                    and old.get("full_output") == record["full_output"]):
                rows[key] = old
                continue
            if percent not in masks:
                if percent <= 0:
                    masks[percent] = None
                else:
                    valid = [i for i, value in enumerate(attention or [])
                             if value is not None and math.isfinite(float(value))]
                    if not valid:
                        raise ValueError("Cannot truncate pruned signals without saved original attention scores")
                    ranked = sorted(valid, key=lambda i: (float(attention[i]), i))
                    masks[percent] = set(ranked[int(math.ceil(len(valid) * percent / 100.0)):])
            retained = masks[percent]
            same_source = (old is not None and old.get("num_generated_tokens") == size
                           and old.get("full_output") == original.get("full_output"))
            steps = []
            for index, template in enumerate(common["steps"]):
                step = dict(template)
                complete = int(old_steps["end"][index]) <= len(record["full_output"])
                if same_source and complete:
                    previous = old["steps"][index]
                    if previous["step"] != step["step"]:
                        raise ValueError(f"Saved signal step boundary mismatch for {key}")
                    step["token_avg_confidence"] = previous["token_avg_confidence"]
                    step["first_token_index"] = previous["first_token_index"]
                else:
                    indices = [i for i in buckets[index]
                               if (complete or i < args.max_tokens)
                               and (retained is None or i in retained)]
                    if signal == "entropy":
                        values = [original["token_entropies"][i] for i in indices
                                  if original["token_entropies"][i] is not None]
                        value = float(sum(values) / len(values)) if values else None
                    elif signal == "prob":
                        values = [math.exp(float(original["token_logprobs"][i])) for i in indices
                                  if original["token_logprobs"][i] is not None]
                        value = math.exp(sum(math.log(max(v, 1e-30)) for v in values) / len(values)) if values else None
                    else:
                        logits = original.get("token_logits", original["token_logprobs"])
                        values = [float(logits[i]) for i in indices if logits[i] is not None]
                        value = float(sum(values) / len(values)) if values else None
                    step["token_avg_confidence"] = value
                    step["first_token_index"] = indices[0] if indices else None
                steps.append(step)
            rows[key] = dict(common, steps=steps,
                             step_avg_confidences=[step["token_avg_confidence"] for step in steps],
                             confidence_signal=signal, useless_token_percent=float(percent))
            changed.add(combo)
    # Compact once per changed combination, never once per rollout. A second
    # resume therefore neither grows these JSONL files nor repeats truncation.
    for combo in changed:
        rows = by_combo[combo]
        atomic_rewrite_jsonl(paths[combo], (rows[key] for key in sorted(rows)))


def read_selected_generation_records(
    path: str,
    keys: Sequence[CandidateKey],
) -> Dict[CandidateKey, Dict[str, Any]]:
    selected = set(keys)
    records: Dict[CandidateKey, Dict[str, Any]] = {}
    for outer in iter_jsonl(path):
        record = outer.get("record", outer)
        if not isinstance(record, dict):
            raise ValueError(f"Invalid generation record wrapper in {path}")
        key = candidate_key(record)
        if key in selected:
            records[key] = record
    missing = [key for key in keys if key not in records]
    if missing:
        raise RuntimeError(f"Missing generation records: {missing[:20]}")
    return records


def entropy_tp_worker(
    dp_rank: int,
    tp_rank: int,
    gpu_group: str,
    args: argparse.Namespace,
    assigned_keys: List[CandidateKey],
    generation_temp_path: str,
    result_queue: Any,
) -> None:
    entropy_model = None
    distributed_initialized = False
    preparation_executor: Optional[ThreadPoolExecutor] = None
    preparation_futures: List[Future] = []
    try:
        import torch.distributed as dist

        torch.cuda.set_device(tp_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
        distributed_initialized = True
        generation_records = read_selected_generation_records(
            generation_temp_path, assigned_keys
        )
        need_model = any(
            generation_records[key].get("status") == "ok" for key in assigned_keys
        )
        if need_model:
            entropy_model = (
                load_entropy_model_single_gpu(args)
                if args.tensor_parallel_size == 1
                else load_entropy_model_tensor_parallel(args)
        )
        tokenizer = load_tokenizer_without_vllm(args) if tp_rank == 0 else None
        if tp_rank == 0:
            # rank 0 的 tokenizer 对齐和 phase 构造全部是 CPU 工作；放到后台
            # 线程后，TP 主循环不必等待这些工作完成才进入下一个候选。
            preparation_executor = ThreadPoolExecutor(max_workers=1)

        def emit_ready_preparations(
            block: bool,
            max_items: Optional[int] = None,
        ) -> None:
            """由 rank 0 主线程按顺序把已完成的 CPU 结果送入进程队列。"""
            if tp_rank != 0:
                return
            emitted = 0
            while preparation_futures and (
                max_items is None or emitted < max_items
            ):
                future = preparation_futures[0]
                if not block and not future.done():
                    break
                preparation_futures.pop(0)
                result_queue.put(("record", dp_rank, future.result()))
                emitted += 1

        for key in assigned_keys:
            generation_record = generation_records[key]
            if generation_record.get("status") != "ok":
                if tp_rank == 0:
                    result_queue.put((
                        "record",
                        dp_rank,
                        build_prepared_error(
                            generation_record,
                            generation_record.get("error", "Unknown generation error"),
                        ),
                    ))
                dist.barrier()
                continue

            local_error: Optional[str] = None
            entropies: Optional[List[float]] = None
            try:
                if entropy_model is None:
                    raise RuntimeError("Entropy model was not loaded")
                entropies = compute_response_token_entropies_exact(
                    model=entropy_model,
                    prompt_token_ids=[int(v) for v in generation_record["prompt_token_ids"]],
                    response_token_ids=[int(v) for v in generation_record["response_token_ids"]],
                    chunk_size=args.entropy_chunk_size,
                )
            except Exception:
                local_error = traceback.format_exc()

            gathered: List[Optional[str]] = [None] * args.tensor_parallel_size
            dist.all_gather_object(gathered, local_error)
            first_error = next((value for value in gathered if value is not None), None)
            if tp_rank == 0:
                if first_error is not None:
                    prepared = build_prepared_error(generation_record, first_error)
                    result_queue.put(("record", dp_rank, prepared))
                elif tokenizer is None or entropies is None:
                    prepared = build_prepared_error(
                        generation_record,
                        "Rank 0 lacks tokenizer or entropy values",
                    )
                    result_queue.put(("record", dp_rank, prepared))
                else:
                    if preparation_executor is None:
                        raise RuntimeError("Preparation executor was not initialized")
                    preparation_futures.append(
                        preparation_executor.submit(
                            prepare_record_in_background,
                            generation_record,
                            tokenizer,
                            entropies,
                            args,
                        )
                    )
                    # Bound the amount of CPU-side work and response data kept
                    # behind the GPU loop.  This still overlaps preparation,
                    # but avoids an unbounded executor queue when tokenizer
                    # alignment is slower than entropy forward.
                    if len(preparation_futures) >= 4:
                        emit_ready_preparations(block=True, max_items=1)
                    else:
                        emit_ready_preparations(block=False)
            dist.barrier()
        emit_ready_preparations(block=True)
    except BaseException:
        result_queue.put((
            "worker_error",
            dp_rank,
            f"TP rank {tp_rank} on GPUs {gpu_group} failed:\n{traceback.format_exc()}",
        ))
    finally:
        for future in preparation_futures:
            try:
                result_queue.put(("record", dp_rank, future.result()))
            except Exception:
                pass
        if preparation_executor is not None:
            try:
                preparation_executor.shutdown(wait=True)
            except Exception:
                pass
        if entropy_model is not None:
            del entropy_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if distributed_initialized:
            try:
                import torch.distributed as dist
                dist.destroy_process_group()
            except Exception:
                pass
        result_queue.put(("worker_done", dp_rank, (tp_rank, gpu_group)))


def run_data_parallel_entropy(
    args: argparse.Namespace,
    pending_keys: List[CandidateKey],
    gpu_groups: List[str],
    generation_temp_path: str,
    prepared_temp_path: str,
    prepared_records: Dict[CandidateKey, Dict[str, Any]],
) -> None:
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue(
        maxsize=max(8, len(gpu_groups) * args.tensor_parallel_size * 2)
    )
    shards: List[List[CandidateKey]] = [[] for _ in gpu_groups]
    for position, key in enumerate(pending_keys):
        shards[position % len(gpu_groups)].append(key)

    processes: List[Tuple[int, int, Any]] = []
    env_keys = [
        "CUDA_VISIBLE_DEVICES", "MASTER_ADDR", "MASTER_PORT",
        "RANK", "WORLD_SIZE", "LOCAL_RANK",
    ]
    old_env = {key: os.environ.get(key) for key in env_keys}
    try:
        for dp_rank, (gpu_group, shard) in enumerate(zip(gpu_groups, shards)):
            master_port = find_free_tcp_port()
            for tp_rank in range(args.tensor_parallel_size):
                os.environ["CUDA_VISIBLE_DEVICES"] = gpu_group
                os.environ["MASTER_ADDR"] = "127.0.0.1"
                os.environ["MASTER_PORT"] = str(master_port)
                os.environ["RANK"] = str(tp_rank)
                os.environ["WORLD_SIZE"] = str(args.tensor_parallel_size)
                os.environ["LOCAL_RANK"] = str(tp_rank)
                process = ctx.Process(
                    target=entropy_tp_worker,
                    args=(
                        dp_rank, tp_rank, gpu_group, args, shard,
                        generation_temp_path, result_queue,
                    ),
                )
                process.start()
                processes.append((dp_rank, tp_rank, process))
    finally:
        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    finished: Set[Tuple[int, int]] = set()
    errors: List[str] = []
    with tqdm(total=len(pending_keys), desc="Exact entropy and phases") as progress:
        while len(finished) < len(processes):
            try:
                message_type, dp_rank, payload = result_queue.get(timeout=1.0)
            except queue.Empty:
                if all(not process.is_alive() for _, _, process in processes):
                    break
                continue
            if message_type == "record":
                append_jsonl(prepared_temp_path, payload)
                prepared_records[candidate_key(payload)] = payload
                progress.update(1)
            elif message_type == "worker_error":
                errors.append(str(payload))
                for _, _, process in processes:
                    if process.is_alive():
                        process.terminate()
                break
            elif message_type == "worker_done":
                tp_rank, _ = payload
                finished.add((int(dp_rank), int(tp_rank)))

    for _, _, process in processes:
        process.join()
    abnormal = [
        (dp_rank, tp_rank)
        for dp_rank, tp_rank, process in processes
        if process.exitcode != 0
    ]
    if abnormal:
        errors.append(f"Entropy workers exited abnormally: {abnormal}")
    missing = [key for key in pending_keys if key not in prepared_records]
    if missing:
        errors.append(f"Entropy stage missing results: {missing[:20]}")
    if errors:
        raise RuntimeError(
            "DP+TP entropy stage failed; completed candidates remain resumable.\n"
            + "\n".join(errors)
        )


def run_single_process_entropy(
    args: argparse.Namespace,
    pending_keys: List[CandidateKey],
    generation_records: Dict[CandidateKey, Dict[str, Any]],
    prepared_temp_path: str,
    prepared_records: Dict[CandidateKey, Dict[str, Any]],
) -> None:
    tokenizer = load_tokenizer_without_vllm(args)
    need_model = any(
        generation_records[key].get("status") == "ok" for key in pending_keys
    )
    entropy_model = load_entropy_model(args) if need_model else None
    preparation_executor = ThreadPoolExecutor(max_workers=1)
    pending_preparations: List[Tuple[CandidateKey, Future]] = []

    def flush_oldest_preparation() -> None:
        key, future = pending_preparations.pop(0)
        prepared = future.result()
        append_jsonl(prepared_temp_path, prepared)
        prepared_records[key] = prepared

    try:
        with tqdm(total=len(pending_keys), desc="Exact entropy and phases") as progress:
            for key in pending_keys:
                record = generation_records[key]
                if record.get("status") != "ok":
                    future = preparation_executor.submit(
                        build_prepared_error,
                        record,
                        record.get("error", "Unknown generation error"),
                    )
                else:
                    try:
                        if entropy_model is None:
                            raise RuntimeError("Entropy model was not loaded")
                        entropies = compute_response_token_entropies_exact(
                            model=entropy_model,
                            prompt_token_ids=[int(v) for v in record["prompt_token_ids"]],
                            response_token_ids=[int(v) for v in record["response_token_ids"]],
                            chunk_size=args.entropy_chunk_size,
                        )
                        future = preparation_executor.submit(
                            build_prepared_record_or_error,
                            record,
                            tokenizer,
                            entropies,
                            args,
                        )
                    except Exception:
                        future = preparation_executor.submit(
                            build_prepared_error,
                            record,
                            traceback.format_exc(),
                        )

                pending_preparations.append((key, future))

                # Allow several CPU preparations to overlap with GPU entropy
                # forwards.  The fixed depth is internal and does not change
                # any command-line parameter or output format.
                if len(pending_preparations) >= 4:
                    flush_oldest_preparation()
                    progress.update(1)

            while pending_preparations:
                flush_oldest_preparation()
                progress.update(1)
    finally:
        preparation_executor.shutdown(wait=True)
        if entropy_model is not None:
            del entropy_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


# ============================================================
# Value-model feature construction and phase scoring
# ============================================================


def build_value_features(
    prepared: Dict[str, Any],
    transformer_type: str = "bidirectional",
) -> np.ndarray:
    all_steps = prepared.get("steps", [])
    if not isinstance(all_steps, list) or not all_steps:
        raise ValueError("Candidate has no steps")

    # The generated answer may continue after </think>.  In older vLLM
    # generation files, logprobs were available for the reasoning prefix but
    # not for those post-think answer tokens.  Phase ranges already stop at
    # the </think> step, so a trailing run of missing confidences must not make
    # the otherwise valid reasoning trajectory unscorable.  Only trim a
    # suffix; an invalid value followed by another finite value indicates an
    # actual token/step alignment bug and remains an error.
    raw_confidences = [
        safe_float(step.get("token_avg_confidence"), default=np.nan)
        for step in all_steps
    ]
    finite_mask = np.asarray([np.isfinite(value) for value in raw_confidences])
    if not bool(finite_mask.any()):
        raise ValueError("Missing or invalid token_avg_confidence")
    first_invalid = next(
        (index for index, is_finite in enumerate(finite_mask) if not is_finite),
        len(raw_confidences),
    )
    if first_invalid < len(raw_confidences) and bool(finite_mask[first_invalid:].any()):
        raise ValueError(
            "Missing or invalid token_avg_confidence inside the scored prefix"
        )
    steps = all_steps[:first_invalid]
    confidences: List[float] = []
    for step in steps:
        confidence = safe_float(step.get("token_avg_confidence"), default=np.nan)
        if not np.isfinite(confidence):
            raise ValueError("Missing or invalid token_avg_confidence")
        confidences.append(float(confidence))

    starts, ends = compute_step_start_end_positions(steps)
    if not starts or not ends:
        raise ValueError("Missing or invalid first_token_index")
    final_end_position = max(ends[-1], 1)

    x_list: List[List[float]] = []
    for step_idx, confidence in enumerate(confidences):
        local_std, local_slope = compute_local_std_and_slope(
            confidences,
            step_idx,
            transformer_type=transformer_type,
        )
        normalized_position = float(ends[step_idx] / final_end_position)
        normalized_position = max(0.0, min(1.0, normalized_position))
        x_list.append([
            confidence,
            local_std,
            local_slope,
            normalized_position,
        ])
    return np.asarray(x_list, dtype=np.float32)


def import_grade_answer_verl(project_root: Optional[str]):
    try:
        from deepscaler.rewards.math_utils.utils import grade_answer_verl
        return grade_answer_verl
    except Exception as first_error:
        if project_root:
            expanded = os.path.abspath(os.path.expanduser(project_root))
            if expanded not in sys.path:
                sys.path.insert(0, expanded)
        try:
            from deepscaler.rewards.math_utils.utils import grade_answer_verl
            return grade_answer_verl
        except Exception as second_error:
            raise ImportError(
                "Could not import deepscaler.rewards.math_utils.utils.grade_answer_verl. "
                "Pass --project_root pointing to the repository that contains deepscaler.\n"
                f"Initial error: {first_error!r}\nRetry error: {second_error!r}"
            ) from second_error


def get_solution_after_think(full_output: Any) -> str:
    if full_output is None:
        return ""
    text = str(full_output)
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return text.strip()


def aggregate_phase_scores(phase_scores: Sequence[float]) -> Dict[str, float]:
    if not phase_scores:
        raise ValueError("No phase scores to aggregate")
    values = np.asarray(phase_scores, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("Non-finite phase score")
    clipped = np.clip(values, 1e-12, 1.0)
    return {
        "product_score": float(np.exp(np.log(clipped).sum())),
        "min_score": float(values.min()),
        "mean_score": float(values.mean()),
        "last_score": float(values[-1]),
    }


def attach_phase_scores_to_steps(
    steps: List[Dict[str, Any]],
    phase_ranges: Sequence[Sequence[int]],
    all_step_predictions: Sequence[float],
) -> Tuple[List[float], Dict[str, float]]:
    phase_scores: List[float] = []
    for phase_index, phase_range in enumerate(phase_ranges):
        if len(phase_range) != 2:
            raise ValueError(f"Invalid phase range: {phase_range}")
        start_step, end_step = int(phase_range[0]), int(phase_range[1])
        if not (1 <= start_step <= end_step <= len(steps)):
            raise ValueError(
                f"Phase range {phase_range} outside 1..{len(steps)}"
            )
        phase_score = float(all_step_predictions[end_step - 1])
        phase_scores.append(phase_score)
        cumulative = aggregate_phase_scores(phase_scores)
        end_record = steps[end_step - 1]
        end_record["phase_index"] = int(phase_index)
        end_record["phase_quality_score"] = phase_score
        end_record["phase_product_score"] = cumulative["product_score"]
        end_record["phase_min_score"] = cumulative["min_score"]
        end_record["phase_mean_score"] = cumulative["mean_score"]
        end_record["phase_last_score"] = cumulative["last_score"]
    return phase_scores, aggregate_phase_scores(phase_scores)


def make_final_error_records(
    prepared: Dict[str, Any],
    error: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    common = {
        "sample_idx": prepared["sample_idx"],
        "sequence_idx": prepared["sequence_idx"],
        "problem": prepared["problem"],
        "gold_answer": prepared.get("gold_answer"),
        "difficulty": prepared.get("difficulty"),
        "unique_id": prepared.get("unique_id"),
        "error": error,
        "is_correct": False,
        "valid_for_selection": False,
        "confidence_signal": prepared.get("confidence_signal"),
        "useless_token_percent": prepared.get("useless_token_percent"),
    }
    summary = {
        **common,
        "full_output": prepared.get("full_output"),
        "step_avg_confidences": prepared.get("step_avg_confidences", []),
        "num_steps": prepared.get("num_steps", 0),
        "num_generated_tokens": prepared.get("num_generated_tokens", 0),
        "finish_reason": prepared.get("finish_reason"),
        "phase_ranges": prepared.get("phase_ranges", []),
        "phase_scores": [],
        "product_score": None,
        "min_score": None,
        "mean_score": None,
        "last_score": None,
    }
    if "token_entropies" in prepared:
        summary["token_entropies"] = prepared["token_entropies"]
    steps = {
        **common,
        "steps": prepared.get("steps", []),
    }
    return summary, steps


def load_value_components(args: argparse.Namespace):
    groups = parse_value_devices(args.value_device)
    if groups:
        return load_parallel_value_components(sys.modules[__name__], args, groups)
    checkpoint_path = Path(args.checkpoint_path).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if args.training_metrics_json is None:
        metrics_path = infer_training_metrics_path(checkpoint_path)
    else:
        metrics_path = Path(args.training_metrics_json).expanduser().resolve()
    source_metrics = load_json(metrics_path)
    transformer_type = resolve_transformer_type(args.transformer_type, source_metrics)
    normalization_metadata, fold_index, normalization_source = select_normalization_metadata(
        source_metrics, checkpoint_path, args.fold_index
    )
    normalizer = FeatureNormalizer.from_dict(normalization_metadata)
    device = resolve_device(args.value_device)
    model, model_config = build_model_from_metadata(
        source_metrics, transformer_type, device
    )
    state_dict = load_checkpoint_state_dict(checkpoint_path, device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    print(f"[INFO] Value checkpoint: {checkpoint_path}")
    print(f"[INFO] Value metadata: {metrics_path}")
    print(f"[INFO] Transformer type: {transformer_type}")
    print(f"[INFO] Normalization source: {normalization_source}")
    print(f"[INFO] Value checkpoint load device: {device}")
    print(f"[INFO] Trainable parameters: {count_parameters(model)}")
    return model, normalizer, device, {
        "checkpoint_path": str(checkpoint_path),
        "training_metrics_json": str(metrics_path),
        "transformer_type": transformer_type,
        "fold_index": fold_index,
        "normalization_source": normalization_source,
        "model_config": model_config,
    }


def score_prepared_candidates(
    args: argparse.Namespace,
    pending_keys: List[CandidateKey],
    prepared_records: Dict[CandidateKey, Dict[str, Any]],
    summary_path: str,
    steps_path: str,
    completed_final: Set[CandidateKey],
) -> None:
    grade_answer_verl = import_grade_answer_verl(args.project_root)

    feature_transformer_type = args.transformer_type
    if feature_transformer_type == "auto":
        checkpoint_path = Path(args.checkpoint_path).expanduser().resolve()
        if args.training_metrics_json is None:
            metrics_path = infer_training_metrics_path(checkpoint_path)
        else:
            metrics_path = Path(args.training_metrics_json).expanduser().resolve()
        feature_transformer_type = resolve_transformer_type(
            "auto",
            load_json(metrics_path),
        )

    error_keys: List[CandidateKey] = []
    valid_items: List[Tuple[CandidateKey, np.ndarray]] = []
    validation_errors: Dict[CandidateKey, str] = {}
    for key in pending_keys:
        prepared = prepared_records[key]
        if prepared.get("status") != "ok":
            error_keys.append(key)
            validation_errors[key] = prepared.get("error", "Preparation error")
            continue
        try:
            x = build_value_features(
                prepared,
                transformer_type=feature_transformer_type,
            )
            if not prepared.get("phase_ranges"):
                raise ValueError("No phase ranges")
            valid_items.append((key, x))
        except Exception:
            error_keys.append(key)
            validation_errors[key] = traceback.format_exc()

    for key in error_keys:
        summary, steps = make_final_error_records(
            prepared_records[key], validation_errors[key]
        )
        append_jsonl(summary_path, summary)
        append_jsonl(steps_path, steps)
        completed_final.add(key)

    if not valid_items:
        return

    model, normalizer, device, _ = load_value_components(args)
    scoring_start = time.perf_counter()
    forward_seconds = grading_seconds = write_seconds = 0.0
    try:
        if isinstance(model, ParallelValueModel):
            scoring_devices = tuple(
                tuple(str(shard["qkv"].device) for shard in replica.layers[0]["shards"])
                for replica in model.replicas
            )
        else:
            scoring_devices = ((str(device),),)
        print(f"[INFO] Value scoring devices (actual weights): {scoring_devices}")
        # Keep the existing per-GPU batch limit while filling every DP replica.
        dp_size = len(model.replicas) if isinstance(model, ParallelValueModel) else 1
        batch_size = args.scoring_batch_size * dp_size
        input_device = getattr(model, "input_device", device)
        for batch_start in tqdm(
            range(0, len(valid_items), batch_size),
            desc="Scoring confidence trajectories",
        ):
            batch_items = valid_items[
                batch_start:batch_start + batch_size
            ]
            arrays = [normalizer.transform_one(item[1]) for item in batch_items]
            # Bucket only this bounded window, then restore original output order.
            order = sorted(range(len(arrays)), key=lambda i: arrays[i].shape[0])
            max_len = max(array.shape[0] for array in arrays)
            feature_dim = arrays[0].shape[1]
            x_tensor = torch.zeros(
                len(arrays), max_len, feature_dim, dtype=torch.float32
            )
            attention_mask = torch.zeros(
                len(arrays), max_len, dtype=torch.bool
            )
            lengths = [array.shape[0] for array in arrays]
            for index, source_index in enumerate(order):
                array = arrays[source_index]
                length = array.shape[0]
                x_tensor[index, :length] = torch.from_numpy(array)
                attention_mask[index, :length] = True

            forward_start = time.perf_counter()
            with torch.inference_mode():
                predictions = model(
                    x_tensor.to(input_device),
                    attention_mask=attention_mask.to(input_device),
                ).detach().cpu().numpy()
            # .cpu() above waits for forward/results; no extra CUDA sync needed.
            forward_seconds += time.perf_counter() - forward_start
            predictions = predictions[np.argsort(order)]

            for batch_index, ((key, _), length) in enumerate(zip(batch_items, lengths)):
                prepared = prepared_records[key]
                try:
                    steps_list = copy.deepcopy(prepared["steps"])
                    all_step_predictions = [
                        float(value) for value in predictions[batch_index, :length]
                    ]
                    for step, prediction in zip(steps_list, all_step_predictions):
                        step["trajectory_model_step_score"] = prediction
                    phase_scores, final_scores = attach_phase_scores_to_steps(
                        steps=steps_list,
                        phase_ranges=prepared["phase_ranges"],
                        all_step_predictions=all_step_predictions,
                    )
                    solution = get_solution_after_think(prepared.get("full_output"))
                    grade_error = None
                    grading_start = time.perf_counter()
                    try:
                        is_correct = bool(
                            grade_answer_verl(solution, prepared.get("gold_answer"))
                        )
                    except Exception:
                        is_correct = False
                        grade_error = traceback.format_exc()
                    grading_seconds += time.perf_counter() - grading_start

                    common = {
                        "sample_idx": prepared["sample_idx"],
                        "sequence_idx": prepared["sequence_idx"],
                        "problem": prepared["problem"],
                        "gold_answer": prepared.get("gold_answer"),
                        "difficulty": prepared.get("difficulty"),
                        "unique_id": prepared.get("unique_id"),
                        "is_correct": is_correct,
                        "valid_for_selection": True,
                        "confidence_signal": prepared.get("confidence_signal"),
                        "useless_token_percent": prepared.get("useless_token_percent"),
                    }
                    summary = {
                        **common,
                        "full_output": prepared.get("full_output"),
                        "step_avg_confidences": prepared["step_avg_confidences"],
                        "num_steps": prepared["num_steps"],
                        "num_generated_tokens": prepared["num_generated_tokens"],
                        "finish_reason": prepared.get("finish_reason"),
                        "phase_ranges": prepared["phase_ranges"],
                        "phase_scores": phase_scores,
                        **final_scores,
                    }
                    if "token_entropies" in prepared:
                        summary["token_entropies"] = prepared["token_entropies"]
                    if grade_error is not None:
                        summary["grade_error"] = grade_error

                    steps_record = {
                        **common,
                        "steps": steps_list,
                    }
                    if grade_error is not None:
                        steps_record["grade_error"] = grade_error

                except Exception:
                    summary, steps_record = make_final_error_records(
                        prepared, traceback.format_exc()
                    )

                write_start = time.perf_counter()
                append_jsonl(summary_path, summary)
                append_jsonl(steps_path, steps_record)
                write_seconds += time.perf_counter() - write_start
                completed_final.add(key)
    finally:
        elapsed = time.perf_counter() - scoring_start
        if isinstance(model, ParallelValueModel):
            model.close()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        other_seconds = max(0.0, elapsed - forward_seconds - grading_seconds - write_seconds)
        print(
            f"[INFO] Scoring timings (wall seconds): forward={forward_seconds:.3f}, "
            f"grading={grading_seconds:.3f}, write={write_seconds:.3f}, "
            f"other={other_seconds:.3f}, total={elapsed:.3f}"
        )


# ============================================================
# Random-subsampled Best-of-N evaluation and artifacts
# ============================================================


def serializable_candidate_view(
    sequence_idx: int,
    record: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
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
    candidates: Sequence[Tuple[int, Dict[str, Any]]],
    score_key: str,
) -> Optional[Tuple[int, Dict[str, Any]]]:
    valid: List[Tuple[int, Dict[str, Any]]] = []
    for sequence_idx, record in candidates:
        if not record.get("valid_for_selection", False):
            continue
        score = safe_float(record.get(score_key), default=np.nan)
        if np.isfinite(score):
            valid.append((sequence_idx, record))
    if not valid:
        return None
    return max(valid, key=lambda item: float(item[1][score_key]))


def evaluate_best_of_n(
    args: argparse.Namespace,
    data: List[Dict[str, Any]],
    summary_records: Dict[CandidateKey, Dict[str, Any]],
    output_dir: Path,
    suffix: str = "",
) -> None:
    ns = args.ns
    if ns is None:
        suggested = [1, 2, 4, 8, 16, 32, args.N]
        ns = sorted({value for value in suggested if 1 <= value <= args.N})
    else:
        ns = [int(value) for value in ns]
    if not ns:
        raise ValueError("No valid Best-of-N n values")
    if any(value < 1 or value > args.N for value in ns):
        raise ValueError(f"Every --ns value must satisfy 1 <= n <= N={args.N}")

    trial_accuracies: Dict[int, Dict[str, List[float]]] = {
        n: {method: [] for method in AGGREGATIONS} for n in ns
    }
    trial_mean_output_lengths: Dict[int, Dict[str, List[float]]] = {
        n: {method: [] for method in AGGREGATIONS} for n in ns
    }
    details_by_n: Dict[int, List[Dict[str, Any]]] = {n: [] for n in ns}

    records_by_sample: Dict[int, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    for (sample_idx, sequence_idx), record in summary_records.items():
        records_by_sample[sample_idx][sequence_idx] = record
    # A .bon_generation shard may legitimately start at a non-zero sample_idx;
    # evaluate only samples represented by the generated records instead of
    # counting placeholder metadata entries as failed test cases.
    sample_indices = sorted(records_by_sample)

    for trial_idx in range(args.n_trials):
        rng = random.Random(args.eval_seed + trial_idx * 1000003)
        shuffled_slots_by_sample: Dict[
            int, List[Tuple[int, Optional[Dict[str, Any]]]]
        ] = {}
        for sample_idx in sample_indices:
            slots: List[Tuple[int, Optional[Dict[str, Any]]]] = [
                (sequence_idx, records_by_sample[sample_idx].get(sequence_idx))
                for sequence_idx in range(args.N)
            ]
            # Shuffle once per sample/trial; all n values reuse this order and
            # take prefixes, so smaller-n responses are nested in larger-n sets.
            rng.shuffle(slots)
            shuffled_slots_by_sample[sample_idx] = slots

        for n in ns:
            correct_counts = {method: 0 for method in AGGREGATIONS}
            selected_output_lengths: Dict[str, List[float]] = {
                method: [] for method in AGGREGATIONS
            }

            for sample_idx in sample_indices:
                sample = data[sample_idx] if sample_idx < len(data) else {}
                sampled_slots = shuffled_slots_by_sample[sample_idx][:n]
                sampled_existing: List[Tuple[int, Dict[str, Any]]] = [
                    (sequence_idx, record)
                    for sequence_idx, record in sampled_slots
                    if record is not None
                ]

                detail: Dict[str, Any] = {
                    "trial_idx": int(trial_idx),
                    "n": int(n),
                    "sample_idx": int(sample_idx),
                    "problem": sample.get("problem"),
                    "gold_answer": sample.get("answer"),
                    "sampled_sequence_indices": json.dumps(
                        [sequence_idx for sequence_idx, _ in sampled_slots],
                        ensure_ascii=False,
                    ),
                    "sampled_candidates": json.dumps(
                        [
                            serializable_candidate_view(sequence_idx, record)
                            for sequence_idx, record in sampled_slots
                        ],
                        ensure_ascii=False,
                    ),
                }

                for method in AGGREGATIONS:
                    choice = choose_by_score(sampled_existing, SCORE_KEYS[method])
                    if choice is None:
                        detail[f"{method}_choice_sequence_idx"] = None
                        detail[f"{method}_choice_score"] = None
                        detail[f"{method}_choice_is_correct"] = False
                        selected_output_lengths[method].append(0.0)
                    else:
                        sequence_idx, record = choice
                        is_correct = bool(record.get("is_correct", False))
                        detail[f"{method}_choice_sequence_idx"] = int(sequence_idx)
                        detail[f"{method}_choice_score"] = float(
                            record[SCORE_KEYS[method]]
                        )
                        detail[f"{method}_choice_is_correct"] = is_correct
                        selected_output_lengths[method].append(
                            safe_float(record.get("num_generated_tokens"), default=0.0)
                        )
                        if is_correct:
                            correct_counts[method] += 1

                details_by_n[n].append(detail)

            denominator = len(sample_indices)
            for method in AGGREGATIONS:
                accuracy = correct_counts[method] / denominator if denominator else 0.0
                trial_accuracies[n][method].append(float(accuracy))
            for method in AGGREGATIONS:
                method_lengths = selected_output_lengths[method]
                trial_mean_output_lengths[n][method].append(
                    float(np.mean(method_lengths)) if method_lengths else 0.0
                )

    metric_rows: List[Dict[str, Any]] = []
    for n in ns:
        row: Dict[str, Any] = {
            "n": int(n),
            "n_trials": int(args.n_trials),
            "num_samples": int(len(sample_indices)),
        }
        for method in AGGREGATIONS:
            values = np.asarray(trial_accuracies[n][method], dtype=float)
            row[f"{method}_accuracy"] = float(values.mean())
            row[f"{method}_std"] = float(values.std())
        for method in AGGREGATIONS:
            output_length_values = np.asarray(
                trial_mean_output_lengths[n][method], dtype=float
            )
            row[f"{method}_mean_output_length"] = float(
                output_length_values.mean()
            )
        metric_rows.append(row)

        details_path = output_dir / f"details_{n}{suffix}.csv"
        pd.DataFrame(details_by_n[n]).to_csv(
            details_path, index=False, encoding="utf-8-sig"
        )
        print(f"[INFO] Saved details: {details_path}")

    metrics_df = pd.DataFrame(metric_rows).sort_values("n")
    metrics_path = output_dir / f"metrics{suffix}.csv"
    metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    print(f"[INFO] Saved metrics: {metrics_path}")

    colors = {
        "product": "tab:blue",
        "min": "tab:orange",
        "mean": "tab:green",
        "last": "tab:red",
    }
    figure, (accuracy_axis, length_axis) = plt.subplots(
        1,
        2,
        figsize=(13, 5),
    )
    for method in AGGREGATIONS:
        accuracy_axis.plot(
            metrics_df["n"],
            metrics_df[f"{method}_accuracy"],
            marker="o",
            label=method,
            color=colors[method],
        )
    accuracy_axis.set_xlabel("n")
    accuracy_axis.set_ylabel("Mean test accuracy")
    accuracy_axis.set_title("Best-of-N accuracy by phase-score aggregation")
    accuracy_axis.grid(True, alpha=0.3)
    accuracy_axis.legend()

    for method in AGGREGATIONS:
        length_axis.plot(
            metrics_df["n"],
            metrics_df[f"{method}_mean_output_length"],
            marker="o",
            label=method,
            color=colors[method],
        )
    length_axis.set_xlabel("n")
    length_axis.set_ylabel("Mean output length (generated tokens)")
    length_axis.set_title("Mean selected output length by aggregation")
    length_axis.grid(True, alpha=0.3)
    length_axis.legend()

    figure.tight_layout()
    figure_path = output_dir / f"metrics{suffix}.png"
    figure.savefig(figure_path, dpi=200)
    plt.close(figure)
    print(f"[INFO] Saved plot: {figure_path}")


# ============================================================
# Argument parsing and main pipeline
# ============================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Qwen3 confidence-trajectory phase reward Best-of-N evaluation"
    )

    parser.add_argument(
        "--input_json",
        type=str,
        default=None,
        help="Original JSON-array dataset (required for fresh generation mode).",
    )
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--checkpoint_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--training_metrics_json", type=str, default=None)
    parser.add_argument(
        "--transformer_type",
        type=str,
        default="auto",
        choices=["auto", "bidirectional", "causal"],
        help="Must match value-model training.",
    )
    parser.add_argument("--fold_index", type=int, default=None)
    parser.add_argument(
        "--value_device", type=str, default="auto",
        help="Value device: auto/cpu/cuda:0, or '0;1' (DP), '0,1' (TP), '0,1;2,3' (DP+TP).",
    )
    parser.add_argument("--scoring_batch_size", type=int, default=8)

    parser.add_argument("--enable_thinking", type=parse_bool, default=True)
    parser.add_argument(
        "--N",
        type=int,
        default=None,
        help=(
            "Candidates per problem; inferred from output_dir/.bon_generation.jsonl "
            "or output_dir/.generation_tmp.jsonl when either file is present."
        ),
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Number of candidates generated for one problem in each vLLM call.",
    )
    parser.add_argument("--max_tokens", type=int, default=8192)
    parser.add_argument("--max_model_len", type=int, default=10240)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--logprobs", type=int, default=1)

    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument(
        "--gpus",
        type=str,
        default=None,
        help=(
            "Semicolon-separated DP groups and comma-separated TP GPUs inside each "
            "group; e.g. '0,1;2,3' with --tensor_parallel_size 2."
        ),
    )
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    parser.add_argument("--dtype", type=str, default="auto")
    parser.add_argument("--trust_remote_code", action="store_true")

    parser.add_argument("--num_segments", "--K", dest="num_segments", type=int, default=8)
    parser.add_argument("--entropy_threshold", type=float, default=1.2)
    add_phase_partition_arguments(parser)
    parser.add_argument(
        "--transformer_signal",
        type=str,
        default="prob",
        choices=list(STEP_SIGNAL_CHOICES),
        help=(
            "Signal used by the phase transformer. Every requested useless-token "
            "percentage is scored independently with this signal."
        ),
    )
    parser.add_argument(
        "--transformer_useless_token_percent",
        type=float,
        default=0.0,
        help=(
            "Pruning percentage used for the selected transformer signal. "
            "0 selects the unpruned prepared file."
        ),
    )
    parser.add_argument(
        "--useless_token_percent",
        "--useless_token_percentage",
        "--attention_prune_percent",
        type=parse_percentages,
        default=[0.0],
        help=(
            "Percentage of globally lowest </think>-attention response tokens "
            "to remove before step aggregation; default 0 keeps all tokens."
        ),
    )
    # Kept as compatibility aliases for launchers written for the old script;
    # they are deliberately ignored because no Transformers entropy model is
    # loaded by this implementation.
    parser.add_argument("--entropy_chunk_size", type=int, default=16, help=argparse.SUPPRESS)
    parser.add_argument("--entropy_model_path", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--entropy_device_map", type=str, default="auto", help=argparse.SUPPRESS)
    parser.add_argument(
        "--forward_temperature",
        type=float,
        default=1.0,
        help="Temperature used when scoring saved tokens with Transformers.",
    )
    parser.add_argument(
        "--forward_top_p",
        type=float,
        default=1.0,
        help="Top-p nucleus used when scoring saved tokens with Transformers.",
    )
    parser.add_argument(
        "--forward_top_k",
        type=int,
        default=0,
        help="Top-k terms used only for entropy; 0 means full filtered entropy.",
    )
    parser.add_argument(
        "--no_save_token_entropies",
        action="store_true",
        help="Do not include the per-token entropy list in summary.jsonl.",
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_seed", type=int, default=42)
    parser.add_argument("--ns", type=int, nargs="+", default=None)
    parser.add_argument("--n_trials", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--num_input_parts", type=int, default=1)
    parser.add_argument("--input_part_id", type=int, default=0)
    parser.add_argument(
        "--project_root",
        type=str,
        default="/mnt/wangchenglong/changkaiyan/internal_time_series",
        help="Repository root containing the deepscaler package.",
    )

    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.N is not None and args.N < 1:
        parser.error("--N must be at least 1")
    if args.batch_size < 1:
        parser.error("--batch_size must be at least 1")
    if args.scoring_batch_size < 1:
        parser.error("--scoring_batch_size must be at least 1")
    try:
        parse_value_devices(args.value_device)
    except ValueError as error:
        parser.error(str(error))
    if args.tensor_parallel_size < 1:
        parser.error("--tensor_parallel_size must be at least 1")
    if args.logprobs != 1:
        parser.error("--logprobs must equal 1 for the vLLM GPU entropy sentinel")
    try:
        validate_phase_partition_options(args)
    except ValueError as error:
        parser.error(str(error))
    if not math.isfinite(float(args.forward_temperature)) or args.forward_temperature <= 0:
        parser.error("--forward_temperature must be finite and greater than 0")
    if not math.isfinite(float(args.forward_top_p)) or not 0 < args.forward_top_p <= 1:
        parser.error("--forward_top_p must be in (0, 1]")
    if args.forward_top_k < 0:
        parser.error("--forward_top_k must be nonnegative")
    if any(not 0.0 <= float(value) <= 100.0 for value in args.useless_token_percent):
        parser.error("every --useless_token_percent value must be in [0, 100]")
    if not 0.0 <= float(args.transformer_useless_token_percent) <= 100.0:
        parser.error("--transformer_useless_token_percent must be in [0, 100]")
    requested_nonzero = {float(x) for x in args.useless_token_percent if float(x) > 0}
    if (
        float(args.transformer_useless_token_percent) > 0
        and float(args.transformer_useless_token_percent) not in requested_nonzero
    ):
        parser.error(
            "--transformer_useless_token_percent must be 0 or one of the "
            "percentages listed in --useless_token_percent"
        )
    if args.n_trials < 1:
        parser.error("--n_trials must be at least 1")
    if args.num_input_parts < 1:
        parser.error("--num_input_parts must be at least 1")
    if not (0 <= args.input_part_id < args.num_input_parts):
        parser.error("--input_part_id must satisfy 0 <= i < --num_input_parts")
    if args.resume and args.overwrite:
        parser.error("--resume and --overwrite cannot be used together")


def resolve_entropy_gpu_groups(
    args: argparse.Namespace,
    gpu_groups: List[str],
) -> List[str]:
    if gpu_groups:
        return gpu_groups
    if args.tensor_parallel_size <= 1:
        return []
    visible = [
        item.strip()
        for item in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if item.strip()
    ]
    if visible:
        if len(visible) < args.tensor_parallel_size:
            raise ValueError(
                "CUDA_VISIBLE_DEVICES has fewer GPUs than tensor_parallel_size"
            )
        return [",".join(visible[:args.tensor_parallel_size])]
    return [",".join(str(i) for i in range(args.tensor_parallel_size))]


def remove_output_artifacts(
    output_dir: Path,
    *,
    remove_generation_file: bool = True,
) -> None:
    patterns = [
        "summary*.jsonl", "steps*.jsonl", "metrics*.csv", "metrics*.png",
        "details_*.csv", ".prepared_tmp*.jsonl",
    ]
    if remove_generation_file:
        patterns.append(".generation_tmp.jsonl")
        patterns.append(".bon_generation.jsonl")
    for pattern in patterns:
        for path in output_dir.glob(pattern):
            if path.is_file():
                path.unlink()


def combo_suffix(signal: str, useless_token_percent: float) -> str:
    percent = float(useless_token_percent)
    if percent == 0.0:
        return f"_{signal}"
    return f"_{signal}_{percentage_label(percent)}pt"


def combo_paths(output_dir: Path, signal: str, useless_token_percent: float) -> Tuple[Path, Path, Path]:
    suffix = combo_suffix(signal, useless_token_percent)
    return (
        output_dir / f"summary{suffix}.jsonl",
        output_dir / f"steps{suffix}.jsonl",
        output_dir / f".prepared_tmp{suffix}.jsonl",
    )


def main() -> None:
    args = parse_args()
    validation_parser = argparse.ArgumentParser()
    # A complete .bon_generation.jsonl or .generation_tmp.jsonl placed in
    # output_dir is the source for the stage-2 Transformers forward pass when
    # no fresh-generation dataset is supplied.  Prefer the canonical
    # .bon_generation.jsonl when both files are present.  If --input_json is
    # present, an existing file is treated as a first-stage checkpoint so
    # --resume can continue missing rollouts.
    output_dir = Path(args.output_dir).expanduser().resolve()
    bon_generation_path = output_dir / ".bon_generation.jsonl"
    generation_tmp_path = output_dir / ".generation_tmp.jsonl"
    if bon_generation_path.is_file():
        generation_path = bon_generation_path
    elif generation_tmp_path.is_file():
        generation_path = generation_tmp_path
    else:
        generation_path = bon_generation_path
    direct_mode = generation_path.is_file() and args.input_json is None

    if direct_mode:
        derived_data, generation_records, inferred_n = read_bon_generation_jsonl(
            str(generation_path), args.N
        )
        if args.N is None:
            args.N = inferred_n
        # If the original dataset is supplied as well, prefer it for answer and
        # metadata fields; otherwise use the metadata embedded in .bon_generation.
        if args.input_json is not None:
            try:
                data = load_json_array(args.input_json)
            except Exception:
                data = derived_data
        else:
            data = derived_data
        if args.limit is not None:
            generation_records = {
                key: value for key, value in generation_records.items()
                if key[0] < args.limit
            }
            data = data[:args.limit]
        expected = sorted(generation_records)
        gpu_groups: List[str] = []
    else:
        if args.N is None:
            validation_parser.error("--N is required when generating new rollouts")
        if args.input_json is None:
            validation_parser.error("--input_json is required when generating new rollouts")
        data = load_json_array(args.input_json)
        if args.limit is not None:
            data = data[:args.limit]
        num_samples = len(data)
        base_size, remainder = divmod(num_samples, args.num_input_parts)
        split_start = args.input_part_id * base_size + min(args.input_part_id, remainder)
        split_end = split_start + base_size + (
            1 if args.input_part_id < remainder else 0
        )
        data = data[split_start:split_end]
        try:
            gpu_groups = parse_gpu_groups(args.gpus, args.tensor_parallel_size)
        except ValueError as error:
            validation_parser.error(str(error))
        generation_records = {}
        expected = expected_candidate_keys(len(data), args.N)

    validate_args(validation_parser, args)
    set_seed(args.seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    generation_temp_path = str(generation_path)

    if args.overwrite:
        remove_output_artifacts(
            output_dir,
            remove_generation_file=not direct_mode,
        )
    elif not args.resume and (
        (not direct_mode and os.path.exists(generation_temp_path))
        or any(output_dir.glob("summary*.jsonl"))
        or any(output_dir.glob("steps*.jsonl"))
        or any(output_dir.glob(".prepared_tmp*.jsonl"))
    ):
        raise FileExistsError(
            "Output or intermediate files already exist. Use --resume or --overwrite."
        )

    print(f"[INFO] Test samples: {len(data)}")
    print(f"[INFO] Candidates per sample: {args.N}")
    print(f"[INFO] Total candidate records: {len(expected)}")
    print(f"[resume] Generated: {len(generation_records)}")

    if not direct_mode:
        if args.resume:
            generation_records = compact_generation_file(
                generation_temp_path, data, args.N
            )
        generation_tasks: List[Tuple[int, Dict[str, Any], List[int]]] = []
        for sample_idx, sample in enumerate(data):
            pending_sequence_indices = [
                sequence_idx
                for sequence_idx in range(args.N)
                if (sample_idx, sequence_idx) not in generation_records
            ]
            if pending_sequence_indices:
                generation_tasks.append((sample_idx, sample, pending_sequence_indices))
        if generation_tasks:
            if gpu_groups:
                run_data_parallel_generation(
                    args, generation_tasks, gpu_groups,
                    generation_temp_path, generation_records,
                )
            else:
                run_single_process_generation(
                    args, generation_tasks, generation_temp_path, generation_records
                )
        else:
            print("[resume] Generation stage complete; skip vLLM.")
        generation_records = compact_generation_file(
            generation_temp_path, data, args.N
        ) if os.path.exists(generation_temp_path) else generation_records
        expected = expected_candidate_keys(len(data), args.N)
    else:
        print(f"[INFO] Existing generation file: {generation_path}")
        print("[INFO] Stage 1 skipped; starting Transformers signal extraction.")

    # Stage 2: construct all signal/percentage-specific prepared files.  A
    # separate JSONL is used for every combination so each rollout can resume
    # independently without overwriting another signal's confidence sequence.
    prepared_temp_paths: Dict[Tuple[str, float], str] = {}
    prepared_records_by_combo: Dict[Tuple[str, float], Dict[CandidateKey, Dict[str, Any]]] = {}
    percentages = prepared_percentages(args)
    for signal in STEP_SIGNAL_CHOICES:
        for percent in percentages:
            combo = (signal, float(percent))
            _, _, prepared_path = combo_paths(output_dir, signal, percent)
            prepared_temp_paths[combo] = str(prepared_path)
            prepared_records_by_combo[combo] = (
                compact_candidate_file(str(prepared_path), data, args.N)
                if args.resume and prepared_path.exists() else {}
            )

    resume_multisignal_budget(
        args, generation_records, prepared_temp_paths, prepared_records_by_combo,
        output_dir, direct_mode,
    )

    # Stage 3 only consumes one selected signal/percentage combination.  If
    # that prepared file already covers every rollout, the other combinations
    # are not prerequisites for scoring and must not force an expensive Stage
    # 2 forward pass during resume.
    transformer_percent = float(args.transformer_useless_token_percent)
    selected_combo = (args.transformer_signal, transformer_percent)
    selected_prepared_records = prepared_records_by_combo[selected_combo]
    generation_complete = all(key in generation_records for key in expected)
    selected_prepared_complete = all(
        key in selected_prepared_records for key in expected
    )
    skip_signal_preparation = generation_complete and selected_prepared_complete

    if skip_signal_preparation:
        selected_prepared_path = prepared_temp_paths[selected_combo]
        print(
            "[resume] Selected transformer input is complete "
            f"({len(selected_prepared_records)}/{len(expected)} rollouts in "
            f"{selected_prepared_path}); skip entropy/signal preparation."
        )
    else:
        use_transformers_signal_preparation = (
            direct_mode or not generation_records_have_vllm_signals(generation_records)
        )
        if use_transformers_signal_preparation:
            if not direct_mode:
                print(
                    "[INFO] Saved generation records do not contain a complete "
                    "vLLM entropy trace; using Transformers forward for all signals."
                )
            run_transformers_signal_preparation(
                args,
                generation_records,
                prepared_temp_paths,
                prepared_records_by_combo,
            )
        else:
            run_vllm_signal_preparation(
                args,
                generation_records,
                prepared_temp_paths,
                prepared_records_by_combo,
            )

    # Stage 3: score only the signal and pruning percentage selected for the
    # transformer, then evaluate and save the corresponding result.
    combo = selected_combo
    for _ in [None]:
        prepared_records = prepared_records_by_combo[combo]
        summary_path_obj, steps_path_obj, _ = combo_paths(
            output_dir, args.transformer_signal, transformer_percent
        )
        summary_path, steps_path = str(summary_path_obj), str(steps_path_obj)
        completed_final = (
            synchronize_final_outputs(
                summary_path, steps_path, data, args.N,
                max_tokens=args.max_tokens, generation_records=generation_records,
            )
            if args.resume else set()
        )
        pending_score_keys = [key for key in expected if key not in completed_final]
        missing_prepared = [key for key in pending_score_keys if key not in prepared_records]
        if missing_prepared:
            raise RuntimeError(
                f"Missing prepared candidates for {combo}: {missing_prepared[:20]}"
            )
        if pending_score_keys:
            score_prepared_candidates(
                args, pending_score_keys, prepared_records,
                summary_path, steps_path, completed_final,
            )

        completed_final = synchronize_final_outputs(
            summary_path, steps_path, data, args.N
        )
        if len(completed_final) != len(expected):
            missing = [key for key in expected if key not in completed_final]
            raise RuntimeError(f"Final outputs incomplete for {combo}: {missing[:20]}")

        summary_records = read_jsonl_by_candidate(summary_path)
        steps_records = read_jsonl_by_candidate(steps_path)
        atomic_rewrite_jsonl(
            summary_path, [summary_records[key] for key in sorted(summary_records)]
        )
        atomic_rewrite_jsonl(
            steps_path, [steps_records[key] for key in sorted(steps_records)]
        )
        evaluate_best_of_n(
            args,
            data,
            summary_records,
            output_dir,
            suffix=combo_suffix(args.transformer_signal, transformer_percent),
        )

    print(f"[DONE] Outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
