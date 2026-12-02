from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .config import MultiSignalBestOfNConfig, normalize_percentages
from .service import MultiSignalBestOfNService


DEFAULT_LEGACY_SCRIPT = str(
    Path(__file__).resolve().parents[1]
    / "3_best_of_n_via_phases_scores_qwen_vllm_multi_signal.py"
)


def parse_percentages(value: Any) -> list[float]:
    return list(normalize_percentages(value))


def add_multi_signal_arguments(
    parser: argparse.ArgumentParser,
    *,
    prefix: str = "bon_",
) -> None:
    """Add only the options introduced by the multi-signal implementation."""
    parser.add_argument(
        f"--{prefix}transformer_signal",
        choices=["logit", "prob", "entropy"],
        default="prob",
        help="Signal used as the value-transformer input.",
    )
    parser.add_argument(
        f"--{prefix}useless_token_percent",
        type=parse_percentages,
        default=[0.0],
        help="Comma-separated attention-pruning percentages; 0 is always included.",
    )
    parser.add_argument(
        f"--{prefix}transformer_useless_token_percent",
        type=float,
        default=0.0,
        help="Percentage used by the selected transformer signal.",
    )


def _get(args: argparse.Namespace, prefix: str, name: str, default: Any = None) -> Any:
    return getattr(args, f"{prefix}{name}", default)


def build_service(
    args: argparse.Namespace,
    *,
    prefix: str = "bon_",
    n_name: str = "N",
    model_name: str = "model_path",
    checkpoint_name: str = "checkpoint_path",
    output_aggregation: str = "product",
) -> MultiSignalBestOfNService:
    """Build the shared service from either prefixed or unprefixed runners."""
    model_path = _get(args, prefix, model_name)
    checkpoint_path = _get(args, prefix, checkpoint_name)
    n = int(_get(args, prefix, n_name))
    chat_template = _get(args, prefix, "chat_template", "qwen3")
    enable_thinking = _get(args, prefix, "enable_thinking", None)
    if chat_template == "qwen3" and enable_thinking is None:
        enable_thinking = True
    legacy_script_path = _get(args, prefix, "legacy_script_path", None) or DEFAULT_LEGACY_SCRIPT
    config = MultiSignalBestOfNConfig(
        model_path=model_path,
        checkpoint_path=checkpoint_path,
        n=n,
        output_aggregation=output_aggregation,
        chat_template=chat_template,
        enable_thinking=enable_thinking,
        training_metrics_json=_get(args, prefix, "training_metrics_json"),
        transformer_type=_get(args, prefix, "transformer_type", "auto"),
        fold_index=_get(args, prefix, "fold_index"),
        value_device=_get(args, prefix, "value_device", "auto"),
        scoring_batch_size=int(_get(args, prefix, "scoring_batch_size", 8)),
        candidate_batch_size=int(_get(args, prefix, "candidate_batch_size", _get(args, prefix, "batch_size", 8))),
        max_tokens=int(_get(args, prefix, "max_tokens", 8192)),
        max_model_len=int(_get(args, prefix, "max_model_len", 10240)),
        temperature=float(_get(args, prefix, "temperature", 0.7)),
        top_p=float(_get(args, prefix, "top_p", 0.95)),
        logprobs=int(_get(args, prefix, "logprobs", 1)),
        tensor_parallel_size=int(_get(args, prefix, "tensor_parallel_size", 1)),
        gpu_memory_utilization=float(_get(args, prefix, "gpu_memory_utilization", 0.90)),
        dtype=_get(args, prefix, "dtype", "auto"),
        trust_remote_code=bool(_get(args, prefix, "trust_remote_code", False)),
        num_segments=int(_get(args, prefix, "num_segments", 8)),
        entropy_threshold=float(_get(args, prefix, "entropy_threshold", 1.2)),
        phase_partition_algorithm=_get(args, prefix, "phase_partition_algorithm", "original"),
        high_entropy_ratio=_get(args, prefix, "high_entropy_ratio"),
        target_phase_tokens=_get(args, prefix, "target_phase_tokens"),
        entropy_chunk_size=int(_get(args, prefix, "entropy_chunk_size", 16)),
        entropy_model_path=_get(args, prefix, "entropy_model_path"),
        entropy_device_map=_get(args, prefix, "entropy_device_map", "auto"),
        save_token_entropies=not bool(_get(args, prefix, "no_save_token_entropies", False)),
        seed=_get(args, prefix, "seed", 42),
        gpu_groups=_get(args, prefix, "gpus"),
        performance_profile=_get(args, prefix, "performance_profile", "throughput"),
        model_transition=_get(args, prefix, "model_transition", "auto"),
        value_residency=_get(args, prefix, "value_residency", "auto"),
        generation_max_active_jobs=_get(args, prefix, "generation_max_active_jobs"),
        staging_flush_records=int(_get(args, prefix, "staging_flush_records", 1)),
        legacy_script_path=legacy_script_path,
        vllm_cache_mode=_get(args, prefix, "vllm_cache_mode", "auto"),
        vllm_cache_root=_get(args, prefix, "vllm_cache_root"),
        vllm_enforce_eager=bool(_get(args, prefix, "vllm_enforce_eager", False)),
        generation_worker_startup_timeout=float(_get(args, prefix, "generation_worker_startup_timeout", 600.0)),
        useless_token_percent=_get(args, prefix, "useless_token_percent", [0.0]),
        transformer_signal=_get(args, prefix, "transformer_signal", "prob"),
        transformer_useless_token_percent=float(
            _get(args, prefix, "transformer_useless_token_percent", 0.0)
        ),
    )
    return MultiSignalBestOfNService(config)
