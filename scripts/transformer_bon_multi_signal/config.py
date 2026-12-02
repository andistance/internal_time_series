from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import List, Tuple

from scripts.transformer_bon.engine import BestOfNConfig


def normalize_percentages(values: object) -> Tuple[float, ...]:
    if isinstance(values, str):
        raw = values.split(",")
    elif isinstance(values, (list, tuple, set)):
        raw = list(values)
    else:
        raw = [values]
    result: List[float] = []
    for value in raw:
        percent = float(value)
        if not 0.0 <= percent <= 100.0:
            raise ValueError("useless-token percentages must be in [0, 100]")
        if percent not in result:
            result.append(percent)
    if 0.0 not in result:
        result.insert(0, 0.0)
    return tuple(result)


@dataclass
class MultiSignalBestOfNConfig(BestOfNConfig):
    """Base Transformer BoN options plus the three signal controls."""

    useless_token_percent: Tuple[float, ...] = field(default_factory=lambda: (0.0,))
    transformer_signal: str = "prob"
    transformer_useless_token_percent: float = 0.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.legacy_script_path:
            self.legacy_script_path = str(
                Path(__file__).resolve().parents[1]
                / "3_best_of_n_via_phases_scores_qwen_vllm_multi_signal.py"
            )
        if self.transformer_signal not in {"logit", "prob", "entropy"}:
            raise ValueError("transformer_signal must be logit, prob, or entropy")
        self.useless_token_percent = normalize_percentages(self.useless_token_percent)
        self.transformer_useless_token_percent = float(
            self.transformer_useless_token_percent
        )
        if self.transformer_useless_token_percent not in self.useless_token_percent:
            raise ValueError(
                "transformer_useless_token_percent must be included in "
                "useless_token_percent (0 is implicit)"
            )

    @property
    def signal_combinations(self) -> Tuple[Tuple[str, float], ...]:
        return tuple(
            (signal, float(percent))
            for signal in ("logit", "prob", "entropy")
            for percent in self.useless_token_percent
        )

    def legacy_args(self) -> SimpleNamespace:
        args = super().legacy_args()
        # The dataset runners expose this option with a ``bon_`` prefix, but
        # the reusable legacy generation/forward functions intentionally keep
        # their original ``args.enable_thinking`` field name.  Populate the
        # unprefixed field on the worker Namespace instead of changing the
        # standalone legacy script's CLI contract.
        args.enable_thinking = self.enable_thinking
        args.useless_token_percent = list(self.useless_token_percent)
        args.transformer_signal = self.transformer_signal
        args.transformer_useless_token_percent = (
            self.transformer_useless_token_percent
        )
        # Used by the reusable reference script when its multi-GPU forward
        # workers are enabled.
        args.gpus = self.gpu_groups
        # These are consumed by the reference Transformers forward helper.
        args.forward_temperature = 1.0
        args.forward_top_p = 1.0
        args.forward_top_k = 0
        return args
