from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from scripts.transformer_bon_multi_signal.config import MultiSignalBestOfNConfig
from scripts.transformer_bon_multi_signal.service import MultiSignalBestOfNService
from scripts.transformer_bon.engine import BestOfNConfig, BestOfNService

DEFAULT_LEGACY_SCRIPT = str(Path(__file__).with_name("legacy_multi.py"))


@dataclass
class TokenBestOfNConfig(MultiSignalBestOfNConfig):
    def __post_init__(self):
        if not self.legacy_script_path:
            self.legacy_script_path = DEFAULT_LEGACY_SCRIPT
        super().__post_init__()
        if any(float(p) != 0 for p in self.useless_token_percent):
            raise ValueError("Use unpruned token signals for the granularity ablation")

    @property
    def signal_combinations(self):
        return ((self.transformer_signal, 0.),)


class TokenBestOfNService(MultiSignalBestOfNService):
    """Same pipeline/results; isolated token runtime, caches and manifest."""
    def _batch_manifest(self):
        return {**super()._batch_manifest(), "state_granularity": "token",
                "transformer_signal": self.config.transformer_signal,
                "token_feature_version": 1}

    def _initialize_batch_staging(self, staging_dir, *, resume, overwrite):
        directory = Path(staging_dir)
        # A separate output directory is required for each checkpoint as in the
        # existing service. Never resume a step-state prepared file as tokens.
        old = directory / f".bon_prepared_{self.config.transformer_signal}.jsonl"
        if resume and old.exists():
            import json
            with old.open(encoding="utf-8") as handle:
                first = next((json.loads(line) for line in handle if line.strip()), {})
            if first.get("record", first).get("state_granularity") != "token":
                raise ValueError("Existing prepared cache is step-state; use a fresh token output directory")
        return super()._initialize_batch_staging(staging_dir, resume=resume, overwrite=overwrite)


class TokenProbBestOfNService(BestOfNService):
    """Original prob/cache path: reuse sampled logprobs and exact entropy cache.

    The ordinary shared phase workers call legacy_prob.build_prepared_record,
    which appends the token trace. No second Qwen forward is needed when the
    baseline generation and entropy caches are already complete.
    """
    def _batch_manifest(self):
        return {**super()._batch_manifest(), "state_granularity": "token", "signal": "prob"}


def make_token_service(config):
    if config.transformer_signal != "prob":
        return TokenBestOfNService(config)
    from dataclasses import fields
    values = {field.name: getattr(config, field.name) for field in fields(BestOfNConfig)}
    if values["legacy_script_path"] == DEFAULT_LEGACY_SCRIPT:
        values["legacy_script_path"] = str(Path(__file__).with_name("legacy_prob.py"))
    return TokenProbBestOfNService(BestOfNConfig(**values))
