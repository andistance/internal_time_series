"""LiveCodeBench step-level confidence-Transformer Best-of-N entry point.

Only the reusable stage-three service is replaced. LiveCodeBench keeps the
same prompts, generated candidates, execution evaluator, nested subsets and
result files as the phase-level entry point.
"""

from __future__ import annotations

import sys
from pathlib import Path


WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
LCB_ROOT = Path(__file__).resolve().parents[2]
for import_root in (WORKSPACE_ROOT, LCB_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from scripts.transformer_bon.step_transformer import (  # noqa: E402
    StepTransformerBestOfNConfig,
    StepTransformerBestOfNService,
    load_step_transformer_entry,
)


_STEP_PARSER = load_step_transformer_entry(
    Path(__file__).with_name("parser.py"),
    "lcb_runner.runner._step_transformer_parser",
)


def _get_args():
    args = _STEP_PARSER.get_args()
    if args.generation_backend != "transformer_bon":
        raise ValueError(
            "main_step_transformer requires --generation_backend transformer_bon"
        )
    if args.bon_scoring_backend != "transformer":
        raise ValueError(
            "main_step_transformer requires --bon_scoring_backend transformer"
        )
    return args


def main() -> None:
    from lcb_runner.runner import main as lcb_main
    from lcb_runner.runner import transformer_bon_runner as runner_module

    original_get_args = lcb_main.get_args
    original_config = runner_module.BestOfNConfig
    original_service = runner_module.BestOfNService
    lcb_main.get_args = _get_args
    runner_module.BestOfNConfig = StepTransformerBestOfNConfig
    runner_module.BestOfNService = StepTransformerBestOfNService
    try:
        lcb_main.main()
    finally:
        runner_module.BestOfNService = original_service
        runner_module.BestOfNConfig = original_config
        lcb_main.get_args = original_get_args


if __name__ == "__main__":
    main()
