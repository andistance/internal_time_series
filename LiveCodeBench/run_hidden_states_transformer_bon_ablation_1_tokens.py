"""LiveCodeBench hidden_states token-state ablation-1 Transformer Best-of-N launcher.

All benchmark loading, extraction, evaluation, nested-n aggregation and output
paths remain in ``lcb_runner.runner.main``.  This entry point only adds the
three multi-signal options and injects the reusable service into the existing
``TransformerBoNRunner`` constructor.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# LiveCodeBench's prompt package keeps a few legacy relative resource paths.
# Match the original launcher regardless of the caller's working directory.
os.chdir(Path(__file__).resolve().parent)

from ablation.ablation_1_tokens.transformer_bon_ablation_1_tokens.hidden_states.cli import (
    add_multi_signal_arguments,
    build_service,
)


def _parse_multi_args(argv: Sequence[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(add_help=False)
    add_multi_signal_arguments(parser, prefix="bon_")
    parsed, remaining = parser.parse_known_args(list(argv))
    requested = {float(value) for value in parsed.bon_useless_token_percent}
    if float(parsed.bon_transformer_useless_token_percent) not in requested:
        parser.error(
            "--bon_transformer_useless_token_percent must be one of "
            "--bon_useless_token_percent"
        )
    return parsed, remaining


def main(argv: Sequence[str] | None = None) -> None:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if "--help" in raw_args or "-h" in raw_args:
        help_parser = argparse.ArgumentParser(
            description="LiveCodeBench hidden_states token-state ablation-1 Transformer Best-of-N launcher"
        )
        add_multi_signal_arguments(help_parser, prefix="bon_")
        help_parser.add_argument(
            "legacy_args",
            nargs=argparse.REMAINDER,
            help="all original LiveCodeBench runner options are also accepted",
        )
        help_parser.print_help()
        return

    from lcb_runner.lm_styles import LanguageModel, LMStyle
    from lcb_runner.runner import main as lcb_main
    from lcb_runner.runner.parser import get_args
    from lcb_runner.runner.scenario_router import build_prompt_benchmark

    original_argv = list(sys.argv)
    multi, remaining = _parse_multi_args(raw_args)
    # The official parser owns validation for every legacy option.  Temporarily
    # hide only the three options introduced by this wrapper.
    sys.argv = [original_argv[0], *remaining]
    try:
        args = get_args()
    finally:
        sys.argv = original_argv

    for name in (
        "bon_representation_model_path",
        "bon_embedding_path",
        "bon_transformer_signal",
        "bon_useless_token_percent",
        "bon_transformer_useless_token_percent",
    ):
        setattr(args, name, getattr(multi, name))

    model = LanguageModel(
        model_name=args.bon_model_path,
        model_repr=args.bon_effective_model_repr,
        model_style=LMStyle.OpenAIChat,
        release_date=datetime(1970, 1, 1),
    )
    benchmark, format_prompt = build_prompt_benchmark(args)
    if args.debug:
        print(f"Running with {len(benchmark)} instances in debug mode")
        benchmark = benchmark[:15]

    service = build_service(args, prefix="bon_", n_name="N")
    runner_module = __import__(
        "lcb_runner.runner.transformer_bon_runner",
        fromlist=["TransformerBoNRunner"],
    )
    original_runner = runner_module.TransformerBoNRunner

    class InjectedTransformerBoNRunner(original_runner):
        def __init__(self, runner_args, runner_model):
            super().__init__(runner_args, runner_model, service=service)

    runner_module.TransformerBoNRunner = InjectedTransformerBoNRunner
    try:
        lcb_main._run_transformer_bon(args, model, benchmark, format_prompt)
    finally:
        runner_module.TransformerBoNRunner = original_runner
        service.close()


if __name__ == "__main__":
    main()
