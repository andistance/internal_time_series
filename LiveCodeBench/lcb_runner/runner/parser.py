import os
import torch
import argparse
from pathlib import Path

from lcb_runner.utils.scenarios import Scenario


def parse_bool(value):
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "y", "on"}:
        return True
    if normalized in {"false", "0", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError("Expected a boolean value")


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-3.5-turbo-0301",
        help="Name of the model to use matching `lm_styles.py`",
    )
    parser.add_argument(
        "--generation_backend",
        choices=["default", "transformer_bon"],
        default="default",
        help="Use the original model runner or confidence-trajectory Transformer BoN",
    )
    parser.add_argument(
        "--local_model_path",
        type=str,
        default=None,
        help="If you have a local model, specify it here in conjunction with --model",
    )
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="trust_remote_code option used in huggingface models",
    )
    parser.add_argument(
        "--scenario",
        type=Scenario,
        default=Scenario.codegeneration,
        help="Type of scenario to run",
    )
    parser.add_argument(
        "--not_fast",
        action="store_true",
        help="whether to use full set of tests (slower and more memory intensive evaluation)",
    )
    parser.add_argument(
        "--release_version",
        type=str,
        default="release_latest",
        help="whether to use full set of tests (slower and more memory intensive evaluation)",
    )
    parser.add_argument(
        "--dataset_source",
        choices=["online", "local"],
        default="online",
        help="Download the official dataset or read a local top-level JSON array",
    )
    parser.add_argument(
        "--local_dataset_path",
        type=str,
        default=None,
        help="Local CodeGeneration JSON array path when --dataset_source local",
    )
    parser.add_argument(
        "--cot_code_execution",
        action="store_true",
        help="whether to use CoT in code execution scenario",
    )
    parser.add_argument(
        "--n", type=int, default=10, help="Number of samples to generate"
    )
    parser.add_argument(
        "--codegen_n",
        type=int,
        default=10,
        help="Number of samples for which code generation was run (used to map the code generation file during self-repair)",
    )
    parser.add_argument(
        "--temperature", type=float, default=0.7, help="Temperature for sampling"
    )
    parser.add_argument("--top_p", type=float, default=0.95, help="Top p for sampling")
    parser.add_argument(
        "--max_tokens", type=int, default=2000, help="Max tokens for sampling"
    )
    parser.add_argument(
        "--multiprocess",
        default=0,
        type=int,
        help="Number of processes to use for generation (vllm runs do not use this)",
    )
    parser.add_argument(
        "--stop",
        default="###",
        type=str,
        help="Stop token (use `,` to separate multiple tokens)",
    )
    parser.add_argument("--continue_existing", action="store_true")
    parser.add_argument("--continue_existing_with_eval", action="store_true")
    parser.add_argument(
        "--use_cache", action="store_true", help="Use cache for generation"
    )
    parser.add_argument(
        "--cache_batch_size", type=int, default=100, help="Batch size for caching"
    )
    parser.add_argument("--debug", action="store_true", help="Debug mode")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate the results")
    parser.add_argument(
        "--num_process_evaluate",
        type=int,
        default=12,
        help="Number of processes to use for evaluation",
    )
    parser.add_argument("--timeout", type=int, default=6, help="Timeout for evaluation")
    parser.add_argument(
        "--openai_timeout", type=int, default=90, help="Timeout for requests to OpenAI"
    )
    parser.add_argument(
        "--tensor_parallel_size",
        type=int,
        default=-1,
        help="Tensor parallel size for vllm",
    )
    parser.add_argument(
        "--enable_prefix_caching",
        action="store_true",
        help="Enable prefix caching for vllm",
    )
    parser.add_argument(
        "--custom_output_file",
        type=str,
        default=None,
        help="Path to the custom output file used in `custom_evaluator.py`",
    )
    parser.add_argument(
        "--custom_output_save_name",
        type=str,
        default=None,
        help="Folder name to save the custom output results (output file folder modified if None)",
    )
    parser.add_argument("--dtype", type=str, default="bfloat16", help="Dtype for vllm")
    # Added to avoid running extra generations (it's slow for reasoning models)
    parser.add_argument(
        "--start_date",
        type=str,
        default=None,
        help="Start date for the contest to filter the evaluation file (format - YYYY-MM-DD)",
    )
    parser.add_argument(
        "--end_date",
        type=str,
        default=None,
        help="End date for the contest to filter the evaluation file (format - YYYY-MM-DD)",
    )

    bon = parser.add_argument_group("Transformer Best-of-N")
    bon.add_argument("--bon_model_path")
    bon.add_argument("--bon_model_repr")
    bon.add_argument("--bon_checkpoint_path")
    bon.add_argument("--bon_training_metrics_json")
    bon.add_argument("--bon_output_dir")
    bon.add_argument(
        "--bon_scoring_backend",
        "--bon_scorer",
        dest="bon_scoring_backend",
        choices=["transformer", "prm"],
        default="transformer",
        help="Use the trained confidence Transformer or a Hugging Face PRM for phase scoring",
    )
    bon.add_argument(
        "--bon_prm_model_path",
        "--bon_prm_path",
        dest="bon_prm_model_path",
        help="Hugging Face PRM checkpoint; required with --bon_scoring_backend prm",
    )
    bon.add_argument(
        "--bon_prm_name", "--prm_name", dest="bon_prm_name",
        default="qwen2.5-math-prm-7b",
        help=(
            "Registered PRM backend name: qwen2.5-math-prm-7b, "
            "qwen-2.5-7b-fover-prm-2026, versa-prm, "
            "math-shepherd-mistral-7b-prm, "
            "rlhflow-llama3.1-8b-prm-deepseek-data, or "
            "rlhflow-llama3.1-8b-prm-mistral-data"
        ),
    )
    bon.add_argument("--bon_prm_device", default="auto")
    bon.add_argument(
        "--bon_prm_gpus",
        "--bon_prm_gpu_groups",
        dest="bon_prm_gpus",
        help="PRM DP groups separated by ';', TP GPUs inside each group by ','",
    )
    bon.add_argument(
        "--bon_prm_tensor_parallel_size",
        "--bon_prm_tp_size",
        dest="bon_prm_tensor_parallel_size",
        type=int,
        default=1,
    )
    bon.add_argument("--bon_prm_dtype", default="auto")
    bon.add_argument("--bon_prm_max_length", type=int, default=8192)
    bon.add_argument("--bon_prm_positive_token")
    bon.add_argument("--bon_prm_phase_marker", default="")
    bon.add_argument("--bon_prm_phase_separator", default="\n\n")
    bon.add_argument(
        "--bon_prm_system_prompt",
        default="Please reason step by step, and put your final answer within \\boxed{}.",
        help=(
            "Optional system prompt used by PRM backends that consume chat "
            "messages; pass an empty string to disable it"
        ),
    )
    bon.add_argument("--bon_prm_trust_remote_code", action="store_true")
    bon.add_argument(
        "--bon_chat_template",
        choices=["qwen3", "deepseek_r1_distill_qwen", "raw"],
        default="qwen3",
    )
    bon.add_argument("--bon_enable_thinking", type=parse_bool, default=None)
    bon.add_argument("--bon_N", type=int, default=8)
    bon.add_argument(
        "--pass_k",
        type=int,
        default=1,
        help="Legacy compatibility parameter; multi-n BoN uses --ns and evaluates one selected rollout per variant.",
    )
    bon.add_argument(
        "--ns",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Nested Best-of-N sizes. If omitted, use 1,2,4,8,16,32,N "
            "clipped to N. All four score aggregations are evaluated."
        ),
    )
    bon.add_argument(
        "--bon_transformer_type",
        choices=["auto", "bidirectional", "causal"],
        default="auto",
    )
    bon.add_argument("--bon_fold_index", type=int)
    bon.add_argument("--bon_value_device", default="auto")
    bon.add_argument("--bon_scoring_batch_size", type=int, default=8)
    bon.add_argument("--bon_candidate_batch_size", type=int, default=8)
    bon.add_argument("--bon_max_tokens", type=int, default=8192)
    bon.add_argument("--bon_max_model_len", type=int, default=10240)
    bon.add_argument("--bon_temperature", type=float, default=0.7)
    bon.add_argument("--bon_top_p", type=float, default=0.95)
    bon.add_argument("--bon_logprobs", type=int, default=1)
    bon.add_argument("--bon_tensor_parallel_size", type=int, default=1)
    bon.add_argument(
        "--bon_gpus",
        help="DP groups separated by ';', TP GPUs inside each group by ','",
    )
    bon.add_argument(
        "--bon_performance_profile",
        choices=["throughput", "balanced", "memory"],
        default="throughput",
    )
    bon.add_argument(
        "--bon_reproducibility_mode",
        choices=["legacy_strict"],
        default="legacy_strict",
        help="Shared runtime reproducibility contract (currently legacy_strict only)",
    )
    bon.add_argument(
        "--bon_model_transition",
        choices=["auto", "reload", "cpu_swap"],
        default="auto",
    )
    bon.add_argument(
        "--bon_value_residency",
        choices=["auto", "gpu", "cpu"],
        default="auto",
    )
    bon.add_argument("--bon_generation_max_active_jobs", type=int)
    bon.add_argument(
        "--bon_staging_flush_records",
        type=int,
        default=1,
        help="fsync generation/entropy staging after this many completed responses",
    )
    bon.add_argument("--bon_legacy_script_path")
    bon.add_argument(
        "--bon_vllm_cache_mode",
        choices=["auto", "isolated", "shared"],
        default="auto",
    )
    bon.add_argument("--bon_vllm_cache_root")
    bon.add_argument("--bon_vllm_enforce_eager", action="store_true")
    bon.add_argument("--bon_generation_worker_startup_timeout", type=float, default=600.0)
    bon.add_argument("--bon_gpu_memory_utilization", type=float, default=0.90)
    bon.add_argument("--bon_dtype", default="auto")
    bon.add_argument("--bon_trust_remote_code", action="store_true")
    bon.add_argument("--bon_num_segments", "--bon_K", type=int, default=8)
    bon.add_argument("--bon_entropy_threshold", type=float, default=1.2)
    bon.add_argument("--bon_phase_partition_algorithm", choices=["original", "adaptive"], default="original")
    bon.add_argument("--bon_high_entropy_ratio", type=float, default=None, help="Adaptive: top entropy token fraction in (0, 1], e.g. 0.05")
    bon.add_argument("--bon_target_phase_tokens", type=float, default=None, help="Adaptive: desired rollout-average phase length in tokens")
    bon.add_argument("--bon_entropy_chunk_size", type=int, default=16)
    bon.add_argument("--bon_entropy_model_path")
    bon.add_argument("--bon_entropy_device_map", default="auto")
    bon.add_argument("--bon_no_save_token_entropies", action="store_true")
    bon.add_argument("--bon_seed", type=int, default=42)
    bon.add_argument("--bon_resume", action="store_true")
    bon.add_argument("--bon_overwrite", action="store_true")

    args = parser.parse_args()

    args.stop = args.stop.split(",")

    if args.tensor_parallel_size == -1:
        args.tensor_parallel_size = torch.cuda.device_count()

    if args.multiprocess == -1:
        args.multiprocess = os.cpu_count()

    if args.dataset_source == "local":
        if args.scenario != Scenario.codegeneration:
            parser.error("Local dataset source currently supports only codegeneration")
        if args.not_fast:
            parser.error("--not_fast cannot be combined with --dataset_source local")
        if not args.local_dataset_path:
            parser.error("--local_dataset_path is required for --dataset_source local")
        if not Path(args.local_dataset_path).expanduser().is_file():
            parser.error(
                f"Local dataset file does not exist: {args.local_dataset_path}"
            )

    if args.generation_backend == "transformer_bon":
        if args.scenario != Scenario.codegeneration:
            parser.error("Transformer BoN currently supports only codegeneration")
        required = ["bon_model_path", "bon_output_dir"]
        if args.bon_scoring_backend == "transformer":
            required.append("bon_checkpoint_path")
        missing = [name for name in required if not getattr(args, name)]
        if missing:
            parser.error(
                "Transformer BoN requires: "
                + ", ".join(f"--{name}" for name in missing)
            )
        if args.bon_scoring_backend == "prm" and not args.bon_prm_model_path:
            parser.error(
                "--bon_scoring_backend prm requires --bon_prm_model_path/--bon_prm_path"
            )
        if args.bon_N < 1:
            parser.error("--bon_N must be at least 1")
        if args.bon_scoring_batch_size < 1:
            parser.error("--bon_scoring_batch_size must be at least 1")
        if args.bon_candidate_batch_size < 1:
            parser.error("--bon_candidate_batch_size must be at least 1")
        if args.bon_scoring_backend == "prm":
            if args.bon_prm_max_length < 1:
                parser.error("--bon_prm_max_length must be at least 1")
            if args.bon_prm_tensor_parallel_size < 1:
                parser.error("--bon_prm_tensor_parallel_size must be at least 1")
            if not args.bon_prm_phase_separator:
                parser.error("--bon_prm_phase_separator must not be empty")
            if args.bon_prm_gpus and str(args.bon_prm_device).lower() == "cpu":
                parser.error("--bon_prm_device=cpu cannot be combined with --bon_prm_gpus")
        if not 1 <= args.pass_k <= args.bon_N:
            parser.error("--pass_k must satisfy 1 <= K <= --bon_N")
        if args.bon_resume and args.bon_overwrite:
            parser.error("--bon_resume and --bon_overwrite are mutually exclusive")
        if (
            args.continue_existing or args.continue_existing_with_eval
        ) and not args.bon_resume:
            parser.error(
                "LiveCodeBench continuation with Transformer BoN also requires "
                "--bon_resume"
            )
        if args.bon_chat_template != "qwen3" and args.bon_enable_thinking is not None:
            parser.error(
                "--bon_enable_thinking is only valid with --bon_chat_template qwen3"
            )
        if args.use_cache:
            parser.error("Use --bon_resume instead of --use_cache with Transformer BoN")
        args.bon_enable_thinking = (
            True
            if args.bon_chat_template == "qwen3"
            and args.bon_enable_thinking is None
            else args.bon_enable_thinking
        )
        args.n = args.pass_k
        args.temperature = args.bon_temperature
        if args.ns is None:
            args.ns = sorted(
                {
                    value
                    for value in (1, 2, 4, 8, 16, 32, args.bon_N)
                    if 1 <= value <= args.bon_N
                }
            )
        else:
            if not args.ns or any(value < 1 or value > args.bon_N for value in args.ns):
                parser.error("every --ns value must satisfy 1 <= n <= --bon_N")
            args.ns = sorted(set(args.ns))

        base_repr = args.bon_model_repr or Path(args.bon_model_path).name
        args.bon_effective_model_repr = (
            f"{base_repr}-bonN{args.bon_N}"
        )

    return args


def test():
    args = get_args()
    print(args)


if __name__ == "__main__":
    test()
