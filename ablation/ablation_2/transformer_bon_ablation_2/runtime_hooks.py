"""Scoped runtime substitutions; legacy scripts and services are never edited."""
from __future__ import annotations

import ast
from pathlib import Path
import sys

import numpy as np

from ..schema import features, step_token_ends
from ..signals import pieces_for_text
from ..attention import regression_forward

ROOT = Path(__file__).resolve().parents[3]


def initialize(g, multi=False):
    name = "3_best_of_n_via_phases_scores_qwen_vllm_multi_signal.py" if multi else "3_best_of_n_via_phases_scores_qwen.py"
    source = ROOT / "scripts" / name
    # Preserve original resource resolution while executing in an importable,
    # isolated package module (vLLM spawn children can import these functions).
    own_file = g["__file__"]
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    tree.body = [node for node in tree.body if not (isinstance(node, ast.If)
                 and isinstance(node.test, ast.Compare) and isinstance(node.test.left, ast.Name)
                 and node.test.left.id == "__name__")]
    g["__file__"] = str(source)
    exec(compile(tree, str(source), "exec"), g)
    # The shared phase workers load this path via spec_from_file_location,
    # which has no package context. Supply the absolute-import bridge rather
    # than runtime_prob/runtime_multi's package-relative bootstrap.
    g["__file__"] = str(Path(own_file).with_name("legacy_multi.py" if multi else "legacy_prob.py"))
    g["SmallTransformerEncoderValueModel"].forward = regression_forward
    if multi:
        # The probability evaluator already handles both sigmoid and two-logit
        # softmax checkpoints (exact affine margin collapse). Reuse that loader
        # for all three token training heads; the old multi-signal loader only
        # supports a scalar regression checkpoint.
        single_source = ROOT / "scripts/3_best_of_n_via_phases_scores_qwen.py"
        loader_tree = ast.parse(single_source.read_text(encoding="utf-8"))
        loader = next(n for n in loader_tree.body if isinstance(n, ast.FunctionDef) and n.name == "load_value_components")
        exec(compile(ast.Module(body=[loader], type_ignores=[]), str(single_source), "exec"), g)
    original_prepare = g["build_prepared_record"]
    original_attach = g["attach_phase_scores_to_steps"]
    original_load = g["load_value_components"]
    original_parse = g["parse_args"]
    if not multi:
        from ..signals import token_pieces_from_ids, step_confidences_fast
        g["build_token_pieces_with_char_spans"] = token_pieces_from_ids
        g["compute_step_confidences"] = step_confidences_fast

    def check_parameters(metadata, args):
        parameters = metadata.get("signal_parameters") or {}
        if metadata.get("signal") == "prob":
            return
        for name, default in (("temperature", 1.), ("top_p", 1.), ("top_k", 0)):
            actual = getattr(args, "forward_" + name, default)
            if name in parameters and actual != parameters[name]:
                raise ValueError(f"Token {name} differs from training: {actual} vs {parameters[name]}")

    def augment(prepared, values, pieces):
        values = np.asarray(values, dtype=np.float32)
        if not len(values) or not np.isfinite(values).all():
            raise ValueError("Invalid token signal; reuse a matching finite reference trace")
        ends = step_token_ends(prepared["full_output"], prepared["steps"], pieces)
        for step, end in zip(prepared["steps"], ends):
            step["_token_end_index"] = end
        prepared["token_values"] = values.tolist()
        prepared["state_granularity"] = "token"
        return prepared

    def build_prepared_record(generation_record, tokenizer, *args, **kwargs):
        prepared = original_prepare(generation_record, tokenizer, *args, **kwargs)
        if multi:
            _, pieces = pieces_for_text(tokenizer, prepared["full_output"], generation_record["response_token_ids"])
        else:
            _, pieces = g["build_token_pieces_with_char_spans"](generation_record["response_token_ids"], tokenizer)
        if multi:
            signal = kwargs.get("signal", args[1] if len(args) > 1 else "prob")
            if signal == "entropy":
                values = generation_record["token_entropies"]
            elif signal == "logit":
                values = generation_record.get("token_logits", generation_record["token_logprobs"])
            else:
                values = [np.exp(x) if x is not None else np.nan for x in generation_record["token_logprobs"]]
        else:
            values = [np.exp(x) if x is not None else np.nan for x in generation_record["token_logprobs"]]
        return augment(prepared, values, pieces)

    def build_value_features(prepared, transformer_type="bidirectional"):
        if prepared.get("state_granularity") != "token" or "token_values" not in prepared:
            raise ValueError("Step-state prepared cache cannot be used by a token model; use a new output directory")
        if len(prepared["token_values"]) != prepared.get("num_generated_tokens"):
            raise ValueError("Prepared token trace belongs to a different generation budget; use a fresh prepared cache")
        return features(prepared["token_values"], transformer_type,
                        position_mode=g.get("TOKEN_POSITION_MODE", "relative"))

    def attach_phase_scores_to_steps(steps, phase_ranges, predictions):
        step_predictions = []
        for step in steps:
            end = step.pop("_token_end_index", None)
            if end is None or not 0 < end <= len(predictions):
                raise ValueError("Missing exact token endpoint in prepared step")
            value = float(predictions[end - 1])
            step["trajectory_model_step_score"] = value
            step_predictions.append(value)
        return original_attach(steps, phase_ranges, step_predictions)

    def load_value_components(args):
        checkpoint = Path(args.checkpoint_path).resolve()
        path = Path(args.training_metrics_json) if args.training_metrics_json else Path(g["infer_training_metrics_path"](checkpoint))
        metadata = g["load_json"](path)
        if metadata.get("state_granularity") != "token":
            raise ValueError("A token-state checkpoint and its token training metrics.json are required")
        requested = getattr(args, "transformer_signal", "prob")
        if requested != metadata.get("signal"):
            raise ValueError(f"Checkpoint signal {metadata.get('signal')} differs from requested {requested}")
        check_parameters(metadata, args)
        g["TOKEN_POSITION_MODE"] = metadata.get("position_mode", "relative")
        return original_load(args)

    def parse_args():
        args = original_parse()
        checkpoint = Path(args.checkpoint_path).resolve()
        metrics_path = Path(args.training_metrics_json) if args.training_metrics_json else Path(g["infer_training_metrics_path"](checkpoint))
        metadata = g["load_json"](metrics_path)
        if metadata.get("state_granularity") != "token":
            raise ValueError("Use a token-state checkpoint and its training metadata")
        if metadata.get("signal") != getattr(args, "transformer_signal", "prob"):
            raise ValueError("Selected signal does not match token checkpoint metadata")
        check_parameters(metadata, args)
        g["TOKEN_POSITION_MODE"] = metadata.get("position_mode", "relative")
        if multi:
            # The original standalone script normally writes every combination.
            # A token checkpoint has exactly one input signal: score only it.
            g["STEP_SIGNAL_CHOICES"] = (args.transformer_signal,)
            if any(float(x) != 0 for x in args.useless_token_percent) or args.transformer_useless_token_percent != 0:
                raise ValueError("Token granularity ablation requires unpruned input")
        return args

    g.update(build_prepared_record=build_prepared_record,
             build_value_features=build_value_features,
             attach_phase_scores_to_steps=attach_phase_scores_to_steps,
             load_value_components=load_value_components, parse_args=parse_args)
    if multi:
        from types import SimpleNamespace
        from ..signals import reference, load_model as load_forward_model

        def load_transformers_forward_reference():
            # No attention pruning is requested; keep the reference utilities,
            # but load SDPA instead of its attention-extracting eager backbone.
            return SimpleNamespace(**{**vars(reference()), "load_model": load_forward_model})

        def load_entropy_model(args):
            adapted = g["make_transformers_forward_args"](args, int(args.tensor_parallel_size))
            return load_forward_model(adapted)

        original_transformer = g["build_transformer_prepared_record"]
        original_run_forward = g["run_transformers_signal_preparation"]

        def run_transformers_signal_preparation(args, generation_records, paths, by_combo):
            previous = g["STEP_SIGNAL_CHOICES"]
            g["STEP_SIGNAL_CHOICES"] = tuple(dict.fromkeys(signal for signal, _ in paths))
            try:
                return original_run_forward(args, generation_records, paths, by_combo)
            finally:
                g["STEP_SIGNAL_CHOICES"] = previous

        def extract_transformer_signal_base(record, tokenizer, model, helper, forward_args):
            from ..signals import forward
            from types import SimpleNamespace
            parameters = SimpleNamespace(temperature=forward_args.temperature, top_p=forward_args.top_p,
                top_k=forward_args.top_k, logit_chunk_size=32, enable_thinking=forward_args.enable_thinking,
                prompt_format=getattr(forward_args, "prompt_format", "qwen"))
            arrays, pieces, ids = forward(record, tokenizer, model, parameters)
            return dict(record=record, full_output=record["full_output"], response_token_ids=ids,
                        token_pieces=pieces, token_logits=arrays["logit"], token_probs=arrays["prob"],
                        token_entropies=arrays["entropy"], token_attention_scores=[None] * len(ids),
                        phase_token_offset=0)

        def build_transformer_prepared_record(base, args, signal, useless_token_percent):
            if float(useless_token_percent) != 0:
                raise ValueError("Token ablation does not prune token positions")
            # Bypass the step-only prefix shortcut: tokenize/align the saved
            # response itself, then retain the same phase selection algorithm.
            base = dict(base, record={k: v for k, v in base["record"].items() if k != "_bon_source_structure"})
            prepared = original_transformer(base, args, signal, 0.)
            key = {"prob": "token_probs", "logit": "token_logits", "entropy": "token_entropies"}[signal]
            return augment(prepared, base[key], base["token_pieces"])

        g.update(extract_transformer_signal_base=extract_transformer_signal_base,
                 build_transformer_prepared_record=build_transformer_prepared_record,
                 load_transformers_forward_reference=load_transformers_forward_reference,
                 load_entropy_model=load_entropy_model,
                 run_transformers_signal_preparation=run_transformers_signal_preparation,
                 # Some vLLM versions expose raw selected scores under the
                 # logit key. Always teacher-force the reference definition,
                 # so training and evaluation cannot silently use different signals.
                 generation_records_have_vllm_signals=lambda records: False)
