"""Reference-compatible teacher-forced signals, without attention extraction."""
from __future__ import annotations

import importlib.util
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@lru_cache(None)
def reference():
    path = ROOT / "build_data/7_forward_multi_signal_time_series_based_on_existing_phases_vllm_qwen.py"
    spec = importlib.util.spec_from_file_location("_ablation2_forward_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pieces_for_text(tokenizer, text, ids=None):
    """Fast offsets where available; retain the original robust byte alignment fallback."""
    try:
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        if ids is None or list(encoded.input_ids) == list(ids):
            pieces = [dict(token_index=i, char_start=int(a), char_end=int(b))
                      for i, (a, b) in enumerate(encoded.offset_mapping)]
            return list(encoded.input_ids), pieces
    except (NotImplementedError, TypeError, AttributeError):
        pass
    if ids is None:
        ids = tokenizer(text, add_special_tokens=False).input_ids
    path = ROOT / "scripts/3_best_of_n_via_phases_scores_qwen.py"
    # Reuse the exact byte/character alignment implementation, not T prefix decodes.
    from importlib import import_module
    original = import_module("scripts.3_best_of_n_via_phases_scores_qwen")
    decoded, pieces = original.build_token_pieces_with_char_spans(ids, tokenizer)
    if decoded != text:
        raise ValueError("Tokenizer cannot align saved response text exactly")
    return list(ids), pieces


def token_pieces_from_ids(ids, tokenizer):
    """Use the repository's linear ByteLevel decoder, including special IDs.

    It preserves the original repeated-prefix character span convention without
    decoding 1+2+...+T tokens. Unsupported decoders keep its compatibility path.
    """
    from scripts.transformer_bon.phase_structure import decode_spans
    text, spans = decode_spans(ids, tokenizer)
    return text, [dict(token_index=i, token_id=int(token), char_start=int(span[0]), char_end=int(span[1]))
                  for i, (token, span) in enumerate(zip(ids, spans))]


def step_confidences_fast(text, token_pieces, token_logprobs, sep="\n\n"):
    from importlib import import_module
    # Same overlap/tie rule and arithmetic reduction; indexed step lookup
    # avoids scanning every step for every token in 40960-token candidates.
    module = import_module("build_data.1_generate_internal_time_series_with_phases_vllm_qwen")
    return module.compute_step_confidences(text, token_pieces, token_logprobs, sep)


def load_model(args):
    import torch
    from transformers import AutoModelForCausalLM
    helper = reference()
    kwargs = dict(trust_remote_code=args.trust_remote_code,
                  torch_dtype=helper.dtype(args.dtype, torch), low_cpu_mem_usage=True,
                  attn_implementation="sdpa")
    # Same single-process multi-GPU device-map fallback as the reference. A
    # torch.distributed TP plan cannot be initialized by merely setting tp_size.
    if args.tp_size > 1:
        kwargs["device_map"] = "auto"
    elif torch.cuda.is_available():
        kwargs["device_map"] = {"": 0}
    return AutoModelForCausalLM.from_pretrained(args.model_path, **kwargs).eval()


def forward(record, tokenizer, model, args):
    """All response tokens, one backbone pass and bounded vocabulary projections.

    prob preserves original unfiltered selected-token probability. logit and
    entropy use the reference helper's temperature/top-p/top-k definitions.
    No synthetic closing marker or attention-pruning pass is necessary: neither
    can change any preceding token distribution in a causal model.
    """
    import torch
    helper = reference()
    text = record["full_output"]
    ids, pieces = pieces_for_text(tokenizer, text, record.get("response_token_ids"))
    prompt = helper.build_prompt(record["problem"], tokenizer, args.enable_thinking, args.prompt_format)
    pids = record.get("prompt_token_ids")
    if pids is None:
        pids = tokenizer(prompt, add_special_tokens=args.prompt_format == "plain").input_ids
    if not pids or not ids:
        raise ValueError("Empty prompt or response")
    backbone, head = helper._backbone_and_lm_head(model)
    device = helper.input_device(model)
    head_device = helper._module_device(head) or device
    arrays = {key: [] for key in ("prob", "logit", "entropy")}
    with torch.inference_mode():
        inp = torch.tensor([list(pids) + ids], device=device)
        result = backbone(inp, use_cache=False, output_attentions=False, return_dict=True)
        hidden = result.last_hidden_state
        first = len(pids) - 1
        for start in range(0, len(ids), args.logit_chunk_size):
            targets = ids[start:start + args.logit_chunk_size]
            logits = head(hidden[0, first + start:first + start + len(targets)].to(head_device)).float()
            indices = torch.tensor(targets, device=logits.device)
            raw = torch.softmax(logits, -1).gather(-1, indices[:, None]).squeeze(-1)
            # The default full-distribution case avoids a full vocabulary sort
            # per token, matching the reference within floating-point roundoff.
            if args.top_p == 1.0:
                lp = torch.log_softmax(logits / args.temperature, -1)
                selected = lp.gather(-1, indices[:, None]).squeeze(-1)
                if args.top_k:
                    terms = lp.topk(min(args.top_k, lp.shape[-1]), dim=-1).values
                else:
                    terms = lp
                ent = -(terms.exp() * terms).sum(-1)
                lgs, ens = selected.cpu().tolist(), ent.cpu().tolist()
            else:
                lgs, _, ens = helper.sampling_signals_from_logits(logits, targets, args.temperature, args.top_p, args.top_k)
            arrays["prob"].extend(raw.cpu().tolist())
            arrays["logit"].extend(lgs)
            arrays["entropy"].extend(ens)
        del hidden, result, inp
    return arrays, pieces, ids


