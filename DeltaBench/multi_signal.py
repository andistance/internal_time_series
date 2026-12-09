"""Reference multi-signal forward/aggregation at fixed DeltaBench sections.

No generation or entropy-based phase partitioning: every original section gets
one value-model prediction, using the existing multi-signal checkpoint runtime.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
from types import SimpleNamespace


def section_records(sections, offsets, logits, probs, entropies, attention,
                    signal, prune_percent):
    """Reference max-overlap assignment, global pruning and signal reductions."""
    signal = 'prob' if signal == 'gprob' else signal
    if signal not in ('logit', 'prob', 'entropy'):
        raise ValueError('Unknown multi-signal feature')
    if not 0 <= prune_percent <= 100:
        raise ValueError('Pruning percentage must be in [0, 100]')
    if any(len(values) != len(offsets) for values in (logits, probs, entropies, attention)):
        raise ValueError('Multi-signal token count mismatch')
    spans, cursor = [], 0
    for section in sections:
        spans.append((cursor, cursor + len(section)))
        cursor += len(section) + 2
    buckets = [[] for _ in sections]
    for index, (start, end) in enumerate(offsets):
        overlaps = [max(0, min(end, right) - max(start, left)) for left, right in spans]
        if overlaps and max(overlaps) > 0:
            buckets[overlaps.index(max(overlaps))].append(index)
    valid = [i for i, value in enumerate(attention) if value is not None and math.isfinite(float(value))]
    if prune_percent > 0 and not valid:
        raise ValueError('Attention pruning requested but closing-marker attention is unavailable')
    ranked = sorted(valid, key=lambda i: (float(attention[i]), i))
    retained = set(ranked[math.ceil(len(valid) * prune_percent / 100):]) if prune_percent > 0 else set(range(len(offsets)))
    source = {'logit': logits, 'prob': probs, 'entropy': entropies}[signal]
    records = []
    for section, bucket in zip(sections, buckets):
        indices = [i for i in bucket if i in retained]
        values = [float(source[i]) for i in indices if source[i] is not None]
        if not indices or not values or any(not math.isfinite(value) for value in values):
            raise ValueError('Section has no valid finite signal tokens; refusing truncation or renumbering')
        value = (math.exp(sum(math.log(max(v, 1e-30)) for v in values) / len(values))
                 if signal == 'prob' else sum(values) / len(values))
        records.append(dict(step=section, first_token_index=min(indices), token_avg_confidence=value))
    return records


def forward_signals(helper, model, tokenizer, question, text, args, torch):
    """Use build_data/7's forward and sampling reductions without cropping CoT.

    The reference helper's extract_one crops to a <think> span. DeltaBench must
    score all supplied sections, so call its lower-level forward directly and
    use a closing-marker attention query without adding it to scored tokens.
    """
    thinking = args.enable_thinking
    if isinstance(thinking, str):
        thinking = thinking == 'true'
    prompt = helper.build_prompt(question, tokenizer, thinking)
    prefix = tokenizer(prompt, add_special_tokens=False).input_ids
    response = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(response.input_ids)
    closing = tokenizer.encode('</think>', add_special_tokens=False)
    if not prefix or not ids:
        raise ValueError('Multi-signal prompt/response must have tokens')
    # Keep response tokenization/offsets exact; the forced query is unscored.
    suffix = [] if closing and ids[-len(closing):] == closing else closing
    response_ids = ids + suffix
    allids = list(prefix) + response_ids
    if len(allids) > args.max_scoring_length:
        raise ValueError(f'Multi-signal input has {len(allids)} tokens, exceeds max_scoring_length; not truncated')
    think_pos = len(allids) - len(closing) if closing else None
    inputs = torch.tensor([allids], dtype=torch.long, device=helper.input_device(model))
    rows, hooks = [], []

    def capture(_module, _inputs, output):
        if think_pos is None or not isinstance(output, (tuple, list)) or len(output) < 2:
            return output
        weights = output[1]
        if weights is None or not torch.is_tensor(weights) or weights.ndim != 4 or think_pos >= weights.shape[-2]:
            return output
        rows.append(weights[0, :, think_pos, :].detach().to('cpu'))
        return (output[0], None, *output[2:]) if isinstance(output, tuple) else [output[0], None, *output[2:]]

    patched = helper._install_chunked_attention(model, think_pos, rows)
    try:
        patched_ids = {id(module) for module, _ in patched}
        for name, module in model.named_modules():
            if name.endswith('self_attn') and id(module) not in patched_ids:
                hooks.append(module.register_forward_hook(capture))
        with torch.inference_mode():
            logits, probs, entropies = helper._forward_signals_in_chunks(
                model, inputs, len(prefix), response_ids,
                SimpleNamespace(temperature=args.forward_temperature, top_p=args.forward_top_p,
                                top_k=args.forward_top_k), rows, use_compat_hooks=bool(hooks))
    finally:
        for hook in hooks:
            hook.remove()
        helper._restore_chunked_attention(patched)
    if any(len(values) != len(response_ids) for values in (logits, probs, entropies)):
        raise ValueError('Reference forward returned an incorrect signal token count')
    attention = [None] * len(ids)
    if rows:
        mean = torch.stack([row.float().mean(dim=0) for row in rows]).mean(dim=0)
        attention = [float(mean[len(prefix) + i]) for i in range(len(ids))]
    return response.offset_mapping, logits[:len(ids)], probs[:len(ids)], entropies[:len(ids)], attention


class MultiSignalTransformerScorer:
    def __init__(self, args):
        if __package__:
            from .discriminative import mrben_scoring
        else:
            from discriminative import mrben_scoring
        runtime_args = copy.copy(args)
        if not runtime_args.legacy_script_path:
            runtime_args.legacy_script_path = str(Path(__file__).resolve().parents[1] / 'scripts'
                / '3_best_of_n_via_phases_scores_qwen_vllm_multi_signal.py')
        self.base = mrben_scoring().TransformerScorer(runtime_args)
        self.args = args
        self.helper = self.base.legacy.load_transformers_forward_reference()

    def score(self, question, sections):
        base, args = self.base, self.args
        arrays = forward_signals(self.helper, base.confidence_model, base.tokenizer,
                                question, '\n\n'.join(sections), args, base.torch)
        records = section_records(sections, *arrays, args.transformer_signal,
                                  args.transformer_useless_token_percent)
        from scripts.transformer_bon.value_features import build_value_features
        features = base.normalizer.transform_one(build_value_features(
            base.legacy, {'steps': records}, base.transformer_type))
        tensor = base.torch.from_numpy(features).unsqueeze(0)
        device = getattr(base.model, 'input_device', base.device)
        with base.torch.inference_mode():
            predictions = base.model(tensor.to(device), attention_mask=base.torch.ones(
                1, len(sections), dtype=base.torch.bool, device=device))
        return predictions[0].detach().cpu().tolist()
