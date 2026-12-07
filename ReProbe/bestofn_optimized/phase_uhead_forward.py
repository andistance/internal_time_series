"""Memory-aware teacher-forcing feature extraction for saved rollouts."""

from __future__ import annotations

import argparse
import gc
import importlib
import os
import types
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from bestofn_optimized.phase_uhead_io import (
    RolloutJob,
    build_prompt,
    has_forward_cache,
    read_score_cache,
    remove_forward_cache,
    save_forward_cache,
    save_score_cache,
)


def _torch_dtype(name: str, torch):
    mapping = {
        "auto": "auto",
        "float16": torch.float16,
        "fp16": torch.float16,
        "half": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    key = str(name).lower()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype: {name}")
    return mapping[key]


def _module_device(module):
    try:
        return next(module.parameters()).device
    except StopIteration:
        return None


def _input_device(model):
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        return next(model.parameters()).device


def _backbone_and_lm_head(model):
    backbone = getattr(model, "model", None)
    if backbone is None or backbone is model:
        backbone = getattr(model, "transformer", None)
    if backbone is None:
        raise RuntimeError("Base model does not expose a transformer backbone")
    try:
        lm_head = model.get_output_embeddings()
    except Exception:
        lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        raise RuntimeError("Base model does not expose an output projection")
    return backbone, lm_head


def load_base_model(args: Any):
    import torch
    from transformers import AutoModelForCausalLM

    kwargs: Dict[str, Any] = {
        "trust_remote_code": bool(args.trust_remote_code),
        "torch_dtype": _torch_dtype(args.dtype, torch),
        "low_cpu_mem_usage": True,
        "attn_implementation": "eager",
    }
    backend = "single_gpu"
    if int(args.worker_tp_size) > 1:
        # Native Transformers TP is preferred when the runtime was launched
        # with a compatible distributed environment.  A balanced multi-GPU
        # device map is the compatibility path used by the existing forward
        # script and still keeps one model replica inside the requested group.
        try:
            native_kwargs = dict(kwargs)
            native_kwargs["tp_plan"] = "auto"
            model = AutoModelForCausalLM.from_pretrained(args.model_path, **native_kwargs)
            return model.eval(), "transformers_tp"
        except Exception:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            kwargs["device_map"] = "balanced"
            backend = "balanced_model_parallel"
    elif torch.cuda.is_available():
        kwargs["device_map"] = {"": 0}
    else:
        kwargs["device_map"] = None
        backend = "cpu"

    try:
        model = AutoModelForCausalLM.from_pretrained(args.model_path, **kwargs)
    except TypeError:
        kwargs.pop("attn_implementation", None)
        model = AutoModelForCausalLM.from_pretrained(args.model_path, **kwargs)
    return model.eval(), backend


def _all_feature_extractors(uncertainty_head) -> List[Any]:
    root = uncertainty_head.feature_extractor
    children = getattr(root, "_feature_extractors", None)
    return list(children) if children is not None else [root]


def _normalize_layers(layers: Iterable[int], num_layers: int) -> List[int]:
    normalized = []
    for value in layers:
        layer = int(value)
        if layer < 0:
            layer += num_layers
        if not 0 <= layer < num_layers:
            raise ValueError(f"Feature extractor layer {value} outside model layers")
        normalized.append(layer)
    return normalized


def _feature_requirements(uncertainty_head, model) -> Dict[str, Any]:
    extractors = _all_feature_extractors(uncertainty_head)
    num_layers = int(model.config.num_hidden_layers)
    attention_layers: set[int] = set()
    hidden_state_layers: set[int] = set()
    max_history = 0
    need_lookback = False
    supported = {
        "FeatureExtractorBasicAttention",
        "FeatureExtractorBasicHiddenStates",
        "FeatureExtractorTokenProbabilities",
        "FeatureExtractorTokenProbabilitiesFromLayers",
        "FeatureExtractorTokenSimilaritiesAdjacentLayers",
        "FinalOutputRanks",
        "FeatureExtractorLookbackLens",
    }
    for extractor in extractors:
        name = extractor.__class__.__name__
        if name not in supported:
            raise NotImplementedError(
                f"Phase forward does not yet support UHead feature extractor {name}"
            )
        if name == "FeatureExtractorBasicAttention":
            layers = _normalize_layers(extractor._layer_nums, num_layers)
            attention_layers.update(layers)
            max_history = max(max_history, int(extractor._attn_history_sz))
        elif name == "FeatureExtractorLookbackLens":
            attention_layers.update(range(num_layers))
            need_lookback = True
        elif name in {
            "FeatureExtractorBasicHiddenStates",
            "FeatureExtractorTokenProbabilitiesFromLayers",
            "FeatureExtractorTokenSimilaritiesAdjacentLayers",
            "FinalOutputRanks",
        }:
            for value in extractor._layer_nums:
                layer = int(value)
                if layer < 0:
                    layer += num_layers + 1
                if not 0 <= layer <= num_layers:
                    raise ValueError(
                        f"Hidden-state feature extractor layer {value} outside "
                        f"the model hidden-state tuple"
                    )
                hidden_state_layers.add(layer)
    return {
        "extractors": extractors,
        "attention_layers": attention_layers,
        "hidden_state_layers": hidden_state_layers,
        "max_history": max_history,
        "need_lookback": need_lookback,
        "need_hidden_states": bool(hidden_state_layers),
    }


class _SelectedHiddenStates:
    """Tuple-compatible view over only the hidden states requested by UHead."""

    def __init__(self, values: Mapping[int, Any], count: int):
        self._values = values
        self._count = int(count)

    def __getitem__(self, index: int):
        normalized = int(index)
        if normalized < 0:
            normalized += self._count
        if not 0 <= normalized < self._count:
            raise IndexError(index)
        try:
            return self._values[normalized]
        except KeyError as exc:
            raise RuntimeError(
                f"Hidden state {index} was not requested by the UHead"
            ) from exc


def _hidden_state_tensor(output):
    import torch

    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)) and output and torch.is_tensor(output[0]):
        return output[0]
    raise RuntimeError("A hidden-state hook received an unsupported module output")


def _install_selected_hidden_state_hooks(backbone, layers: Iterable[int], store: Dict[int, Any]):
    """Capture only requested entries from Transformers' hidden_states tuple.

    For decoder-only Transformers models, entry zero is the embedding output,
    entries 1..N-1 are intermediate decoder-layer outputs, and entry N (also
    -1) is the final normalization output.  Values are copied to CPU inside
    the hook so no requested hidden state remains resident on a GPU.
    """

    requested = set(int(layer) for layer in layers)
    if not requested:
        return []

    decoder_layers = getattr(backbone, "layers", None)
    embedding = getattr(backbone, "embed_tokens", None)
    final_norm = getattr(backbone, "norm", None)
    if decoder_layers is None or embedding is None or final_norm is None:
        raise RuntimeError(
            "The loaded model backbone does not expose layers, embed_tokens, and norm "
            "needed for selective hidden-state capture"
        )

    num_layers = len(decoder_layers)
    if any(layer < 0 or layer > num_layers for layer in requested):
        raise ValueError("Requested hidden-state index outside the model hidden-state tuple")

    handles = []

    def capture(index: int):
        def hook(_module, _inputs, output):
            store[index] = _hidden_state_tensor(output).detach().to("cpu")

        return hook

    if 0 in requested:
        handles.append(embedding.register_forward_hook(capture(0)))
    for hidden_index in sorted(requested):
        if 1 <= hidden_index < num_layers:
            handles.append(
                decoder_layers[hidden_index - 1].register_forward_hook(
                    capture(hidden_index)
                )
            )
    if num_layers in requested:
        handles.append(final_norm.register_forward_hook(capture(num_layers)))
    return handles


def _remove_hooks(handles) -> None:
    for handle in handles:
        handle.remove()


def _install_compact_qwen_attention(
    model,
    capture_layers: Sequence[int],
    history_size: int,
    prompt_length: int,
    query_chunk_size: int,
    attention_store: Dict[int, Any],
    lookback_store: Dict[int, Any],
):
    """Patch Qwen attention and retain only UHead's compact signals.

    Full attention weights are still used transiently for one query chunk to
    compute the normal attention output, but a quadratic matrix is never kept
    for a complete layer or returned by the model.
    """
    import torch

    capture_layers = set(int(value) for value in capture_layers)
    modules = [
        module
        for name, module in model.named_modules()
        if name.endswith("self_attn")
    ]
    patched = []
    for layer_index, module in enumerate(modules):
        required = ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")
        if not all(hasattr(module, item) for item in required) or not hasattr(module, "head_dim"):
            continue
        try:
            source = importlib.import_module(module.__class__.__module__)
            apply_rope = getattr(source, "apply_rotary_pos_emb")
            repeat_kv = getattr(source, "repeat_kv")
        except Exception:
            continue
        original = module.forward

        def make_forward(current_layer, original_forward, apply_rope_fn, repeat_kv_fn):
            def compact_forward(
                self,
                hidden_states,
                position_embeddings=None,
                attention_mask=None,
                past_key_values=None,
                past_key_value=None,
                **kwargs,
            ):
                if (
                    position_embeddings is None
                    or past_key_values is not None
                    or past_key_value is not None
                ):
                    return original_forward(
                        hidden_states,
                        position_embeddings=position_embeddings,
                        attention_mask=attention_mask,
                        past_key_values=past_key_values,
                        past_key_value=past_key_value,
                        **kwargs,
                    )

                input_shape = hidden_states.shape[:-1]
                hidden_shape = (*input_shape, -1, self.head_dim)
                query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
                key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
                value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                cos, sin = position_embeddings
                query_states, key_states = apply_rope_fn(query_states, key_states, cos, sin)
                key_states = repeat_kv_fn(key_states, self.num_key_value_groups)
                value_states = repeat_kv_fn(value_states, self.num_key_value_groups)

                batch_size, heads, query_length, _ = query_states.shape
                key_length = key_states.shape[-2]
                attn_output = torch.empty_like(query_states)
                compact = None
                lookback = None
                if current_layer in capture_layers and history_size > 0:
                    compact = torch.empty(
                        (batch_size, query_length, history_size, heads),
                        dtype=query_states.dtype,
                        device="cpu",
                    )
                if current_layer in capture_layers and lookback_store is not None:
                    lookback = torch.empty(
                        (batch_size, query_length, heads, 2),
                        dtype=torch.float32,
                        device="cpu",
                    )

                scale = getattr(self, "scaling", self.head_dim ** -0.5)
                for query_start in range(0, query_length, query_chunk_size):
                    query_end = min(query_start + query_chunk_size, query_length)
                    query = query_states[:, :, query_start:query_end, :]
                    weights = torch.matmul(query, key_states.transpose(2, 3)) * scale
                    if attention_mask is not None:
                        mask = attention_mask
                        if torch.is_tensor(mask) and mask.ndim >= 3:
                            if mask.shape[-2] == query_length:
                                mask = mask[..., query_start:query_end, :key_length]
                            elif mask.shape[-2] == 1:
                                mask = mask[..., :, :key_length]
                            else:
                                mask = mask[..., : query_end - query_start, :key_length]
                        weights = weights + mask
                    weights = torch.softmax(weights, dim=-1, dtype=torch.float32).to(query_states.dtype)

                    if compact is not None:
                        query_positions = torch.arange(
                            query_start, query_end, device=weights.device
                        )
                        offsets = torch.arange(history_size, device=weights.device)
                        key_indices = query_positions[:, None] - offsets[None, :]
                        valid = key_indices >= 0
                        gather_indices = key_indices.clamp(min=0)
                        gather_indices = gather_indices[None, None].expand(
                            batch_size, heads, -1, -1
                        )
                        selected = torch.gather(weights, -1, gather_indices)
                        selected = selected * valid[None, None].to(selected.dtype)
                        compact[:, query_start:query_end] = (
                            selected.permute(0, 2, 3, 1).detach().cpu()
                        )
                    if lookback is not None:
                        boundary = min(prompt_length, key_length)
                        context_mass = weights[..., :boundary].sum(dim=-1)
                        generated_mass = weights[..., boundary:].sum(dim=-1)
                        lookback[:, query_start:query_end, :, 0] = (
                            context_mass.permute(0, 2, 1).detach().float().cpu()
                        )
                        lookback[:, query_start:query_end, :, 1] = (
                            generated_mass.permute(0, 2, 1).detach().float().cpu()
                        )
                    attn_output[:, :, query_start:query_end, :] = torch.matmul(
                        weights, value_states
                    )
                    del query, weights

                if compact is not None:
                    attention_store[current_layer] = compact
                if lookback is not None:
                    lookback_store[current_layer] = lookback
                attn_output = attn_output.transpose(1, 2).contiguous().reshape(*input_shape, -1)
                return self.o_proj(attn_output), None

            return compact_forward

        module.forward = types.MethodType(
            make_forward(layer_index, original, apply_rope, repeat_kv), module
        )
        patched.append((module, original))
    if capture_layers and len(patched) < len(modules):
        for module, original in patched:
            module.forward = original
        raise RuntimeError(
            "The loaded model exposes attention modules that cannot be patched for compact attention"
        )
    return patched


def _restore_attention(patched) -> None:
    for module, original in patched:
        module.forward = original


def _step_token_spans(job: RolloutJob, tokenizer, response_ids: Sequence[int]) -> List[Tuple[int, int]]:
    starts: List[int] = []
    indices_valid = True
    for step in job.steps:
        try:
            starts.append(int(step["first_token_index"]))
        except (KeyError, TypeError, ValueError):
            indices_valid = False
            break
    if indices_valid:
        indices_valid = bool(starts) and all(
            0 <= value < len(response_ids) for value in starts
        ) and all(left < right for left, right in zip(starts, starts[1:]))
    if indices_valid:
        ends = starts[1:] + [len(response_ids)]
        return list(zip(starts, ends))

    # Compatibility fallback for records without first_token_index.  Qwen's
    # fast tokenizer exposes offsets for the full response, avoiding the token
    # boundary changes caused by tokenizing each step independently.
    encoded = tokenizer(
        job.full_output,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    offsets = encoded.get("offset_mapping")
    if offsets is None or list(encoded["input_ids"]) != list(response_ids):
        raise ValueError("Cannot align steps to response tokens")
    spans: List[Tuple[int, int]] = []
    cursor = 0
    for step in job.steps:
        text = str(step.get("step", ""))
        position = job.full_output.find(text, cursor)
        if position < 0:
            stripped = text.strip()
            position = job.full_output.find(stripped, cursor)
            text = stripped
        if position < 0 or not text:
            raise ValueError("Cannot locate a step inside full_output")
        char_end = position + len(text)
        token_ids = [
            index
            for index, (start, end) in enumerate(offsets)
            if end > position and start < char_end
        ]
        if not token_ids:
            raise ValueError("A step maps to no response tokens")
        spans.append((token_ids[0], token_ids[-1] + 1))
        cursor = char_end
    return spans


def _project_top_values(hidden, lm_head, top_n: int, chunk_size: int, softmax_temperature=None):
    import torch

    device = _module_device(lm_head) or hidden.device
    chunks = []
    for start in range(0, hidden.shape[1], chunk_size):
        stop = min(start + chunk_size, hidden.shape[1])
        states = hidden[:, start:stop].to(device)
        logits = lm_head(states)
        if softmax_temperature is not None:
            logits = torch.softmax(logits.float() / float(softmax_temperature), dim=-1).to(states.dtype)
        chunks.append(logits.topk(int(top_n), dim=-1).values.detach().cpu())
        del states, logits
    return torch.cat(chunks, dim=1)


def _project_top_indices(hidden, lm_head, top_n: int, chunk_size: int):
    import torch

    device = _module_device(lm_head) or hidden.device
    chunks = []
    for start in range(0, hidden.shape[1], chunk_size):
        stop = min(start + chunk_size, hidden.shape[1])
        states = hidden[:, start:stop].to(device)
        logits = lm_head(states)
        chunks.append(logits.topk(int(top_n), dim=-1).indices.detach().cpu())
        del states, logits
    return torch.cat(chunks, dim=1)


def _adjacent_similarity_features(hidden_states, layers, lm_head, top_n, chunk_size):
    import torch
    import torch.nn.functional as functional

    device = _module_device(lm_head) or hidden_states[layers[0]].device
    previous = None
    features = []
    for layer in layers:
        current = _project_top_indices(hidden_states[layer][:, :-1], lm_head, top_n, chunk_size)
        if previous is not None:
            similarity_chunks = []
            for start in range(0, current.shape[1], chunk_size):
                stop = min(start + chunk_size, current.shape[1])
                current_embeddings = lm_head.weight[current[:, start:stop].to(device)]
                previous_embeddings = lm_head.weight[previous[:, start:stop].to(device)]
                similarity_chunks.append(
                    functional.cosine_similarity(
                        current_embeddings, previous_embeddings, dim=-1
                    ).detach().cpu()
                )
            features.append(torch.cat(similarity_chunks, dim=1))
        previous = current
    if not features:
        raise ValueError("Adjacent-layer similarity requires at least two layers")
    return torch.cat(features, dim=-1)


def _final_rank_features(input_ids, hidden_states, layers, lm_head, chunk_size):
    import torch

    sequence_length = input_ids.shape[1]
    features = torch.ones((1, sequence_length - 1, len(layers)), dtype=torch.float32)
    device = _module_device(lm_head) or hidden_states[layers[0]].device
    # Match the original extractor: feature position zero stays one, and
    # position j ranks input token j using the preceding hidden state.
    targets = input_ids[:, 1:-1]
    for feature_index, layer in enumerate(layers):
        hidden = hidden_states[layer][:, :-2]
        ranks = []
        for start in range(0, hidden.shape[1], chunk_size):
            stop = min(start + chunk_size, hidden.shape[1])
            states = hidden[:, start:stop].to(device)
            logits = lm_head(states).float()
            target = targets[:, start:stop].to(device)
            target_logits = logits.gather(-1, target.unsqueeze(-1))
            rank = (logits > target_logits).sum(dim=-1) + 1
            ranks.append(rank.detach().cpu())
            del states, logits, target_logits
        if ranks:
            features[:, 1:, feature_index] = 1.0 / torch.cat(ranks, dim=1).float()
    return features


def _build_features(
    requirements: Mapping[str, Any],
    model,
    input_ids,
    prompt_length: int,
    outputs,
    hidden_states,
    attention_store: Mapping[int, Any],
    lookback_store: Mapping[int, Any],
    args: Any,
):
    import torch

    _, lm_head = _backbone_and_lm_head(model)
    final_hidden = outputs.last_hidden_state
    num_layers = int(model.config.num_hidden_layers)
    feature_parts = []

    for extractor in requirements["extractors"]:
        name = extractor.__class__.__name__
        if name == "FeatureExtractorBasicAttention":
            layers = _normalize_layers(extractor._layer_nums, num_layers)
            history = int(extractor._attn_history_sz)
            missing = [layer for layer in layers if layer not in attention_store]
            if missing:
                raise RuntimeError(f"Missing compact attention for layers {missing}")
            stacked = torch.stack(
                [attention_store[layer][:, :-1, :history] for layer in layers], dim=-1
            )  # [B, T, history, heads, layers]
            if bool(extractor.pool):
                stacked = torch.amax(stacked, dim=-1)
            feature_parts.append(stacked.reshape(stacked.shape[0], stacked.shape[1], -1))
        elif name == "FeatureExtractorBasicHiddenStates":
            if hidden_states is None:
                raise RuntimeError("UHead requested hidden states but the model returned none")
            layers = list(extractor._layer_nums)
            feature_parts.append(
                torch.cat(
                    [hidden_states[layer][:, :-1].detach().cpu() for layer in layers], dim=-1
                )
            )
        elif name == "FeatureExtractorTokenProbabilities":
            values = _project_top_values(
                final_hidden[:, :-1],
                lm_head,
                int(extractor.top_n),
                int(args.logit_chunk_size),
                softmax_temperature=float(extractor.temperature),
            )
            if prompt_length > 1:
                values[:, : prompt_length - 1] = 0
            feature_parts.append(values)
        elif name == "FeatureExtractorTokenProbabilitiesFromLayers":
            if hidden_states is None:
                raise RuntimeError("Layer probabilities require hidden states")
            layers = list(extractor._layer_nums)
            feature_parts.append(
                torch.cat(
                    [
                        _project_top_values(
                            hidden_states[layer][:, :-1],
                            lm_head,
                            int(extractor.top_n),
                            int(args.logit_chunk_size),
                        )
                        for layer in layers
                    ],
                    dim=-1,
                )
            )
        elif name == "FeatureExtractorTokenSimilaritiesAdjacentLayers":
            if hidden_states is None:
                raise RuntimeError("Layer similarities require hidden states")
            feature_parts.append(
                _adjacent_similarity_features(
                    hidden_states,
                    list(extractor._layer_nums),
                    lm_head,
                    int(extractor.top_n),
                    int(args.logit_chunk_size),
                )
            )
        elif name == "FinalOutputRanks":
            if hidden_states is None:
                raise RuntimeError("Final-output ranks require hidden states")
            feature_parts.append(
                _final_rank_features(
                    input_ids,
                    hidden_states,
                    list(extractor._layer_nums),
                    lm_head,
                    int(args.logit_chunk_size),
                )
            )
        elif name == "FeatureExtractorLookbackLens":
            missing = [layer for layer in range(num_layers) if layer not in lookback_store]
            if missing:
                raise RuntimeError(f"Missing lookback attention for layers {missing}")
            per_layer = []
            for layer in range(num_layers):
                values = lookback_store[layer][:, :-1]  # [B, T, heads, 2]
                context = values[..., 0] / max(prompt_length, 1)
                positions = torch.arange(values.shape[1]).view(1, -1, 1)
                generated_denominator = (positions - prompt_length).clamp(min=1)
                generated = values[..., 1] / generated_denominator
                ratio = generated / (context + generated).clamp(min=1e-12)
                ratio[:, : prompt_length + 1] = 1.0
                per_layer.append(ratio)
            feature_parts.append(torch.stack(per_layer, dim=-2).reshape(1, final_hidden.shape[1] - 1, -1))
        else:
            raise NotImplementedError(name)

    features = torch.cat(feature_parts, dim=-1)
    expected_dim = int(model_feature_dim(requirements["extractors"]))
    if features.shape[-1] != expected_dim:
        raise RuntimeError(
            f"Extracted feature dimension {features.shape[-1]} != UHead dimension {expected_dim}"
        )
    cache_dtype = str(args.cache_dtype).lower()
    if cache_dtype in {"float16", "fp16", "half"}:
        features = features.to(torch.float16)
    elif cache_dtype in {"bfloat16", "bf16"}:
        features = features.to(torch.bfloat16)
    elif cache_dtype in {"float32", "fp32"}:
        features = features.to(torch.float32)
    elif cache_dtype != "auto":
        raise ValueError(f"Unsupported cache dtype: {args.cache_dtype}")
    return features.contiguous()


def model_feature_dim(extractors: Sequence[Any]) -> int:
    return sum(int(extractor.feature_dim()) for extractor in extractors)


def extract_rollout_features(job: RolloutJob, tokenizer, model, uncertainty_head, args: Any):
    import torch

    prompt = build_prompt(job.problem, tokenizer)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    response_ids = tokenizer(job.full_output, add_special_tokens=False)["input_ids"]
    if not prompt_ids or not response_ids:
        raise ValueError("Prompt or response tokenization is empty")
    all_ids = list(prompt_ids) + list(response_ids)
    if len(all_ids) > int(args.max_length):
        raise ValueError(
            f"Tokenized rollout length {len(all_ids)} exceeds --max_length={args.max_length}; "
            "truncation is disabled because it would invalidate step masks"
        )

    spans = _step_token_spans(job, tokenizer, response_ids)
    requirements = _feature_requirements(uncertainty_head, model)
    device = _input_device(model)
    input_ids = torch.tensor([all_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    attention_store: Dict[int, Any] = {}
    lookback_store: Dict[int, Any] = {} if requirements["need_lookback"] else None
    hidden_state_store: Dict[int, Any] = {}
    hidden_state_hooks = []
    patched = []
    try:
        backbone, _ = _backbone_and_lm_head(model)
        hidden_state_hooks = _install_selected_hidden_state_hooks(
            backbone,
            requirements["hidden_state_layers"],
            hidden_state_store,
        )
        patched = _install_compact_qwen_attention(
            model,
            requirements["attention_layers"],
            int(requirements["max_history"]),
            len(prompt_ids),
            int(args.attention_query_chunk_size),
            attention_store,
            lookback_store,
        )
        with torch.inference_mode():
            outputs = backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=False,
                output_attentions=False,
                use_cache=False,
                return_dict=True,
            )
            missing_hidden_states = (
                set(requirements["hidden_state_layers"]) - set(hidden_state_store)
            )
            if missing_hidden_states:
                raise RuntimeError(
                    "Failed to capture requested hidden states "
                    f"{sorted(missing_hidden_states)}"
                )
            hidden_states = None
            if requirements["need_hidden_states"]:
                hidden_states = _SelectedHiddenStates(
                    hidden_state_store,
                    int(model.config.num_hidden_layers) + 1,
                )
            features = _build_features(
                requirements,
                model,
                input_ids,
                len(prompt_ids),
                outputs,
                hidden_states,
                attention_store,
                lookback_store or {},
                args,
            )
    finally:
        _remove_hooks(hidden_state_hooks)
        _restore_attention(patched)

    feature_length = len(all_ids) - 1
    claim_masks = torch.zeros((len(spans), feature_length), dtype=torch.uint8)
    for step_index, (start, end) in enumerate(spans):
        feature_start = len(prompt_ids) + start - 1
        feature_end = len(prompt_ids) + end - 1
        if not (0 <= feature_start < feature_end <= feature_length):
            raise ValueError(
                f"Step {step_index} token span {(start, end)} maps outside feature sequence"
            )
        claim_masks[step_index, feature_start:feature_end] = 1
    if torch.any(claim_masks.sum(dim=1) == 0):
        raise ValueError("At least one step has an empty token mask")

    tensors = {
        "features": features.cpu(),
        "attention_mask": torch.ones((1, feature_length), dtype=torch.uint8),
        "claim_masks": claim_masks,
    }
    metadata = {
        "status": "success",
        "prompt_length": len(prompt_ids),
        "response_length": len(response_ids),
        "feature_length": feature_length,
        "feature_dim": int(features.shape[-1]),
        "step_count": len(spans),
        "phase_end_indices": list(job.phase_end_indices),
        "step_token_spans": [list(span) for span in spans],
    }
    del input_ids, attention_mask, outputs, features
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return tensors, metadata


def forward_worker(
    gpu_group: str,
    args_dict: Mapping[str, Any],
    input_queue,
    result_queue,
) -> None:
    if gpu_group.lower() == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_group
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    args = argparse.Namespace(**dict(args_dict))
    args.worker_tp_size = 0 if gpu_group.lower() == "cpu" else len(gpu_group.split(","))

    try:
        import torch
        from transformers import AutoTokenizer
        from luh import AutoUncertaintyHead

        tokenizer = AutoTokenizer.from_pretrained(
            args.model_path, trust_remote_code=bool(args.trust_remote_code)
        )
        model, parallel_backend = load_base_model(args)
        uncertainty_head = AutoUncertaintyHead.from_pretrained(args.uhead_path, model)
        uncertainty_head.eval()
        result_queue.put(("worker_ready", gpu_group, parallel_backend))
    except Exception as exc:
        result_queue.put(("worker_init_error", gpu_group, repr(exc)))
        return

    while True:
        job = input_queue.get()
        if job is None:
            break
        try:
            tensors, metadata = extract_rollout_features(
                job, tokenizer, model, uncertainty_head, args
            )
            metadata["parallel_backend"] = parallel_backend
            save_forward_cache(args.output_dir, job, args, tensors, metadata)
            result_queue.put(("success", job.key, None))
        except Exception as exc:
            result_queue.put(("error", job.key, repr(exc)))
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def _scoring_device_with_most_free_memory(torch):
    if not torch.cuda.is_available():
        return torch.device("cpu")
    free_by_device = []
    for index in range(torch.cuda.device_count()):
        with torch.cuda.device(index):
            free_bytes, _ = torch.cuda.mem_get_info()
        free_by_device.append((int(free_bytes), index))
    return torch.device(f"cuda:{max(free_by_device)[1]}")


def forward_scoring_worker(
    gpu_group: str,
    args_dict: Mapping[str, Any],
    input_queue,
    result_queue,
) -> None:
    """Forward and immediately score each rollout inside one model worker."""

    if gpu_group.lower() == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_group
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    args = argparse.Namespace(**dict(args_dict))
    args.worker_tp_size = 0 if gpu_group.lower() == "cpu" else len(gpu_group.split(","))

    try:
        import torch
        from transformers import AutoTokenizer
        from luh import AutoUncertaintyHead
        from bestofn_optimized.phase_uhead_scoring import score_rollout

        tokenizer = AutoTokenizer.from_pretrained(
            args.model_path, trust_remote_code=bool(args.trust_remote_code)
        )
        model, parallel_backend = load_base_model(args)
        uncertainty_head = AutoUncertaintyHead.from_pretrained(args.uhead_path, model)
        uncertainty_head.eval()
        scoring_device = _scoring_device_with_most_free_memory(torch)
        result_queue.put(
            (
                "worker_ready",
                gpu_group,
                f"{parallel_backend}; {uncertainty_head.__class__.__name__} on {scoring_device}",
            )
        )
    except Exception as exc:
        result_queue.put(("worker_init_error", gpu_group, repr(exc)))
        return

    while True:
        job = input_queue.get()
        if job is None:
            break

        stage = "forward"
        try:
            reuse_forward = bool(args.resume) and has_forward_cache(
                args.output_dir, job, args, check_fingerprint=False
            )
            if not reuse_forward:
                tensors, metadata = extract_rollout_features(
                    job, tokenizer, model, uncertainty_head, args
                )
                metadata["parallel_backend"] = parallel_backend
                save_forward_cache(args.output_dir, job, args, tensors, metadata)
                del tensors, metadata
                result_queue.put(("forward_success", job.key, None))

            stage = "scoring"
            result = score_rollout(
                job, uncertainty_head, scoring_device, args
            )
            save_score_cache(args.output_dir, job, args, result)
            del result

            saved_score = read_score_cache(args.output_dir, job, args)
            if not saved_score or saved_score.get("status") != "success":
                raise RuntimeError("Saved score cache failed completion verification")

            cleanup_error = None
            try:
                remove_forward_cache(args.output_dir, job)
            except OSError as exc:
                cleanup_error = repr(exc)
            result_queue.put(("success", job.key, cleanup_error))
        except Exception as exc:
            result_queue.put(
                ("error", job.key, {"stage": stage, "error": repr(exc)})
            )
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

