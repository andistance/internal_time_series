"""Memory-bounded inference for ``torch.nn.TransformerEncoder``.

The implementation is mathematically the same full self-attention used by a
TransformerEncoderLayer: every query still attends to every unmasked key.  It
only partitions the query dimension so that no full ``[batch, T, T]`` (or
``[batch, heads, T, T]``) workspace has to exist at once.

This helper is deliberately inference-only.  The normal PyTorch encoder path
remains untouched for training and for callers that do not opt in.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _manual_chunk_attention(query, key, value, allowed_keys):
    """Fallback for PyTorch versions without scaled_dot_product_attention."""
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(query.shape[-1])
    if allowed_keys is not None:
        scores = scores.masked_fill(~allowed_keys, float("-inf"))
    probabilities = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    return torch.matmul(probabilities, value)


def chunked_multihead_self_attention(
    attention,
    hidden_states: torch.Tensor,
    key_padding_mask: torch.Tensor | None,
    query_chunk_size: int,
) -> torch.Tensor:
    """Run exact full-key self-attention in bounded query chunks.

    ``key_padding_mask`` follows ``nn.MultiheadAttention`` semantics: ``True``
    denotes a key that must not be attended to.  The claim UHead does not pass
    an additive attention mask or request attention weights, so those features
    are intentionally not implemented here.
    """
    if query_chunk_size < 1:
        raise ValueError("query_chunk_size must be positive")
    if not getattr(attention, "batch_first", False):
        raise NotImplementedError("Chunked UHead attention requires batch_first=True")
    if not getattr(attention, "_qkv_same_embed_dim", True):
        raise NotImplementedError("Chunked UHead attention requires equal Q/K/V dimensions")
    if attention.in_proj_weight is None:
        raise NotImplementedError("Chunked UHead attention requires combined QKV weights")
    if attention.bias_k is not None or attention.bias_v is not None or attention.add_zero_attn:
        raise NotImplementedError("Chunked UHead attention does not support bias_k/bias_v/add_zero_attn")

    batch_size, sequence_length, embedding_dim = hidden_states.shape
    num_heads = int(attention.num_heads)
    head_dim = embedding_dim // num_heads
    if head_dim * num_heads != embedding_dim:
        raise ValueError("Embedding dimension is not divisible by the number of heads")

    # This is the same combined projection used by nn.MultiheadAttention.
    projected = F.linear(
        hidden_states,
        attention.in_proj_weight,
        attention.in_proj_bias,
    )
    query, key, value = projected.chunk(3, dim=-1)
    query = query.view(batch_size, sequence_length, num_heads, head_dim).transpose(1, 2)
    key = key.view(batch_size, sequence_length, num_heads, head_dim).transpose(1, 2)
    value = value.view(batch_size, sequence_length, num_heads, head_dim).transpose(1, 2)

    allowed_keys = None
    if key_padding_mask is not None:
        if key_padding_mask.shape != (batch_size, sequence_length):
            raise ValueError(
                "key_padding_mask shape does not match hidden states: "
                f"{tuple(key_padding_mask.shape)} vs {(batch_size, sequence_length)}"
            )
        padding = key_padding_mask.to(device=hidden_states.device, dtype=torch.bool)
        if bool(padding.any()):
            # SDPA boolean-mask semantics are the inverse of MHA's padding
            # mask: True means that a key is allowed to participate.
            allowed_keys = (~padding)[:, None, None, :]

    dropout_probability = float(attention.dropout) if attention.training else 0.0
    outputs = []
    sdpa = getattr(F, "scaled_dot_product_attention", None)
    for query_start in range(0, sequence_length, query_chunk_size):
        query_end = min(query_start + query_chunk_size, sequence_length)
        query_chunk = query[:, :, query_start:query_end, :]
        if sdpa is not None:
            output_chunk = sdpa(
                query_chunk,
                key,
                value,
                attn_mask=allowed_keys,
                dropout_p=dropout_probability,
                is_causal=False,
            )
        else:
            output_chunk = _manual_chunk_attention(
                query_chunk,
                key,
                value,
                allowed_keys,
            )
        outputs.append(output_chunk)

    attended = torch.cat(outputs, dim=2)
    attended = attended.transpose(1, 2).contiguous().view(
        batch_size, sequence_length, embedding_dim
    )
    return F.linear(
        attended,
        attention.out_proj.weight,
        attention.out_proj.bias,
    )


def chunked_transformer_encoder_inference(
    encoder,
    hidden_states: torch.Tensor,
    key_padding_mask: torch.Tensor | None,
    query_chunk_size: int,
) -> torch.Tensor:
    """Apply every encoder layer with query-chunked full self-attention."""
    output = hidden_states
    for layer in encoder.layers:
        if layer.norm_first:
            attention_input = layer.norm1(output)
            attention_output = chunked_multihead_self_attention(
                layer.self_attn,
                attention_input,
                key_padding_mask,
                query_chunk_size,
            )
            output = output + layer.dropout1(attention_output)
            feed_forward_input = layer.norm2(output)
            feed_forward_output = layer.linear2(
                layer.dropout(layer.activation(layer.linear1(feed_forward_input)))
            )
            output = output + layer.dropout2(feed_forward_output)
        else:
            attention_output = chunked_multihead_self_attention(
                layer.self_attn,
                output,
                key_padding_mask,
                query_chunk_size,
            )
            output = layer.norm1(output + layer.dropout1(attention_output))
            feed_forward_output = layer.linear2(
                layer.dropout(layer.activation(layer.linear1(output)))
            )
            output = layer.norm2(output + layer.dropout2(feed_forward_output))

    if encoder.norm is not None:
        output = encoder.norm(output)
    return output
