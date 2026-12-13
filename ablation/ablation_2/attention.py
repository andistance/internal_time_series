"""Checkpoint-compatible SDPA without an explicit quadratic causal mask."""
from __future__ import annotations

import torch
from torch.nn import functional as F


def encode(model, x, attention_mask):
    if x.shape[1] > model.pos_encoder.pe.shape[1]:
        raise ValueError(f"Token sequence length {x.shape[1]} exceeds positional capacity "
                         f"{model.pos_encoder.pe.shape[1]}; increase training --max_len, do not truncate labels")
    h = model.pos_encoder(model.input_proj(x))
    causal = model.transformer_type == "causal"
    for layer in model.encoder.layers:
        norm = layer.norm1(h)
        a = layer.self_attn
        b, t, d = norm.shape
        qkv = F.linear(norm, a.in_proj_weight, a.in_proj_bias)
        q, k, v = qkv.reshape(b, t, 3, a.num_heads, d // a.num_heads).permute(2, 0, 3, 1, 4).unbind(0)
        # Right-padded causal queries never see padding before themselves.
        allowed = None if causal else attention_mask[:, None, None, :]
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed,
            is_causal=causal, dropout_p=a.dropout if model.training else 0.)
        attended = attended.transpose(1, 2).reshape(b, t, d)
        h = h + layer.dropout1(F.linear(attended, a.out_proj.weight, a.out_proj.bias))
        h = h + layer.dropout2(layer.linear2(layer.dropout(layer.activation(layer.linear1(layer.norm2(h))))))
    return model.encoder.norm(h) if model.encoder.norm is not None else h


def regression_forward(self, x, attention_mask):
    return torch.sigmoid(self.output_head(encode(self, x, attention_mask)).squeeze(-1))


def scalar_forward(self, x, attention_mask):
    return self.output_head(encode(self, x, attention_mask)).squeeze(-1)


def binary_forward(self, x, attention_mask):
    return self.output_head(encode(self, x, attention_mask))


def tp_attention_forward(self, x, attention_mask, causal):
    """Retain original TP projections/reductions; remove its L x L mask."""
    b, t, _ = x.shape
    outputs = []
    locals_ = [x.to(device, non_blocking=True) for device in self.devices]
    for device, shard, local in zip(self.devices, self.shards, locals_):
        qkv = F.linear(local, shard.qkv_weight, shard.qkv_bias)
        q, k, v = [p.reshape(b, t, self.num_heads, self.head_dim).transpose(1, 2) for p in qkv.chunk(3, -1)]
        mask = None if causal else attention_mask.to(device)[:, None, None, :]
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal,
            dropout_p=self.dropout if self.training else 0.)
        outputs.append(F.linear(attended.transpose(1, 2).reshape(b, t, self.width), shard.out_weight))
    result = outputs[0]
    for partial in outputs[1:]:
        result = result + partial.to(self.devices[0])
    return result + self.out_bias
