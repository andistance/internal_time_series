"""Same causal backbone, with pretrained-text or final-hidden input adapters."""
from __future__ import annotations

import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .representations import embedding_weight,embedding_fingerprint
from .storage import read


class IdentityNormalizer:
    def fit(self, sequences):
        pass
    def transform_one(self, x):
        return np.asarray(x, dtype=np.float32)
    def transform_sequences(self, sequences):
        return list(sequences)
    def to_dict(self):
        return dict(kind="input_adapter_layer_norm", mean=None, std=None,
                    feature_names=["content", "normalized_position"])


class InputAdapter(nn.Module):
    def __init__(self, config, d_model):
        super().__init__()
        self.config = dict(config)
        self.out_features = d_model
        self.in_features = 2 if config["signal"] == "text" else config["hidden_dim"] + 1
        dim = config["hidden_dim"]
        self.norm = nn.LayerNorm(dim)
        self.project = nn.Linear(dim, d_model)
        self.progress = nn.Linear(1, d_model, bias=False)
        # Not a Parameter or persistent buffer: one external frozen source,
        # zero duplicated embedding tables in every fold/checkpoint.
        self._table = embedding_weight(config["model_path"], config.get("embedding_path")) if config["signal"] == "text" else None
        if self._table is not None and config.get("embedding_sha256") and embedding_fingerprint(config["model_path"],config.get("embedding_path"))!=config["embedding_sha256"]:
            raise ValueError("Frozen embedding weights differ from training")
        self._gpu_table = None

    def __deepcopy__(self, memo):
        # DP/TP replication must not consume the sampler/dropout RNG stream.
        with torch.random.fork_rng(devices=[]):
            result = type(self)(self.config, self.out_features)
        result.load_state_dict(copy.deepcopy(self.state_dict(), memo))
        return result

    def _apply(self, fn, recurse=True):
        # Drop the optional residency cache when a model is parked or moved.
        self._gpu_table = None
        return super()._apply(fn, recurse=recurse)

    def forward(self, x):
        if self._table is not None:
            ids = x[..., 0].long()
            if self.config.get("embedding_residency", "cpu") == "gpu" and x.device.type == "cuda":
                if self._gpu_table is None or self._gpu_table.device != x.device:
                    self._gpu_table = self._table.to(x.device)
                vectors = F.embedding(ids, self._gpu_table)
            else:
                vectors = F.embedding(ids.cpu(), self._table).to(x.device, non_blocking=True)
        else:
            vectors = x[..., :-1]
        vectors = vectors.to(dtype=self.project.weight.dtype)
        return self.project(self.norm(vectors)) + self.progress(x[..., -1:].to(self.project.weight.dtype))


class ArraySource:
    """Lazy input; large hidden arrays are read only for the current batch."""
    def __init__(self, signal, length, prompt_len=0, ids=None, directory=None, descriptor=None, permutation=None, position_mode="relative"):
        self.signal, self.length, self.prompt_len = signal, length, prompt_len
        self.ids, self.directory, self.descriptor = ids, directory, descriptor
        self.permutation = permutation
        self.position_mode = position_mode
        self.shape = (length, 2 if signal == "text" else descriptor["dim"] + 1)

    def __len__(self):
        return self.length

    def __array__(self, dtype=None, copy=None):
        result = np.empty(self.shape, dtype=np.float32)
        if self.signal == "text":
            result[:, 0] = self.ids
        else:
            native = read(self.directory, self.descriptor, float32=True)
            result[:, :-1] = native.numpy()
            del native
        response_length = self.length - self.prompt_len
        scale = max(response_length,1) if self.position_mode=="relative" else 8192
        result[:, -1] = np.clip((np.arange(self.length) - self.prompt_len + 1) / scale, 0., 1.)
        if self.permutation is not None:
            channel, seed = self.permutation
            order = np.random.default_rng(seed).permutation(response_length) + self.prompt_len
            if channel == 0:
                result[self.prompt_len:, :-1] = result[order, :-1]
            else:
                result[self.prompt_len:, -1] = result[order, -1]
        return result if dtype is None else result.astype(dtype, copy=False)

    def permuted(self, channel, seed):
        result = copy.copy(self)
        result.permutation = (channel, seed)
        return result
