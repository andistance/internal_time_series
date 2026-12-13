"""Indexed, independently decompressible lossless native-tensor chunks.

No float conversion, quantization, projection or token subsampling is performed
by this format. Checksums cover the original tensor bytes, including BF16/NaNs.
"""
from __future__ import annotations

import hashlib
import json
import lzma
from pathlib import Path
import zlib

import numpy as np
import torch

SCHEMA = "hidden_native_chunks_v1"
DTYPES = {str(x).split(".")[-1]: x for x in (torch.float16, torch.bfloat16, torch.float32, torch.float64)}


def transform(raw, itemsize, dim, mode, inverse=False):
    a = np.frombuffer(raw, dtype=np.uint8)
    if mode == "none":
        return raw
    if mode == "bitshuffle":
        bits = np.unpackbits(a)
        count = len(raw) // itemsize
        shaped = bits.reshape(itemsize * 8, count).T if inverse else bits.reshape(count, itemsize * 8).T
        return np.packbits(shaped.ravel()).tobytes()
    if mode not in ("shuffle", "xor_shuffle"):
        raise ValueError(mode)
    if inverse:
        result = a.reshape(itemsize, -1).T.copy().tobytes()
        if mode == "xor_shuffle":
            words = np.frombuffer(result, dtype=f"<u{itemsize}").reshape(-1, dim)
            result = np.bitwise_xor.accumulate(words, axis=0).tobytes()
        return result
    if mode == "xor_shuffle":
        words = np.frombuffer(raw, dtype=f"<u{itemsize}").reshape(-1, dim)
        delta = words.copy()
        delta[1:] ^= words[:-1]
        a = delta.view(np.uint8).ravel()
    return a.reshape(-1, itemsize).T.copy().tobytes()


def compress(raw, itemsize, dim, policy):
    try:
        import zstandard as zstd
    except ImportError:
        zstd = None
    candidates = [("none", "none", raw)]
    modes = ("shuffle", "bitshuffle", "xor_shuffle") if policy == "smallest" else ("bitshuffle",)
    for mode in modes:
        data = transform(raw, itemsize, dim, mode)
        if zstd is not None:
            candidates.append(("zstd", mode, zstd.ZstdCompressor(level=19 if policy == "smallest" else 3).compress(data)))
        else:
            candidates.append(("zlib", mode, zlib.compress(data, 9 if policy == "smallest" else 3)))
        if policy == "smallest":
            candidates.append(("lzma", mode, lzma.compress(data, preset=6 | lzma.PRESET_EXTREME)))
    return min(candidates, key=lambda row: len(row[2]))


class Writer:
    def __init__(self, directory, prefix="hidden", chunk_bytes=2**21, shard_bytes=2**30, policy="balanced"):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.prefix, self.chunk_bytes, self.shard_bytes, self.policy = prefix, chunk_bytes, shard_bytes, policy
        self.rank, self.handle = 0, None
        while (self.directory / f"{prefix}_{self.rank:05d}.hsc").exists():
            self.rank += 1

    def append(self, hidden):
        if hidden.ndim != 2 or str(hidden.dtype).split(".")[-1] not in DTYPES:
            raise ValueError("Expected a native floating [tokens, hidden_dim] tensor")
        if __import__("sys").byteorder != "little":
            raise RuntimeError("This portable format currently requires little-endian hosts")
        t, d = hidden.shape
        size = hidden.element_size()
        rows = max(1, self.chunk_bytes // (d * size))
        refs = []
        for start in range(0, t, rows):
            part = hidden[start:start+rows].detach().contiguous().cpu()
            raw = part.view(torch.uint8).numpy().tobytes()
            codec, mode, payload = compress(raw, size, d, self.policy)
            if self.handle is None or self.handle.tell() + len(payload) > self.shard_bytes:
                if self.handle is not None:
                    self.handle.close()
                    self.rank += 1
                self.path = self.directory / f"{self.prefix}_{self.rank:05d}.hsc"
                self.handle = self.path.open("xb")
            offset = self.handle.tell()
            self.handle.write(payload)
            self.handle.flush()
            refs.append(dict(file=self.path.name, offset=offset, length=len(payload), codec=codec,
                             transform=mode, rows=len(part), sha256=hashlib.sha256(raw).hexdigest()))
        return dict(schema=SCHEMA, dtype=str(hidden.dtype).split(".")[-1], dim=d, tokens=t, chunks=refs)

    def close(self):
        if self.handle is not None:
            self.handle.close()
            self.handle = None


def read(directory, descriptor, float32=False):
    if descriptor["schema"] != SCHEMA or descriptor["dtype"] not in DTYPES:
        raise ValueError("Invalid hidden descriptor")
    dtype = DTYPES[descriptor["dtype"]]
    itemsize = torch.empty((), dtype=dtype).element_size()
    output = torch.empty((descriptor["tokens"], descriptor["dim"]), dtype=torch.float32 if float32 else dtype)
    cursor = 0
    for ref in descriptor["chunks"]:
        path = (Path(directory) / ref["file"]).resolve()
        if path.parent != Path(directory).resolve():
            raise ValueError("Invalid shard path")
        with path.open("rb") as handle:
            handle.seek(ref["offset"])
            payload = handle.read(ref["length"])
        if len(payload) != ref["length"]:
            raise ValueError("Truncated hidden shard")
        if ref["codec"] == "zstd":
            import zstandard
            expected = ref["rows"] * descriptor["dim"] * itemsize
            data = zstandard.ZstdDecompressor().decompress(payload, max_output_size=expected)
        elif ref["codec"] == "zlib":
            data = zlib.decompress(payload)
        elif ref["codec"] == "lzma":
            data = lzma.decompress(payload)
        elif ref["codec"] == "none":
            data = payload
        else:
            raise ValueError("Unknown hidden codec")
        raw = transform(data, itemsize, descriptor["dim"], ref["transform"], inverse=True)
        if hashlib.sha256(raw).hexdigest() != ref["sha256"]:
            raise ValueError("Hidden chunk checksum mismatch")
        part = torch.frombuffer(bytearray(raw), dtype=dtype).reshape(ref["rows"], descriptor["dim"])
        output[cursor:cursor+len(part)].copy_(part)
        cursor += len(part)
    if cursor != len(output):
        raise ValueError("Hidden chunk row count mismatch")
    return output
