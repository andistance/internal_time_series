"""Indexed, independently decompressible lossless native-tensor chunks.

No float conversion, quantization, projection or token subsampling is performed
by this format. Checksums cover the original tensor bytes, including BF16/NaNs.
"""
from __future__ import annotations

import hashlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import contextlib
import lzma
from pathlib import Path
import threading
import zlib

import numpy as np
import torch

try:
    import zstandard as zstd
except ImportError:
    zstd = None

SCHEMA = "hidden_native_chunks_v1"
DTYPES = {str(x).split(".")[-1]: x for x in (torch.float16, torch.bfloat16, torch.float32, torch.float64)}
_CODECS = threading.local()
_REVERSE_BITS = np.packbits(np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1)[:, ::-1], axis=1).ravel()


def _transpose_eight(x):
    x = x.copy()
    for shift, mask in ((7, 0x00AA00AA00AA00AA), (14, 0x0000CCCC0000CCCC), (28, 0x00000000F0F0F0F0)):
        change = (x ^ (x >> shift)) & np.uint64(mask)
        x ^= change ^ (change << shift)
    return x


def _transformed(raw, itemsize, dim, mode, inverse=False):
    a = np.frombuffer(raw, dtype=np.uint8)
    if mode == "none":
        return bytearray(raw) if inverse else raw
    if mode == "bitshuffle":
        count = len(a) // itemsize
        if count % 8:
            # Preserve the original packed layout for non-aligned old chunks.
            bits = np.unpackbits(a)
            shaped = bits.reshape(itemsize * 8, count).T if inverse else bits.reshape(count, itemsize * 8).T
            return np.packbits(shaped.ravel())
        groups = count // 8
        if inverse:
            planes = a.reshape(itemsize, 8, groups).transpose(0, 2, 1)
            tiles = np.ascontiguousarray(_REVERSE_BITS[planes[:, :, ::-1]])
            words = tiles.view("<u8").reshape(itemsize, groups)
            restored = _transpose_eight(words).view(np.uint8).reshape(itemsize, groups, 8)
            return np.ascontiguousarray(restored.transpose(1, 2, 0)).ravel()
        tiles = np.ascontiguousarray(a.reshape(groups, 8, itemsize).transpose(2, 0, 1))
        words = tiles.view("<u8").reshape(itemsize, groups)
        planes = _transpose_eight(words).view(np.uint8).reshape(itemsize, groups, 8)
        return np.ascontiguousarray(_REVERSE_BITS[planes[:, :, ::-1]].transpose(0, 2, 1)).ravel()
    if mode not in ("shuffle", "xor_shuffle"):
        raise ValueError(mode)
    if inverse:
        result = a.reshape(itemsize, -1).T.copy()
        if mode == "xor_shuffle":
            words = result.ravel().view(f"<u{itemsize}").reshape(-1, dim)
            return np.bitwise_xor.accumulate(words, axis=0).view(np.uint8).ravel()
        return result.ravel()
    if mode == "xor_shuffle":
        words = np.frombuffer(raw, dtype=f"<u{itemsize}").reshape(-1, dim)
        delta = words.copy()
        delta[1:] ^= words[:-1]
        a = delta.view(np.uint8).ravel()
    return a.reshape(-1, itemsize).T.copy().ravel()


def transform(raw, itemsize, dim, mode, inverse=False):
    return bytes(_transformed(raw, itemsize, dim, mode, inverse))


def compress(raw, itemsize, dim, policy):
    candidates = [("none", "none", raw)]
    modes = ("shuffle", "bitshuffle", "xor_shuffle") if policy == "smallest" else ("bitshuffle",)
    for mode in modes:
        data = _transformed(raw, itemsize, dim, mode)
        if zstd is not None:
            level = 19 if policy == "smallest" else 3
            if not hasattr(_CODECS, "compressors"):
                _CODECS.compressors = {}
            if level not in _CODECS.compressors:
                _CODECS.compressors[level] = zstd.ZstdCompressor(level=level)
            candidates.append(("zstd", mode, _CODECS.compressors[level].compress(data)))
        else:
            candidates.append(("zlib", mode, zlib.compress(data, 9 if policy == "smallest" else 3)))
        if policy == "smallest":
            candidates.append(("lzma", mode, lzma.compress(data, preset=6 | lzma.PRESET_EXTREME)))
    return min(candidates, key=lambda row: len(row[2]))


class Writer:
    def __init__(self, directory, prefix="hidden", chunk_bytes=2**21, shard_bytes=2**30, policy="balanced", compression_workers=1):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.prefix, self.chunk_bytes, self.shard_bytes, self.policy = prefix, chunk_bytes, shard_bytes, policy
        self.rank, self.handle = 0, None
        if compression_workers < 1:
            raise ValueError("compression_workers must be positive")
        self.pool = ThreadPoolExecutor(max_workers=compression_workers) if compression_workers > 1 else None
        self.compression_workers = compression_workers
        while (self.directory / f"{prefix}_{self.rank:05d}.hsc").exists():
            self.rank += 1

    def _chunks(self, hidden, rows):
        size, dim = hidden.element_size(), hidden.shape[1]

        def encode(raw, count):
            codec, mode, payload = compress(raw, size, dim, self.policy)
            return codec, mode, payload, count, hashlib.sha256(raw).hexdigest()

        pending = deque()
        try:
            for start in range(0, len(hidden), rows):
                part = hidden[start:start + rows].detach().contiguous().cpu()
                raw = memoryview(part.view(torch.uint8).numpy()).cast("B")
                if self.pool is None:
                    yield encode(raw, len(part))
                else:
                    pending.append(self.pool.submit(encode, raw, len(part)))
                    if len(pending) >= self.compression_workers:
                        yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()

    def append(self, hidden):
        if hidden.ndim != 2 or str(hidden.dtype).split(".")[-1] not in DTYPES:
            raise ValueError("Expected a native floating [tokens, hidden_dim] tensor")
        if __import__("sys").byteorder != "little":
            raise RuntimeError("This portable format currently requires little-endian hosts")
        t, d = hidden.shape
        size = hidden.element_size()
        rows = max(1, self.chunk_bytes // (d * size))
        refs = []
        for codec, mode, payload, count, checksum in self._chunks(hidden, rows):
            if self.handle is None or self.handle.tell() + len(payload) > self.shard_bytes:
                if self.handle is not None:
                    self.handle.close()
                    self.rank += 1
                self.path = self.directory / f"{self.prefix}_{self.rank:05d}.hsc"
                self.handle = self.path.open("xb", buffering=2**20)
            offset = self.handle.tell()
            self.handle.write(payload)
            refs.append(dict(file=self.path.name, offset=offset, length=len(payload), codec=codec,
                             transform=mode, rows=count, sha256=checksum))
        # Commit tensor bytes before the caller commits the sample index row.
        if self.handle is not None:
            self.handle.flush()
        return dict(schema=SCHEMA, dtype=str(hidden.dtype).split(".")[-1], dim=d, tokens=t, chunks=refs)

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None
        if self.handle is not None:
            self.handle.close()
            self.handle = None


def read(directory, descriptor, float32=False, out=None):
    if descriptor["schema"] != SCHEMA or descriptor["dtype"] not in DTYPES:
        raise ValueError("Invalid hidden descriptor")
    dtype = DTYPES[descriptor["dtype"]]
    itemsize = torch.empty((), dtype=dtype).element_size()
    shape = (descriptor["tokens"], descriptor["dim"])
    output_dtype = torch.float32 if float32 else dtype
    output = torch.empty(shape, dtype=output_dtype) if out is None else out
    if tuple(output.shape) != shape or output.dtype != output_dtype or output.device.type != "cpu":
        raise ValueError("Hidden output buffer has the wrong shape/dtype/device")
    cursor = 0
    directory = Path(directory).resolve()
    with contextlib.ExitStack() as stack:
        handles = {}
        for ref in descriptor["chunks"]:
            name = ref["file"]
            if name not in handles:
                path = (directory / name).resolve()
                if not path.is_relative_to(directory):
                    raise ValueError("Invalid shard path")
                handles[name] = stack.enter_context(path.open("rb", buffering=2**20))
            handle = handles[name]
            if handle.tell() != ref["offset"]:
                handle.seek(ref["offset"])
            payload = handle.read(ref["length"])
            if len(payload) != ref["length"]:
                raise ValueError("Truncated hidden shard")
            expected = ref["rows"] * descriptor["dim"] * itemsize
            if ref["codec"] == "zstd":
                if zstd is None:
                    raise ImportError("Reading this dataset requires zstandard")
                if not hasattr(_CODECS, "decompressor"):
                    _CODECS.decompressor = zstd.ZstdDecompressor()
                data = _CODECS.decompressor.decompress(payload, max_output_size=expected)
            elif ref["codec"] == "zlib":
                data = zlib.decompress(payload)
            elif ref["codec"] == "lzma":
                data = lzma.decompress(payload)
            elif ref["codec"] == "none":
                data = payload
            else:
                raise ValueError("Unknown hidden codec")
            if len(data) != expected:
                raise ValueError("Hidden chunk byte count mismatch")
            raw = _transformed(data, itemsize, descriptor["dim"], ref["transform"], inverse=True)
            if hashlib.sha256(raw).hexdigest() != ref["sha256"]:
                raise ValueError("Hidden chunk checksum mismatch")
            part = torch.frombuffer(raw, dtype=dtype).reshape(ref["rows"], descriptor["dim"])
            if cursor + len(part) > len(output):
                raise ValueError("Hidden chunk row count mismatch")
            output[cursor:cursor+len(part)].copy_(part)
            cursor += len(part)
    if cursor != len(output):
        raise ValueError("Hidden chunk row count mismatch")
    return output
