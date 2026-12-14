"""Precompute native final-layer response states with reversible compression."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import gzip
from itertools import zip_longest
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from ablation.ablation_1_tokens.storage import Writer, SCHEMA


def input_handle(path):
    return (gzip.open if str(path).endswith(".gz") else open)(path, "rb")


def input_offsets(path):
    offsets = []
    with input_handle(path) as handle:
        while True:
            offset = handle.tell()
            line = handle.readline()
            if not line:
                return offsets
            if line.strip():
                offsets.append(offset)


def paired_rows(args, rank, done=0):
    summary_offsets, step_offsets = getattr(args, "_input_offsets", None) or (
        input_offsets(args.summary_jsonl), input_offsets(args.step_jsonl),
    )
    if len(summary_offsets) != len(step_offsets):
        raise ValueError("summary and labeled steps have different row counts")
    end = min(len(summary_offsets), args.limit) if args.limit is not None else len(summary_offsets)
    with input_handle(args.summary_jsonl) as summary, input_handle(args.step_jsonl) as steps:
        for row in range(rank + done * args.workers, end, args.workers):
            summary.seek(summary_offsets[row])
            steps.seek(step_offsets[row])
            yield row, (json.loads(summary.readline()), json.loads(steps.readline()))


def worker(rank, group, parameters):
    os.environ["CUDA_VISIBLE_DEVICES"] = group
    from transformers import AutoTokenizer
    from tqdm import tqdm
    from ablation.ablation_1_tokens.representations import Extractor, align
    args = argparse.Namespace(**parameters)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=args.trust_remote_code)
    extractor = Extractor(args.model_path, args.dtype, "auto", args.trust_remote_code)
    directory = Path(args.output_dir)
    index_path = directory / f"samples_worker{rank}.jsonl"
    done = 0
    if args.resume and index_path.exists():
        # Repair only an interrupted final line; never discard a completed row.
        end = 0
        with index_path.open("rb") as handle:
            for line in handle:
                try:
                    saved = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    if handle.read(1):
                        raise ValueError("Corrupt hidden sample index before its tail")
                    break
                if saved["source_row"] != rank + done * args.workers:
                    raise ValueError("Hidden worker index has an unexpected source row")
                end = handle.tell()
                done += 1
        with index_path.open("r+b") as handle:
            handle.truncate(end)
    writer = Writer(directory, prefix=f"worker{rank}", chunk_bytes=args.chunk_mib * 2**20,
                    shard_bytes=args.shard_mib * 2**20, policy=args.compression,
                    compression_workers=args.compression_workers)
    timings = dict(forward_wall_seconds=0., save_wall_seconds=0., io_wait_seconds=0., new_rows=0, stored_bytes=0)
    started = time.perf_counter()
    try:
        with index_path.open("a" if args.resume else "x", encoding="utf-8") as handle, \
                ThreadPoolExecutor(max_workers=1, thread_name_prefix="hidden-save") as io:
            def save_sample(hidden, record):
                save_started = time.perf_counter()
                record["hidden"] = writer.append(hidden)
                handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
                handle.flush()
                timings["save_wall_seconds"] += time.perf_counter() - save_started
                timings["new_rows"] += 1
                timings["stored_bytes"] += sum(chunk["length"] for chunk in record["hidden"]["chunks"])

            pending = None
            for row, pair in tqdm(paired_rows(args, rank, done), desc=f"hidden {rank}"):
                summary, sample = pair
                if summary is None or sample is None or summary["problem"] != sample["problem"] or summary["sample_idx"] != sample["sample_idx"]:
                    raise ValueError(f"summary/labeled steps mismatch at input row {row}")
                aligned = align({**summary, "steps": sample["steps"]}, tokenizer, args.enable_thinking, args.prompt_format)
                forward_started = time.perf_counter()
                hidden = extractor(aligned["prompt_token_ids"], aligned["response_token_ids"])
                timings["forward_wall_seconds"] += time.perf_counter() - forward_started
                payload = {k: v for k, v in sample.items() if not k.startswith("_")}
                digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                labels = [dict(token_index=aligned["step_token_ends"][i]-1, step_idx=i,
                               value=float(step["step_prospective_correctness"]))
                          for i, step in enumerate(sample["steps"]) if "step_prospective_correctness" in step]
                if len({x["token_index"] for x in labels}) != len(labels) or any(not 0 <= x["token_index"] < len(hidden) for x in labels):
                    raise ValueError("Sparse MC prefixes cannot be aligned uniquely")
                record = {**payload, **aligned, "labels": labels,
                          "source_row": row, "original_record_sha256": digest}
                # At most the previous CPU tensor plus the current response.
                # The next GPU forward overlaps compression and buffered writes.
                if pending is not None:
                    wait_started = time.perf_counter()
                    pending.result()
                    timings["io_wait_seconds"] += time.perf_counter() - wait_started
                pending = io.submit(save_sample, hidden, record)
                del hidden
            if pending is not None:
                wait_started = time.perf_counter()
                pending.result()
                timings["io_wait_seconds"] += time.perf_counter() - wait_started
        print(json.dumps(dict(worker=rank, processing_wall_seconds=time.perf_counter() - started, **timings)), flush=True)
    finally:
        writer.close()
        extractor.close()


def run_workers(context, groups, args):
    """Keep old modulo partitions while allowing a different GPU pool on resume."""
    pending, available, active = list(range(args.workers)), list(groups), []
    try:
        while pending or active:
            while pending and available:
                rank, group = pending.pop(0), available.pop(0)
                process = context.Process(target=worker, args=(rank, group, vars(args)))
                process.start()
                active.append((process, group))
            for process, group in active[:]:
                process.join(timeout=.2)
                if process.exitcode is None:
                    continue
                if process.exitcode:
                    raise RuntimeError("Hidden extraction failed; completed sample indices remain resumable")
                active.remove((process, group))
                available.append(group)
    finally:
        for process, _ in active:
            if process.is_alive():
                process.terminate()
        for process, _ in active:
            process.join()


def main():
    from ablation.ablation_1_tokens.representations import model_identity
    from ablation.ablation_2.signals import reference
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary_jsonl", required=True)
    p.add_argument("--step_jsonl", required=True, help="Use the existing steps_labeled.jsonl")
    p.add_argument("--model_path", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--prompt_format", choices=("qwen", "plain"), default="qwen")
    p.add_argument("--enable_thinking", type=reference().parse_bool, default=True)
    p.add_argument("--trust_remote_code", action="store_true")
    p.add_argument("--dtype", default="auto", help="Native forward dtype is saved bit-for-bit, including BF16")
    p.add_argument("--gpus")
    p.add_argument("--tensor_parallel_size", type=int, default=1)
    p.add_argument("--compression", choices=("balanced", "smallest"), default="balanced")
    p.add_argument("--compression_workers", type=int, default=2, help="Bounded native-code compression threads per GPU worker")
    p.add_argument("--chunk_mib", type=int, default=2)
    p.add_argument("--shard_mib", type=int, default=1024)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    args.model_path = str(Path(args.model_path).resolve())
    if min(args.chunk_mib, args.shard_mib, args.tensor_parallel_size, args.compression_workers) < 1 or (args.limit is not None and args.limit < 1):
        p.error("Chunk/shard sizes, TP size and limit must be positive")
    groups = args.gpus.split(";") if args.gpus else [",".join(map(str, range(args.tensor_parallel_size)))]
    ids = [x.strip() for group in groups for x in group.split(",")]
    if not all(x.isdigit() for x in ids) or len(ids) != len(set(ids)):
        p.error("GPU groups must use disjoint indices")
    args.workers = len(groups)
    directory = Path(args.output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {k: v for k, v in vars(args).items() if k != "resume"}
    manifest.update(schema=SCHEMA, model_identity=model_identity(args.model_path),
                    hidden_definition="final_backbone_output_after_current_response_token_before_lm_head")
    for key in ("summary_jsonl", "step_jsonl"):
        path = Path(manifest[key]).resolve()
        manifest[key] = dict(path=str(path), size=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns)
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        stored = json.loads(manifest_path.read_text(encoding="utf-8"))
        performance = {"gpus", "workers", "compression_workers", "chunk_mib", "shard_mib", "compression"}
        identity = lambda value: {key: item for key, item in value.items() if key not in performance}
        if not args.resume or identity(stored) != identity(manifest):
            p.error("Existing job differs; use a fresh output directory")
        args.workers = stored["workers"]
    else:
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if (directory / "samples.jsonl").exists():
        print("Completed samples.jsonl already exists; nothing to do")
        return
    args._input_offsets = (input_offsets(args.summary_jsonl), input_offsets(args.step_jsonl))
    if len(args._input_offsets[0]) != len(args._input_offsets[1]):
        raise ValueError("summary and labeled steps have different row counts")
    context = mp.get_context("spawn")
    run_workers(context, groups, args)
    import contextlib
    with contextlib.ExitStack() as stack:
        inputs = [stack.enter_context((directory / f"samples_worker{rank}.jsonl").open(encoding="utf-8")) for rank in range(args.workers)]
        path = directory / ".samples_merge.jsonl"
        output = stack.enter_context(path.open("w", encoding="utf-8"))
        for batch in zip_longest(*inputs):
            for line in batch:
                if line is not None:
                    output.write(line)
    os.replace(path, directory / "samples.jsonl")


if __name__ == "__main__":
    main()
