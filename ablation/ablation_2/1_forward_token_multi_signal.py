"""Build three compact token-state JSONLs from the existing labeled steps."""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from ablation.ablation_2.schema import records, open_text, training_record, SIGNALS


def worker(rank, group, args_dict):
    os.environ["CUDA_VISIBLE_DEVICES"] = group
    from itertools import zip_longest
    from transformers import AutoTokenizer
    from tqdm import tqdm
    from ablation.ablation_2.signals import forward, load_model
    args = argparse.Namespace(**args_dict)
    args.tp_size = len(group.split(","))
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=args.trust_remote_code)
    model = load_model(args)
    directory = Path(args.output_dir)
    suffix = ".jsonl.gz" if args.gzip else ".jsonl"
    paths = {signal: directory / f".part{rank}_{signal}{suffix}" for signal in SIGNALS}
    # All three files are committed together per record; a partial worker is
    # rebuilt on restart rather than trusting an inconsistent three-file tail.
    done = 0
    if args.resume and any(p.exists() for p in paths.values()) and not all(p.exists() for p in paths.values()):
        raise ValueError("Incomplete signal triplet; remove this worker's three .part files before resuming")
    if args.resume and all(p.exists() for p in paths.values()):
        counts = [sum(1 for _ in records(p)) for p in paths.values()]
        if len(set(counts)) != 1:
            raise ValueError("Incomplete signal triplet; remove this worker's .part files and resume")
        done = counts[0]
    handles = {signal: open_text(path, "at" if args.resume else "wt") for signal, path in paths.items()}
    local_index = 0
    try:
        for index, pair in enumerate(tqdm(zip_longest(records(args.summary_jsonl), records(args.step_jsonl)), desc=f"forward {rank}")):
            if args.limit is not None and index >= args.limit:
                break
            if index % args.workers != rank:
                continue
            summary, steps = pair
            if summary is None or steps is None or summary.get("problem") != steps.get("problem") or summary.get("sample_idx") != steps.get("sample_idx"):
                raise ValueError(f"summary/steps row mismatch at {index}; pass corresponding shards")
            local_index += 1
            if local_index <= done:
                continue
            arrays, pieces, ids = forward(summary, tokenizer, model, args)
            payload = {k: v for k, v in steps.items() if not k.startswith("_")}
            digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            output = {}
            for signal in SIGNALS:
                record = training_record(summary, steps, signal, arrays[signal], pieces, summary["full_output"])
                record.update(original_record_sha256=digest, source_row=index,
                              signal_parameters=dict(temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                                  prob_definition="original_unfiltered_softmax", logit_definition="reference_normalized_log_probability"))
                output[signal] = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
            for signal in SIGNALS:
                handles[signal].write(output[signal])
                handles[signal].flush()
    finally:
        for handle in handles.values():
            handle.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary_jsonl", required=True)
    p.add_argument("--step_jsonl", required=True, help="Use steps_labeled.jsonl to preserve sparse MC labels")
    p.add_argument("--model_path", required=True)
    p.add_argument("--output_dir", default=".")
    p.add_argument("--prompt_format", choices=("qwen", "plain"), default="qwen")
    from ablation.ablation_2.signals import reference
    p.add_argument("--enable_thinking", type=reference().parse_bool, default=True)
    p.add_argument("--trust_remote_code", action="store_true")
    p.add_argument("--dtype", default="auto")
    p.add_argument("--temperature", type=float, default=1.)
    p.add_argument("--top_p", type=float, default=1.)
    p.add_argument("--top_k", type=int, default=0)
    p.add_argument("--gpus", default=None)
    p.add_argument("--tensor_parallel_size", type=int, default=1)
    p.add_argument("--attention_threshold", default="0", help="Must be zero for an unpruned granularity comparison")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--logit_chunk_size", type=int, default=32)
    p.add_argument("--gzip", action="store_true", help="Compress the three token arrays on disk")
    args = p.parse_args()
    import math
    if not math.isfinite(args.temperature) or args.temperature <= 0 or not 0 < args.top_p <= 1 or args.top_k < 0 or args.logit_chunk_size < 1:
        p.error("Invalid sampling or projection chunk parameters")
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be positive")
    if any(float(x) != 0 for x in args.attention_threshold.split(",")):
        p.error("This experiment retains all tokens; attention pruning changes the ablation")
    groups = args.gpus.split(";") if args.gpus else [",".join(map(str, range(args.tensor_parallel_size)))]
    gpu_ids = [gpu.strip() for group in groups for gpu in group.split(",")]
    if len(gpu_ids) != len(set(gpu_ids)) or not all(x.isdigit() for x in gpu_ids):
        p.error("GPU groups must contain disjoint nonnegative indices")
    args.workers = len(groups)
    directory = Path(args.output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    suffix = ".jsonl.gz" if args.gzip else ".jsonl"
    destinations = [directory / f"tokens_labeled_{signal}{suffix}" for signal in SIGNALS]
    if any(path.exists() for path in destinations):
        p.error("Final token files already exist; use a fresh output directory")
    manifest_path = directory / "forward_manifest.json"
    manifest = {k: v for k, v in vars(args).items() if k != "resume"}
    for key in ("summary_jsonl", "step_jsonl"):
        path = Path(manifest[key]).resolve()
        manifest[key] = dict(path=str(path), size=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns)
    if manifest_path.exists():
        if not args.resume or json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            p.error("Existing forward job differs; use --resume with identical inputs and options")
    else:
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    context = mp.get_context("spawn")
    processes = [context.Process(target=worker, args=(rank, group, vars(args))) for rank, group in enumerate(groups)]
    for process in processes:
        process.start()
    try:
        while any(process.exitcode is None for process in processes):
            for process in processes:
                process.join(timeout=.2)
            if any(process.exitcode not in (None, 0) for process in processes):
                raise RuntimeError("Token forward failed; completed worker files are retained for --resume")
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join()
    # Merge in input order without loading token arrays for the full corpus.
    import contextlib
    from itertools import zip_longest
    for signal, destination in zip(SIGNALS, destinations):
        temporary = destination.with_name(".merge_" + destination.name)
        with contextlib.ExitStack() as stack:
            sources = [stack.enter_context(open_text(directory / f".part{rank}_{signal}{suffix}")) for rank in range(len(groups))]
            output = stack.enter_context(open_text(temporary, "wt"))
            for batch in zip_longest(*sources):
                for line in batch:
                    if line is not None:
                        output.write(line)
        os.replace(temporary, destination)
    for path in directory.glob(f".part*_*{suffix}"):
        path.unlink()


if __name__ == "__main__":
    main()
