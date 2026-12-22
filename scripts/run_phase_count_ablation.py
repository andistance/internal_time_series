#!/usr/bin/env python3
"""README 1.4.5: cached Qwen3-8B rollouts, fixed trained scorer, phase-count grid.

This controller uses only the standard library. Existing evaluators retain all
generation/partition/scoring/selection logic. No training or model execution is
performed by check, prepare, summarize, or --dry-run.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
TASKS = ("aime", "math", "gpqa_diamond", "calendar", "meeting",
         "logical_deduction_five_objects", "causal_judgement")
OLD_FOLDER = "Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1"
TRAIN_FOLDER = "Qwen3-8B_5000_12_0.8_8192_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1"
MARKER_FILE = ".phase_count_ablation.json"
METHODS = ("product", "min", "mean", "last")


@dataclass(frozen=True)
class PRM:
    folder: str
    backend: str
    suffix: str
    output: str
    marker: str = ""
    positive: str = ""


PRMS = (
    PRM("Qwen2.5-Math-PRM-7B", "qwen2.5-math-prm-7b", "", "Qwen2.5-Math-PRM-7B_phases", "<extra_0>"),
    PRM("Qwen-2.5-7B-FoVer-PRM-2026", "qwen-2.5-7b-fover-prm-2026", "_fover", "Qwen-2.5-7B-FoVer-PRM-2026_phases"),
    PRM("VersaPRM", "versa-prm", "_versa", "VersaPRM_phases"),
    PRM("RLHFlow-PRM-Deepseek-8B", "rlhflow-llama3.1-8b-prm-deepseek-data", "_rlhflow-deepseek", "RLHFlow-PRM-Deepseek-8B_phases"),
    PRM("RLHFlow-PRM-Mistral-8B", "rlhflow-llama3.1-8b-prm-mistral-data", "_rlhflow-mistral", "RLHFlow-PRM-Mistral-8B_phases"),
    PRM("math-shepherd-mistral-7b-prm", "math-shepherd-mistral-7b-prm", "_math-shepherd", "Math-Shepherd-PRM-7B_phases", "\u043a\u0438", "+"),
)


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def file_digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for number, text in enumerate(stream, 1):
            if text.strip():
                try:
                    value = json.loads(text)
                except ValueError as error:
                    raise ValueError(f"Invalid JSONL {path}:{number}; finish or repair the source run first") from error
                if not isinstance(value, dict):
                    raise ValueError(f"Expected JSON object at {path}:{number}")
                wrapped = "record" in value or "records" in value
                if ((Path(path).name == ".bon_generation.jsonl" and not wrapped)
                        or (Path(path).name == ".generation_tmp.jsonl" and wrapped)):
                    raise ValueError(f"Generation cache layout does not match the evaluator: {path}:{number}")
                if "records" in value:
                    for row in value["records"]:
                        yield dict(row, request_id=value["request_id"])
                elif "record" in value:
                    if value["record"].get("request_id", value["request_id"]) != value["request_id"]:
                        raise ValueError(f"Conflicting request IDs at {path}:{number}")
                    yield dict(value["record"], request_id=value["request_id"])
                else:
                    yield value


def expected_inputs(project, task):
    """Use dataset order and the same stable request IDs as the real runners."""
    path = project / "deepscaler/data/test" / (task + ".json")
    data = json.loads(path.read_text(encoding="utf-8"))
    if task in ("calendar", "meeting"):
        return [(row["prompt_0shot"], row["golden_plan"], f"naturalplan:{task}:{key}")
                for key, row in data.items()]
    if task in TASKS[-2:]:
        sys.path.insert(0, str(project))
        from BBH.bbh_dataset import load_bbh_examples
        return [(row.prompt, row.target, "bbh:" + row.sample_id) for row in load_bbh_examples(
            str(path.parent), description_dir=str(project / "BBH/cot_zeroshot"), tasks=[task])]
    if task == "gpqa_diamond":
        return [(row["question"], row["answer"], f"gpqa_diamond:{index}") for index, row in enumerate(data)]
    return [(row["problem"], row["answer"], None) for row in data]


def layout(task):
    if task in ("aime", "math"):
        return ".generation_tmp.jsonl", ".token_entropies.jsonl"
    if task in ("calendar", "meeting"):
        return ".staging/.bon_generation.jsonl", ".bon_token_entropies.jsonl"
    return ".bon_generation.jsonl", ".bon_token_entropies.jsonl"


def inspect_generation(path, inputs):
    """Keep fingerprints, not token arrays: memory is bounded by one rollout."""
    found, entropy_keys = {}, {}
    for row in jsonl(path):
        index, sequence = int(row["sample_idx"]), int(row["sequence_idx"])
        key = (index, sequence)
        if not 0 <= index < len(inputs) or not 0 <= sequence < 8:
            raise ValueError(f"Out-of-range candidate {key} in {path}")
        problem, answer, request_id = inputs[index]
        if (row.get("status", "ok") != "ok" or row.get("error")
                or row.get("problem") != problem or row.get("gold_answer") != answer
                or (request_id is not None and row.get("request_id") != request_id)):
            raise ValueError(f"Candidate {key} does not match current dataset/request identity: {path}")
        prompt, response, probabilities = (row.get(name) for name in
                                          ("prompt_token_ids", "response_token_ids", "token_logprobs"))
        if (not isinstance(prompt, list) or not isinstance(response, list) or not response
                or not isinstance(probabilities, list) or len(response) != len(probabilities)
                or len(response) > 40960 or len(prompt) + len(response) > 40960
                or not isinstance(row.get("full_output"), str)
                or any(not isinstance(x, (int, float)) or not math.isfinite(x) for x in probabilities)):
            raise ValueError(f"Incomplete/over-budget tokens or logprobs for {key}: {path}")
        signature = digest([prompt, response, probabilities, row["full_output"]])
        if key in found and found[key] != signature:
            raise ValueError(f"Conflicting copies of candidate {key}: {path}")
        found[key] = signature
        # Match the existing entropy cache's exact serialization, including its
        # default ASCII escaping (token IDs are integers).
        token_hash = hashlib.sha256(json.dumps([prompt, response], separators=(",", ":")).encode()).hexdigest()
        entropy_keys[key] = token_hash, len(response)
    expected = {(index, sequence) for index in range(len(inputs)) for sequence in range(8)}
    if set(found) != expected:
        raise ValueError(f"Generation cache incomplete: {path}; expected {len(expected)}, found {len(found)} candidates")
    return found, entropy_keys


def inspect_entropy(path, generation):
    found = set()
    for row in jsonl(path):
        key = int(row["sample_idx"]), int(row["sequence_idx"])
        values = row.get("token_entropies", [])
        fingerprint = hashlib.sha256(json.dumps([row.get("prompt_token_ids", []),
                                                  row.get("response_token_ids", [])], separators=(",", ":")).encode()).hexdigest()
        if (key not in generation or row.get("status") != "ok" or row.get("schema_version") != 1
                or row.get("token_fingerprint") != fingerprint
                or generation[key] != (fingerprint, len(values))
                or len(values) != len(row.get("response_token_ids", []))
                or any(not isinstance(x, (int, float)) or not math.isfinite(x) for x in values)):
            raise ValueError(f"Entropy is incomplete or does not match candidate {key}: {path}")
        found.add(key)
    if found != set(generation):
        raise ValueError(f"Entropy cache incomplete: {path}; expected {len(generation)}, found {len(found)} candidates")


def inspect_sources(args):
    sources, errors = {}, []
    for task in args.tasks:
        directory = args.source_root / (task + "_12_0.8") / args.source_folder
        generation, entropy = (directory / name for name in layout(task))
        try:
            inputs = expected_inputs(args.project_root, task)
            signatures, entropy_keys = inspect_generation(generation, inputs)
            inspect_entropy(entropy, entropy_keys)
            sources[task] = dict(generation=generation, entropy=entropy, inputs=inputs,
                                 signatures=signatures, generation_sha256=file_digest(generation),
                                 entropy_sha256=file_digest(entropy))
            print(f"Checked {task}: {len(inputs)} questions, {len(signatures)} candidates; {directory}", flush=True)
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors.append(f"{task}: {error}")
    if errors:
        raise ValueError("Source cache checks failed; nothing was copied or evaluated:\n" + "\n".join(errors))
    return sources


def output_dir(args, task, count, prm=None):
    return args.output_root / f"{task}_{count}_0.8_40960" / (prm.output if prm else args.train_dir.name)


def cached_targets(args):
    for count in args.segments:
        for task in args.tasks:
            yield task, count, None
            if task not in ("aime", "math"):
                for prm in PRMS:
                    yield task, count, prm


def provenance(args, source, task, count, prm):
    return dict(schema_version=1, task=task, num_segments=count, entropy_threshold=0.8,
                phase_partition_algorithm="original", max_tokens=40960, max_model_len=40960,
                n=8, ns=[1, 2, 4, 8], model_path=str(args.model_path),
                train_dir=str(args.train_dir), scorer=prm.output if prm else args.train_dir.name,
                generation_sha256=source["generation_sha256"], entropy_sha256=source["entropy_sha256"])


def prepare(args, sources):
    jobs, markers = [], []
    # Preflight every destination before writing any directory or cache.
    for task, count, prm in cached_targets(args):
        directory, source = output_dir(args, task, count, prm), sources[task]
        marker, identity = directory / MARKER_FILE, provenance(args, source, task, count, prm)
        if marker.exists():
            if json.loads(marker.read_text(encoding="utf-8")) != identity:
                raise ValueError(f"Experiment settings/source changed; use a new --output-root: {directory}")
        elif directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"Unrecognized existing output directory: {directory}")
        existing_generation = directory / layout(task)[0]
        if existing_generation.exists():
            signatures, _ = inspect_generation(existing_generation, source["inputs"])
            if signatures != source["signatures"]:
                raise ValueError(f"Target rollouts differ from the common source: {existing_generation}")
        markers.append((marker, identity))
        for source_name, destination_name in zip(("generation", "entropy"), layout(task)):
            destination = directory / destination_name
            if not destination.exists():
                jobs.append((source[source_name], destination))
    required = sum(source.stat().st_size for source, _ in jobs)
    existing = args.output_root
    while not existing.exists():
        existing = existing.parent
    if shutil.disk_usage(existing).free < required:
        raise OSError(f"Insufficient disk space for independent cache copies: need {required / 2**30:.2f} GiB")
    print(f"Prepare {len(markers)} cache directories; copy {len(jobs)} files ({required / 2**30:.2f} GiB)", flush=True)
    for marker, identity in markers:
        marker.parent.mkdir(parents=True, exist_ok=True)
        if not marker.exists():
            marker.write_text(json.dumps(identity, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for source, destination in jobs:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".copying")
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)


def gpu_groups(gpus, size):
    if len(gpus) % size:
        raise ValueError(f"GPU count {len(gpus)} must be divisible by TP={size}")
    return ";".join(",".join(gpus[start:start + size]) for start in range(0, len(gpus), size))


def command(args, task, count, prm=None):
    project = args.project_root
    data = project / "deepscaler/data/test"
    result = [args.python]
    destination = output_dir(args, task, count, prm)
    if task in ("aime", "math") and prm:
        entry = project / f"scripts/4_best_of_n_via_phases_prm_rewards_on_generated_summary{prm.suffix}.py"
        transformer = output_dir(args, task, count)
        result += [str(entry), "--summary_jsonl", str(transformer / "summary.jsonl"),
                   "--steps_jsonl", str(transformer / "steps.jsonl"),
                   "--prm_model_path", str(args.models_root / prm.folder), "--output_dir", str(destination),
                   "--N", "8", "--prm_tensor_parallel_size", str(args.prm_tp),
                   "--prm_gpu_groups", gpu_groups(args.gpus, args.prm_tp),
                   "--dtype", "float16", "--max_length", "500000",
                   "--scoring_batch_size", str(args.prm_batch_size), "--trust_remote_code",
                   "--ns", "1", "2", "4", "8", "--resume"]
        if prm.marker:
            result += ["--phase_marker", prm.marker]
        if prm.positive:
            result += ["--positive_token", prm.positive, "--prm_system_prompt", ""]
        return result
    shared = task == "gpqa_diamond" or task in TASKS[-2:]
    prefix = "--bon_" if shared else "--"
    if task == "gpqa_diamond":
        entry = project / ("GPQA/baselines/run_prm_bon.py" if prm else "GPQA/baselines/run_transformer_bon.py")
        result += [str(entry), "--dataset_source", "local", "--local_dataset_path", str(data / (task + ".json"))]
    elif task in TASKS[-2:]:
        entry = project / ("BBH/run_prm_bon.py" if prm else "BBH/run_transformer_bon.py")
        result += [str(entry), "--data_dir", str(data), "--description_dir", str(project / "BBH/cot_zeroshot"), "--tasks", task]
    else:
        entry = ("scripts/3_best_of_n_via_phases_scores_qwen.py" if task in ("aime", "math") else
                 "NaturalPlan/evaluate_calendar_scheduling.py" if task == "calendar" else
                 "NaturalPlan/evaluate_meeting_planning.py")
        result += [str(project / entry), "--input_json", str(data / (task + ".json"))]
    def option(name, value):
        result.extend([prefix + name, str(value)])
    for name, value in [("model_path", args.model_path), ("output_dir", destination),
                        ("max_tokens", 40960), ("max_model_len", 40960),
                        ("gpus", gpu_groups(args.gpus, 1)), ("tensor_parallel_size", 1),
                        ("gpu_memory_utilization", 0.98), ("phase_partition_algorithm", "original"),
                        ("num_segments", count), ("entropy_threshold", 0.8), ("entropy_chunk_size", 16),
                        ("enable_thinking", "true"), ("seed", 42)]:
        option(name, value)
    option("N" if shared or task in ("aime", "math") else "BoN_N", 8)
    option("scoring_batch_size", args.prm_batch_size if prm else 128)
    option("candidate_batch_size" if shared else "batch_size", 1 if task == "aime" else 8)
    result += [prefix + "vllm_enforce_eager", prefix + "resume", "--ns", "1", "2", "4", "8"]
    if shared:
        option("chat_template", "qwen3")
    if not prm:
        for name, value in [("checkpoint_path", args.train_dir / "best_model.pt"),
                            ("training_metrics_json", args.train_dir / "metrics.json"),
                            ("transformer_type", "causal"), ("value_device", "cuda:0")]:
            option(name, value)
    else:
        tp = 1 if task in TASKS[-2:] else args.prm_tp
        for name, value in [("prm_name", prm.backend), ("prm_model_path", args.models_root / prm.folder),
                            ("prm_gpus", gpu_groups(args.gpus, tp)), ("prm_tensor_parallel_size", tp),
                            ("prm_dtype", "float16"), ("prm_max_length", 500000)]:
            result += ["--" + name, str(value)]
        if prm.marker:
            result += ["--prm_phase_marker", prm.marker]
        if prm.positive:
            result += ["--prm_positive_token", prm.positive]
        result += ["--prm_trust_remote_code"] if shared else ["--score_model", "prm", "--trust_remote_code"]
    return result


def model_preflight(args):
    required = [args.train_dir / "best_model.pt", args.train_dir / "metrics.json"]
    required += [Path(command(args, task, args.segments[0], prm)[1]) for task in args.tasks for prm in (None,) + PRMS]
    errors = [str(path) for path in required if not path.is_file()]
    for path in [args.model_path] + [args.models_root / prm.folder for prm in PRMS] + [args.models_root / "Llama-PRM800K"]:
        if not path.is_dir():
            errors.append(str(path))
    if errors:
        raise FileNotFoundError("Missing model/checkpoint/evaluator paths:\n" + "\n".join(sorted(set(errors))))
    adapter_path = args.models_root / "VersaPRM/adapter_config.json"
    adapter = json.loads(adapter_path.read_text(encoding="utf-8"))
    if Path(adapter["base_model_name_or_path"]).resolve() != (args.models_root / "Llama-PRM800K").resolve():
        raise ValueError(f"Set base_model_name_or_path in {adapter_path} to the local Llama-PRM800K directory")


def run(args):
    if args.dry_run:
        for count in args.segments:
            for task in args.tasks:
                for prm in (None,) + PRMS:
                    print(shlex.join(command(args, task, count, prm)))
        return
    model_preflight(args)
    sources = inspect_sources(args)
    prepare(args, sources)
    log_root = args.project_root / "results/eval/logs/phase_count_ablation" / (datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(args.gpus))
    for count in args.segments:
        for task in args.tasks:
            for prm in (None,) + PRMS:
                directory = output_dir(args, task, count, prm)
                if task in ("aime", "math") and prm:
                    marker = directory / MARKER_FILE
                    identity = provenance(args, sources[task], task, count, prm)
                    if marker.exists() and json.loads(marker.read_text(encoding="utf-8")) != identity:
                        raise ValueError(f"Incompatible existing PRM result directory: {directory}")
                    if not marker.exists():
                        if directory.exists() and any(directory.iterdir()):
                            raise FileExistsError(f"Unrecognized output directory: {directory}")
                        directory.mkdir(parents=True, exist_ok=True)
                        marker.write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
                    transformer = output_dir(args, task, count)
                    for name in ("summary.jsonl", "steps.jsonl"):
                        if not (transformer / name).is_file():
                            raise FileNotFoundError(f"Transformer must finish first: {transformer / name}")
                log = log_root / f"{task}_{count}" / (directory.name + ".log")
                log.parent.mkdir(parents=True, exist_ok=True)
                cmd = command(args, task, count, prm)
                print(f"Running K={count} {task} {directory.name}; log: {log}", flush=True)
                with log.open("w", encoding="utf-8") as stream:
                    stream.write(shlex.join(cmd) + "\n"); stream.flush()
                    result = subprocess.run(cmd, cwd=args.project_root.parent, env=env, stdout=stream, stderr=subprocess.STDOUT)
                if result.returncode:
                    raise RuntimeError(f"Evaluation failed (exit {result.returncode}): {log}")
    summarize(args)


def summarize(args):
    rows, missing = [], []
    for count in args.segments:
        for task in args.tasks:
            for prm in (None,) + PRMS:
                directory = output_dir(args, task, count, prm)
                path = directory / "metrics.csv"
                if not path.is_file():
                    missing.append(str(path)); continue
                with path.open(encoding="utf-8-sig", newline="") as stream:
                    seen = set()
                    for row in csv.DictReader(stream):
                        for method in METHODS:
                            if "aggregation" in row and row["aggregation"] != method:
                                continue
                            value = row.get("accuracy") if "aggregation" in row else row.get(method + "_accuracy")
                            if value is None:
                                raise ValueError(f"Unrecognized metrics columns: {path}")
                            accuracy = float(value)
                            if not math.isfinite(accuracy) or not 0 <= accuracy <= 1:
                                raise ValueError(f"Invalid accuracy in {path}: {value}")
                            slot = int(row["n"]), method
                            if slot in seen or slot[0] not in (1, 2, 4, 8):
                                raise ValueError(f"Duplicate/unexpected metric {slot}: {path}")
                            seen.add(slot)
                            rows.append(dict(segments=count, entropy_threshold=0.8, dataset=task,
                                             scorer=directory.name, n=int(row["n"]), aggregation=method,
                                             accuracy=accuracy, metrics_path=str(path)))
                    expected = {(n, method) for n in (1, 2, 4, 8) for method in METHODS}
                    if seen != expected:
                        missing.append(str(path) + " (incomplete N/aggregation combinations)")
    args.output_root.mkdir(parents=True, exist_ok=True)
    path = args.output_root / "phase_count_best_of_n.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["segments", "entropy_threshold", "dataset", "scorer", "n", "aggregation", "accuracy", "metrics_path"])
        writer.writeheader(); writer.writerows(rows)
    status = args.output_root / "phase_count_summary_status.json"
    status.write_text(json.dumps(dict(complete=not missing, rows=len(rows), missing_metrics=missing), indent=2) + "\n", encoding="utf-8")
    print(f"Summary: {path}; {len(rows)} rows; {len(missing)} missing evaluations", flush=True)
    if missing:
        raise ValueError(f"Results are incomplete; missing evaluations are listed in {status}. Missing results are not counted as zero accuracy.")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["check", "prepare", "run", "summarize"], default="run")
    parser.add_argument("--project-root", type=Path, default=PROJECT)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--source-folder", default=OLD_FOLDER)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--train-dir", type=Path)
    parser.add_argument("--models-root", type=Path, default=Path("/mnt/wangchenglong/models"))
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--segments", nargs="+", type=int, default=[4, 8, 16, 20])
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--gpus", default=",".join(str(i) for i in range(32)))
    parser.add_argument("--prm-tp", type=int, default=2)
    parser.add_argument("--prm-batch-size", type=int, default=1)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    args.project_root = args.project_root.expanduser().resolve()
    args.source_root = (args.source_root or args.project_root / "results/eval/best_of_n_prms/Qwen3-8B").expanduser().resolve()
    args.output_root = (args.output_root or args.project_root / "results/eval/phase_count_ablation/Qwen3-8B_5000_12_0.8_8192").expanduser().resolve()
    args.train_dir = (args.train_dir or args.project_root / "results/train/phase_predict/12_0.8_8192/Qwen3-8B" / TRAIN_FOLDER).expanduser().resolve()
    # Existing entropy caches identify the model by its configured path string.
    # Preserve /mnt/... symlink aliases used by 1.4.3, rather than resolving them
    # to another spelling and forcing needless entropy recomputation.
    args.models_root = Path(os.path.abspath(args.models_root.expanduser()))
    args.model_path = Path(os.path.abspath((args.model_path or args.models_root / "Qwen3-8B").expanduser()))
    args.gpus = args.gpus.split(",")
    if (not args.gpus or any(not value.isdigit() for value in args.gpus) or len(set(args.gpus)) != len(args.gpus)
            or args.prm_tp < 1 or args.prm_batch_size < 1):
        parser.error("GPU IDs must be unique integers; PRM TP and batch size must be positive")
    if any(value not in (4, 8, 12, 16, 20) for value in args.segments) or len(set(args.segments)) != len(args.segments):
        parser.error("Use distinct segment counts from 4, 8, 12, 16, 20")
    if len(set(args.tasks)) != len(args.tasks):
        parser.error("Duplicate tasks")
    try:
        gpu_groups(args.gpus, args.prm_tp)
    except ValueError as error:
        parser.error(str(error))
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.stage == "run":
        run(args)
    elif args.stage == "summarize":
        summarize(args)
    else:
        sources = inspect_sources(args)
        if args.stage == "prepare":
            prepare(args, sources)


if __name__ == "__main__":
    main()
