#!/usr/bin/env python3
"""README 1.4.4-新增: six PRMs on the completed DS-7B seven-task rollout pool."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from scripts.run_phase_count_ablation import (
    METHODS, PRMS, TASKS, TRAIN_FOLDER, digest, expected_inputs, file_digest,
    gpu_groups, inspect_entropy, inspect_generation, jsonl, layout,
)

MARKER = ".ds7b_prm_baselines.json"


def source_dir(args, task):
    return args.source_root / (task + "_12_0.8") / args.source_folder


def output_dir(args, task, prm):
    return args.output_root / (task + "_12_0.8") / prm.output


def inspect_math(directory, inputs):
    """Check paired final files without importing the Transformer or its scores."""
    expected = {(index, sequence) for index in range(len(inputs)) for sequence in range(8)}
    summaries = {}
    for row in jsonl(directory / "summary.jsonl"):
        key = int(row["sample_idx"]), int(row["sequence_idx"])
        if key not in expected:
            raise ValueError(f"Unexpected candidate {key}: {directory}")
        problem, answer, _ = inputs[key[0]]
        if (row.get("problem") != problem or row.get("gold_answer") != answer
                or row.get("error") or row.get("grade_error")
                or row.get("status", "ok") != "ok" or row.get("valid_for_selection") is not True
                or not isinstance(row.get("is_correct"), bool)
                or not isinstance(row.get("full_output"), str) or not row["full_output"]
                or not isinstance(row.get("num_generated_tokens"), int)
                or not 0 < row["num_generated_tokens"] <= 40960):
            raise ValueError(f"Incomplete/invalid math summary candidate {key}: {directory}")
        ranges = row.get("phase_ranges")
        if not isinstance(ranges, list) or not 1 <= len(ranges) <= 12:
            raise ValueError(f"Missing/incompatible original-12 phase ranges for {key}: {directory}")
        next_start = 1
        for pair in ranges:
            if (not isinstance(pair, list) or len(pair) != 2
                    or any(not isinstance(value, int) for value in pair)
                    or pair[0] != next_start or pair[1] < pair[0]):
                raise ValueError(f"Invalid phase ranges for {key}: {directory}")
            next_start = pair[1] + 1
        signature = digest([row["full_output"], row["is_correct"], row.get("num_steps"), ranges])
        if key in summaries and summaries[key][0] != signature:
            raise ValueError(f"Conflicting math summary records for {key}: {directory}")
        # This is the generic evaluator's exact double-newline/strip splitting.
        text_steps = [part.strip() for part in row["full_output"].split("\n\n") if part.strip()]
        summaries[key] = signature, row["is_correct"], row.get("num_steps"), next_start - 1, digest(text_steps)
    steps_found = {}
    for row in jsonl(directory / "steps.jsonl"):
        key = int(row["sample_idx"]), int(row["sequence_idx"])
        if key not in summaries:
            raise ValueError(f"Steps have no matching summary {key}: {directory}")
        _, correct, count, last_phase_end, text_hash = summaries[key]
        problem, answer, _ = inputs[key[0]]
        steps = row.get("steps")
        if (row.get("problem") != problem or row.get("gold_answer") != answer
                or row.get("error") or row.get("grade_error") or row.get("status", "ok") != "ok"
                or row.get("is_correct") is not correct
                or not isinstance(steps, list) or len(steps) != count or last_phase_end > len(steps)
                or any(not isinstance(step, dict) or not isinstance(step.get("step"), str)
                       or step.get("phase_frontier") not in (0, 1, 2) for step in steps)):
            raise ValueError(f"Incomplete/mismatched steps for {key}: {directory}")
        if digest([step["step"] for step in steps]) != text_hash:
            raise ValueError(f"Steps are not from the summary's answer for {key}: {directory}")
        signature = digest(steps)
        if key in steps_found and steps_found[key] != signature:
            raise ValueError(f"Conflicting math steps for {key}: {directory}")
        steps_found[key] = signature
    if set(summaries) != expected or set(steps_found) != expected:
        raise ValueError(f"Incomplete math source: expected {len(expected)} summary/steps pairs: {directory}")


def inspect_sources(args):
    sources, errors = {}, []
    for task in args.tasks:
        directory = source_dir(args, task)
        try:
            inputs = expected_inputs(args.project_root, task)
            if task in ("aime", "math"):
                inspect_math(directory, inputs)
                files = {name: directory / name for name in ("summary.jsonl", "steps.jsonl")}
                signatures = None
            else:
                generation, entropy = (directory / name for name in layout(task))
                signatures, tokens = inspect_generation(generation, inputs)
                inspect_entropy(entropy, tokens)
                # Reject caches explicitly identified as another generator.
                for row in jsonl(entropy):
                    model = str(row.get("entropy_model", {}).get("model_path", "")).replace("\\", "/").rstrip("/")
                    if model.rsplit("/", 1)[-1] not in {args.model_path.name, "DeepSeek-R1-Distill-Qwen-7B"}:
                        raise ValueError(f"Entropy cache does not identify the DS-7B model: {entropy}")
                files = dict(zip(layout(task), (generation, entropy)))
            sources[task] = dict(inputs=inputs, signatures=signatures, files=files,
                                 hashes={name: file_digest(path) for name, path in files.items()})
            print(f"Checked DS-7B {task}: {len(inputs)} questions, {len(inputs) * 8} candidates; {directory}", flush=True)
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors.append(f"{task}: {error}")
    if errors:
        raise ValueError("DS-7B source checks failed; no evaluation was started:\n" + "\n".join(errors))
    return sources


def identity(args, task, prm, source):
    return dict(schema_version=1, generator="DeepSeek-R1-Distill-Qwen-7B", task=task,
                source_folder=args.source_folder, source_files=source["hashes"],
                model_path=str(args.model_path), prm_model_path=str(args.models_root / prm.folder),
                scorer=prm.backend, partition="original", segments=12, entropy_threshold=0.8,
                n=8, ns=[1, 2, 4, 8], max_tokens=40960, max_model_len=40960)


def prepare(args, sources):
    markers, copies = [], []
    for task in args.tasks:
        source = sources[task]
        for prm in PRMS:
            directory = output_dir(args, task, prm)
            marker, config = directory / MARKER, identity(args, task, prm, source)
            if marker.exists():
                if json.loads(marker.read_text(encoding="utf-8")) != config:
                    raise ValueError(f"Source/model/settings changed; use a new --output-root: {directory}")
            elif directory.exists() and any(directory.iterdir()):
                raise FileExistsError(f"Unrecognized existing PRM output: {directory}")
            markers.append((marker, config))
            if task in ("aime", "math"):
                continue  # All six scorers read the same immutable summary/steps.
            generation_path = directory / layout(task)[0]
            if generation_path.exists():
                signatures, _ = inspect_generation(generation_path, source["inputs"])
                if signatures != source["signatures"]:
                    raise ValueError(f"PRM target candidates differ from the DS-7B source: {generation_path}")
            for name, path in source["files"].items():
                if not (directory / name).exists():
                    copies.append((path, directory / name))
    required = sum(path.stat().st_size for path, _ in copies)
    existing = args.output_root
    while not existing.exists():
        existing = existing.parent
    if shutil.disk_usage(existing).free < required:
        raise OSError(f"Insufficient space for independent cache copies: {required / 2**30:.2f} GiB required")
    print(f"Prepare {len(markers)} PRM outputs; copy {len(copies)} DS-7B cache files ({required / 2**30:.2f} GiB)", flush=True)
    for marker, config in markers:
        marker.parent.mkdir(parents=True, exist_ok=True)
        if not marker.exists():
            marker.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    for source, destination in copies:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".copying")
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)


def command(args, task, prm):
    project, destination = args.project_root, output_dir(args, task, prm)
    result = [args.python]
    if task in ("aime", "math"):
        entry = project / f"scripts/4_best_of_n_via_phases_prm_rewards_on_generated_summary{prm.suffix}.py"
        source = source_dir(args, task)
        result += [str(entry), "--summary_jsonl", str(source / "summary.jsonl"),
                   "--steps_jsonl", str(source / "steps.jsonl"), "--output_dir", str(destination),
                   "--prm_model_path", str(args.models_root / prm.folder), "--N", "8", "--ns", "1", "2", "4", "8",
                   "--prm_tensor_parallel_size", str(args.prm_tp), "--prm_gpu_groups", gpu_groups(args.gpus, args.prm_tp),
                   "--dtype", "float16", "--max_length", "500000", "--scoring_batch_size", str(args.prm_batch_size),
                   "--trust_remote_code", "--resume"]
        if prm.marker:
            result += ["--phase_marker", prm.marker]
        if prm.positive:
            result += ["--positive_token", prm.positive, "--prm_system_prompt", ""]
        return result
    data = project / "deepscaler/data/test"
    shared = task == "gpqa_diamond" or task in TASKS[-2:]
    if task == "gpqa_diamond":
        result += [str(project / "GPQA/baselines/run_prm_bon.py"), "--dataset_source", "local",
                   "--local_dataset_path", str(data / (task + ".json"))]
    elif shared:
        result += [str(project / "BBH/run_prm_bon.py"), "--data_dir", str(data),
                   "--description_dir", str(project / "BBH/cot_zeroshot"), "--tasks", task]
    else:
        entry = "evaluate_calendar_scheduling.py" if task == "calendar" else "evaluate_meeting_planning.py"
        result += [str(project / "NaturalPlan" / entry), "--input_json", str(data / (task + ".json")),
                   "--score_model", "prm", "--qwen3_model", "false"]
    prefix = "--bon_" if shared else "--"
    for name, value in [("model_path", args.model_path), ("output_dir", destination),
                        ("N" if shared else "BoN_N", 8), ("max_tokens", 40960), ("max_model_len", 40960),
                        ("gpus", gpu_groups(args.gpus, 1)), ("tensor_parallel_size", 1),
                        ("gpu_memory_utilization", 0.98), ("phase_partition_algorithm", "original"),
                        ("num_segments", 12), ("entropy_threshold", 0.8), ("entropy_chunk_size", 16),
                        ("scoring_batch_size", args.prm_batch_size), ("candidate_batch_size" if shared else "batch_size", 8),
                        ("seed", 42), ("legacy_script_path", project / "scripts/3_best_of_n_via_phases_scores.py")]:
        result += [prefix + name, str(value)]
    if shared:
        result += ["--bon_chat_template", "deepseek_r1_distill_qwen"]
    tp = 1 if task in TASKS[-2:] else args.prm_tp
    for name, value in [("prm_name", prm.backend), ("prm_model_path", args.models_root / prm.folder),
                        ("prm_gpus", gpu_groups(args.gpus, tp)), ("prm_tensor_parallel_size", tp),
                        ("prm_dtype", "float16"), ("prm_max_length", 500000)]:
        result += ["--" + name, str(value)]
    if prm.marker:
        result += ["--prm_phase_marker", prm.marker]
    if prm.positive:
        result += ["--prm_positive_token", prm.positive]
    result += [prefix + "resume", prefix + "vllm_enforce_eager", "--ns", "1", "2", "4", "8"]
    result += ["--prm_trust_remote_code"] if shared else ["--trust_remote_code"]
    return result


def model_preflight(args):
    required = [args.project_root / "scripts/3_best_of_n_via_phases_scores.py"]
    required += [Path(command(args, task, prm)[1]) for task in args.tasks for prm in PRMS]
    missing = [str(path) for path in required if not path.is_file()]
    for directory in [args.model_path, args.models_root / "Llama-PRM800K"] + [args.models_root / prm.folder for prm in PRMS]:
        if not directory.is_dir():
            missing.append(str(directory))
    if missing:
        raise FileNotFoundError("Missing model/evaluator paths:\n" + "\n".join(sorted(set(missing))))
    adapter = args.models_root / "VersaPRM/adapter_config.json"
    config = json.loads(adapter.read_text(encoding="utf-8"))
    if Path(config["base_model_name_or_path"]).resolve() != (args.models_root / "Llama-PRM800K").resolve():
        raise ValueError(f"Set base_model_name_or_path in {adapter} to the local Llama-PRM800K directory")


def read_metrics(path):
    rows, seen = [], set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            for method in METHODS:
                if "aggregation" in row and row["aggregation"] != method:
                    continue
                n = int(row["n"])
                value = float(row["accuracy"] if "aggregation" in row else row[method + "_accuracy"])
                if (n, method) in seen or n not in (1, 2, 4, 8) or not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError(f"Invalid or duplicate Best-of-N metric: {path}")
                seen.add((n, method))
                rows.append(dict(n=n, aggregation=method, accuracy=value))
    if seen != {(n, method) for n in (1, 2, 4, 8) for method in METHODS}:
        raise ValueError(f"Incomplete N/aggregation combinations: {path}")
    return rows


def summarize(args):
    baselines, comparison, missing = [], [], []
    for task in args.tasks:
        for prm in (None,) + PRMS:
            path = (output_dir(args, task, prm) if prm else source_dir(args, task)) / "metrics.csv"
            try:
                rows = [dict(generator="DS-7B", dataset=task, scorer=prm.output if prm else args.source_folder,
                             **row, metrics_path=str(path)) for row in read_metrics(path)]
                comparison.extend(rows)
                if prm:
                    baselines.extend(rows)
            except (OSError, ValueError, KeyError) as error:
                missing.append(dict(scorer=prm.output if prm else "Transformer", task=task, metrics_path=str(path), error=str(error)))
    directory = args.output_root / "ds7b_prm_baselines_summary"
    directory.mkdir(parents=True, exist_ok=True)
    fields = ["generator", "dataset", "scorer", "n", "aggregation", "accuracy", "metrics_path"]
    for name, rows in [("ds7b_prm_best_of_n.csv", baselines), ("ds7b_transformer_vs_prms.csv", comparison)]:
        with (directory / name).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader(); writer.writerows(rows)
    status = directory / "status.json"
    status.write_text(json.dumps(dict(complete=not missing, prm_rows=len(baselines), comparison_rows=len(comparison), missing=missing), indent=2) + "\n", encoding="utf-8")
    print(f"DS-7B summary: {directory}; {len(baselines)} PRM rows; {len(missing)} missing/incomplete evaluations", flush=True)
    if missing:
        raise ValueError(f"Summary is incomplete; missing results are not counted as zero accuracy. See {status}")


def run(args):
    if args.dry_run:
        for task in args.tasks:
            for prm in PRMS:
                print(shlex.join(command(args, task, prm)))
        return
    model_preflight(args)
    sources = inspect_sources(args)
    prepare(args, sources)
    logs = args.project_root / "results/eval/logs/ds7b_prm_baselines" / (datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(args.gpus))
    for task in args.tasks:
        for prm in PRMS:
            cmd = command(args, task, prm)
            log = logs / task / (prm.output + ".log")
            log.parent.mkdir(parents=True, exist_ok=True)
            print(f"Running DS-7B {task} / {prm.output}; log: {log}", flush=True)
            with log.open("w", encoding="utf-8") as stream:
                stream.write(shlex.join(cmd) + "\n"); stream.flush()
                result = subprocess.run(cmd, cwd=args.project_root.parent, env=env, stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"PRM evaluation failed (exit {result.returncode}): {log}")
    summarize(args)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["check", "prepare", "run", "summarize"], default="run")
    parser.add_argument("--project-root", type=Path, default=PROJECT)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--source-folder", default=TRAIN_FOLDER)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--models-root", type=Path, default=Path("/mnt/wangchenglong/models"))
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--gpus", default=",".join(str(i) for i in range(32)))
    parser.add_argument("--prm-tp", type=int, default=2)
    parser.add_argument("--prm-batch-size", type=int, default=1)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    args.project_root = args.project_root.expanduser().resolve()
    args.source_root = (args.source_root or args.project_root / "results/eval/best_of_n_prms/DS-7B").expanduser().resolve()
    args.output_root = (args.output_root or args.source_root).expanduser().resolve()
    # Keep configured symlink spellings to retain existing entropy-cache identity.
    args.models_root = Path(os.path.abspath(args.models_root.expanduser()))
    args.model_path = Path(os.path.abspath((args.model_path or args.models_root / "DeepSeek-R1-Distill-Qwen-7B").expanduser()))
    args.gpus = args.gpus.split(",")
    if (any(not value.isdigit() for value in args.gpus) or len(set(args.gpus)) != len(args.gpus)
            or args.prm_tp < 1 or args.prm_batch_size < 1 or len(set(args.tasks)) != len(args.tasks)):
        parser.error("Use unique integer GPU IDs/tasks and positive PRM TP/batch size")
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
