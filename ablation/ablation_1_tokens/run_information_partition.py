"""Run existing benchmark entry points on one GPU and merge their native outputs."""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from ablation.ablation_1_tokens.run_information_32gpu import records, math_index, dataset_size, write_json


def publish_inputs_before_scoring(job, runtime=None):
    if not job.get("ready_file"):
        return

    def publish():
        # Native scoring starts after generation and phase-cache writers close.
        write_json(job["ready_file"], dict(output=str(job["output"]), complete=True))

    if runtime is not None:
        original = runtime.score_prepared_candidates

        def score(*args, **kwargs):
            publish()
            return original(*args, **kwargs)

        runtime.score_prepared_candidates = score
    else:
        service = importlib.import_module(
            "ablation.ablation_1_tokens.transformer_bon_ablation_1_tokens.text.service"
        ).TokenBestOfNService
        original = service._score_prepared_entries

        def score(self, *args, **kwargs):
            publish()
            yield from original(self, *args, **kwargs)

        service._score_prepared_entries = score


def run_worker(job):
    dataset, signal = job["dataset"], job["signal"]
    start, end = job["start"], job["end"]
    sys.argv = job["command"][2:]
    if dataset in ("aime", "math"):
        module = importlib.import_module(
            f"ablation.ablation_1_tokens.transformer_bon_ablation_1_tokens.{signal}.runtime"
        )
        publish_inputs_before_scoring(job, module)
        module.main()
        return
    if dataset in ("calendar", "meeting"):
        module = importlib.import_module(f"NaturalPlan.run_{signal}_transformer_bon_ablation_1_tokens")
        native = importlib.import_module(f"NaturalPlan.bon_runner_{dataset}")
        original_requests = native.make_requests

        def make_requests(*args, **kwargs):
            requests = original_requests(*args, **kwargs)
            for request in requests:
                request.metadata["sample_idx"] += start
            return requests

        native.make_requests = make_requests
    elif dataset == "gpqa_diamond":
        module = importlib.import_module(f"GPQA.baselines.run_{signal}_transformer_bon_ablation_1_tokens")
        native = module.base_runner
        original_load = native.load_gpqa_dataset

        def load_gpqa_dataset(*args, **kwargs):
            # Normalize the complete dataset first, retaining its original IDs,
            # option ordering, metadata and per-question evaluation seeds.
            return original_load(*args, **kwargs)[start:end]

        native.load_gpqa_dataset = load_gpqa_dataset
    else:
        module = importlib.import_module(f"BBH.run_{signal}_transformer_bon_ablation_1_tokens")
        native = module.base_runner
        original_load, original_requests = native.load_bbh_examples, native.build_requests

        def load_bbh_examples(*args, **kwargs):
            return original_load(*args, **kwargs)[start:end]

        def build_requests(*args, **kwargs):
            requests = original_requests(*args, **kwargs)
            for request in requests:
                request.metadata["sample_idx"] += start
            return requests

        native.load_bbh_examples, native.build_requests = load_bbh_examples, build_requests
    publish_inputs_before_scoring(job)
    module.main()


def merge_results(job, parts, data, n=8):
    """Restore global math indices and commit only complete, disjoint outputs."""
    output = job["output"]
    output.mkdir(parents=True, exist_ok=True)
    expected = {(index, sequence) for index in range(dataset_size(job["dataset"], data)) for sequence in range(n)}
    for filename in ("summary.jsonl", "steps.jsonl"):
        temporary = output / (filename + ".merge_tmp")
        seen = set()
        with temporary.open("w", encoding="utf-8") as handle:
            for part in parts:
                for row in records(part["output"] / filename):
                    if job["dataset"] in ("aime", "math"):
                        local = int(row["sample_idx"])
                        if not 0 <= local < part["end"] - part["start"]:
                            raise ValueError(f"Out-of-part math index in {part['output']}")
                        global_index = part["start"] + local
                        math_index(row, global_index, global_index, data)
                    index = int(row["sample_idx"])
                    key = (index, int(row["sequence_idx"]))
                    if key in seen or key not in expected or not part["start"] <= index < part["end"]:
                        raise ValueError(f"Overlapping or invalid final result {key} in {part['output']}")
                    seen.add(key)
                    handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        if seen != expected:
            raise ValueError(f"Incomplete {filename} for {job['dataset']}: {len(seen)} / {len(expected)} candidates")
        os.replace(temporary, output / filename)


class CompletedService:
    """Let native GPQA/BBH reporting consume fully merged result stores."""

    def generate_and_select_many(self, requests, *, skip_request_ids=None, **kwargs):
        missing = {request.request_id for request in requests} - set(skip_request_ids or ())
        if missing:
            raise ValueError(f"Merged benchmark results are incomplete: {sorted(missing)[:5]}")
        return iter(())


def native_report(job, data):
    dataset, output = job["dataset"], job["output"]
    if dataset in ("aime", "math"):
        native = importlib.import_module("scripts.3_best_of_n_via_phases_scores_qwen")
        summaries = {(int(row["sample_idx"]), int(row["sequence_idx"])): row
                     for row in records(output / "summary.jsonl")}
        native.evaluate_best_of_n(SimpleNamespace(N=8, ns=[1, 2, 4, 8], n_trials=1, eval_seed=42), data, summaries, output)
    elif dataset in ("calendar", "meeting"):
        native = importlib.import_module(f"NaturalPlan.bon_runner_{dataset}")
        rows = native.load_official_data(str(ROOT / f"deepscaler/data/test/{dataset}.json"))
        native.evaluate_nested_bon(output, rows, [1, 2, 4, 8], 1, 42)
    else:
        name = "GPQA.baselines.run_transformer_bon" if dataset == "gpqa_diamond" else "BBH.run_transformer_bon"
        native = importlib.import_module(name)
        command = list(job["command"][3:])
        index = command.index("--bon_transformer_signal")
        del command[index:index + 2]
        args = native.build_parser().parse_args(command)
        native.run(args, service=CompletedService())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job_json", type=Path, required=True)
    args = parser.parse_args()
    run_worker(json.loads(args.job_json.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
