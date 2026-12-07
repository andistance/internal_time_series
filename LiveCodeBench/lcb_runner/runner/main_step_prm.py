import os
import json
import csv
import math
from pathlib import Path
from datetime import datetime

from lcb_runner.runner.parser import get_args
from lcb_runner.utils.scenarios import Scenario
from lcb_runner.lm_styles import LanguageModel, LanguageModelStore, LMStyle
from lcb_runner.runner.runner_utils import build_runner
from lcb_runner.utils.path_utils import get_output_path
from lcb_runner.evaluation import extract_instance_results
from lcb_runner.runner.scenario_router import (
    build_prompt_benchmark,
    combine_results,
    sort_and_extract_save_results,
    get_metrics,
)
from lcb_runner.evaluation.compute_code_generation_metrics import codegen_metrics
from lcb_runner.runner.transformer_bon_runner import AGGREGATIONS

# Keep this module structurally identical to main.py: the step-level entry
# changes only parser defaults and the reusable scoring service.
import sys

_WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
_LCB_ROOT = Path(__file__).resolve().parents[2]
for _import_root in (_WORKSPACE_ROOT, _LCB_ROOT):
    if str(_import_root) not in sys.path:
        sys.path.insert(0, str(_import_root))

from scripts.transformer_bon.step_entry import (
    livecodebench_step_service,
    load_step_entry,
)

_step_parser = load_step_entry(
    Path(__file__).with_name("parser.py"),
    "lcb_runner.runner._step_prm_parser",
)
get_args = _step_parser.get_args


def _legacy_main(args=None):
    if args is None:
        args = get_args()

    model = LanguageModelStore[args.model]
    benchmark, format_prompt = build_prompt_benchmark(args)
    if args.debug:
        print(f"Running with {len(benchmark)} instances in debug mode")
        benchmark = benchmark[:15]

    output_path = get_output_path(model.model_repr, args)
    eval_file = output_path.replace(".json", "_eval.json")
    eval_all_file = output_path.replace(".json", "_eval_all.json")

    if args.continue_existing or args.continue_existing_with_eval:
        if os.path.exists(output_path):
            with open(output_path, "r") as f:
                old_save_results = json.load(f)
        elif os.path.exists(eval_all_file):
            with open(eval_all_file, "r") as f:
                old_save_results = json.load(f)
        else:
            print(
                f"File {output_path} does not exist in --continue_existing, starting from scratch"
            )
            old_save_results = []

        old_save_results = [
            instance
            for instance in old_save_results
            if instance["output_list"] and [x for x in instance["output_list"] if x]
        ]
        old_save_results_question_ids = [
            instance["question_id"] for instance in old_save_results
        ]
        remaining_benchmark = [
            instance
            for instance in benchmark
            if instance.question_id not in old_save_results_question_ids
        ]
        print(
            f"Found {len(old_save_results)} existing generations, continuing with {len(remaining_benchmark)} remaining"
        )
    else:
        old_save_results = []
        remaining_benchmark = benchmark

    runner = None
    if len(remaining_benchmark) > 0:
        runner = build_runner(args, model)
        try:
            results: list[list[str]] = runner.run_main(
                remaining_benchmark, format_prompt
            )
        finally:
            if args.generation_backend == "transformer_bon":
                runner.close()
    else:
        results = []

    combined_results = combine_results(
        args.scenario, results, model, args.cot_code_execution
    )

    save_results = []
    for instance, (outputs_list, extracted_list) in zip(
        remaining_benchmark, combined_results
    ):
        record = instance.insert_output(outputs_list, extracted_list)
        if args.generation_backend == "transformer_bon":
            record["best_of_n"] = runner.metadata_for_question(
                instance.question_id
            )
        save_results.append(record)

    if args.continue_existing or args.continue_existing_with_eval:
        save_results += old_save_results

    save_results, combined_results = sort_and_extract_save_results(
        args.scenario, save_results
    )
    bon_metadata_by_question_id = {
        record["question_id"]: record.get("best_of_n")
        for record in save_results
        if record.get("best_of_n")
    }

    with open(output_path, "w") as f:
        json.dump(save_results, f, indent=4)

    # for i in range(len(combined_results)):
    #     for j in range(len(combined_results[i][1])):
    #         if "def solve()" in combined_results[i][1][j]:
    #             from lcb_runner.utils.extraction_utils import extract_code, LMStyle

    #             combined_results[i][1][j] = extract_code(
    #                 combined_results[i][0][j], LMStyle.Gemini
    #             )
    #             if "\nsolve()" not in combined_results[i][1][j]:
    #                 combined_results[i][1][j] += "\n\nsolve()"

    #                 # combined_results[i][1][j] += "\n\nsolve()"
    #                 print(combined_results[i][1][j])

    if args.evaluate:
        if args.continue_existing_with_eval and os.path.exists(eval_all_file):
            with open(eval_all_file) as fp:
                old_eval_all_results = json.load(fp)

            if os.path.exists(eval_file):
                with open(eval_file) as fp:
                    old_eval_results = json.load(fp)
            else:
                old_eval_results = None

            old_eval_results_question_ids = [
                instance["question_id"] for instance in old_eval_all_results
            ]
            remaining_indices = [
                idx
                for idx in range(len(benchmark))
                if benchmark[idx].question_id not in old_eval_results_question_ids
            ]
            benchmark = [benchmark[idx] for idx in remaining_indices]
            combined_results = [combined_results[idx] for idx in remaining_indices]

            old_eval_size = len(old_eval_results_question_ids)
            new_eval_size = len(benchmark)

            if new_eval_size == 0:
                return

            print(f"Found {old_eval_size}, running evals for {new_eval_size} problems")

            metrics = get_metrics(args.scenario, args, benchmark, combined_results)
            graded = extract_instance_results(metrics[1])

            if old_eval_results:
                for key in metrics[0]:
                    if key in old_eval_results[0]:
                        if key != "detail":
                            metrics[0][key] = (
                                old_eval_size * old_eval_results[0][key]
                                + new_eval_size * metrics[0][key]
                            )
                            metrics[0][key] /= old_eval_size + new_eval_size

                for key in metrics[0]["detail"]:
                    if key in old_eval_results[0]["detail"]:
                        metrics[0]["detail"][key] = {
                            **metrics[0]["detail"][key],
                            **old_eval_results[0]["detail"][key],
                        }
                metrics[1] = {**metrics[1], **old_eval_results[1]}
            else:
                print("Old eval file not present, cannot update eval file")
                metrics = {}

        else:
            metrics = get_metrics(args.scenario, args, benchmark, combined_results)
            graded = extract_instance_results(metrics[1])
            old_eval_all_results = []
            old_eval_results = []

        if args.scenario == Scenario.codegeneration:
            if metrics:
                metadatas = metrics[2]
            else:
                metadatas = [[] for _ in benchmark]
            save_eval_results = [
                instance.insert_output_evaluation(
                    outputs_list, extracted_list, graded_list, metadata=meta
                )
                for instance, (outputs_list, extracted_list), graded_list, meta in zip(
                    benchmark, combined_results, graded, metadatas
                )
            ]
            if args.generation_backend == "transformer_bon":
                for row in save_eval_results:
                    metadata = bon_metadata_by_question_id.get(row["question_id"])
                    if metadata is not None:
                        row["best_of_n"] = metadata
            if metrics and old_eval_results:
                old_eval_results
                metrics[2] = old_eval_results[2] + metrics[2]
        elif args.scenario == Scenario.selfrepair:
            metadatas = metrics[2]
            with open(
                f"output/{model.model_repr}/{Scenario.codegeneration}_{args.codegen_n}_{args.temperature}_eval_all.json"
            ) as f:
                code_gen_evals = json.load(f)
            original_code_lists = [
                code_gen_eval["code_list"] for code_gen_eval in code_gen_evals
            ]

            save_eval_results = [
                instance.insert_output_evaluation(
                    outputs_list,
                    extracted_list,
                    graded_list,
                    metadata=meta,
                    original_code_list=original_code_list,
                )
                for instance, (
                    outputs_list,
                    extracted_list,
                ), graded_list, meta, original_code_list in zip(
                    benchmark, combined_results, graded, metadatas, original_code_lists
                )
            ]

        else:
            save_eval_results = [
                instance.insert_output_evaluation(
                    outputs_list, extracted_list, graded_list
                )
                for instance, (outputs_list, extracted_list), graded_list in zip(
                    benchmark, combined_results, graded
                )
            ]

        if args.generation_backend == "transformer_bon":
            from lcb_runner.runner.transformer_bon_runner import (
                update_bon_correctness,
            )

            update_bon_correctness(args.bon_output_dir, save_eval_results)

        save_eval_results = old_eval_all_results + save_eval_results

        with open(eval_file, "w") as f:
            json.dump(metrics, f, indent=4)

        with open(eval_all_file, "w") as f:
            json.dump(save_eval_results, f, indent=4)


def _bon_variant_path(model, args, aggregation: str, n: int) -> Path:
    """Return a stable LiveCodeBench JSON path for one BoN variant."""
    base = Path(get_output_path(model.model_repr, args))
    largest_n = max(args.ns)
    if aggregation == "product" and n == largest_n:
        return base
    return base.with_name(
        f"{base.stem}_agg-{aggregation}_n-{n}{base.suffix}"
    )


def _remove_bon_aggregate_outputs(output_dir: str | Path) -> None:
    """Remove reports that must not survive an explicit BoN overwrite."""
    directory = Path(output_dir).expanduser().resolve()
    for name in ("metrics.csv", "metrics.png"):
        path = directory / name
        if path.exists():
            path.unlink()
    for path in directory.glob("details_*.csv"):
        path.unlink()


def _remove_bon_variant_outputs(model, args) -> None:
    """Remove generated/evaluated variants for an explicit overwrite run."""
    for n in args.ns:
        for aggregation in AGGREGATIONS:
            output_path = _bon_variant_path(model, args, aggregation, n)
            for path in (
                output_path,
                output_path.with_name(output_path.stem + "_eval.json"),
                output_path.with_name(output_path.stem + "_eval_all.json"),
            ):
                if path.exists():
                    path.unlink()


def _write_bon_plot(output_dir: str | Path, rows: list[dict], details_by_n: dict[int, list[dict]]) -> None:
    """Write the legacy-style metrics.csv, details_n.csv and metrics.png."""
    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    metrics_csv = output_path / "metrics.csv"
    fieldnames = ["n", "n_trials", "num_samples"]
    for aggregation in AGGREGATIONS:
        fieldnames.extend(
            [
                f"{aggregation}_accuracy",
                f"{aggregation}_std",
                f"{aggregation}_mean_output_length",
            ]
        )
    with metrics_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    for n, details in details_by_n.items():
        detail_path = output_path / f"details_{n}.csv"
        if details:
            detail_fields = sorted({key for row in details for key in row})
            with detail_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=detail_fields)
                writer.writeheader()
                writer.writerows(details)

    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError(
            "metrics.png requires matplotlib; install it in the LiveCodeBench environment"
        ) from error

    figure, (accuracy_axis, length_axis) = plt.subplots(1, 2, figsize=(13, 5))
    colors = {
        "product": "tab:blue",
        "min": "tab:orange",
        "mean": "tab:green",
        "last": "tab:red",
    }
    for aggregation in AGGREGATIONS:
        accuracy_axis.plot(
            [row["n"] for row in rows],
            [row[f"{aggregation}_accuracy"] for row in rows],
            marker="o",
            label=aggregation,
            color=colors[aggregation],
        )
    accuracy_axis.set_xlabel("n")
    accuracy_axis.set_ylabel("Mean test accuracy")
    accuracy_axis.set_title("Best-of-N accuracy by phase-score aggregation")
    accuracy_axis.grid(True, alpha=0.3)
    accuracy_axis.legend()

    for aggregation in AGGREGATIONS:
        length_axis.plot(
            [row["n"] for row in rows],
            [row[f"{aggregation}_mean_output_length"] for row in rows],
            marker="o",
            label=aggregation,
            color=colors[aggregation],
        )
    length_axis.set_xlabel("n")
    length_axis.set_ylabel("Mean output length (generated tokens)")
    length_axis.set_title("Mean selected output length by aggregation")
    length_axis.grid(True, alpha=0.3)
    length_axis.legend()
    figure.tight_layout()
    figure.savefig(output_path / "metrics.png", dpi=200)
    plt.close(figure)


def _run_transformer_bon(args, model, benchmark, format_prompt) -> None:
    """Run all nested n values and all four BoN aggregations."""
    from lcb_runner.runner.transformer_bon_runner import (
        TransformerBoNRunner,
        update_bon_correctness,
    )

    # The legacy output path uses args.n.  For the new multi-n mode, make the
    # largest requested n the primary path while variant paths carry suffixes.
    args.n = max(args.ns)
    if args.bon_overwrite:
        _remove_bon_aggregate_outputs(args.bon_output_dir)
        _remove_bon_variant_outputs(model, args)
    runner = TransformerBoNRunner(args, model, service=livecodebench_step_service(args))
    try:
        runner.run_main(benchmark, format_prompt)

        aggregate_rows: dict[int, dict[str, list[float]]] = {
            n: {aggregation: [] for aggregation in AGGREGATIONS}
            for n in args.ns
        }
        aggregate_lengths: dict[int, dict[str, list[float]]] = {
            n: {aggregation: [] for aggregation in AGGREGATIONS}
            for n in args.ns
        }
        details_by_n: dict[int, list[dict]] = {n: [] for n in args.ns}
        all_eval_rows: list[dict] = []

        for n in args.ns:
            detail_lookup: dict[str, dict] = {}
            for aggregation in AGGREGATIONS:
                selected_outputs = []
                selected_metadata = []
                for problem in benchmark:
                    selected = runner.selection_for(
                        str(problem.question_id), aggregation, n
                    )
                    selected_outputs.append([str(selected.get("full_output") or "")])
                    selected_metadata.append(
                        runner.metadata_for_selection(
                            str(problem.question_id), aggregation, n
                        )
                    )

                combined_results = combine_results(
                    args.scenario,
                    selected_outputs,
                    model,
                    args.cot_code_execution,
                )
                save_results = []
                for problem, (outputs, extracted), metadata in zip(
                    benchmark, combined_results, selected_metadata
                ):
                    record = problem.insert_output(outputs, extracted)
                    record["best_of_n"] = metadata
                    save_results.append(record)
                save_results.sort(key=lambda row: row["question_id"])

                output_path = _bon_variant_path(model, args, aggregation, n)
                with output_path.open("w", encoding="utf-8") as handle:
                    json.dump(save_results, handle, indent=4)

                if not args.evaluate:
                    continue

                eval_samples = [problem.get_evaluation_sample() for problem in benchmark]
                generations = [extracted for _, extracted in combined_results]
                metrics = codegen_metrics(
                    eval_samples,
                    generations,
                    k_list=[1],
                    num_process_evaluate=args.num_process_evaluate,
                    timeout=args.timeout,
                )
                graded = extract_instance_results(metrics[1])
                eval_rows = []
                for problem, (outputs, extracted), graded_list, meta in zip(
                    benchmark, combined_results, graded, metrics[2]
                ):
                    row = problem.insert_output_evaluation(
                        outputs,
                        extracted,
                        graded_list,
                        metadata=meta,
                    )
                    row["best_of_n"] = runner.metadata_for_selection(
                        str(problem.question_id), aggregation, n
                    )
                    eval_rows.append(row)
                eval_rows.sort(key=lambda row: row["question_id"])

                eval_path = output_path.with_name(
                    output_path.stem + "_eval.json"
                )
                eval_all_path = output_path.with_name(
                    output_path.stem + "_eval_all.json"
                )
                with eval_path.open("w", encoding="utf-8") as handle:
                    json.dump(metrics, handle, indent=4)
                with eval_all_path.open("w", encoding="utf-8") as handle:
                    json.dump(eval_rows, handle, indent=4)
                all_eval_rows.extend(eval_rows)

                correct_values = [
                    bool(row["graded_list"][0]) if row["graded_list"] else False
                    for row in eval_rows
                ]
                aggregate_rows[n][aggregation] = [
                    sum(correct_values) / len(correct_values)
                    if correct_values
                    else 0.0
                ]
                aggregate_lengths[n][aggregation] = [
                    float(
                        runner.selection_for(
                            str(problem.question_id), aggregation, n
                        ).get("num_generated_tokens", 0)
                    )
                    for problem in benchmark
                ]
                for row in eval_rows:
                    detail = detail_lookup.setdefault(
                        row["question_id"],
                        {"n": n, "question_id": row["question_id"]},
                    )
                    selected_meta = row["best_of_n"]["ranked_selections"][0]
                    detail[f"{aggregation}_choice_sequence_idx"] = selected_meta[
                        "sequence_idx"
                    ]
                    detail[f"{aggregation}_choice_candidate_key"] = selected_meta[
                        "candidate_key"
                    ]
                    detail[f"{aggregation}_choice_is_correct"] = (
                        bool(row["graded_list"][0]) if row["graded_list"] else False
                    )
            details_by_n[n] = list(detail_lookup.values())

        if args.evaluate:
            update_bon_correctness(args.bon_output_dir, all_eval_rows)
            metric_rows = []
            for n in args.ns:
                row = {
                    "n": int(n),
                    "n_trials": 1,
                    "num_samples": len(benchmark),
                }
                for aggregation in AGGREGATIONS:
                    values = aggregate_rows[n][aggregation]
                    row[f"{aggregation}_accuracy"] = float(values[0]) if values else 0.0
                    row[f"{aggregation}_std"] = 0.0
                    lengths = aggregate_lengths[n][aggregation]
                    row[f"{aggregation}_mean_output_length"] = (
                        sum(lengths) / len(lengths) if lengths else 0.0
                    )
                metric_rows.append(row)
            _write_bon_plot(args.bon_output_dir, metric_rows, details_by_n)
    finally:
        runner.close()


def main():
    args = get_args()
    if args.generation_backend != "transformer_bon":
        return _legacy_main(args)

    model = LanguageModel(
        model_name=args.bon_model_path,
        model_repr=args.bon_effective_model_repr,
        model_style=LMStyle.OpenAIChat,
        release_date=datetime(1970, 1, 1),
    )
    benchmark, format_prompt = build_prompt_benchmark(args)
    if args.debug:
        print(f"Running with {len(benchmark)} instances in debug mode")
        benchmark = benchmark[:15]
    return _run_transformer_bon(args, model, benchmark, format_prompt)


if __name__ == "__main__":
    main()


