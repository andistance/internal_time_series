"""README 1.7.5 and 3.3: shared live GPU scheduling, one evaluation dataset at a time."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from ablation.ablation_4 import run_feature_ablation as a4
from scripts.gpu_task_pool import Pool, Monitor, file_lock, execute, cancel_all
from scripts.run_phase_count_ablation import inspect_generation, inspect_entropy, file_digest

LOSSES = ("scalar_pure_bce", "regress_pure_mse")
TASKS = (*a4.TASKS, "trip", "tracking_shuffled_objects_five_objects", "web_of_lies", "temporal_sequences")
MARKER = ".loss_only_experiment.json"


def configuration(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "preflight", "prepare", "train", "eval", "report"), default="all")
    parser.add_argument("--sections", choices=("both", "loss_only", "ablation4"), default="both")
    parser.add_argument("--losses", nargs="+", choices=LOSSES, default=list(LOSSES))
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--gpus", default=os.environ.get("AVAILABLE_GPUS", ",".join(map(str, range(32)))))
    parser.add_argument("--eval_max_gpus", type=int, default=int(os.environ.get("EVAL_MAX_GPUS", "32")))
    parser.add_argument("--poll_seconds", type=float, default=5.)
    parser.add_argument("--pool_dir", type=Path, default=ROOT / "results/gpu_scheduler/shared_1_7_5_3_3")
    parser.add_argument("--model_path", default=os.environ.get("MODEL_PATH", "/mnt/wangchenglong/models/Qwen3-8B"))
    parser.add_argument("--input_file", type=Path, default=ROOT / "data/train/deepscaler_phases_12_0.8_8192/Qwen3-8B/steps_labeled_1-5040.jsonl")
    parser.add_argument("--reference_train_dir", type=Path, default=ROOT / "results/train/phase_predict/12_0.8_8192/Qwen3-8B" / a4.REFERENCE)
    parser.add_argument("--train_root", type=Path, default=ROOT / "results/train/phase_predict/12_0.8_8192/Qwen3-8B")
    parser.add_argument("--eval_root", type=Path, default=ROOT / "results/eval/loss_only_1_7_5/Qwen3-8B")
    parser.add_argument("--ablation_train_root", type=Path, default=ROOT / "results/train/ablation_4/12_0.8_8192/Qwen3-8B")
    parser.add_argument("--ablation_eval_root", type=Path, default=ROOT / "results/eval/ablation_4/Qwen3-8B")
    parser.add_argument("--cache_root", type=Path, default=ROOT / "results/eval/best_of_n_prms/Qwen3-8B")
    parser.add_argument("--source_folder", default=None)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--dry_run", "--dry-run", action="store_true")
    args = parser.parse_args(argv)
    args.gpu_ids = args.gpus.split(",")
    if (not args.gpu_ids or any(not g.isdigit() for g in args.gpu_ids) or len(set(args.gpu_ids)) != len(args.gpu_ids)
            or args.eval_max_gpus < 1 or args.poll_seconds <= 0):
        parser.error("Supply distinct numeric GPU IDs, positive eval_max_gpus and poll_seconds")
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().resolve())
    return args


def a4_args(args):
    result = a4.configuration([])
    for key in ("input_file", "reference_train_dir", "model_path", "cache_root", "source_folder", "python"):
        setattr(result, key, getattr(args, key))
    result.train_root, result.eval_root = args.ablation_train_root, args.ablation_eval_root
    result.tasks = [task for task in a4.TASKS if task in args.tasks]
    return result


def loss_name(loss):
    return "Qwen3-8B_5000_12_0.8_8192_" + loss


def layout(task):
    return (".staging/.bon_generation.jsonl", ".bon_token_entropies.jsonl") if task == "trip" else a4.layout(task)


def inputs(task):
    if task == "trip":
        path = ROOT / "deepscaler/data/test/trip.json"
        return [(r["prompt_0shot"], r["golden_plan"], "naturalplan:trip:" + key)
                for key, r in json.loads(path.read_text(encoding="utf8")).items()]
    if task in TASKS[8:]:
        from BBH.bbh_dataset import load_bbh_examples
        return [(r.prompt, r.target, "bbh:" + r.sample_id) for r in load_bbh_examples(
            str(ROOT / "deepscaler/data/test"), description_dir=str(ROOT / "BBH/cot_zeroshot"), tasks=[task])]
    return a4.expected_inputs(ROOT, task)


def sources(args, tasks):
    result = {}
    for task in tasks:
        names = [args.source_folder] if args.source_folder else [a4.REFERENCE, a4.LEGACY]
        folder = next((args.cache_root / (task + "_12_0.8") / name for name in names
            if all((args.cache_root / (task + "_12_0.8") / name / f).is_file() for f in layout(task))), None)
        if folder is None:
            raise FileNotFoundError(f"Complete existing candidates and entropy required: {task}")
        generation, entropy = [folder / f for f in layout(task)]
        expected = inputs(task)
        signatures, keys = inspect_generation(generation, expected)
        inspect_entropy(entropy, keys)
        result[task] = dict(directory=folder, generation=generation, entropy=entropy, inputs=expected,
            signatures=signatures, generation_sha256=file_digest(generation), entropy_sha256=file_digest(entropy))
        print(f"[CACHE] {task}: {len(expected)} questions, {len(signatures)} candidates", flush=True)
    return result


def prepare_losses(args, cached):
    jobs, markers = [], []
    for loss in args.losses:
        for task, source in cached.items():
            directory = args.eval_root / (task + "_12_0.8") / loss_name(loss)
            marker = directory / MARKER
            identity = dict(version=1, experiment=loss, model_path=str(Path(args.model_path).resolve()),
                checkpoint=str(args.train_root / loss_name(loss) / "best_model.pt"),
                generation_sha256=source["generation_sha256"], entropy_sha256=source["entropy_sha256"],
                partition="original", num_segments=12, entropy_threshold=.8, max_tokens=40960, n=8)
            if marker.exists():
                if json.loads(marker.read_text(encoding="utf8")) != identity:
                    raise ValueError(f"Evaluation identity changed; use a new eval_root: {directory}")
            elif directory.exists() and any(directory.iterdir()):
                raise FileExistsError(f"Unknown output directory: {directory}")
            markers.append((marker, identity))
            for key, name in zip(("generation", "entropy"), layout(task)):
                destination = directory / name
                if destination.exists():
                    if file_digest(destination) != source[key + "_sha256"]:
                        if key == "generation":
                            actual, _ = inspect_generation(destination, source["inputs"])
                            if actual != source["signatures"]:
                                raise ValueError(f"Changed candidates: {destination}")
                        else:
                            if a4.entropy_signatures(destination) != a4.entropy_signatures(source["entropy"]):
                                raise ValueError(f"Changed entropy: {destination}")
                else:
                    jobs.append((source[key], destination))
    required = sum(p.stat().st_size for p, _ in jobs)
    existing = args.eval_root
    while not existing.exists():
        existing = existing.parent
    if shutil.disk_usage(existing).free < required:
        raise OSError(f"Need {required / 2**30:.2f} GiB for cache copies")
    for marker, identity in markers:
        marker.parent.mkdir(parents=True, exist_ok=True)
        if not marker.exists():
            marker.write_text(json.dumps(identity, indent=2) + "\n", encoding="utf8")
    for source, destination in jobs:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".copying")
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
    print(f"[PREPARE] {len(markers)} loss-only directories, {len(jobs)} copied files", flush=True)


def replace(command, flag, value):
    if flag in command:
        command[command.index(flag)+1] = str(value)
    else:
        command.extend([flag, str(value)])


def loss_train_job(args, loss):
    template = "scalar_head" if loss == LOSSES[0] else "a0.5_p0.5"
    text = (ROOT / f"scripts/bash/train_5000_12_0.8_{template}.sh").read_text(encoding="utf8")
    line = next(line for line in text.splitlines() if line.startswith("CUDA_VISIBLE_DEVICES="))
    tokens = shlex.split(line)
    command = [args.python, "-u", str(ROOT / ("scripts/1_train_transformer_" + loss + ".py")), *tokens[tokens.index("--input_files"):]]
    command = command[:command.index("<<PY")] if "<<PY" in command else command
    # shlex preserves the heredoc delimiter as a token; the new standalone trainer has baked-in weights.
    command = [v for v in command if v not in ("<<PY", "<<'PY'")]
    replace(command, "--input_files", args.input_file)
    output = args.train_root / loss_name(loss)
    replace(command, "--output_dir", output)
    replace(command, "--split_manifest", args.reference_train_dir / "split_manifest.json")
    if loss == LOSSES[1] and (output / "resume_config.json").exists():
        command.append("--resume")
    offset = 20 if loss == LOSSES[0] else 25
    preferred = [str(i) for i in range(offset, offset+5)] + [str(i) for i in range(20,32)] + args.gpu_ids
    return dict(name=loss, output=output, command=command, preferred=list(dict.fromkeys(preferred)), section="loss_only")


def loss_eval_job(args, loss, task):
    text = (ROOT / "scripts/bash/test_5000_12_0.8_40960_scalar_head.sh").read_text(encoding="utf8")
    text = text.replace("\\\n", " ")
    line = next(line for line in text.splitlines() if line.startswith("run_on_gpu " + task + " "))
    command = shlex.split(line)[3:]
    command[0] = args.python
    output = args.eval_root / (task + "_12_0.8") / loss_name(loss)
    prefix = "bon_" if "--bon_checkpoint_path" in command else ""
    for key, value in dict(model_path=args.model_path, checkpoint_path=args.train_root / loss_name(loss) / "best_model.pt",
            training_metrics_json=args.train_root / loss_name(loss) / "metrics.json", output_dir=output).items():
        replace(command, "--" + prefix + key, value)
    if task in ("aime", "math"):
        command[2] = str(ROOT / "scripts/3_best_of_n_pure_loss.py")
    else:
        replace(command, "--" + prefix + "legacy_script_path", ROOT / "scripts/transformer_bon/cache_only_runtime.py")
    tp = int(command[command.index("--" + prefix + "tensor_parallel_size")+1])
    return dict(name=task, output=output, command=command, prefix=prefix, tp=tp)


def evaluate_job(args, pool, job, logs):
    # Across both sections, one dataset owns evaluation GPUs until it completes.
    with file_lock(args.pool_dir / "evaluation.lock"):
        maximum = args.eval_max_gpus
        if maximum < job["tp"]:
            raise ValueError("Configured GPU pool cannot form the unchanged TP group")
        with pool.acquire(logs.name + "/" + job["name"], minimum=job["tp"], maximum=maximum, tp=job["tp"]) as cards:
            command = list(job["command"])
            prefix = job["prefix"]
            groups = ";".join(",".join(cards[i:i+job["tp"]]) for i in range(0,len(cards),job["tp"]))
            replace(command, "--" + prefix + "gpus", groups)
            replace(command, "--" + prefix + "value_device", ";".join(map(str, range(len(cards)))))
            # Value scorer TP remains one; generation/phase TP is taken unchanged from the template.
            execute(command, dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(cards), TOKENIZERS_PARALLELISM="false"),
                    logs / (job["name"] + ".log"), ROOT.parent)


def validate_loss(args, loss):
    directory = args.train_root / loss_name(loss)
    metadata = json.loads((directory / "metrics.json").read_text(encoding="utf8"))
    if not (directory / "best_model.pt").exists() or metadata["model"]["input_dim"] != 4:
        raise ValueError("Missing/wrong four-input checkpoint")
    weights = metadata["training"]["loss_weights"]
    absolute = "bce" if loss == LOSSES[0] else "absolute_mse"
    if weights[absolute] != 1. or weights["pairwise_logistic"] != 0.:
        raise ValueError(f"Checkpoint is not the requested pure loss: {directory}")
    for key,value in dict(d_model=384,nhead=12,num_layers=8,dim_feedforward=1536,max_len=2048,dropout=.25).items():
        if metadata["model"][key] != value:
            raise ValueError(f"Unexpected model.{key}: {directory}")
    for key,value in dict(lr=1e-6,batch_size=1,weight_decay=.001).items():
        if metadata["training"][key] != value:
            raise ValueError(f"Unexpected training.{key}: {directory}")
    if loss==LOSSES[1] and any(weights.get(key,0.)!=0. for key in ("trajectory_mean_mse","centered_mse","adjacent_delta_smooth_l1")):
        raise ValueError("Pure MSE cannot contain other loss terms")
    reference = json.loads((args.reference_train_dir / "split_manifest.json").read_text(encoding="utf8"))
    actual = json.loads((directory / "split_manifest.json").read_text(encoding="utf8"))
    if reference["samples"] != actual["samples"]:
        raise ValueError("Independent test/fold assignments differ from the main experiment")


def report_losses(args,cached=None):
    import csv
    rows, comparisons, missing = [], [], []
    for loss in args.losses:
        for task in args.tasks:
            path = args.eval_root / (task + "_12_0.8") / loss_name(loss) / "metrics.csv"
            original_name = ("Qwen3-8B_5000_12_0.8_8192_transformer_prob_scalar_head_l8_h12_d384_dffn1536_r0.25_1e-6_b1" if loss==LOSSES[0] else a4.REFERENCE)
            original = args.cache_root / (task + "_12_0.8") / original_name
            baseline_values={}
            try:
                if cached is not None:
                    observed,_=inspect_generation(original/layout(task)[0],cached[task]["inputs"])
                    if observed!=cached[task]["signatures"]:
                        raise ValueError("Baseline candidates differ from this experiment")
                baseline_values=a4.metric_rows(original/"metrics.csv")
            except (OSError,ValueError) as error:
                missing.append(f"baseline/{loss}/{task}: {error}")
            try:
                marker=json.loads((path.parent/MARKER).read_text(encoding="utf8"))
                if marker["experiment"]!=loss or (cached is not None and
                        (marker["generation_sha256"]!=cached[task]["generation_sha256"] or
                         marker["entropy_sha256"]!=cached[task]["entropy_sha256"])):
                    raise ValueError("Pure-loss evaluation provenance differs from the current candidates")
                for (n, method), value in a4.metric_rows(path).items():
                    rows.append(dict(experiment=loss, dataset=task, n=n, aggregation=method, accuracy=value, metrics_path=str(path)))
                    baseline_value=baseline_values.get((n,method))
                    comparisons.append(dict(experiment=loss,dataset=task,n=n,aggregation=method,
                        baseline_accuracy=baseline_value,pure_loss_accuracy=value,
                        pure_minus_baseline_percentage_points=None if baseline_value is None else (value-baseline_value)*100))
            except (OSError, ValueError, KeyError) as error:
                missing.append(str(error))
    directory = args.eval_root / "pure_loss_comparison"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "best_of_n.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["experiment", "dataset", "n", "aggregation", "accuracy", "metrics_path"])
        writer.writeheader(); writer.writerows(rows)
    with (directory/"accuracy_comparison.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=["experiment","dataset","n","aggregation","baseline_accuracy","pure_loss_accuracy","pure_minus_baseline_percentage_points"])
        writer.writeheader();writer.writerows(comparisons)
    (directory / "status.json").write_text(json.dumps(dict(complete=not missing, missing=missing, rows=len(rows)), ensure_ascii=False, indent=2), encoding="utf8")
    if missing:
        raise ValueError(f"Incomplete results: {directory / 'status.json'}")


def main(argv=None):
    args = configuration(argv)
    four = a4_args(args)
    metadata = a4.baseline(four, required=not args.dry_run)
    models = []
    if args.sections in ("both", "loss_only"):
        models += [loss_train_job(args, loss) for loss in args.losses]
    if args.sections in ("both", "ablation4"):
        for feature in four.variants:
            job = a4.train_job(four, feature, metadata)
            command = job["command"]
            for flag, count in (("--fold_gpu_ids",5),("--refit_gpu_id",1)):
                index = command.index(flag); del command[index:index+count+1]
            models.append(dict(job, command=command, preferred=job["gpus"] + [str(i) for i in range(20)] + args.gpu_ids,
                               section="ablation4"))
    if args.dry_run:
        for model in models:
            print("TRAIN", model["name"], "preferred folds", model["preferred"][:5], "one GPU/fold; fewer free cards => queue")
            print(shlex.join(model["command"]))
            jobs = ([loss_eval_job(args, model["name"], t) for t in args.tasks] if model["section"] == "loss_only"
                    else [dict(j, prefix="bon_" if "--bon_checkpoint_path" in j["command"] else "", tp=1) for j in a4.evaluation_jobs(four, model["name"])])
            for job in jobs:
                print("EVAL", model["name"], job["name"], "TP="+str(job["tp"]), "DP=available up to", args.eval_max_gpus, "one dataset globally")
                preview=list(job["command"])
                replace(preview,"--"+job["prefix"]+"gpus","<free-physical-TP-groups-at-launch>")
                replace(preview,"--"+job["prefix"]+"value_device","<relative-DP-devices-at-launch>")
                print(shlex.join(preview))
        return
    metadata = a4.preflight(four) if args.stage in ("all", "preflight", "train") else a4.baseline(four)
    needed = args.tasks if args.sections != "ablation4" else four.tasks
    cached = sources(args, needed) if args.stage != "train" else {}
    if args.stage == "preflight":
        print("Checked existing data/caches; no GPU job started")
        return
    if args.stage in ("all", "prepare", "eval"):
        if args.sections != "ablation4":
            prepare_losses(args, cached)
        if args.sections != "loss_only":
            a4.prepare(four, {t:cached[t] for t in four.tasks})
    if args.stage == "prepare":
        return
    if args.stage in ("all", "train", "eval"):
        pool = Pool(args.pool_dir, args.gpu_ids, poll=args.poll_seconds)
        monitor = Monitor(pool)
        monitor.start()
        logs = ROOT / "results/eval/logs/loss_only_and_ablation4" / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + str(os.getpid()))
        logs.mkdir(parents=True, exist_ok=True)
        def pipeline_body(model):
            name = model["name"]
            logdir = logs / name; logdir.mkdir(exist_ok=True)
            check = (lambda:validate_loss(args,name)) if model["section"]=="loss_only" else (lambda:a4.check_training_result(four,name,metadata))
            if args.stage in ("all", "train"):
                if (model["output"] / "metrics.json").exists() and (model["output"] / "best_model.pt").exists():
                    check()
                else:
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", EXPERIMENT_GPU_POOL=str(args.pool_dir),
                        EXPERIMENT_GPU_IDS=",".join(args.gpu_ids), EXPERIMENT_GPU_POLL=str(args.poll_seconds),
                        EXPERIMENT_TRAIN_PREFERRED=",".join(model["preferred"]))
                    command = model["command"]
                    execute([args.python, "-u", str(ROOT / "scripts/gpu_training_dispatch.py"), "--main", command[2], *command[3:]],
                            env, logdir / "coordinator.log", ROOT.parent)
            check()
            if args.stage in ("all", "eval"):
                jobs = ([loss_eval_job(args,name,t) for t in args.tasks] if model["section"]=="loss_only" else
                    [dict(j,prefix="bon_" if "--bon_checkpoint_path" in j["command"] else "",tp=1) for j in a4.evaluation_jobs(four,name)])
                for job in jobs:
                    evaluate_job(args,pool,job,logdir)
        def pipeline(model):
            with file_lock(model["output"] / ".scheduled_run.lock"):
                return pipeline_body(model)
        executor = ThreadPoolExecutor(max_workers=len(models))
        try:
            for future in as_completed([executor.submit(pipeline,model) for model in models]):
                future.result()
        except BaseException:
            cancel_all()
            raise
        finally:
            executor.shutdown(wait=True,cancel_futures=True)
            monitor.close()
    if args.stage in ("all", "eval", "report"):
        if args.sections != "ablation4":
            report_losses(args,cached)
        if args.sections != "loss_only":
            a4.report(four,{t:cached[t] for t in four.tasks})


if __name__ == "__main__":
    main()
