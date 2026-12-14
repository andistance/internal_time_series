"""Independent fold processes with visible CUDA IDs, including repeated IDs.

The original trainer owns splitting, OOF aggregation and final refit. Workers
rebuild lazy inputs from compact sample identities instead of copying hidden
vectors between processes. All folds start before the parent waits for results.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]


def validate_fold_gpu_ids(args, gpu_ids):
    import torch

    if not args.use_group_kfold:
        raise ValueError("--fold_gpu_ids requires --use_group_kfold.")
    if len(gpu_ids) != args.num_folds:
        raise ValueError("--fold_gpu_ids must contain one GPU ID per fold, in fold order.")
    if any(gpu_id < 0 for gpu_id in gpu_ids):
        raise ValueError("--fold_gpu_ids must contain non-negative GPU IDs.")
    if not torch.cuda.is_available():
        raise ValueError("--fold_gpu_ids requires CUDA, but CUDA is not available.")
    if any(gpu_id >= torch.cuda.device_count() for gpu_id in gpu_ids):
        raise ValueError("--fold_gpu_ids must use available visible GPU IDs, following CUDA_VISIBLE_DEVICES ordering.")


def run_worker(job_path):
    import torch
    from .training import initialize

    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    args = argparse.Namespace(**job["args"])
    # Each fold has one complete model on its assigned GPU. The parent's
    # original DP/TP configuration remains available for the final refit.
    args.gpu_groups, args.tensor_parallel_size = None, 1
    args._resolved_gpu_groups = None
    if args.input_files:
        args.input_file = "steps.jsonl"
    # An importable module name also lets spawned DataLoader workers resolve
    # the inherited collate function when num_workers is greater than zero.
    module = importlib.import_module(
        f"ablation.ablation_1_tokens.2_train_{job['signal']}_regress_phase_correctness_with_hybrid_loss_kfold_tp"
    )
    initialize(vars(module), "regression", job["signal"],
               representation_options=job["representation_options"])
    g = vars(module)
    g.update(job["loss_constants"])
    g["configure_sources"](args)
    samples = g["read_jsonl"](args.input_file)
    sequences, _ = g["build_trajectory_sequences"](
        samples, args.group_by, args.transformer_type, args.position_mode, False,
    )
    indexed = {sequence["sample_uid"]: sequence for sequence in sequences}
    train = [indexed[uid] for uid in job["train"]]
    valid = [indexed[uid] for uid in job["valid"]]
    del samples, sequences, indexed
    g["validate_source_coverage"](train, "fold train")
    g["validate_source_coverage"](valid, "fold valid")
    if {seq["group_id"] for seq in train} & {seq["group_id"] for seq in valid}:
        raise RuntimeError("Fold training and validation groups overlap.")
    normalizer = g["FeatureNormalizer"]()
    normalizer.fit(train)
    train_loader = g["make_data_loader"](
        normalizer.transform_sequences(train), "train", args.batch_size, True, args.num_workers,
    )
    valid_loader = g["make_data_loader"](
        normalizer.transform_sequences(valid), "valid", args.batch_size, False, args.num_workers,
    )
    device = torch.device(job["device_type"], job["gpu_id"]) if job["device_type"] == "cuda" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    print(f"[INFO] Fold {job['fold']} process {os.getpid()} device {device}", flush=True)
    checkpoint = Path(job["checkpoint"])
    model, history, best_epoch, loss, rmse, params = g["train_model_with_validation"](
        args=args, train_loader=train_loader, valid_loader=valid_loader,
        device=device, seed=job["seed"], best_model_path=checkpoint,
        log_prefix=f"Fold {job['fold']} ",
    )
    train_metrics, _ = g["evaluate"](
        model, train_loader, device, f"Fold {job['fold']} final train eval", collect_predictions=False,
    )
    valid_metrics, predictions = g["evaluate"](
        model, valid_loader, device, f"Fold {job['fold']} final valid eval", collect_predictions=True,
    )
    result = dict(history=history, best_epoch=best_epoch, loss=loss, rmse=rmse,
                  params=params, train_metrics=train_metrics, valid_metrics=valid_metrics,
                  predictions=predictions)
    destination = Path(job["result"])
    temporary = destination.with_suffix(".tmp")
    torch.save(result, temporary)
    os.replace(temporary, destination)


def install(g, gpu_ids, signal, representation_options):
    import torch

    original_split = g["SourceGroupKFold"]
    original_train = g["train_model_with_validation"]
    original_evaluate = g["evaluate"]
    original_resolve = g["resolve_gpu_groups"]
    context = {}

    def resolve_gpu_groups(args, **kwargs):
        validate_fold_gpu_ids(args, gpu_ids)
        return original_resolve(args, **kwargs)

    class ParallelSplits(original_split):
        def split(self, X=None, groups=None):
            splits = list(super().split(X, groups))
            context.update(pool=self.sequences, splits=splits)
            yield from splits

    def launch(args, device):
        pool, splits = context["pool"], context["splits"]
        if len(splits) != len(gpu_ids):
            raise ValueError("The number of CV splits differs from --fold_gpu_ids.")
        print(f"[INFO] Parallel fold GPUs (visible IDs, fold order): {gpu_ids}", flush=True)
        serializable = {key: value for key, value in vars(args).items() if not key.startswith("_")}
        constants = {key: value for key, value in g.items()
                     if key.startswith("HYBRID_") or key == "PAIRWISE_TEMPERATURE"}
        entry = ROOT / f"ablation/ablation_1_tokens/2_train_{signal}_regress_phase_correctness_with_hybrid_loss_kfold_tp.py"
        processes = []
        try:
            for fold, ((train, valid), gpu_id) in enumerate(zip(splits, gpu_ids), start=1):
                directory = Path(args.output_dir).resolve() / f"fold_{fold}"
                directory.mkdir(parents=True, exist_ok=True)
                job = dict(args=serializable, signal=signal, fold=fold, gpu_id=gpu_id,
                           device_type=device.type, seed=args.random_state + fold,
                           representation_options=representation_options, loss_constants=constants,
                           train=[pool[int(pos)]["sample_uid"] for pos in train],
                           valid=[pool[int(pos)]["sample_uid"] for pos in valid],
                           checkpoint=str(directory / "best_model.pt"),
                           result=str(directory / "parallel_fold_result.pt"))
                job_path = directory / "parallel_job.json"
                job_path.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
                env = dict(os.environ)
                env.setdefault("OMP_NUM_THREADS", "2")
                env.setdefault("MKL_NUM_THREADS", "2")
                # Preserve CUDA_VISIBLE_DEVICES so IDs match the parent's
                # visible numbering, including GPU UUID and MIG mappings.
                log = (directory / "parallel_train.log").open("w", encoding="utf-8")
                try:
                    process = subprocess.Popen(
                        [sys.executable, "-u", str(entry), "--cv_worker", str(job_path)],
                        env=env, stdout=log, stderr=subprocess.STDOUT,
                    )
                except BaseException:
                    log.close()
                    raise
                processes.append((process, log, fold))
                print(f"[INFO] Started fold {fold} process {process.pid} on visible GPU {gpu_id}", flush=True)
            pending = list(processes)
            while pending:
                for process, log, fold in pending[:]:
                    try:
                        code = process.wait(timeout=0.2)
                    except subprocess.TimeoutExpired:
                        continue
                    if code != 0:
                        raise RuntimeError(f"Fold {fold} failed with exit code {code}; inspect {log.name}")
                    pending.remove((process, log, fold))
        finally:
            for process, _, _ in processes:
                if process.poll() is None:
                    process.terminate()
            for process, log, _ in processes:
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                log.close()
        context["launched"] = True

    def train(**kwargs):
        if not kwargs.get("log_prefix", "").startswith("Fold "):
            return original_train(**kwargs)
        if not context.get("launched"):
            launch(kwargs["args"], kwargs["device"])
        path = Path(kwargs["best_model_path"]).with_name("parallel_fold_result.pt")
        # Trusted local worker output contains a pandas frame. Loading it
        # directly preserves prediction types and avoids a second CSV copy.
        result = torch.load(path, map_location="cpu", weights_only=False)
        model = SimpleNamespace(parallel_fold_result=result)
        return model, result["history"], result["best_epoch"], result["loss"], result["rmse"], result["params"]

    def evaluate(model, loader, device, desc="Evaluating", collect_predictions=True):
        if not hasattr(model, "parallel_fold_result"):
            return original_evaluate(model, loader, device, desc, collect_predictions)
        result = model.parallel_fold_result
        if loader.dataset.split_name == "valid":
            return result["valid_metrics"], result["predictions"]
        return result["train_metrics"], None

    g.update(SourceGroupKFold=ParallelSplits, resolve_gpu_groups=resolve_gpu_groups,
             train_model_with_validation=train, evaluate=evaluate)
