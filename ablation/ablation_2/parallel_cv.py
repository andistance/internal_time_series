"""Run independent CV folds concurrently, preserving each batch=1 update.

No DDP/TP is introduced. The original main still owns OOF aggregation, epoch/LR
selection, final refit and final metrics. Each fold uses its original seed and
training routine; compact job descriptions contain identities, never tensors.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]


def worker(job_path):
    import torch
    from ablation.ablation_2.training import initialize
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    args = argparse.Namespace(**job["args"])
    args._resolved_gpu_groups = None
    args.gpu_groups, args.tensor_parallel_size = None, 1
    # The parent already resolved input_file to the first input_files entry.
    # Restore the parser sentinel before configuring a fresh worker.
    if args.input_files:
        args.input_file = "steps.jsonl"
    module = ModuleType("_token_cv_worker")
    module.__file__ = __file__
    sys.modules[module.__name__] = module
    initialize(vars(module), "regression")
    g = vars(module)
    g.update(HYBRID_ABSOLUTE_WEIGHT=.8, HYBRID_PAIRWISE_WEIGHT=.2, PAIRWISE_TEMPERATURE=.2,
             HYBRID_TRAJECTORY_MEAN_WEIGHT=0., HYBRID_CENTERED_WEIGHT=0., HYBRID_DELTA_WEIGHT=0.)
    g["configure_sources"](args)
    samples = g["read_jsonl"](args.input_file)
    sequences, _ = g["build_trajectory_sequences"](samples, args.group_by, args.transformer_type, args.position_mode, False)
    indexed = {sequence["sample_uid"]: sequence for sequence in sequences}
    train = [indexed[uid] for uid in job["train"]]
    valid = [indexed[uid] for uid in job["valid"]]
    del samples, sequences, indexed
    normalizer = g["FeatureNormalizer"]()
    normalizer.fit(train)
    train = normalizer.transform_sequences(train)
    valid = normalizer.transform_sequences(valid)
    train_loader = g["make_data_loader"](train, "train", args.batch_size, True, args.num_workers)
    valid_loader = g["make_data_loader"](valid, "valid", args.batch_size, False, args.num_workers)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    checkpoint = Path(job["checkpoint"])
    result = g["train_model_with_validation"](args=args, train_loader=train_loader, valid_loader=valid_loader,
        device=device, seed=job["seed"], best_model_path=checkpoint, log_prefix=f"Fold {job['fold']} ")
    model, history, best_epoch, loss, rmse, params = result
    train_metrics, _ = g["evaluate"](model, train_loader, device, "final fold train", collect_predictions=False)
    valid_metrics, predictions = g["evaluate"](model, valid_loader, device, "final fold valid", collect_predictions=True)
    predictions.to_csv(checkpoint.parent / "parallel_valid_predictions.csv", index=False, encoding="utf-8-sig")
    bundle = dict(fingerprint=job["fingerprint"], history=history, best_epoch=best_epoch,
                  loss=loss, rmse=rmse, params=params, train_metrics=train_metrics, valid_metrics=valid_metrics,
                  normalization=normalizer.to_dict())
    destination = checkpoint.parent / "parallel_fold.json"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, destination)


def install(g, gpu_ids):
    import numpy as np
    import pandas as pd
    import torch
    original_split = g["SourceGroupKFold"]
    original_train = g["train_model_with_validation"]
    original_evaluate = g["evaluate"]
    context = {}

    class ParallelSplits(original_split):
        def split(self, X=None, groups=None):
            splits = list(super().split(X, groups))
            context.update(pool=self.sequences, splits=splits)
            yield from splits

    def launch(args):
        pool, splits = context["pool"], context["splits"]
        if len(gpu_ids) < len(splits):
            raise ValueError("Supply at least one GPU per CV fold")
        serializable = {k: v for k, v in vars(args).items() if not k.startswith("_")}
        input_files = args.input_files or [args.input_file]
        stamps = [(str(Path(path).resolve()), Path(path).stat().st_size, Path(path).stat().st_mtime_ns) for path in input_files]
        processes = []
        try:
            for i, ((train, valid), gpu) in enumerate(zip(splits, gpu_ids), start=1):
                directory = Path(args.output_dir) / f"fold_{i}"
                directory.mkdir(parents=True, exist_ok=True)
                job = dict(args=serializable, fold=i, seed=args.random_state+i,
                           train=[pool[int(p)]["sample_uid"] for p in train],
                           valid=[pool[int(p)]["sample_uid"] for p in valid],
                           checkpoint=str((directory / "best_model.pt").resolve()), inputs=stamps)
                fingerprint = hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()
                job["fingerprint"] = fingerprint
                bundle_path = directory / "parallel_fold.json"
                if bundle_path.exists():
                    if json.loads(bundle_path.read_text(encoding="utf-8"))["fingerprint"] != fingerprint:
                        raise ValueError(f"Fold configuration changed: {directory}; use a new training output directory")
                    if not (directory / "best_model.pt").is_file():
                        raise FileNotFoundError(directory / "best_model.pt")
                    continue
                path = directory / "parallel_job.json"
                path.write_text(json.dumps(job), encoding="utf-8")
                log = (directory / "parallel_train.log").open("w", encoding="utf-8")
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
                command = [sys.executable, str(ROOT / "ablation/ablation_2/2_train_token_prob_parallel_cv.py"), "--cv_worker", str(path.resolve())]
                processes.append((subprocess.Popen(command, cwd=Path.cwd(), env=env, stdout=log, stderr=subprocess.STDOUT), log))
            while any(process.poll() is None for process, _ in processes):
                for process, _ in processes:
                    try:
                        process.wait(timeout=.2)
                    except subprocess.TimeoutExpired:
                        pass
                if any(process.poll() not in (None, 0) for process, _ in processes):
                    raise RuntimeError("Parallel CV failed; inspect fold_*/parallel_train.log")
            if any(process.returncode != 0 for process, _ in processes):
                raise RuntimeError("Parallel CV failed; inspect fold_*/parallel_train.log")
        finally:
            for process, log in processes:
                if process.poll() is None:
                    process.terminate()
                process.wait()
                log.close()
        context["launched"] = True

    def train(**kwargs):
        if "Fold " not in kwargs.get("log_prefix", ""):
            return original_train(**kwargs)
        args = kwargs["args"]
        if not context.get("launched"):
            launch(args)
        checkpoint = Path(kwargs["best_model_path"])
        bundle = json.loads(checkpoint.with_name("parallel_fold.json").read_text(encoding="utf-8"))
        model = g["build_model"](args, kwargs["device"])
        model.load_state_dict(torch.load(checkpoint, map_location=kwargs["device"], weights_only=True))
        model.eval()
        model._parallel_fold_bundle = bundle
        model._parallel_predictions = checkpoint.with_name("parallel_valid_predictions.csv")
        return model, bundle["history"], bundle["best_epoch"], bundle["loss"], bundle["rmse"], bundle["params"]

    def evaluate(model, loader, device, desc="Evaluating", collect_predictions=True):
        if hasattr(model, "_parallel_fold_bundle"):
            bundle = model._parallel_fold_bundle
            if loader.dataset.split_name == "valid":
                return bundle["valid_metrics"], (pd.read_csv(model._parallel_predictions, float_precision="round_trip") if collect_predictions else pd.DataFrame())
            return bundle["train_metrics"], pd.DataFrame()
        return original_evaluate(model, loader, device, desc, collect_predictions)

    g.update(SourceGroupKFold=ParallelSplits, train_model_with_validation=train, evaluate=evaluate)
