"""Run original fold code in leased single-GPU processes, then hand off final refit.

The CPU coordinator reuses the trainer's original preparation/main. Completed
fold tuples are replayed in fold order into the original aggregation/refit/main
on one leased GPU. Optimizer, losses, labels, RNG seeds and checkpoint schemas
are owned by the trainer, not reimplemented here.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.gpu_task_pool import from_environment, execute, cancel_all, YieldGPU


class FoldsReady(Exception):
    pass


def load(path):
    name = "scheduled_training_" + Path(path).stem
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def signature(module, args, sequences, splits):
    config = {k: v for k, v in vars(args).items() if not k.startswith("_") and k not in
              {"resume", "fold_gpu_ids", "refit_gpu_id", "output_dir", "num_workers", "split_manifest"}}
    digest = hashlib.sha256(Path(module.__file__).read_bytes())
    digest.update(json.dumps(config, sort_keys=True, default=str).encode())
    for path in args.input_files or [args.input_file]:
        with Path(path).open("rb") as handle:
            for block in iter(lambda: handle.read(1024*1024), b""):
                digest.update(block)
    digest.update(json.dumps([(s.get("sample_uid"), s["group_id"]) for s in sequences]).encode())
    digest.update(json.dumps([(a.tolist(), b.tolist()) for a, b in splits]).encode())
    return digest.hexdigest()


def cache_path(output, fold):
    path = Path(output) / ("fold_" + str(fold))
    path.mkdir(parents=True, exist_ok=True)
    return path / "scheduled_fold_result.pt"


def read_result(module, path, identity):
    if not path.exists():
        return None
    saved = module.torch.load(path, map_location="cpu", weights_only=False)
    if saved["signature"] != identity:
        raise ValueError(f"Fold data/configuration changed; use a new output directory: {path}")
    return saved["result"]


def install(module, replay=False):
    def iterate(args, sequences, split_iterator, output_dir, device):
        splits = list(split_iterator)
        identity = signature(module, args, sequences, splits)
        if replay:
            for fold in range(1, len(splits)+1):
                result = read_result(module, cache_path(output_dir, fold), identity)
                if result is None:
                    raise RuntimeError("A completed fold is missing before final refit")
                yield result
            return
        pool = from_environment()
        preferred = os.environ["EXPERIMENT_TRAIN_PREFERRED"].split(",")
        def one(fold, train, valid):
            result_path = cache_path(output_dir, fold)
            result = read_result(module, result_path, identity)
            if result is not None:
                print(f"[FOLD CACHE] fold={fold}: {result_path}", flush=True)
                return result
            payload = result_path.with_name("scheduled_payload.pt")
            module.torch.save(dict(args=args, sequences=sequences, fold=fold, train=train, valid=valid,
                output_dir=Path(output_dir), source_context=module.SOURCE_CONTEXT, signature=identity), payload)
            first = preferred[(fold-1) % len(preferred)]
            order = [first] + preferred + pool.gpus
            while True:
                with pool.acquire(Path(output_dir).name + f"/fold_{fold}", order) as cards:
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=cards[0])
                    try:
                        execute([sys.executable, str(Path(__file__)), "--worker", module.__file__, str(payload), str(result_path)],
                                env, result_path.with_name("scheduled_train.log"), ROOT.parent, new_session=False,
                                **(dict(pool=pool, cards=cards) if os.environ.get("EXPERIMENT_GPU_YIELD") == "1" else {}))
                        break
                    except YieldGPU:
                        # The worker resumes existing regression epoch checkpoints;
                        # scalar retains its original fold-level recovery behavior.
                        if read_result(module, result_path, identity) is not None:
                            break
            payload.unlink(missing_ok=True)
            result = read_result(module, result_path, identity)
            if result is None:
                raise RuntimeError("Fold worker did not write its result")
            return result
        executor = ThreadPoolExecutor(max_workers=len(splits))
        futures = [executor.submit(one, i, a, b) for i, (a, b) in enumerate(splits, 1)]
        try:
            results = {future: index for index, future in enumerate(futures)}
            ordered = [None] * len(futures)
            for future in as_completed(futures):
                ordered[results[future]] = future.result()
            yield from ordered  # Preserve the original fold aggregation order.
        except BaseException:
            cancel_all()
            for future in futures:
                future.cancel()
            raise
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
        raise FoldsReady()
    module.iter_cv_fold_results = iterate


def run(module):
    if not os.environ.get("EXPERIMENT_GPU_POOL"):
        return module.main()
    replay = os.environ.get("EXPERIMENT_FINAL_REFIT") == "1"
    install(module, replay)
    if replay:
        return module.main()
    try:
        module.main()
    except FoldsReady:
        pool = from_environment()
        while True:
            with pool.acquire(Path(module.__file__).stem + "/final_refit_test", os.environ["EXPERIMENT_TRAIN_PREFERRED"].split(",")) as cards:
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=cards[0], EXPERIMENT_FINAL_REFIT="1")
                command = [sys.executable, str(Path(__file__)), "--main", module.__file__, *sys.argv[1:]]
                # Regression's existing epoch recovery requires --resume on the replay.
                import inspect
                if '"--resume"' in inspect.getsource(module.main) and "--resume" not in command:
                    command.append("--resume")
                try:
                    execute(command, env, cwd=ROOT.parent, new_session=False,
                            **(dict(pool=pool, cards=cards) if os.environ.get("EXPERIMENT_GPU_YIELD") == "1" else {}))
                    break
                except YieldGPU:
                    pass


def main():
    mode, script, *rest = sys.argv[1:]
    module = load(script)
    if mode == "--main":
        sys.argv = [script, *rest]
        return run(module)
    if mode != "--worker":
        raise ValueError(mode)
    payload, destination = rest
    data = module.torch.load(payload, map_location="cpu", weights_only=False)
    if (os.environ.get("EXPERIMENT_GPU_YIELD") == "1" and hasattr(data["args"], "resume")
            and getattr(data["args"], "_resume_signature", None)):
        data["args"].resume = True
    result = module.train_cv_fold(data["args"], data["sequences"], data["fold"], data["train"], data["valid"],
        data["output_dir"], module.torch.device("cuda:0"), data["source_context"])
    temporary = Path(destination).with_suffix(".tmp")
    module.torch.save(dict(signature=data["signature"], result=result), temporary)
    os.replace(temporary, destination)


if __name__ == "__main__":
    main()
