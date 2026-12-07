"""Process orchestration for rollout-level Forward and UHead scoring."""

from __future__ import annotations

import multiprocessing as mp
import queue
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

from bestofn_optimized.phase_uhead_io import RolloutJob


def resolve_gpu_groups(raw: str | None, tensor_parallel_size: int) -> List[str]:
    if tensor_parallel_size < 1:
        raise ValueError("tensor_parallel_size must be positive")
    if raw:
        groups = [group.strip() for group in str(raw).split(";") if group.strip()]
    else:
        try:
            import torch

            count = torch.cuda.device_count()
        except Exception:
            count = 0
        if count == 0:
            return ["cpu"]
        if count % tensor_parallel_size != 0:
            raise ValueError(
                f"{count} visible GPUs cannot be split into TP groups of {tensor_parallel_size}"
            )
        groups = [
            ",".join(str(index) for index in range(start, start + tensor_parallel_size))
            for start in range(0, count, tensor_parallel_size)
        ]

    used: List[str] = []
    for group in groups:
        if group.lower() == "cpu":
            if len(groups) != 1:
                raise ValueError("The cpu group cannot be combined with GPU groups")
            continue
        devices = [item.strip() for item in group.split(",") if item.strip()]
        if len(devices) != tensor_parallel_size:
            raise ValueError(
                f"GPU group {group!r} has {len(devices)} devices, expected {tensor_parallel_size}"
            )
        if len(set(devices)) != len(devices):
            raise ValueError(f"GPU group {group!r} contains duplicate devices")
        used.extend(devices)
    if len(set(used)) != len(used):
        raise ValueError("A GPU appears in more than one DP group")
    return groups


def scoring_devices(groups: Sequence[str]) -> List[str]:
    if list(groups) == ["cpu"]:
        return ["cpu"]
    # The UHead is small compared with the base model, so every selected GPU
    # can serve as an independent scoring worker after Forward workers exit.
    return [device.strip() for group in groups for device in group.split(",")]


def run_worker_stage(
    jobs: Sequence[RolloutJob],
    worker_targets: Sequence[str],
    worker_function: Callable[..., None],
    args: Any,
    description: str,
) -> Dict[Tuple[int, int], str]:
    from tqdm import tqdm

    if not jobs:
        return {}
    context = mp.get_context("spawn")
    input_queue = context.Queue()
    result_queue = context.Queue()
    for job in jobs:
        input_queue.put(job)
    for _ in worker_targets:
        input_queue.put(None)

    args_dict = vars(args).copy()
    processes = []
    for target in worker_targets:
        process = context.Process(
            target=worker_function,
            args=(target, args_dict, input_queue, result_queue),
        )
        process.start()
        processes.append(process)

    expected = {job.key for job in jobs}
    reported: set[Tuple[int, int]] = set()
    errors: Dict[Tuple[int, int], str] = {}
    ready_workers = 0
    initialization_errors: List[str] = []
    progress = tqdm(total=len(jobs), desc=description, unit="rollout")
    try:
        while len(reported) < len(expected):
            try:
                message = result_queue.get(timeout=0.25)
            except queue.Empty:
                if not any(process.is_alive() for process in processes):
                    break
                continue
            kind, identity, payload = message
            if kind == "worker_ready":
                ready_workers += 1
                tqdm.write(f"[{description}] worker {identity} ready ({payload})")
                continue
            if kind == "worker_init_error":
                initialization_errors.append(f"worker {identity}: {payload}")
                tqdm.write(f"[{description}] worker {identity} failed to initialize: {payload}")
                continue
            key = tuple(identity)
            if key in reported:
                continue
            reported.add(key)
            if kind != "success":
                errors[key] = str(payload)
                tqdm.write(f"[{description}] {key} failed: {payload}")
            progress.update(1)

        # Drain messages written immediately before a worker exited.
        while True:
            try:
                kind, identity, payload = result_queue.get_nowait()
            except queue.Empty:
                break
            if kind not in {"success", "error"}:
                continue
            key = tuple(identity)
            if key in reported:
                continue
            reported.add(key)
            if kind == "error":
                errors[key] = str(payload)
            progress.update(1)
    finally:
        for process in processes:
            process.join(timeout=10)
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
        progress.close()

    missing = expected - reported
    if missing:
        reason = "All workers exited before reporting the rollout"
        if initialization_errors and ready_workers == 0:
            reason += ": " + " | ".join(initialization_errors)
        for key in missing:
            errors[key] = reason
    return errors


def run_forward_scoring_stage(
    jobs: Sequence[RolloutJob],
    forward_jobs: Sequence[RolloutJob],
    worker_targets: Sequence[str],
    worker_function: Callable[..., None],
    args: Any,
) -> Tuple[Dict[Tuple[int, int], str], Dict[Tuple[int, int], str]]:
    """Run interleaved Forward/scoring workers with separate progress bars."""

    from tqdm import tqdm

    if not jobs:
        return {}, {}
    context = mp.get_context("spawn")
    input_queue = context.Queue()
    result_queue = context.Queue()
    for job in jobs:
        input_queue.put(job)
    for _ in worker_targets:
        input_queue.put(None)

    args_dict = vars(args).copy()
    processes = []
    for target in worker_targets:
        process = context.Process(
            target=worker_function,
            args=(target, args_dict, input_queue, result_queue),
        )
        process.start()
        processes.append(process)

    expected = {job.key for job in jobs}
    expected_forward = {job.key for job in forward_jobs}
    forward_reported: set[Tuple[int, int]] = set()
    scoring_reported: set[Tuple[int, int]] = set()
    forward_errors: Dict[Tuple[int, int], str] = {}
    scoring_errors: Dict[Tuple[int, int], str] = {}
    ready_workers = 0
    initialization_errors: List[str] = []
    forward_progress = tqdm(
        total=len(expected_forward), desc="Forward rollouts", unit="rollout", position=0
    )
    scoring_progress = tqdm(
        total=len(expected), desc="ReProbe scoring", unit="rollout", position=1
    )
    try:
        while len(scoring_reported) < len(expected):
            try:
                message = result_queue.get(timeout=0.25)
            except queue.Empty:
                if not any(process.is_alive() for process in processes):
                    break
                continue
            kind, identity, payload = message
            if kind == "worker_ready":
                ready_workers += 1
                tqdm.write(f"[Forward + ReProbe scoring] worker {identity} ready ({payload})")
                continue
            if kind == "worker_init_error":
                initialization_errors.append(f"worker {identity}: {payload}")
                tqdm.write(
                    f"[Forward + ReProbe scoring] worker {identity} failed to initialize: "
                    f"{payload}"
                )
                continue

            key = tuple(identity)
            if kind == "forward_success":
                if key in expected_forward and key not in forward_reported:
                    forward_reported.add(key)
                    forward_progress.update(1)
                continue
            if key in scoring_reported:
                continue

            if kind == "error":
                stage = str(payload.get("stage", "scoring"))
                error = str(payload.get("error", payload))
                if stage == "forward":
                    forward_errors[key] = error
                    if key in expected_forward and key not in forward_reported:
                        forward_reported.add(key)
                        forward_progress.update(1)
                else:
                    scoring_errors[key] = error
                tqdm.write(f"[{stage}] {key} failed: {error}")
            elif kind == "success" and payload:
                tqdm.write(
                    f"[cache cleanup] {key} scored successfully but its forward cache "
                    f"could not be removed: {payload}"
                )

            scoring_reported.add(key)
            scoring_progress.update(1)

        while True:
            try:
                kind, identity, payload = result_queue.get_nowait()
            except queue.Empty:
                break
            key = tuple(identity) if kind not in {"worker_ready", "worker_init_error"} else None
            if kind == "forward_success" and key in expected_forward and key not in forward_reported:
                forward_reported.add(key)
                forward_progress.update(1)
            elif kind in {"success", "error"} and key not in scoring_reported:
                if kind == "error":
                    stage = str(payload.get("stage", "scoring"))
                    error = str(payload.get("error", payload))
                    if stage == "forward":
                        forward_errors[key] = error
                        if key in expected_forward and key not in forward_reported:
                            forward_reported.add(key)
                            forward_progress.update(1)
                    else:
                        scoring_errors[key] = error
                elif payload:
                    tqdm.write(
                        f"[cache cleanup] {key} scored successfully but its forward "
                        f"cache could not be removed: {payload}"
                    )
                scoring_reported.add(key)
                scoring_progress.update(1)
    finally:
        for process in processes:
            process.join(timeout=10)
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
        forward_progress.close()
        scoring_progress.close()

    missing = expected - scoring_reported
    if missing:
        reason = "All workers exited before reporting the rollout"
        if initialization_errors and ready_workers == 0:
            reason += ": " + " | ".join(initialization_errors)
        for key in missing:
            if key in expected_forward and key not in forward_reported:
                forward_errors[key] = reason
            else:
                scoring_errors[key] = reason
    return forward_errors, scoring_errors

