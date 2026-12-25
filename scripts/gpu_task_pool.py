"""Cooperative GPU leases plus live nvidia-smi checks; no model dependencies."""
from __future__ import annotations
from contextlib import contextmanager
import csv
import io
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import threading
import uuid

CANCELLED = threading.Event()
ACTIVE = {}
ACTIVE_LOCK = threading.Lock()
LOCAL_LOCKS = {}
LOCAL_LOCKS_GUARD = threading.Lock()


@contextmanager
def file_lock(path, cancellable=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with LOCAL_LOCKS_GUARD:
        local = LOCAL_LOCKS.setdefault(str(path.resolve()), threading.Lock())
    while not local.acquire(timeout=.1):
        if cancellable and CANCELLED.is_set():
            raise RuntimeError("GPU scheduling cancelled")
    try:
        with path.open("a+b") as handle:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                if not handle.read(1):
                    handle.write(b"0"); handle.flush()
                handle.seek(0)
                while True:
                    if cancellable and CANCELLED.is_set():
                        raise RuntimeError("GPU scheduling cancelled")
                    try:
                        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError:
                        time.sleep(.1)
            else:
                import fcntl
                while True:
                    if cancellable and CANCELLED.is_set():
                        raise RuntimeError("GPU scheduling cancelled")
                    try:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        time.sleep(.1)
            try:
                yield
            finally:
                if os.name == "nt":
                    handle.seek(0); msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        local.release()


def pid_alive(pid):
    if os.name == "nt":
        # Conservative: do not automatically reclaim leases on Windows.
        return True
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def snapshot():
    def query(option):
        result = subprocess.run(["nvidia-smi", option, "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=20, check=True)
        return list(csv.reader(io.StringIO(result.stdout), skipinitialspace=True))
    cards = {}
    for row in query("--query-gpu=index,uuid,memory.used,utilization.gpu"):
        if not row:
            continue
        index, key, memory, utilization = [value.strip() for value in row]
        cards[index] = dict(uuid=key, memory=int(memory), utilization=int(utilization), pids=[])
    by_uuid = {value["uuid"]: value for value in cards.values()}
    for row in query("--query-compute-apps=gpu_uuid,pid"):
        if not row or row[0].startswith("No running"):
            continue
        key, pid = [value.strip() for value in row]
        if key not in by_uuid:
            raise RuntimeError("Unknown/MIG GPU UUID in process query; use full physical GPUs")
        by_uuid[key]["pids"].append(int(pid))
    return cards


class Pool:
    def __init__(self, root, gpus, poll=5., memory_limit=1024, utilization_limit=5, monitor=None):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.gpus = list(dict.fromkeys(map(str, gpus)))
        self.poll = float(poll)
        self.memory_limit = int(memory_limit)
        self.utilization_limit = int(utilization_limit)
        self.monitor = monitor or snapshot
        self.host = socket.gethostname()

    def free(self, state):
        free = []
        for gpu in self.gpus:
            card = state.get(gpu)
            if card is None:
                continue
            path = self.root / ("gpu_" + gpu + ".json")
            if path.exists():
                lease = json.loads(path.read_text(encoding="utf8"))
                if lease["host"] != self.host:
                    raise RuntimeError("Scheduler directory belongs to another host; use a host-local pool directory")
                if pid_alive(lease["pid"]):
                    continue
                # A crashed owner can leave live GPU children: nvidia-smi still blocks reuse.
                path.unlink()
            if not card["pids"] and card["memory"] <= self.memory_limit and card["utilization"] <= self.utilization_limit:
                free.append(gpu)
        return free

    @contextmanager
    def acquire(self, name, preferred=(), minimum=1, maximum=1, tp=1):
        if tp < 1 or minimum < tp or minimum % tp or maximum < minimum:
            raise ValueError("GPU requirements must preserve whole TP groups")
        order = list(dict.fromkeys([str(g) for g in preferred] + self.gpus))
        token = uuid.uuid4().hex
        last_notice = 0.
        while True:
            if CANCELLED.is_set():
                raise RuntimeError("GPU scheduling cancelled")
            state = self.monitor()  # Query failures stop safely rather than assuming cards are free.
            with file_lock(self.root / "mutex.lock"):
                available = set(self.free(state))
                candidates = [g for g in order if g in available and g in self.gpus]
                count = min(len(candidates), maximum) // tp * tp
                if count >= minimum:
                    chosen = candidates[:count]
                    for gpu in chosen:
                        (self.root / ("gpu_" + gpu + ".json")).write_text(json.dumps(dict(
                            token=token, pid=os.getpid(), host=self.host, task=name, time=time.time())), encoding="utf8")
                    break
            if time.monotonic() - last_notice >= 30:
                print(f"[GPU WAIT] {name}: need >= {minimum} GPUs, TP={tp}; recheck every {self.poll}s", flush=True)
                last_notice = time.monotonic()
            time.sleep(self.poll)
        print(f"[GPU START] {name}: physical={','.join(chosen)}, TP={tp}, DP={len(chosen)//tp}", flush=True)
        try:
            yield chosen
        finally:
            with file_lock(self.root / "mutex.lock", cancellable=False):
                for gpu in chosen:
                    path = self.root / ("gpu_" + gpu + ".json")
                    if path.exists() and json.loads(path.read_text(encoding="utf8")).get("token") == token:
                        path.unlink()
            print(f"[GPU RELEASE] {name}: {','.join(chosen)}", flush=True)


def from_environment():
    return Pool(os.environ["EXPERIMENT_GPU_POOL"], os.environ["EXPERIMENT_GPU_IDS"].split(","),
                poll=float(os.environ.get("EXPERIMENT_GPU_POLL", "5")))


class Monitor:
    """Keep a live status file even while all tasks are already running."""
    def __init__(self, pool):
        self.pool = pool
        self.closed = threading.Event()
        self.thread = threading.Thread(target=self.loop, name="gpu-live-monitor", daemon=True)

    def start(self):
        self.thread.start()

    def loop(self):
        while not self.closed.is_set():
            try:
                state = self.pool.monitor()
                value = dict(time=time.time(), pid=os.getpid(), host=self.pool.host, ok=True,
                             gpus={g:state.get(g) for g in self.pool.gpus})
            except Exception as error:
                value = dict(time=time.time(), pid=os.getpid(), ok=False, error=str(error))
                print(f"[GPU MONITOR ERROR] {error}; allocation still requires a successful fresh query", flush=True)
            temporary = self.pool.root / ("monitor_status_" + str(os.getpid()) + ".tmp")
            temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf8")
            os.replace(temporary, self.pool.root / "monitor_status.json")
            self.closed.wait(self.pool.poll)

    def close(self):
        self.closed.set()
        self.thread.join(timeout=25)


def stop(process, group=True):
    if os.name != "nt" and group:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    elif process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        if os.name != "nt" and group:
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        process.wait()


def cancel_all():
    CANCELLED.set()
    with ACTIVE_LOCK:
        processes = list(ACTIVE.values())
    for process, group in processes:
        stop(process, group)


def execute(command, env, log_path=None, cwd=None, new_session=True):
    """Keep the lease until the subprocess group has exited, including cancellation."""
    handle = Path(log_path).open("w", encoding="utf8") if log_path else None
    process = None
    try:
        process = subprocess.Popen(command, env=env, cwd=cwd, stdout=handle,
            stderr=subprocess.STDOUT if handle else None, start_new_session=new_session and os.name != "nt")
        with ACTIVE_LOCK:
            ACTIVE[process.pid] = process, new_session
        code = process.wait()
        if code:
            raise RuntimeError(f"Job failed ({code}); log={log_path}")
    finally:
        if process is not None:
            stop(process, new_session)
            with ACTIVE_LOCK:
                ACTIVE.pop(process.pid, None)
        if handle:
            handle.close()
