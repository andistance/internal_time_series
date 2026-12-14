"""Process-scoped GPU leases shared by the Bash pipeline's stage runners."""
from __future__ import annotations

import errno
import os
from pathlib import Path


def release(handles):
    for handle in reversed(handles):
        handle.close()


def acquire(directory, gpu_ids):
    directory = Path(directory) / "gpu_leases"
    directory.mkdir(parents=True, exist_ok=True)
    handles = []
    try:
        for gpu in sorted(gpu_ids, key=int):
            handle = (directory / f"gpu_{gpu}.lock").open("a+b", buffering=0)
            handles.append(handle)
            if os.name == "nt":
                import msvcrt
                if handle.seek(0, os.SEEK_END) == 0:
                    handle.write(b"\0")
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        release(handles)
        if error.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
            return None
        raise
    except BaseException:
        release(handles)
        raise
    return handles
