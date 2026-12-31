"""Single-training-instance lock (duplicate-run protection).

Exactly one training process may own <OUTPUT_DIR>/training.lock at a time.
Used by train.py (process entry, authoritative guard) and probed by
tools/dgfa_recovery.sh (best-effort fast path before launching).

Only precise flock(2) on one project-local file. No pkill/killall, no PID
files, no cross-project effects. A stale lock is impossible: the kernel
releases flock when the holder process dies (including power cut).
"""

import fcntl
import os
from typing import Optional

LOCK_FILENAME = "training.lock"


def lock_path_for_output_dir(output_dir: str) -> str:
    return os.path.join(os.path.abspath(output_dir), LOCK_FILENAME)


def acquire_training_lock(output_dir: str):
    """Non-blocking exclusive acquire. Returns open file object (hold it!),
    or None if another training process already holds the lock."""
    path = lock_path_for_output_dir(output_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fh = open(path, "w")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (OSError, IOError):
        fh.close()
        return None
    fh.write(str(os.getpid()))
    fh.flush()
    return fh


def probe_training_lock(output_dir: str) -> bool:
    """True if a training process currently holds the lock. Read-only probe."""
    path = lock_path_for_output_dir(output_dir)
    if not os.path.isfile(path):
        return False
    try:
        fh = open(path, "w")
    except OSError:
        return False
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (OSError, IOError):
        fh.close()
        return True
    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    fh.close()
    return False


def release_training_lock(fh: Optional[object]) -> None:
    if fh is None:
        return
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except Exception:
        pass
    try:
        fh.close()
    except Exception:
        pass
