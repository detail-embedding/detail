"""Whether a process id still names the process a record was written about.

A pid alone does not: the system gives a stopped process's id to a later one. A pid with
the process's start time does. Four records ask the question, each with its own
tolerance and its own answer when it cannot tell: the owner file
(``storage/owner_file.py``), the experiment lock's holder files
(``storage/experiment_lock.py``), a code copy's in-use files
(``storage/code_copies.py``) and the job queue's file (``storage/queue_store.py``,
``executor/scheduler.py``). They all read a start here, so "gone" means one thing: no
such pid, or a zombie.
"""

from __future__ import annotations


def process_start(pid: int) -> float | None:
    """When process ``pid`` started, in seconds since the epoch.

    Returns:
        ``None`` when the process is gone: no such pid, or a zombie (exited, not yet
        reaped by its parent). ``float("nan")`` when that cannot be told: a process this
        user may not inspect.
    """
    import psutil

    try:
        process = psutil.Process(pid)
        if process.status() == psutil.STATUS_ZOMBIE:
            return None
        return process.create_time()
    except psutil.NoSuchProcess:
        return None
    except psutil.AccessDenied:
        return float("nan")


def start_unknown(started: float | None) -> bool:
    """Whether :func:`process_start` could not tell when the process started: it is
    there, and this user may not inspect it. Each caller decides what that means for it
    (the owner file and the copy store take it as alive; the lock as not gone)."""
    return started is not None and started != started
