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

import contextlib
import os
from collections.abc import Iterator
from collections.abc import Sequence

#: ``OpenProcess`` access that a process of another user or a higher integrity still grants.
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
#: The exit code Windows reports for a process that has not exited.
_STILL_ACTIVE = 259


def windows_process_running(pid: int) -> bool:
    """Whether ``pid`` is a process that has not exited, on Windows: its exit code, which
    is there the moment it is killed. The list of processes ``psutil`` reads still holds
    a killed process for about 15 ms (measured, 8 of 8 kills)."""
    import _winapi

    try:
        handle = _winapi.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    except PermissionError:
        return True  # exists, just not queryable by us
    except OSError:
        return False  # no such process
    try:
        return _winapi.GetExitCodeProcess(handle) == _STILL_ACTIVE
    finally:
        _winapi.CloseHandle(handle)


@contextlib.contextmanager
def held(pid: int) -> Iterator[None]:
    """Keep the number ``pid`` with the process that has it now, for a caller that asks
    whose process it is and then acts on the number.

    Windows gives a stopped process's number to a new one within a few hundred process
    starts, but never while a handle to the stopped one is open: this keeps one open.
    Elsewhere numbers go round the whole range before one comes back, and there is
    nothing to keep open: the caller asks immediately before it acts.
    """
    if os.name != "nt":
        yield
        return
    import _winapi

    try:
        handle = _winapi.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    except (
        OSError
    ):  # gone, or not this user's to open: the caller's question says which
        handle = None
    try:
        yield
    finally:
        if handle is not None:
            _winapi.CloseHandle(handle)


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
        if os.name == "nt":
            # No zombies here, and a status is read off the whole list of processes:
            # 10 ms on a busy computer, for each pid a tick of the queue asks of. What
            # there is, is a killed process that is listed a moment longer. Taken for
            # alive, a scheduler killed just before Detail opened was not replaced.
            if not windows_process_running(pid):
                return None
        elif process.status() == psutil.STATUS_ZOMBIE:
            return None
        return process.create_time()
    except psutil.NoSuchProcess:
        return None
    except psutil.AccessDenied:
        return float("nan")


def with_descendants(roots: Sequence[int]) -> set[int]:
    """``roots`` and every process below one of them.

    The first root is asked for its descendants (``Process.children``): one look at the
    computer's processes, and the cheapest way to ask on every system. The one caller,
    the job queue's scheduler, puts itself first, and what it started is below it.

    The roots that look did not find are below nothing asked so far: the pieces a
    scheduler took over from the one before it, for as long as their runs last. How
    they are asked depends on what a parent costs to read:

    - **Windows.** Each is asked for its descendants in turn. The parent of one process
      is read off the whole list of processes there, so a map of every process's parent
      took 18 seconds for 880 processes.
    - **Elsewhere.** One map of every process's parent serves them all, whatever their
      number. Asked in turn, each root is a look of its own: 308 ms for 16 of them
      among 532 processes, against 59 ms for the map, in a loop that runs every half
      second and answers the queue's requests.
    """
    import psutil

    own: set[int] = set()

    def ask(pid: int) -> None:
        own.add(pid)
        with contextlib.suppress(psutil.Error):
            own.update(
                child.pid for child in psutil.Process(pid).children(recursive=True)
            )

    for pid in roots[:1]:
        ask(pid)
    rest = [pid for pid in roots[1:] if pid not in own]
    if os.name == "nt":
        for pid in rest:
            if pid not in own:  # below one that was asked a moment ago
                ask(pid)
        return own
    if not rest:
        return own
    children: dict[int | None, list[int]] = {}
    for process in psutil.process_iter(["pid", "ppid"]):
        children.setdefault(process.info["ppid"], []).append(process.info["pid"])
    while rest:
        pid = rest.pop()
        if pid not in own:
            own.add(pid)
            rest.extend(children.get(pid, ()))
    return own


def start_unknown(started: float | None) -> bool:
    """Whether :func:`process_start` could not tell when the process started: it is
    there, and this user may not inspect it. Each caller decides what that means for it
    (the owner file and the copy store take it as alive; the lock as not gone)."""
    return started is not None and started != started
