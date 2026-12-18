"""Which process owns a record that says work is going, so a reader can tell a killed one (#54).

A record written ``running`` (a Quick tools run's ``tool.yaml``) or ``queued`` / ``importing``
(an import's ``recording.yaml``) by the process doing the work reads that way for ever if the
process is killed outright: not cancelled, not Ctrl-C, but ``SIGKILL``, ``taskkill /F``, a
closed laptop lid that never wakes the process. Nothing else records who owns it, so a reader
cannot tell that record from one whose work is still going in another window or terminal.

The owner writes an **owner file** beside the record before the record says the work is going,
and removes it once the record says the work ended. The file holds the process id and the
process's start time; the start time is what tells the owner from a later, unrelated process
the system gave the same id. A reader that finds the record still going asks
:func:`owner_alive`:

- ``True``: the owner is running. Leave the record alone, whichever process is reading it.
- ``False``: the owner is gone (no such process, or one started at another time). The work
  ended without saying so; the reader settles the record, giving :data:`GONE_REASON`.
- ``None``: no owner file. The record was made before this mechanism; the reader does what it
  did before.
"""

import json
import os
from pathlib import Path

from detail.core import atomic

#: The reason a reader records when it settles a record whose owner is gone.
GONE_REASON = "the process stopped without reporting (it may have been killed)"

#: How far two readings of one process's start time may differ. ``psutil`` derives it from the
#: boot time and a tick count, so readings agree exactly in practice; a different process that
#: was given the same id started at least this much later.
_START_TIME_SLACK_S = 0.01


def _start_time(pid: int) -> float | None:
    """When process ``pid`` started (seconds since the epoch), or ``None`` if it is not running.

    A zombie (exited, not yet reaped by its parent) is not running. A process this user may not
    inspect is reported as running with an unknown start: ``float("nan")``.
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


def claim(path: Path | str) -> None:
    """Record this process as the owner of the work, in the owner file at ``path``."""
    path = Path(path)
    started = _start_time(os.getpid())
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps({"pid": os.getpid(), "create_time": started}), encoding="utf-8"
    )
    atomic.replace(tmp, path)


def release(path: Path | str) -> None:
    """Remove the owner file at ``path``; absent is fine. A reader in another process may have
    it open (``owner_alive``), which Windows refuses a delete for an instant: retried.
    """
    atomic.unlink(path)


def owner_alive(path: Path | str) -> bool | None:
    """Whether the process named in the owner file at ``path`` is still running.

    ``None`` when there is no owner file, or it cannot be read (one being replaced as this reads
    it is the only way that happens): there is no evidence either way, so the caller does what it
    did before. An owner whose start time cannot be read (another user's process) counts as alive:
    settling a live run is the worse mistake.
    """
    path = Path(path)
    try:
        owner = json.loads(atomic.read_text(path))
        pid = int(owner["pid"])
        recorded = float(owner["create_time"])
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        return None
    started = _start_time(pid)
    if started is None:
        return False
    if started != started or recorded != recorded:  # NaN: start time unknown
        return True
    return abs(started - recorded) <= _START_TIME_SLACK_S
