"""A second computer for experiment-lock tests (DESIGN_PLAN §6).

The suite itself is one stand-in computer (``conftest._one_test_computer``). These write the
lock folder as **another** computer would, through the lock module's own writers, and set a
lock's age with ``os.utime``: a test moves file times, never the clock.
"""

import os
import time
from pathlib import Path

import yaml

from detail.storage import experiment_lock as el

OTHER_ID = "0ddba11c0ffe"
OTHER_NAME = "other-pc"
OTHER_PID = 4242


def other_holds(
    experiment_dir, *, age: float = 0.0, released: bool = False, kind: str = "app"
) -> str:
    """Computer ``OTHER_NAME`` holds a free experiment, last refreshed ``age`` s ago."""
    experiment_dir = Path(experiment_dir)
    token = el._create_lock(experiment_dir, OTHER_ID, OTHER_NAME)
    holder = el._holder_path(experiment_dir, OTHER_ID, OTHER_PID)
    then = time.time() - age
    if released:
        el._set_released(experiment_dir, token, True)
        os.utime(el._lock_path(experiment_dir), (then, then))
        return token
    holder.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "pid": OTHER_PID,
                "kind": kind,
                "started": "2026-01-01T00:00:00Z",
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    os.utime(holder, (then, then))
    return token


def other_takes_over(experiment_dir, **kwargs) -> str:
    """Computer ``OTHER_NAME`` takes over an experiment something else holds."""
    experiment_dir = Path(experiment_dir)
    el._lock_path(experiment_dir).unlink()
    for holder in el._holder_files(experiment_dir):
        holder.unlink()
    return other_holds(experiment_dir, **kwargs)


def tree_bytes(folder) -> dict[str, bytes]:
    """Every file under ``folder`` and its bytes: what "nothing was written" compares."""
    folder = Path(folder)
    return {
        path.relative_to(folder).as_posix(): path.read_bytes()
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


def forget_holds() -> None:
    """Drop this process's holds, kind and handler without touching any file."""
    with el._state_lock:
        el._holds.clear()
    el._moved_seen.clear()
    el.set_process_kind("script")
    el.on_hold_lost(None)
