"""Experiment-level processing-run records: ``runs/<run_id>/run.yaml`` (§15).

A *processing run* applies one processing module over a selection of recordings
(`Experiment.run_processing`). Its record is experiment-level (it spans recordings),
stored under ``runs/`` and discovered by scanning — the same pattern as recordings
under ``recordings/``. Per-recording outputs still live in each recording (Tenet 5);
this is only the cross-recording index + status.
"""

import contextlib
from pathlib import Path


from detail.core import atomic
from detail.core import progress
from detail.storage import dirscan
from detail.storage import id_allocator
from detail.core.errors import StoredFormatError
from detail.storage import records
from detail.storage import removal

RUN_FILENAME = "run.yaml"
CANCEL_FILENAME = "cancel"
PROGRESS_FILENAME = "progress.json"
COORDINATOR_PID_FILENAME = "coordinator.pid"


def runs_dir(experiment_dir: Path | str) -> Path:
    return Path(experiment_dir) / "runs"


def run_dir(experiment_dir: Path | str, run_id: str) -> Path:
    return runs_dir(experiment_dir) / run_id


@contextlib.contextmanager
def runs_lock(experiment_dir: Path | str):
    """Serialize ``next_run_id`` + the reserving ``write_run`` across processes.

    The same read-modify-write hazard ``recording.recording_lock`` exists for, one level up
    and unprotected until it bit: ``next_run_id`` scans ``runs/`` and returns max+1, so two
    processing runs launched at the same moment both get ``run_NNN``, both write
    ``run.yaml.tmp`` to that one path, and the loser's ``os.replace`` fails with
    ``FileNotFoundError`` — its tmp already consumed by the winner. Measured with six
    embedding runs starting together.

    Advisory lock on a sibling ``runs/.lock``. Readers do not take it: ``write_run`` is
    atomic, so a read always sees a whole file.
    """
    directory = runs_dir(experiment_dir)
    directory.mkdir(parents=True, exist_ok=True)
    with atomic.file_lock(directory / ".lock"):
        yield


def next_run_id(experiment_dir: Path | str) -> str:
    """Claim the next ``run_NNN`` id (creating its directory); a deleted run's id is never
    handed out again (``storage/id_allocator.py``).

    The claim itself cannot race; call it inside :func:`runs_lock` anyway, holding the lock
    until the record is written, so a reader never sees the claimed directory without a record
    for longer than that.
    """
    return id_allocator.claim_dir(runs_dir(experiment_dir), "run", digits=3)


def write_run(experiment_dir: Path | str, run_id: str, record: dict) -> None:
    """Write ``runs/<run_id>/run.yaml`` with ``schema_version`` as the first key (Tenet 7).

    Atomic (tmp + ``os.replace``) because the orchestrator thread and a concurrent
    cancel can both write this record; a reader never sees a torn file."""
    rdir = run_dir(experiment_dir, run_id)
    rdir.mkdir(parents=True, exist_ok=True)
    records.save_record(rdir / RUN_FILENAME, "processing_run", record)


def read_run(experiment_dir: Path | str, run_id: str) -> dict:
    """Read one run record.

    Raises:
        FileNotFoundError: If the run record is absent.
    """
    path = run_dir(experiment_dir, run_id) / RUN_FILENAME
    try:
        return records.read_record(path, "processing_run", cached=True)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"no {RUN_FILENAME} for run {run_id!r} in {experiment_dir}"
        ) from None


def delete_run(experiment_dir: Path | str, run_id: str) -> None:
    """Remove the experiment-level ``runs/<run_id>/`` record directory (idempotent)."""
    removal.remove_folder(run_dir(experiment_dir, run_id), f"run {run_id}")


def discover_runs(experiment_dir: Path | str) -> list[str]:
    """Sorted ids of runs (subdirs of ``runs/`` holding a run.yaml)."""
    return dirscan.discover_ids(runs_dir(experiment_dir), RUN_FILENAME)


def list_runs(
    experiment_dir: Path | str,
    *,
    skipped: list[dirscan.UnreadableEntry] | None = None,
) -> list[dict]:
    """All run records, ordered by run id. ``skipped`` receives what could not be read
    (``dirscan.read_each``)."""
    return dirscan.read_each(
        discover_runs(experiment_dir),
        lambda rid: read_run(experiment_dir, rid),
        skipped=skipped,
        kind="run",
        path_of=lambda rid: (run_dir(experiment_dir, rid) / RUN_FILENAME)
        .relative_to(experiment_dir)
        .as_posix(),
    )


def request_cancel(experiment_dir: Path | str, run_id: str) -> None:
    """Touch ``runs/<run_id>/cancel`` — a read-only signal the run's detached
    coordinator polls so it stops between recordings (mirrors the per-job cancel flag
    in ``executor.rundir``). Separate file, never rewritten by the coordinator's own
    record write, so it can't be clobbered."""
    rdir = run_dir(experiment_dir, run_id)
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / CANCEL_FILENAME).write_text("", encoding="utf-8")


def clear_cancel(experiment_dir: Path | str, run_id: str) -> None:
    """Remove a stale run-level cancel marker before relaunching the run (idempotent).

    A cancelled run's sentinel outlives the coordinator that honoured it. Without this,
    a retry's fresh coordinator sees it on its very first recording, stops, and re-records
    the run ``cancelled`` — the run-level twin of ``executor.rundir.clear_cancel``.
    """
    (run_dir(experiment_dir, run_id) / CANCEL_FILENAME).unlink(missing_ok=True)


def cancel_requested(experiment_dir: Path | str, run_id: str) -> bool:
    return (run_dir(experiment_dir, run_id) / CANCEL_FILENAME).exists()


# --- run-level aggregate progress (durable, poll-read across processes) ------ #
@progress.best_effort("run progress")
def write_progress(experiment_dir: Path | str, run_id: str, data: dict) -> None:
    """Atomically write ``runs/<run_id>/progress.json`` — the aggregate progress a
    detached run coordinator publishes and any reader (GUI reopen / CLI attach) polls.
    A unique temp per write (the parallel orchestrator emits from several recording
    threads at once), then atomic replace so a poller never sees a torn file (Windows
    sharing-violation retried by ``atomic``).

    **Cannot raise.** This exact write is the one that failed in #289, and its caller is the
    coordinator's ``emit`` — a statement about the run, sitting inside the handler that decides
    whether a *recording* failed. See ``core.progress.best_effort`` for why publishing is the
    one thing here allowed to give up quietly.
    """
    rdir = run_dir(experiment_dir, run_id)
    rdir.mkdir(parents=True, exist_ok=True)
    path = rdir / PROGRESS_FILENAME
    records.write_record(path, "run_progress", data)


def read_progress(experiment_dir: Path | str, run_id: str) -> dict | None:
    """Latest aggregate progress dict, or ``None`` if not written yet."""
    path = run_dir(experiment_dir, run_id) / PROGRESS_FILENAME
    if not path.is_file():
        return None
    try:
        return records.read_record(path, "run_progress")
    except (FileNotFoundError, StoredFormatError):
        return None


def set_coordinator_pid(coordinator_run_dir: Path | str, pid: int) -> None:
    """Record a detached coordinator's pid in its run folder, a processing run's or a
    distill run's, so reconcile/attach can tell a live coordinator from a dead one and a
    cancel can kill it. The coordinator writes its own, once it holds its experiment."""
    rdir = Path(coordinator_run_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    path = rdir / COORDINATOR_PID_FILENAME
    tmp = path.parent / (path.name + ".tmp")
    tmp.write_text(str(pid), encoding="utf-8")
    atomic.replace(tmp, path)


def clear_coordinator_pid(experiment_dir: Path | str, run_id: str) -> None:
    """Remove the run's recorded coordinator pid (idempotent).

    A run that is queued again waits with no process. The pid file of its earlier
    attempt goes first, so a waiting run never carries the pid of a process that is gone,
    and reconcile can tell a run that never ran from one whose coordinator died
    (``DESIGN_PLAN.md`` §6 *Adding work*). The coordinator writes its own pid when the
    queue starts it.
    """
    atomic.unlink(run_dir(experiment_dir, run_id) / COORDINATOR_PID_FILENAME)


def read_coordinator_pid(experiment_dir: Path | str, run_id: str) -> int | None:
    """The recorded coordinator pid, or ``None`` if absent/unreadable."""
    path = run_dir(experiment_dir, run_id) / COORDINATOR_PID_FILENAME
    if not path.is_file():
        return None
    try:
        return int(atomic.read_text(path).strip())
    except (ValueError, FileNotFoundError):
        return None
