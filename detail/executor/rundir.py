"""Run-directory IPC: the job.json envelope shared by executor and worker (Section 6).

job.json carries a generic envelope the executor reads (status, the tagged job,
the latest tagged progress event, an error message) plus, in practice,
stage-specific payload keys the runner manages (e.g. detection's ``parts``) that
the executor never touches. A single atomic write (tmp + os.replace) keeps the
polling reader from ever seeing a torn file. Every write is a read-modify-write
under ``job.json.lock`` (:func:`_change_envelope`): the launcher and the worker both
write during a run's startup, and each writes back the whole envelope it read.
"""

import contextlib
import datetime
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any
from typing import BinaryIO

from detail.core import atomic
from detail.core import progress as core_progress
from detail.core.dataclasses import (
    Job,
    JobStatus,
    ProgressEvent,
    job_from_dict,
    job_to_dict,
    progress_event_from_dict,
    progress_event_to_dict,
)
from detail.storage import records
from detail.storage.run_facts import LIBRARIES_FILENAME

JOB_FILENAME = "job.json"
JOB_LOCK_FILENAME = "job.json.lock"
CANCEL_FILENAME = "cancel"
#: Stop-and-keep's marker — its own file, because the worker has to know *which* was asked.
#: Both stop the runner; only a cancel makes the run `partial`. One shared marker is what made
#: a user's chosen finish read as an interruption, and offered Resume on a finalized model.
STOP_FILENAME = "stop"
LOG_FILENAME = "worker.log"

#: After the run directory on a worker's command line: a restart cut this job off, and
#: its queue entry was resumed. The scheduler passes it (``DESIGN_PLAN.md`` §6
#: *Restarts*).
RESTARTED_FLAG = "--restarted"
#: The error of a cut-off job that runs again as a new run, in its record and its
#: ``job.json``: what the cut-off run says to a person. **Written, and never read back
#: to decide anything.** Which run the worker went on as is in the new run's own
#: ``job.json`` (:func:`set_started_on`).
RUN_AGAIN_TEXT = "cut off by a restart; run again as {new_id}"
COORDINATOR_LOG_FILENAME = "coordinator.log"
#: The absolute path of a run's record of the libraries it started with (§6 *A run keeps
#: its code*). A coordinator sets it for itself, and ``LocalExecutor.start`` passes it on
#: to each worker; ``local.start_detached`` never lets an inherited value through.
LIBRARIES_FILE_ENV = "DETAIL_LIBRARIES_FILE"


def libraries_reference(run_dir: Path | str) -> Path:
    """The libraries reference a worker of ``run_dir`` checks against.

    ``DETAIL_LIBRARIES_FILE`` when set: a piece of a processing run, or a distill's
    labeling or training, whose coordinator names its run's reference. Else
    ``run_dir / "libraries.yaml"``: a single job, whose launch wrote it there.
    """
    named = os.environ.get(LIBRARIES_FILE_ENV)
    return Path(named) if named else Path(run_dir) / LIBRARIES_FILENAME


def _job_path(run_dir: Path | str) -> Path:
    return Path(run_dir) / JOB_FILENAME


def init_run_dir(run_dir: Path | str, job: Job) -> None:
    """Write the initial job.json envelope with status ``pending``."""
    # Every later write is a rewrite through the record doorway, under a temp name of the
    # writer's own and under `job.json.lock` (`_change_envelope`): two processes write the
    # envelope during a run's startup (the executor records the worker pid right after spawn
    # while the worker writes status=running). A shared "<name>.tmp" lets one writer's
    # replace take the other's; no lock lets one write back an envelope without the other's
    # field.
    records.write_record(
        _job_path(run_dir),
        "job_envelope",
        {
            "status": JobStatus.PENDING.value,
            "job": job_to_dict(job),
            "progress": None,
            "error": None,
        },
    )


def log_path(run_dir: Path | str, filename: str = LOG_FILENAME) -> Path:
    """Where a spawned process's stdout + stderr land for this run."""
    return Path(run_dir) / filename


def open_log(run_dir: Path | str, filename: str = LOG_FILENAME) -> BinaryIO:
    """Open a run's log for a process about to be spawned into it.

    A spawned worker inherits whatever stdout the launcher had, so without this its
    output goes to the launching console — or nowhere, under a windowed GUI — and the
    backend's own log, the one artifact that names where a stalled stage stopped, exists
    only in a terminal scrollback that dies with the window. That is what left #279
    undiagnosable.

    **Append, never truncate.** A run dir is reused across attempts (a resumed training
    re-submits into the same ``models/<id>/``), so truncating would destroy the log of
    the attempt that failed — the only one anyone wants to read. A timestamp header
    separates one attempt from the last.

    Deliberately a file and not a pipe: a ``PIPE`` nobody drains blocks the child on a
    full buffer once it has written ~64 KB, which is the same class of silent hang this
    exists to diagnose. The caller closes its own handle right after ``Popen``; the child
    holds a duplicate.
    """
    handle = open(log_path(run_dir, filename), "ab")
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    handle.write(f"\n===== attempt started {stamp} =====\n".encode())
    handle.flush()
    return handle


def read_envelope(run_dir: Path | str) -> dict:
    # The worker replaces this file while it runs, and a poll that finds no file ends the
    # wait for the run it follows.
    path = _job_path(run_dir)
    return atomic.look_again_when_missing(
        lambda: records.read_record(path, "job_envelope"), path
    )


def _change_envelope(run_dir: Path | str, change: Callable[[dict], Any]) -> None:
    """The one read-modify-write of ``job.json``, under ``job.json.lock``.

    The launcher's :func:`set_pid` and the worker's first :func:`set_status` run at once,
    in two processes, and each writes back the whole envelope it read: without the lock
    the one that lands second drops the other's field. A lost pid is a worker no cancel
    can find and no reattach can watch; a lost ``running`` leaves a running job pending.
    """
    with atomic.file_lock(Path(run_dir) / JOB_LOCK_FILENAME):
        records.update_record(_job_path(run_dir), "job_envelope", change)


def mask_resolution(
    detection_dir: Path | str, part_id: str | None = None
) -> tuple[int, int] | None:
    """``(height, width)`` a detection run's mask RLEs were encoded at (§9), or ``None`` when
    the run records none (no ``job.json``, or a run that wrote no masks).

    ``part_id`` asks for one part's: each part's masks are encoded at the size its own frames
    decoded at, which its ``parts[]`` entry records, while the run's ``mask_resolution`` is
    its first part's. They agree whenever the recording's parts share a resolution, as §3
    requires; the part's own is read first so a recording made before that was checked still
    decodes each part at its own size.
    """
    try:
        envelope = read_envelope(detection_dir)
    except FileNotFoundError:
        return None
    sizes = [
        entry.get("mask_resolution")
        for entry in envelope.get("parts") or []
        if part_id is not None and entry.get("id") == part_id
    ]
    size = next((s for s in sizes if s), None) or envelope.get("mask_resolution")
    if not size:
        return None
    height, width = (int(v) for v in size)
    return height, width


def read_status(run_dir: Path | str) -> JobStatus:
    return JobStatus(read_envelope(run_dir)["status"])


def read_job(run_dir: Path | str) -> Job:
    return job_from_dict(read_envelope(run_dir)["job"])


def read_progress(run_dir: Path | str) -> ProgressEvent | None:
    progress = read_envelope(run_dir).get("progress")
    return progress_event_from_dict(progress) if progress is not None else None


def set_status(
    run_dir: Path | str, status: JobStatus, error: str | None = None
) -> None:
    def change(envelope: dict) -> None:
        envelope["status"] = status.value
        if error is not None:
            envelope["error"] = error

    _change_envelope(run_dir, change)


class _HasEnded(Exception):
    """The job a worker is about to run has ended: ``job.json`` is left as it is."""


def set_running(run_dir: Path | str) -> JobStatus | None:
    """Set the job ``running``, unless it has ended: the one look at its status that no
    other writer can come after, since it is made under the lock of the write.

    A cancel whose marker could not be written (a full disk) is said by the status
    alone, and it can be recorded after the worker's own check at its start
    (``DESIGN_PLAN.md`` §6 *What a worker does when it starts*, step 10).

    Returns:
        ``None``: the job is ``running``. It was ``pending``, or ``running`` already,
        as a training that a restart cut off is when its worker carries on in its
        folder. Otherwise the status the job ended with, and nothing was written.
    """
    ended = None

    def change(envelope: dict) -> None:
        nonlocal ended
        status = JobStatus(envelope["status"])
        if status not in (JobStatus.PENDING, JobStatus.RUNNING):
            ended = status
            raise _HasEnded
        envelope["status"] = JobStatus.RUNNING.value

    with contextlib.suppress(_HasEnded):
        _change_envelope(run_dir, change)
    return ended


def set_pid(run_dir: Path | str, pid: int) -> None:
    """Record the worker's process id in the envelope so a later cancel — even
    from a fresh process after the GUI restarted — can find and kill it. The worker
    writes its own when it starts (``worker.main``): the queue's scheduler, which starts
    a single job's worker, writes no file of an experiment."""
    _change_envelope(run_dir, lambda envelope: envelope.update(pid=int(pid)))


def clear_pid(run_dir: Path | str) -> None:
    """Remove the worker's process id from the envelope (idempotent).

    For a job that is queued again in its own run folder (a resumed training): it waits
    with no process, so it must not carry the pid of its earlier attempt
    (``DESIGN_PLAN.md`` §6 *Adding work*). Its worker writes its own pid when it starts.
    """

    def change(envelope: dict) -> None:
        envelope.pop("pid", None)

    _change_envelope(run_dir, change)


def read_pid(run_dir: Path | str) -> int | None:
    return read_envelope(run_dir).get("pid")


def set_started_on(run_dir: Path | str, started_on: str) -> None:
    """Record, in the new run of a job a restart cut off, the folder its worker's
    process was started on: the cut-off run's, which stays on that process's command
    line (``worker._run_again``; ``DESIGN_PLAN.md`` §6 *What a worker does when it
    starts*, step 8).

    The worker writes it **before its pid**, so no reader finds the pid of such a worker
    in a ``job.json`` that does not say which process to look for
    (``local._run_again_in``). It is this run's own fact in this run's own file: the
    cut-off run is ``failed``, and a user deletes it.

    Args:
        started_on: The folder as a POSIX path from the experiment's folder
            (``analysis/an_01``), never an absolute path.
    """
    _change_envelope(run_dir, lambda envelope: envelope.update(started_on=started_on))


def read_started_on(run_dir: Path | str) -> object:
    """What ``job.json`` holds in ``started_on``, as it is stored; ``None`` for a run
    that is not the new run of a job run again (:func:`set_started_on`)."""
    return read_envelope(run_dir).get("started_on")


@core_progress.best_effort("job progress")
def set_progress(run_dir: Path | str, event: ProgressEvent) -> None:
    """Publish a worker's latest progress into its envelope.

    **Cannot raise**, unlike its neighbours: ``set_status`` / ``set_pid`` / ``update_payload``
    rewrite the envelope the same way but are sources of truth, and a caller that cannot record
    a terminal status must hear about it. Progress is the one field here that is only ever read by a bar,
    so a lost write costs a frame of animation — where a raised one reaches a runner's isolation
    boundary and is recorded as the *work* failing (#289).
    """
    progress = progress_event_to_dict(event)
    _change_envelope(run_dir, lambda envelope: envelope.update(progress=progress))


def update_payload(run_dir: Path | str, **fields) -> None:
    """Merge stage-specific payload keys (e.g. parts, mask_resolution) into job.json.

    The executor envelope (status/job/progress/error) is untouched; these keys are
    opaque to the executor and managed by the stage's runner (Section 6/7)."""
    _change_envelope(run_dir, lambda envelope: envelope.update(fields))


def request_cancel(run_dir: Path | str) -> None:
    (Path(run_dir) / CANCEL_FILENAME).write_text("", encoding="utf-8")


def clear_cancel(run_dir: Path | str) -> None:
    """Remove stale cancel and stop markers before reusing a run dir for a new job
    (idempotent). Only needed where a run dir is reused across jobs — e.g. a clip-annotation
    run whose every iteration submits under the same run id. Both go: either one left behind
    stops the next worker on its first poll."""
    (Path(run_dir) / CANCEL_FILENAME).unlink(missing_ok=True)
    (Path(run_dir) / STOP_FILENAME).unlink(missing_ok=True)


def cancel_requested(run_dir: Path | str) -> bool:
    return (Path(run_dir) / CANCEL_FILENAME).exists()


def request_stop(run_dir: Path | str) -> None:
    """Ask the run to finish early and keep what it has (never a kill — `local.request_stop`)."""
    (Path(run_dir) / STOP_FILENAME).write_text("", encoding="utf-8")


def stop_requested(run_dir: Path | str) -> bool:
    return (Path(run_dir) / STOP_FILENAME).exists()
