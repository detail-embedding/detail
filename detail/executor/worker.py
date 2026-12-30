"""Subprocess entry point that runs one job (Section 6).

Invoked as ``python -m detail.executor.worker <run_dir>``. Reads job.json,
dispatches to the registered runner, and is the isolation boundary: it catches
all runner exceptions and records them as a ``failed`` status before exiting.

**What a worker does when it starts** is :func:`main`'s, in the order of
``DESIGN_PLAN.md`` §6 *What a worker does when it starts*, and never :func:`run_job`'s,
which tests call directly. A worker is started by the job queue's scheduler (a single
job) or by a run's coordinator (one recording of the run), so it writes its own pid and
the GPUs it was given, runs nothing when its job, or the run its job is a part of (one
recording of a processing run, one stage of a distill run), was cancelled before it
started, and, when it is a single job's worker, tells the queue of its own end
(``finished``), which frees its GPUs.

``--restarted`` after the run directory says that a restart of the computer cut the job
off and its queue entry was resumed. A job that cannot resume in its own folder then
runs again as a new run (``RunnerSpec.run_again``).
"""

import os
import sys
import threading
import time
import traceback
from collections.abc import Mapping
from pathlib import Path

from detail.core import gpus
from detail.core import resource_peaks
from detail.core.dataclasses import JobStatus
from detail.core.errors import LibrariesChangedError
from detail.executor import rundir
from detail.storage import activity
from detail.storage import distill_runs as distill_store
from detail.storage import experiment as experiment_store
from detail.storage import experiment_lock
from detail.storage import queue_store
from detail.storage import recording as recording_store
from detail.storage import run_facts
from detail.storage import runs as runs_store
from detail.executor.runners import (
    EXPERIMENT_DIR_ENV,
    JOB_RUNNERS,
    PROCESSING_MODULES,
    RunnerSpec,
    start_run_process,
)

_CANCEL_POLL_S = 0.2

#: After the run directory on the command line: a restart cut this job off, and its
#: queue entry was resumed. The scheduler passes it.
RESTARTED_FLAG = rundir.RESTARTED_FLAG
#: The error of a job that was cancelled while it waited in the queue.
CANCELLED_BEFORE_START = "cancelled before it started"
#: The error of a cut-off job that runs again as a new run, in its record and its
#: job.json. Written here and read back by nothing (``rundir.RUN_AGAIN_TEXT``).
RUN_AGAIN_TEXT = rundir.RUN_AGAIN_TEXT

_TERMINAL = (
    JobStatus.COMPLETE,
    JobStatus.FAILED,
    JobStatus.PARTIAL,
    JobStatus.CANCELLED,
)


def _start_cancel_watcher(run_dir, stop_event: threading.Event) -> None:
    """Set ``stop_event`` when a cancel or a stop-and-keep is requested, for cooperative
    shutdown. The runner sees one event; which marker set it decides the terminal status.
    """

    def watch() -> None:
        while not stop_event.wait(_CANCEL_POLL_S):
            if rundir.cancel_requested(run_dir) or rundir.stop_requested(run_dir):
                stop_event.set()
                return

    threading.Thread(target=watch, daemon=True).start()


#: Set when this worker's hold of its experiment is lost (another computer took it over).
_HOLD_LOST = threading.Event()
#: Set when the job's runner has returned or raised.
_JOB_ENDED = threading.Event()
#: How long a job may keep running after its lost-hold cancel before the worker exits without
#: writing more (§6): a blocking backend ignores the cancel flag.
LOST_HOLD_EXIT_S = 5.0


#: The run directory of the job this worker runs. A cut-off job that runs again as a new
#: run moves to the new run's, and a lost hold cancels the job where it is.
_job_dir: Path | str | None = None


def _hold_experiment(run_dir, experiment_dir: str) -> str | None:
    """Hold the worker's experiment before its job runs. ``None`` when it is held; when
    it is refused, the refusal's text.

    A refused worker writes nothing in the experiment, not even to its log: the experiment is
    another computer's, and that computer's reconcile settles this run's record.
    """
    global _job_dir
    _job_dir = run_dir

    def on_lost(_experiment_dir) -> None:
        _HOLD_LOST.set()
        rundir.request_cancel(_job_dir)

        def give_up() -> None:
            if not _JOB_ENDED.wait(LOST_HOLD_EXIT_S):
                os._exit(1)  # the job ignored the cancel: stop without writing more

        threading.Thread(target=give_up, daemon=True).start()

    experiment_lock.on_hold_lost(on_lost)
    try:
        experiment_lock.hold(experiment_dir)
    except (
        experiment_lock.ExperimentInUseError,
        experiment_lock.ComputerIdError,
    ) as refused:
        return str(refused)
    return None


# --- what a single job's worker tells the queue ---------------------------------------- #
def _queue_piece() -> dict | None:
    """The piece this worker reports for, as a request names it (``entry_id``, ``step``,
    ``key``), when the queue started it as a single job's worker; else ``None``.

    A recording's worker reports nothing: its coordinator does. It has its recording's
    id as its piece, where a single job's has ``queue_store.JOB_PIECE``. A worker the
    queue did not start has no entry.
    """
    entry_id = os.environ.get(queue_store.QUEUE_ENTRY_ENV)
    piece = os.environ.get(queue_store.QUEUE_PIECE_ENV)
    if not entry_id or piece != queue_store.JOB_PIECE:
        return None
    return {
        "entry_id": entry_id,
        "step": os.environ.get(queue_store.QUEUE_STEP_ENV),
        "key": piece,
    }


def _tell_queue(kind: str, **body) -> None:
    """Send one request about this worker's piece, when it is a single job's worker.
    Never waits for the answer."""
    piece = _queue_piece()
    if piece is not None:
        queue_store.send_request(kind, {**piece, **body})


def _report_end(run_dir) -> None:
    """A single job's worker reports its own end: ``finished``, with the status and the
    error its ``job.json`` holds, so that the scheduler frees its GPUs."""
    if _queue_piece() is None:
        return
    envelope = rundir.read_envelope(run_dir)
    _tell_queue("finished", status=envelope["status"], error=envelope.get("error"))


def _set_record_status(
    spec: RunnerSpec, run_dir, status: JobStatus, error: str | None = None
) -> None:
    """Write ``status`` into the record of a single job (``RunnerSpec.set_record_status``).
    A job with no record of its own, and a record that is not there, are skipped."""
    if spec.set_record_status is None:
        return
    said = (status.value,) if error is None else (status.value, error)
    try:
        spec.set_record_status(Path(run_dir), *said)
    except FileNotFoundError:
        pass  # no record beside this job.json: a run folder built by hand


def run_job(run_dir, experiment_dir: str | None = None) -> JobStatus:
    """Run the job described by ``run_dir/job.json`` and return its terminal status.

    ``experiment_dir`` is the experiment this worker holds, when it holds one: a run whose
    hold was lost ends ``cancelled`` with the "taken over" text, whatever its runner did.
    """
    job_type = rundir.read_envelope(run_dir)["job"]["type"]
    spec = JOB_RUNNERS.get(job_type)
    if spec is None:
        rundir.set_status(
            run_dir,
            JobStatus.FAILED,
            error=f"no runner registered for job type {job_type!r}",
        )
        return JobStatus.FAILED

    job = rundir.read_job(run_dir)
    ended = rundir.set_running(run_dir)
    if ended is not None:
        return ended  # cancelled since the look at the start: nothing is run
    stop_event = threading.Event()
    _start_cancel_watcher(run_dir, stop_event)
    # A single job's record waited as `pending`; it runs from here on.
    _set_record_status(spec, run_dir, JobStatus.RUNNING)
    # A single-job run has one unit, so `unit` stays empty and the phase carries the detail —
    # the same log a multi-recording run writes, so one reader serves every run kind rather than
    # a second shape for the runs that happen not to loop over recordings.
    log = activity.ActivityLog(run_dir)
    start = time.monotonic()

    def publish(event) -> None:
        rundir.set_progress(run_dir, event)
        log.sample(
            activity.make_row(
                elapsed_s=time.monotonic() - start,
                phase=getattr(event, "message", "") or "",
                done=getattr(event, "frames_done", 0) or 0,
                total=getattr(event, "frames_total", 0) or 0,
                eta_unit_s=getattr(event, "eta_s", None),
                eta_run_s=getattr(event, "eta_s", None),
            )
        )

    peaks = resource_peaks.PeakSampler().start()
    try:
        spec.run(job, run_dir, publish, stop_event)
    except KeyboardInterrupt:
        # Ctrl-C reaches the worker directly (shared process group). Record a
        # terminal status before exiting so the run isn't left stuck "running"
        # and blocking the next run (the parent's stream_progress guard can't —
        # Ctrl-C kills it too).
        rundir.set_status(run_dir, JobStatus.CANCELLED, error="interrupted (SIGINT)")
        return JobStatus.CANCELLED
    except Exception as exc:  # isolation boundary (CLAUDE.md): record and exit
        # The envelope records only `Type: message`, so without this the traceback — the
        # part that says *where* it failed — is discarded at the one moment it is wanted.
        # It goes to stderr, which `LocalExecutor.submit` points at run_dir/worker.log.
        traceback.print_exc()
        if _HOLD_LOST.is_set():
            rundir.set_status(
                run_dir,
                JobStatus.CANCELLED,
                error=experiment_lock.lost_hold_text(experiment_dir),
            )
            return JobStatus.CANCELLED
        # A runner without resume that raised because the stop reached it (detection fails a
        # stopped part) was cancelled, not broken; the reason stays in `error`.
        status = (
            JobStatus.CANCELLED
            if spec.cancel_status == JobStatus.CANCELLED
            and rundir.cancel_requested(run_dir)
            else JobStatus.FAILED
        )
        rundir.set_status(run_dir, status, error=f"{type(exc).__name__}: {exc}")
        return status
    finally:
        _JOB_ENDED.set()
        stop_event.set()
        run_facts.record(run_dir, peaks)
        # Whatever the outcome, the log ends when the job did, not at the last row its
        # throttle kept (#32).
        log.finish(elapsed_s=time.monotonic() - start)

    # A stop-and-keep alone is a finish the user chose, so it lands COMPLETE; only a cancel is
    # an interruption. (A cancel wins if both were asked.) An interruption is `partial`
    # (resumable) only for a runner that can resume (`RunnerSpec.cancel_status`).
    if _HOLD_LOST.is_set():
        # Not `partial`: a resume here would write to another computer's experiment.
        rundir.set_status(
            run_dir,
            JobStatus.CANCELLED,
            error=experiment_lock.lost_hold_text(experiment_dir),
        )
        return JobStatus.CANCELLED
    status = (
        (spec.cancel_status or JobStatus.PARTIAL)
        if rundir.cancel_requested(run_dir)
        else JobStatus.COMPLETE
    )
    rundir.set_status(run_dir, status)
    return status


def _libraries_changed(run_dir) -> str | None:
    """Why this process's libraries are not those the run started with, or ``None``.

    The libraries are one shared environment and are not copied with the code: before
    any work, they must still be those of the reference the launch wrote at the click.
    """
    try:
        run_facts.check_libraries(rundir.libraries_reference(run_dir))
    except LibrariesChangedError as changed:
        print(changed, file=sys.stderr, flush=True)  # worker.log
        if changed.__cause__ is not None:
            # Why the check could not run, for whoever reads the log.
            print(f"  {changed.__cause__}", file=sys.stderr, flush=True)
        return str(changed)
    return None


def _started_on(run_dir, experiment_root: Path) -> str:
    """The folder this worker's process was started on, as the new run's ``job.json``
    names it: a POSIX path from the experiment's folder.

    As the two are spelled first: the scheduler names a worker's folder by the
    experiment's folder and a path from it, and a folder of an experiment may be a
    link to another disk, which resolving would take out of the experiment. Then with
    the links of both resolved, for a worker started by hand on another spelling of
    the same folder.

    Raises:
        ValueError: the folder is not in the experiment, so no path from the
            experiment could name it, and an absolute path is never stored.
    """
    spellings = (
        (os.path.abspath(run_dir), os.path.abspath(experiment_root)),
        (os.path.realpath(run_dir), os.path.realpath(experiment_root)),
    )
    for folder, experiment in spellings:
        try:
            return Path(folder).relative_to(experiment).as_posix()
        except ValueError:
            continue
    raise ValueError(
        f"{run_dir} is not in the experiment {experiment_root}, so its new run could "
        "not say which folder its worker was started on. Start a worker with "
        f"{RESTARTED_FLAG} on a run folder of the experiment that "
        f"{EXPERIMENT_DIR_ENV} names."
    )


def _run_again(run_dir, experiment_dir: str):
    """A cut-off job that cannot resume in its own folder: make its new run, and return
    the new run directory, which this worker carries on in. A job whose runner resumes
    in its own folder (training) gets its own run directory back.

    The new run has the cut-off job's settings, unchecked (``RunnerSpec.run_again``).
    The cut-off run is marked ``failed``, in its ``job.json`` and its record, naming the
    new run; ``moved`` tells the queue that the entry's step is the new run; and the
    worker writes its pid and ``build.yaml`` again, in the new folder.

    **The new run's own ``job.json`` says which folder this process was started on**
    (``rundir.set_started_on``), and says it before it holds this worker's pid. This
    process's command line keeps the cut-off run's folder for good, so a later cancel
    of the new run could not know the process by the new run's folder. It was known by
    what the cut-off run's ``job.json`` said, once: that run is ``failed``, a user
    deleted it, and no cancel of the new run stopped anything.
    """
    global _job_dir
    spec = JOB_RUNNERS.get(rundir.read_envelope(run_dir)["job"]["type"])
    if spec is None or spec.run_again is None:
        return run_dir
    experiment_root = Path(experiment_dir)
    # Before anything is made: a folder no path from the experiment names makes no run.
    started_on = _started_on(run_dir, experiment_root)
    new_dir = Path(spec.run_again(experiment_root, Path(run_dir)))
    rundir.set_started_on(new_dir, started_on)
    said = RUN_AGAIN_TEXT.format(new_id=new_dir.name)
    rundir.set_status(run_dir, JobStatus.FAILED, error=said)
    _set_record_status(spec, run_dir, JobStatus.FAILED, said)
    _tell_queue(
        "moved",
        run_id=new_dir.name,
        run_dir=new_dir.relative_to(experiment_root).as_posix(),
    )
    _job_dir = new_dir
    rundir.set_pid(new_dir, os.getpid())
    run_facts.record_build(new_dir)
    return new_dir


def _backend(run_dir) -> str | None:
    """The backend of the compute the job in ``run_dir`` names, or ``None``."""
    compute = rundir.read_envelope(run_dir)["job"].get("compute")
    return compute.get("backend") if isinstance(compute, Mapping) else None


def _its_run_was_cancelled(run_dir, experiment_dir: str | None) -> bool:
    """Whether this job is one recording of a processing run, or one stage of a distill
    run, whose cancel marker is set.

    A cancel of a whole run writes the run's marker, kills the run's coordinator, and
    cancels each recording or stage the run's record names. One the coordinator started
    a moment before it was killed may not be in the record yet: nothing writes its
    job's own marker, and its GPU goes to the next run. So the worker looks itself: the
    marker is written before the coordinator is killed.

    A stage's job names no distill run. Its worker's environment does: the libraries
    reference its coordinator gave it is in the distill run's own folder.

    The job's entry in ``recording.yaml`` names its run (``processing_run_id``); its
    coordinator reserved it before it started this worker. A single job has no such
    entry, and a recording that cannot be read says nothing here: the job's own
    checks follow.
    """
    if not experiment_dir:
        return False
    owner_dir = rundir.libraries_reference(run_dir).resolve().parent
    if owner_dir.parent == distill_store.distill_dir(experiment_dir).resolve():
        return distill_store.cancel_requested(experiment_dir, owner_dir.name)
    job = rundir.read_envelope(run_dir)["job"]
    module = PROCESSING_MODULES.get(job.get("type"))
    recording_id = job.get("recording_id")
    if module is None or not recording_id:
        return False
    recording_dir = experiment_store.recording_path(experiment_dir, recording_id)
    try:
        entries = recording_store.run_entries(
            recording_store.read_recording(recording_dir), module.runs_key
        )
    except (OSError, ValueError, KeyError):
        return False
    for entry in entries:
        run_id = entry.get("processing_run_id")
        if entry.get("id") == job.get("job_id") and run_id:
            return runs_store.cancel_requested(experiment_dir, run_id)
    return False


def _start_and_run(run_dir, experiment_dir: str | None, restarted: bool):
    """Steps 4 to 10 of a worker's start, for a worker that holds its experiment and
    runs its run's copy of the code. Returns the run directory that holds the job's
    outcome (a cut-off job run again has a new one) and the job's terminal status.
    """
    # 4. Its own pid: a later cancel finds this worker by it, and the scheduler, which
    # may have started it, writes no file of an experiment.
    rundir.set_pid(run_dir, os.getpid())
    # 5. A job already cancelled runs nothing. A terminal status stays as it is. One
    # recording or stage of a run that was cancelled is cancelled with it, whether or
    # not the cancel got as far as this job's own marker.
    status = rundir.read_status(run_dir)
    if status in _TERMINAL:
        return run_dir, status
    if rundir.cancel_requested(run_dir) or _its_run_was_cancelled(
        run_dir, experiment_dir
    ):
        rundir.set_status(run_dir, JobStatus.CANCELLED, error=CANCELLED_BEFORE_START)
        return run_dir, JobStatus.CANCELLED
    # 6. What this job ran with, written before its runner so a job that fails still says.
    run_facts.record_build(run_dir)
    # 7. The libraries check, against the reference of the click: for a cut-off job, the
    # cut-off run's own.
    changed = _libraries_changed(run_dir)
    if changed is not None:
        rundir.set_status(run_dir, JobStatus.FAILED, error=changed)
        return run_dir, JobStatus.FAILED
    # 8. A cut-off job run again, only now: a cancelled job, and one whose libraries
    # changed, make no new run. A worker started by hand names no experiment to make
    # one in.
    if restarted and experiment_dir:
        run_dir = _run_again(run_dir, experiment_dir)
    # 9. The GPUs it was given: the one record of the GPUs this job used.
    rundir.update_payload(run_dir, gpus=gpus.job_gpus(_backend(run_dir)))
    # 10. `running`, in job.json and in the job's record, then the runner.
    return run_dir, run_job(run_dir, experiment_dir)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        raise SystemExit(
            f"usage: python -m detail.executor.worker <run_dir> [{RESTARTED_FLAG}]"
        )
    # 1. Before any runner module is imported: is this the run's copy of the code? The
    # check writes nothing, and its answer is acted on only once the experiment is held.
    not_the_copy = start_run_process()
    run_dir = argv[0]
    restarted = RESTARTED_FLAG in argv[1:]
    # 2. A worker outlives the app that launched it, so it keeps its experiment held
    # itself (§6). One started by hand, without the variable, holds nothing. Refused: it
    # writes nothing in the experiment, and a single job's worker tells the queue.
    experiment_lock.set_process_kind("worker")
    experiment_dir = os.environ.get(EXPERIMENT_DIR_ENV) or None
    if experiment_dir:
        refused = _hold_experiment(run_dir, experiment_dir)
        if refused is not None:
            _tell_queue("finished", status=JobStatus.CANCELLED.value, error=refused)
            return 1
    # 3. A copy check that failed is recorded now.
    if not_the_copy is not None:
        rundir.set_status(run_dir, JobStatus.FAILED, error=not_the_copy)
        _report_end(run_dir)
        return 1
    # 4 to 10. `finished` always follows, however the job ended.
    run_dir, status = _start_and_run(run_dir, experiment_dir, restarted)
    _report_end(run_dir)
    return 0 if status == JobStatus.COMPLETE else 1


if __name__ == "__main__":
    sys.exit(main())
