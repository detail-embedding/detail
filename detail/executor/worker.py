"""Subprocess entry point that runs one job (Section 6).

Invoked as ``python -m detail.executor.worker <run_dir>``. Reads job.json,
dispatches to the registered runner, and is the isolation boundary: it catches
all runner exceptions and records them as a ``failed`` status before exiting.
"""

import os
import sys
import threading
import time
import traceback

from detail.core import resource_peaks
from detail.core.dataclasses import ACTIVE_STATUSES
from detail.core.dataclasses import JobStatus
from detail.core.errors import LibrariesChangedError
from detail.executor import rundir
from detail.storage import activity
from detail.storage import experiment_lock
from detail.storage import run_facts
from detail.executor.runners import (
    EXPERIMENT_DIR_ENV,
    JOB_RUNNERS,
    start_run_process,
)

_CANCEL_POLL_S = 0.2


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


def _hold_experiment(run_dir, experiment_dir: str) -> bool:
    """Hold the worker's experiment before its job runs; ``False`` when it is refused.

    A refused worker writes nothing in the experiment, not even to its log: the experiment is
    another computer's, and that computer's reconcile settles this run's record.
    """

    def on_lost(_experiment_dir) -> None:
        _HOLD_LOST.set()
        rundir.request_cancel(run_dir)

        def give_up() -> None:
            if not _JOB_ENDED.wait(LOST_HOLD_EXIT_S):
                os._exit(1)  # the job ignored the cancel: stop without writing more

        threading.Thread(target=give_up, daemon=True).start()

    experiment_lock.on_hold_lost(on_lost)
    try:
        experiment_lock.hold(experiment_dir)
    except (experiment_lock.ExperimentInUseError, experiment_lock.ComputerIdError):
        return False
    return True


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
    stop_event = threading.Event()
    _start_cancel_watcher(run_dir, stop_event)
    rundir.set_status(run_dir, JobStatus.RUNNING)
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
        try:
            status, error = _run_to_outcome(
                spec, job, run_dir, publish, stop_event, experiment_dir
            )
        finally:
            _JOB_ENDED.set()
            stop_event.set()
            # Whatever the outcome, the log ends when the job did, not at the last row its
            # throttle kept (#32). Before the status: a resume may start in this folder, and
            # write this log, as soon as the status is final.
            log.finish(elapsed_s=time.monotonic() - start)
        rundir.set_status(run_dir, status, error=error)
    finally:
        # Last, for every outcome. Describing the computer calls into Windows and the GPU
        # driver, and a crash in there ends this process with no Python handler run: with
        # the status already written, it costs these two files and never the result.
        run_facts.record(run_dir, peaks, still_ours=lambda: _no_newer_attempt(run_dir))
    return status


def _no_newer_attempt(run_dir) -> bool:
    """Whether ``run_dir`` is still this worker's to write in. Once a status is final another
    attempt may start in the same folder (a resumed training), which makes it active again;
    its files must not be replaced by this one's."""
    return rundir.read_status(run_dir).value not in ACTIVE_STATUSES


def _run_to_outcome(
    spec, job, run_dir, publish, stop_event: threading.Event, experiment_dir
) -> tuple[JobStatus, str | None]:
    """Run the job and return ``(status, error)``, the outcome to record. Writes nothing:
    :func:`run_job` records it at one place, so no outcome has an order of its own."""
    try:
        spec.run(job, run_dir, publish, stop_event)
    except KeyboardInterrupt:
        # Ctrl-C reaches the worker directly (shared process group). Record a
        # terminal status before exiting so the run isn't left stuck "running"
        # and blocking the next run (the parent's stream_progress guard can't —
        # Ctrl-C kills it too).
        return JobStatus.CANCELLED, "interrupted (SIGINT)"
    except Exception as exc:  # isolation boundary (CLAUDE.md): record and exit
        # The envelope records only `Type: message`, so without this the traceback — the
        # part that says *where* it failed — is discarded at the one moment it is wanted.
        # It goes to stderr, which `LocalExecutor.submit` points at run_dir/worker.log.
        traceback.print_exc()
        if _HOLD_LOST.is_set():
            return JobStatus.CANCELLED, experiment_lock.lost_hold_text(experiment_dir)
        # A runner without resume that raised because the stop reached it (detection fails a
        # stopped part) was cancelled, not broken; the reason stays in `error`.
        status = (
            JobStatus.CANCELLED
            if spec.cancel_status == JobStatus.CANCELLED
            and rundir.cancel_requested(run_dir)
            else JobStatus.FAILED
        )
        return status, f"{type(exc).__name__}: {exc}"

    # A stop-and-keep alone is a finish the user chose, so it lands COMPLETE; only a cancel is
    # an interruption. (A cancel wins if both were asked.) An interruption is `partial`
    # (resumable) only for a runner that can resume (`RunnerSpec.cancel_status`).
    if _HOLD_LOST.is_set():
        # Not `partial`: a resume here would write to another computer's experiment.
        return JobStatus.CANCELLED, experiment_lock.lost_hold_text(experiment_dir)
    if rundir.cancel_requested(run_dir):
        return spec.cancel_status or JobStatus.PARTIAL, None
    return JobStatus.COMPLETE, None


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        raise SystemExit("usage: python -m detail.executor.worker <run_dir>")
    # Before any runner module is imported: is this the run's copy of the code? The check
    # writes nothing, and its answer is acted on only once the experiment is held.
    not_the_copy = start_run_process()
    # A worker outlives the app that launched it, so it keeps its experiment held itself
    # (§6). One started by hand, without the variable, holds nothing.
    experiment_lock.set_process_kind("worker")
    experiment_dir = os.environ.get(EXPERIMENT_DIR_ENV) or None
    if experiment_dir and not _hold_experiment(argv[0], experiment_dir):
        return 1
    if not_the_copy is not None:
        rundir.set_status(argv[0], JobStatus.FAILED, error=not_the_copy)
        return 1
    # What this job ran with, written before its runner so a job that fails still says.
    run_facts.record_build(argv[0])
    # The libraries are one shared environment and are not copied with the code: before
    # any work, they must still be those the run started with.
    try:
        run_facts.check_libraries(rundir.libraries_reference(argv[0]))
    except LibrariesChangedError as changed:
        print(changed, file=sys.stderr, flush=True)  # worker.log
        if changed.__cause__ is not None:
            # Why the check could not run, for whoever reads the log.
            print(f"  {changed.__cause__}", file=sys.stderr, flush=True)
        rundir.set_status(argv[0], JobStatus.FAILED, error=str(changed))
        return 1
    status = run_job(argv[0], experiment_dir)
    return 0 if status == JobStatus.COMPLETE else 1


if __name__ == "__main__":
    sys.exit(main())
