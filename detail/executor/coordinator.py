"""Detached run coordinator for a durable multi-recording processing run (§15).

Invoked as ``python -m detail.executor.coordinator <run_dir>`` where ``run_dir``
is ``<experiment>/runs/<run_id>/``. **Started by the job queue's scheduler**, from the
run's copy of the code, when the scheduler gives the run's first recording its GPUs or
its slot (§6 *Coordinators under the queue*). In its own process group (like the
per-job worker), so it survives the launching app closing: it reads the run's
``run.yaml``, starts each recording's worker as the queue gives it one
(``RunOrchestrator``), and publishes aggregate ``ProcessingProgress`` to
``runs/<run_id>/progress.json`` that any process reattaches to. This is the higher,
*run-level* coordinator — distinct from the *part-level* coordinator inside a single
detection/embedding worker.

What ``main`` does, in order: the copy guard; ``Experiment.open``, which holds the
experiment (a coordinator refused its experiment writes nothing in it); a failed copy
check recorded on the run; its pid file, written once it holds the experiment; a look
at whether the run was cancelled, or ended, while it waited; the run's libraries
reference named for its workers; then the run. It tells the queue ``step_done`` however
the run ended.

Isolation boundary: it always drives a terminal ``run.yaml`` — ``RunOrchestrator``
finalizes on any in-loop failure, and this wrapper is the backstop for a failure
before the loop. If even that fails, the process exits and reconcile-on-open
finalizes the run (the coordinator pid reads dead).
"""

import contextlib
import os
import sys
import threading
from pathlib import Path

from detail.api.experiment import Experiment, RunOrchestrator
from detail.core.dataclasses import ACTIVE_STATUSES, processing_progress_to_dict
from detail.core.errors import StoredFormatError
from detail.executor import rundir
from detail.executor.queue_link import QueueLink
from detail.executor.runners import start_run_process
from detail.storage import experiment_lock
from detail.storage import run_facts
from detail.storage import runs as runs_store


def _mark_terminal(experiment_root, run_id: str, status: str, error: str) -> None:
    """Best-effort terminal status if the orchestrator never got to finalize;
    reconcile-on-open is the ultimate backstop, so failures here are swallowed."""
    with contextlib.suppress(Exception):
        record = runs_store.read_run(experiment_root, run_id)
        if record.get("status") in ACTIVE_STATUSES:
            record["status"] = status
            record.setdefault("error", error)
            runs_store.write_run(experiment_root, run_id, record)


def _end_taken_over(experiment_root, run_id: str) -> None:
    """End the run ``cancelled``, saying another computer took the experiment (§6), whatever
    the orchestrator wrote as its stopped pieces ended, or if it raised. The one write a lost
    hold allows; best effort, like ``_mark_terminal``."""
    with contextlib.suppress(Exception):
        record = runs_store.read_run(experiment_root, run_id)
        record["status"] = "cancelled"
        record["error"] = experiment_lock.lost_hold_text(experiment_root)
        runs_store.write_run(experiment_root, run_id, record)


def _tell_step_done(queue: QueueLink, experiment_root, run_id: str) -> None:
    """Tell the queue that the run has ended, with the status its record holds, so the
    run's entry leaves the queue. Sent, never waited on."""
    try:
        status = runs_store.read_run(experiment_root, run_id).get("status")
    except (OSError, StoredFormatError, ValueError):
        status = "failed"
    queue.tell("step_done", status=status)
    queue.drain()


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        raise SystemExit("usage: python -m detail.executor.coordinator <run_dir>")
    run_dir = Path(argv[0])
    run_id = run_dir.name
    experiment_root = run_dir.parents[1]  # <experiment>/runs/<run_id> -> <experiment>
    # Before any runner module is imported: is this the run's copy of the code? The check
    # writes nothing, and its answer is acted on only once the experiment is held.
    not_the_copy = start_run_process()
    # A coordinator holds its experiment through `Experiment.open` below and keeps it fresh
    # after the app that launched it has gone (§6). If another computer takes the experiment
    # over, the run is cancelled, so the orchestrator stops its live pieces.
    experiment_lock.set_process_kind("coordinator")
    lost = threading.Event()

    def on_lost(_experiment_dir) -> None:
        lost.set()
        runs_store.request_cancel(experiment_root, run_id)

    experiment_lock.on_hold_lost(on_lost)
    # The run's entry and step in the job queue, as the scheduler named them.
    queue = QueueLink.from_environment()
    code = 0
    try:
        try:
            experiment = Experiment.open(experiment_root)
        except (
            experiment_lock.ExperimentInUseError,
            experiment_lock.ComputerIdError,
        ) as refused:
            # Refused at start: the experiment is another computer's. Write nothing in
            # it; that computer's reconcile settles this run's record. The queue is told
            # the step is over, so the entry does not wait for a coordinator.
            queue.tell("step_done", status="cancelled", error=str(refused))
            queue.drain()
            return 1
        if not_the_copy is not None:
            _mark_terminal(experiment_root, run_id, "failed", not_the_copy)
            _tell_step_done(queue, experiment_root, run_id)
            return 1
        # Its pid file, once it holds its experiment and before it looks at the cancel
        # marker: a cancel writes its marker before it looks for this file, so one of
        # the two always sees the other.
        runs_store.set_coordinator_pid(run_dir, os.getpid())
        record = runs_store.read_run(experiment_root, run_id)

        def emit(p) -> None:
            runs_store.write_progress(
                experiment_root, run_id, processing_progress_to_dict(p)
            )

        orchestrator = RunOrchestrator(
            experiment,
            run_id,
            record["module_id"],
            record["recording_ids"],
            record["config"],
            emit,
            record.get("created_at", ""),
            # Seed the prior results so a retry (Experiment.retry_run queues the same
            # record again) runs only the recordings that aren't complete. Empty on a
            # fresh run, where every recording is pending.
            per_recording=record.get("per_recording") or {},
            # The run each recording reads, as the launch chose it.
            upstream_runs=record.get("upstream_runs"),
            queue=queue,
            status=record.get("status"),
        )
        if record.get("status") not in ACTIVE_STATUSES:
            # Ended while it waited (failed by reconcile while its `add` waited for a
            # scheduler): nothing is started.
            pass
        elif runs_store.cancel_requested(experiment_root, run_id):
            # Cancelled while it waited: nothing is started, and the record is rolled
            # up as a cancel rolls it up.
            orchestrator.end_cancelled()
        else:
            # Every worker this run starts compares its libraries with the run's
            # record, which the launch wrote. `LocalExecutor.start` passes this on by
            # name.
            os.environ[rundir.LIBRARIES_FILE_ENV] = str(
                run_dir.resolve() / run_facts.LIBRARIES_FILENAME
            )
            orchestrator.run()
    except KeyboardInterrupt:
        _mark_terminal(experiment_root, run_id, "cancelled", "interrupted (SIGINT)")
        code = 1
    except Exception as exc:  # noqa: BLE001 — backstop; never leave the run "running"
        if not lost.is_set():
            _mark_terminal(
                experiment_root,
                run_id,
                "failed",
                f"coordinator error: {type(exc).__name__}: {exc}",
            )
        code = 1
    if lost.is_set():
        _end_taken_over(experiment_root, run_id)
        code = 1
    _tell_step_done(queue, experiment_root, run_id)
    return code


if __name__ == "__main__":
    sys.exit(main())
