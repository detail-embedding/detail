"""Detached coordinator for a durable distill run (§12).

Invoked as ``python -m detail.executor.distill_coordinator <run_dir>`` where ``run_dir``
is ``<experiment>/distill/<run_id>/``. **Started by the job queue's scheduler**, from the
run's copy of the code, when the scheduler gives the run's first stage its GPU or its
slot (§6 *Coordinators under the queue*). In its own process group (like the per-job
worker and the processing-run coordinator), so it survives the launching app closing: it
reads the run's ``distill.yaml``, runs the stages via ``DistillOrchestrator`` (labeling,
then training, each when the queue gives it its piece), and publishes the folded
``DistillProgress`` to ``distill/<run_id>/progress.json`` that any process reattaches to.

``main`` works in the order of the processing-run coordinator's
(``executor/coordinator.py``), and tells the queue ``step_done`` however the run ended.

Isolation boundary: it always drives a terminal ``distill.yaml`` — ``DistillOrchestrator``
finalizes on any stage failure, and this wrapper is the backstop for a failure before the
loop. If even that fails, the process exits and reconcile-on-open finalizes the run (the
coordinator pid reads dead).
"""

import contextlib
import os
import sys
import threading
from pathlib import Path

from detail.api.experiment import DistillOrchestrator, Experiment
from detail.core.dataclasses import ACTIVE_STATUSES, distill_progress_to_dict
from detail.core.errors import StoredFormatError
from detail.executor import rundir
from detail.executor.queue_link import QueueLink
from detail.executor.runners import start_run_process
from detail.storage import experiment_lock
from detail.storage import activity
from detail.storage import distill_runs as distill_store
from detail.storage import run_facts
from detail.storage import runs as runs_store


def _mark_terminal(experiment_root, run_id: str, status: str, error: str) -> None:
    """Best-effort terminal status if the orchestrator never got to finalize;
    reconcile-on-open is the ultimate backstop, so failures here are swallowed."""
    with contextlib.suppress(Exception):
        record = distill_store.read_run(experiment_root, run_id)
        if record.get("status") in ACTIVE_STATUSES:
            record["status"] = status
            record.setdefault("error", error)
            distill_store.write_run(experiment_root, run_id, record)


def _end_taken_over(experiment_root, run_id: str) -> None:
    """End the run ``cancelled``, saying another computer took the experiment (§6).

    Whatever the orchestrator made of its stopped pieces: a stage cancelled under it reads as a
    failure to it, and a stage launched after the loss is refused, which reaches the backstop.
    The one write a lost hold allows; best effort, like ``_mark_terminal``.
    """
    with contextlib.suppress(Exception):
        record = distill_store.read_run(experiment_root, run_id)
        record["status"] = "cancelled"
        record["error"] = experiment_lock.lost_hold_text(experiment_root)
        distill_store.write_run(experiment_root, run_id, record)


def _tell_step_done(queue: QueueLink, experiment_root, run_id: str) -> None:
    """Tell the queue that the run has ended, with the status its record holds, so the
    run's entry leaves the queue. Sent, never waited on."""
    try:
        status = distill_store.read_run(experiment_root, run_id).get("status")
    except (OSError, StoredFormatError, ValueError):
        status = "failed"
    queue.tell("step_done", status=status)
    queue.drain()


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        raise SystemExit(
            "usage: python -m detail.executor.distill_coordinator <run_dir>"
        )
    run_dir = Path(argv[0])
    run_id = run_dir.name
    experiment_root = run_dir.parents[
        1
    ]  # <experiment>/distill/<run_id> -> <experiment>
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
        distill_store.request_cancel(experiment_root, run_id)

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
        record = distill_store.read_run(experiment_root, run_id)

        # The third writer. A distill's units are its two stages, so `unit` carries the phase
        # name and `phase` its message — the same columns, read by the same reader, rather than
        # a distill-shaped log nothing else understands.
        log = activity.ActivityLog(distill_store.run_dir(experiment_root, run_id))

        def emit(p) -> None:
            distill_store.write_progress(
                experiment_root, run_id, distill_progress_to_dict(p)
            )
            log.sample(
                activity.make_row(
                    elapsed_s=p.elapsed_s,
                    unit=p.phase,
                    unit_index=p.stage_index + 1,
                    unit_total=p.stage_count,
                    phase=p.message or "",
                    done=round(p.inner_fraction * 1000),
                    total=1000,
                    eta_unit_s=p.eta_s,
                    eta_run_s=p.eta_s,
                )
            )

        orchestrator = DistillOrchestrator(
            experiment, run_id, record, emit, queue=queue
        )
        try:
            if record.get("status") not in ACTIVE_STATUSES:
                # Ended while it waited (failed by reconcile while its `add` waited
                # for a scheduler): nothing is started.
                pass
            elif distill_store.cancel_requested(experiment_root, run_id):
                # Cancelled while it waited: nothing is started.
                orchestrator.end_cancelled()
            else:
                # Every worker this run starts compares its libraries with the run's
                # record, which the launch wrote. `LocalExecutor.start` passes this on
                # by name.
                os.environ[rundir.LIBRARIES_FILE_ENV] = str(
                    run_dir.resolve() / run_facts.LIBRARIES_FILENAME
                )
                orchestrator.run()
        finally:
            # The log ends when the run did, not at the last row its throttle kept (#32).
            log.finish()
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
