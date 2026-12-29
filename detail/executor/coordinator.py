"""Detached run coordinator for a durable multi-recording processing run (§15).

Invoked as ``python -m detail.executor.coordinator <run_dir>`` where ``run_dir``
is ``<experiment>/runs/<run_id>/``. Spawned in its own process group (like the per-job
worker), so it survives the launching app closing: it reads the reserved ``run.yaml``,
sequences the per-recording workers via ``RunOrchestrator``, and publishes aggregate
``ProcessingProgress`` to ``runs/<run_id>/progress.json`` that any process reattaches
to. This is the higher, *run-level* coordinator — distinct from the *part-level*
coordinator inside a single detection/embedding worker.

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
from detail.executor import rundir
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
    try:
        record = runs_store.read_run(experiment_root, run_id)
        try:
            experiment = Experiment.open(experiment_root)
        except (
            experiment_lock.ExperimentInUseError,
            experiment_lock.ComputerIdError,
        ):
            # Refused at start: the experiment is another computer's. Write nothing; that
            # computer's reconcile settles this run's record.
            return 1
        if not_the_copy is not None:
            _mark_terminal(experiment_root, run_id, "failed", not_the_copy)
            return 1
        # Every worker this run starts compares its libraries with the run's record,
        # which the launch wrote. `LocalExecutor.submit` passes this on by name.
        os.environ[rundir.LIBRARIES_FILE_ENV] = str(
            run_dir.resolve() / run_facts.LIBRARIES_FILENAME
        )

        def emit(p) -> None:
            runs_store.write_progress(
                experiment_root, run_id, processing_progress_to_dict(p)
            )

        RunOrchestrator(
            experiment,
            run_id,
            record["module_id"],
            record["recording_ids"],
            record["config"],
            emit,
            record.get("created_at", ""),
            # Seed the prior results so a retry (Experiment.retry_run re-spawns us on the
            # same record) drives only the recordings that aren't complete. Empty on a
            # fresh run, where every recording is pending.
            per_recording=record.get("per_recording") or {},
        ).run()
    except KeyboardInterrupt:
        _mark_terminal(experiment_root, run_id, "cancelled", "interrupted (SIGINT)")
        return 1
    except Exception as exc:  # noqa: BLE001 — backstop; never leave the run "running"
        if not lost.is_set():
            _mark_terminal(
                experiment_root,
                run_id,
                "failed",
                f"coordinator error: {type(exc).__name__}: {exc}",
            )
            return 1
    if lost.is_set():
        _end_taken_over(experiment_root, run_id)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
