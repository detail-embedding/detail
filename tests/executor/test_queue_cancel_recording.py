"""``Queue.cancel(entry_id, recording_id=...)`` with a real scheduler: one recording of a
run is cancelled, and the run goes on (``DESIGN_PLAN.md`` §6 *Managing the queue*,
Cancel one recording; §15 *The job queue in the API, the CLI and the app*).

**The class: a cancel of one piece that reaches the whole run, or none of it.** One
recording of a processing run is cancelled through two paths, by where it is: a waiting
one in the queue's file, by the scheduler; a running one by stopping its worker. Both
leave the run's coordinator alive with other recordings to do. A cancel that took the
run's cancel path would end the others too; one that only marked the queue's file would
leave a running worker on the GPU the next recording waits for.
``tests/api/test_queue.py`` holds the same call against hand-written queue files; here
the scheduler, the coordinator and the workers are real, so what is asserted is what the
four processes leave between them.

One run of the stand-in detection over three recordings, on one GPU: the first runs,
the other two wait. The second is cancelled while it waits, then the first while it
runs, and the third must be given the GPU and complete.

The run is a stand-in's (``tests/queue_combination_jobs.py``), on the harness of the
combination test (``tests/queue_combinations.py``), which also covers this cancel for
every step and state (``tests/executor/queue_combinations/test_cancel.py``).
"""

from __future__ import annotations

from tests import code_stand_in
from tests import queue_combinations as qc


def _cancel(scene: qc.Scene, case: qc.Case, recording_id: str) -> None:
    scene.surface.call(
        "queue",
        method="cancel",
        args=[case.entry_id],
        kwargs={"recording_id": recording_id},
    )


def test_cancelling_one_recording_ends_it_and_the_others_go_on(tmp_path):
    with qc.Scene(tmp_path) as scene:
        case = scene.case("detection", "running", recordings=3, others_wait=True)
        scene.hold()
        case.check()
        running, waiting, last = case.recordings
        held = case.at["held"]
        # The pid the queue has: the launcher's where the Python of a virtual
        # environment is one (uv's on Windows), as every reading's `alive` lists it.
        worker = held.piece(running)["pid"]
        assert code_stand_in.is_process(held.job_of(running).pid, started=worker)
        (gpu,) = held.piece(running)["gpus"]

        # --- a waiting recording: cancelled in the queue, and never started ------- #
        _cancel(scene, case, waiting)

        def recorded(case: qc.Case, look: qc.Look) -> bool:
            # Its run's coordinator writes it down when it next reads the queue.
            return waiting in (case.read().record.get("per_recording") or {})

        scene.wait({case: recorded}, "record the cancelled recording")
        case.check()
        first = case.read()
        piece = first.piece(waiting)
        assert (piece["state"], piece["status"]) == ("cancelled", "cancelled"), piece
        assert first.per_recording(waiting) == {
            "run_id": None,
            "status": "cancelled",
            "error": qc.CANCELLED_BEFORE_START,
        }
        # The run goes on as it was: the first still runs, in the same worker, and
        # the last still waits for the GPU.
        assert first.piece(running)["state"] == "running"
        assert first.alive["worker"] == [worker] and "coordinator" in first.alive
        assert first.piece(last)["state"] == "waiting"
        assert first.record["status"] == "running"

        # --- a running recording: stopped ------------------------------------------ #
        _cancel(scene, case, running)
        second = case.read()
        assert worker not in second.alive.get("worker", []), second.alive
        job = second.job_of(running)
        assert (job.status, job.outputs) == ("cancelled", []), job
        assert second.recordings[running][-1]["status"] == "cancelled"
        # The entry is still there for the last recording, with its coordinator.
        assert second.entry is not None and "coordinator" in second.alive

        # --- and the others go on -------------------------------------------------- #
        scene.settle([case])
        case.check()
        end = case.at["end"]
        assert end.per_recording(running)["status"] == "cancelled"
        assert end.per_recording(running)["run_id"] == "cdet_01"
        assert end.per_recording(waiting) == first.per_recording(waiting)
        assert end.jobs_of(waiting) == [] and end.recordings[waiting] == []
        qc.assert_pieces_complete(case, end, [last])
        # It ran on the GPU the cancelled recording had: the run may use only that.
        assert end.job_of(last).gpus == [gpu]
        # One recording of three completed: the run did not, and nobody cancelled it.
        assert end.record["status"] == qc.rolled_up(end) == "failed"
        qc.assert_outputs_only_where_complete(case, end)
        qc.assert_nothing_left(case, end)
