"""The combination test, action **cancel one piece**: what is left on disk for every
step, in every state, when the piece is cancelled (``DESIGN_PLAN.md`` §6 *The job
queue*, *The tests*, **The combination test**; 24 cases).

**The class: a cancel that depends on where the piece is.** A piece that waits has no
process, one that is starting has a grant and no worker, one that runs has a worker,
and one that is finishing has a worker that can no longer be stopped. Each is cancelled
through other code, and a cancel that is right for three of them leaves the fourth
running, or leaves its record saying something its files do not. So every step is
cancelled in every state, and each case reads every file the cancel should have left
right.

The row of the design text's table of outcomes:

| waiting | starting | running | finishing |
|---|---|---|---|
| ``cancelled``, never starts | the worker is never started, or is cancelled at once | cancelled (``partial`` only for a runner that resumes); the others go on | its terminal status stands |

**The action** is ``Queue.cancel``: of one recording, ``recording_000``, for a run over
recordings (``Queue.cancel(entry_id, recording_id=...)``), whose other recording must
go on and complete; of the whole entry for a single job, which is one piece.

**How a finishing piece is cancelled.** The stand-in waits at its ``finishing`` point,
where it has written everything and can no longer be stopped. The cancel is sent, and
the point is removed once the cancel's marker is in the job's folder: the runner then
returns, and the worker writes its own terminal status. "Its terminal status stands"
is read as: that status, the worker's own, is what every record says afterwards, and
the cancel does not replace it with its own ``cancelled by user``.

**What a change selects this file through** (``tests/impact.py`` reads a test file for the
modules it names, and this one reaches them only through the harness):
``detail.executor.scheduler``, ``detail.executor.coordinator``,
``detail.executor.worker``, ``detail.executor.queue_link``, ``detail.executor.local``,
``detail.storage.queue_store`` and ``detail.api.queue``.

The harness is ``tests/queue_combinations.py``. Runs alone in about 25 s on the
computer it was written on (32 cores), measured with ``--durations``.
"""

from __future__ import annotations

import pytest

from tests import queue_combinations as qc

_MOMENTS = ("held", "cancelled", "end")


def _piece_has_ended(case: qc.Case, look: qc.Look) -> bool:
    """The piece under test has ended in the queue's file, or its entry has left."""
    entry = look.entry(case)
    if entry is None:
        return True
    pieces = {piece["key"]: piece for piece in entry["steps"][0]["pieces"]}
    return pieces[case.key]["state"] in ("done", "cancelled")


def play(scene: qc.Scene) -> dict[tuple[str, str], qc.Case]:
    """Hold every step in every state, cancel each case's piece, let the rest go on,
    and keep what each case left at ``held``, ``cancelled`` and ``end``."""
    cases = {
        (step, state): scene.case(step, state)
        for step in qc.STEPS
        for state in qc.STATES
    }
    scene.hold()
    scene.notes["swept while held"] = scene.surface.call("sweep")
    scene.notes["copies while held"] = scene.copy_keys()

    def cancel(case: qc.Case) -> dict:
        kwargs = {"recording_id": case.key} if case.per_recording else {}
        return {"method": "cancel", "args": [case.entry_id], "kwargs": kwargs}

    finishing = [case for case in cases.values() if case.state == "finishing"]

    def let_the_finishing_return() -> None:
        # A runner that has returned cannot be stopped: once the cancel has reached
        # its job, the stand-in returns.
        for case in finishing:
            if case.problem is None and case.cancel_marked():
                case.let_go("finishing", case.key)

    # No slot a cancelled piece frees is given to a piece that waits for one: the
    # others are seen to wait until they are let go below.
    scene.set_cpu_slots(1)
    scene.tell_each(cases.values(), "queue", cancel, let_the_finishing_return)
    # A starting piece's check, or its worker's start, goes on only now: after the
    # cancel.
    for case in cases.values():
        case.let_go("starting")
    scene.wait(
        {case: _piece_has_ended for case in cases.values()},
        "end its cancelled piece",
        timeout=10.0,
        required=False,
    )
    scene.read_all("cancelled")
    # The others go on.
    scene.set_cpu_slots(qc.MAX_CPU_SLOTS)
    for case in cases.values():
        case.unblock()
        case.let_go()
    scene.settle()
    return cases


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    with qc.Scene(tmp_path_factory.mktemp("cancel_one_piece")) as made:
        made.notes["cases"] = play(made)
        made.end_and_sweep()
        yield made


_CASES = [(step, state) for step in qc.STEPS for state in qc.STATES]


@pytest.mark.parametrize("step, state", _CASES, ids=["-".join(c) for c in _CASES])
def test_cancel_one_piece(scene, step, state):
    case = scene.notes["cases"][step, state]
    case.check()
    assert set(_MOMENTS) <= set(case.at), f"{case.name}: no reading at {_MOMENTS}"
    _the_cancelled_piece_ends_as_its_state_says(case)
    _the_queue_ends_the_piece_and_frees_what_it_had(case)
    _the_others_go_on(case)
    _outputs_are_there_only_for_what_completed(case)


def test_the_copy_of_the_code_is_kept_until_nothing_names_it(scene):
    # One copy for the file's cases. Kept while their entries were unfinished: the
    # sweep made with every case held removed nothing. Removed by the sweep after the
    # last entry had left and the last process had ended.
    assert scene.notes["swept while held"] == []
    qc.assert_copy_went_last(scene, scene.notes["copies while held"])


def _cancelled_as(case: qc.Case) -> str:
    """What a run whose runner returned after a cancel is recorded as, by the real
    registration: a processing module says ``cancelled`` unless it resumes
    (``RunnerSpec.cancel_status``); a single job says nothing and is ``partial``, as
    before the queue. Readers go by that: a search that was cancelled is ``partial``
    and cannot be finalized, where one recorded ``cancelled`` could."""
    return case.said["cancel_status"] or "partial"


def _recorded_status(case: qc.Case, reading: qc.Reading) -> str | None:
    """What the run's record says of the piece under test, and, for a recording, what
    the recording's own list says of its last run: they must agree."""
    if not case.per_recording:
        return reading.record["status"]
    said = (reading.per_recording(case.key) or {}).get("status")
    listed = reading.recordings[case.key]
    if listed:
        assert listed[-1]["status"] == said, (listed, said)
    return said


def _said(case: qc.Case, reading: qc.Reading):
    return reading.per_recording(case.key) if case.per_recording else reading.record


def _the_cancelled_piece_ends_as_its_state_says(case: qc.Case) -> None:
    end = case.at["end"]
    jobs = end.jobs_of(case.key)
    if case.state == "waiting":
        # Cancelled, and never started: no worker, no job of a recording at all.
        assert all(job.told == [] and job.outputs == [] for job in jobs), jobs
        if case.per_recording:
            assert end.per_recording(case.key) == {
                "run_id": None,
                "status": "cancelled",
                "error": qc.CANCELLED_BEFORE_START,
            }
            assert jobs == [] and end.recordings[case.key] == []
        else:
            (job,) = jobs
            assert (job.status, job.pid) == ("cancelled", None), job
            assert end.record["status"] == "cancelled"
    elif case.state == "starting":
        # The worker is never started, or is cancelled at once: nothing of the piece
        # completes, and it ends cancelled.
        assert _recorded_status(case, end) == "cancelled", _said(case, end)
        assert all(job.status == "cancelled" for job in jobs), jobs
        assert all(job.told == [] and job.outputs == [] for job in jobs), jobs
    elif case.state == "running":
        (job,) = jobs
        assert job.status == _cancelled_as(case), job
        assert _recorded_status(case, end) == job.status, _said(case, end)
        assert job.outputs == [] and len(job.told) == 1, job
        qc.assert_job_ran_on_what_it_was_given(case, job)
    else:
        # Its terminal status stands: the worker's own, which every record repeats.
        (job,) = jobs
        assert job.status in ("complete", _cancelled_as(case)), job
        assert job.error != qc.CANCELLED_BY_USER, job
        assert _recorded_status(case, end) == job.status, _said(case, end)
        assert job.outputs == sorted(case.said["parts"]), job
        qc.assert_job_ran_on_what_it_was_given(case, job)


def _the_queue_ends_the_piece_and_frees_what_it_had(case: qc.Case) -> None:
    held, cancelled = case.at["held"], case.at["cancelled"]
    if case.per_recording:
        # The entry stays for its other recording, with the cancelled piece ended.
        piece = cancelled.piece(case.key)
        assert piece is not None, "the entry left with a recording still to run"
        assert piece["state"] == ("cancelled" if case.state == "waiting" else "done")
        if case.state != "finishing":
            assert piece["status"] == "cancelled", piece
        # The GPU it had is no longer the piece's.
        assert not set(held.piece(case.key)["gpus"]) & set(cancelled.gpus_taken)
    else:
        # A single job is one piece: its entry leaves the queue with it. (While it
        # waited, its GPU was its blocker's, which still has it.)
        assert cancelled.entry is None
        if case.state != "waiting":
            assert cancelled.gpus_taken == []
    qc.assert_nothing_left(case, case.at["end"])


def _the_others_go_on(case: qc.Case) -> None:
    held, cancelled, end = (case.at[moment] for moment in _MOMENTS)
    if not case.per_recording:
        return  # a single job is one piece: there is no other
    for other in case.others:
        # Still where it was when the piece beside it was cancelled, then complete.
        assert cancelled.piece(other)["state"] == held.piece(other)["state"]
    qc.assert_pieces_complete(case, end, case.others)
    assert end.record["status"] == qc.rolled_up(end)


def _outputs_are_there_only_for_what_completed(case: qc.Case) -> None:
    for job in case.at["end"].jobs:
        if case.state == "finishing" and job.key == case.key:
            continue  # it had written everything before the cancel reached it
        expected = sorted(case.said["parts"]) if job.status == "complete" else []
        assert job.outputs == expected, job
