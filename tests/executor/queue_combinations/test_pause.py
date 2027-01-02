"""The combination test, action **pause**: what is left on disk for every step, in
every state, when the queue is paused (``DESIGN_PLAN.md`` §6 *The job queue*, *The
tests*, **The combination test**; 24 cases).

**The class: a pause that stops too much, or too little.** Pausing the queue means
that nothing more is given, and nothing else. A pause that reached a running job would
freeze work midway; one that took back what a piece had already been given would leave
a coordinator about to start a worker on a GPU it no longer has; and one that let the
next free GPU go to a waiting run would not be a pause. Each is right for some states
and wrong for another, so every step is paused in every state.

The row of the design text's table of outcomes:

| waiting | starting | running | finishing |
|---|---|---|---|
| stays waiting; starts after the resume, in order | keeps what it was given; runs | runs to the end | finishes |

**The action** is ``Queue.pause()``, once, for the whole queue. Then everything that
holds a case where it is, is let go, and the blockers end: every GPU and every slot a
waiting run wanted is free for a whole tick of the scheduler, and it is given nothing
(the reading ``let go``). ``Queue.resume()`` follows, and what waited runs. One run
paused by itself (``Queue.pause_entry``) is ``test_resume.py``'s.

**What a change selects this file through** (``tests/impact.py`` reads a test file for the
modules it names, and this one reaches them only through the harness):
``detail.executor.scheduler``, ``detail.executor.coordinator``,
``detail.executor.worker``, ``detail.executor.queue_link``, ``detail.executor.local``,
``detail.storage.queue_store`` and ``detail.api.queue``.

The harness is ``tests/queue_combinations.py``. Runs alone in about 19 s on the
computer it was written on (32 cores), measured with ``--durations``.
"""

from __future__ import annotations

import pytest

from tests import queue_combinations as qc

_MOMENTS = ("held", "paused", "let go", "end")


def play(scene: qc.Scene) -> dict[tuple[str, str], qc.Case]:
    """Hold every step in every state, pause the queue, let everything go, resume,
    and keep what each case left at each of those moments."""
    cases = {
        (step, state): scene.case(step, state)
        for step in qc.STEPS
        for state in qc.STATES
    }
    scene.hold()
    scene.notes["swept while held"] = scene.surface.call("sweep")
    scene.notes["copies while held"] = scene.copy_keys()

    scene.surface.call("queue", method="pause")
    scene.read_all("paused")
    scene.notes["paused"] = {
        name: scene.queue().get(name) for name in ("paused", "paused_reason")
    }

    # Everything that was given something goes on, and what the waiting runs waited
    # for comes free: the blockers end, and there is a slot for every piece.
    scene.set_cpu_slots(qc.MAX_CPU_SLOTS)
    scene.let_slot_holder_go()
    for case in cases.values():
        case.unblock()
        case.let_go()
    waiting = [case for case in cases.values() if case.state == "waiting"]
    given = [case for case in cases.values() if case.state != "waiting"]
    scene.settle(given, moment=None)
    scene.wait(
        {case: scene.what_it_waited_for_is_free for case in waiting},
        "see what it waited for come free",
    )
    # One whole tick with everything free, and its hand-out in the file.
    scene.wait_for_a_tick()
    scene.read_all("let go")

    scene.surface.call("queue", method="resume")
    scene.settle()
    return cases


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    with qc.Scene(tmp_path_factory.mktemp("pause")) as made:
        made.notes["cases"] = play(made)
        made.end_and_sweep()
        yield made


_CASES = [(step, state) for step in qc.STEPS for state in qc.STATES]


@pytest.mark.parametrize("step, state", _CASES, ids=["-".join(c) for c in _CASES])
def test_pause(scene, step, state):
    case = scene.notes["cases"][step, state]
    case.check()
    assert set(_MOMENTS) <= set(case.at), f"{case.name}: no reading at {_MOMENTS}"
    assert scene.notes["paused"] == {"paused": True, "paused_reason": "user"}
    if case.state == "waiting":
        _it_stays_waiting_with_everything_free(case)
        _it_starts_after_the_resume(case)
    else:
        _it_keeps_what_it_was_given(case)
        _it_runs_to_its_end_while_the_queue_is_paused(case)
    qc.assert_nothing_left(case, case.at["end"])


def test_the_copy_of_the_code_is_kept_until_nothing_names_it(scene):
    assert scene.notes["swept while held"] == []
    qc.assert_copy_went_last(scene, scene.notes["copies while held"])


def _it_stays_waiting_with_everything_free(case: qc.Case) -> None:
    paused, let_go = case.at["paused"], case.at["let go"]
    qc.assert_nothing_started(case, paused)
    qc.assert_nothing_started(case, let_go)
    # Nothing has its GPUs any more, the scheduler reads them as free, and it says
    # why the run still waits.
    assert let_go.gpus_taken == [], let_go.gpus_taken
    assert set(let_go.gpu_use.values()) == {"free"}, let_go.gpu_use
    assert let_go.entry["waiting_for"] == {
        "code": "queue_paused",
        "text": "waiting: the queue is paused",
    }, let_go.entry
    assert let_go.entry["paused"] is False  # the queue is paused, not the run


def _it_starts_after_the_resume(case: qc.Case) -> None:
    end = case.at["end"]
    qc.assert_run_complete(case, end)
    for key in case.keys:
        (job,) = end.jobs_of(key)
        assert [row["restarted"] for row in job.told] == [False], job


def _it_keeps_what_it_was_given(case: qc.Case) -> None:
    held, paused = case.at["held"], case.at["paused"]
    assert paused.entry is not None, f"{case.name}: its entry left at the pause"
    for key in case.keys:
        before, after = held.piece(key), paused.piece(key)
        assert (after["state"], after["gpus"]) == (before["state"], before["gpus"])
        assert after["state"] in ("starting", "running"), after
    # Nothing was stopped: every process that was alive still is.
    assert paused.alive == held.alive
    assert paused.gpus_taken == held.gpus_taken


def _it_runs_to_its_end_while_the_queue_is_paused(case: qc.Case) -> None:
    let_go = case.at["let go"]
    assert let_go.entry is None, f"{case.name}: not ended while the queue was paused"
    qc.assert_run_complete(case, let_go)
    for key in case.keys:
        (job,) = let_go.jobs_of(key)
        assert [row["restarted"] for row in job.told] == [False], job
