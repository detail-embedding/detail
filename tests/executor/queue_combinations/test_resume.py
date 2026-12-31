"""The combination test, action **resume**: what is left on disk for every step that
waits, paused, when it is resumed (``DESIGN_PLAN.md`` §6 *The job queue*, *The tests*,
**The combination test**; 6 cases).

**A resume applies only to a waiting piece**, so the three other states are not cases:
a piece that is starting, running or finishing was given what it has, and a pause does
not take it back (``test_pause.py``). What a resume does to a run a restart cut off is
``test_cut_off.py``'s.

**The class: a run that a pause leaves behind.** A run paused by itself is given
nothing while what it waited for comes free. Resumed, it must be where it was: a
resume that put it at the end of the queue, or left it marked paused, would be a run
that starts late or never, with nothing on any screen saying why.

The cell of the design text's table: **starts in order**.

**The action.** Each run is paused by itself while it waits (``Queue.pause_entry``).
Then its blocker ends and there is a slot for every piece, for a whole tick: the run
is given nothing (the reading ``paused``). The queue is then paused by the user, so
that the order can be read once each run is resumed (``Queue.resume_entry``, the
reading ``resumed``), the one nearest the front first: the same order the runs had
before they were paused.
``Queue.resume()`` ends the user's pause, and each run starts and completes.

**What a change selects this file through** (``tests/impact.py`` reads a test file for the
modules it names, and this one reaches them only through the harness):
``detail.executor.scheduler``, ``detail.executor.coordinator``,
``detail.executor.worker``, ``detail.executor.queue_link``, ``detail.executor.local``,
``detail.storage.queue_store`` and ``detail.api.queue``.

The harness is ``tests/queue_combinations.py``. Runs alone in about 12 s on the
computer it was written on (32 cores), measured with ``--durations``.
"""

from __future__ import annotations

import pytest

from tests import queue_combinations as qc

_MOMENTS = ("held", "paused", "resumed", "end")


def _order(scene: qc.Scene, cases: dict[str, qc.Case]) -> list[str]:
    """The steps of the cases, in the order their entries have in the queue."""
    by_entry = {case.entry_id: step for step, case in cases.items()}
    listed = [entry["id"] for entry in scene.queue()["entries"]]
    return [by_entry[entry_id] for entry_id in listed if entry_id in by_entry]


def play(scene: qc.Scene) -> dict[str, qc.Case]:
    """Hold every step waiting, pause each run, free what it waited for, resume each,
    and keep what each case left at each of those moments."""
    cases = {
        step: scene.case(step, "waiting", name=f"{step}-waiting-resume")
        for step in qc.STEPS
    }
    scene.hold()
    scene.notes["order held"] = _order(scene, cases)
    by_method = lambda method: (  # noqa: E731
        lambda case: {"method": method, "args": [case.entry_id]}
    )
    scene.tell_each(cases.values(), "queue", by_method("pause_entry"))

    # What each waited for comes free, and it is given nothing.
    scene.set_cpu_slots(qc.MAX_CPU_SLOTS)
    scene.let_slot_holder_go()
    for case in cases.values():
        case.unblock()
    scene.wait(
        {case: scene.what_it_waited_for_is_free for case in cases.values()},
        "see what it waited for come free",
    )
    scene.wait_for_a_tick()
    scene.read_all("paused")

    # Resumed one at a time, the one nearest the front first, in a queue the user
    # paused: the order can be read before anything is given.
    scene.surface.call("queue", method="pause")
    for step in scene.notes["order held"]:
        if cases[step].problem is None:
            scene.tell_each([cases[step]], "queue", by_method("resume_entry"))
    scene.notes["order resumed"] = _order(scene, cases)
    scene.read_all("resumed")

    scene.surface.call("queue", method="resume")
    scene.settle()
    return cases


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    with qc.Scene(tmp_path_factory.mktemp("resume")) as made:
        made.notes["cases"] = play(made)
        made.end_and_sweep()
        yield made


@pytest.mark.parametrize("step", qc.STEPS)
def test_resume(scene, step):
    case = scene.notes["cases"][step]
    case.check()
    assert set(_MOMENTS) <= set(case.at), f"{case.name}: no reading at {_MOMENTS}"
    paused, resumed, end = (case.at[moment] for moment in _MOMENTS[1:])

    # Paused by itself: everything it waited for is free, and it was given nothing.
    qc.assert_nothing_started(case, paused)
    entry = paused.entry
    assert (entry["paused"], entry["paused_reason"]) == (True, "user"), entry
    assert entry["state"] == "paused", entry
    assert entry["waiting_for"] == {"code": "paused", "text": "paused"}, entry
    assert paused.gpus_taken == [] and set(paused.gpu_use.values()) == {"free"}

    # Resumed: no longer paused, and still given nothing, since the queue is.
    qc.assert_nothing_started(case, resumed)
    entry = resumed.entry
    assert (entry["paused"], entry["paused_reason"]) == (False, None), entry
    assert entry["waiting_for"]["code"] == "queue_paused", entry

    # And it starts, once, and completes.
    qc.assert_run_complete(case, end)
    for key in case.keys:
        (job,) = end.jobs_of(key)
        assert [row["restarted"] for row in job.told] == [False], job
    qc.assert_nothing_left(case, end)


def test_a_resumed_run_takes_its_place_again(scene):
    """In order: each run is where it was before it was paused. A resume moves only a
    run a restart cut off: put first one by one, as those are, these would have ended
    in the opposite order."""
    for case in scene.notes["cases"].values():
        case.check()
    assert sorted(scene.notes["order held"]) == sorted(qc.STEPS)
    assert scene.notes["order resumed"] == scene.notes["order held"]
    assert scene.notes["order held"] != list(reversed(scene.notes["order held"]))
