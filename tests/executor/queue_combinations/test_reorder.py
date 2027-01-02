"""The combination test, action **reorder**: what is left on disk for every step, in
every state, when its entry is moved in the queue (``DESIGN_PLAN.md`` §6 *The job
queue*, *The tests*, **The combination test**; 24 cases).

**The class: an order that is shown and not followed, or followed too far.** A move
changes which entry is given the next free GPU or slot, and nothing else. An order
that only the listing follows is a screen that lies about what runs next; a move that
touched what had already been given would take a GPU from under a worker. So every
step is moved in every state: a run that waits must then be given what comes free
before the run it was moved ahead of, and a run that was given something must not
notice.

The row of the design text's table of outcomes:

| waiting | starting | running | finishing |
|---|---|---|---|
| the next GPU follows the new order | no effect | no effect on running pieces | none |

**The action**, for three steps at a time, is ``Queue.move(entry_id, to=1)``, for each case in turn: the case that
was moved last is first.

**How "the next GPU follows the new order" is seen.** Each waiting case has a rival: a
second run of the same step, added before it, that wants the same GPUs behind the
same blocker, or, for a step that needs no GPU, waits for a slot like it. The case is
moved ahead of its rival.

- *A step that uses a GPU.* The blocker ends. The GPUs go to the case, which is held
  running, while its rival still waits (the reading ``given``).
- *A step that needs no GPU.* The slots are one pool for the whole queue, so they are
  given one at a time: after each, the pieces that have started are the first pieces
  of the queue's order, and no other.

**What a change selects this file through** (``tests/impact.py`` reads a test file for the
modules it names, and this one reaches them only through the harness):
``detail.executor.scheduler``, ``detail.executor.coordinator``,
``detail.executor.worker``, ``detail.executor.queue_link``, ``detail.executor.local``,
``detail.storage.queue_store`` and ``detail.api.queue``.

The harness is ``tests/queue_combinations.py``. Runs alone in about 34 s on the
computer it was written on (32 cores), measured with ``--durations``.
"""

from __future__ import annotations

import pytest

from tests import queue_combinations as qc

_MOMENTS = ("held", "moved", "given", "end")
#: For the waits in which many runs start at once. On a busy Windows computer they took
#: more than the usual wait; the scene's own budget still ends one that hangs.
_LONG_WAIT_S = qc.SCENE_BUDGET_S


def _held_once_it_runs(case: qc.Case) -> qc.Case:
    """A waiting case whose every piece waits at ``running`` once it is given
    something, so that what it was given stays taken while the test looks."""
    case.points = {key: ["running"] for key in case.keys}
    return case


def _has_started(case: qc.Case, key: str) -> bool:
    return case.reached("running", key) is not None


def _all_started(case: qc.Case, _look: qc.Look) -> bool:
    return all(_has_started(case, key) for key in case.keys)


def play(scene: qc.Scene, steps: tuple[str, ...]) -> dict[tuple[str, str], qc.Case]:
    """Hold each of ``steps`` in every state, each waiting one behind a rival; move every
    case to the front; free what the waiting ones wait for; and keep what each case
    left at each of those moments."""
    rivals = {
        step: _held_once_it_runs(
            scene.case(step, "waiting", name=f"{step}-waiting-rival")
        )
        for step in steps
    }
    cases = {}
    for step in steps:
        for state in qc.STATES:
            if state == "waiting":
                case = scene.case(step, state, gpus_of=rivals[step])
                cases[step, state] = _held_once_it_runs(case)
            else:
                cases[step, state] = scene.case(step, state)
    scene.notes["rivals"] = rivals
    scene.hold()
    scene.notes["swept while held"] = scene.surface.call("sweep")
    scene.notes["copies while held"] = scene.copy_keys()
    scene.notes["order held"] = [entry["id"] for entry in scene.queue()["entries"]]

    # One at a time, so that the order they end in is known: the last one first.
    for case in cases.values():
        if case.problem is None:
            scene.tell_each(
                [case],
                "queue",
                lambda each: {
                    "method": "move",
                    "args": [each.entry_id],
                    "kwargs": {"to": 1},
                },
            )
    scene.notes["order moved"] = [entry["id"] for entry in scene.queue()["entries"]]
    scene.read_all("moved")

    waiting = [cases[step, "waiting"] for step in steps]
    on_a_gpu = [case for case in waiting if case.problem is None and case.uses_a_gpu]
    for_a_slot = [
        case
        for case in [*waiting, *rivals.values()]
        if case.problem is None and not case.uses_a_gpu
    ]

    # A GPU: the blocker ends, and the GPUs go to the run that is now ahead.
    for case in on_a_gpu:
        case.unblock()
    scene.wait(
        {case: _all_started for case in on_a_gpu},
        "be given its GPUs",
        timeout=_LONG_WAIT_S,
    )

    # A slot: one at a time, to the first piece of the queue's order that waits.
    by_entry = {case.entry_id: case for case in for_a_slot}
    in_order = [
        by_entry[entry_id]
        for entry_id in scene.notes["order moved"]
        if entry_id in by_entry
    ]
    pieces = [(case, key) for case in in_order for key in case.keys]
    scene.notes["slot order"] = [(case.name, key) for case, key in pieces]
    # What has started is read when the piece that should be given the slot has
    # started: a slot that went to another piece leaves this one waiting, and a piece
    # that started out of turn is in a later reading, one too many.
    given = scene.notes["slots given"] = []
    for case, key in pieces:
        scene.set_cpu_slots(scene.cpu_slots + 1)
        scene.wait(
            {case: lambda c, _look, key=key: _has_started(c, key)},
            f"be given a slot for {key}",
            timeout=_LONG_WAIT_S,
        )
        given.append([(c.name, k) for c, k in pieces if _has_started(c, k)])
    scene.wait_for_a_tick()
    scene.read_all("given")

    # Everything goes on to its end.
    scene.set_cpu_slots(qc.MAX_CPU_SLOTS)
    for case in scene.cases:
        case.unblock()
        case.let_go()
    scene.settle()
    return cases


@pytest.fixture(scope="module")
def played(tmp_path_factory):
    return qc.played_once(tmp_path_factory, "reorder", play)


_CASES = [
    pytest.param(steps, step, state, id=f"{step}-{state}")
    for steps in qc.STEPS_IN_TWO
    for step in steps
    for state in qc.STATES
]
_each_scene = pytest.mark.parametrize("steps", qc.STEPS_IN_TWO, ids="-".join)


@pytest.mark.parametrize("steps, step, state", _CASES)
def test_reorder(played, steps, step, state):
    scene = played(steps)
    case = scene.notes["cases"][step, state]
    case.check()
    assert set(_MOMENTS) <= set(case.at), f"{case.name}: no reading at {_MOMENTS}"
    _a_move_changes_nothing_of_the_run(case)
    if case.state == "waiting":
        rival = scene.notes["rivals"][step]
        rival.check()
        _it_was_behind_its_rival_and_is_now_ahead(scene, case, rival)
        if case.uses_a_gpu:
            _the_gpus_went_to_it_and_not_to_its_rival(case, rival)
        qc.assert_run_complete(rival, rival.at["end"])
    qc.assert_run_complete(case, case.at["end"])
    for key in case.keys:
        (job,) = case.at["end"].jobs_of(key)
        assert [row["restarted"] for row in job.told] == [False], job
    qc.assert_nothing_left(case, case.at["end"])


@_each_scene
def test_every_case_was_moved_to_the_front_in_turn(played, steps):
    """The order the queue lists: the case moved last is first, and what was not
    moved (the blockers and the rivals) keeps its order behind them."""
    scene = played(steps)
    cases = list(scene.notes["cases"].values())
    for case in cases:
        case.check()
    moved = [case.entry_id for case in reversed(cases)]
    held, after = scene.notes["order held"], scene.notes["order moved"]
    assert after[: len(moved)] == moved
    assert after[len(moved) :] == [each for each in held if each not in moved]
    assert sorted(after) == sorted(held)


@_each_scene
def test_each_free_slot_goes_to_the_first_piece_of_the_new_order(played, steps):
    """The runs that need no GPU, the waiting cases and their rivals: slot by slot,
    the pieces that have started are the first of the queue's order, and no other."""
    scene = played(steps)
    for case in [*scene.notes["cases"].values(), *scene.notes["rivals"].values()]:
        case.check()
    order, given = scene.notes["slot order"], scene.notes["slots given"]
    assert order, "no step of this file waits for a slot: nothing was tested here"
    assert given == [order[: n + 1] for n in range(len(order))]
    # And in that order a case comes before the rival it was moved ahead of.
    names = [name for name, _key in order]
    for step, rival in scene.notes["rivals"].items():
        case = scene.notes["cases"][step, "waiting"]
        if not case.uses_a_gpu:
            assert names.index(case.name) < names.index(rival.name), names


@_each_scene
def test_the_copy_of_the_code_is_kept_until_nothing_names_it(played, steps):
    scene = played(steps)
    assert scene.notes["swept while held"] == []
    qc.assert_copy_went_last(scene, scene.notes["copies while held"])


def _a_move_changes_nothing_of_the_run(case: qc.Case) -> None:
    """Whatever its state: its pieces, its files and its processes are as they were
    held. A running piece is untouched, and so is one that was only given its GPU."""
    held, moved = case.at["held"], case.at["moved"]
    assert moved.entry is not None, f"{case.name}: its entry left at the move"
    assert moved.entry["steps"] == held.entry["steps"]
    assert moved.record == held.record and moved.records == held.records
    assert moved.recordings == held.recordings and moved.jobs == held.jobs
    assert moved.alive == held.alive and moved.gpus_taken == held.gpus_taken


def _it_was_behind_its_rival_and_is_now_ahead(
    scene: qc.Scene, case: qc.Case, rival: qc.Case
) -> None:
    held, moved = scene.notes["order held"], scene.notes["order moved"]
    if case.uses_a_gpu:
        # Added behind it. (Runs that wait for a slot are added together, in no order.)
        assert held.index(rival.entry_id) < held.index(case.entry_id)
    assert moved.index(case.entry_id) < moved.index(rival.entry_id)


def _the_gpus_went_to_it_and_not_to_its_rival(case: qc.Case, rival: qc.Case) -> None:
    given, theirs = case.at["given"], rival.at["given"]
    assert given.entry is not None, f"{case.name}: it left before it was looked at"
    had = sorted(
        gpu for piece in given.entry["steps"][0]["pieces"] for gpu in piece["gpus"]
    )
    assert had and set(had) <= set(case.gpus), (had, case.gpus)
    for key in case.keys:
        assert given.piece(key)["state"] in ("starting", "running"), given.piece(key)
    # The run it was moved ahead of wants the same GPUs, and still waits for them.
    assert theirs.entry is not None
    for key in rival.keys:
        piece = theirs.piece(key)
        assert piece["state"] == "waiting" and piece["gpus"] == [], piece
    assert all(job.told == [] for job in theirs.jobs), theirs.jobs
