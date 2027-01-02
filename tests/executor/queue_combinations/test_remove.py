"""The combination test, action **remove**: what is left on disk for every step, in
every state, when its entry is removed from the queue (``DESIGN_PLAN.md`` §6 *The job
queue*, *The tests*, **The combination test**; 24 cases).

**The class: a remove that deletes what has run, or leaves what has not.** Remove
from queue is the one action that deletes a run's record, so it is allowed only for a
run nothing of which ever started, and it must then leave nothing: an entry gone with
its record left behind is a ``pending`` run no queue lists, and a record deleted under
a worker that had started is a job writing into a folder nobody knows. So every step
is removed in every state, and each case reads what is left.

The row of the design text's table of outcomes:

| waiting | starting | running | finishing |
|---|---|---|---|
| the entry gone; a record the launch created deleted | refused | refused | refused |

**The action** is ``Queue.remove(entry_id)``, sent for every case at once. Each case's
record was created by its launch (the surface's ``add``), so a waiting case's record is
deleted. Removing the entry of a retry or a resume, which puts a record back instead,
is ``tests/api/test_queue_actions.py``'s.

**What "refused" leaves.** The refusal is the scheduler's *Started* sentence, also for
a piece that is ``starting`` (given its GPU, its worker not started): it has left
``waiting``. Nothing changes: the entry, the run's record, each recording's list and
every ``job.json`` read the same before and after, and the run then goes on to its
end, complete.

**What a change selects this file through** (``tests/impact.py`` reads a test file for the
modules it names, and this one reaches them only through the harness):
``detail.executor.scheduler``, ``detail.executor.coordinator``,
``detail.executor.worker``, ``detail.executor.queue_link``, ``detail.executor.local``,
``detail.storage.queue_store`` and ``detail.api.queue``.

The harness is ``tests/queue_combinations.py``. Runs alone in about 16 s on the
computer it was written on (32 cores), measured with ``--durations``.
"""

from __future__ import annotations

import pytest

from tests import queue_combinations as qc

_MOMENTS = ("held", "removed", "end")


def play(scene: qc.Scene) -> dict[tuple[str, str], qc.Case]:
    """Hold every step in every state, remove each case's entry, let everything go
    on, and keep what each case left at ``held``, ``removed`` and ``end``."""
    cases = {
        (step, state): scene.case(step, state)
        for step in qc.STEPS
        for state in qc.STATES
    }
    scene.hold()
    scene.notes["swept while held"] = scene.surface.call("sweep")
    scene.notes["copies while held"] = scene.copy_keys()

    refused: dict[qc.Case, str] = {}
    scene.tell_each(
        cases.values(),
        "queue",
        lambda case: {"method": "remove", "args": [case.entry_id]},
        refused=refused,
    )
    scene.notes["refused"] = refused
    scene.wait_for_a_tick()
    scene.read_all("removed")

    # Everything that was not removed goes on, and the blockers end.
    scene.set_cpu_slots(qc.MAX_CPU_SLOTS)
    scene.let_slot_holder_go()
    for case in cases.values():
        case.unblock()
        case.let_go()
    scene.settle()
    return cases


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    with qc.Scene(tmp_path_factory.mktemp("remove")) as made:
        made.notes["cases"] = play(made)
        made.end_and_sweep()
        yield made


_CASES = [(step, state) for step in qc.STEPS for state in qc.STATES]


@pytest.mark.parametrize("step, state", _CASES, ids=["-".join(c) for c in _CASES])
def test_remove(scene, step, state):
    case = scene.notes["cases"][step, state]
    case.check()
    assert set(_MOMENTS) <= set(case.at), f"{case.name}: no reading at {_MOMENTS}"
    if case.state == "waiting":
        _the_entry_and_the_launchs_record_are_gone(scene, case)
    else:
        _it_is_refused_and_nothing_changes(scene, case)
        _the_run_goes_on_to_its_end(case)
    qc.assert_nothing_left(case, case.at["end"])


def test_the_copy_of_the_code_is_kept_until_nothing_names_it(scene):
    assert scene.notes["swept while held"] == []
    qc.assert_copy_went_last(scene, scene.notes["copies while held"])


def _the_entry_and_the_launchs_record_are_gone(scene: qc.Scene, case: qc.Case) -> None:
    held = case.at["held"]
    assert case not in scene.notes["refused"], scene.notes["refused"].get(case)
    # It was there, as its launch left it: a record, and nothing started.
    assert held.entry is not None and held.record is not None
    assert held.record["status"] == "pending", held.record
    assert all(job.told == [] for job in held.jobs), held.jobs
    for moment in ("removed", "end"):
        left = case.at[moment]
        assert left.entry is None, f"{case.name}: still in the queue at {moment}"
        assert left.record is None and left.records == {}, (moment, left.records)
        # Nothing of the run is on disk: no job, no entry in a recording's list.
        assert left.jobs == [], (moment, left.jobs)
        assert all(runs == [] for runs in left.recordings.values()), left.recordings
    # The folder of the record its launch created is gone with it.
    assert not (case.experiment / case.run_dir).exists()


def _it_is_refused_and_nothing_changes(scene: qc.Scene, case: qc.Case) -> None:
    held, removed = case.at["held"], case.at["removed"]
    said = scene.notes["refused"].get(case, "it was not refused")
    label = held.entry["label"]
    assert said.splitlines()[0].endswith(
        f"{label} has started, so it cannot be removed. Cancel it instead."
    ), said
    assert "QueueRefusedError" in said, said
    # Still held where it was: the queue's entry and every file read as before.
    assert removed.entry == held.entry
    assert removed.record == held.record and removed.records == held.records
    assert removed.recordings == held.recordings
    assert removed.jobs == held.jobs
    assert removed.alive == held.alive and removed.gpus_taken == held.gpus_taken


def _the_run_goes_on_to_its_end(case: qc.Case) -> None:
    qc.assert_run_complete(case, case.at["end"])
    for key in case.keys:
        (job,) = case.at["end"].jobs_of(key)
        assert [row["restarted"] for row in job.told] == [False], job
