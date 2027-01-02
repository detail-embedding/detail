"""The combination test, action **app closed**: what is left on disk for every step, in
every state, when every surface process exits (``DESIGN_PLAN.md`` §6 *The job queue*,
*The tests*, **The combination test**; 24 cases).

**The class: work that needs the process that started it.** Under the queue a run is
started by the scheduler, not by the app, so closing the app must change nothing: what
waits still starts, what runs still ends, and the records are still written. Anything a
run takes from the app alone (a hold on its experiment, a hold on its copy of the code,
a pipe, a parent that reaps it) shows only once the app is gone, and only for the
state the run was in. So the app is closed with every step in every state, and each
case reads what the run left with no surface process alive.

The row of the design text's table of outcomes:

| waiting | starting | running | finishing |
|---|---|---|---|
| starts when a GPU is free | starts | runs | finishes; records written |

**The action.** One surface process stands in for the app: it has every case's
experiment open, as an app has its experiment, and it added every run. It is told to
close, and ends by itself. From then on no process of the test calls Detail: the test
only removes the files the stand-ins wait on and reads what is written. A waiting run
gets its GPU when its blocker is let go, or its slot when another run ends.

**What a change selects this file through** (``tests/impact.py`` reads a test file for the
modules it names, and this one reaches them only through the harness):
``detail.executor.scheduler``, ``detail.executor.coordinator``,
``detail.executor.worker``, ``detail.executor.queue_link``, ``detail.executor.local``,
``detail.storage.queue_store`` and ``detail.api.queue``.

The harness is ``tests/queue_combinations.py``. Runs alone in about 22 s on the
computer it was written on (32 cores), measured with ``--durations``.
"""

from __future__ import annotations

import os
import shutil

import pytest

from detail.core import records
from detail.storage import experiment_lock
from tests import queue_combinations as qc

_MOMENTS = ("held", "closed", "end")

#: The surface keeps each experiment open until it closes, as an app does.
SCENE = {"keep_open": True}


def play(scene: qc.Scene) -> dict[tuple[str, str], qc.Case]:
    """Hold every step in every state, close the app, let everything go on, and keep
    what each case left at ``held``, ``closed`` and ``end``."""
    cases = {
        (step, state): scene.case(step, state)
        for step in qc.STEPS
        for state in qc.STATES
    }
    scene.hold()
    scene.notes["copies while held"] = scene.copy_keys()
    scene.notes["scheduler while held"] = scene.queue()["scheduler"]["pid"]
    scene.close_surface()
    scene.notes["processes while closed"] = sorted(scene.processes())
    scene.read_all("closed")
    for case in cases.values():
        case.unblock()
        case.let_go()
    scene.settle()
    scene.notes["scheduler at the end"] = scene.queue()["scheduler"]["pid"]
    return cases


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    with qc.Scene(tmp_path_factory.mktemp("app_closed"), **SCENE) as made:
        made.notes["cases"] = play(made)
        # Detail is opened again: its sweep finds nothing that names the copy.
        made.end_and_sweep()
        yield made


_CASES = [(step, state) for step in qc.STEPS for state in qc.STATES]


@pytest.mark.parametrize("step, state", _CASES, ids=["-".join(c) for c in _CASES])
def test_app_closed(scene, step, state):
    case = scene.notes["cases"][step, state]
    case.check()
    assert set(_MOMENTS) <= set(case.at), f"{case.name}: no reading at {_MOMENTS}"
    _closing_the_app_changes_nothing(case)
    _the_run_goes_on_to_its_end(case)


def test_one_scheduler_outlives_the_app_and_the_copy_goes_last(scene):
    # With the app closed, the scheduler and the runs' own processes are what is left.
    assert "surface" not in scene.notes["processes while closed"]
    assert "scheduler" in scene.notes["processes while closed"]
    # The scheduler the app's first launch started did all of it: none was started
    # again.
    assert scene.notes["scheduler at the end"] == scene.notes["scheduler while held"]
    # The copy of the code went with the first sweep after the last run had ended.
    qc.assert_copy_went_last(scene, scene.notes["copies while held"])


def _states(reading: qc.Reading) -> dict[str, str]:
    return {p["key"]: p["state"] for p in reading.entry["steps"][0]["pieces"]}


def _closing_the_app_changes_nothing(case: qc.Case) -> None:
    held, closed = case.at["held"], case.at["closed"]
    # The app had the experiment, and let go of it; the scheduler keeps it for the
    # run, with the run's own processes.
    assert "app" in held.holders and "app" not in closed.holders, (held, closed)
    assert "scheduler" in closed.holders and closed.released is False
    assert closed.holders == [kind for kind in held.holders if kind != "app"]
    # Every piece is where it was, done by the processes that were doing it.
    assert closed.entry is not None and _states(closed) == _states(held)
    assert closed.entry["state"] == held.entry["state"]
    assert closed.alive == held.alive
    assert closed.record == held.record and closed.recordings == held.recordings
    assert closed.jobs == held.jobs


def _the_run_goes_on_to_its_end(case: qc.Case) -> None:
    held, end = case.at["held"], case.at["end"]
    qc.assert_run_complete(case, end)
    qc.assert_nothing_left(case, end)
    for key in case.keys:
        # Each piece ran once, in one worker.
        (job,) = end.jobs_of(key)
        assert len(job.told) == 1 and job.told[0]["restarted"] is False, job
        before = held.jobs_of(key)
        if before and before[0].pid is not None:
            # A worker that was there when the app closed is the one that finished.
            assert job.pid == before[0].pid, (job, before)
    if case.state == "waiting":
        # Nothing of it had started when the app closed.
        assert all(job.told == [] for job in held.jobs), held.jobs
        assert held.record["status"] == "pending"


def test_a_holder_file_being_rewritten_is_one_holder(tmp_path):
    """The reading these tests compare. A process rewrites its holder file every few
    seconds through a file beside it; a listing that also read that file counted the
    process twice, and ``closed.holders`` had one ``worker`` too many."""
    experiment_lock.hold(tmp_path)
    try:
        assert qc._holders(tmp_path) == ["script"]
        own = experiment_lock._holder_path(
            tmp_path, experiment_lock.computer_id(), os.getpid()
        )
        shutil.copyfile(own, records.temporary_path(own))
        assert qc._holders(tmp_path) == ["script"]
    finally:
        experiment_lock.release(tmp_path)
