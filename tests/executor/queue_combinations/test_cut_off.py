"""The combination test, the **cut-off state**: what is left on disk for every step
whose run a restart cut off, under each action a cut-off entry takes (``DESIGN_PLAN.md``
§6 *The job queue*, *The tests*, **The combination test**).

**The cut-off state** is a run that was running when every Detail process was killed,
and that the next scheduler then paused. It is the one state no process is in: the
queue's file says ``cut_off``, the run's files still say ``running``, and nothing is
alive. Its actions are its own.

**The class: a record that says ``running`` with nothing running.** Whatever acts on a
cut-off entry has to end what the restart left open, in every file that still says
``running``, without starting anything, and say why in words that name the restart. A
cancel that treats it as a live run looks for a process to stop and finds none; one
that treats it as a waiting run leaves the interrupted job ``running`` for ever.

The design text's table for the state:

| action | a cut-off entry |
|---|---|
| cancel the run | the entry gone; what said ``running`` (the cut-off recordings' entries, the run's record, a single job's ``job.json``) is ``cancelled``, ``cut off by a restart, then cancelled``; waiting recordings ``cancelled``, ``not run: the run was cancelled first``; no process started |
| remove | refused with the *Started* text; nothing changes |
| resume | goes to the front and runs again, by kind |

**This file holds the first action, cancel the run** (6 cases, one for each step):
``Queue.cancel(entry_id)``. Remove and resume are #286's, which adds its cases here.

**How a case comes to be cut off.** Each step is held running. A run over recordings has
two, and the second waits: the run may use one GPU, or is given one CPU slot. So the
case has both a recording the restart cut off and one that had not started. Then
every process is killed, and a new surface process wakes the queue, as the next command
does (``tests/executor/queue_combinations/test_restart.py`` asserts on that pass for
every state).

**What a change selects this file through** (``tests/impact.py`` reads a test file for the
modules it names, and this one reaches them only through the harness):
``detail.executor.scheduler``, ``detail.executor.coordinator``,
``detail.executor.worker``, ``detail.executor.queue_link``, ``detail.executor.local``,
``detail.storage.queue_store`` and ``detail.api.queue``.

The harness is ``tests/queue_combinations.py``. Runs alone in about 13 s on the
computer it was written on (32 cores), measured with ``--durations``.
"""

from __future__ import annotations

import pytest

from tests import queue_combinations as qc

_MOMENTS = ("held", "cut off", "end")

_CUT_OFF_TEXT = "cut off by a restart; resume it to run it again"


def cut_off(scene: qc.Scene) -> dict[str, qc.Case]:
    """Bring every step to the cut-off state: held running, killed with everything,
    and paused by the scheduler the next command starts. What each case left is kept
    as ``held`` and ``cut off``."""
    cases = {
        step: scene.case(step, "running", others_wait=True, name=f"{step}-cut_off")
        for step in qc.STEPS
    }
    scene.hold()
    old_scheduler = scene.queue()["scheduler"]["pid"]
    scene.kill_everything()
    for case in cases.values():
        case.let_go()
    surface = scene.start_surface()
    # Nothing alive runs from the copy of the code: the queue's file alone keeps it.
    scene.notes["swept while cut off"] = surface.call("sweep")
    scene.notes["copies while cut off"] = scene.copy_keys()
    surface.call("wake")
    # The next scheduler makes its pass in its first tick.
    scene.wait_for_a_tick()
    scene.read_all("cut off")
    scene.notes["schedulers"] = (old_scheduler, scene.queue()["scheduler"]["pid"])
    return cases


def play(scene: qc.Scene) -> dict[str, qc.Case]:
    """Cut every step off, cancel each run, and keep what each case left at ``end``."""
    cases = cut_off(scene)
    scene.tell_each(
        cases.values(),
        "queue",
        lambda case: {"method": "cancel", "args": [case.entry_id]},
    )
    scene.settle()
    return cases


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    with qc.Scene(tmp_path_factory.mktemp("cut_off")) as made:
        made.notes["cases"] = play(made)
        made.end_and_sweep()
        yield made


@pytest.mark.parametrize("step", qc.STEPS)
def test_cancel_the_run(scene, step):
    case = scene.notes["cases"][step]
    case.check()
    assert set(_MOMENTS) <= set(case.at), f"{case.name}: no reading at {_MOMENTS}"
    _the_run_is_cut_off(case)
    _what_said_running_is_cancelled(case)
    _no_process_was_started(case)
    qc.assert_nothing_left(case, case.at["end"])


def test_the_queue_alone_keeps_the_copy_of_a_cut_off_run(scene):
    assert scene.notes["swept while cut off"] == []
    before, after = scene.notes["schedulers"]
    assert before != after
    qc.assert_copy_went_last(scene, scene.notes["copies while cut off"])


def _the_run_is_cut_off(case: qc.Case) -> None:
    """The state itself: the queue says cut off and paused, the run's files still say
    what they said when it was killed, and nothing is alive."""
    held, cut = case.at["held"], case.at["cut off"]
    entry = cut.entry
    assert entry is not None, "a cut-off entry left the queue"
    assert (entry["paused"], entry["paused_reason"]) == (True, "restart"), entry
    assert entry["state"] == "cut_off", entry
    assert entry["waiting_for"] == {"code": "cut_off", "text": _CUT_OFF_TEXT}, entry
    piece = cut.piece(case.key)
    assert piece["state"] == "cut_off" and piece["reason"] == qc.CUT_OFF_REASON, piece
    assert piece["pid"] is None and piece["gpus"] == [], piece
    for other in case.others:
        assert cut.piece(other)["state"] == "waiting", cut.piece(other)
    assert cut.gpus_taken == [] and cut.alive == {}
    # The scheduler keeps a cut-off run's experiment.
    assert cut.holders == ["scheduler"] and cut.released is False
    # The queue owns it: its files are as the restart left them.
    assert cut.record == held.record and cut.recordings == held.recordings
    assert cut.jobs == held.jobs
    assert cut.job_of(case.key).status == "running"


def _what_said_running_is_cancelled(case: qc.Case) -> None:
    cut, end = case.at["cut off"], case.at["end"]
    job = end.job_of(case.key)
    assert (job.status, job.error) == ("cancelled", qc.CUT_OFF_THEN_CANCELLED), job
    assert end.record["status"] == "cancelled", end.record
    if not case.per_recording:
        return
    run_id = cut.per_recording(case.key)["run_id"]
    assert end.per_recording(case.key) == {
        "run_id": run_id,
        "status": "cancelled",
        "error": qc.CUT_OFF_THEN_CANCELLED,
    }
    assert [(run["id"], run["status"]) for run in end.recordings[case.key]] == [
        (run_id, "cancelled")
    ]
    for other in case.others:
        # It waited, and was never run.
        assert end.per_recording(other) == {
            "run_id": None,
            "status": "cancelled",
            "error": qc.CANCELLED_FIRST,
        }
        assert end.recordings[other] == [] and end.jobs_of(other) == []


def _no_process_was_started(case: qc.Case) -> None:
    cut, end = case.at["cut off"], case.at["end"]
    assert end.alive == {}
    # No job was made, and no worker started in the one there was.
    assert [job.run_dir for job in end.jobs] == [job.run_dir for job in cut.jobs]
    assert end.job_of(case.key).told == cut.job_of(case.key).told
    assert end.job_of(case.key).outputs == []
