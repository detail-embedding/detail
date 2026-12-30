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

**This file holds all three** (18 cases, one for each step under each action), in one
scene, so that every case is cut off by the same restart: ``Queue.cancel(entry_id)``,
``Queue.remove(entry_id)`` and ``Queue.resume_entry(entry_id)``.

**What "to the front" is read from.** The resumes are sent while the queue is paused
by the user, so nothing is given and the order can be read: the resumed entries come
first, in the order they had among themselves, and the entries still cut off (those of
the remove cases) come after them. The runs are resumed one at a time, the one nearest
the front first: an entry that was simply put first each time would end in the
opposite order. Then the remove cases are cancelled, since a resume of the whole queue
would release them too, and ``Queue.resume()`` ends the pause.

**How a case comes to be cut off.** Each step is held running. A run over recordings has
two. In the cancel cases the second waits: the run may use one GPU, or is given one CPU
slot, so the case has both a recording the restart cut off and one that had not
started. In the remove and resume cases both run, and both are cut off. Then every
process is killed, and a new surface process wakes the queue, as the next command does
(``tests/executor/queue_combinations/test_restart.py`` asserts on that pass for every
state).

**What a change selects this file through** (``tests/impact.py`` reads a test file for the
modules it names, and this one reaches them only through the harness):
``detail.executor.scheduler``, ``detail.executor.coordinator``,
``detail.executor.worker``, ``detail.executor.queue_link``, ``detail.executor.local``,
``detail.storage.queue_store`` and ``detail.api.queue``.

The harness is ``tests/queue_combinations.py``. Runs alone in about 18 s on the
computer it was written on (32 cores), measured with ``--durations``.
"""

from __future__ import annotations

import pytest

from tests import queue_combinations as qc

_MOMENTS = ("held", "cut off", "end")

_CUT_OFF_TEXT = "cut off by a restart; resume it to run it again"


_ACTIONS = ("cancel", "remove", "resume")


def cut_off(scene: qc.Scene) -> dict[tuple[str, str], qc.Case]:
    """Bring every step to the cut-off state, once for each action: held running,
    killed with everything, and paused by the scheduler the next command starts. What
    each case left is kept as ``held`` and ``cut off``."""
    # The harness lets one run of a scene have a piece wait for a CPU slot, so only
    # the cancel cases have a recording that waits. In the others the restart cuts
    # both recordings off.
    cases = {
        (action, step): scene.case(
            step,
            "running",
            others_wait=action == "cancel",
            name=f"{step}-cut_off-{action}",
        )
        for action in _ACTIONS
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


def _queue_order(scene: qc.Scene) -> list[str]:
    return [entry["id"] for entry in scene.queue()["entries"]]


def play(scene: qc.Scene) -> dict[tuple[str, str], qc.Case]:
    """Cut every step off three times over, then: remove (refused), cancel the run,
    and resume. What each case left is kept at ``removed``, ``resumed`` and ``end``."""
    cases = cut_off(scene)
    of = lambda action: [cases[action, step] for step in qc.STEPS]  # noqa: E731
    by_method = lambda method: (  # noqa: E731
        lambda case: {"method": method, "args": [case.entry_id]}
    )

    # Remove: refused, and nothing changes.
    refused: dict[qc.Case, str] = {}
    scene.tell_each(of("remove"), "queue", by_method("remove"), refused=refused)
    scene.notes["refused"] = refused
    scene.read_all("removed", of("remove"))

    # Cancel the run.
    scene.tell_each(of("cancel"), "queue", by_method("cancel"))

    # Resume, one at a time and the one nearest the front first, in a queue the user
    # paused: the order can be read before anything is given.
    scene.notes["order cut off"] = _queue_order(scene)
    scene.surface.call("queue", method="pause")
    to_resume = {case.entry_id: case for case in of("resume")}
    for entry_id in scene.notes["order cut off"]:
        case = to_resume.get(entry_id)
        if case is not None and case.problem is None:
            scene.tell_each([case], "queue", by_method("resume_entry"))
    scene.notes["order resumed"] = _queue_order(scene)
    scene.read_all("resumed", of("resume"))

    # The removed ones are still cut off, and a resume of the queue would release
    # them: they are cancelled, so that the queue comes to its end.
    scene.tell_each(of("remove"), "queue", by_method("cancel"))
    scene.set_cpu_slots(qc.MAX_CPU_SLOTS)
    scene.surface.call("queue", method="resume")
    scene.settle()
    return cases


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    with qc.Scene(tmp_path_factory.mktemp("cut_off")) as made:
        made.notes["cases"] = play(made)
        made.end_and_sweep()
        yield made


def _case(scene: qc.Scene, action: str, step: str, *moments: str) -> qc.Case:
    case = scene.notes["cases"][action, step]
    case.check()
    wanted = {*_MOMENTS, *moments}
    assert wanted <= set(case.at), f"{case.name}: no reading at {sorted(wanted)}"
    return case


@pytest.mark.parametrize("step", qc.STEPS)
def test_cancel_the_run(scene, step):
    case = _case(scene, "cancel", step)
    _the_run_is_cut_off(case)
    _what_said_running_is_cancelled(case)
    _no_process_was_started(case)
    qc.assert_nothing_left(case, case.at["end"])


@pytest.mark.parametrize("step", qc.STEPS)
def test_remove_is_refused_and_nothing_changes(scene, step):
    """A cut-off entry has started, so Remove is refused in the *Started* words, and
    every file is as the restart left it. (It is cancelled afterwards, so that the
    scene ends: nothing of it is started then either.)"""
    case = _case(scene, "remove", step, "removed")
    _the_run_is_cut_off(case)
    cut, removed = case.at["cut off"], case.at["removed"]
    label = cut.entry["label"]
    said = scene.notes["refused"].get(case, "it was not refused")
    assert said.splitlines()[0].endswith(
        f"{label} has started, so it cannot be removed. Cancel it instead."
    ), said
    assert "QueueRefusedError" in said, said
    assert removed.entry == cut.entry
    assert removed.record == cut.record and removed.records == cut.records
    assert removed.recordings == cut.recordings and removed.jobs == cut.jobs
    assert removed.alive == {} and removed.holders == ["scheduler"]
    _no_process_was_started(case)
    qc.assert_nothing_left(case, case.at["end"])


@pytest.mark.parametrize("step", qc.STEPS)
def test_resume_goes_to_the_front_and_runs_again_by_kind(scene, step):
    case = _case(scene, "resume", step, "resumed")
    _the_run_is_cut_off(case)
    cut, resumed, end = case.at["cut off"], case.at["resumed"], case.at["end"]
    # Released, and waiting again: it keeps the reason until it starts, which is how
    # the scheduler knows to start a single job's worker with ``--restarted``.
    entry = resumed.entry
    assert entry is not None, "a resumed entry left the queue before it ran"
    assert (entry["paused"], entry["paused_reason"]) == (False, None), entry
    for key in case.keys:
        piece = resumed.piece(key)
        assert (piece["state"], piece["reason"]) == (
            "waiting",
            qc.CUT_OFF_REASON,
        ), piece
    # The user's pause held: nothing was given, so nothing ran yet.
    assert entry["waiting_for"]["code"] == "queue_paused", entry
    assert resumed.alive == {} and resumed.jobs == cut.jobs
    qc.assert_ran_again_by_kind(case, cut, end, case.keys)
    qc.assert_nothing_left(case, end)


def test_resumed_runs_go_first_in_the_order_they_had(scene):
    cases = scene.notes["cases"]
    for case in cases.values():
        case.check()
    resumed = {cases["resume", step].entry_id for step in qc.STEPS}
    cut_off = {cases["remove", step].entry_id for step in qc.STEPS}
    before, after = scene.notes["order cut off"], scene.notes["order resumed"]
    # The cancelled runs had left; these twelve were in the queue, all cut off.
    assert set(before) == resumed | cut_off and len(before) == 12
    # Resumed, the six are at the front, in the order they had among themselves, and
    # the six still cut off follow in theirs.
    assert after == [each for each in before if each in resumed] + [
        each for each in before if each in cut_off
    ]
    # Each was resumed after the ones ahead of it: put first one by one, they would
    # be in the opposite order.
    assert after[:6] != list(reversed(after[:6]))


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
        expected = "waiting" if case.others_wait else "cut_off"
        assert cut.piece(other)["state"] == expected, cut.piece(other)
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
