"""The combination test, action **restart**: what is left on disk for every step, in
every state, when every Detail process is killed outright and a person then runs the
next command (``DESIGN_PLAN.md`` §6 *The job queue*, *The tests*, **The combination
test**; 24 cases).

**The class: work that a restart leaves half done, judged by a process that was not
there.** After a restart nothing is alive: what the queue's file, the run's record and
each job's own file say was written at different moments by processes that are gone.
The next scheduler has to tell work that never started (it goes on by itself) from work
that was interrupted (it waits for a person) from work that had in fact finished (it is
adopted), and the run's own code then has to run the interrupted work again in the way
its kind can. A mistake in any one of these loses a recording, runs one twice, or
leaves a record that says ``running`` for ever, and only for the state the work was in.

The row of the design text's table of outcomes:

| waiting | starting | running | finishing |
|---|---|---|---|
| not paused: starts in its order once a command has woken the queue | cut off and paused; on resume it runs again, by kind | cut off and paused; on resume it runs again, by kind | its terminal status was written: finished; else cut off |

**The action.** Every process of the scene is killed (``Scene.kill_everything``): the
scheduler, the coordinators, the workers and the surface. A new surface process then
does what every command does first, ``pick_up_requests()`` and ``wake()``, which starts
the next scheduler. Each entry that scheduler paused is then resumed with a
``resume_entry`` request.

**Both halves of the finishing cell.** A piece that is finishing has not written its
terminal status. Whether it does before it is killed is a matter of milliseconds in a
real restart, so both are made on purpose. In a run over recordings, the recording
under test is killed before it writes, and is cut off; the other recording, also
finishing, is let go once the scheduler and the coordinator are gone, writes its status
and ends by itself, and is adopted as finished. Of the single jobs, the training writes
its status (finished, never cut off) and the analysis does not (cut off).

**Run again, by kind** (:func:`_ran_again_by_kind`): a recording, from its start under
a fresh per-recording id, its cut-off attempt ``failed``; a training, in its own folder,
by a worker started with ``--restarted``; an analysis, as a new run with the same
settings, the cut-off run ``failed`` and naming it. Which of the last two a single job
does is read from the real job's ``RunnerSpec.run_again``.

The harness is ``tests/queue_combinations.py``. Runs alone in about 35 s on the
computer it was written on (32 cores), measured with ``--durations``.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from tests import queue_combinations as qc

_MOMENTS = ("held", "killed", "restarted", "end")


def _writes_its_status(case: qc.Case) -> list[str]:
    """The finishing pieces of a case that get to write their terminal status before
    they are killed."""
    if case.state != "finishing":
        return []
    if case.per_recording:
        return case.others
    return [case.key] if case.step == "training" else []


def _cut_off(case: qc.Case) -> list[str]:
    """The pieces of a case that the restart cuts off."""
    if case.state == "waiting":
        return []
    return [key for key in case.keys if key not in _writes_its_status(case)]


def _job_dir(case: qc.Case, key: str) -> Path:
    where = case.reached("finishing", key)
    return case.experiment / (where or {}).get("run_dir", case.run_dir)


def play(scene: qc.Scene) -> dict[tuple[str, str], qc.Case]:
    """Hold every step in every state, kill everything, run the next command, resume
    what was cut off, and keep what each case left at each of those moments."""
    cases = {
        (step, state): scene.case(
            step, state, others_at="finishing" if state == "finishing" else "running"
        )
        for step in qc.STEPS
        for state in qc.STATES
    }
    scene.hold()
    old_scheduler = scene.queue()["scheduler"]["pid"]

    def let_some_write_their_status() -> None:
        # With the scheduler and the coordinators gone, nothing is left to hear of it.
        writers = [
            (case, key)
            for case in cases.values()
            if case.problem is None
            for key in _writes_its_status(case)
        ]
        for case, key in writers:
            case.let_go("finishing", key)
        deadline = time.monotonic() + qc.WAIT_S
        for case, key in writers:
            folder = _job_dir(case, key)
            while qc.read_json(folder / "job.json")["status"] in qc.ACTIVE_STATUSES:
                if time.monotonic() > deadline:
                    case.fail(f"{key} did not write its status once it was let go")
                    break
                time.sleep(0.02)

    scene.kill_everything(between=let_some_write_their_status)
    scene.read_all("killed")
    # What runs again must not wait where the first attempt was held.
    for case in cases.values():
        case.let_go()

    # The next command a person runs. Before it wakes the queue, nothing is alive that
    # runs from the copy of the code: the queue's file alone keeps it.
    surface = scene.start_surface()
    scene.notes["swept while cut off"] = surface.call("sweep")
    scene.notes["copies while cut off"] = scene.copy_keys()
    surface.call("wake")

    def the_pass_was_made(case: qc.Case, look: qc.Look) -> bool:
        scheduler = look.queue.get("scheduler") or {}
        if scheduler.get("pid") == old_scheduler or "exited_at" in scheduler:
            return False
        entry = look.entry(case)
        if _cut_off(case):
            return entry is not None and entry.get("paused_reason") == "restart"
        return True

    scene.wait({case: the_pass_was_made for case in cases.values()}, "be looked at")
    scene.read_all("restarted")
    scene.notes["schedulers"] = (old_scheduler, scene.queue()["scheduler"]["pid"])

    # A person resumes each run that was cut off. The blockers were cut off too: they
    # are cancelled, so that the queue comes to its end.
    scene.set_cpu_slots(qc.MAX_CPU_SLOTS)
    scene.tell_each(
        [case for case in cases.values() if _cut_off(case)],
        "ask",
        lambda case: {"kind": "resume_entry", "body": {"entry_id": case.entry_id}},
    )
    scene.tell_each(
        [case for case in cases.values() if case.blocker is not None],
        "ask",
        lambda case: {"kind": "cancel", "body": {"entry_id": case.blocker["entry_id"]}},
    )
    scene.settle()
    return cases


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    with qc.Scene(tmp_path_factory.mktemp("restart")) as made:
        made.notes["cases"] = play(made)
        made.wait_until_idle()
        made.notes["swept at the end"] = made.surface.call("sweep")
        yield made


_CASES = [(step, state) for step in qc.STEPS for state in qc.STATES]


@pytest.mark.parametrize("step, state", _CASES, ids=["-".join(c) for c in _CASES])
def test_restart(scene, step, state):
    case = scene.notes["cases"][step, state]
    case.check()
    assert set(_MOMENTS) <= set(case.at), f"{case.name}: no reading at {_MOMENTS}"
    _the_kill_leaves_nothing_alive_and_nothing_changed(case)
    if case.state == "waiting":
        _what_waited_starts_by_itself(case)
    elif not _cut_off(case):
        _what_had_written_its_status_is_finished(case)
    else:
        _what_was_interrupted_is_cut_off_and_paused(case)
        _ran_again_by_kind(case)
    # A job that had finished before the restart was held by nothing afterwards: its
    # last holder was killed, and a killed process lets go of nothing.
    finished_before = case.state != "waiting" and not _cut_off(case)
    qc.assert_nothing_left(case, case.at["end"], lock_let_go=not finished_before)


def test_the_queue_alone_keeps_the_copy_while_runs_are_cut_off(scene):
    # With every process killed, no live process ran from the copy: the sweep of the
    # next command removed nothing, because the queue's file still named it.
    assert scene.notes["swept while cut off"] == []
    assert len(scene.notes["copies while cut off"]) == 1
    # One scheduler before the restart, another after it.
    before, after = scene.notes["schedulers"]
    assert before != after
    # Removed by the sweep after the last entry had left and the last process ended.
    assert scene.notes["swept at the end"] == scene.notes["copies while cut off"]
    assert scene.copy_keys() == []


def _statuses(reading: qc.Reading) -> dict[str, str]:
    return {job.run_dir: job.status for job in reading.jobs}


def _the_kill_leaves_nothing_alive_and_nothing_changed(case: qc.Case) -> None:
    held, killed = case.at["held"], case.at["killed"]
    assert killed.alive == {} and killed.holders == [], killed
    # No scheduler has written since: the queue's file says what it said.
    assert killed.entry == held.entry
    written = [str(_job_dir(case, key)) for key in _writes_its_status(case)]
    for job in killed.jobs:
        was = _statuses(held)[job.run_dir]
        if str(case.experiment / job.run_dir) in written:
            # It wrote its terminal status and ended by itself.
            assert (was, job.status) == ("running", "complete"), job
        else:
            assert job.status == was, job


def _what_waited_starts_by_itself(case: qc.Case) -> None:
    restarted, end = case.at["restarted"], case.at["end"]
    # Not paused: it went on with the next scheduler, and nobody resumed it.
    if restarted.entry is not None:
        assert restarted.entry["paused"] is False, restarted.entry
        assert restarted.entry["paused_reason"] is None
        assert restarted.entry["state"] in ("waiting", "running"), restarted.entry
    qc.assert_run_complete(case, end)
    for key in case.keys:
        (job,) = end.jobs_of(key)
        assert [row["restarted"] for row in job.told] == [False], job


def _what_had_written_its_status_is_finished(case: qc.Case) -> None:
    # A single job whose terminal status was written before the restart: never cut
    # off, adopted by the next scheduler from its job.json, and its entry has left.
    restarted, end = case.at["restarted"], case.at["end"]
    assert restarted.entry is None, restarted.entry
    assert restarted.alive == {}
    qc.assert_run_complete(case, end)
    (job,) = end.jobs_of(case.key)
    assert [row["restarted"] for row in job.told] == [False], job
    assert job.pid == case.at["held"].job_of(case.key).pid


def _what_was_interrupted_is_cut_off_and_paused(case: qc.Case) -> None:
    killed, restarted = case.at["killed"], case.at["restarted"]
    entry = restarted.entry
    assert entry is not None, "a cut-off entry left the queue"
    assert (entry["paused"], entry["paused_reason"]) == (True, "restart"), entry
    assert entry["state"] == "cut_off", entry
    assert entry["waiting_for"]["code"] == "cut_off", entry
    for key in _cut_off(case):
        piece = restarted.piece(key)
        assert piece["state"] == "cut_off", piece
        assert piece["reason"] == qc.CUT_OFF_REASON, piece
        assert piece["pid"] is None and piece["gpus"] == [], piece
    for key in _writes_its_status(case):
        # Its terminal status was written: finished, and never cut off.
        piece = restarted.piece(key)
        assert (piece["state"], piece["status"]) == ("done", "complete"), piece
    # Its GPUs are free, nothing was started, and the scheduler has its experiment.
    assert restarted.gpus_taken == []
    assert restarted.alive == {}
    assert restarted.holders == ["scheduler"], restarted.holders
    # The queue owns a cut-off run: its files are left as the restart left them.
    assert restarted.record == killed.record
    assert restarted.recordings == killed.recordings
    assert restarted.jobs == killed.jobs


def _ran_again_by_kind(case: qc.Case) -> None:
    killed, end = case.at["killed"], case.at["end"]
    if case.per_recording:
        _recordings_ran_again(case, killed, end)
    elif case.said["runs_again"]:
        _ran_again_as_a_new_run(case, killed, end)
    else:
        _ran_again_in_its_own_folder(case, killed, end)


def _recordings_ran_again(case: qc.Case, killed: qc.Reading, end: qc.Reading) -> None:
    """A run over recordings: each cut-off recording ran again from its start under a
    fresh per-recording id, and its cut-off attempt is ``failed``."""
    assert end.record["status"] == "complete", end.record
    qc.assert_pieces_complete(case, end, case.keys)
    for key in case.keys:
        before, after = killed.jobs_of(key), end.jobs_of(key)
        if key in _cut_off(case) and before:
            # It had a job when it was cut off: that one failed, and a new one ran.
            (cut,), (again_cut, again) = before, after
            assert again_cut.run_dir == cut.run_dir != again.run_dir
            assert again_cut.status == "failed", again_cut
            assert again_cut.error == qc.CUT_OFF_RECORDING, again_cut
            assert [run["status"] for run in end.recordings[key]] == [
                "failed",
                "complete",
            ], end.recordings[key]
        else:
            # It had no job yet (its check was running), or it had finished: one job.
            (only,) = after
            assert [run["status"] for run in end.recordings[key]] == ["complete"]
        assert [row["restarted"] for row in after[-1].told] == [False], after[-1]
    for job in end.jobs:
        # A cut-off attempt that was finishing had written its file before it was
        # killed; nothing else that did not complete left one.
        finishing = case.state == "finishing" and job.key == case.key
        if job.status != "complete" and not finishing:
            assert job.outputs == [], job


def _ran_again_in_its_own_folder(
    case: qc.Case, killed: qc.Reading, end: qc.Reading
) -> None:
    """A job that resumes (training): the same run, in its own folder, by a worker
    started with ``--restarted``."""
    assert sorted(end.records) == [case.run_id], end.records
    qc.assert_run_complete(case, end)
    (job,) = end.jobs
    assert job.run_dir == case.run_dir
    started_before = [row["restarted"] for row in killed.job_of(case.key).told]
    assert started_before in ([], [False]), started_before
    assert [row["restarted"] for row in job.told] == [*started_before, True], job


def _ran_again_as_a_new_run(case: qc.Case, killed: qc.Reading, end: qc.Reading) -> None:
    """A job that cannot run again into its own folder (analysis): a new run with the
    same settings, and the cut-off run ``failed``, naming it."""
    (new_id,) = sorted(set(end.records) - {case.run_id})
    said = qc.RUN_AGAIN.format(new_id=new_id)
    cut, again = end.jobs
    assert Path(cut.run_dir).name == case.run_id and Path(again.run_dir).name == new_id
    assert (cut.status, cut.error) == ("failed", said), cut
    assert end.records[case.run_id]["status"] == "failed", end.records
    assert end.records[case.run_id]["error"] == said, end.records
    assert again.status == "complete" and again.error is None, again
    assert again.outputs == sorted(case.said["parts"]), again
    assert [row["restarted"] for row in again.told] == [True], again
    qc.assert_job_ran_on_what_it_was_given(case, again)
    assert end.records[new_id]["status"] == "complete", end.records
    # The settings are the cut-off run's.
    same = ("module_id", "recording_ids")
    assert {k: end.records[new_id][k] for k in same} == {
        k: end.records[case.run_id][k] for k in same
    }
    if case.state != "finishing":
        assert cut.outputs == [], cut
