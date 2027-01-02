"""Kill-capable, reopen-safe run cancellation (``cancel_run_dir``) + PID record.

These cover the bug behind the GUI cancel feature: a run launched then orphaned
(GUI quit) must still be stoppable by its directory alone — recorded PID + flag +
terminal status, no live handle.
"""

import contextlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from detail.core.dataclasses import ComputeTarget
from detail.core.dataclasses import DetectionJob
from detail.core.dataclasses import JobStatus
from detail.core.dataclasses import Prompt
from detail.core.dataclasses import PromptTarget
from detail.core.dataclasses import TextCue
from detail.executor import local as local_mod
from detail.executor import rundir
from detail.executor.local import LocalExecutor
from detail.executor.local import _alive
from detail.executor.local import _is_our_worker
from detail.executor.local import cancel_run_dir
from detail.executor.runners import JOB_RUNNERS
from detail.executor.runners import register_runner
from detail.storage import queue_store
from tests import code_stand_in
from tests import gpu_readings
from tests import lock_stand_in
from tests import queue_files
from tests import queue_stand_in


def _envelope(run_dir, **extra):
    payload = {"schema_version": 1, "status": "running", "error": None, **extra}
    (run_dir / "job.json").write_text(json.dumps(payload), encoding="utf-8")


def test_set_and_read_pid(tmp_path):
    _envelope(tmp_path)
    rundir.set_pid(tmp_path, 4242)
    assert rundir.read_pid(tmp_path) == 4242


def test_read_pid_none_when_absent(tmp_path):
    _envelope(tmp_path)
    assert rundir.read_pid(tmp_path) is None


def test_cancel_kills_live_worker_and_sets_status(tmp_path):
    # a worker that ignores the cancel flag (like a blocking training call); it
    # carries the run dir in its argv so the PID-reuse identity guard recognizes it
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)", str(tmp_path)],
        **local_mod.new_process_group_kwargs(),
    )
    _envelope(tmp_path, pid=proc.pid)

    cancel_run_dir(tmp_path, grace_s=0.0)  # no grace → force-kill the group

    # the worker terminated (wait() reaps it; raises TimeoutExpired if still alive).
    # We check via the Popen, not _alive: this process is the worker's parent, so a
    # killed-but-unreaped child is a zombie that os.kill(pid, 0) still reports alive.
    proc.wait(timeout=5)
    assert proc.returncode is not None
    assert rundir.read_status(tmp_path).value == "cancelled"
    assert rundir.cancel_requested(tmp_path)


#: argv: run folder, seconds before it stops, seconds it takes to leave. A worker that stops
#: when it is asked to: it writes how it ended, and then leaves, letting go of what it holds.
_STOPS_WHEN_ASKED = """
import json, sys, time
from pathlib import Path
folder, before, after = Path(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
(folder / "up").touch()
while not (folder / "cancel").exists():
    time.sleep(0.01)
time.sleep(before)
job = json.loads((folder / "job.json").read_text(encoding="utf-8-sig"))
(folder / "job.json").write_text(json.dumps({**job, "status": "partial"}), encoding="utf-8")
time.sleep(after)
(folder / "let_go").touch()
"""


@pytest.mark.parametrize(
    "before, after", [(0.0, 0.6), (0.7, 1.2)], ids=["at-once", "at-the-end-of-the-wait"]
)
def test_a_worker_that_stopped_when_asked_is_let_leave(tmp_path, before, after):
    """The class: a stop that is sent because the work has ended, to a process that is
    still leaving. A worker that obeyed the cancel was killed the moment its status said
    so. It never let go of the experiment, so the lock went on saying that this computer
    has it, and another computer was refused until it read as left open."""
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            _STOPS_WHEN_ASKED,
            str(tmp_path),
            str(before),
            str(after),
        ],
        **local_mod.new_process_group_kwargs(),
    )
    _envelope(tmp_path, pid=proc.pid)
    # The wait is for a worker at work, not for Python to start.
    give_up_at = time.monotonic() + 30
    while not (tmp_path / "up").exists():
        assert time.monotonic() < give_up_at, "the worker never started"
        time.sleep(0.01)
    cancel_run_dir(tmp_path, grace_s=1.0)
    assert proc.wait(timeout=5) == 0 and (tmp_path / "let_go").exists()
    assert rundir.read_status(tmp_path).value == "partial"


def test_a_stopped_process_is_waited_for_until_it_is_gone(tmp_path, monkeypatch):
    """A process that is being killed loses its command line before it is gone. Asked
    then whose it is, it was nobody's, and the wait ended: the caller let go of the
    experiment beside a worker that still read as alive, and so did not mark it free."""
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)", str(tmp_path)],
        **local_mod.new_process_group_kwargs(),
    )
    killed, looks = [], []
    kill, alive = local_mod._kill_tree, local_mod._alive

    def leaving_slowly(pid):
        if not killed:
            return alive(pid)
        looks.append(1)
        return len(looks) < 8

    monkeypatch.setattr(
        local_mod, "_kill_tree", lambda pid, **how: (killed.append(1), kill(pid, **how))
    )
    monkeypatch.setattr(local_mod, "_alive", leaving_slowly)
    monkeypatch.setattr(local_mod.processes, "process_start", lambda pid: 1.0)
    try:
        local_mod._stop_and_wait(proc.pid, lambda: not killed, tmp_path, forces=(True,))
        assert len(looks) >= 8, "it stopped waiting while the process was still there"
    finally:
        proc.kill()
        proc.wait(timeout=5)


@pytest.mark.skipif(os.name == "nt", reason="Windows keeps no ended process listed")
@pytest.mark.parametrize("force", [False, True], ids=["asked", "forced"])
def test_a_process_that_ended_and_was_not_collected_is_gone(
    tmp_path, monkeypatch, force
):
    """The queue's scheduler starts the workers, so it is the one that collects them, up
    to a tick after they end. Until then the number still answers. The wait took such a
    process for gone and the check after it for running: a cancel said that it could not
    be stopped."""
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)", str(tmp_path)],
        **local_mod.new_process_group_kwargs(),
    )
    # As for whoever is not its parent: nothing here collects it.
    monkeypatch.setattr(local_mod, "_own_child_exited", lambda pid: None)
    try:
        local_mod._stop_and_wait(proc.pid, lambda: True, tmp_path, forces=(force,))
        assert local_mod.processes.process_start(proc.pid) is None
        assert local_mod._alive(proc.pid), "its number does still answer"
    finally:
        proc.kill()
        proc.wait(timeout=5)


def test_cancel_no_pid_just_marks_cancelled(tmp_path):
    _envelope(tmp_path)  # no pid (worker already gone)
    cancel_run_dir(tmp_path, grace_s=0.0)
    assert rundir.read_status(tmp_path).value == "cancelled"


def test_cancel_preserves_a_clean_terminal_status(tmp_path):
    # a cooperative runner that already stopped on the flag + wrote 'partial' must
    # not be clobbered to 'cancelled'
    _envelope(tmp_path, status="partial")
    cancel_run_dir(tmp_path, grace_s=0.0)
    assert rundir.read_status(tmp_path).value == "partial"
    assert rundir.cancel_requested(tmp_path)  # flag still recorded


def test_cancel_idempotent_on_dead_pid(tmp_path):
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()  # already dead
    _envelope(tmp_path, pid=proc.pid)
    cancel_run_dir(tmp_path, grace_s=0.0)  # must not raise on a dead pid
    assert rundir.read_status(tmp_path).value == "cancelled"


def test_kill_tree_windows_uses_taskkill(monkeypatch):
    """The Windows branch shells out to taskkill and must never reference
    ``signal.SIGKILL`` (absent on Windows) — ``force`` selects ``/F``. Forces the
    nt branch so it runs on Linux CI too."""
    calls = []
    monkeypatch.setattr(local_mod.os, "name", "nt")
    monkeypatch.setattr(local_mod.subprocess, "run", lambda cmd, **k: calls.append(cmd))

    local_mod._kill_tree(4242, force=False)
    local_mod._kill_tree(4242, force=True)

    assert calls == [
        ["taskkill", "/T", "/PID", "4242"],
        ["taskkill", "/F", "/T", "/PID", "4242"],
    ]


def test_cancel_does_not_kill_a_recycled_pid(tmp_path):
    # the recorded pid was reused by an unrelated process (its command line does NOT
    # carry our run dir) — cancel must NOT kill it, only mark the run cancelled
    other = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        **local_mod.new_process_group_kwargs(),
    )
    try:
        assert not _is_our_worker(other.pid, tmp_path)
        _envelope(tmp_path, pid=other.pid)
        cancel_run_dir(tmp_path, grace_s=0.0)
        assert other.poll() is None  # the innocent process is untouched
        assert rundir.read_status(tmp_path).value == "cancelled"
    finally:
        other.kill()
        other.wait(timeout=5)


# --- every cancel tells the queue first (DESIGN_PLAN.md §6) --------------------------- #
# A job that waits in the job queue has no worker. Marking its record cancelled is not
# enough: the queue would start it later. So a cancel sends `cancel` for the job's entry
# before anything else.
def _waiting_job(tmp_path, run_id="an_01"):
    """A single job as its launch left it, waiting: ``job.json`` pending with no pid,
    and its entry in a hand-written ``queue.json``."""
    experiment_dir = queue_stand_in.experiment(tmp_path / "experiment")
    entry = queue_stand_in.job_entry(experiment_dir, run_id=run_id)
    run_dir = queue_files.write_job_json(
        experiment_dir / "analysis" / run_id, "pending"
    ).parent
    return entry, run_dir


def test_cancel_of_a_waiting_job_writes_its_marker_tells_the_queue_and_ends_the_record(
    tmp_path, monkeypatch
):
    entry, run_dir = _waiting_job(tmp_path)
    queue_files.write_queue([queue_files.listed(entry)])
    seen = []
    tell = queue_store.tell_cancel

    def told(entry_id, **kwargs):
        seen.append(
            (rundir.read_status(run_dir).value, rundir.cancel_requested(run_dir))
        )
        return tell(entry_id, **kwargs)

    monkeypatch.setattr(queue_store, "tell_cancel", told)
    began = time.monotonic()
    # No scheduler answers: that does not stop the cancel.
    with queue_files.no_scheduler_answers(monkeypatch):
        cancel_run_dir(run_dir)
    # The marker first: once the queue has dropped the job, a marker is all that says it
    # did not fail. The record last.
    assert seen == [("pending", True)]
    assert queue_files.requests() == [
        {"kind": "cancel", "body": {"entry_id": entry["id"]}}
    ]
    # It has no pid, so it is marked at once: nothing is waited for.
    assert time.monotonic() - began < 2.0
    envelope = queue_files.read_job_json(run_dir)
    assert (envelope["status"], envelope["error"]) == ("cancelled", "cancelled by user")
    assert rundir.cancel_requested(run_dir)  # a worker started later runs nothing


def test_cancel_of_a_folder_no_entry_names_sends_nothing(tmp_path):
    """One recording's job in a processing run: its folder is no entry's run directory.
    The cancel of its run tells the queue; this one only stops the job."""
    experiment_dir = queue_stand_in.experiment(tmp_path / "experiment")
    run = queue_stand_in.run_entry(experiment_dir, run_id="run_014")
    job = queue_stand_in.job_entry(experiment_dir, run_id="an_03")
    piece = {"recording_001": {"state": "running", "stage_run_id": "det_04"}}
    queue_files.write_queue(
        [
            queue_files.listed(run, state="running", pieces=piece),
            queue_files.listed(job),
        ]
    )
    recording_job = experiment_dir / "recordings/recording_001/detections/det_04"
    for folder in (
        recording_job,
        experiment_dir / "analysis" / "an_04",
        tmp_path / "x",
    ):
        queue_files.write_job_json(folder, "running")
        cancel_run_dir(folder, grace_s=0.0)
        assert rundir.read_status(folder).value == "cancelled"
    assert queue_files.requests() == []


def test_cancel_goes_on_when_the_queue_cannot_be_read(tmp_path):
    _entry, run_dir = _waiting_job(tmp_path)
    queue_files.spoil_queue()
    cancel_run_dir(run_dir)
    assert rundir.read_status(run_dir).value == "cancelled"
    assert rundir.cancel_requested(run_dir)


def test_a_cut_off_job_that_is_cancelled_says_what_cut_it_off(tmp_path, monkeypatch):
    """A restart took its worker, and its ``job.json`` still says ``running``."""
    entry, run_dir = _waiting_job(tmp_path)
    queue_files.write_job_json(run_dir, "running", pid=queue_files.dead_pid())
    cut = {
        "job": {
            "state": "cut_off",
            "reason": "cut off by a restart",
            "was_cut_off": True,
        }
    }
    queue_files.write_queue([queue_files.listed(entry, state="cut_off", pieces=cut)])
    with queue_files.no_scheduler_answers(monkeypatch):
        cancel_run_dir(run_dir)
    envelope = queue_files.read_job_json(run_dir)
    assert (envelope["status"], envelope["error"]) == (
        "cancelled",
        "cut off by a restart, then cancelled",
    )
    assert local_mod.CUT_OFF_THEN_CANCELLED == "cut off by a restart, then cancelled"


def test_a_cut_off_piece_is_marked_cancelled_only_while_it_says_running(tmp_path):
    """For one recording's job of a run that is cancelled: its own folder names no
    entry, so the run's cancel marks it. A job that ended keeps what it ended with, and
    one whose worker lives after all is left to the cancel that follows."""
    gone = tmp_path / "gone"
    queue_files.write_job_json(gone, "running", pid=queue_files.dead_pid())
    local_mod.mark_cut_off_cancelled(gone)
    envelope = queue_files.read_job_json(gone)
    assert (envelope["status"], envelope["error"]) == (
        "cancelled",
        local_mod.CUT_OFF_THEN_CANCELLED,
    )

    ended = tmp_path / "ended"
    queue_files.write_job_json(ended, "partial", pid=queue_files.dead_pid())
    local_mod.mark_cut_off_cancelled(ended)
    assert queue_files.read_job_json(ended)["status"] == "partial"

    alive = tmp_path / "alive"
    worker = queue_stand_in.sleeper(tmp_path, str(alive))
    try:
        queue_files.write_job_json(alive, "running", pid=worker.pid)
        local_mod.mark_cut_off_cancelled(alive)
        assert queue_files.read_job_json(alive)["status"] == "running"
    finally:
        queue_stand_in.stop(worker)
    local_mod.mark_cut_off_cancelled(tmp_path / "no_job_here")  # nothing to mark


@pytest.fixture
def real_scheduler():
    """For a test that lets the store start a real scheduler: at its end the
    scheduler of the test's folder, and everything it started, is stopped and reaped."""
    yield
    queue_stand_in.stop_left_running(queue_store.queue_dir(create=False))
    lock_stand_in.forget_holds()


def test_a_waiting_job_that_is_cancelled_is_never_started(
    real_scheduler, tmp_path, monkeypatch
):
    """Through a real scheduler, on a computer with one GPU: the first job has the GPU
    and the second waits for it. Cancelled, the second leaves the queue; when the
    first ends and the GPU is free, nothing is started for it."""
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0))
    stand_ins = queue_stand_in.write_job_runner(tmp_path / "stand_ins")
    monkeypatch.setenv(
        "PYTHONPATH", code_stand_in.path_with(stand_ins, os.environ.get("PYTHONPATH"))
    )
    experiment_dir = queue_stand_in.experiment(tmp_path / "experiment")
    code = code_stand_in.session_copy()
    launch = queue_stand_in.launch((queue_stand_in.JOB_RUNNER,))
    first = queue_stand_in.job_entry(
        experiment_dir, run_id="an_01", gpus_wanted=1, launch_=launch
    )
    second = queue_stand_in.job_entry(
        experiment_dir, run_id="an_02", gpus_wanted=1, launch_=launch
    )
    first_dir = queue_stand_in.prepare_job(first, hold=True)
    second_dir = queue_stand_in.prepare_job(second)
    for entry in (first, second):
        queue_store.write_launch_env(entry["id"])
        assert queue_store.ask("add", entry, code=code)["ok"]
    code_stand_in.until((first_dir / "told.json").exists, "the first job to run")
    queue = queue_stand_in.wait_queue(
        lambda q: (queue_stand_in.entry_of(q, second["id"]) or {}).get("waiting_for"),
        "the second job to wait",
    )
    assert queue_stand_in.piece_of(queue, second["id"])["state"] == "waiting"

    cancel_run_dir(second_dir)

    # The scheduler answered: the entry left the queue, with the first still running.
    queue = queue_store.read_queue()
    assert queue_stand_in.entry_of(queue, second["id"]) is None
    assert queue_stand_in.piece_of(queue, first["id"])["state"] == "running"
    assert rundir.read_status(second_dir) is JobStatus.CANCELLED
    assert rundir.cancel_requested(second_dir)

    (first_dir / "hold").unlink()  # the first ends, and the GPU is free
    queue_stand_in.wait_queue(
        lambda q: not q["entries"] and q["scheduler"].get("exited_at"),
        "the queue to empty and its scheduler to exit",
    )
    assert rundir.read_status(first_dir) is JobStatus.COMPLETE
    envelope = queue_files.read_job_json(second_dir)
    assert envelope["status"] == "cancelled" and "pid" not in envelope
    assert not (second_dir / "told.json").exists()  # no worker ever ran it


# --- a worker this process spawned is followed and stopped without its envelope (#260) #
#: A stand-in worker: it ignores the cancel flag (as a blocking SAM 3 or training call does)
#: and carries its run dir in argv, as the real one does.
_BLOCKING = "import time; time.sleep(60)"

#: A stand-in worker whose ``job.json`` cannot be read for half a second mid-run, as when a
#: replace on a Windows drive opened from WSL outlasts the read's retry (#257), and which
#: then finishes. It starts on the test's ``go``, once the executor has started it. A
#: delete or replace is retried: Windows refuses both while the follower has the file open.
_ENVELOPE_GONE_THEN_COMPLETE = """
import json, os, sys, time
from pathlib import Path

def retried(operation):
    for _ in range(500):
        try:
            return operation()
        except PermissionError:
            time.sleep(0.01)
    return operation()

run = Path(sys.argv[1])
job = run / "job.json"
while not (run / "go").exists():
    time.sleep(0.01)
envelope = json.loads(retried(lambda: job.read_text(encoding="utf-8-sig")))
retried(job.unlink)
time.sleep(0.5)
envelope["status"] = "complete"
(run / "job.json.tmp").write_text(json.dumps(envelope), encoding="utf-8")
retried(lambda: os.replace(run / "job.json.tmp", job))
"""


@contextlib.contextmanager
def _stand_in_submits(tmp_path, monkeypatch, worker: str = _BLOCKING):
    """`LocalExecutor.start` with a registered job type whose worker runs ``worker``.

    Yields the executor and the list of ``Popen``s it spawned, so a test can ask the process
    itself whether it is still alive.
    """
    spawned = []

    def own_child(proc):
        spawned.append(proc)
        return real_own_child(proc)

    real_own_child = local_mod._own_child
    monkeypatch.setattr(local_mod, "_own_child", own_child)
    monkeypatch.setattr(
        local_mod.child_python,
        "module_command",
        lambda _module, run_dir, python=None: [sys.executable, "-c", worker, run_dir],
    )
    prior = JOB_RUNNERS.get("detection")
    register_runner(
        "detection", run_dir_for=lambda root, job: Path(root) / "runs" / job.job_id
    )(lambda *_a: None)
    try:
        yield LocalExecutor(tmp_path, poll_interval=0.02), spawned
    finally:
        for proc in spawned:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=10)
        if prior is not None:
            JOB_RUNNERS["detection"] = prior
        else:
            JOB_RUNNERS.pop("detection", None)


def _detection_job():
    return DetectionJob(
        job_id="det_01",
        recording_id="recording_001",
        model_id="sam3",
        prompt=Prompt(targets=[PromptTarget("mouse", TextCue("mouse"))]),
        conf_threshold=0.5,
        compute=ComputeTarget("cpu", None, None, None),
        created_at="2026-01-01T00:00:00Z",
    )


def test_cancel_stops_its_own_worker_when_job_json_is_gone(tmp_path, monkeypatch):
    """The incident's cancel: the worker's pid was only in ``job.json``, which had vanished,
    so ``cancel_run_dir`` raised ``FileNotFoundError`` before it killed anything. The
    executor that spawned the worker holds its ``Popen`` and needs no envelope to find it.
    """
    with _stand_in_submits(tmp_path, monkeypatch) as (executor, spawned):
        job_id = code_stand_in.start_job(executor, _detection_job(), monkeypatch)
        (tmp_path / "runs" / job_id / "job.json").unlink()

        executor.cancel(job_id)

        (worker,) = spawned
        # TimeoutExpired: it is still running. Zero: it ended on its own, not by the cancel.
        assert worker.wait(timeout=10) != 0
        assert rundir.cancel_requested(tmp_path / "runs" / job_id)


def test_a_start_writes_no_pid_for_its_worker(tmp_path, monkeypatch):
    """A worker writes its own pid when it starts (``worker.main``): the queue's
    scheduler, which starts a single job's worker, writes no file of an experiment.
    The executor that starts a worker writes none either, so there is no write after
    the start that could fail and leave a worker nothing could stop. This stand-in
    worker writes nothing, so the envelope holds no pid, and the executor still stops
    it through its ``Popen``."""
    monkeypatch.setattr(
        local_mod.rundir,
        "set_pid",
        lambda *_a: pytest.fail("the start wrote its worker's pid"),
    )
    with _stand_in_submits(tmp_path, monkeypatch) as (executor, spawned):
        job_id = code_stand_in.start_job(executor, _detection_job(), monkeypatch)
        assert rundir.read_pid(tmp_path / "runs" / job_id) is None

        executor.cancel(job_id)

        (worker,) = spawned
        # TimeoutExpired: it is still running. Zero: it ended on its own, not by the cancel.
        assert worker.wait(timeout=10) != 0


def test_a_wait_follows_its_own_worker_through_an_unreadable_envelope(
    tmp_path, monkeypatch
):
    """A read of ``job.json`` that fails while the worker is fine says nothing about the job.
    The executor that spawned the worker watches it through its ``Popen``, so its wait goes
    on to the job's end. It read the pid from the envelope on every poll, outside the poll's
    own guard, and used it only without a ``Popen``: the first failed read ended the wait on a
    healthy job, and a driver that cannot wait stops the job (#260)."""
    with _stand_in_submits(tmp_path, monkeypatch, _ENVELOPE_GONE_THEN_COMPLETE) as (
        executor,
        _spawned,
    ):
        job_id = code_stand_in.start_job(executor, _detection_job(), monkeypatch)
        (tmp_path / "runs" / job_id / "go").touch()

        for _ in executor.stream_progress(job_id):
            pass

        assert executor.status(job_id) == JobStatus.COMPLETE
