"""Detail stops a process only when it has just read that the process is its own, and a
cancel reaches the job or says that it did not.

A run records the number (pid) of its process, and the system gives a stopped process's
number to a later one. So every use of a recorded pid first asks whose process it is now, by
the run folder on its command line. Two classes of fault came from that question.

**"Cannot tell" acted on as "ours".** The question has two askers, and not knowing is safe
for only one answer each:

=================================  ==========================  =========================
asked                              when it cannot be told      what the other guess does
=================================  ==========================  =========================
does the run's process still live  yes (``process_is_ours``)   a second worker starts on
                                                               the same files and GPU
may this process be stopped        no (``_may_stop``)          another program is ended,
                                                               with everything below it
=================================  ==========================  =========================

One answer served both. Where the system is not Windows, a ``ps`` that was missing or failed
made every process pass for a worker. On Windows, one process in five is refused to an
ordinary user, and each passed for a worker: a test that wrote the number of a system
process into a queue file ended a user's desktop services (2026-12-29). The read is one now, in
this process, on every system, and a refusal means the process is somebody else's.

**The question asked once and acted on later.** A cancel asked at its start, and stopped the
process up to five seconds later. It is asked right before each stop now.

And the other half: whatever fails on the way to the worker (the queue, the marker, the
``job.json``) must not keep the cancel from it, and ``cancelled`` is written only once the
worker is gone.

**A process known by the folder it was started on, after it moved to another.** A job a
restart cut off that cannot resume in its own folder runs again as a new run: its worker was
started on the cut-off run's folder, makes the new run, and carries on there, where it
writes its pid. Its command line cannot change. Asked of the new folder alone it was "any
other process": a cancel of the new run recorded ``cancelled`` and stopped nothing, and a
backstop would have taken a running job for a dead one. The cut-off run's ``job.json``
names the run it was run again as, and that is what such a worker is known by
(``local._run_again_in``). With that folder gone, it cannot be told: the process counts as
alive, is not stopped, and the cancel says so.

**No test here may stop a process it did not start.** Where another process is involved,
``_kill_tree`` is replaced by a recorder.
"""

import ast
import collections
import os
import pathlib
import shutil
import subprocess
import sys

import psutil
import pytest

from detail.core import processes
from detail.core.dataclasses import JobStatus
from detail.core.errors import CodeCopyError
from detail.core.errors import QueueRefusedError
from detail.core.errors import StillRunningError
from detail.executor import local
from detail.executor import rundir
from detail.executor import worker as executor_worker
from detail.storage import queue_store
from tests import queue_files
from tests import queue_stand_in

RUN_DIR = pathlib.Path("/tmp/a/run_001")
WORKER = ["python", "-P", "-m", "detail.executor.worker", str(RUN_DIR)]
#: What ``psutil.Process.uids`` returns, where the system is not Windows.
_Uids = collections.namedtuple("_Uids", ["real", "effective", "saved"])


#: The real one, for a fixture to end its own process with where a test replaced it.
_KILL_TREE = local._kill_tree


@pytest.fixture
def answers(monkeypatch):
    """Says what a process's command line is, or how reading it fails."""

    def answer(given, *, own: bool = False) -> None:
        class Process:
            def __init__(self, pid: int) -> None:
                pass

            def cmdline(self) -> list[str]:
                if isinstance(given, Exception):
                    raise given
                return given

            def uids(self):
                # With psutil's member names, and by no private name of psutil's: the
                # tuple's type has moved between its modules (7.2 has no
                # ``psutil._common.puids``), and only where the system is not Windows
                # is this ever called.
                me = os.getuid()
                return _Uids(*[me if own else me + 1] * 3)

        monkeypatch.setattr(psutil, "Process", Process)

    return answer


@pytest.fixture
def stopped(monkeypatch):
    """What would have been stopped. Nothing is."""
    pids = []
    monkeypatch.setattr(local, "_kill_tree", lambda pid, *, force: pids.append(pid))
    monkeypatch.setattr(local, "_STOP_WAIT_S", {False: 0.0, True: 0.0})
    return pids


@pytest.fixture
def worker(tmp_path, monkeypatch):
    """A live stand-in worker of a run folder, that ignores the cancel marker. It is
    given a moment, not two seconds, to end by itself before it is forced."""
    monkeypatch.setattr(local, "_STOP_WAIT_S", {False: 0.1, True: 10.0})
    run_dir = tmp_path / "run_001"
    proc = queue_stand_in.sleeper(tmp_path, str(run_dir))
    queue_files.write_job_json(run_dir, "running", pid=proc.pid)
    yield run_dir, proc
    if proc.poll() is None:
        _KILL_TREE(proc.pid, force=True)
    proc.wait(timeout=10)


# --- whose process is it -------------------------------------------------------------- #
def test_the_runs_own_process_lives_and_may_be_stopped(answers):
    answers(WORKER)
    assert local._is_our_worker(1, RUN_DIR)
    assert local._may_stop(1, RUN_DIR)


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param(["python", "-m", "something_else"], id="another-program"),
        pytest.param(["tail", "-f", f"{RUN_DIR}/worker.log"], id="has-its-log-open"),
        pytest.param([*WORKER[:-1], f"{RUN_DIR}0"], id="a-longer-run-name"),
        pytest.param(psutil.NoSuchProcess(1), id="ended-a-moment-ago"),
        pytest.param(psutil.ZombieProcess(1), id="ended-and-not-collected"),
        pytest.param(psutil.AccessDenied(1), id="another-users"),
        pytest.param([], id="nothing-shown"),
    ],
)
def test_any_other_process_is_neither(answers, answer):
    answers(answer)
    assert not local._is_our_worker(1, RUN_DIR)
    assert not local._may_stop(1, RUN_DIR)


def test_a_read_that_fails_lets_a_process_live_and_never_stops_it(answers):
    """The two askers part here. ``False`` for the first is how a re-submit stacks a
    second worker onto a live one; ``True`` for the second ends another program."""
    answers(OSError("the read failed"))
    assert local._is_our_worker(1, RUN_DIR)
    assert not local._may_stop(1, RUN_DIR)


@pytest.mark.skipif(os.name == "nt", reason="Windows shows a user all their own")
def test_a_refusal_of_this_users_own_process_is_a_read_that_failed(answers):
    answers(psutil.AccessDenied(1), own=True)
    assert local._is_our_worker(1, RUN_DIR)
    assert not local._may_stop(1, RUN_DIR)


def test_no_program_is_started_to_read_a_command_line(monkeypatch, answers):
    """The queue's scheduler asks for every process it follows, in its one loop. A
    PowerShell a time, it answered nobody for more than ten seconds; and a program that
    is missing or hangs is one more way of not knowing."""

    def _started(*_args, **_kwargs):
        raise AssertionError("a process was started")

    answers(WORKER)
    monkeypatch.setattr(subprocess, "run", _started)
    monkeypatch.setattr(subprocess, "Popen", _started)
    assert local._is_our_worker(1, RUN_DIR)


# --- nothing else is ever stopped ------------------------------------------------------ #
def _somebody_elses() -> int:
    """A live process that is not this user's to stop: Windows' System process, or the
    first process of any other system."""
    return 4 if os.name == "nt" else 1


@pytest.mark.parametrize("read_fails", [False, True])
def test_a_job_whose_number_went_to_a_system_process_stops_nothing(
    tmp_path, monkeypatch, stopped, read_fails
):
    """A restart cut the job off, and the system gave its number away."""
    pid = _somebody_elses()
    assert local.pid_alive(pid)
    run_dir = tmp_path / "run_001"
    queue_files.write_job_json(run_dir, "running", pid=pid)
    if read_fails:
        monkeypatch.setattr(local, "_arguments", lambda pid: None)
        with pytest.raises(StillRunningError, match="could not tell"):
            local.cancel_run_dir(run_dir, grace_s=0.0)
        with pytest.raises(StillRunningError, match="could not tell"):
            local.kill_coordinator(run_dir, pid)
        assert rundir.read_status(run_dir) is JobStatus.RUNNING
    else:
        local.cancel_run_dir(run_dir, grace_s=0.0)
        local.kill_coordinator(run_dir, pid)
        assert rundir.read_status(run_dir) is JobStatus.CANCELLED
    assert stopped == []


def test_whose_process_it_is_is_asked_again_right_before_it_is_stopped(
    tmp_path, monkeypatch, stopped
):
    """The worker ends while the cancel waits for it, and its number goes to another
    program at once, so the pid never reads as gone."""
    run_dir = tmp_path / "run_001"
    queue_files.write_job_json(run_dir, "running", pid=os.getpid())
    answers = iter([[*WORKER[:-1], str(run_dir)]])
    monkeypatch.setattr(local, "_arguments", lambda pid: next(answers, ["an-editor"]))
    local.cancel_run_dir(run_dir, grace_s=1.0)
    assert stopped == []
    assert rundir.read_status(run_dir) is JobStatus.CANCELLED


@pytest.mark.skipif(os.name == "nt", reason="process groups are POSIX's")
def test_a_process_in_somebody_elses_group_is_stopped_alone(monkeypatch):
    sent = []
    monkeypatch.setattr(os, "killpg", lambda group, sig: sent.append(("group", group)))
    monkeypatch.setattr(os, "kill", lambda pid, sig: sent.append(("one", pid)))
    monkeypatch.setattr(os, "getpgid", lambda pid: 100)
    local._kill_tree(100, force=True)
    local._kill_tree(101, force=True)
    assert sent == [("group", 100), ("one", 101)]


@pytest.mark.skipif(os.name != "nt", reason="Windows reuses a number at once")
def test_a_number_is_not_given_away_while_it_is_held():
    """``processes.held`` around the question and the stop. A number is given away only
    once nothing can be opened by it: it still can while it is held, after its process
    has ended and nobody else keeps it."""
    import _winapi

    def names_a_process(pid):
        try:
            _winapi.CloseHandle(_winapi.OpenProcess(0x1000, False, pid))
        except OSError:
            return False
        return True

    proc = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
    with processes.held(proc.pid):
        proc.communicate(b"\n")
        proc._handle.Close()  # the handle Popen itself keeps
        assert not processes.windows_process_running(proc.pid)
        assert names_a_process(proc.pid)
    assert not names_a_process(proc.pid)


# --- the cancel reaches the job -------------------------------------------------------- #
def _fails(error):
    def fail(*_args, **_kwargs):
        raise error

    return fail


@pytest.mark.parametrize(
    "broken",
    [
        pytest.param(
            lambda m: m.setattr(queue_store, "ask", _fails(OSError(28, "disk full"))),
            id="the-queue-cannot-be-written",
        ),
        pytest.param(
            lambda m: m.setattr(queue_store, "ask", _fails(CodeCopyError("no copy"))),
            id="no-scheduler-can-be-started",
        ),
        pytest.param(
            lambda m: m.setattr(queue_store, "ask", _fails(QueueRefusedError("no"))),
            id="the-queue-refuses",
        ),
        pytest.param(
            lambda m: m.setattr(
                queue_store, "entry_of_run_dir", _fails(OSError("unreadable"))
            ),
            id="the-queue-cannot-be-read",
        ),
        pytest.param(
            lambda m: m.setattr(
                rundir, "request_cancel", _fails(OSError(28, "disk full"))
            ),
            id="the-marker-cannot-be-written",
        ),
    ],
)
def test_nothing_on_the_way_keeps_a_cancel_from_the_worker(monkeypatch, worker, broken):
    run_dir, proc = worker
    monkeypatch.setattr(
        queue_store, "entry_of_run_dir", lambda folder: {"id": "q1", "steps": []}
    )
    monkeypatch.setattr(queue_store, "ask", lambda *args, **kwargs: {"ok": True})
    broken(monkeypatch)
    local.cancel_run_dir(run_dir, grace_s=0.0)
    assert proc.wait(timeout=5) is not None
    assert rundir.read_status(run_dir) is JobStatus.CANCELLED


def test_a_job_whose_file_cannot_be_read_is_found_and_stopped(worker):
    run_dir, proc = worker
    (run_dir / "job.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError):  # what could not be recorded is said
        local.cancel_run_dir(run_dir, grace_s=0.0)
    assert proc.wait(timeout=5) is not None


def test_a_job_that_could_not_be_stopped_is_not_recorded_as_cancelled(worker, stopped):
    run_dir, proc = worker
    with pytest.raises(StillRunningError, match="still runs"):
        local.cancel_run_dir(run_dir, grace_s=0.0)
    assert set(stopped) == {proc.pid}
    assert proc.poll() is None
    assert rundir.read_status(run_dir) is JobStatus.RUNNING


@pytest.fixture
def run_again(tmp_path, monkeypatch):
    """A job a restart cut off, run again as a new run (``DESIGN_PLAN.md`` §6
    *Restarts*): the worker was started on the cut-off run's folder with
    ``--restarted``, made the new run, marked the cut-off one ``failed`` naming it, and
    carries on in the new folder, where its pid is. Its command line still has the
    cut-off run's folder."""
    monkeypatch.setattr(local, "_STOP_WAIT_S", {False: 0.1, True: 10.0})
    cut_off, new = tmp_path / "analysis" / "an_01", tmp_path / "analysis" / "an_02"
    proc = queue_stand_in.sleeper(
        tmp_path, str(cut_off), executor_worker.RESTARTED_FLAG
    )
    queue_files.write_job_json(cut_off, "running", pid=proc.pid)
    rundir.set_status(
        cut_off,
        JobStatus.FAILED,
        error=executor_worker.RUN_AGAIN_TEXT.format(new_id="an_02"),
    )
    queue_files.write_job_json(new, "running", pid=proc.pid)
    yield cut_off, new, proc
    if proc.poll() is None:
        _KILL_TREE(proc.pid, force=True)
    proc.wait(timeout=10)


def test_a_job_run_again_after_a_restart_can_be_cancelled(run_again):
    """Its pid is in the new run's folder and its command line has the old one, so it
    passed for another program's: a cancel wrote ``cancelled`` and stopped nothing."""
    _cut_off, new, proc = run_again
    local.cancel_run_dir(new, grace_s=0.0)
    assert proc.poll() is not None, "recorded as cancelled, and still running"
    assert rundir.read_status(new) is JobStatus.CANCELLED


def test_a_job_run_again_after_a_restart_is_alive_in_its_new_folder(run_again):
    """The other asker of the same question: a backstop that took the worker for gone
    would fail a run that is running."""
    cut_off, new, proc = run_again
    assert local.worker_alive(new)
    assert local.live_process_pid(new) == proc.pid
    assert local.worker_alive(cut_off)  # the folder it was started on is still its


def test_a_restarted_worker_of_some_other_run_is_not_this_runs(run_again, stopped):
    """The folder on its command line has to say that it was run again as this run:
    a third run of the same kind, whose record names the same pid, is not it."""
    cut_off, new, proc = run_again
    third = new.parent / "an_03"
    queue_files.write_job_json(third, "running", pid=proc.pid)
    assert not local.worker_alive(third)
    local.cancel_run_dir(third, grace_s=0.0)
    assert stopped == [] and proc.poll() is None
    # A cut-off run that was not run again is no evidence either.
    rundir.set_status(cut_off, JobStatus.FAILED, error="ValueError: no frames")
    assert not local._may_stop(proc.pid, new)


def test_a_run_again_whose_cut_off_folder_is_gone_is_left_running_and_said(
    run_again, stopped
):
    """The cut-off run was deleted, so nothing says which run its worker went on as.
    Not knowing is a no for a stop, and the cancel says that it stopped nothing."""
    cut_off, new, proc = run_again
    shutil.rmtree(cut_off)
    assert local.worker_alive(new)
    with pytest.raises(StillRunningError, match="could not tell"):
        local.cancel_run_dir(new, grace_s=0.0)
    assert stopped == [] and proc.poll() is None
    assert rundir.read_status(new) is JobStatus.RUNNING


def test_one_recording_that_the_queue_was_not_told_of_is_an_error(monkeypatch):
    """Its run goes on, so nothing but the queue would keep it from being started."""
    monkeypatch.setattr(queue_store, "ask", _fails(OSError(28, "disk full")))
    assert queue_store.tell_cancel("q1") is False
    with pytest.raises(OSError):
        queue_store.tell_cancel("q1", recording_id="recording_001")


# --- and no other way to stop a process is written ------------------------------------- #
_STOPS = {
    "_kill_tree",
    "killpg",
    "kill",
    "terminate",
    "send_signal",
    "TerminateProcess",
}
#: Every place in ``detail/`` that stops a process, and why it may.
_MAY_STOP = {
    ("executor/local.py", "_kill_tree"): "the one way a process is stopped",
    ("executor/local.py", "_stop_and_wait"): "asks whose it is right before",
    ("executor/local.py", "_alive"): "signal 0: a question, not a stop",
    ("executor/local.py", "start_detached"): "a process it started this moment",
    ("executor/local.py", "_stop_unreturned"): "a process it started this moment",
    ("executor/local.py", "_reap"): "its own child, by its Popen",
}


def _stops_in(source: str) -> set[str]:
    """The functions of ``source`` that call something that stops a process."""
    found = set()

    def walk(node, function):
        for child in ast.iter_child_nodes(node):
            inside = function
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                inside = child.name
            if isinstance(child, ast.Call):
                name = getattr(child.func, "attr", getattr(child.func, "id", None))
                if name in _STOPS:
                    found.add(inside)
            walk(child, inside)

    walk(ast.parse(source), "<module>")
    return found


def test_every_stop_of_a_process_is_one_that_was_judged():
    package = pathlib.Path(local.__file__).parents[1]
    found = {
        (path.relative_to(package).as_posix(), function)
        for path in package.rglob("*.py")
        for function in _stops_in(path.read_text(encoding="utf-8-sig"))
    }
    assert found == set(_MAY_STOP), (
        "a process is stopped by its number somewhere new. Stop it through "
        "local._stop_and_wait, which asks whose process it is right before"
    )


def test_the_scan_would_catch_a_stop():
    assert _stops_in("def f():\n    os.kill(pid, 9)") == {"f"}
    assert _stops_in("def f():\n    psutil.Process(pid).terminate()") == {"f"}
    assert _stops_in("def f():\n    read(pid)") == set()
