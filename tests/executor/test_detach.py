"""The launcher that makes the job queue's scheduler its own root on Windows
(``DESIGN_PLAN.md`` §6 *The job queue*, *The scheduler process*: its own root).

The class: **a process meant to outlive every run, started as a child of one run's
process.** On Windows a cancel is ``taskkill /T``, which ends a process and everything it
started, whatever the process groups. A scheduler that a coordinator had started would
end with that coordinator's cancel, and with it every process the scheduler had started
since, for other runs. Nothing fails where the scheduler is started: the fault shows days
later, as runs that stop for no reason anyone can find. So on Windows a scheduler is
started by a launcher (``detail/executor/detach.py``) that ends at once: the scheduler's
recorded parent is then a process that is gone.

**What runs here, and what cannot.** CI and this suite's usual computers are not Windows.
Three things are tested on every system:

- the launcher's own rules, in this process: the command it starts, the creation flags a
  Windows start would pass (by value), the second try without ``CREATE_BREAKAWAY_FROM_JOB``,
  and the copy guard before anything is started;
- the whole path ``start_detached`` takes on Windows, with real processes: this file
  turns the launcher's path on (``local._needs_launcher``), and the launcher starts a
  stand-in the POSIX way, in a session of its own. So the pid read from the launcher's
  output, the in-use file written for it, the log and the failures are the real ones;
- ``start_scheduler`` returning the pid the launcher printed.

That a scheduler survives ``taskkill /T`` of the process tree it was started from is
``tests/executor/test_scheduler.py::
test_a_scheduler_a_runs_process_started_outlives_the_kill_of_that_run``, which shows it
for Windows only when it is run there. So does this file for the console window.
"""

import json
import os
import subprocess
import time
import types
from pathlib import Path

import psutil
import pytest

from detail.core import atomic
from detail.core import child_python
from detail.core import codefiles
from detail.core import processes
from detail.executor import detach
from detail.executor import local
from tests import code_stand_in

# --- the launcher's own rules -------------------------------------------------------- #

_CREATE_NEW_PROCESS_GROUP = 0x00000200
_CREATE_NO_WINDOW = 0x08000000
_CREATE_BREAKAWAY_FROM_JOB = 0x01000000


def test_the_creation_flags_of_a_process_started_as_its_own_root():
    own_root = _CREATE_NO_WINDOW | _CREATE_NEW_PROCESS_GROUP
    assert detach._own_root_kwargs(windows=True, breakaway=True) == {
        "creationflags": own_root | _CREATE_BREAKAWAY_FROM_JOB
    }
    assert detach._own_root_kwargs(windows=True, breakaway=False) == {
        "creationflags": own_root
    }
    # The values are Windows' own, wherever `subprocess` has the names.
    for name, value in (
        ("CREATE_NO_WINDOW", _CREATE_NO_WINDOW),
        ("CREATE_NEW_PROCESS_GROUP", _CREATE_NEW_PROCESS_GROUP),
        ("CREATE_BREAKAWAY_FROM_JOB", _CREATE_BREAKAWAY_FROM_JOB),
    ):
        assert getattr(subprocess, name, value) == value
    # Everywhere else a session of its own does it, and there is no job to leave.
    for breakaway in (True, False):
        assert detach._own_root_kwargs(windows=False, breakaway=breakaway) == {
            "start_new_session": True
        }


@pytest.fixture
def runs_its_copy(tmp_path, monkeypatch):
    """The copy guard is told this process runs the copy it was started from, as it is
    for a ``main`` a test calls in its own process."""
    code_stand_in.prepare_run(tmp_path, monkeypatch)


@pytest.fixture
def tries(monkeypatch):
    """Every start the launcher tries, as ``(command, breakaway)``, none of them real.
    ``tries.refusals`` is how many of the next tries fail as a job that lets no process
    leave it does."""
    found = types.SimpleNamespace(calls=[], refusals=0)

    def start(command, *, breakaway):
        found.calls.append((command, breakaway))
        if found.refusals:
            found.refusals -= 1
            raise PermissionError(5, "Access is denied")
        return types.SimpleNamespace(pid=4242)

    monkeypatch.setattr(detach, "_start", start)
    return found


def test_the_launcher_starts_the_module_it_is_given_and_prints_its_pid(
    runs_its_copy, tries, capsys
):
    assert detach.main(["some.module", "/a/queue", "--flag"]) == 0
    command = child_python.module_command("some.module", "/a/queue", "--flag")
    assert command == [
        child_python.interpreter(),
        "-P",
        "-m",
        "some.module",
        "/a/queue",
        "--flag",
    ]
    # One start, asking to leave the job this process runs in.
    assert tries.calls == [(command, True)]
    printed = capsys.readouterr()
    assert printed.out == "4242\n"
    assert printed.err == ""


def test_a_job_that_lets_no_process_leave_gets_a_second_start_without_the_flag(
    runs_its_copy, tries, capsys
):
    tries.refusals = 1
    assert detach.main(["some.module", "/a/queue"]) == 0
    command = child_python.module_command("some.module", "/a/queue")
    assert tries.calls == [(command, True), (command, False)]
    assert capsys.readouterr().out == "4242\n"


def test_a_start_that_fails_without_the_flag_too_is_the_launchers_failure(
    runs_its_copy, tries, capsys
):
    tries.refusals = 2
    with pytest.raises(PermissionError, match="Access is denied"):
        detach.main(["some.module"])
    assert [breakaway for _command, breakaway in tries.calls] == [True, False]
    assert capsys.readouterr().out == ""  # no pid named for a process that is not there


def test_the_launcher_checks_its_copy_before_it_starts_anything(
    monkeypatch, tries, capsys
):
    monkeypatch.delenv(codefiles.COPY_ENV, raising=False)
    assert detach.main(["some.module"]) == 1
    assert tries.calls == []
    printed = capsys.readouterr()
    assert printed.out == ""
    assert printed.err == (
        "This process was not started from a run's copy of Detail's code.\n"
    )


def test_the_launcher_needs_a_module_to_start(tries):
    with pytest.raises(SystemExit) as usage:
        detach.main([])
    assert str(usage.value) == (
        "usage: python -m detail.executor.detach <module> [args...]"
    )
    assert tries.calls == []


# --- the path start_detached takes on Windows, with real processes -------------------- #

#: The stand-in for the scheduler. argv: a folder. It writes what it is to ``told.json``
#: there, in one step, then stays alive for as long as the folder holds a file ``hold``.
_STAND_IN = """
import json, os, sys, time
folder = sys.argv[1]
told = {"pid": os.getpid(), "argv": sys.argv[1:], "env": dict(os.environ)}
told["window"] = False
if os.name == "nt":
    import ctypes
    # Whether there is one, not whether it is shown yet: a terminal takes a moment.
    told["window"] = bool(ctypes.windll.kernel32.GetConsoleWindow())
with open(os.path.join(folder, "told.json.tmp"), "w", encoding="utf-8") as handle:
    json.dump(told, handle)
os.replace(os.path.join(folder, "told.json.tmp"), os.path.join(folder, "told.json"))
print("the stand-in ran", flush=True)
deadline = time.monotonic() + 120
while os.path.exists(os.path.join(folder, "hold")) and time.monotonic() < deadline:
    time.sleep(0.01)
"""

#: Launchers that go wrong, each in its own way. argv: what a launcher is given.
_BAD_LAUNCHERS = {
    "launcher_that_fails": "import sys\nprint('it went wrong', file=sys.stderr)\n"
    "sys.exit(3)\n",
    "launcher_that_names_nothing": "print('started it, I think')\n",
    "launcher_that_hangs": "import time\ntime.sleep(120)\n",
}


@pytest.fixture
def stand_ins(tmp_path, monkeypatch):
    """The stand-in modules, importable by every process the test starts."""
    folder = tmp_path / "stand_ins"
    folder.mkdir()
    (folder / "scheduler_stand_in.py").write_text(_STAND_IN, encoding="utf-8")
    for name, source in _BAD_LAUNCHERS.items():
        (folder / f"{name}.py").write_text(source, encoding="utf-8")
    monkeypatch.setenv(
        "PYTHONPATH", code_stand_in.path_with(folder, os.environ.get("PYTHONPATH"))
    )
    return folder


@pytest.fixture
def launchers(monkeypatch):
    """The launcher's path turned on, as on Windows, and every ``Popen`` the module
    registers during the test (the launchers), each ended and reaped afterwards."""
    monkeypatch.setattr(local, "_needs_launcher", lambda: True)
    found: list[subprocess.Popen] = []
    real = local._own_child

    def own_child(proc):
        found.append(proc)
        return real(proc)

    monkeypatch.setattr(local, "_own_child", own_child)
    yield found
    for proc in found:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=code_stand_in.WAIT_S)


@pytest.fixture
def launched():
    """The pids of what launchers started in this test, to end when it is over: no
    child of this process, so nothing else would."""
    pids: list[int] = []
    yield pids
    for pid in pids:
        _end(pid)


def _end(pid: int) -> None:
    try:
        process = psutil.Process(pid)
        process.kill()
    except psutil.NoSuchProcess:
        return
    process.wait(timeout=code_stand_in.WAIT_S)


def _gone(pid: int) -> bool:
    return processes.process_start(pid) is None


def _queue_folder(tmp_path: Path, *, held: bool) -> Path:
    folder = tmp_path / "queue"
    folder.mkdir()
    if held:
        (folder / "hold").write_text("", encoding="utf-8")
    return folder


def _start(folder: Path, **kwargs) -> subprocess.Popen:
    """``start_detached`` for a scheduler whose module is the stand-in."""
    given = {
        "code": code_stand_in.session_copy(),
        "experiment_dir": None,
        "runner_modules": (),
        "log_path": folder / "scheduler.log",
        "kind": "scheduler",
        **kwargs,
    }
    return local.start_detached("scheduler_stand_in", [str(folder)], **given)


def _told(folder: Path) -> dict:
    """What the stand-in started into ``folder`` wrote down."""
    path = folder / "told.json"
    code_stand_in.until(path.exists, "the stand-in to write what it is")
    return json.loads(atomic.read_text(path))


def _in_use_pids(code) -> set[int]:
    folder = code.root.parent / "in_use"
    if not folder.is_dir():
        return set()
    return {int(path.name.split("-")[0]) for path in folder.iterdir()}


def test_through_the_launcher_a_scheduler_is_no_child_of_the_process_that_started_it(
    tmp_path, stand_ins, launchers, launched
):
    code = code_stand_in.session_copy()
    folder = _queue_folder(tmp_path, held=True)
    in_use_before = _in_use_pids(code)

    proc = _start(folder)

    # What was started is the launcher, from the copy, told what to start.
    assert proc.args == [
        code.python,
        "-P",
        "-m",
        "detail.executor.detach",
        "scheduler_stand_in",
        str(folder),
    ]
    assert launchers == [proc]
    # It has ended by the time the call returns, and named what it started.
    assert proc.returncode == 0
    assert proc.stdout.closed
    pid = local._LAUNCHED[proc]
    launched.append(pid)
    told = _told(folder)
    assert code_stand_in.is_process(told["pid"], started=pid) and pid != proc.pid
    assert told["window"] is False, "a console window on the user's screen"
    assert told["argv"] == [str(folder)]

    # The scheduler runs on, with a parent that is gone: no child of this process, and
    # (POSIX) the leader of a session of its own.
    scheduler = psutil.Process(pid)
    assert scheduler.is_running()
    assert scheduler.ppid() not in (os.getpid(), proc.pid)
    if os.name != "nt":
        assert os.getsid(pid) == pid
        assert os.getsid(pid) != os.getsid(os.getpid())

    # It is a process started from the copy like any other: told its copy, kept by an
    # in-use file of its own, and nothing of a run.
    env = told["env"]
    assert env["DETAIL_CODE_COPY"] == str(code.root)
    assert env["PYTHONPATH"].split(os.pathsep)[0] == str(code.root)
    assert "DETAIL_EXPERIMENT_DIR" not in env
    assert "DETAIL_RUNNER_MODULES" not in env
    new_in_use = _in_use_pids(code) - in_use_before
    assert pid in new_in_use, "the in-use file is the scheduler's"
    assert proc.pid not in new_in_use, "and not the launcher's, which has ended"

    # Its output is in the log the call named, though the launcher's own went to a pipe.
    (folder / "hold").unlink()
    code_stand_in.until(lambda: _gone(pid), "the stand-in to end")
    log = (folder / "scheduler.log").read_text(encoding="utf-8-sig")
    assert "===== attempt started" in log
    assert "the stand-in ran" in log


def test_start_scheduler_returns_the_pid_the_launcher_printed(
    tmp_path, monkeypatch, stand_ins, launchers, launched
):
    monkeypatch.setattr(local, "SCHEDULER_MODULE", "scheduler_stand_in")
    monkeypatch.setattr(local, "_SPAWNED_SCHEDULERS", [])
    folder = _queue_folder(tmp_path, held=True)

    pid = local.start_scheduler(folder, code=code_stand_in.session_copy())
    launched.append(pid)

    (launcher,) = launchers
    assert pid != launcher.pid
    assert code_stand_in.is_process(_told(folder)["pid"], started=pid)
    assert psutil.Process(pid).is_running()
    # Nothing is kept: the launcher has ended, and the scheduler is no child to reap.
    assert local._SPAWNED_SCHEDULERS == []
    assert launcher not in local._LAUNCHED
    assert (folder / "scheduler.log").exists()


@pytest.mark.parametrize(
    "launcher, status",
    [
        ("launcher_that_fails", 3),
        ("launcher_that_names_nothing", 0),
    ],
)
def test_a_launcher_that_names_no_process_is_a_start_that_failed(
    tmp_path, monkeypatch, stand_ins, launchers, launcher, status
):
    monkeypatch.setattr(local, "_LAUNCHER_MODULE", launcher)
    code = code_stand_in.session_copy()
    folder = _queue_folder(tmp_path, held=False)
    in_use_before = _in_use_pids(code)
    log = folder / "scheduler.log"

    with pytest.raises(OSError) as failed:
        _start(folder)

    assert str(failed.value) == (
        "Detail's launcher could not start scheduler_stand_in: it ended with status "
        f"{status} and named no process. See {log} for why."
    )
    (proc,) = launchers
    assert proc.poll() is not None
    assert proc.stdout.closed
    assert proc.pid not in _in_use_pids(code) - in_use_before
    if launcher == "launcher_that_fails":
        # Why it failed is where the message points: its error output is the log.
        assert "it went wrong" in log.read_text(encoding="utf-8-sig")


def test_a_launcher_that_does_not_end_is_stopped_and_the_start_fails(
    tmp_path, monkeypatch, stand_ins, launchers
):
    monkeypatch.setattr(local, "_LAUNCHER_MODULE", "launcher_that_hangs")
    monkeypatch.setattr(local, "_LAUNCHER_WAIT_S", 0.5)
    folder = _queue_folder(tmp_path, held=False)
    began = time.monotonic()

    with pytest.raises(OSError) as failed:
        _start(folder)

    assert time.monotonic() - began < 60, "the start waited out the launcher"
    assert str(failed.value) == (
        "Detail's launcher did not start scheduler_stand_in within 0.5 seconds. "
        f"See {folder / 'scheduler.log'} for why."
    )
    (proc,) = launchers
    assert proc.poll() is not None, "the launcher outlived the start that failed"
    assert proc.stdout.closed


def test_a_scheduler_whose_in_use_file_cannot_be_written_is_not_left_running(
    tmp_path, monkeypatch, stand_ins, launchers, launched
):
    """The launcher has ended and the scheduler is no part of its tree, so stopping the
    launcher's tree stops nothing: the scheduler is stopped by its own pid (the class of
    #260: a start that fails must leave nothing running)."""
    recorded: list[int] = []

    def refuse(code, pid):
        recorded.append(pid)
        launched.append(pid)
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(local.code_copies, "record_in_use", refuse)
    folder = _queue_folder(tmp_path, held=True)

    with pytest.raises(OSError, match="No space left"):
        _start(folder)

    (launcher,) = launchers
    (pid,) = recorded
    assert pid != launcher.pid
    code_stand_in.until(lambda: _gone(pid), "the scheduler of the failed start to end")
    assert launcher not in local._LAUNCHED


def test_a_failed_start_leaves_a_process_alone_that_is_not_its_scheduler(
    tmp_path, monkeypatch, stand_ins, launchers, launched
):
    """The scheduler is no child of this process, so its number is free to be given to
    another program once it has ended, and that program must not be stopped for it. The
    number is given away here by having the launcher name another process."""
    stopped: list[int] = []
    monkeypatch.setattr(local, "_kill_tree", lambda pid, *, force: stopped.append(pid))
    real = local._launched_pid

    def names_this_process(launcher, module, log_path):
        launched.append(real(launcher, module, log_path))
        return os.getpid()

    def refuse(code, pid):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(local, "_launched_pid", names_this_process)
    monkeypatch.setattr(local.code_copies, "record_in_use", refuse)

    with pytest.raises(OSError, match="No space left"):
        _start(_queue_folder(tmp_path, held=False))

    (launcher,) = launchers
    assert stopped == [launcher.pid]
