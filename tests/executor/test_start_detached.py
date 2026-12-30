"""What a process of a run is told when it starts (``DESIGN_PLAN.md`` §6
*`local.start_detached`*, *A run keeps its code*).

A run's process learns four things from its environment: the copy of the code it runs,
its experiment, the runner modules to import and, for a coordinator's worker, the run's
record of libraries. The process that starts it has the same four variables in its own
environment, about its own run or about nothing at all. So the rule is that **none of
them is ever inherited**: ``start_detached`` sets three from its arguments, and the
fourth reaches a process only when its caller names it.

A unit test of ``copy_process_env`` can show the dictionary is built right. It cannot
show that the dictionary is what a started process finds, so each test here starts a
stand-in process that writes down the environment it was really given.

**How it writes its log** is told the same way. A run's process has no console: its output
goes to a file, and Python then takes the encoding from the locale. On Windows that is
cp1252, where printing one character it lacks raises, so a backend's progress line ended
the job. It is the class ``tests/test_console.py`` guards for a command, in the processes
no command's ``main`` reaches.
"""

import contextlib
import dataclasses
import json
import os
import re
import shlex
import signal
import subprocess
import time
from pathlib import Path

import psutil
import pytest

from detail.core import atomic
from detail.core import child_python
from detail.core import codefiles
from detail.executor import local
from detail.executor import rundir
from detail.executor.runners import JOB_RUNNERS
from detail.executor.runners import register_runner
from detail.storage import code_copies
from detail.storage import distill_runs as distill_store
from detail.storage import runs as runs_store
from tests import code_stand_in

#: Hang detector for a stand-in to write what it was told, which takes it a moment.
_TIMEOUT_S = 60.0


def _is_the_started_process(proc: subprocess.Popen, own_pid: int) -> bool:
    """Whether the process that reported ``own_pid`` is the one ``proc`` started.

    Its own id is not always the id its starter holds: in a uv environment on Windows,
    ``python.exe`` is a launcher and the interpreter is its child. The in-use file is
    written for the starter's id, which is right (the launcher lives as long as its
    child, and killing it ends the child), so nothing may compare the two as equal.
    """
    if own_pid == proc.pid:
        return True
    return own_pid in {child.pid for child in psutil.Process(proc.pid).children()}


#: The stand-in process. argv: a folder. It writes what it was started with to
#: ``told.json`` there, in one step, then stays alive for as long as the folder holds a
#: file named ``hold``.
_PROBE = """
import json, os, sys, time
folder = sys.argv[1]
told = {
    "env": dict(os.environ),
    "pid": os.getpid(),
    "argv": sys.argv[1:],
    "safe_path": bool(sys.flags.safe_path),
    "cwd": os.getcwd(),
}
with open(os.path.join(folder, "told.json.tmp"), "w", encoding="utf-8") as handle:
    json.dump(told, handle)
os.replace(os.path.join(folder, "told.json.tmp"), os.path.join(folder, "told.json"))
print("probe ran")
deadline = time.monotonic() + 120
while os.path.exists(os.path.join(folder, "hold")) and time.monotonic() < deadline:
    time.sleep(0.01)
"""

#: A value for each variable a run's process is told through, as a process that was
#: itself started for some other run would hold them. The names are written out: they
#: are what a process of a run reads.
_STALE = {
    "DETAIL_CODE_COPY": "/another/run/copy",
    "DETAIL_EXPERIMENT_DIR": "/another/run/experiment",
    "DETAIL_LIBRARIES_FILE": "/another/run/libraries.yaml",
    "DETAIL_RUNNER_MODULES": "stale_a,stale_b",
}

#: What a child finds in its environment that nothing gave it. Left out of both sides
#: when a whole environment is compared.
_ADDED_IN_THE_CHILD = {
    # Python sets it for itself as it starts when the locale is the C locale (PEP 538).
    "LC_CTYPE",
    # macOS gives it to a process that has none.
    "__CF_USER_TEXT_ENCODING",
}


@dataclasses.dataclass
class _Start:
    """One call of ``start_detached``: what it was given, what ``copy_process_env`` made
    of the same arguments at that moment, and the process it returned."""

    module: str
    args: list[str]
    kwargs: dict
    expected_env: dict[str, str]
    proc: subprocess.Popen


def _end(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        if os.name == "nt":
            proc.kill()
        else:
            os.kill(proc.pid, signal.SIGKILL)
    proc.wait(timeout=30)


@pytest.fixture
def starts(monkeypatch):
    """Every process started through ``start_detached`` during the test, however it was
    reached, each ended and reaped when the test is over."""
    real = local.start_detached
    found: list[_Start] = []

    def start_detached(module, args, **kwargs):
        # Asked before the start, in the same breath: the environment of the test's own
        # process is one of the inputs, and pytest changes it between a test's phases.
        expected = local.copy_process_env(
            kwargs["code"],
            experiment_dir=kwargs["experiment_dir"],
            runner_modules=kwargs["runner_modules"],
            env=kwargs.get("env"),
        )
        proc = real(module, args, **kwargs)
        found.append(_Start(module, list(args), kwargs, expected, proc))
        return proc

    monkeypatch.setattr(local, "start_detached", start_detached)
    yield found
    for start in found:
        _end(start.proc)
        # Drops the handle `spawn_coordinator` kept; nothing to do for any other.
        local.reap_coordinator(start.proc.pid)


@pytest.fixture
def probe(tmp_path, monkeypatch):
    """The stand-in module ``env_probe``, importable by every process the test starts:
    its folder is on this process's ``PYTHONPATH``, which a started process inherits."""
    folder = tmp_path / "probe_pkg"
    folder.mkdir()
    (folder / "env_probe.py").write_text(_PROBE, encoding="utf-8")
    inherited = os.environ.get("PYTHONPATH")
    monkeypatch.setenv(
        "PYTHONPATH", f"{folder}{os.pathsep}{inherited}" if inherited else str(folder)
    )
    return folder


@pytest.fixture
def stale(monkeypatch):
    """This process holds every variable of a run, about some other run.

    The one place a test sets these four by hand, ``DETAIL_CODE_COPY`` included: the
    point of the tests that ask for this is that the values are *not* passed on. A test
    that needs a run's process to find its copy uses ``tests/code_stand_in.py``.
    """
    assert set(_STALE) == set(local.RUN_ENV_VARIABLES)
    for name, value in _STALE.items():
        monkeypatch.setenv(name, value)
    return dict(_STALE)


def _folder(tmp_path: Path, name: str) -> Path:
    folder = tmp_path / name
    folder.mkdir(parents=True)
    return folder


def _told(folder: Path, proc: subprocess.Popen) -> dict:
    """What the stand-in started into ``folder`` wrote down."""
    path = folder / "told.json"
    deadline = time.monotonic() + _TIMEOUT_S
    while not path.exists():
        if proc.poll() not in (None, 0):
            raise AssertionError(f"the stand-in failed with status {proc.returncode}")
        assert time.monotonic() < deadline, "the stand-in never wrote what it was told"
        time.sleep(0.01)
    # Through the retrying read: on Windows a file another process has just moved into
    # place can refuse a read for an instant.
    return json.loads(atomic.read_text(path))


def _start_probe(tmp_path: Path, name: str, **kwargs) -> tuple[Path, subprocess.Popen]:
    """Start the stand-in directly, with ``kwargs`` over arguments that say nothing."""
    folder = _folder(tmp_path, name)
    given = {
        "code": code_stand_in.session_copy(),
        "experiment_dir": tmp_path / "experiment",
        "runner_modules": (),
        "log_path": folder / "probe.log",
        **kwargs,
    }
    return folder, local.start_detached("env_probe", [str(folder)], **given)


# --- the four variables of a run ---------------------------------------------------- #


def test_a_process_is_told_its_run_by_the_arguments_and_inherits_the_rest(
    tmp_path, monkeypatch, probe, starts, stale
):
    monkeypatch.setenv("PROBE_UNRELATED", "kept")
    code = code_stand_in.session_copy()
    experiment = tmp_path / "experiment"

    folder, proc = _start_probe(
        tmp_path, "one", experiment_dir=experiment, runner_modules=("mod_a", "mod_b")
    )

    env = _told(folder, proc)["env"]
    assert env["DETAIL_CODE_COPY"] == str(code.root)
    assert env["DETAIL_EXPERIMENT_DIR"] == str(experiment)
    assert env["DETAIL_RUNNER_MODULES"] == "mod_a,mod_b"
    assert "DETAIL_LIBRARIES_FILE" not in env
    # Nothing of the other run got through under any name.
    assert not set(stale.values()) & set(env.values())
    assert env["PATH"] == os.environ["PATH"]
    assert env["PROBE_UNRELATED"] == "kept"
    # The copy first, then the path this process had, as it was.
    assert env["PYTHONPATH"] == str(code.root) + os.pathsep + os.environ["PYTHONPATH"]
    assert env["PYTHONPATH"].split(os.pathsep)[1] == str(probe)


def test_no_runner_modules_sets_the_variable_empty(tmp_path, probe, starts, stale):
    folder, proc = _start_probe(tmp_path, "one", runner_modules=())
    env = _told(folder, proc)["env"]
    # Set, and empty: left unset, the process would be no better told than by a
    # leftover value, and here it would have been "stale_a,stale_b".
    assert env.get("DETAIL_RUNNER_MODULES") == ""


def test_the_callers_variables_come_after_the_inherited_and_before_the_arguments(
    tmp_path, monkeypatch, stale
):
    # The order the environment is built in, a later step winning. No process: the
    # tests around this one show that a started process finds exactly this dictionary.
    monkeypatch.setenv("PROBE_UNRELATED", "inherited")
    monkeypatch.setenv("PROBE_UNTOUCHED", "inherited")
    monkeypatch.setenv("PYTHONPATH", "inherited_path")
    code = code_stand_in.session_copy()
    before = dict(os.environ)

    env = local.copy_process_env(
        code,
        experiment_dir=tmp_path / "experiment",
        runner_modules=["mod_a"],
        env={
            "DETAIL_LIBRARIES_FILE": "/this/run/libraries.yaml",
            "DETAIL_CODE_COPY": "/the/callers/copy",
            "DETAIL_EXPERIMENT_DIR": "/the/callers/experiment",
            "DETAIL_RUNNER_MODULES": "the_callers",
            "PROBE_UNRELATED": "the caller's",
            "PYTHONPATH": "the_callers_path",
        },
    )

    # Named by the caller, so passed on: the one way this variable reaches a process.
    assert env["DETAIL_LIBRARIES_FILE"] == "/this/run/libraries.yaml"
    # The caller's wins over what was inherited.
    assert env["PROBE_UNRELATED"] == "the caller's"
    assert env["PROBE_UNTOUCHED"] == "inherited"
    # The arguments win over the caller's.
    assert env["DETAIL_CODE_COPY"] == str(code.root)
    assert env["DETAIL_EXPERIMENT_DIR"] == str(tmp_path / "experiment")
    assert env["DETAIL_RUNNER_MODULES"] == "mod_a"
    assert env["PYTHONPATH"] == str(code.root) + os.pathsep + "the_callers_path"
    assert dict(os.environ) == before  # a copy is built; this process's is not changed


# --- the log --------------------------------------------------------------------------- #


def test_a_process_writes_its_log_in_utf8_whatever_its_starters_encoding(
    tmp_path, monkeypatch, probe, starts
):
    """The starter's encoding is a narrow one, as a Windows computer's is for a file, so
    this fails on every platform when the process is left to inherit it. The last
    character is one no encoding holds (half of a pair, as a badly named file has): it is
    spelled out, because a log line must not end the work it reports."""
    monkeypatch.setenv("PYTHONIOENCODING", "ascii")
    (probe / "env_probe.py").write_text(
        "import sys\n"
        "print('out \\u2192 Jos\\u00e9 \\udc81', flush=True)\n"
        "print('err \\u2192 Jos\\u00e9 \\udc81', file=sys.stderr, flush=True)\n",
        encoding="utf-8",
    )

    folder, proc = _start_probe(tmp_path, "one")

    assert proc.wait(timeout=_TIMEOUT_S) == 0
    lines = (folder / "probe.log").read_text(encoding="utf-8-sig").splitlines()
    assert lines[-2:] == ["out → José \\udc81", "err → José \\udc81"]


# --- the libraries record: to a coordinator's workers, and to nothing else ---------- #


@contextlib.contextmanager
def _worker_is_the_probe(monkeypatch):
    """``LocalExecutor.submit`` as it is, except that the module its worker runs is the
    stand-in: the real worker would run a job, and a later part of this feature makes it
    read the libraries record this test only names."""
    real = child_python.module_command

    def module_command(module, *args, python=None):
        assert module == "detail.executor.worker"
        return real("env_probe", *args, python=python)

    prior = JOB_RUNNERS.get("detection")
    register_runner(
        "detection", run_dir_for=lambda root, job: Path(root) / "runs" / job.job_id
    )(lambda *_args: None)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(local.child_python, "module_command", module_command)
            yield
    finally:
        if prior is not None:
            JOB_RUNNERS["detection"] = prior
        else:
            JOB_RUNNERS.pop("detection", None)


def _submit_a_worker(tmp_path, monkeypatch) -> Path:
    """Start a stand-in worker through ``LocalExecutor.submit``; its run folder."""
    experiment = tmp_path / "experiment"
    with _worker_is_the_probe(monkeypatch):
        executor = local.LocalExecutor(experiment)
        job_id = executor.submit(
            code_stand_in.detection_job(), code=code_stand_in.session_copy()
        )
    return experiment / "runs" / job_id


def _spawn_a_coordinator(tmp_path) -> Path:
    """Start a stand-in coordinator through ``spawn_coordinator``; its run folder."""
    run_dir = _folder(tmp_path, "experiment/runs/run_001")
    local.spawn_coordinator(
        run_dir, ("mod_a",), entrypoint="env_probe", code=code_stand_in.session_copy()
    )
    return run_dir


def test_a_worker_is_handed_the_libraries_record_of_the_process_that_submits_it(
    tmp_path, monkeypatch, probe, starts
):
    # This process stands in for a coordinator: it runs from a run's copy (which is how
    # `submit` knows a run's own process) and holds its run's record by name.
    libraries = str(tmp_path / "experiment" / "runs" / "run_001" / "libraries.yaml")
    monkeypatch.setenv("DETAIL_LIBRARIES_FILE", libraries)
    copy_root = code_stand_in.session_copy().root
    monkeypatch.setattr(codefiles, "running_copy", lambda: copy_root)

    run_dir = _submit_a_worker(tmp_path, monkeypatch)

    (worker,) = starts
    env = _told(run_dir, worker.proc)["env"]
    assert env.get("DETAIL_LIBRARIES_FILE") == libraries
    assert env["DETAIL_EXPERIMENT_DIR"] == str(tmp_path / "experiment")


def test_a_worker_submitted_by_a_process_with_no_libraries_record_gets_none(
    tmp_path, monkeypatch, probe, starts
):
    # A single job, started by the app or a command: nothing to pass on.
    monkeypatch.delenv("DETAIL_LIBRARIES_FILE", raising=False)
    run_dir = _submit_a_worker(tmp_path, monkeypatch)
    (worker,) = starts
    assert "DETAIL_LIBRARIES_FILE" not in _told(run_dir, worker.proc)["env"]


def test_a_coordinator_never_gets_the_libraries_record_of_the_process_that_starts_it(
    tmp_path, monkeypatch, probe, starts
):
    # The same process as in the worker's test, so the value was there to pass on. A
    # coordinator is a new run: the record this process holds is another run's.
    libraries = str(tmp_path / "another_run" / "libraries.yaml")
    monkeypatch.setenv("DETAIL_LIBRARIES_FILE", libraries)

    run_dir = _spawn_a_coordinator(tmp_path)

    (coordinator,) = starts
    env = _told(run_dir, coordinator.proc)["env"]
    assert "DETAIL_LIBRARIES_FILE" not in env
    assert libraries not in env.values()
    assert env["DETAIL_EXPERIMENT_DIR"] == str(tmp_path / "experiment")
    assert env["DETAIL_RUNNER_MODULES"] == "mod_a"


# --- the process itself ------------------------------------------------------------- #


def _in_use_files(code) -> set[Path]:
    folder = code.root.parent / "in_use"
    return set(folder.iterdir()) if folder.is_dir() else set()


def test_start_detached_returns_the_process_it_started_and_records_it_in_use(
    tmp_path, probe, starts
):
    code = code_stand_in.session_copy()
    folder = _folder(tmp_path, "held")
    (folder / "hold").write_text("", encoding="utf-8")  # alive until this is removed
    before = _in_use_files(code)

    proc = local.start_detached(
        "env_probe",
        [str(folder)],
        code=code,
        experiment_dir=tmp_path / "experiment",
        runner_modules=(),
        log_path=folder / "probe.log",
    )

    assert isinstance(proc, subprocess.Popen)
    assert proc.args == [code.python, "-P", "-m", "env_probe", str(folder)]
    told = _told(folder, proc)
    assert _is_the_started_process(proc, told["pid"])
    assert told["argv"] == [str(folder)]
    assert told["safe_path"] is True  # -P: the start folder is not on its import path
    # No working folder is set: no process of a run is started inside a copy.
    assert child_python.same_folder(told["cwd"], os.getcwd())
    assert not child_python.same_folder(told["cwd"], code.root)

    # The in-use file that keeps the copy while this process runs: beside the copies,
    # named for the process, and naming the copy.
    new = _in_use_files(code) - before
    assert len(new) == 1, f"one new in-use file expected: {sorted(map(str, new))}"
    (in_use,) = new
    assert in_use.parent == code.root.parent / "in_use"
    name = re.fullmatch(
        r"(?P<pid>\d+)-(?P<started_ms>\d+)-[0-9a-f]{6}\.json", in_use.name
    )
    assert name is not None, in_use.name
    assert int(name["pid"]) == proc.pid
    body = json.loads(in_use.read_text(encoding="utf-8-sig"))
    assert list(body)[0] == "schema_version"
    assert body["schema_version"] == 1
    assert body["pid"] == proc.pid
    assert body["key"] == code.key
    assert int(name["started_ms"]) == int(body["process_started"] * 1000)
    started = psutil.Process(proc.pid).create_time()
    assert body["process_started"] == pytest.approx(started, abs=0.01)

    (folder / "hold").unlink()
    assert proc.wait(timeout=_TIMEOUT_S) == 0
    assert "probe ran" in (folder / "probe.log").read_text(encoding="utf-8-sig")
    # A process does not delete its own file: a sweep does, once the process is gone.
    assert in_use.exists()


@pytest.mark.skipif(os.name == "nt", reason="the stand-in interpreter is a sh script")
def test_a_process_is_started_with_the_interpreter_its_copy_names(
    tmp_path, probe, starts
):
    # Every copy names the running interpreter today, so the tests above could not
    # tell `code.python` from it. This copy names a stand-in that says it ran, then
    # becomes the real one.
    stand_in = tmp_path / "copys_python"
    stand_in.write_text(
        "#!/bin/sh\n"
        ': > "$0.ran"\n'
        f'exec {shlex.quote(child_python.interpreter())} "$@"\n',
        encoding="utf-8",
    )
    stand_in.chmod(0o755)
    code = dataclasses.replace(code_stand_in.session_copy(), python=str(stand_in))

    folder, proc = _start_probe(tmp_path, "one", code=code)

    assert proc.args[0] == str(stand_in)
    assert _told(folder, proc)["pid"] == proc.pid
    assert (tmp_path / "copys_python.ran").exists()


# --- copy_process_env is the environment, whole ------------------------------------- #


def _without_what_a_child_adds(env: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in env.items() if k not in _ADDED_IN_THE_CHILD}


@pytest.mark.parametrize(
    "route",
    ["start_detached", "start_detached with env", "submit", "spawn_coordinator"],
)
def test_copy_process_env_is_exactly_what_a_started_process_finds(
    tmp_path, monkeypatch, probe, starts, stale, route
):
    if route == "start_detached":
        folder, _proc = _start_probe(tmp_path, "one", runner_modules=("mod_a", "mod_b"))
    elif route == "start_detached with env":
        folder, _proc = _start_probe(
            tmp_path,
            "one",
            env={"DETAIL_LIBRARIES_FILE": "/this/run/libraries.yaml", "PROBE": "1"},
        )
    elif route == "submit":
        folder = _submit_a_worker(tmp_path, monkeypatch)
    else:
        folder = _spawn_a_coordinator(tmp_path)

    (start,) = starts
    found = _told(folder, start.proc)["env"]
    # `start.expected_env` is `copy_process_env` called with the arguments this
    # `start_detached` call was given (the `starts` fixture).
    assert _without_what_a_child_adds(found) == _without_what_a_child_adds(
        start.expected_env
    )
    # And the comparison is of a whole environment, with the run's variables in it.
    assert found["DETAIL_CODE_COPY"] == str(start.kwargs["code"].root)
    assert len(found) > len(local.RUN_ENV_VARIABLES)


# --- a start whose in-use file cannot be written -------------------------------------- #
@pytest.fixture
def started(monkeypatch):
    """Every ``Popen`` the module registers during the test: what ``start_detached``
    started, whether or not it went on to hand it back."""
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
            proc.wait(_TIMEOUT_S)


def _refuse_the_in_use_file(monkeypatch) -> None:
    def refuse(code, pid):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(local.code_copies, "record_in_use", refuse)


def test_a_start_that_cannot_record_its_process_leaves_none_running(
    tmp_path, probe, started, monkeypatch
):
    """The in-use file is written after the process has started. If that write fails,
    no handle has left the call, so nothing else could ever stop the process: the start
    stops it itself before it raises (the class of #260)."""
    _refuse_the_in_use_file(monkeypatch)
    with pytest.raises(OSError, match="No space left"):
        _start_probe(tmp_path, "one")
    (proc,) = started
    assert proc.poll() is not None, "the process outlived the start that failed"


def test_a_submit_whose_start_fails_leaves_no_worker_and_no_pid(
    tmp_path, probe, started, monkeypatch
):
    _refuse_the_in_use_file(monkeypatch)
    with _worker_is_the_probe(monkeypatch):
        executor = local.LocalExecutor(tmp_path / "experiment")
        with pytest.raises(OSError, match="No space left"):
            executor.submit(
                code_stand_in.detection_job(), code=code_stand_in.session_copy()
            )
    (proc,) = started
    assert proc.poll() is not None
    assert executor._procs == {} and executor._runs == {}


def _the_libraries_record_cannot_be_written(experiment: Path, monkeypatch) -> None:
    """Nothing replaced: the record's name is taken by a folder."""
    (experiment / "runs" / "det_01" / "libraries.yaml").mkdir(parents=True)


def _the_in_use_file_cannot_be_written(experiment: Path, monkeypatch) -> None:
    _refuse_the_in_use_file(monkeypatch)


@pytest.mark.parametrize(
    "arrange",
    [_the_libraries_record_cannot_be_written, _the_in_use_file_cannot_be_written],
    ids=["before the process starts", "after it started"],
)
def test_a_job_that_could_not_be_started_says_it_failed(
    tmp_path, probe, started, monkeypatch, arrange
):
    """A launch writes its run's record as ``running`` before it submits the job. Left
    ``pending`` with no pid, the envelope of a job that never started reads as just
    launched, so nothing ever settled that record: the run stayed "running" for good and
    could not be deleted. The envelope is what the reconcile of every kind of job goes by.
    """
    arrange(tmp_path / "experiment", monkeypatch)
    with _worker_is_the_probe(monkeypatch):
        executor = local.LocalExecutor(tmp_path / "experiment")
        with pytest.raises(OSError) as raised:
            executor.submit(
                code_stand_in.detection_job(), code=code_stand_in.session_copy()
            )
    envelope = rundir.read_envelope(tmp_path / "experiment" / "runs" / "det_01")
    assert envelope["status"] == "failed"
    assert envelope["error"] == f"worker failed to launch: {raised.value}"
    assert all(proc.poll() is not None for proc in started)


def test_a_coordinator_whose_start_fails_is_not_kept(
    tmp_path, probe, started, monkeypatch
):
    _refuse_the_in_use_file(monkeypatch)
    run_dir = tmp_path / "experiment" / "runs" / "run_001"
    run_dir.mkdir(parents=True)
    kept = list(local._SPAWNED_COORDINATORS)
    with pytest.raises(OSError, match="No space left"):
        local.spawn_coordinator(
            run_dir, (), entrypoint="env_probe", code=code_stand_in.session_copy()
        )
    (proc,) = started
    assert proc.poll() is not None
    assert local._SPAWNED_COORDINATORS == kept


@pytest.mark.parametrize(
    "store", [runs_store, distill_store], ids=["processing run", "distill run"]
)
def test_a_coordinators_start_records_its_pid(tmp_path, probe, starts, store):
    run_dir = store.run_dir(tmp_path / "experiment", "run_001")
    run_dir.mkdir(parents=True)
    pid = local.spawn_coordinator(
        run_dir, (), entrypoint="env_probe", code=code_stand_in.session_copy()
    )
    assert store.read_coordinator_pid(tmp_path / "experiment", "run_001") == pid


def test_a_coordinator_whose_pid_cannot_be_recorded_is_stopped(
    tmp_path, probe, started
):
    """The step after the in-use file, and the same class. Each launch recorded the pid
    itself, once the start had returned: a failed write raised out of the launch with
    the coordinator still running, and reconcile reads a run with no pid as just
    launched, so it stayed "running" for good. Nothing is replaced here: the name the
    pid is first written under is taken by a folder."""
    run_dir = tmp_path / "experiment" / "runs" / "run_001"
    (run_dir / "coordinator.pid.tmp").mkdir(parents=True)
    (run_dir / "hold").touch()  # the stand-in would outlive the test
    kept = list(local._SPAWNED_COORDINATORS)
    with pytest.raises(OSError):
        local.spawn_coordinator(
            run_dir, (), entrypoint="env_probe", code=code_stand_in.session_copy()
        )
    (proc,) = started
    assert proc.poll() is not None, "the coordinator outlived the start that failed"
    assert local._SPAWNED_COORDINATORS == kept


@pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="needs a folder this user cannot write in",
)
def test_a_real_failure_to_write_the_in_use_file_stops_the_process(
    tmp_path, probe, started, monkeypatch
):
    """Nothing replaced: the copies folder's ``in_use/`` cannot be written in."""
    monkeypatch.setenv(code_copies.COPIES_DIR_ENV, str(tmp_path / "copies"))
    with code_copies.for_launch() as code:
        in_use = code.root.parent / "in_use"
        in_use.chmod(0o500)
        try:
            with pytest.raises(PermissionError):
                _start_probe(tmp_path, "one", code=code)
        finally:
            in_use.chmod(0o700)
    (proc,) = started
    assert proc.poll() is not None
