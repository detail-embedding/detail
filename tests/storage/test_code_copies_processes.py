"""The copy store between real processes (``DESIGN_PLAN.md`` §6 *A run keeps its code*).

**Why the processes are real.** What keeps a copy is a claim about another process: that
it is alive, that it is the one a file's name gives, that its environment names a copy.
The unit tests (``test_code_copies.py``) stand in for that with this process and with a
pid nothing has. Here the other process is started, killed, left as a zombie, or made to
race, and the operating system answers.

Each child is a fresh interpreter running the checkout under test. The package it
launches from is the stand-in of ``tests/code_package.py``, pointed at through the same
two seams the unit tests use.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from pathlib import Path

import psutil
import pytest

import detail
from detail.core import atomic
from detail.core import child_python
from detail.core import codefiles
from detail.core import processes
from detail.executor import local
from detail.storage import code_copies
from tests import code_package

_REPO = Path(detail.__file__).resolve().parents[1]
#: Hang detector for a child to reach the point it reports at. It starts in about a second.
_TIMEOUT_S = 60.0
_HOUR_MS = 3_600_000

#: Sleeps until it is killed.
_SLEEPER = "import time\ntime.sleep(600)\n"

#: argv: the record a write is for, out file. Starts the write as the record doorway does,
#: to its own temporary file beside the record, reports that file's path and stops there.
_HALF_WRITER = """
import sys, time
from pathlib import Path
from detail.core import records
target, out = Path(sys.argv[1]), Path(sys.argv[2])
left = records.temporary_path(target)
left.parent.mkdir(parents=True, exist_ok=True)
left.write_text('{"schema_version": 1, "key": "', encoding="utf-8")
out.write_text(str(left), encoding="utf-8")
time.sleep(600)
"""

#: argv: ready file, go file. Holds ``code.lock`` of the copies folder until ``go`` exists.
_LOCK_HOLDER = """
import sys, time
from pathlib import Path
from detail.core import atomic
from detail.storage import code_copies
ready, go = sys.argv[1:3]
folder = code_copies.copies_dir()
with atomic.file_lock(folder / code_copies.LOCK_FILENAME):
    Path(ready).write_text("held", encoding="utf-8")
    while not Path(go).exists():
        time.sleep(0.005)
"""

#: argv: package folder, go file, out file. Waits for ``go``, takes the launch's copy of the
#: stand-in package, and writes what it got and what it was told.
_LAUNCHER = """
import json, sys, time
from pathlib import Path
from detail.core import buildinfo, codefiles
from detail.storage import code_copies
package, go, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
buildinfo.source_root = lambda: package.parent
codefiles.package_dir = lambda: package
Path(str(out) + ".ready").write_text("ready", encoding="utf-8")
while not go.exists():
    time.sleep(0.002)
phases = []
with code_copies.for_launch(lambda message, fraction, detail: phases.append(message)) as code:
    held = sorted(path.name for path in (code.root.parent / "in_use").iterdir())
    time.sleep(0.3)
out.write_text(json.dumps({"key": code.key, "phases": phases, "held": held}), encoding="utf-8")
"""


@pytest.fixture
def package(tmp_path, monkeypatch):
    package = code_package.make_package(tmp_path / "source")
    code_package.use_package(monkeypatch, package)
    monkeypatch.delenv(codefiles.COPY_ENV, raising=False)
    return package


@pytest.fixture
def folder(tmp_path, monkeypatch, package):
    folder = tmp_path / "copies"
    monkeypatch.setenv(code_copies.COPIES_DIR_ENV, str(folder))
    return folder


@pytest.fixture
def children():
    started: list[subprocess.Popen] = []
    yield started
    for proc in started:
        _kill(proc)


def _child(script: str, *argv, children, env: dict | None = None) -> subprocess.Popen:
    proc = subprocess.Popen(
        [child_python.interpreter(), "-c", script, *map(str, argv)],
        cwd=_REPO,
        env={**os.environ, **(env or {})},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        **local.new_process_group_kwargs(),
    )
    children.append(proc)
    return proc


def _kill(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        if os.name == "nt":
            proc.kill()
        else:
            os.kill(proc.pid, signal.SIGKILL)
    proc.wait(timeout=30)
    if proc.stdout is not None:
        proc.stdout.close()


def _wait_for(path: Path, proc: subprocess.Popen | None = None) -> str:
    deadline = time.monotonic() + _TIMEOUT_S
    while time.monotonic() < deadline:
        # One read, through the retrying reader: the child may still have the file open
        # for writing, which Windows answers with a refusal, not with what is there.
        if path.exists():
            text = atomic.read_text(path)
            if text:
                return text
        if proc is not None and proc.poll() not in (None, 0):
            raise AssertionError(f"child failed: {proc.stdout.read().decode()}")
        time.sleep(0.01)
    raise AssertionError(f"timed out waiting for {path.name}")


def _take() -> code_copies.CodeCopy:
    with code_copies.for_launch() as code:
        return code


def _started_ms(pid: int) -> int:
    return int(processes.process_start(pid) * 1000)


def _renamed(path: Path, *, started_ms: int) -> Path:
    """The in-use file under a name whose start is another one, as a step of the clock
    leaves it."""
    pid, _, tail = path.name.split("-")
    moved = path.with_name(f"{pid}-{started_ms}-{tail}")
    path.rename(moved)
    return moved


# --------------------------------------------------------------------------- #
# what keeps a copy, and for how long
# --------------------------------------------------------------------------- #
def test_a_copy_is_kept_until_its_process_is_killed(folder, children):
    code = _take()
    runner = _child(_SLEEPER, children=children)
    in_use = code_copies.record_in_use(code, runner.pid)
    assert in_use.name.startswith(f"{runner.pid}-{_started_ms(runner.pid)}-")
    assert code_copies.in_use_keys(folder) == {code.key}
    assert code_copies.sweep() == []
    assert code.root.is_dir() and in_use.exists()

    _kill(runner)  # killed outright: it never deleted its own file
    assert in_use.exists()
    assert code_copies.in_use_keys(folder) == set()
    assert code_copies.sweep() == [code.key]
    assert not in_use.exists() and not code.root.exists()


@pytest.mark.skipif(os.name == "nt", reason="a zombie is a POSIX state")
def test_a_zombie_keeps_nothing(folder, children):
    code = _take()
    runner = _child(_SLEEPER, children=children)
    in_use = code_copies.record_in_use(code, runner.pid)
    os.kill(runner.pid, signal.SIGKILL)
    deadline = time.monotonic() + _TIMEOUT_S
    while psutil.Process(runner.pid).status() != psutil.STATUS_ZOMBIE:
        assert time.monotonic() < deadline, "the child never exited"
        time.sleep(0.01)
    assert psutil.pid_exists(runner.pid)  # not reaped: the pid is still taken
    assert code_copies.record_in_use(code, runner.pid) is None
    assert code_copies.sweep() == [code.key]
    assert not in_use.exists()


def test_a_damaged_in_use_file_keeps_every_copy_only_while_its_process_lives(
    folder, package, monkeypatch, children
):
    with code_copies.for_launch() as first:
        (package / "cli.py").write_text("# an update\n", encoding="utf-8")
        code_package.forget_start(monkeypatch)
        second = _take()
    runner = _child(_SLEEPER, children=children)
    in_use = code_copies.record_in_use(first, runner.pid)
    in_use.write_text("{not json", encoding="utf-8")

    assert code_copies.in_use_keys(folder) == {first.key, second.key}
    assert code_copies.sweep() == []
    assert in_use.exists()

    _kill(runner)
    assert sorted(code_copies.sweep()) == sorted([first.key, second.key])
    assert not in_use.exists()


def test_a_damaged_copy_a_running_process_uses_refuses_the_launch(
    folder, monkeypatch, children
):
    code = _take()
    runner = _child(_SLEEPER, children=children)
    code_copies.record_in_use(code, runner.pid)
    (code.root / "detail" / "cli.py").write_text("# edited\n", encoding="utf-8")
    code_package.forget_start(monkeypatch)
    with pytest.raises(code_copies.CodeCopyError, match="damaged, and runs are still"):
        _take()
    assert (code.root / "detail" / "cli.py").read_text(
        encoding="utf-8-sig"
    ) == "# edited\n"

    _kill(runner)
    assert _take() == code  # nothing uses it now: made again
    assert (code.root / "detail" / "cli.py").read_text(
        encoding="utf-8-sig"
    ) == "# cli.py\n"


def test_what_a_killed_writer_left_half_written_goes_once_it_is_gone(
    folder, tmp_path, children
):
    """The leftover is made by the record doorway's own naming, in a process that is
    then killed: were that naming to change, this file's name would change with it."""
    code = _take()
    target = folder / "in_use" / f"{os.getpid()}-1-abc123.json"
    out = tmp_path / "left"
    writer = _child(_HALF_WRITER, target, out, children=children)
    left = Path(_wait_for(out, writer))
    assert left.parent == folder / "in_use" and left.name != target.name
    hold = code_copies.record_in_use(code, os.getpid())

    assert code_copies.sweep() == []
    assert left.exists(), "deleted while its writer was still alive"
    _kill(writer)
    assert code_copies.sweep() == []
    assert not left.exists()
    hold.unlink()


# --------------------------------------------------------------------------- #
# a step of the system clock
# --------------------------------------------------------------------------- #
def test_after_a_step_of_the_clock_the_process_is_known_by_its_environment(
    folder, package, monkeypatch, children
):
    """The name's start is an hour off. A process the run started still carries its copy
    in its environment; one that was only given the pid does not."""
    with code_copies.for_launch() as first:
        (package / "cli.py").write_text("# an update\n", encoding="utf-8")
        code_package.forget_start(monkeypatch)
        second = _take()

    def stepped(code, env) -> Path:
        runner = _child(_SLEEPER, children=children, env=env)
        written = code_copies.record_in_use(code, runner.pid)
        return _renamed(written, started_ms=_started_ms(runner.pid) + _HOUR_MS)

    same = stepped(first, {codefiles.COPY_ENV: os.path.join(first.root, ".")})
    assert code_copies.in_use_keys(folder) == {first.key}

    other = stepped(second, {codefiles.COPY_ENV: str(first.root)})
    none = stepped(second, {})
    assert code_copies.in_use_keys(folder) == {first.key}
    assert code_copies.sweep() == [second.key]
    assert same.exists() and not other.exists() and not none.exists()


def test_after_a_step_of_the_clock_an_unreadable_file_keeps_every_copy(
    folder, package, monkeypatch, children
):
    with code_copies.for_launch() as first:
        (package / "cli.py").write_text("# an update\n", encoding="utf-8")
        code_package.forget_start(monkeypatch)
        second = _take()
    runner = _child(
        _SLEEPER, children=children, env={codefiles.COPY_ENV: str(second.root)}
    )
    written = code_copies.record_in_use(second, runner.pid)
    damaged = _renamed(written, started_ms=_started_ms(runner.pid) - _HOUR_MS)
    damaged.write_text("{not json", encoding="utf-8")
    assert code_copies.in_use_keys(folder) == {first.key, second.key}
    assert code_copies.sweep() == []


# --------------------------------------------------------------------------- #
# two launches
# --------------------------------------------------------------------------- #
def test_a_launch_that_waits_for_the_folder_says_so(folder, tmp_path, children):
    ready, go = tmp_path / "ready", tmp_path / "go"
    holder = _child(_LOCK_HOLDER, ready, go, children=children)
    _wait_for(ready, holder)

    phases = []

    def progress(message, fraction, detail_text):
        phases.append((message, fraction, detail_text))
        go.write_text("go", encoding="utf-8")  # heard: let the other process finish

    with code_copies.for_launch(progress) as code:
        assert code.root.is_dir()
    assert phases[0] == ("Waiting for Detail's code folder", 0.0, "")
    assert phases[-1] == ("Copying Detail's code", 0.0, "")
    assert set(phases) == {phases[0], phases[-1]}
    assert holder.wait(_TIMEOUT_S) == 0


def test_two_launches_at_once_make_one_copy(folder, package, tmp_path, children):
    go = tmp_path / "go"
    outs = [tmp_path / f"out_{n}" for n in range(3)]
    procs = [_child(_LAUNCHER, package, go, out, children=children) for out in outs]
    for out, proc in zip(outs, procs):
        _wait_for(Path(f"{out}.ready"), proc)
    go.write_text("go", encoding="utf-8")
    results = [json.loads(_wait_for(out, proc)) for out, proc in zip(outs, procs)]
    for proc in procs:
        assert proc.wait(_TIMEOUT_S) == 0

    (key,) = {result["key"] for result in results}
    copied = [
        result for result in results if "Copying Detail's code" in result["phases"]
    ]
    assert len(copied) == 1, results
    # Each launch saw its own hold, and a later one saw the earlier ones' too: nobody's
    # sweep removed the copy the others were using.
    assert all(result["held"] for result in results)
    assert sorted(entry.name for entry in folder.iterdir()) == sorted(
        [key, "code.lock", "in_use"]
    )
    assert list((folder / "in_use").iterdir()) == []
