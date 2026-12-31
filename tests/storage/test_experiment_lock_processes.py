"""The experiment lock between real processes (DESIGN_PLAN §6, #189).

**Why the processes are real.** The lock's claim is about what two programs do to the same
folder at the same moment, and about what the operating system says of a process id. A second
"computer" stood in within one process shares that process's memory of its own holds, so it
cannot lose a race, be killed, or be taken from. Each child here is a fresh interpreter with
its own ``DETAIL_COMPUTER_ID``.
"""

import contextlib
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

import detail
from detail.executor import local
from detail.storage import experiment_lock as el

_REPO = Path(detail.__file__).resolve().parents[1]
#: Hang detector for a child to reach the point it reports at. It starts in about a second.
_TIMEOUT_S = 60.0

#: argv: experiment, go file, out file, take_over ("1"/"0"). Waits for ``go``, tries to hold,
#: writes "held" or the refusal's class name to ``out``, then holds until it is killed.
_TAKER = """
import os, sys, time
from pathlib import Path
from detail.storage import experiment_lock as el
exp, go, out, take_over = sys.argv[1:5]
Path(out + ".ready").touch()
while not Path(go).exists():
    time.sleep(0.002)
try:
    el.hold(exp, take_over=take_over == "1")
except el.ExperimentInUseError as exc:
    Path(out).write_text(type(exc).__name__, encoding="utf-8")
    os._exit(0)
Path(out).write_text("held", encoding="utf-8")
time.sleep(600)
"""

#: argv: experiment, work file, out file. Holds, refreshing fast, and appends to the work
#: file (outside the experiment) for as long as it holds. Stops when its hold is lost.
_WORKER = """
import os, sys, threading, time
from pathlib import Path
from detail.storage import experiment_lock as el
exp, work, out = sys.argv[1:4]
el.LOCK_REFRESH_S = 0.2
lost = threading.Event()
el.on_hold_lost(lambda experiment_dir: lost.set())
el.hold(exp)
Path(out).write_text("held", encoding="utf-8")
while not lost.is_set() and el.held_here(exp):
    with open(work, "a", encoding="utf-8") as handle:
        handle.write("x")
    time.sleep(0.02)
Path(out).write_text("stopped", encoding="utf-8")
os._exit(0)
"""


#: A file system without hard links, for a child that is asked to stand on one.
_NO_LINKS = """
import errno, os
def _no_links(source, name, **kw):
    raise OSError(errno.EPERM, "Operation not permitted")
os.link = _no_links
"""

#: argv: folder, rounds. In each round it waits for ``go_<n>``, tries to hold ``exp_<n>``,
#: says "held" or the refusal's class name, waits until every computer has answered, and
#: then says whether it still holds.
_ROUNDS_TAKER = """
import os, sys, time
from pathlib import Path
from detail.storage import experiment_lock as el
root, rounds, me = Path(sys.argv[1]), int(sys.argv[2]), el.computer_id()
def wait(path):
    while not path.exists():
        time.sleep(0.0005)
def say(name, text):
    part = root / f"{name}_{me}.part"
    part.write_text(text, encoding="utf-8")
    os.replace(part, root / f"{name}_{me}")
say("ready", "1")
for n in range(rounds):
    wait(root / f"go_{n}")
    try:
        el.hold(root / f"exp_{n}")
        said = "held"
    except el.ExperimentInUseError as exc:
        said = type(exc).__name__
    say(f"out_{n}", said)
    wait(root / f"answered_{n}")
    say(f"still_{n}", str(el.held_here(root / f"exp_{n}")))
time.sleep(600)
"""

#: argv: experiment, out file, "made" file, "write" file. A writer without hard links that
#: stalls between making ``lock.yaml`` and writing it, until ``write`` is there.
_SLOW_WRITER = """
import os, sys, time
from pathlib import Path
from detail.storage import experiment_lock as el
exp, out, made, write = sys.argv[1:5]
real = os.fdopen
def stalled(fd, *args, **kw):
    if el._lock_path(Path(exp)).exists():
        os.fdopen = real
        Path(made).touch()
        while not Path(write).exists():
            time.sleep(0.001)
    return real(fd, *args, **kw)
os.fdopen = stalled
try:
    el.hold(exp)
    said = "held"
except el.ExperimentInUseError as exc:
    said = type(exc).__name__
Path(out).write_text(said, encoding="utf-8")
time.sleep(600)
"""


@pytest.fixture(autouse=True)
def _one_computer(monkeypatch):
    monkeypatch.setenv(el.COMPUTER_ID_ENV, "aaaaaaaaaaaa")
    monkeypatch.setenv(el.COMPUTER_NAME_ENV, "here-pc")
    yield
    with el._state_lock:
        el._holds.clear()
    el.on_hold_lost(None)


@pytest.fixture
def exp(tmp_path):
    path = tmp_path / "experiment"
    path.mkdir()
    return path


@pytest.fixture
def children():
    started: list[subprocess.Popen] = []
    yield started
    for proc in started:
        _kill(proc)


def _child(script, *argv, computer, children):
    env = {
        **os.environ,
        el.COMPUTER_ID_ENV: computer,
        el.COMPUTER_NAME_ENV: f"pc-{computer[:2]}",
    }
    proc = subprocess.Popen(
        [sys.executable, "-c", script, *map(str, argv)],
        cwd=_REPO,
        env=env,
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
        # Windows refuses the read while the child moves its answer into place.
        with contextlib.suppress(FileNotFoundError, PermissionError):
            if said := path.read_text(encoding="utf-8-sig"):
                return said
        if proc is not None and proc.poll() not in (None, 0):
            raise AssertionError(f"child failed: {proc.stdout.read().decode()}")
        time.sleep(0.01)
    raise AssertionError(f"timed out waiting for {path.name}")


def _race(exp, tmp_path, children, *, take_over: str) -> list[str]:
    go = tmp_path / "go"
    outs = []
    procs = []
    for computer in ("bbbbbbbbbbbb", "cccccccccccc", "dddddddddddd"):
        out = tmp_path / f"out_{computer}"
        procs.append(
            _child(
                _TAKER, exp, go, out, take_over, computer=computer, children=children
            )
        )
        outs.append(out)
    for out in outs:
        deadline = time.monotonic() + _TIMEOUT_S
        while not Path(f"{out}.ready").exists():
            assert time.monotonic() < deadline, "a child never started"
            time.sleep(0.01)
    go.touch()
    return [_wait_for(out, proc) for out, proc in zip(outs, procs)]


def _lock(exp):
    return yaml.safe_load(el._lock_path(exp).read_text(encoding="utf-8-sig"))


def test_computers_taking_a_free_experiment_at_once_exactly_one_holds(
    exp, tmp_path, children
):
    results = _race(exp, tmp_path, children, take_over="0")
    assert results.count("held") == 1, results
    assert set(results) <= {"held", "ExperimentInUseError"}, results
    winner = ("bbbbbbbbbbbb", "cccccccccccc", "dddddddddddd")[results.index("held")]
    assert _lock(exp)["computer_id"] == winner


def test_computers_taking_over_a_left_open_experiment_at_once_exactly_one_holds(
    exp, tmp_path, children
):
    el._create_lock(exp, "eeeeeeeeeeee", "gone-pc")
    holder = el._holder_path(exp, "eeeeeeeeeeee", 4242)
    holder.write_text("schema_version: 1\npid: 4242\nkind: app\n", encoding="utf-8")
    then = time.time() - 3600
    os.utime(holder, (then, then))

    results = _race(exp, tmp_path, children, take_over="1")
    assert results.count("held") == 1, results
    winner = ("bbbbbbbbbbbb", "cccccccccccc", "dddddddddddd")[results.index("held")]
    assert _lock(exp)["computer_id"] == winner
    assert el._holder_files(exp, winner), "the winner's holder file was deleted"
    assert not holder.exists()


def test_a_killed_holder_leaves_the_experiment_left_open(exp, tmp_path, children):
    out = tmp_path / "out"
    go = tmp_path / "go"
    go.touch()
    proc = _child(_TAKER, exp, go, out, "0", computer="bbbbbbbbbbbb", children=children)
    assert _wait_for(out, proc) == "held"
    _kill(proc)

    assert _lock(exp)["released"] is False, "a killed process cannot have released"
    [holder] = el._holder_files(exp, "bbbbbbbbbbbb")
    with pytest.raises(el.ExperimentInUseError, match="in use on pc-bb"):
        el.hold(exp)
    then = time.time() - (el.LOCK_STALE_AFTER_S + el.LOCK_CLOCK_MARGIN_S + 10)
    os.utime(holder, (then, then))
    assert el.read_holder(exp).state == "left_open"
    el.hold(exp, take_over=True)
    assert _lock(exp)["computer_id"] == "aaaaaaaaaaaa"


def test_a_second_process_of_the_same_computer_adopts_and_keeps_it_held(
    exp, tmp_path, children
):
    out = tmp_path / "out"
    go = tmp_path / "go"
    go.touch()
    proc = _child(_TAKER, exp, go, out, "0", computer="aaaaaaaaaaaa", children=children)
    assert _wait_for(out, proc) == "held"
    token = _lock(exp)["token"]

    el.hold(exp)  # the same computer: adopt
    assert _lock(exp)["token"] == token
    assert len(el._holder_files(exp, "aaaaaaaaaaaa")) == 2
    el.release(exp)
    assert _lock(exp)["released"] is False, "the other process still holds it"

    _kill(proc)
    el.hold(exp)
    el.LockKeeper.refresh_all()  # prunes the killed process's holder file
    assert len(el._holder_files(exp, "aaaaaaaaaaaa")) == 1
    el.release(exp)
    assert _lock(exp)["released"] is True


def test_the_computer_id_is_the_same_in_two_processes(monkeypatch):
    monkeypatch.delenv(el.COMPUTER_ID_ENV)
    monkeypatch.setattr(el, "_machine_computer_id", None)
    try:
        here = el.computer_id()
    except el.ComputerIdError:
        pytest.skip("this machine has no readable machine id")
    env = {k: v for k, v in os.environ.items() if k != el.COMPUTER_ID_ENV}
    other = subprocess.run(
        [
            sys.executable,
            "-c",
            "from detail.storage import experiment_lock as el; print(el.computer_id())",
        ],
        cwd=_REPO,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout.strip()
    assert other == here and len(here) == 12


def test_a_holder_taken_by_force_has_stopped_before_the_taker_returns(
    exp, tmp_path, children, monkeypatch
):
    work = tmp_path / "work.txt"
    out = tmp_path / "out"
    proc = _child(_WORKER, exp, work, out, computer="bbbbbbbbbbbb", children=children)
    assert _wait_for(out, proc) == "held"
    deadline = time.monotonic() + _TIMEOUT_S
    while not work.exists() or work.stat().st_size < 5:
        assert time.monotonic() < deadline, "the holder never started working"
        time.sleep(0.01)

    # Without force a lock that is being refreshed is refused.
    with pytest.raises(el.ExperimentInUseError, match="in use on pc-bb"):
        el.hold(exp, take_over=True)

    # The wait covers the holder's refresh (0.2 s here), as 40 s covers the real 30 s.
    monkeypatch.setattr(el, "LOCK_FORCE_WAIT_S", 3)
    el.hold(exp, take_over=True, force=True)

    size = work.stat().st_size
    assert out.read_text(encoding="utf-8-sig") == "stopped"
    time.sleep(0.3)
    assert work.stat().st_size == size, "the old holder wrote after the taker returned"
    assert _lock(exp)["computer_id"] == "aaaaaaaaaaaa"
    assert proc.wait(timeout=30) == 0


_COMPUTERS = ("bbbbbbbbbbbb", "cccccccccccc", "dddddddddddd")
_ROUNDS = 25


@pytest.mark.parametrize("links", [True, False], ids=["hard-links", "no-hard-links"])
def test_computers_taking_the_same_abandoned_file_exactly_one_holds(
    tmp_path, children, links
):
    """A ``lock.yaml`` left empty by a process that stopped. Every computer judges it at
    the same moment, and whoever renames second renames the winner's fresh lock."""
    then = time.time() - el.LOCK_STALE_AFTER_S - 60
    for n in range(_ROUNDS):
        folder = tmp_path / f"exp_{n}" / el.LOCK_DIRNAME
        folder.mkdir(parents=True)
        (folder / el.LOCK_FILENAME).write_bytes(b"")
        os.utime(folder / el.LOCK_FILENAME, (then, then))
    script = _ROUNDS_TAKER if links else _NO_LINKS + _ROUNDS_TAKER
    procs = [
        _child(script, tmp_path, _ROUNDS, computer=computer, children=children)
        for computer in _COMPUTERS
    ]

    def answers(name):
        return [
            _wait_for(tmp_path / f"{name}_{computer}", proc)
            for computer, proc in zip(_COMPUTERS, procs)
        ]

    answers("ready")
    for n in range(_ROUNDS):
        (tmp_path / f"go_{n}").touch()
        said = answers(f"out_{n}")
        (tmp_path / f"answered_{n}").touch()
        still = answers(f"still_{n}")
        assert said.count("held") == 1, (n, said)
        assert set(said) <= {"held", "ExperimentInUseError"}, (n, said)
        assert [answer == "held" for answer in said] == [
            answer == "True" for answer in still
        ], (n, said, still)
        exp = tmp_path / f"exp_{n}"
        assert _lock(exp)["computer_id"] == _COMPUTERS[said.index("held")]
        assert not el._moved_locks(exp)


@pytest.mark.parametrize("when", ["before-the-rename", "after-the-take-over"])
def test_a_writer_that_finishes_late_and_a_taker_never_both_hold(
    exp, tmp_path, children, monkeypatch, when
):
    """Without hard links the lock is made and then written, by a computer that stalled in
    between for longer than ``LOCK_STALE_AFTER_S``. Written before the taker's rename, the
    taker finds its text and puts it back; written after, the writer finds another lock.
    """
    out, made, write = (tmp_path / name for name in ("out", "made", "write"))
    writer = _child(
        _NO_LINKS + _SLOW_WRITER,
        exp,
        out,
        made,
        write,
        computer="bbbbbbbbbbbb",
        children=children,
    )
    deadline = time.monotonic() + _TIMEOUT_S
    while not made.exists():
        assert writer.poll() is None and time.monotonic() < deadline
        time.sleep(0.01)
    path = el._lock_path(exp)
    then = time.time() - el.LOCK_STALE_AFTER_S - 60
    os.utime(path, (then, then))

    real_rename = os.rename

    def rename(source, target):
        monkeypatch.setattr(el.os, "rename", real_rename)
        write.touch()
        while not path.read_bytes():  # the writer's text is in the file
            time.sleep(0.001)
        real_rename(source, target)

    if when == "before-the-rename":
        monkeypatch.setattr(el.os, "rename", rename)
    try:
        el.hold(exp)
        taken = True
    except el.ExperimentInUseError:
        taken = False
    write.touch()
    said = _wait_for(out, writer)
    assert taken is not (said == "held"), (taken, said)
    if when == "before-the-rename":
        assert not taken
    elif os.name != "nt":  # Windows refuses to rename a file the writer has open
        assert taken
    assert el.held_here(exp) is taken
    assert _lock(exp)["computer_id"] == ("aaaaaaaaaaaa" if taken else "bbbbbbbbbbbb")
    assert not el._moved_locks(exp)
