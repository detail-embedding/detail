"""``process_start``: when a pid's process started, or that it is gone (§6 *When a copy is
removed*). The owner file, the experiment lock and the copy store all ask it; their own
tests hold their tolerances."""

import os
import subprocess
import time

import psutil
import pytest

from detail.core import child_python
from detail.core import processes
from detail.executor import local

_TIMEOUT_S = 30.0


def _exited_child() -> subprocess.Popen:
    """A child that has exited and has not been reaped."""
    child = subprocess.Popen(
        [child_python.interpreter(), "-c", "pass"], **local.new_process_group_kwargs()
    )
    deadline = time.monotonic() + _TIMEOUT_S
    while time.monotonic() < deadline:
        try:
            if psutil.Process(child.pid).status() == psutil.STATUS_ZOMBIE:
                return child
        except psutil.NoSuchProcess:
            return child
        time.sleep(0.01)
    child.kill()
    raise AssertionError("the child never exited")


def test_a_live_process_has_its_start():
    started = processes.process_start(os.getpid())
    assert started == psutil.Process(os.getpid()).create_time()
    assert started <= time.time()


@pytest.mark.skipif(os.name == "nt", reason="a zombie is a POSIX state")
def test_a_zombie_is_gone():
    child = _exited_child()
    try:
        assert psutil.pid_exists(child.pid)
        assert processes.process_start(child.pid) is None
    finally:
        child.wait(_TIMEOUT_S)


def test_a_killed_process_is_gone_as_soon_as_its_liveness_says_so():
    """Two checks of one process must not disagree. On Windows a killed process stays
    listed for about 15 ms after its exit code is there: ``pid_alive`` said gone and
    ``process_start`` gave a start, so a scheduler that was just killed read as alive
    and nothing started another.

    Elsewhere the wait comes first. A killed child that its parent has not waited for
    is a zombie, and ``pid_alive`` says alive of a zombie it did not start
    (``local._alive``), so there is no moment before the wait when it says gone."""
    for _ in range(3):
        child = subprocess.Popen(
            [child_python.interpreter(), "-c", "import time; time.sleep(60)"],
            stdin=subprocess.DEVNULL,
            **local.new_process_group_kwargs(),
        )
        pid = child.pid
        try:
            assert processes.process_start(pid) is not None
            child.kill()
            if os.name == "nt":
                deadline = time.monotonic() + _TIMEOUT_S
                while local.pid_alive(pid):
                    assert time.monotonic() < deadline
                assert processes.process_start(pid) is None
        finally:
            child.kill()
            child.wait(timeout=_TIMEOUT_S)
        assert not local.pid_alive(pid)
        assert processes.process_start(pid) is None


#: A process that starts one of its own, prints that one's pid, and waits.
_PARENT = (
    "import subprocess, sys, time\n"
    "child = subprocess.Popen(\n"
    "    [sys.executable, '-c', 'import time; time.sleep(60)'],\n"
    "    stdin=subprocess.DEVNULL,\n"
    ")\n"
    "print(child.pid, flush=True)\n"
    "time.sleep(60)\n"
)


def test_processes_below_several_roots_are_found_without_a_look_for_each(monkeypatch):
    """The job queue's scheduler asks every half second, and the roots that are not
    below it are the pieces it took over from the scheduler before it, for as long as
    their runs last. Asked one at a time on Linux, 16 of them took 308 ms of each look
    (59 ms as one map of parents). On Windows it is the map that costs: the parent of
    one process is read off the whole list, 18 seconds for 880 processes."""
    roots = [
        subprocess.Popen(
            [child_python.interpreter(), "-c", _PARENT],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            encoding="utf-8",
            **local.new_process_group_kwargs(),
        )
        for _ in range(4)
    ]
    looks = {"children": 0, "map": 0}
    parents_asked = []
    children = psutil.Process.children
    process_iter = psutil.process_iter
    ppid = psutil.Process.ppid

    def counted_children(self, recursive=False):
        looks["children"] += 1
        return children(self, recursive=recursive)

    def counted_map(*args, **kwargs):
        looks["map"] += 1
        return process_iter(*args, **kwargs)

    try:
        below = [int(root.stdout.readline()) for root in roots]
        monkeypatch.setattr(psutil.Process, "children", counted_children)
        monkeypatch.setattr(psutil, "process_iter", counted_map)
        if os.name == "nt":
            monkeypatch.setattr(
                psutil.Process,
                "ppid",
                lambda self: parents_asked.append(self.pid) or ppid(self),
            )
        found = processes.with_descendants([root.pid for root in roots])
        monkeypatch.undo()
        assert {root.pid for root in roots} | set(below) <= found
        assert os.getpid() not in found
        if os.name == "nt":
            assert parents_asked == [] and looks["map"] == 0
        else:
            assert looks == {"children": 1, "map": 1}
    finally:
        for root in roots:
            local._kill_tree(root.pid, force=True)
        for root in roots:
            root.stdout.close()
            root.wait(timeout=_TIMEOUT_S)


def test_the_first_root_alone_takes_one_look(monkeypatch):
    """The usual case: everything the scheduler started is below it."""
    child = subprocess.Popen(
        [child_python.interpreter(), "-c", "import time; time.sleep(60)"],
        stdin=subprocess.DEVNULL,
        **local.new_process_group_kwargs(),
    )
    maps = []
    process_iter = psutil.process_iter
    monkeypatch.setattr(
        psutil, "process_iter", lambda *a, **k: maps.append(1) or process_iter(*a, **k)
    )
    try:
        # The child is named as a root too, as a scheduler names what it started.
        found = processes.with_descendants([os.getpid(), child.pid])
    finally:
        monkeypatch.undo()
        child.kill()
        child.wait(timeout=_TIMEOUT_S)
    assert {os.getpid(), child.pid} <= found
    assert maps == []


def test_a_pid_with_no_process_is_gone():
    child = _exited_child()
    child.wait(_TIMEOUT_S)
    assert processes.process_start(child.pid) is None


def test_a_process_that_may_not_be_inspected_has_an_unknown_start(monkeypatch):
    def denied(pid):
        raise psutil.AccessDenied(pid)

    monkeypatch.setattr(psutil, "Process", denied)
    assert processes.start_unknown(processes.process_start(os.getpid()))


def test_only_a_process_that_may_not_be_inspected_has_an_unknown_start():
    assert processes.start_unknown(float("nan"))
    assert not processes.start_unknown(None)  # gone: that is known
    assert not processes.start_unknown(processes.process_start(os.getpid()))
