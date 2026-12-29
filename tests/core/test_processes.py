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
