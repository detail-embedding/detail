"""Not knowing whether a process is ours is answered one way, not two.

The class: **two ways of failing to get an answer, given opposite answers.**

``local._is_our_worker`` asks ``ps`` whether a pid's command line still carries this run's
directory — the PID-reuse guard that stops a recycled pid being force-killed, and the check
``live_process_pid`` uses to decide whether a worker is still *working*. It had three outcomes
and treated them as two:

===========================  =========================
``ps`` could not be launched  ``True``  — assume it's ours
``ps`` ran, path absent       ``False`` — genuinely not ours
``ps`` ran and **failed**     ``False`` — treated as an answer
===========================  =========================

The third is not an answer, and ``False`` is the dangerous direction to guess in. Callers read
it as "that process has finished": ``resume_training`` is a re-submit path with no reconcile
behind it, so a transient ``ps`` failure on a loaded box lets a second worker stack onto the same
weights and the same device behind a live first one. That is the incident #280 exists for,
reachable without anything being wrong with the process at all.

There was no timeout either, so a wedged ``ps`` hung whoever asked — and the askers are reconcile
and re-submit.

This was found while chasing intermittent ``retry_run`` failures. Those turned out to be
environmental (leftover processes from killed profiling scripts) and are not reproducible from
the code; this is the latent bug the search turned up, and it is exactly the shape that would
produce them.

Windows has no ``ps``: the command line is read with ``psutil``, in this process, and the
same rule holds for it. The two readers are asked by name here, so both are tested on every
system.
"""

import pathlib
import subprocess

import psutil
import pytest

from detail.executor import local

RUN_DIR = pathlib.Path("/tmp/a/run_dir")


class _Result:
    def __init__(self, returncode: int, stdout: str) -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = ""


@pytest.fixture
def by_ps(monkeypatch):
    """The command line is read by ``ps``, on any system."""
    monkeypatch.setattr(local, "_command_line", local._ps_command_line)


@pytest.fixture
def by_psutil(monkeypatch):
    """The command line is read as on Windows, on any system; returns how a test says
    what the process's is, or how reading it fails."""
    monkeypatch.setattr(local, "_command_line", local._windows_command_line)

    def answer(given) -> None:
        class Process:
            def __init__(self, pid: int) -> None:
                pass

            def cmdline(self) -> list[str]:
                if isinstance(given, Exception):
                    raise given
                return given

        monkeypatch.setattr(psutil, "Process", Process)

    return answer


def test_a_real_answer_is_believed(monkeypatch, by_ps):
    """The negative case: when ``ps`` does answer, the answer stands. Without this the guard
    could be "always True" and every test above would still pass."""
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: _Result(0, f"python -m worker {RUN_DIR}" + "\n"),
    )
    assert local._is_our_worker(1, RUN_DIR)

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: _Result(0, "python -m something_else" + "\n"),
    )
    assert not local._is_our_worker(1, RUN_DIR)


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(OSError("no ps"), id="ps-cannot-be-launched"),
        pytest.param(subprocess.TimeoutExpired("ps", 10), id="ps-hangs"),
    ],
)
def test_an_unanswerable_check_assumes_the_process_is_ours(monkeypatch, by_ps, failure):
    """Conservative, because the cost of the two mistakes is not symmetric: guessing "ours"
    refuses a retry somebody can repeat, guessing "not ours" starts a second process on a
    device the first one is still holding."""

    def _raise(*_args, **_kwargs):
        raise failure

    monkeypatch.setattr(subprocess, "run", _raise)
    assert local._is_our_worker(1, RUN_DIR)


def test_a_failed_ps_is_unanswerable_too_not_a_no(monkeypatch, by_ps):
    """The bug. ``ps`` exiting non-zero was read as "the path is not in its command line",
    which is a claim it never made — its stdout was empty because it failed."""
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Result(1, ""))
    assert local._is_our_worker(1, RUN_DIR), (
        "a failed `ps` was read as a live worker being finished; that is how a re-submit "
        "stacks onto a process still holding the device"
    )


def test_a_real_windows_answer_is_believed(by_psutil):
    by_psutil(["python", "-m", "worker", str(RUN_DIR)])
    assert local._is_our_worker(1, RUN_DIR)
    by_psutil(["python", "-m", "something_else"])
    assert not local._is_our_worker(1, RUN_DIR)


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param(psutil.NoSuchProcess(1), id="it-ended-a-moment-ago"),
        pytest.param(psutil.AccessDenied(1), id="this-user-may-not-look"),
        pytest.param(OSError("refused"), id="the-system-refused"),
        pytest.param([], id="the-system-shows-nothing"),
    ],
)
def test_an_unreadable_windows_answer_is_unanswerable_too(by_psutil, answer):
    by_psutil(answer)
    assert local._is_our_worker(1, RUN_DIR)


def test_on_windows_no_process_is_started_to_read_a_command_line(
    monkeypatch, by_psutil
):
    """The queue's scheduler asks for every process it follows, in its one loop. A
    PowerShell a time, it answered nobody for more than ten seconds."""

    def _started(*_args, **_kwargs):
        raise AssertionError("a process was started")

    monkeypatch.setattr(subprocess, "run", _started)
    monkeypatch.setattr(subprocess, "Popen", _started)
    by_psutil(["python", str(RUN_DIR)])
    assert local._is_our_worker(1, RUN_DIR)


def test_the_check_is_bounded(monkeypatch, by_ps):
    """A wedged ``ps`` must not hang reconcile. Asserted on the call, because the only other
    way to test it is to wait for the hang."""
    seen = {}

    def _capture(*args, **kwargs):
        seen.update(kwargs)
        return _Result(0, "")

    monkeypatch.setattr(subprocess, "run", _capture)
    local._is_our_worker(1, RUN_DIR)
    assert seen.get("timeout"), "the liveness check can block forever"
