"""The run's copy of Detail's code, for tests that reach below a launch (``DESIGN_PLAN.md``
§6 *A run keeps its code*).

A launch takes its run's copy and hands it to whatever starts the run's first process. A
test that calls ``LocalExecutor.start`` or ``start_detached`` itself, or calls a run
process's ``main`` in its own process, has no launch to do that for it. This is the one place such a test gets what a launch would have given it, as
``tests/lock_stand_in.py`` is for a second computer. No test sets ``DETAIL_CODE_COPY`` by
hand.

**Under the job queue a launch starts nothing** (§6 *The job queue*): the scheduler
starts a single job's worker and a run's coordinator, and a coordinator starts each
recording's worker. A test of a worker or a coordinator alone needs no scheduler:
:func:`start_job` starts a stand-in worker as a coordinator that was given the piece
does, and :func:`start_coordinator` a stand-in coordinator as the scheduler does.
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import time
from pathlib import Path

import psutil
import yaml

from detail.core import atomic
from detail.core import codefiles
from detail.core.dataclasses import ComputeTarget
from detail.core.dataclasses import DetectionJob
from detail.core.dataclasses import Prompt
from detail.core.dataclasses import PromptTarget
from detail.core.dataclasses import TextCue
from detail.core.dataclasses import job_type_tag
from detail.executor import local
from detail.executor import rundir
from detail.executor.runners import JOB_RUNNERS
from detail.storage import run_facts
from detail.storage.code_copies import CodeCopy

#: The copy this test process holds for its whole session (``conftest._session_code_copy``).
_session_copy: CodeCopy | None = None


def session_copy() -> CodeCopy:
    """This test process's copy of Detail's code: what ``submit(job, code=)``,
    ``start(job, grant, code=)`` and ``start_detached(..., code=)`` are handed."""
    if _session_copy is None:
        raise RuntimeError(
            "no session copy: conftest._session_code_copy has not run in this process"
        )
    return _session_copy


def prepare_run(run_dir: Path | str, monkeypatch) -> CodeCopy:
    """Ready a hand-built run for a test that starts or enters its process itself.

    A launch does three things for a run that such a test has to have done for it:

    - it hands the run a copy of the code: the session's copy is returned, for a process
      the test starts;
    - it writes the run's record of the libraries it starts with, which a worker checks
      before any work: written into ``run_dir`` here, as the launch of a single job does;
    - for a ``main`` called in the test's own process (``worker.main``, a coordinator's
      ``main``), the copy guard is told that this process runs the copy its run named:
      the package this process really runs. A coordinator's ``main`` names its run's
      libraries record in the environment; that goes when the test ends.

    Args:
        run_dir: The run's folder.
        monkeypatch: The test's, so the variables are gone when the test ends.
    """
    monkeypatch.setenv(codefiles.COPY_ENV, str(codefiles.package_dir().parent))
    # Set and unset, so the test's end restores "unset" whatever a main set meanwhile.
    monkeypatch.setenv(rundir.LIBRARIES_FILE_ENV, "")
    monkeypatch.delenv(rundir.LIBRARIES_FILE_ENV)
    give_libraries(run_dir)
    return session_copy()


def give_libraries(run_dir: Path | str, code: CodeCopy | None = None) -> Path:
    """Write a hand-built run's record of the libraries it starts with, as its launch
    would have, and return the file. For a test that starts a real worker itself."""
    path = Path(run_dir) / run_facts.LIBRARIES_FILENAME
    copy = session_copy() if code is None else code
    run_facts.record_libraries(path, entry=None, copy_root=copy.root)
    return path


def start_job(executor: local.LocalExecutor, job, monkeypatch) -> str:
    """Start a stand-in worker for ``job`` on a hand-built run folder, with no scheduler,
    and return the job's id: ``executor.start(job, Grant(None, 1, "job", ()), code=...)``
    with the session's copy.

    What a coordinator that was given the piece does. The grant names no queue entry,
    so the worker gets none of the queue's variables and sends the queue nothing. A
    launch writes its run's libraries reference; ``start`` writes none, so it is written
    here, into the job's own run folder, unless this process stands in for a run's own
    process, which names its run's reference for its workers (``start`` then refuses a
    process that names none, before anything is written).

    Args:
        executor: The executor of the test's experiment folder.
        job: The job; its runner is registered in this process.
        monkeypatch: The test's. Nothing is set through it: it is here so that every
            test that starts a run's process by hand gives its helper the same thing
            (:func:`prepare_run`).
    """
    if local._run_libraries_file() is None:
        spec = JOB_RUNNERS.get(job_type_tag(job))
        if spec is not None:
            run_dir = Path(spec.run_dir_for(executor._experiment_root, job))
            run_dir.mkdir(parents=True, exist_ok=True)
            give_libraries(run_dir)
    return executor.start(job, local.Grant(None, 1, "job", ()), code=session_copy())


#: The stand-in coordinators :func:`start_coordinator` started that may still run, kept
#: so that a running one is never garbage-collected with a warning.
_coordinators: list[subprocess.Popen] = []


def start_coordinator(
    run_dir: Path | str,
    runner_modules,
    *,
    entrypoint: str = "detail.executor.coordinator",
    code: CodeCopy,
) -> subprocess.Popen:
    """Start a stand-in coordinator on a hand-built run folder, with no scheduler, and
    return its process.

    What the queue's scheduler does for a run it gives something to, after what the
    run's launch did: the run's libraries reference is written into ``run_dir``, and the
    coordinator is started through ``local.start_detached`` from ``code``, with the run
    directory on its command line and its log in the run folder. Its experiment is the
    run's (``<experiment>/<runs|distill>/<run_id>``).

    Each call first reaps the coordinators earlier calls started that have ended. The
    caller waits for the one it gets back (:func:`wait_for_coordinator`).
    """
    run_dir = Path(run_dir)
    _coordinators[:] = [proc for proc in _coordinators if proc.poll() is None]
    run_facts.record_libraries(
        run_dir / run_facts.LIBRARIES_FILENAME, entry=None, copy_root=code.root
    )
    proc = local.start_detached(
        entrypoint,
        [str(run_dir)],
        code=code,
        experiment_dir=run_dir.parents[1],
        runner_modules=runner_modules,
        log_path=rundir.log_path(run_dir, rundir.COORDINATOR_LOG_FILENAME),
    )
    _coordinators.append(proc)
    return proc


#: Hang detector for a wait on another process: it reaches the awaited state in about a
#: second, and a test that waits this long has found a process that never will.
WAIT_S = 60.0


def until(condition, what: str, timeout: float = WAIT_S) -> None:
    """Wait for ``condition()`` to hold; fail saying ``what`` never happened."""
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.02)


def detection_job(job_id: str = "det_01") -> DetectionJob:
    """A job for a stand-in runner registered as ``detection``: its fields are valid and
    mean nothing."""
    return DetectionJob(
        job_id=job_id,
        recording_id="recording_001",
        model_id="sam3",
        prompt=Prompt(targets=[PromptTarget("mouse", TextCue("mouse"))]),
        conf_threshold=0.5,
        compute=ComputeTarget("cpu", None, None, None),
        created_at="2026-01-01T00:00:00Z",
    )


# --- what a test of a run's real processes reads and waits on -------------------------- #
def read_json(path: Path | str):
    """A JSON file another process wrote. Through the retrying read: on Windows a read
    made the instant a file is moved into place, or while a scanner holds it, is refused
    for a moment."""
    return json.loads(atomic.read_text(path))


def read_yaml(path: Path | str):
    """A YAML file another process wrote, read as ``read_json`` reads."""
    return yaml.safe_load(atomic.read_text(path))


def same(path: Path | str) -> str:
    """``path`` in the one spelling two processes agree on (links followed, case folded
    where the file system folds it), to compare folders that processes report."""
    return os.path.normcase(os.path.realpath(path))


def path_with(folder: Path | str, inherited: str | None) -> str:
    """``PYTHONPATH`` with ``folder`` first, for a process that has to find a stand-in."""
    return os.pathsep.join([str(folder), *([inherited] if inherited else [])])


def wait_for_coordinator(started: subprocess.Popen, timeout: float = WAIT_S) -> None:
    """Wait for a coordinator this process started (the process :func:`start_coordinator`
    returned), stop it if it outlives ``timeout``, and reap it either way."""
    try:
        started.wait(timeout=timeout)
    finally:
        if started.poll() is None:
            local._kill_tree(started.pid, force=True)
            started.wait(timeout=timeout)
        _coordinators[:] = [proc for proc in _coordinators if proc is not started]


def kill_alone(pid: int) -> None:
    """Kill the process ``pid`` outright and nothing it started, as a crash of it does.
    Where a process has a group of its own (POSIX) its group is killed. On Windows
    ``local._kill_tree`` is ``taskkill /T``: used on a scheduler it would also end every
    coordinator and worker below it, which a crash of the scheduler leaves running."""
    if os.name != "nt":
        local._kill_tree(pid, force=True)
        return
    with contextlib.suppress(psutil.NoSuchProcess):
        psutil.Process(pid).kill()


def is_process(reported: int, *, started: int) -> bool:
    """Whether the live process that gives its pid as ``reported`` is the one whose
    start gave ``started``. They differ where the Python of a virtual environment is a
    launcher (uv's on Windows): the pid a start returns is the launcher's, and the
    Python that runs the module is its child."""
    return reported == started or psutil.Process(reported).ppid() == started
