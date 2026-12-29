"""The copy guard, through real processes (``DESIGN_PLAN.md`` §6 *The copy guard*, *When a
copy is removed*).

**The class: a process of a run that silently runs other code than its run started with.**
A process started with ``PYTHONPATH`` naming a copy that has gone does not fail at import.
Python finds the next ``detail`` on its path, the installed one, and runs it. Nothing is
wrong at any line of that process, so only the check its ``main`` makes first can stop
it: the worker, the processing coordinator and the distill coordinator each refuse to work
unless they run the copy their run named.

**Why the processes are real.** The guard compares where Python imported Detail from with
what the launch said. Called in the test's own process, both are whatever the test set.
Here the interpreter is started as a launch starts it, with the copy's folder deleted, or
with an import path that does not hold the copy, and what it then does is read from its
``job.json``, its run record and its log.

**The order the guard works in** is the second thing checked. The check writes nothing.
A process holds its experiment first, and one refused its experiment (another computer has
it) exits without writing, whatever the guard found. Those cases sit beside the experiment
lock's own (``tests/api/test_experiment_open_lock.py``).

The processes are started with ``local.start_detached``, as ``LocalExecutor.start`` and
``code_stand_in.start_coordinator`` start them, with their log outside the experiment: the line a
launcher writes at the top of a log is then not counted as something the process wrote.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from detail.api.experiment import Experiment
from detail.core import child_python
from detail.core import codefiles
from detail.core import processes
from detail.core.dataclasses import JobStatus
from detail.executor import local
from detail.executor import rundir
from detail.executor import worker
from detail.executor.runners import JOB_RUNNERS
from detail.executor.runners import register_runner
from detail.storage import code_copies
from detail.storage import distill_runs as distill_store
from detail.storage import runs as runs_store
from tests import code_stand_in
from tests import lock_stand_in as other

#: Hang detector for one process to start and end. It takes a second or two.
_TIMEOUT_S = 60.0

_CHECKOUT = child_python.package_root()
_RUNNER = "copy_guard_runner"
_UNSET_TEXT = "This process was not started from a run's copy of Detail's code."

#: A job runner that leaves a file when it is imported and another when it runs, so a
#: test can tell that neither happened. With ``COPY_GUARD_WAIT`` set it then waits, for
#: the test that kills it.
_RUNNER_SOURCE = """
import os
from pathlib import Path

from detail.executor.runners import register_runner

_MARKERS = Path(os.environ["COPY_GUARD_MARKERS"])
(_MARKERS / f"imported-{os.getpid()}").write_text("", encoding="utf-8")


def _run_dir_for(experiment_root, job):
    return Path(experiment_root) / "runs" / job.job_id


@register_runner("detection", run_dir_for=_run_dir_for)
def run(job, run_dir, progress_cb, stop_event):
    (_MARKERS / f"ran-{os.getpid()}").write_text("", encoding="utf-8")
    if os.environ.get("COPY_GUARD_WAIT"):
        stop_event.wait(120)
"""

#: A coordinator that starts one worker, as a run's coordinator starts each of its
#: workers, and waits for it. argv: its run folder, ``<experiment>/distill/<run>``.
_COORDINATOR_SOURCE = """
import os
import sys
from pathlib import Path

from detail.executor import rundir
from detail.executor.local import Grant
from detail.executor.local import LocalExecutor
from detail.executor.runners import start_run_process
from detail.storage import code_copies


def main():
    experiment_dir = Path(sys.argv[1]).parents[1]
    refusal = start_run_process()
    if refusal is not None:
        raise SystemExit(refusal)
    # As a real coordinator does: it names its run's record of the libraries, which
    # `start_coordinator` wrote, as the run's launch does, for the workers it starts.
    os.environ[rundir.LIBRARIES_FILE_ENV] = str(Path(sys.argv[1]) / "libraries.yaml")
    job = rundir.read_job(experiment_dir / "runs" / "det_01")
    executor = LocalExecutor(experiment_dir, runner_modules=("copy_guard_runner",))
    with code_copies.for_launch() as code:
        executor.start(job, Grant(None, 1, "job", ()), code=code)
    for _ in executor.stream_progress(job.job_id):
        pass


if __name__ == "__main__":
    main()
"""


@pytest.fixture(autouse=True)
def _no_holds_left_behind():
    yield
    other.forget_holds()
    worker._HOLD_LOST.clear()
    worker._JOB_ENDED.clear()


@pytest.fixture
def markers(tmp_path, monkeypatch) -> Path:
    """The stand-ins, where the processes started here find them, and the folder their
    runner leaves its files in.

    A process's import path is its copy, then what it inherits. Here that is the
    stand-ins and then the checkout under test, so a process whose copy is gone falls
    back to the code under test, as it falls back to the installed Detail on a user's
    computer. In a second checkout of the repository the installed Detail is another
    checkout's code, which may have no guard at all.
    """
    stand_ins = tmp_path / "stand_ins"
    stand_ins.mkdir()
    (stand_ins / f"{_RUNNER}.py").write_text(_RUNNER_SOURCE, encoding="utf-8")
    (stand_ins / "copy_guard_coordinator.py").write_text(
        _COORDINATOR_SOURCE, encoding="utf-8"
    )
    fallback = child_python.module_env().get("PYTHONPATH")
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join([str(stand_ins), *([fallback] if fallback else [])]),
    )
    folder = tmp_path / "markers"
    folder.mkdir()
    monkeypatch.setenv("COPY_GUARD_MARKERS", str(folder))
    return folder


@pytest.fixture
def copies(tmp_path, monkeypatch) -> Path:
    """A copies folder of this test's own: the session's copy is never deleted or swept."""
    folder = tmp_path / "copies"
    monkeypatch.setenv(code_copies.COPIES_DIR_ENV, str(folder))
    return folder


@pytest.fixture
def gone(copies) -> code_copies.CodeCopy:
    """A launch's copy whose folder was deleted before the run's process started."""
    with code_copies.for_launch() as code:
        pass
    shutil.rmtree(code.root)
    return code


@pytest.fixture
def experiment(tmp_path) -> Experiment:
    return Experiment.create("study", tmp_path)


def _missing_text(code: code_copies.CodeCopy) -> str:
    return (
        f"This run's copy of Detail's code is missing ({code.key}), so it was not "
        "started. Start the run again."
    )


def _job(experiment_dir: Path) -> Path:
    run_dir = Path(experiment_dir) / "runs" / "det_01"
    run_dir.mkdir(parents=True)
    rundir.init_run_dir(run_dir, code_stand_in.detection_job())
    # As the launch of a single job leaves it: with the record of the libraries the run
    # starts with, which a worker checks before it works.
    code_stand_in.give_libraries(run_dir)
    return run_dir


def _job_outcome(experiment_dir: Path, run_dir: Path) -> tuple[str, str | None]:
    envelope = rundir.read_envelope(run_dir)
    return envelope["status"], envelope.get("error")


def _processing_run(experiment_dir: Path) -> Path:
    runs_store.write_run(
        experiment_dir,
        "run_001",
        {
            "id": "run_001",
            "module_id": "detection",
            "recording_ids": [],
            "config": {},
            "per_recording": {},
            "status": "running",
            "created_at": "2026-01-01T00:00:00Z",
        },
    )
    return runs_store.run_dir(experiment_dir, "run_001")


def _distill_run(experiment_dir: Path) -> Path:
    distill_store.write_run(
        experiment_dir,
        "distill_001",
        {
            "id": "distill_001",
            "status": "running",
            "stages": [],
            "created_at": "2026-01-01T00:00:00Z",
        },
    )
    return distill_store.run_dir(experiment_dir, "distill_001")


def _run_outcome(store):
    def outcome(experiment_dir: Path, run_dir: Path) -> tuple[str, str | None]:
        record = store.read_run(experiment_dir, run_dir.name)
        return record["status"], record.get("error")

    return outcome


#: Every process of a run that makes the check: its module, how its run is written before
#: it starts, and how what it recorded is read back.
RUN_PROCESSES = [
    pytest.param("detail.executor.worker", _job, _job_outcome, id="worker"),
    pytest.param(
        "detail.executor.coordinator",
        _processing_run,
        _run_outcome(runs_store),
        id="coordinator",
    ),
    pytest.param(
        "detail.executor.distill_coordinator",
        _distill_run,
        _run_outcome(distill_store),
        id="distill_coordinator",
    ),
]


def _start(module: str, run_dir: Path, code, experiment_dir: Path, log: Path):
    return local.start_detached(
        module,
        [str(run_dir)],
        code=code,
        experiment_dir=experiment_dir,
        runner_modules=(_RUNNER,),
        log_path=log,
    )


def _log_lines(log: Path) -> list[str]:
    """What the process itself wrote to its log: every line but the launcher's header."""
    text = log.read_text(encoding="utf-8-sig", errors="replace")
    return [
        line
        for line in text.splitlines()
        if line.strip() and not line.startswith("===== attempt started")
    ]


def _left(markers: Path) -> list[str]:
    """What the stand-in runner left, without the pids: ``imported``, ``ran``."""
    return sorted(entry.name.split("-")[0] for entry in markers.iterdir())


# --------------------------------------------------------------------------- #
# a copy that is gone
# --------------------------------------------------------------------------- #
def test_a_worker_started_from_its_copy_runs_its_job(experiment, markers, tmp_path):
    """The contrast for every refusal below: the same start, with the copy there."""
    run_dir = _job(experiment.dir)
    proc = _start(
        "detail.executor.worker",
        run_dir,
        code_stand_in.session_copy(),
        experiment.dir,
        tmp_path / "worker.log",
    )
    assert proc.wait(timeout=_TIMEOUT_S) == 0
    assert _job_outcome(experiment.dir, run_dir) == ("complete", None)
    assert _left(markers) == ["imported", "ran"]


@pytest.mark.parametrize("module,make_run,outcome", RUN_PROCESSES)
def test_a_process_whose_copy_is_gone_records_failed_and_does_no_work(
    experiment, markers, gone, tmp_path, module, make_run, outcome
):
    run_dir = make_run(experiment.dir)
    proc = _start(module, run_dir, gone, experiment.dir, tmp_path / "process.log")
    assert proc.wait(timeout=_TIMEOUT_S) == 1

    assert outcome(experiment.dir, run_dir) == ("failed", _missing_text(gone))
    # The installed runner did not run in the copy's place, and was not even imported.
    assert _left(markers) == []


@pytest.mark.parametrize("module,make_run,outcome", RUN_PROCESSES)
def test_a_process_whose_copy_is_gone_writes_nothing_in_another_computers_experiment(
    experiment, markers, gone, tmp_path, module, make_run, outcome
):
    run_dir = make_run(experiment.dir)
    experiment.close()
    other.forget_holds()
    other.other_takes_over(experiment.dir, age=5)  # taken while the process waited
    before = other.tree_bytes(experiment.dir)
    log = tmp_path / "process.log"

    proc = _start(module, run_dir, gone, experiment.dir, log)
    assert proc.wait(timeout=_TIMEOUT_S) == 1

    assert other.tree_bytes(experiment.dir) == before, (
        "a refused process must not record its missing copy: the experiment is another "
        "computer's"
    )
    assert outcome(experiment.dir, run_dir)[0] != "failed"
    # In a real run the log is inside the experiment, so it is part of "nothing".
    assert _log_lines(log) == []
    assert _left(markers) == []


# --------------------------------------------------------------------------- #
# a copy that is there, and a Python that did not import it
# --------------------------------------------------------------------------- #
def test_a_python_that_did_not_import_its_copy_says_so_without_a_path_in_the_record(
    experiment, markers
):
    code = code_stand_in.session_copy()
    run_dir = _job(experiment.dir)
    # The one environment a test builds itself, because it is the broken environment
    # under test: everything a launch sets, and an import path that does not hold the
    # copy, so this Python imports the checkout while its run names the copy.
    env = local.copy_process_env(
        code, experiment_dir=experiment.dir, runner_modules=(_RUNNER,)
    )
    env["PYTHONPATH"] = os.environ["PYTHONPATH"]
    done = subprocess.run(
        child_python.module_command("detail.executor.worker", str(run_dir)),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
        timeout=_TIMEOUT_S,
        **local.new_process_group_kwargs(),
    )
    assert done.returncode == 1, done.stdout

    status, error = _job_outcome(experiment.dir, run_dir)
    assert status == "failed"
    assert error == (
        f"This run's copy of Detail's code is there ({code.key}), but this Python "
        "imported Detail from another folder: it does not follow PYTHONPATH. Starting "
        "the run again will not help; the Python environment has to be put right first."
    )
    # A record holds no absolute path; the folder is in the process's log.
    record = (run_dir / rundir.JOB_FILENAME).read_text(encoding="utf-8-sig")
    assert str(_CHECKOUT) not in record and str(code.root.parent) not in record
    assert f"Detail was imported from {_CHECKOUT}," in done.stdout
    assert _left(markers) == []


# --------------------------------------------------------------------------- #
# the guard is main's
# --------------------------------------------------------------------------- #
def test_run_job_called_directly_runs_the_job_without_a_copy(tmp_path, monkeypatch):
    monkeypatch.delenv(codefiles.COPY_ENV, raising=False)
    monkeypatch.delenv("DETAIL_EXPERIMENT_DIR", raising=False)
    monkeypatch.delenv("DETAIL_RUNNER_MODULES", raising=False)
    ran = []
    prior = JOB_RUNNERS.get("detection")
    register_runner(
        "detection", run_dir_for=lambda root, job: Path(root) / "runs" / job.job_id
    )(lambda job, run_dir, progress_cb, stop_event: ran.append(Path(run_dir)))
    try:
        # `main` in the same process and the same state refuses: the check is there.
        refused = _job(tmp_path / "through_main")
        assert worker.main([str(refused)]) == 1
        assert _job_outcome(tmp_path, refused) == ("failed", _UNSET_TEXT)
        assert ran == []

        run_dir = _job(tmp_path / "direct")
        assert worker.run_job(run_dir) == JobStatus.COMPLETE
    finally:
        JOB_RUNNERS.pop("detection", None)
        if prior is not None:
            JOB_RUNNERS["detection"] = prior
    assert ran == [run_dir]
    assert _job_outcome(tmp_path, run_dir) == ("complete", None)


# --------------------------------------------------------------------------- #
# a crash
# --------------------------------------------------------------------------- #
def test_a_killed_coordinator_and_worker_keep_nothing_after_the_next_sweep(
    markers, copies, tmp_path, monkeypatch
):
    monkeypatch.setenv("COPY_GUARD_WAIT", "1")
    experiment_dir = tmp_path / "experiment"
    job_dir = _job(experiment_dir)
    run_dir = experiment_dir / "distill" / "run_001"
    run_dir.mkdir(parents=True)
    in_use = copies / code_copies.IN_USE_DIRNAME
    pids: list[int] = []
    coordinator = None
    try:
        with code_copies.for_launch() as code:
            coordinator = code_stand_in.start_coordinator(
                run_dir, (_RUNNER,), entrypoint="copy_guard_coordinator", code=code
            )
            pids.append(coordinator.pid)
        code_stand_in.until(
            lambda: "ran" in _left(markers), "the worker to start its job"
        )
        # Its pid is recorded after its in-use file is written, so both are there now.
        code_stand_in.until(
            lambda: rundir.read_pid(job_dir) is not None, "the worker's pid"
        )
        pids.append(rundir.read_pid(job_dir))

        # The launch's own hold went with the launch; each process has a file of its own.
        # The worker's names the process that was started, and the worker reports its own
        # pid: its child's, where the Python of a virtual environment is a launcher.
        users = {int(path.name.split("-")[0]) for path in in_use.iterdir()}
        assert len(users) == 2 and coordinator.pid in users
        (started,) = users - {coordinator.pid}
        assert code_stand_in.is_process(pids[-1], started=started)
        assert code_copies.sweep() == []
        assert code.root.is_dir()
    finally:
        for pid in pids:
            local._kill_tree(pid, force=True)  # outright: neither can tidy up
        if coordinator is not None:
            code_stand_in.wait_for_coordinator(coordinator)
    for pid in pids:
        code_stand_in.until(
            lambda: processes.process_start(pid) is None, f"process {pid} to end"
        )

    assert len(list(in_use.iterdir())) == 2  # nothing deleted its own file
    assert code_copies.sweep() == [code.key]
    assert list(in_use.iterdir()) == []
    assert not code.root.exists()
