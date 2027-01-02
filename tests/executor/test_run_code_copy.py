"""Every process of a run starts from the run's copy of Detail's code (``DESIGN_PLAN.md``
§6 *How every process of a run starts from its copy*).

**What is checked.** A launch takes a copy of the ``detail`` package and hands it to
whatever starts the run's first process. From there on the copy has to reach every process
of the run by itself: the coordinator, each worker the coordinator starts, and the
``multiprocessing`` ``spawn`` children a worker starts. Each stand-in below writes down
the ``detail.__file__`` it imported, and every one of them has to be inside the copies
folder and none inside the checkout.

**Why the processes are real.** Which ``detail`` a process imports is decided by its
interpreter from ``PYTHONPATH``, the start folder and what is installed. A test that only
read the environment a launch built would pass on an environment Python then ignores.

**Why the launch is in a process of its own.** ``PIPELINE_RUNNERS`` reads
``DETAIL_EXTRA_RUNNER_MODULES`` once, when ``detail.api._runner_modules`` is imported, and
the test process imported it long ago. The stand-in processing module is also kept out of
this process's registries that way: registering a module here would show it to every later
test on the same worker.

**The one real run.** One launcher process starts one ``run_processing`` run over two
recordings and one single job, in a module-scoped fixture every test reads.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from detail.api._runner_modules import EXTRA_RUNNER_MODULES_ENV
from detail.core import child_python
from detail.core import codefiles
from detail.core.dataclasses import JobStatus
from detail.executor import local
from detail.executor import rundir
from detail.executor.runners import JOB_RUNNERS
from detail.storage import code_copies
from tests import code_stand_in

#: Hang detector for one process to start and report. It takes a few seconds.
_TIMEOUT_S = 60.0
#: Hang detector for the launcher, which waits for a coordinator, three workers and
#: their pool children. Longer than one process's, and below the suite's own per-test
#: watchdog, so a stuck launch fails here with the launcher's output.
_LAUNCH_TIMEOUT_S = 100.0

_CHECKOUT = child_python.package_root()
_UNSET_TEXT = "This process was not started from a run's copy of Detail's code."

#: What each process writes down about itself.
_WHERE = '''
import os

import detail


def where(role):
    return {
        "role": role,
        "pid": os.getpid(),
        "file": detail.__file__,
        "copy": os.environ.get("DETAIL_CODE_COPY"),
        "runner_modules": os.environ.get("DETAIL_RUNNER_MODULES", ""),
    }


def pool_child(_):
    return where("pool_child")


def with_pool_child(role):
    """This process, and a ``spawn`` pool child it starts."""
    import multiprocessing

    with multiprocessing.get_context("spawn").Pool(1) as pool:
        return [where(role), pool.apply(pool_child, (0,))]
'''

#: A processing module. Only ``DETAIL_EXTRA_RUNNER_MODULES`` names it, so a process that
#: runs it got that variable and read it. ``validate`` runs in the launcher and again in
#: the coordinator; each writes its own report.
_MODULE = """
import json
import os
import sys
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path

import code_copy_where
from detail.executor.runners import ProcessingModule
from detail.executor.runners import register_processing_module
from detail.storage import experiment as experiment_store


@dataclass
class WhereJob:
    job_id: str
    recording_id: str

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        return cls(**data)


@register_processing_module
class Where(ProcessingModule):
    module_id = "code_where"
    id_prefix = "where"
    runs_key = "detection_runs"  # a list recording.yaml knows; nothing else is borrowed
    upstream = None
    job_class = WhereJob
    progress_counts_frames = False
    resumes = False

    def validate(self, recording_dir, recording_data, config):
        main = getattr(sys.modules["__main__"], "__spec__", None)
        role = main.name if main else "launcher"
        report = Path(os.environ["CODE_WHERE_REPORT"]) / f"{role}-{os.getpid()}.json"
        report.write_text(json.dumps(code_copy_where.where(role)), encoding="utf-8")
        return config

    def build_job(self, recording_id, run_id, config):
        return WhereJob(job_id=run_id, recording_id=recording_id)

    def runner(self, job, run_dir, progress_cb, stop_event):
        found = code_copy_where.with_pool_child("worker")
        Path(run_dir, "where.json").write_text(json.dumps(found), encoding="utf-8")

    def run_dir_for(self, experiment_root, job):
        recording = experiment_store.recording_path(experiment_root, job.recording_id)
        return recording / "code_where" / job.job_id

    def output_path(self, run_id):
        return f"code_where/{run_id}/"
"""

#: A plain job runner, for a job this test process starts itself.
_RUNNER = """
import json
from pathlib import Path

import code_copy_where
from detail.executor.runners import register_runner


def _run_dir_for(experiment_root, job):
    return Path(experiment_root) / "runs" / job.job_id


@register_runner("detection", run_dir_for=_run_dir_for)
def run(job, run_dir, progress_cb, stop_event):
    found = code_copy_where.with_pool_child("worker")
    Path(run_dir, "where.json").write_text(json.dumps(found), encoding="utf-8")
"""

#: A coordinator shaped like the distill one: it makes the copy check, then starts a
#: worker as ``label_dataset`` and ``train_model`` do inside a distill, with the copy
#: ``for_launch`` gives a process of a run. argv: the run folder,
#: ``<experiment>/distill/<run>``; the job it starts is the one written beforehand at
#: ``<experiment>/runs/det_01``.
_COORDINATOR = """
import json
import os
import sys
from pathlib import Path

import code_copy_where
from detail.executor.runners import start_run_process


def main():
    run_dir = Path(sys.argv[1])
    experiment_dir = run_dir.parents[1]
    report = {"coordinator": code_copy_where.where("coordinator")}
    report["refusal"] = start_run_process()
    if report["refusal"] is None:
        from detail.executor import rundir
        from detail.executor.local import Grant
        from detail.executor.local import LocalExecutor
        from detail.storage import code_copies

        # As a real coordinator does once it holds its experiment: it names its run's
        # record of the libraries (`start_coordinator` wrote it) for the workers it
        # starts. A run's process that names none is refused the start.
        os.environ[rundir.LIBRARIES_FILE_ENV] = str(run_dir / "libraries.yaml")
        job = rundir.read_job(experiment_dir / "runs" / "det_01")
        executor = LocalExecutor(
            experiment_dir, runner_modules=("code_copy_where_runner",)
        )
        with code_copies.for_launch() as code:
            report["launch_copy"] = str(code.root)
            executor.start(job, Grant(None, 1, "job", ()), code=code)
        for _ in executor.stream_progress(job.job_id):
            pass
        report["worker_status"] = executor.status(job.job_id).value
    (run_dir / "coordinator.json").write_text(json.dumps(report), encoding="utf-8")


if __name__ == "__main__":
    main()
"""

#: argv: the folder to make the experiment in, the file to write the result to. Starts a
#: single job through the API and a processing run over two other recordings, and waits
#: for both.
_LAUNCHER = """
import json
import sys
from pathlib import Path

from detail.api.experiment import Experiment

root, out = Path(sys.argv[1]), Path(sys.argv[2])
experiment = Experiment.create("study", root)
for recording_id in ("recording_000", "recording_001", "recording_002"):
    experiment.create_recording(recording_id)
single = experiment.get_recording("recording_002").run("code_where", {})
run = experiment.run_processing("code_where", ["recording_000", "recording_001"], {})
run.wait()
single.wait()
result = {
    "run": [run.id, run.status, run.error],
    "single": [single.id, str(single.status), single.error],
}
out.write_text(json.dumps(result), encoding="utf-8")
experiment.close()
"""

_STAND_INS = {
    "code_copy_where": _WHERE,
    "code_copy_where_module": _MODULE,
    "code_copy_where_runner": _RUNNER,
    "code_copy_where_coordinator": _COORDINATOR,
}


def _under(path: Path | str, folder: Path | str) -> bool:
    return code_stand_in.same(path).startswith(code_stand_in.same(folder) + os.sep)


def _assert_from_copy(records: list[dict], copies: Path | str) -> None:
    """Every process in ``records`` imported Detail from a copy under ``copies``, the one
    it was told, and none imported the checkout."""
    assert records, "no process wrote down where it imported Detail from"
    for record in records:
        assert _under(record["file"], copies), record
        assert not _under(record["file"], _CHECKOUT), record
        assert record["copy"] and _under(record["file"], record["copy"]), record


@pytest.fixture(scope="module")
def stand_ins(tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("code_copy_stand_ins")
    for name, source in _STAND_INS.items():
        (folder / f"{name}.py").write_text(source, encoding="utf-8")
    return folder


@pytest.fixture(scope="module")
def launched(tmp_path_factory, stand_ins) -> dict:
    """One launcher process: a processing run over two recordings and a single job, each
    started through the API from a checkout, as an app or a script starts them."""
    root = tmp_path_factory.mktemp("code_copy_launch")
    copies, report, out = root / "copies", root / "report", root / "result.json"
    report.mkdir()
    env = child_python.module_env()
    env.pop(codefiles.COPY_ENV, None)
    env.update(
        {
            "PYTHONPATH": code_stand_in.path_with(stand_ins, env.get("PYTHONPATH")),
            EXTRA_RUNNER_MODULES_ENV: "code_copy_where_module",
            code_copies.COPIES_DIR_ENV: str(copies),
            "DETAIL_CONFIG_DIR": str(root / "config"),
            "CODE_WHERE_REPORT": str(report),
            # The launcher's own queue folder is under its config folder, and its
            # scheduler exits a second after its last run has ended.
            "DETAIL_SCHEDULER_IDLE_EXIT_S": "1",
            "DETAIL_CPU_CORES": "4",
        }
    )
    done = subprocess.run(
        [child_python.interpreter(), "-P", "-c", _LAUNCHER, str(root), str(out)],
        # Started in the checkout, and every process of the run inherits that: the
        # folder a process is started in is where Python would find another `detail`.
        cwd=_CHECKOUT,
        env=env,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=_LAUNCH_TIMEOUT_S,
        **local.new_process_group_kwargs(),
    )
    assert done.returncode == 0, done.stdout + done.stderr
    experiment = root / "study"
    jobs = {
        path.relative_to(experiment).parts[1]: code_stand_in.read_json(path)
        for path in sorted(experiment.glob("recordings/*/code_where/*/where.json"))
    }
    return {
        "copies": copies,
        "result": code_stand_in.read_json(out),
        "reports": [code_stand_in.read_json(path) for path in sorted(report.iterdir())],
        "jobs": jobs,
    }


#: argv: a folder to make the experiment in, an out file. Each launch passes its own
#: checks and is then refused its copy (the copies folder cannot be made). Writes what
#: each launch raised and the experiment's files before and after, lock folder apart.
_REFUSED_LAUNCHER = """
import json
import sys
from pathlib import Path

from detail.api.experiment import Experiment

root, out = Path(sys.argv[1]), Path(sys.argv[2])
experiment = Experiment.create("study", root)
for recording_id in ("recording_000", "recording_001"):
    experiment.create_recording(recording_id)


def files():
    return sorted(
        path.relative_to(experiment.dir).as_posix()
        for path in experiment.dir.rglob("*")
        if ".detail_lock" not in path.parts
    )


def texts():
    return {
        name: (experiment.dir / name).read_bytes().hex()
        for name in files()
        if (experiment.dir / name).is_file()
    }


before = [files(), texts()]
raised = {}
launches = {
    "single": lambda: experiment.get_recording("recording_001").run("code_where", {}),
    "run": lambda: experiment.run_processing("code_where", ["recording_000"], {}),
}
for name, launch in launches.items():
    try:
        launch()
        raised[name] = None
    except Exception as exc:
        raised[name] = [type(exc).__name__, str(exc)]
result = {"raised": raised, "unchanged": [files(), texts()] == before, "left": files()}
out.write_text(json.dumps(result), encoding="utf-8")
experiment.close()
"""


def test_a_launch_refused_its_copy_after_its_checks_leaves_nothing_behind(
    tmp_path, stand_ins
):
    """The boundary each launch places by hand: its checks come first, and everything it
    writes comes after the copy is taken. These two launches pass their checks (a real
    module, real recordings) and are then refused the copy, as when the disk is full or
    the copies folder cannot be written. No run record, no run folder and no reserved id
    may be left: a write moved above the copy would leave a run stuck "running"."""
    blocker = tmp_path / "a-file"
    blocker.write_text("", encoding="utf-8")
    out = tmp_path / "result.json"
    env = child_python.module_env()
    env.pop(codefiles.COPY_ENV, None)
    env.update(
        {
            "PYTHONPATH": code_stand_in.path_with(stand_ins, env.get("PYTHONPATH")),
            EXTRA_RUNNER_MODULES_ENV: "code_copy_where_module",
            code_copies.COPIES_DIR_ENV: str(blocker / "copies"),  # cannot be made
            "DETAIL_CONFIG_DIR": str(tmp_path / "config"),
            "CODE_WHERE_REPORT": str(tmp_path),
            "DETAIL_SCHEDULER_IDLE_EXIT_S": "1",
        }
    )
    done = subprocess.run(
        [
            child_python.interpreter(),
            "-P",
            "-c",
            _REFUSED_LAUNCHER,
            str(tmp_path / "root"),
            str(out),
        ],
        cwd=_CHECKOUT,
        env=env,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=_LAUNCH_TIMEOUT_S,
        **local.new_process_group_kwargs(),
    )
    assert done.returncode == 0, done.stdout + done.stderr
    result = code_stand_in.read_json(out)
    for launch, raised in result["raised"].items():
        assert raised is not None, f"{launch} was not refused"
        kind, message = raised
        assert kind == "CodeCopyError", (launch, raised)
        assert message.startswith("Could not copy Detail's code for this run into ")
    assert result["unchanged"], f"a refused launch left: {result['left']}"
    assert not [name for name in result["left"] if name.startswith("runs/")]


@pytest.fixture
def runner(stand_ins, monkeypatch):
    """The plain job runner, where this process and the processes it starts find it."""
    monkeypatch.syspath_prepend(str(stand_ins))
    monkeypatch.setenv(
        "PYTHONPATH", code_stand_in.path_with(stand_ins, os.environ.get("PYTHONPATH"))
    )
    prior = JOB_RUNNERS.get("detection")
    yield "code_copy_where_runner"
    # The registry is this process's own: the real detection runner comes back, and the
    # stand-in is imported afresh by the next test that asks for it.
    JOB_RUNNERS.pop("detection", None)
    if prior is not None:
        JOB_RUNNERS["detection"] = prior
    for name in _STAND_INS:
        sys.modules.pop(name, None)


# --------------------------------------------------------------------------- #
# a run launched through the API
# --------------------------------------------------------------------------- #
def test_the_launcher_itself_runs_the_checkout(launched):
    """The contrast every other case is read against: the report can name a checkout."""
    [launcher] = [r for r in launched["reports"] if r["role"] == "launcher"]
    assert _under(launcher["file"], _CHECKOUT)
    assert launcher["copy"] is None
    assert launched["result"]["run"][1:] == ["complete", None]
    assert launched["result"]["single"][1:] == ["complete", None]


def test_every_process_of_a_processing_run_imports_the_copy(launched):
    coordinators = [
        r for r in launched["reports"] if r["role"] == "detail.executor.coordinator"
    ]
    workers = [launched["jobs"][name] for name in ("recording_000", "recording_001")]
    processes = coordinators + [record for job in workers for record in job]

    # Two coordinators, which the queue's scheduler started: the run's, and the one of
    # the run `Recording.run` made of one recording. Under the run's, a worker and a
    # pool child for each recording.
    assert len({r["pid"] for r in coordinators}) == 2
    assert sorted(r["role"] for job in workers for r in job) == [
        "pool_child",
        "pool_child",
        "worker",
        "worker",
    ]
    assert len({r["pid"] for r in processes}) == 6
    _assert_from_copy(processes, launched["copies"])


def test_one_recordings_run_launched_through_the_api_imports_the_copy(launched):
    worker, pool_child = launched["jobs"]["recording_002"]
    assert (worker["role"], pool_child["role"]) == ("worker", "pool_child")
    assert worker["pid"] != pool_child["pid"]
    _assert_from_copy([worker, pool_child], launched["copies"])


def test_one_copy_serves_both_launches_and_the_launches_inside_the_run(launched):
    """A coordinator's own launches (one per recording) take no new copy, and a second
    launch of the same code finds the first one's."""
    [copy] = [
        entry
        for entry in launched["copies"].iterdir()
        if (entry / "detail" / "__init__.py").is_file()
    ]
    told = {r["copy"] for job in launched["jobs"].values() for r in job}
    told |= {r["copy"] for r in launched["reports"] if r["role"] != "launcher"}
    assert {code_stand_in.same(path) for path in told} == {code_stand_in.same(copy)}


def test_the_extra_runner_module_reaches_every_worker(launched):
    """The stand-in module is named by ``DETAIL_EXTRA_RUNNER_MODULES`` and by nothing
    else. A coordinator started from a copy reads the variable through the copy's own
    list, so each worker it starts is told the module too, as the single job's is."""
    assert sorted(launched["jobs"]) == [
        "recording_000",
        "recording_001",
        "recording_002",
    ]
    for job in launched["jobs"].values():
        for record in job:
            names = record["runner_modules"].split(",")
            assert names[-1] == "code_copy_where_module", record
            assert "detail.pipeline.detection" in names, record


# --------------------------------------------------------------------------- #
# below the launch: a worker started with a copy, and a coordinator that starts one
# --------------------------------------------------------------------------- #
def test_a_job_started_with_a_copy_runs_from_it(tmp_path, runner, monkeypatch):
    code = code_stand_in.session_copy()
    executor = local.LocalExecutor(
        tmp_path, runner_modules=(runner,), poll_interval=0.02
    )
    job_id = code_stand_in.start_job(
        executor, code_stand_in.detection_job(), monkeypatch
    )
    assert executor._procs[job_id].wait(timeout=_TIMEOUT_S) == 0
    assert executor.status(job_id) == JobStatus.COMPLETE

    found = code_stand_in.read_json(tmp_path / "runs" / job_id / "where.json")
    assert [record["role"] for record in found] == ["worker", "pool_child"]
    _assert_from_copy(found, code.root.parent)
    assert {code_stand_in.same(record["copy"]) for record in found} == {
        code_stand_in.same(code.root)
    }


def test_a_coordinator_and_the_worker_it_starts_run_from_the_copy(tmp_path, runner):
    code = code_stand_in.session_copy()
    run_dir = tmp_path / "distill" / "run_001"
    for folder in (run_dir, tmp_path / "runs" / "det_01"):
        folder.mkdir(parents=True)
    rundir.init_run_dir(tmp_path / "runs" / "det_01", code_stand_in.detection_job())
    started = code_stand_in.start_coordinator(
        run_dir, (runner,), entrypoint="code_copy_where_coordinator", code=code
    )
    code_stand_in.wait_for_coordinator(started)

    report = code_stand_in.read_json(run_dir / "coordinator.json")
    assert report["refusal"] is None
    assert report["worker_status"] == "complete"
    # The coordinator's own launch was handed the copy it runs from, not a new one.
    assert code_stand_in.same(report["launch_copy"]) == code_stand_in.same(code.root)
    found = [
        report["coordinator"],
        *code_stand_in.read_json(tmp_path / "runs" / "det_01" / "where.json"),
    ]
    assert [record["role"] for record in found] == [
        "coordinator",
        "worker",
        "pool_child",
    ]
    assert len({record["pid"] for record in found}) == 3
    _assert_from_copy(found, code.root.parent)


# --------------------------------------------------------------------------- #
# the check can fail
# --------------------------------------------------------------------------- #
def test_the_check_would_catch_a_process_started_without_the_copy(tmp_path, runner):
    """The same stand-in coordinator, started as every child was before runs kept their
    code: ``module_env()`` with no copy root. It imports the checkout and says so, and
    the assertion every case above relies on fails on what it wrote."""
    run_dir = tmp_path / "distill" / "run_001"
    run_dir.mkdir(parents=True)
    env = child_python.module_env()
    env.pop(codefiles.COPY_ENV, None)
    done = subprocess.run(
        child_python.module_command("code_copy_where_coordinator", str(run_dir)),
        env=env,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=_TIMEOUT_S,
        **local.new_process_group_kwargs(),
    )
    assert done.returncode == 0, done.stdout + done.stderr

    report = code_stand_in.read_json(run_dir / "coordinator.json")
    assert _under(report["coordinator"]["file"], _CHECKOUT)
    assert report["refusal"] == _UNSET_TEXT  # and it started no worker
    assert not (tmp_path / "runs").exists()
    with pytest.raises(AssertionError):
        _assert_from_copy([report["coordinator"]], code_stand_in.session_copy().root)
    # Not only for want of the variable: told a copy, it still imported the checkout.
    told = {**report["coordinator"], "copy": str(code_stand_in.session_copy().root)}
    with pytest.raises(AssertionError):
        _assert_from_copy([told], code_stand_in.session_copy().root.parent)


def test_the_helper_accepts_only_a_file_inside_the_copies_folder(tmp_path):
    copy = tmp_path / "copies" / "0123456789abcdef"
    inside = {"file": str(copy / "detail" / "__init__.py"), "copy": str(copy)}
    _assert_from_copy([inside], tmp_path / "copies")
    for wrong in (
        [],
        [{**inside, "file": str(_CHECKOUT / "detail" / "__init__.py")}],
        [{**inside, "copy": None}],
        [{**inside, "copy": str(tmp_path / "copies" / "another")}],
        [inside, {**inside, "file": str(tmp_path / "copies_elsewhere" / "x.py")}],
    ):
        with pytest.raises(AssertionError):
            _assert_from_copy(wrong, tmp_path / "copies")
