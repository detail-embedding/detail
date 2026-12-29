"""The libraries check, through real processes (``DESIGN_PLAN.md`` §6 *What each run
records*, *The libraries check before each recording*).

**The class: a run that goes on working on libraries it was not started with.** A run
keeps a copy of Detail's code, and the libraries stay one shared environment. A reinstall
while a run is going changes them under every recording the run has not started yet, and
nothing is wrong at any line of the worker that then imports them. So each launch writes
down the libraries it starts with (``libraries.yaml``), and each worker compares the
installed ones with that record before it does any work.

**Why the processes are real.** Which record a worker compares with is decided by what
reached its environment through a launcher, a coordinator and ``start_detached``. What it
does about a difference is read from its ``job.json``, its run's record and its log. A
test that calls ``check_libraries`` itself (``tests/storage/test_run_facts.py``) shows
the comparison and none of that.

**The stand-in for a reinstall.** A test cannot reinstall a library under the suite that
is running it. The check compares two things, so the other one is changed: a runner
rewrites its run's record with another version of one package, and to every worker
started after that the installed version differs from the record.

**The one real run.** One launcher process, in a module-scoped fixture every test of the
run reads. Each launch adds its run to the job queue, whose scheduler starts the run's
coordinator, which starts each recording's worker:

1. it runs one recording through ``Recording.run``, a processing run with one
   recording, and waits for it;
2. it then holds another run's ``DETAIL_LIBRARIES_FILE``, as a process started by a
   run's own process would, and starts a processing run over two recordings, on the
   computer's one stand-in GPU, so the queue runs them one after the other. The first
   recording's runner is the reinstall, so the second recording is refused;
3. it writes down what the run's record and its reference say, and retries the run.

Below the launch, each case starts one process itself: a worker with
``LocalExecutor.start``, or with ``local.start_detached`` on a run folder built by hand,
which is how a reference that does not match is arranged without a race; and one distill
coordinator, which the queue did not start and which ends its run saying so.

**Each status a worker writes is written down** by the stand-in job runner, which a
worker imports before it does anything else. ``job.json`` holds only the last status, so
without that a worker that wrote ``running`` and then ``failed`` would read the same as
one that never started its job.
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import pytest
import yaml

from detail.api._runner_modules import EXTRA_RUNNER_MODULES_ENV
from detail.api.experiment import Experiment
from detail.core import child_python
from detail.core import codefiles
from detail.core import hostinfo
from detail.core.dataclasses import JobStatus
from detail.core.errors import LibrariesChangedError
from detail.executor import local
from detail.executor import rundir
from detail.executor import worker
from detail.executor.runners import JOB_RUNNERS
from detail.executor.runners import register_runner
from detail.storage import code_copies
from detail.storage import distill_runs as distill_store
from detail.storage import experiment as experiment_store
from detail.storage import experiment_lock
from detail.storage import queue_store
from detail.storage import recording as recording_store
from detail.storage import records
from detail.storage import run_facts
from tests import code_stand_in
from tests import gpu_readings

#: Hang detector for one process to start and end. It takes a second or two.
_TIMEOUT_S = 60.0
#: Hang detector for the launcher, which waits for a single job, a run of two recordings
#: and its retry, one after the other. Below the suite's own per-test watchdog, so a
#: stuck launch fails here with the launcher's output.
_LAUNCH_TIMEOUT_S = 100.0

_CHANGED_TEXT = "The libraries changed while this run was going. Start the rest again."
_MISSING_TEXT = (
    "The record of the libraries this run started with is missing, so they cannot be "
    "checked. Start the rest again."
)

#: The package whose recorded version the tests change. Detail cannot run without it,
#: so every reference names it.
_PACKAGE = "numpy"
#: Versions no release of it has: what the first recording's runner writes, what the
#: other run's reference holds, and what a test writes into a job's own reference.
_REINSTALLED = "0.0.0+reinstalled"
_ANOTHER_RUNS = "0.0.0+another-run"
_EDITED = "0.0.0+edited"

_RECORDINGS = ["recording_000", "recording_001"]
_SINGLE = "recording_002"
_MODULE_ID = "libraries_probe"
_MODULE_NAME = "libraries_probe_module"
_RUNNER = "libraries_check_runner"
_COORDINATOR_ROLE = "detail.executor.coordinator"
_WORKER_ROLE = "detail.executor.worker"

#: A processing module. Only ``DETAIL_EXTRA_RUNNER_MODULES`` names it. Each process
#: writes down the libraries file it holds: when it imports this module, which a run's
#: process does before its ``main`` sets anything, and again in ``validate``, which a
#: coordinator runs once it is working. The first recording's runner is the reinstall.
_MODULE = """
import json
import os
import sys
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path

from detail.executor.runners import ProcessingModule
from detail.executor.runners import register_processing_module
from detail.storage import experiment as experiment_store
from detail.storage import records

_MAIN = getattr(sys.modules["__main__"], "__spec__", None)
_ROLE = _MAIN.name if _MAIN else "launcher"
_REPORT = Path(os.environ["LIBRARIES_PROBE_REPORT"])


def _report(when):
    told = {
        "role": _ROLE,
        "when": when,
        "libraries_file": os.environ.get("DETAIL_LIBRARIES_FILE"),
    }
    path = _REPORT / f"{_ROLE}-{os.getpid()}-{when}.json"
    path.write_text(json.dumps(told), encoding="utf-8")


_report("start")


@dataclass
class ProbeJob:
    job_id: str
    recording_id: str

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        return cls(**data)


@register_processing_module
class LibrariesProbe(ProcessingModule):
    module_id = "libraries_probe"
    id_prefix = "probe"
    runs_key = "detection_runs"  # a list recording.yaml knows; nothing else is borrowed
    upstream = None
    job_class = ProbeJob
    progress_counts_frames = False
    resumes = False

    def validate(self, recording_dir, recording_data, config):
        _report("validate")
        return config

    def build_job(self, recording_id, run_id, config):
        return ProbeJob(job_id=run_id, recording_id=recording_id)

    def runner(self, job, run_dir, progress_cb, stop_event):
        named = os.environ.get("DETAIL_LIBRARIES_FILE")
        if job.recording_id == "recording_000":
            # The reinstall: from here on the installed version is not the recorded one.
            reference = records.read_record(Path(named), "run_libraries")
            assert "numpy" in reference["libraries"], reference
            reference["libraries"]["numpy"] = "0.0.0+reinstalled"
            records.write_record(Path(named), "run_libraries", reference)
        done = {"recording": job.recording_id, "libraries_file": named}
        Path(run_dir, "done.json").write_text(json.dumps(done), encoding="utf-8")

    def run_dir_for(self, experiment_root, job):
        recording = experiment_store.recording_path(experiment_root, job.recording_id)
        return recording / "libraries_probe" / job.job_id

    def output_path(self, run_id):
        return f"libraries_probe/{run_id}/"
"""

#: A plain job runner, for a job a test starts itself. It leaves ``ran.json`` when it
#: runs. In a worker, and only there, it also writes down every status the worker
#: writes, in order, with whether the job's ``build.yaml`` was there at that moment. In
#: a coordinator it writes down the libraries file the process holds when it starts,
#: which is before its ``main`` sets anything, and again when the process ends.
_RUNNER_SOURCE = """
import json
import os
import sys
from pathlib import Path

from detail.executor import rundir
from detail.executor.runners import register_runner


def _run_dir_for(experiment_root, job):
    return Path(experiment_root) / "runs" / job.job_id


@register_runner("detection", run_dir_for=_run_dir_for)
def run(job, run_dir, progress_cb, stop_event):
    ran = {"libraries_file": os.environ.get("DETAIL_LIBRARIES_FILE")}
    Path(run_dir, "ran.json").write_text(json.dumps(ran), encoding="utf-8")


_MAIN = getattr(sys.modules["__main__"], "__spec__", None)
if _MAIN is not None and _MAIN.name == "detail.executor.worker":
    _set_status = rundir.set_status

    def _noted(run_dir, status, error=None):
        written = {
            "status": status.value,
            "error": error,
            "build": Path(run_dir, "build.yaml").is_file(),
        }
        with open(Path(run_dir, "statuses.jsonl"), "a", encoding="utf-8") as notes:
            notes.write(json.dumps(written) + "\\n")
        _set_status(run_dir, status, error=error)

    rundir.set_status = _noted

if _MAIN is not None and _MAIN.name.endswith("coordinator"):
    import atexit

    def _held(when):
        held = os.environ.get("DETAIL_LIBRARIES_FILE")
        path = Path(sys.argv[1], f"held-at-{when}.json")
        path.write_text(json.dumps(held), encoding="utf-8")

    _held("start")
    atexit.register(_held, "end")
"""

#: argv: the folder to make the experiment in, the file to write the result to, another
#: run's libraries file.
_LAUNCHER = """
import json
import os
import sys
from pathlib import Path

from detail.api.experiment import Experiment
from detail.core import atomic
from detail.core.dataclasses import ComputeTarget
from detail.storage import runs as runs_store

root, out, another_runs = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
recordings = ["recording_000", "recording_001"]
experiment = Experiment.create("study", root)
for recording_id in [*recordings, "recording_002"]:
    experiment.create_recording(recording_id)

# One recording's run, from a process that holds no libraries file.
single = experiment.get_recording("recording_002").run("libraries_probe", {})
single.wait()
result = {
    "single": [
        single.id, str(single.status), single.error, single.processing_run_id
    ]
}

# From here on this process holds another run's libraries file.
os.environ["DETAIL_LIBRARIES_FILE"] = another_runs
# On the computer's one stand-in GPU, which the queue gives to one recording at a time:
# the second recording's worker starts after the first one's has ended.
on_the_gpu = {"compute": ComputeTarget("cuda", [0], None, None)}
run = experiment.run_processing("libraries_probe", recordings, on_the_gpu)
run.wait()
reference = runs_store.run_dir(experiment.dir, run.id) / "libraries.yaml"
result["run_id"] = run.id
result["first"] = {
    "record": runs_store.read_run(experiment.dir, run.id),
    "reference": atomic.read_text(reference),
}

experiment.retry_run(run.id).wait()
result["retried"] = {"record": runs_store.read_run(experiment.dir, run.id)}
result["held"] = os.environ.get("DETAIL_LIBRARIES_FILE")
out.write_text(json.dumps(result, default=str), encoding="utf-8")
experiment.close()
"""


def _changed(recorded: str) -> str:
    """What a worker says when the reference holds ``recorded`` for the package."""
    return (
        f"{_CHANGED_TEXT} Changed: {_PACKAGE} {recorded} → "
        f"{metadata.version(_PACKAGE)}."
    )


def _record_another_version(reference: Path, version: str) -> None:
    """Change the version a reference holds for the package: to a worker, the same as
    the package having been installed again at another version since."""
    record = records.read_record(reference, "run_libraries")
    assert record["libraries"][_PACKAGE] == metadata.version(_PACKAGE)
    record["libraries"][_PACKAGE] = version
    records.write_record(reference, "run_libraries", record)


def _as_a_launch_writes_it(entry: str | None = None) -> dict:
    """A reference written now, by a launch of this code from this environment, for the
    queue entry ``entry`` (none for a run folder a test builds by hand)."""
    names_from = code_stand_in.session_copy().root
    return {
        "schema_version": 1,
        "entry": entry,
        "python": platform.python_version(),
        "libraries": dict(hostinfo.package_versions(names_from=names_from)),
    }


def _of_an_entry(reference: dict) -> dict:
    """``reference`` after a look at what a launch writes into it for the queue, and
    without the second of these. Its ``entry``: the queue entry the launch adds, ``q``
    and six hexadecimal characters. And where the run waits (#285): this computer's
    id, the queue's id (a random token) and what the run reads."""
    assert re.fullmatch(r"q[0-9a-f]{6}", reference["entry"]), reference["entry"]
    waits = {name: reference[name] for name in run_facts.WAITS_MEMBERS}
    assert waits["computer_id"] == experiment_lock.computer_id()
    assert re.fullmatch(r"[0-9a-f]{16}", waits["queue"]), waits["queue"]
    assert sorted(waits["reads"]) == ["inputs", "recordings"]
    return {
        name: value
        for name, value in reference.items()
        if name not in run_facts.WAITS_MEMBERS
    }


def _logged(log: Path) -> list[str]:
    """The lines in a process's log. A log is written in the encoding of the process's
    own output; where that has no arrow (a Windows computer whose output is not UTF-8),
    Python writes the arrow as an escape. That is a known gap in the product, not only
    in this reading: such a log shows ``\\u2192`` to a person too. ``job.json`` and the
    app are right. This helper reads past it so the rest of each assertion still holds
    there; it would not catch the gap."""
    text = log.read_text(encoding="utf-8-sig", errors="replace")
    return [line.replace("\\u2192", "→") for line in text.splitlines()]


@pytest.fixture(scope="module")
def stand_ins(tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("libraries_check_stand_ins")
    (folder / f"{_MODULE_NAME}.py").write_text(_MODULE, encoding="utf-8")
    (folder / f"{_RUNNER}.py").write_text(_RUNNER_SOURCE, encoding="utf-8")
    return folder


# --------------------------------------------------------------------------- #
# a run launched through the API
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def launched(tmp_path_factory, stand_ins) -> dict:
    """The one launcher process: one recording's run, a processing run over two
    recordings whose first recording is the reinstall, and the run's retry."""
    root = tmp_path_factory.mktemp("libraries_check_launch")
    copies, report, out = root / "copies", root / "report", root / "result.json"
    report.mkdir()
    # Another run's reference. A worker that compared with it would be refused.
    another_runs = code_stand_in.give_libraries(root / "another_run")
    _record_another_version(another_runs, _ANOTHER_RUNS)
    env = child_python.module_env()
    env.pop(codefiles.COPY_ENV, None)
    env.pop(rundir.LIBRARIES_FILE_ENV, None)
    env.update(
        {
            "PYTHONPATH": code_stand_in.path_with(stand_ins, env.get("PYTHONPATH")),
            EXTRA_RUNNER_MODULES_ENV: _MODULE_NAME,
            code_copies.COPIES_DIR_ENV: str(copies),
            "DETAIL_CONFIG_DIR": str(root / "config"),
            "LIBRARIES_PROBE_REPORT": str(report),
            # The launcher's own queue folder is under its config folder. Its
            # scheduler reads one stand-in GPU, and exits a second after its last run.
            "DETAIL_GPU_STATE_FILE": str(
                gpu_readings.write(root / "gpus.json", gpu_readings.gpu(0))
            ),
            "DETAIL_SCHEDULER_IDLE_EXIT_S": "1",
            "DETAIL_CPU_CORES": "4",
        }
    )
    done = subprocess.run(
        [
            child_python.interpreter(),
            "-P",
            "-c",
            _LAUNCHER,
            str(root),
            str(out),
            str(another_runs),
        ],
        env=env,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=_LAUNCH_TIMEOUT_S,
        **local.new_process_group_kwargs(),
    )
    assert done.returncode == 0, done.stdout + done.stderr
    # A coordinator outlives its run's last write by a moment: nothing is read from the
    # experiment while a process of the run could still write.
    code_stand_in.until(
        lambda: not code_copies.in_use_keys(copies), "the runs' processes to end"
    )
    result = code_stand_in.read_json(out)
    experiment = root / "study"
    return {
        "experiment": experiment,
        "another_runs": another_runs,
        "reference": experiment / "runs" / result["run_id"] / "libraries.yaml",
        "single": result["single"],
        "single_reference": experiment
        / "runs"
        / result["single"][3]
        / "libraries.yaml",
        "held": result["held"],
        "first": result["first"],
        "retried": result["retried"],
        "reports": [code_stand_in.read_json(path) for path in sorted(report.iterdir())],
    }


def _job_dir(launched: dict, recording_id: str, run_id: str) -> Path:
    recording = experiment_store.recording_path(launched["experiment"], recording_id)
    return recording / _MODULE_ID / run_id


def _recorded_runs(launched: dict, recording_id: str) -> list[tuple[str, str]]:
    """The recording's own list of its runs, in ``recording.yaml``: each id and status."""
    recording = experiment_store.recording_path(launched["experiment"], recording_id)
    runs = recording_store.read_recording(recording)["detection_runs"]
    return [(run["id"], run["status"]) for run in runs]


def _told(launched: dict, role: str, when: str) -> list[str | None]:
    """The libraries file each process of ``role`` held at ``when``."""
    return [
        report["libraries_file"]
        for report in launched["reports"]
        if (report["role"], report["when"]) == (role, when)
    ]


def test_a_reinstall_stops_the_next_recording_and_the_finished_one_is_kept(launched):
    record = launched["first"]["record"]
    finished, stopped = (record["per_recording"][name] for name in _RECORDINGS)

    assert finished == {"run_id": finished["run_id"], "status": "complete"}
    assert stopped == {
        "run_id": stopped["run_id"],
        "status": "failed",
        "error": _changed(_REINSTALLED),
    }
    assert record["status"] == "failed"
    # What made the difference: the first recording's runner, in the run's own record.
    reference = yaml.safe_load(launched["first"]["reference"])
    assert reference["libraries"][_PACKAGE] == _REINSTALLED


def test_the_stopped_recording_did_no_work_and_its_job_says_why(launched):
    run_id = launched["first"]["record"]["per_recording"]["recording_001"]["run_id"]
    stopped = _job_dir(launched, "recording_001", run_id)

    envelope = rundir.read_envelope(stopped)
    # The message as it is: a runner's exception would have its type's name in front.
    assert (envelope["status"], envelope["error"]) == (
        "failed",
        _changed(_REINSTALLED),
    )
    assert not (stopped / "done.json").exists()
    assert _changed(_REINSTALLED) in _logged(rundir.log_path(stopped))
    # What code and libraries the refused job was started with is still written down.
    build = records.read_record(stopped / run_facts.BUILD_FILENAME, "run_build")
    assert build["python"] == platform.python_version()
    assert build["libraries"][_PACKAGE] == metadata.version(_PACKAGE)


def test_the_finished_recordings_output_is_there_after_the_retry(launched):
    before = launched["first"]["record"]["per_recording"]["recording_000"]
    after = launched["retried"]["record"]["per_recording"]["recording_000"]
    assert after == before == {"run_id": before["run_id"], "status": "complete"}

    kept = _job_dir(launched, "recording_000", before["run_id"])
    assert rundir.read_status(kept) == JobStatus.COMPLETE
    done = code_stand_in.read_json(kept / "done.json")
    assert done["recording"] == "recording_000"
    assert code_stand_in.same(done["libraries_file"]) == code_stand_in.same(
        launched["reference"]
    )
    # It was not run a second time: the recording lists one run.
    assert _recorded_runs(launched, "recording_000") == [(before["run_id"], "complete")]


def test_retry_writes_a_fresh_reference_and_completes_the_stopped_recording(launched):
    stopped = launched["first"]["record"]["per_recording"]["recording_001"]
    record = launched["retried"]["record"]
    again = record["per_recording"]["recording_001"]

    assert record["status"] == "complete"
    assert again == {"run_id": again["run_id"], "status": "complete"}
    assert again["run_id"] != stopped["run_id"]
    done = code_stand_in.read_json(
        _job_dir(launched, "recording_001", again["run_id"]) / "done.json"
    )
    assert code_stand_in.same(done["libraries_file"]) == code_stand_in.same(
        launched["reference"]
    )
    assert _recorded_runs(launched, "recording_001") == [
        (stopped["run_id"], "failed"),
        (again["run_id"], "complete"),
    ]
    # The retry is a new start: the reference is what is installed now, so the version
    # the reinstall left in it is gone, and it names the retry's own queue entry.
    retried = _of_an_entry(code_stand_in.read_yaml(launched["reference"]))
    assert retried == _as_a_launch_writes_it(retried["entry"])
    first = yaml.safe_load(launched["first"]["reference"])
    assert retried["entry"] != _of_an_entry(first)["entry"]


def test_a_run_started_by_a_process_that_holds_another_runs_file_checks_its_own(
    launched,
):
    """A launcher that holds ``DETAIL_LIBRARIES_FILE`` starts its coordinator without
    it, and the coordinator names its own run's reference to its workers."""
    another_runs = launched["another_runs"]
    assert code_stand_in.same(launched["held"]) == code_stand_in.same(another_runs)
    # Had it reached a worker, the worker would have been refused, and would have said
    # this version in place of the reinstall's.
    with pytest.raises(LibrariesChangedError) as refused:
        run_facts.check_libraries(another_runs)
    assert str(refused.value) == _changed(_ANOTHER_RUNS)

    reference = code_stand_in.same(launched["reference"])
    single = code_stand_in.same(launched["single_reference"])
    # Three coordinators, the one recording's run's, the run's and its retry's: started
    # with no file named, and each named its own run's once it was working.
    assert _told(launched, _COORDINATOR_ROLE, "start") == [None, None, None]
    assert sorted(
        code_stand_in.same(named)
        for named in _told(launched, _COORDINATOR_ROLE, "validate")
    ) == sorted([single, reference, reference])
    # Four workers, each told its own run's file by name: the one recording's, and the
    # three of the run and its retry.
    workers = _told(launched, _WORKER_ROLE, "start")
    assert sorted(code_stand_in.same(named) for named in workers) == sorted(
        [single, reference, reference, reference]
    )


def test_a_launch_inside_a_coordinator_writes_no_reference_of_its_own(launched):
    experiment = launched["experiment"]
    first, retried = (
        launched[key]["record"]["per_recording"] for key in ("first", "retried")
    )
    recordings = [
        _job_dir(launched, "recording_000", first["recording_000"]["run_id"]),
        _job_dir(launched, "recording_001", first["recording_001"]["run_id"]),
        _job_dir(launched, "recording_001", retried["recording_001"]["run_id"]),
    ]
    single = _job_dir(launched, _SINGLE, launched["single"][0])

    def holding(filename: str) -> list[Path]:
        return sorted(path.parent for path in experiment.rglob(filename))

    # One reference for each run: none beside a recording's job, the stopped one and
    # the retried one included.
    assert holding(run_facts.LIBRARIES_FILENAME) == sorted(
        [launched["single_reference"].parent, launched["reference"].parent]
    )
    # Every job wrote what it was started with, the refused one too.
    assert holding(run_facts.BUILD_FILENAME) == sorted([*recordings, single])


def test_one_recordings_run_launched_through_the_api_checks_its_runs_reference(
    launched,
):
    """``Recording.run`` is a processing run with one recording: its reference is in the
    run's folder, written at the click and naming the run's queue entry, and the
    recording's worker compares with it. (A single job's worker, which the scheduler
    starts with no file named, reads the reference in its own folder:
    ``tests/executor/test_worker_start.py``.)"""
    run_id, status, error, _processing_run_id = launched["single"]
    assert (status, error) == ("complete", None)
    folder = _job_dir(launched, _SINGLE, run_id)

    reference = code_stand_in.read_yaml(launched["single_reference"])
    assert list(reference) == [
        "schema_version",
        "entry",
        "computer_id",
        "queue",
        "reads",
        "python",
        "libraries",
    ]
    assert reference["reads"]["recordings"] == [_SINGLE]
    reference = _of_an_entry(reference)
    assert reference == _as_a_launch_writes_it(reference["entry"])
    done = code_stand_in.read_json(folder / "done.json")
    assert done["recording"] == _SINGLE
    assert code_stand_in.same(done["libraries_file"]) == code_stand_in.same(
        launched["single_reference"]
    )


# --------------------------------------------------------------------------- #
# below the launch: one process, started by the test
# --------------------------------------------------------------------------- #
@pytest.fixture
def runner(stand_ins, monkeypatch):
    """The plain job runner, where this process and the workers it starts find it."""
    monkeypatch.syspath_prepend(str(stand_ins))
    monkeypatch.setenv(
        "PYTHONPATH", code_stand_in.path_with(stand_ins, os.environ.get("PYTHONPATH"))
    )
    monkeypatch.delenv(rundir.LIBRARIES_FILE_ENV, raising=False)
    prior = JOB_RUNNERS.get("detection")
    yield _RUNNER
    # The registry is this process's own: the real detection runner comes back, and the
    # stand-in is imported afresh by the next test that asks for it.
    JOB_RUNNERS.pop("detection", None)
    if prior is not None:
        JOB_RUNNERS["detection"] = prior
    sys.modules.pop(_RUNNER, None)


def _job_folder(experiment_dir: Path) -> Path:
    """A job's run folder with its ``job.json`` (pending) and no reference yet."""
    run_dir = experiment_dir / "runs" / "det_01"
    run_dir.mkdir(parents=True)
    rundir.init_run_dir(run_dir, code_stand_in.detection_job())
    return run_dir


def _start_worker(run_dir: Path, named: Path | None = None) -> subprocess.Popen:
    """Start the job's worker as the queue's scheduler starts a single job's: with no
    libraries file named; or with ``named``, as a coordinator's ``LocalExecutor.start``
    passes its run's on."""
    return local.start_detached(
        "detail.executor.worker",
        [str(run_dir)],
        code=code_stand_in.session_copy(),
        experiment_dir=run_dir.parents[1],
        runner_modules=(_RUNNER,),
        log_path=rundir.log_path(run_dir),
        env=None if named is None else {rundir.LIBRARIES_FILE_ENV: str(named)},
    )


def _exit_status(proc: subprocess.Popen) -> int:
    try:
        return proc.wait(timeout=_TIMEOUT_S)
    finally:
        if proc.poll() is None:
            local._kill_tree(proc.pid, force=True)
            proc.wait(timeout=_TIMEOUT_S)


def _statuses(run_dir: Path) -> list[dict]:
    """Every status the job's worker wrote, in order (the stand-in runner's notes)."""
    notes = (run_dir / "statuses.jsonl").read_text(encoding="utf-8-sig")
    return [json.loads(line) for line in notes.splitlines()]


def test_a_started_job_has_its_reference_before_its_worker_starts(
    tmp_path, runner, monkeypatch
):
    """The reference is written before the worker is started (by the launch, in
    ``LocalExecutor.submit`` and ``add_run``; here by ``code_stand_in.start_job``, which
    stands in for it); ``LocalExecutor.start`` writes none. The worker compares with it
    and leaves it."""
    reference = tmp_path / "runs" / "det_01" / run_facts.LIBRARIES_FILENAME
    at_start = {}
    start_detached = local.start_detached

    def start_and_note(module, args, **kwargs):
        # Read at the moment the worker is started: missing here, this raises.
        at_start["bytes"] = reference.read_bytes()
        at_start["mtime_ns"] = reference.stat().st_mtime_ns
        at_start["env"] = kwargs["env"]
        return start_detached(module, args, **kwargs)

    monkeypatch.setattr(local, "start_detached", start_and_note)
    executor = local.LocalExecutor(
        tmp_path, runner_modules=(runner,), poll_interval=0.02
    )
    job_id = code_stand_in.start_job(
        executor, code_stand_in.detection_job(), monkeypatch
    )
    assert executor._procs[job_id].wait(timeout=_TIMEOUT_S) == 0
    assert executor.status(job_id) == JobStatus.COMPLETE

    assert list(yaml.safe_load(at_start["bytes"])) == [
        "schema_version",
        "entry",
        "python",
        "libraries",
    ]
    assert yaml.safe_load(at_start["bytes"]) == _as_a_launch_writes_it()
    # The worker was named no file, compared with this one, ran, and wrote nothing to it.
    assert at_start["env"] is None
    assert code_stand_in.read_json(reference.parent / "ran.json") == {
        "libraries_file": None
    }
    assert reference.read_bytes() == at_start["bytes"]
    assert reference.stat().st_mtime_ns == at_start["mtime_ns"]
    # The contrast for every refused job below: a job that runs writes `running`, and
    # what it was started with is written down before that.
    assert _statuses(reference.parent) == [
        {"status": "running", "error": None, "build": True},
        {"status": "complete", "error": None, "build": True},
    ]


def _as_a_runs_own_process(monkeypatch) -> None:
    """Make this process read as one that runs from a run's copy, which is how ``start``
    knows a run's own process. The test process runs from the checkout; the processes of
    the real run above are the ones that really run from a copy."""
    root = code_stand_in.session_copy().root
    monkeypatch.setattr(codefiles, "running_copy", lambda: root)


def test_a_job_started_by_a_runs_own_process_gets_no_reference_of_its_own(
    tmp_path, runner, monkeypatch
):
    """A run's own process (it runs from a copy) names its run's reference: the job it
    starts is a piece of that run and is compared with the run's reference."""
    its_runs = code_stand_in.give_libraries(tmp_path / "distill" / "run_001")
    written = its_runs.read_bytes(), its_runs.stat().st_mtime_ns
    _as_a_runs_own_process(monkeypatch)
    monkeypatch.setenv(rundir.LIBRARIES_FILE_ENV, str(its_runs))
    executor = local.LocalExecutor(
        tmp_path, runner_modules=(runner,), poll_interval=0.02
    )
    job_id = code_stand_in.start_job(
        executor, code_stand_in.detection_job(), monkeypatch
    )
    assert executor._procs[job_id].wait(timeout=_TIMEOUT_S) == 0
    assert executor.status(job_id) == JobStatus.COMPLETE

    run_dir = tmp_path / "runs" / job_id
    assert not (run_dir / run_facts.LIBRARIES_FILENAME).exists()
    assert (run_dir / run_facts.BUILD_FILENAME).is_file()
    assert code_stand_in.read_json(run_dir / "ran.json") == {
        "libraries_file": str(its_runs)
    }
    # No worker writes its run's reference either.
    assert (its_runs.read_bytes(), its_runs.stat().st_mtime_ns) == written


def test_a_process_that_only_holds_the_variable_names_no_file_to_its_worker(
    tmp_path, runner, monkeypatch
):
    """A shell, a script or a notebook can hold ``DETAIL_LIBRARIES_FILE`` (copied from a
    worker's environment, or inherited from one). It runs from a checkout, so it is not
    a run's own process: the worker it starts is named no file, and compares with the
    reference in its own run folder. Read from the variable alone, the job would be
    compared with a file that is another run's, or is not there, and fail."""
    monkeypatch.setenv(rundir.LIBRARIES_FILE_ENV, str(tmp_path / "not" / "there.yaml"))
    executor = local.LocalExecutor(
        tmp_path, runner_modules=(runner,), poll_interval=0.02
    )
    job_id = code_stand_in.start_job(
        executor, code_stand_in.detection_job(), monkeypatch
    )
    assert executor._procs[job_id].wait(timeout=_TIMEOUT_S) == 0
    assert executor.status(job_id) == JobStatus.COMPLETE
    run_dir = tmp_path / "runs" / job_id
    assert (run_dir / run_facts.LIBRARIES_FILENAME).is_file()
    assert code_stand_in.read_json(run_dir / "ran.json") == {"libraries_file": None}


def test_a_runs_own_process_that_names_no_reference_starts_nothing(
    tmp_path, runner, monkeypatch
):
    """A coordinator names its run's reference before it starts a worker. One that did
    not would leave its worker nothing to check against, so ``start`` raises first and
    writes nothing."""
    _as_a_runs_own_process(monkeypatch)
    executor = local.LocalExecutor(
        tmp_path, runner_modules=(runner,), poll_interval=0.02
    )
    with pytest.raises(RuntimeError, match="names no record of the run's libraries"):
        executor.start(
            code_stand_in.detection_job(),
            local.Grant(None, 1, "job", ()),
            code=code_stand_in.session_copy(),
        )
    assert not (tmp_path / "runs").exists()
    assert executor._procs == {}


def _its_own_holds_another_version(own: Path, its_runs: Path):
    _record_another_version(own, _EDITED)
    return None, _changed(_EDITED)


def _its_own_is_gone(own: Path, its_runs: Path):
    own.unlink()
    return None, _MISSING_TEXT


def _its_own_is_not_yaml(own: Path, its_runs: Path):
    own.write_text("{not yaml", encoding="utf-8")
    return None, _MISSING_TEXT


def _its_runs_holds_another_version(own: Path, its_runs: Path):
    code_stand_in.give_libraries(its_runs.parent)
    _record_another_version(its_runs, _EDITED)
    return its_runs, _changed(_EDITED)


def _its_runs_is_gone(own: Path, its_runs: Path):
    return its_runs, _MISSING_TEXT


@pytest.mark.parametrize(
    "arrange",
    [
        _its_own_holds_another_version,
        _its_own_is_gone,
        _its_own_is_not_yaml,
        # A piece of a run: its own folder holds a reference that matches, and the one
        # its run named is the one that counts.
        _its_runs_holds_another_version,
        _its_runs_is_gone,
    ],
    ids=lambda arrange: arrange.__name__.strip("_"),
)
def test_a_worker_whose_reference_does_not_match_fails_before_its_runner(
    tmp_path, runner, arrange
):
    run_dir = _job_folder(tmp_path / "experiment")
    own = code_stand_in.give_libraries(run_dir)
    its_runs = tmp_path / "experiment" / "runs" / "run_001" / "libraries.yaml"
    named, message = arrange(own, its_runs)

    assert _exit_status(_start_worker(run_dir, named)) == 1

    envelope = rundir.read_envelope(run_dir)
    # The message as it is: a runner's exception would have its type's name in front.
    assert (envelope["status"], envelope["error"]) == ("failed", message)
    assert not (run_dir / "ran.json").exists()
    # `failed` is the one status it ever wrote: it never said `running`. And what it was
    # started with was written down before it was refused.
    assert _statuses(run_dir) == [{"status": "failed", "error": message, "build": True}]
    build = records.read_record(run_dir / run_facts.BUILD_FILENAME, "run_build")
    assert build["libraries"][_PACKAGE] == metadata.version(_PACKAGE)
    assert message in _logged(rundir.log_path(run_dir))


def test_a_worker_named_its_runs_reference_does_not_read_its_own_folders(
    tmp_path, runner
):
    """The other way round from the cases above: the file in the job's own folder does
    not match, the one its run named does, and the job runs."""
    run_dir = _job_folder(tmp_path / "experiment")
    _record_another_version(code_stand_in.give_libraries(run_dir), _EDITED)
    its_runs = code_stand_in.give_libraries(
        tmp_path / "experiment" / "runs" / "run_001"
    )

    assert _exit_status(_start_worker(run_dir, its_runs)) == 0

    assert rundir.read_envelope(run_dir)["status"] == "complete"
    assert code_stand_in.read_json(run_dir / "ran.json") == {
        "libraries_file": str(its_runs)
    }


def test_a_distill_coordinator_names_its_runs_reference_and_not_its_starters(
    tmp_path, runner, monkeypatch
):
    """The processing coordinator is followed through the real run above. This is the
    other one, which starts a distill's labeling and its training: without the file it
    names, each of those would be given a reference of its own, written when that step
    starts and not when the run was started."""
    experiment = Experiment.create("study", tmp_path)
    try:
        distill_store.write_run(
            experiment.dir,
            "distill_001",
            {
                "id": "distill_001",
                "status": "running",
                "config": {},
                "stages": {},
                "created_at": "2026-01-01T00:00:00Z",
            },
        )
        # No queue started this coordinator, so nothing gives its stages anything: it
        # names its run's reference, and ends its run without a step, saying why.
        run_dir = distill_store.run_dir(experiment.dir, "distill_001")
        another_runs = code_stand_in.give_libraries(tmp_path / "another_run")
        monkeypatch.setenv(rundir.LIBRARIES_FILE_ENV, str(another_runs))
        for name in (queue_store.QUEUE_ENTRY_ENV, queue_store.QUEUE_STEP_ENV):
            monkeypatch.delenv(name, raising=False)
        started = code_stand_in.start_coordinator(
            run_dir,
            (runner,),
            entrypoint="detail.executor.distill_coordinator",
            code=code_stand_in.session_copy(),
        )
        code_stand_in.wait_for_coordinator(started)
        record = distill_store.read_run(experiment.dir, "distill_001")
    finally:
        experiment.close()

    # It got as far as its run: past the copy guard, holding the experiment.
    assert record["status"] == "failed"
    assert "was not started by the job queue" in record["error"]
    reference = run_dir / run_facts.LIBRARIES_FILENAME
    assert (
        code_stand_in.read_yaml(reference) == _as_a_launch_writes_it()
    )  # its start wrote it
    assert code_stand_in.read_json(run_dir / "held-at-start.json") is None
    assert code_stand_in.same(
        code_stand_in.read_json(run_dir / "held-at-end.json")
    ) == code_stand_in.same(reference)


# --------------------------------------------------------------------------- #
# the check is main's
# --------------------------------------------------------------------------- #
def test_run_job_called_directly_runs_the_job_with_no_reference(tmp_path, monkeypatch):
    for name in local.RUN_ENV_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    ran = []
    prior = JOB_RUNNERS.get("detection")
    register_runner(
        "detection", run_dir_for=lambda root, job: Path(root) / "runs" / job.job_id
    )(lambda job, run_dir, progress_cb, stop_event: ran.append(Path(run_dir)))
    try:
        # The contrast: `main`, in this process and on the same kind of folder, refuses.
        refused = _job_folder(tmp_path / "through_main")
        code_stand_in.prepare_run(refused, monkeypatch)
        (refused / run_facts.LIBRARIES_FILENAME).unlink()
        assert worker.main([str(refused)]) == 1
        envelope = rundir.read_envelope(refused)
        assert (envelope["status"], envelope["error"]) == ("failed", _MISSING_TEXT)
        assert ran == []

        monkeypatch.delenv(codefiles.COPY_ENV)
        run_dir = _job_folder(tmp_path / "direct")
        assert not (run_dir / run_facts.LIBRARIES_FILENAME).exists()
        assert worker.run_job(run_dir) == JobStatus.COMPLETE
    finally:
        JOB_RUNNERS.pop("detection", None)
        if prior is not None:
            JOB_RUNNERS["detection"] = prior
        worker._JOB_ENDED.clear()
    assert ran == [run_dir]
    envelope = rundir.read_envelope(run_dir)
    assert (envelope["status"], envelope["error"]) == ("complete", None)
    # What a job was started with is main's to write down too.
    assert not (run_dir / run_facts.BUILD_FILENAME).exists()
