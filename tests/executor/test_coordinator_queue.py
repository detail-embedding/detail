"""A run's coordinator under the job queue, through real processes (``DESIGN_PLAN.md`` §6
*Coordinators under the queue*).

**The class: a coordinator that starts work the queue did not give it.** A launch adds
its run to the queue and starts nothing. The scheduler starts the run's coordinator when
it gives the run's first recording a GPU, and the coordinator starts a recording's
worker only once the queue has given that recording something. A coordinator that
started its recordings by itself, as it did before the queue, would run them beside
whatever else has the GPU, and every test of the run's own outcome would still pass. So
these tests hold the recordings still and look at the order: what the queue file, the
run's record and each recording's files say while a recording waits.

**Why the processes are real.** What is tested is what passes between four processes:
the launch's ``add``, the scheduler's grant in ``queue.json``, the coordinator's
``started`` and ``finished``, the worker it starts. A stand-in for any of them would be
a stand-in for the thing under test.

**The stand-ins.** One processing module, named only by ``DETAIL_EXTRA_RUNNER_MODULES``.
Its runner writes down what its worker was given and waits while a file ``hold-<rid>``
is in the signals folder; its check refuses a recording while ``refuse-<rid>`` is there.
A coordinator can also be held at three points of a recording's start, each by a file
``hold-<point>-<rid>``: ``check``, in the recording's check; ``start``, between that
check and the start of the worker (in ``build_job``, once the recording's run is
reserved); and ``started``, right after the worker's process is started, before the
coordinator has recorded the recording or told the queue. A recording's worker can be
held too, before its own start steps (``worker``: where it imports this module). Each
says it is there by writing ``at-<point>-<rid>``, which holds its pid.
The GPUs are a reading the test writes (``tests/gpu_readings.py``). Each launch is made
by a small launcher process, as an app or a script makes it, so no stand-in is
registered in the test's own process.

A distill run's two stages are the last tests. One is through real processes: a second
stand-in module, imported by the run's coordinator and its workers, stands in for the
two checks that need a model and a video and for the labeling and the training runners,
so the real start forms start real workers. The others drive the orchestrator in the
test's own process, with stand-ins for the start forms
(``queue_stand_in.GivesInTurn``): among them a distill run that a restart cut off while
a stage was active, which the next coordinator settles before it starts anything, and a
coordinator whose entry is gone from the queue.

**A recording cancelled while it is starting** has a section of its own: the cancel of
one recording that comes after the queue gave the recording its GPU and before its
worker runs. The class there: **a cancel that ends the piece in the queue's file while
its coordinator is still about to start the worker**. The GPU would go to the next
piece, and the worker would come up on it beside that piece's. So the tests hold a
real coordinator in the recording's check, and between the check and the start, apply
the cancel, and read which piece has the GPU before they let the coordinator go. The
last test of that section asks the same of a single job, whose worker the scheduler
starts itself: on the harness of the combination test (``tests/queue_combinations.py``),
which has the stand-in single jobs.

**A piece taken at the coordinator's next tick, however long ago it was given** is the
last section. The scheduler gives a piece its GPU in the tick that frees one, and a
coordinator that read the queue's file only every half second started the worker up to
that much later, for every recording of every run. Nothing was wrong at any line. A
coordinator now looks at the file between two reads (``QueueLink.wait_for_change``)
and reads it as soon as it was written again. Those tests drive an orchestrator in the
test's own process with the real link, a tick of thirty seconds, and a queue file the
test writes as the scheduler does: what is started in time cannot have waited for a
tick.

**A whole run cancelled just as its coordinator starts a worker** follows it. The
class: **a cancel that reads who to stop, and then stops the one who starts them**. The
cancel of a run reads the run's record for the recordings to cancel, and kills the
coordinator. A worker the coordinator started in between is in no record the cancel
read. So one test holds a real coordinator right after it has started a worker, cancels
the run, and lets the worker go: it must run nothing. The other has the coordinator
record the recording between the cancel's read and its kill.

**A coordinator that finds its entry gone and cannot know why** is asked last. The
class: **a sign taken away before the reason for it is written**. The queue drops the
entry of a cancelled run at once, and the run's coordinator, which looks at the queue
all the time, sees that within moments. A cancel that wrote its marker only after the
queue had answered left the coordinator a moment in which the run had left the queue
and nobody had cancelled it: it ended the run ``failed: not in the queue``, and the
cancel then found a run that was not active any more. So the marker is written before
the queue is told, and the test has the coordinator end between the queue's answer and
the rest of the cancel.
"""

from __future__ import annotations

import datetime
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import psutil
import pytest

from detail.api._runner_modules import EXTRA_RUNNER_MODULES_ENV
from detail.api.experiment import DistillOrchestrator
from detail.api.experiment import Experiment
from detail.api.experiment import RunOrchestrator
from detail.api.experiment import distill_pieces
from detail.api.queue import Queue
from detail.api.recording import Recording
from detail.core import atomic
from detail.core import child_python
from detail.core import codefiles
from detail.core import processes
from detail.core.dataclasses import ComputeTarget
from detail.core.dataclasses import JobStatus
from detail.core.registries import TRAINERS
from detail.executor import local
from detail.executor import queue_link
from detail.executor import rundir
from detail.executor import scheduler
from detail.executor.queue_link import NotInQueueError
from detail.executor.queue_link import QueueLink
from detail.storage import distill_runs as distill_store
from detail.storage import queue_store
from detail.storage import recording as recording_store
from detail.storage import run_facts
from detail.storage import runs as runs_store
from tests import code_stand_in
from tests import gpu_readings
from tests import lock_stand_in as other
from tests import queue_combinations as qc
from tests import queue_files
from tests import queue_stand_in
from tests.module_clock import patch_module_time

_MODULE_NAME = "queue_probe_module"
_MODULE_ID = "queue_probe"
_RECORDINGS = ["recording_000", "recording_001"]
_LAUNCH_TIMEOUT_S = 90.0

_CUT_OFF = "cut off: the computer restarted or Detail stopped while it ran"

_MODULE = """
import json
import os
import sys
import time
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path

from detail.executor.local import LocalExecutor
from detail.executor.runners import ProcessingModule
from detail.executor.runners import register_processing_module
from detail.storage import experiment as experiment_store

_SIGNALS = Path(os.environ["QUEUE_PROBE_SIGNALS"])


def _held_at(point, name):
    # Wait while the test holds the recording `name` at `point`, and say so.
    hold = _SIGNALS / f"hold-{point}-{name}"
    if not hold.exists():
        return
    part = _SIGNALS / f"at-{point}-{name}.part"
    part.write_text(str(os.getpid()), encoding="utf-8")
    os.replace(part, _SIGNALS / f"at-{point}-{name}")
    deadline = time.monotonic() + 120
    while hold.exists():
        if time.monotonic() > deadline:
            raise RuntimeError(f"{name} was never let go at {point}")
        time.sleep(0.02)


if Path(sys.argv[0]).name == "worker.py" and len(sys.argv) > 1:
    # A job's worker (`python -m detail.executor.worker <run_dir>`), before its own
    # start steps: it imports its runner modules first. The run directory is
    # recordings/<rid>/queue_probe/<run id>.
    _held_at("worker", Path(sys.argv[1]).parent.parent.name)

_start = LocalExecutor.start


def _start_then_hold(self, job, grant, *, code):
    # Right after the worker's process is started: before the coordinator records the
    # recording or tells the queue.
    job_id = _start(self, job, grant, code=code)
    _held_at("started", getattr(job, "recording_id", ""))
    return job_id


LocalExecutor.start = _start_then_hold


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
class QueueProbe(ProcessingModule):
    module_id = "queue_probe"
    id_prefix = "probe"
    runs_key = "detection_runs"  # a list recording.yaml knows; nothing else is borrowed
    upstream = None
    job_class = ProbeJob
    progress_counts_frames = False
    resumes = False

    def validate(self, recording_dir, recording_data, config):
        name = Path(recording_dir).name
        if (_SIGNALS / f"refuse-{name}").exists():
            raise ValueError(f"{name} is refused by its check")
        _held_at("check", name)
        return config

    def build_job(self, recording_id, run_id, config):
        # After the check and the reserving of the run, right before the worker starts.
        _held_at("start", recording_id)
        return ProbeJob(job_id=run_id, recording_id=recording_id)

    def runner(self, job, run_dir, progress_cb, stop_event):
        told = {
            "pid": os.getpid(),
            "gpus": os.environ.get("DETAIL_GPUS"),
            "entry": os.environ.get("DETAIL_QUEUE_ENTRY"),
            "piece": os.environ.get("DETAIL_QUEUE_PIECE"),
            "libraries": os.environ.get("DETAIL_LIBRARIES_FILE"),
            "modules": os.environ.get("DETAIL_RUNNER_MODULES"),
        }
        part = Path(run_dir, "told.json.part")
        part.write_text(json.dumps(told), encoding="utf-8")
        os.replace(part, Path(run_dir, "told.json"))
        deadline = time.monotonic() + 120
        while (_SIGNALS / f"hold-{job.recording_id}").exists():
            if stop_event.is_set():
                return
            if time.monotonic() > deadline:
                raise RuntimeError("the recording was never let go")
            time.sleep(0.02)

    def run_dir_for(self, experiment_root, job):
        recording = experiment_store.recording_path(experiment_root, job.recording_id)
        return recording / "queue_probe" / job.job_id

    def output_path(self, run_id):
        return f"queue_probe/{run_id}/"
"""

#: argv: the experiment's folder, the file to write the run's id to, and what to launch
#: (JSON). One launch, then the launcher lets go of the experiment and ends.
_LAUNCHER = """
import json
import sys
from pathlib import Path

from detail.api.experiment import Experiment
from detail.core.dataclasses import ComputeTarget

root, out, what = Path(sys.argv[1]), Path(sys.argv[2]), json.loads(sys.argv[3])
experiment = Experiment.open(root)
if what["do"] == "retry":
    run = experiment.retry_run(what["run_id"])
else:
    config = {"compute": ComputeTarget.from_dict(what["compute"])}
    run = experiment.run_processing("queue_probe", what["recordings"], config)
out.write_text(json.dumps({"run_id": run.id}), encoding="utf-8")
experiment.close()
"""


class _Scene:
    """One experiment with the stand-in module, and what a test does to it."""

    def __init__(self, tmp_path: Path, monkeypatch) -> None:
        self.tmp_path = tmp_path
        self.signals = tmp_path / "signals"
        self.signals.mkdir()
        self._stand_ins = tmp_path / "stand_ins"
        self._stand_ins.mkdir()
        module = self._stand_ins / f"{_MODULE_NAME}.py"
        module.write_text(_MODULE, encoding="utf-8")
        made = Experiment.create("study", tmp_path)
        for recording_id in _RECORDINGS:
            made.create_recording(recording_id)
        made.close()
        # As the queue spells an experiment: the folder a coordinator is started with.
        self.dir = Path(queue_store.experiment_key(made.dir))
        self._launches = 0

    # --- what a test arranges ----------------------------------------------------- #
    def hold(self, *recordings: str) -> None:
        for recording_id in recordings:
            (self.signals / f"hold-{recording_id}").write_text("", encoding="utf-8")

    def let_go(self, *recordings: str) -> None:
        for recording_id in recordings:
            atomic.unlink(self.signals / f"hold-{recording_id}")

    def refuse(self, recording_id: str) -> None:
        (self.signals / f"refuse-{recording_id}").write_text("", encoding="utf-8")

    def hold_at(self, point: str, recording_id: str) -> None:
        """Hold the recording's coordinator at ``point`` of the recording's start:
        ``check``, or ``start`` (after the check, before the worker). Set once the run
        is added: the launch makes the same check."""
        held = self.signals / f"hold-{point}-{recording_id}"
        held.write_text("", encoding="utf-8")

    def reached(self, point: str, recording_id: str) -> None:
        """Wait until the recording's coordinator is held at ``point``."""
        code_stand_in.until(
            (self.signals / f"at-{point}-{recording_id}").exists,
            f"the coordinator to reach the {point} of {recording_id}",
        )

    def let_go_at(self, point: str, recording_id: str) -> None:
        atomic.unlink(self.signals / f"hold-{point}-{recording_id}")

    def held_pid(self, point: str, recording_id: str) -> int:
        """The process that is held at ``point``, once it has got there."""
        self.reached(point, recording_id)
        said = self.signals / f"at-{point}-{recording_id}"
        return int(said.read_text(encoding="utf-8-sig"))

    def _env(self) -> dict[str, str]:
        """What a launcher is started with now, and so what its run's processes get:
        the launch keeps its own environment for them. It holds this test's GPUs, which
        a scheduler the launcher starts reads."""
        env = child_python.module_env()
        env.pop(codefiles.COPY_ENV, None)
        env.update(
            {
                "PYTHONPATH": code_stand_in.path_with(
                    self._stand_ins, env.get("PYTHONPATH")
                ),
                EXTRA_RUNNER_MODULES_ENV: _MODULE_NAME,
                "QUEUE_PROBE_SIGNALS": str(self.signals),
            }
        )
        return env

    def launcher(self, **what) -> tuple[subprocess.Popen, Path]:
        """Start one launch in a launcher process: the process, and the file it writes
        the run's id to."""
        self._launches += 1
        out = self.tmp_path / f"launch_{self._launches}.json"
        started = subprocess.Popen(
            [
                child_python.interpreter(),
                "-P",
                "-c",
                _LAUNCHER,
                str(self.dir),
                str(out),
                json.dumps(what),
            ],
            env=self._env(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            **local.new_process_group_kwargs(),
        )
        return started, out

    def launch(self, **what) -> str:
        """Make one launch in a launcher process, and return the run's id."""
        started, out = self.launcher(**what)
        with started:
            said, _ = started.communicate(timeout=_LAUNCH_TIMEOUT_S)
        assert started.returncode == 0, said
        return code_stand_in.read_json(out)["run_id"]

    def run(self, *gpus: int, recordings=_RECORDINGS) -> str:
        compute = ComputeTarget("cuda", list(gpus), None, None).to_dict()
        return self.launch(do="run", recordings=list(recordings), compute=compute)

    # --- what a test reads -------------------------------------------------------- #
    def record(self, run_id: str) -> dict:
        return runs_store.read_run(self.dir, run_id)

    def entry_id(self, run_id: str) -> str:
        entry = queue_store.find_entry(self.dir, "processing", run_id)
        assert entry is not None, f"the queue does not list {run_id}"
        return entry["id"]

    def told(self, recording_id: str) -> list[dict]:
        """What each worker of the recording wrote down, by its per-recording run id."""
        folder = self.dir / "recordings" / recording_id / _MODULE_ID
        return [
            {"run_id": path.parent.name, **code_stand_in.read_json(path)}
            for path in sorted(folder.glob("*/told.json"))
        ]

    def started(self, recording_id: str, count: int = 1) -> dict:
        """Wait until ``count`` workers of the recording have started; the last one."""
        code_stand_in.until(
            lambda: len(self.told(recording_id)) >= count,
            f"worker {count} of {recording_id} to start",
        )
        return self.told(recording_id)[count - 1]

    def job(self, recording_id: str, stage_run_id: str) -> dict:
        folder = self.dir / "recordings" / recording_id / _MODULE_ID / stage_run_id
        return rundir.read_envelope(folder)

    def recorded(self, recording_id: str) -> list[tuple[str, str]]:
        """The recording's own list of its runs: each id and status."""
        data = recording_store.read_recording(self.dir / "recordings" / recording_id)
        return [(run["id"], run["status"]) for run in data.get("detection_runs", [])]

    def ended(self, run_id: str) -> dict:
        """Wait for the run's record to be terminal and its entry to leave the queue."""
        code_stand_in.until(
            lambda: self.record(run_id)["status"] not in ("pending", "running"),
            f"{run_id} to end",
        )
        queue_stand_in.wait_queue(
            lambda queue: not queue["entries"], "the run's entry to leave the queue"
        )
        return self.record(run_id)


@pytest.fixture
def scene(tmp_path, monkeypatch):
    made = _Scene(tmp_path, monkeypatch)
    yield made
    # Nothing waits for ever, whatever failed: every recording is let go.
    for path in made.signals.glob("hold-*"):
        atomic.unlink(path)


def _paused() -> None:
    """Pause the queue, so that a run added next waits until the test resumes it."""
    queue_store.ask("pause_queue")


def _resumed() -> None:
    queue_store.ask("resume_queue")


def _kill(*pids: int) -> None:
    """Kill each process outright, as a restart of the computer does, and wait for it
    to be gone."""
    for pid in pids:
        code_stand_in.kill_alone(pid)
    # Gone, or dead and not yet waited for by whoever started it (a launcher that is
    # still running): a killed process another process started stays listed until then.
    for pid in pids:
        code_stand_in.until(
            lambda: not local.pid_alive(pid) or processes.process_start(pid) is None,
            f"process {pid} to end",
        )


def _scheduler_pid() -> int:
    return queue_store.read_queue()["scheduler"]["pid"]


# --------------------------------------------------------------------------- #
# the queue decides when a recording starts
# --------------------------------------------------------------------------- #
def test_two_recordings_on_one_gpu_run_one_after_the_other(scene, monkeypatch):
    gpu_readings.use(monkeypatch, scene.tmp_path, gpu_readings.gpu(0))
    scene.hold(*_RECORDINGS)
    _paused()
    run_id = scene.run(0)
    entry_id = scene.entry_id(run_id)

    # Added, and nothing started: the record waits, with no pid of any process.
    waiting = scene.record(run_id)
    assert (waiting["status"], waiting["per_recording"]) == ("pending", {})
    assert runs_store.read_coordinator_pid(scene.dir, run_id) is None
    assert scene.told("recording_000") == []

    _resumed()
    first = scene.started("recording_000")
    queue = queue_stand_in.wait_queue(
        lambda q: queue_stand_in.piece_of(q, entry_id, "recording_000")["state"]
        == "running",
        "the first recording's `started` to be applied",
    )
    running = queue_stand_in.piece_of(queue, entry_id, "recording_000")
    second = queue_stand_in.piece_of(queue, entry_id, "recording_001")
    # The coordinator wrote its own pid file, and it is the one the scheduler started.
    coordinator = runs_store.read_coordinator_pid(scene.dir, run_id)
    assert code_stand_in.is_process(coordinator, started=running["coordinator_pid"])
    assert local.pid_alive(coordinator)
    assert local.coordinator_alive(runs_store.run_dir(scene.dir, run_id), coordinator)
    # `started` told the queue the worker, its per-recording id and its folder.
    assert code_stand_in.is_process(first["pid"], started=running["pid"])
    assert (running["stage_run_id"], running["gpus"]) == (
        first["run_id"],
        [0],
    )
    assert running["run_dir"] == (
        f"recordings/recording_000/{_MODULE_ID}/{first['run_id']}"
    )
    # The worker was given the GPU, and names its piece: its coordinator reports for it.
    assert (first["gpus"], first["entry"], first["piece"]) == (
        "0",
        entry_id,
        "recording_000",
    )
    assert _MODULE_NAME in first["modules"].split(",")
    # The run is `running` from the first recording's start, and the second waits.
    record = scene.record(run_id)
    assert record["status"] == "running"
    assert list(record["per_recording"]) == ["recording_000"]
    assert record["per_recording"]["recording_000"]["run_id"] == first["run_id"]
    assert second["state"] == "waiting" and scene.told("recording_001") == []

    scene.let_go("recording_000")
    scene.started("recording_001")
    # The second started only after the first's `finished` freed the GPU, by which time
    # everything the first one's end writes was written.
    queue = queue_store.read_queue()
    assert queue_stand_in.piece_of(queue, entry_id, "recording_000")["state"] == "done"
    assert scene.job("recording_000", first["run_id"])["status"] == "complete"
    assert scene.recorded("recording_000") == [(first["run_id"], "complete")]
    assert scene.record(run_id)["per_recording"]["recording_000"] == {
        "run_id": first["run_id"],
        "status": "complete",
    }

    scene.let_go("recording_001")
    record = scene.ended(run_id)
    assert record["status"] == "complete"
    assert {entry["status"] for entry in record["per_recording"].values()} == {
        "complete"
    }
    # Each worker wrote down the GPU it was given.
    gpus = scene.job("recording_000", first["run_id"])["gpus"]
    assert [gpu["index"] for gpu in gpus] == [0]


def test_two_recordings_on_two_gpus_run_at_once(scene, monkeypatch):
    gpu_readings.use(
        monkeypatch, scene.tmp_path, gpu_readings.gpu(0), gpu_readings.gpu(1)
    )
    scene.hold(*_RECORDINGS)
    run_id = scene.run(0, 1)

    # Both are held, and both have started: each on a GPU of its own.
    told = [scene.started(recording_id) for recording_id in _RECORDINGS]
    assert sorted(each["gpus"] for each in told) == ["0", "1"]
    assert scene.record(run_id)["status"] == "running"

    scene.let_go(*_RECORDINGS)
    assert scene.ended(run_id)["status"] == "complete"


def test_a_run_cancelled_before_its_coordinator_starts_runs_nothing(scene, monkeypatch):
    gpu_readings.use(monkeypatch, scene.tmp_path, gpu_readings.gpu(0))
    _paused()
    run_id = scene.run(0)
    # The cancel's marker, set while the run waits. (A cancel also tells the queue,
    # which then never starts the run: this is the cancel that came too late for that.)
    runs_store.request_cancel(scene.dir, run_id)
    _resumed()

    record = scene.ended(run_id)
    assert record["status"] == "cancelled"
    assert record["per_recording"] == {
        recording_id: {
            "run_id": None,
            "status": "cancelled",
            "error": "not run: the run was cancelled first",
        }
        for recording_id in _RECORDINGS
    }
    # Its coordinator did start, wrote its pid file before it looked at the marker, and
    # started no worker.
    assert runs_store.read_coordinator_pid(scene.dir, run_id) is not None
    assert [scene.told(recording_id) for recording_id in _RECORDINGS] == [[], []]
    assert [scene.recorded(recording_id) for recording_id in _RECORDINGS] == [[], []]


def test_one_run_retried_by_two_processes_at_once_is_queued_once(scene):
    """The app and a command retry one failed run at the same moment. Each is held in
    the check of its launch, which comes after it has read that the run has ended; both
    are let go, and whichever is second is refused. (The experiment lock does not keep
    them apart: it is one for each computer.)"""
    queue_files.processing_run(
        Experiment.open(scene.dir, read_only=True),
        "run_001",
        ("recording_000",),
        status="failed",
        module_id=_MODULE_ID,
        per_recording={"recording_000": {"run_id": "probe_01", "status": "failed"}},
    )
    _paused()
    scene.hold_at("check", "recording_000")
    launchers = []
    for _ in range(2):
        launchers.append(scene.launcher(do="retry", run_id="run_001")[0])
        scene.reached("check", "recording_000")
        atomic.unlink(scene.signals / "at-check-recording_000")
    scene.let_go_at("check", "recording_000")
    said = []
    for each in launchers:
        with each:
            said.append(each.communicate(timeout=_LAUNCH_TIMEOUT_S)[0])

    assert sorted(each.returncode for each in launchers) == [0, 1], said
    (refused,) = [text for text, p in zip(said, launchers) if p.returncode]
    assert f"QueueRefusedError: {_MODULE_ID} is already in the queue." in refused
    (entry,) = queue_store.read_queue()["entries"]
    assert scene.record("run_001")["status"] == "pending"
    reference = run_facts.read_libraries(
        scene.dir / "runs" / "run_001" / run_facts.LIBRARIES_FILENAME
    )
    assert reference["entry"] == entry["id"]
    # It runs once.
    _resumed()
    assert scene.ended("run_001")["status"] == "complete"
    assert len(scene.told("recording_000")) == 1


def test_a_recording_whose_check_fails_at_its_start_fails_and_the_next_runs(
    scene, monkeypatch
):
    gpu_readings.use(monkeypatch, scene.tmp_path, gpu_readings.gpu(0))
    _paused()
    run_id = scene.run(0)
    # It passed the launch's check; by the time it starts, it does not.
    scene.refuse("recording_000")
    _resumed()

    record = scene.ended(run_id)
    assert record["status"] == "failed"
    assert record["per_recording"]["recording_000"] == {
        "run_id": None,
        "status": "failed",
        "error": "ValueError: recording_000 is refused by its check",
    }
    assert scene.told("recording_000") == [], "a worker was started for it"
    assert record["per_recording"]["recording_001"]["status"] == "complete"
    assert len(scene.told("recording_001")) == 1


# --------------------------------------------------------------------------- #
# a recording cancelled while it is starting
# --------------------------------------------------------------------------- #
_CANCELLED_BEFORE_START = "not run: cancelled before it started"


def _pieces_of(entry_id: str) -> tuple[dict, dict]:
    queue = queue_store.read_queue()
    return tuple(
        queue_stand_in.piece_of(queue, entry_id, recording_id)
        for recording_id in _RECORDINGS
    )


def _a_whole_tick() -> None:
    """Wait until the scheduler has made one more whole tick, its hand-out included:
    it answers a request only in the write that follows the hand-out."""
    queue_store.ask("set", {"cpu_slots": 2})


def _gone(pid: int) -> bool:
    return not local.pid_alive(pid) or processes.process_start(pid) is None


def _what_has(pid: int) -> str:
    """What process ``pid`` is now, for the message of a test that found it alive: the
    one that was to be gone, or another the system has given its number to since."""
    try:
        process = psutil.Process(pid)
        started = datetime.datetime.fromtimestamp(process.create_time(), datetime.UTC)
        return f"pid {pid}, started {started:%H:%M:%S.%f}: {process.cmdline()}"
    except psutil.Error as error:
        return f"pid {pid}: {error!r}"


def test_a_recording_cancelled_while_its_check_runs_starts_no_worker(
    scene, monkeypatch
):
    """The queue gave the recording the GPU, and its coordinator is checking it. The
    cancel cannot end the piece in the queue's file, so the queue writes it on the
    piece; the coordinator reads it when the check is over, reserves nothing and
    starts no worker."""
    gpu_readings.use(monkeypatch, scene.tmp_path, gpu_readings.gpu(0))
    _paused()
    run_id = scene.run(0)
    entry_id = scene.entry_id(run_id)
    scene.hold_at("check", "recording_000")
    _resumed()
    scene.reached("check", "recording_000")
    first, second = _pieces_of(entry_id)
    assert (first["state"], first["gpus"], second["state"]) == (
        "starting",
        [0],
        "waiting",
    )

    Queue.local().cancel(entry_id, recording_id="recording_000")

    # The queue has seen the cancel, and the piece still has its GPU: the other
    # recording, which waits for that GPU, is given nothing.
    _a_whole_tick()
    first, second = _pieces_of(entry_id)
    assert (first["state"], first["gpus"], first.get("cancel_requested")) == (
        "starting",
        [0],
        True,
    )
    assert (second["state"], second["gpus"]) == ("waiting", [])
    assert "cancel_requested" not in second

    scene.let_go_at("check", "recording_000")
    record = scene.ended(run_id)
    # Never started: no run of the recording was reserved, and no worker ran.
    assert record["per_recording"]["recording_000"] == {
        "run_id": None,
        "status": "cancelled",
        "error": _CANCELLED_BEFORE_START,
    }
    assert scene.recorded("recording_000") == []
    assert not (scene.dir / "recordings" / "recording_000" / _MODULE_ID).exists()
    # The other recording went on, on the GPU the cancelled one had.
    assert record["per_recording"]["recording_001"]["status"] == "complete"
    (told,) = scene.told("recording_001")
    assert told["gpus"] == "0"
    # One recording of two completed, and nobody cancelled the run.
    assert record["status"] == "failed"


def test_a_recording_cancelled_as_its_worker_is_started_keeps_its_gpu_until_that_worker_is_gone(
    scene, monkeypatch
):
    """The window: the coordinator has checked the recording, has seen no cancel, and
    is about to start the worker. The cancel is applied now. The worker is started all
    the same, so the GPU must stay the piece's until that worker is gone: given to the
    next recording at the cancel, two workers would be on one GPU."""
    gpu_readings.use(monkeypatch, scene.tmp_path, gpu_readings.gpu(0))
    # A runner that started would wait here, and say that it had started.
    scene.hold(*_RECORDINGS)
    _paused()
    run_id = scene.run(0)
    entry_id = scene.entry_id(run_id)
    scene.hold_at("start", "recording_000")
    _resumed()
    scene.reached("start", "recording_000")
    # The check is over and the recording's run is reserved; no worker is started yet.
    ((stage_run_id, reserved),) = scene.recorded("recording_000")
    assert reserved == "pending"

    Queue.local().cancel(entry_id, recording_id="recording_000")

    _a_whole_tick()
    first, second = _pieces_of(entry_id)
    assert (first["state"], first["gpus"], first["pid"]) == ("starting", [0], None)
    assert first.get("cancel_requested") is True
    assert (second["state"], second["gpus"]) == ("waiting", [])
    assert scene.told("recording_001") == []

    scene.let_go_at("start", "recording_000")
    # The coordinator starts the worker, as it was about to, tells the queue, and
    # stops the worker at once. Only then does the next recording get the GPU: by the
    # time its runner has started, the cancelled recording's worker is gone.
    after = scene.started("recording_001")
    queue_stand_in.wait_queue(
        lambda q: queue_stand_in.piece_of(q, entry_id, "recording_001")["state"]
        == "running",
        "the next recording's `started` to be applied",
    )
    first, second = _pieces_of(entry_id)
    assert (first["state"], first["status"]) == ("done", "cancelled")
    assert first["stage_run_id"] == stage_run_id
    assert first["pid"] is not None
    assert _gone(first["pid"]), f"{_what_has(first['pid'])}; the piece: {first}"
    assert (second["state"], second["gpus"], after["gpus"]) == ("running", [0], "0")
    assert first["ended_at"] <= second["granted_at"]

    scene.let_go(*_RECORDINGS)
    record = scene.ended(run_id)
    cancelled = record["per_recording"]["recording_000"]
    assert (cancelled["run_id"], cancelled["status"]) == (stage_run_id, "cancelled")
    assert scene.recorded("recording_000") == [(stage_run_id, "cancelled")]
    assert scene.job("recording_000", stage_run_id)["status"] == "cancelled"
    # Its runner never started.
    assert scene.told("recording_000") == []
    assert record["per_recording"]["recording_001"]["status"] == "complete"


class _Job:
    """A stand-in for the handle ``Recording._start`` returns: a job that runs until
    it is cancelled, or one that has ended."""

    def __init__(self, run_id: str, *, on_progress=None) -> None:
        self.id = run_id
        self.status = "running" if on_progress else "complete"
        self.error = None
        self.cancels = 0
        self._on_progress = on_progress
        self._stopped = threading.Event()

    def progress(self):
        if self._on_progress is not None:
            self._on_progress()
            assert self._stopped.wait(10.0), "it was never stopped"
        return iter(())

    def wait(self):
        return self

    def cancel(self) -> None:
        self.cancels += 1
        self.status, self.error = "cancelled", "cancelled by user"
        self._stopped.set()


def _two_recordings(tmp_path, monkeypatch, jobs: dict) -> tuple:
    """A run over two recordings driven in this process, with stand-ins for the
    queue and for the start of a recording: ``jobs`` gives each recording's job."""
    experiment = Experiment.create("p", tmp_path)
    for recording_id in _RECORDINGS:
        experiment.create_recording(recording_id)
    started: list[str] = []

    def start(self, module_id, config, grant, *, code):
        started.append(self.id)
        return jobs[self.id]

    monkeypatch.setattr(Recording, "_start", start)
    monkeypatch.setattr("detail.api.experiment.SCHEDULER_TICK_S", 0.01)
    queue = queue_stand_in.GivesInTurn(*_RECORDINGS)
    orchestrator = RunOrchestrator(
        experiment,
        "run_001",
        "detection",
        list(_RECORDINGS),
        {},
        lambda _progress: None,
        "2026-01-01T00:00:00Z",
        queue=queue,
    )
    return experiment, orchestrator, queue, started


def test_a_recording_cancelled_before_its_coordinator_took_it_is_never_started(
    tmp_path, monkeypatch
):
    """The cancel is on the piece when the coordinator first reads it: the piece was
    given its GPU while the coordinator was still starting."""
    jobs = {recording_id: _Job("det_01") for recording_id in _RECORDINGS}
    experiment, orchestrator, queue, started = _two_recordings(
        tmp_path, monkeypatch, jobs
    )
    queue.ask_cancel("recording_000")

    orchestrator.run()

    assert started == ["recording_001"]
    record = runs_store.read_run(experiment.dir, "run_001")
    assert record["per_recording"]["recording_000"] == {
        "run_id": None,
        "status": "cancelled",
        "error": _CANCELLED_BEFORE_START,
    }
    assert record["per_recording"]["recording_001"]["status"] == "complete"
    # Its `finished` is what ends the piece in the queue, and it is said once.
    told = [body for kind, body in queue.told if body.get("key") == "recording_000"]
    assert queue.kinds("recording_000") == ["finished"]
    assert (told[0]["status"], told[0]["error"]) == (
        "cancelled",
        _CANCELLED_BEFORE_START,
    )


def test_a_cancel_that_comes_once_the_worker_is_followed_stops_it(
    tmp_path, monkeypatch
):
    """The cancel is written on the piece after the recording's own two looks: its
    worker is started and followed. The run's loop sees the cancel at its next read
    of the queue and stops the job, once."""
    queue_box: list = []
    running = _Job(
        "det_01", on_progress=lambda: queue_box[0].ask_cancel(_RECORDINGS[0])
    )
    jobs = {"recording_000": running, "recording_001": _Job("det_01")}
    experiment, orchestrator, queue, started = _two_recordings(
        tmp_path, monkeypatch, jobs
    )
    queue_box.append(queue)

    orchestrator.run()

    assert started == list(_RECORDINGS)
    assert running.cancels == 1
    record = runs_store.read_run(experiment.dir, "run_001")
    assert record["per_recording"]["recording_000"] == {
        "run_id": "det_01",
        "status": "cancelled",
        "error": "cancelled by user",
    }
    assert record["per_recording"]["recording_001"]["status"] == "complete"
    assert queue.kinds("recording_000") == ["finished"]


def test_a_single_job_cancelled_as_its_worker_starts_runs_nothing_and_keeps_its_gpu(
    tmp_path,
):
    """A single job's worker is started by the scheduler, so no coordinator stands
    between the grant and the start. Held before it has written its pid, the worker
    cannot be stopped by the cancel, which finds no pid to stop. What must hold all
    the same: the job ends cancelled, the worker runs nothing once it goes on, and
    the GPU it was given goes to the next job only once that worker is gone."""
    with qc.Scene(tmp_path) as scene:
        case = scene.case("training", "starting")
        following = scene.case("training", "waiting", name="next", gpus_of=case)
        scene.hold()
        case.check()
        following.check()
        held = case.at["held"]
        piece = held.piece(qc.JOB_KEY)
        worker = piece["pid"]
        # The scheduler has started the worker; the worker has written nothing yet.
        assert held.alive["worker"] == [worker]
        job = held.job_of(qc.JOB_KEY)
        assert (job.status, job.pid, job.told) == ("pending", None, [])

        scene.surface.call("queue", method="cancel", args=[case.entry_id])

        scene.wait_for_a_tick()
        cancelled = case.read("cancelled")
        assert cancelled.entry is None
        job = cancelled.job_of(qc.JOB_KEY)
        assert (job.status, job.pid, job.told) == ("cancelled", None, [])
        assert cancelled.record["status"] == "cancelled"
        # Its worker is still there, so its GPU is given to nothing: the next job
        # waits, and says for which process.
        assert cancelled.alive.get("worker") == [worker]
        waits = following.read()
        assert waits.piece(qc.JOB_KEY)["state"] == "waiting"
        assert waits.entry["waiting_for"]["code"] == "gpu_leaving"
        assert str(worker) in waits.entry["waiting_for"]["text"]

        # The worker goes on, finds its job cancelled, and runs nothing.
        case.let_go("starting")
        scene.settle([case, following])
        case.check()
        following.check()
        end = case.at["end"]
        job = end.job_of(qc.JOB_KEY)
        assert (job.status, job.told, job.outputs) == ("cancelled", [], [])
        assert end.record["status"] == "cancelled"
        qc.assert_nothing_left(case, end)
        # And the next job ran on that GPU.
        ran = following.at["end"]
        qc.assert_run_complete(following, ran)
        assert ran.job_of(qc.JOB_KEY).gpus == piece["gpus"]


# --------------------------------------------------------------------------- #
# a whole run cancelled just as its coordinator starts a worker
# --------------------------------------------------------------------------- #
def test_a_worker_started_just_as_its_run_is_cancelled_runs_nothing(scene, monkeypatch):
    """The coordinator has started the recording's worker and has not recorded the
    recording yet. The run is cancelled now: the cancel reads a record that names no
    job of the recording, kills the coordinator, and stops nothing else. Nobody is left
    to stop the worker, so the worker must find the run's cancel marker itself."""
    gpu_readings.use(monkeypatch, scene.tmp_path, gpu_readings.gpu(0))
    recording_id = "recording_000"
    scene.hold(recording_id)  # a runner that started would stay, and say so
    scene.hold_at("started", recording_id)
    scene.hold_at("worker", recording_id)
    run_id = scene.run(0, recordings=[recording_id])
    coordinator_pid = scene.held_pid("started", recording_id)
    worker_pid = scene.held_pid("worker", recording_id)
    try:
        assert coordinator_pid != worker_pid
        # What the cancel is about to read: the run is running, and names no job.
        record = scene.record(run_id)
        assert (record["status"], record["per_recording"]) == ("running", {})
        ((stage_run_id, reserved),) = scene.recorded(recording_id)
        assert reserved == "pending"

        Experiment(scene.dir).cancel_run(run_id)

        record = scene.record(run_id)
        assert record["status"] == "cancelled"
        assert record["per_recording"] == {
            recording_id: {
                "run_id": None,
                "status": "cancelled",
                "error": "not run: the run was cancelled first",
            }
        }
        code_stand_in.until(
            lambda: _gone(coordinator_pid), "the cancelled run's coordinator to end"
        )
        # The cancel knew of no worker, and wrote no marker for it.
        job_dir = scene.dir / "recordings" / recording_id / _MODULE_ID / stage_run_id
        assert not rundir.cancel_requested(job_dir)
        if os.name == "nt":
            # The coordinator is stopped with `taskkill /T`, which ends what it started
            # too: the worker went with it, and ran nothing.
            code_stand_in.until(lambda: _gone(worker_pid), "the worker to end")
            assert scene.told(recording_id) == []
            return
        assert local.pid_alive(worker_pid)

        scene.let_go_at("worker", recording_id)
        code_stand_in.until(
            lambda: _gone(worker_pid) or scene.told(recording_id),
            "the worker to end, or its runner to start",
        )
        # Its runner never started, and its job says why.
        assert scene.told(recording_id) == []
        job = scene.job(recording_id, stage_run_id)
        assert (job["status"], job["error"]) == (
            "cancelled",
            "cancelled before it started",
        )
    finally:
        for pid in (coordinator_pid, worker_pid):
            if not _gone(pid):
                local._kill_tree(pid, force=True)


def test_a_recording_recorded_between_the_cancels_read_and_its_kill_is_cancelled_too(
    tmp_path, monkeypatch
):
    """The cancel read the run's record, and the coordinator then recorded a recording
    it had just started, before it was killed. The record is read again after the kill:
    that recording's job is cancelled and recorded ``cancelled``, not written over
    with ``not run`` while its job is left ``running``."""
    experiment = Experiment.create("p", tmp_path)
    for recording_id in ("recording_001", "recording_002"):
        experiment.create_recording(recording_id)
    queue_files.processing_run(
        experiment, "run_001", ("recording_001", "recording_002"), status="running"
    )
    killed = []

    def kill_after_its_last_write(run_dir, pid) -> None:
        # The coordinator's last write before the kill reaches it.
        job_dir = queue_files.recording_job(
            experiment, "recording_001", "track_01", processing_run_id="run_001"
        )
        queue_files.processing_run(
            experiment,
            "run_001",
            ("recording_001", "recording_002"),
            status="running",
            per_recording={
                "recording_001": {"run_id": "track_01", "status": "running"}
            },
        )
        killed.append(job_dir)

    # Patched where the run's cancel reads it.
    monkeypatch.setattr(
        "detail.api.experiment.kill_coordinator", kill_after_its_last_write
    )
    experiment.cancel_run("run_001")

    (job_dir,) = killed
    record = runs_store.read_run(experiment.dir, "run_001")
    assert record["status"] == "cancelled"
    assert record["per_recording"] == {
        "recording_001": {"run_id": "track_01", "status": "cancelled"},
        "recording_002": {
            "run_id": None,
            "status": "cancelled",
            "error": "not run: the run was cancelled first",
        },
    }
    job = queue_files.read_job_json(job_dir)
    assert (job["status"], job["error"]) == ("cancelled", "cancelled by user")
    told = queue_files.recording_entry(experiment, "recording_001", "track_01")
    assert told["status"] == "cancelled"


# --------------------------------------------------------------------------- #
# a coordinator refused its experiment
# --------------------------------------------------------------------------- #
def test_a_coordinator_refused_its_experiment_writes_nothing_and_says_step_done(
    scene, monkeypatch
):
    run_dir = runs_store.run_dir(scene.dir, "run_001")
    runs_store.write_run(
        scene.dir,
        "run_001",
        {
            "id": "run_001",
            "module_id": _MODULE_ID,
            "recording_ids": _RECORDINGS,
            "config": {},
            "per_recording": {},
            "status": "pending",
            "created_at": "2026-01-01T00:00:00Z",
        },
    )
    other.forget_holds()
    other.other_takes_over(scene.dir, age=5)
    before = other.tree_bytes(scene.dir)
    folder = queue_store.queue_dir()
    # No scheduler runs, and none can start: the lock a scheduler holds is taken here.
    with atomic.file_lock(folder / queue_store.SCHEDULER_LOCK_FILENAME):
        proc = local.start_detached(
            "detail.executor.coordinator",
            [str(run_dir)],
            code=code_stand_in.session_copy(),
            experiment_dir=scene.dir,
            runner_modules=(),
            # Outside the experiment: a refused coordinator writes nothing in it.
            log_path=scene.tmp_path / "coordinator.log",
            env={
                queue_store.QUEUE_DIR_ENV: str(folder),
                queue_store.QUEUE_ENTRY_ENV: "qabc123",
                queue_store.QUEUE_STEP_ENV: "1",
            },
        )
        assert proc.wait(timeout=code_stand_in.WAIT_S) == 1
        [request] = [queue_store.read_request(p) for p in queue_store.request_paths()]
    assert other.tree_bytes(scene.dir) == before
    assert request["kind"] == "step_done"
    assert request["body"]["entry_id"] == "qabc123"
    assert str(request["body"]["step"]) == "1"
    assert request["body"]["status"] == "cancelled"
    assert f"in use on {other.OTHER_NAME}" in request["body"]["error"]
    other.forget_holds()


@pytest.mark.parametrize("kind", ["run", "distill"])
def test_a_coordinator_that_cannot_write_its_pid_ends_its_run_failed(scene, kind):
    """The step after it holds its experiment, for both coordinators. One that worked on
    with no pid file could not be found by a cancel, and reconcile would read its run as
    one that never started: so it starts nothing, records the run ``failed`` and tells
    the queue its step is over. Nothing is replaced here: the name the pid is first
    written under is taken by a folder."""
    if kind == "run":
        store, run_id, module = runs_store, "run_001", "detail.executor.coordinator"
        untouched = {"per_recording": {}}
        runs_store.write_run(
            scene.dir,
            run_id,
            {
                "id": run_id,
                "module_id": _MODULE_ID,
                "recording_ids": _RECORDINGS,
                "config": {},
                "per_recording": {},
                "status": "pending",
                "created_at": "2026-01-01T00:00:00Z",
            },
        )
    else:
        store, run_id = distill_store, "distill_001"
        module = "detail.executor.distill_coordinator"
        untouched = {"stages": _distill_record()["stages"]}
        distill_store.write_run(scene.dir, run_id, _distill_record())
    run_dir = store.run_dir(scene.dir, run_id)
    (run_dir / "coordinator.pid.tmp").mkdir()
    folder = queue_store.queue_dir()
    # No scheduler runs, and none can start: the lock a scheduler holds is taken here.
    with atomic.file_lock(folder / queue_store.SCHEDULER_LOCK_FILENAME):
        proc = local.start_detached(
            module,
            [str(run_dir)],
            code=code_stand_in.session_copy(),
            experiment_dir=scene.dir,
            runner_modules=(),
            log_path=scene.tmp_path / "coordinator.log",
            env={
                queue_store.QUEUE_DIR_ENV: str(folder),
                queue_store.QUEUE_ENTRY_ENV: "qabc123",
                queue_store.QUEUE_STEP_ENV: "1",
            },
        )
        assert proc.wait(timeout=code_stand_in.WAIT_S) == 1
        [request] = [queue_store.read_request(p) for p in queue_store.request_paths()]
    record = store.read_run(scene.dir, run_id)
    assert record["status"] == "failed"
    assert record["error"].startswith("coordinator error: ")
    for key, value in untouched.items():
        assert record[key] == value  # it started nothing
    assert store.read_coordinator_pid(scene.dir, run_id) is None
    assert (request["kind"], request["body"]["status"]) == ("step_done", "failed")


# --------------------------------------------------------------------------- #
# after a restart
# --------------------------------------------------------------------------- #
def test_a_recording_cut_off_by_a_restart_runs_again_under_a_new_id(scene, monkeypatch):
    gpu_readings.use(monkeypatch, scene.tmp_path, gpu_readings.gpu(0))
    scene.hold("recording_000")
    run_id = scene.run(0)
    entry_id = scene.entry_id(run_id)
    first = scene.started("recording_000")
    queue_stand_in.wait_queue(
        lambda q: queue_stand_in.piece_of(q, entry_id, "recording_000")["state"]
        == "running",
        "the recording's `started` to be applied",
    )

    # The restart: the scheduler, the coordinator and the worker, each killed outright.
    _kill(
        _scheduler_pid(),
        runs_store.read_coordinator_pid(scene.dir, run_id),
        first["pid"],
    )
    scene.let_go("recording_000")
    queue_store.wake()  # the next Detail that is opened
    queue = queue_stand_in.wait_queue(
        lambda q: (queue_stand_in.entry_of(q, entry_id) or {}).get("paused"),
        "the next scheduler to pause the run that was cut off",
    )
    assert queue_stand_in.entry_of(queue, entry_id)["paused_reason"] == "restart"
    # Until it is resumed nothing runs, and the record is left as it was.
    assert scene.record(run_id)["status"] == "running"

    queue_store.ask("resume_entry", {"entry_id": entry_id})
    record = scene.ended(run_id)
    assert record["status"] == "complete"
    again = record["per_recording"]["recording_000"]["run_id"]
    assert again != first["run_id"]
    # The cut-off attempt keeps its own entry, failed, and says why; the recording ran
    # again from its start under a new id.
    assert scene.recorded("recording_000") == [
        (first["run_id"], "failed"),
        (again, "complete"),
    ]
    cut_off = scene.job("recording_000", first["run_id"])
    assert (cut_off["status"], cut_off["error"]) == ("failed", _CUT_OFF)
    assert scene.recorded("recording_001") == [
        (record["per_recording"]["recording_001"]["run_id"], "complete")
    ]


def test_a_recording_that_ended_while_no_coordinator_ran_is_adopted_not_run_again(
    scene, monkeypatch
):
    gpu_readings.use(monkeypatch, scene.tmp_path, gpu_readings.gpu(0))
    scene.hold("recording_000")
    run_id = scene.run(0)
    entry_id = scene.entry_id(run_id)
    first = scene.started("recording_000")
    queue_stand_in.wait_queue(
        lambda q: queue_stand_in.piece_of(q, entry_id, "recording_000")["state"]
        == "running",
        "the recording's `started` to be applied",
    )

    # The scheduler and the coordinator are lost; the worker runs on to its end.
    _kill(_scheduler_pid(), runs_store.read_coordinator_pid(scene.dir, run_id))
    scene.let_go("recording_000")
    code_stand_in.until(
        lambda: scene.job("recording_000", first["run_id"])["status"] == "complete",
        "the worker to finish with no coordinator",
    )
    code_stand_in.until(lambda: not local.pid_alive(first["pid"]), "the worker to end")
    # Nothing adopted it: in the run's record the recording has not ended.
    unadopted = scene.record(run_id)["per_recording"]["recording_000"]
    assert unadopted["status"] in ("pending", "running")

    queue_store.wake()
    record = scene.ended(run_id)
    # Nothing was cut off, so the run went on by itself. Its new coordinator adopted
    # the finished recording and ran only the other one.
    assert record["status"] == "complete"
    assert record["per_recording"]["recording_000"] == {
        "run_id": first["run_id"],
        "status": "complete",
    }
    assert scene.recorded("recording_000") == [(first["run_id"], "complete")]
    assert len(scene.told("recording_000")) == 1
    assert len(scene.told("recording_001")) == 1


def test_with_no_scheduler_a_coordinator_keeps_running_and_keeps_the_lock_fresh(
    scene, monkeypatch
):
    gpu_readings.use(monkeypatch, scene.tmp_path, gpu_readings.gpu(0))
    scene.hold("recording_000")
    run_id = scene.run(0)
    entry_id = scene.entry_id(run_id)
    first = scene.started("recording_000")
    queue_stand_in.wait_queue(
        lambda q: queue_stand_in.piece_of(q, entry_id, "recording_000")["state"]
        == "running",
        "the recording's `started` to be applied",
    )
    coordinator = runs_store.read_coordinator_pid(scene.dir, run_id)
    folder = queue_store.queue_dir()

    _kill(_scheduler_pid())
    # None can start either: the lock a scheduler holds is taken here.
    with atomic.file_lock(folder / queue_store.SCHEDULER_LOCK_FILENAME):
        scene.let_go("recording_000")
        # The coordinator records the recording's end and sends its `finished`, which
        # waits in the folder: no scheduler applies it.
        code_stand_in.until(
            lambda: scene.record(run_id)["per_recording"]["recording_000"]["status"]
            == "complete",
            "the coordinator to record the recording's end",
        )
        code_stand_in.until(
            lambda: any(
                queue_store.read_request(path)["kind"] == "finished"
                for path in queue_store.request_paths()
            ),
            "the `finished` to wait in the requests folder",
        )
        # It keeps waiting for the queue to give its next recording something, and
        # goes on holding its experiment.
        seen = Experiment.lock_holder(scene.dir)
        assert "coordinator" in seen.kinds
        assert local.coordinator_alive(
            runs_store.run_dir(scene.dir, run_id), coordinator
        )
        assert scene.record(run_id)["status"] == "running"
        assert scene.told("recording_001") == []
    # A scheduler that starts again applies what waited, and the run goes on.
    queue_store.pick_up_requests()
    queue_store.wake()
    assert scene.ended(run_id)["status"] == "complete"
    assert len(scene.told("recording_001")) == 1
    assert (
        first["run_id"]
        == scene.record(run_id)["per_recording"]["recording_000"]["run_id"]
    )


# --------------------------------------------------------------------------- #
# a distill run's stages are pieces too
# --------------------------------------------------------------------------- #
_DISTILL_MODULE_NAME = "queue_probe_distill_module"

#: Imported last by the distill's coordinator and by each worker it starts. The checks of
#: labeling and of training need a model, a video and a trainer: each is stood in by an
#: answer. The two runners are stood in too: each writes down what its worker was given,
#: and labeling waits while a file ``hold-label`` is in the signals folder.
_DISTILL_MODULE = """
import json
import os
import time
from pathlib import Path

from detail.api.experiment import Experiment
from detail.configs.labeling import LabelingConfig
from detail.core.dataclasses import ComputeTarget
from detail.core.dataclasses import LabelingClass
from detail.executor.runners import JOB_RUNNERS
from detail.executor.runners import register_runner

_SIGNALS = Path(os.environ["QUEUE_PROBE_SIGNALS"])


def _labeling(self, **settings):
    return {
        "name": settings["name"],
        "cfg": LabelingConfig.model_validate(
            {
                "model_id": "sam3",
                "model_variant": None,
                "n_frames": 2,
                "sampling": "stratified",
                "logit_threshold": 0.5,
                "min_contour_area": 100,
                "val_split": 0.15,
                "background_share": 0.1,
                "negative_prompt": None,
            }
        ),
        "classes": [LabelingClass(0, "mouse", "a mouse")],
        "negative_classes": [],
        "recording_ids": ["recording_000"],
        "compute": ComputeTarget.cpu(),
    }


def _training(self, dataset_id, trainer_id, base_model, hyperparams, compute):
    return {}, ComputeTarget.cpu()


Experiment._check_label_dataset = _labeling
Experiment._check_train_model = _training


def _told(run_dir):
    told = {
        "pid": os.getpid(),
        "entry": os.environ.get("DETAIL_QUEUE_ENTRY"),
        "piece": os.environ.get("DETAIL_QUEUE_PIECE"),
        "libraries": os.environ.get("DETAIL_LIBRARIES_FILE"),
    }
    part = Path(run_dir, "told.json.part")
    part.write_text(json.dumps(told), encoding="utf-8")
    os.replace(part, Path(run_dir, "told.json"))


@register_runner("labeling", run_dir_for=JOB_RUNNERS["labeling"].run_dir_for)
def label(job, run_dir, progress_cb, stop_event):
    _told(run_dir)
    deadline = time.monotonic() + 120
    while (_SIGNALS / "hold-label").exists() and not stop_event.is_set():
        if time.monotonic() > deadline:
            raise RuntimeError("labeling was never let go")
        time.sleep(0.02)


@register_runner("training", run_dir_for=JOB_RUNNERS["training"].run_dir_for)
def train(job, run_dir, progress_cb, stop_event):
    _told(run_dir)
"""

#: argv: the experiment's folder. Writes a distill run's record, pending, and adds the
#: run to the queue, as ``Experiment.distill`` does once its checks have passed.
_DISTILL_LAUNCHER = """
import sys
from pathlib import Path

from detail.api.experiment import Experiment
from detail.api.experiment import distill_pieces
from detail.core.dataclasses import ComputeTarget
from detail.storage import code_copies
from detail.storage import distill_runs as distill_store

experiment = Experiment.open(Path(sys.argv[1]))
cpu = ComputeTarget.cpu().to_dict()
record = {
    "id": "distill_001",
    "name": "student",
    "status": "pending",
    "created_at": "2026-01-01T00:00:00Z",
    "config": {
        "name": "student",
        "base_model": "base.pt",
        "trainer_id": "trainer",
        "classes": [{"class_id": 0, "name": "mouse", "prompt": "a mouse"}],
        "source_recording_ids": ["recording_000"],
        "labeling": {
            "model_id": "sam3",
            "model_variant": None,
            "n_frames": 2,
            "sampling": "stratified",
            "logit_threshold": 0.5,
            "min_contour_area": 100,
            "val_split": 0.15,
            "background_share": 0.1,
        },
        "training": {},
        "label_compute": cpu,
        "train_compute": cpu,
    },
    "stages": {
        "label": {"status": "pending", "dataset_id": None},
        "train": {"status": "pending", "model_id": None},
    },
    "resume": False,
}
with code_copies.for_launch() as code:
    distill_store.write_run(experiment.dir, "distill_001", record)
    experiment._add_distill(
        "distill_001", distill_pieces(record, None, None), [], code=code, undo=print
    )
experiment.close()
"""


def test_a_distill_run_labels_then_trains_through_real_processes(scene):
    module = scene._stand_ins / f"{_DISTILL_MODULE_NAME}.py"
    module.write_text(_DISTILL_MODULE, encoding="utf-8")
    env = scene._env()
    env[EXTRA_RUNNER_MODULES_ENV] += f",{_DISTILL_MODULE_NAME}"
    (scene.signals / "hold-label").write_text("", encoding="utf-8")
    done = subprocess.run(
        [child_python.interpreter(), "-P", "-c", _DISTILL_LAUNCHER, str(scene.dir)],
        env=env,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=_LAUNCH_TIMEOUT_S,
        **local.new_process_group_kwargs(),
    )
    assert done.returncode == 0, done.stdout + done.stderr
    entry_id = queue_store.find_entry(scene.dir, "distill", "distill_001")["id"]
    run_dir = distill_store.run_dir(scene.dir, "distill_001")
    labeling = scene.dir / "datasets" / "dataset_001"

    # The scheduler started the distill's coordinator, which started the labeling
    # worker for its `label` piece and told the queue.
    code_stand_in.until((labeling / "told.json").exists, "the labeling worker")
    label = code_stand_in.read_json(labeling / "told.json")
    queue = queue_stand_in.wait_queue(
        lambda q: queue_stand_in.piece_of(q, entry_id, "label")["state"] == "running",
        "the label piece's `started` to be applied",
    )
    piece = queue_stand_in.piece_of(queue, entry_id, "label")
    assert code_stand_in.is_process(label["pid"], started=piece["pid"])
    assert (piece["stage_run_id"], piece["run_dir"]) == (
        "dataset_001",
        "datasets/dataset_001",
    )
    # The worker reports nothing itself: it has its coordinator's entry, its own
    # piece's name, and the run's libraries reference by name.
    assert (label["entry"], label["piece"]) == (entry_id, "label")
    assert code_stand_in.same(label["libraries"]) == code_stand_in.same(
        run_dir / "libraries.yaml"
    )
    record = distill_store.read_run(scene.dir, "distill_001")
    assert record["status"] == "running"
    assert record["stages"]["label"] == {
        "status": "running",
        "dataset_id": "dataset_001",
    }
    # Training waits for labeling to end, whatever the queue has given its piece.
    assert not (scene.dir / "models").exists() or not list(
        (scene.dir / "models").glob("*/told.json")
    )

    atomic.unlink(scene.signals / "hold-label")
    code_stand_in.until(
        lambda: distill_store.read_run(scene.dir, "distill_001")["status"]
        not in ("pending", "running"),
        "the distill run to end",
    )
    queue_stand_in.wait_queue(
        lambda q: not q["entries"], "the distill's entry to leave the queue"
    )
    record = distill_store.read_run(scene.dir, "distill_001")
    assert (record["status"], record.get("error")) == ("complete", None)
    assert record["stages"] == {
        "label": {"status": "complete", "dataset_id": "dataset_001"},
        "train": {"status": "complete", "model_id": "model_001"},
    }
    train = code_stand_in.read_json(scene.dir / "models" / "model_001" / "told.json")
    assert (train["entry"], train["piece"]) == (entry_id, "train")
    assert train["pid"] != label["pid"]


class _Stage:
    """A stand-in for the handle a start form returns: a job that has already ended."""

    def __init__(self, run_id: str, status: str = "complete") -> None:
        self.id = run_id
        self.status = status
        self.error = None if status == "complete" else "boom"

    def progress(self):
        return iter(())

    def wait(self):
        return self

    def cancel(self) -> None:
        pass


def _distill_record(**stages) -> dict:
    return {
        "id": "distill_001",
        "name": "student",
        "status": "pending",
        "created_at": "2026-01-01T00:00:00Z",
        "config": {
            "name": "student",
            "base_model": "base.pt",
            "trainer_id": "trainer",
            "classes": [],
            "source_recording_ids": None,
            "labeling": {
                "n_frames": 1,
                "logit_threshold": 0.5,
                "min_contour_area": 1,
                "val_split": 0.1,
                "background_share": 0.0,
                "sampling": "uniform",
                "model_id": "sam3",
                "model_variant": None,
            },
            "training": {},
            "label_compute": ComputeTarget.cpu().to_dict(),
            "train_compute": ComputeTarget.cpu().to_dict(),
        },
        "stages": {
            "label": {"status": "pending", "dataset_id": None},
            "train": {"status": "pending", "model_id": None},
            **stages,
        },
        "resume": False,
    }


@pytest.fixture
def stages(monkeypatch):
    """Stand-ins for the start forms of labeling and training: each writes down the
    piece it was started for, and returns a job that has ended."""
    started: list[tuple[str, str]] = []

    def label(self, *, grant, code, **_settings):
        started.append(("label", grant.key))
        return _Stage("dataset_001")

    def train(self, *, grant, code, dataset_id, **_settings):
        started.append(("train", grant.key, dataset_id))
        return _Stage("model_001")

    monkeypatch.setattr(Experiment, "_start_label_dataset", label)
    monkeypatch.setattr(Experiment, "_start_train_model", train)
    monkeypatch.setattr("detail.api.experiment.SCHEDULER_TICK_S", 0.01)
    return started


def test_a_distill_runs_label_then_train_each_when_the_queue_gives_its_piece(
    tmp_path, stages
):
    experiment = Experiment.create("study", tmp_path)
    record = _distill_record()
    queue = queue_stand_in.GivesInTurn(
        *(key for key, _recording, _gpus in distill_pieces(record, None, None))
    )

    DistillOrchestrator(
        experiment, "distill_001", record, lambda _p: None, queue=queue
    ).run()

    assert stages == [("label", "label"), ("train", "train", "dataset_001")]
    # Each stage: `started` once its job runs, `finished` once its end is recorded.
    assert queue.kinds() == ["started", "finished", "started", "finished"]
    assert [body["key"] for _kind, body in queue.told] == [
        "label",
        "label",
        "train",
        "train",
    ]
    assert queue.told[0][1]["run_dir"] == "datasets/dataset_001"
    assert queue.told[2][1]["run_dir"] == "models/model_001"
    stored = distill_store.read_run(experiment.dir, "distill_001")
    assert stored["status"] == "complete"
    assert stored["stages"]["train"] == {"status": "complete", "model_id": "model_001"}


def test_a_distill_resumed_with_a_complete_dataset_has_only_a_train_piece(
    tmp_path, stages
):
    experiment = Experiment.create("study", tmp_path)
    record = _distill_record(label={"status": "complete", "dataset_id": "dataset_007"})
    record["resume"] = True
    cuda = ComputeTarget("cuda", [1, 2], None, None)

    pieces = distill_pieces(record, cuda, cuda)
    # The labeled dataset is reused, so labeling is no piece; training wants the GPUs
    # the user named.
    assert pieces == (("train", None, 2),)
    queue = queue_stand_in.GivesInTurn("train")
    DistillOrchestrator(
        experiment, "distill_001", record, lambda _p: None, queue=queue
    ).run()

    assert stages == [("train", "train", "dataset_007")]
    assert queue.kinds() == ["started", "finished"]
    # A fresh run has both, and a resume with only the register stage left keeps one
    # piece that wants no GPU: an entry holds at least one.
    assert distill_pieces(_distill_record(), cuda, None) == (
        ("label", None, 1),
        ("train", None, 0),
    )
    trained = _distill_record(
        label={"status": "complete", "dataset_id": "dataset_007"},
        train={"status": "complete", "model_id": "model_003"},
    )
    assert distill_pieces(trained, cuda, cuda) == (("train", None, 0),)


# --------------------------------------------------------------------------- #
# a distill run that a restart cut off while a stage was active
# --------------------------------------------------------------------------- #
def _cut_off_in(stage: str, **stages) -> dict:
    """The record of a distill run whose coordinator was lost while a stage ran."""
    record = _distill_record(**stages)
    record["status"] = "running"
    assert record["stages"][stage]["status"] == "running"
    return record


def test_a_distill_cut_off_while_labeling_labels_again_as_a_new_dataset(
    tmp_path, stages, monkeypatch
):
    """The labeling's worker went with the restart. The next coordinator says so in
    the job and in the dataset's record, and labels again: a labeling cannot carry on
    in its own folder."""
    experiment = Experiment.create("study", tmp_path)
    run_dir = queue_files.job_run(
        experiment, "dataset", "dataset_001", "running", pid=queue_files.dead_pid()
    )
    record = _cut_off_in(
        "label", label={"status": "running", "dataset_id": "dataset_001"}
    )

    def label_again(self, *, grant, code, **_settings):
        stages.append(("label", grant.key))
        return _Stage("dataset_002")

    monkeypatch.setattr(Experiment, "_start_label_dataset", label_again)
    queue = queue_stand_in.GivesInTurn("label", "train")
    DistillOrchestrator(
        experiment, "distill_001", record, lambda _p: None, queue=queue
    ).run()

    job = queue_files.read_job_json(run_dir)
    assert (job["status"], job["error"]) == ("failed", _CUT_OFF)
    dataset = queue_files.job_record(experiment, "dataset", "dataset_001")
    assert (dataset["status"], dataset["error"]) == ("failed", _CUT_OFF)
    # Nothing was started before the queue gave the piece, and training read the new
    # dataset.
    assert stages == [("label", "label"), ("train", "train", "dataset_002")]
    assert queue.kinds() == ["started", "finished", "started", "finished"]
    stored = distill_store.read_run(experiment.dir, "distill_001")
    assert stored["status"] == "complete"
    assert stored["stages"]["label"] == {
        "status": "complete",
        "dataset_id": "dataset_002",
    }


class _CheckpointTrainer:
    """Finds a checkpoint the way the real trainers do: by its file."""

    def checkpoint_path(self, model_dir):
        last = Path(model_dir) / "last.pt"
        return last if last.is_file() else None


def test_a_distill_cut_off_while_training_resumes_the_same_model(
    tmp_path, stages, monkeypatch
):
    """The training's worker went with the restart. The next coordinator marks the
    model cut off, which makes it one a resume carries on, and resumes it in its own
    folder when the queue gives the piece. The labeled dataset is not made again."""
    monkeypatch.setitem(TRAINERS, "trainer", _CheckpointTrainer)
    experiment = Experiment.create("study", tmp_path)
    run_dir = queue_files.job_run(
        experiment, "model", "model_003", "running", pid=queue_files.dead_pid()
    )
    (run_dir / "last.pt").write_bytes(b"weights")  # an epoch was saved
    record = _cut_off_in(
        "train",
        label={"status": "complete", "dataset_id": "dataset_007"},
        train={"status": "running", "model_id": "model_003"},
    )

    def resume(self, model_id, grant, *, code):
        # What the settling left, read when the training is started again.
        model = queue_files.job_record(experiment, "model", model_id)
        stages.append(("resume", grant.key, model_id, model["status"], model["error"]))
        return _Stage(model_id)

    monkeypatch.setattr(Experiment, "_start_resume_training", resume)
    queue = queue_stand_in.GivesInTurn("train")
    DistillOrchestrator(
        experiment, "distill_001", record, lambda _p: None, queue=queue
    ).run()

    assert stages == [("resume", "train", "model_003", "failed", _CUT_OFF)]
    job = queue_files.read_job_json(run_dir)
    assert (job["status"], job["error"]) == ("failed", _CUT_OFF)
    assert queue.kinds() == ["started", "finished"]
    stored = distill_store.read_run(experiment.dir, "distill_001")
    assert stored["status"] == "complete"
    assert stored["stages"]["train"] == {"status": "complete", "model_id": "model_003"}


def test_a_distill_cut_off_before_its_training_saved_an_epoch_trains_a_new_model(
    tmp_path, stages, monkeypatch
):
    """Cut off before the first saved epoch, the model has nothing to carry on from, and
    a resume of it would be refused: the next coordinator marks it cut off all the same,
    and trains a new model on the dataset already labeled."""
    monkeypatch.setitem(TRAINERS, "trainer", _CheckpointTrainer)
    experiment = Experiment.create("study", tmp_path)
    run_dir = queue_files.job_run(
        experiment, "model", "model_003", "running", pid=queue_files.dead_pid()
    )
    record = _cut_off_in(
        "train",
        label={"status": "complete", "dataset_id": "dataset_007"},
        train={"status": "running", "model_id": "model_003"},
    )

    def resume(self, model_id, grant, *, code):
        raise AssertionError("a model with no checkpoint was resumed")

    monkeypatch.setattr(Experiment, "_start_resume_training", resume)
    queue = queue_stand_in.GivesInTurn("train")
    DistillOrchestrator(
        experiment, "distill_001", record, lambda _p: None, queue=queue
    ).run()

    assert stages == [("train", "train", "dataset_007")]
    job = queue_files.read_job_json(run_dir)
    assert (job["status"], job["error"]) == ("failed", _CUT_OFF)
    assert queue.kinds() == ["started", "finished"]
    stored = distill_store.read_run(experiment.dir, "distill_001")
    assert stored["status"] == "complete"
    assert stored["stages"]["train"] == {"status": "complete", "model_id": "model_001"}


@pytest.mark.parametrize("ended", ["complete", "failed"])
def test_a_stage_that_ended_while_no_coordinator_ran_is_adopted_not_run_again(
    tmp_path, stages, ended
):
    """The training's worker outlived its coordinator and wrote how it ended. The next
    coordinator copies that into the model's record and the run's, tells the queue
    the piece ended, and starts nothing."""
    experiment = Experiment.create("study", tmp_path)
    run_dir = queue_files.job_run(experiment, "model", "model_003", "running")
    queue_files.write_job_json(run_dir, ended, pid=queue_files.dead_pid())
    record = _cut_off_in(
        "train",
        label={"status": "complete", "dataset_id": "dataset_007"},
        train={"status": "running", "model_id": "model_003"},
    )
    queue = queue_stand_in.GivesInTurn("train")
    DistillOrchestrator(
        experiment, "distill_001", record, lambda _p: None, queue=queue
    ).run()

    assert stages == []
    assert queue.told == [
        ("finished", {"key": "train", "status": ended, "error": None})
    ]
    assert queue_files.job_record(experiment, "model", "model_003")["status"] == ended
    stored = distill_store.read_run(experiment.dir, "distill_001")
    assert stored["status"] == ended
    assert stored["stages"]["train"] == {"status": ended, "model_id": "model_003"}
    if ended == "failed":
        assert stored["error"].startswith("training failed")


def test_a_stage_whose_worker_outlived_its_coordinator_is_followed_to_its_end(
    tmp_path, stages
):
    """The training's worker still runs. The next coordinator follows it, and settles
    the stage with how it ends; it is not taken for cut off and started again."""
    experiment = Experiment.create("study", tmp_path)
    run_dir = experiment.dir / "models" / "model_003"
    worker = queue_stand_in.sleeper(tmp_path, str(run_dir))
    try:
        queue_files.job_run(experiment, "model", "model_003", "running", pid=worker.pid)
        record = _cut_off_in(
            "train",
            label={"status": "complete", "dataset_id": "dataset_007"},
            train={"status": "running", "model_id": "model_003"},
        )
        queue = queue_stand_in.GivesInTurn("train")
        ends = threading.Timer(
            0.5, rundir.set_status, args=(run_dir, JobStatus.COMPLETE)
        )
        ends.start()
        try:
            DistillOrchestrator(
                experiment, "distill_001", record, lambda _p: None, queue=queue
            ).run()
        finally:
            ends.join()
    finally:
        queue_stand_in.stop(worker)

    assert stages == []
    assert queue.told == [
        ("finished", {"key": "train", "status": "complete", "error": None})
    ]
    assert queue_files.read_job_json(run_dir)["error"] is None  # never marked cut off
    stored = distill_store.read_run(experiment.dir, "distill_001")
    assert stored["status"] == "complete"
    assert stored["stages"]["train"] == {"status": "complete", "model_id": "model_003"}


# --------------------------------------------------------------------------- #
# a coordinator whose entry is gone from the queue
# --------------------------------------------------------------------------- #
_COULD_NOT_START = "This run's copy of Detail's code is missing. Start the run again."
_OWN_ENTRY = "q_this_run"


class _GoneFromTheQueue:
    """A stand-in for a coordinator's link to the queue whose entry ``queue.json`` no
    longer lists, and for which no cancel was asked."""

    entry_id = _OWN_ENTRY

    def tell(self, kind: str, **body) -> None:
        pass

    def flush(self) -> bool:
        return True

    def drain(self, timeout_s: float = 0.0) -> bool:
        return True

    def pieces(self) -> list[dict]:
        raise NotInQueueError(f"{self.entry_id} is not in the queue")

    def wait_for_change(self, tick_s: float) -> None:
        time.sleep(tick_s)


def _keeps_a_reason(
    experiment: Experiment, step_kind: str, run_id: str, entry_id: str | None
) -> None:
    """``queue.json`` as a scheduler left it that could not start a process for the
    entry ``entry_id`` of that run; with no entry, a queue that keeps nothing."""
    rows = []
    if entry_id is not None:
        rows.append(
            {
                "entry_id": entry_id,
                "experiment_dir": queue_store.experiment_key(experiment.dir),
                "step_kind": step_kind,
                "run_id": run_id,
                "label": step_kind,
                "reason": _COULD_NOT_START,
                "at": "2026-01-01T00:00:00Z",
            }
        )
    queue_files.write_queue([], not_started=rows)


_kept_for = pytest.mark.parametrize(
    ("entry_id", "said"),
    [
        (_OWN_ENTRY, _COULD_NOT_START),
        ("q_an_earlier_attempt", "not in the queue"),
        (None, "not in the queue"),
    ],
    ids=["its own entry", "another entry", "nothing kept"],
)


@_kept_for
def test_a_run_whose_entry_left_the_queue_fails_with_the_reason_kept_for_its_entry(
    tmp_path, monkeypatch, entry_id, said
):
    """The coordinator finds its entry gone, with no cancel asked. Its recordings that
    never started end ``failed``: with the reason the queue kept for this entry, or
    as ``not in the queue`` when it kept none for it."""
    monkeypatch.setattr("detail.api.experiment.SCHEDULER_TICK_S", 0.01)
    experiment = Experiment.create("study", tmp_path)
    experiment.create_recording("recording_001")
    _keeps_a_reason(experiment, "processing", "run_001", entry_id)
    RunOrchestrator(
        experiment,
        "run_001",
        "detection",
        ["recording_001"],
        {},
        lambda _p: None,
        "2026-01-01T00:00:00Z",
        queue=_GoneFromTheQueue(),
    ).run()
    stored = runs_store.read_run(experiment.dir, "run_001")
    assert stored["status"] == "failed"
    assert stored["per_recording"] == {
        "recording_001": {"run_id": None, "status": "failed", "error": said}
    }


@_kept_for
def test_a_distill_whose_entry_left_the_queue_fails_with_the_reason_kept_for_its_entry(
    tmp_path, stages, entry_id, said
):
    experiment = Experiment.create("study", tmp_path)
    _keeps_a_reason(experiment, "distill", "distill_001", entry_id)
    DistillOrchestrator(
        experiment,
        "distill_001",
        _distill_record(),
        lambda _p: None,
        queue=_GoneFromTheQueue(),
    ).run()
    assert stages == []  # nothing was started
    stored = distill_store.read_run(experiment.dir, "distill_001")
    assert stored["status"] == "failed"
    assert stored["error"] == said


def _the_queue_drops_the_entry_and(monkeypatch, coordinator_ends) -> list[str]:
    """Stand in for the scheduler's answer to a ``cancel``: the entry has left the
    queue, and the run's coordinator sees that and ends before the caller, which waits
    for that answer, goes on. Returns the ids of the entries it was told of."""
    told = []

    def tell(entry_id, **_kwargs) -> bool:
        told.append(entry_id)
        coordinator_ends()
        return True

    monkeypatch.setattr(queue_store, "tell_cancel", tell)
    return told


def test_a_run_whose_coordinator_sees_its_entry_gone_during_a_cancel_ends_cancelled(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("detail.api.experiment.SCHEDULER_TICK_S", 0.01)
    experiment = Experiment.create("study", tmp_path)
    experiment.create_recording("recording_001")
    queue_files.processing_run(experiment, "run_001", ("recording_001",))
    entry = queue_stand_in.run_entry(experiment.dir, run_id="run_001")
    queue_files.write_queue([queue_files.listed(entry)])
    coordinator = RunOrchestrator(
        experiment,
        "run_001",
        "tracking",
        ["recording_001"],
        {},
        lambda _p: None,
        "2026-01-01T00:00:00Z",
        queue=_GoneFromTheQueue(),
    )
    told = _the_queue_drops_the_entry_and(monkeypatch, coordinator.run)

    experiment.cancel_run("run_001")

    assert told == [entry["id"]]
    stored = runs_store.read_run(experiment.dir, "run_001")
    assert stored["status"] == "cancelled"
    assert stored["per_recording"] == {
        "recording_001": {
            "run_id": None,
            "status": "cancelled",
            "error": "not run: the run was cancelled first",
        }
    }


def test_a_distill_whose_coordinator_sees_its_entry_gone_during_a_cancel_ends_cancelled(
    tmp_path, stages, monkeypatch
):
    experiment = Experiment.create("study", tmp_path)
    record = _distill_record()
    distill_store.write_run(experiment.dir, "distill_001", record)
    entry = queue_stand_in.run_entry(
        experiment.dir,
        run_id="distill_001",
        entry_kind="distill",
        module_id="distill",
        pieces=(("label", None, 0), ("train", None, 0)),
    )
    queue_files.write_queue([queue_files.listed(entry)])
    coordinator = DistillOrchestrator(
        experiment,
        "distill_001",
        record,
        lambda _p: None,
        queue=_GoneFromTheQueue(),
    )
    told = _the_queue_drops_the_entry_and(monkeypatch, coordinator.run)

    experiment.cancel_distill("distill_001")

    assert told == [entry["id"]] and stages == []
    stored = distill_store.read_run(experiment.dir, "distill_001")
    assert (stored["status"], stored.get("error")) == ("cancelled", None)


# --------------------------------------------------------------------------- #
# a piece is taken when the queue's file says so, not at the coordinator's next tick
# --------------------------------------------------------------------------- #
#: A tick so far off that nothing a test waits for can have come from one.
_NO_TICK_S = 30.0
#: How long a test gives what must happen within a few looks. Far below _NO_TICK_S.
_AT_ONCE_S = 5.0


def _queue_says(**pieces: dict) -> None:
    """The scheduler writes ``queue.json`` again, with its own writer (a new file,
    moved into place): each named piece of the one entry gets these members."""
    queue = queue_store.read_queue()
    (entry,) = queue["entries"]
    for piece in entry["steps"][0]["pieces"]:
        piece.update(pieces.get(piece["key"], {}))
    path = queue_store.queue_dir() / queue_store.QUEUE_FILENAME
    scheduler.write_queue_file(path, queue)


def _given(at: int) -> dict:
    return {"state": "starting", "granted_at": f"2026-01-01T00:00:{at:02d}Z"}


_DONE = {"state": "done", "status": "complete"}


def _told_the_queue() -> list[tuple[str, str | None]]:
    """What the coordinator has sent, in order: ``(kind, key)``."""
    requests = [queue_store.read_request(path) for path in queue_store.request_paths()]
    return [(request["kind"], request["body"].get("key")) for request in requests]


class _Linked:
    """An orchestrator's ``run`` on a thread of the test's, with the real link to a
    queue file the test writes. No scheduler is started for what the link sends."""

    def __init__(self, monkeypatch, entry: dict) -> None:
        monkeypatch.setattr(queue_store, "ensure_scheduler", lambda code=None: None)
        monkeypatch.setattr("detail.api.experiment.SCHEDULER_TICK_S", _NO_TICK_S)
        queue_files.write_queue([queue_files.listed(entry)])
        self.link = QueueLink(entry["id"], 1)
        self.reads = 0
        self._pieces = self.link.pieces
        self.link.pieces = self._counted
        self._thread: threading.Thread | None = None

    def _counted(self) -> list[dict] | None:
        found = self._pieces()
        self.reads += 1
        return found

    def run(self, orchestrator) -> None:
        self._thread = threading.Thread(target=orchestrator.run, daemon=True)
        self._thread.start()
        # It has read the queue, found nothing given, and is in its wait.
        code_stand_in.until(lambda: self.reads, "the coordinator's first read")

    def ended(self) -> bool:
        self._thread.join(_AT_ONCE_S)
        return not self._thread.is_alive()

    def cut_loose(self) -> None:
        """Whatever the thread still does once the test is over reaches no queue
        folder: it finds its entry gone, and ends."""
        gone = _GoneFromTheQueue()
        self.link.pieces = gone.pieces
        self.link.tell = gone.tell
        self.link.flush = gone.flush
        self.link.drain = gone.drain


def test_a_recording_given_between_two_reads_is_started_within_a_few_looks(
    tmp_path, monkeypatch
):
    """The coordinator's next read by the clock is thirty seconds off. The scheduler
    gives the recording its slot right after a read: the coordinator sees that the
    file was written again and starts the recording. Its end reaches it the same way."""
    experiment = Experiment.create("p", tmp_path)
    experiment.create_recording("recording_000")
    entry = queue_stand_in.run_entry(experiment.dir, ("recording_000",), gpus_wanted=0)
    started = threading.Event()

    def start(self, module_id, config, grant, *, code):
        started.set()
        return _Job("det_01")

    monkeypatch.setattr(Recording, "_start", start)
    linked = _Linked(monkeypatch, entry)
    orchestrator = RunOrchestrator(
        experiment,
        "run_001",
        "detection",
        ["recording_000"],
        {},
        lambda _progress: None,
        "2026-01-01T00:00:00Z",
        queue=linked.link,
    )
    try:
        linked.run(orchestrator)
        assert not started.is_set()
        _queue_says(recording_000=_given(1))
        assert started.wait(_AT_ONCE_S), "the recording waited for the next tick"
        code_stand_in.until(
            lambda: _told_the_queue() == [("finished", "recording_000")]
            and not orchestrator._working(),
            "the recording's end",
        )
        _queue_says(recording_000=_DONE)
        assert linked.ended(), "the run's end waited for the next tick"
    finally:
        linked.cut_loose()
    record = runs_store.read_run(experiment.dir, "run_001")
    assert record["per_recording"]["recording_000"]["status"] == "complete"


def test_a_distill_stage_given_between_two_reads_is_started_within_a_few_looks(
    tmp_path, stages, monkeypatch
):
    experiment = Experiment.create("study", tmp_path)
    record = _distill_record()
    entry = queue_stand_in.run_entry(
        experiment.dir,
        entry_kind="distill",
        run_id="distill_001",
        module_id="distill",
        pieces=distill_pieces(record, None, None),
    )
    linked = _Linked(monkeypatch, entry)
    orchestrator = DistillOrchestrator(
        experiment, "distill_001", record, lambda _p: None, queue=linked.link
    )
    try:
        linked.run(orchestrator)
        assert stages == []
        _queue_says(label=_given(1))
        code_stand_in.until(
            lambda: stages == [("label", "label")], "the label stage", _AT_ONCE_S
        )
        code_stand_in.until(
            lambda: ("finished", "label") in _told_the_queue(), "the label stage's end"
        )
        _queue_says(label=_DONE, train=_given(2))
        code_stand_in.until(lambda: len(stages) == 2, "the train stage", _AT_ONCE_S)
        assert linked.ended()
    finally:
        linked.cut_loose()
    assert stages[1] == ("train", "train", "dataset_001")
    assert distill_store.read_run(experiment.dir, "distill_001")["status"] == "complete"


def test_the_wait_between_two_reads_ends_once_the_queue_file_is_written_again(
    tmp_path, monkeypatch
):
    """``QueueLink.wait_for_change`` by itself: the whole tick when nothing was
    written; a few looks when the file was written during the wait, or since the last
    read; and the whole tick again once that was read."""
    experiment = Experiment.create("p", tmp_path)
    entry = queue_stand_in.run_entry(experiment.dir, ("recording_000",), gpus_wanted=0)
    queue_files.write_queue([queue_files.listed(entry)])
    link = QueueLink(entry["id"], 1)

    def waited(tick_s: float) -> float:
        began = time.monotonic()
        link.wait_for_change(tick_s)
        return time.monotonic() - began

    assert [piece["state"] for piece in link.pieces()] == ["waiting"]
    assert waited(0.2) >= 0.2
    writes = threading.Timer(0.05, lambda: _queue_says(recording_000=_given(1)))
    writes.start()
    try:
        assert waited(_NO_TICK_S) < _AT_ONCE_S
    finally:
        writes.join(queue_stand_in.WAIT_S)
    # Not read yet: the next wait ends at its first look too.
    assert waited(_NO_TICK_S) < _AT_ONCE_S
    assert [piece["state"] for piece in link.pieces()] == ["starting"]
    assert waited(0.2) >= 0.2
    # A file that is gone is a change as well, and is read at once: once.
    atomic.unlink(queue_store.queue_dir() / queue_store.QUEUE_FILENAME)
    assert waited(_NO_TICK_S) < _AT_ONCE_S
    assert link.pieces() is None
    assert waited(0.2) >= 0.2


def test_a_wait_that_a_write_ended_does_not_put_the_next_read_by_the_clock_off(
    monkeypatch,
):
    """What the coordinator's loop does by the clock keeps its pace: a stand-in clock
    that only the waits move, and a queue file written again at the times given. Each
    wait ends at a write, or when the read by the clock was already due."""
    now_ms = [100_000]
    writes = {100_200, 100_260}

    def sleep(seconds: float) -> None:
        now_ms[0] += max(1, round(seconds * 1000))

    patch_module_time(
        monkeypatch, queue_link, monotonic=lambda: now_ms[0] / 1000, sleep=sleep
    )
    monkeypatch.setattr(
        queue_store,
        "queue_file_stamp",
        lambda path: (now_ms[0], 1, 1) if now_ms[0] in writes else None,
    )
    link = QueueLink("q3f9a1c", 1)
    link._queue_file = "queue.json"  # as after its first read, of no file
    ended = []
    for _ in range(4):
        link.wait_for_change(0.5)
        ended.append(now_ms[0])
    assert ended == [100_200, 100_260, 100_500, 101_000]


def test_a_recording_whose_worker_outlived_its_coordinator_is_followed(
    scene, monkeypatch
):
    """The scheduler and the coordinator are lost while recording_000 runs. GPU 1 comes free, so the next
    coordinator is started while that worker still runs: it must follow it, not fail it and run it again.
    """
    reading = gpu_readings.use(
        monkeypatch,
        scene.tmp_path,
        gpu_readings.gpu(0),
        gpu_readings.gpu(1, used=20 * 1024**3),
    )
    scene.hold("recording_000")
    run_id = scene.run(0, 1)
    entry_id = scene.entry_id(run_id)
    first = scene.started("recording_000")
    queue_stand_in.wait_queue(
        lambda q: queue_stand_in.piece_of(q, entry_id, "recording_000")["state"]
        == "running",
        "started",
    )
    _kill(_scheduler_pid(), runs_store.read_coordinator_pid(scene.dir, run_id))
    gpu_readings.write(reading, gpu_readings.gpu(0), gpu_readings.gpu(1))
    queue_store.wake()
    second = scene.started("recording_001")
    assert local.pid_alive(first["pid"]) and second["gpus"] == "1"
    code_stand_in.until(
        lambda: scene.job("recording_001", second["run_id"])["status"] == "complete",
        "the other",
    )
    assert scene.job("recording_000", first["run_id"])["status"] == "running"
    scene.let_go("recording_000")
    record = scene.ended(run_id)
    assert record["status"] == "complete", record
    assert scene.recorded("recording_000") == [(first["run_id"], "complete")]
    assert len(scene.told("recording_000")) == 1


def test_a_request_that_could_not_be_written_is_sent_again_in_order(monkeypatch):
    """A full disk while a recording ends: a lost ``finished`` leaves its run waiting for
    good."""
    sent, refusals = [], [OSError("full"), OSError("full")]

    def send(kind, body):
        if refusals:
            raise refusals.pop()
        sent.append((kind, body["key"]))

    monkeypatch.setattr(queue_store, "send_request", send)
    link = QueueLink("q000001", 1)
    link.tell("started", key="a")
    link.tell("finished", key="a")
    assert sent == []
    assert link.flush() and sent == [("started", "a"), ("finished", "a")]
