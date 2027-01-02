"""One recording's run goes through the job queue like every other run (``DESIGN_PLAN.md``
§6 *One-recording runs*; the handle is §15's ``RecordingRun``).

**The class: a launch that starts its own worker.** ``Recording.run`` used to check one
recording and start that recording's worker at once, with no run record. Under the queue
that would be a run the queue knows nothing of, on a GPU the queue may have given to
another run. So it is ``Experiment.run_processing`` over one recording: a ``run_NNN``
written ``pending``, one ``add``, and nothing started until the scheduler gives the
recording something. What changes for a script is the handle: its ``id`` is ``None``
until the recording has started.

The launch is made by a launcher process that keeps its handle and writes down what the
handle says at each step, since the handle is the thing under test. The stand-in module
and the scene are those of ``tests/executor/test_coordinator_queue.py``. The command
line's half of this row (``detection run``, ``--no-wait``, Ctrl-C) is tested with the
commands.
"""

from __future__ import annotations

import subprocess

import pytest

from detail.api.recording import RecordingRun
from detail.core import atomic
from detail.core import child_python
from detail.executor import local
from detail.storage import queue_store
from detail.storage import runs as runs_store
from tests import code_stand_in
from tests import gpu_readings
from tests import queue_files
from tests import queue_stand_in
from tests.file_handles import read_refused
from tests.executor.test_coordinator_queue import _kill
from tests.executor.test_coordinator_queue import _paused
from tests.executor.test_coordinator_queue import _resumed
from tests.executor.test_coordinator_queue import _scheduler_pid
from tests.executor.test_coordinator_queue import scene  # noqa: F401 — the fixture

_RECORDING = "recording_000"

#: argv: the experiment's folder, the signals folder. Runs one recording through
#: ``Recording.run`` and writes down what its handle says: at once, while the run waits;
#: and after ``wait()``.
_LAUNCHER = """
import json
import os
import sys
from pathlib import Path

from detail.api.experiment import Experiment
from detail.core.dataclasses import ComputeTarget

root, signals = Path(sys.argv[1]), Path(sys.argv[2])


def say(name, value):
    part = signals / (name + ".part")
    part.write_text(json.dumps(value), encoding="utf-8")
    os.replace(part, signals / name)


def said(run):
    return {
        "type": type(run).__name__,
        "processing_run_id": run.processing_run_id,
        "id": run.id,
        "status": run.status,
        "error": run.error,
        "waiting": run.waiting,
        "owns_worker": run.owns_worker,
    }


experiment = Experiment.open(root)
recording = experiment.get_recording("recording_000")
run = recording.run("queue_probe", {"compute": ComputeTarget("cuda", [0], None, None)})
say("launched.json", said(run))
events = sum(1 for _ in run.progress())
returned = run.wait()
say("ended.json", {**said(run), "returned_itself": returned is run})
experiment.close()
"""


def _said(scene, name: str) -> dict:  # noqa: F811 — the fixture's value
    path = scene.signals / name
    code_stand_in.until(path.exists, f"the launcher to write {name}")
    return code_stand_in.read_json(path)


@pytest.fixture
def launcher(scene, monkeypatch):  # noqa: F811
    """Start the launcher, which launches at once; the test stops it if it is left."""
    gpu_readings.use(monkeypatch, scene.tmp_path, gpu_readings.gpu(0))
    started: list[subprocess.Popen] = []

    def start() -> subprocess.Popen:
        with open(scene.tmp_path / "launcher.log", "wb") as log:
            proc = subprocess.Popen(
                [
                    child_python.interpreter(),
                    "-P",
                    "-c",
                    _LAUNCHER,
                    str(scene.dir),
                    str(scene.signals),
                ],
                env=scene._env(),
                stdout=log,
                stderr=subprocess.STDOUT,
                **local.new_process_group_kwargs(),
            )
        started.append(proc)
        return proc

    yield start
    for proc in started:
        if proc.poll() is None:
            local._kill_tree(proc.pid, force=True)
        proc.wait(timeout=code_stand_in.WAIT_S)


def test_one_recordings_run_waits_in_the_queue_and_its_id_comes_when_it_starts(
    scene, launcher  # noqa: F811
):
    _paused()
    proc = launcher()

    # It returned at once, with the run queued: a `run_NNN`, pending, and no id yet.
    at_once = _said(scene, "launched.json")
    assert at_once == {
        "type": "RecordingRun",
        "processing_run_id": "run_001",
        "id": None,
        "status": "pending",
        "error": None,
        "waiting": "waiting: the queue is paused",
        "owns_worker": True,
    }
    record = scene.record("run_001")
    assert (record["status"], record["recording_ids"], record["per_recording"]) == (
        "pending",
        [_RECORDING],
        {},
    )
    # One `add`, of a run with one piece, and nothing started.
    [entry] = queue_store.read_queue()["entries"]
    [step] = entry["steps"]
    assert (entry["kind"], step["kind"], step["run_id"]) == (
        "run",
        "processing",
        "run_001",
    )
    assert [piece["key"] for piece in step["pieces"]] == [_RECORDING]
    assert scene.told(_RECORDING) == []
    # A second handle on the same run, in another process, says the same.
    other = RecordingRun(scene.dir, _RECORDING, "run_001")
    assert (other.id, other.status, other.waiting) == (
        None,
        "pending",
        "waiting: the queue is paused",
    )

    _resumed()
    assert proc.wait(timeout=code_stand_in.WAIT_S) == 0, (
        scene.tmp_path / "launcher.log"
    ).read_text(encoding="utf-8-sig", errors="replace")
    ended = _said(scene, "ended.json")
    [worker] = scene.told(_RECORDING)
    # `wait()` waited through the queue, and the id is the recording's own run id.
    assert ended == {
        "type": "RecordingRun",
        "processing_run_id": "run_001",
        "id": worker["run_id"],
        "status": "complete",
        "error": None,
        "waiting": None,
        "owns_worker": True,
        "returned_itself": True,
    }
    assert other.id == worker["run_id"] and other.waiting is None
    # The run's coordinator, not the handle, copied the status into recording.yaml.
    assert scene.recorded(_RECORDING) == [(worker["run_id"], "complete")]


def test_a_cancel_no_scheduler_answers_still_cancels_and_nothing_starts_later(
    scene, launcher, monkeypatch  # noqa: F811
):
    _paused()
    launcher()
    _said(scene, "launched.json")
    run = RecordingRun(scene.dir, _RECORDING, "run_001")
    folder = queue_store.queue_dir()

    _kill(_scheduler_pid())
    # No scheduler answers the cancel, and none can start while this lock is taken.
    monkeypatch.setattr(queue_store, "ANSWER_WAIT_S", 0.5)
    with atomic.file_lock(folder / queue_store.SCHEDULER_LOCK_FILENAME):
        run.cancel()
        # The record is cancelled all the same, and stays, as after any cancel.
        record = scene.record("run_001")
        assert record["status"] == "cancelled"
        assert record["per_recording"] == {
            _RECORDING: {
                "run_id": None,
                "status": "cancelled",
                "error": "not run: the run was cancelled first",
            }
        }
        assert (run.status, run.id, run.error) == (
            "cancelled",
            None,
            "not run: the run was cancelled first",
        )
        assert runs_store.cancel_requested(scene.dir, "run_001")

    # A scheduler starts again, with the queue no longer paused: nothing of the
    # cancelled run is started, and its entry leaves the queue.
    queue_store.ask("resume_queue")
    queue_stand_in.wait_queue(
        lambda queue: not queue["entries"], "the cancelled run's entry to leave"
    )
    assert scene.told(_RECORDING) == []
    assert scene.recorded(_RECORDING) == []
    assert scene.record("run_001")["status"] == "cancelled"


def test_a_queue_file_that_cannot_be_read_says_nothing_of_why_the_run_waits(tmp_path):
    """``waiting`` is asked while a run is polled, and a file that cannot be read this
    time is no reason to end the poll: the handle answers ``None``, as every other
    handle does (``detail.api.queue.waiting_text``)."""
    run = RecordingRun(tmp_path / "study", _RECORDING, "run_001")
    assert run.waiting is None  # no queue file: nothing lists the run
    queue_files.spoil_queue()
    assert run.waiting is None
    with read_refused(queue_files.write_queue([])):  # another program has it open
        assert run.waiting is None
