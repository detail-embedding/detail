"""The one-recording commands under the job queue, through real processes
(``DESIGN_PLAN.md`` §15 *The job queue in the API, the CLI and the app*, the table of
changes to commands that exist).

**The class: a command that follows a run it believes has started.** ``detection run``
used to start its recording's worker itself, print ``submitted detection: det_04`` and
draw the bar. Its run is now a ``run_NNN`` that waits in the queue. A command that went on
as before would print ``submitted detection: None``, show an empty line for as long as
the run waits, and on Ctrl-C cancel ``None``: it would leave the run in the queue to
start later, with nobody watching. So the command prints the queued line with the run's
``run_NNN``, the queue's waiting text whenever it changes, ``started: <id>`` once the
recording has its own run, then the bar and the last status line as before. Ctrl-C
cancels the run by its ``run_NNN`` whether it waits or runs, and ``--no-wait`` returns
once the run is queued.

**What is real and what stands in.** The command is run as a user runs it, in a process
of its own, against a real scheduler, a real coordinator and a real worker. Two things
stand in, both inside the command's process:

- *The stage.* The real detection stage needs a model and a video. Every launch the
  command makes is turned into a launch of the stand-in stage of
  ``tests/executor/test_coordinator_queue.py``, on stand-in GPU 0, where
  ``Experiment.run_processing`` is called. The command, its options,
  ``Recording.run_detection`` and ``Recording.run`` are the real ones.
- *Ctrl-C.* A ``KeyboardInterrupt`` raised in the command's main thread the next time
  it sleeps after the test asks for it: in the driver, which is where a terminal's
  interrupt lands while a command follows a run. A signal would not do on Windows, where
  a process in its own group gets no Ctrl-C.

The handle's half of this row is ``tests/api/test_recording_run_queued.py``; the drivers
and the flag on each of the eight commands, without processes, are
``tests/test_cli_progress.py``.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from detail.core import child_python
from detail.executor import local
from detail.storage import queue_store
from detail.storage import recording as recording_store
from detail.storage import runs as runs_store
from tests import code_stand_in
from tests import gpu_readings
from tests import queue_stand_in
from tests.executor.test_coordinator_queue import _paused
from tests.executor.test_coordinator_queue import _resumed
from tests.executor.test_coordinator_queue import scene  # noqa: F401 — the fixture

_RECORDING = "recording_000"
_OTHER = "recording_001"

#: argv: the signals folder, the command's arguments (JSON). Runs one ``detail`` command
#: with the two stand-ins of this file's docstring.
_COMMAND = """
import json
import os
import sys
import threading
import time
from pathlib import Path

import detail.cli as cli
from detail.api.experiment import Experiment
from detail.core.dataclasses import ComputeTarget

signals, arguments = Path(sys.argv[1]), json.loads(sys.argv[2])

launch = Experiment.run_processing


def launch_the_stand_in(self, module_id, recording_ids, config, progress=None):
    compute = ComputeTarget("cuda", [0], None, None)
    return launch(
        self, "queue_probe", recording_ids, {"compute": compute}, progress=progress
    )


Experiment.run_processing = launch_the_stand_in

sleep = time.sleep


def sleep_or_be_interrupted(seconds):
    asked = signals / "interrupt"
    if threading.current_thread() is threading.main_thread() and asked.exists():
        os.replace(asked, signals / "interrupted")  # once
        raise KeyboardInterrupt
    sleep(seconds)


time.sleep = sleep_or_be_interrupted

cli.main(arguments)
"""


class _Command:
    """One ``detail`` command running in its own process, and what it has printed."""

    def __init__(self, proc: subprocess.Popen, out: Path, err: Path, signals: Path):
        self.proc = proc
        self._out = out
        self._err = err
        self._signals = signals

    def out(self) -> list[str]:
        """The lines on standard output so far."""
        return self._out.read_text(encoding="utf-8-sig", errors="replace").splitlines()

    def err(self) -> str:
        """Standard error so far: the waiting text, the bar, the interrupt's line."""
        return self._err.read_text(encoding="utf-8-sig", errors="replace")

    def printed(self, line: str) -> None:
        """Wait until the command has printed ``line`` on standard output."""
        code_stand_in.until(lambda: line in self.out(), f"the command to print {line}")

    def said(self, text: str) -> None:
        """Wait until ``text`` is on the command's standard error."""
        code_stand_in.until(lambda: text in self.err(), f"the command to say {text}")

    def interrupt(self) -> None:
        """Ctrl-C: the command's main thread gets it the next time it sleeps."""
        (self._signals / "interrupt").write_text("", encoding="utf-8")
        code_stand_in.until(
            (self._signals / "interrupted").exists, "the command to be interrupted"
        )

    def ended(self) -> int:
        """Wait for the command to end; its exit status."""
        try:
            return self.proc.wait(timeout=code_stand_in.WAIT_S)
        except subprocess.TimeoutExpired:
            raise AssertionError(
                f"the command did not end:\\n{self.out()}\\n{self.err()}"
            ) from None


@pytest.fixture
def command(scene, monkeypatch):  # noqa: F811 — the fixture's value
    """Start a ``detail`` command on the scene's experiment, on a computer with one
    stand-in GPU; a command the test leaves running is stopped."""
    gpu_readings.use(monkeypatch, scene.tmp_path, gpu_readings.gpu(0))
    started: list[subprocess.Popen] = []

    def start(*arguments: str) -> _Command:
        number = len(started) + 1
        out = scene.tmp_path / f"command_{number}.out"
        err = scene.tmp_path / f"command_{number}.err"
        argv = [*arguments, "--experiment", str(scene.dir)]
        with open(out, "wb") as out_file, open(err, "wb") as err_file:
            proc = subprocess.Popen(
                [
                    child_python.interpreter(),
                    "-P",
                    "-c",
                    _COMMAND,
                    str(scene.signals),
                    json.dumps(argv),
                ],
                # What it prints is read as UTF-8 here; a Windows process writes its
                # code page to a file unless it is told otherwise.
                env={
                    **scene._env(),
                    "PYTHONUNBUFFERED": "1",
                    "PYTHONIOENCODING": "utf-8",
                },
                stdout=out_file,
                stderr=err_file,
                **local.new_process_group_kwargs(),
            )
        started.append(proc)
        return _Command(proc, out, err, scene.signals)

    yield start
    for proc in started:
        if proc.poll() is None:
            local._kill_tree(proc.pid, force=True)
        proc.wait(timeout=code_stand_in.WAIT_S)


_DETECTION_RUN = ("detection", "run", "--recording", _RECORDING, "--model", "any")


def _waiting_text(scene, run_id: str) -> str | None:  # noqa: F811
    """Why the queue says the run waits, now."""
    entry = queue_store.find_entry(scene.dir, "processing", run_id)
    waiting_for = None if entry is None else entry.get("waiting_for")
    return None if waiting_for is None else waiting_for["text"]


def _name(scene, recording_id: str) -> str:  # noqa: F811
    recording_dir = scene.dir / "recordings" / recording_id
    return recording_store.read_recording(recording_dir)["name"]


def test_detection_run_prints_the_queued_line_the_waiting_text_then_follows_the_run(
    scene, command  # noqa: F811
):
    # Another run has the one GPU, and the queue is paused: the command's run waits for
    # one reason, then for another, then starts.
    scene.hold(_OTHER)
    scene.run(0, recordings=[_OTHER])
    scene.started(_OTHER)
    _paused()

    detection = command(*_DETECTION_RUN)
    queued = f"queued detection for {_name(scene, _RECORDING)}: run_002"
    detection.printed(queued)
    detection.said("  detection: waiting: the queue is paused\n")
    assert scene.record("run_002")["status"] == "pending"
    assert detection.out() == [queued]  # no id of its own yet, and none is printed

    _resumed()
    queue_stand_in.wait_queue(
        lambda queue: not queue["paused"] and _waiting_text(scene, "run_002"),
        "the queue to say why the run waits now",
    )
    for_the_gpu = _waiting_text(scene, "run_002")
    assert for_the_gpu not in (None, "waiting: the queue is paused")
    detection.said(f"  detection: {for_the_gpu}\n")
    assert scene.told(_RECORDING) == []  # still nothing of it has started

    scene.let_go(_OTHER)
    assert detection.ended() == 0, detection.err()
    [worker] = scene.told(_RECORDING)
    stage_run_id = worker["run_id"]
    assert detection.out() == [
        queued,
        f"started: {stage_run_id}",
        f"detection: {stage_run_id} (status=complete)",
    ]
    # Each text once, in the order the queue said them, above the bar.
    waited = [
        line
        for line in detection.err().splitlines()
        if line.startswith("  detection: ")
    ]
    assert waited == [
        "  detection: waiting: the queue is paused",
        f"  detection: {for_the_gpu}",
    ]
    assert scene.recorded(_RECORDING) == [(stage_run_id, "complete")]


def test_no_wait_returns_0_with_the_run_still_queued(scene, command):  # noqa: F811
    _paused()
    detection = command(*_DETECTION_RUN, "--no-wait")
    assert detection.ended() == 0, detection.err()
    assert detection.out() == [
        f"queued detection for {_name(scene, _RECORDING)}: run_001"
    ]
    assert "waiting" not in detection.err()  # it did not stay to say why
    # The run is the queue's now: pending, listed, added by a command, nothing started.
    assert scene.record("run_001")["status"] == "pending"
    [entry] = queue_store.read_queue()["entries"]
    assert (entry["added_from"], entry["steps"][0]["run_id"]) == ("cli", "run_001")
    assert scene.told(_RECORDING) == []

    # It waits and runs without the command.
    _resumed()
    assert scene.ended("run_001")["status"] == "complete"
    [worker] = scene.told(_RECORDING)
    assert scene.recorded(_RECORDING) == [(worker["run_id"], "complete")]


def test_ctrl_c_cancels_a_run_that_still_waits_and_it_never_starts(
    scene, command  # noqa: F811
):
    _paused()
    detection = command(*_DETECTION_RUN)
    detection.said("  detection: waiting: the queue is paused\n")

    detection.interrupt()
    assert detection.ended() == 1  # an abort, as for a cancelled run before the queue
    # Today's line, naming the run by its `run_NNN`: it has no other id yet.
    assert "detection: interrupted — cancelling run 'run_001'…" in detection.err()
    record = scene.record("run_001")
    assert record["status"] == "cancelled"
    assert record["per_recording"] == {
        _RECORDING: {
            "run_id": None,
            "status": "cancelled",
            "error": "not run: the run was cancelled first",
        }
    }
    assert runs_store.cancel_requested(scene.dir, "run_001")
    queue_stand_in.wait_queue(
        lambda queue: not queue["entries"], "the cancelled run's entry to leave"
    )

    # With the queue no longer paused, nothing of the cancelled run starts.
    _resumed()
    queue_stand_in.wait_queue(
        lambda queue: not queue["paused"], "the queue to run again"
    )
    assert scene.told(_RECORDING) == []
    assert scene.recorded(_RECORDING) == []
    assert scene.record("run_001")["status"] == "cancelled"
    assert detection.out() == [
        f"queued detection for {_name(scene, _RECORDING)}: run_001"
    ]


def test_ctrl_c_cancels_a_run_that_has_started(scene, command):  # noqa: F811
    scene.hold(_RECORDING)
    detection = command(*_DETECTION_RUN)
    worker = scene.started(_RECORDING)
    detection.printed(f"started: {worker['run_id']}")

    detection.interrupt()
    assert detection.ended() == 1
    # Still by its `run_NNN`: that is the run the cancel is of.
    assert "detection: interrupted — cancelling run 'run_001'…" in detection.err()
    assert scene.ended("run_001")["status"] == "cancelled"
    assert scene.job(_RECORDING, worker["run_id"])["status"] == "cancelled"
    code_stand_in.until(
        lambda: not local.pid_alive(worker["pid"]), "the cancelled worker to end"
    )
    assert scene.recorded(_RECORDING) == [(worker["run_id"], "cancelled")]


def test_process_detection_still_detaches_on_ctrl_c(scene, command):  # noqa: F811
    scene.hold(_RECORDING)
    process = command("process", "detection", "--recording", _RECORDING, "--model", "m")
    process.printed("queued processing run: run_001")
    worker = scene.started(_RECORDING)

    process.interrupt()
    # The command lets go, and the run goes on without it.
    process.ended()
    assert "Aborted!" not in process.err()
    assert (
        "detection: detached — run 'run_001' continues in the background"
        in process.err()
    )
    assert "cancelling" not in process.err()
    assert scene.record("run_001")["status"] == "running"
    assert local.pid_alive(worker["pid"])
    assert not runs_store.cancel_requested(scene.dir, "run_001")

    scene.let_go(_RECORDING)
    assert scene.ended("run_001")["status"] == "complete"
    assert scene.recorded(_RECORDING) == [(worker["run_id"], "complete")]
