"""A run started before an update finishes on its old code (``DESIGN_PLAN.md`` §6 *A run
keeps its code*).

**What an update is here.** A stand-in checkout: the real ``detail`` package copied into a
temporary folder, plus one module, ``detail/_update_probe.py``, holding ``VALUE = "old"``.
A launcher process imports Detail from that folder, as an app or a script does from its
checkout, and starts a processing run over two recordings. The update is the test
rewriting the probe to ``VALUE = "new"`` while the run goes. The real package is never
changed: that would change the code the suite is running.

**What the run does.** Each launch adds its run to the job queue, and the queue starts
it. A run names one of the computer's two stand-in GPUs, and the queue gives a GPU to one
recording at a time, so a run's recordings run one after the other, while two runs on two
GPUs run side by side. Each worker waits at a gate, then imports
``detail._update_probe`` for the first time and writes ``VALUE`` into its run folder. The
first worker is waiting when the update lands, so its import is a late one, read from
disk after the update. The second worker does not exist yet: it is started after the
update. Without a copy both would read ``"new"``. The second launcher's run is over two
other recordings: a second run of one stage on a recording would wait for the first.

**One scenario, read by every test.** The steps depend on each other (the run must be
going when the update lands, and both runs must be going when the copies are counted), so
they run once, in a module-scoped fixture that writes down what it saw:

1. the first launcher starts its run; its first worker reaches the gate;
2. the probe is rewritten;
3. the first launcher, still running, tries a second launch;
4. a second launcher is started and its first worker reaches the gate;
5. the gate opens and both runs finish;
6. once their processes are gone, the queue's scheduler among them, one sweep.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
from pathlib import Path

import pytest

from detail.api._runner_modules import EXTRA_RUNNER_MODULES_ENV
from detail.core import atomic
from detail.core import child_python
from detail.core import codefiles
from detail.executor import local
from detail.storage import code_copies
from detail.storage import experiment as experiment_store
from detail.storage import runs as runs_store
from tests import code_stand_in
from tests import gpu_readings

#: Hang detector for one step of the scenario: a launcher, a coordinator and a worker
#: start one after another before a worker reaches the gate.
_TIMEOUT_S = 60.0

_RECORDINGS = ["recording_000", "recording_001"]
#: The second launcher's recordings, and the first of them.
_SECOND_RECORDINGS = ["recording_002", "recording_003"]

#: A processing module whose runner waits at a gate, then makes a late import. Only
#: ``DETAIL_EXTRA_RUNNER_MODULES`` names it.
_MODULE = """
import os
import time
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path

from detail.executor.runners import ProcessingModule
from detail.executor.runners import register_processing_module
from detail.storage import experiment as experiment_store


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
class UpdateProbe(ProcessingModule):
    module_id = "update_probe"
    id_prefix = "probe"
    runs_key = "detection_runs"  # a list recording.yaml knows; nothing else is borrowed
    upstream = None
    job_class = ProbeJob
    progress_counts_frames = False
    resumes = False

    def validate(self, recording_dir, recording_data, config):
        return config

    def build_job(self, recording_id, run_id, config):
        return ProbeJob(job_id=run_id, recording_id=recording_id)

    def runner(self, job, run_dir, progress_cb, stop_event):
        signals = Path(os.environ["UPDATE_PROBE_SIGNALS"])
        launch = os.environ["UPDATE_PROBE_LAUNCH"]
        waiting = signals / f"{launch}-{job.recording_id}.waiting"
        waiting.write_text(str(os.getpid()), encoding="utf-8")
        deadline = time.monotonic() + 120
        while not (signals / "gate").exists():
            if time.monotonic() > deadline:
                raise RuntimeError("the gate was never opened")
            time.sleep(0.02)
        from detail import _update_probe  # late: read from disk only now

        Path(run_dir, "value.txt").write_text(_update_probe.VALUE, encoding="utf-8")

    def run_dir_for(self, experiment_root, job):
        recording = experiment_store.recording_path(experiment_root, job.recording_id)
        return recording / "update_probe" / job.job_id

    def output_path(self, run_id):
        return f"update_probe/{run_id}/"
"""

#: argv: the folder holding the experiment, the signals folder, this launch's name. Starts
#: a run and says so; the first launcher then waits to be told to launch again and writes
#: down what that launch raised; each waits for its own run to end.
_LAUNCHER = """
import json
import os
import sys
import time
from pathlib import Path

from detail.api.experiment import Experiment

from detail.core.dataclasses import ComputeTarget

root, signals, launch = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
recordings = {
    "first": ["recording_000", "recording_001"],
    "second": ["recording_002", "recording_003"],
}[launch]
# One GPU for each launch's run: the queue gives it to one recording at a time.
gpu = {"first": 0, "second": 1}[launch]
config = {"compute": ComputeTarget("cuda", [gpu], None, None)}


def say(name, value):
    part = signals / (name + ".part")
    part.write_text(json.dumps(value), encoding="utf-8")
    os.replace(part, signals / name)


os.environ["UPDATE_PROBE_LAUNCH"] = launch  # every process of this launch's run gets it
if launch == "first":
    experiment = Experiment.create("study", root)
    for number in range(4):
        experiment.create_recording(f"recording_{number:03d}")
else:
    experiment = Experiment.open(root / "study")
run = experiment.run_processing("update_probe", recordings, dict(config))
say(f"{launch}-launched.json", {"run_id": run.id})
if launch == "first":
    deadline = time.monotonic() + 120
    while not (signals / "launch_again").exists():
        if time.monotonic() > deadline:
            raise SystemExit("never told to launch again")
        time.sleep(0.02)
    try:
        experiment.run_processing("update_probe", recordings, dict(config))
    except Exception as exc:  # written down; the test names the one it expects
        raised = {"type": type(exc).__name__, "text": str(exc)}
    else:
        raised = None
    say("first-again.json", {"raised": raised})
run.wait()
say(f"{launch}-result.json", {"status": run.status, "error": run.error})
experiment.close()
"""


def _kill(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        if os.name == "nt":
            proc.kill()
        else:
            os.kill(proc.pid, signal.SIGKILL)
    proc.wait(timeout=30)


def _copies(folder: Path) -> dict[str, tuple[bool, str]]:
    """Each copy in the folder: whether a live process keeps it, and its probe's text."""
    return {
        copy.key: (
            copy.in_use,
            (folder / copy.key / "detail" / "_update_probe.py").read_text(
                encoding="utf-8-sig"
            ),
        )
        for copy in code_copies.list_copies()
    }


def _values(experiment: Path, run_id: str) -> dict[str, str | None]:
    """What each recording of the run wrote, found through the run's own record. For a
    recording that wrote nothing, its error, so a failure says why."""
    record = runs_store.read_run(experiment, run_id)
    values = {}
    for recording_id, entry in record["per_recording"].items():
        recording = experiment_store.recording_path(experiment, recording_id)
        output = recording / "update_probe" / str(entry.get("run_id")) / "value.txt"
        values[recording_id] = (
            output.read_text(encoding="utf-8-sig")
            if output.is_file()
            else entry.get("error")
        )
    return values


@pytest.fixture(scope="module")
def update(tmp_path_factory) -> dict:
    root = tmp_path_factory.mktemp("survives_update")
    checkout, copies, experiment = root / "checkout", root / "copies", root / "study"
    stand_ins, signals = root / "stand_ins", root / "signals"
    stand_ins.mkdir()
    signals.mkdir()
    shutil.copytree(
        codefiles.package_dir(),
        checkout / "detail",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    probe = checkout / "detail" / "_update_probe.py"
    probe.write_text('VALUE = "old"\n', encoding="utf-8")
    (stand_ins / "update_probe_module.py").write_text(_MODULE, encoding="utf-8")

    env = child_python.module_env(root=checkout)
    env.pop(codefiles.COPY_ENV, None)
    env.update(
        {
            "PYTHONPATH": env["PYTHONPATH"] + os.pathsep + str(stand_ins),
            EXTRA_RUNNER_MODULES_ENV: "update_probe_module",
            code_copies.COPIES_DIR_ENV: str(copies),
            "DETAIL_CONFIG_DIR": str(root / "config"),
            "UPDATE_PROBE_SIGNALS": str(signals),
            # The launchers' own queue folder is under their config folder. Its
            # scheduler reads two stand-in GPUs, and exits a second after its last run.
            "DETAIL_GPU_STATE_FILE": str(
                gpu_readings.write(
                    root / "gpus.json", gpu_readings.gpu(0), gpu_readings.gpu(1)
                )
            ),
            "DETAIL_SCHEDULER_IDLE_EXIT_S": "1",
            "DETAIL_CPU_CORES": "4",
        }
    )
    launchers: dict[str, subprocess.Popen] = {}

    def start(launch: str) -> None:
        with open(root / f"{launch}.log", "wb") as log:
            launchers[launch] = subprocess.Popen(
                [
                    child_python.interpreter(),
                    "-P",
                    "-c",
                    _LAUNCHER,
                    str(root),
                    str(signals),
                    launch,
                ],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                **local.new_process_group_kwargs(),
            )

    def said(name: str, launch: str):
        """Wait for a file a process of ``launch`` writes; fail with the launcher's
        output when it ended without writing it."""
        path, proc = signals / name, launchers[launch]

        def written() -> bool:
            if path.exists():
                return True
            if proc.poll() not in (None, 0):
                log = (root / f"{launch}.log").read_text(
                    encoding="utf-8-sig", errors="replace"
                )
                raise AssertionError(f"the {launch} launcher failed:\n{log}")
            return False

        code_stand_in.until(written, name)
        # Through the retrying read: on Windows a file another process has just moved
        # into place can refuse a read for an instant.
        text = atomic.read_text(path)
        return json.loads(text) if name.endswith(".json") else text

    seen: dict = {"checkout": checkout}
    with pytest.MonkeyPatch.context() as patch:
        # The copies folder of this scenario, for the counts and the sweep below. The
        # session's own copy lives in another folder and is never swept from here.
        patch.setenv(code_copies.COPIES_DIR_ENV, str(copies))
        try:
            start("first")
            first_run = said("first-launched.json", "first")["run_id"]
            said("first-recording_000.waiting", "first")
            seen["copies_before_update"] = _copies(copies)

            probe.write_text('VALUE = "new"\n', encoding="utf-8")
            seen["second_worker_existed_at_update"] = (
                signals / "first-recording_001.waiting"
            ).exists()

            (signals / "launch_again").write_text("", encoding="utf-8")
            seen["raised"] = said("first-again.json", "first")["raised"]
            seen["runs_after_refusal"] = runs_store.discover_runs(experiment)
            seen["copies_after_refusal"] = _copies(copies)

            start("second")
            second_run = said("second-launched.json", "second")["run_id"]
            said(f"second-{_SECOND_RECORDINGS[0]}.waiting", "second")
            seen["copies_while_both_run"] = _copies(copies)

            (signals / "gate").write_text("", encoding="utf-8")
            for launch, run_id in (("first", first_run), ("second", second_run)):
                seen[launch] = {
                    "result": said(f"{launch}-result.json", launch),
                    "values": _values(experiment, run_id),
                }
                assert launchers[launch].wait(timeout=_TIMEOUT_S) == 0

            # A coordinator outlives its run's last write by a moment, and a copy is kept
            # while it lives: wait for the processes, then sweep once.
            code_stand_in.until(
                lambda: not code_copies.in_use_keys(copies), "the runs' processes"
            )
            seen["swept"] = code_copies.sweep()
            seen["left"] = sorted(entry.name for entry in copies.iterdir())
            seen["in_use_left"] = sorted(
                entry.name for entry in (copies / code_copies.IN_USE_DIRNAME).iterdir()
            )
        finally:
            # Whatever failed, nothing waits at the gate for ever.
            (signals / "gate").write_text("", encoding="utf-8")
            for proc in launchers.values():
                _kill(proc)
    return seen


def test_the_scenario_reaches_a_worker_started_after_the_update(update):
    """What makes the cases below say something: the first run had one worker waiting
    when the code changed and one not yet started, and the copy it was started from holds
    the old probe."""
    assert update["second_worker_existed_at_update"] is False
    [(kept, probe)] = update["copies_before_update"].values()
    assert (kept, probe) == (True, 'VALUE = "old"\n')
    probe_now = update["checkout"] / "detail" / "_update_probe.py"
    assert probe_now.read_text(encoding="utf-8-sig") == 'VALUE = "new"\n'


def test_a_run_started_before_the_update_finishes_on_its_old_code(update):
    assert update["first"]["result"] == {"status": "complete", "error": None}
    assert update["first"]["values"] == {name: "old" for name in _RECORDINGS}


def test_the_launcher_that_was_running_is_refused_its_next_launch(update):
    assert update["raised"] == {
        "type": "CodeChangedError",
        "text": "Detail was updated. Restart Detail to start new runs.",
    }
    # Refused before anything was written: no second run, and no copy of the new code.
    assert update["runs_after_refusal"] == ["run_001"]
    assert update["copies_after_refusal"] == update["copies_before_update"]


def test_a_fresh_launcher_runs_the_new_code(update):
    assert update["second"]["result"] == {"status": "complete", "error": None}
    assert update["second"]["values"] == {name: "new" for name in _SECOND_RECORDINGS}


def test_each_run_keeps_its_copy_and_one_sweep_after_both_leaves_none(update):
    both = update["copies_while_both_run"]
    assert sorted(both.values()) == [
        (True, 'VALUE = "new"\n'),
        (True, 'VALUE = "old"\n'),
    ]
    assert set(update["copies_before_update"]) < set(both)
    assert sorted(update["swept"]) == sorted(both)
    assert update["left"] == sorted(
        [code_copies.LOCK_FILENAME, code_copies.IN_USE_DIRNAME]
    )
    assert update["in_use_left"] == []
