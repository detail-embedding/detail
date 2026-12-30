"""Two accounts of one computer on one experiment, through real processes
(``DESIGN_PLAN.md`` §6 *Two accounts on one computer*).

**The class: a healthy run failed, or what it reads deleted, by an account that cannot
see its queue.** There is one job queue per user account, and the experiment lock is
per computer, so two accounts of a computer can open the same experiment. Each can ask
only its own queue. A run the other account added is listed by no queue this account
can read: opening the experiment would fail it as ``not in the queue`` a minute after
it was written, and a delete would not see what it will read. So a waiting run says,
in the experiment, which queue it waits in and what it reads (its libraries
reference), and another account leaves it alone, refuses to delete what it reads, and
can still cancel it.

**Why the processes are real.** What is tested passes between two accounts' processes
and a scheduler: one account's launch writes the reference, the other account's
process reads it, that one's cancel writes a marker, and the first account's scheduler
and coordinator find the marker and run nothing. A stand-in for any of them would be a
stand-in for the thing under test. The hand-written cases, one for each reconciler,
each handle and each delete, are ``tests/api/test_queue_reconcile.py`` and
``tests/api/test_queue_deletes.py``.

**The stand-ins.** An account is a config folder (``DETAIL_CONFIG_DIR``): it has its
own queue folder, its own queue id and its own scheduler, and nothing else of an
account matters here. Account A's is a folder of the test, and account B's is the
test's own. Everything an account does is done by a small process started with that
account's config folder, as a person's Detail is; the test's own process only reads
files. The run is of a stand-in module that only writes down that it ran, named by
``DETAIL_EXTRA_RUNNER_MODULES``.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from detail.api._runner_modules import EXTRA_RUNNER_MODULES_ENV
from detail.api.experiment import Experiment
from detail.core import child_python
from detail.core import codefiles
from detail.executor import local
from detail.storage import experiment_lock
from detail.storage import locations
from detail.storage import queue_store
from detail.storage import recording as recording_store
from detail.storage import run_facts
from detail.storage import runs as runs_store
from tests import code_stand_in
from tests import queue_files
from tests import queue_stand_in

_MODULE_NAME = "accounts_probe_module"
_MODULE_ID = "accounts_probe"
_RECORDINGS = ["recording_000", "recording_001"]
_STEP_TIMEOUT_S = 90.0

_MODULE = """
import json
import os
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
class AccountsProbe(ProcessingModule):
    module_id = "accounts_probe"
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
        Path(run_dir, "ran.json").write_text(
            json.dumps({"pid": os.getpid()}), encoding="utf-8"
        )

    def run_dir_for(self, experiment_root, job):
        recording = experiment_store.recording_path(experiment_root, job.recording_id)
        return recording / "accounts_probe" / job.job_id

    def output_path(self, run_id):
        return f"accounts_probe/{run_id}/"
"""

#: One account's Detail, for a few steps. argv: the experiment's folder, the file to
#: write what each step said to, and the steps (JSON). It opens the experiment as an
#: app or a command does, and lets go of it at the end.
_ACCOUNT = """
import json
import os
import sys
import time
from pathlib import Path

from detail.api.experiment import Experiment
from detail.core.dataclasses import ComputeTarget
from detail.storage import queue_store
from detail.storage import runs as runs_store

root, out, steps = Path(sys.argv[1]), Path(sys.argv[2]), json.loads(sys.argv[3])
said = []


def status(run_id):
    return runs_store.read_run(root, run_id)["status"]


def add(experiment, step):
    # The queue is paused first, so that the run waits until the test resumes it.
    queue_store.ask("pause_queue")
    config = {"compute": ComputeTarget.cpu()}
    run = experiment.run_processing("accounts_probe", step["recordings"], config)
    return {"run_id": run.id, "status": status(run.id)}


def open_it(experiment, step):
    # What opening the experiment does on either surface, and then a handle's looks.
    experiment.reconcile_imports()
    experiment.reconcile_runs()
    experiment.reconcile_job_runs()
    experiment.reconcile_distill_runs()
    experiment.reconcile_recording_runs()
    handle = experiment.attach_run(step["run_id"])
    ended = [handle.ended() for _ in range(4)]
    return {"ended": ended, "waiting": handle.waiting, "status": status(step["run_id"])}


def delete(experiment, step):
    try:
        experiment.delete_recording(step["recording_id"])
    except ValueError as refused:
        return {"refused": str(refused), "status": status(step["run_id"])}
    return {"refused": None}


def cancel(experiment, step):
    experiment.cancel_run(step["run_id"])
    return {"status": status(step["run_id"])}


def resume(experiment, step):
    queue_store.ask("resume_queue")
    return {}


def make_id(experiment, step):
    # Say this process is ready, wait for the start that every racing process waits
    # for, then make the id (below, as after every step).
    Path(step["ready"], str(os.getpid())).write_text("", encoding="utf-8")
    deadline = time.monotonic() + 60
    while not Path(step["go"]).exists():
        assert time.monotonic() < deadline, "never told to go"
        time.sleep(0.001)
    return {}


do = {
    "add": add,
    "open": open_it,
    "delete": delete,
    "cancel": cancel,
    "resume": resume,
    "make_id": make_id,
}
experiment = None if steps[0]["do"] == "make_id" else Experiment.open(root)
for step in steps:
    told = do[step["do"]](experiment, step)
    # An account that has added nothing has no queue id, and looking makes none.
    made = queue_store.queue_id(create=step["do"] == "make_id")
    said.append({**told, "queue": made})
if experiment is not None:
    experiment.close()
out.write_text(json.dumps(said), encoding="utf-8")
"""


class _Scene:
    """One experiment, the stand-in module, and two accounts of the computer."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self._stand_ins = tmp_path / "stand_ins"
        self._stand_ins.mkdir()
        module = self._stand_ins / f"{_MODULE_NAME}.py"
        module.write_text(_MODULE, encoding="utf-8")
        made = Experiment.create("study", tmp_path)
        for recording_id in _RECORDINGS:
            made.create_recording(recording_id)
        made.close()
        self.dir = Path(queue_store.experiment_key(made.dir))
        #: Each account's config folder. B's is the test's own, so whatever B's
        #: processes leave running is stopped as any test's is (``conftest``).
        self.accounts = {"A": tmp_path / "account_a", "B": locations.CONFIG_DIR}
        self._steps = 0

    def queue_dir(self, account: str) -> Path:
        return self.accounts[account] / "queue" / experiment_lock.computer_id()

    def _env(self, account: str) -> dict[str, str]:
        env = child_python.module_env()
        env.pop(codefiles.COPY_ENV, None)
        env.pop(queue_store.QUEUE_DIR_ENV, None)
        env.update(
            {
                "PYTHONPATH": code_stand_in.path_with(
                    self._stand_ins, env.get("PYTHONPATH")
                ),
                EXTRA_RUNNER_MODULES_ENV: _MODULE_NAME,
                "DETAIL_CONFIG_DIR": str(self.accounts[account]),
            }
        )
        return env

    def start(self, account: str, *steps: dict) -> tuple[subprocess.Popen, Path]:
        """Start one process of ``account`` that does ``steps`` in order."""
        self._steps += 1
        out = self.tmp_path / f"said_{self._steps}.json"
        command = [
            child_python.interpreter(),
            "-P",
            "-c",
            _ACCOUNT,
            str(self.dir),
            str(out),
            json.dumps(steps),
        ]
        started = subprocess.Popen(
            command,
            env=self._env(account),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            **local.new_process_group_kwargs(),
        )
        return started, out

    def said(self, started: subprocess.Popen, out: Path) -> list[dict]:
        """What each step of a started process said, once the process has ended."""
        try:
            printed, _ = started.communicate(timeout=_STEP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            local._kill_tree(started.pid, force=True)
            printed, _ = started.communicate()
            pytest.fail(f"an account's process did not end:\n{printed}")
        assert started.returncode == 0, printed
        return code_stand_in.read_json(out)

    def does(self, account: str, *steps: dict) -> list[dict]:
        return self.said(*self.start(account, *steps))

    def record(self, run_id: str) -> dict:
        return runs_store.read_run(self.dir, run_id)

    def queue_of(self, account: str) -> dict:
        path = self.queue_dir(account) / queue_store.QUEUE_FILENAME
        return code_stand_in.read_json(path)

    def ran(self) -> list[Path]:
        """Every job folder of the stand-in module in which a worker ran."""
        return sorted(self.dir.glob(f"recordings/*/{_MODULE_ID}/*/ran.json"))


@pytest.fixture
def scene(tmp_path):
    made = _Scene(tmp_path)
    yield made
    # Account A's scheduler is under a folder of the test, which nothing else stops.
    queue_stand_in.stop_left_running(made.queue_dir("A"))


def test_another_account_leaves_a_waiting_run_alone_and_can_cancel_it(
    scene,
):
    # Account A adds a run, and it waits: A's queue is paused.
    (added,) = scene.does("A", {"do": "add", "recordings": _RECORDINGS})
    run_id = added["run_id"]
    assert added["status"] == "pending"
    run_dir = runs_store.run_dir(scene.dir, run_id)
    reference = run_facts.read_libraries(run_dir / run_facts.LIBRARIES_FILENAME)
    # The run says where it waits: this computer, A's queue (a random token, no name
    # of a person or an account), and the recordings it is on.
    assert {name: reference[name] for name in run_facts.WAITS_MEMBERS} == {
        "computer_id": experiment_lock.computer_id(),
        "queue": added["queue"],
        "reads": {"inputs": [], "recordings": _RECORDINGS},
    }
    (waiting,) = scene.queue_of("A")["entries"]
    assert (waiting["id"], waiting["state"]) == (reference["entry"], "waiting")
    # It was added long ago, as a run that has waited for hours was.
    queue_files.age(run_dir / runs_store.RUN_FILENAME, run_dir / "libraries.yaml")

    # Account B opens the experiment. Its own queue lists nothing of it.
    opened, deleted, cancelled = scene.does(
        "B",
        {"do": "open", "run_id": run_id},
        {"do": "delete", "run_id": run_id, "recording_id": "recording_000"},
        {"do": "cancel", "run_id": run_id},
    )
    assert opened["queue"] != added["queue"]
    assert not (scene.queue_dir("B") / queue_store.QUEUE_FILENAME).exists()
    # Every reconciler of the open, and a handle's looks, left the run as it was.
    assert opened["status"] == "pending"
    assert opened["ended"] == [False] * 4
    assert opened["waiting"] == (
        "waiting in another queue on this computer, another account's or one that was "
        "removed. Cancel it if it is not wanted."
    )
    # B's delete of a recording the run is on was refused, in the words for that.
    assert deleted["refused"] == (
        f"recording recording_000 is used by {_MODULE_ID} {run_id} waiting in another "
        "queue on this computer, another account's or one that was removed "
        f"({_MODULE_ID}). Cancel that run, or let it finish, first."
    )
    assert deleted["status"] == "pending"
    assert (scene.dir / "recordings" / "recording_000").is_dir()
    # B's cancel ended the record. B's queue had nothing to tell, and A's still lists
    # the run: B cannot reach it.
    assert cancelled["status"] == "cancelled"
    assert runs_store.cancel_requested(scene.dir, run_id)
    assert [entry["id"] for entry in scene.queue_of("A")["entries"]] == [waiting["id"]]
    assert queue_store.request_paths() == []

    # Account A's queue is resumed. Its scheduler starts the run's coordinator, which
    # finds the cancel and runs nothing.
    scene.does("A", {"do": "resume"})
    code_stand_in.until(
        lambda: scene.queue_of("A")["entries"] == [],
        "account A's queue to be done with the cancelled run",
    )
    record = scene.record(run_id)
    assert record["status"] == "cancelled"
    assert record["per_recording"] == {
        recording_id: {
            "run_id": None,
            "status": "cancelled",
            "error": "not run: the run was cancelled first",
        }
        for recording_id in _RECORDINGS
    }
    assert scene.ran() == []
    for recording_id in _RECORDINGS:
        data = recording_store.read_recording(scene.dir / "recordings" / recording_id)
        assert data.get("detection_runs", []) == []
    # Nothing of an account is written into the experiment: the queue is a token.
    text = (run_dir / "libraries.yaml").read_text(encoding="utf-8-sig")
    assert f"queue: {added['queue']}" in text
    assert str(scene.accounts["A"]) not in text


def test_an_account_still_runs_its_own_run_that_another_account_has_looked_at(scene):
    """The other way round: B looks, cancels nothing, and A's run runs to its end."""
    (added,) = scene.does("A", {"do": "add", "recordings": _RECORDINGS})
    run_id = added["run_id"]
    run_dir = runs_store.run_dir(scene.dir, run_id)
    queue_files.age(run_dir / runs_store.RUN_FILENAME, run_dir / "libraries.yaml")

    (opened,) = scene.does("B", {"do": "open", "run_id": run_id})
    assert (opened["status"], opened["ended"]) == ("pending", [False] * 4)

    # A's own process has the run in its own queue, and says why it waits there.
    opened_by_a, _resumed = scene.does(
        "A", {"do": "open", "run_id": run_id}, {"do": "resume"}
    )
    assert opened_by_a["waiting"] == "waiting: the queue is paused"
    assert opened_by_a["queue"] == added["queue"]
    code_stand_in.until(
        lambda: scene.record(run_id)["status"] not in ("pending", "running"),
        "account A's run to end",
    )
    assert scene.record(run_id)["status"] == "complete"
    assert len(scene.ran()) == len(_RECORDINGS)
    code_stand_in.until(
        lambda: scene.queue_of("A")["entries"] == [],
        "the run's entry to leave account A's queue",
    )


def test_processes_that_make_a_queues_id_at_once_agree_on_one(scene):
    """Several processes of one account start at the same moment on a computer whose
    queue has no id yet (two launches, an app and a command). Each makes the id, and
    all of them must end with the same one, or the account would take its own waiting
    runs for another account's."""
    go, ready = scene.tmp_path / "go", scene.tmp_path / "ready"
    ready.mkdir()
    scene.accounts["C"] = scene.tmp_path / "account_c"
    step = {"do": "make_id", "go": str(go), "ready": str(ready)}
    racing = [scene.start("C", step) for _ in range(6)]
    code_stand_in.until(
        lambda: len(list(ready.iterdir())) == 6 or any(p.poll() for p, _ in racing),
        "six processes to be ready to make the id",
        timeout=_STEP_TIMEOUT_S,
    )
    assert not scene.queue_dir("C").exists()  # none has made anything yet
    go.write_text("", encoding="utf-8")
    made = [scene.said(started, out)[0]["queue"] for started, out in racing]
    assert len(made) == 6 and len(set(made)) == 1
    kept = code_stand_in.read_yaml(scene.queue_dir("C") / queue_store.QUEUE_ID_FILENAME)
    assert kept == {"schema_version": 1, "id": made[0]}
