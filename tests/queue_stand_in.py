"""What a test of the job queue builds its cases from (``DESIGN_PLAN.md`` §6 *The job
queue*), beside ``tests/code_stand_in.py`` and ``tests/lock_stand_in.py``.

- **Stand-in entries**, built with the one builder of an entry
  (``queue_store.entry_for_run``): a single job (:func:`job_entry`) and a run over
  recordings (:func:`run_entry`). Each is built as a launch leaves one: with the
  environment of this process saved for it (:func:`env_file`), since the scheduler
  starts nothing for an entry whose saved environment is missing. A test of that rule
  takes the file away.
- **A stand-in start** (:class:`Starts`), for a test that drives a ``Scheduler`` in its
  own process: in place of ``local.start_detached`` it starts a small sleeping Python
  with the run directory on its command line, and writes down the call.
- **A stand-in job** a real scheduler can start as today's worker
  (:func:`write_job_runner`, :func:`prepare_job`).
- **A wait for a state of ``queue.json``** (:func:`wait_queue`), with a hang detector.
- **A launch with no scheduler** (:func:`adds_nothing`): the add to the queue is written
  down and nothing is sent, for a test of what a launch checks and writes.
- **A coordinator with no scheduler** (:class:`GivesInTurn`): a stand-in for an
  orchestrator's link to the queue, which gives its pieces something one after another,
  for a test that drives ``RunOrchestrator`` or ``DistillOrchestrator`` in its own
  process.
- **What a scheduler left running** (:func:`left_running`, :func:`stop_left_running`):
  the body of the fixture that lets no test leave a scheduler behind
  (``conftest._no_scheduler_outlives_its_test``).

The GPUs of a test's computer are ``tests/gpu_readings.py``'s: a file for
``DETAIL_GPU_STATE_FILE``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from detail.core import atomic
from detail.core import processes
from detail.executor import local
from detail.executor import rundir
from detail.storage import queue_store
from tests import code_stand_in
from tests import experiments

#: Hang detector for a wait on a scheduler: it answers within a tick or two.
WAIT_S = 60.0

#: A process that does nothing for two minutes, with whatever it is given on its command
#: line: a stand-in worker, coordinator, scheduler or interactive tool.
_SLEEPER = "import time\ntime.sleep(120)\n"


def experiment(root: Path) -> Path:
    """A minimal experiment folder at ``root``, made."""
    root.mkdir(parents=True, exist_ok=True)
    return experiments.build_experiment_dir(root)


def launch(runner_modules=(), code=None) -> dict:
    """An entry's ``launch`` for the session's copy of Detail's code."""
    copy = code_stand_in.session_copy() if code is None else code
    return copy.to_launch(runner_modules=runner_modules)


def env_file(entry: dict) -> Path:
    """Where the environment of the launch of ``entry`` is saved in the queue folder."""
    return queue_store.queue_dir() / queue_store.ENV_DIRNAME / f"{entry['id']}.json"


def _as_launched(entry: dict) -> dict:
    """What every launch does before its ``add``: save this process's environment for
    the entry (``queue_store.write_launch_env``). The one place a stand-in entry gets
    its file, so every one has it unless a test takes it away."""
    queue_store.write_launch_env(entry["id"])
    return entry


def job_entry(
    experiment_dir: Path,
    *,
    run_id: str = "an_01",
    run_dir: str | None = None,
    gpus_wanted: int = 0,
    allowed_gpus="any",
    label: str = "analysis",
    kind: str = "analysis",
    module_id: str = "location",
    launch_: dict | None = None,
) -> dict:
    """The entry of a single job: one step, one piece ``job``."""
    step = queue_store.StepSpec(
        kind=kind,
        module_id=module_id,
        run_id=run_id,
        run_dir=run_dir or f"analysis/{run_id}",
        allowed_gpus=allowed_gpus if gpus_wanted else [],
        pieces=(("job", None, gpus_wanted),),
    )
    return _as_launched(
        queue_store.entry_for_run(
            experiment_dir,
            "job",
            [step],
            label=label,
            launch=launch() if launch_ is None else launch_,
            added_from="api",
        )
    )


def run_entry(
    experiment_dir: Path,
    recordings=("recording_001",),
    *,
    run_id: str = "run_001",
    module_id: str = "detection",
    gpus_wanted: int = 1,
    allowed_gpus="any",
    entry_kind: str = "run",
    pieces: tuple | None = None,
) -> dict:
    """The entry of a run a coordinator runs: one piece per recording, or ``pieces``
    as ``(key, recording_id, gpus_wanted)``."""
    folder = "distill" if entry_kind == "distill" else "runs"
    step = queue_store.StepSpec(
        kind="distill" if entry_kind == "distill" else "processing",
        module_id=module_id,
        run_id=run_id,
        run_dir=f"{folder}/{run_id}",
        allowed_gpus=allowed_gpus,
        pieces=pieces or tuple((rid, rid, gpus_wanted) for rid in recordings),
    )
    return _as_launched(
        queue_store.entry_for_run(
            experiment_dir,
            entry_kind,
            [step],
            label=module_id,
            launch=launch(),
            added_from="api",
        )
    )


def make_run_dirs(entry: dict) -> Path:
    """Make the run directory an entry's step names, and return it."""
    run_dir = Path(entry["experiment_dir"]) / entry["steps"][0]["run_dir"]
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


# --- a launch, and a coordinator, with no scheduler ------------------------------------ #
def adds_nothing(monkeypatch) -> list[dict]:
    """Stand in for the add to the queue: ``local.add_run``, which every launch adds its
    run through (``LocalExecutor.submit`` calls it for a single job). The entry is
    written down and nothing is sent, so no scheduler starts and the run waits for
    ever, ``pending``. For a test of what a launch checks and writes.

    Returns:
        The entries added, in order.
    """
    added: list[dict] = []

    def add_run(run_dir, entry, *, code) -> str:
        added.append(dict(entry))
        return entry["id"]

    monkeypatch.setattr(local, "add_run", add_run)
    return added


def grant(key: str = "job") -> local.Grant:
    """What a test gives a piece it starts itself: no queue entry, and no GPU."""
    return local.Grant(None, 1, key, ())


class GivesInTurn:
    """A stand-in for a coordinator's link to the queue
    (``executor/queue_link.QueueLink``), for a test that drives an orchestrator in its
    own process, with no scheduler.

    It holds the pieces ``keys`` and gives them something ``at_once`` at a time, in
    order, as a scheduler hands out one GPU: a piece is ``starting`` when it is given,
    ``running`` once the orchestrator says ``started``, and ``done`` at its
    ``finished``, which lets the next one be given. What the orchestrator tells it is in
    ``told``, as ``(kind, body)``.
    """

    entry_id = None

    def __init__(self, *keys: str, at_once: int = 1) -> None:
        self._pieces = [
            {
                "key": key,
                "recording_id": key,
                "state": "waiting",
                "gpus": [],
                "granted_at": None,
            }
            for key in keys
        ]
        self._at_once = at_once
        self._given = 0
        self.told: list[tuple[str, dict]] = []

    def _piece(self, key: str) -> dict | None:
        return next((p for p in self._pieces if p["key"] == key), None)

    def tell(self, kind: str, **body) -> None:
        self.told.append((kind, body))
        piece = self._piece(body.get("key"))
        if piece is None:
            return
        if kind == "started":
            piece["state"] = "running"
        elif kind == "finished":
            piece["state"] = "done"
            piece["status"] = body.get("status")

    def flush(self) -> bool:
        return True

    def drain(self, timeout_s: float = 0.0) -> bool:
        return True

    def cancel(self, key: str) -> None:
        """Cancel a piece that still waits, as a cancel of one recording does."""
        self._piece(key)["state"] = "cancelled"

    def ask_cancel(self, key: str) -> None:
        """Write a cancel on a piece, as the scheduler does for a cancel of one
        recording that comes once the piece was given something: the piece keeps its
        state until the orchestrator says ``finished``."""
        self._piece(key)[queue_store.CANCEL_REQUESTED] = True

    def pieces(self) -> list[dict]:
        busy = sum(p["state"] in ("starting", "running") for p in self._pieces)
        for piece in self._pieces:
            if busy >= self._at_once:
                break
            if piece["state"] == "waiting":
                self._given += 1
                piece["state"] = "starting"
                piece["granted_at"] = f"grant {self._given}"
                busy += 1
        return [dict(piece) for piece in self._pieces]

    def wait_for_change(self, tick_s: float) -> None:
        time.sleep(tick_s)

    def grant(self, piece: dict) -> local.Grant:
        return grant(piece["key"])

    def kinds(self, key: str | None = None) -> list[str]:
        """The kinds of request told, in order; only those about ``key`` when given."""
        return [
            kind for kind, body in self.told if key is None or body.get("key") == key
        ]


# --- stand-in processes ---------------------------------------------------------------- #
def sleeper(tmp_path: Path, *args: str) -> subprocess.Popen:
    """Start a process that sleeps, in its own process group, with ``args`` on its
    command line. The caller stops it (:func:`stop`)."""
    script = tmp_path / "queue_sleeper.py"
    if not script.exists():
        script.write_text(_SLEEPER, encoding="utf-8")
    return subprocess.Popen(
        [sys.executable, str(script), *args],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        **local.new_process_group_kwargs(),
    )


def stop(*procs: subprocess.Popen) -> None:
    """Kill each process, with what it started, and reap it."""
    for proc in procs:
        if proc.poll() is None:
            local._kill_tree(proc.pid, force=True)
        proc.wait(timeout=WAIT_S)


@dataclass
class Start:
    """One call of the stand-in start."""

    module: str
    args: list[str]
    kwargs: dict
    proc: subprocess.Popen


class Starts:
    """A stand-in for ``local.start_detached`` in the scheduler: it starts a sleeping
    Python with the same arguments on its command line (so the run directory is there,
    as on a real worker's or coordinator's) and writes down the call.

    ``before`` is called with the arguments before anything is started, for a test that
    looks at what is on disk at that moment. ``refuse`` makes every start fail.
    """

    def __init__(self, tmp_path: Path) -> None:
        self._tmp_path = tmp_path
        self.calls: list[Start] = []
        self.before: Callable[[str, list[str], dict], None] | None = None
        self.refuse: OSError | None = None

    def __call__(self, module: str, args, **kwargs) -> subprocess.Popen:
        if self.before is not None:
            self.before(module, list(args), kwargs)
        if self.refuse is not None:
            raise self.refuse
        proc = sleeper(self._tmp_path, *args)
        self.calls.append(Start(module, list(args), kwargs, proc))
        return proc

    def stop_all(self) -> None:
        stop(*(call.proc for call in self.calls))


# --- a job a real scheduler starts as today's worker ----------------------------------- #
JOB_RUNNER = "queue_job_runner"

#: A runner registered as ``detection``. It writes what its process was given into
#: ``told.json`` in its run directory, waits while a file ``hold`` is there, and returns.
_JOB_RUNNER_SOURCE = """
import json
import os
import sys
import time
from pathlib import Path

from detail.executor.runners import register_runner


def _run_dir_for(experiment_root, job):
    return Path(experiment_root) / "analysis" / job.job_id


@register_runner("detection", run_dir_for=_run_dir_for)
def run(job, run_dir, progress_cb, stop_event):
    run_dir = Path(run_dir)
    told = {
        "pid": os.getpid(),
        "parent_pid": os.getppid(),
        "python": sys.executable,
        "argv": sys.argv,
        "env": dict(os.environ),
    }
    part = run_dir / "told.json.part"
    part.write_text(json.dumps(told), encoding="utf-8")
    os.replace(part, run_dir / "told.json")
    deadline = time.monotonic() + 120
    while (run_dir / "hold").exists() and not stop_event.is_set():
        if time.monotonic() > deadline:
            raise RuntimeError("the job was never let go")
        time.sleep(0.02)
"""


def write_job_runner(folder: Path) -> Path:
    """Write the stand-in runner module into ``folder`` (made), for a process that has
    the folder on its import path and ``JOB_RUNNER`` among its runner modules."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{JOB_RUNNER}.py").write_text(_JOB_RUNNER_SOURCE, encoding="utf-8")
    return folder


def prepare_job(entry: dict, *, hold: bool = False) -> Path:
    """Build the run folder of a single job's entry as its launch would have: a
    ``job.json`` (pending) and the run's record of its libraries. With ``hold`` the
    stand-in runner waits until the file ``hold`` is removed."""
    run_dir = make_run_dirs(entry)
    rundir.init_run_dir(run_dir, code_stand_in.detection_job(run_dir.name))
    code_stand_in.give_libraries(run_dir)
    if hold:
        (run_dir / "hold").write_text("", encoding="utf-8")
    return run_dir


# --- waiting for the scheduler --------------------------------------------------------- #
def wait_queue(condition, what: str, timeout: float = WAIT_S) -> dict:
    """Wait until ``condition(queue)`` holds for ``queue.json`` as it is read, and
    return that reading; fail saying ``what`` never happened."""
    deadline = time.monotonic() + timeout
    while True:
        queue = queue_store.read_queue()
        if queue is not None and condition(queue):
            return queue
        assert time.monotonic() < deadline, f"timed out waiting for {what}: {queue}"
        time.sleep(0.05)


def entry_of(queue: dict, entry_id: str) -> dict | None:
    """The entry ``entry_id`` of a reading of the queue, or ``None`` once it left."""
    for entry in queue["entries"]:
        if isinstance(entry, dict) and entry.get("id") == entry_id:
            return entry
    return None


def piece_of(queue: dict, entry_id: str, key: str = "job") -> dict:
    """One piece of an entry's first step."""
    entry = entry_of(queue, entry_id)
    assert entry is not None, f"{entry_id} is not in the queue"
    return next(p for p in entry["steps"][0]["pieces"] if p["key"] == key)


# --- what a test must not leave behind ------------------------------------------------- #
def _alive_as(pid: object, created: object) -> bool:
    if isinstance(pid, bool) or not isinstance(pid, int):
        return False
    started = processes.process_start(pid)
    if started is None or processes.start_unknown(started):
        return False
    return isinstance(created, (int, float)) and abs(started - created) <= 1.0


def left_running(folder: Path) -> list[int]:
    """The processes of a queue folder that are still alive: the scheduler its
    ``queue.json`` names (by pid and start), and every process that file says the
    scheduler started (each piece's ``pid`` and ``coordinator_pid``), where the process
    still has the entry's experiment on its command line."""
    try:
        queue = json.loads(atomic.read_text(folder / "queue.json"))
    except (OSError, ValueError):
        return []
    if not isinstance(queue, dict):
        return []
    found = []
    # A test that drives a Scheduler in its own process names this process.
    own = os.getpid()
    named = queue.get("scheduler")
    if isinstance(named, dict) and named.get("pid") != own:
        if _alive_as(named.get("pid"), named.get("create_time")):
            found.append(named["pid"])
    for entry in queue.get("entries") or []:
        if not isinstance(entry, dict):
            continue
        steps = entry.get("steps")
        for step in steps if isinstance(steps, list) else []:
            pieces = step.get("pieces") if isinstance(step, dict) else None
            for piece in pieces if isinstance(pieces, list) else []:
                for name in ("pid", "coordinator_pid"):
                    pid = piece.get(name) if isinstance(piece, dict) else None
                    if isinstance(pid, bool) or not isinstance(pid, int):
                        continue
                    if pid in found or pid == own:
                        continue
                    if processes.process_start(pid) is None:
                        continue
                    if local.process_is_ours(pid, str(entry.get("experiment_dir"))):
                        found.append(pid)
    return found


def stop_left_running(folder: Path) -> list[int]:
    """Stop every process :func:`left_running` finds, each as a tree, and wait for them
    to be gone. Returns what was stopped."""
    left = left_running(folder)
    for pid in left:
        try:
            if os.name != "nt" and os.getpgid(pid) == os.getpgid(0):
                continue  # in the test runner's own group: stopping its tree would stop us
        except ProcessLookupError:
            continue  # it ended since it was found: nothing is left to stop
        local._kill_tree(pid, force=True)
    deadline = time.monotonic() + WAIT_S
    for pid in left:
        while local.pid_alive(pid) and processes.process_start(pid) is not None:
            assert time.monotonic() < deadline, f"process {pid} could not be stopped"
            time.sleep(0.02)
    # A scheduler this process started is its child: reap it.
    local._SPAWNED_SCHEDULERS[:] = [
        proc for proc in local._SPAWNED_SCHEDULERS if proc.poll() is None
    ]
    return left
