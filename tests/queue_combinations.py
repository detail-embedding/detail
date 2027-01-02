"""The harness of the job queue's combination test (``DESIGN_PLAN.md`` §6 *The job
queue*, *The tests*, **The combination test**): every step, in every state, under every
action, each case checking what is left on disk.

``tests/executor/queue_combinations/test_<action>.py`` holds one file for each action.
Each builds a :class:`Scene` once, puts one :class:`Case` for each step and state into
it, brings every case to its state, applies its action, and then asserts, case by case,
on what each case left (:class:`Reading`). A new action is a new file, built from what
is here.

**The cases of a file share what the design text lets them share**: one queue folder,
one scheduler, one copy of Detail's code and one surface process. They run side by
side, so a file takes the time of its slowest case and not of their sum. What keeps
them apart:

- each case has an experiment of its own, so its lock, its records and its processes
  are its own;
- each case has two GPUs of its own on a stand-in computer with many (the reading is a
  file, ``tests/gpu_readings.py``), so no case waits for another's GPU, unless a test
  asks for two runs that want the same ones (``Scene.case(gpus_of=...)``);
- the queue's CPU slots are set to the number of pieces that need no GPU and should be
  running when every case is in its state, so a piece that should wait for a slot does.

**The processes are real.** The scheduler, each run's coordinator and each worker are
the real ones, started from a real copy of the code. The jobs are stand-ins
(``tests/queue_combination_jobs.py``), which block at named points. Everything a
person's Detail would do (add a run, cancel it, wake the queue) is done by a surface
process (``tests/queue_combination_surface.py``), which a test can close or kill; this
process only reads files and removes the files the stand-ins wait on.

**The states**, as a case is held in them (:data:`STATES`):

- ``waiting``: nothing of the run has started. A run that wants a GPU waits behind a
  blocker job that has its GPUs; one that wants none waits for a CPU slot.
- ``starting``: the piece was given its GPUs or its slot, and its worker has not started
  its job (the stand-in's ``starting`` point).
- ``running``: its runner runs (the ``running`` point).
- ``finishing``: its runner has written everything and is about to return (the
  ``finishing`` point); its terminal status is not yet written.

A run over recordings has two: the piece under test is the first, ``recording_000``,
and the other shows that the others go on.

**A case that cannot be built or held does not stop the others.** What went wrong is
kept on the case (:attr:`Case.problem`) and raised by :meth:`Case.check`, the first call
of each test.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import subprocess
import threading
import time
from collections.abc import Callable
from collections.abc import Iterable
from pathlib import Path

import psutil
import yaml

from detail.api._runner_modules import EXTRA_RUNNER_MODULES_ENV
from detail.core import atomic
from detail.core import child_python
from detail.core import codefiles
from detail.core import gpu_state
from detail.core import processes as core_processes
from detail.core.dataclasses import ACTIVE_STATUSES
from detail.executor import local
from detail.executor import rundir
from detail.storage import experiment_lock
from detail.storage import queue_store
from detail.storage import recording as recording_store
from tests import code_stand_in
from tests import gpu_readings

#: The steps and the states of the design text, in its order.
STEPS = ("detection", "tracking", "keypoints", "embedding", "training", "analysis")
STATES = ("waiting", "starting", "running", "finishing")

#: The stand-in job types, as the run's processes import them.
JOBS_MODULE = "tests.queue_combination_jobs"
SURFACE_MODULE = "tests.queue_combination_surface"

#: Hang detector for one stretch of a scene: every case reaches the next moment in a
#: few seconds, and a case that has not by then never will.
WAIT_S = 60.0
#: How long a process may take between the two steps of letting go of an experiment.
LET_GO_S = 2.0
#: And for a whole scene, from its start: past it no wait is longer than a moment, so a
#: scene in which everything is stuck still ends, with each case's problem written
#: down, before the suite's own per-test watchdog (``faulthandler_timeout``) ends the
#: run.
SCENE_BUDGET_S = 105.0
_POLL_S = 0.05

#: The piece of a single job, and the folder of the blocker jobs.
JOB_KEY = "job"
BLOCKERS_DIRNAME = "queue_blockers"

#: The most CPU slots the queue's setting takes.
MAX_CPU_SLOTS = 64

#: The texts the design text gives for what a case leaves.
CANCELLED_BEFORE_START = "not run: cancelled before it started"
CANCELLED_FIRST = "not run: the run was cancelled first"
CUT_OFF_REASON = "cut off by a restart"
CUT_OFF_THEN_CANCELLED = "cut off by a restart, then cancelled"
CUT_OFF_RECORDING = "cut off: the computer restarted or Detail stopped while it ran"
RUN_AGAIN = "cut off by a restart; run again as {new_id}"
CANCELLED_BY_USER = "cancelled by user"

_REPO = Path(__file__).resolve().parents[1]


def read_json(path: Path | str):
    """A JSON file another process wrote, through the read that rides out a file that
    is being moved into place."""
    return json.loads(atomic.read_text(path))


def read_yaml(path: Path | str):
    return yaml.safe_load(atomic.read_text(path))


# --------------------------------------------------------------------------- #
# the surface process
# --------------------------------------------------------------------------- #
class SurfaceError(AssertionError):
    """What the surface process raised while it did what it was told."""


class Surface:
    """One surface process (``tests/queue_combination_surface.py``), and what it is
    told. ``hello`` is what it said of itself when it started."""

    def __init__(self, env: dict[str, str], log: Path, deadline: float) -> None:
        #: When the scene's budget of time ends (``time.monotonic``).
        self._deadline = deadline
        self._log = log.open("a", encoding="utf-8")
        self._proc = subprocess.Popen(
            child_python.module_command(SURFACE_MODULE),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log,
            env=env,
            encoding="utf-8",
            **local.new_process_group_kwargs(),
        )
        self.pid = self._proc.pid
        self._answers: dict[int, dict] = {}
        self._told = threading.Condition()
        self._sent = 0
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        self.hello = self.result(0)

    def _read(self) -> None:
        for line in self._proc.stdout:
            answer = json.loads(line)
            with self._told:
                self._answers[answer["id"]] = answer
                self._told.notify_all()
        with self._told:
            self._told.notify_all()

    def send(self, do: str, **what) -> int:
        """Tell the surface to do something, without waiting; returns the number its
        answer is asked for by (:meth:`result`)."""
        with self._told:
            self._sent += 1
            number = self._sent
        self._proc.stdin.write(json.dumps({"id": number, "do": do, **what}) + "\n")
        self._proc.stdin.flush()
        return number

    def result(self, number: int, timeout: float = WAIT_S):
        """The answer to what was sent as ``number``.

        Raises:
            SurfaceError: the surface raised, ended, or did not answer in ``timeout``.
        """
        deadline = _within(self._deadline, timeout)
        with self._told:
            while number not in self._answers:
                left = deadline - time.monotonic()
                if self._proc.poll() is not None and number not in self._answers:
                    raise SurfaceError(f"the surface process ended ({self._log.name})")
                if left <= 0:
                    raise SurfaceError(f"the surface did not answer in {timeout:.0f} s")
                self._told.wait(min(left, 0.2))
            answer = self._answers.pop(number)
        if "error" in answer:
            raise SurfaceError(f"{answer['error']}\n{answer.get('traceback', '')}")
        return answer.get("result")

    def answered(self, number: int) -> bool:
        """Whether what was sent as ``number`` has been answered, or never will be."""
        with self._told:
            return number in self._answers or self._proc.poll() is not None

    def call(self, do: str, *, timeout: float = WAIT_S, **what):
        """Tell the surface to do something and wait for its answer."""
        return self.result(self.send(do, **what), timeout)

    def alive(self) -> bool:
        return self._proc.poll() is None

    def close(self, timeout: float = WAIT_S) -> int:
        """Close the surface as an app is closed: it finishes what it was told, lets go
        of its experiments and ends. Returns its exit status."""
        if self._proc.poll() is None:
            self._proc.stdin.write(json.dumps({"do": "exit"}) + "\n")
            self._proc.stdin.flush()
        return self._end(timeout)

    def kill(self) -> None:
        """Kill the surface outright, and reap it."""
        if self._proc.poll() is None:
            local._kill_tree(self._proc.pid, force=True)
        self._end(WAIT_S)

    def _end(self, timeout: float) -> int:
        try:
            status = self._proc.wait(timeout=timeout)
        finally:
            if self._proc.poll() is None:
                local._kill_tree(self._proc.pid, force=True)
                self._proc.wait(timeout=WAIT_S)
            for stream in (self._proc.stdin, self._proc.stdout):
                with contextlib.suppress(OSError):
                    stream.close()
            self._reader.join(timeout=WAIT_S)
            self._log.close()
        return status


# --------------------------------------------------------------------------- #
# what a case left on disk
# --------------------------------------------------------------------------- #
@dataclasses.dataclass
class JobReading:
    """One ``job.json`` of a case, with what is beside it."""

    run_dir: str  # POSIX, from the experiment
    key: str  # the piece it belongs to: the recording's id, or ``job``
    status: str
    error: str | None
    gpus: list[int] | None  # the numbers of the envelope's ``gpus``; None when absent
    pid: int | None
    #: The envelope's ``started_on``: in the new run of a job run again, the folder its
    #: worker was started on (POSIX, from the experiment); ``None`` when absent.
    started_on: str | None
    told: list[dict]  # one row for each worker whose runner started there
    outputs: list[str]  # the files a completed job leaves, as far as they are there


@dataclasses.dataclass
class Reading:
    """What one case left on disk at one moment."""

    #: The case's entry in ``queue.json``, or ``None`` once it has left.
    entry: dict | None
    #: ``queue.json``'s ``use`` of each of the case's GPUs.
    gpu_use: dict[int, str]
    #: The case's GPUs that some unfinished piece in the queue still has.
    gpus_taken: list[int]
    #: The record of the entry's run: ``run.yaml``, or a single job's record.
    record: dict | None
    #: A single job: every record of its kind in the experiment, by id (a cut-off job
    #: that runs again is a new run).
    records: dict[str, dict]
    #: Each recording's own list of the stand-in's runs, as ``recording.yaml`` holds it.
    recordings: dict[str, list[dict]]
    #: Every ``job.json`` of the case, in the order of their run directories.
    jobs: list[JobReading]
    #: The case's processes that are alive, by what they are.
    alive: dict[str, list[int]]
    #: The kinds of the live processes that hold the experiment.
    holders: list[str]
    #: Whether the experiment's lock says it was let go of; None when it has no lock.
    released: bool | None

    def piece(self, key: str) -> dict | None:
        """One piece of the case's entry, or ``None`` when the entry has left."""
        if self.entry is None:
            return None
        for piece in self.entry["steps"][0]["pieces"]:
            if piece["key"] == key:
                return piece
        raise AssertionError(f"the entry has no piece {key}")

    def jobs_of(self, key: str) -> list[JobReading]:
        """The jobs of one piece, in the order they were made."""
        return [job for job in self.jobs if job.key == key]

    def job_of(self, key: str) -> JobReading:
        """The one job of a piece that has exactly one."""
        (job,) = self.jobs_of(key)
        return job

    def per_recording(self, key: str) -> dict | None:
        return ((self.record or {}).get("per_recording") or {}).get(key)


# --------------------------------------------------------------------------- #
# a case
# --------------------------------------------------------------------------- #
@dataclasses.dataclass(eq=False)
class Case:
    """One step in one state, with its own experiment and its own GPUs.

    Attributes:
        key: The piece under test: the first recording, or ``job`` for a single job.
        others: The other recordings of a run over recordings.
        said: What the step's stand-in took from the real modules
            (``queue_combination_jobs.declared``).
        problem: Why the case is not where the test wants it; ``None`` while it is.
        at: What the case left at each moment a test took a reading (:meth:`read`).
    """

    scene: Scene
    name: str
    step: str
    state: str
    recordings: list[str]
    others_wait: bool
    points: dict[str, list[str]]
    gpus: list[int]
    said: dict = dataclasses.field(default_factory=dict)
    experiment: Path | None = None
    entry_id: str | None = None
    run_id: str | None = None
    run_dir: str | None = None
    blocker: dict | None = None
    rival: Case | None = None
    problem: str | None = None
    at: dict[str, Reading] = dataclasses.field(default_factory=dict)

    @property
    def per_recording(self) -> bool:
        return bool(self.recordings)

    @property
    def key(self) -> str:
        return self.recordings[0] if self.recordings else JOB_KEY

    @property
    def others(self) -> list[str]:
        return self.recordings[1:]

    @property
    def keys(self) -> list[str]:
        return self.recordings or [JOB_KEY]

    @property
    def uses_a_gpu(self) -> bool:
        return bool(self.said["uses_a_gpu"])

    @property
    def entry_dir(self) -> Path:
        """The run directory of the case's entry, where its points are."""
        return self.experiment / self.run_dir

    def check(self) -> None:
        """Fail the test that asserts on this case when the case could not be built,
        held or acted on."""
        assert self.problem is None, f"{self.name}: {self.problem}"

    def fail(self, problem: str) -> None:
        """Keep the first thing that went wrong with the case."""
        if self.problem is None:
            self.problem = problem

    # --- the points ----------------------------------------------------------------- #
    def reached(self, point: str, key: str | None = None) -> dict | None:
        """What the stand-in wrote when ``key`` reached ``point``; ``None`` before."""
        path = self.entry_dir / f"at-{point}-{key or self.key}"
        return read_json(path) if path.exists() else None

    def let_go(self, point: str | None = None, key: str | None = None) -> None:
        """Remove the points of the case: all of them, or those of one name, or of one
        piece. A stand-in waiting at one goes on."""
        if self.run_dir is None:
            return
        for path in self.entry_dir.glob("hold-*"):
            _hold, at, of = path.name.split("-", 2)
            if (point is None or at == point) and (key is None or of == key):
                atomic.unlink(path)

    def unblock(self) -> None:
        """Let the case's blocker go: the GPUs it holds become free."""
        if self.blocker is not None:
            owner = self if self.rival is None else self.rival
            held = owner.experiment / self.blocker["run_dir"]
            atomic.unlink(held / f"hold-running-{JOB_KEY}")

    # --- what it left --------------------------------------------------------------- #
    def cancel_marked(self, key: str | None = None) -> bool:
        """Whether a cancel has reached the job the piece ``key`` is running: its run
        directory holds the cancel marker."""
        key = key or self.key
        where = self.reached(self.state, key) if self.per_recording else {}
        if where is None:
            return False
        folder = self.experiment / where.get("run_dir", self.run_dir)
        return rundir.cancel_requested(folder)

    def read(self, moment: str | None = None) -> Reading:
        """Read what the case left on disk now; kept under ``moment`` when one is
        given."""
        reading = self.scene.read([self])[self]
        if moment is not None:
            self.at[moment] = reading
        return reading


# --------------------------------------------------------------------------- #
# a scene
# --------------------------------------------------------------------------- #
class Scene:
    """One queue folder with its scheduler, one copy of the code, and the cases of one
    test file. A context manager: whatever it started is stopped when it is left.

    Args:
        root: An empty folder of the test's own.
        keep_open: The surface keeps every experiment open, as an app does, until it
            is closed. Otherwise it lets go of each once it has added its run, as a
            command does.
    """

    def __init__(self, root: Path, *, keep_open: bool = False) -> None:
        self.root = Path(os.path.realpath(root))
        self.keep_open = keep_open
        self._deadline = time.monotonic() + SCENE_BUDGET_S
        #: Every process of the scene that was seen, by pid and start: its parent and
        #: its command line, which do not change while it lives.
        self._seen: dict[tuple[int, float], tuple[int, list[str]]] = {}
        self.cases: list[Case] = []
        self.surface: Surface | None = None
        self._surfaces: list[Surface] = []
        self.queue_dir: Path | None = None
        self.copies_dir: Path | None = None
        self.said: dict[str, dict] = {}
        self.cpu_slots: int | None = None
        #: What a test file found of the scene as a whole, by a name of its own.
        self.notes: dict[str, object] = {}
        self._slot_holder: dict | None = None
        for name in ("machine", "experiments", "logs"):
            (self.root / name).mkdir(parents=True)

    def __enter__(self) -> Scene:
        return self

    def __exit__(self, *_exc) -> None:
        self.stop()

    # --- the processes --------------------------------------------------------------- #
    def _env(self) -> dict[str, str]:
        """What a surface is started with, and so what every process of its runs gets:
        this scene's machine folder, its GPUs, its copies folder and the stand-ins."""
        env = local.inheritable_env(child_python.module_env())
        env.pop(codefiles.COPY_ENV, None)
        # The stand-ins and the surface are modules of the test tree.
        env["PYTHONPATH"] = os.pathsep.join(
            [env.get("PYTHONPATH", ""), str(_REPO)]
        ).strip(os.pathsep)
        env.update(
            {
                "DETAIL_CONFIG_DIR": str(self.root / "machine"),
                "DETAIL_CODE_COPIES_DIR": str(self.root / "code"),
                gpu_state.STATE_FILE_ENV: str(self.root / "gpus.json"),
                EXTRA_RUNNER_MODULES_ENV: JOBS_MODULE,
                # As tests/conftest.py sets them for every test: an idle scheduler
                # exits after a second, and the computer has four cores.
                "DETAIL_SCHEDULER_IDLE_EXIT_S": "1",
                "DETAIL_CPU_CORES": "4",
                # A stand-in computes nothing: one thread for each numeric library, so
                # that the scene's many processes do not each start a pool of them.
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            }
        )
        env.setdefault(experiment_lock.COMPUTER_ID_ENV, "7e577e577e57")
        env.setdefault(experiment_lock.COMPUTER_NAME_ENV, "test-computer")
        return env

    def start_surface(self) -> Surface:
        """Start a surface process: the app, or the next command a person runs. It
        becomes :attr:`surface`."""
        number = len(self._surfaces) + 1
        surface = Surface(
            self._env(), self.root / "logs" / f"surface_{number}.log", self._deadline
        )
        self._surfaces.append(surface)
        self.surface = surface
        self.queue_dir = Path(surface.hello["queue_dir"])
        self.copies_dir = Path(surface.hello["copies_dir"])
        self.said = surface.hello["declared"]
        return surface

    def close_surface(self) -> None:
        """The app closes: the surface ends by itself, and nothing else is told."""
        status = self.surface.close()
        assert status == 0, f"the surface ended with status {status}"
        self.surface = None

    def processes(self) -> dict[str, list[tuple[int, list[str]]]]:
        """Every live process of this scene, by what it is (``scheduler``,
        ``coordinator``, ``worker``, ``surface``, ``other``), each with its command
        line: every one of them has a folder of the scene on it.

        The folder is looked for without letter case where the system folds it: the
        queue spells an experiment in lower case on Windows, and a worker it started
        was not found. Where the Python of a virtual environment is a launcher (uv's on
        Windows) one start is two processes with one command line: it is listed once,
        under the launcher's pid, the one its starter was given. What is asked of a
        process is asked once, and the parents of all of them together: Windows reads
        the whole list of processes to say one parent, and with four scenes at a time
        asking for each, none got through its two minutes. A command line that one look
        cannot read is still known from the look before."""
        mark = os.path.normcase(str(self.root))
        surfaces = {s.pid for s in self._surfaces if s.alive()}
        mine: dict[int, tuple[int, list[str]]] = {
            pid: known
            for (pid, start), known in self._seen.items()
            if core_processes.process_start(pid) == start
        }
        parents: dict[int, int] | None = None
        for proc in psutil.process_iter(["pid", "cmdline"]):
            line = proc.info["cmdline"] or []
            if proc.pid == os.getpid() or proc.pid in mine:
                continue
            if any(mark in os.path.normcase(argument) for argument in line) or (
                proc.pid in surfaces
            ):
                start = core_processes.process_start(proc.pid)
                with contextlib.suppress(psutil.NoSuchProcess):
                    if os.name != "nt":
                        parent = proc.ppid()
                    else:
                        if parents is None or proc.pid not in parents:
                            parents = psutil._ppid_map()
                        parent = parents.get(proc.pid, 0)
                    mine[proc.pid] = (parent, line)
                    if start is not None and line:
                        self._seen[proc.pid, start] = mine[proc.pid]
        found: dict[str, list[tuple[int, list[str]]]] = {}
        for pid, (parent, line) in mine.items():
            if parent in mine and mine[parent][1][1:] == line[1:]:
                continue  # the Python its launcher started
            if _alive(pid):
                found.setdefault(_kind_of(line), []).append((pid, line))
        return found

    def kill(self, *kinds: str) -> None:
        """Kill every live process of these kinds outright, and wait until each is
        gone. With no kind, every process of the scene."""
        victims = [
            pid
            for kind, procs in self.processes().items()
            if not kinds or kind in kinds
            for pid, _line in procs
        ]
        for surface in self._surfaces:
            if surface.pid in victims:
                surface.kill()
        for pid in victims:
            _kill(pid)
        deadline = time.monotonic() + WAIT_S
        for pid in victims:
            while _alive(pid):
                assert time.monotonic() < deadline, f"process {pid} could not be killed"
                time.sleep(0.01)

    def kill_everything(self, between: Callable[[], None] | None = None) -> None:
        """Kill every Detail process of the scene outright, as a restart of the
        computer does.

        A real restart ends them together. Here the scheduler goes first and each
        run's coordinator before its workers, so that no process is left to record
        the death of another as a failure it saw: what is on disk is then what a
        restart leaves, whatever the timing. ``between`` is called once the scheduler
        and the coordinators are gone, for a test that lets a worker write its last
        status before it is killed too.

        No scheduler can start meanwhile (the scene has ``start.lock``): a worker that
        is still alive and reports its end leaves its request in the folder, for the
        scheduler the next command starts.
        """
        # No scheduler is started while they are being killed: a worker that reports
        # its end in these moments would start one, which would then see the others
        # die. Whoever starts a scheduler takes this lock first.
        with atomic.file_lock(self.queue_dir / queue_store.START_LOCK_FILENAME):
            self.kill("scheduler")
            self.kill("coordinator")
            if between is not None:
                between()
            self.kill()
        self.surface = None

    def stop(self) -> None:
        """Stop everything the scene started: every stand-in is let go, every surface
        closed, and whatever is still alive killed."""
        with contextlib.suppress(OSError):
            self.let_slot_holder_go()
        for case in self.cases:
            with contextlib.suppress(OSError):
                case.let_go()
                case.unblock()
        for surface in self._surfaces:
            surface.kill()
        self.kill()

    # --- the queue's file ------------------------------------------------------------ #
    def queue(self) -> dict:
        """``queue.json`` as it is now; an empty queue before there is one."""
        path = self.queue_dir / "queue.json"
        if not path.exists():
            return {"entries": [], "gpus": []}
        return read_json(path)

    def entry(self, entry_id: str | None, queue: dict | None = None) -> dict | None:
        queue = self.queue() if queue is None else queue
        for entry in queue.get("entries") or []:
            if entry.get("id") == entry_id:
                return entry
        return None

    # --- building -------------------------------------------------------------------- #
    def case(
        self,
        step: str,
        state: str,
        *,
        recordings: int = 2,
        others_wait: bool = False,
        others_at: str = "running",
        name: str | None = None,
        gpus_of: Case | None = None,
    ) -> Case:
        """Plan one case: ``step`` held in ``state``. Nothing is started before
        :meth:`hold`.

        Args:
            recordings: How many recordings a run over recordings has. The first is
                the piece under test.
            others_wait: The other recordings wait while the first is in its state:
                the run may use one GPU only, or is given one slot. Otherwise they are
                given what they need with the first, and wait at ``others_at``.
            others_at: The point the other recordings wait at once they run.
            gpus_of: Another case, added before this one, whose GPUs this case's run
                may use in place of GPUs of its own: the two runs then want the same
                GPUs, and the queue's order decides which is given them. A waiting
                case waits behind that case's blocker, and has none of its own.
        """
        number = len(self.cases)
        per_recording = step not in ("training", "analysis")
        ids = [f"recording_{n:03d}" for n in range(recordings)] if per_recording else []
        key = ids[0] if ids else JOB_KEY
        points: dict[str, list[str]] = {}
        if state != "waiting":
            points[key] = [state]
            if not others_wait:
                points.update({other: [others_at] for other in ids[1:]})
        case = Case(
            scene=self,
            name=name or f"{step}-{state}",
            step=step,
            state=state,
            recordings=ids,
            others_wait=others_wait,
            points=points,
            # Two GPUs of its own, whatever it uses of them; or another case's.
            gpus=[2 * number, 2 * number + 1] if gpus_of is None else gpus_of.gpus,
            rival=gpus_of,
        )
        self.cases.append(case)
        return case

    def _gpus_for(self, case: Case) -> list[int]:
        """The GPUs the case's run may use: one for a single job and for a run whose
        other recordings wait, else one for each recording."""
        if not case.uses_a_gpu:
            return []
        if not case.per_recording or case.others_wait:
            return case.gpus[:1]
        return case.gpus[: len(case.recordings)]

    def gather(
        self,
        sent: dict[Case, int],
        what: str,
        each_time: Callable[[], None] | None = None,
        refused: dict[Case, str] | None = None,
    ) -> dict[Case, object]:
        """The surface's answers to what was sent for each case (``Surface.send``),
        waited for together. A case whose request failed, or was not answered in time,
        keeps that as its problem; with ``refused``, what the surface raised is put
        there instead, for a test of a refusal. ``each_time`` is called while the
        answers are waited for: for a test that has to let a stand-in go before a call
        returns."""
        deadline = _within(self._deadline, WAIT_S)
        while not all(self.surface.answered(number) for number in sent.values()):
            if time.monotonic() > deadline:
                break
            if each_time is not None:
                each_time()
            time.sleep(_POLL_S)
        results = {}
        for case, number in sent.items():
            try:
                results[case] = self.surface.result(number, timeout=0.5)
            except SurfaceError as failed:
                if refused is None:
                    case.fail(f"could not {what}: {failed}")
                else:
                    refused[case] = str(failed)
        return results

    def tell_each(
        self,
        cases: Iterable[Case],
        do: str,
        what: Callable[[Case], dict],
        each_time: Callable[[], None] | None = None,
        refused: dict[Case, str] | None = None,
    ) -> dict[Case, object]:
        """Tell the surface to do one thing for each case that has no problem, all at
        once, and wait for the answers (:meth:`gather`). ``what`` gives each case's
        arguments."""
        sent = {
            case: self.surface.send(do, **what(case))
            for case in cases
            if case.problem is None
        }
        return self.gather(sent, do, each_time, refused)

    def hold(self) -> None:
        """Build every case and bring it to its state.

        In this order: the stand-in computer's GPUs; the surface; an experiment for
        each case; the queue paused, so that nothing is handed out while the runs are
        added; a blocker job for each run that must wait for a GPU; the CPU slots set
        to the number of pieces that need no GPU and should run; the runs added in the
        order that makes a waiting piece wait; the queue resumed, so that one hand-out
        gives everything in that order; and the wait until every case is in its state.
        The surface then lets go of its hold on the copy of the code, as a launch does
        once the queue has answered. Each case's reading is kept as ``held``.
        """
        gpu_readings.write(
            self.root / "gpus.json",
            *(gpu_readings.gpu(n) for n in range(max(2, 2 * len(self.cases)))),
        )
        surface = self.start_surface()
        for case in self.cases:
            case.said = self.said[case.step]
        made = self.gather(
            {
                case: surface.send(
                    "experiment",
                    name=case.name,
                    recordings=case.recordings,
                    parent=str(self.root / "experiments"),
                    keep_open=self.keep_open,
                )
                for case in self.cases
            },
            "make its experiment",
        )
        for case, answer in made.items():
            case.experiment = Path(answer["dir"])
        cases = [case for case in self.cases if case.problem is None]

        surface.call("ask", kind="pause_queue")
        waits_for_a_slot = [
            c for c in cases if not c.uses_a_gpu and (c.state == "waiting")
        ]
        split = [
            c
            for c in cases
            if not c.uses_a_gpu and c.state != "waiting" and c.others_wait and c.others
        ]
        assert len(split) <= 1, "one run at most can have a piece wait for a slot"
        # The pieces that need no GPU and should be running: every slot is theirs.
        slots = sum(
            1 if case.others_wait else len(case.keys)
            for case in cases
            if not case.uses_a_gpu and case.state != "waiting"
        )
        blockers = {
            case: surface.send(
                "block",
                experiment=str(case.experiment),
                name=f"blocker_{case.name}",
                gpus_given=self._gpus_for(case),
            )
            for case in cases
            if case.uses_a_gpu and case.state == "waiting" and case.rival is None
        }
        if waits_for_a_slot and not slots:
            # Nothing else has a slot: one job takes the only one, and holds it.
            holder = waits_for_a_slot[0]
            self._slot_holder = surface.call(
                "block", experiment=str(holder.experiment), name="slots", gpus_given=[]
            )
            self._slot_holder["experiment"] = str(holder.experiment)
            slots = 1
        for case, answer in self.gather(blockers, "add its blocker").items():
            case.blocker = answer
        for case in cases:
            if case.rival is not None:
                # It waits behind the blocker of the case whose GPUs it wants.
                case.blocker = case.rival.blocker
        self.cpu_slots = max(1, slots)
        surface.call("ask", kind="set", body={"cpu_slots": self.cpu_slots})
        # In the queue's order: the runs that take what they need; then the runs that
        # want another case's GPUs, each behind the case it wants them of; then the one
        # whose second piece finds no slot left; then the runs that find none at all.
        # The runs of one group are added at once, in no order: a run that must be
        # behind another is in a later group.
        last = split + waits_for_a_slot
        behind = [c for c in cases if c.rival is not None and c not in last]
        first = [c for c in cases if c not in last and c not in behind]
        for group in (first, behind, split, waits_for_a_slot):
            added = self.gather(
                {
                    case: surface.send(
                        "add",
                        experiment=str(case.experiment),
                        step=case.step,
                        recordings=case.recordings,
                        gpus_given=self._gpus_for(case),
                        points=case.points,
                    )
                    for case in group
                    if case.problem is None
                },
                "add its run",
            )
            for case, answer in added.items():
                case.entry_id = answer["entry_id"]
                case.run_id = answer["run_id"]
                case.run_dir = answer["run_dir"]
        surface.call("ask", kind="resume_queue")
        self.wait({case: case_is_held for case in cases}, "be in its state")
        surface.call("let_go")
        self.read_all("held")

    def set_cpu_slots(self, slots: int) -> None:
        """Change the queue's CPU slots: how many pieces that need no GPU run at once.
        With fewer than are running, a slot that comes free is given to nothing."""
        self.surface.call("ask", kind="set", body={"cpu_slots": slots})
        self.cpu_slots = slots

    def wait_for_a_tick(self) -> None:
        """Wait until the scheduler has made a whole tick from now on: it has applied
        a request sent now (the CPU slots set to what they are), and written its
        answer with everything else the tick did. After the next command has woken
        the queue, the pass after a restart is in the file by then."""
        self.set_cpu_slots(self.cpu_slots)

    def end_and_sweep(self) -> None:
        """What every file does last, once its cases have ended: wait for the
        scheduler to exit, then let a surface sweep the copies of the code, as the
        next launch would. What it found is in ``notes``: ``not at rest`` (why the
        scene did not come to rest, else ``None``) and ``swept at the end`` (the keys
        of the copies the sweep removed)."""
        try:
            self.wait_until_idle()
            self.notes["not at rest"] = None
        except AssertionError as stuck:
            self.notes["not at rest"] = str(stuck)
        surface = self.surface or self.start_surface()
        self.notes["swept at the end"] = surface.call("sweep")

    def let_slot_holder_go(self) -> None:
        """Let go of the job that holds the only CPU slot, when the scene has one."""
        if self._slot_holder is not None:
            held = Path(self._slot_holder["experiment"]) / self._slot_holder["run_dir"]
            atomic.unlink(held / f"hold-running-{JOB_KEY}")

    # --- waiting --------------------------------------------------------------------- #
    def wait(
        self,
        conditions: dict[Case, Callable[[Case, Look], bool]],
        what: str,
        timeout: float = WAIT_S,
        each_time: Callable[[], None] | None = None,
        required: bool = True,
    ) -> None:
        """Wait until each case's condition holds, all at once. A condition is called
        with its case and one look at the scene (:class:`Look`), shared by the cases.
        A case with a problem is not waited for; one whose condition does not hold in
        time gets the problem, unless the wait is not ``required``: then the test's
        own assertions say what is wrong. ``each_time`` is called before each look."""
        pending = {c: cond for c, cond in conditions.items() if c.problem is None}
        deadline = _within(self._deadline, timeout)
        while pending:
            if each_time is not None:
                each_time()
            look = Look(self)
            for case in [c for c, cond in pending.items() if cond(c, look)]:
                del pending[case]
            if not pending:
                return
            if time.monotonic() > deadline:
                for case in pending if required else ():
                    entry = self.entry(case.entry_id, look.queue)
                    case.fail(
                        f"did not {what} in {timeout:.0f} s; its entry in the queue: "
                        f"{json.dumps(entry)}"
                    )
                return
            time.sleep(_POLL_S)

    def settle(
        self,
        cases: Iterable[Case] | None = None,
        moment: str | None = "end",
        each_time: Callable[[], None] | None = None,
    ) -> None:
        """Wait until each case has ended (its entry has left the queue, its GPUs are
        free, none of its processes is alive and nothing holds its experiment), then
        keep each case's reading under ``moment``."""
        cases = list(self.cases if cases is None else cases)
        self.wait({c: self._has_ended for c in cases}, "end", each_time=each_time)
        if moment is not None:
            self.read_all(moment, cases)

    def _has_ended(self, case: Case, look: Look) -> bool:
        if self.entry(case.entry_id, look.queue) is not None:
            return False
        if case.blocker and self.entry(case.blocker["entry_id"], look.queue):
            return False
        # The scheduler's own word for each of its GPUs: given to nothing, and with no
        # process of a run that ended still on it.
        use = {row["index"]: row["use"] for row in look.queue.get("gpus") or []}
        if any(use.get(number, "free") != "free" for number in case.gpus):
            return False
        return not look.alive(case) and not _holders(case.experiment)

    def what_it_waited_for_is_free(self, case: Case, look: Look) -> bool:
        """A condition for :meth:`wait`: everything a waiting case waited for is free.
        Its blocker has ended, the job that held the only CPU slot has ended, and the
        scheduler reads the case's GPUs as free."""
        for blocker in (case.blocker, self._slot_holder):
            if blocker and self.entry(blocker["entry_id"], look.queue) is not None:
                return False
        use = {row["index"]: row["use"] for row in look.queue.get("gpus") or []}
        return all(use.get(number, "free") == "free" for number in case.gpus)

    def wait_until_idle(self, timeout: float = WAIT_S) -> None:
        """Wait until the queue is empty and no process of the scene but its surfaces
        is alive: the scheduler has exited."""
        deadline = _within(self._deadline, timeout)
        while True:
            left = {k: v for k, v in self.processes().items() if k != "surface"}
            if not left and not self.queue().get("entries"):
                return
            assert time.monotonic() < deadline, (
                f"the scene did not come to rest: {left}; the queue: "
                f"{json.dumps(self.queue().get('entries'))}"
            )
            time.sleep(_POLL_S)

    # --- reading --------------------------------------------------------------------- #
    def read_all(self, moment: str, cases: Iterable[Case] | None = None) -> None:
        """Keep a reading of each case (all of them by default) under ``moment``."""
        cases = [c for c in (self.cases if cases is None else cases) if c.run_dir]
        for case, reading in self.read(cases).items():
            case.at[moment] = reading

    def read(self, cases: list[Case]) -> dict[Case, Reading]:
        """What each of ``cases`` left on disk now, from one look at the queue's file
        and at the processes."""
        queue = self.queue()
        processes = self.processes()
        # One wait for them all: after a restart every lock is a killed process's, and a
        # wait for each of 24 cases took the scene past the two minutes a test has.
        settled_at = time.monotonic() + LET_GO_S
        return {case: _read(self, case, queue, processes, settled_at) for case in cases}

    def copy_keys(self) -> list[str]:
        """The copies of Detail's code in the scene's copies folder, by key."""
        if self.copies_dir is None or not self.copies_dir.is_dir():
            return []
        return sorted(
            path.name
            for path in self.copies_dir.iterdir()
            if path.is_dir() and (path / "detail").is_dir()
        )


def _within(scene_deadline: float, timeout: float) -> float:
    """When a wait of ``timeout`` seconds ends: no later than a moment after the
    scene's own budget of time has run out."""
    now = time.monotonic()
    return min(now + timeout, max(scene_deadline, now + 1.0))


class Look:
    """One look at a scene, shared by the cases that are waited for together:
    ``queue.json`` as it was read, and the scene's live processes, listed once and
    only when a case asks."""

    def __init__(self, scene: Scene) -> None:
        self._scene = scene
        self.queue = scene.queue()
        self._processes: dict | None = None

    @property
    def processes(self) -> dict[str, list[tuple[int, list[str]]]]:
        if self._processes is None:
            self._processes = self._scene.processes()
        return self._processes

    def entry(self, case: Case) -> dict | None:
        return self._scene.entry(case.entry_id, self.queue)

    def alive(self, case: Case) -> list[int]:
        """The live processes that have the case's experiment on their command line."""
        mark = str(case.experiment)
        return [
            pid
            for procs in self.processes.values()
            for pid, line in procs
            if any(mark in argument for argument in line)
        ]


# --------------------------------------------------------------------------- #
# reading one case
# --------------------------------------------------------------------------- #
def _kind_of(command_line: list[str]) -> str:
    for kind in ("scheduler", "coordinator", "worker"):
        if f"detail.executor.{kind}" in command_line:
            return kind
    if "detail.executor.distill_coordinator" in command_line:
        return "coordinator"
    if SURFACE_MODULE in command_line:
        return "surface"
    return "other"


def _alive(pid: int) -> bool:
    """Whether a process is alive: not gone, and not dead and waiting to be reaped.

    As the queue asks it. A look asks it of some 70 processes, and a ``status`` is read
    off the whole list of processes on Windows: a second a look, and four scenes at a
    time ran out of the two minutes a test has."""
    return pid > 0 and core_processes.process_start(pid) is not None


def _kill(pid: int) -> None:
    """Kill one process of a scene outright, and nothing the queue would call another
    process (``code_stand_in.kill_alone``). Each is the root of its own process group;
    one that is in this process's group is killed alone, since killing its group would
    end the test run."""
    try:
        if os.name != "nt" and os.getpgid(pid) == os.getpgid(0):
            psutil.Process(pid).kill()
            return
    except (ProcessLookupError, psutil.NoSuchProcess):
        return
    code_stand_in.kill_alone(pid)


def _holders(experiment: Path) -> list[str]:
    """The kinds of the live processes whose holder file is in the experiment's lock
    folder.

    ``holder_*.yaml``, as the lock itself lists them. A holder file is rewritten every
    few seconds through a file beside it (``holder_<id>_<pid>.yaml.<pid>.<hex>.tmp``),
    and ``holder_*`` read that one too while it was there: one process, counted twice.
    With ten copies of the app-closed file at once, 3 of 30 failed on a list with one
    ``worker`` or ``coordinator`` too many.
    """
    kinds = []
    lock_folder = experiment / experiment_lock.LOCK_DIRNAME
    for path in sorted(lock_folder.glob("holder_*.yaml")):
        try:
            held = read_yaml(path)
        except (OSError, yaml.YAMLError):
            continue  # being written, or just removed
        # As the lock asks it: a pid alone may be another process's by now. Windows gives
        # one out again within seconds, and a killed worker read as a live holder.
        if isinstance(held, dict) and not experiment_lock._holder_gone(path):
            kinds.append(str(held.get("kind")))
    return sorted(kinds)


def _read(
    scene: Scene, case: Case, queue: dict, processes: dict, settled_at: float
) -> Reading:
    experiment = case.experiment
    entry = scene.entry(case.entry_id, queue)
    taken = set()
    for each in queue.get("entries") or []:
        for step in each.get("steps") or []:
            for piece in step.get("pieces") or []:
                # Whatever a case did to it, a piece's GPUs by number are those it
                # holds the identity of (``tests/executor/test_piece_gpus.py``).
                held = [gpu["index"] for gpu in piece.get("granted_gpus") or []]
                assert held == (piece.get("gpus") or []), (case.name, piece)
                if piece.get("state") not in ("done", "cancelled"):
                    taken.update(piece.get("gpus") or [])
    use = {row["index"]: row["use"] for row in queue.get("gpus") or []}

    record, records = None, {}
    if case.per_recording:
        path = experiment / case.run_dir / "run.yaml"
        record = read_yaml(path) if path.exists() else None
    else:
        folder = (experiment / case.run_dir).parent
        for path in sorted(folder.glob("*/*.yaml")):
            if path.name in ("model.yaml", "analysis.yaml"):
                records[path.parent.name] = read_yaml(path)
        record = records.get(case.run_id)

    recordings = {}
    for recording_id in case.recordings:
        data = recording_store.read_recording(experiment / "recordings" / recording_id)
        recordings[recording_id] = [
            run
            for run in data.get(case.said["runs_key"]) or []
            if str(run.get("output", "")).startswith(case.said["module_id"])
        ]

    jobs = []
    for path in sorted(experiment.rglob("job.json")):
        folder = path.parent
        where = folder.relative_to(experiment)
        if where.parts[0] == BLOCKERS_DIRNAME:
            continue
        envelope = read_json(path)
        told = folder / "told.json"
        given = envelope.get("gpus")
        jobs.append(
            JobReading(
                run_dir=where.as_posix(),
                key=where.parts[1] if where.parts[0] == "recordings" else JOB_KEY,
                status=envelope["status"],
                error=envelope.get("error"),
                gpus=None if given is None else [gpu["index"] for gpu in given],
                pid=envelope.get("pid"),
                started_on=envelope.get("started_on"),
                told=read_json(told) if told.exists() else [],
                outputs=sorted(
                    name for name in case.said["parts"] if (folder / name).exists()
                ),
            )
        )

    mark = str(experiment)
    alive = {
        kind: sorted(pid for pid, line in procs if any(mark in arg for arg in line))
        for kind, procs in processes.items()
    }
    holder = experiment_lock.read_holder(experiment)
    # A process that lets go deletes its holder file and then marks the lock, so a
    # reading can fall between the two. One that was killed never marks it: that is
    # looked at again until ``settled_at``, and then believed.
    while (
        holder is not None
        and not holder.released
        and not _holders(experiment)
        and time.monotonic() < settled_at
    ):
        time.sleep(0.05)
        holder = experiment_lock.read_holder(experiment)
    return Reading(
        entry=entry,
        gpu_use={number: use.get(number, "missing") for number in case.gpus},
        gpus_taken=sorted(taken & set(case.gpus)),
        record=record,
        records=records,
        recordings=recordings,
        jobs=jobs,
        alive={kind: pids for kind, pids in alive.items() if pids},
        holders=_holders(experiment),
        released=None if holder is None else holder.released,
    )


# --------------------------------------------------------------------------- #
# when a case is in its state
# --------------------------------------------------------------------------- #
#: The steps in two scenes, for an action that makes every process of a scene busy at once
#: (everything killed and started again, or many runs given something): with all six steps
#: in one, that took a busy Windows computer the two minutes a test has.
STEPS_IN_TWO = (STEPS[:3], STEPS[3:])


def played_once(
    tmp_path_factory, name: str, play: Callable[[Scene, tuple[str, ...]], dict]
) -> Callable[[tuple[str, ...]], Scene]:
    """``steps -> Scene`` for a file's module fixture: ``play`` makes the scene of some
    steps and returns its cases, kept in ``notes["cases"]``. Each scene is played once, by
    the first test that asks for it, so that each has a test's time of its own. One that
    failed is not played again."""
    scenes: dict[tuple[str, ...], Scene | Exception] = {}

    def get(steps: tuple[str, ...]) -> Scene:
        if steps not in scenes:
            try:
                with Scene(tmp_path_factory.mktemp(name)) as made:
                    made.notes["cases"] = play(made, steps)
                    made.end_and_sweep()
                scenes[steps] = made
            except Exception as failed:
                scenes[steps] = failed
        scene = scenes[steps]
        if isinstance(scene, Exception):
            raise scene
        return scene

    return get


def case_is_held(case: Case, look: Look) -> bool:
    """Whether a case is in its state: every point it was given has been reached, and
    ``queue.json`` says of each piece what that state means there."""
    entry = look.entry(case)
    if entry is None:
        return False
    pieces = {piece["key"]: piece for piece in entry["steps"][0]["pieces"]}
    if case.state == "waiting":
        # Handed nothing by a hand-out that did hand out: it says why it waits.
        waits = (entry.get("waiting_for") or {}).get("code")
        owner = case if case.rival is None else case.rival
        blocked = case.blocker is None or bool(
            read_at(owner.experiment / case.blocker["run_dir"], "running", JOB_KEY)
        )
        return (
            blocked
            and waits in ("gpu", "cpu_slot")
            and all(piece["state"] == "waiting" for piece in pieces.values())
        )
    for key, points in case.points.items():
        for point in points:
            if case.reached(point, key) is None:
                return False
            if pieces[key]["state"] != queue_state(case, point):
                return False
    if case.others_wait:
        return all(pieces[other]["state"] == "waiting" for other in case.others)
    return True


def read_at(entry_dir: Path, point: str, key: str) -> dict | None:
    path = Path(entry_dir) / f"at-{point}-{key}"
    return read_json(path) if path.exists() else None


def queue_state(case: Case, point: str) -> str:
    """What ``queue.json`` says of a piece that waits at ``point``. A recording's piece
    is ``starting`` until its coordinator has started its worker; a single job's is
    ``running`` from the moment the scheduler has started its worker, which is before
    the worker has started the job."""
    if point == "starting" and case.per_recording:
        return "starting"
    return "running"


# --------------------------------------------------------------------------- #
# what every case asserts, whatever its action
# --------------------------------------------------------------------------- #
def assert_nothing_left(
    case: Case, reading: Reading, *, lock_let_go: bool = True
) -> None:
    """The case has ended: its entry has left the queue, its GPUs are free (no piece
    has them, and the scheduler's reading says so), none of its processes is alive,
    and no live process holds its experiment.

    Args:
        lock_let_go: The experiment's lock also says it was let go of. Not so when
            the last process that held the experiment was killed and none has opened
            it since: a killed process lets go of nothing.
    """
    assert reading.entry is None, f"{case.name}: its entry is still in the queue"
    assert reading.gpus_taken == [], f"{case.name}: GPUs still taken"
    assert set(reading.gpu_use.values()) == {"free"}, (case.name, reading.gpu_use)
    assert reading.alive == {}, f"{case.name}: processes left alive: {reading.alive}"
    assert reading.holders == [], f"{case.name}: the experiment is still held"
    if lock_let_go:
        released = reading.released
        if released is not True:
            # The reading was taken once no holder file was left (`_has_ended`). A
            # clean stop deletes the holder's file first and writes `released` after
            # (`experiment_lock._clean_stop`), so the reading can fall between the
            # two: 2 of 404 runs did, under load. The lock is asked again here, well
            # after the stop: what it says now is whether it was let go of.
            holder = experiment_lock.read_holder(case.experiment)
            released = None if holder is None else holder.released
        assert released is True, f"{case.name}: the lock was not let go of"


def assert_nothing_started(case: Case, reading: Reading) -> None:
    """The run is in the queue and nothing of it was ever given anything or started:
    every piece waits with no GPU, no grant and no process, no worker ran in any job
    folder, no recording lists a run of it, and its record says ``pending``."""
    assert reading.entry is not None, f"{case.name}: its entry left the queue"
    for piece in reading.entry["steps"][0]["pieces"]:
        assert piece["state"] == "waiting" and piece["gpus"] == [], piece
        assert piece["granted_at"] is None and piece["pid"] is None, piece
    assert all(job.told == [] for job in reading.jobs), reading.jobs
    assert all(runs == [] for runs in reading.recordings.values()), reading.recordings
    assert reading.record["status"] == "pending", reading.record


def assert_outputs_only_where_complete(case: Case, reading: Reading) -> None:
    """A job that completed left every file of its step; any other left none."""
    for job in reading.jobs:
        expected = sorted(case.said["parts"]) if job.status == "complete" else []
        assert (
            job.outputs == expected
        ), f"{case.name}: {job.run_dir} is {job.status} and holds {job.outputs}"


def assert_job_ran_on_what_it_was_given(case: Case, job: JobReading) -> None:
    """A job that started recorded its worker's pid and the GPUs the queue gave it:
    one of the case's own for a step that uses a GPU, none for one that does not."""
    assert job.pid is not None, f"{case.name}: {job.run_dir} records no pid"
    assert job.pid in [row["pid"] for row in job.told] or not job.told
    if case.uses_a_gpu:
        assert job.gpus is not None and len(job.gpus) == 1, (job.run_dir, job.gpus)
        assert job.gpus[0] in case.gpus, (job.run_dir, job.gpus, case.gpus)
    else:
        assert job.gpus == [], (job.run_dir, job.gpus)


def assert_pieces_complete(case: Case, reading: Reading, keys: Iterable[str]) -> None:
    """Each of these pieces ended complete: its last job, which ran on what the queue
    gave it and left its outputs; for a recording, its place in the run's record and
    its own list of runs."""
    for key in keys:
        assert reading.jobs_of(key), f"{case.name}: {key} never ran"
        job = reading.jobs_of(key)[-1]
        assert job.status == "complete", (case.name, key, job)
        assert job.error is None, (case.name, key, job.error)
        assert job.outputs == sorted(case.said["parts"]), (case.name, key, job)
        assert_job_ran_on_what_it_was_given(case, job)
        if case.per_recording:
            run_id = Path(job.run_dir).name
            assert reading.per_recording(key) == {
                "run_id": run_id,
                "status": "complete",
            }, (case.name, key, reading.per_recording(key))
            listed = {run["id"]: run["status"] for run in reading.recordings[key]}
            assert listed[run_id] == "complete", (case.name, key, listed)


def assert_run_complete(case: Case, reading: Reading) -> None:
    """The run ended complete: its record, every piece of it, and no output but a
    completed job's."""
    assert reading.record["status"] == "complete", (case.name, reading.record)
    assert_pieces_complete(case, reading, case.keys)
    assert_outputs_only_where_complete(case, reading)


def assert_ran_again_by_kind(
    case: Case, before: Reading, end: Reading, cut_off: Iterable[str]
) -> None:
    """A run a restart cut off was resumed, and ran again as its kind does
    (``DESIGN_PLAN.md`` §6 *Restarts*, on the resume): each cut-off recording from
    its start under a fresh per-recording id; a job that resumes (training) in its
    own folder; a job that cannot (analysis) as a new run with the same settings.

    Args:
        before: What the case left while it was cut off, before the resume.
        end: What it left once the run had ended.
        cut_off: The pieces the restart cut off.
    """
    cut_off = list(cut_off)
    if case.per_recording:
        _recordings_ran_again(case, before, end, cut_off)
    elif case.said["runs_again"]:
        _ran_again_as_a_new_run(case, end)
    else:
        _ran_again_in_its_own_folder(case, before, end)


def _recordings_ran_again(
    case: Case, before: Reading, end: Reading, cut_off: list[str]
) -> None:
    """A run over recordings: each cut-off recording ran again from its start under a
    fresh per-recording id, and its cut-off attempt is ``failed``."""
    assert end.record["status"] == "complete", end.record
    assert_pieces_complete(case, end, case.keys)
    for key in case.keys:
        earlier, after = before.jobs_of(key), end.jobs_of(key)
        if key in cut_off and earlier:
            # It had a job when it was cut off: that one failed, and a new one ran.
            (cut,), (again_cut, again) = earlier, after
            assert again_cut.run_dir == cut.run_dir != again.run_dir
            assert again_cut.status == "failed", again_cut
            assert again_cut.error == CUT_OFF_RECORDING, again_cut
            assert [run["status"] for run in end.recordings[key]] == [
                "failed",
                "complete",
            ], end.recordings[key]
        else:
            # It had no job yet (its check was running, or it waited), or it had
            # finished: one job.
            (only,) = after
            assert [run["status"] for run in end.recordings[key]] == ["complete"]
        assert [row["restarted"] for row in after[-1].told] == [False], after[-1]
    for job in end.jobs:
        # A cut-off attempt that was finishing had written its file before it was
        # killed; nothing else that did not complete left one.
        finishing = case.state == "finishing" and job.key == case.key
        if job.status != "complete" and not finishing:
            assert job.outputs == [], job


def _ran_again_in_its_own_folder(case: Case, before: Reading, end: Reading) -> None:
    """A job that resumes (training): the same run, in its own folder, by a worker
    started with ``--restarted``."""
    assert sorted(end.records) == [case.run_id], end.records
    assert_run_complete(case, end)
    (job,) = end.jobs
    assert job.run_dir == case.run_dir
    started_before = [row["restarted"] for row in before.job_of(case.key).told]
    assert started_before in ([], [False]), started_before
    assert [row["restarted"] for row in job.told] == [*started_before, True], job
    assert job.started_on is None, job  # its command line names its own folder


def _ran_again_as_a_new_run(case: Case, end: Reading) -> None:
    """A job that cannot run again into its own folder (analysis): a new run with the
    same settings, and the cut-off run ``failed``, naming it."""
    (new_id,) = sorted(set(end.records) - {case.run_id})
    said = RUN_AGAIN.format(new_id=new_id)
    cut, again = end.jobs
    assert Path(cut.run_dir).name == case.run_id and Path(again.run_dir).name == new_id
    assert (cut.status, cut.error) == ("failed", said), cut
    assert end.records[case.run_id]["status"] == "failed", end.records
    assert end.records[case.run_id]["error"] == said, end.records
    assert again.status == "complete" and again.error is None, again
    assert again.outputs == sorted(case.said["parts"]), again
    assert [row["restarted"] for row in again.told] == [True], again
    # The new run says itself which folder its worker was started on: the cut-off
    # run's, which a user may delete (``local._run_again_in``). No other job names one.
    assert (again.started_on, cut.started_on) == (cut.run_dir, None), (cut, again)
    assert_job_ran_on_what_it_was_given(case, again)
    assert end.records[new_id]["status"] == "complete", end.records
    # The settings are the cut-off run's.
    same = ("module_id", "recording_ids")
    assert {k: end.records[new_id][k] for k in same} == {
        k: end.records[case.run_id][k] for k in same
    }
    if case.state != "finishing":
        assert cut.outputs == [], cut


def assert_copy_went_last(scene: Scene, kept: list[str]) -> None:
    """The scene came to rest, and the first sweep after that removed the one copy of
    the code its runs had: ``kept``, the copies that were there while runs were
    unfinished (``Scene.end_and_sweep``)."""
    assert scene.notes["not at rest"] is None, scene.notes["not at rest"]
    assert len(kept) == 1, kept
    assert scene.notes["swept at the end"] == kept
    assert scene.copy_keys() == []


def rolled_up(reading: Reading) -> str:
    """What a processing run's record must say, given what it says of each recording:
    ``complete`` when every recording completed, ``running`` while one is active, else
    ``failed`` (``Experiment.cancel_run`` alone says ``cancelled``)."""
    statuses = [
        (reading.per_recording(key) or {}).get("status")
        for key in reading.record["recording_ids"]
    ]
    if any(status in ACTIVE_STATUSES or status is None for status in statuses):
        return "running"
    return "complete" if set(statuses) == {"complete"} else "failed"
