"""The job queue's scheduler (``DESIGN_PLAN.md`` §6 *The job queue*, *The scheduler
process*).

``python -P -m detail.executor.scheduler <queue_dir>``: a small background process, one
per queue folder. It applies the requests other processes write, in the order they were
sent; reads the computer's GPUs; hands them out in queue order; and starts each run's
first process from the run's own copy of Detail's code. It is the only writer of
``queue.json``.

**It runs no module's code.** It never imports anything under ``detail.pipeline`` and
never calls ``import_runner_modules``: every check and every record is made by the run's
own code, started from the run's copy. So the version of the scheduler's code does not
matter to a run (guard: ``tests/executor/test_scheduler_seam.py``).

**Each tick is nine steps, in one order** (:meth:`Scheduler.tick`), and three rules
follow from that order:

- a request file is deleted only after the write of ``queue.json`` that records its
  effect and its answer, and a request whose id already has an answer is skipped: a
  request is applied at most once, and a tick that stops half way loses none;
- a piece is ``starting`` in ``queue.json``, with its GPUs, before its process is
  started: a scheduler that dies in between leaves a ``starting`` piece with no pid,
  never a process nothing knows about. Each GPU is there with its uuid and its name
  (:func:`_hold_gpus`), so a process started later is started on what was given and
  needs no reading of that moment;
- a ``starting`` piece with no pid is never simply started again: the scheduler first
  looks for its process.

**What it does not know, it keeps and does not act on.** ``queue.json`` passes between
schedulers that run different copies of Detail. The file is held in memory as it was
read and written back whole, so a key this scheduler does not know is kept. An entry
that holds a value this scheduler does not know, in a member that says what a scheduler
must do, is never given anything, started, cut off or settled (:func:`knows`).

**Why a process could not be started is kept, not written.** The scheduler writes no
record of a run. An entry whose first process cannot be started (its copy is gone, its
saved environment is missing, it names no run directory, the start fails) has nothing
left to run and leaves the queue in the tick that tried, so the reason is kept in
``queue.json``'s ``not_started`` for ``queue_store.NOT_STARTED_KEEP_S``, and reconcile
copies it into the run's record (``queue_store.not_started``).

**Kept thin for tests.** ``main`` is the copy guard, then a :class:`Scheduler` whose
``start``, ``tick`` and ``stop`` hold everything else, so a test can drive the rules in
its own process. The one call that starts a process is a name of this module's own
(``_start_process``), as is the one that starts the next scheduler at an exit.
"""

from __future__ import annotations

import contextlib
import enum
import json
import os
import shutil
import sys
import threading
import time
from collections.abc import Callable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from datetime import datetime
from datetime import timezone
from pathlib import Path

import pydantic

from detail.configs.queue import QueueSettings
from detail.core import atomic
from detail.core import codefiles
from detail.core import gpu_state
from detail.core import gpus
from detail.core import processes
from detail.core import records as core_records
from detail.core.errors import CodeCopyMissingError
from detail.core.errors import GrantIdentityError
from detail.core.errors import NewerFormatError
from detail.core.errors import StoredFormatError
from detail.core.utils import utc_timestamp
from detail.executor import local
from detail.executor import rundir
from detail.storage import code_copies
from detail.storage import experiment_lock
from detail.storage import queue_store
from detail.storage import records
from detail.storage import runs as runs_store
from detail.storage.code_copies import CodeCopy

SCHEDULER_TICK_S = 0.5  # one pass of the loop, whatever arrives
#: Between two passes, how often the requests folder is looked at. A request that has
#: arrived starts a pass at once.
REQUEST_LOOK_S = queue_store.REQUEST_LOOK_S
GPU_READ_S = 2  # how often the GPUs are read
GPU_READ_TIMEOUT_S = gpu_state.GPU_READ_TIMEOUT_S  # a read this long: UNREADABLE
SCHEDULER_LOCK_TRY_S = 2  # how long a starting scheduler tries scheduler.lock
SCHEDULER_IDLE_EXIT_S = 30  # idle this long, it exits
QUEUE_PREV_S = 60  # queue.prev.json is at most this old
SCHEDULER_LOG_MAX_BYTES = 5 * 1024 * 1024
PROGRESS_EVERY_S = 2  # a progress request sets an entry's text at most this often
QUEUE_READ_TRY_S = 5  # how long a starting scheduler tries a queue.json it is refused
REQUEST_READ_TRY_S = 30  # how long a request whose read is refused is tried again
#: An experiment whose hold took longer than a tick to fail is left alone for this many
#: times as long, so that it takes at most a tenth of the scheduler's time.
SLOW_HOLD_REST = 10

#: Read at start: replaces :data:`SCHEDULER_IDLE_EXIT_S`. The seam that lets a test's
#: scheduler exit soon.
IDLE_EXIT_ENV = "DETAIL_SCHEDULER_IDLE_EXIT_S"

#: What a sender is told when it asks for something this scheduler's Detail is too old
#: to do: a request with a higher number, a kind or a value it does not know.
OLDER_QUEUE_TEXT = (
    "The queue on this computer is run by an older Detail that is still finishing its "
    "work, and it cannot do this. Try again when that work is done."
)
#: The requests that change an entry the user sees. In a tick that makes the pass after
#: a restart they are applied after it: the pass is what finds out that a run was cut
#: off, and a resume applied before it resumed nothing (:meth:`Scheduler._after_restart`).
_AFTER_THE_PASS = frozenset(
    {"resume_queue", "resume_entry", "pause_entry", "start_anyway", "move", "remove"}
)
#: Why a piece ended, when its process is gone and left no status of its own.
STOPPED_TEXT = "the process stopped without reporting (it may have been killed)"
#: Why the pieces of a run that had not started ended, when the run's coordinator died.
COORDINATOR_STOPPED_TEXT = "not run: the run's coordinator stopped"
#: Why the pieces of an entry whose step names no run directory ended.
NO_RUN_DIR_TEXT = "the entry names no run directory"
#: Why a piece ended, when the environment its launch saved for its entry is not there,
#: cannot be read or holds no variable. ``{path}`` is the file in the queue folder.
#: It names no folder: the text is copied into the run's record, which holds no path of
#: this computer. The log line beside it says where the file should be.
ENV_MISSING_TEXT = "this run's saved environment is missing. Start the run again."
#: A piece's member once a restart cut it off. It stays on the piece while the piece
#: waits again after a resume, and is how the scheduler knows to start a single job's
#: worker with ``--restarted``.
WAS_CUT_OFF = queue_store.WAS_CUT_OFF
#: A piece's member that carries a cancel of one recording that came while the piece
#: was ``starting`` (``_apply_cancel``).
CANCEL_REQUESTED = queue_store.CANCEL_REQUESTED

#: The one call that starts a process of a run, and the one that starts the scheduler
#: that takes over at an exit. Names of this module's own, so a test can stand in.
_start_process = local.start_detached
_start_scheduler = local.start_scheduler

_QUEUE_FORMAT = "queue_file"
_REQUEST_FORMAT = "queue_request"
#: How far a process's start may be from the one a record gives for its pid.
_START_SLACK_S = 1.0
#: For how long after a process of a GPU piece was found gone a reading may still list
#: it, with its memory. A process reads as gone (a zombie) from the moment its first
#: thread has ended, and the driver lists it until its memory is given back: 0.21 s
#: and 0.26 s later for 4.3 GB on a 2080 Ti, measured under load.
GONE_GPU_PROCESS_S = 5.0

# The values format 1 gives the members that say what a scheduler must do. A value
# outside its list was written by a newer Detail. ``chain``, the step states ``waiting``
# and ``checking`` and the piece state ``left_out`` are in the format and belong to
# chains of steps, a later feature: this scheduler does not know them either.
_ENTRY_KINDS = ("run", "job", "distill")
_PLACES = ("local",)
_STEP_KINDS = ("processing", "analysis", "dataset", "model", "export", "distill")
_STEP_STATES = ("ready", "done")
_PIECE_STATES = ("waiting", "starting", "running", "done", "cut_off", "cancelled")
#: The request kinds chains will send. Refused with the *Older queue* text.
_LATER_KINDS = ("reserved", "checked", "replace_step")

_ACTIVE = ("starting", "running")
_ENDED = queue_store.ENDED_STATES
#: The states in which a piece is at work on nothing. In any other state, one this
#: scheduler does not know included, it may be at work on its recording.
_NOT_AT_WORK = ("waiting", "cut_off", *_ENDED)
_TERMINAL = ("complete", "failed", "cancelled", "partial")

#: The module each kind of entry is started as, and the name of its log in the run's
#: folder. The scheduler imports no pipeline module, so it has no registry to ask.
_WORKER = ("detail.executor.worker", rundir.LOG_FILENAME)
_COORDINATORS = {
    "run": ("detail.executor.coordinator", rundir.COORDINATOR_LOG_FILENAME),
    "distill": (
        "detail.executor.distill_coordinator",
        rundir.COORDINATOR_LOG_FILENAME,
    ),
}


def _say(text: str) -> None:
    """One line in ``scheduler.log``: this process's output goes there.

    A line the system refuses is lost and raises nothing. The log is on the disk
    ``queue.json`` is on, so the line that says a full disk stopped a write would
    otherwise end the scheduler that had just survived it.
    """
    with contextlib.suppress(OSError):
        print(f"{utc_timestamp()} {text}", file=sys.stderr, flush=True)


class _Written(enum.Enum):
    """What came of :meth:`Scheduler._write_if_changed`. The last two are told apart
    by every caller: one ends the scheduler and the other must not."""

    YES = "the file holds what this scheduler holds"
    TAKEN = "another scheduler took the queue: this one stops"
    REFUSED = "the system refused the write: the next tick writes again"


def _on_windows() -> bool:
    """Read through a name of this module's own, so a test can set it."""
    return os.name == "nt"


def _exit_text(code: int) -> str:
    """How a process ended, for the log: by a signal where ``Popen`` gives one (a
    negative code), else its exit code, in hex as well where it is a status Windows
    gives a crash (``0xC0000005``)."""
    if code < 0:
        return f"was ended by signal {-code}"
    if code > 255:
        return f"ended with exit code {code} (0x{code:08X})"
    return f"ended with exit code {code}"


def _whole(value: object) -> bool:
    """Whether ``value`` is a whole number (and not ``True`` or ``False``)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _seconds_since(at: object, now: datetime) -> float | None:
    """How long before ``now`` the time ``at`` was, as ``utc_timestamp()`` writes one.
    ``None`` for what is no such time."""
    try:
        written = datetime.strptime(str(at), "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return None
    return (now - written.replace(tzinfo=timezone.utc)).total_seconds()


# --------------------------------------------------------------------------- #
# the queue's one writer
# --------------------------------------------------------------------------- #
def write_queue_file(path: Path, queue: Mapping) -> None:
    """Write ``queue.json``: the one place any process does, through the record doorway.

    The scheduler holds the whole file in memory, as it was read, and writes it back
    whole, so every key and every entry it does not know is kept unchanged.
    """
    records.write_record(path, "queue_file", queue)


def rotate_log(folder: Path) -> bool:
    """Rename a ``scheduler.log`` over :data:`SCHEDULER_LOG_MAX_BYTES` to
    ``scheduler.log.1``, replacing an older one. For a starting scheduler, and for
    whoever starts one: Windows does not rename a file a process has open, and a
    scheduler's own output is already going to its log when it starts.

    Returns:
        Whether the log was renamed.
    """
    log = folder / queue_store.SCHEDULER_LOG_FILENAME
    try:
        if log.stat().st_size <= SCHEDULER_LOG_MAX_BYTES:
            return False
        atomic.replace(log, folder / queue_store.SCHEDULER_LOG_BEFORE_FILENAME)
    except OSError:
        return False
    return True


def _rotate_own_log(folder: Path) -> None:
    """A starting scheduler's own rename of its log. After it, this process's output
    still goes to the renamed file, so it is pointed at a new ``scheduler.log``."""
    if _on_windows():
        return  # its own output holds the log open: whoever started it renamed it
    before = folder / queue_store.SCHEDULER_LOG_BEFORE_FILENAME
    if not rotate_log(folder):
        return
    renamed = before.stat()
    try:
        mine = [
            fd
            for fd in (sys.stdout.fileno(), sys.stderr.fileno())
            if os.path.samestat(os.fstat(fd), renamed)
        ]
    except OSError:  # an output that is no file: it was not the log
        return
    if not mine:
        return
    sys.stdout.flush()
    sys.stderr.flush()
    with rundir.open_log(folder, queue_store.SCHEDULER_LOG_FILENAME) as log:
        for fd in mine:
            os.dup2(log.fileno(), fd)


# --------------------------------------------------------------------------- #
# what this scheduler knows
# --------------------------------------------------------------------------- #
def _allowed_known(allowed: object) -> bool:
    if allowed == "any":
        return True
    if not isinstance(allowed, list):
        return False
    return allowed == ["mps"] or all(_whole(number) for number in allowed)


def knows(entry: object) -> bool:
    """Whether every member of ``entry`` that says what a scheduler must do holds a
    value this scheduler knows.

    An entry it does not know is kept in ``queue.json`` as it is and never acted on:
    none of its pieces is given a GPU, started, cut off or settled, and no experiment
    is held for it. An ``add`` of such an entry is refused.
    """
    if not isinstance(entry, Mapping):
        return False
    if entry.get("kind") not in _ENTRY_KINDS or entry.get("place") not in _PLACES:
        return False
    steps = entry.get("steps")
    if not isinstance(steps, list):
        return False
    for step in steps:
        if not isinstance(step, Mapping):
            return False
        if step.get("kind") not in _STEP_KINDS:
            return False
        if step.get("state") not in _STEP_STATES:
            return False
        if not _allowed_known(step.get("allowed_gpus")) or step.get("unfit_gpus"):
            return False
        pieces = step.get("pieces")
        if not isinstance(pieces, list):
            return False
        for piece in pieces:
            if not isinstance(piece, Mapping):
                return False
            if piece.get("state") not in _PIECE_STATES:
                return False
    return True


def _entry_problem(entry: Mapping) -> str | None:
    """What an ``add``'s entry lacks to be an entry at all, or ``None``."""
    for name in ("id", "kind", "experiment_dir", "label"):
        if not isinstance(entry.get(name), str) or not entry[name]:
            return f"its entry has no {name}"
    if not isinstance(entry.get("launch"), Mapping):
        return "its entry has no launch"
    steps = entry.get("steps")
    if not isinstance(steps, list) or not steps:
        return "its entry has no steps"
    for step in steps:
        if not isinstance(step, Mapping) or not _whole(step.get("index")):
            return "a step of its entry has no index"
        pieces = step.get("pieces")
        if not isinstance(pieces, list) or not pieces:
            return f"step {step['index']} of its entry has no pieces"
        for piece in pieces:
            if not isinstance(piece, Mapping) or not isinstance(piece.get("key"), str):
                return f"a piece of step {step['index']} has no key"
            if not _whole(piece.get("gpus_wanted")):
                return f"piece {piece['key']} has no gpus_wanted"
    return None


def _steps(entry: Mapping) -> list[dict]:
    """The steps of any entry. A member that is no list gives none."""
    steps = entry.get("steps")
    if not isinstance(steps, list):
        return []
    return [step for step in steps if isinstance(step, dict)]


def _pieces(step: Mapping) -> list[dict]:
    """The pieces of any step. A member that is no list gives none."""
    pieces = step.get("pieces")
    if not isinstance(pieces, list):
        return []
    return [piece for piece in pieces if isinstance(piece, dict)]


def _all_pieces(entry: Mapping) -> Iterator[tuple[dict, dict]]:
    """Each ``(step, piece)`` of an entry, in order."""
    for step in _steps(entry):
        for piece in _pieces(step):
            yield step, piece


def _gpu_numbers(piece: Mapping) -> list[int]:
    """The GPU numbers a piece lists, of any entry. A member that is no list gives
    none, and what is no whole number in it is left out."""
    listed = piece.get("gpus")
    if not isinstance(listed, list):
        return []
    return [number for number in listed if _whole(number)]


def _hold_gpus(
    piece: dict, given: Sequence[gpu_state.GpuState | gpus.GrantedGpu]
) -> None:
    """Write which GPUs ``piece`` has: those of ``given``, as the reading they were
    given by has them (or, after a repair of the queue, as the worker on them wrote
    them), or none for a piece that has none (any more).

    **The one place that writes a piece's ``gpus`` and its ``granted_gpus``**, both
    from the one list: the identity of each GPU (number, uuid, name), and the numbers
    of those same rows, which is what every scheduler counts by and what a person is
    shown. Written apart, the two could name different GPUs, and a worker would be
    started on a GPU that is not counted as taken. The identity is kept because a
    piece's worker is started after the give, when the reading may have failed
    (``queue_store.granted_gpus``; guard: ``tests/executor/test_piece_gpus.py``).
    """
    held = [{"index": gpu.index, "uuid": gpu.uuid, "name": gpu.name} for gpu in given]
    piece[queue_store.GRANTED_GPUS] = held
    piece["gpus"] = [row["index"] for row in held]


def _best_first(gpu: gpu_state.GpuState, interactive: set[int]) -> tuple:
    """The order in which a piece is given one of several GPUs: one with no interactive
    tool of Detail on it first, then the one with the most free memory."""
    return (
        any(process.pid in interactive for process in gpu.compute_processes),
        -(gpu.memory_total_bytes - gpu.memory_used_bytes),
        gpu.index,
    )


def _acts_on_what_the_pass_finds(request: Mapping | None) -> bool:
    if request is None:
        return False
    if request.get("kind") in _AFTER_THE_PASS:
        return True
    body = request.get("body")
    one_recording = isinstance(body, Mapping) and body.get("recording_id") is not None
    return request.get("kind") == "cancel" and one_recording


def _reason(code: str, text: str) -> dict:
    return {"code": code, "text": text}


def _open_on(computer: str | None) -> dict:
    """The waiting reason for an experiment that another computer has open."""
    return _reason(
        "other_computer",
        f"paused: this experiment is now open on {computer or 'another computer'}",
    )


# --------------------------------------------------------------------------- #
# the GPUs, read off the tick
# --------------------------------------------------------------------------- #
class _GpuWatch:
    """Reads the GPUs on a thread of its own, every :data:`GPU_READ_S`, and keeps the
    last reading for the tick: a read never runs inside a tick.

    One ``GpuReader`` keeps the driver's library open for the scheduler's life. A read
    that has not returned after :data:`GPU_READ_TIMEOUT_S` makes the reading
    ``READ_TOO_LONG`` until one returns. A read that raises makes the reading
    ``UNREADABLE`` with the error's text, and the thread reads again: no error of a
    read ends it.

    Args:
        reader: What is read.
        log: What a line for ``scheduler.log`` is given to: an error of a read, once
            for each text.
    """

    def __init__(
        self, reader: gpu_state.GpuReader, log: Callable[[str], None] = _say
    ) -> None:
        self._reader = reader
        self._log = log
        self._logged: set[str] = set()
        self._lock = threading.Lock()
        self._read = threading.Condition(self._lock)
        self._wake = threading.Event()
        self._stopped = False
        self._last: gpu_state.GpuReading | None = None
        self._last_began = float("-inf")
        self._reading_since: float | None = None
        self._reads = 0
        self._thread = threading.Thread(
            target=self._run, name="detail-gpu-reader", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        while True:
            with self._lock:
                if self._stopped:
                    return
                self._reading_since = time.monotonic()
                began = self._reading_since
            reading, failed = self._read_once()
            with self._read:
                self._last = reading
                self._last_began = began
                self._reading_since = None
                self._reads += 1
                self._read.notify_all()
            if failed is not None:
                self._log_once(failed)
            self._wake.wait(GPU_READ_S)
            self._wake.clear()

    def _log_once(self, error: str) -> None:
        """Write an error of a read to the log, the first time it is met."""
        if error in self._logged:
            return
        try:
            self._log(f"the GPUs could not be read: {error}")
        except Exception:
            # The same boundary: a log that cannot be written (a full disk) must not
            # end the thread either. The error is said at the next read that meets it.
            return
        self._logged.add(error)

    def _read_once(self) -> tuple[gpu_state.GpuReading, str | None]:
        """One read: ``(reading, None)``, or an ``UNREADABLE`` reading with the text of
        the error that the read raised, and that text."""
        try:
            return self._reader.read(), None
        except Exception as raised:
            # The isolation boundary of this thread. Whatever a read raises (the
            # driver's library, or the test seam naming a file with no reading), the
            # thread goes on: one that ended here would leave "a read is running" set,
            # and the scheduler without a reading of its GPUs for the rest of its life.
            text = str(raised) or type(raised).__name__
            unreadable = gpu_state.GpuReadingState.UNREADABLE
            return gpu_state.GpuReading(unreadable, error=text), text

    def read_now(self, timeout_s: float) -> None:
        """Ask for a read at once and wait for it, at most ``timeout_s``."""
        with self._read:
            wanted = self._reads + (2 if self._reading_since is not None else 1)
            self._wake.set()
            self._read.wait_for(lambda: self._reads >= wanted, timeout=timeout_s)

    def latest(self) -> tuple[gpu_state.GpuReading, float]:
        """The last reading, or ``READ_TOO_LONG`` while a read is taking too long or
        none has returned yet, and when the read that gave it began
        (``time.monotonic``): a process that ended after then may still be in it.
        ``-inf`` with ``READ_TOO_LONG``."""
        with self._lock:
            since = self._reading_since
            if since is not None and time.monotonic() - since > GPU_READ_TIMEOUT_S:
                return gpu_state.READ_TOO_LONG, float("-inf")
            if self._last is None:
                return gpu_state.READ_TOO_LONG, float("-inf")
            return self._last, self._last_began

    def stop(self) -> None:
        with self._lock:
            self._stopped = True
        self._wake.set()
        self._reader.close()  # never waits for a read that hangs


class _LockTaken(Exception):
    """Another process has the lock."""


def _taken() -> None:
    """For a lock that is not waited for."""
    raise _LockTaken


# --------------------------------------------------------------------------- #
# the scheduler
# --------------------------------------------------------------------------- #
class Scheduler:
    """One queue folder's scheduler: :meth:`start`, then :meth:`tick` until it returns
    false, then :meth:`stop`. :meth:`run` is that loop.

    Args:
        queue_dir: The queue folder. It is the folder ``queue_store.queue_dir()`` gives
            in this process: ``main`` sets ``DETAIL_QUEUE_DIR`` to it.
        log: What a line for ``scheduler.log`` is given to. Default: standard error,
            which is the log in a started scheduler.
    """

    def __init__(
        self, queue_dir: Path | str, *, log: Callable[[str], None] | None = None
    ) -> None:
        self.dir = Path(queue_dir)
        self.queue: dict = {}
        self._log = log or _say
        self._locks = contextlib.ExitStack()
        self._me: dict = {}
        self._code_key: str | None = None
        self._written: str | None = None
        self._idle_exit_s = float(SCHEDULER_IDLE_EXIT_S)
        self._idle_since: float | None = None
        self._restart_pass = False
        # Whether the queue was put back from an earlier copy (:meth:`_rebuild`):
        # only then can the file be older than the processes of its runs.
        self._rebuilt = False
        self._watch: _GpuWatch | None = None
        self._reading = gpu_state.READ_TOO_LONG
        # Experiments: those this scheduler holds, those it could not take (with the
        # reason their entries wait for), and those whose hold the keeper found lost.
        self._held: set[str] = set()
        self._not_taken: dict[str, dict] = {}
        # An experiment whose hold was slow to fail -> when it is tried again.
        self._hold_again: dict[str, float] = {}
        self._lost: set[str] = set()
        self._lost_lock = threading.Lock()
        # What one tick decides and the next steps of the same tick read.
        self._reasons: dict[tuple[str, object, str], dict] = {}
        self._just_given: set[tuple[str, object, str]] = set()
        # The GPU another program is using that a waiting piece would be given.
        self._busy_gpu: dict[tuple[str, object, str], int] = {}
        self._seen_requests: set[str] = set()
        # The names of the request files the last tick found in the folder: the look
        # between two ticks asks only whether there is one that is not among them.
        self._listed_requests: frozenset[str] = frozenset()
        # As text, worked out once: the look is made fifty times a second.
        self._requests_dir = os.fspath(self.dir / queue_store.REQUESTS_DIRNAME)
        # When the next full tick is due, whatever arrives before it (monotonic).
        self._tick_due = 0.0
        # The name of a request file whose read the system refuses -> since when.
        self._refused_reads: dict[str, float] = {}
        # Kept between ticks, and lost with the process: nothing depends on them after
        # a restart.
        self._believed: dict[int, float] = {}
        # (pid, mark) -> the start of a live process that was asked about and is not
        # the one the mark names: the pid is another program's now.
        self._not_ours: dict[tuple[int, str], float] = {}
        # pid -> (its start, the GPUs its piece was given): the processes that keep
        # their GPUs taken until they are gone, whatever became of their piece.
        self._gpu_processes: dict[int, tuple[float, frozenset[int]]] = {}
        # pid -> when one of those was found gone (``time.monotonic``). A reading that
        # began before then, or up to GONE_GPU_PROCESS_S after, may still list it, and
        # there its memory is Detail's own.
        self._gone_gpu_processes: dict[int, float] = {}
        #: Each process this scheduler started that has not been seen ended: its
        #: ``Popen``, its entry's id and its module (:meth:`_note_ended_children`).
        self._children: list[tuple] = []
        self._progress_at: dict[str, float] = {}
        self._progress_text: dict[str, str] = {}
        self._cut_order: dict[str, int] = {}
        self._resumed_first: set[str] = set()
        self._said: set[str] = set()
        # The environment files of entries that left, deleted once the file says so.
        self._env_files_to_delete: list[Path] = []
        # Whether the last write of ``queue.json`` failed: said once, not every tick.
        self._write_failing = False
        self._stopped = False

    # ------------------------------------------------------------------ start
    def start(self) -> int | None:
        """Take the queue: the lock, the file, this scheduler's name in it.

        Returns:
            ``None`` when this scheduler now runs the queue. Else the status to exit
            with: 0 when another scheduler has the folder, 1 when ``queue.json`` was
            written by a newer Detail.
        """
        for folder in (
            self.dir,
            self.dir / queue_store.REQUESTS_DIRNAME,
            self.dir / queue_store.ENV_DIRNAME,
        ):
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            self._take_lock()
        except _LockTaken:
            self._log("another scheduler runs this queue; this one is not needed")
            return 0
        _rotate_own_log(self.dir)
        named = os.environ.get(IDLE_EXIT_ENV)
        self._idle_exit_s = float(named) if named else float(SCHEDULER_IDLE_EXIT_S)
        try:
            self._restart_pass = self._read_at_start()
        except NewerFormatError:
            # Not the "cannot be read" case: a newer Detail's scheduler wrote it, and
            # only a newer Detail may write it again.
            self._log(OLDER_QUEUE_TEXT)
            self._locks.close()
            return 1
        self._fill_top()
        self._drop_old_not_started()
        self._name_myself()
        # At once: whoever started this scheduler waits for the file to name it, and
        # from here on the file's last scheduler is one that did not exit yet.
        path = self.dir / queue_store.QUEUE_FILENAME
        write_queue_file(path, self.queue)
        self._note_cut_order()
        experiment_lock.on_hold_lost(self._hold_lost)
        self._watch = _GpuWatch(gpu_state.GpuReader(), self._log)
        self._watch.start()
        self._watch.read_now(GPU_READ_TIMEOUT_S)
        self._take_reading()
        self._delete_stale_env_files()
        write_queue_file(path, self.queue)
        self._written = json.dumps(self.queue, sort_keys=True)
        self._log(
            f"scheduler {self._me['pid']} started for {self.dir}"
            + (": after a restart" if self._restart_pass else "")
        )
        return None

    def _take_lock(self) -> None:
        """``scheduler.lock``, kept for this scheduler's life. Tried for
        :data:`SCHEDULER_LOCK_TRY_S`, so a sender's short look at the lock never makes
        a new scheduler give up."""
        give_up_at = time.monotonic() + SCHEDULER_LOCK_TRY_S

        def waiting() -> None:
            if time.monotonic() >= give_up_at:
                raise _LockTaken

        self._locks.enter_context(
            atomic.file_lock(
                self.dir / queue_store.SCHEDULER_LOCK_FILENAME, waiting=waiting
            )
        )

    def _read_at_start(self) -> bool:
        """Read ``queue.json`` into ``self.queue``. Returns whether what was found is
        to be treated as after a restart: the last scheduler did not exit cleanly.

        Raises:
            NewerFormatError: a newer Detail's scheduler wrote the file.
        """
        path = self.dir / queue_store.QUEUE_FILENAME
        give_up_at = time.monotonic() + QUEUE_READ_TRY_S
        while True:
            try:
                self.queue = records.read_record(path, _QUEUE_FORMAT)
                break
            except FileNotFoundError:
                if not (self.dir / queue_store.QUEUE_PREV_FILENAME).exists():
                    self.queue = {}
                    return False
                # A scheduler was stopped after it had set a damaged file aside and
                # before it wrote the queue it put back.
                self._put_back("The queue's file was missing", "")
                return True
            except NewerFormatError:
                raise
            except StoredFormatError as damaged:
                self._rebuild(path, damaged)
                return True
            except OSError as refused:
                # The file may be whole, and what is put back in its place is up to a
                # minute old: tried for a while before it is given up.
                if time.monotonic() >= give_up_at:
                    self._rebuild(path, refused)
                    return True
                time.sleep(atomic.WAIT_POLL_S)
        last = self.queue.get("scheduler")
        return not (isinstance(last, Mapping) and last.get("exited_at"))

    def _rebuild(self, path: Path, unreadable: Exception) -> None:
        """Set a ``queue.json`` that cannot be read aside, and start from
        ``queue.prev.json``, or from an empty queue when that cannot be read either."""
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        aside = self.dir / f"{queue_store.QUEUE_UNREADABLE_PREFIX}{stamp}.json"
        try:
            # A plain rename: ``atomic.replace`` opens the file it moves, to flush it,
            # and this one may be a file the system does not let anyone open.
            atomic.retry_on_lock(lambda: os.rename(path, aside), path=path)
        except OSError as failed:
            self._log(
                f"The queue's file could not be read ({unreadable}) or set aside "
                f"({failed}). It was left as it is, and this scheduler is stopping."
            )
            raise
        self._put_back(
            f"The queue's file could not be read ({unreadable})",
            f" It is kept as {aside.name}.",
        )

    def _put_back(self, what: str, kept: str) -> None:
        """Start from ``queue.prev.json``, or from an empty queue when that cannot be
        read either. ``what`` and ``kept`` are the log's: what was wrong with
        ``queue.json``, and where the damaged file is."""
        prev = self.dir / queue_store.QUEUE_PREV_FILENAME
        try:
            self.queue = records.read_record(prev, _QUEUE_FORMAT)
            from_nothing = False
            written = datetime.fromtimestamp(prev.stat().st_mtime, timezone.utc)
            rebuilt_at = written.strftime("%Y-%m-%dT%H:%M:%SZ")
            self._log(f"{what} and was put back as it was at {rebuilt_at}.{kept}")
        except (OSError, StoredFormatError):
            self.queue = {}
            from_nothing = True
            rebuilt_at = utc_timestamp()
            self._log(f"{what}, and no earlier copy of it was found.{kept}")
        self.queue["rebuilt_at"] = rebuilt_at
        # Said, not left to be told from the time: whoever starts next writes a start
        # of its own beside it.
        self.queue["rebuilt_from_nothing"] = from_nothing
        self._rebuilt = True

    def _fill_top(self) -> None:
        """The top of the file, for a new queue or one an older scheduler left."""
        queue = self.queue
        queue["computer"] = experiment_lock.computer_name()
        queue.setdefault("scheduler", None)
        queue.setdefault("paused", False)
        queue.setdefault("paused_reason", None)
        queue.setdefault("paused_at", None)
        queue.setdefault("rebuilt_at", None)
        queue.setdefault("rebuilt_from_nothing", False)
        settings = queue.get("settings")
        if not isinstance(settings, dict):
            settings = queue["settings"] = {}
        settings.setdefault("cpu_slots", QueueSettings().cpu_slots)
        queue.setdefault("gpus", [])
        queue.setdefault("gpu_reading", {"state": "unreadable", "error": None})
        # ``not_started`` is the last: a file an older scheduler wrote has none.
        for name, empty in (
            ("interactive", []),
            ("entries", []),
            ("answers", {}),
            ("not_started", []),
        ):
            if not isinstance(queue.get(name), type(empty)):
                queue[name] = empty

    def _name_myself(self) -> None:
        pid = os.getpid()
        code = code_copies.current_copy()
        self._code_key = None if code is None else code.key
        self._me = {
            "pid": pid,
            "create_time": processes.process_start(pid),
            "started_at": utc_timestamp(),
            "code": None if code is None else code.described,
            "code_key": self._code_key,
        }
        self.queue["scheduler"] = dict(self._me)

    def _note_cut_order(self) -> None:
        """The order the entries have now. It is the order the entries a restart paused
        keep among themselves when they are resumed, one by one or all at once."""
        self._cut_order = {
            str(entry.get("id")): place
            for place, entry in enumerate(self._entries())
            if isinstance(entry, Mapping)
        }

    def _delete_stale_env_files(self) -> None:
        """An environment file a killed launch left: older than the pickup time, and
        named by no entry and by no ``add`` still waiting. None is deleted while a
        waiting request cannot be read: it may be the ``add`` that names one."""
        named = {
            str(entry.get("id"))
            for entry in self._entries()
            if isinstance(entry, Mapping)
        }
        for path in queue_store.request_paths():
            try:
                request = queue_store.read_request(path)
            except FileNotFoundError:
                continue
            except (OSError, StoredFormatError):
                return
            body = request.get("body")
            if request.get("kind") == "add" and isinstance(body, Mapping):
                named.add(str(body.get("id")))
        folder = self.dir / queue_store.ENV_DIRNAME
        try:
            files = sorted(folder.glob("*.json"))
        except OSError:
            return
        for path in files:
            with contextlib.suppress(OSError):
                old = time.time() - path.stat().st_mtime > queue_store.REQUEST_PICKUP_S
                if old and path.stem not in named:
                    atomic.unlink(path)

    # ------------------------------------------------------------------- loop
    def run(self) -> int:
        """Run the queue until it has been idle long enough, or another scheduler took
        it. Returns the status to exit with."""
        status = self.start()
        if status is not None:
            return status
        try:
            while self.tick():
                self._wait_for_the_next_tick()
        finally:
            self.stop()
        return 0

    def _wait_for_the_next_tick(self) -> None:
        """Sleep until the next tick: the full tick, ``SCHEDULER_TICK_S`` after the
        last full one, or sooner, as soon as a request arrives (``DESIGN_PLAN.md`` §6
        *The scheduler process*, a request is applied when it arrives).

        Every ``REQUEST_LOOK_S`` the requests folder is listed, and no file is opened.

        **A tick that a request started does not put the next full tick off.** The
        full ticks keep the pace they had, and a request's tick is one more. Were the
        half second counted again from every request's tick, whatever a tick does by
        the clock would come later than it did: a worker says ``finished`` and then
        ends, its GPU is given on at the first tick that finds its process gone, and
        that tick would always be a whole half second after the one its ``finished``
        started (measured: 0.63 to 0.67 s from one job's end to the next one's start,
        where it had been 0.28 to 0.55 s).
        """
        now = time.monotonic()
        due = now + SCHEDULER_TICK_S
        if now < self._tick_due < due:
            due = self._tick_due  # the tick that just ran was a request's
        self._tick_due = due
        while True:
            left = due - time.monotonic()
            if left <= 0:
                return
            time.sleep(min(REQUEST_LOOK_S, left))
            if self._a_request_arrived():
                return

    def _a_request_arrived(self) -> bool:
        """Whether the requests folder holds a request file that the last tick did not
        find there: one listing of the folder, and no file is opened.

        A request the last tick found and left (its read was refused, or it waits
        behind one whose read was) does not count. It is read again at the next full
        tick, as before, and counting it would start a tick at every look for as long
        as it stays.

        **A listing, not the folder's modification time.** The time is one system call
        where a listing is five, and measured here it is half the cost (35 against 74
        millionths of a second a look, in a process that sleeps in between). But a
        file system dates a folder in steps (a millisecond on this computer's, more on
        others), and two changes within one step look like one: a sender's temporary
        file and the request it is renamed to can fall in the same step. The names
        say what is there on every file system.
        """
        try:
            names = os.listdir(self._requests_dir)
        except OSError:
            return False  # the next full tick meets the folder, and says what is wrong
        seen = self._listed_requests
        return any(
            name not in seen and queue_store.REQUEST_NAME.fullmatch(name)
            for name in names
        )

    def tick(self) -> bool:
        """One pass, in the order ``DESIGN_PLAN.md`` §6 *Each tick* gives.

        Returns:
            Whether to go on. False once this scheduler has exited cleanly, or found
            that another scheduler took the queue.
        """
        # Before the requests: one of them may end a piece whose process is still
        # there, and its GPUs stay taken until that process is gone.
        self._note_gpu_processes()
        applied = self._read_requests(before_the_pass=self._restart_pass)  # 1
        if self._restart_pass:
            # Once, in place of step 2: what a scheduler that was not there to see
            # finds is not judged as what one that was there saw die.
            self._after_restart()
            self._restart_pass = False
            applied = self._read_requests()  # the rest, which act on what it found
        else:
            self._look_at_processes()  # 2
        self._drop_gone_interactive()
        self._take_reading()  # 3
        # Held before the hand-out: an entry is given something in the tick that added
        # it, and only ever when its experiment is held.
        self._hold_experiments()  # 4
        self._hand_out()  # 5
        self._describe()
        self._drop_old_answers()  # 6
        self._drop_old_not_started()
        written = self._write_and_delete(applied)  # 6 and 7
        if written is not _Written.YES:
            # Refused: the tick stops here. No request is deleted and nothing is
            # started, since neither is in the file; the next tick finds both as they
            # are and writes again.
            return written is _Written.REFUSED
        if self._start_given():  # 8
            self._describe()
            written = self._write_and_delete([])  # 9
            if written is not _Written.YES:
                # Refused: the pids stay in memory and the next tick writes them.
                return written is _Written.REFUSED
        return not self._exit_if_idle(had_requests=bool(applied))

    def _write_and_delete(self, applied: list[Path]) -> _Written:
        """Write ``queue.json``, then delete what it no longer needs: the request files
        ``applied``, and the environment files of the entries that left."""
        written = self._write_if_changed(force=bool(applied))
        if written is _Written.YES:
            for path in (*applied, *self._env_files_to_delete):
                with contextlib.suppress(OSError):
                    atomic.unlink(path)
            self._env_files_to_delete = []
        return written

    def stop(self) -> None:
        """Let go of everything this scheduler holds. Writes nothing."""
        if self._stopped:
            return
        self._stopped = True
        experiment_lock.on_hold_lost(None)
        self._release_experiments()
        if self._watch is not None:
            self._watch.stop()
        self._locks.close()

    # --------------------------------------------------------------- helpers
    def _entries(self) -> list:
        return self.queue["entries"]

    def _acted(self) -> list[dict]:
        """The entries this scheduler acts on, in queue order. One that is being
        removed is none of them: nothing is given to it, its experiment is not held for
        it, and it keeps no scheduler alive."""
        return [
            entry
            for entry in self._entries()
            if knows(entry) and not queue_store.is_removing(entry)
        ]

    def _entry(self, entry_id: object) -> dict | None:
        for entry in self._entries():
            if isinstance(entry, dict) and entry.get("id") == entry_id:
                return entry
        return None

    def _drop(self, entry: dict) -> None:
        """The entry leaves the queue, and its environment file goes with the write
        that records it."""
        self._note_coordinators_pieces(entry)
        self.queue["entries"] = [e for e in self._entries() if e is not entry]
        entry_id = str(entry.get("id"))
        for kept in (self._progress_at, self._progress_text, self._cut_order):
            kept.pop(entry_id, None)
        self._resumed_first.discard(entry_id)
        self._env_files_to_delete.append(self._env_file(entry_id))

    def _env_file(self, entry_id: str) -> Path:
        """Where the launch of an entry saved its environment."""
        return self.dir / queue_store.ENV_DIRNAME / f"{entry_id}.json"

    def _once(self, text: str, key: str | None = None) -> None:
        """Log ``text`` the first time only: a tick repeats what it finds. ``key`` is
        what makes it the same, where the text is not the same each time: the system's
        words for a refused write name a staged file, whose name is random."""
        key = text if key is None else key
        if key not in self._said:
            self._said.add(key)
            self._log(text)

    @staticmethod
    def _run_dir(entry: Mapping, relative: object) -> Path | None:
        """A run directory an entry names from its experiment folder, as a path.
        ``None`` where the entry gives no such folder to read."""
        experiment = entry.get("experiment_dir")
        if not isinstance(relative, str) or not relative:
            return None
        if not isinstance(experiment, str) or not experiment:
            return None
        return Path(experiment) / relative

    # ------------------------------------------------------------ 1: requests
    def _read_requests(self, *, before_the_pass: bool = False) -> list[Path]:
        """Apply the request files, in name order, in memory, each with its answer.
        One whose read the system refuses is left for the next tick, and with it every
        later one of its sender: one sender's requests are applied in the order it sent
        them.

        Args:
            before_the_pass: Leave each request that acts on what the pass after a
                restart finds (:data:`_AFTER_THE_PASS`, and the cancel of one
                recording) for the call after it.

        Returns:
            The files to delete once ``queue.json`` holds their effects and answers.
        """
        answers = self.queue["answers"]
        applied: list[Path] = []
        try:
            paths = queue_store.request_paths()
        except OSError as refused:
            # As a write that fails (:meth:`_write_if_changed`): it ends no
            # scheduler. No request is read in this tick, and what the last listing
            # found stays noted, so no answer of a request still in the folder goes.
            self._once(
                "could not list the requests folder, trying again at each tick: "
                f"{refused}"
            )
            return applied
        self._seen_requests = set()
        there = {path.name for path in paths}
        self._listed_requests = frozenset(there)
        self._refused_reads = {
            name: since for name, since in self._refused_reads.items() if name in there
        }
        held_back: set[str] = set()
        for path in paths:
            sender = queue_store.REQUEST_NAME.fullmatch(path.name)["pid"]
            if sender in held_back:
                continue
            request, request_id = self._read_request(path)
            if request_id is None:
                if path.name in self._refused_reads:
                    held_back.add(sender)
                continue
            self._seen_requests.add(request_id)
            if before_the_pass and _acts_on_what_the_pass_finds(request):
                continue
            applied.append(path)
            if request_id in answers:
                continue  # applied before, by a write whose delete did not happen
            self._answer(request_id, request)
        return applied

    def _answer(self, request_id: str, request: Mapping | None) -> None:
        """Apply one request in memory and keep its answer. ``None``: one of a newer
        Detail, which is refused."""
        if request is None:
            ok, message = False, OLDER_QUEUE_TEXT
        else:
            ok, message = self._apply(request)
        self.queue["answers"][request_id] = {
            "ok": ok,
            "message": message,
            "at": utc_timestamp(),
        }
        if not ok:
            kind = None if request is None else request.get("kind")
            self._log(f"refused request {request_id} ({kind}): {message}")

    def _read_request(self, path: Path) -> tuple[dict | None, str | None]:
        """One request file: ``(request, id)``. ``(None, id)`` for one with a higher
        number than this scheduler knows, which is answered under its id.
        ``(None, None)`` for a file that is gone; for one that has no id to answer,
        which is deleted and logged; and for one whose read the system refuses, which
        is not judged by that: it is in ``_refused_reads`` and read again at the next
        tick, for :data:`REQUEST_READ_TRY_S`."""
        try:
            try:
                request = held = queue_store.read_request(path)
            except NewerFormatError:
                request = None
                held = core_records.parse_record(path, _REQUEST_FORMAT)
        except FileNotFoundError:
            return None, None
        except (StoredFormatError, OSError) as unreadable:
            if isinstance(unreadable, OSError):
                now = time.monotonic()
                since = self._refused_reads.setdefault(path.name, now)
                if now - since < REQUEST_READ_TRY_S:
                    self._once(
                        f"could not read a request, trying again ({path.name}): "
                        f"{unreadable}"
                    )
                    return None, None
            self._refused_reads.pop(path.name, None)
            try:
                atomic.unlink(path)
            except OSError as failed:
                self._once(
                    f"could not delete a request that cannot be read ({path.name}): "
                    f"{failed}"
                )
            else:
                self._log(
                    f"deleted a request that cannot be read ({path.name}): {unreadable}"
                )
            return None, None
        self._refused_reads.pop(path.name, None)
        request_id = held.get("id")
        if not isinstance(request_id, str) or not request_id:
            self._log(f"deleted a request with no id to answer ({path.name})")
            with contextlib.suppress(OSError):
                atomic.unlink(path)
            return None, None
        return request, request_id

    def _apply(self, request: Mapping) -> tuple[bool, str | None]:
        """Apply one request in memory. Returns ``(ok, message)`` for its answer."""
        kind = request.get("kind")
        body = request.get("body")
        body = dict(body) if isinstance(body, Mapping) else {}
        handler = self._HANDLERS.get(kind) if isinstance(kind, str) else None
        if handler is None:
            return False, OLDER_QUEUE_TEXT  # a later feature's kind, or a newer one
        return getattr(self, handler)(body)

    @staticmethod
    def _missing(what: str) -> tuple[bool, str]:
        return False, f"This request could not be applied: {what}."

    def _named_entry(
        self, body: Mapping
    ) -> tuple[dict | None, tuple[bool, str] | None]:
        """The entry a request names: ``(entry, None)``, or ``(None, refusal)``."""
        entry_id = body.get("entry_id")
        if not isinstance(entry_id, str) or not entry_id:
            return None, self._missing("its body has no entry_id")
        entry = self._entry(entry_id)
        if entry is None:
            return None, (False, f"{entry_id} is not in the queue.")
        return entry, None

    def _acted_entry(
        self, body: Mapping
    ) -> tuple[dict | None, tuple[bool, str] | None]:
        """As :meth:`_named_entry`, for a request that changes the entry itself: one
        this scheduler does not act on is left as it is."""
        entry, refusal = self._named_entry(body)
        if entry is not None and not knows(entry):
            return None, (False, OLDER_QUEUE_TEXT)
        if entry is not None and queue_store.is_removing(entry):
            return None, (False, queue_store.BEING_REMOVED_TEXT)
        return entry, refusal

    def _named_piece(
        self, body: Mapping
    ) -> tuple[dict | None, dict | None, dict | None, tuple[bool, str] | None]:
        """``(entry, step, piece, None)`` for a request that names a piece, or the
        refusal in the last place."""
        entry, refusal = self._acted_entry(body)
        if entry is None:
            return None, None, None, refusal
        step, refusal = self._named_step(entry, body)
        if step is None:
            return None, None, None, refusal
        key = body.get("key")
        if not isinstance(key, str):
            return None, None, None, self._missing("its body has no key")
        for piece in _pieces(step):
            if piece.get("key") == key:
                return entry, step, piece, None
        return (
            None,
            None,
            None,
            self._missing(
                f"{entry.get('id')} has no piece {key} in step {step.get('index')}"
            ),
        )

    def _named_step(
        self, entry: Mapping, body: Mapping
    ) -> tuple[dict | None, tuple[bool, str] | None]:
        index = body.get("step")
        if isinstance(index, str) and index.isdigit():
            index = int(index)  # a process reads its step from its environment
        if not _whole(index):
            return None, self._missing("its body has no step")
        for step in _steps(entry):
            if step.get("index") == index:
                return step, None
        return None, self._missing(f"{entry.get('id')} has no step {index}")

    # ---- the kinds
    def _apply_add(self, body: dict) -> tuple[bool, str | None]:
        position = body.pop("position", None)
        entry = body
        problem = _entry_problem(entry)
        if problem is not None:
            return self._missing(problem)
        if self._entry(entry["id"]) is not None:
            return True, None  # added before: an add is applied at most once
        if not knows(entry):
            return False, OLDER_QUEUE_TEXT
        if queue_store.listed_already(entry, self._entries()) is not None:
            # Two processes queued one run again at the same moment. Here is the one
            # place every add passes, in one process: no lock is needed.
            return False, queue_store.already_queued_text(entry.get("label"))
        entry.setdefault("paused", False)
        entry.setdefault("paused_reason", None)
        entry.setdefault("record_before", None)
        entry.setdefault("chain", None)
        for _step, piece in _all_pieces(entry):
            if "gpus" not in piece:
                _hold_gpus(piece, ())
            for name in (
                "pid",
                "coordinator_pid",
                "stage_run_id",
                "run_dir",
                "status",
                "reason",
                "granted_at",
                "started_at",
                "ended_at",
            ):
                piece.setdefault(name, None)
        entries = self._entries()
        if _whole(position):
            entries.insert(min(max(position, 1), len(entries) + 1) - 1, entry)
        else:
            entries.append(entry)
        self._forget_not_started(entry)
        return True, None

    def _apply_pause_queue(self, body: dict) -> tuple[bool, str | None]:
        if not self.queue.get("paused"):
            self.queue["paused_at"] = utc_timestamp()
        self.queue["paused"] = True
        self.queue["paused_reason"] = "user"
        return True, None

    def _apply_resume_queue(self, body: dict) -> tuple[bool, str | None]:
        self.queue["paused"] = False
        self.queue["paused_reason"] = None
        self.queue["paused_at"] = None
        for entry in self._acted():
            if entry.get("paused_reason") == "restart":
                self._resume(entry)
        return True, None

    def _apply_pause_entry(self, body: dict) -> tuple[bool, str | None]:
        entry, refusal = self._acted_entry(body)
        if entry is None:
            return refusal
        if not entry.get("paused"):
            entry["paused"] = True
            entry["paused_reason"] = "user"
        return True, None

    def _apply_resume_entry(self, body: dict) -> tuple[bool, str | None]:
        entry, refusal = self._acted_entry(body)
        if entry is None:
            return refusal
        self._resume(entry)
        return True, None

    def _resume(self, entry: dict) -> None:
        """End an entry's pause. One a restart paused goes to the front, its cut-off
        pieces waiting again; several such entries keep their order among themselves."""
        after_restart = entry.get("paused_reason") == "restart"
        entry["paused"] = False
        entry["paused_reason"] = None
        if not after_restart:
            return
        for _step, piece in _all_pieces(entry):
            if piece.get("state") == "cut_off":
                piece["state"] = "waiting"
        entry_id = str(entry.get("id"))
        mine = self._cut_order.get(entry_id, len(self._cut_order))
        entries = [e for e in self._entries() if e is not entry]
        place = 0
        for other in entries:
            other_id = str(other.get("id")) if isinstance(other, Mapping) else ""
            if other_id not in self._resumed_first:
                break
            if self._cut_order.get(other_id, 0) > mine:
                break
            place += 1
        entries.insert(place, entry)
        self.queue["entries"] = entries
        self._resumed_first.add(entry_id)

    def _apply_start_anyway(self, body: dict) -> tuple[bool, str | None]:
        entry, refusal = self._acted_entry(body)
        if entry is None:
            return refusal
        why = queue_store.why_not_started_anyway(self.queue, entry)
        if why is not None:
            return False, why
        asked = body.get("gpu")
        entry["use_busy_gpus"] = True
        # The one the question named. Another that is busy too was not agreed to.
        entry["busy_gpu"] = asked if _whole(asked) else entry["start_anyway_gpu"]
        return True, None

    def _apply_move(self, body: dict) -> tuple[bool, str | None]:
        entry, refusal = self._named_entry(body)
        if entry is None:
            return refusal
        if queue_store.is_removing(entry):
            return False, queue_store.BEING_REMOVED_TEXT
        by, to = body.get("by"), body.get("to")
        if _whole(by) == _whole(to):
            return self._missing("its body has to hold either by or to")
        entries = self._entries()
        at = next(place for place, each in enumerate(entries) if each is entry)
        target = at + by if _whole(by) else to - 1
        target = min(max(target, 0), len(entries) - 1)
        entries.insert(target, entries.pop(at))
        return True, None

    def _apply_remove(self, body: dict) -> tuple[bool, str | None]:
        """The first of a removal's two steps: the entry is marked, and nothing of it is
        ever started. Its remover then undoes what the launch wrote on disk, and says
        ``removed``. Asked again it is answered the same, so a removal that stopped
        half way is finished by removing again."""
        entry, refusal = self._named_entry(body)
        if entry is None:
            return refusal
        if queue_store.is_removing(entry):
            return True, None
        # Also for an entry this scheduler does not act on: the rule reads nothing of
        # a piece that it cannot read on any entry.
        why = queue_store.why_not_removed(entry)
        if why is not None:
            return False, why
        entry[queue_store.REMOVING] = True
        return True, None

    def _apply_removed(self, body: dict) -> tuple[bool, str | None]:
        """The second step: what the launch wrote is undone, and the entry leaves."""
        entry_id = body.get("entry_id")
        if not isinstance(entry_id, str) or not entry_id:
            return self._missing("its body has no entry_id")
        entry = self._entry(entry_id)
        if entry is None:
            return True, None  # said before
        if not queue_store.is_removing(entry):
            # The queue was put back from before the first step. The pass after that
            # looks at the disk, and drops an entry whose launch was undone.
            return False, f"{entry.get('label')} is not being removed."
        self._drop(entry)
        return True, None

    def _apply_cancel(self, body: dict) -> tuple[bool, str | None]:
        entry_id = body.get("entry_id")
        if not isinstance(entry_id, str) or not entry_id:
            return self._missing("its body has no entry_id")
        entry = self._entry(entry_id)
        if entry is None:
            return True, None  # already cancelled, or gone
        recording_id = body.get("recording_id")
        if recording_id is not None and not knows(entry):
            return False, OLDER_QUEUE_TEXT
        if recording_id is not None and queue_store.is_removing(entry):
            return False, queue_store.BEING_REMOVED_TEXT
        now = utc_timestamp()
        for _step, piece in _all_pieces(entry):
            if recording_id is not None and piece.get("recording_id") != recording_id:
                continue
            state = piece.get("state")
            if state == "waiting" or (state == "cut_off" and recording_id is not None):
                # A recording a restart cut off has no process left to stop: it ends
                # here like one that waits. Left ``cut_off``, the cancel was answered
                # and did nothing, and the next resume ran the recording. (With no
                # ``recording_id`` the whole entry leaves below, and the caller ends
                # what was cut off.)
                piece["state"] = "cancelled"
                piece["status"] = "cancelled"
                piece["ended_at"] = now
            elif state == "starting" and recording_id is not None:
                # Given, and its coordinator may be starting its worker at this
                # moment. Ended here, its GPUs would go to the next piece while that
                # worker may still come up on them. So the piece keeps its state and
                # its GPUs, and carries the cancel for its coordinator to read: the
                # coordinator starts no worker for it, or stops the one it started,
                # and ends the piece with its `finished`.
                piece[CANCEL_REQUESTED] = True
        if recording_id is None:
            # At once, as the design text says: a piece of it that still runs is the
            # caller's to stop, and its GPUs stay taken until its process is gone
            # (``_gpu_processes``).
            self._drop(entry)
        else:
            self._leave_if_ended(entry)
        return True, None

    def _apply_set(self, body: dict) -> tuple[bool, str | None]:
        if "cpu_slots" not in body:
            return self._missing("its body has no cpu_slots")
        try:
            settings = QueueSettings.model_validate({"cpu_slots": body["cpu_slots"]})
        except pydantic.ValidationError as refused:
            return False, "; ".join(
                f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
                for error in refused.errors()
            )
        self.queue["settings"]["cpu_slots"] = settings.cpu_slots
        return True, None

    def _apply_hello(self, body: dict) -> tuple[bool, str | None]:
        pid, created = body.get("pid"), body.get("create_time")
        if not _whole(pid):
            return self._missing("its body has no pid")
        if isinstance(created, bool) or not isinstance(created, (int, float)):
            return self._missing("its body has no create_time")
        rows = [row for row in self._interactive() if row.get("pid") != pid]
        rows.append(
            {
                "pid": pid,
                "create_time": created,
                "kind": body.get("kind"),
                "since": utc_timestamp(),
            }
        )
        self.queue["interactive"] = rows
        return True, None

    def _apply_bye(self, body: dict) -> tuple[bool, str | None]:
        pid = body.get("pid")
        if not _whole(pid):
            return self._missing("its body has no pid")
        self.queue["interactive"] = [
            row for row in self._interactive() if row.get("pid") != pid
        ]
        return True, None

    def _apply_started(self, body: dict) -> tuple[bool, str | None]:
        entry, step, piece, refusal = self._named_piece(body)
        if piece is None:
            return refusal
        if not _whole(body.get("pid")):
            return self._missing("its body has no pid")
        piece["state"] = "running"
        piece["pid"] = body["pid"]
        piece["stage_run_id"] = body.get("stage_run_id")
        piece["run_dir"] = body.get("run_dir")
        piece["started_at"] = utc_timestamp()
        piece["reason"] = None
        piece.pop(WAS_CUT_OFF, None)
        # Now, and not at the next tick: its ``finished`` may be the next request.
        self._note_gpu_process(entry, step, piece)
        return True, None

    def _apply_finished(self, body: dict) -> tuple[bool, str | None]:
        entry, _step, piece, refusal = self._named_piece(body)
        if piece is None:
            return refusal
        status = body.get("status")
        if not isinstance(status, str) or not status:
            return self._missing("its body has no status")
        # ``unfit_gpus`` and ``run_again`` are a later feature's: a plain finished.
        self._end_piece(piece, status, body.get("error"))
        self._leave_if_ended(entry)
        return True, None

    def _apply_moved(self, body: dict) -> tuple[bool, str | None]:
        _entry, step, piece, refusal = self._named_piece(body)
        if piece is None:
            return refusal
        for name in ("run_id", "run_dir"):
            if not isinstance(body.get(name), str) or not body[name]:
                return self._missing(f"its body has no {name}")
        # The step names the new run. The piece keeps the run directory its worker was
        # started with: that one is on the worker's command line.
        step["run_id"] = body["run_id"]
        step["run_dir"] = body["run_dir"]
        return True, None

    def _apply_step_done(self, body: dict) -> tuple[bool, str | None]:
        entry, refusal = self._acted_entry(body)
        if entry is None:
            return refusal
        step, refusal = self._named_step(entry, body)
        if step is None:
            return refusal
        step["state"] = "done"
        self._drop(entry)
        return True, None

    def _apply_progress(self, body: dict) -> tuple[bool, str | None]:
        entry, refusal = self._acted_entry(body)
        if entry is None:
            return refusal
        text = body.get("text")
        if not isinstance(text, str):
            return self._missing("its body has no text")
        entry_id = str(entry.get("id"))
        now = time.monotonic()
        last = self._progress_at.get(entry_id)
        if last is None or now - last >= PROGRESS_EVERY_S:
            self._progress_at[entry_id] = now
            self._progress_text[entry_id] = text
        return True, None

    _HANDLERS = {
        "add": "_apply_add",
        "pause_queue": "_apply_pause_queue",
        "resume_queue": "_apply_resume_queue",
        "pause_entry": "_apply_pause_entry",
        "resume_entry": "_apply_resume_entry",
        "start_anyway": "_apply_start_anyway",
        "move": "_apply_move",
        "remove": "_apply_remove",
        "removed": "_apply_removed",
        "cancel": "_apply_cancel",
        "set": "_apply_set",
        "hello": "_apply_hello",
        "bye": "_apply_bye",
        "started": "_apply_started",
        "finished": "_apply_finished",
        "moved": "_apply_moved",
        "step_done": "_apply_step_done",
        "progress": "_apply_progress",
    }

    # ----------------------------------------------------------- 2: processes
    def _interactive(self) -> list[dict]:
        return [row for row in self.queue["interactive"] if isinstance(row, dict)]

    def _alive(self, pid: object, mark: str | None) -> bool:
        """Whether ``pid`` is alive and still the process this scheduler knows.

        A live pid is believed only when its command line holds ``mark``
        (``local.process_is_ours``). That is asked once for a process, whatever the
        answer: after it, the pid's start time says whether it is still the process
        that was asked about.
        """
        if not _whole(pid):
            return False
        if not local.pid_alive(pid):
            self._forget_process(pid)
            return False
        started = processes.process_start(pid)
        if started is None:  # ended, and not yet reaped by whoever started it
            self._forget_process(pid)
            return False
        if processes.start_unknown(started):
            return True
        believed = self._believed.get(pid)
        if believed is not None and abs(believed - started) <= _START_SLACK_S:
            return True
        if mark is not None:
            refused = self._not_ours.get((pid, mark))
            if refused is not None and abs(refused - started) <= _START_SLACK_S:
                return False
            if not local.process_is_ours(pid, mark):
                self._not_ours[(pid, mark)] = started
                return False
        self._believed[pid] = started
        return True

    def _forget_process(self, pid: int) -> None:
        """What was remembered of a pid whose process is gone."""
        self._believed.pop(pid, None)
        for key in [key for key in self._not_ours if key[0] == pid]:
            del self._not_ours[key]

    def _find_process(self, mark: str) -> int | None:
        """The pid of a live process that has ``mark``, a run directory, as an argument
        on its command line, or ``None``. For a piece that was given something and has
        no pid: its process may have been started all the same."""
        import psutil

        for process in psutil.process_iter(["pid", "cmdline"]):
            pid = process.info["pid"]
            arguments = process.info["cmdline"] or []
            if pid == os.getpid() or not local.is_argument(mark, arguments):
                continue
            # Asked of a match only: on Windows a status takes about 10 ms a process.
            if processes.process_start(pid) is None:
                continue  # it ended, or is a zombie
            if local.process_is_ours(pid, mark):
                return pid
        return None

    def _find_worker(self, run_dir: Path | None) -> int | None:
        """A single job's live worker: the pid its ``job.json`` holds, or a process
        with the run directory on its command line."""
        if run_dir is None:
            return None
        mark = str(run_dir)
        try:
            pid = rundir.read_pid(run_dir)
        except (OSError, StoredFormatError):
            pid = None
        if pid is not None and self._alive(pid, mark):
            return pid
        return self._find_process(mark)

    @staticmethod
    def _coordinator_pid(entry: Mapping) -> int | None:
        for _step, piece in _all_pieces(entry):
            if _whole(piece.get("coordinator_pid")):
                return piece["coordinator_pid"]
        return None

    def _coordinator_alive(self, entry: Mapping) -> bool:
        pid = self._coordinator_pid(entry)
        if pid is None:
            return False
        steps = _steps(entry)
        run_dir = self._run_dir(entry, steps[0].get("run_dir")) if steps else None
        return self._alive(pid, None if run_dir is None else str(run_dir))

    def _job_dir(self, entry: Mapping, step: Mapping, piece: Mapping) -> Path | None:
        """Where a piece's ``job.json`` is: a single job's in its step's run directory
        (which a ``moved`` changes), a recording's in the piece's own."""
        if entry.get("kind") == "job":
            return self._run_dir(entry, step.get("run_dir"))
        return self._run_dir(entry, piece.get("run_dir"))

    def _worker_mark(self, entry: Mapping, step: Mapping, piece: Mapping) -> str | None:
        """What a piece's worker has on its command line: the run directory it was
        started with."""
        run_dir = self._run_dir(entry, piece.get("run_dir"))
        if run_dir is None and entry.get("kind") == "job":
            run_dir = self._run_dir(entry, step.get("run_dir"))
        return None if run_dir is None else str(run_dir)

    @staticmethod
    def _end_piece(piece: dict, status: str, reason: object) -> None:
        piece["state"] = "done"
        piece["status"] = status
        piece["reason"] = reason if isinstance(reason, str) else None
        piece["ended_at"] = utc_timestamp()

    @staticmethod
    def _terminal(run_dir: Path | None) -> tuple[str, object] | None:
        """The terminal status a ``job.json`` holds, with its error, or ``None``."""
        if run_dir is None:
            return None
        try:
            envelope = rundir.read_envelope(run_dir)
        except (OSError, StoredFormatError):
            return None
        status = envelope.get("status")
        if status in _TERMINAL:
            return status, envelope.get("error")
        return None

    def _settle_gone(self, entry: Mapping, step: Mapping, piece: dict) -> None:
        """A piece whose process is gone while this scheduler was alive: the status its
        worker wrote before it stopped, else failed."""
        wrote = self._terminal(self._job_dir(entry, step, piece))
        if wrote is None:
            self._end_piece(piece, "failed", STOPPED_TEXT)
            if entry.get("kind") == "job" and self._left_no_pid(entry, step):
                self._keep_not_started(entry, STOPPED_TEXT)
        else:
            self._end_piece(piece, *wrote)

    def _left_no_pid(self, entry: Mapping, step: Mapping) -> bool:
        """Whether the first process of ``entry`` ended before it wrote its pid into
        the run's files: a single job's worker into its ``job.json``, a run's or a
        distill's coordinator into ``coordinator.pid``.

        Such a run's record says ``pending`` with no pid, which is what a run that was
        never added looks like: reconcile failed it as ``not in the queue``, where the
        queue had started its process and seen it end. So the scheduler keeps the
        reason for it (:meth:`_keep_not_started`), as for a process it could not
        start. With a pid in the files reconcile sees a process that is gone, and
        says so itself. A ``job.json`` that cannot be read says nothing either way.
        """
        run_dir = self._run_dir(entry, step.get("run_dir"))
        if run_dir is None:
            return False
        if entry.get("kind") == "job":
            try:
                return rundir.read_pid(run_dir) is None
            except (OSError, StoredFormatError):
                return False
        return not (run_dir / runs_store.COORDINATOR_PID_FILENAME).is_file()

    def _note_ended_children(self) -> None:
        """Forget each process this scheduler started that has ended, and say in the
        log how it ended.

        A worker that stops without reporting leaves nothing that says why: its piece
        ends as ``STOPPED_TEXT``, and its own log may hold no traceback. How it ended
        separates the cases: it returned (0), something ended it (a signal, or a
        kill's code on Windows), or it crashed (a large code on Windows). Only this
        scheduler's own starts have that to read: a single job's worker and a run's
        coordinator. A worker its coordinator started, and a process taken over from
        an earlier scheduler, have none here."""
        alive = []
        for child, entry_id, module in self._children:
            code = child.poll()
            if code is None:
                alive.append((child, entry_id, module))
            else:
                self._log(f"{entry_id}: {module} ({child.pid}) {_exit_text(code)}")
        self._children = alive

    def _look_at_processes(self) -> None:
        self._note_ended_children()
        for entry in self._acted():
            if entry.get("kind") == "job":
                for step, piece in _all_pieces(entry):
                    if piece.get("state") not in _ACTIVE or piece.get("pid") is None:
                        continue
                    mark = self._worker_mark(entry, step, piece)
                    if not self._alive(piece["pid"], mark):
                        self._settle_gone(entry, step, piece)
            else:
                self._look_at_run(entry)
            self._leave_if_ended(entry)

    def _look_at_run(self, entry: dict) -> None:
        """A run's or a distill's processes. While its coordinator lives, the
        coordinator settles its workers. With the coordinator gone, the scheduler
        settles the workers that are gone too, and a coordinator it saw die takes the
        pieces that had not started with it."""
        if self._coordinator_alive(entry):
            return
        died = self._coordinator_pid(entry) is not None
        not_run = False
        for step, piece in _all_pieces(entry):
            state = piece.get("state")
            if state == "running":
                mark = self._worker_mark(entry, step, piece)
                if not self._alive(piece.get("pid"), mark):
                    self._settle_gone(entry, step, piece)
            elif died and state in ("waiting", "starting"):
                self._end_piece(piece, "failed", COORDINATOR_STOPPED_TEXT)
                not_run = True
        steps = _steps(entry)
        if not_run and steps and self._left_no_pid(entry, steps[0]):
            # It ended before it wrote its pid: the run's record reads as never added.
            self._keep_not_started(entry, STOPPED_TEXT)

    def _leave_if_ended(self, entry: dict) -> None:
        """An entry with nothing left to run leaves the queue: a single job when its
        piece ended, a run when its pieces ended and no coordinator is left to say
        so."""
        if self._entry(entry.get("id")) is not entry or not knows(entry):
            return
        if any(piece.get("state") not in _ENDED for _s, piece in _all_pieces(entry)):
            return
        if entry.get("kind") != "job" and self._coordinator_alive(entry):
            return  # its step_done is on its way
        self._drop(entry)

    def _drop_gone_interactive(self) -> None:
        kept = []
        for row in self._interactive():
            pid, created = row.get("pid"), row.get("create_time")
            started = processes.process_start(pid) if _whole(pid) else None
            if started is None:
                continue  # its process is gone
            same = processes.start_unknown(started) or (
                isinstance(created, (int, float))
                and abs(started - created) <= _START_SLACK_S
            )
            if same:
                kept.append(row)
        self.queue["interactive"] = kept

    # ------------------------------------------------------ after a restart
    def _drop_undone_launches(self) -> None:
        """After a queue put back from its earlier copy: an entry the copy lists may
        have been removed since, and what its launch wrote undone. Its run's folder is
        gone then, or names another entry than this one
        (``local.launched_as``). Started, it would run a run that no longer exists, or
        that was queued again since."""
        for entry in self._acted():
            if any(queue_store.piece_started(p) for _s, p in _all_pieces(entry)):
                continue
            root = Path(str(entry.get("experiment_dir")))
            steps = _steps(entry)
            folder = self._run_dir(entry, steps[0].get("run_dir")) if steps else None
            if folder is None or not root.is_dir():
                continue
            if local.launched_as(folder, str(entry.get("id"))) is False:
                self._log(
                    f"{entry.get('id')} ({entry.get('label')}) was removed after the "
                    "queue's file was last kept: it leaves the queue"
                )
                self._drop(entry)

    def _after_restart(self) -> None:
        """The one pass of a scheduler that found the last one did not exit cleanly,
        made after the requests in the folder were applied: mark what was cut off,
        pause each entry that has a cut-off piece, and forget the dead coordinator of
        an entry that has none. The queue itself is not paused."""
        if self._rebuilt:
            self._drop_undone_launches()
        for entry in self._acted():
            if entry.get("kind") == "job":
                self._restart_job(entry)
            else:
                self._restart_run(entry)
            if any(piece.get("state") == "cut_off" for _s, piece in _all_pieces(entry)):
                entry["paused"] = True
                entry["paused_reason"] = "restart"
                self._log(f"{entry.get('id')} ({entry.get('label')}) was cut off")
            self._leave_if_ended(entry)
        self._note_cut_order()

    def _settle_or_cut(self, entry: Mapping, step: Mapping, piece: dict) -> None:
        wrote = self._terminal(self._job_dir(entry, step, piece))
        if wrote is not None:
            self._end_piece(piece, *wrote)
            return
        piece["state"] = "cut_off"
        piece["reason"] = queue_store.CUT_OFF_REASON
        piece[WAS_CUT_OFF] = True
        piece["pid"] = None
        _hold_gpus(piece, ())

    def _restart_job(self, entry: dict) -> None:
        for step, piece in _all_pieces(entry):
            state = piece.get("state")
            if state == "waiting" and self._rebuilt:
                self._started_since_the_copy(entry, step, piece)
                continue
            if state not in _ACTIVE:
                continue
            mark = self._worker_mark(entry, step, piece)
            pid = piece.get("pid")
            if pid is None:
                # Given, and no pid written: the worker may have been started.
                pid = self._find_worker(self._run_dir(entry, step.get("run_dir")))
            if pid is not None and self._alive(pid, mark):
                self._take_as_running(step, piece, pid)
            else:
                self._settle_or_cut(entry, step, piece)

    def _started_since_the_copy(self, entry: dict, step: Mapping, piece: dict) -> None:
        """A single job's waiting piece in a queue that was put back from an earlier
        copy. The copy is up to ``QUEUE_PREV_S`` old, and the job may have been
        started since: a worker that is at work in the run folder is taken as the
        piece's own, and a job that has ended since ends with what its ``job.json``
        says. Without this look the job was started a second time, in a folder its
        first worker was still writing. A launch writes ``job.json`` as ``pending``
        before its ``add``, so a terminal status there is this attempt's.
        """
        run_dir = self._run_dir(entry, step.get("run_dir"))
        pid = self._find_worker(run_dir)
        if pid is not None:
            self._take_as_running(step, piece, pid)
            # The copy is from before the give, so it names no GPU for this piece.
            _hold_gpus(piece, self._gpus_the_worker_wrote(run_dir))
            self._log(f"{entry.get('id')}: its worker ({pid}) was found running")
            return
        wrote = self._terminal(run_dir)
        if wrote is not None:
            self._end_piece(piece, *wrote)

    @staticmethod
    def _gpus_the_worker_wrote(run_dir: Path) -> tuple[gpus.GrantedGpu, ...]:
        """The GPUs a job's worker wrote in its ``job.json`` when it started
        (``gpus.job_gpus``): rows of the shape a piece's grant has, and read as one."""
        try:
            rows = rundir.read_envelope(run_dir).get("gpus")
        except (OSError, StoredFormatError):
            return ()
        rows = [
            row
            for row in (rows if isinstance(rows, list) else [])
            if isinstance(row, Mapping)
        ]
        wrote = {
            "gpus": [row.get("index") for row in rows],
            queue_store.GRANTED_GPUS: rows,
        }
        try:
            return queue_store.granted_gpus(wrote)
        except GrantIdentityError:
            return ()

    @staticmethod
    def _take_as_running(step: Mapping, piece: dict, pid: int) -> None:
        piece["pid"] = pid
        if piece.get("state") != "running":
            piece["state"] = "running"
            piece["started_at"] = piece.get("started_at") or utc_timestamp()
            piece["run_dir"] = piece.get("run_dir") or step.get("run_dir")

    def _restart_run(self, entry: dict) -> None:
        active = [p for _s, p in _all_pieces(entry) if p.get("state") in _ACTIVE]
        if not active:
            if self._rebuilt and self._coordinator_pid(entry) is None:
                # The copy the queue was put back from may be older than the run's
                # coordinator: a live one is taken, not joined by a second.
                self._adopt_coordinator(entry)
            self._forget_coordinator(entry)
            return
        if self._coordinator_pid(entry) is None:
            # Given, and no coordinator written: one may have been started.
            self._adopt_coordinator(entry)
        coordinator = self._coordinator_alive(entry)
        for step, piece in _all_pieces(entry):
            state = piece.get("state")
            if state == "running":
                mark = self._worker_mark(entry, step, piece)
                if not self._alive(piece.get("pid"), mark):
                    self._settle_or_cut(entry, step, piece)
            elif state == "starting" and not coordinator:
                self._settle_or_cut(entry, step, piece)
        if not coordinator:
            self._forget_coordinator(entry)

    def _adopt_coordinator(self, entry: dict) -> bool:
        steps = _steps(entry)
        run_dir = self._run_dir(entry, steps[0].get("run_dir")) if steps else None
        found = None if run_dir is None else self._find_process(str(run_dir))
        if found is None:
            return False
        for _step, piece in _all_pieces(entry):
            piece["coordinator_pid"] = found
        return True

    def _forget_coordinator(self, entry: dict) -> None:
        if self._coordinator_pid(entry) is None or self._coordinator_alive(entry):
            return
        for _step, piece in _all_pieces(entry):
            piece["coordinator_pid"] = None

    # ----------------------------------------------------------- 3: the GPUs
    def _take_reading(self) -> None:
        """The last reading of the GPUs, and each GPU's ``use`` for ``queue.json``."""
        if self._watch is not None:
            reading, began = self._watch.latest()
        else:
            reading, began = self._reading, float("inf")  # given, never an older read
        self._reading = reading
        self._forget_gone_gpu_processes()
        # A worker that was found gone is still in the readings for a moment, with its
        # memory. The GPUs are read less often than they are looked at, so the tick
        # that finds it gone has a reading from before; and the driver lists a process
        # until its memory is given back, a little after it reads as gone. Counted as
        # another program's, that memory made the GPU read `other` at a hand-over, and
        # the next piece was told to wait for a program that was never there. It is
        # Detail's own in every reading that began up to GONE_GPU_PROCESS_S after the
        # worker was found gone.
        self._gone_gpu_processes = {
            pid: gone
            for pid, gone in self._gone_gpu_processes.items()
            if began <= gone + GONE_GPU_PROCESS_S
        }
        taken = self._taken_gpus()
        # Whose memory is whose matters only where the driver gives a listed process a
        # figure: nothing else is taken off a GPU's memory in use (`in_use_by_others`).
        # A Windows desktop lists programs with no figure in every reading, and the look
        # at every process of the computer cost 34 ms a tick there, for nothing.
        figured = any(
            process.used_memory_bytes is not None
            for gpu in reading.gpus
            for process in gpu.compute_processes
        )
        own = self._own_pids() if figured else frozenset()
        own |= frozenset(self._gone_gpu_processes)
        rows = []
        for gpu in reading.gpus:
            mps = gpu.uuid == "mps"
            if gpu.index in taken:
                use = "detail"
            elif gpu_state.in_use_by_others(gpu, own):
                use = "other"
            else:
                use = "free"
            rows.append(
                {
                    "index": gpu.index,
                    "uuid": gpu.uuid,
                    "name": gpu.name,
                    "memory_gb": (
                        None if mps else round(gpu.memory_total_bytes / 2**30, 1)
                    ),
                    "memory_used_gb": (
                        None if mps else round(gpu.memory_used_bytes / 2**30, 1)
                    ),
                    "use": use,
                    "other_pids": sorted(
                        process.pid
                        for process in gpu.compute_processes
                        if process.pid not in own
                    ),
                }
            )
        self.queue["gpus"] = rows
        self.queue["gpu_reading"] = {
            "state": reading.state.value,
            "error": reading.error,
        }

    def _holding_pieces(
        self, holds_nothing_in: tuple[str, ...]
    ) -> Iterator[tuple[dict, dict, dict]]:
        """Each ``(entry, step, piece)``, of every entry, that may hold something: its
        state is none of ``holds_nothing_in``, one this scheduler does not know
        included.

        A piece of an entry this scheduler does not act on holds something only while
        its process can still be there. Nothing ever ends such a piece here (its
        ``finished`` is refused), so one that names a process which is gone, or whose
        pid is another program's now, holds nothing. One that names no process may be
        starting, and holds.

        For what is only read, never for what is acted on: an entry this scheduler
        does not act on may lack any member or hold another type, and nothing here
        raises on one.
        """
        for entry in self._entries():
            if not isinstance(entry, dict):
                continue
            acted = knows(entry)
            for step, piece in _all_pieces(entry):
                if piece.get("state") in holds_nothing_in:
                    continue
                if not acted and self._process_gone(entry, step, piece):
                    continue
                yield entry, step, piece

    def _process_gone(self, entry: Mapping, step: Mapping, piece: Mapping) -> bool:
        """Whether a piece names a process, by a pid that can be read, that is gone.
        A live pid is believed as for every piece (:meth:`_alive`): by the run
        directory on its command line where the piece gives one, asked once."""
        pid = piece.get("pid")
        if not _whole(pid):
            return False
        return not self._alive(pid, self._worker_mark(entry, step, piece))

    def _taken_gpus(self) -> set[int]:
        """The GPUs that are not to be given to anything: those of every piece that
        has not ended, in every entry, and those a process is still on after its piece
        ended or left the queue.

        A piece of an entry this scheduler does not act on counts while its process
        can still be there (:meth:`_holding_pieces`), and one in a state it does not
        know counts as not ended: the other side would start a second job on a GPU a
        newer Detail's piece is running on.
        """
        taken = self._piece_gpus()
        for _started_at, numbers in self._gpu_processes.values():
            taken.update(numbers)
        return taken

    def _piece_gpus(self) -> set[int]:
        """The GPUs a piece that has not ended lists, over every entry."""
        return {
            number
            for _entry, _step, piece in self._holding_pieces(_ENDED)
            for number in _gpu_numbers(piece)
        }

    def _leaving_gpus(self) -> dict[int, list[int]]:
        """GPU -> the pids, in order, of the processes still on it, for each GPU that
        no piece has and that is kept only for a process whose piece ended or left
        the queue."""
        with_a_piece = self._piece_gpus()
        leaving: dict[int, list[int]] = {}
        for pid in sorted(self._gpu_processes):
            for number in self._gpu_processes[pid][1] - with_a_piece:
                leaving.setdefault(number, []).append(pid)
        return leaving

    def _note_gpu_processes(self) -> None:
        for entry, step, piece in self._holding_pieces(_ENDED):
            self._note_gpu_process(entry, step, piece)

    def _note_gpu_process(self, entry: Mapping, step: Mapping, piece: Mapping) -> None:
        """Remember the process of a piece that has GPUs, with its start. Its GPUs
        then stay taken for as long as that process is there, whatever becomes of the
        piece: it reports ``finished``, its entry is cancelled, its step is done.

        Kept in memory only. After a scheduler's restart such a process is no longer
        one this scheduler started, so the memory it holds on a GPU counts as another
        program's (``_own_pids``).
        """
        pid, numbers = piece.get("pid"), _gpu_numbers(piece)
        if _whole(pid) and numbers:
            self._keep_gpus_for(pid, self._worker_mark(entry, step, piece), numbers)

    def _note_coordinators_pieces(self, entry: Mapping) -> None:
        """For an entry that leaves: a piece that was given GPUs and names no process
        of its own yet. Its coordinator may have started its worker without having
        said so, so its GPUs stay taken while that coordinator is there."""
        steps = _steps(entry)
        run_dir = self._run_dir(entry, steps[0].get("run_dir")) if steps else None
        mark = None if run_dir is None else str(run_dir)
        for _step, piece in _all_pieces(entry):
            pid, numbers = piece.get("coordinator_pid"), _gpu_numbers(piece)
            if not _whole(pid) or not numbers or _whole(piece.get("pid")):
                continue
            if piece.get("state") not in _ENDED:
                self._keep_gpus_for(pid, mark, numbers)

    def _keep_gpus_for(self, pid: int, mark: str | None, numbers: list[int]) -> None:
        """Keep GPUs taken for as long as process ``pid`` is there.

        Only for a process this scheduler believes is the one ``mark`` names
        (:meth:`_alive`), under the start it was believed at. **A start that was noted
        is never replaced by another.** The pid of a process that ended may be
        another program's by the next tick; noted again under that program's start,
        the GPU would stay taken for as long as that program runs. The pass that
        forgets drops the old start, and that is all that happens to it.
        """
        if not self._alive(pid, mark):
            return
        started = self._believed.get(pid, float("nan"))  # nan: it cannot be read
        noted = self._gpu_processes.get(pid)
        if noted is None:
            self._gpu_processes[pid] = (started, frozenset(numbers))
        elif self._same_start(noted[0], started):
            self._gpu_processes[pid] = (noted[0], noted[1] | frozenset(numbers))

    @staticmethod
    def _same_start(noted: float, now: float) -> bool:
        """Whether two starts of one pid are one process's. A start that cannot be
        read counts as the same: the process is there."""
        if processes.start_unknown(noted) or processes.start_unknown(now):
            return True
        return abs(now - noted) <= _START_SLACK_S

    def _forget_gone_gpu_processes(self) -> None:
        """Let go of the GPUs of a remembered process that is gone, or whose pid now
        belongs to another process. One whose start cannot be read stays.

        When it was found gone is kept, for the readings that may still list it
        (:meth:`_take_reading`)."""
        for pid, (started, _numbers) in list(self._gpu_processes.items()):
            now = processes.process_start(pid)
            if now is None or not self._same_start(started, now):
                del self._gpu_processes[pid]
                self._gone_gpu_processes[pid] = time.monotonic()

    def _own_pids(self) -> frozenset[int]:
        """Detail's own processes, whose GPU memory is not "another program's": this
        scheduler, the worker and the coordinator of every starting or running piece,
        all their descendants, and every interactive tool.

        This scheduler comes first: what it started is below it, and
        ``processes.with_descendants`` asks the first root in one look."""
        roots = [os.getpid()]
        for entry in self._acted():
            for _step, piece in _all_pieces(entry):
                if piece.get("state") in _ACTIVE:
                    roots.extend(
                        pid
                        for pid in (piece.get("pid"), piece.get("coordinator_pid"))
                        if _whole(pid)
                    )
        own = processes.with_descendants(roots)
        own.update(row["pid"] for row in self._interactive() if _whole(row.get("pid")))
        return frozenset(own)

    # ------------------------------------------------------ 4: experiments
    def _hold_lost(self, experiment_dir: Path) -> None:
        """The lock's keeper found a hold lost: another computer took the experiment.
        Called on the keeper's thread; the next tick reads it."""
        with self._lost_lock:
            self._lost.add(queue_store.experiment_key(experiment_dir))

    def _hold_experiments(self) -> None:
        """Hold the experiment of every unfinished entry, a paused one included, and
        let go of one that has no entry left. A hold that is refused or was lost is
        tried again at each tick.

        **No hold waits inside a tick** (``wait=False``). ``hold`` reads a
        ``lock.yaml`` that is empty, or renamed for a take-over, again for five
        seconds before it refuses it, and asked at every tick that was five seconds a
        tick for each such experiment, in which no request of anyone was answered. The
        next tick is the second look.

        **An experiment that is slow to refuse is not tried at each tick.** A folder on
        a network path that is gone answers after 21 s (measured on Windows). After a
        try that failed and took longer than a tick, it is left alone for
        ``SLOW_HOLD_REST`` times as long.

        **A hold whose folder is gone counts for nothing**: the drive was unplugged, or
        the folder moved, while work waited. Its work would be started and fail for want
        of a folder, so the hold is asked for again, and says why it is refused.
        """
        wanted = {str(entry.get("experiment_dir")) for entry in self._acted()}
        with self._lost_lock:
            lost, self._lost = self._lost, set()
        self._held -= lost
        self._held -= {key for key in self._held & wanted if not os.path.isdir(key)}
        for key in sorted(wanted - self._held):
            asked_at = time.monotonic()
            if asked_at < self._hold_again.get(key, 0.0):
                continue
            try:
                experiment_lock.hold(key, wait=False)
            except experiment_lock.ExperimentInUseError as refused:
                holder = refused.holder or self._holder(key)
                self._not_taken[key] = _open_on(holder.computer if holder else None)
            except experiment_lock.ComputerIdError as failed:
                self._once(f"could not hold the experiment {key}: {failed}")
                self._not_taken[key] = _open_on(None)
            except OSError as failed:
                self._once(
                    f"could not hold the experiment {key}: {failed}",
                    f"hold {key} {failed.errno}",
                )
                self._not_taken[key] = _reason(
                    "experiment_unreachable",
                    f"waiting: Detail cannot reach the experiment's folder {key} "
                    f"({failed.strerror or failed})",
                )
            else:
                self._held.add(key)
                self._not_taken.pop(key, None)
                continue
            now = time.monotonic()
            if now - asked_at > SCHEDULER_TICK_S:
                self._hold_again[key] = now + SLOW_HOLD_REST * (now - asked_at)
        self._let_go_of_experiments()
        for key in set(self._not_taken) - wanted:
            del self._not_taken[key]
            self._hold_again.pop(key, None)

    @staticmethod
    def _holder(key: str) -> experiment_lock.LockHolder | None:
        try:
            return experiment_lock.read_holder(key)
        except (OSError, experiment_lock.ComputerIdError):
            return None

    def _let_go_of_experiments(self) -> None:
        """Let go of each experiment that no unfinished entry is of."""
        wanted = {str(entry.get("experiment_dir")) for entry in self._acted()}
        for key in sorted(self._held - wanted):
            self._release(key)

    def _release(self, key: str) -> None:
        self._held.discard(key)
        try:
            experiment_lock.release(key)
        except (OSError, experiment_lock.ComputerIdError) as failed:
            self._log(f"could not let go of the experiment {key}: {failed}")

    def _release_experiments(self) -> None:
        for key in sorted(self._held):
            self._release(key)

    # ------------------------------------------------------- 5: handing out
    def _allowed(self, step: Mapping) -> list[gpu_state.GpuState]:
        """The GPUs of the reading a step may use."""
        allowed = step.get("allowed_gpus")
        found = list(self._reading.gpus)
        if allowed == "any":
            return found
        if allowed == ["mps"]:
            return [gpu for gpu in found if gpu.uuid == "mps"]
        return [gpu for gpu in found if gpu.index in (allowed or [])]

    def _hand_out(self) -> None:
        """Give free GPUs and free slots to waiting pieces, in queue order, in memory
        (``DESIGN_PLAN.md`` §6 *Handing out GPUs*, the rule of each tick), and say why
        each piece that got nothing waits."""
        self._reasons = {}
        self._busy_gpu = {}
        self._just_given = set()
        queue = self.queue
        acted = self._acted()
        use = {row["index"]: row["use"] for row in queue["gpus"]}
        taken = self._taken_gpus()
        leaving = self._leaving_gpus()
        busy = self._busy_recordings()
        without_gpu = 0
        for entry in acted:
            for step, piece in _all_pieces(entry):
                if piece.get("state") in _ACTIVE and not piece.get("gpus_wanted"):
                    without_gpu += 1
        slots = int(queue["settings"].get("cpu_slots") or 0) - without_gpu
        readable = self._reading.state in (
            gpu_state.GpuReadingState.READ,
            gpu_state.GpuReadingState.SKIPPED,
        )
        interactive = {
            row["pid"] for row in self._interactive() if _whole(row.get("pid"))
        }
        for entry in acted:
            giving = not (
                queue.get("paused")
                or entry.get("paused")
                or str(entry.get("experiment_dir")) not in self._held
            )
            no_gpu_this_tick = False
            for step, piece in _all_pieces(entry):
                if piece.get("state") != "waiting" or step.get("state") != "ready":
                    continue
                key = (entry.get("id"), step.get("index"), piece.get("key"))
                same = self._same_work(entry, step, piece)
                if same is not None and same in busy:
                    other = busy[same]
                    self._reasons[key] = _reason(
                        "same_recording",
                        f"waiting for {other.get('run_id')}, which runs "
                        f"{other.get('module_id')} on the same recording",
                    )
                    continue
                wanted = piece.get("gpus_wanted") or 0
                if not wanted:
                    if giving and slots > 0:
                        slots -= 1
                        without_gpu += 1
                        self._give(entry, step, piece, [], busy)
                    else:
                        self._reasons[key] = _reason(
                            "cpu_slot",
                            f"waiting for a free slot ({without_gpu} runs without a "
                            "GPU are running)",
                        )
                    continue
                if not readable:
                    self._reasons[key] = _reason(
                        "gpus_unreadable",
                        "waiting: Detail cannot read this computer's GPUs "
                        f"({self._reading.error})",
                    )
                    continue
                allowed = self._allowed(step)
                agreed = entry.get("busy_gpu") if entry.get("use_busy_gpus") else None
                free = [
                    gpu
                    for gpu in allowed
                    if gpu.index not in taken
                    and (
                        use.get(gpu.index) == "free"
                        or gpu.index == agreed
                        and use.get(gpu.index) == "other"
                    )
                ]
                if free and giving and not no_gpu_this_tick:
                    free.sort(key=lambda gpu: _best_first(gpu, interactive))
                    given = free[:wanted]
                    taken.update(gpu.index for gpu in given)
                    self._give(entry, step, piece, given, busy)
                    continue
                if not free:
                    # None free for it: nothing more for this entry's GPU pieces now.
                    no_gpu_this_tick = True
                others = [
                    gpu
                    for gpu in allowed
                    if gpu.index not in taken and use.get(gpu.index) == "other"
                ]
                if allowed and len(others) == len(allowed):
                    others.sort(key=lambda gpu: _best_first(gpu, interactive))
                    self._busy_gpu[key] = others[0].index
                    self._reasons[key] = self._busy_gpu_reason(others[0].index)
                else:
                    self._reasons[key] = self._gpu_reason(allowed, taken, leaving)

    @staticmethod
    def _same_work(entry: Mapping, step: Mapping, piece: Mapping) -> tuple | None:
        """What a piece works on, ``(experiment, recording, module)``, of any entry.
        ``None`` for a piece that has no recording, and where the three cannot be
        read."""
        experiment, recording = entry.get("experiment_dir"), piece.get("recording_id")
        module = step.get("module_id")
        if not isinstance(experiment, str) or not isinstance(recording, str):
            return None
        if module is not None and not isinstance(module, str):
            return None
        return experiment, recording, module

    def _busy_recordings(self) -> dict[tuple, Mapping]:
        """``(experiment, recording, module)`` -> the step of the piece at work on it,
        over every entry. A piece of an entry this scheduler does not act on counts
        while its process can still be there (:meth:`_holding_pieces`), and one in a
        state it does not know counts as at work: the other side would start a second
        job of one stage on one recording."""
        busy = {}
        for entry, step, piece in self._holding_pieces(_NOT_AT_WORK):
            same = self._same_work(entry, step, piece)
            if same is not None:
                busy[same] = step
        return busy

    def _give(
        self,
        entry: Mapping,
        step: Mapping,
        piece: dict,
        given: Sequence[gpu_state.GpuState],
        busy: dict,
    ) -> None:
        """Give ``piece`` the GPUs ``given``, of the reading this hand-out is made by
        (none for a piece that takes a slot): it is ``starting``, and holds each GPU
        with its uuid and name from this moment on."""
        piece["state"] = "starting"
        _hold_gpus(piece, given)
        piece["granted_at"] = utc_timestamp()
        self._just_given.add((entry.get("id"), step.get("index"), piece.get("key")))
        same = self._same_work(entry, step, piece)
        if same is not None:
            busy[same] = step

    def _gpu_reason(
        self,
        allowed: list[gpu_state.GpuState],
        taken: set[int],
        leaving: Mapping[int, list[int]],
    ) -> dict:
        """Why a piece that wants a GPU got none: ``gpu_leaving`` when no piece has any
        of those it may use and one is kept for a process whose piece ended or left the
        queue; else ``gpu``."""
        kept = [gpu.index for gpu in allowed if gpu.index in leaving]
        with_a_piece = [
            gpu.index
            for gpu in allowed
            if gpu.index in taken and gpu.index not in leaving
        ]
        if kept and not with_a_piece:
            number = min(kept)
            return _reason(
                "gpu_leaving",
                f"waiting for GPU {number}: a process of a run that ended is still on "
                f"it (pid {leaving[number][0]})",
            )
        return _reason("gpu", "waiting for a GPU")

    def _busy_gpu_reason(self, number: int) -> dict:
        """Why a piece waits when every GPU it may use is free of Detail's work and in
        use by something else. It names the one the piece would be given: the one that
        Start anyway asks about, and starts it on."""
        text = f"waiting for GPU {number}, in use by another program"
        if _on_windows() and self._interactive():
            # Nothing of Detail's can be told apart from another program there.
            text += " or by Detail's own tools"
        return _reason("gpu_other", text)

    # -------------------------------------------- what readers are told
    def _describe(self) -> None:
        """Each entry's ``state``, ``waiting_for`` and ``status_text``, derived for
        readers. Of an entry this scheduler does not act on, only the last two."""
        queue_paused = bool(self.queue.get("paused"))
        taken = self._taken_gpus()
        for row in self.queue["gpus"]:
            if row["index"] in taken:
                row["use"] = "detail"
        for entry in self._entries():
            if not isinstance(entry, dict):
                continue
            if not knows(entry):
                launch = entry.get("launch")
                code = launch.get("code") if isinstance(launch, Mapping) else None
                entry["waiting_for"] = _reason(
                    "newer_queue",
                    f"waiting for a newer Detail: this work was added by {code}, and "
                    "the queue is run by an older one",
                )
                entry["status_text"] = entry["waiting_for"]["text"]
                continue
            entry["start_anyway_gpu"] = self._start_anyway_gpu(entry)
            if queue_store.is_removing(entry):
                entry["state"] = "removing"
                entry["waiting_for"] = _reason("removing", "being removed")
                entry["status_text"] = "being removed"
                continue
            states = [piece.get("state") for _s, piece in _all_pieces(entry)]
            cut_off = "cut_off" in states
            waiting = "waiting" in states
            if cut_off:
                state = "cut_off"
            elif any(each in _ACTIVE for each in states):
                # Also with its rest paused: something of it is at work.
                state = "running"
            elif entry.get("paused"):
                state = "paused"
            else:
                state = "waiting"
            entry["state"] = state
            experiment = str(entry.get("experiment_dir"))
            reason = None
            if experiment not in self._held and (waiting or cut_off):
                reason = self._not_taken.get(experiment) or _open_on(None)
            elif cut_off:
                reason = _reason(
                    "cut_off", "cut off by a restart; resume it to run it again"
                )
            elif entry.get("paused") and waiting:
                reason = _reason("paused", "paused")
            elif queue_paused and waiting:
                reason = _reason("queue_paused", "waiting: the queue is paused")
            elif waiting:
                reason = self._first_piece_reason(entry)
            entry["waiting_for"] = reason
            if state == "running" or reason is None:
                entry["status_text"] = self._running_text(entry)
            else:
                entry["status_text"] = reason["text"]

    def _start_anyway_gpu(self, entry: Mapping) -> int | None:
        """The GPU that Start anyway would start a waiting piece of ``entry`` on, or
        ``None`` when none of them waits for one that another program is using."""
        for step, piece in _all_pieces(entry):
            if piece.get("state") == "waiting":
                key = (entry.get("id"), step.get("index"), piece.get("key"))
                if key in self._busy_gpu:
                    return self._busy_gpu[key]
        return None

    def _first_piece_reason(self, entry: Mapping) -> dict | None:
        for step, piece in _all_pieces(entry):
            if piece.get("state") == "waiting":
                key = (entry.get("id"), step.get("index"), piece.get("key"))
                return self._reasons.get(key)
        return None

    def _running_text(self, entry: Mapping) -> str:
        told = self._progress_text.get(str(entry.get("id")))
        if told is not None:
            return told
        if entry.get("kind") == "job":
            return f"{entry.get('label')} · running"
        steps = [step for step in _steps(entry) if step.get("state") == "ready"]
        step = steps[0] if steps else (_steps(entry) or [{}])[0]
        pieces = _pieces(step)
        done = sum(1 for piece in pieces if piece.get("state") == "done")
        return f"{step.get('module_id')} · {done} of {len(pieces)}"

    # ------------------------------------------------------------- 6: write
    def _drop_old_answers(self) -> None:
        """An answer goes once it is older than ``ANSWER_KEEP_S`` and its request's
        file is gone. While the file is in the folder the answer stays, however old:
        it is what keeps the request from being applied twice. So none goes while a
        request's read is refused: which answer is that one's cannot be told."""
        if self._refused_reads:
            return
        answers = self.queue["answers"]
        now = datetime.now(timezone.utc)
        for request_id in list(answers):
            if request_id in self._seen_requests:
                continue
            answer = answers[request_id]
            at = answer.get("at") if isinstance(answer, Mapping) else None
            age = _seconds_since(at, now)
            if age is None or age > queue_store.ANSWER_KEEP_S:
                del answers[request_id]

    # ------------------------------------- why a process could not be started
    def _keep_not_started(self, entry: Mapping, reason: str) -> None:
        """Keep why a process of ``entry`` could not be started: one row of
        ``not_started`` for each step of the entry that names a run.

        The scheduler writes no record of a run, and an entry with nothing left to
        run leaves the queue, its pieces' reasons with it. The row is what is left:
        reconcile reads it (``queue_store.not_started``) and fails the run's record
        with ``reason`` in place of ``not in the queue``. An entry has its rows
        once: a later reason for the same entry replaces them.
        """
        entry_id = entry.get("id")
        rows = [
            row
            for row in self.queue["not_started"]
            if not (isinstance(row, Mapping) and row.get("entry_id") == entry_id)
        ]
        at = utc_timestamp()
        for step in _steps(entry):
            run_id = step.get("run_id")
            if not isinstance(run_id, str) or not run_id:
                continue
            rows.append(
                {
                    "entry_id": entry_id,
                    "experiment_dir": entry.get("experiment_dir"),
                    "step_kind": step.get("kind"),
                    "run_id": run_id,
                    "label": entry.get("label"),
                    "reason": reason,
                    "at": at,
                }
            )
        self.queue["not_started"] = rows

    def _forget_not_started(self, entry: Mapping) -> None:
        """A run that is added again is no longer one whose process could not be
        started: the rows that name a run of ``entry`` go. Kept, the row of an
        earlier attempt would be read as the reason of this one, were this one's
        process to be lost later."""
        experiment = entry.get("experiment_dir")
        named = {(step.get("kind"), step.get("run_id")) for step in _steps(entry)}
        self.queue["not_started"] = [
            row
            for row in self.queue["not_started"]
            if not (
                isinstance(row, Mapping)
                and row.get("experiment_dir") == experiment
                and (row.get("step_kind"), row.get("run_id")) in named
            )
        ]

    def _drop_old_not_started(self) -> None:
        """A row of ``not_started`` goes once it is older than
        ``NOT_STARTED_KEEP_S``, and so does one whose time cannot be read: nothing
        would ever drop it."""
        now = datetime.now(timezone.utc)
        kept = []
        for row in self.queue["not_started"]:
            age = (
                _seconds_since(row.get("at"), now) if isinstance(row, Mapping) else None
            )
            if age is not None and age <= queue_store.NOT_STARTED_KEEP_S:
                kept.append(row)
        if len(kept) != len(self.queue["not_started"]):
            self.queue["not_started"] = kept

    def _names_another(self, on_disk: Mapping) -> int | None:
        """The pid of another live scheduler that ``queue.json`` names, or ``None``."""
        named = on_disk.get("scheduler")
        if not isinstance(named, Mapping):
            return None
        pid, created = named.get("pid"), named.get("create_time")
        mine = self._me
        if pid == mine["pid"] and isinstance(created, (int, float)):
            if abs(created - mine["create_time"]) <= _START_SLACK_S:
                return None
        if not _whole(pid) or isinstance(created, bool):
            return None
        if not isinstance(created, (int, float)) or named.get("exited_at"):
            return None
        started = processes.process_start(pid)
        if started is None or processes.start_unknown(started):
            return None
        return pid if abs(started - created) <= _START_SLACK_S else None

    def _write_if_changed(self, *, force: bool = False) -> _Written:
        """Write ``queue.json`` when what is held differs from what was last written.

        Before the write, the file's ``scheduler`` member is read: when it names
        another live scheduler, this one writes nothing and stops. A file that cannot
        be read at this check is still this scheduler's alone, and is written over.

        **A write the system refuses does not end the scheduler** (a full disk, a
        folder that is away for a moment). Nothing that waits in the queue starts
        another one, so a scheduler that ended there left its runs waiting until
        Detail was next opened. The file is as it was, what was to be written is
        still held in memory, and the caller stops its tick: the next tick writes
        again. It is said in the log when it begins and when it is over.
        """
        now = json.dumps(self.queue, sort_keys=True)
        if now == self._written and not force:
            return _Written.YES
        path = self.dir / queue_store.QUEUE_FILENAME
        try:
            on_disk = records.read_record(path, _QUEUE_FORMAT)
        except NewerFormatError:
            self._log(
                "a newer Detail's scheduler took this queue; this one is stopping"
            )
            return _Written.TAKEN
        except (OSError, StoredFormatError):
            on_disk = None
        if on_disk is not None:
            other = self._names_another(on_disk)
            if other is not None:
                self._log(
                    f"another scheduler took this queue ({other}); this one is "
                    "stopping"
                )
                return _Written.TAKEN
            self._keep_previous(path)
        try:
            write_queue_file(path, self.queue)
        except OSError as failed:
            if not self._write_failing:
                self._write_failing = True
                self._log(
                    f"could not write {path.name}, trying again at each tick: {failed}"
                )
            return _Written.REFUSED
        if self._write_failing:
            self._write_failing = False
            self._log(f"{path.name} was written again")
        self._written = now
        return _Written.YES

    def _keep_previous(self, path: Path) -> None:
        """Keep the queue as it is on disk, just read, as ``queue.prev.json``, when
        that file is older than :data:`QUEUE_PREV_S`."""
        prev = self.dir / queue_store.QUEUE_PREV_FILENAME
        try:
            if time.time() - prev.stat().st_mtime <= QUEUE_PREV_S:
                return
        except FileNotFoundError:
            pass
        except OSError:
            return
        staged = core_records.temporary_path(prev)
        try:
            shutil.copyfile(path, staged)
            atomic.replace(staged, prev)
        except OSError as failed:
            self._once(f"could not keep {prev.name}: {failed}", f"keep {prev.name}")
            with contextlib.suppress(OSError):
                os.unlink(staged)

    # ------------------------------------------------------------- 8: start
    def _start_given(self) -> bool:
        """Start what was given something and needs a process from the scheduler: a
        single job's worker, and the coordinator of a run that has none. Returns
        whether anything in the queue changed."""
        changed = False
        for entry in self._acted():
            if str(entry.get("experiment_dir")) not in self._held:
                continue
            for step in _steps(entry):
                starting = [p for p in _pieces(step) if p.get("state") == "starting"]
                if not starting:
                    continue
                if entry.get("kind") == "job":
                    for piece in starting:
                        if piece.get("pid") is None:
                            self._start_job(entry, step, piece)
                            changed = True
                elif self._coordinator_pid(entry) is None:
                    self._start_coordinator(entry, step, starting)
                    changed = True
            self._leave_if_ended(entry)
        return changed

    def _given_now(self, entry: Mapping, step: Mapping, piece: Mapping) -> bool:
        key = (entry.get("id"), step.get("index"), piece.get("key"))
        return key in self._just_given

    def _start_job(self, entry: dict, step: dict, piece: dict) -> None:
        run_dir = self._run_dir(entry, step.get("run_dir"))
        if not self._given_now(entry, step, piece):
            # Given by an earlier tick, or by an earlier scheduler, and no pid: never
            # simply started again.
            found = self._find_worker(run_dir)
            if found is not None:
                self._take_as_running(step, piece, found)
                return
        if run_dir is None:
            self._could_not_start(entry, [piece], NO_RUN_DIR_TEXT)
            return
        try:
            # What the piece was given, as the piece holds it: this tick's reading is
            # of a later moment than the give, and may list no GPU.
            given = queue_store.granted_gpus(piece)
        except GrantIdentityError as unknown:
            self._could_not_start(entry, [piece], str(unknown))
            return
        args = [str(run_dir)]
        if piece.get(WAS_CUT_OFF) is True:
            args.append(rundir.RESTARTED_FLAG)
        env = {
            queue_store.QUEUE_PIECE_ENV: str(piece.get("key")),
            **gpus.grant_env(given),
        }
        module, log_name = _WORKER
        proc = self._start(entry, step, module, args, run_dir / log_name, env)
        if isinstance(proc, str):
            self._could_not_start(entry, [piece], proc)
            return
        piece["state"] = "running"
        piece["pid"] = proc.pid
        piece["run_dir"] = step.get("run_dir")
        piece["started_at"] = utc_timestamp()
        piece["reason"] = None
        piece.pop(WAS_CUT_OFF, None)

    def _start_coordinator(self, entry: dict, step: dict, starting: list[dict]) -> None:
        if not all(self._given_now(entry, step, piece) for piece in starting):
            if self._adopt_coordinator(entry):
                return
        run_dir = self._run_dir(entry, step.get("run_dir"))
        refused = NO_RUN_DIR_TEXT
        if run_dir is not None:
            module, log_name = _COORDINATORS[entry["kind"]]
            proc = self._start(
                entry, step, module, [str(run_dir)], run_dir / log_name, {}
            )
            if not isinstance(proc, str):
                for piece in _pieces(step):
                    piece["coordinator_pid"] = proc.pid
                return
            refused = proc
        not_run = [
            p for p in _pieces(step) if p.get("state") in ("waiting", "starting")
        ]
        self._could_not_start(entry, not_run, refused)

    def _could_not_start(self, entry: Mapping, pieces: list[dict], reason: str) -> None:
        """End ``pieces`` ``failed`` as a process that could not be started, and keep
        the reason for the run's record (:meth:`_keep_not_started`)."""
        for piece in pieces:
            self._end_piece(piece, "failed", reason)
        self._keep_not_started(entry, reason)

    def _start(
        self,
        entry: Mapping,
        step: Mapping,
        module: str,
        args: list[str],
        log_path: Path,
        env: Mapping[str, str],
    ):
        """Start one process of an entry, from the entry's copy, with the environment
        its launcher had. Returns the process, or the text of why nothing was started.

        Nothing is started from the installed code, and nothing with an environment
        that is not the entry's own: every launch saves its environment before its
        ``add``, so a file that is not there, cannot be read or holds no variable
        means something went wrong, and the scheduler's own environment is another
        launch's.
        """
        launch = entry.get("launch") or {}
        entry_id = str(entry.get("id"))
        try:
            code = CodeCopy.from_launch(launch)
        except CodeCopyMissingError as missing:
            self._log(f"{entry_id}: {missing}")
            return str(missing)
        try:
            base_env = queue_store.read_launch_env(entry_id)
        except (OSError, StoredFormatError):
            base_env = None
        if not base_env:
            self._log(f"{entry_id}: {ENV_MISSING_TEXT} ({self._env_file(entry_id)})")
            return ENV_MISSING_TEXT
        try:
            proc = _start_process(
                module,
                args,
                code=code,
                experiment_dir=entry.get("experiment_dir"),
                runner_modules=launch.get("runner_modules") or (),
                log_path=log_path,
                base_env=base_env,
                env={
                    queue_store.QUEUE_DIR_ENV: str(self.dir),
                    queue_store.QUEUE_ENTRY_ENV: entry_id,
                    queue_store.QUEUE_STEP_ENV: str(step.get("index")),
                    **env,
                },
            )
        except OSError as failed:
            self._log(f"{entry_id}: {module} could not be started: {failed}")
            # Without the path an OSError's text ends with: this reason is copied into
            # the run's record, and no experiment file holds an absolute path.
            why = str(failed)
            if failed.filename is not None and failed.strerror:
                why = f"[Errno {failed.errno}] {failed.strerror}"
            return f"the process could not be started: {why}"
        self._children.append((proc, entry_id, module))
        self._log(f"{entry_id}: started {module} as {proc.pid}")
        return proc

    # --------------------------------------------------------------- exit
    def _exit_if_idle(self, *, had_requests: bool) -> bool:
        """Exit cleanly once no entry is unfinished and the requests folder has been
        empty for the idle time. Returns whether this scheduler has exited.

        Under ``start.lock``, which a sender takes to start a scheduler: a request
        written while this one decides is either seen here, or finds it gone and
        starts another.
        """
        if self._acted() or had_requests:
            self._idle_since = None
            return False
        now = time.monotonic()
        if self._idle_since is None:
            self._idle_since = now
        if now - self._idle_since < self._idle_exit_s:
            return False
        with contextlib.ExitStack() as held:
            try:
                held.enter_context(
                    atomic.file_lock(
                        self.dir / queue_store.START_LOCK_FILENAME, waiting=_taken
                    )
                )
                waiting = queue_store.request_paths()
            except _LockTaken:
                # Somebody is about to need a scheduler. Not waited for: one the system
                # has suspended would keep every request from being answered.
                return False
            except OSError as refused:
                # What waits is not known, so this is no moment to exit.
                self._once(
                    f"could not look whether to exit, trying again at each tick: {refused}",
                    "look whether to exit",
                )
                return False
            if waiting:
                self._idle_since = None
                return False
            rebuilt = {
                name: self.queue[name]
                for name in ("rebuilt_at", "rebuilt_from_nothing")
            }
            if all(knows(entry) for entry in self._entries()):
                self.queue["scheduler"]["exited_at"] = utc_timestamp()
            # Else an entry this scheduler does not act on remains, and no scheduler
            # that acts on it saw what became of its processes: with no ``exited_at``
            # the one that follows makes the pass after a restart for it.
            self.queue.update(rebuilt_at=None, rebuilt_from_nothing=False)
            written = self._write_if_changed(force=True)
            if written is _Written.REFUSED:
                # The exit was not written, so this scheduler has not exited: it
                # must not say it has in a later write.
                self.queue["scheduler"].pop("exited_at", None)
                self.queue.update(rebuilt)
                return False
            if written is _Written.TAKEN:
                return True
            self._log(f"scheduler {self._me['pid']} exits: the queue is empty")
            self.stop()
            self._start_the_next()
        return True

    def _start_the_next(self) -> None:
        """An entry this scheduler does not act on remains, added by a newer Detail:
        start a scheduler from the copy of the most recently added one, newer code
        that can run it. Never from this scheduler's own copy, so two schedulers never
        hand an entry back and forth."""
        left = [
            entry
            for entry in self._entries()
            if isinstance(entry, Mapping) and not knows(entry)
        ]
        left.sort(key=lambda entry: str(entry.get("added_at")), reverse=True)
        for entry in left:
            launch = entry.get("launch")
            if not isinstance(launch, Mapping):
                continue
            if launch.get("code_key") == self._code_key:
                continue
            try:
                code = CodeCopy.from_launch(launch)
            except CodeCopyMissingError:
                continue
            try:
                pid = _start_scheduler(self.dir, code=code)
            except OSError as failed:
                self._log(f"could not start a scheduler from {code.key}: {failed}")
                return
            self._log(f"started a newer scheduler ({pid}) for {entry.get('id')}")
            return


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        raise SystemExit("usage: python -m detail.executor.scheduler <queue_dir>")
    try:
        codefiles.require_copy()
    except CodeCopyMissingError as refused:
        print(refused, file=sys.stderr, flush=True)  # scheduler.log
        return 1
    experiment_lock.set_process_kind(local.SCHEDULER_KIND)
    # The store's functions read the folder from here, in this process.
    os.environ[queue_store.QUEUE_DIR_ENV] = argv[0]
    return Scheduler(argv[0]).run()


if __name__ == "__main__":
    sys.exit(main())
