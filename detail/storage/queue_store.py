"""The job queue's folder on this computer, and what every process but the scheduler does
with it (``DESIGN_PLAN.md`` §6 *The job queue*).

There is one queue per user account on each computer. Its folder::

    <CONFIG_DIR>/queue/<computer_id>/     DETAIL_QUEUE_DIR names it in a process the
                                          scheduler started
      queue.json                    the queue; only the scheduler writes it
      queue_id.yaml                 the queue's id: made once, never rewritten
      requests/                     one file per request: <sent_ns:020d>_<pid>_<rand6>.json
      env/<entry_id>.json           the environment of the process that launched an entry
      scheduler.lock                locked by the live scheduler
      start.lock                    taken while a scheduler is started or decides to exit
      remove.lock                   taken while a removed run's launch is undone
      queue.prev.json               the queue as it was up to a minute ago
      queue.unreadable-<utc>.json   a queue.json a starting scheduler could not read
      scheduler.log                 the scheduler's output
      scheduler.log.1               the log before it

**Only the scheduler writes ``queue.json``** (``executor/scheduler.py``). Every other
process reads it here (:func:`read_queue`) and asks for a change by writing one request
file (:func:`send_request`), which the scheduler applies and answers in ``queue.json``
(:func:`wait_answer`, :func:`ask`).

**The folder is the user's alone** (mode ``0o700``): a request names the Python and the
code a scheduler starts, and an environment file holds the user's own environment
(private paths and names; no variable whose name says it holds a secret). It is this
computer's own and never part of an experiment, so its files may hold absolute paths.

**Both files change only by adding.** They pass between processes that run different
copies of Detail, so a reader here takes the keys it knows by name and ignores the rest,
at every level.

**A queue has an id** (:func:`queue_id`): a random token, made once with the folder and
kept in it. A run's libraries reference records it, so that another account of this
computer, which has a queue of its own and cannot read this one, can tell that the run
waits somewhere and leaves it alone (§6 *Two accounts on one computer*). It is no name
of a person or of an account.

**An entry's shape has one writer besides the scheduler:** :func:`entry_for_run`, with
:func:`step_entry`. A launch builds the entry its ``add`` request carries with them and
with nothing else (guard: ``tests/executor/test_spawn_seam.py``).

**A scheduler is started when work is added, and is never missing while a request
waits.** Every request but ``hello`` and ``bye`` is followed, right after its file is
written, by :func:`ensure_scheduler`, the one place a scheduler is started from. Three
more calls make up for what that cannot cover: a sender that waits for its answer
looks about once a second whether a scheduler runs (:func:`wait_answer`), for a start
that was skipped while a killed scheduler's lock was still taken;
:func:`pick_up_requests`, for a request whose sender was killed before it got that
far; and :func:`wake`, after a restart of the computer.
"""

from __future__ import annotations

import contextlib
import os
import re
import secrets
import threading
import time
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from detail.core import atomic
from detail.core import gpus
from detail.core import processes
from detail.core.errors import CodeChangedError
from detail.core.errors import CodeCopyError
from detail.core.errors import CodeCopyMissingError
from detail.core.errors import GrantIdentityError
from detail.core.errors import NewerFormatError
from detail.core.errors import QueueError
from detail.core.errors import QueueNotAnsweringError
from detail.core.errors import QueueRefusedError
from detail.core.errors import StoredFormatError
from detail.core.errors import UnreadableFileError
from detail.core.utils import utc_timestamp
from detail.storage import code_copies
from detail.storage import experiment
from detail.storage import experiment_lock
from detail.storage import locations
from detail.storage import records
from detail.storage.code_copies import CodeCopy

#: Set in every process the scheduler starts: the queue folder that process belongs to.
QUEUE_DIR_ENV = "DETAIL_QUEUE_DIR"
#: Set beside it: the entry the process works for, its step, and, for a single job's
#: worker, its piece.
QUEUE_ENTRY_ENV = gpus.QUEUE_ENTRY_ENV
QUEUE_STEP_ENV = "DETAIL_QUEUE_STEP"
QUEUE_PIECE_ENV = "DETAIL_QUEUE_PIECE"
#: The key of a single job's one piece, and so the ``DETAIL_QUEUE_PIECE`` of its worker.
#: It is how a worker knows it reports its own end: a recording's worker has its
#: recording's id there, and its coordinator reports for it.
JOB_PIECE = "job"

ANSWER_WAIT_S = 10  # how long a sender waits for its answer
ANSWER_KEEP_S = 600  # how long the scheduler keeps an answer in queue.json
#: How long ``queue.json`` keeps why a run's process could not be started
#: (``not_started``, :func:`not_started`): long enough for the next reconcile of the
#: run's experiment to copy the reason into the run's record.
NOT_STARTED_KEEP_S = 7 * 24 * 3600
#: A request is applied when it arrives, not at the scheduler's next tick. This is the
#: pace of the three looks that make it so: the scheduler's at its requests folder
#: between two ticks, a sender's for its answer in the first second of its wait
#: (:func:`wait_answer`), and a coordinator's at ``queue.json`` between two reads
#: (``executor/queue_link.py``).
REQUEST_LOOK_S = 0.02
REQUEST_PICKUP_S = 5  # a request this old with no scheduler alive was left behind
SCHEDULER_START_WAIT_S = 10  # how long a new scheduler has to name itself
#: How long a sender waits for another that is starting a scheduler: a little longer than
#: that start can take.
START_LOCK_WAIT_S = SCHEDULER_START_WAIT_S + 2
#: How long a scheduler's lock that no live scheduler explains is given to come free,
#: before a start is given up (:func:`_a_scheduler_has_the_folder`).
SCHEDULER_LOCK_WAIT_S = 2
#: How often a sender that waits for its answer looks whether a scheduler still runs,
#: and starts one when none does (:func:`wait_answer`).
SCHEDULER_LOOK_S = 1.0
#: A ``pending`` record that no queue lists is failed as ``not in the queue`` only when
#: its file was last written more than this long ago: a launch writes its record first
#: and sends its ``add`` a moment later.
NOT_LISTED_AFTER_S = 60

#: How long a process that finds the queue's id file made, and no id in it yet, gives
#: the process that is writing it (:func:`queue_id`).
QUEUE_ID_WAIT_S = 2

QUEUE_FILENAME = "queue.json"
QUEUE_ID_FILENAME = "queue_id.yaml"
QUEUE_PREV_FILENAME = "queue.prev.json"
REQUESTS_DIRNAME = "requests"
ENV_DIRNAME = "env"
SCHEDULER_LOCK_FILENAME = "scheduler.lock"
START_LOCK_FILENAME = "start.lock"
SCHEDULER_LOG_FILENAME = "scheduler.log"
SCHEDULER_LOG_BEFORE_FILENAME = "scheduler.log.1"
#: A ``queue.json`` that could not be read is set aside as ``<prefix><utc>.json``.
QUEUE_UNREADABLE_PREFIX = "queue.unreadable-"

#: The name of a request file. Nothing else in ``requests/`` is read, so the record
#: doorway's temporary file never is.
REQUEST_NAME = re.compile(r"(?P<sent_ns>\d{20})_(?P<pid>\d+)_[0-9a-f]{6}\.json")

#: The states of a piece that has ended: nothing more is started for it.
ENDED_STATES = ("done", "cancelled")

#: The requests that never start a scheduler: with none running they wait in the folder
#: for the next one.
KINDS_THAT_START_NOTHING = frozenset({"hello", "bye"})

_QUEUE_FORMAT = "queue_file"
_REQUEST_FORMAT = "queue_request"
_ENV_FORMAT = "queue_env"
_ID_FORMAT = "queue_id"
#: A queue's id: 16 hexadecimal characters.
_QUEUE_ID = re.compile(r"[0-9a-f]{16}")
_PRIVATE_FOLDER = 0o700
_PRIVATE_FILE = 0o600
_ANSWER_POLL_S = 0.1
#: For how long a sender looks for its answer every ``REQUEST_LOOK_S``, before it looks
#: every ``_ANSWER_POLL_S``: a running scheduler answers within a few looks.
_ANSWER_FAST_S = 1.0
_LOCK_POLL_S = 0.02
#: How far a process's start may be from the one ``queue.json`` gives for the scheduler.
_START_SLACK_S = 1.0
#: What a read of a queue file raises when the file cannot be read: it is damaged or a
#: newer Detail's, or the system refused the read this time (on Windows, a program that
#: has it open for longer than the doorway waits).
#: Every caller that answers for a queue file it cannot read catches this, not half of it.
CANNOT_READ = (OSError, StoredFormatError)

#: The clock a request's name is taken from, and the wait between two looks for an
#: answer. Names of this module's own, so a test can stand in for either.
_clock_ns = time.time_ns
_sleep = time.sleep

_sent_lock = threading.Lock()
_last_sent_ns = 0


# --------------------------------------------------------------------------- #
# the folder
# --------------------------------------------------------------------------- #
def queue_dir(*, create: bool = True) -> Path:
    """This process's queue folder.

    The folder ``DETAIL_QUEUE_DIR`` names when it is set (a process the scheduler
    started), else ``<CONFIG_DIR>/queue/<computer_id>``: one per computer, so two
    computers that share a home folder never run one queue file.

    Args:
        create: Make the folder, ``requests/`` and ``env/`` when they are missing, each
            with mode ``0o700``.

    Raises:
        ComputerIdError: this computer's id cannot be read and ``DETAIL_QUEUE_DIR`` is
            not set.
    """
    override = os.environ.get(QUEUE_DIR_ENV)
    if override:
        folder = Path(override)
    else:
        folder = locations.CONFIG_DIR / "queue" / experiment_lock.computer_id()
    if create:
        for each in (folder, folder / REQUESTS_DIRNAME, folder / ENV_DIRNAME):
            each.mkdir(mode=_PRIVATE_FOLDER, parents=True, exist_ok=True)
    return folder


def scheduler_log_path() -> Path:
    """Where this process's queue keeps its scheduler's log. Creates nothing."""
    return queue_dir(create=False) / SCHEDULER_LOG_FILENAME


def queue_file_path() -> Path:
    """Where this process's ``queue.json`` is. Creates nothing.

    Raises:
        ComputerIdError: the queue folder cannot be named.
    """
    return queue_dir(create=False) / QUEUE_FILENAME


def experiment_key(path: Path | str) -> str:
    """The one spelling of an experiment in the queue's files.

    ``os.path.normcase(os.path.realpath(path))``: symbolic links resolved, a relative
    path made absolute, letter case folded on Windows. Every comparison of two
    experiments in the queue compares keys made here, so two spellings of one folder are
    one experiment.
    """
    return os.path.normcase(os.path.realpath(path))


# --------------------------------------------------------------------------- #
# the queue's id
# --------------------------------------------------------------------------- #
def _read_queue_id(path: Path) -> str | None:
    """The id in the queue id file at ``path``, or ``None`` when there is no file.

    Raises:
        StoredFormatError: the file is there and cannot be read, or holds no id.
        OSError: the system refused the read.
    """
    try:
        found = records.read_record(path, _ID_FORMAT).get("id")
    except FileNotFoundError:
        return None
    if not isinstance(found, str) or not _QUEUE_ID.fullmatch(found):
        raise UnreadableFileError(
            f"{path} cannot be read: it holds no queue id. Delete the file: the "
            "queue is given a new id when a run is next added.",
            path=str(path),
            format=_ID_FORMAT,
        )
    return found


def queue_id(*, create: bool = True) -> str | None:
    """The id of this process's queue: a random token, made once with the queue's
    folder and kept in it (``queue_id.yaml``).

    It says which queue a run waits in, and nothing else: it is no name of a person or
    of an account. A process the scheduler started reads the id of the folder
    ``DETAIL_QUEUE_DIR`` names, which is its scheduler's.

    **Two processes that make it at once agree on one id.** The file is created only
    when it is missing, whole (``records.create_record_whole``: written beside its
    name and given the name by a hard link, which the file system grants to one
    process), and it is never rewritten. So a process that stops while it makes the id
    leaves no empty file to fail every later launch. Every caller returns what the
    file holds, whoever wrote it. Where the file system has no hard links the file is
    made and then written, and a process that finds it made and not yet written waits
    for the writer, up to :data:`QUEUE_ID_WAIT_S`.

    Args:
        create: Make the folder and the id when they are missing. With ``False``
            nothing is created and nothing is waited for.

    Returns:
        The id; ``None`` only with ``create`` false, for a queue that has none yet.

    Raises:
        StoredFormatError: the id's file is there and cannot be read, or holds no id.
        OSError: the system refused the read.
        ComputerIdError: the queue folder cannot be named.
    """
    path = queue_dir(create=create) / QUEUE_ID_FILENAME
    if not create:
        return _read_queue_id(path)
    deadline = time.monotonic() + QUEUE_ID_WAIT_S
    while True:
        try:
            found = _read_queue_id(path)
        except CANNOT_READ:
            # Made a moment ago by another process, which has not written it yet.
            if time.monotonic() >= deadline:
                raise
            _sleep(_LOCK_POLL_S)
            continue
        if found is not None:
            return found
        # Whoever loses this create reads the winner's id at the next turn.
        with contextlib.suppress(FileExistsError):
            records.create_record_whole(path, _ID_FORMAT, {"id": secrets.token_hex(8)})


def where_it_waits(entry: Mapping) -> dict:
    """What a run's libraries reference says of the queue its run waits in, for the
    entry a launch is about to add (``DESIGN_PLAN.md`` §6 *Two accounts on one
    computer*).

    Another account of this computer has a queue of its own and cannot read this one.
    It reads this in the experiment instead: that the run waits in a queue, and what
    it will read.

    Returns:
        ``computer_id``: this computer's, as the experiment lock writes it. ``queue``:
        this process's queue's id (:func:`queue_id`), made now when the queue has none.
        ``reads``: ``{inputs, recordings}``, the ``inputs`` of the entry's steps as the
        entry holds them, and the recordings its pieces are on.

    Raises:
        ComputerIdError: this computer's id cannot be read.
        StoredFormatError, OSError: the queue's id cannot be read.
    """
    inputs: list[dict] = []
    recordings: list[str] = []
    for step in _steps_of(entry):
        reads = step.get("inputs")
        for read in reads if isinstance(reads, list) else []:
            if isinstance(read, Mapping):
                inputs.append(dict(read))
        pieces = step.get("pieces")
        for piece in pieces if isinstance(pieces, list) else []:
            on = piece.get("recording_id") if isinstance(piece, Mapping) else None
            if isinstance(on, str) and on not in recordings:
                recordings.append(on)
    return {
        "computer_id": experiment_lock.computer_id(),
        "queue": queue_id(),
        "reads": {"inputs": inputs, "recordings": recordings},
    }


# --------------------------------------------------------------------------- #
# reading the queue
# --------------------------------------------------------------------------- #
def _read_queue_file(path: Path) -> dict:
    return records.read_record(path, _QUEUE_FORMAT)


def read_queue() -> dict | None:
    """``queue.json`` as the scheduler last wrote it, or ``None`` when there is no file.

    Read through the record doorway, which rides out the moment another process is
    replacing the file. No file is an empty queue to every caller, and a run an empty
    queue does not list is failed, so on Windows, where the name can be missing for some
    milliseconds of a replace, a missing file is looked for again first. Nor is the queue
    empty where the file is missing and its earlier copy is there: a scheduler was stopped
    while it put the queue back, and the next one does it again. Takes no lock and creates
    nothing.

    Raises:
        StoredFormatError: the file is damaged, or missing beside its earlier copy, or
            a newer Detail's scheduler wrote it with a higher number.
        OSError: the system refused the read.
        ComputerIdError: the queue folder cannot be named.
    """
    path = queue_file_path()
    try:
        return atomic.look_again_when_missing(lambda: _read_queue_file(path), path)
    except FileNotFoundError:
        if not (path.parent / QUEUE_PREV_FILENAME).exists():
            return None
        raise UnreadableFileError(
            f"{path.name} cannot be read: it is missing, and {QUEUE_PREV_FILENAME} is not.",
            path=path.name,
            format=_QUEUE_FORMAT,
        ) from None


def _queue_needs_repair() -> bool:
    """Whether ``queue.json`` is damaged, which a scheduler repairs when it starts. Not
    for a newer Detail's file, which this Detail may not write, nor for a read the system
    refused: the file may be whole."""
    try:
        read_queue()
    except NewerFormatError:
        return False
    except StoredFormatError:
        return True
    except OSError:
        return False
    return False


def queue_file_stamp(path: Path | str) -> tuple[int, int, int] | None:
    """What one look at the ``queue.json`` at ``path`` says of it without opening it:
    its modification time, its size and its file number. ``None`` when there is no
    file, or it cannot be looked at.

    The scheduler moves a new file into place at every write, so the stamp of a file
    that was written again differs from the one taken before. That is how a
    coordinator learns between two reads that there is something new to read
    (``executor/queue_link.py``). Two stamps that are equal do not prove that nothing
    was written: a reader that relies on them still reads at its own pace.

    Args:
        path: :func:`queue_file_path`, which the caller asks for once: this is called
            fifty times a second, and working the path out each time cost more than
            the look (measured: 122 against 35 millionths of a second a look).
    """
    try:
        found = os.stat(path)
    except OSError:
        return None
    return (found.st_mtime_ns, found.st_size, found.st_ino)


def scheduler_alive() -> bool:
    """Whether the scheduler ``queue.json`` names is still running.

    Reads the file's ``scheduler.pid`` and ``create_time`` and asks whether that process
    still runs with that start, to within a second. It takes no lock, so it never gets
    in the way of a scheduler that is starting. False with no file, and for a file that
    cannot be read: nothing can be told from it.

    Raises:
        ComputerIdError: the queue folder cannot be named.
    """
    try:
        queue = read_queue()
    except CANNOT_READ:
        return False
    scheduler = None if queue is None else queue.get("scheduler")
    if not isinstance(scheduler, Mapping):
        return False
    pid, created = scheduler.get("pid"), scheduler.get("create_time")
    if isinstance(pid, bool) or not isinstance(pid, int):
        return False
    if isinstance(created, bool) or not isinstance(created, (int, float)):
        return False
    started = processes.process_start(pid)
    return started is not None and abs(started - created) <= _START_SLACK_S


# --------------------------------------------------------------------------- #
# requests
# --------------------------------------------------------------------------- #
def _next_sent_ns() -> int:
    """The time in a request's name: strictly increasing within this process, since
    the clock can repeat a value or go back."""
    global _last_sent_ns
    with _sent_lock:
        _last_sent_ns = max(_clock_ns(), _last_sent_ns + 1)
        return _last_sent_ns


def send_request(
    kind: str, body: Mapping | None = None, *, code: CodeCopy | None = None
) -> str:
    """Write one request file for the scheduler and return the request's id.

    The file is ``requests/<sent_ns:020d>_<pid>_<rand6>.json``. One sender's requests
    sort in the order it sent them; nothing depends on the order between senders. The
    answer is read with :func:`wait_answer`.

    Args:
        kind: What is asked (§6 *Request files*).
        body: What that kind takes; nothing for a kind that takes none.
        code: The copy a scheduler is started from when none runs: for an ``add``, the
            added entry's copy, which the launch still holds.

    Every kind but ``hello`` and ``bye`` then makes sure a scheduler runs
    (:func:`ensure_scheduler`). Those two never start one: with none running they wait
    in the folder for the next.

    Returns:
        The request's id, ``r-`` and 10 hexadecimal characters: the key of its answer.

    Raises:
        CodeChangedError: no scheduler runs, no entry of the queue names a copy to
            start one from, and this process's own code changed since it started. No
            request file is left.
    """
    request_id = f"r-{secrets.token_hex(5)}"
    pid = os.getpid()
    name = f"{_next_sent_ns():020d}_{pid}_{secrets.token_hex(3)}.json"
    path = queue_dir() / REQUESTS_DIRNAME / name
    records.write_record(
        path,
        _REQUEST_FORMAT,
        {
            "id": request_id,
            "kind": kind,
            "pid": pid,
            "sent_at": utc_timestamp(),
            "body": dict(body or {}),
        },
    )
    if kind not in KINDS_THAT_START_NOTHING:
        try:
            ensure_scheduler(code)
        except CodeChangedError:
            # No scheduler runs, and none can be started from this sender's code: the
            # request is not sent.
            with contextlib.suppress(OSError):
                atomic.unlink(path)
            raise
    return request_id


def request_paths() -> list[Path]:
    """The request files waiting in this process's queue folder, in name order.

    Only names of the form ``<20 digits>_<pid>_<6 hex>.json``. Creates nothing.
    """
    folder = queue_dir(create=False) / REQUESTS_DIRNAME
    try:
        names = sorted(os.listdir(folder))
    except (FileNotFoundError, NotADirectoryError):
        return []
    return [folder / name for name in names if REQUEST_NAME.fullmatch(name)]


def read_request(path: Path | str) -> dict:
    """One request file, through the record doorway.

    Raises:
        FileNotFoundError: the file is gone: a scheduler applied it and deleted it.
        StoredFormatError: it cannot be read, or carries a higher number than this
            Detail knows.
    """
    return records.read_record(path, _REQUEST_FORMAT)


def not_answering_text(kind: str | None = None) -> str:
    """What a sender is told when the scheduler does not answer its request: also what
    becomes of the request. It stays in the folder, and the next scheduler applies it.
    """
    text = "The queue on this computer did not answer. "
    if kind == "remove":
        text += "The run may still show as being removed. Remove it again to finish. "
    elif kind is not None and kind not in KINDS_THAT_START_NOTHING:
        text += "It does what you asked as soon as it answers: do not ask again. "
    return f"{text}See {scheduler_log_path()} for why."


def _answer(request_id: str) -> dict | None:
    try:
        queue = read_queue()
    except (OSError, UnreadableFileError):
        # Looked at again until the wait ends: a starting scheduler sets a damaged file
        # aside and writes the queue again, and a refused read says nothing about the
        # answer. The request was sent either way.
        return None
    answers = None if queue is None else queue.get("answers")
    answer = answers.get(request_id) if isinstance(answers, Mapping) else None
    return dict(answer) if isinstance(answer, Mapping) else None


def _start_a_missing_scheduler(code: CodeCopy | None) -> None:
    """Make sure a scheduler runs again when ``queue.json`` names no live one: what a
    sender does while it waits for its answer. One read of the file when a scheduler
    runs. It raises nothing: the wait goes on, and ends as it would have.

    The start that follows a request is skipped when the scheduler's lock is taken and
    stays taken for longer than ``SCHEDULER_LOCK_WAIT_S`` (a killed scheduler whose
    lock the system is slow to let go of). Nothing else would start a scheduler until
    the next request, and this sender would be told the queue did not answer.
    """
    try:
        if not scheduler_alive():
            ensure_scheduler(code)
    except (
        OSError,
        CodeChangedError,
        CodeCopyError,
        CodeCopyMissingError,
        experiment_lock.ComputerIdError,
    ):
        return  # the sender's wait says what it is told; scheduler.log says why


def wait_answer(
    request_id: str,
    timeout_s: float = ANSWER_WAIT_S,
    *,
    code: CodeCopy | None = None,
    starts: bool = True,
) -> dict:
    """The scheduler's answer to a request, ``{ok, message, at}``, read from
    ``queue.json``.

    **It looks every ``REQUEST_LOOK_S`` for its first second**, then every
    ``_ANSWER_POLL_S``: a running scheduler applies a request when it arrives, so the
    answer is there within a few looks, and a sender that waited a tenth of a second
    for each look would be the slowest part of a launch.

    **While it waits, it makes sure a scheduler runs.** About once a second
    (``SCHEDULER_LOOK_S``), when ``queue.json`` names no live scheduler, it calls
    :func:`ensure_scheduler` again, with ``code`` when the sender has a copy (an
    ``add``). So a start that was skipped right after the request was written, for a
    lock that took too long to come free, is made up for by the sender that waits, and
    its one request is answered. An error of that start is not raised from here.

    Args:
        request_id: The request, as :func:`send_request` returned it.
        timeout_s: How long to wait. A start made meanwhile can make the wait longer.
        code: The copy a scheduler is started from when none runs, as for
            :func:`send_request`.
        starts: False for a request that never starts a scheduler (``hello``,
            ``bye``): its wait starts none either.

    Raises:
        QueueNotAnsweringError: no answer within ``timeout_s``. The request stays in
            the folder: the next scheduler applies it.
    """
    asked_at = time.monotonic()
    deadline = asked_at + timeout_s
    look_at = asked_at + SCHEDULER_LOOK_S
    while True:
        answer = _answer(request_id)
        if answer is not None:
            return answer
        now = time.monotonic()
        if now >= deadline:
            raise QueueNotAnsweringError(not_answering_text())
        if starts and now >= look_at:
            _start_a_missing_scheduler(code)
            look_at = time.monotonic() + SCHEDULER_LOOK_S
            continue  # the start may have taken a while: look for the answer first
        _sleep(REQUEST_LOOK_S if now - asked_at < _ANSWER_FAST_S else _ANSWER_POLL_S)


def ask(
    kind: str,
    body: Mapping | None = None,
    *,
    code: CodeCopy | None = None,
    timeout_s: float = ANSWER_WAIT_S,
) -> dict:
    """Send a request, wait for its answer, and return it: the one copy of "send, wait,
    raise" for a sender that needs the outcome. While it waits it makes sure a
    scheduler runs, as :func:`wait_answer` does, but for ``hello`` and ``bye``, which
    never start one.

    Raises:
        QueueRefusedError: the scheduler answered ``ok: false``; the message is the
            scheduler's.
        QueueNotAnsweringError: no answer within ``timeout_s``.
    """
    request_id = send_request(kind, body, code=code)
    try:
        answer = wait_answer(
            request_id,
            timeout_s,
            code=code,
            starts=kind not in KINDS_THAT_START_NOTHING,
        )
    except QueueNotAnsweringError:
        raise QueueNotAnsweringError(not_answering_text(kind)) from None
    if not answer.get("ok"):
        raise QueueRefusedError(str(answer.get("message") or ""))
    return answer


# --------------------------------------------------------------------------- #
# taking a run out of the queue, in two steps
# --------------------------------------------------------------------------- #
#: An entry's member, in ``queue.json``, that says it is being removed: nothing of it is
#: started, and its remover is undoing what its launch wrote, or was stopped at it. True,
#: or absent: absent means false.
REMOVING = "removing"
BEING_REMOVED_TEXT = (
    "This run is being removed from the queue. Remove it again to finish."
)
#: Taken by whoever undoes a launch, and by a cancel of a run that is being removed.
#: The scheduler never takes it: a remover the system has suspended stops nobody else.
REMOVE_LOCK_FILENAME = "remove.lock"
REMOVE_LOCK_WAIT_S = 10


def is_removing(entry: Mapping) -> bool:
    return entry.get(REMOVING) is True


@contextlib.contextmanager
def remove_lock() -> Iterator[None]:
    """The one removal at work in this queue. A process that is killed lets go of it.

    Raises:
        QueueError: another process has had it for :data:`REMOVE_LOCK_WAIT_S`.
        OSError: the lock cannot be taken.
        ComputerIdError: the queue folder cannot be named.
    """
    give_up_at = time.monotonic() + REMOVE_LOCK_WAIT_S

    def waiting() -> None:
        if time.monotonic() >= give_up_at:
            raise QueueError(
                "Another Detail window or command is removing a run from the queue. "
                "Try again when it is done."
            )

    with atomic.file_lock(queue_dir() / REMOVE_LOCK_FILENAME, waiting=waiting):
        yield


def _given_before(piece: Mapping) -> bool:
    """Whether the piece was ever given something: it carries a reason or the time."""
    return piece.get("reason") is not None or piece.get("granted_at") is not None


def piece_started(piece: Mapping) -> bool:
    """Whether the piece ever left ``waiting``. A piece a restart cut off and a resume
    set waiting again has: it keeps its reason. A state this Detail does not know counts
    as started."""
    return piece.get("state") != "waiting" or _given_before(piece)


def why_not_removed(entry: Mapping) -> str | None:
    """Why *Remove from queue* is refused for an entry, in the words the user reads, or
    ``None`` when it may be removed: every piece of it reads as never started.

    The one rule: the scheduler refuses by it, and every surface offers by it.

    It reads three members of each piece (``state``, ``reason``, ``granted_at``), so it
    needs no knowledge of what else the entry holds. What it cannot read counts as
    started: steps or pieces that are no list, a step or a piece that is no object.
    """
    started = (
        f"{entry.get('label')} has started, so it cannot be removed. Cancel it instead."
    )
    steps = entry.get("steps")
    if not isinstance(steps, list):
        return started
    cancelled = False
    for step in steps:
        pieces = step.get("pieces") if isinstance(step, Mapping) else None
        if not isinstance(pieces, list):
            return started
        for piece in pieces:
            if not isinstance(piece, Mapping):
                return started
            if not piece_started(piece):
                continue
            if piece.get("state") != "cancelled" or _given_before(piece):
                return started
            cancelled = True
    if cancelled:
        return (
            f"{entry.get('label')} has a cancelled recording, so it cannot be removed. "
            "Cancel the run instead."
        )
    return None


def why_not_started_anyway(queue: Mapping, entry: Mapping) -> str | None:
    """Why *Start anyway* does not apply to an entry, in the words the user reads, or
    ``None`` when it does. The one rule, for the scheduler and for every surface.

    A pause is the user's own word, so it is not passed over: the run would wait for the
    resume all the same.
    """
    if queue.get("paused"):
        return "The queue is paused. Resume it first."
    if entry.get("paused"):
        return f"{entry.get('label')} is paused. Resume it first."
    if entry.get("start_anyway_gpu") is None:
        return (
            f"{entry.get('label')} is not waiting for a GPU that another program is "
            "using."
        )
    return None


# --------------------------------------------------------------------------- #
# making sure a scheduler runs
# --------------------------------------------------------------------------- #
class _LockTaken(Exception):
    """Another process has the lock that was tried."""


def _lock_taken(path: Path) -> bool:
    """Whether another process has the lock at ``path``: it is taken without waiting,
    and let go at once."""

    def taken() -> None:
        raise _LockTaken

    try:
        with atomic.file_lock(path, waiting=taken):
            return False
    except _LockTaken:
        return True


def _a_scheduler_has_the_folder(folder: Path) -> bool:
    """Whether a scheduler runs for ``folder``, or is starting: its lock is taken.

    A lock that is taken while ``queue.json`` names no live scheduler is one of two
    things. A scheduler that is starting has the lock and has not named itself yet. Or
    a scheduler was killed, and the system has not let go of its lock yet: a process's
    locks go when its last thread has ended, which on a busy computer is a moment after
    the process stops being listed as running. A start skipped for the second would
    leave the queue with no scheduler and nothing to start one (:func:`wake` runs once,
    when Detail is opened). So the lock is tried again, for up to
    :data:`SCHEDULER_LOCK_WAIT_S`: it comes free and a scheduler is started, or a live
    scheduler names itself and none is needed.
    """
    lock = folder / SCHEDULER_LOCK_FILENAME
    deadline = time.monotonic() + SCHEDULER_LOCK_WAIT_S
    while _lock_taken(lock):
        if scheduler_alive() or time.monotonic() >= deadline:
            return True
        _sleep(_LOCK_POLL_S)
    return False


def _unfinished_entries() -> list[Mapping]:
    """The entries of ``queue.json``; none when there is no file or it cannot be read."""
    try:
        queue = read_queue()
    except CANNOT_READ:
        return []
    entries = None if queue is None else queue.get("entries")
    if not isinstance(entries, list):
        return []
    return [entry for entry in entries if isinstance(entry, Mapping)]


def _copy_the_queue_names() -> CodeCopy | None:
    """The copy of the most recently added entry of ``queue.json`` whose copy is still
    there, or ``None``. The queue keeps the copies its entries name."""
    entries = _unfinished_entries()
    entries.sort(key=lambda entry: str(entry.get("added_at")), reverse=True)
    for entry in entries:
        launch = entry.get("launch")
        if not isinstance(launch, Mapping):
            continue
        try:
            return CodeCopy.from_launch(launch)
        except CodeCopyMissingError:
            continue
    return None


def _named_itself(pid: int, asked_at: float) -> bool:
    """Whether ``queue.json`` names a live scheduler that is the one just started: its
    pid, or one that started after it was asked for (where the Python a scheduler is
    started with is itself a launcher, the pid that was started is not the
    scheduler's)."""
    try:
        queue = read_queue()
    except CANNOT_READ:
        return False
    named = None if queue is None else queue.get("scheduler")
    if not isinstance(named, Mapping) or named.get("exited_at"):
        return False
    created = named.get("create_time")
    if named.get("pid") != pid:
        if isinstance(created, bool) or not isinstance(created, (int, float)):
            return False
        if created < asked_at - _START_SLACK_S:
            return False
    return scheduler_alive()


def ensure_scheduler(code: CodeCopy | None = None) -> None:
    """Make sure a scheduler runs for this process's queue folder: start one when none
    does (``DESIGN_PLAN.md`` §6 *The scheduler process*).

    Under ``start.lock``, kept only for this start, so two senders start one scheduler
    and not two. A scheduler that is deciding to exit takes the same lock, so a request
    written meanwhile is either seen by it, or finds it gone here and starts another.

    **Which copy the scheduler starts from**, never the checkout: ``code`` when given
    (an ``add``: the added entry's copy); else the copy of the most recently added
    entry of ``queue.json`` whose copy is still there; else a copy of this process's
    own code (``code_copies.for_launch``), held here until the started scheduler holds
    it itself.

    Returns once ``queue.json`` names the new scheduler, or after
    ``SCHEDULER_START_WAIT_S``: a sender that waits for an answer is then told the
    queue did not answer.

    Raises:
        CodeChangedError: the scheduler would start from this process's own code, and
            that code changed since the process started.
        CodeCopyError: the copy of this process's code could not be made.
        OSError: the scheduler could not be started.
        ComputerIdError: the queue folder cannot be named.
    """
    # storage/ imports nothing else from executor/: these two start and log a process.
    from detail.executor import local
    from detail.executor import scheduler

    folder = queue_dir()
    give_up_at = time.monotonic() + START_LOCK_WAIT_S

    def waiting() -> None:
        if time.monotonic() >= give_up_at:
            raise _LockTaken

    with contextlib.ExitStack() as held:
        try:
            held.enter_context(
                atomic.file_lock(folder / START_LOCK_FILENAME, waiting=waiting)
            )
        except _LockTaken:
            return  # by a process the system has suspended, say: it stops nobody else
        if _a_scheduler_has_the_folder(folder):
            return
        if code is None:
            code = _copy_the_queue_names()
        if code is None:
            code = held.enter_context(code_copies.for_launch())
        # Before the start: Windows does not rename a log its scheduler has open.
        scheduler.rotate_log(folder)
        asked_at = time.time()
        pid = local.start_scheduler(folder, code=code)
        deadline = time.monotonic() + SCHEDULER_START_WAIT_S
        while not _named_itself(pid, asked_at):
            if time.monotonic() >= deadline:
                return
            if os.name != "nt" and not local.pid_alive(pid):
                return  # it ended at once; its log says why
            _sleep(_ANSWER_POLL_S)


def _waiting_requests_need_a_scheduler() -> tuple[bool, CodeCopy | None]:
    """Whether a request older than ``REQUEST_PICKUP_S`` waits that a scheduler must
    apply, and the copy to start one from when the first such request is an ``add``."""
    now_ns = _clock_ns()
    for path in request_paths():
        sent_ns = int(REQUEST_NAME.fullmatch(path.name)["sent_ns"])
        if now_ns - sent_ns < REQUEST_PICKUP_S * 1_000_000_000:
            continue
        try:
            request = read_request(path)
        except FileNotFoundError:
            continue
        except CANNOT_READ:
            return True, None  # a scheduler answers it, or deletes it
        kind = request.get("kind")
        if kind in KINDS_THAT_START_NOTHING:
            continue
        body = request.get("body")
        launch = body.get("launch") if isinstance(body, Mapping) else None
        if kind == "add" and isinstance(launch, Mapping):
            try:
                return True, CodeCopy.from_launch(launch)
            except CodeCopyMissingError:
                return True, None
        return True, None
    return False, None


def pick_up_requests() -> None:
    """Start a scheduler for requests that were left with none.

    A request file older than ``REQUEST_PICKUP_S`` while no scheduler is alive was not
    applied: its sender was killed before it could start a scheduler, or the scheduler
    stopped with requests waiting. :func:`ensure_scheduler` is called, for an ``add``
    with that request's own copy. ``hello`` and ``bye`` alone start nothing.

    Raises:
        What :func:`ensure_scheduler` raises.
    """
    if scheduler_alive():
        return
    needed, code = _waiting_requests_need_a_scheduler()
    if needed:
        ensure_scheduler(code)


def wake() -> None:
    """Start a scheduler when the queue holds work that is not paused and none runs.

    After a restart of the computer nothing else starts one: Detail installs nothing
    that starts at login. A queue whose every entry is paused (each was cut off by the
    restart, or paused by the user) waits for a person, and starts none. So does one whose
    every entry is being removed. A damaged ``queue.json`` starts one: which runs wait is
    not known until a scheduler has put the queue back.

    Raises:
        What :func:`ensure_scheduler` raises.
    """
    nothing_to_start = all(
        entry.get("paused") or is_removing(entry) for entry in _unfinished_entries()
    )
    if nothing_to_start and not _queue_needs_repair():
        return
    if not scheduler_alive():
        ensure_scheduler()


# --------------------------------------------------------------------------- #
# the environment of a run's processes
# --------------------------------------------------------------------------- #
def _env_path(entry_id: str, *, create: bool) -> Path:
    return queue_dir(create=create) / ENV_DIRNAME / f"{entry_id}.json"


def write_launch_env(entry_id: str) -> Path:
    """Write ``env/<entry_id>.json``: this process's environment, for the processes the
    scheduler starts for that entry.

    A launch calls it before it sends its ``add``. ``variables`` holds every variable of
    this process but those no process inherits (``local.inheritable_env``: the run's own
    variables, and a ``CUDA_VISIBLE_DEVICES`` that was this process's grant of GPUs, never
    one the user set), less those whose names say they hold a secret
    (``local.without_secrets``). A secret under a name that does not say so is kept: what
    is left is the user's own (private paths and names), so the file is written with mode
    ``0o600``.

    Returns:
        The file's path.
    """
    # The one list of the variables no process inherits is the executor's.
    from detail.executor import local

    path = _env_path(entry_id, create=True)
    variables = local.without_secrets(local.inheritable_env(os.environ))
    records.write_record(
        path,
        _ENV_FORMAT,
        {
            "entry_id": entry_id,
            "written_at": utc_timestamp(),
            "variables": variables,
        },
        permissions=_PRIVATE_FILE,
    )
    return path


def read_launch_env(entry_id: str) -> dict[str, str] | None:
    """The environment :func:`write_launch_env` kept for an entry, or ``None`` when
    there is no file, or the file holds no variables to give back.

    Raises:
        StoredFormatError: the file cannot be read.
    """
    try:
        return _read_env_file(_env_path(entry_id, create=False))
    except FileNotFoundError:
        return None


def _read_env_file(path: Path) -> dict[str, str] | None:
    variables = records.read_record(path, _ENV_FORMAT).get("variables")
    if not isinstance(variables, Mapping):
        return None
    return {
        str(name): value for name, value in variables.items() if isinstance(value, str)
    }


# --------------------------------------------------------------------------- #
# the one builder of an entry
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class StepSpec:
    """What a launch says of one step of the entry it adds."""

    kind: str  # a step's kind (queue.json)
    module_id: str
    run_id: str | None
    run_dir: str | None  # POSIX, from the experiment folder
    allowed_gpus: str | list[int] | list[str]  # "any", GPU numbers, [] or ["mps"]
    pieces: tuple[tuple[str, str | None, int], ...]  # (key, recording_id, gpus_wanted)
    inputs: tuple[dict, ...] = ()


def step_entry(index: int, spec: StepSpec) -> dict:
    """One step of an entry, its pieces ``waiting``.

    The step is ``ready``. The four keys only a chain of steps uses are written empty.

    Args:
        index: The step's place in its entry, from 1.
        spec: What the launch says of the step.
    """
    allowed = spec.allowed_gpus
    return {
        "index": index,
        "kind": spec.kind,
        "module_id": spec.module_id,
        "run_id": spec.run_id,
        "run_dir": spec.run_dir,
        "inputs": [dict(read) for read in spec.inputs],
        "allowed_gpus": allowed if isinstance(allowed, str) else list(allowed),
        "state": "ready",
        "check_pid": None,
        "config": None,
        "reads": {},
        "unfit_gpus": [],
        "pieces": [
            {
                "key": key,
                "recording_id": recording_id,
                "gpus_wanted": gpus_wanted,
                "state": "waiting",
            }
            for key, recording_id, gpus_wanted in spec.pieces
        ],
    }


def entry_for_run(
    experiment_dir: Path | str,
    kind: str,
    steps: Sequence[StepSpec],
    *,
    label: str,
    launch: Mapping,
    added_from: str,
    record_before: Mapping | None = None,
) -> dict:
    """The entry an ``add`` request carries.

    A new id, ``experiment_dir`` through :func:`experiment_key`, ``experiment_name``
    from the experiment's ``config.yaml``, ``place`` ``local``, ``chain`` null, every
    piece ``waiting`` and every step ``ready``. Computes nothing from a module: the
    caller passes each piece's ``gpus_wanted`` and each step's ``inputs``, read off its
    checked configs. What the scheduler knows of an entry (its state, why it waits, what
    each piece was given) the scheduler writes.

    Args:
        experiment_dir: The experiment the run is in.
        kind: ``run``, ``job`` or ``distill``.
        steps: The entry's steps, in order.
        label: What the queue's What column says, and the name of the entry in the
            queue's messages.
        launch: ``CodeCopy.to_launch()`` of the run's copy.
        added_from: ``gui``, ``cli`` or ``api``.
        record_before: What a launch that queues an existing run again replaced in the
            run's record, stored as it is passed, so that removing the entry can put it
            back. ``None`` for a launch that created its record.

    Raises:
        FileNotFoundError, StoredFormatError: the experiment's ``config.yaml`` is
            missing or cannot be read.
    """
    return {
        "id": f"q{secrets.token_hex(3)}",
        "kind": kind,
        "experiment_dir": experiment_key(experiment_dir),
        "experiment_name": experiment.read_config(experiment_dir)["name"],
        "label": label,
        "added_at": utc_timestamp(),
        "added_from": added_from,
        "place": "local",
        "record_before": None if record_before is None else dict(record_before),
        "launch": dict(launch),
        "steps": [step_entry(index, spec) for index, spec in enumerate(steps, 1)],
        "chain": None,
    }


# --------------------------------------------------------------------------- #
# which entry a run has, and telling the queue of a cancel
# --------------------------------------------------------------------------- #
def _waiting_adds() -> list[dict]:
    """The entry of every ``add`` request still waiting in the requests folder: a
    launch that no scheduler has applied yet. A request that is gone by the time it is
    read was applied meanwhile, and a damaged one adds nothing.

    Raises:
        OSError: the system refused the read of a request. It may be the ``add`` that
            the caller looks for, so it is not passed over.
    """
    entries = []
    for path in request_paths():
        try:
            request = read_request(path)
        except (FileNotFoundError, StoredFormatError):
            continue
        body = request.get("body")
        if request.get("kind") != "add" or not isinstance(body, Mapping):
            continue
        # ``position`` says where the entry goes; it is no member of the entry.
        entries.append({k: v for k, v in body.items() if k != "position"})
    return entries


def listed_entries() -> tuple[list[dict], list[dict]]:
    """Every unfinished entry this computer's queue lists, in two lists: those of
    ``queue.json``, in queue order, and those of the ``add`` requests still waiting that
    the file does not hold yet (a launch no scheduler has answered).

    The requests are read first. A scheduler deletes a request only after the write of
    ``queue.json`` that holds its entry, so an entry read in this order is found in one
    of the two, whenever the scheduler applies its request.

    Raises:
        StoredFormatError, OSError: ``queue.json`` cannot be read (:data:`CANNOT_READ`).
    """
    waiting = _waiting_adds()
    queue = read_queue()
    entries = [] if queue is None else queue.get("entries")
    listed = [dict(entry) for entry in entries or [] if isinstance(entry, Mapping)]
    known = {entry.get("id") for entry in listed}
    return listed, [entry for entry in waiting if entry.get("id") not in known]


def add_is_queued(entry_id: str) -> bool:
    """Whether the ``add`` of the entry ``entry_id`` reached this computer's queue: its
    request still waits in the requests folder, or ``queue.json`` holds the entry.

    For a launch whose ``add`` raised: only this says whether the run was added. An
    error raised once the request file is written (a scheduler that cannot be started,
    a queue file that cannot be read for the answer) leaves a run that is queued and
    will start, and must not be added again; one raised before leaves nothing. The
    requests are read first, as :func:`listed_entries` reads them. A queue file that
    cannot be read holds no entry that can be told, so only the request counts then.
    **A request whose read is refused counts as this ``add``**: a launch undone while
    its run is queued starts a run that has no record, and one kept without need is
    failed by the next reconcile.
    """
    try:
        waiting = _waiting_adds()
    except OSError:
        return True
    if any(entry.get("id") == entry_id for entry in waiting):
        return True
    return any(entry.get("id") == entry_id for entry in _unfinished_entries())


def already_queued_text(label: object) -> str:
    """What a launch is told when the queue lists its run already."""
    return f"{label} is already in the queue."


def listed_already(entry: Mapping, entries: Iterable[object]) -> Mapping | None:
    """The one of ``entries`` that lists a run of ``entry`` already and has not ended:
    another entry, of the same experiment, with a step of the same kind and run id.

    An entry whose every piece has ended does not count. Its run's record is written
    before its coordinator says ``step_done``, so the run can be queued again while the
    entry is still listed. What cannot be read counts as not ended.
    """

    def runs(of: Mapping) -> set[tuple]:
        named = [
            (of.get("experiment_dir"), step.get("kind"), step.get("run_id"))
            for step in _steps_of(of)
        ]
        return {run for run in named if all(isinstance(part, str) for part in run)}

    def ended(other: Mapping) -> bool:
        for step in _steps_of(other):
            pieces = step.get("pieces")
            if not isinstance(pieces, list):
                return False
            for piece in pieces:
                state = piece.get("state") if isinstance(piece, Mapping) else None
                if state not in ENDED_STATES:
                    return False
        return True

    wanted = runs(entry)
    for other in entries:
        if not isinstance(other, Mapping) or other.get("id") == entry.get("id"):
            continue
        if runs(other) & wanted and not ended(other):
            return other
    return None


def _steps_of(entry: Mapping) -> list[Mapping]:
    steps = entry.get("steps")
    if not isinstance(steps, list):
        return []
    return [step for step in steps if isinstance(step, Mapping)]


def find_listed(
    experiment_dir: Path | str, step_kind: str, run_id: str
) -> tuple[dict, int] | None:
    """:func:`find_entry`, with the entry's place in the queue: from 1 in
    ``queue.json``'s order, and 0 for an entry found only in a waiting ``add`` request,
    which has no place yet.

    Raises:
        StoredFormatError, OSError: ``queue.json`` cannot be read (:data:`CANNOT_READ`).
    """
    key = experiment_key(experiment_dir)
    queued, waiting = listed_entries()
    places = list(range(1, len(queued) + 1)) + [0] * len(waiting)
    for entry, place in zip(queued + waiting, places):
        if entry.get("experiment_dir") != key:
            continue
        for step in _steps_of(entry):
            if step.get("kind") == step_kind and step.get("run_id") == run_id:
                return entry, place
    return None


def find_entry(experiment_dir: Path | str, step_kind: str, run_id: str) -> dict | None:
    """The unfinished entry whose step of that kind names ``run_id`` in this experiment.

    It is looked for in ``queue.json``, and in the ``add`` requests still waiting in the
    requests folder (a launch no scheduler has answered yet). The experiment is compared
    by :func:`experiment_key`, so any spelling of its folder finds it. It is what "the
    queue lists this run" means: reconcile and every cancel ask it.

    Args:
        experiment_dir: The experiment the run is in.
        step_kind: The kind of the step, as ``queue.json`` names it: ``processing``,
            ``analysis``, ``dataset``, ``model``, ``export`` or ``distill``.
        run_id: The run record's id (``run_014``, ``an_03``, ``model_002``).

    Returns:
        The entry, or ``None`` when the queue lists none for that run.

    Raises:
        StoredFormatError, OSError: ``queue.json`` cannot be read (:data:`CANNOT_READ`).
    """
    found = find_listed(experiment_dir, step_kind, run_id)
    return None if found is None else found[0]


def entry_of_run_dir(run_dir: Path | str) -> dict | None:
    """The unfinished single-job entry whose run directory this is, or ``None``.

    The same two places are searched as for :func:`find_entry`. Only an entry of kind
    ``job`` has a run directory of its own to be found by: the folder of one recording's
    job in a processing run is no entry's run directory, so it gives ``None``.

    Raises:
        StoredFormatError, OSError: ``queue.json`` cannot be read (:data:`CANNOT_READ`).
    """
    wanted = experiment_key(run_dir)
    queued, waiting = listed_entries()
    for entry in queued + waiting:
        experiment_dir = entry.get("experiment_dir")
        if entry.get("kind") != "job" or not isinstance(experiment_dir, str):
            continue
        if not wanted.startswith(experiment_dir):
            continue  # another experiment's: nothing of it is looked up on disk
        for step in _steps_of(entry):
            relative = step.get("run_dir")
            if not isinstance(relative, str) or not relative:
                continue
            if experiment_key(Path(experiment_dir) / relative) == wanted:
                return entry
    return None


def not_started(experiment_dir: Path | str, step_kind: str, run_id: str) -> dict | None:
    """Why the process of a run could not be started, as the scheduler kept it.

    An entry whose first process cannot be started leaves the queue at once, and the
    scheduler writes no record of a run. It keeps the reason in ``queue.json``'s
    ``not_started`` for :data:`NOT_STARTED_KEEP_S`, one row for each run of the entry,
    and reconcile copies it into the run's record. The experiment is compared by
    :func:`experiment_key`, so any spelling of its folder finds the row.

    Args:
        experiment_dir: The experiment the run is in.
        step_kind: The kind of the run's step, as for :func:`find_entry`.
        run_id: The run record's id (``run_014``, ``an_03``, ``model_002``).

    Returns:
        The row, ``{entry_id, experiment_dir, step_kind, run_id, label, reason, at}``:
        the last one kept, when several name the run. ``None`` when the queue keeps
        none for it: its process was started, the row was dropped for its age, the
        queue's file was put back from an earlier one, or there is no queue file.

    Raises:
        StoredFormatError, OSError: ``queue.json`` cannot be read (:data:`CANNOT_READ`).
    """
    queue = read_queue()
    rows = None if queue is None else queue.get("not_started")
    if not isinstance(rows, list):
        return None  # an older scheduler's file: it kept no reason
    key = experiment_key(experiment_dir)
    found = None
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        if row.get("step_kind") != step_kind or row.get("run_id") != run_id:
            continue
        folder = row.get("experiment_dir")
        if isinstance(folder, str) and experiment_key(folder) == key:
            found = dict(row)
    return found


def _is_being_removed(entry_id: str) -> bool:
    return any(
        entry.get("id") == entry_id and is_removing(entry)
        for entry in _unfinished_entries()
    )


def tell_cancel(entry_id: str, *, recording_id: str | None = None) -> bool:
    """Tell the queue that an entry, or one recording of it, is cancelled, and wait for
    the scheduler's answer (:func:`ask` of a ``cancel`` request).

    Every cancel calls it first, so that a run cancelled while it waits is never
    started afterwards. With no ``recording_id`` the entry's waiting pieces become
    ``cancelled`` and the entry leaves the queue; with one, that recording's waiting
    piece does, and the entry stays for the others. A piece of that recording that
    was already given its GPUs or its slot (``starting``) keeps them and carries
    ``cancel_requested`` from then on, for its run's coordinator to act on
    (:func:`piece_cancel_requested`).

    **A scheduler that does not answer does not stop a cancel.** The caller still
    writes the run's cancel marker, and a worker or a coordinator started later finds it
    and runs nothing.

    Returns:
        ``False``, and nothing is raised, when no scheduler took the request yet: none
        answered in ``ANSWER_WAIT_S``. The request stays in the folder, and the next
        scheduler applies it before it starts anything. For a whole entry, also when
        the request could not be sent at all: the queue's folder cannot be written, or
        no scheduler runs and none can be started (this process's code changed since
        it started, or no copy of it can be made). The cancel of a run then goes on to
        the run's own processes and records, and its marker keeps a process started
        later from running it.

    Raises:
        QueueRefusedError: the scheduler refused the request; the message is its own.
        QueueError: the run is being removed, and its remover is still at work.
        OSError, CodeChangedError, CodeCopyError, ComputerIdError: the request could
            not be sent, or no scheduler could be started for it, for one recording
            of an entry. The entry's run goes on, so nothing else would keep that
            recording from running: a ``False`` here was a cancel lost without a
            word.
    """
    body = {"entry_id": entry_id}
    if recording_id is not None:
        body["recording_id"] = recording_id
    # A run that is being removed is let go of by one process at a time: its remover may
    # be between its last look and its write, and once the entry is gone the run can be
    # queued again.
    alone = remove_lock() if _is_being_removed(entry_id) else contextlib.nullcontext()
    try:
        # The wait is read here, not bound as a default: a test shortens it.
        with alone:
            ask("cancel", body, timeout_s=ANSWER_WAIT_S)
    except QueueNotAnsweringError:
        return False
    except (
        OSError,
        CodeChangedError,
        CodeCopyError,
        experiment_lock.ComputerIdError,
    ):
        # No scheduler has the request: it was not written, was taken back
        # (``send_request``, for code that changed), or waits with none to apply it.
        if recording_id is not None:
            raise
        return False
    return True


#: The ``reason`` of a piece a restart cut off: what a person is shown. It is written and
#: never compared; :data:`WAS_CUT_OFF` is what the code goes by.
CUT_OFF_REASON = "cut off by a restart"
#: A piece's member, in ``queue.json``, that says a restart cut the piece off. True, or
#: absent: absent means false. The scheduler sets it with the state ``cut_off``; the
#: piece keeps it while it waits again after a resume, and loses it when it starts.
WAS_CUT_OFF = "was_cut_off"


def _piece_keys(entry: Mapping | None, wanted) -> frozenset[str]:
    keys = set()
    for step in _steps_of(entry or {}):
        pieces = step.get("pieces")
        for piece in pieces if isinstance(pieces, list) else []:
            if not isinstance(piece, Mapping) or not wanted(piece):
                continue
            if isinstance(piece.get("key"), str):
                keys.add(piece["key"])
    return frozenset(keys)


def cut_off_pieces(entry: Mapping | None) -> frozenset[str]:
    """The keys of an entry's pieces that a restart cut off: those in the state
    ``cut_off``, and those that wait again after a resume (:data:`WAS_CUT_OFF`).
    Their processes are gone and their records still say ``running``; a cancel that
    reaches them says so. None for no entry."""
    return _piece_keys(
        entry,
        lambda piece: piece.get("state") == "cut_off"
        or (piece.get("state") == "waiting" and piece.get(WAS_CUT_OFF) is True),
    )


def cancelled_pieces(entry: Mapping | None) -> frozenset[str]:
    """The keys of an entry's pieces that were cancelled one by one before they
    started (the state ``cancelled``). None for no entry."""
    return _piece_keys(entry, lambda piece: piece.get("state") == "cancelled")


#: A piece's member, in ``queue.json``, that holds which GPUs the piece was given: for
#: each, ``{index, uuid, name}`` as the reading it was given by had them. The scheduler
#: writes it together with the piece's ``gpus`` (the same GPUs by number), at the give,
#: in one place (``scheduler._hold_gpus``), and :func:`granted_gpus` reads it.
GRANTED_GPUS = "granted_gpus"


def granted_gpus(piece: Mapping) -> tuple[gpus.GrantedGpu, ...]:
    """The GPUs a piece of ``queue.json`` was given, in the order given, from what the
    piece itself holds. The one place a grant's GPUs are read off the queue's file.

    **Nothing here looks at a reading of the computer's GPUs**, the file's own
    ``gpus`` rows included: those are the scheduler's latest reading, and a worker is
    started after the give, by which time a reading may have failed or changed. Looked
    up there, a GPU the reading no longer listed was left out, and the worker started
    with no GPU assigned while the queue's file said it had one
    (``tests/executor/test_piece_gpus.py``).

    Args:
        piece: A piece, as ``queue.json`` holds it.

    Raises:
        GrantIdentityError: the numbers the piece lists (``gpus``) and the GPUs it
            holds the identity of (``granted_gpus``) are not the same, one for one.
            Only a file that a Detail from before the identity was kept wrote, or
            that was edited by hand, holds such a piece.
    """
    listed = piece.get("gpus")
    numbers = [
        number
        for number in (listed if isinstance(listed, list) else [])
        if isinstance(number, int) and not isinstance(number, bool)
    ]
    rows = piece.get(GRANTED_GPUS)
    held = [
        gpus.GrantedGpu(index=row["index"], uuid=row["uuid"], name=row["name"])
        for row in (rows if isinstance(rows, list) else [])
        if _names_a_gpu(row)
    ]
    if [gpu.index for gpu in held] == numbers:
        return tuple(held)
    key = piece.get("key")
    if numbers:
        raise GrantIdentityError(
            f"the queue lists GPU {', '.join(str(number) for number in numbers)} for "
            f"{key} and does not hold which GPUs those are, so nothing was started "
            "on them. Start the run again."
        )
    raise GrantIdentityError(
        f"the queue lists no GPU for {key} and holds the identity of GPU "
        f"{', '.join(str(gpu.index) for gpu in held)}, so nothing was started on "
        "them. Start the run again."
    )


def _names_a_gpu(row: object) -> bool:
    """Whether a row of a piece's ``granted_gpus`` says which GPU it is: a whole
    number, a uuid and a name."""
    if not isinstance(row, Mapping):
        return False
    index, uuid, name = row.get("index"), row.get("uuid"), row.get("name")
    if isinstance(index, bool) or not isinstance(index, int):
        return False
    return isinstance(uuid, str) and bool(uuid) and isinstance(name, str)


#: A piece's member, in ``queue.json``, that says the queue was asked to cancel the
#: piece's recording after the piece was given its GPUs or its slot (``starting``).
#: True, or absent: absent means false. The scheduler sets it and gives the piece's
#: GPUs to nothing else; the run's coordinator reads it and ends the piece.
CANCEL_REQUESTED = "cancel_requested"


def piece_cancel_requested(entry_id: str | None, step: int | str, key: str) -> bool:
    """Whether the queue was asked to cancel one piece after the piece was given its
    GPUs or its slot: the piece's ``cancel_requested`` in ``queue.json``, read now.

    A run's coordinator asks, for the piece it is starting: before it reserves the
    recording's run, and again once it has started the worker. A cancel of one
    recording whose piece is ``starting`` cannot end the piece in the queue's file,
    since the coordinator may be starting its worker at that moment, so the scheduler
    writes the cancel on the piece and the coordinator acts on it.

    Args:
        entry_id: The piece's entry; ``None`` for a piece no queue gave anything.
        step: The step's number in the entry, or its digits as text.
        key: The piece's key.

    Returns:
        False when that cannot be told: no entry is named, there is no queue file or
        it cannot be read, or it lists no such piece. Nothing is raised: the coordinator
        asks again at its next look at the queue.
    """
    if entry_id is None:
        return False
    try:
        queue = read_queue()
    except (*CANNOT_READ, experiment_lock.ComputerIdError):
        return False
    entries = (queue or {}).get("entries")
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, Mapping) or entry.get("id") != entry_id:
            continue
        for each in _steps_of(entry):
            if str(each.get("index")) != str(step):
                continue
            pieces = each.get("pieces")
            for piece in pieces if isinstance(pieces, list) else []:
                if isinstance(piece, Mapping) and piece.get("key") == key:
                    return piece.get(CANCEL_REQUESTED) is True
    return False


# --------------------------------------------------------------------------- #
# what the copy store's sweep asks
# --------------------------------------------------------------------------- #
def _launch_key(entry: object) -> str | None:
    """The key of the copy an entry names, or ``None`` when it names none this Detail
    can read."""
    launch = entry.get("launch") if isinstance(entry, Mapping) else None
    key = launch.get("code_key") if isinstance(launch, Mapping) else None
    return key if isinstance(key, str) and key else None


def code_keys_kept() -> set[str] | None:
    """The keys of the copies of Detail's code that this computer's queue keeps.

    A copy is kept while an entry of ``queue.json`` names it as ``launch.code_key`` (the
    file lists only unfinished entries, and every one counts), or while an ``add``
    request still waiting in the requests folder names it. Reads both and writes
    neither. For ``code_copies.sweep``.

    Returns:
        The keys, or ``None`` when that cannot be told and every copy is to be kept
        this time: ``queue.json`` or a request cannot be read, an entry names no copy
        this Detail can read, or the queue folder cannot be named.
    """
    try:
        keys: set[str] = set()
        # The requests first: a scheduler deletes a request only after the write of
        # queue.json that holds its entry, so an add is found in one of the two.
        for path in request_paths():
            try:
                request = read_request(path)
            except FileNotFoundError:
                continue
            if request.get("kind") != "add":
                continue
            key = _launch_key(request.get("body"))
            if key is None:
                return None
            keys.add(key)
        queue = read_queue()
    except (*CANNOT_READ, experiment_lock.ComputerIdError):
        return None
    entries = [] if queue is None else queue.get("entries", [])
    if not isinstance(entries, list):
        return None
    for entry in entries:
        key = _launch_key(entry)
        if key is None:
            return None
        keys.add(key)
    return keys
