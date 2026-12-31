"""The experiment lock: one computer works on an experiment at a time (DESIGN_PLAN §6).

This is the one module that reads or writes ``<experiment>/.detail_lock/``. It holds two kinds
of file: ``lock.yaml`` says which computer holds the experiment, and each Detail process on
that computer keeps its own ``holder_{computer_id}_{pid}.yaml`` fresh. A process on another
computer is refused until the first lets go, is seen to have stopped, or has the experiment
taken from it by force.

Three properties the rest of the module is built around:

- **Reading never creates or writes anything here.** ``read_holder`` and ``held_here`` only
  read. A reader judges a lock's age by its own clock, widened by ``LOCK_CLOCK_MARGIN_S``,
  and that only decides which message is shown.
- **A take-over measures on the file system's clock**, with a probe file, so a computer whose
  clock is wrong can never take a lock that is still fresh (unless it was asked to force).
- **After a hold is lost this process writes nothing more in the lock folder**: it belongs to
  the computer that took it.

Both files are open at every level: a reader ignores a key it does not know, and a rewrite of
``lock.yaml`` keeps it, so a newer copy of Detail never locks an older one out.
"""

import atexit
import contextlib
import errno
import hashlib
import hmac
import logging
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from datetime import timezone
from pathlib import Path

from detail.core import atomic
from detail.core import processes
from detail.core.errors import StoredFormatError
from detail.core.errors import UnreadableFileError
from detail.storage import records

LOCK_DIRNAME = ".detail_lock"
LOCK_FILENAME = "lock.yaml"
#: The two files' lines in the table of formats (``core/formats.py``).
_LOCK_FORMAT = "experiment_lock"
_HOLDER_FORMAT = "experiment_lock_holder"

#: How often a process rewrites its holder file.
LOCK_REFRESH_S = 30
#: A lock not refreshed for this long was left open (four missed refreshes).
LOCK_STALE_AFTER_S = 120
#: A released lock stays the releasing computer's for this long, so a detached process just
#: starting there is not locked out.
LOCK_RELEASE_GRACE_S = 120
#: Added to both limits when the judge is a reader's own clock.
LOCK_CLOCK_MARGIN_S = 300
#: How long a forced take-over waits before it writes: one refresh of the other computer,
#: plus 10 s for it to stop its work.
LOCK_FORCE_WAIT_S = 40

#: How long a ``lock.yaml`` that is empty, unreadable or missing under a holder is read again
#: before it is believed: the instant between an exclusive create and its first bytes, or
#: between the steps of a take-over.
UNREADABLE_WAIT_S = 5.0
#: A file a stopped process left beside the lock (a sibling file it was writing, a probe) is
#: deleted once it is this old.
LOCK_LEFTOVER_AFTER_S = 3600
#: A holder whose pid is alive but started this much after the holder file says is another
#: process that was given the same pid.
_PID_REUSE_SLACK_S = 5.0
_RETRY_S = 0.1
_MAX_ATTEMPTS = 200

PROCESS_KINDS = ("app", "command", "script", "coordinator", "worker")

COMPUTER_ID_ENV = "DETAIL_COMPUTER_ID"
COMPUTER_NAME_ENV = "DETAIL_COMPUTER_NAME"
_HMAC_KEY = b"detail-computer-id"

_IOREG = "ioreg:IOPlatformUUID"
_WINREG = r"registry:HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Cryptography\MachineGuid"


def _default_machine_id_sources() -> tuple[str, ...]:
    if sys.platform == "darwin":
        return (_IOREG,)
    if os.name == "nt":
        return (_WINREG,)
    return ("/etc/machine-id",)


#: Where the operating system's machine id is read from: a file path, or one of the two named
#: sources above. Module-level so a test can point it at a missing file.
MACHINE_ID_SOURCES: tuple[str, ...] = _default_machine_id_sources()

_log = logging.getLogger(__name__)


class ExperimentInUseError(RuntimeError):
    """The experiment is another computer's. ``holder`` is ``None`` when this process's own
    hold was lost (the experiment was taken over)."""

    def __init__(self, message: str, holder: "LockHolder | None" = None) -> None:
        super().__init__(message)
        self.holder = holder


class ExperimentLeftOpenError(ExperimentInUseError):
    """Another computer holds the experiment and has stopped refreshing it."""


class ComputerIdError(RuntimeError):
    """The operating system's machine id cannot be read, so this computer has no id."""


@dataclass(frozen=True)
class LockHolder:
    """Who holds an experiment, as one read of the lock folder found it."""

    computer: str
    since: datetime
    released: bool
    age_s: float
    #: ``here`` | ``in_use`` | ``closing`` | ``left_open`` | ``free`` | ``unreadable``
    state: str
    kinds: tuple[str, ...] = ()


# --------------------------------------------------------------------------- #
# the computer
# --------------------------------------------------------------------------- #
_machine_computer_id: str | None = None


def _read_machine_id(source: str) -> str | None:
    """The machine id at one source, or ``None`` when it cannot be read there."""
    if source == _IOREG:
        try:
            out = subprocess.run(
                ["ioreg", "-rd1", "-c", "IOPlatformExpertDevice"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=True,
            ).stdout
        except (OSError, subprocess.CalledProcessError):
            return None
        for line in out.splitlines():
            if "IOPlatformUUID" in line:
                return line.rpartition("=")[2].strip().strip('"') or None
        return None
    if source == _WINREG:
        import winreg

        try:
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"SOFTWARE\Microsoft\Cryptography",
                0,
                winreg.KEY_READ | winreg.KEY_WOW64_64KEY,
            ) as key:
                value, _kind = winreg.QueryValueEx(key, "MachineGuid")
        except OSError:
            return None
        return str(value).strip() or None
    try:
        text = Path(source).read_text(encoding="utf-8-sig")
    except OSError:
        return None
    return text.strip() or None


def computer_id() -> str:
    """This computer's id: 12 hex characters, a keyed hash of the system's machine id.

    Never ``uuid.getnode()`` (a network adapter's address, which changes with a dock or a
    VPN and is random when none is found), and no random fallback.

    Raises:
        ComputerIdError: No machine id can be read. Nothing is written.
    """
    override = os.environ.get(COMPUTER_ID_ENV)
    if override:
        return override
    global _machine_computer_id
    if _machine_computer_id is None:
        for source in MACHINE_ID_SOURCES:
            machine_id = _read_machine_id(source)
            if machine_id:
                digest = hmac.new(_HMAC_KEY, machine_id.encode("utf-8"), hashlib.sha256)
                _machine_computer_id = digest.hexdigest()[:12]
                break
        else:
            raise ComputerIdError(no_machine_id_text())
    return _machine_computer_id


def computer_name() -> str:
    """This computer's network name. Shown to people, never compared."""
    return os.environ.get(COMPUTER_NAME_ENV) or socket.gethostname()


# --------------------------------------------------------------------------- #
# the messages (§6)
# --------------------------------------------------------------------------- #
def format_since(since: datetime, now: datetime | None = None) -> str:
    """``HH:MM`` in local time, with ``d Mon`` before it when that day is not today."""
    local = since.astimezone()
    today = (now or datetime.now(timezone.utc)).astimezone().date()
    clock = local.strftime("%H:%M")
    if local.date() == today:
        return clock
    return f"{local.day} {local.strftime('%b')} {clock}"


def format_age(age_s: float) -> str:
    """Whole minutes under an hour, whole hours under two days, whole days after."""
    minutes = int(max(age_s, 0) // 60)
    if minutes < 60:
        return f"{minutes} min"
    hours = minutes // 60
    if hours < 48:
        return f"{hours} h"
    return f"{hours // 24} days"


def in_use_text(holder: LockHolder) -> str:
    return (
        f"This experiment is in use on {holder.computer} since "
        f"{format_since(holder.since)}. Close Detail there first."
    )


def closing_text(holder: LockHolder) -> str:
    return (
        f"This experiment was just closed on {holder.computer}. "
        "Try again in a few minutes."
    )


def left_open_text(holder: LockHolder, experiment_dir: Path | str) -> str:
    """The left-open refusal for the command line and Python."""
    return (
        f"This experiment was left open on {holder.computer}: opened at "
        f"{format_since(holder.since)}, not heard from for {format_age(holder.age_s)}. "
        "If Detail is no longer running there, take it over with: "
        f"detail experiment take-over --experiment {experiment_dir}"
    )


def left_open_question(holder: LockHolder) -> str:
    """The left-open text the app asks with."""
    return (
        f"Detail on {holder.computer} opened this experiment at "
        f"{format_since(holder.since)} and has not been heard from for "
        f"{format_age(holder.age_s)}. If that computer has crashed or been turned off, "
        "you can open the experiment here. If Detail is still running there, close it "
        "there instead: two computers writing to one experiment can damage it."
    )


def being_opened_text() -> str:
    return "This experiment is being opened on another computer. Try again in a moment."


def no_machine_id_text() -> str:
    source = ", ".join(MACHINE_ID_SOURCES) or "any known place"
    return (
        f"Detail cannot tell which computer this is: no machine id at {source}. "
        "It needs one to open an experiment safely. "
        'See "Detail cannot tell which computer this is" in the troubleshooting page.'
    )


def taken_over_text(computer: str) -> str:
    return (
        f"This experiment was taken over by {computer}. Detail on this computer has "
        "stopped writing to it. Close it here, and open it again only after it is "
        "closed there."
    )


def force_question(holder: LockHolder, run_lines: list[str] | tuple[str, ...]) -> str:
    """What a forced take-over asks first: who has it, and the runs that will be stopped."""
    lines = [
        f"Detail on {holder.computer} is using this experiment "
        f"(since {format_since(holder.since)})."
    ]
    if run_lines:
        lines.append("These runs are in progress there and will be stopped:")
        lines.extend(f"  {line}" for line in run_lines)
    else:
        lines.append("No run is in progress there.")
    lines.append(
        "Anything not yet saved there is lost. Take it over only if you cannot close "
        f"Detail on {holder.computer}."
    )
    return "\n".join(lines)


def force_wait_text(computer: str, seconds_left: float) -> str:
    return f"Waiting for {computer} to stop ({max(int(round(seconds_left)), 0)} s left)"


# --------------------------------------------------------------------------- #
# the files
# --------------------------------------------------------------------------- #
class _NothingToWrite(Exception):
    """``lock.yaml`` is another hold's, or already says what ``_set_released`` would write."""


@dataclass(frozen=True)
class _Judged:
    """The file a take-over decided about: what the one it renames must still be. A lock
    is known by its ``token``, a file that holds no lock by its ``look`` (:func:`_look_of`).
    """

    token: str | None = None
    look: tuple[int, int] | None = None


class _Unreadable(Exception):
    """``lock.yaml`` exists but is empty or cannot be parsed."""


class _NotALock(_Unreadable):
    """``lock.yaml`` was read, and what it holds is no lock: it is empty, damaged or without
    an owner. Every other :class:`_Unreadable` may be a good lock this process cannot read
    (a permission, a network error, a newer format), and is never taken for abandoned.
    """


def lock_dir(experiment_dir: Path | str) -> Path:
    return Path(experiment_dir) / LOCK_DIRNAME


def _lock_path(experiment_dir: Path) -> Path:
    return lock_dir(experiment_dir) / LOCK_FILENAME


def _holder_path(experiment_dir: Path, cid: str, pid: int) -> Path:
    return lock_dir(experiment_dir) / f"holder_{cid}_{pid}.yaml"


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso(text: object) -> datetime | None:
    try:
        return datetime.strptime(str(text), "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=timezone.utc
        )
    except ValueError:
        return None


def _read_lock_file(path: Path) -> dict | None:
    """The lock record at ``path``; ``None`` when there is none.

    Raises:
        _NotALock: The file is empty, damaged, or lacks ``computer_id`` / ``token``.
        _Unreadable: The file cannot be read, or a newer Detail made it.
    """
    try:
        record = records.read_record(path, _LOCK_FORMAT)
    except FileNotFoundError:
        return None
    except UnreadableFileError as exc:
        raise _NotALock(str(exc)) from exc
    except (OSError, StoredFormatError) as exc:
        raise _Unreadable(str(exc)) from exc
    if not record.get("computer_id") or not record.get("token"):
        raise _NotALock("not a lock record")
    return record


def _create_lock(experiment_dir: Path, cid: str, name: str) -> str:
    """Create ``lock.yaml`` for computer ``cid`` with an exclusive create; returns its token.

    The file gets its name with its text already in it, so a process that stops on the way
    leaves no lock. Where the file system has no hard links it is made and then written:
    another computer may then have judged the empty file abandoned and taken it away. So
    the lock is this process's only when a fresh read finds its token there.

    Raises:
        FileExistsError: Another process created it first, or took it since.
    """
    lock_dir(experiment_dir).mkdir(exist_ok=True)
    token = secrets.token_hex(16)
    record = {
        "computer": name,
        "computer_id": cid,
        "token": token,
        "since": _now_iso(),
        "released": False,
    }
    path = _lock_path(experiment_dir)
    records.create_record_whole(path, _LOCK_FORMAT, record)
    try:
        there = _read_lock_file(path)
    except _Unreadable:
        there = None
    if there is None or there.get("token") != token:
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(path))
    return token


def _set_released(experiment_dir: Path, token: str, released: bool) -> None:
    """Change ``released`` in a ``lock.yaml`` that still carries ``token``, keeping every
    key this copy of Detail does not know. One read: nothing is written when the file is
    missing, unreadable, another hold's, or already says ``released``."""

    def change(held: dict) -> None:
        if held.get("token") != token or bool(held.get("released")) == released:
            raise _NothingToWrite
        held["released"] = released

    try:
        records.update_record(_lock_path(experiment_dir), _LOCK_FORMAT, change)
    except (_NothingToWrite, OSError, StoredFormatError):
        return


def _process_started_iso(pid: int) -> str:
    import psutil

    try:
        started = psutil.Process(pid).create_time()
    except psutil.Error:
        started = time.time()
    return datetime.fromtimestamp(started, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_holder(experiment_dir: Path, cid: str, kind: str) -> None:
    """Write this process's holder file whole; its modification time is the sign of life."""
    pid = os.getpid()
    records.write_record(
        _holder_path(experiment_dir, cid, pid),
        _HOLDER_FORMAT,
        {"pid": pid, "kind": kind, "started": _process_started_iso(pid)},
    )


def _holder_files(experiment_dir: Path, cid: str | None = None) -> list[Path]:
    pattern = f"holder_{cid}_*.yaml" if cid else "holder_*.yaml"
    try:
        return sorted(lock_dir(experiment_dir).glob(pattern))
    except OSError:
        return []


def _moved_locks(experiment_dir: Path) -> list[Path]:
    """The ``lock.yaml.old-*`` files: a take-over is between its rename and its create."""
    try:
        return sorted(lock_dir(experiment_dir).glob(f"{LOCK_FILENAME}.old-*"))
    except OSError:
        return []


def _read_holder_file(path: Path) -> dict:
    try:
        return records.read_record(path, _HOLDER_FORMAT)
    except (OSError, StoredFormatError):
        return {}


def _holder_gone(path: Path) -> bool:
    """Whether the process a holder file of **this** computer names has stopped."""
    record = _read_holder_file(path)
    try:
        pid = int(record["pid"])
    except (KeyError, TypeError, ValueError):
        try:
            pid = int(path.stem.rpartition("_")[2])
        except ValueError:
            return False
    created = processes.process_start(pid)
    if created is None:
        return True
    if processes.start_unknown(created):
        return False
    started = _parse_iso(record.get("started"))
    if started is None:
        return False
    return created - started.timestamp() > _PID_REUSE_SLACK_S


def _prune_own_computer(experiment_dir: Path, cid: str) -> list[Path]:
    """Delete this computer's holder files whose process is gone; return the live ones."""
    live = []
    for path in _holder_files(experiment_dir, cid):
        if _holder_gone(path):
            with contextlib.suppress(OSError):
                atomic.unlink(path)
        else:
            live.append(path)
    return live


def _reference_mtime(experiment_dir: Path, record: dict) -> float:
    """The time a lock was last refreshed: the newest holder file of its computer, or
    ``lock.yaml`` itself when it is released or has no holder file."""
    times = []
    if not record.get("released"):
        for path in _holder_files(experiment_dir, str(record.get("computer_id"))):
            with contextlib.suppress(OSError):
                times.append(path.stat().st_mtime)
    if not times:
        try:
            times.append(_lock_path(experiment_dir).stat().st_mtime)
        except OSError:
            times.append(time.time())
    return max(times)


def _look_of(path: Path) -> tuple[int, int] | None:
    """What tells one ``lock.yaml`` without a token from another: its modification time and
    its size. ``None`` when there is no file."""
    try:
        found = path.stat()
    except OSError:
        return None
    return (found.st_mtime_ns, found.st_size)


def _last_touched(experiment_dir: Path) -> float:
    """For a ``lock.yaml`` that names nobody: the newest modification time among it and
    every holder file, whoever's."""
    times = []
    for path in (_lock_path(experiment_dir), *_holder_files(experiment_dir)):
        with contextlib.suppress(OSError):
            times.append(path.stat().st_mtime)
    return max(times, default=time.time())


def _was_held(experiment_dir: Path, cid: str) -> bool:
    """Whether another computer's holder file is there. It is written right after the lock,
    so without one nobody got past making the file."""
    return any(
        not path.name.startswith(f"holder_{cid}_")
        for path in _holder_files(experiment_dir)
    )


def _no_lock_state(experiment_dir: Path, cid: str) -> tuple[str, float]:
    """The state of a ``lock.yaml`` that holds no lock, and its age, by this computer's
    clock with the margin: ``unreadable`` while somebody may still be making it, then
    ``left_open`` when another computer did hold it, else ``free``."""
    age_s = time.time() - _last_touched(experiment_dir)
    if age_s <= LOCK_STALE_AFTER_S + LOCK_CLOCK_MARGIN_S:
        return "unreadable", age_s
    return ("left_open" if _was_held(experiment_dir, cid) else "free"), age_s


def _probe_now(experiment_dir: Path, cid: str) -> float:
    """The file system's own "now": the modification time of a file made this instant."""
    probe = lock_dir(experiment_dir) / (
        f"probe_{cid}_{os.getpid()}_{secrets.token_hex(3)}"
    )
    probe.write_bytes(b"")
    try:
        return probe.stat().st_mtime
    finally:
        with contextlib.suppress(OSError):
            atomic.unlink(probe)


def _state(record: dict, cid: str, age_s: float, margin_s: float) -> str:
    if record.get("computer_id") == cid:
        return "here"
    if record.get("released"):
        return "closing" if age_s <= LOCK_RELEASE_GRACE_S + margin_s else "free"
    return "in_use" if age_s <= LOCK_STALE_AFTER_S + margin_s else "left_open"


def _holder_of(experiment_dir: Path, record: dict, state: str, age_s: float):
    kinds = sorted(
        {
            str(_read_holder_file(path).get("kind") or "")
            for path in _holder_files(experiment_dir, str(record.get("computer_id")))
        }
        - {""}
    )
    since = _parse_iso(record.get("since")) or datetime.fromtimestamp(
        _reference_mtime(experiment_dir, record), timezone.utc
    )
    return LockHolder(
        computer=str(record.get("computer") or "another computer"),
        since=since,
        released=bool(record.get("released")),
        age_s=age_s,
        state=state,
        kinds=tuple(kinds),
    )


def read_holder(experiment_dir: Path | str) -> LockHolder | None:
    """Who holds the experiment, judged by this computer's clock with the margin.

    One read; creates and writes nothing. ``None`` when nobody does: there is no
    ``lock.yaml``, or an abandoned one that nobody got past making.
    """
    experiment_dir = Path(experiment_dir)
    try:
        record = _read_lock_file(_lock_path(experiment_dir))
    except _Unreadable as exc:
        if isinstance(exc, _NotALock):
            state, age_s = _no_lock_state(experiment_dir, computer_id())
            if state == "free":
                return None
            if state == "left_open":
                return _holder_of(experiment_dir, {}, state, age_s)
        return LockHolder(
            computer="another computer",
            since=datetime.now(timezone.utc),
            released=False,
            age_s=0.0,
            state="unreadable",
        )
    if record is None:
        return None
    age_s = time.time() - _reference_mtime(experiment_dir, record)
    state = _state(record, computer_id(), age_s, LOCK_CLOCK_MARGIN_S)
    return _holder_of(experiment_dir, record, state, age_s)


# --------------------------------------------------------------------------- #
# this process
# --------------------------------------------------------------------------- #
@dataclass
class _Hold:
    token: str
    lost: bool = False
    taken_by: str = "another computer"


_state_lock = threading.RLock()
_holds: dict[Path, _Hold] = {}
_kind = "script"
_lost_handler: Callable[[Path], None] | None = None
_keeper: "LockKeeper | None" = None
_atexit_registered = False


def _key(experiment_dir: Path | str) -> Path:
    return Path(os.path.abspath(experiment_dir))


def set_process_kind(kind: str) -> None:
    """Say what this process is; written into its holder files. Default ``script``."""
    if kind not in PROCESS_KINDS:
        raise ValueError(f"unknown process kind {kind!r}; one of {PROCESS_KINDS}")
    global _kind
    _kind = kind


def on_hold_lost(handler: Callable[[Path], None] | None) -> None:
    """Register what this process does when a hold is lost; a later call replaces it.

    ``handler(experiment_dir)`` is called once per lost hold, after the hold is marked lost,
    on whichever thread saw it (usually the keeper's).
    """
    global _lost_handler
    _lost_handler = handler


def _mark_lost(experiment_dir: Path, hold_: _Hold, record: dict | None) -> None:
    with _state_lock:
        if hold_.lost:
            return
        hold_.lost = True
        if record and record.get("computer"):
            hold_.taken_by = str(record["computer"])
        handler = _lost_handler
    if handler is not None:
        try:
            handler(experiment_dir)
        except Exception:  # noqa: BLE001 — a handler's failure must not stop the keeper
            _log.exception("the lost-hold handler failed for %s", experiment_dir)


def _read_as_holder(experiment_dir: Path) -> dict | None:
    """``lock.yaml`` as a process that holds it reads it: a missing or unreadable file is
    read again for up to ``UNREADABLE_WAIT_S`` (the steps of a take-over).

    Returns the record, or ``None`` when the file is still missing.

    Raises:
        _Unreadable: Still unreadable after the wait.
    """
    deadline = time.monotonic() + UNREADABLE_WAIT_S
    while True:
        try:
            record = _read_lock_file(_lock_path(experiment_dir))
        except _Unreadable:
            if time.monotonic() >= deadline:
                raise
        else:
            if record is not None or time.monotonic() >= deadline:
                return record
            if not experiment_dir.exists():
                return None
        time.sleep(_RETRY_S)


def _check_hold(experiment_dir: Path, hold_: _Hold, cid: str) -> str:
    """One look at a hold this process has: ``ok``, ``lost`` or ``gone`` (no lock.yaml)."""
    try:
        record = _read_as_holder(experiment_dir)
    except _Unreadable:
        _mark_lost(experiment_dir, hold_, None)
        return "lost"
    if record is None:
        return "gone"
    if record.get("computer_id") != cid or record.get("token") != hold_.token:
        _mark_lost(experiment_dir, hold_, record)
        return "lost"
    return "ok"


def _register(experiment_dir: Path, token: str) -> None:
    global _keeper, _atexit_registered
    _clear_leftovers(experiment_dir, computer_id())
    with _state_lock:
        _holds[experiment_dir] = _Hold(token)
        if _keeper is None or not _keeper.is_alive():
            _keeper = LockKeeper()
            _keeper.start()
        if not _atexit_registered:
            atexit.register(_release_all)
            _atexit_registered = True


def _refuse(experiment_dir: Path, record: dict, state: str, age_s: float) -> None:
    holder = _holder_of(experiment_dir, record, state, age_s)
    if state == "left_open":
        raise ExperimentLeftOpenError(left_open_text(holder, experiment_dir), holder)
    if state == "closing":
        raise ExperimentInUseError(closing_text(holder), holder)
    raise ExperimentInUseError(in_use_text(holder), holder)


def _still(path: Path, judged: _Judged) -> bool:
    """Whether the file at ``path`` is the one that was judged."""
    try:
        record = _read_lock_file(path)
    except _NotALock:
        return judged.look is not None and _look_of(path) == judged.look
    except _Unreadable:
        return False
    return (
        record is not None
        and judged.token is not None
        and str(record.get("token")) == judged.token
    )


def _put_back(old: Path, path: Path) -> None:
    """Give the renamed lock ``old`` its name again, unless another lock has it by now:
    nothing is ever overwritten. ``old`` may be gone (others clear a renamed file after
    ``UNREADABLE_WAIT_S``): there is then nothing to put back."""
    try:
        os.link(old, path)
    except FileExistsError:
        pass
    except FileNotFoundError:
        return
    except (OSError, NotImplementedError):  # no hard links on this file system
        try:
            found = old.stat()
            atomic.create_exclusive(path, old.read_bytes())
            os.utime(path, ns=(found.st_atime_ns, found.st_mtime_ns))
        except FileExistsError:
            pass
        except OSError:
            if not path.exists():
                return  # ``old`` is the only copy there is: it stays
    with contextlib.suppress(OSError):
        atomic.unlink(old)


def _take_over(experiment_dir: Path, judged: _Judged, cid: str) -> str | None:
    """Steps 2 to 7 of §6's take-over. Returns the new token, or ``None`` to decide again.

    Raises:
        OSError: The new lock could not be written. The old one is back in its place.
    """
    path = _lock_path(experiment_dir)
    if not _still(path, judged):
        return None
    old = path.with_name(f"{LOCK_FILENAME}.old-{secrets.token_hex(4)}")
    try:
        if judged.look is not None:
            # Another program may be reading it this instant, which Windows refuses.
            atomic.retry_on_lock(lambda: os.rename(path, old), path=path)
        else:
            os.rename(path, old)
    except OSError:
        return None
    if not _still(old, judged):
        # A fresh lock was moved by mistake: put it back unless one is there already.
        _put_back(old, path)
        return None
    try:
        token = _create_lock(experiment_dir, cid, computer_name())
    except FileExistsError:
        with contextlib.suppress(OSError):
            atomic.unlink(old)
        return None
    except OSError:
        _put_back(old, path)
        raise
    # Only once the lock is this computer's: a loser of the race above must not delete the
    # winner's holder file.
    for holder in _holder_files(experiment_dir):
        if not holder.name.startswith(f"holder_{cid}_"):
            with contextlib.suppress(OSError):
                atomic.unlink(holder)
    _write_holder(experiment_dir, cid, _kind)
    with contextlib.suppress(OSError):
        atomic.unlink(old)
    return token


#: For each ``lock.yaml`` that holds no lock: what it looked like, and when (monotonic) the
#: file system's clock is worth asking again. A caller that comes back twice a second does
#: not write a probe file each time.
_no_lock_seen: dict[Path, tuple[tuple[int, int], float]] = {}


def _take_abandoned(experiment_dir: Path, cid: str, take_over: bool) -> str | None:
    """Take an experiment whose ``lock.yaml`` holds no lock, when it was abandoned (§6).

    Returns the new token, or ``None`` when somebody may still be making the file: read it
    again. Its age is measured only on the file system's clock, and without that clock
    nothing is taken.

    Raises:
        ExperimentLeftOpenError: Another computer did hold it, and ``take_over`` is false.
    """
    look = _look_of(_lock_path(experiment_dir))
    if look is None:
        return None
    if _was_held(experiment_dir, cid) and not take_over:
        state, age_s = _no_lock_state(experiment_dir, cid)
        if state == "left_open":
            _refuse(experiment_dir, {}, state, age_s)
        return None
    seen = _no_lock_seen.get(experiment_dir)
    if seen is not None and seen[0] == look and time.monotonic() < seen[1]:
        return None
    again_in = float(LOCK_REFRESH_S)
    try:
        age_s = _probe_now(experiment_dir, cid) - _last_touched(experiment_dir)
    except OSError:
        age_s = None
    if age_s is not None and age_s <= LOCK_STALE_AFTER_S:
        again_in = min(again_in, LOCK_STALE_AFTER_S - age_s)
    elif age_s is not None:
        token = _take_over(experiment_dir, _Judged(look=look), cid)
        if token is not None:
            _no_lock_seen.pop(experiment_dir, None)
            return token
    _no_lock_seen[experiment_dir] = (look, time.monotonic() + again_in)
    return None


def _clear_leftovers(experiment_dir: Path, cid: str) -> None:
    """Delete what stopped processes left beside the lock: the sibling file of a write that
    never got its name, and a probe. Their age is measured from this process's own holder
    file, which was written this instant by the same file system."""
    try:
        now = _holder_path(experiment_dir, cid, os.getpid()).stat().st_mtime
        entries = list(lock_dir(experiment_dir).iterdir())
    except OSError:
        return
    for entry in entries:
        if records.temporary_writer(entry.name) is None and not (
            entry.name.startswith("probe_")
        ):
            continue
        with contextlib.suppress(OSError):
            if now - entry.stat().st_mtime > LOCK_LEFTOVER_AFTER_S:
                atomic.unlink(entry)


def _wait_forced(computer: str, progress: Callable[[float, str], None] | None) -> None:
    total = float(LOCK_FORCE_WAIT_S)
    start = time.monotonic()
    while True:
        elapsed = time.monotonic() - start
        left = total - elapsed
        if progress is not None:
            fraction = 1.0 if total <= 0 else min(max(elapsed / total, 0.0), 1.0)
            progress(fraction, force_wait_text(computer, left))
        if left <= 0:
            return
        time.sleep(min(1.0, left))


def hold(
    experiment_dir: Path | str,
    *,
    take_over: bool = False,
    force: bool = False,
    progress: Callable[[float, str], None] | None = None,
) -> None:
    """Take the experiment for this process and keep it fresh until ``release`` or exit.

    A hold is per process and per experiment, and is not counted: a second ``hold`` of an
    experiment this process holds does nothing, and one ``release`` lets go.

    Args:
        experiment_dir: The experiment's folder.
        take_over: Also take an experiment another computer left open.
        force: With ``take_over``, also take one another computer is still using, then
            wait ``LOCK_FORCE_WAIT_S`` before returning so that computer has stopped.
        progress: ``progress(fraction, message)``, driven during the forced wait.

    Raises:
        ExperimentInUseError: Another computer holds it (in use, closing, being opened).
        ExperimentLeftOpenError: Another computer left it open and ``take_over`` is false.
        ComputerIdError: This computer has no readable machine id. Nothing is written.
        ValueError: ``force`` without ``take_over``.
    """
    if force and not take_over:
        raise ValueError("force=True needs take_over=True")
    experiment_dir = _key(experiment_dir)
    cid = computer_id()
    try:
        _hold(experiment_dir, cid, take_over, force, progress)
    except PermissionError as exc:
        # The lock folder is not a name the user knows; the experiment's folder is.
        raise PermissionError(exc.errno, exc.strerror, str(experiment_dir)) from exc


def _hold(
    experiment_dir: Path,
    cid: str,
    take_over: bool,
    force: bool,
    progress: Callable[[float, str], None] | None,
) -> None:
    with _state_lock:
        existing = _holds.get(experiment_dir)
    if existing is not None and not existing.lost:
        if _check_hold(experiment_dir, existing, cid) == "ok":
            return
    with _state_lock:
        _holds.pop(experiment_dir, None)

    path = _lock_path(experiment_dir)
    unreadable_until = time.monotonic() + UNREADABLE_WAIT_S
    moved_seen: dict[str, float] = {}
    for _attempt in range(_MAX_ATTEMPTS):
        try:
            record = _read_lock_file(path)
        except _Unreadable as exc:
            if isinstance(exc, _NotALock):
                taken = _take_abandoned(experiment_dir, cid, take_over)
                if taken is not None:
                    _register(experiment_dir, taken)
                    return
            if time.monotonic() >= unreadable_until:
                raise ExperimentInUseError(
                    being_opened_text(), read_holder(experiment_dir)
                ) from None
            time.sleep(_RETRY_S)
            continue
        if record is None:
            # No lock.yaml, but a renamed one: another computer is between the steps of a
            # take-over, and the experiment is not free. Taking it here is how two computers
            # both ended up holding. Wait; a renamed file that outlasts the wait was left by
            # a taker that died, and is cleared.
            moved = _moved_locks(experiment_dir)
            if moved:
                now = time.monotonic()
                for moved_lock in moved:
                    first_seen = moved_seen.setdefault(moved_lock.name, now)
                    if now - first_seen >= UNREADABLE_WAIT_S:
                        with contextlib.suppress(OSError):
                            atomic.unlink(moved_lock)
                time.sleep(_RETRY_S)
                continue
            try:
                token = _create_lock(experiment_dir, cid, computer_name())
            except FileExistsError:
                continue
            _write_holder(experiment_dir, cid, _kind)
            _register(experiment_dir, token)
            return
        if record.get("computer_id") == cid:
            token = str(record["token"])
            _write_holder(experiment_dir, cid, _kind)
            _set_released(experiment_dir, token, False)
            _register(experiment_dir, token)
            return

        released = bool(record.get("released"))
        reference = _reference_mtime(experiment_dir, record)
        if not released and not take_over:
            age_s = time.time() - reference
            _refuse(
                experiment_dir,
                record,
                _state(record, cid, age_s, LOCK_CLOCK_MARGIN_S),
                age_s,
            )
        # A take-over: measure on the file system's clock, with no margin.
        age_s = _probe_now(experiment_dir, cid) - reference
        state = _state(record, cid, age_s, 0.0)
        forced = False
        if state in ("in_use", "closing"):
            if not force:
                _refuse(experiment_dir, record, state, age_s)
            forced = True
        judged = _Judged(token=str(record["token"]))
        token = _take_over(experiment_dir, judged, cid)
        if token is None:
            continue
        _register(experiment_dir, token)
        if forced:
            _wait_forced(str(record.get("computer") or "the other computer"), progress)
        return
    raise ExperimentInUseError(being_opened_text(), read_holder(experiment_dir))


def _clean_stop(experiment_dir: Path, hold_: _Hold, cid: str) -> None:
    try:
        record = _read_lock_file(_lock_path(experiment_dir))
    except _Unreadable:
        return
    if (
        record is None
        or record.get("computer_id") != cid
        or record.get("token") != hold_.token
    ):
        return  # not ours any more: write nothing
    # Another process may be reading this file this instant (`read_holder`'s kinds, a
    # sibling's prune); Windows refuses the delete while it does, so it is retried.
    atomic.unlink(_holder_path(experiment_dir, cid, os.getpid()))
    if not _prune_own_computer(experiment_dir, cid):
        _set_released(experiment_dir, hold_.token, True)


def release(experiment_dir: Path | str) -> None:
    """Let go of the experiment: the clean stop. Releasing what is not held does nothing,
    and after a lost hold nothing is written."""
    experiment_dir = _key(experiment_dir)
    with _state_lock:
        hold_ = _holds.pop(experiment_dir, None)
    if hold_ is None or hold_.lost:
        return
    try:
        _clean_stop(experiment_dir, hold_, computer_id())
    except OSError:
        if lock_dir(experiment_dir).exists():
            raise


def _release_all() -> None:
    for experiment_dir in list(_holds):
        try:
            release(experiment_dir)
        except Exception:  # noqa: BLE001 — at exit; one folder must not stop the rest
            _log.debug("could not release %s at exit", experiment_dir, exc_info=True)


def held_here(experiment_dir: Path | str) -> bool:
    """Whether this process holds the experiment and the hold is not lost.

    At most one read of ``lock.yaml``; takes nothing and writes nothing.
    """
    experiment_dir = _key(experiment_dir)
    with _state_lock:
        hold_ = _holds.get(experiment_dir)
    if hold_ is None or hold_.lost:
        return False
    try:
        record = _read_lock_file(_lock_path(experiment_dir))
        cid = computer_id()
    except (_Unreadable, ComputerIdError):
        return False
    return (
        record is not None
        and record.get("computer_id") == cid
        and record.get("token") == hold_.token
    )


def require_experiment_lock(experiment_dir: Path | str) -> None:
    """The call every launch makes first, before anything is written (§15).

    Returns at once when this process holds the experiment. Otherwise takes it as ``hold``
    does when it is free or this computer's (a lock another computer released more than
    ``LOCK_RELEASE_GRACE_S`` ago is free, and is taken over). It never passes ``take_over``,
    so it refuses an experiment in use, closing or left open. Reads ``lock.yaml`` on every
    call, so a take-over is seen before the keeper's next refresh.

    Raises:
        ExperimentInUseError: With the text of the state found, or the "taken over" text
            when this process's own hold was lost (``holder`` is then ``None``).
        ComputerIdError: This computer has no readable machine id.
    """
    experiment_dir = _key(experiment_dir)
    with _state_lock:
        hold_ = _holds.get(experiment_dir)
    if hold_ is not None:
        if not hold_.lost:
            outcome = _check_hold(experiment_dir, hold_, computer_id())
            if outcome == "ok":
                return
            if outcome == "gone":
                # Its lock folder was removed, so nothing holds it: take it again below.
                with _state_lock:
                    if _holds.get(experiment_dir) is hold_:
                        del _holds[experiment_dir]
        if hold_.lost:
            raise ExperimentInUseError(taken_over_text(hold_.taken_by), None)
    hold(experiment_dir)


def lost_hold_text(experiment_dir: Path | str) -> str:
    """The *Taken over* text for this process's lost hold of the experiment, naming the
    computer that took it as the hold saw it. What a stopped run's record says (§6)."""
    with _state_lock:
        hold_ = _holds.get(_key(experiment_dir))
    return taken_over_text(hold_.taken_by if hold_ is not None else "another computer")


def refuse_if_held_elsewhere(experiment_dir: Path | str) -> None:
    """Refuse an experiment another computer holds, as ``hold`` would; take and write nothing.

    For a step that deletes the experiment rather than writing in it: an import that replaces
    it (§15). An experiment that is free, or this computer's, passes. One read of
    ``lock.yaml``.

    Raises:
        ExperimentInUseError: Another computer is using it, closing it, or opening it.
        ExperimentLeftOpenError: Another computer left it open.
        ComputerIdError: This computer has no readable machine id.
    """
    experiment_dir = _key(experiment_dir)
    try:
        record = _read_lock_file(_lock_path(experiment_dir))
    except _Unreadable as exc:
        if isinstance(exc, _NotALock):
            state, age_s = _no_lock_state(experiment_dir, computer_id())
            if state == "free":
                return
            if state == "left_open":
                _refuse(experiment_dir, {}, state, age_s)
        raise ExperimentInUseError(
            being_opened_text(), read_holder(experiment_dir)
        ) from None
    if record is None:
        return
    age_s = time.time() - _reference_mtime(experiment_dir, record)
    state = _state(record, computer_id(), age_s, LOCK_CLOCK_MARGIN_S)
    if state not in ("here", "free"):
        _refuse(experiment_dir, record, state, age_s)


class LockKeeper(threading.Thread):
    """One daemon thread per process that refreshes every hold the process has."""

    def __init__(self) -> None:
        super().__init__(name="detail-lock-keeper", daemon=True)
        self._wake = threading.Event()

    def run(self) -> None:
        while True:
            self._wake.wait(LOCK_REFRESH_S)
            self._wake.clear()
            self.refresh_all()

    @staticmethod
    def refresh_all() -> None:
        """One pass over every hold of this process. Safe to call from any thread."""
        with _state_lock:
            holds = list(_holds.items())
        for experiment_dir, hold_ in holds:
            if hold_.lost:
                continue
            try:
                LockKeeper._refresh(experiment_dir, hold_)
            except (OSError, ComputerIdError):
                if not lock_dir(experiment_dir).exists():
                    with _state_lock:
                        if _holds.get(experiment_dir) is hold_:
                            del _holds[experiment_dir]
                else:
                    _log.warning(
                        "could not refresh the lock of %s",
                        experiment_dir,
                        exc_info=True,
                    )

    @staticmethod
    def _refresh(experiment_dir: Path, hold_: _Hold) -> None:
        if not experiment_dir.exists():
            raise FileNotFoundError(experiment_dir)
        cid = computer_id()
        outcome = _check_hold(experiment_dir, hold_, cid)
        if outcome == "lost":
            return
        if outcome == "gone":
            if not experiment_dir.exists():
                raise FileNotFoundError(experiment_dir)
            # Nothing holds the experiment (its lock folder was removed): take it again.
            with _state_lock:
                if _holds.get(experiment_dir) is hold_:
                    del _holds[experiment_dir]
            with contextlib.suppress(ExperimentInUseError):
                hold(experiment_dir)
            return
        _write_holder(experiment_dir, cid, _kind)
        _set_released(experiment_dir, hold_.token, False)
        _prune_own_computer(experiment_dir, cid)
