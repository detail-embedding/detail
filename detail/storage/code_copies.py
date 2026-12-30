"""The copies of Detail's code that runs start from (``DESIGN_PLAN.md`` §6 *A run keeps
its code*).

**This is the one module that makes, hands out and removes copies.** When a run is
started, the launch takes a copy of the ``detail`` package its own process runs
(:func:`for_launch`), and every process of the run starts from that copy. An update of the
checkout then reaches new runs only.

The folder, one per computer::

    <CONFIG_DIR>/code/<computer_id>/          DETAIL_CODE_COPIES_DIR replaces it when set
      code.lock                               held while a copy is taken and while a sweep runs
      <key>/                                  a copy: <key>/detail/ is the package
      .<key>.staging-XXXX/<key>/              a copy being made; left only by a crash
      .removing-<key>-<rand6>/                a copy being removed; left only when removal failed
      in_use/<pid>-<started_ms>-<rand6>.json  one per process that runs from a copy, and one
                                              per launch holding a copy

**What keeps a copy** is one of three things, and nothing else (§6 *When a copy is
removed, with the queue*):

1. a live in-use file names it;
2. an entry of this computer's ``queue.json`` names it as ``launch.code_key``. The file
   lists only unfinished entries, and every one counts: waiting, running, paused, cut off
   by a restart, and one the scheduler does not act on;
3. an ``add`` request still waiting in the queue's requests folder names it. A launch
   lets go of its own hold once the scheduler answers; a request no scheduler has applied
   yet keeps its copy until one does.

Which process an in-use file is about is read from its **name**, never from its contents,
so a file whose contents are damaged is still judged, and is deleted once its process is
gone: it cannot keep a copy for ever. The contents are read for one thing, the copy's
key. The queue's files are read by ``queue_store.code_keys_kept``; when one of them
cannot be read, or the queue folder cannot be named, no copy is removed that time.

**Who removes** a copy is :func:`sweep`: every launch runs one after it holds its own copy,
and the app runs one at start. A process running from a copy never sweeps, so the rules
below stay in the hands of the newest code on the computer.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import secrets
import shutil
from collections.abc import Callable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from detail.core import atomic
from detail.core import buildinfo
from detail.core import child_python
from detail.core import codefiles
from detail.core import processes
from detail.core.errors import CodeChangedError
from detail.core.errors import CodeCopyError
from detail.core.errors import CodeCopyMissingError
from detail.core.errors import StoredFormatError
from detail.storage import experiment_lock
from detail.storage import locations
from detail.storage import records

#: When set, the copies folder itself, with no computer level under it. Read on every call.
COPIES_DIR_ENV = "DETAIL_CODE_COPIES_DIR"
LOCK_FILENAME = "code.lock"
IN_USE_DIRNAME = "in_use"
KEY_LENGTH = 16

#: How far a process's start may be from the one in its in-use file's name. Two readings
#: of one process agree to well under this; a later process given the same pid started at
#: least this much later in practice, and its environment is asked when it did not.
_START_SLACK_S = 1.0
_IN_USE_NAME = re.compile(r"(?P<pid>\d+)-(?P<started_ms>\d+)-[0-9a-f]{6}\.json")
_KEY = re.compile(rf"[0-9a-f]{{{KEY_LENGTH}}}")
_REMOVING_PREFIX = ".removing-"
_STAGING_MARK = ".staging-"

_log = logging.getLogger(__name__)

#: How a copy's folder is removed. A name of this module's own, so a test can make a
#: removal fail without patching a storage function.
_remove_tree = shutil.rmtree


@dataclass(frozen=True)
class CodeCopy:
    """One copy of Detail's code that a run's processes start from."""

    key: str  # 16 hex: the copy's folder name
    fingerprint: str  # "sha256:<64 hex>"
    root: Path  # the folder holding the copy's detail/; first on PYTHONPATH
    python: str  # the interpreter the run's processes use
    described: str  # how the copy names itself: BuildInfo.described() of its facts

    def to_launch(self, *, runner_modules: Sequence[str]) -> dict:
        """A queue entry's ``launch``: how to start the entry's processes from this copy.

        Exactly six keys: ``python``, ``pythonpath``, ``code``, ``code_key``,
        ``code_fingerprint`` and ``runner_modules``. The two paths are absolute: the
        queue's files are this computer's own and are never part of an experiment.

        Args:
            runner_modules: The runner modules the launch passes on to every process of
                the run.
        """
        return {
            "python": self.python,
            "pythonpath": str(self.root),
            "code": self.described,
            "code_key": self.key,
            "code_fingerprint": self.fingerprint,
            "runner_modules": list(runner_modules),
        }

    @classmethod
    def from_launch(cls, launch: Mapping) -> CodeCopy:
        """The copy a queue entry's ``launch`` names, checked.

        The copy's folder is there, its ``detail/_copy/build.yaml`` can be read, and
        that file holds ``code_fingerprint``. The package is not fingerprinted again.
        ``python`` is the entry's, not the reading process's. A key of ``launch`` this
        Detail does not know is read past.

        Raises:
            CodeCopyMissingError: the copy is gone, its facts cannot be read, they hold
                another fingerprint, or ``launch`` names no copy at all.
        """
        key = launch.get("code_key")
        missing = CodeCopyMissingError(
            f"This run's copy of Detail's code is missing ({key}), so it was not "
            "started. Start the run again."
        )
        named = [launch.get(name) for name in _LAUNCH_NAMES]
        if not all(isinstance(value, str) and value for value in named):
            raise missing
        python, pythonpath, key, fingerprint = named
        root = Path(pythonpath)
        try:
            build = buildinfo.build_of_copy(root)
        except (OSError, StoredFormatError):
            raise missing from None
        if build.fingerprint != fingerprint:
            raise missing
        described = launch.get("code")
        if not isinstance(described, str):
            described = build.described()
        return cls(
            key=key,
            fingerprint=fingerprint,
            root=root,
            python=python,
            described=described,
        )


#: What a ``launch`` must hold for :meth:`CodeCopy.from_launch` to name a copy.
_LAUNCH_NAMES = ("python", "pythonpath", "code_key", "code_fingerprint")


@dataclass(frozen=True)
class CopiesSummary:
    """What the copies folder holds, for ``detail doctor``'s Code copies row."""

    copies: int  # this computer's copies
    size_bytes: int  # their size on disk, bytecode included
    in_use: int  # those a live in-use file names
    other_computers: int  # copies under other computer ids
    other_size_bytes: int


@dataclass(frozen=True)
class CopyInfo:
    """One copy on disk, for tests and diagnosis."""

    key: str
    described: str
    size_bytes: int
    in_use: bool  # a live in-use file names it


def copies_dir(*, create: bool = True) -> Path:
    """This computer's copies folder.

    Args:
        create: Make the folder when it is missing.

    Raises:
        ComputerIdError: ``DETAIL_CODE_COPIES_DIR`` is unset and this computer has no id.
    """
    override = os.environ.get(COPIES_DIR_ENV)
    if override:
        folder = Path(override)
    else:
        folder = locations.CONFIG_DIR / "code" / experiment_lock.computer_id()
    if create:
        folder.mkdir(parents=True, exist_ok=True)
    return folder


def _key(fingerprint: str) -> str:
    return fingerprint.removeprefix("sha256:")[:KEY_LENGTH]


def _copy_of(root: Path) -> CodeCopy:
    """The copy at ``root``, described by its own facts file.

    Raises:
        FileNotFoundError, StoredFormatError: its facts cannot be read.
    """
    build = buildinfo.build_of_copy(root)
    fingerprint = build.fingerprint or ""
    return CodeCopy(
        key=_key(fingerprint),
        fingerprint=fingerprint,
        root=root,
        python=child_python.interpreter(),
        described=build.described(),
    )


def current_copy() -> CodeCopy | None:
    """The copy this process runs from, or ``None`` in a process that does not run from
    one."""
    root = codefiles.running_copy()
    return None if root is None else _copy_of(root)


# --------------------------------------------------------------------------- #
# in-use files
# --------------------------------------------------------------------------- #
def record_in_use(code: CodeCopy, pid: int) -> Path | None:
    """Write the in-use file that says process ``pid`` runs from ``code``.

    The one writer of in-use files. The file is written once and never rewritten.

    Returns:
        The file's path, or ``None`` when the process has already ended: nothing is
        written for it.
    """
    from detail.core.utils import utc_timestamp

    started = processes.process_start(pid)
    if started is None:
        return None
    if processes.start_unknown(started):
        started = 0.0
    name = f"{pid}-{int(started * 1000)}-{secrets.token_hex(3)}.json"
    path = code.root.parent / IN_USE_DIRNAME / name
    records.write_record(
        path,
        "code_in_use",
        {
            "key": code.key,
            "pid": pid,
            "process_started": started,
            "since": utc_timestamp(),
        },
    )
    return path


def _read_in_use(path: Path) -> dict:
    return records.read_record(path, "code_in_use")


def _process_environ(pid: int) -> dict[str, str]:
    """The environment of process ``pid``. A name of this module's own, so a test can
    make it raise."""
    import psutil

    return psutil.Process(pid).environ()


def _alive(pid: int, started_ms: int, copy_root: Path | None) -> bool:
    """Whether the process an in-use file's name gives is still that process.

    ``copy_root`` is the copy the file's key names, or ``None`` for a file that cannot be
    read. A process whose start no longer matches the name is still that process when its
    environment names the copy (any copy, for an unreadable file): a step of the system
    clock moves the start of every running process, and a later process that was given
    the pid has no such variable. A process that cannot be inspected counts as alive.
    """
    import psutil

    started = processes.process_start(pid)
    if started is None:
        return False
    if processes.start_unknown(started):
        return True
    if abs(started - started_ms / 1000.0) <= _START_SLACK_S:
        return True
    try:
        named = _process_environ(pid).get(codefiles.COPY_ENV)
    except psutil.NoSuchProcess:
        return False
    except psutil.AccessDenied:
        return True
    if not named:
        return False
    return copy_root is None or child_python.same_folder(named, copy_root)


def _judge(folder: Path) -> tuple[set[str], bool, list[Path]]:
    """Read ``folder``'s in-use files once.

    Returns:
        The keys live files name; whether a live file's key could not be read, which
        keeps every copy this time; and the files whose process is gone.
    """
    keys: set[str] = set()
    keep_every_copy = False
    gone: list[Path] = []
    try:
        names = sorted(os.listdir(folder / IN_USE_DIRNAME))
    except (FileNotFoundError, NotADirectoryError):
        return keys, keep_every_copy, gone
    for name in names:
        match = _IN_USE_NAME.fullmatch(name)
        if match is None:
            continue  # not written by Detail: keeps nothing, and is left alone
        path = folder / IN_USE_DIRNAME / name
        key: str | None = None
        try:
            found = _read_in_use(path).get("key")
        except FileNotFoundError:
            continue  # deleted while this read the folder
        except (OSError, StoredFormatError):
            found = None
        if isinstance(found, str) and _KEY.fullmatch(found):
            key = found
        copy_root = None if key is None else folder / key
        if not _alive(int(match["pid"]), int(match["started_ms"]), copy_root):
            gone.append(path)
        elif key is None:
            keep_every_copy = True
        else:
            keys.add(key)
    return keys, keep_every_copy, gone


def _list_folder(folder: Path) -> list[Path]:
    """What ``folder`` holds, in name order."""
    return sorted(folder.iterdir())


def _copy_dirs(folder: Path) -> list[Path]:
    """The copy folders under ``folder``: every folder but ``in_use/`` and the hidden
    ones (a copy being made, a copy being removed)."""
    try:
        entries = _list_folder(folder)
    except (FileNotFoundError, NotADirectoryError):
        return []
    return [
        entry
        for entry in entries
        if entry.is_dir()
        and entry.name != IN_USE_DIRNAME
        and not entry.name.startswith(".")
    ]


def in_use_keys(folder: Path) -> set[str]:
    """The keys of the copies under ``folder`` that a live in-use file keeps. Reads only.

    A live file's key; nothing for a file whose process is gone or whose pid now belongs
    to a later process; every copy of the folder for a live file that cannot be read or
    was written by a newer Detail, since its key is not known.
    """
    keys, keep_every_copy, _ = _judge(folder)
    if keep_every_copy:
        keys |= {copy.name for copy in _copy_dirs(folder)}
    return keys


# --------------------------------------------------------------------------- #
# taking a copy
# --------------------------------------------------------------------------- #
def _facts_readable(copy: Path) -> bool:
    try:
        buildinfo.build_of_copy(copy)
    except (OSError, StoredFormatError):
        return False
    return True


def _is_whole(copy: Path, fingerprint: str) -> bool:
    """Whether the copy's facts can be read and its files have ``fingerprint``.

    The fingerprint is computed over the copy's own files: the one its facts file
    records says what the copy held when it was made, not what it holds now.
    """
    if not _facts_readable(copy):
        return False
    return buildinfo.package_fingerprint(copy / "detail") == fingerprint


def _set_aside(copy: Path) -> Path:
    """Rename a copy to a ``.removing-*`` name, in one step, so no launch can choose a
    half-removed copy."""
    aside = copy.with_name(f"{_REMOVING_PREFIX}{copy.name}-{secrets.token_hex(3)}")
    atomic.retry_on_lock(lambda: os.rename(copy, aside), path=copy)
    return aside


def _remove_quietly(path: Path) -> None:
    """Remove a folder; a failure is logged and the folder left for the next sweep. A
    file another program holds open (an indexer, a virus scanner) must not fail a
    launch."""
    try:
        _remove_tree(path)
    except OSError as exc:
        _log.warning("Could not remove %s; a later sweep will: %s", path, exc)


def _make(folder: Path, key: str, fingerprint: str) -> None:
    """Copy the running package into ``folder/key``, whole or not at all.

    Raises:
        CodeChangedError: a file changed while it was copied.
        OSError: the copy could not be written.
    """
    package = codefiles.package_dir()
    with atomic.staged_dir(folder / key) as stage:
        # The bytes written are the bytes fingerprinted, in one pass: nothing is read
        # back. A file that changed while it was copied shows as another fingerprint.
        written = buildinfo.copy_package(package, stage / "detail")
        build = buildinfo.write_copy_facts(stage, package.parent, fingerprint=written)
        if build.fingerprint != fingerprint:
            raise CodeChangedError(codefiles.UPDATED_TEXT)


def _reuse_or_make(
    folder: Path,
    fingerprint: str,
    progress: Callable[[str, float, str], None] | None,
) -> CodeCopy:
    key = _key(fingerprint)
    copy = folder / key
    if copy.exists():
        if _is_whole(copy, fingerprint):
            return _copy_of(copy)
        if key in in_use_keys(folder):
            raise CodeCopyError(
                f"The copy of Detail's code in {folder} is damaged, and runs are still "
                "using it. Stop them or let them finish, then start this again."
            )
        aside = _set_aside(copy)
        if aside.is_dir():
            _remove_quietly(aside)
        else:
            _delete_quietly(aside)
    if progress is not None:
        progress("Copying Detail's code", 0.0, "")
    _make(folder, key, fingerprint)
    return _copy_of(copy)


@contextlib.contextmanager
def for_launch(
    progress: Callable[[str, float, str], None] | None = None,
) -> Iterator[CodeCopy]:
    """This launch's copy of Detail's code, held for the block.

    In a process running from a copy (a coordinator starting a worker), yields that copy
    and does nothing else. Anywhere else: refuses when the code changed since this
    process started; under ``code.lock``, reuses the copy of this code after checking
    it, or makes it; holds it with an in-use file of this process's own; sweeps; and
    yields it. The hold is deleted when the block ends, by which time the processes
    started inside it have their own.

    Args:
        progress: Told ``Waiting for Detail's code folder`` while another process holds
            the folder, and ``Copying Detail's code`` before a new copy is made.

    Raises:
        CodeChangedError: the code changed since this process started.
        CodeCopyError: the copy could not be made, or is damaged and still in use.
    """
    running = current_copy()
    if running is not None:
        yield running
        return
    codefiles.require_unchanged()

    def waiting() -> None:
        if progress is not None:
            progress("Waiting for Detail's code folder", 0.0, "")

    folder = copies_dir(create=False)
    try:
        # Read now if this is the process's first launch: the files still have the sizes
        # and times of the start, so their content is what the process started with.
        fingerprint = codefiles.started_fingerprint()
        folder.mkdir(parents=True, exist_ok=True)
        with atomic.file_lock(folder / LOCK_FILENAME, waiting=waiting):
            code = _reuse_or_make(folder, fingerprint, progress)
            held = record_in_use(code, os.getpid())
            # After the hold, so the copy this launch uses is never the one it removes.
            _sweep_locked(folder)
    except OSError as exc:
        raise CodeCopyError(
            f"Could not copy Detail's code for this run into {folder}: {exc}"
        ) from exc
    try:
        yield code
    finally:
        if held is not None:
            with contextlib.suppress(OSError):
                atomic.unlink(held)


# --------------------------------------------------------------------------- #
# removing copies
# --------------------------------------------------------------------------- #
def _queue_keys() -> set[str] | None:
    """The keys of the copies this computer's job queue keeps, or ``None`` when that
    cannot be told and every copy is kept this time. Reads the queue's files and writes
    none. Imported here because ``queue_store`` imports this module."""
    from detail.storage import queue_store

    return queue_store.code_keys_kept()


def _delete_quietly(path: Path) -> None:
    try:
        atomic.unlink(path)
    except OSError as exc:
        _log.warning("Could not delete %s; a later sweep will: %s", path, exc)


def _sweep_locked(folder: Path) -> list[str]:
    """The sweep itself; the caller holds ``code.lock``. Never raises."""
    removed: list[str] = []
    try:
        keys, keep_every_copy, gone = _judge(folder)
        for path in gone:
            _delete_quietly(path)
        in_use = folder / IN_USE_DIRNAME
        for name in sorted(os.listdir(in_use)) if in_use.is_dir() else []:
            # What a writer killed before it could move its file into place left.
            writer = records.temporary_writer(name)
            if writer is not None and processes.process_start(writer) is None:
                _delete_quietly(in_use / name)
        # Read after the in-use files: a launch lets go of its own hold only once the
        # queue's file names its copy.
        queued = None if keep_every_copy else _queue_keys()
        if queued is not None:
            for copy in _copy_dirs(folder):
                # A folder without readable facts is not Detail's to judge.
                if copy.name in keys | queued or not _facts_readable(copy):
                    continue
                try:
                    _set_aside(copy)
                except OSError as exc:
                    _log.warning("Could not remove the copy %s: %s", copy, exc)
                    continue
                removed.append(copy.name)
        for entry in sorted(folder.iterdir()):
            name = entry.name
            leftover = name.startswith(_REMOVING_PREFIX) or (
                name.startswith(".") and _STAGING_MARK in name
            )
            if leftover and entry.is_dir():
                _remove_quietly(entry)
            elif leftover:
                _delete_quietly(entry)
    except OSError as exc:
        _log.warning("The sweep of %s stopped early: %s", folder, exc)
    return removed


def sweep() -> list[str]:
    """Remove the copies nothing uses, and what crashes left behind.

    Under ``code.lock``: deletes the in-use file of every process that is gone, and a
    doorway temporary file whose writer is gone; removes each copy that neither a live
    in-use file nor this computer's job queue names (none while a live file's key, the
    queue's file or a waiting request cannot be read, or the computer has no id); and
    removes leftover staged and ``.removing-*`` folders. Never raises: a failure is
    logged and left for the next sweep.

    Returns:
        The keys of the copies removed.
    """
    try:
        folder = copies_dir(create=False)
        if not folder.is_dir():
            return []  # no copy was ever taken here: nothing to remove, nothing to make
        with atomic.file_lock(folder / LOCK_FILENAME):
            return _sweep_locked(folder)
    except (OSError, experiment_lock.ComputerIdError) as exc:
        _log.warning("Could not sweep the copies of Detail's code: %s", exc)
        return []


def _size(folder: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(folder):
        for name in files:
            with contextlib.suppress(OSError):
                total += os.lstat(os.path.join(root, name)).st_size
    return total


def list_copies() -> list[CopyInfo]:
    """The copies in this computer's folder whose facts can be read. Creates nothing."""
    folder = copies_dir(create=False)
    in_use = in_use_keys(folder)
    copies = []
    for copy in _copy_dirs(folder):
        try:
            described = buildinfo.build_of_copy(copy).described()
        except (OSError, StoredFormatError):
            continue
        copies.append(
            CopyInfo(
                key=copy.name,
                described=described,
                size_bytes=_size(copy),
                in_use=copy.name in in_use,
            )
        )
    return copies


def copies_summary() -> CopiesSummary:
    """Count this computer's copies and those kept under other computers' ids.

    Only reads: it creates no folder, takes no lock, removes nothing and never sweeps. A
    folder that goes away while it reads is left out. Copies of another computer (a
    shared home folder, or this computer before its operating system was installed
    again) are every folder there whose name is a copy's key; this computer never
    removes them. With ``DETAIL_CODE_COPIES_DIR`` set there is no folder of other
    computers to look in, and none is counted.

    Raises:
        ComputerIdError: this computer's id cannot be read and
            ``DETAIL_CODE_COPIES_DIR`` is not set.
        OSError: the copies folder cannot be read.
    """
    mine = list_copies()
    others = other_size = 0
    if not os.environ.get(COPIES_DIR_ENV):
        own = copies_dir(create=False)
        try:
            siblings = _list_folder(own.parent)
        except (FileNotFoundError, NotADirectoryError):
            siblings = []
        for sibling in siblings:
            if sibling.name == own.name or not sibling.is_dir():
                continue
            for copy in _copy_dirs(sibling):
                if _KEY.fullmatch(copy.name):
                    others += 1
                    other_size += _size(copy)
    return CopiesSummary(
        copies=len(mine),
        size_bytes=sum(copy.size_bytes for copy in mine),
        in_use=sum(copy.in_use for copy in mine),
        other_computers=others,
        other_size_bytes=other_size,
    )
