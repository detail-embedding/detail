"""The code a process started with, and the checks built on it (``DESIGN_PLAN.md`` §6
*A run keeps its code*).

``git pull`` and a reinstall rewrite the files a running Detail was started from. A launch
made after that would start a run from files this process never loaded, so a launch is
refused once the package's files differ from those the process started with. This module
holds that record (:func:`note_started_code`), the comparison (:func:`code_changed`) and
the refusal (:func:`require_unchanged`).

It also says whether this process runs from a run's copy of the code
(:func:`running_copy`), and holds the check every process of a run makes first
(:func:`require_copy`): a process whose copy has gone would otherwise import the installed
code without a word.

The list of files and their fingerprint are ``core/buildinfo.py``'s, so the copy, the
facts written into it and this record cover one list. This module imports ``buildinfo``,
never the reverse.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from detail.core import buildinfo
from detail.core import child_python
from detail.core.errors import CodeChangedError
from detail.core.errors import CodeCopyMissingError

#: The copy root a process of a run was started from. ``local.start_detached`` sets it.
COPY_ENV = "DETAIL_CODE_COPY"
UPDATED_TEXT = "Detail was updated. Restart Detail to start new runs."

_log = logging.getLogger(__name__)
_lock = threading.Lock()
_started: CodeState | None = None
#: Whether this process has been asked for its start: also true in a process running from
#: a copy, which records none, so a later call costs nothing there either.
_noted = False


@dataclass(frozen=True)
class CodeState:
    """The package's files as they were at one moment."""

    # "sha256:<64 hex>". None in a start record until a launch has asked for it
    # (``started_fingerprint``): reading every file is the costly part of a start, and
    # most processes never launch.
    fingerprint: str | None
    stats: Mapping[str, tuple[int, int]]  # relative POSIX path -> (size, mtime_ns)


def package_dir() -> Path:
    """The folder of the ``detail`` package this process is running."""
    return child_python.package_root() / "detail"


def _stats(package: Path) -> dict[str, tuple[int, int]]:
    """The size and modification time of each of ``package_files(package)``. A file that
    goes between the listing and the read is left out, which a comparison sees."""
    top = os.fspath(package)
    stats = {}
    for rel in buildinfo.package_files(package):
        try:
            found = os.stat(os.path.join(top, rel))
        except FileNotFoundError:
            continue
        stats[rel] = (found.st_size, found.st_mtime_ns)
    return stats


def read_state(package: Path) -> CodeState:
    """The files of the package folder ``package`` now: each one's size and time, and
    their content fingerprint."""
    package = Path(package)
    # The sizes and times first: a file rewritten between the two reads then shows in
    # the next comparison instead of hiding behind times read after it.
    stats = _stats(package)
    return CodeState(buildinfo.package_fingerprint(package), stats)


def note_started_code() -> None:
    """Record the code this process started with, once.

    What is recorded is each file's size and time: a scan, a few milliseconds. The
    content fingerprint is computed when a launch first needs it
    (:func:`started_fingerprint`), so a command that starts no run never reads the
    files. Later calls do nothing, and so does every call in a process running from a
    copy: a copy never changes.
    """
    global _started, _noted
    if _noted:
        return
    with _lock:
        if not _noted:
            if running_copy() is None:
                _started = CodeState(None, _stats(package_dir()))
            _noted = True


def started_code() -> CodeState | None:
    """What :func:`note_started_code` recorded, or ``None`` when nothing is recorded."""
    return _started


def started_fingerprint() -> str:
    """The content fingerprint of the code this process started with.

    Computed the first time it is asked for, which is this process's first launch, and
    only while every file still has the size and time recorded at the start: then the
    files read now are the files the process started with. Kept from then on.

    Raises:
        CodeChangedError: a file's size or time differs from the start's and no
            fingerprint was taken yet, so what the process started with can no longer
            be read. Also when a file changes while they are read.
        RuntimeError: no start is recorded (a process running from a copy has none).
    """
    global _started
    with _lock:
        start = _started
        if start is None:
            raise RuntimeError("this process recorded no starting code")
        if start.fingerprint is None:
            package = package_dir()
            try:
                now = read_state(package)  # sizes and times, then the content
            except FileNotFoundError:
                raise CodeChangedError(UPDATED_TEXT) from None
            # The same before the read and after it: what was read is what the
            # process started with, and nothing was rewritten while it was read.
            if now.stats != start.stats or _stats(package) != start.stats:
                raise CodeChangedError(UPDATED_TEXT)
            start = _started = CodeState(now.fingerprint, start.stats)
        return start.fingerprint


def code_changed() -> bool:
    """Whether the running package's files differ from those this process started with.

    A file added, removed or rewritten with other content is a change. A file touched
    with the same content is not, once a launch has taken the start's fingerprint;
    before that, a moved size or time counts as a change, because the content the
    process started with can no longer be read. Always false in a process that recorded
    no start, which includes every process running from a copy. Safe to call from two
    threads.
    """
    global _started
    with _lock:
        start = _started
        if start is None:
            return False
        package = package_dir()
        stats = _stats(package)
        if stats == start.stats:
            return False
        if start.fingerprint is None:
            # A size or a time moved before any launch took the fingerprint. A file
            # touched and a file rewritten can no longer be told apart, and guessing
            # "touched" would start a run on code this process never loaded.
            return True
        try:
            fingerprint = buildinfo.package_fingerprint(package)
        except (FileNotFoundError, PermissionError):
            # A file went while it was read, or is still held by what rewrites it.
            return True
        if fingerprint != start.fingerprint:
            return True
        # Touched, not changed (a branch switched and switched back): remember the new
        # sizes and times, so the next comparison is the quick one again.
        _started = CodeState(start.fingerprint, stats)
        return False


def require_unchanged() -> None:
    """Refuse when the code changed since this process started.

    Records the start first when nothing is recorded yet.

    Raises:
        CodeChangedError: the package's files differ from the start's.
    """
    note_started_code()
    if code_changed():
        raise CodeChangedError(UPDATED_TEXT)


def running_copy() -> Path | None:
    """The copy root this process runs from, or ``None`` when it runs from a checkout or
    an install."""
    if buildinfo.copy_facts() is None:
        return None
    return package_dir().parent


def require_copy() -> None:
    """The copy guard: refuse unless this process runs the copy its run named.

    Every process of a run calls this first thing in its ``main``. Python does not fail
    when the folder first on ``PYTHONPATH`` has gone: it imports the next ``detail`` it
    finds, the installed one, and would run other code than the run started with.

    Raises:
        CodeCopyMissingError: ``DETAIL_CODE_COPY`` is unset, names a copy that is gone,
            or names a copy this Python did not import Detail from.
    """
    named = os.environ.get(COPY_ENV)
    if not named:
        raise CodeCopyMissingError(
            "This process was not started from a run's copy of Detail's code."
        )
    running = package_dir().parent
    if child_python.same_folder(running, named):
        return
    key = Path(named).name
    if not (Path(named) / "detail").is_dir():
        raise CodeCopyMissingError(
            f"This run's copy of Detail's code is missing ({key}), so it was not "
            "started. Start the run again."
        )
    # The folder goes to this process's log, never into a record: a record holds no
    # absolute path.
    _log.error(
        "Detail was imported from %s, not from the run's copy %s", running, named
    )
    raise CodeCopyMissingError(
        f"This run's copy of Detail's code is there ({key}), but this Python imported "
        "Detail from another folder: it does not follow PYTHONPATH. Starting the run "
        "again will not help; the Python environment has to be put right first."
    )
