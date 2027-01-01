"""Windows-safe atomic replace + retry for concurrently-accessed experiment files.

On Windows, ``os.replace`` (MoveFileEx) is not atomic against a concurrent open the
way POSIX ``rename`` is: while one process replaces a file, a concurrent reader's
``open`` — or the replace itself, when a reader holds the destination open — can hit
a transient sharing-violation / access-denied surfaced as ``PermissionError``
(WinError 32 / 5). Every experiment file a background worker rewrites while another
process polls it (``job.json``, ``run.yaml``, ``analysis.yaml``, ``recording.yaml``,
the per-worker progress files) is exposed on *both* sides — so both the replace and
the read must retry. A short bounded retry rides out the sub-millisecond window;
POSIX ``rename`` never enters it, so this is a no-op there.

**A Windows drive mounted in WSL (drvfs, ``/mnt/c``, ``/mnt/d``) shows the same window
as a missing file** (#257). Its server carries out a replace by removing the destination
first; while a reader holds the destination open the name is left delete-pending, so the
rename fails with ``FileNotFoundError`` (ENOENT) — never ``PermissionError`` — and the old
file is already gone. Retried a few milliseconds later, once the reader has closed it,
the same rename succeeds. A reader that opens during that window gets ENOENT too. Measured
on a 9p drvfs mount with two readers polling: 297 of 300 replaces failed this way, every
one succeeded on its first retry (5–27 ms later), and readers saw ENOENT for up to 74 ms.
Without the retry the writer's caller deleted its temp file, so ``job.json`` stayed gone,
every later progress write failed, and the coordinator failed the run.

The two sides tell that window from a real missing file differently:

- :func:`replace` can ask its own source. A rename whose source still exists and whose
  destination folder exists has no missing file to report, so ENOENT there is the window,
  on any mount.
- A read cannot tell "replaced this instant" from "never written", and many callers rely
  on a prompt ``FileNotFoundError`` for the second. So :func:`retry_on_lock` retries ENOENT
  only for a ``path`` on a mount where a name can vanish during a replace
  (:func:`name_can_vanish_during_replace`); everywhere else a missing file raises at once.

**An ordinary Windows disk shows it too, rarely.** On NTFS a name can be missing for a few
milliseconds while ``os.replace`` swaps the file: 7 of 6.8 million reads with 24 files
swapped at once, the name back after 7 to 9 ms; none in 940,000 with one file. That is too
rare to make every read of an absent file wait, and it matters where "no file" is itself an
answer that is acted on: no ``queue.json`` is an empty queue, and a waiting run is then
failed. The reads of those two files, ``queue.json`` and ``job.json``, go through
:func:`look_again_when_missing`.
"""

import contextlib
import functools
import os
import re
import shutil
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TextIO
from typing import TypeVar

RETRY_ATTEMPTS = 20
RETRY_DELAY_S = 0.01
_LOCK_POLL_S = 0.005

#: Whether this system's own disks can show no file for a moment while one is replaced, and
#: how often :func:`look_again_when_missing` then looks again, ``RETRY_DELAY_S`` apart.
_NAME_CAN_BLINK = os.name == "nt"
_LOOKS_AGAIN = 5

_Read = TypeVar("_Read")


def retry_on_lock(operation, *, path: Path | str):
    """Run ``operation`` (a no-arg callable) and return its result, retrying the
    transient error a concurrent ``os.replace`` of ``path`` provokes.

    That is ``PermissionError`` everywhere (Windows), and ``FileNotFoundError`` when ``path``
    is on a mount where a replace removes the name first (WSL drvfs, #257). ``path`` is
    required, not optional: it is the file the operation races on, and only it can say
    whether a missing file may be that window rather than a real absence.

    Re-raises once the attempts are exhausted (a genuine permission error, or a file that
    really is missing on such a mount, still surfaces, just after the bounded wait).
    """
    return _retry(operation, lambda exc: is_transient(exc, path))


def _retry(operation, transient: Callable[[OSError], bool]):
    for attempt in range(RETRY_ATTEMPTS):
        try:
            return operation()
        except OSError as exc:
            if attempt == RETRY_ATTEMPTS - 1 or not transient(exc):
                raise
            time.sleep(RETRY_DELAY_S)


def is_transient(exc: OSError, path: Path | str) -> bool:
    """Whether ``exc`` from an operation on ``path`` is the replace window that
    :func:`retry_on_lock` retries, for a caller that runs its own retry loop."""
    if isinstance(exc, PermissionError):
        return True
    return isinstance(exc, FileNotFoundError) and name_can_vanish_during_replace(path)


def _replace_window(exc: OSError, src: Path | str, dst: Path | str) -> bool:
    """Whether a failed ``os.replace(src, dst)`` is the transient window, not a real error.

    ``FileNotFoundError`` with the source still in place and the destination's folder
    present names nothing that is missing: it is drvfs refusing the delete-pending
    destination (module docstring), whatever mount reports it.
    """
    if isinstance(exc, PermissionError):
        return True
    return (
        isinstance(exc, FileNotFoundError)
        and os.path.lexists(src)
        and os.path.isdir(os.path.dirname(os.path.abspath(dst)))
    )


def replace(src: Path | str, dst: Path | str) -> None:
    """``os.replace(src, dst)`` with the concurrent-access retry, after making ``src``'s
    contents durable.

    The retry covers a ``PermissionError`` (Windows) and a ``FileNotFoundError`` while
    ``src`` still exists (WSL drvfs, #257): there the destination is already removed when
    the rename fails, so giving up would leave no file at all.

    **The flush is what makes the swap safe to crash through.** A rename is journaled
    as metadata; the bytes written to ``src`` may still be in the OS cache. Lose power
    in that window and NTFS keeps the new name *and* the new length with the data never
    written, so the record reads back as that many zero bytes: not the old record, not
    the new one, and not parseable. That is how one interrupted distill run left its
    ``distill.yaml``, ``dataset.yaml`` and ``job.json`` all-NUL and took the Models and
    Datasets pages down with them. Flushing first means a crash yields the old file or
    the new one. A flush costs milliseconds, against a 0.5 s progress cadence for the
    busiest writer.

    A directory ``src`` (``storage/frame_view.py`` swaps a staged directory) is moved
    unflushed: there is no portable way to flush one, and that store is derived — it is
    rebuilt whenever its artifact is.
    """
    if not os.path.isdir(src):
        _flush_to_disk(src)
    _retry(lambda: os.replace(src, dst), lambda exc: _replace_window(exc, src, dst))


@contextlib.contextmanager
def staged_dir(dest: Path | str) -> Iterator[Path]:
    """Build a new directory aside and move it to ``dest`` only when the block finishes.

    Yields an empty directory to fill. A normal exit moves it to ``dest``; any exception -- a
    refusal raised half-way, a full disk, Ctrl-C -- removes it, so ``dest`` appears whole or
    not at all. An import that writes into its final folder and then checks leaves that
    folder behind on a refusal, and the leftover blocks the retry ("already exists") or
    mixes into it (#29 Part 5); building here is how an import avoids that whatever its
    last check turns out to be.

    The build sits one level down in a hidden sibling, ``<parent>/.<name>.staging-XXXX/
    <name>``, so a scan of ``dest.parent`` that recognises an entry by a marker file
    (``model.yaml``) never sees a half-built one, and the move is a rename on one disk.

    Raises:
        FileExistsError: ``dest`` exists when the block finishes. The caller decides what
            an existing ``dest`` means before it starts; this only refuses to move over it.
    """
    dest = Path(dest)
    made_parent = not dest.parent.exists()
    dest.parent.mkdir(parents=True, exist_ok=True)
    holder = Path(tempfile.mkdtemp(prefix=f".{dest.name}.staging-", dir=dest.parent))
    moved = False
    try:
        stage = holder / dest.name
        stage.mkdir()
        yield stage
        if dest.exists():
            raise FileExistsError(f"{dest} already exists; nothing was moved over it")
        retry_on_lock(lambda: os.rename(stage, dest), path=dest)
        moved = True
    finally:
        shutil.rmtree(holder, ignore_errors=True)
        if made_parent and not moved:
            # The first entry of its kind (`streams/`, the model catalog) made the parent
            # too; a failure takes that back as well. `rmdir` only removes it while empty.
            with contextlib.suppress(OSError):
                dest.parent.rmdir()


def _flush_to_disk(path: Path | str) -> None:
    """``fsync`` a closed file by path (``FlushFileBuffers`` on Windows, which needs a
    handle opened for writing)."""
    fd = retry_on_lock(lambda: os.open(path, os.O_RDWR), path=path)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def read_text(path: Path | str) -> str:
    """Read a concurrently-rewritten experiment file as text, with the Windows retry.

    Both hazards on these files have the same scope, so they belong on one seam rather
    than on each call. ``retry_on_lock(path.read_text)`` reads correctly on the dev box
    and takes the *locale* codec — cp1252 on Windows — because the bound method is
    invoked with no arguments; the file was written UTF-8, so an accented recording name
    comes back as mojibake and its undefined cp1252 bytes (0x81/0x8D/0x8F/0x90/0x9D)
    raise ``UnicodeDecodeError`` instead, from the reader of every ``recording.yaml``.
    ``utf-8-sig`` on the read side, per the encoding rule; ``replace`` above is the
    write-side twin.

    On a WSL drvfs mount a missing file is retried for the bounded wait before it raises,
    because there a reader can find no file for a moment while a writer replaces it (#257).
    """
    return retry_on_lock(lambda: Path(path).read_text(encoding="utf-8-sig"), path=path)


def look_again_when_missing(read: Callable[[], _Read], path: Path | str) -> _Read:
    """``read()``, a read of ``path`` whose ``FileNotFoundError`` the caller takes as an
    answer; on Windows it is believed only once the file stayed away for about 50 ms.

    For a file another process replaces while this one reads it, where "no file" makes the
    caller act (module docstring). Where ``path``'s folder is missing too, nothing was ever
    written there, and the error is raised at once.
    """
    for _ in range(_LOOKS_AGAIN if _NAME_CAN_BLINK else 0):
        try:
            return read()
        except FileNotFoundError:
            if not os.path.isdir(os.path.dirname(path)):
                raise
            time.sleep(RETRY_DELAY_S)
    return read()


def open_text(path: Path | str) -> TextIO:
    """Open a concurrently-rewritten table for reading, with the Windows retry: the twin of
    :func:`read_text` for a CSV, which ``csv`` reads row by row from a handle.

    Only the open can meet the replace. Once it has succeeded the handle reads the file it
    opened to the end, and the writer's :func:`replace` retries until it is closed, for its
    own bounded wait: close the handle as soon as the rows are read. Newlines are left to
    ``csv`` (``newline=""``).
    """
    return retry_on_lock(
        lambda: open(path, newline="", encoding="utf-8-sig"), path=path
    )


def name_can_vanish_during_replace(path: Path | str) -> bool:
    """Whether ``path`` is on a mount where a replace removes the name before it moves the
    new file in, so a reader can find no file at all for a moment: a Windows drive mounted
    in WSL (drvfs). Only Linux has such mounts; the mount table is read once per process.
    """
    if not sys.platform.startswith("linux"):
        return False
    return _on_drvfs(os.path.realpath(path), _mount_table())


@functools.cache
def _mount_table() -> tuple[tuple[str, bool], ...]:
    try:
        with open("/proc/self/mountinfo", encoding="utf-8-sig", errors="replace") as f:
            return parse_mountinfo(f.read())
    except OSError:
        return ()


def parse_mountinfo(text: str) -> tuple[tuple[str, bool], ...]:
    """``(mount point, is drvfs)`` for each line of ``/proc/self/mountinfo``.

    drvfs is the WSL 1 filesystem type ``drvfs``, or WSL 2's 9p mount whose options name
    ``aname=drvfs`` (``/mnt/c``). Only the 9p form has been measured (#257).
    """
    table = []
    for line in text.splitlines():
        fields = line.split()
        if "-" not in fields[6:]:
            continue
        sep = fields.index("-", 6)
        fstype = fields[sep + 1] if len(fields) > sep + 1 else ""
        options = fields[sep + 3] if len(fields) > sep + 3 else ""
        drvfs = fstype == "drvfs" or "aname=drvfs" in options.split(";")[0].split(",")
        table.append((_unescape_mount_point(fields[4]), drvfs))
    return tuple(table)


def _unescape_mount_point(field: str) -> str:
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), field)


def _on_drvfs(path: str, table: tuple[tuple[str, bool], ...]) -> bool:
    """Whether the longest mount point containing ``path`` is drvfs (a mount nested
    inside a drvfs one is its own filesystem)."""
    best, drvfs = "", False
    for point, is_drvfs in table:
        inside = path == point or path.startswith(point.rstrip("/") + "/")
        if inside and len(point) >= len(best):
            best, drvfs = point, is_drvfs
    return drvfs


def unlink(path: Path | str) -> None:
    """Delete ``path`` with the Windows retry; a file already gone is fine.

    On Windows a file another process has open cannot be deleted for that instant (WinError
    32), the same sharing violation ``replace`` rides out. That is the normal case for a
    per-process file other processes read to learn whether its owner is alive, an owner file
    or a lock's holder file: its owner deletes it while they may be reading it, and a bare
    ``unlink`` there turns the owner's clean stop into an exception.
    """
    retry_on_lock(lambda: Path(path).unlink(missing_ok=True), path=path)


# An atomic write keeps a *reader* from seeing a torn file; it does nothing for two writers
# doing read-modify-write on the same file, or for two processes allocating the next id from
# a directory scan. That needs mutual exclusion, and it is needed at more than one level —
# `recording.yaml`'s run lists and the experiment's `runs/` id counter have the identical
# hazard — so the primitive lives here rather than in whichever storage module hit it first.
if os.name == "nt":  # pragma: no cover - Windows is untested by CI

    def _acquire_lock(fd: int) -> None:
        # NOT msvcrt.LK_LOCK: it retries for only ~9s and then *fails* with
        # EDEADLOCK rather than waiting like fcntl.flock, and it holds the GIL
        # while it waits, so a contending thread in this process can never reach
        # its release. Poll the non-blocking variant instead — time.sleep drops
        # the GIL, and we wait as long as the POSIX branch does.
        import msvcrt

        while not _try_lock(fd):
            time.sleep(_LOCK_POLL_S)

    def _try_lock(fd: int) -> bool:
        import msvcrt

        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True

    def _release_lock(fd: int) -> None:
        import msvcrt

        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)

else:

    def _acquire_lock(fd: int) -> None:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX)

    def _try_lock(fd: int) -> bool:
        import fcntl

        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True

    def _release_lock(fd: int) -> None:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_UN)


#: How often a lock taken with ``waiting`` tries again, and so how often ``waiting`` is called.
WAIT_POLL_S = 0.25


def try_lock(fd: int) -> bool:
    """Take an exclusive lock on the open file ``fd`` without waiting; whether it was taken.
    For a holder that keeps the lock past one block; closing ``fd`` lets go of it, and so
    does the process ending."""
    return _try_lock(fd)


@contextlib.contextmanager
def file_lock(lock_path: Path | str, *, waiting: Callable[[], None] | None = None):
    """Hold an exclusive advisory lock on ``lock_path`` for the block.

    The lock file is a sibling marker, never the protected file itself — locking the file a
    writer is about to ``os.replace`` would protect the wrong inode.

    ``waiting``, when given, makes the wait visible and stoppable: the lock is tried without
    blocking and, while another holder has it, ``waiting()`` is called every
    :data:`WAIT_POLL_S` — to say so on a bar, and to raise (``OperationCancelled``) when the
    user cancels. A blocking ``flock`` held by another process can last minutes, and a thread
    parked in it can neither report nor be stopped.
    """
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
    os.set_inheritable(fd, False)
    try:
        if waiting is None:
            _acquire_lock(fd)
        else:
            while not _try_lock(fd):
                waiting()
                time.sleep(WAIT_POLL_S)
    except BaseException:
        # Releasing a lock we never took raises in its own right (PermissionError on
        # Windows), which would mask this error and skip the close below.
        os.close(fd)
        raise
    try:
        yield
    finally:
        try:
            _release_lock(fd)
        finally:
            os.close(fd)
