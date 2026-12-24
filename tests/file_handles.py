"""Asking the operating system whether this process holds a file open, and having it refuse a
delete for an instant the way a reader's open handle does (`delete_refused_for`), or a read
(`read_refused`). And a second path to one folder (`link_folder`).

Here rather than private to one module because the question has two askers: the storage guard
that pins the release (`tests/storage/test_video_handle_release.py`) and the GUI test that moves
a video out from under an open recording page (`tests/gui/test_pages.py`).

**Why not just try to delete it.** On Windows an open handle refuses the delete, so `unlink`
failing *is* the signal there — and on Linux and macOS an open file unlinks happily, so a test
built on it is green on every box CI runs and on every box the bug does not reach. Asking the OS
for this process's open files is the Windows question asked in a way POSIX can answer.

**Why not psutil on Windows.** `psutil.Process().open_files()` is the right call on Linux (it
reads `/proc/self/fd`) and macOS, and it is unreliable on Windows: measured 2026-10-22, it reported
an open `FrameCursor`'s video as not held on one of two real parts tried. So on Windows the probe
asks the question the user's file manager asks — can it be renamed — and puts it back.
"""

from __future__ import annotations

import contextlib
import os
import sys
import threading
from collections.abc import Callable
from collections.abc import Iterator
from pathlib import Path

import pytest


@contextlib.contextmanager
def delete_refused_for(path: Path | str, seconds: float = 0.05) -> Iterator[None]:
    """For ``seconds`` after entering, a delete of ``path`` is refused, then allowed again.

    The real refusal each platform has, so a delete without the Windows retry fails on every box
    the suite runs on. On Windows, an open handle: what a reader in another process holds while
    it reads, which refuses the delete with ``PermissionError`` (WinError 32). Elsewhere an open
    file deletes happily, so the file's folder is made read-only instead, which refuses an
    ``unlink`` with the same ``PermissionError``. Root ignores folder permissions, so there the
    test is skipped rather than passing without the refusal it claims.
    """
    path = Path(path)
    if sys.platform == "win32":
        handle = open(path, "rb")
        allow = handle.close
    else:
        if os.geteuid() == 0:
            pytest.skip("root deletes from a read-only folder: nothing would refuse it")
        folder = path.parent
        mode = folder.stat().st_mode
        folder.chmod(mode & ~0o222)

        def allow() -> None:
            folder.chmod(mode)

    timer = threading.Timer(seconds, allow)
    timer.start()
    try:
        yield
    finally:
        timer.cancel()
        timer.join()
        allow()


@contextlib.contextmanager
def read_refused(path: Path | str) -> Iterator[Callable[[], None]]:
    """A read of ``path`` is refused until the block ends, or until what this yields is called.

    The file is whole and can be deleted and renamed meanwhile, so a caller that judges it by the
    refusal has nothing to stop it. On Windows, a handle that shares deleting and nothing else,
    which refuses an open with ``PermissionError`` (WinError 32). Elsewhere, a file mode with no
    right to read, which refuses it with the same error; root reads all the same, so there the
    test is skipped.
    """
    path = Path(path)
    if sys.platform == "win32":
        import _winapi

        share_delete, open_existing = 0x4, 3
        handle = _winapi.CreateFile(
            str(path), _winapi.GENERIC_READ, share_delete, 0, open_existing, 0, 0
        )

        def allow() -> None:
            _winapi.CloseHandle(handle)

    else:
        if os.geteuid() == 0:
            pytest.skip(
                "root reads a file with no right to read: nothing would refuse it"
            )
        mode = path.stat().st_mode
        path.chmod(0)

        def allow() -> None:
            with contextlib.suppress(FileNotFoundError):
                path.chmod(mode)

    lock, done = threading.Lock(), []

    def allow_once() -> None:
        with lock:
            if not done:
                done.append(True)
                allow()

    try:
        yield allow_once
    finally:
        allow_once()


def link_folder(link: Path, folder: Path) -> None:
    """Make ``link`` a second path to ``folder``: a junction on Windows, where a symbolic link
    takes a right most accounts do not have."""
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(folder), str(link))
    else:
        link.symlink_to(folder, target_is_directory=True)


def file_is_held(path: Path | str) -> bool:
    """Whether this process has ``path`` open, by the means each platform can answer.

    On Windows, a rename away and back: the move a user makes in Explorer, refused while any
    handle without delete-sharing is open. Elsewhere, ``psutil``'s list of this process's open
    files.
    """
    path = Path(path)
    if sys.platform == "win32":
        aside = path.with_name(path.name + ".held-probe")
        try:
            os.rename(path, aside)
        except PermissionError:
            return True
        os.rename(aside, path)
        return False
    import psutil

    target = os.path.realpath(path)
    return any(
        os.path.realpath(f.path) == target for f in psutil.Process().open_files()
    )
