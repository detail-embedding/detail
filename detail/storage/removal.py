"""Deleting an item the user asked to delete: all of it, or a message and none of it.

**Why a delete is a move first.** On Windows a file another program has open cannot be
deleted, and ``shutil.rmtree`` finds that out half-way: it has already deleted the files
before it. With ``ignore_errors=True`` it says nothing either (#295). Moving the item's
folder asks the same question without that harm: the move fails when anything inside is in
use, and a move that fails has changed nothing.

**On disk** (``DESIGN_PLAN.md`` §3 *Deleting an item*), beside the item::

    .removing-<name>-<rand6>/    a delete that may still put the folder back
        lock                     held open by that delete for as long as it works on it
        <name>/                  the folder
    .removed-<name>-<rand6>/     gone for good; whoever finds it may clear it
        <name>/

The folder sits one level down, as in ``core.atomic.staged_dir``, so no listing that knows an
item by a file in its folder sees it.

**The order**, for an item that is more than its own folder (:class:`Removal`):

1. ask whether the item's own folder can move: by renaming it to its own name, which Windows
   refuses while a file in it is open and which changes nothing; and on Linux and macOS,
   where that name change needs no permission and an open file stops nothing, by asking
   whether this account may change the folder and the one it is in (a colleague's run in a
   shared folder);
2. move aside, as ``.removing-``, what the item's records name (a run's output in each
   recording);
3. update the records;
4. move the item's own folder, which is what lists it, last, and straight to ``.removed-``.

So a process that dies anywhere before step 4 leaves the item listed, and deleting it again
finishes the job: what is already gone is skipped, and the folders the dead delete had moved
are cleared, because its lock on them went with it. No item is ever hidden and not gone.
"""

import contextlib
import logging
import os
import secrets
import shutil
import stat
import time
from collections.abc import Iterator
from pathlib import Path

from detail.core import atomic
from detail.core.errors import ItemInUseError
from detail.storage import dirscan

_log = logging.getLogger(__name__)

REMOVING = ".removing-"
REMOVED = ".removed-"
_LOCK_FILENAME = "lock"

#: How long one delete waits, in all, for files that are about to be closed: a reader's, or
#: those of a worker on its way out.
RETRY_S = 1.0
_RETRY_DELAY_S = 0.02
#: How long the search for the name of the open file may take. It tries one file at a time.
_NAME_SEARCH_S = 0.3


def is_moved_aside(name: str) -> bool:
    """Whether a folder of this name holds an item being deleted, for a walk over an
    experiment's files that must not count or copy it."""
    return name.startswith((REMOVING, REMOVED))


class Removal:
    """One delete. Made by :func:`removing`."""

    def __init__(self, what: str) -> None:
        self._what = what
        self._deadline = time.monotonic() + RETRY_S
        self._moved: list[tuple[Path, Path, int]] = []  # original, holder, lock fd
        self._last: Path | None = None
        self._parents: set[Path] = set()  # where there may be something to clear
        #: Whether more than the item's own folder was to go.
        self.made_changes = False

    def outputs(self, *folders: Path) -> None:
        """Move aside the folders the item's records name. One that is not there is
        skipped: an earlier delete, cut off, had moved it."""
        self.made_changes = True
        for folder in folders:
            self._adopt_leftovers(folder)
            if _exists(folder):
                self._refuse_what_cannot_move(folder)
        for folder in folders:
            if _exists(folder):
                self._moved.append(self._aside(folder))

    def own_folder(self, folder: Path) -> None:
        """Name the folder that lists the item. It goes last, after the block; here it is
        only asked whether it can go."""
        self._adopt_leftovers(folder)
        self._last = folder
        if _exists(folder):
            self._refuse_what_cannot_move(folder)
            try:
                self._retried(lambda: os.rename(folder, folder))
            except PermissionError as exc:
                raise ItemInUseError(self._in_use(folder)) from exc

    # --- the two ends --------------------------------------------------------- #
    def undo(self) -> str | None:
        """Put every moved folder back. Returns what to tell the user when one could not
        be: exactly where it is."""
        moved, self._moved = self._moved, []
        failed = self._put_back(list(reversed(moved)))
        return self._not_put_back(failed) if failed else None

    def finish(self) -> None:
        """The records are updated: move the item's own folder, then clear everything."""
        try:
            if self._last is not None and _exists(self._last):
                self._deadline = max(self._deadline, time.monotonic() + RETRY_S / 2)
                self._gone(self._last)
        finally:
            for _original, holder, fd in self._moved:
                os.close(fd)
                _commit(holder)
            self._moved = []
            for parent in self._parents:
                clear_leftovers(parent)

    # --- one folder ----------------------------------------------------------- #
    def _refuse_what_cannot_move(self, folder: Path) -> None:
        if folder.is_symlink() or os.path.isjunction(folder) or os.path.ismount(folder):
            raise ItemInUseError(
                f"Could not delete {self._what}: {folder} is a link or a mounted drive, not "
                "a folder of its own. Nothing was deleted. Delete the folder it leads to, "
                "or remove the link, outside Detail."
            )
        blocked = _may_not_change(folder)
        if blocked is not None:
            owner = _owner(blocked)
            whose = f", which belongs to {owner}" if owner else ""
            ask = f"{owner} or an administrator" if owner else "an administrator"
            raise ItemInUseError(
                f"Could not delete {self._what}: your account may not change "
                f"{blocked}{whose}. Nothing was deleted. Ask {ask} to delete it, or to "
                "give you write access."
            )

    def _holder(self, folder: Path, state: str) -> Path:
        holder = folder.with_name(f"{state}{folder.name}-{secrets.token_hex(3)}")
        try:
            holder.mkdir()
        except OSError as exc:
            raise ItemInUseError(
                f"Could not delete {self._what}: Detail may not change the folder it is in "
                f"({folder.parent}): {exc.strerror}. Nothing was deleted."
            ) from exc
        return holder

    def _aside(self, folder: Path) -> tuple[Path, Path, int]:
        """Move ``folder`` where it can still be put back from."""
        self._refuse_what_cannot_move(folder)
        holder = self._holder(folder, REMOVING)
        fd = None
        try:
            fd = os.open(holder / _LOCK_FILENAME, os.O_RDWR | os.O_CREAT, 0o644)
            while not atomic.try_lock(fd):  # another delete is asking whose it is
                # Or a drive that gives no locks, which never ends (Windows says the same
                # of both). Without the lock another delete could clear what this one may
                # still put back.
                if time.monotonic() >= self._deadline:
                    raise ItemInUseError(
                        f"Could not delete {self._what}: the drive it is on "
                        f"({folder.parent}) did not let Detail lock a file. Nothing was "
                        "deleted. Try again, or delete it from another computer."
                    )
                time.sleep(_RETRY_DELAY_S)
            self._move(folder, holder)
        except BaseException:
            if fd is not None:
                os.close(fd)
            shutil.rmtree(holder, ignore_errors=True)
            raise
        return folder, holder, fd

    def _gone(self, folder: Path) -> None:
        """Move ``folder`` for good: this one rename is the delete."""
        self._refuse_what_cannot_move(folder)
        holder = self._holder(folder, REMOVED)
        try:
            self._move(folder, holder)
        except BaseException:
            with contextlib.suppress(OSError):
                holder.rmdir()
            raise

    def _move(self, folder: Path, holder: Path) -> None:
        try:
            self._retried(lambda: os.rename(folder, holder / folder.name))
        except PermissionError as exc:
            raise ItemInUseError(self._in_use(folder)) from exc

    def _retried(self, operation) -> None:
        while True:
            try:
                return operation()
            except PermissionError:
                if time.monotonic() >= self._deadline:
                    raise
                time.sleep(_RETRY_DELAY_S)

    def _put_back(self, moved: list[tuple[Path, Path, int]]) -> list[tuple[Path, Path]]:
        failed = []
        until = time.monotonic() + RETRY_S
        for original, holder, fd in moved:
            self._deadline, before = until, self._deadline
            try:
                self._retried(lambda: os.rename(holder / original.name, original))
            except OSError as exc:
                _log.warning("could not put %s back: %s", original, exc)
                failed.append((original, holder / original.name))
                os.close(fd)
                continue
            finally:
                self._deadline = before
            os.close(fd)
            shutil.rmtree(holder, ignore_errors=True)
        return failed

    def _adopt_leftovers(self, folder: Path) -> None:
        """Commit what an earlier delete of this same folder moved aside and, cut off,
        never cleared. One whose lock is held is another delete's, still at work."""
        self._parents.add(folder.parent)
        for holder in _holders(folder.parent, REMOVING, folder.name):
            if _abandoned(holder):
                _commit(holder)

    # --- the words ------------------------------------------------------------ #
    def _in_use(self, folder: Path) -> str:
        name = _open_file(folder)
        if name is not None:
            return (
                f"Could not delete {self._what}: a file in it is open in another window or "
                f"program ({name}). Nothing was deleted. Close it and try again."
            )
        # The same refusal means either, and the search may have run out of time.
        return (
            f"Could not delete {self._what}: a file in it is open in another window or "
            f"program, or your account may not change its folder ({folder}). Nothing was "
            "deleted. Close what is using it, or check the folder's permissions, and try "
            "again."
        )

    def _not_put_back(self, failed: list[tuple[Path, Path]]) -> str:
        where = "; ".join(f"{original} is now at {at}" for original, at in failed)
        return (
            f"Could not delete {self._what}, and part of it could not be put back: "
            f"{where}. Its files are still there. Close what is using them, then delete "
            "it again, or move the folder back by hand."
        )


@contextlib.contextmanager
def removing(what: str) -> Iterator[Removal]:
    """Delete one item: name its folders and update its records in the block.

    ``what`` is the item in the user's words (``"run run_003"``), for the message.

    Leaving the block clears the folders. An exception puts back what was moved and goes on.

    Raises:
        ItemInUseError: a file is open, the folder may not be changed, or it is a link. The
            message says what, and what became of the item.
    """
    removal = Removal(what)
    try:
        yield removal
    except BaseException as exc:
        moved_wrong = removal.undo()
        if moved_wrong:
            raise ItemInUseError(moved_wrong) from exc
        raise
    try:
        removal.finish()
    except ItemInUseError as exc:
        if not removal.made_changes:
            raise
        # A moment ago the item's own folder agreed to go. The records no longer name the
        # outputs, so those are not put back; the item stays listed and can be deleted.
        raise ItemInUseError(
            f"Deleted what {what} had made, but not {what} itself: a file in it was opened "
            "meanwhile in another window or program. Close it and delete it again."
        ) from exc


def remove_folder(folder: Path | str, what: str) -> None:
    """Delete an item that is one folder and in no other record. Does nothing when it is
    not there. Raises as :func:`removing`."""
    with removing(what) as removal:
        removal.own_folder(Path(folder))


def clear_leftovers(parent: Path) -> None:
    """Clear the folders of finished deletes in ``parent``: this one's, and any an earlier
    one could not clear because a file was held (a virus scanner, an indexer). Never one
    that may still be put back. A folder that stays is tried again by the next delete.
    """
    for holder in _holders(parent, REMOVED):
        shutil.rmtree(holder, ignore_errors=True)
        if holder.exists():
            _log.warning(
                "deleted, but its files still take up space: %s could not be cleared. The "
                "next delete in this folder tries again; if it stays, delete it by hand",
                holder,
            )


def _may_not_change(folder: Path) -> Path | None:
    """The folder whose permissions keep this account from moving ``folder``: itself, or
    the one it is in. ``None`` when nothing does, and on Windows, where only trying tells.
    """
    if os.name == "nt":
        return None
    parent = folder.parent
    for each in (parent, folder):
        if not os.access(each, os.W_OK | os.X_OK):
            return each
    # A shared folder with the sticky bit: only an owner may move what is in it.
    held = parent.stat()
    if held.st_mode & stat.S_ISVTX:
        if os.geteuid() not in (0, held.st_uid, folder.stat().st_uid):
            return folder
    return None


def _owner(folder: Path) -> str | None:
    with contextlib.suppress(OSError, KeyError, NotImplementedError):
        return folder.owner()
    return None


def _exists(folder: Path) -> bool:
    return os.path.lexists(folder)


def _holders(parent: Path, state: str, name: str | None = None) -> list[Path]:
    return [
        path
        for path in dirscan.child_dirs(parent)
        if path.name.startswith(state)
        and (name is None or path.name[len(state) :].rpartition("-")[0] == name)
    ]


def _commit(holder: Path) -> None:
    """Mark a holder as one that may be cleared: the one step from *may be put back* to
    *gone*. Should even that rename be refused, the holder stays and only costs space.
    """
    gone = holder.with_name(REMOVED + holder.name[len(REMOVING) :])
    with contextlib.suppress(OSError):
        atomic.retry_on_lock(lambda: os.rename(holder, gone), path=holder)


def _abandoned(holder: Path) -> bool:
    """Whether the delete that made ``holder`` is gone. A holder with no lock file is one
    being made this instant, and has nothing in it."""
    try:
        fd = os.open(holder / _LOCK_FILENAME, os.O_RDWR)
    except OSError:
        return False
    try:
        return atomic.try_lock(fd)
    finally:
        os.close(fd)


def _open_file(folder: Path) -> str | None:
    """The name of the file that kept ``folder`` from moving, when it is found quickly.
    Renaming a file to its own name changes nothing, and Windows refuses it while the file
    is open."""
    until = time.monotonic() + _NAME_SEARCH_S
    for path, _dirs, names in os.walk(folder):
        for name in names:
            if time.monotonic() > until:
                return None
            file = os.path.join(path, name)
            try:
                os.rename(file, file)
            except PermissionError:
                return Path(file).relative_to(folder).as_posix()
            except OSError:
                continue
    return None
