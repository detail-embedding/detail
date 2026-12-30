"""Machine-local directory aliases in ``storage.yaml`` — the Tenet 6 escape hatch (Section 2).

An experiment file may hold no machine path. When one has to refer to a directory *outside* the
experiment, it stores ``{root: <alias>, rel: <path>}`` and the alias resolves here, against
``~/.config/detail/storage.yaml``. Moving a whole library is then one re-point of the alias, and
the experiment tar stays portable.

Two kinds of thing need this, under two keys:

- ``video_roots`` — reference-in-place recordings (§2), the original caller. ``video_roots.py``
  keeps its own named API over this core; every existing caller and the ``video-root`` CLI
  command are unchanged.
- ``export_roots`` — where a durable export run was told to write (#354). An export's destination
  is chosen by the user and lives outside the experiment, so the job and the run record carry an
  alias; putting the absolute path in either would land it in ``params.csv`` via
  ``runners.job_params`` and make ``detail experiment export`` refuse the experiment for good.

Generalised from ``video_roots`` on its second use rather than its third, because that module's
own docstring calls itself *"the local-only first step of the planned ``StorageLocation``
abstraction"* and its aliases *"an internal detail — the user picks a video, not a location"*.
"""

import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from detail.core import atomic
from detail.storage import locations
from detail.storage import records

_LOCK_ATTEMPTS = 500
_LOCK_RETRY_S = 0.01
_LOCK_STALE_S = 30.0  # a holder this old was killed; take the lock over


class MissingRootError(RuntimeError):
    """A referenced alias is not registered on this machine."""


def list_roots(key: str) -> dict[str, Path]:
    """Every registered alias -> absolute directory, under one ``storage.yaml`` key."""
    roots = locations.read_storage().get(key) or {}
    return {alias: Path(p).expanduser() for alias, p in roots.items()}


def root(key: str, alias: str) -> Path | None:
    """The directory an alias resolves to, or ``None`` if it isn't registered."""
    found = (locations.read_storage().get(key) or {}).get(alias)
    return None if found is None else Path(found).expanduser()


def register_root(key: str, alias: str, path: Path | str) -> None:
    """Register (or re-point) ``alias`` to ``path``, merged into storage.yaml atomically.

    Raises if the alias is empty or the path is not an existing directory — a typo or an
    unmounted drive should fail loudly at registration, not silently at run time.

    **Safe against concurrent registrations.** Importing a batch of videos runs the parts in
    parallel worker *processes*, each registering its folder, so this read-modify-write is
    contended. It is one :func:`_editing` step.

    **This re-points an alias that is in use.** That is what a user who typed the alias asked
    for (``video-root set``). A caller that means "this name, if nothing here uses it" wants
    :func:`register_root_if_free`.
    """
    if not alias:
        raise ValueError("root alias must be non-empty")
    resolved = _existing_directory(path)
    with _editing(key) as registered:
        registered[alias] = resolved.as_posix()


def register_root_if_free(key: str, alias: str, path: Path | str) -> bool:
    """Register ``alias`` to ``path`` unless this machine uses the alias for another folder.

    Returns whether ``alias`` now resolves to ``path``: it was free and is registered, or it
    already pointed there. ``False`` leaves the registry as it was, and the caller gives the
    folder a name of its own (:func:`resolve_or_register`).

    For a caller that found the alias free in an earlier look and comes back to take it: the
    Locate that registers a part's own root, and an experiment import that registers the
    roots it found after a search that can take minutes. Whether the alias is free is asked
    again here, in the step that takes it, because ``register_root`` after that earlier look
    would re-point an alias another process registered in between, and every recording on
    this machine that uses it would resolve into the wrong folder.

    Raises as ``register_root`` does for an empty alias or a path that is not a directory.
    """
    if not alias:
        raise ValueError("root alias must be non-empty")
    resolved = _existing_directory(path)
    with _editing(key) as registered:
        held = registered.get(alias)
        if held is None:
            registered[alias] = resolved.as_posix()
            return True
        return Path(held).expanduser().resolve() == resolved


def _existing_directory(path: Path | str) -> Path:
    """``path`` resolved; a root is registered only for a directory that is there."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_dir():
        raise NotADirectoryError(f"root {resolved} is not an existing directory")
    return resolved


def resolve_ref(key: str, ref: dict, *, hint: str = "") -> Path:
    """Resolve a ``{root, rel}`` reference to an absolute path.

    Raises :class:`MissingRootError` when the alias isn't registered, carrying ``hint`` — the
    caller knows what the user should do about it and this module does not.  Does not check that
    the path exists; that is the caller's presence check.
    """
    alias = ref.get("root")
    rel = ref.get("rel")
    if not alias or rel is None:
        raise ValueError(f"invalid reference {ref!r}")
    found = root(key, alias)
    if found is None:
        raise MissingRootError(
            f"root {alias!r} is not registered on this machine"
            + (f"; {hint}" if hint else "")
        )
    return found / rel


def resolve_or_register(key: str, path: Path | str) -> str:
    """An alias whose directory contains ``path``, auto-registering it if none does.

    Reuses the **deepest** existing root that already holds it (things from one tree then share
    a location); otherwise registers the directory itself under an auto alias. The alias is an
    internal detail — the user picks a folder, not a location — which keeps the ``{root, rel}``
    model without any location UI.

    ``path`` is used as-is when it is a directory and its parent otherwise, so a caller can hand
    over either an export destination or a file inside one.

    **A folder nobody has registered is looked up again under the lock, from disk, before it is
    registered** (:func:`_editing`). Reading the registry and then registering leaves a window
    between them: the parallel import workers ``register_root`` describes all resolve the same
    folder at once, so each can read a registry without it and register its own alias. Every
    write survives — ``_auto_alias`` suffixes the loser rather than overwriting it — and the
    folder ends up with ``videos``, ``videos_2``, ``videos_3``. That is worse than a lost write,
    because the alias is what a ``{root, rel}`` reference stores and what a remote backend
    stages under: two recordings of the same file under two aliases upload it twice.

    The first look-up is the cached one, without the lock: a folder that has an alias is the
    common case, and it costs a ``stat``. Only its *miss* needs confirming, and only against
    what that look did not see: it resolved every root it was shown and none held the path, so
    the look under the lock resolves the roots added or re-pointed since, usually none. Every
    other registration on this machine waits while the lock is held, and gives up after a few
    seconds. Resolving a root is a call to the filesystem: a registry of thousands, or one
    root on a share that does not answer, would be paid for there by every waiting import.
    """
    resolved = Path(path).expanduser().resolve()
    looked = list_roots(key)
    alias = _deepest_root_holding(resolved, looked)
    if alias is not None:
        return alias
    folder = _existing_directory(resolved if resolved.is_dir() else resolved.parent)
    with _editing(key) as registered:
        on_disk = {name: Path(p).expanduser() for name, p in registered.items()}
        since = {name: p for name, p in on_disk.items() if looked.get(name) != p}
        alias = _deepest_root_holding(resolved, since)
        if alias is None:
            alias = _auto_alias(registered, folder)
            registered[alias] = folder.as_posix()
    return alias


def _deepest_root_holding(path: Path, registered: dict[str, Path]) -> str | None:
    """The alias of the deepest registered root that contains ``path``, or ``None``."""
    containing = [
        (alias, found) for alias, found in registered.items() if _is_within(path, found)
    ]
    if not containing:
        return None
    return max(containing, key=lambda ar: len(ar[1].resolve().parts))[0]


def _is_within(path: Path, within: Path) -> bool:
    try:
        path.resolve().relative_to(within.expanduser().resolve())
        return True
    except (ValueError, OSError):
        return False


def _auto_alias(existing: dict[str, str], folder: Path) -> str:
    """A stable, human-ish alias for an auto-registered folder (its name, deduped).

    Takes the registry rather than reading it: the caller holds the lock and has already read
    the registry it is about to write, and a second read here would be the stale one.
    """
    base = folder.name or "roots"
    if base not in existing:
        return base
    i = 2
    while f"{base}_{i}" in existing:
        i += 1
    return f"{base}_{i}"


@contextmanager
def _editing(key: str) -> Iterator[dict[str, str]]:
    """One edit of the aliases under ``key``: the lock, what is on disk now, and the write.

    **The one writer of storage.yaml.** Yields alias -> stored path as the file holds it at
    this moment. What the block adds or changes is written when it ends; a block that changes
    nothing, or raises, writes nothing.

    **What an edit decides from the registry, it decides in here.** Whether a folder has an
    alias, and whether an alias is free, are true only while the lock is held. A caller that
    looked first (through the cached reader, or minutes ago) and then registered was acting
    on a registry another process may have changed since: parallel import workers each gave
    one folder an alias of its own (``videos``, ``videos_2``, ``videos_3``), and an alias
    found free was re-pointed after another process had taken it. An earlier look may save
    taking the lock when it finds what it wants; it never decides what is written.

    The read is the uncached one (``locations.read_storage_fresh``): a cached copy that
    missed another process's write would be written back over it.
    """
    with _exclusive():
        data = locations.read_storage_fresh()
        registered = dict(data.get(key) or {})
        before = dict(registered)
        yield registered
        if registered != before:
            data[key] = registered
            _write(data)


@contextmanager
def _exclusive():
    """Hold an exclusive claim on storage.yaml across a read-modify-write.

    Retrying the merge is not enough on its own: two writers can both read, both write, and the
    second's verify still passes — the loser's alias is simply gone. The entry survives in the
    record's ``{root, rel}`` but resolves to nothing.

    ``O_CREAT | O_EXCL`` is the lock (atomic on POSIX and Windows alike). A lock left behind by a
    killed process is taken over once it is clearly stale, so a crash mid-write can't wedge every
    future one.
    """
    locations.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    lock = locations.CONFIG_DIR / (locations.STORAGE_PATH.name + ".lock")
    fd = None
    for _ in range(_LOCK_ATTEMPTS):
        try:
            # On Windows a name the last holder unlinked while another process had it
            # open stays delete-pending, and creating it fails with PermissionError, not
            # FileExistsError: the shared retry waits that out (#257's class).
            fd = atomic.retry_on_lock(
                lambda: os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY), path=lock
            )
            break
        except FileExistsError:
            if _stale(lock):
                lock.unlink(missing_ok=True)
                continue
            time.sleep(_LOCK_RETRY_S)
    if fd is None:
        raise RuntimeError(
            f"could not lock {locations.STORAGE_PATH} — another process has held it for "
            f"more than {_LOCK_ATTEMPTS * _LOCK_RETRY_S:.0f}s"
        )
    try:
        yield
    finally:
        os.close(fd)
        lock.unlink(missing_ok=True)


def _stale(lock: Path) -> bool:
    """Whether a lock file is old enough that its holder is presumed dead."""
    try:
        return time.time() - lock.stat().st_mtime > _LOCK_STALE_S
    except (FileNotFoundError, PermissionError):
        # Released while we looked — just retry normally. Windows answers a stat of a name
        # left delete-pending with PermissionError; a folder that really refuses is
        # reported by the next create (#257's class).
        return False


def _write(data: dict) -> None:
    """Write what ``_editing`` read and its block changed, through the record doorway: a rewrite
    that keeps the file's number, under a temp name of this writer's own (parallel workers
    write this file at once, and on a shared temp name the second replace finds the first
    has already moved it: ``FileNotFoundError`` mid-import)."""
    records.save_record(locations.STORAGE_PATH, "machine_storage", data)
