"""Directory listing that costs one enumeration plus one probe per child.

Every ``discover_*`` in this package asks the same question — *which child directories of
``root`` hold ``<filename>``* — and nine of them spelled it the same way::

    p.name for p in root.iterdir() if p.is_dir() and (p / FILENAME).is_file()

``Path.iterdir`` yields bare paths, so ``is_dir()`` is a fresh ``stat`` per child on top of
the ``is_file()`` probe: **2N + 1** round trips where N + 1 will do. ``os.scandir`` answers
``is_dir`` out of the enumeration itself (Windows carries the attribute in the directory
entry; POSIX uses ``d_type``), and the probe alone already implies it — a plain file cannot
contain ``p / FILENAME``.

Locally the difference is invisible: a warm ``stat`` takes microseconds. On an SMB
share a ``stat`` takes milliseconds, so a listing of a large experiment takes over a
second, and Home built one per experiment on the UI thread until Windows painted the
window "not responding".

Halving the round trips does not make the listing free and is **not** a substitute for
keeping it off the UI thread — Home does both. What it buys is that every listing in the
app gets cheaper, including the ones that legitimately run there.
"""

import logging
import os
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar

import yaml

from detail.core.errors import StoredFormatError
from detail.core.ids import sorted_by_id

_log = logging.getLogger(__name__)

T = TypeVar("T")

#: What reading a record that exists but is broken raises (see :func:`read_each`).
UNREADABLE_RECORD_ERRORS = (FileNotFoundError, ValueError, yaml.YAMLError)

#: What a listing that **reports** what it left out may also leave out: a file this user may
#: not read (a shared drive). A listing that cannot say so must not hide it, so a bare
#: :func:`read_each` still raises it.
REPORTED_RECORD_ERRORS = UNREADABLE_RECORD_ERRORS + (PermissionError,)


@dataclass(frozen=True)
class UnreadableEntry:
    """One item a listing could not read, kept so the surface can show it rather than drop it.

    ``kind`` names the item as ``storage/notes.py:KINDS`` does (``"recording"``, ``"run"``, ...;
    ``"experiment"`` for one whose ``config.yaml`` cannot be read). ``path`` is the refused file,
    relative POSIX from the experiment root (from the experiment folder itself for an
    ``"experiment"``). ``reason`` is the message the read raised, which names the file and,
    for a syntax error, the line; ``detail`` is its first line, for a row or a card.
    """

    kind: str
    id: str
    path: str
    reason: str
    detail: str


@dataclass(frozen=True)
class Listing(Generic[T]):
    """What a listing read, and what it could not.

    **Deliberately not iterable.** A surface that lists items has to decide what to show for
    the ones it could not read, and a listing it could loop over would let it skip that
    decision without a word: the table, the rail and every picker went empty, or the whole
    experiment failed to open, because one ``recording.yaml`` could not be read (#152).
    """

    items: tuple[T, ...]
    unreadable: tuple[UnreadableEntry, ...]


def unreadable_entry(
    kind: str, item_id: str, path: str, exc: BaseException
) -> UnreadableEntry:
    """What ``exc``, raised reading ``item_id``, says on a row or card (see `UnreadableEntry`).

    An OS error that names its file is worded file first: ``str()`` puts the path last, quoted
    (on Windows with every backslash doubled), so cutting the message at the file kept only
    ``recordings'`` and lost why (#157).
    """
    if isinstance(exc, OSError) and exc.filename:
        reason = f"{exc.filename} cannot be read: {exc.strerror or type(exc).__name__}"
    elif isinstance(exc, StoredFormatError):
        # The sentence is the reason; which file, and what in it, is the detail.
        return UnreadableEntry(
            kind=kind,
            id=str(item_id),
            path=path,
            reason=exc.reason,
            detail=exc.detail or _detail(exc.reason, path),
        )
    else:
        reason = str(exc) or type(exc).__name__
    return UnreadableEntry(
        kind=kind,
        id=str(item_id),
        path=path,
        reason=reason,
        detail=_detail(reason, path),
    )


def _detail(reason: str, path: str) -> str:
    """The reason's first line, naming the file by ``path`` rather than by the absolute path
    the message carries: a row has room for ``recordings/rec_a/recording.yaml is not valid
    YAML (line 2, column 1): ...``, not for the folder it lives in.

    The message spells the path the way the OS does, so on Windows with backslashes: it is
    looked for in either spelling, and the row names it in ``path``'s POSIX one. Only the
    file itself matches: whole names, so not inside a folder's name (a workspace under
    ``old_recordings/``), and the end of the path, so not a parent folder of the same name (a
    workspace under ``recordings/``) (#157).
    """
    first = reason.splitlines()[0]
    if not path:
        return first
    for spelled in dict.fromkeys((path, path.replace("/", "\\"))):
        found = re.search(rf"(?:^|(?<=[/\\])){re.escape(spelled)}(?![/\\])", first)
        if found:
            return path + first[found.end() :]
    return f"{path}: {first}"


def _entries(root: Path | str) -> list[os.DirEntry]:
    """One enumeration of ``root``, or ``[]`` if it is absent or not a directory.

    Absent is not an error: every caller here is scanning a section directory that only
    exists once something has been written into it.
    """
    try:
        with os.scandir(os.fspath(root)) as scan:
            return list(scan)
    except (FileNotFoundError, NotADirectoryError):
        return []


def child_dirs(root: Path | str) -> list[Path]:
    """Subdirectories of ``root``, lexicographic, one level deep.

    For callers that want the directories themselves rather than the ones holding a
    record — an id allocator counting *claimed* directories, say.
    """
    return sorted(Path(e.path) for e in _entries(root) if e.is_dir())


def dirs_containing(root: Path | str, filename: str) -> list[Path]:
    """Child directories of ``root`` that hold ``filename``, lexicographic.

    The ``is_dir`` half is free (it comes out of the enumeration) and the probe is the
    only per-child syscall, so this is N + 1 round trips for N children.
    """
    return sorted(
        Path(e.path)
        for e in _entries(root)
        if os.path.isfile(os.path.join(e.path, filename))
    )


def discover_ids(root: Path | str, filename: str) -> list[str]:
    """Ids of ``root``'s child directories that hold ``filename``, in **id** order.

    The ``discover_*`` idiom: ``sorted_by_id`` rather than lexicographic, because these are
    generated ``<stem>_<n>`` ids and text order breaks at the zero-pad boundary
    (``detail.core.ids``).
    """
    return sorted_by_id(p.name for p in dirs_containing(root, filename))


def read_each(
    ids: Iterable[T],
    read: Callable[[T], object],
    *,
    skipped: list[UnreadableEntry] | None = None,
    kind: str = "",
    path_of: Callable[[T], str] | None = None,
) -> list[dict]:
    """``read(id)`` for each id, leaving out any record that cannot be parsed.

    ``skipped``, when given, receives an :class:`UnreadableEntry` for each record left out
    (``kind`` and ``path_of(id)`` fill it in), and a permission error is then left out too
    (:data:`REPORTED_RECORD_ERRORS`): the caller can say so, so it is not hidden.

    A listing is a *view*: one record it cannot parse costs that row, never the rest.
    ``api/active.py::_safe`` makes the same trade one level up and says why — a view that
    vanishes because one of its sources is sick tells the reader less than a view with a
    row missing. Before this seam each listing read its records bare, so a single
    zero-filled ``distill.yaml`` (left by a power loss mid-write) made the Models and
    Datasets pages impossible to open, with no way back to the record from inside the app.

    The catch holds the read and nothing else, and names only what a record that *is there*
    but is broken raises: a torn or zero-filled file is a ``yaml.YAMLError`` or a
    ``ValueError`` (``JSONDecodeError`` and ``UnicodeDecodeError`` are both), and a record
    deleted between the scan and the read is ``FileNotFoundError``. An empty file parses to
    ``None`` rather than raising, so a record that is not a mapping is left out too. A
    permission error still raises. Each skip is logged with the id, at INFO: every surface
    lists an item it cannot read on its own line (``DESIGN_PLAN.md`` §15 *Unreadable
    items*), and with nothing configuring logging a warning is printed to stderr too, which
    said the reason a second time above that line.

    A lookup of one record by id is not a listing and keeps raising: the caller asked for
    that record, and an absent answer would be a wrong one.
    """
    errors = UNREADABLE_RECORD_ERRORS if skipped is None else REPORTED_RECORD_ERRORS
    path = path_of or (lambda _record_id: "")
    records = []
    for record_id in ids:
        try:
            record = read(record_id)
        except errors as exc:
            _log.info("skipping unreadable record %s: %s", record_id, exc)
            if skipped is not None:
                skipped.append(unreadable_entry(kind, record_id, path(record_id), exc))
            continue
        if not isinstance(record, dict):
            _log.info("skipping record %s: not a mapping", record_id)
            if skipped is not None:
                skipped.append(
                    unreadable_entry(
                        kind, record_id, path(record_id), ValueError("not a mapping")
                    )
                )
            continue
        records.append(record)
    return records


def list_each(
    ids: Iterable[str],
    read: Callable[[str], T],
    *,
    kind: str,
    path_of: Callable[[str], str],
) -> Listing[T]:
    """``read(id)`` for each id, as a :class:`Listing`: what was read, and what was not.

    The seam for a surface that lists items: one that cannot be read costs its own row, and
    the row is still there to show (`UnreadableEntry`). Unlike :func:`read_each` the item need
    not be a mapping — ``read`` may build an object (a ``Recording``) whose constructor reads
    its file. The catch holds the read and nothing else, and a permission error is left out
    with the rest, because the listing reports it. The skip is logged at INFO, as
    :func:`read_each` says why.
    """
    items: list[T] = []
    unreadable: list[UnreadableEntry] = []
    for item_id in ids:
        try:
            item = read(item_id)
        except REPORTED_RECORD_ERRORS as exc:
            _log.info("listing %s %s as unreadable: %s", kind, item_id, exc)
            unreadable.append(unreadable_entry(kind, item_id, path_of(item_id), exc))
            continue
        items.append(item)
    return Listing(items=tuple(items), unreadable=tuple(unreadable))
