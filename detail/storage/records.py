"""The record doorway's storage face (``DESIGN_PLAN.md`` §2 *Stored formats*).

Storage, pipeline and API code read and write every YAML and JSON record through here.
The doorway itself is ``core/records.py``; this module re-exports it and adds what needs
the storage layer: a cached read, and dropping a file's cache entry after every write.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from detail.core import records as _core
from detail.core.errors import UnreadableFileError
from detail.core.records import check_body
from detail.core.records import check_entry
from detail.core.records import display_path
from detail.core.records import newer_sentence
from detail.core.records import parse_record
from detail.core.records import record_number
from detail.core.records import record_text
from detail.core.records import temporary_path
from detail.core.records import temporary_writer
from detail.storage import read_cache

__all__ = [
    "check_body",
    "check_entry",
    "create_record_exclusive",
    "create_record_whole",
    "display_path",
    "newer_sentence",
    "parse_record",
    "read_record",
    "record_number",
    "record_text",
    "save_record",
    "temporary_path",
    "temporary_writer",
    "update_record",
    "write_record",
]


def read_record(
    path: Path | str, format: str, *, cached: bool = False, empty_ok: bool = False
) -> dict:
    """Read the record at ``path`` as ``format`` (``core.records.read_record``).

    Args:
        cached: Memoize on the file's mtime and size, for a record a page build reads
            again and again. The caller gets its own copy. An error is never cached.

    Raises:
        FileNotFoundError: no file at ``path``.
        StoredFormatError: the file is damaged, or a newer or pre-release Detail made it.
    """
    path = Path(path)
    if not cached:
        return _core.read_record(path, format, empty_ok=empty_ok)
    return read_cache.cached_document(
        path, lambda: _core.read_record(path, format, empty_ok=empty_ok)
    )


def write_record(
    path: Path | str,
    format: str,
    body: Mapping,
    *,
    number: int | None = None,
    permissions: int | None = None,
) -> None:
    """Write ``body`` to ``path`` as ``format`` (``core.records.write_record``)."""
    path = Path(path)
    _core.write_record(path, format, body, number=number, permissions=permissions)
    read_cache.forget_document(path)


def create_record_exclusive(path: Path | str, format: str, body: Mapping) -> None:
    """Create the record at ``path`` only if no file is there
    (``core.records.create_record_exclusive``)."""
    path = Path(path)
    _core.create_record_exclusive(path, format, body)
    read_cache.forget_document(path)


def create_record_whole(path: Path | str, format: str, body: Mapping) -> None:
    """Create the record at ``path`` only if no file is there, never part-written
    (``core.records.create_record_whole``)."""
    path = Path(path)
    _core.create_record_whole(path, format, body)
    read_cache.forget_document(path)


def update_record(
    path: Path | str,
    format: str,
    change: Callable[[dict], Any],
    *,
    empty_ok: bool = False,
    number: int | None = None,
) -> dict:
    """Read, change and write back the record at ``path``, keeping what this Detail does
    not know (``core.records.update_record``). The caller holds the file's lock."""
    path = Path(path)
    written = _core.update_record(
        path, format, change, empty_ok=empty_ok, number=number
    )
    read_cache.forget_document(path)
    return written


def save_record(path: Path | str, format: str, body: Mapping) -> None:
    """Write ``body`` to ``path``: a new file as :func:`write_record` does, an existing one
    as a rewrite that keeps the file's number (:func:`update_record`).

    This is what a store's ``write_<record>(folder, record)`` calls. Such a function is
    used both to create a record and to write back one that was read and changed (a
    status, a new run entry), and the second is a read-modify-write: it must not stamp a
    newer number on a file an older Detail started, and it must not fail because the file
    holds a member this Detail does not know. A record that cannot be parsed at all is
    replaced.

    Raises:
        NewerFormatError: the existing file's number is above the one this Detail reads.
    """
    path = Path(path)
    if path.is_file():
        try:
            update_record(path, format, lambda _held: dict(body))
            return
        except UnreadableFileError:
            pass
    write_record(path, format, body)
