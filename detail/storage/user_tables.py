"""Whole-file writes of a CSV table that several windows or processes read and edit.

A user table (the experiment's recordings table, ``metadata.csv``) is rewritten whole on
every edit, while another window, a CLI command or a starting stage may be reading it, or
editing it too. Two things go wrong with a plain ``open(path, "w")`` (#149):

- **a reader sees it half-written.** ``"w"`` empties the file before the first row is
  written, so a concurrent reader counts no rows or some of them, and a crash mid-write
  leaves the table truncated. :func:`write_table` writes a sibling temporary file and moves
  it into place with ``core.atomic.replace``, so a reader sees the old table or the new one.
- **two writers lose a change.** Each reads the table, changes it and writes it back; the
  second write drops the first one's change. An atomic write does nothing for that: each
  read-modify-write runs inside :func:`editing`, which holds ``<table>.lock``.

The lock is not re-entrant: a function that holds it must not call another that takes it.
Readers take no lock; the atomic move is what keeps them whole.
"""

import contextlib
import csv
import os
import secrets
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

from detail.core import atomic


def lock_path(path: Path | str) -> Path:
    """The sibling lock file that serializes edits of the table at ``path``."""
    path = Path(path)
    return path.with_name(path.name + ".lock")


@contextlib.contextmanager
def editing(path: Path | str) -> Iterator[None]:
    """Hold the table's edit lock for one read-modify-write."""
    with atomic.file_lock(lock_path(path)):
        yield


def write_table(
    path: Path | str, header: Sequence[str], rows: Iterable[Sequence[object]]
) -> None:
    """Write ``header`` then ``rows`` to ``path`` as UTF-8 CSV, replacing it atomically.

    The rows go to a sibling ``<name>.<pid>.<8 hex>.tmp`` first; the name is unique so two
    writers never share one. A write that fails removes its temporary file.
    """
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
        atomic.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
