"""Count the filesystem round trips a piece of code makes — under one root, on every thread.

**The class.** A read-cost guard patches ``os.stat`` / ``io.open`` / ``os.scandir`` for the whole
process, because the code it measures may read from a worker thread and moving a read off the UI
thread does not make it free. Counted process-wide, though, the guard also counts every *other*
thread doing I/O — and a GUI test can leave one behind: a page opened on a run that is still
"running" keeps a progress poller reading that run's records every 0.25 s until the run ends,
which a fixture's fake run never does. ``test_page_read_cost`` measured those strays as the page
under test getting more expensive — 2.05 round trips per recording against a floor of 2.0 — in 5
of 86 full runs, only when ``--dist loadfile`` put ``test_run_detail.py`` earlier on the same
worker. Three copies of the counter existed (``test_page_read_cost``, ``test_read_cache``,
``test_dirscan``), all process-wide.

**The rule.** Count by *where* a call reads, not by which thread makes it: only paths under the
root the measured code was given. A stray from another test reads its own ``tmp_path``, which
is never under this one's. A call made on a file descriptor names no path and is not counted;
none of the measured seams use one.

**A second way to count nothing: a file check that never reaches ``os.stat``.** On Windows
Python 3.12 and later answer ``os.path.isfile`` / ``isdir`` / ``exists`` (and so the
``pathlib`` predicates) in C, without calling ``os.stat``. A counter that patches ``os.stat``
alone saw none of them there, so every read-cost guard passed on Windows whatever the code
did; only the tests that check the counter failed. :func:`patched_stats` patches those
functions too, wherever they are built in. Count or watch file checks through it, never with
a bare ``patch("os.stat")``.

**The same thing for the other two kinds, on every platform.** A patch replaces one name, and
each kind of call has more than one:

- ``open`` is one function under two names. ``Path.open`` and ``Path.read_text`` look up
  ``io.open``; a bare ``open(path)`` looks up the built-in. With ``io.open`` alone patched, no
  bare ``open`` was counted anywhere: ``atomic.open_text``, ``np.load``, every
  ``with open(path) as f``.
- ``Path.iterdir`` lists through ``os.listdir`` on Python 3.12 and through ``os.scandir`` from
  3.13. With ``os.scandir`` alone patched, a listing was counted or not by the Python that ran
  the test, and CI runs 3.12.

So each kind patches every name it has (``_FUNCTIONS``), and ``tests/test_round_trips.py``
holds one count for each spelling. Two things a patch of names cannot reach, so a guard must
not rest on them: a function a module took a copy of when it was imported (``Path.glob`` on
Python 3.13 holds ``os.scandir`` that way), and ``os.lstat``, which is not patched, so
``os.path.lexists`` and ``islink`` are counted only where they are built in.
"""

from __future__ import annotations

import builtins
import collections
import contextlib
import functools
import io
import os
import types
from collections.abc import Callable
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

KINDS = ("stat", "open", "scandir")

_PATH_CHECKS = ("isfile", "isdir", "exists", "lexists", "islink", "isjunction")


def _stat_functions() -> dict[str, Callable]:
    """Every function that asks the filesystem about one path, by its patch target.

    A check written in Python calls ``os.stat`` or ``os.lstat`` itself, so patching it as
    well would count it twice; only a built-in one is added.
    """
    functions = {"os.stat": os.stat}
    for name in _PATH_CHECKS:
        check = getattr(os.path, name, None)
        if isinstance(check, types.BuiltinFunctionType):
            functions[f"os.path.{name}"] = check
    return functions


def _open_functions() -> dict[str, Callable]:
    """``open`` under both of its names: a patch replaces a name, not the function."""
    return {"io.open": io.open, "builtins.open": builtins.open}


def _listing_functions() -> dict[str, Callable]:
    """Both ways to list a folder: which one ``Path.iterdir`` uses depends on the Python."""
    return {"os.scandir": os.scandir, "os.listdir": os.listdir}


#: Every name each kind of call is reached through, by its patch target.
_FUNCTIONS = {
    "stat": _stat_functions,
    "open": _open_functions,
    "scandir": _listing_functions,
}


@contextlib.contextmanager
def _patched(kind: str, spy: Callable[[Callable], Callable]) -> Iterator[None]:
    with contextlib.ExitStack() as stack:
        for target, function in _FUNCTIONS[kind]().items():
            stack.enter_context(patch(target, side_effect=spy(function)))
        yield


@contextlib.contextmanager
def patched_stats(spy: Callable[[Callable], Callable]) -> Iterator[None]:
    """Replace each function that stats a path by ``spy(function)`` while the block runs."""
    with _patched("stat", spy):
        yield


def _roots(root: Path) -> tuple[str, ...]:
    # Both spellings: macOS's tmp_path is a /var symlink into /private/var, and the code under
    # test may hold either form. ``normcase``: on Windows ``c:\`` and ``C:\`` are one disk,
    # and a case-sensitive prefix would stop counting, so a read-cost guard would pass (#66).
    spellings = {os.path.abspath(root), os.path.realpath(root)}
    return tuple(os.path.normcase(s.rstrip(os.sep) + os.sep) for s in spellings)


@contextlib.contextmanager
def counting(
    root: Path, kinds: tuple[str, ...] = KINDS
) -> Iterator[collections.Counter]:
    """Count ``kinds`` of call on paths under ``root`` while the block runs, on any thread."""
    prefixes = _roots(root)
    seen: collections.Counter = collections.Counter()

    def spy(kind, func):

        def wrapped(*args, **kwargs):
            target = args[0] if args else kwargs.get("path", kwargs.get("file"))
            if isinstance(target, (str, bytes, os.PathLike)):
                path = os.path.normcase(os.path.abspath(os.fsdecode(os.fspath(target))))
                if (path + os.sep).startswith(prefixes):
                    seen[kind] += 1
            return func(*args, **kwargs)

        return wrapped

    with contextlib.ExitStack() as stack:
        for kind in kinds:
            stack.enter_context(_patched(kind, functools.partial(spy, kind)))
        yield seen


def count_stats(root: Path, call) -> tuple[object, int]:
    """``(call(), number of stats under root)``: ``os.stat``, ``os.path.isfile`` and every
    ``pathlib`` predicate alike (:func:`patched_stats`); ``os.scandir`` is not one."""
    with counting(root, ("stat",)) as seen:
        result = call()
    return result, seen["stat"]
