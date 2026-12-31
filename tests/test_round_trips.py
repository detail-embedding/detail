"""The shared read counter charges a measurement only for reads under its own root.

``tests/round_trips.py`` holds the write-up: a process-wide count charged a page for another
test's leftover progress poller, failing ``test_page_read_cost`` in 5 of 86 full runs.
"""

from __future__ import annotations

import io
import os
import re
import threading
import time
from pathlib import Path

import pytest

from detail.core import atomic
from tests.round_trips import count_stats, counting

TESTS = Path(__file__).resolve().parent


def test_a_stray_thread_reading_elsewhere_is_not_counted(tmp_path):
    mine, elsewhere = tmp_path / "mine", tmp_path / "elsewhere"
    mine.mkdir()
    elsewhere.mkdir()
    (mine / "a.yaml").write_text("a: 1", encoding="utf-8")
    stop = threading.Event()

    def poller():  # what a page left open on a "running" run does, every 0.25 s
        while not stop.is_set():
            os.stat(elsewhere)
            time.sleep(0.001)

    stray = threading.Thread(target=poller, daemon=True)
    stray.start()
    try:
        with counting(mine) as seen:
            time.sleep(0.05)  # the stray gets plenty of reads in
            os.stat(mine / "a.yaml")
            # `pathlib` opens through `io.open`, which is what the measured seams read with.
            (mine / "a.yaml").read_text(encoding="utf-8-sig")
            list(os.scandir(mine))
    finally:
        stop.set()
        stray.join(1)
    assert dict(seen) == {"stat": 1, "open": 1, "scandir": 1}


def test_a_read_on_a_worker_thread_under_the_root_still_counts(tmp_path):
    """Off the UI thread is not free: the count is by path, never by thread."""
    target = tmp_path / "a.yaml"
    target.write_text("a: 1", encoding="utf-8")

    def read_off_thread():
        worker = threading.Thread(target=lambda: os.stat(target))
        worker.start()
        worker.join()

    _, stats = count_stats(tmp_path, read_off_thread)
    assert stats == 1


@pytest.mark.parametrize(
    "check",
    [
        lambda path: path.stat(),
        lambda path: path.is_file(),
        lambda path: path.is_dir(),
        lambda path: path.exists(),
        lambda path: os.path.isfile(path),
        lambda path: os.path.isdir(path),
        lambda path: os.path.exists(path),
        lambda path: os.path.getmtime(path),
    ],
    ids="stat is_file is_dir exists isfile isdir os.exists getmtime".split(),
)
def test_every_spelling_of_a_file_check_is_one_stat(tmp_path, check):
    """On Windows several of these never call ``os.stat``: a counter that patched only that
    counted 0, and every read-cost guard passed there."""
    target = tmp_path / "a.yaml"
    target.write_text("a: 1", encoding="utf-8")
    _, stats = count_stats(tmp_path, lambda: check(target))
    assert stats == 1


@pytest.mark.parametrize(
    "read",
    [
        lambda path: open(path, encoding="utf-8-sig").close(),
        lambda path: io.open(path, encoding="utf-8-sig").close(),
        lambda path: path.open(encoding="utf-8-sig").close(),
        lambda path: path.read_text(encoding="utf-8-sig"),
        lambda path: path.read_bytes(),
        lambda path: atomic.read_text(path),
        lambda path: atomic.open_text(path).close(),
    ],
    ids="open io.open Path.open read_text read_bytes atomic.read_text open_text".split(),
)
def test_every_spelling_of_an_open_is_one_open(tmp_path, read):
    """A bare ``open`` is the built-in's name, not ``io.open``: a counter that patched only
    the second counted none, and ``atomic.open_text`` read every table for free."""
    target = tmp_path / "a.csv"
    target.write_text("a,b\n", encoding="utf-8")
    with counting(tmp_path, ("open",)) as seen:
        read(target)
    assert seen["open"] == 1


def _scandir(folder):
    with os.scandir(folder) as entries:
        return list(entries)


@pytest.mark.parametrize(
    "listing",
    [
        _scandir,
        # Looked up when called: ``os.listdir`` named here would be the function itself,
        # taken before the counter replaced the name.
        lambda folder: os.listdir(folder),
        lambda folder: list(folder.iterdir()),
    ],
    ids="scandir listdir iterdir".split(),
)
def test_every_spelling_of_a_listing_is_one_scandir(tmp_path, listing):
    """``Path.iterdir`` is ``os.listdir`` on Python 3.12 and ``os.scandir`` from 3.13: a
    counter that patched only the second saw a listing or not by the Python it ran on.
    """
    (tmp_path / "a.yaml").write_text("a: 1", encoding="utf-8")
    with counting(tmp_path, ("scandir",)) as seen:
        listing(tmp_path)
    assert seen["scandir"] == 1


#: A test's own patch of a name the counter patches, in each way a test writes one.
_OWN_COUNTER = re.compile(
    r"""(?:patch|setattr)\(\s*["'](?:os\.stat|io\.open|os\.scandir)["']"""
    r"""|(?:patch\.object|setattr)\(\s*(?:os,\s*["'](?:stat|scandir)["']|io,\s*["']open["'])"""
)


@pytest.mark.parametrize(
    "line",
    [
        "with patch('os.stat', spy):",
        'mock.patch.object(os, "stat", spy)',
        'monkeypatch.setattr(os, "stat", spy)',
        'monkeypatch.setattr("os.stat", spy)',
        'with patch("io.open", side_effect=spy):',
        'monkeypatch.setattr(io, "open", spy)',
        'with patch("os.scandir", side_effect=spy):',
        'monkeypatch.setattr(os, "scandir", spy)',
    ],
)
def test_the_scan_would_catch_each_way_a_test_patches_one_name(line):
    assert _OWN_COUNTER.search(line)


def test_the_scan_leaves_other_patches_alone():
    # ``os.open`` and ``Path.stat`` are patched to make a refusal, not to count
    # (tests/core/test_replace_window.py): a test that needs one must stay writable.
    assert not _OWN_COUNTER.search('monkeypatch.setattr(os, "open", refused)')
    assert not _OWN_COUNTER.search('monkeypatch.setattr(Path, "stat", refused)')
    assert not _OWN_COUNTER.search('monkeypatch.setattr(os, "replace", flaky)')


def test_no_test_counts_file_checks_by_patching_os_stat_alone():
    """The shape that counts nothing on Windows. ``patched_stats`` is the one place, and
    ``counting`` the one for opens and listings."""
    offenders = [
        path.relative_to(TESTS).as_posix()
        for path in sorted(TESTS.rglob("*.py"))
        if path != Path(__file__).resolve()
        and _OWN_COUNTER.search(path.read_text(encoding="utf-8-sig"))
    ]
    # `round_trips.py` names it in its docstring, which says not to. `full_disk.py` counts
    # nothing: it makes every write fail, and patches `open` under both of its names.
    assert offenders == ["full_disk.py", "round_trips.py"], (
        "count or watch file checks, opens and listings through tests/round_trips.py "
        "(`counting`, `patched_stats`), not by patching os.stat, io.open or os.scandir: "
        f"{offenders}"
    )
