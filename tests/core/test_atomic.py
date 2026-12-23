"""``core.atomic``: a file one process replaces, deletes or reads while another has it open.

**The class: an operation Windows refuses for an instant, tried once.** Windows will not open,
replace or delete a file at the moment another process is moving a new one into its place or
holds it open; Linux and macOS never refuse, so nothing fails there. Every such operation goes
through this module's retry: ``replace``, ``read_text``, ``open_text`` for a table, ``unlink``.
``tests/pipeline/test_atomic_write_seam.py`` finds code that goes round it; these tests hold the
retry itself, with refusals made on purpose so that they fail on every platform.
"""

import csv

import pytest

from detail.core import atomic
from tests.file_handles import delete_refused_for
from tests.module_clock import patch_module_time


def test_unlink_of_a_file_already_gone_is_fine(tmp_path):
    atomic.unlink(tmp_path / "never-there.yaml")


def test_unlink_waits_out_a_delete_refused_for_an_instant(tmp_path):
    path = tmp_path / "holder.yaml"
    path.write_text("pid: 1\n", encoding="utf-8")
    with delete_refused_for(path, seconds=2.0):
        with pytest.raises(PermissionError):
            path.unlink()  # the stand-in really refuses a bare delete on this platform
    with delete_refused_for(path, seconds=0.05):
        atomic.unlink(path)
    assert not path.exists()


def test_retry_on_lock_succeeds_after_transient_error(tmp_path, monkeypatch):
    patch_module_time(monkeypatch, atomic, sleep=lambda _s: None)
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise PermissionError(13, "locked")
        return "ok"

    assert atomic.retry_on_lock(flaky, path=tmp_path) == "ok"
    assert calls["n"] == 3


def test_retry_on_lock_reraises_after_exhausting(tmp_path, monkeypatch):
    patch_module_time(monkeypatch, atomic, sleep=lambda _s: None)
    calls = {"n": 0}

    def always_locked():
        calls["n"] += 1
        raise PermissionError(13, "locked")

    with pytest.raises(PermissionError):
        atomic.retry_on_lock(always_locked, path=tmp_path)
    assert calls["n"] == atomic.RETRY_ATTEMPTS


def test_retry_on_lock_does_not_swallow_other_errors(tmp_path, monkeypatch):
    patch_module_time(monkeypatch, atomic, sleep=lambda _s: None)

    def boom():
        raise ValueError("not a lock")

    with pytest.raises(ValueError, match="not a lock"):
        atomic.retry_on_lock(boom, path=tmp_path)


def test_replace_moves_file(tmp_path):
    src = tmp_path / "a.tmp"
    dst = tmp_path / "a.txt"
    src.write_text("hello", encoding="utf-8")
    atomic.replace(src, dst)
    assert dst.read_text(encoding="utf-8-sig") == "hello"
    assert not src.exists()


def test_open_text_waits_out_an_open_refused_for_an_instant(tmp_path, monkeypatch):
    """A table being replaced refuses an open on Windows for a moment (``instances.csv``)."""
    path = tmp_path / "instances.csv"
    path.write_text(
        '\ufefflabel,note\ngroom\u00e9,"a\nb"\n', encoding="utf-8", newline=""
    )
    patch_module_time(monkeypatch, atomic, sleep=lambda _s: None)
    refusals = [PermissionError(13, "Permission denied")] * 2

    def refused_twice(path, *, newline, encoding):
        if refusals:
            raise refusals.pop()
        return open(path, newline=newline, encoding=encoding)

    monkeypatch.setattr(atomic, "open", refused_twice, raising=False)
    with atomic.open_text(path) as handle:
        rows = list(csv.reader(handle))
    assert refusals == []
    assert rows == [["label", "note"], ["groom\u00e9", "a\nb"]]
