"""``detail doctor``'s **Code copies** row (``DESIGN_PLAN.md`` §15).

The copies of Detail's code that runs start from live in a folder a user never opens. The
row is how they see it without opening it: how many copies this computer keeps, their
size, how many are in use, and how many belong to other computers, which this computer
never removes. It is a row of facts, not a check: it never fails the command, it creates
and removes nothing, and no value holds a folder path, because the System section is
pasted into public bug reports.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from detail.api import checks
from detail.core import hostinfo
from detail.storage import code_copies
from detail.storage import experiment_lock
from detail.storage import locations
from tests import code_package

MB = 1_000_000


@pytest.fixture
def copies(tmp_path, monkeypatch) -> Path:
    """This computer's copies folder in its default place, under the test's config
    folder, with the stand-in package as the running code. Nothing is in it yet."""
    package = code_package.make_package(tmp_path / "source")
    code_package.use_package(monkeypatch, package)
    monkeypatch.delenv(code_copies.COPIES_DIR_ENV, raising=False)
    return locations.CONFIG_DIR / "code" / experiment_lock.computer_id()


def _a_copy(folder: Path, key: str, megabytes: float) -> Path:
    """A copy with readable facts and ``megabytes`` of code, built by hand."""
    copy = folder / key
    facts = copy / "detail" / "_copy"
    facts.mkdir(parents=True)
    (facts / "build.yaml").write_text(
        "schema_version: 1\nlabel: null\nchanges_since_label: null\n"
        f"local_changes: false\nfingerprint: sha256:{key}\ncommit: null\n"
        "commit_sha: null\ncommit_date: null\ncopied_at: '2026-12-22T00:00:00Z'\n",
        encoding="utf-8",
    )
    size = int(megabytes * MB) - (facts / "build.yaml").stat().st_size
    (copy / "detail" / "code.py").write_bytes(b"#" * size)
    return copy


def _row() -> str:
    label, value = checks.system_report()[-1]
    assert label == "Code copies"
    return value


def _everything(folder: Path) -> list[str]:
    return sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*"))


def test_with_no_copies_folder_the_row_says_none_and_makes_no_folder(copies):
    assert _row() == "none"
    assert not copies.exists() and not copies.parent.exists()


def test_this_computers_copies_are_counted_with_their_size_and_those_in_use(copies):
    with code_copies.for_launch() as held:  # a launch in progress holds its copy
        _a_copy(copies, "0123456789abcdef", 3.0)
        summary = code_copies.copies_summary()
        assert (summary.copies, summary.in_use, summary.other_computers) == (2, 1, 0)
        held_size = sum(
            path.stat().st_size for path in held.root.rglob("*") if path.is_file()
        )
        assert summary.size_bytes == held_size + 3 * MB
        assert _row() == "2 kept (3 MB), 1 in use"


def test_copies_of_other_computers_are_counted_apart_and_never_removed(copies):
    _a_copy(copies, "0123456789abcdef", 2.0)
    theirs = copies.parent / "0ther0ther00"
    _a_copy(theirs, "aaaaaaaaaaaaaaaa", 4.0)
    _a_copy(theirs, "bbbbbbbbbbbbbbbb", 1.0)
    (theirs / "not-a-key").mkdir()  # not a copy's name: not counted
    (theirs / ".removing-cccccccccccccccc-a1b2c3").mkdir()
    before = _everything(copies.parent)

    summary = code_copies.copies_summary()
    assert (summary.other_computers, summary.other_size_bytes) == (2, 5 * MB)
    assert _row() == (
        "1 kept (2 MB), 0 in use; 2 of other computers (5 MB), "
        "which this computer never removes"
    )
    assert _everything(copies.parent) == before  # read only: nothing made or removed


def test_only_other_computers_copies_reads_none_first(copies):
    _a_copy(copies.parent / "0ther0ther00", "aaaaaaaaaaaaaaaa", 4.0)
    assert _row() == (
        "none; 1 of other computers (4 MB), which this computer never removes"
    )


def test_what_is_being_made_or_removed_is_not_a_copy(copies):
    _a_copy(copies, "0123456789abcdef", 1.0)
    (copies / ".0123456789abcdef.staging-x1y2" / "0123456789abcdef").mkdir(parents=True)
    (copies / ".removing-fedcba9876543210-a1b2c3").mkdir()
    (copies / "no-facts-here").mkdir()
    before = _everything(copies)
    assert _row() == "1 kept (1 MB), 0 in use"
    assert _everything(copies) == before


def test_a_folder_named_by_the_variable_has_no_other_computers_to_count(
    copies, tmp_path, monkeypatch
):
    _a_copy(copies.parent / "0ther0ther00", "aaaaaaaaaaaaaaaa", 4.0)
    monkeypatch.setenv(code_copies.COPIES_DIR_ENV, str(tmp_path / "elsewhere"))
    assert _row() == "none"
    assert not (tmp_path / "elsewhere").exists()


@pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="needs a folder this user cannot list",
)
def test_a_folder_that_cannot_be_read_says_the_systems_reason_and_no_path(copies):
    """A real unreadable folder, not a stand-in for one: the copies folder with its
    permission to list taken away."""
    _a_copy(copies, "0123456789abcdef", 1.0)
    copies.chmod(0o300)
    try:
        row = _row()
    finally:
        copies.chmod(0o700)
    assert row == "could not be read (Permission denied)"
    assert str(copies) not in row and copies.name not in row


def test_a_computer_with_no_id_says_so(copies, tmp_path, monkeypatch):
    monkeypatch.delenv(experiment_lock.COMPUTER_ID_ENV, raising=False)
    monkeypatch.setattr(experiment_lock, "_machine_computer_id", None)
    monkeypatch.setattr(
        experiment_lock, "MACHINE_ID_SOURCES", (str(tmp_path / "missing"),)
    )
    assert _row() == "not known: this computer's id could not be read"


def test_no_value_of_the_row_holds_a_path(copies, tmp_path):
    with code_copies.for_launch():
        _a_copy(copies.parent / "0ther0ther00", "aaaaaaaaaaaaaaaa", 4.0)
        value = _row()
    assert str(tmp_path) not in value and str(Path.home()) not in value
    assert "/" not in value and "\\" not in value


def test_the_row_is_the_apis_and_the_core_report_has_none():
    """``core/`` may not read the storage layer: the row is added one level up."""
    assert "Code copies" not in dict(hostinfo.system_report())
    assert [label for label, _ in checks.system_report()][-1] == "Code copies"
