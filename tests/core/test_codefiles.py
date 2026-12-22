"""The code a process started with, and the copy guard (``DESIGN_PLAN.md`` §6 *A run keeps
its code*).

The package is the stand-in of ``tests/code_package.py``: the tests change its files for
real, and no function that reads a file is replaced.
"""

import os
import shutil

import pytest

from detail.core import buildinfo
from detail.core import codefiles
from detail.core.errors import CodeChangedError
from detail.core.errors import CodeCopyMissingError
from tests import code_package

#: A file time every file system stores as given: Windows keeps times in steps of 100 ns,
#: so a time of 5 ns reads back as 0.
_A_FILE_TIME_NS = 5_000_000_000


@pytest.fixture
def package(tmp_path, monkeypatch):
    package = code_package.make_package(tmp_path / "source")
    code_package.use_package(monkeypatch, package)
    monkeypatch.delenv(codefiles.COPY_ENV, raising=False)
    return package


def _as_a_copy(package, monkeypatch, root):
    """Copy ``package`` to ``root`` with its facts, and run from that copy."""
    shutil.copytree(package, root / "detail")
    buildinfo.write_copy_facts(root, package.parent)
    code_package.use_package(monkeypatch, root / "detail")
    return root


def test_the_state_is_the_one_list_and_the_one_fingerprint(package, monkeypatch):
    """By identity: whatever ``buildinfo`` lists and fingerprints is what is recorded,
    so the copy, its facts and the start record can never cover different files."""
    monkeypatch.setattr(buildinfo, "package_files", lambda package: ["cli.py"])
    monkeypatch.setattr(buildinfo, "package_fingerprint", lambda package: "sha256:one")
    state = codefiles.read_state(package)
    assert list(state.stats) == ["cli.py"]
    assert state.fingerprint == "sha256:one"


def test_the_state_holds_each_files_size_and_time(package):
    state = codefiles.read_state(package)
    assert sorted(state.stats) == sorted(code_package.FILES)
    found = os.stat(package / "cli.py")
    assert state.stats["cli.py"] == (found.st_size, found.st_mtime_ns)
    assert state.fingerprint == buildinfo.package_fingerprint(package)


def test_the_start_is_recorded_once(package):
    assert codefiles.started_code() is None
    assert codefiles.code_changed() is False  # nothing recorded: nothing to compare
    codefiles.note_started_code()
    first = codefiles.started_code()
    assert first.fingerprint == buildinfo.package_fingerprint(package)
    (package / "cli.py").write_text("changed", encoding="utf-8")
    codefiles.note_started_code()
    assert codefiles.started_code() is first


def test_code_changed_follows_content_not_times(package):
    codefiles.note_started_code()
    start = codefiles.started_code()
    assert codefiles.code_changed() is False

    # Touched, not changed: a branch switched and switched back.
    original = (package / "cli.py").read_bytes()
    (package / "cli.py").write_bytes(original)
    os.utime(package / "cli.py", ns=(_A_FILE_TIME_NS, _A_FILE_TIME_NS))
    assert codefiles.code_changed() is False
    # The new time is remembered, so the next look is the quick one.
    assert codefiles.started_code().stats["cli.py"][1] == _A_FILE_TIME_NS
    assert codefiles.started_code().fingerprint == start.fingerprint

    (package / "cli.py").write_bytes(original + b"# more\n")
    assert codefiles.code_changed() is True
    (package / "cli.py").write_bytes(original)
    assert codefiles.code_changed() is False

    (package / "core" / "new.py").write_text("", encoding="utf-8")
    assert codefiles.code_changed() is True
    (package / "core" / "new.py").unlink()
    assert codefiles.code_changed() is False

    (package / "core" / "late.py").unlink()
    assert codefiles.code_changed() is True


def test_bytecode_and_editor_files_are_not_a_change(package):
    codefiles.note_started_code()
    (package / "__pycache__").mkdir()
    (package / "__pycache__" / "cli.cpython-312.pyc").write_bytes(b"bytecode")
    (package / "core" / ".late.py.swp").write_bytes(b"vim")
    assert codefiles.code_changed() is False


def test_a_launch_after_a_change_is_refused(package):
    codefiles.require_unchanged()  # records the start when there is none
    assert codefiles.started_code() is not None
    (package / "cli.py").write_text("changed", encoding="utf-8")
    with pytest.raises(CodeChangedError) as refused:
        codefiles.require_unchanged()
    assert str(refused.value) == "Detail was updated. Restart Detail to start new runs."


def test_a_process_running_from_a_copy_records_no_start(package, tmp_path, monkeypatch):
    assert codefiles.running_copy() is None
    root = _as_a_copy(package, monkeypatch, tmp_path / "copies" / "abc")
    assert codefiles.running_copy() == root
    codefiles.note_started_code()
    assert codefiles.started_code() is None
    (root / "detail" / "cli.py").write_text("damaged", encoding="utf-8")
    assert codefiles.code_changed() is False
    codefiles.require_unchanged()


def test_the_copy_guard_passes_in_the_copy_the_run_named(
    package, tmp_path, monkeypatch
):
    root = _as_a_copy(package, monkeypatch, tmp_path / "copies" / "abc")
    monkeypatch.setenv(codefiles.COPY_ENV, os.path.join(root, "."))
    codefiles.require_copy()


def test_the_copy_guard_refuses_a_process_started_from_no_copy(package):
    with pytest.raises(CodeCopyMissingError) as refused:
        codefiles.require_copy()
    assert str(refused.value) == (
        "This process was not started from a run's copy of Detail's code."
    )


def test_the_copy_guard_refuses_when_the_copy_is_gone(package, tmp_path, monkeypatch):
    monkeypatch.setenv(
        codefiles.COPY_ENV, str(tmp_path / "copies" / "9f2c41d07a6be315")
    )
    with pytest.raises(CodeCopyMissingError) as refused:
        codefiles.require_copy()
    assert str(refused.value) == (
        "This run's copy of Detail's code is missing (9f2c41d07a6be315), so it was not "
        "started. Start the run again."
    )


def test_the_copy_guard_refuses_a_python_that_imported_another_detail(
    package, tmp_path, monkeypatch, caplog
):
    """The copy is there, and this process runs the checkout: the message holds no
    folder, which goes to the log."""
    copy = tmp_path / "copies" / "9f2c41d07a6be315"
    shutil.copytree(package, copy / "detail")
    monkeypatch.setenv(codefiles.COPY_ENV, str(copy))
    with caplog.at_level("ERROR", logger=codefiles.__name__):
        with pytest.raises(CodeCopyMissingError) as refused:
            codefiles.require_copy()
    assert str(refused.value) == (
        "This run's copy of Detail's code is there (9f2c41d07a6be315), but this Python "
        "imported Detail from another folder: it does not follow PYTHONPATH. Starting "
        "the run again will not help; the Python environment has to be put right first."
    )
    assert str(tmp_path) not in str(refused.value)
    assert str(package.parent) in caplog.text
