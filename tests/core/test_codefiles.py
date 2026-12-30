"""The code a process started with, and the copy guard (``DESIGN_PLAN.md`` §6 *A run keeps
its code*).

The package is the stand-in of ``tests/code_package.py``: the tests change its files for
real. One thing is stood in for: an open that Windows refuses while an update replaces the
file, which no other system does.
"""

import io
import os
import shutil

import pytest

from detail.core import buildinfo
from detail.core import codefiles
from detail.core.errors import CodeChangedError
from detail.core.errors import CodeCopyMissingError
from tests import code_package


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
    assert sorted(first.stats) == sorted(code_package.FILES)
    (package / "cli.py").write_text("changed", encoding="utf-8")
    codefiles.note_started_code()
    assert codefiles.started_code() is first


def test_the_start_reads_no_file_and_the_first_launch_takes_the_fingerprint(
    package, monkeypatch
):
    """A command that starts no run pays for a scan, never for reading its code."""
    read = []
    real = buildinfo.package_fingerprint
    monkeypatch.setattr(
        buildinfo, "package_fingerprint", lambda p: read.append(p) or real(p)
    )
    codefiles.note_started_code()
    assert codefiles.code_changed() is False
    assert read == [] and codefiles.started_code().fingerprint is None

    taken = codefiles.started_fingerprint()  # what a launch asks for
    assert taken == real(package) and len(read) == 1
    assert codefiles.started_code().fingerprint == taken
    assert codefiles.started_fingerprint() == taken and len(read) == 1  # kept


def test_before_the_first_launch_a_moved_file_time_cannot_be_told_from_a_change(
    package,
):
    """The content the process started with was never read, so a touched file and a
    rewritten one look the same: both refuse. Guessing "touched" would start a run on
    code this process never loaded."""
    codefiles.note_started_code()
    original = (package / "cli.py").read_bytes()
    (package / "cli.py").write_bytes(original)
    os.utime(package / "cli.py", ns=(5_000_000_000, 5_000_000_000))
    assert codefiles.code_changed() is True
    with pytest.raises(CodeChangedError):
        codefiles.started_fingerprint()
    assert codefiles.started_code().fingerprint is None


def test_a_process_with_no_start_has_no_fingerprint_to_give(package):
    with pytest.raises(RuntimeError, match="recorded no starting code"):
        codefiles.started_fingerprint()


def test_code_changed_follows_content_not_times(package):
    codefiles.note_started_code()
    codefiles.started_fingerprint()  # the first launch has been made
    start = codefiles.started_code()
    assert codefiles.code_changed() is False

    # Touched, not changed: a branch switched and switched back.
    original = (package / "cli.py").read_bytes()
    (package / "cli.py").write_bytes(original)
    # A whole second: Windows keeps a file's time in 100 ns steps, so 5 ns read back as 0.
    touched_ns = 5_000_000_000
    os.utime(package / "cli.py", ns=(touched_ns, touched_ns))
    assert codefiles.code_changed() is False
    # The new time is remembered, so the next look is the quick one.
    assert codefiles.started_code().stats["cli.py"][1] == touched_ns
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


def test_a_file_that_goes_while_the_code_is_read_is_an_update(package, monkeypatch):
    """An update rewrites files while a process looks. A listed file that is gone by the
    time it is read never crashes the look: it reads as a change."""
    real = buildinfo.package_files
    codefiles.note_started_code()

    def with_one_that_went(folder):
        return sorted([*real(folder), "core/went.py"])

    monkeypatch.setattr(buildinfo, "package_files", with_one_that_went)
    assert "core/went.py" not in codefiles._stats(package)
    # Before the first launch: the fingerprint cannot be taken from files that are going.
    with pytest.raises(CodeChangedError):
        codefiles.started_fingerprint()

    monkeypatch.setattr(buildinfo, "package_files", real)
    codefiles.started_fingerprint()  # a first launch, on files that are all there
    (package / "core" / "new.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(buildinfo, "package_files", with_one_that_went)
    assert codefiles.code_changed() is True


# --- a file an update is replacing as it is read (Windows) ----------------------------- #
def _refuse_reads(monkeypatch, refusals: int) -> None:
    """Refuse the next ``refusals`` opens of a code file."""
    left = [refusals]

    def refusing(path, mode):
        if mode == "rb" and left[0] > 0:
            left[0] -= 1
            raise PermissionError(13, "Permission denied", str(path))
        return io.open(path, mode)

    monkeypatch.setattr(buildinfo, "open", refusing, raising=False)


def test_a_code_file_refused_for_an_instant_is_read_again(
    package, tmp_path, monkeypatch
):
    """On Windows a file being replaced refuses an open for an instant. A launch that
    looks just then showed ``PermissionError`` in place of the update's own message."""
    codefiles.note_started_code()
    expected = buildinfo.package_fingerprint(package)
    _refuse_reads(monkeypatch, 3)
    assert codefiles.started_fingerprint() == expected
    _refuse_reads(monkeypatch, 3)
    assert buildinfo.copy_package(package, tmp_path / "copy") == expected

    (package / "cli.py").write_text("# an update\n", encoding="utf-8")
    _refuse_reads(monkeypatch, 3)
    with pytest.raises(CodeChangedError):
        codefiles.require_unchanged()


def test_a_moved_file_that_stays_held_is_an_update(package, monkeypatch):
    codefiles.note_started_code()
    codefiles.started_fingerprint()
    (package / "cli.py").write_text("# an update\n", encoding="utf-8")
    _refuse_reads(monkeypatch, 10_000)
    assert codefiles.code_changed() is True
