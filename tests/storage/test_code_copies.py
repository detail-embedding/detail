"""The copy store: taking a copy of Detail's code for a launch, and removing the copies
nothing uses (``DESIGN_PLAN.md`` §6 *A run keeps its code*).

**Nothing is started here.** The package is the stand-in of ``tests/code_package.py``, in a
copies folder of the test's own, and no storage function is replaced: a file is changed by
changing it, a folder made unwritable by its permissions. Where a test needs a live
process it uses its own, and where it needs one that is gone, a pid no process has. The
cases that need a second process (one killed, a zombie, a real environment, two launches
at once) are in ``test_code_copies_processes.py``.

**The class these hold.** Something that keeps a copy for ever, or removes one a run still
needs. The first rule is one sentence, a copy is kept while a live in-use file names it,
and each way of getting it wrong has a case: liveness read from a file's contents instead
of its name, a damaged file that never goes, a damaged copy handed out because its facts
file still looks right.

**With the job queue** (§6 *When a copy is removed, with the queue*) a copy is also kept
while this computer's queue names it: an entry of ``queue.json``, or an ``add`` request
no scheduler has applied yet. A run that waits for a GPU has no process, so no in-use
file: without these two rules the next launch's sweep would remove the code it is to
start from. Before the queue existed one rule stood in for both, "no copy is removed
while the queue folder is there"; it kept every copy for ever once a queue had been used,
and its two tests were replaced by the cases of the two rules. The queue's files are
written here by hand, or by the store's own ``send_request``; no scheduler runs.
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import json
import os
import shutil
import time
from pathlib import Path

import psutil
import pytest
import yaml

import detail
from detail.core import buildinfo
from detail.core import codefiles
from detail.core import processes
from detail.core.errors import CodeChangedError
from detail.core.errors import CodeCopyError
from detail.core.errors import CodeCopyMissingError
from detail.storage import code_copies
from detail.storage import experiment_lock
from detail.storage import locations
from detail.storage import queue_store
from detail.storage import records
from tests import code_package
from tests.stored_samples import probes
from tests.stored_samples import shapes

_HOUR_MS = 3_600_000


@pytest.fixture(autouse=True)
def _no_scheduler_is_started(monkeypatch):
    """A request sent here is only a file in the folder: the sweep reads it, and no
    scheduler is started to apply it."""
    monkeypatch.setattr(queue_store, "ensure_scheduler", lambda code=None: None)


@pytest.fixture
def package(tmp_path, monkeypatch):
    package = code_package.make_package(tmp_path / "source")
    code_package.use_package(monkeypatch, package)
    monkeypatch.delenv(codefiles.COPY_ENV, raising=False)
    return package


@pytest.fixture
def folder(tmp_path, monkeypatch, package):
    """The test's own copies folder, with the stand-in package as the running code."""
    folder = tmp_path / "copies"
    monkeypatch.setenv(code_copies.COPIES_DIR_ENV, str(folder))
    return folder


def _take() -> code_copies.CodeCopy:
    with code_copies.for_launch() as code:
        return code


def _fresh_process(monkeypatch) -> None:
    """What a newly started Detail knows of its code: nothing yet."""
    code_package.forget_start(monkeypatch)


def _free_pid() -> int:
    """A pid no process has."""
    pid = 4_000_000
    while psutil.pid_exists(pid):
        pid -= 7
    return pid


def _in_use_name(pid: int, started_ms: int, tail: str = "abc123") -> str:
    return f"{pid}-{started_ms}-{tail}.json"


def _own_started_ms() -> int:
    return int(processes.process_start(os.getpid()) * 1000)


def _write_in_use(
    folder: Path, key: str, *, pid: int, started_ms: int, body: object | None = None
) -> Path:
    """An in-use file as another process left it. ``body`` replaces the contents."""
    path = folder / "in_use" / _in_use_name(pid, started_ms)
    path.parent.mkdir(parents=True, exist_ok=True)
    if body is None:
        body = {
            "schema_version": 1,
            "key": key,
            "pid": pid,
            "process_started": started_ms / 1000.0,
            "since": "2026-12-15T09:42:03Z",
        }
    text = body if isinstance(body, str) else json.dumps(body)
    path.write_text(text, encoding="utf-8")
    return path


def _entries(folder: Path) -> list[str]:
    return sorted(entry.name for entry in folder.iterdir())


# --------------------------------------------------------------------------- #
# taking a copy
# --------------------------------------------------------------------------- #
def test_the_copies_folder_is_per_computer_under_the_config_folder(monkeypatch):
    monkeypatch.delenv(code_copies.COPIES_DIR_ENV, raising=False)
    expected = locations.CONFIG_DIR / "code" / experiment_lock.computer_id()
    assert code_copies.copies_dir(create=False) == expected
    assert not expected.exists()
    assert code_copies.copies_dir() == expected and expected.is_dir()


def test_a_launch_makes_a_copy_with_the_sources_fingerprint(folder, package):
    with code_copies.for_launch() as code:
        assert code.fingerprint == buildinfo.package_fingerprint(package)
        assert code.key == code.fingerprint.removeprefix("sha256:")[:16]
        assert code.root == folder / code.key
        assert code.python == os.sys.executable
        assert code.described == buildinfo.build_of_copy(code.root).described()
        assert buildinfo.package_files(code.root / "detail") == sorted(
            code_package.FILES
        )
        assert buildinfo.package_fingerprint(code.root / "detail") == code.fingerprint
        for name in ("build.yaml", "dependencies.yaml"):
            facts = yaml.safe_load(
                (code.root / "detail" / "_copy" / name).read_text(encoding="utf-8-sig")
            )
            assert list(facts)[0] == "schema_version"
        assert _entries(folder) == sorted([code.key, "code.lock", "in_use"])


@pytest.mark.skipif(os.name == "nt", reason="needs a POSIX link")
def test_a_link_in_the_package_arrives_as_a_file(folder, package, tmp_path):
    outside = tmp_path / "elsewhere.py"
    outside.write_text("LINKED = 1\n", encoding="utf-8")
    (package / "core" / "linked.py").symlink_to(outside)
    copied = _take().root / "detail" / "core" / "linked.py"
    assert not copied.is_symlink()
    assert copied.read_text(encoding="utf-8-sig") == "LINKED = 1\n"


def _as_written(root: Path) -> tuple[int, int, int, int]:
    """What says a copy's folder and a file in it are the ones first written. Not the whole
    ``os.stat`` result: checking a copy reads its files, which moves their access time
    where the system keeps one (Windows does)."""
    file = os.stat(root / "detail" / "cli.py")
    return os.stat(root).st_ino, file.st_ino, file.st_size, file.st_mtime_ns


def test_a_second_launch_of_the_same_code_reuses_the_copy(folder, monkeypatch):
    first = _take()
    made = _as_written(first.root)
    assert _entries(folder / "in_use") == []  # nothing holds the copy between the two
    _fresh_process(monkeypatch)
    reported = []
    with code_copies.for_launch(lambda *phase: reported.append(phase)) as second:
        assert second == first
    assert reported == []  # reusing reports nothing
    assert _as_written(first.root) == made
    assert _entries(folder) == sorted([first.key, "code.lock", "in_use"])


def test_other_code_makes_another_copy(folder, package, monkeypatch):
    reported = []
    with code_copies.for_launch(lambda *phase: reported.append(phase)) as first:
        (package / "cli.py").write_text("# an update\n", encoding="utf-8")
        _fresh_process(monkeypatch)  # the updated Detail, started again
        with code_copies.for_launch(lambda *phase: reported.append(phase)) as second:
            assert second.key != first.key
            assert {first.key, second.key} <= set(_entries(folder))
    assert reported == [("Copying Detail's code", 0.0, "")] * 2


def test_a_launch_after_an_update_is_refused_and_writes_nothing(folder, package):
    codefiles.note_started_code()
    (package / "cli.py").write_text("# an update\n", encoding="utf-8")
    with pytest.raises(CodeChangedError) as refused:
        _take()
    assert str(refused.value) == "Detail was updated. Restart Detail to start new runs."
    assert not folder.exists()


def test_a_file_changed_while_it_is_copied_refuses_the_launch(
    folder, package, monkeypatch
):
    """The start says one thing and the staged copy another: nothing is moved into place."""
    codefiles.note_started_code()
    codefiles.started_fingerprint()  # an earlier launch took it
    stale = codefiles.started_code()
    (package / "cli.py").write_text("# an update\n", encoding="utf-8")
    # The launch's own look found nothing changed; the file changed just after it.
    monkeypatch.setattr(codefiles, "require_unchanged", lambda: None)
    with pytest.raises(CodeChangedError):
        _take()
    assert codefiles.started_code() is stale
    assert _entries(folder) == ["code.lock"]


@pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="needs a folder this user cannot write in",
)
def test_a_copy_that_cannot_be_made_says_why(folder):
    folder.mkdir(mode=0o500)
    try:
        with pytest.raises(CodeCopyError) as refused:
            _take()
    finally:
        folder.chmod(0o700)
    message = str(refused.value)
    assert message.startswith(
        f"Could not copy Detail's code for this run into {folder}: "
    )
    assert "Permission denied" in message
    assert _entries(folder) == []


@contextlib.contextmanager
def _unreadable(path: Path):
    """``path``, which nobody can open for the block. Its size and time stay as they are."""
    if os.name == "nt":
        import _winapi

        # Opened as a program does that shares the file with no other.
        share_with_nobody = 0
        handle = _winapi.CreateFile(
            str(path),
            _winapi.GENERIC_READ,
            share_with_nobody,
            0,
            _winapi.OPEN_EXISTING,
            0,
            0,
        )
        try:
            yield
        finally:
            _winapi.CloseHandle(handle)
    else:
        path.chmod(0)
        try:
            yield
        finally:
            path.chmod(0o600)


@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads any file"
)
def test_a_code_file_that_cannot_be_read_is_a_copy_that_could_not_be_made(
    folder, package
):
    """The first launch reads the code before it takes the lock. That read's error left
    the launch as it was, a bare ``PermissionError``, not as one line on every surface.
    """
    codefiles.note_started_code()
    with _unreadable(package / "cli.py"):
        with pytest.raises(CodeCopyError) as refused:
            _take()
    assert "Permission denied" in str(refused.value)
    assert not folder.exists()
    _take()  # and the next launch is an ordinary one


def test_the_launch_holds_its_copy_for_the_block_and_no_longer(folder):
    with code_copies.for_launch() as code:
        (held,) = (folder / "in_use").iterdir()
        body = json.loads(held.read_text(encoding="utf-8-sig"))
        assert list(body) == [
            "schema_version",
            "key",
            "pid",
            "process_started",
            "since",
        ]
        assert body["key"] == code.key and body["pid"] == os.getpid()
        assert held.name.startswith(f"{os.getpid()}-{_own_started_ms()}-")
        assert code_copies.in_use_keys(folder) == {code.key}
    assert _entries(folder / "in_use") == []


def test_the_hold_goes_when_the_block_raises(folder):
    with pytest.raises(RuntimeError, match="the check failed"):
        with code_copies.for_launch():
            raise RuntimeError("the check failed")
    assert _entries(folder / "in_use") == []


def test_an_in_use_file_is_written_only_for_a_live_process(folder):
    code = _take()
    assert code_copies.record_in_use(code, _free_pid()) is None
    assert _entries(folder / "in_use") == []
    path = code_copies.record_in_use(code, os.getpid())
    assert path.parent == folder / "in_use"
    assert code_copies._read_in_use(path)["key"] == code.key


def test_a_copys_files_are_lines_of_the_table_each_with_its_probe_and_shape(
    tmp_path, monkeypatch, package
):
    """Placed as a sample set holds them: under the config folder, by computer id."""
    root = tmp_path / "set"
    monkeypatch.setenv(
        code_copies.COPIES_DIR_ENV,
        str(root / "machine" / "config" / "code" / "5a3b1e5a3b1e"),
    )
    with code_copies.for_launch():
        found, unplaced = shapes.units(root)
        assert unplaced == []
        assert {match.format.name for match in found.values()} == {
            "code_copy_package",
            "code_in_use",
            "copy_build",
            "copy_dependencies",
            "markers",
        }
        assert probes.read_all(root) == {
            "code_in_use": 1,
            "copy_build": 1,
            "copy_dependencies": 1,
            "markers": 1,
        }
        assert shapes.differences(root) == {}


# --------------------------------------------------------------------------- #
# a copy written into a queue entry, and read back
# --------------------------------------------------------------------------- #
_LAUNCH_KEYS = [
    "python",
    "pythonpath",
    "code",
    "code_key",
    "code_fingerprint",
    "runner_modules",
]


def test_a_copy_goes_into_a_queue_entry_and_comes_back_the_same(folder):
    code = _take()
    launch = code.to_launch(runner_modules=("detail.pipeline.detection", "stand_in"))
    assert list(launch) == _LAUNCH_KEYS
    assert launch == {
        "python": code.python,
        "pythonpath": str(code.root),
        "code": code.described,
        "code_key": code.key,
        "code_fingerprint": code.fingerprint,
        "runner_modules": ["detail.pipeline.detection", "stand_in"],
    }
    assert json.loads(json.dumps(launch)) == launch
    assert code_copies.CodeCopy.from_launch(launch) == code
    assert code.to_launch(runner_modules=())["runner_modules"] == []


def test_a_copy_read_from_an_entry_has_the_entrys_python(folder):
    """Not the reading process's: the scheduler may run in another environment than the
    launch did."""
    code = _take()
    launch = {**code.to_launch(runner_modules=()), "python": "/another/env/bin/python"}
    assert code_copies.CodeCopy.from_launch(launch) == dataclasses.replace(
        code, python="/another/env/bin/python"
    )


def test_a_launch_with_a_key_this_detail_does_not_know_reads(folder):
    code = _take()
    launch = code.to_launch(runner_modules=())
    later = {**launch, "libraries": {"numpy": "9.9"}, "from_a_later_detail": [1]}
    assert code_copies.CodeCopy.from_launch(later) == code


def test_reading_a_copy_from_an_entry_does_not_fingerprint_the_package(folder):
    """The facts file is asked, not the files: an edited copy still reads here, and the
    copy guard and the launch's own check are what find the edit."""
    code = _take()
    launch = code.to_launch(runner_modules=())
    _edit_a_file(code.root)
    assert buildinfo.package_fingerprint(code.root / "detail") != code.fingerprint
    assert code_copies.CodeCopy.from_launch(launch) == code


def _remove_the_copy(copy: Path) -> None:
    shutil.rmtree(copy)


def _remove_the_facts(copy: Path) -> None:
    (copy / "detail" / "_copy" / "build.yaml").unlink()


def _another_fingerprint_in_the_facts(copy: Path) -> None:
    path = copy / "detail" / "_copy" / "build.yaml"
    facts = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    assert facts["fingerprint"].startswith("sha256:")
    facts["fingerprint"] = "sha256:" + "0" * 64
    path.write_text(yaml.safe_dump(facts, sort_keys=False), encoding="utf-8")


@pytest.mark.parametrize(
    "damage",
    [
        _remove_the_copy,
        _remove_the_facts,
        lambda copy: _break_the_facts(copy),
        _another_fingerprint_in_the_facts,
    ],
    ids=["copy-gone", "facts-gone", "facts-unreadable", "another-fingerprint"],
)
def test_a_launch_whose_copy_is_gone_or_is_another_is_refused(folder, damage):
    code = _take()
    launch = code.to_launch(runner_modules=())
    damage(code.root)
    with pytest.raises(CodeCopyMissingError) as refused:
        code_copies.CodeCopy.from_launch(launch)
    assert str(refused.value) == (
        f"This run's copy of Detail's code is missing ({code.key}), so it was not "
        "started. Start the run again."
    )


@pytest.mark.parametrize(
    "name", ["python", "pythonpath", "code_key", "code_fingerprint"]
)
def test_a_launch_that_names_no_copy_is_refused(folder, name):
    code = _take()
    launch = code.to_launch(runner_modules=())
    for value in (None, 7, ""):
        with pytest.raises(CodeCopyMissingError, match="is missing"):
            code_copies.CodeCopy.from_launch({**launch, name: value})
    del launch[name]
    with pytest.raises(CodeCopyMissingError, match="is missing"):
        code_copies.CodeCopy.from_launch(launch)


def test_a_launch_that_names_another_fingerprint_than_its_copy_holds_is_refused(folder):
    code = _take()
    launch = code.to_launch(runner_modules=())
    launch["code_fingerprint"] = "sha256:" + "0" * 64
    with pytest.raises(CodeCopyMissingError, match=f"is missing \\({code.key}\\)"):
        code_copies.CodeCopy.from_launch(launch)


# --------------------------------------------------------------------------- #
# a damaged copy
# --------------------------------------------------------------------------- #
def _edit_a_file(copy: Path) -> None:
    # Its build.yaml still records the right fingerprint: only reading the files shows it.
    (copy / "detail" / "cli.py").write_text("# edited in the copy\n", encoding="utf-8")


def _remove_a_file(copy: Path) -> None:
    (copy / "detail" / "core" / "late.py").unlink()


def _break_the_facts(copy: Path) -> None:
    (copy / "detail" / "_copy" / "build.yaml").write_text("{not yaml", encoding="utf-8")


_DAMAGE = pytest.mark.parametrize(
    "damage", [_edit_a_file, _remove_a_file, _break_the_facts]
)


@_DAMAGE
def test_a_damaged_copy_nothing_uses_is_made_again(folder, monkeypatch, damage):
    first = _take()
    damage(first.root)
    _fresh_process(monkeypatch)
    with code_copies.for_launch() as again:
        assert again == first
        assert buildinfo.package_fingerprint(again.root / "detail") == first.fingerprint
        assert buildinfo.build_of_copy(again.root).fingerprint == first.fingerprint
        assert _entries(folder) == sorted([first.key, "code.lock", "in_use"])


@_DAMAGE
def test_a_damaged_copy_a_live_process_uses_refuses_the_launch(
    folder, monkeypatch, damage
):
    first = _take()
    _write_in_use(folder, first.key, pid=os.getpid(), started_ms=_own_started_ms())
    damage(first.root)
    before = sorted(
        (path.relative_to(folder).as_posix(), path.read_bytes())
        for path in first.root.rglob("*")
        if path.is_file()
    )
    _fresh_process(monkeypatch)
    with pytest.raises(CodeCopyError) as refused:
        _take()
    assert str(refused.value) == (
        f"The copy of Detail's code in {folder} is damaged, and runs are still using "
        "it. Stop them or let them finish, then start this again."
    )
    after = sorted(
        (path.relative_to(folder).as_posix(), path.read_bytes())
        for path in first.root.rglob("*")
        if path.is_file()
    )
    assert after == before
    assert len(_entries(folder / "in_use")) == 1  # the refused launch left no hold


def test_a_damaged_copy_whose_removal_fails_does_not_fail_the_launch(
    folder, monkeypatch
):
    first = _take()
    _edit_a_file(first.root)
    _fresh_process(monkeypatch)

    def held_open(path):
        raise PermissionError(13, "in use by another program", str(path))

    monkeypatch.setattr(code_copies, "_remove_tree", held_open)
    with code_copies.for_launch() as again:
        assert buildinfo.package_fingerprint(again.root / "detail") == first.fingerprint
    assert [name for name in _entries(folder) if name.startswith(".removing-")]


# --------------------------------------------------------------------------- #
# removing copies
# --------------------------------------------------------------------------- #
def test_a_copy_nothing_names_is_removed_by_the_next_sweep(folder):
    code = _take()
    assert [info.key for info in code_copies.list_copies()] == [code.key]
    assert code_copies.sweep() == [code.key]
    assert _entries(folder) == ["code.lock", "in_use"]
    assert code_copies.list_copies() == []


def test_a_copy_a_live_process_runs_from_is_kept(folder):
    code = _take()
    path = _write_in_use(
        folder, code.key, pid=os.getpid(), started_ms=_own_started_ms()
    )
    assert code_copies.in_use_keys(folder) == {code.key}
    assert code_copies.sweep() == []
    assert code.root.is_dir() and path.exists()
    (info,) = code_copies.list_copies()
    assert (info.key, info.described, info.in_use) == (code.key, code.described, True)
    assert info.size_bytes > 0


def test_a_copy_whose_process_ended_goes_with_its_in_use_file(folder):
    code = _take()
    path = _write_in_use(folder, code.key, pid=_free_pid(), started_ms=1)
    assert code_copies.in_use_keys(folder) == set()
    assert path.exists()  # asking deletes nothing
    assert code_copies.sweep() == [code.key]
    assert not path.exists() and not code.root.exists()


def test_a_pid_given_to_a_later_process_keeps_nothing(folder):
    """The name's start is an hour before this process's, and this process was started
    from no copy: it is another process that was given the pid."""
    code = _take()
    path = _write_in_use(
        folder, code.key, pid=os.getpid(), started_ms=_own_started_ms() - _HOUR_MS
    )
    assert code_copies.in_use_keys(folder) == set()
    assert code_copies.sweep() == [code.key]
    assert not path.exists()


def test_liveness_is_read_from_the_name_never_from_the_contents(folder):
    """A file named for a process that is gone, holding this live process's pid and
    start inside: a sweep that believed the contents would keep the copy for as long as
    the suite runs."""
    code = _take()
    own = _own_started_ms()
    path = _write_in_use(
        folder,
        code.key,
        pid=_free_pid(),
        started_ms=own,
        body={
            "schema_version": 1,
            "key": code.key,
            "pid": os.getpid(),
            "process_started": own / 1000.0,
            "since": "2026-12-15T09:42:03Z",
        },
    )
    assert code_copies.sweep() == [code.key]
    assert not path.exists()


@pytest.mark.parametrize(
    "names, kept",
    [
        ("this copy", True),
        ("another copy", False),
        (None, False),
    ],
)
def test_a_step_of_the_clock_does_not_lose_a_running_copy(
    folder, monkeypatch, names, kept
):
    """The process's start no longer matches the name, by an hour. It is still that
    process when its environment names the file's copy."""
    code = _take()
    environ = {"PATH": "/usr/bin"}
    if names == "this copy":
        environ[codefiles.COPY_ENV] = os.path.join(code.root, ".")
    elif names == "another copy":
        environ[codefiles.COPY_ENV] = str(folder / "0123456789abcdef")
    monkeypatch.setattr(code_copies, "_process_environ", lambda pid: environ)
    _write_in_use(
        folder, code.key, pid=os.getpid(), started_ms=_own_started_ms() + _HOUR_MS
    )
    assert code_copies.in_use_keys(folder) == ({code.key} if kept else set())
    assert code_copies.sweep() == ([] if kept else [code.key])


def test_the_environment_is_not_asked_while_the_start_matches(folder, monkeypatch):
    code = _take()

    def never(pid):
        raise AssertionError("the start matched; the environment is not needed")

    monkeypatch.setattr(code_copies, "_process_environ", never)
    _write_in_use(folder, code.key, pid=os.getpid(), started_ms=_own_started_ms() + 400)
    assert code_copies.in_use_keys(folder) == {code.key}


@pytest.mark.parametrize(
    "error, kept",
    [(psutil.AccessDenied, True), (psutil.NoSuchProcess, False)],
)
def test_a_process_whose_environment_cannot_be_read(folder, monkeypatch, error, kept):
    """Not allowed to look counts as alive; gone while we looked is gone."""
    code = _take()

    def refuse(pid):
        raise error(pid)

    monkeypatch.setattr(code_copies, "_process_environ", refuse)
    _write_in_use(
        folder, code.key, pid=os.getpid(), started_ms=_own_started_ms() + _HOUR_MS
    )
    assert code_copies.in_use_keys(folder) == ({code.key} if kept else set())


def test_a_process_that_cannot_be_inspected_counts_as_alive(folder, monkeypatch):
    code = _take()
    monkeypatch.setattr(processes, "process_start", lambda pid: float("nan"))
    _write_in_use(folder, code.key, pid=_free_pid(), started_ms=1)
    assert code_copies.in_use_keys(folder) == {code.key}


# --------------------------------------------------------------------------- #
# in-use files that cannot be read
# --------------------------------------------------------------------------- #
def _two_copies(folder: Path, package: Path, monkeypatch) -> tuple[str, str]:
    """Two copies on disk, neither held: the second launch's sweep ran while the first
    launch still held its own."""
    with code_copies.for_launch() as first:
        (package / "cli.py").write_text("# an update\n", encoding="utf-8")
        _fresh_process(monkeypatch)
        second = _take()
    assert _entries(folder / "in_use") == []
    return first.key, second.key


@pytest.mark.parametrize(
    "body",
    [
        "{not json",
        "",
        "[1, 2]",
        {"schema_version": 2, "key": "9f2c41d07a6be315", "from": "a newer Detail"},
        {"schema_version": 1, "key": 7},
        {"schema_version": 1},
    ],
    ids=["not-json", "empty", "a-list", "newer", "key-not-text", "no-key"],
)
def test_a_live_file_that_cannot_be_read_keeps_every_copy(
    folder, package, monkeypatch, body
):
    keys = _two_copies(folder, package, monkeypatch)
    path = _write_in_use(
        folder, keys[0], pid=os.getpid(), started_ms=_own_started_ms(), body=body
    )
    assert code_copies.in_use_keys(folder) == set(keys)
    assert code_copies.sweep() == []
    assert path.exists()
    assert {info.key for info in code_copies.list_copies() if info.in_use} == set(keys)


@pytest.mark.parametrize(
    "body",
    ["{not json", {"schema_version": 2, "key": "9f2c41d07a6be315"}],
    ids=["not-json", "newer"],
)
def test_a_file_that_cannot_be_read_goes_once_its_process_is_gone(
    folder, package, monkeypatch, body
):
    """Whatever its age and whatever it holds: a damaged file never keeps a copy for
    ever."""
    keys = _two_copies(folder, package, monkeypatch)
    path = _write_in_use(folder, keys[0], pid=_free_pid(), started_ms=1, body=body)
    old = time.time() - 30 * 24 * 3600
    os.utime(path, (old, old))
    assert code_copies.in_use_keys(folder) == set()
    assert sorted(code_copies.sweep()) == sorted(keys)
    assert not path.exists()


def test_an_unreadable_file_after_a_step_of_the_clock_needs_any_copy_named(
    folder, package, monkeypatch
):
    keys = _two_copies(folder, package, monkeypatch)
    _write_in_use(
        folder,
        keys[0],
        pid=os.getpid(),
        started_ms=_own_started_ms() + _HOUR_MS,
        body="{not json",
    )
    monkeypatch.setattr(code_copies, "_process_environ", lambda pid: {})
    assert code_copies.in_use_keys(folder) == set()
    monkeypatch.setattr(
        code_copies,
        "_process_environ",
        lambda pid: {codefiles.COPY_ENV: "/some/copy/or/other"},
    )
    assert code_copies.in_use_keys(folder) == set(keys)


def test_a_file_of_another_name_keeps_nothing_and_is_left(folder):
    code = _take()
    in_use = folder / "in_use"
    strangers = ["notes.txt", "12-34.json", f"{os.getpid()}-x-abc123.json", "README"]
    for name in strangers:
        (in_use / name).write_text(
            json.dumps({"schema_version": 1, "key": code.key}), encoding="utf-8"
        )
    assert code_copies.in_use_keys(folder) == set()
    assert code_copies.sweep() == [code.key]
    assert _entries(in_use) == sorted(strangers)


def test_a_doorway_temporary_file_keeps_nothing_and_stays_while_its_writer_lives(
    folder,
):
    """A half-written in-use file is not an in-use file. It is named by the record
    doorway itself, so a change to that naming changes this file's name with it. The
    one a killed writer left is in ``test_code_copies_processes.py``."""
    code = _take()
    in_use = folder / "in_use"
    name = _in_use_name(os.getpid(), _own_started_ms())
    living = records.temporary_path(in_use / name)  # this process is its writer
    living.write_text('{"schema_version": 1, "key": "' + code.key, encoding="utf-8")
    assert code_copies.in_use_keys(folder) == set()
    assert code_copies.sweep() == [code.key]
    assert _entries(in_use) == [living.name]


# --------------------------------------------------------------------------- #
# what a sweep leaves, and what it never does
# --------------------------------------------------------------------------- #
def test_the_sweep_keeps_exactly_what_in_use_keys_names(folder, package, monkeypatch):
    kept, unused = _two_copies(folder, package, monkeypatch)
    _write_in_use(folder, kept, pid=os.getpid(), started_ms=_own_started_ms())
    assert code_copies.in_use_keys(folder) == {kept}
    assert code_copies.sweep() == [unused]
    assert [info.key for info in code_copies.list_copies()] == [kept]


# --------------------------------------------------------------------------- #
# the copy store with the queue
# --------------------------------------------------------------------------- #
def _queue_json(entries: object, **top) -> Path:
    """This computer's ``queue.json`` as a scheduler would have left it. Text is written
    as it is."""
    path = queue_store.queue_dir() / "queue.json"
    body = {"schema_version": 1, "entries": entries, **top}
    text = entries if isinstance(entries, str) else json.dumps(body)
    path.write_text(text, encoding="utf-8")
    return path


def _entry(key: str, **changes) -> dict:
    return {
        "id": "q3f9a1c",
        "kind": "run",
        "place": "local",
        "launch": {"code_key": key},
        **changes,
    }


#: Every entry ``queue.json`` lists is unfinished, and every one keeps its copy.
_UNFINISHED = {
    "waiting": {"state": "waiting"},
    "running": {"state": "running"},
    "paused": {"state": "paused", "paused": True, "paused_reason": "user"},
    "cut-off": {"state": "cut_off", "paused": True, "paused_reason": "restart"},
    # One the scheduler does not act on: the next scheduler starts from its copy.
    "not-acted-on": {"kind": "chain", "place": "elsewhere"},
}


@pytest.mark.parametrize("entry", _UNFINISHED.values(), ids=list(_UNFINISHED))
def test_a_copy_an_unfinished_entry_names_is_kept(folder, package, monkeypatch, entry):
    kept, unused = _two_copies(folder, package, monkeypatch)
    _queue_json([_entry(kept, **entry)])
    assert code_copies.in_use_keys(folder) == set()  # no process, so no in-use file
    assert code_copies.sweep() == [unused]
    assert (folder / kept).is_dir()
    assert code_copies.sweep() == []
    # The entry has left the queue. The queue folder is still there, and the copy goes.
    _queue_json([])
    assert code_copies.sweep() == [kept]


def test_a_copy_a_waiting_add_request_names_is_kept(folder, package, monkeypatch):
    """A launch lets go of its own hold once the scheduler answers. A request no
    scheduler has applied yet (none ran, or the launch was killed) still keeps its
    copy."""
    kept, unused = _two_copies(folder, package, monkeypatch)
    queue_store.send_request("add", _entry(kept))
    # Only an add carries a launch: another request that happens to name a copy keeps
    # nothing.
    queue_store.send_request("pause_entry", {"launch": {"code_key": unused}})
    add, _other = queue_store.request_paths()
    assert code_copies.in_use_keys(folder) == set()
    assert code_copies.sweep() == [unused]
    assert code_copies.sweep() == []
    add.unlink()
    assert code_copies.sweep() == [kept]


def _an_unreadable_queue_file() -> Path:
    return _queue_json("{not json")


def _a_newer_queue_file() -> Path:
    return _queue_json([], schema_version=2)


def _an_unreadable_request() -> Path:
    queue_store.send_request("pause_queue")
    (path,) = queue_store.request_paths()
    path.write_text("{not json", encoding="utf-8")
    return path


def _a_newer_request() -> Path:
    queue_store.send_request("pause_queue")
    (path,) = queue_store.request_paths()
    body = json.loads(path.read_text(encoding="utf-8-sig"))
    path.write_text(json.dumps({**body, "schema_version": 2}), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "damage",
    [
        _an_unreadable_queue_file,
        _a_newer_queue_file,
        _an_unreadable_request,
        _a_newer_request,
    ],
)
def test_a_queue_file_or_a_request_that_cannot_be_read_keeps_every_copy(
    folder, package, monkeypatch, damage
):
    """Which copies the queue needs cannot be told, so none is removed this time."""
    keys = _two_copies(folder, package, monkeypatch)
    unreadable = damage()
    gone = _write_in_use(folder, keys[0], pid=_free_pid(), started_ms=1)
    assert code_copies.sweep() == []
    assert all((folder / key).is_dir() for key in keys)
    assert not gone.exists()  # the rest of the sweep still ran
    unreadable.unlink()
    assert sorted(code_copies.sweep()) == sorted(keys)


def test_with_neither_the_copy_is_removed_although_the_queue_folder_exists(folder):
    """The rule that stood in for the queue kept every copy while the folder was there.
    Now the folder alone keeps nothing, and neither does a queue that names another
    copy."""
    code = _take()
    queue = queue_store.queue_dir()
    _queue_json([_entry("0123456789abcdef")], scheduler={"code_key": code.key})
    queue_store.send_request("hello", {"pid": os.getpid()})
    assert queue.is_dir() and len(queue_store.request_paths()) == 1
    assert code_copies.sweep() == [code.key]


def _snapshot(folder: Path) -> dict[str, tuple[bytes, int] | None]:
    return {
        path.relative_to(folder).as_posix(): (
            (path.read_bytes(), path.stat().st_mtime_ns) if path.is_file() else None
        )
        for path in sorted(folder.rglob("*"))
    }


def test_the_sweep_reads_the_queues_files_and_writes_none(folder):
    code = _take()
    _queue_json([_entry(code.key)])
    queue_store.send_request("add", _entry(code.key))
    queue = queue_store.queue_dir()
    before = _snapshot(queue)
    assert code_copies.sweep() == []
    assert _snapshot(queue) == before
    assert sorted(path.name for path in queue.iterdir()) == [
        "env",
        "queue.json",
        "requests",
    ]


def test_a_sweep_with_no_queue_makes_no_queue_folder(folder):
    code = _take()
    assert code_copies.sweep() == [code.key]
    assert not (locations.CONFIG_DIR / "queue").exists()


def test_with_no_computer_id_no_copy_is_removed(folder, monkeypatch):
    """The queue folder cannot be named, so what it keeps cannot be told."""
    code = _take()

    def no_id():
        raise experiment_lock.ComputerIdError("no machine id")

    monkeypatch.setattr(experiment_lock, "computer_id", no_id)
    assert code_copies.sweep() == []
    assert code.root.is_dir()


def test_a_folder_without_readable_facts_is_left(folder):
    code = _take()
    stranger = folder / "my-notes"
    (stranger / "detail").mkdir(parents=True)
    broken = folder / "0123456789abcdef"
    (broken / "detail" / "_copy").mkdir(parents=True)
    (broken / "detail" / "_copy" / "build.yaml").write_text(
        "{not yaml", encoding="utf-8"
    )
    assert code_copies.sweep() == [code.key]
    assert _entries(folder) == sorted(
        ["0123456789abcdef", "code.lock", "in_use", "my-notes"]
    )
    assert code_copies.list_copies() == []


def test_what_a_crash_left_is_removed(folder):
    code = _take()
    staged = folder / f".{code.key}.staging-x7_k" / code.key / "detail"
    staged.mkdir(parents=True)
    removing = folder / f".removing-{code.key}-a1b2c3" / "detail"
    removing.mkdir(parents=True)
    (folder / ".hidden-and-not-ours").mkdir()
    with code_copies.for_launch():
        # The launch's own sweep, with its copy held, has cleared both.
        assert _entries(folder) == sorted(
            [code.key, ".hidden-and-not-ours", "code.lock", "in_use"]
        )


def test_a_removal_that_fails_leaves_the_folder_for_the_next_sweep(
    folder, monkeypatch, caplog
):
    code = _take()

    def held_open(path):
        raise PermissionError(13, "in use by another program", str(path))

    monkeypatch.setattr(code_copies, "_remove_tree", held_open)
    with caplog.at_level("WARNING", logger=code_copies.__name__):
        assert code_copies.sweep() == [code.key]  # set aside: no launch can choose it
    (leftover,) = (name for name in _entries(folder) if name.startswith(".removing-"))
    assert leftover.startswith(f".removing-{code.key}-")
    assert "in use by another program" in caplog.text
    monkeypatch.undo()
    monkeypatch.setenv(code_copies.COPIES_DIR_ENV, str(folder))
    assert code_copies.sweep() == []
    assert _entries(folder) == ["code.lock", "in_use"]


def test_a_sweep_where_no_copy_was_ever_taken_makes_nothing(tmp_path, monkeypatch):
    folder = tmp_path / "never-used"
    monkeypatch.setenv(code_copies.COPIES_DIR_ENV, str(folder))
    assert code_copies.sweep() == []
    assert code_copies.list_copies() == []
    assert not folder.exists()


@pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="needs a folder this user cannot write in",
)
def test_a_sweep_never_raises(folder, caplog):
    """Not even when it cannot open the folder's lock: it logs, and a later one tries."""
    code = _take()
    (folder / "code.lock").unlink()
    folder.chmod(0o500)
    try:
        with caplog.at_level("WARNING", logger=code_copies.__name__):
            assert code_copies.sweep() == []
    finally:
        folder.chmod(0o700)
    assert "Could not sweep" in caplog.text
    assert code.root.is_dir()


_NEEDS_PERMISSIONS = pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="needs a folder this user cannot write in",
)


@_NEEDS_PERMISSIONS
def test_a_sweep_that_may_not_change_the_folder_removes_nothing_and_says_so(
    folder, caplog
):
    """A copy that cannot be set aside and an in-use file that cannot be deleted (on
    Windows, a file a scanner holds open) are each left for a later sweep, with a line
    in the log, and the copy is not reported as removed."""
    code = _take()
    gone = _write_in_use(folder, code.key, pid=_free_pid(), started_ms=1)
    (folder / "in_use").chmod(0o500)
    folder.chmod(0o500)
    try:
        with caplog.at_level("WARNING", logger=code_copies.__name__):
            assert code_copies.sweep() == []
    finally:
        folder.chmod(0o700)
        (folder / "in_use").chmod(0o700)
    assert gone.exists() and code.root.is_dir()
    assert f"Could not delete {gone}" in caplog.text
    assert f"Could not remove the copy {code.root}" in caplog.text
    assert code_copies.sweep() == [code.key]  # the later sweep


@_NEEDS_PERMISSIONS
def test_a_sweep_that_cannot_list_the_folder_stops_and_says_so(folder, caplog):
    code = _take()
    folder.chmod(0o300)  # may enter and write, may not list
    try:
        with caplog.at_level("WARNING", logger=code_copies.__name__):
            assert code_copies.sweep() == []
    finally:
        folder.chmod(0o700)
    assert f"The sweep of {folder} stopped early" in caplog.text
    assert code.root.is_dir()


def test_a_file_where_a_copy_should_be_is_replaced(folder, monkeypatch):
    first = _take()
    shutil.rmtree(first.root)
    first.root.write_text("not a folder", encoding="utf-8")
    _fresh_process(monkeypatch)
    with code_copies.for_launch() as again:
        assert again == first and again.root.is_dir()
        assert _entries(folder) == sorted([first.key, "code.lock", "in_use"])


def test_copies_under_another_computers_id_are_never_touched(monkeypatch, package):
    monkeypatch.delenv(code_copies.COPIES_DIR_ENV, raising=False)
    mine = _take()
    assert mine.root.parent == code_copies.copies_dir(create=False)
    theirs = locations.CONFIG_DIR / "code" / "0ther0ther00" / mine.key
    shutil.copytree(mine.root, theirs)
    assert code_copies.sweep() == [mine.key]
    assert theirs.is_dir()


# --------------------------------------------------------------------------- #
# a process running from a copy
# --------------------------------------------------------------------------- #
def test_a_process_running_from_a_copy_uses_it_and_neither_copies_nor_sweeps(
    folder, monkeypatch
):
    """A coordinator starting a worker: its run's copy, whatever the checkout holds now."""
    code = _take()
    unused = folder / "0123456789abcdef"
    shutil.copytree(code.root, unused)
    code_package.use_package(monkeypatch, code.root / "detail")
    swept = []
    monkeypatch.setattr(
        code_copies, "_sweep_locked", lambda folder: swept.append(folder)
    )
    before = _entries(folder), _entries(folder / "in_use")

    assert code_copies.current_copy() == code
    with code_copies.for_launch() as running:
        assert running == code
        assert (_entries(folder), _entries(folder / "in_use")) == before
    assert swept == []
    assert unused.is_dir()


def test_outside_a_copy_there_is_no_current_copy(folder):
    assert code_copies.current_copy() is None


def sweep_calls(source: str) -> list[int]:
    """Lines of ``source`` that call a function named ``sweep``."""
    lines = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        called = node.func
        name = called.attr if isinstance(called, ast.Attribute) else None
        if isinstance(called, ast.Name):
            name = called.id
        if name == "sweep":
            lines.append(node.lineno)
    return lines


def test_no_process_of_a_run_sweeps():
    """Coordinators and workers may run old code for days; the sweep stays with the
    newest code on the computer."""
    executor = Path(detail.__file__).resolve().parent / "executor"
    found = {
        path.name: sweep_calls(path.read_text(encoding="utf-8-sig"))
        for path in sorted(executor.rglob("*.py"))
    }
    assert found, "no executor module was scanned"
    assert {name: lines for name, lines in found.items() if lines} == {}


def test_the_scan_finds_a_sweep_however_it_is_named():
    assert sweep_calls("from x import code_copies\ncode_copies.sweep()\n") == [2]
    assert sweep_calls("from x.code_copies import sweep\n\n\nsweep()\n") == [4]
    assert sweep_calls("sweeper = 1\nmy.sweep_all()\n") == []
