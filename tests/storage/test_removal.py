"""A delete removes all of an item, or says why not and leaves all of it.

**The class (#295).** *A folder deleted file by file, in place, where one refused file ends it
half-way.* On Windows a file that is open cannot be deleted. ``shutil.rmtree`` then stops with
the files before it already gone, and with ``ignore_errors=True`` it returns as if it had
worked. A run stayed listed after a delete that reported nothing.

**How it hid.** It takes a file open at that instant, on Windows only, and CI runs Linux. Where
the folder can be moved with its files open (POSIX), these tests refuse the move themselves.

The rule: an item's folder is deleted through ``storage/removal.py``, which moves it aside
first.
"""

import ast
import contextlib
import errno
import os
import re
import time
from pathlib import Path

import pytest

from detail.api._runner_modules import PIPELINE_RUNNERS
from detail.api.experiment import Experiment
from detail.core.errors import ItemInUseError
from detail.executor.runners import import_runner_modules
from detail.storage import analysis_runs
from detail.storage import datasets
from detail.storage import distill_runs
from detail.storage import export_runs
from detail.storage import models
from detail.storage import removal
from detail.storage import video
from tests import full_disk
from tests.experiments import write_video

import_runner_modules(PIPELINE_RUNNERS)


@pytest.fixture
def held(monkeypatch):
    """``with held(file):`` keeps every folder above ``file`` from moving, as a program that
    has it open does on Windows."""

    @contextlib.contextmanager
    def hold(file: Path):
        if os.name == "nt":
            with open(file, "rb"):
                yield
            return
        real = os.rename
        original = Path(file)

        def rename(src, dst):
            if Path(src) == original or Path(src) in original.parents:
                raise PermissionError(13, "open elsewhere", str(src))
            real(src, dst)

        with monkeypatch.context() as patched:
            patched.setattr(removal.os, "rename", rename)
            yield

    return hold


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(removal, "RETRY_S", 0.2)


def _files(root: Path) -> list[str]:
    """Every file under ``root`` but the ones that name a computer or a counter."""
    return sorted(
        rel
        for p in root.rglob("*")
        if p.is_file()
        and not (rel := p.relative_to(root).as_posix()).startswith(".lock")
        and not p.name.startswith(".ids")
        and not p.name.endswith(".lock")
    )


def _aside(root: Path) -> list[str]:
    return sorted(p.name for p in root.rglob("*") if removal.is_moved_aside(p.name))


# --- the items that are one folder ------------------------------------------- #
#: name -> (the item's folder, write its record, the delete a user reaches)
ONE_FOLDER = {
    "analysis": (
        analysis_runs.analysis_dir,
        analysis_runs.write_analysis_yaml,
        "delete_analysis",
    ),
    "dataset": (datasets.dataset_dir, datasets.write_dataset_yaml, "delete_dataset"),
    "model": (models.model_dir, models.write_model_yaml, "delete_model"),
    "export": (export_runs.export_dir, export_runs.write_export_yaml, "delete_export"),
    "distill": (distill_runs.run_dir, None, "delete_distill"),
}


def _item(proj, kind: str) -> Path:
    folder_of, write, _delete = ONE_FOLDER[kind]
    folder = folder_of(proj.dir, "x_01")
    record = {"id": "x_01", "status": "complete"}
    if write is None:
        distill_runs.write_run(proj.dir, "x_01", {**record, "stages": {}, "config": {}})
    else:
        folder.mkdir(parents=True)
        write(folder, record)
    (folder / "aaa.txt").write_text("first to go", encoding="utf-8")
    (folder / "sub").mkdir()
    (folder / "sub" / "worker.log").write_text("log", encoding="utf-8")
    return folder


@pytest.mark.parametrize("kind", sorted(ONE_FOLDER))
def test_a_delete_with_a_file_open_deletes_nothing_and_says_so(tmp_path, held, kind):
    proj = Experiment.create("p", tmp_path)
    folder = _item(proj, kind)
    before = _files(proj.dir)

    with held(folder / "sub" / "worker.log"):
        with pytest.raises(ItemInUseError) as refused:
            getattr(proj, ONE_FOLDER[kind][2])("x_01")

    said = str(refused.value)
    assert "x_01" in said and "Nothing was deleted" in said and "try again" in said
    if os.name == "nt":
        assert "sub/worker.log" in said
    assert _files(proj.dir) == before
    assert _aside(proj.dir) == []

    getattr(proj, ONE_FOLDER[kind][2])("x_01")
    assert not folder.exists() and _aside(proj.dir) == []


def test_a_file_that_is_closed_in_time_does_not_stop_a_delete(tmp_path, held):
    folder = tmp_path / "x"
    folder.mkdir()
    (folder / "f").write_text("x", encoding="utf-8")
    calls = []
    real = os.rename

    def rename(src, dst):
        calls.append(src)
        if len(calls) < 3:
            raise PermissionError(13, "open elsewhere", str(src))
        real(src, dst)

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(removal.os, "rename", rename)
        removal.remove_folder(folder, "x")
    assert not folder.exists()


def test_deleting_what_is_not_there_does_nothing(tmp_path):
    removal.remove_folder(tmp_path / "gone", "x")
    removal.remove_folder(tmp_path / "no" / "parent", "x")
    assert list(tmp_path.iterdir()) == []


def test_what_cannot_be_put_back_is_named_with_where_it_is(tmp_path, monkeypatch):
    folder = tmp_path / "det_01"
    folder.mkdir()
    (folder / "f").write_text("x", encoding="utf-8")
    real = os.rename

    def never_back(src, dst):
        if Path(dst) == folder:
            raise PermissionError(13, "open elsewhere", str(src))
        real(src, dst)

    monkeypatch.setattr(removal.os, "rename", never_back)
    with pytest.raises(ItemInUseError) as refused:
        with removal.removing("run run_001") as deleting:
            deleting.outputs(folder)
            raise OSError("disk full")
    said = str(refused.value)
    [holder] = [p for p in tmp_path.iterdir()]
    assert "Nothing was deleted" not in said
    assert str(folder) in said and str(holder / "det_01") in said
    assert (holder / "det_01" / "f").read_text(encoding="utf-8-sig") == "x"


# --- leftovers ----------------------------------------------------------------- #
def test_a_folder_another_delete_may_put_back_is_never_cleared(tmp_path):
    folder, other = tmp_path / "det_01", tmp_path / "det_02"
    for each in (folder, other):
        each.mkdir()
        (each / "f").write_text("x", encoding="utf-8")
    with pytest.raises(RuntimeError):
        with removal.removing("a") as first:
            first.outputs(folder)
            removal.remove_folder(folder, "b")  # the same item, from another window
            removal.remove_folder(other, "c")  # another item beside it
            removal.clear_leftovers(tmp_path)
            raise RuntimeError("the first delete changes its mind")
    assert (folder / "f").read_text(encoding="utf-8-sig") == "x"
    assert _aside(tmp_path) == []


def test_the_next_delete_clears_what_an_earlier_one_could_not(tmp_path, monkeypatch):
    first, second = tmp_path / "a", tmp_path / "b"
    first.mkdir(), second.mkdir()
    with monkeypatch.context() as patched:
        patched.setattr(removal.shutil, "rmtree", lambda *a, **k: None)
        removal.remove_folder(first, "a")
    assert not first.exists()
    assert [n.startswith(".removed-a-") for n in _aside(tmp_path)] == [True]
    removal.remove_folder(second, "b")
    assert _aside(tmp_path) == []


# --- the refusals that are not about an open file ------------------------------ #
def test_a_folder_that_may_not_be_changed_is_said_as_that(tmp_path, monkeypatch):
    folder = tmp_path / "x"
    folder.mkdir()

    def refuse(self, *_args, **_kwargs):
        raise PermissionError(13, "Permission denied", str(self))

    monkeypatch.setattr(removal.Path, "mkdir", refuse)
    with pytest.raises(ItemInUseError, match="may not change the folder it is in"):
        removal.remove_folder(folder, "x")
    assert folder.is_dir()


def test_a_link_is_refused_and_what_it_leads_to_is_kept(tmp_path):
    target = tmp_path / "elsewhere"
    target.mkdir()
    (target / "keep").write_text("x", encoding="utf-8")
    link = tmp_path / "linked"
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)
    with pytest.raises(ItemInUseError, match="is a link or a mounted drive"):
        removal.remove_folder(link, "x")
    assert (link / "keep").is_file() and _aside(tmp_path) == []


def test_the_wait_is_one_wait_however_many_folders(tmp_path, monkeypatch):
    monkeypatch.setattr(removal, "RETRY_S", 0.4)
    folders = [tmp_path / f"r{i}" for i in range(6)]
    for each in folders:
        each.mkdir()
    real = os.rename
    slow = {}

    def rename(src, dst):
        # Each of the six is let go only 0.1 s after it is first asked for.
        since = slow.setdefault(src, time.monotonic())
        if Path(src) in folders and time.monotonic() - since < 0.1:
            raise PermissionError(13, "open elsewhere", str(src))
        real(src, dst)

    monkeypatch.setattr(removal.os, "rename", rename)
    with pytest.raises(ItemInUseError):
        with removal.removing("run") as deleting:
            deleting.outputs(*folders)
    assert all(each.is_dir() for each in folders)


# --- not an open file ----------------------------------------------------------- #
def _own_and_outputs(root: Path) -> tuple[Path, list[Path]]:
    own, outputs = root / "runs" / "run_001", [root / "a" / "o", root / "b" / "o"]
    for each in (own, *outputs):
        each.mkdir(parents=True)
        (each / "kept.txt").write_text("x", encoding="utf-8")
    return own, outputs


def _refused(own: Path, outputs: list[Path]) -> str:
    """Delete them, expecting a refusal that leaves every file; the message."""
    updated = []
    with pytest.raises(ItemInUseError) as refused:
        with removal.removing("run run_001") as r:
            r.own_folder(own)
            r.outputs(*outputs)
            updated.append(True)
    assert not updated
    assert all((each / "kept.txt").is_file() for each in (own, *outputs))
    text = str(refused.value)
    assert "Nothing was deleted" in text
    return text


@pytest.mark.parametrize("which", ["own", "its parent", "the last output"])
def test_a_folder_of_someone_else_stops_the_delete_before_anything_moves(
    tmp_path, monkeypatch, which
):
    own, outputs = _own_and_outputs(tmp_path)
    blocked = {
        "own": own,
        "its parent": own.parent,
        "the last output": outputs[-1],
    }[which]
    monkeypatch.setattr(
        removal,
        "_may_not_change",
        lambda f: blocked if blocked in (f, f.parent) else None,
    )
    monkeypatch.setattr(removal, "_owner", lambda f: "ana")
    moved = []
    real = os.rename
    monkeypatch.setattr(
        removal.os, "rename", lambda a, b: (a == b or moved.append(a), real(a, b))
    )
    text = _refused(own, outputs)
    assert str(blocked) in text and "belongs to ana" in text and "is open" not in text
    assert moved == []


@pytest.mark.skipif(
    os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0,
    reason="needs permissions that bind this account: not on Windows, not as root",
)
@pytest.mark.parametrize("which", ["own", "its parent", "the last output"])
def test_a_folder_without_write_permission_is_said_as_that(tmp_path, which):
    own, outputs = _own_and_outputs(tmp_path)
    blocked = {
        "own": own,
        "its parent": own.parent,
        "the last output": outputs[-1],
    }[which]
    blocked.chmod(0o555)
    try:
        text = _refused(own, outputs)
    finally:
        blocked.chmod(0o755)
    assert str(blocked) in text and "belongs to" in text


def test_a_refusal_with_no_open_file_found_names_both_causes(tmp_path, monkeypatch):
    own, outputs = _own_and_outputs(tmp_path)

    def rename(src, dst):
        if Path(src).is_dir():
            raise PermissionError(13, "refused", str(src))

    monkeypatch.setattr(removal.os, "rename", rename)
    text = _refused(own, outputs)
    assert "is open" in text and "permissions" in text


def test_a_drive_that_gives_no_locks_is_refused_and_not_waited_for(
    tmp_path, monkeypatch
):
    own, outputs = _own_and_outputs(tmp_path)
    tries = []

    def never(fd):
        tries.append(fd)
        assert len(tries) < 1000, "waits for good"
        return False

    monkeypatch.setattr(removal.atomic, "try_lock", never)
    assert "lock" in _refused(own, outputs)
    assert _aside(tmp_path) == []


def test_files_that_could_not_be_cleared_are_a_warning_that_names_them(
    tmp_path, monkeypatch, caplog
):
    folder = tmp_path / "x_01"
    folder.mkdir()
    monkeypatch.setattr(removal.shutil, "rmtree", lambda *a, **k: None)
    removal.remove_folder(folder, "model x_01")
    [name] = [n for n in os.listdir(tmp_path) if n.startswith(removal.REMOVED)]
    assert [r.levelname for r in caplog.records if name in r.getMessage()] == [
        "WARNING"
    ]


# --- only what Detail made is ever cleared -------------------------------------- #
@pytest.mark.parametrize(
    "name, inside, marked",
    [
        (".removed-old-abc123", ["old"], False),  # the name alone
        (".removed-old-abc123", ["old", "thesis.docx"], True),  # something put in it
        (".removed-old-abc123", ["photos"], True),  # not the folder it names
        (".removed-old", ["old"], True),
        (".removed-old-abc12", ["old"], True),
        (".removed-old-ABCXYZ", ["old"], True),
        ("removed-old-abc123", ["old"], True),
        (".removed-old-abc123 copy", ["old"], True),
    ],
)
def test_a_folder_that_only_looks_like_a_leftover_is_kept(
    tmp_path, name, inside, marked
):
    look_alike = tmp_path / name
    for each in inside:
        (look_alike / each).mkdir(parents=True)
        (look_alike / each / "mine.txt").write_text("x", encoding="utf-8")
    if marked:
        (look_alike / removal._MARKER).touch()
    before = sorted(p.as_posix() for p in look_alike.rglob("*"))
    experiment = tmp_path / "exp"
    experiment.mkdir()
    removal.remove_folder(experiment, "experiment exp")
    removal.clear_leftovers(tmp_path)
    assert sorted(p.as_posix() for p in look_alike.rglob("*")) == before
    assert not experiment.exists()


def test_a_leftover_cleared_in_part_is_cleared_by_the_next_delete(
    tmp_path, monkeypatch
):
    folder = tmp_path / "a"
    folder.mkdir()
    (folder / "one").touch(), (folder / "two").touch()

    def in_part(path, **_kwargs):
        (Path(path) / "one").unlink(missing_ok=True)

    with monkeypatch.context() as patched:
        patched.setattr(removal.shutil, "rmtree", in_part)
        removal.remove_folder(folder, "a")
    assert len(_aside(tmp_path)) == 1
    removal.clear_leftovers(tmp_path)
    assert _aside(tmp_path) == []


# --- what Detail itself has open ------------------------------------------------ #
def test_a_video_this_process_shows_does_not_stop_its_delete(tmp_path):
    """A page keeps the video of the frame it shows open for two seconds."""
    folder = tmp_path / "recording_001"
    folder.mkdir()
    clip = write_video(folder / "part_000.mp4")
    elsewhere = write_video(tmp_path / "other.mp4")
    cursors = [
        video.FrameCursor(each, timestamps=video.generate_timestamps(each, 10))
        for each in (clip, elsewhere)
    ]
    for cursor in cursors:
        assert cursor.frame(0) is not None and cursor.is_open
    removal.remove_folder(folder, "recording a")
    assert [c.is_open for c in cursors] == [False, True]
    assert not folder.exists() and _aside(tmp_path) == []
    cursors[1].close()


# --- more than one folder of its own, and what follows --------------------------- #
def test_what_follows_a_delete_runs_once_the_item_is_gone(tmp_path, monkeypatch):
    run, recording = tmp_path / "run", tmp_path / "recording"
    run.mkdir(), recording.mkdir()
    seen = []
    real = removal._clear
    monkeypatch.setattr(
        removal, "_clear", lambda holder: seen.append("cleared") or real(holder)
    )
    with removal.removing("recording a") as r:
        r.own_folder(run, recording)
        r.when_gone(lambda: seen.append((run.exists(), recording.exists())))
    assert seen[0] == (False, False) and seen[1:] == ["cleared", "cleared"]


def test_a_refused_delete_does_not_do_what_follows(tmp_path, held):
    folder = tmp_path / "a"
    folder.mkdir()
    (folder / "f").touch()
    seen = []
    with held(folder / "f"), pytest.raises(ItemInUseError):
        with removal.removing("a") as r:
            r.own_folder(folder)
            r.when_gone(lambda: seen.append(1))
    assert seen == [] and folder.is_dir()


# --- the guard ------------------------------------------------------------------ #
def _deletes_in_place(source: str) -> set[str]:
    """The functions of ``source`` named as a delete or a remove that call ``rmtree`` themselves."""
    found = set()

    def walk(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                walk(child, f"{prefix}{child.name}.")
            elif isinstance(child, ast.FunctionDef):
                calls = {
                    getattr(call.func, "attr", getattr(call.func, "id", None))
                    for call in ast.walk(child)
                    if isinstance(call, ast.Call)
                }
                if (
                    re.match(r"_*(delete|remove)(_|$)", child.name)
                    and "rmtree" in calls
                ):
                    found.add(prefix + child.name)

    walk(ast.parse(source), "")
    return found


def test_every_delete_of_an_item_moves_it_aside_first():
    root = Path(removal.__file__).resolve().parents[2]
    found = {
        f"{path.relative_to(root).as_posix()}::{name}"
        for path in (root / "detail").rglob("*.py")
        for name in _deletes_in_place(path.read_text(encoding="utf-8-sig"))
    }
    assert found == set(), "delete through storage/removal.py"


def test_the_scan_finds_a_delete_in_place():
    source = "class A:\n    def delete_x(self):\n        shutil.rmtree(p)\n"
    assert _deletes_in_place(source) == {"A.delete_x"}
    assert (
        _deletes_in_place("def delete_x():\n    removal.remove_folder(p, w)\n") == set()
    )


# --- a full disk ------------------------------------------------------------------ #
def test_an_item_can_be_deleted_on_a_full_disk(tmp_path, monkeypatch):
    """Deleting is how a user gets space back, so it may not need any."""
    item = tmp_path / "item"
    item.mkdir()
    (item / "a").write_text("x", encoding="utf-8")
    with monkeypatch.context() as full:
        full_disk.fill(full)
        with pytest.raises(OSError):  # the stand-in does refuse
            (tmp_path / "probe").write_bytes(b"x")
        removal.remove_folder(item, "x")
    assert os.listdir(tmp_path) == ["probe"]


def test_a_marker_that_cannot_be_made_leaves_no_folder_behind(tmp_path, monkeypatch):
    item = tmp_path / "item"
    item.mkdir()

    def touch(self, *_a, **_k):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(Path, "touch", touch)
    with pytest.raises(ItemInUseError, match="the disk is full.*Nothing was deleted"):
        removal.remove_folder(item, "x")
    assert os.listdir(tmp_path) == ["item"]


def test_a_record_somebody_wrote_since_is_not_put_back_over(tmp_path):
    record = tmp_path / "record"
    record.write_bytes(b"old")
    with pytest.raises(ItemInUseError, match="no longer named in .*record"):
        with removal.removing("x") as deleting:
            with deleting.restorable(record):
                record.write_bytes(b"edited")
            record.write_bytes(b"somebody else's")
            raise RuntimeError("a later record failed")
    assert record.read_bytes() == b"somebody else's"
    assert os.listdir(tmp_path) == ["record"]
