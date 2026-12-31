"""Deleting a recording, a whole experiment, and what a recording or the user's library holds.

The class is in ``tests/storage/test_removal.py`` (#295): with a file open elsewhere, all of
the item stays and the message says so. The scan there refuses a delete that goes another way.
"""

import errno
import os
import threading
from pathlib import Path

import pytest

from detail.api.experiment import Experiment
from detail.core.errors import ItemInUseError
from detail.models import imported
from detail.storage import comparisons
from detail.storage import experiment_lock
from detail.storage import metadata
from detail.storage import recording as recording_store
from detail.storage import removal
from detail.storage import runs
from detail.storage import skeleton_library
from detail.storage import streams
from tests import full_disk
from tests.api.test_recording_streams import _src_files
from tests.api.test_run_delete import _run
from tests.api.test_run_delete import held  # noqa: F401 — a fixture
from tests.api.test_run_delete import quick  # noqa: F401 — a fixture


def _bytes(root: Path) -> dict[str, bytes]:
    """Every file under ``root``, but the lock's and the counters', which any use rewrites."""
    return {
        rel: p.read_bytes()
        for p in root.rglob("*")
        if p.is_file()
        and not (rel := p.relative_to(root).as_posix()).startswith(".")
        and not p.name.startswith(".ids")
        and not p.name.endswith(".lock")
    }


def _aside(root: Path) -> list[str]:
    return [p.name for p in root.rglob("*") if removal.is_moved_aside(p.name)]


# --- a recording ---------------------------------------------------------------- #
def test_a_recording_with_a_file_open_keeps_its_place_everywhere(
    tmp_path, held  # noqa: F811
):
    proj = Experiment.create("p", tmp_path)
    outputs, _own = _run(proj)
    recording = proj.recordings[0]
    metadata.add_column(proj.dir, "group")
    metadata.upsert_row(proj.dir, recording.id, {"group": "a"})
    before = _bytes(proj.dir)
    with held(outputs[0] / "job.json"):
        with pytest.raises(ItemInUseError) as refused:
            proj.delete_recording(recording.id)
    assert "recording rec 0" in str(refused.value)
    assert "Nothing was deleted" in str(refused.value)
    assert _bytes(proj.dir) == before and _aside(proj.dir) == []

    proj.delete_recording(recording.id)
    assert recording.id not in [r.id for r in proj.recordings]
    [record] = proj.processing_runs
    assert recording.id not in record["recording_ids"]
    assert recording.id not in record["per_recording"]
    assert _aside(proj.dir) == []


def test_a_run_left_with_no_recording_goes_with_it_or_stops_the_delete(
    tmp_path, held  # noqa: F811
):
    proj = Experiment.create("p", tmp_path)
    _outputs, own = _run(proj, n=1)
    [recording] = proj.recordings
    before = _bytes(proj.dir)
    with held(own / runs.RUN_FILENAME), pytest.raises(ItemInUseError):
        proj.delete_recording(recording.id)
    assert _bytes(proj.dir) == before
    proj.delete_recording(recording.id)
    assert proj.recordings == [] and proj.processing_runs == []
    assert not own.exists() and _aside(proj.dir) == []


def test_a_recording_opened_at_the_last_moment_stays_listed_and_can_be_deleted(
    tmp_path, monkeypatch
):
    proj = Experiment.create("p", tmp_path)
    _run(proj)
    recording = proj.recordings[0]
    real = os.rename

    def rename(src, dst):
        if Path(src) == recording.dir and Path(dst) != recording.dir:
            raise PermissionError(13, "opened meanwhile", str(src))
        real(src, dst)

    with monkeypatch.context() as patched:
        patched.setattr(removal.os, "rename", rename)
        with pytest.raises(ItemInUseError) as refused:
            proj.delete_recording(recording.id)
    assert "its place in the runs" in str(refused.value)
    assert "Nothing was deleted" not in str(refused.value)
    assert recording.id in [r.id for r in proj.recordings]
    proj.delete_recording(recording.id)
    assert recording.id not in [r.id for r in proj.recordings]


# --- a whole experiment --------------------------------------------------------- #
def test_an_experiment_with_a_file_open_stays_whole_and_held(
    tmp_path, held  # noqa: F811
):
    home = tmp_path / "studies"
    proj = Experiment.create("p", home)
    outputs, _own = _run(proj)
    experiment_lock.hold(proj.dir)
    before = _bytes(proj.dir)
    with held(outputs[1] / "job.json"):
        with pytest.raises(ItemInUseError, match="Nothing was deleted"):
            proj.delete()
    assert _bytes(proj.dir) == before
    assert os.listdir(home) == [proj.dir.name]
    assert experiment_lock.held_here(proj.dir)
    proj.close()


def test_an_experiment_is_let_go_of_before_its_files_are_cleared(tmp_path, monkeypatch):
    """Clearing the videos of a large one takes minutes. The lock's keeper must not find
    the folder gone meanwhile, and nothing of it may be left in the user's own folder.
    """
    home = tmp_path / "studies"
    proj = Experiment.create("p", home)
    experiment_lock.hold(proj.dir)
    (home / "my notes").mkdir()
    seen = []
    real = removal._clear

    def clear(holder):
        seen.append((proj.dir.exists(), experiment_lock._key(proj.dir)))
        assert experiment_lock._key(proj.dir) not in experiment_lock._holds
        experiment_lock.LockKeeper.refresh_all()
        return real(holder)

    monkeypatch.setattr(removal, "_clear", clear)
    proj.delete()
    assert seen and seen[0][0] is False
    assert os.listdir(home) == ["my notes"]
    again = Experiment.create("p", home)
    assert again.dir == proj.dir and again.recordings == []
    again.close()


def test_an_experiment_that_is_a_link_is_refused_and_kept(tmp_path):
    real = Experiment.create("p", tmp_path / "disk")
    real.create_recording("rec")
    real.close()
    link = tmp_path / "linked"
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(real.dir), str(link))
    else:
        link.symlink_to(real.dir, target_is_directory=True)
    before = _bytes(real.dir)
    with pytest.raises(ItemInUseError, match="is a link or a mounted drive"):
        Experiment(link).delete()
    assert _bytes(real.dir) == before


def test_an_experiment_in_a_folder_that_may_not_be_changed_is_refused(
    tmp_path, monkeypatch
):
    proj = Experiment.create("p", tmp_path / "shared")
    before = _bytes(proj.dir)
    monkeypatch.setattr(removal, "_may_not_change", lambda folder: folder.parent)
    with pytest.raises(ItemInUseError, match="your account may not change"):
        proj.delete()
    assert _bytes(proj.dir) == before


# --- what a recording holds ------------------------------------------------------ #
def _stream(recording, tmp_path, name="events") -> Path:
    data, program = _src_files(tmp_path)
    recording.add_stream(
        name, raw_path=data, importer="medpc", aux_paths={"program": program}
    )
    return streams.stream_dir(recording.dir, name)


def test_a_stream_with_a_file_open_stays_with_its_entry(tmp_path, held):  # noqa: F811
    recording = Experiment.create("p", tmp_path).create_recording("rec")
    folder = _stream(recording, tmp_path)
    before = _bytes(recording.dir)
    with held(folder / "raw" / "subject.txt"):
        with pytest.raises(ItemInUseError, match="Could not delete stream events"):
            recording.delete_stream("events")
    assert _bytes(recording.dir) == before
    recording.delete_stream("events")
    assert not folder.exists() and _aside(recording.dir) == []
    assert (
        recording_store.read_recording(recording.dir)[recording_store.STREAMS_LIST]
        == []
    )


def _region(x: float) -> list:
    return [(0, [(x, 0.0), (1.0, 0.0), (1.0, 1.0)])]


@pytest.mark.parametrize("change", ["save", "clear"])
def test_replacing_regions_with_one_open_keeps_them_all(
    tmp_path, held, change  # noqa: F811
):
    """**Save all** deletes every region and writes the new set. With the second one's file
    open in a spreadsheet, the first was gone and the new set not written."""
    recording = Experiment.create("p", tmp_path).create_recording("rec")
    if change == "save":
        ids = recording.set_rois(
            [{"name": n, "keyframes": _region(x)} for n, x in (("a", 0.0), ("b", 0.1))]
        )
        folder = recording.dir / "rois"

        def act():
            return recording.set_rois([{"name": "c", "keyframes": _region(0.2)}])

    else:
        ids = [recording.define_arena(n, _region(0.0)) for n in ("a", "b")]
        folder, act = recording.dir / "arenas", recording.clear_arenas
    before = _bytes(recording.dir)
    [table] = [p for p in (folder / ids[1]).iterdir() if p.is_file()]
    with held(table), pytest.raises(ItemInUseError, match="Nothing was deleted"):
        act()
    assert _bytes(recording.dir) == before
    act()
    left = recording_store.read_recording(recording.dir)[folder.name]
    assert [e["name"] for e in left] == (["c"] if change == "save" else [])
    assert _aside(recording.dir) == []


# --- items that are one folder ---------------------------------------------------- #
@pytest.mark.parametrize("kind", ["comparison", "skeleton", "imported model"])
def test_an_item_with_a_file_open_stays_whole(tmp_path, held, kind):  # noqa: F811
    folder, delete = {
        "comparison": (
            comparisons.comparison_dir(tmp_path, "cmp_01"),
            lambda: comparisons.delete_comparison(tmp_path, "cmp_01"),
        ),
        "skeleton": (
            skeleton_library.skeleton_dir("skel_99"),
            lambda: skeleton_library.remove("skel_99"),
        ),
        "imported model": (imported.model_dir("m_99"), lambda: imported.remove("m_99")),
    }[kind]
    folder.mkdir(parents=True)
    for name in ("a.txt", "b.txt"):
        (folder / name).write_text("x", encoding="utf-8")
    with held(folder / "b.txt"), pytest.raises(ItemInUseError):
        delete()
    assert sorted(os.listdir(folder)) == ["a.txt", "b.txt"]
    delete()
    assert not folder.exists() and _aside(folder.parent) == []


# --- a disk that fills up between two records --------------------------------------- #
def _delete_run(proj):
    proj.delete_run("run_001")


def _delete_recording(proj):
    proj.delete_recording(proj.recordings[0].id)


@pytest.mark.parametrize("delete", [_delete_run, _delete_recording])
@pytest.mark.parametrize("refused", [0, 1])
def test_a_record_that_cannot_be_written_puts_everything_back(
    tmp_path, monkeypatch, delete, refused
):
    """The disk has no room for one record. The ones written before it get their text
    back, so *Nothing was deleted* is true."""
    proj = Experiment.create("p", tmp_path)
    _run(proj)
    metadata.upsert_row(proj.dir, proj.recordings[0].id, {"group": "a"})
    before = _bytes(proj.dir)
    with monkeypatch.context() as full:
        asked = full_disk.fill(full, lambda n: n == refused)
        with pytest.raises(ItemInUseError) as said:
            delete(proj)
    assert refused in asked
    assert "the disk is full" in str(said.value)
    assert "Nothing was deleted" in str(said.value)
    assert _bytes(proj.dir) == before and _aside(proj.dir) == []
    delete(proj)
    assert _aside(proj.dir) == []


def _entry(recording, entry_id: str) -> None:
    def add(data):
        data.setdefault("embedding_runs", []).append(
            {"id": entry_id, "status": "complete"}
        )

    recording_store.update_recording(recording.dir, add)


def _entries(recording) -> list[str]:
    data = recording_store.read_recording(recording.dir)
    return [e["id"] for e in data.get("embedding_runs", [])]


def test_a_run_recorded_between_the_edit_and_the_failure_is_kept(tmp_path, monkeypatch):
    """A worker finishes and adds its run to the first recording, whose entry of the deleted
    run is already gone; then the second recording cannot be written."""
    proj = Experiment.create("p", tmp_path)
    _run(proj)
    first, second = proj.recordings[:2]
    real = recording_store.remove_run_entry

    def remove(recording_dir, *args):
        if Path(recording_dir) == second.dir:
            _entry(first, "emb_09")
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(recording_dir, *args)

    with monkeypatch.context() as patched:
        patched.setattr(recording_store, "remove_run_entry", remove)
        with pytest.raises(ItemInUseError, match="no longer named in"):
            _delete_run(proj)
    assert _entries(first) == ["emb_09"]
    _delete_run(proj)
    assert _entries(first) == ["emb_09"] and proj.processing_runs == []


@pytest.mark.parametrize("moment", ["edit", "put-back"])
def test_a_writer_waits_while_an_entry_is_taken_out_or_put_back(
    tmp_path, monkeypatch, moment
):
    """Its entry would be lost without a word: written after the text was read and before
    the text is written over it."""
    proj = Experiment.create("p", tmp_path)
    _run(proj)
    first, second = proj.recordings[:2]
    record = first.dir / recording_store.RECORDING_FILENAME
    writer = threading.Thread(target=_entry, args=(first, "emb_09"))
    reads, waited = [], []
    read, remove = removal._text_of, recording_store.remove_run_entry

    def text_of(path):
        text = read(path)
        if path == record:
            reads.append(path)
            # The readings before and after the edit, then the one before the put-back.
            if len(reads) == (1 if moment == "edit" else 3):
                writer.start()
                writer.join(0.5)
                waited.append(writer.is_alive())
        return text

    def fails_at_the_second(recording_dir, *args):
        if Path(recording_dir) == second.dir:
            if moment == "edit":
                writer.join(30)  # it gets its turn between the edit and the failure
            raise OSError(errno.ENOSPC, "No space left on device")
        return remove(recording_dir, *args)

    with monkeypatch.context() as patched:
        patched.setattr(removal, "_text_of", text_of)
        patched.setattr(recording_store, "remove_run_entry", fails_at_the_second)
        with pytest.raises(ItemInUseError):
            _delete_run(proj)
    writer.join(30)
    assert waited == [True]
    assert _entries(first) == ["emb_09"]


def test_a_record_that_cannot_be_put_back_is_named_and_the_delete_can_finish(
    tmp_path, monkeypatch
):
    proj = Experiment.create("p", tmp_path)
    outputs, _own = _run(proj)
    with monkeypatch.context() as full:
        full_disk.fill(full, lambda n: n >= 1)
        with pytest.raises(ItemInUseError) as said:
            _delete_run(proj)
    assert "Nothing was deleted" not in str(said.value)
    assert "Its files are all still there" in str(said.value)
    assert recording_store.RECORDING_FILENAME in str(said.value)
    assert all(out.is_dir() for out in outputs)
    assert [r["id"] for r in proj.processing_runs] == ["run_001"]
    _delete_run(proj)
    assert proj.processing_runs == [] and not any(out.exists() for out in outputs)
