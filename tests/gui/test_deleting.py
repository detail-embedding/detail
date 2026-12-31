"""Deleting from a page: off the UI thread, refused in a box, and possible again.

What a delete does to the files is ``tests/storage/test_removal.py`` and
``tests/api/test_run_delete.py``.
"""

import os
import threading

import pytest

pytest.importorskip("PyQt6")

from detail.api.experiment import Experiment  # noqa: E402
from detail.gui import pages  # noqa: E402
from detail.storage import removal  # noqa: E402
from tests.api.test_run_delete import _run  # noqa: E402
from tests.gui.conftest import drain_busy_calls  # noqa: E402
from tests.gui.conftest import drain_until  # noqa: E402
from tests.gui.conftest import pump_for  # noqa: E402


@pytest.fixture
def boxes(monkeypatch):
    """Every question is answered yes; what is said in an error box is kept."""
    said = []
    monkeypatch.setattr(
        pages.QMessageBox,
        "question",
        lambda *a, **k: pages.QMessageBox.StandardButton.Yes,
    )
    monkeypatch.setattr(
        pages.QMessageBox,
        "critical",
        lambda _p, title, text: said.append((title, text)),
    )
    return said


def test_a_refused_delete_says_so_and_the_page_can_try_again(
    qapp, tmp_path, boxes, monkeypatch
):
    monkeypatch.setattr(removal, "RETRY_S", 0.1)
    proj = Experiment.create("p", tmp_path)
    outputs, own = _run(proj)
    real, held, threads = os.rename, [outputs[-1]], []

    def rename(src, dst):
        threads.append(threading.current_thread())
        if src in held:
            raise PermissionError(13, "open elsewhere", str(src))
        real(src, dst)

    monkeypatch.setattr(removal.os, "rename", rename)
    left = []
    page = pages.RunDetailPage(proj, "run_001", on_deleted=lambda: left.append(1))
    page._delete()
    drain_busy_calls(qapp)
    [(title, text)] = boxes
    assert title == "Delete run" and "Nothing was deleted" in text
    assert left == [] and own.is_dir() and all(o.is_dir() for o in outputs)

    held.clear()
    page._delete()
    drain_busy_calls(qapp)
    assert left == [1] and len(boxes) == 1 and not own.exists()
    assert threading.main_thread() not in threads


def test_a_run_whose_outputs_are_gone_has_a_page_and_can_be_deleted(
    qapp, tmp_path, boxes
):
    """What a delete that died leaves: the run is listed, its outputs are moved aside."""
    proj = Experiment.create("p", tmp_path)
    outputs, own = _run(proj)
    for out in outputs:
        holder = out.with_name(f"{removal.REMOVING}{out.name}-abc123")
        holder.mkdir()
        (holder / removal._MARKER).touch()
        os.rename(out, holder / out.name)

    again = Experiment.open(proj.dir)
    left = []
    page = pages.RunDetailPage(again, "run_001", on_deleted=lambda: left.append(1))
    page.show()
    drain_busy_calls(qapp)
    assert boxes == []
    page._delete()
    drain_busy_calls(qapp)
    assert left == [1] and boxes == [] and not own.exists()
    assert not [p for p in proj.dir.rglob("*") if removal.is_moved_aside(p.name)]


def test_deleting_the_open_experiment_is_not_taken_for_a_take_over(
    qapp, tmp_path, boxes, monkeypatch
):
    """The app checks every few seconds that it still holds its experiment. While a large
    one is being cleared it holds nothing: the check must not say another computer has it.
    """
    from detail.gui.app import MainWindow
    from detail.storage import locations

    monkeypatch.setattr(locations, "experiments_root", lambda: tmp_path)
    warned = []
    monkeypatch.setattr(
        pages.QMessageBox, "warning", lambda *a, **k: warned.append(a[1:])
    )
    window = MainWindow()
    window._status_timer.stop()
    proj = Experiment.create("p", tmp_path)
    assert window._open_experiment(Experiment(proj.dir)) is True
    checking, checked = threading.Event(), threading.Event()
    real = removal._clear

    def clear(holder):
        checking.set()
        assert checked.wait(30)
        return real(holder)

    monkeypatch.setattr(removal, "_clear", clear)
    page = window._content.widget(0)
    page._delete_experiment()
    assert checking.wait(30)
    window._check_status()
    drain_until(qapp, lambda: not window._status_call.isRunning())
    pump_for(qapp, 50)
    assert warned == [] and window._experiment is not None
    checked.set()
    drain_busy_calls(qapp)
    assert warned == [] and boxes == [] and window._experiment is None
    assert not proj.dir.exists()
    window._status_timer.stop()


def test_a_recording_whose_stream_lost_its_files_opens_and_can_drop_it(
    qapp, tmp_path, boxes
):
    """What a delete that died leaves: the stream is listed and its folder is not there."""
    from tests.api.test_item_deletes import _stream

    proj = Experiment.create("p", tmp_path)
    recording = proj.create_recording("rec")
    folder = _stream(recording, tmp_path)
    holder = folder.with_name(f"{removal.REMOVING}{folder.name}-abc123")
    holder.mkdir()
    (holder / removal._MARKER).touch()
    os.rename(folder, holder / folder.name)
    page = pages.RecordingDetailPage(recording, experiment=proj)
    page.show()
    drain_busy_calls(qapp)
    recording.delete_stream("events")
    assert boxes == [] and not holder.exists()
