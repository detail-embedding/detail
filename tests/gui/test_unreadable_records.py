"""What a screen shows for a record it cannot read (#152), through the real entry points.

The class, its causes and the source scan are in ``tests/api/test_unreadable_records.py``. This
file holds the screens: the experiment opens in the main window; the Recordings table has a row
saying which recording cannot be read, and a double-click explains it; the overview counts it;
every picker greys it so no run is launched over it; and Home has a card for an experiment whose
``config.yaml`` cannot be read, beside the cards for the rest.
"""

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QLabel, QListWidget

from detail.api.experiment import Experiment
from detail.gui import unreadable as unreadable_ui
from detail.gui.recording_items import (
    fill_recording_list,
    fill_sampling_list,
    offer_recordings,
    select_recording_ids,
    selected_recording_ids,
)
from detail.storage import recording as recording_store
from tests.gui.conftest import drain_busy_calls, drain_until

BROKEN_ID = "recording_002"


@pytest.fixture
def broken(tmp_path):
    """Two recordings, the second's ``recording.yaml`` a sync tool's conflict."""
    experiment = Experiment.create("study", tmp_path)
    experiment.create_recording("recording_001").set_name("Tank A")
    experiment.create_recording(BROKEN_ID).set_name("Tank B")
    target = experiment.dir / "recordings" / BROKEN_ID / "recording.yaml"
    target.write_text(
        f"<<<<<<< HEAD\n{target.read_text(encoding='utf-8-sig')}=======\n",
        encoding="utf-8",
    )
    recording_store.clear_recording_cache()
    return Experiment.open(experiment.dir)


def _rows(view) -> list[str]:
    model = view.model()
    return [model.index(r, 0).data() for r in range(model.rowCount())]


def test_the_experiment_opens_and_the_recordings_page_says_which(qapp, broken):
    from detail.gui.app import MainWindow
    from detail.gui.pages import ExperimentRecordingsPage

    window = MainWindow()
    window._open_experiment(broken)  # raised on the first reconcile before #152
    node = window._top_node("recordings")
    window._on_tree_click(node, 0)
    page = window._content.currentWidget()
    assert isinstance(page, ExperimentRecordingsPage)
    assert drain_until(qapp, lambda: not page._reading), "the table never filled"
    rows = _rows(page._table.view)
    assert rows == ["Tank A", unreadable_ui.row_label(page._unreadable[BROKEN_ID])]
    # The rail lists the readable recording, then the unreadable one, muted, with why.
    assert drain_until(qapp, lambda: node.childCount() == 2), "the rail never filled"
    assert node.child(0).text(0) == "Tank A"
    assert node.child(1).text(0) == f"{BROKEN_ID} — cannot be read"
    assert "recording.yaml" in node.child(1).toolTip(0)


def test_an_unreadable_row_carries_why_and_a_double_click_explains_it(
    qapp, broken, monkeypatch
):
    from detail.gui.pages import ExperimentRecordingsPage

    opened, explained = [], []
    monkeypatch.setattr(
        unreadable_ui.UnreadableDialog,
        "exec",
        lambda self: explained.append(self._entry.id) or 0,
    )
    page = ExperimentRecordingsPage(broken, on_open=opened.append)
    drain_busy_calls(qapp)
    model = page._table.view.model()
    broken_row = _rows(page._table.view).index(
        unreadable_ui.row_label(page._unreadable[BROKEN_ID])
    )
    tip = model.item(broken_row, 0).toolTip()
    assert tip.startswith(f"recordings/{BROKEN_ID}/recording.yaml cannot be read: line")

    page._open_row(model.index(broken_row, 0))
    page._open_row(model.index(1 - broken_row, 0))
    assert explained == [BROKEN_ID]
    assert opened == ["recording_001"]  # the readable one still opens its page


def test_the_dialog_names_the_file_and_opens_its_folder(qapp, broken, monkeypatch):
    from detail.gui import pages

    folders = []
    monkeypatch.setattr(
        pages, "_open_local_path", lambda _w, path: folders.append(path)
    )
    entry = broken.recording_listing().unreadable[0]
    dialog = unreadable_ui.UnreadableDialog(entry, broken.dir)
    file = broken.dir / "recordings" / BROKEN_ID / "recording.yaml"
    assert any(label.text() == f"File: {file}" for label in dialog.findChildren(QLabel))
    dialog._open_folder()
    assert folders == [file.parent]


def test_the_overview_counts_it(broken):
    from detail.gui.pages import _experiment_summary

    assert _experiment_summary(broken)["recordings"].endswith(
        f"1 {unreadable_ui.CANNOT_BE_READ}"
    )
    assert _experiment_summary(broken)["recordings"].startswith("2 ·")


@pytest.mark.parametrize("fill", [fill_recording_list, fill_sampling_list])
def test_a_picker_greys_it_and_nothing_turns_it_back_on(qapp, broken, fill):
    widget = QListWidget()
    fill(widget, broken.recording_listing())
    assert widget.count() == 2
    row = widget.item(1)
    assert row.text().startswith(BROKEN_ID)
    assert not row.flags() & Qt.ItemFlag.ItemIsEnabled
    assert not row.flags() & Qt.ItemFlag.ItemIsSelectable
    assert row.toolTip().startswith(f"recordings/{BROKEN_ID}/recording.yaml")

    offer_recordings(widget, None, "offered")  # "offer every row"
    select_recording_ids(widget, ["recording_001", BROKEN_ID])
    assert not widget.item(1).flags() & Qt.ItemFlag.ItemIsEnabled
    assert selected_recording_ids(widget) == ["recording_001"]


@pytest.mark.parametrize("dialog_name", ["LaunchRunDialog", "LaunchAnalysisDialog"])
def test_a_launch_dialog_lists_it_after_the_rest_and_never_runs_it(
    qapp, broken, dialog_name
):
    from detail.gui import launch

    dialog = getattr(launch, dialog_name)(broken)
    drain_busy_calls(qapp)
    recordings = dialog._recordings
    # Position still indexes the ids: the dialog maps a ticked row back by its row number.
    assert len(dialog._recording_ids) == recordings.count()
    last = recordings.count() - 1
    assert dialog._recording_ids[last] == BROKEN_ID
    assert not recordings.item(last).flags() & Qt.ItemFlag.ItemIsEnabled
    launch._check_all_eligible(recordings)
    assert BROKEN_ID not in dialog._selected_recordings()


def test_home_shows_a_card_for_an_unreadable_experiment(qapp, tmp_path, monkeypatch):
    from detail.gui.pages import HomePage
    from detail.storage import locations

    monkeypatch.setattr(locations, "DEFAULT_ROOT", tmp_path / "DetailExperiments")
    Experiment.create("healthy")
    broken = Experiment.create("broken")
    (broken.dir / "config.yaml").write_text("name: [unclosed\n", encoding="utf-8")

    page = HomePage(on_open=lambda _e: None)
    drain_busy_calls(qapp)
    assert [c._experiment.name for c in page._cards] == ["healthy"]
    (card,) = page._unreadable_cards
    assert card._entry.id == "broken"
    assert card._root == broken.dir
