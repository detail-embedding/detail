"""Where the app shows an item it cannot read: the rail, a recording's run history, a
run's page, a launch window, and the item's own page; and that a screen drawn each time
something opens reads no folder to look for one.

The class, the cases and the API half are in ``tests/api/test_unreadable_entries.py``. This
file holds the screens, through the real main window, on a copy of the newest stored
samples with one file broken at a time. No run is started.

Set ``DETAIL_GUI_SHOTS`` to a folder to keep a picture of each surface as it is checked.
"""

from __future__ import annotations

import dataclasses
import os
import shutil
from pathlib import Path

import pytest
import yaml
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QLabel, QPushButton

from detail.api.experiment import Experiment
from detail.core import formats
from detail.gui import pages as gui_pages
from detail.gui import sections as gui_sections
from detail.gui import unreadable as unreadable_ui
from detail.gui.status_color import MUTED
from detail.storage import recording as recording_store
from detail.storage import unreadable_items
from tests.gui.conftest import drain_until
from tests.stored_samples import place

NEWEST = place.set_names()[-1]
RECORDING = "recordings/recording_000"
NEWER_RUN = "This run was made by a newer Detail. Update Detail to open it."


@pytest.fixture(scope="module")
def placed(tmp_path_factory):
    return place.place_set(NEWEST, tmp_path_factory.mktemp("set") / NEWEST)


@pytest.fixture
def experiment_dir(placed, tmp_path):
    source = next(p.parent for p in placed.rglob("config.yaml"))
    target = tmp_path / "workspace" / source.name
    shutil.copytree(source, target)
    recording_store.clear_recording_cache()
    return target


def _edit(path: Path, change) -> None:
    body = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    change(body)
    path.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")


def _raise_number(path: Path, format: str) -> None:
    _edit(path, lambda b: b.update(schema_version=formats.current(format) + 1))


def _window(qapp, experiment_dir):
    from detail.gui.app import MainWindow

    window = MainWindow()
    window.resize(1100, 720)
    window._open_experiment(Experiment.open(experiment_dir))
    return window


def _shot(widget, name: str) -> None:
    folder = os.environ.get("DETAIL_GUI_SHOTS")
    if folder:
        Path(folder).mkdir(parents=True, exist_ok=True)
        widget.grab().save(str(Path(folder) / f"{name}.png"))


def _texts(widget) -> list[str]:
    return [label.text() for label in widget.findChildren(QLabel)]


def _open_section(qapp, window, kind: str):
    node = window._top_node(kind)
    node.setExpanded(True)
    readable = {s.kind: s for s in gui_sections.sections()}[kind].child_kind
    drain_until(
        qapp,
        lambda: node.childCount() > 0
        and node.child(0).data(0, Qt.ItemDataRole.UserRole) is not None
        and node.child(0).data(0, Qt.ItemDataRole.UserRole)[0]
        in (readable, gui_sections.UNREADABLE),
    )
    return node


def _unreadable_rows(node) -> list:
    rows = [node.child(i) for i in range(node.childCount())]
    return [
        row
        for row in rows
        if row.data(0, Qt.ItemDataRole.UserRole)[0] == gui_sections.UNREADABLE
    ]


def test_the_rail_lists_an_unreadable_run_after_the_readable_ones(qapp, experiment_dir):
    record = experiment_dir / "analysis/an_02/analysis.yaml"
    _raise_number(record, "analysis_run")
    window = _window(qapp, experiment_dir)
    node = _open_section(qapp, window, "analysis")
    (row,) = _unreadable_rows(node)
    assert node.indexOfChild(row) == node.childCount() - 1
    assert row.text(0) == "an_02 — cannot be read"
    assert row.foreground(0).color() == MUTED
    assert row.toolTip(0).splitlines() == [
        "This run was made by a newer Detail. Update Detail to open it.",
        "analysis/an_02/analysis.yaml: number 2; this Detail reads up to 1",
    ]
    assert "an_02" not in " ".join(
        node.child(i).text(0) for i in range(node.childCount() - 1)
    )
    _shot(window, "rail_row")

    window._on_tree_click(row, 0)
    page = window._content.currentWidget()
    assert isinstance(page, gui_pages.UnreadableItemPage)
    texts = _texts(page)
    assert texts[0] == "an_02 — cannot be read"
    assert "This run was made by a newer Detail. Update Detail to open it." in texts
    detail = next(
        label
        for label in page.findChildren(QLabel)
        if label.text().startswith("analysis/an_02/analysis.yaml: number 2")
    )
    assert detail.font().family() == gui_pages._mono().family()
    assert "File: analysis/an_02/analysis.yaml" in texts
    assert [b.text() for b in page.findChildren(QPushButton)] == ["Show folder"]
    assert window._tree.currentItem() is row  # the rail selection follows the page
    assert "an_02" in window._context_base
    _shot(window, "item_page")


def test_show_folder_opens_the_folder_holding_the_file(
    qapp, experiment_dir, monkeypatch
):
    (experiment_dir / "runs/run_001/run.yaml").write_text("a: [", encoding="utf-8")
    entry = Experiment.open(experiment_dir).unreadable_entries(kinds={"run"})[0]
    opened = []
    monkeypatch.setattr(
        gui_pages, "_open_local_path", lambda widget, path: opened.append(path)
    )
    page = gui_pages.UnreadableItemPage(entry, experiment_dir)
    page.findChild(QPushButton).click()
    assert opened == [experiment_dir / "runs/run_001"]


@pytest.mark.parametrize(
    "section, record, shown",
    [
        ("recordings", f"{RECORDING}/recording.yaml", "recording_000"),
        ("datasets", "datasets/*/dataset.yaml", None),
        ("models", "models/*/model.yaml", None),
        ("models", "distill/*/distill.yaml", None),
        ("runs", "runs/run_001/run.yaml", "run_001"),
        ("comparisons", "comparisons/*/comparison.yaml", None),
    ],
)
def test_every_section_lists_its_own_kinds(
    qapp, experiment_dir, section, record, shown
):
    path = sorted(experiment_dir.glob(record))[0]
    path.write_text("a: [", encoding="utf-8")
    recording_store.clear_recording_cache()
    window = _window(qapp, experiment_dir)
    node = _open_section(qapp, window, section)
    (row,) = _unreadable_rows(node)
    assert row.text(0) == f"{shown or path.parent.name} — cannot be read"
    assert path.relative_to(experiment_dir).as_posix() in row.toolTip(0)
    for other in gui_sections.sections():
        if other.kind != section and other.children:
            assert _unreadable_rows(_open_section(qapp, window, other.kind)) == []


def test_no_screen_reads_a_folder_to_look_for_damage(qapp, experiment_dir, monkeypatch):
    """Opening the experiment, every rail section and a recording scans no item's folder.

    Each of those is drawn every time something opens. Reading every record of every item
    there (``unreadable_entries`` / ``unreadable_runs`` with ``files=True``) cost 108 file
    reads to open a one-recording experiment and 27 to open a recording with 7 runs, on
    workspaces kept on a network share. They ask with ``files=False``; the file check is
    the full sweep.
    """
    scanned = []
    real = unreadable_items.folder_entries

    def spy(experiment_dir, folder, kind, item_id):
        scanned.append((kind, item_id))
        return real(experiment_dir, folder, kind, item_id)

    monkeypatch.setattr(unreadable_items, "folder_entries", spy)
    window = _window(qapp, experiment_dir)
    page = window._content.currentWidget()
    assert isinstance(page, gui_pages.ExperimentOverviewPage)
    drain_until(qapp, lambda: page._counts["runs"].text() != "…")
    for section in gui_sections.sections():
        if section.children:
            _open_section(qapp, window, section.kind)
    window._open_recording("recording_000")
    qapp.processEvents()
    assert scanned == [], f"a screen drawn on open scanned {scanned}"
    # The spy sees a scan when there is one: the full sweep goes through it.
    Experiment.open(experiment_dir).unreadable_entries()
    assert scanned != []


def test_the_overview_has_no_count_of_unreadable_items(qapp, experiment_dir):
    """Counting them means reading every file of the experiment on every open."""
    (experiment_dir / "stream_presets.yaml").write_text("a: [", encoding="utf-8")
    window = _window(qapp, experiment_dir)
    page = window._content.currentWidget()
    drain_until(qapp, lambda: page._counts["runs"].text() != "…")
    assert not any("cannot be read" in text for text in _texts(page))
    _shot(window, "overview")


PRE_RELEASE = "Made by a pre-release Detail; not supported."


@pytest.fixture
def entry_marker(monkeypatch):
    """``recording.yaml``'s line with a marker for a pre-release form of an entry (one
    that names a session): what makes an entry one this Detail cannot use, now that a
    member it does not know is read past. No line has an entry marker of its own yet."""
    row = formats.get("recording_record")
    marker = formats.PreReleaseMarker(
        number=1,
        scope="entry",
        when=(formats.Condition("*[]", "has", "session_id"),),
        what="it names a session",
    )
    planted = dataclasses.replace(row, pre_release=(*row.pre_release, marker))
    monkeypatch.setitem(formats.FORMATS, "recording_record", planted)


def test_a_recordings_run_history_lists_a_run_it_cannot_read(
    qapp, experiment_dir, entry_marker
):
    path = experiment_dir / RECORDING / "recording.yaml"
    _edit(path, lambda body: body["detection_runs"][1].update(session_id="s1"))
    window = _window(qapp, experiment_dir)
    window._open_recording("recording_000")
    page = window._content.currentWidget()
    drain_until(qapp, lambda: bool(page._unreadable_runs))
    model = page._runs_table.view.model()
    rows = [model.index(r, 1).data() for r in range(model.rowCount())]
    assert rows[-1] == "det_02 — cannot be read"
    assert "det_02" not in rows[:-1] and "det_01" in rows
    last = model.rowCount() - 1
    assert model.item(last, 1).toolTip().splitlines()[0] == PRE_RELEASE
    assert "it names a session" in model.item(last, 1).toolTip()
    _shot(page._runs_table, "run_history_row")
    page._open_run_row(model.index(last, 1))
    opened = window._content.currentWidget()
    assert isinstance(opened, gui_pages.UnreadableItemPage)
    assert _texts(opened)[0] == "det_02 — cannot be read"


def test_a_run_page_says_which_run_file_cannot_be_read(qapp, experiment_dir):
    _raise_number(
        experiment_dir / RECORDING / "detections/det_01/machine.yaml", "run_machine"
    )
    window = _window(qapp, experiment_dir)
    window._open_run("run_001")
    page = window._content.currentWidget()
    note = page.findChild(unreadable_ui.RunFilesNote)
    drain_until(qapp, lambda: not note.isHidden())
    assert note.text() == f"machine.yaml: cannot be read — {NEWER_RUN}"
    assert "recording_000/detections/det_01/machine.yaml" in note.toolTip()
    _shot(window, "run_page_line")


@pytest.mark.parametrize(
    "opener, item, folder",
    [
        ("_open_analysis_run", "an_01", "analysis/an_01"),
        ("_open_dataset", None, "datasets"),
        ("_open_model", None, "models"),
    ],
)
def test_the_other_run_pages_say_it_too(qapp, experiment_dir, opener, item, folder):
    target = experiment_dir / folder
    if item is None:
        target = sorted(p for p in target.iterdir() if (p / "machine.yaml").is_file())[
            0
        ]
    _raise_number(target / "machine.yaml", "run_machine")
    window = _window(qapp, experiment_dir)
    getattr(window, opener)(target.name)
    page = window._content.currentWidget()
    note = page.findChild(unreadable_ui.RunFilesNote)
    drain_until(qapp, lambda: not note.isHidden())
    assert note.text().startswith("machine.yaml: cannot be read — ")


def test_a_run_page_with_readable_run_files_shows_no_line(qapp, experiment_dir):
    window = _window(qapp, experiment_dir)
    window._open_run("run_001")
    note = window._content.currentWidget().findChild(unreadable_ui.RunFilesNote)
    drain_until(qapp, lambda: not note._worker.isRunning())
    assert note.isHidden() and note.text() == ""


@pytest.mark.parametrize("dialog_name", ["LaunchRunDialog", "LaunchAnalysisDialog"])
def test_a_launch_window_notes_the_recording_it_cannot_read(
    qapp, experiment_dir, dialog_name
):
    from detail.gui import launch

    _raise_number(experiment_dir / RECORDING / "recording.yaml", "recording_record")
    recording_store.clear_recording_cache()
    dialog = getattr(launch, dialog_name)(Experiment.open(experiment_dir))
    dialog.show()
    drain_until(qapp, lambda: dialog._recordings.count() > 0)
    assert dialog._unreadable_note.isVisible()
    assert dialog._unreadable_note.text() == "1 recording cannot be read"
    assert "recording_000" not in dialog._selected_recordings()
    dialog._select_all.click()
    assert "recording_000" not in dialog._selected_recordings()  # not offered
    _shot(dialog, f"launch_note_{dialog_name}")
    dialog.close()


def test_a_launch_window_shows_no_note_when_every_recording_reads(qapp, experiment_dir):
    from detail.gui import launch

    dialog = launch.LaunchRunDialog(Experiment.open(experiment_dir))
    dialog.show()
    drain_until(qapp, lambda: dialog._recordings.count() > 0)
    assert not dialog._unreadable_note.isVisible()
    dialog.close()


def test_add_stream_refuses_the_name_of_a_stream_it_cannot_read(
    qapp, experiment_dir, tmp_path, entry_marker
):
    """The dialog's own check says what the import would: a stream this Detail cannot read
    still holds its name and its folder (``tests/api/test_unreadable_entries.py``)."""
    from detail.gui.streams import AddStreamDialog

    path = experiment_dir / RECORDING / "recording.yaml"
    _edit(path, lambda body: body["streams"][0].update(session_id="s1"))
    recording_store.clear_recording_cache()
    raw = tmp_path / "behavior.csv"
    shutil.copy(experiment_dir / RECORDING / "streams/scored/raw/behavior.csv", raw)
    recording = Experiment.open(experiment_dir).get_recording("recording_000")
    assert "scored" not in [s["name"] for s in recording.streams]
    dialog = AddStreamDialog(recording)
    dialog._data.set_path(str(raw))
    dialog._name.setText("not_taken")
    assert dialog._problem() is None  # every check before the name's passes
    dialog._name.setText("scored")
    assert dialog._problem() == "This recording already has a stream named 'scored'."
    dialog._name.setText("Scored")  # one folder with it on macOS and Windows
    assert dialog._problem().startswith(
        "Stream name 'Scored' differs from the existing"
    )
    dialog.close()
