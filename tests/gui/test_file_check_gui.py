"""The file check from the experiment overview: the button, the bar and the dialog.

The check is tested in ``tests/api/test_check_files.py`` and the command in
``tests/test_cli_experiment_check.py``. This file holds the screen, through the real
overview page on a copy of the newest stored samples with one file made newer: the button
runs the check off the UI thread, the dialog's table holds that one file with the sentence
a person can act on, **Show all files** lists every file, **Copy report** is the command's
text, and nothing in the experiment changed.

Set ``DETAIL_GUI_SHOTS`` to a folder to keep a picture of the dialog as it is checked.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtWidgets import QLabel, QPushButton

from detail import cli
from detail.api import file_check
from detail.api.experiment import Experiment
from detail.core import formats
from detail.gui import file_check as gui_file_check
from detail.gui import pages as gui_pages
from detail.gui.pages import MONO
from tests.gui.conftest import drain_until
from tests.stored_samples import place

EMBEDDING = "recordings/recording_000/embeddings/emb_01/embedding.yaml"
NEWER = "This run was made by a newer Detail. Update Detail to open it."


@pytest.fixture(scope="module")
def placed(tmp_path_factory):
    name = place.set_names()[-1]
    return place.place_set(name, tmp_path_factory.mktemp("set") / name)


@pytest.fixture
def experiment_dir(placed, tmp_path):
    target = tmp_path / "workspace" / "samples"
    shutil.copytree(placed / "workspace" / "samples", target)
    return target


def _make_newer(path: Path, format: str) -> None:
    body = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    body["schema_version"] = formats.current(format) + 1
    path.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")


def _state(folder: Path) -> dict:
    return {
        p.relative_to(folder).as_posix(): (p.stat().st_mtime_ns, p.stat().st_size)
        for p in folder.rglob("*")
    }


def _rows(dialog) -> list[list[str]]:
    model = dialog._table.view.model()
    return [
        [model.index(row, column).data() for column in range(model.columnCount())]
        for row in range(model.rowCount())
    ]


def _shot(widget, name: str) -> None:
    folder = os.environ.get("DETAIL_GUI_SHOTS")
    if folder:
        Path(folder).mkdir(parents=True, exist_ok=True)
        widget.grab().save(str(Path(folder) / f"{name}.png"))


def _run_check(qapp, experiment_dir):
    """Press the overview's button and wait for the dialog it opens."""
    page = gui_pages.ExperimentOverviewPage(
        Experiment.open(experiment_dir), lambda kind: None
    )
    page.resize(900, 640)
    page.show()
    button = next(
        b for b in page.findChildren(QPushButton) if b.text() == gui_pages.CHECK_FILES
    )
    assert button.toolTip() == gui_pages.CHECK_FILES_TOOLTIP
    button.click()
    assert not button.isEnabled()  # greyed while it runs
    drain_until(
        qapp, lambda: getattr(page, "_file_check_dialog", None) is not None, 60_000
    )
    assert button.isEnabled()
    return page, page._file_check_dialog


def test_the_button_is_in_the_row_that_holds_export(qapp, experiment_dir):
    page = gui_pages.ExperimentOverviewPage(
        Experiment.open(experiment_dir), lambda kind: None
    )
    row = page._export_btn.parentWidget()
    texts = [b.text() for b in row.findChildren(QPushButton)]
    assert texts == ["Export experiment…", "Save", "Check this experiment's files"]


def test_the_dialog_lists_the_one_file_that_cannot_be_read(qapp, experiment_dir):
    _make_newer(experiment_dir / EMBEDDING, "embedding_record")
    before = _state(experiment_dir)
    page, dialog = _run_check(qapp, experiment_dir)
    assert isinstance(dialog, gui_file_check.FileCheckDialog)
    assert dialog.windowTitle() == "Files of samples"
    report = file_check.check_experiment_files(experiment_dir)
    labels = [label.text() for label in dialog.findChildren(QLabel)]
    assert labels[:2] == [
        file_check.summary_line(report),
        file_check.counts_line(report),
    ]
    assert _rows(dialog) == [[EMBEDDING, "an embedding run's record", "2", NEWER]]
    model = dialog._table.view.model()
    assert model.item(0, 0).font().family() == MONO.family()
    assert model.item(0, 3).toolTip().splitlines() == [
        NEWER,
        "number 2; this Detail reads up to 1",
    ]
    _shot(dialog, "file_check_dialog")

    dialog._show_all.setChecked(True)
    rows = _rows(dialog)
    assert len(rows) == len(report.files)
    assert [EMBEDDING, "an embedding run's record", "2", NEWER] in rows
    assert sum(1 for row in rows if row[3] == "read") == len(report.files) - 1
    _shot(dialog, "file_check_dialog_all")
    dialog._show_all.setChecked(False)

    copy = next(
        b for b in dialog.findChildren(QPushButton) if b.text() == "Copy report"
    )
    copy.click()
    printed = CliRunner().invoke(cli.main, ["experiment", "check", str(experiment_dir)])
    assert QGuiApplication.clipboard().text() + "\n" == printed.stdout
    assert _state(experiment_dir) == before
    dialog.close()
    page.close()


def test_a_clean_experiment_says_every_file_was_read(qapp, experiment_dir):
    page, dialog = _run_check(qapp, experiment_dir)
    assert _rows(dialog) == []
    notices = [label.text() for label in dialog.findChildren(QLabel)]
    assert "(every file was read)" in notices
    _shot(dialog, "file_check_dialog_clean")
    dialog.close()
    page.close()


def test_a_feature_problem_has_its_own_line(qapp, experiment_dir):
    report = file_check.check_experiment_files(experiment_dir)
    import dataclasses

    planted = dataclasses.replace(
        report,
        feature_problems=(
            "a planted feature in runs/x/job.json, but config.yaml is at 1",
        ),
    )
    dialog = gui_file_check.FileCheckDialog(planted)
    labels = [label.text() for label in dialog.findChildren(QLabel)]
    assert labels[2] == "a planted feature in runs/x/job.json, but config.yaml is at 1"


def test_cancel_stops_the_check_and_gives_the_button_back(
    qapp, experiment_dir, monkeypatch
):
    from detail.core.progress import OperationCancelled

    def cancelled(self, progress=None, *, deep=False):
        progress("Listing files", 0.0, "1 files")
        raise OperationCancelled

    monkeypatch.setattr(Experiment, "check_files", cancelled)
    page = gui_pages.ExperimentOverviewPage(
        Experiment.open(experiment_dir), lambda kind: None
    )
    page._check_btn.click()
    drain_until(qapp, lambda: page._check_btn.isEnabled())
    assert getattr(page, "_file_check_dialog", None) is None
