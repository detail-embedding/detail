"""The update notice in the main window's status bar, and a video import refused after an
update (``DESIGN_PLAN.md`` §15 *A run's code in the API, the CLI and the app*).

``git pull`` under an open app rewrites the files the app was started from. Every launch is
then refused, and the app has to say so before the user meets a refusal: a line in the
status bar, *Detail was updated. Restart Detail to start new runs.*

**The class: news about the app, dropped because it arrived on an experiment's path.** The
main window has one status check, and its answer was written for one fact, the hold of the
open experiment. That answer is rightly ignored when no experiment is open. A second fact
added to the same answer inherits the same early return, and nothing fails: the notice
works in every test that opens an experiment and never shows on the experiments list, which
is where an app left open overnight usually is. So the code fact is acted on before that
return, and the tests here run with an experiment open and with none.

**The change is a real change.** The package is the stand-in of ``tests/code_package.py``
and one of its files is rewritten on disk; no function of the check is replaced. "Put
back" has two cases, because the app's start record holds each file's size and time and
takes the content fingerprint only at its first launch (§6): after a launch, a file put
back with its content hides the notice whatever its time; before any launch, only a file
put back with its content and its time does.

**The import.** A video import is refused with the same sentence in two places (§15): by
``create_shells`` while the Add recordings window is open, which shows it as a refusal and
creates nothing, and by ``import_pending`` on the import queue's thread for a batch queued
before the update, which the import notice reports recording by recording.

The pictures are written to ``DETAIL_STATUS_RENDER_DIR`` when it is set, for the change's
author to read (``gui-surface-change``).
"""

import logging
import os
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtCore import QPoint  # noqa: E402
from PyQt6.QtGui import QPalette  # noqa: E402
from PyQt6.QtWidgets import QDialog  # noqa: E402
from PyQt6.QtWidgets import QFileDialog  # noqa: E402
from PyQt6.QtWidgets import QLabel  # noqa: E402
from PyQt6.QtWidgets import QMessageBox  # noqa: E402
from PyQt6.QtWidgets import QPushButton  # noqa: E402
from PyQt6.QtWidgets import QStatusBar  # noqa: E402

from detail.api.experiment import Experiment  # noqa: E402
from detail.api.imports import ImportProgressFold  # noqa: E402
from detail.api.imports import RecordingImportSpec  # noqa: E402
from detail.core import buildinfo  # noqa: E402
from detail.core import codefiles  # noqa: E402
from detail.gui import app as gui_app  # noqa: E402
from detail.gui import import_queue  # noqa: E402
from detail.gui import pages as gui_pages  # noqa: E402
from detail.gui import requirements  # noqa: E402
from detail.gui.app import MainWindow  # noqa: E402
from detail.gui.status_color import WARN  # noqa: E402
from detail.gui.status_notice import StatusNotice  # noqa: E402
from detail.storage import locations  # noqa: E402
from tests import code_package  # noqa: E402
from tests import lock_stand_in as other  # noqa: E402
from tests import waits  # noqa: E402
from tests.gui.conftest import drain_until  # noqa: E402

#: The sentence, typed here so a change of wording fails a test.
UPDATED = "Detail was updated. Restart Detail to start new runs."

#: Where the rendered windows go, when the author asks for them.
_RENDER_DIR = os.environ.get("DETAIL_STATUS_RENDER_DIR")


@pytest.fixture(autouse=True)
def _no_holds_left_behind():
    yield
    other.forget_holds()


@pytest.fixture
def package(tmp_path, monkeypatch):
    """A stand-in Detail package as the code this process runs, with its start recorded:
    what the app has once its entry point has run."""
    made = code_package.make_package(tmp_path / "source")
    code_package.use_package(monkeypatch, made)
    codefiles.note_started_code()
    yield made
    # A window built meanwhile read the stand-in's build; the next test reads its own.
    buildinfo.build_info.cache_clear()
    buildinfo._is_own_checkout.cache_clear()


@pytest.fixture
def window(qapp, tmp_path, monkeypatch, package):
    """The main window, after the status check it makes at its start has been answered.
    Its timer is stopped: each test starts its own checks (:func:`_one_check`)."""
    root = tmp_path / "experiments"
    root.mkdir()
    monkeypatch.setattr(locations, "experiments_root", lambda: root)
    made = MainWindow()
    made._status_timer.stop()
    answered = []
    act_on = made._on_status_facts

    def counted(experiment_dir, facts) -> None:
        act_on(experiment_dir, facts)
        answered.append(facts)

    made._on_status_facts = counted
    made._answered = answered
    drain_until(qapp, lambda: len(answered) == 1)  # the check at the app's start
    yield made
    made._status_timer.stop()


def _one_check(qapp, window) -> gui_app.StatusFacts:
    """Run one status check as the timer would, and wait until the window acted on it."""
    waits.finished(window._status_call, "the status check before this one")
    before = len(window._answered)
    window._check_status()
    drain_until(qapp, lambda: len(window._answered) > before)
    return window._answered[-1]


def _open_experiment(window, tmp_path) -> Experiment:
    experiment = Experiment.create("mine", tmp_path / "experiments")
    assert window._open_experiment(Experiment(experiment.dir)) is True
    return experiment


def _update(package: Path) -> None:
    """Rewrite one file of the package with other content, of another size."""
    (package / "cli.py").write_text("# an update, a longer file\n", encoding="utf-8")


def _put_back(package: Path, content: bytes, mtime_ns: int) -> None:
    """Give the file its old content, and set its modification time to ``mtime_ns``."""
    path = package / "cli.py"
    path.write_bytes(content)
    os.utime(path, ns=(mtime_ns, mtime_ns))


def _video(path: Path, frames: int = 4) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (32, 24))
    for i in range(frames):
        writer.write(np.full((24, 32, 3), i * 9 + 1, np.uint8))
    writer.release()
    return path


# --- the notice itself ------------------------------------------------------------- #
def test_a_notice_is_hidden_until_it_has_something_to_say(qapp):
    notice = StatusNotice()
    assert notice.isHidden() and notice.text() is None
    notice.set_text(UPDATED)
    assert not notice.isHidden()
    assert notice.text() == UPDATED
    notice.set_text(None)
    assert notice.isHidden() and notice.text() is None


def test_a_notice_reads_as_a_warning_and_can_be_copied(qapp):
    notice = StatusNotice()
    notice.set_text(UPDATED)
    [label] = notice.findChildren(QLabel)
    assert label.text() == UPDATED
    assert label.palette().color(QPalette.ColorRole.WindowText) == WARN
    for rule in requirements.for_kind("label"):
        rule.check(label)


def test_a_notice_without_a_route_has_no_button(qapp):
    assert StatusNotice().findChildren(QPushButton) == []


def test_a_notice_with_a_route_offers_one_button_that_says_where_it_goes(qapp):
    bar = QStatusBar()
    notice = StatusNotice("Show Active processes")
    bar.addPermanentWidget(notice)
    notice.set_text("2 jobs are waiting.")
    bar.resize(1440, 30)
    bar.show()  # the row rule reads a laid-out, visible button
    qapp.processEvents()
    routed = []
    notice.routed.connect(lambda: routed.append(True))

    [button] = notice.findChildren(QPushButton)
    assert button.text() == "Show Active processes"
    assert button.isVisible()
    for rule in requirements.for_kind("button"):
        rule.check(button)
    assert (
        button.width() <= button.sizeHint().width()
    ), "the button took the bar's width"
    button.click()
    assert routed == [True]


# --- the update notice in the main window ------------------------------------------ #
def test_the_notice_is_hidden_while_the_code_is_what_the_app_started_with(window):
    assert window._answered[0].code_changed is False
    assert window._code_notice.isHidden()


def test_the_main_windows_notice_has_no_button(window):
    """There is nothing to click: the user closes Detail and opens it again."""
    assert window.statusBar().findChildren(StatusNotice) == [window._code_notice]
    assert window._code_notice.findChildren(QPushButton) == []


@pytest.mark.parametrize(
    "experiment_open", [False, True], ids=["none open", "one open"]
)
def test_the_notice_shows_within_one_check_of_an_update(
    qapp, window, package, tmp_path, experiment_open
):
    if experiment_open:
        _open_experiment(window, tmp_path)
    assert (window._experiment is not None) is experiment_open
    assert window._code_notice.isHidden()

    _update(package)
    facts = _one_check(qapp, window)

    assert facts.code_changed is True
    assert not window._code_notice.isHidden()
    assert window._code_notice.text() == UPDATED
    # It reports; it closes nothing and opens nothing.
    assert (window._experiment is not None) is experiment_open


@pytest.mark.parametrize(
    "experiment_open", [False, True], ids=["none open", "one open"]
)
def test_the_notice_goes_when_the_code_is_put_back_after_a_launch(
    qapp, window, package, tmp_path, experiment_open
):
    """An app that has started a run knows the content it started with, so a file put back
    with that content is not a change, whatever its time says."""
    if experiment_open:
        _open_experiment(window, tmp_path)
    path = package / "cli.py"
    content, written = path.read_bytes(), path.stat().st_mtime_ns
    codefiles.started_fingerprint()  # what the app's first launch takes
    _update(package)
    _one_check(qapp, window)
    assert window._code_notice.text() == UPDATED

    _put_back(package, content, written + 1_000_000_000)
    facts = _one_check(qapp, window)

    assert facts.code_changed is False
    assert window._code_notice.isHidden() and window._code_notice.text() is None


def test_before_any_launch_only_a_file_put_back_with_its_time_hides_the_notice(
    qapp, window, package
):
    """The documented price of a start that reads no file (§6): before the app's first
    launch, a file with a new time cannot be told from a rewritten one, so the notice
    stays. Put back exactly, content and time, it goes."""
    path = package / "cli.py"
    content, written = path.read_bytes(), path.stat().st_mtime_ns
    assert codefiles.started_code().fingerprint is None  # no launch yet
    _update(package)
    _one_check(qapp, window)
    assert window._code_notice.text() == UPDATED

    _put_back(package, content, written + 1_000_000_000)
    _one_check(qapp, window)
    assert window._code_notice.text() == UPDATED, "a touched file read as unchanged"

    _put_back(package, content, written)
    _one_check(qapp, window)
    assert window._code_notice.isHidden()


def test_status_facts_reads_the_code_fact(package):
    assert gui_app._status_facts(None).code_changed is False
    _update(package)
    assert gui_app._status_facts(None).code_changed is True


def test_a_code_check_that_fails_is_logged_and_hides_no_other_fact(
    package, tmp_path, monkeypatch, caplog
):
    experiment = Experiment.create("study", tmp_path)

    def boom() -> bool:
        raise OSError("the drive went away")

    monkeypatch.setattr(codefiles, "code_changed", boom)
    with caplog.at_level(logging.ERROR):
        facts = gui_app._status_facts(experiment.dir)
    assert facts == gui_app.StatusFacts(held=True, code_changed=None)
    assert "could not check Detail's code for a change" in caplog.text


@pytest.mark.parametrize("showing", [False, True], ids=["hidden", "showing"])
def test_a_check_that_could_not_read_the_code_leaves_the_notice_as_it_is(
    window, showing
):
    window._code_notice.set_text(UPDATED if showing else None)
    window._on_status_facts(None, gui_app.StatusFacts(held=None, code_changed=None))
    assert window._code_notice.text() == (UPDATED if showing else None)


def _inside(widget, bar) -> bool:
    """Whether ``widget`` lies wholly inside ``bar``, left to right."""
    left = widget.mapTo(bar, QPoint(0, 0)).x()
    return left >= 0 and left + widget.width() <= bar.width()


def _left(widget, bar) -> int:
    return widget.mapTo(bar, QPoint(0, 0)).x()


@pytest.mark.parametrize("previews", [False, True], ids=["import", "import+previews"])
def test_the_notice_fits_beside_the_import_bar_at_1440_by_810(
    qapp, window, package, tmp_path, previews
):
    """The status bar's fullest states at the smallest window the app is designed for: an
    import in flight (its line and its bar), the update notice, and, in the second case,
    the preview queue's line and bar too. Nothing is cut off and nothing overlaps."""
    _open_experiment(window, tmp_path)
    window.resize(1440, 810)
    window.show()
    spec = RecordingImportSpec(
        name="trial_014_open_field_cam2", id="recording_000", video_parts=[tmp_path]
    )
    fold = ImportProgressFold()
    fold.add([spec])
    fold.started("recording_000")
    window._on_import_progress(fold.progress("recording_000", 0.4, "copying"))
    if previews:
        window._on_preview_progress(
            350, "Previews: trial_013_open_field_cam2 part 1 · 12 waiting · 4m left"
        )
    _update(package)
    _one_check(qapp, window)
    qapp.processEvents()

    bar = window.statusBar()
    notice = window._code_notice
    [label] = notice.findChildren(QLabel)
    if _RENDER_DIR:
        name = "import_and_previews" if previews else "import"
        window.grab().save(str(Path(_RENDER_DIR) / f"window_1440x810_{name}.png"))
        strip = bar.grab()
        strip.scaledToWidth(strip.width() * 2).save(
            str(Path(_RENDER_DIR) / f"status_bar_2x_{name}.png")
        )
    assert (window.width(), window.height()) == (
        1440,
        810,
    ), "the window was pushed wider"
    shown = [window._import_bar, notice, label]
    if previews:
        shown += [window._preview_label, window._preview_bar]
    for widget in shown:
        assert widget.isVisible(), f"{type(widget).__name__} is not on screen"
        assert _inside(widget, bar), f"{type(widget).__name__} runs past the status bar"
        assert widget.height() <= bar.height()
    assert label.text() == UPDATED
    assert label.width() >= label.sizeHint().width(), "the sentence is cut short"
    for sized in [window._import_bar] + ([window._preview_label] if previews else []):
        assert sized.width() >= sized.minimumSizeHint().width(), "squeezed to nothing"
    # After the bars, at the right, in the order they were added: none on top of another.
    row = [window._import_bar]
    if previews:
        row += [window._preview_label, window._preview_bar]
    row.append(notice)
    for before, after in zip(row, row[1:]):
        assert _left(before, bar) + before.width() <= _left(after, bar)
    # The import's line is a transient message: it keeps the space left of them all.
    assert bar.currentMessage().startswith("Importing trial_014_open_field_cam2")


# --- a video import refused after an update ----------------------------------------- #
def test_a_refused_import_is_reported_with_its_reason_once():
    """The reason is a sentence with its own full stop, and the list ends with one."""
    assert gui_app._import_notice_text([("cam_a", False, UPDATED)]) == (
        "1 failed: cam_a — Detail was updated. Restart Detail to start new runs. "
        "See it under Active processes."
    )


def _critical_boxes(monkeypatch) -> list[tuple[str, str]]:
    shown: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "critical",
        staticmethod(lambda parent, title, text, *a, **k: shown.append((title, text))),
    )
    return shown


def test_add_recordings_shows_the_refusal_and_creates_nothing(
    qapp, window, package, tmp_path, monkeypatch
):
    """Through the Recordings page's own **Add recordings** and the app's import queue: the
    window is open, Detail is updated, the user clicks Create."""
    experiment = _open_experiment(window, tmp_path)
    shown = _critical_boxes(monkeypatch)
    video = tmp_path / "mouse_a.mp4"
    video.write_bytes(b"never read: the import is refused first")
    opened = []

    def fill_in_and_create(dialog) -> int:
        dialog._append_row("mouse_a", str(video))
        _update(package)
        [create] = [
            button
            for button in dialog.findChildren(QPushButton)
            if button.text() == "Create"
        ]
        create.click()
        opened.append(dialog)
        return dialog.result()

    monkeypatch.setattr(gui_pages.AddRecordingsDialog, "exec", fill_in_and_create)
    page = window._recordings_page()
    page._add_recordings()

    [dialog] = opened
    assert shown == [("Add recordings", UPDATED)]
    assert dialog.result() != QDialog.DialogCode.Accepted, "the window closed as done"
    assert dialog._table.rowCount() == 1, "the user's rows were dropped"
    assert experiment.recording_ids == []
    assert not window._import_queue.active


def test_import_bundle_shows_the_refusal_and_creates_nothing(
    qapp, window, package, tmp_path, monkeypatch
):
    """The Recordings page's other way into the import queue. The user picks a bundle,
    Detail is updated while the question is on screen, and they answer Yes: the same
    box as Add recordings, never the app's "Something went wrong"."""
    experiment = _open_experiment(window, tmp_path)
    shown = _critical_boxes(monkeypatch)
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    _video(bundle / "mouse_b.mp4")  # a real one: the bundle check opens it
    (bundle / "manifest.yaml").write_text(
        "schema_version: 1\nrecordings:\n  - id: recording_201\n"
        "    video: [mouse_b.mp4]\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(bundle))
    )

    def update_then_yes(*args, **kwargs):
        _update(package)
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", staticmethod(update_then_yes))
    window._recordings_page()._import_bundle()

    assert shown == [("Import bundle", UPDATED)]
    assert experiment.recording_ids == []
    assert not window._import_queue.active


def test_a_batch_queued_before_an_update_is_reported_as_not_imported(
    qapp, window, package, tmp_path, monkeypatch
):
    """An import queued in the app may start long after it was added. Here the queue's
    thread is held back until the update has happened, then let go: the real
    ``import_pending`` refuses, and the notice that reports any failed import says why.
    """
    experiment = _open_experiment(window, tmp_path)
    update_made = threading.Event()
    real_import = import_queue.import_pending

    def after_the_update(*args, **kwargs):
        update_made.wait(30)
        return real_import(*args, **kwargs)

    monkeypatch.setattr(import_queue, "import_pending", after_the_update)
    specs = [
        RecordingImportSpec(name=name, video_parts=[_video(tmp_path / f"{name}.mp4")])
        for name in ("mouse_a", "mouse_b")
    ]
    window._submit_import(specs, None)
    assert [experiment.get_recording(s.id).import_status for s in specs] == [
        "queued",
        "queued",
    ]

    _update(package)
    update_made.set()
    drain_until(qapp, lambda: not window._import_queue.active, 30_000)

    assert [experiment.get_recording(s.id).import_status for s in specs] == [
        "cancelled",
        "cancelled",
    ]
    assert not window._export_notice.isHidden()
    assert window._export_notice._label.text() == (
        "2 failed: mouse_a — Detail was updated. Restart Detail to start new runs; "
        "mouse_b — Detail was updated. Restart Detail to start new runs. "
        "See them under Active processes."
    )
    assert window._import_bar.isHidden()
    assert window.statusBar().currentMessage() == ""
