"""The update notice in the main window, its Restart button, and a video import refused after an
update (``DESIGN_PLAN.md`` §15 *A run's code in the API, the CLI and the app*).

``git pull`` under an open app rewrites the files the app was started from. Every launch is
then refused, and the app has to say so before the user meets a refusal: a strip under
the top buttons, *Detail was updated. Restart Detail to start new runs.*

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

**The queue's notice** is the second strip, under the first (§15 *The job queue in the
API, the CLI and the app*, **In the app**): runs a restart cut off, and a queue file that
was put back, with a button to Active processes. It is news about the computer, so it is
the same class: it is acted on before the return for "no experiment open", and its tests
run with an experiment open and with none. A read that failed leaves the strip as it was;
that needs a third answer beside "this sentence" and "nothing to say", and a test for it.
Its queue files are hand-written (``tests/queue_files.py``); no scheduler is started.

The pictures are written to ``DETAIL_STATUS_RENDER_DIR`` when it is set, for the change's
author to read (``gui-surface-change``).
"""

import logging
import os
import subprocess
import sys
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtCore import QPoint  # noqa: E402
from PyQt6.QtCore import QRect  # noqa: E402
from PyQt6.QtGui import QColor  # noqa: E402
from PyQt6.QtGui import QPalette  # noqa: E402
from PyQt6.QtWidgets import QDialog  # noqa: E402
from PyQt6.QtWidgets import QFileDialog  # noqa: E402
from PyQt6.QtWidgets import QLabel  # noqa: E402
from PyQt6.QtWidgets import QMessageBox  # noqa: E402
from PyQt6.QtWidgets import QPushButton  # noqa: E402

from detail.api import queue as api_queue  # noqa: E402
from detail.api.experiment import Experiment  # noqa: E402
from detail.api.imports import ImportProgressFold  # noqa: E402
from detail.api.imports import RecordingImportSpec  # noqa: E402
from detail.core import buildinfo  # noqa: E402
from detail.core import codefiles  # noqa: E402
from detail.gui import __main__ as gui_main  # noqa: E402
from detail.gui import app as gui_app  # noqa: E402
from detail.gui import import_queue  # noqa: E402
from detail.gui import pages as gui_pages  # noqa: E402
from detail.gui import requirements  # noqa: E402
from detail.gui.app import MainWindow  # noqa: E402
from detail.gui.status_color import warn_ink  # noqa: E402
from detail.gui.status_notice import StatusNotice  # noqa: E402
from detail.storage import experiment_lock  # noqa: E402
from detail.storage import locations  # noqa: E402
from tests import code_package  # noqa: E402
from tests import lock_stand_in as other  # noqa: E402
from tests import queue_files  # noqa: E402
from tests import queue_stand_in  # noqa: E402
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
    assert label.palette().color(QPalette.ColorRole.WindowText) == warn_ink(notice)
    for rule in requirements.for_kind("label"):
        rule.check(label)


def _luminance(color: QColor) -> float:
    def linear(part: float) -> float:
        return part / 12.92 if part <= 0.04045 else ((part + 0.055) / 1.055) ** 2.4

    red, green, blue = (linear(c) for c in color.getRgbF()[:3])
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _contrast(a: QColor, b: QColor) -> float:
    dark, light = sorted((_luminance(a), _luminance(b)))
    return (light + 0.05) / (dark + 0.05)


def test_the_notice_is_readable_when_the_theme_turns_dark_under_it(qapp):
    """In a dark theme the status amber was 3.0 to 1 against the window. The usual minimum
    for text is 4.5 to 1, and the theme can change while the notice is up."""
    notice = StatusNotice("Restart Detail")
    notice.set_text(UPDATED)
    [label] = notice.findChildren(QLabel)
    for shade in ("#efefef", "#323232", "#1e1e1e"):
        palette = QPalette()
        palette.setColor(QPalette.ColorRole.Window, QColor(shade))
        notice.setPalette(palette)
        ink = label.palette().color(QPalette.ColorRole.WindowText)
        assert ink == warn_ink(notice), f"the ink did not follow the theme to {shade}"
        if QColor(shade).lightness() <= 127:
            assert _contrast(ink, QColor(shade)) >= 4.5, shade


def test_a_notice_without_a_route_has_no_button(qapp):
    assert StatusNotice().findChildren(QPushButton) == []


def test_a_notice_with_a_route_offers_one_button_that_says_where_it_goes(qapp):
    notice = StatusNotice("Show Active processes")
    notice.set_text("2 jobs are waiting.")
    notice.resize(1440, 40)
    notice.show()  # the row rule reads a laid-out, visible button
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
    ), "the button took the strip's width"
    button.click()
    assert routed == [True]


# --- the update notice in the main window ------------------------------------------ #
def test_the_notice_is_hidden_while_the_code_is_what_the_app_started_with(window):
    assert window._answered[0].code_changed is False
    assert window._code_notice.isHidden()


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
    assert facts == gui_app.StatusFacts(held=True, code_changed=None, queue_notice="")
    assert "could not check Detail's code for a change" in caplog.text


@pytest.mark.parametrize("showing", [False, True], ids=["hidden", "showing"])
def test_a_check_that_could_not_read_the_code_leaves_the_notice_as_it_is(
    window, showing
):
    window._code_notice.set_text(UPDATED if showing else None)
    window._on_status_facts(None, gui_app.StatusFacts(held=None, code_changed=None))
    assert window._code_notice.text() == (UPDATED if showing else None)


def _box(widget, window) -> QRect:
    """Where ``widget`` lies in ``window``."""
    return QRect(widget.mapTo(window, QPoint(0, 0)), widget.size())


@pytest.mark.parametrize(
    "experiment_open", [False, True], ids=["none open", "one open"]
)
def test_the_notice_is_a_strip_under_the_top_buttons_at_1440_by_810(
    qapp, window, package, tmp_path, experiment_open
):
    """Where the user looks, in line with the row above it: at the bottom right corner of
    the window it was missed, 4 px from the edge where everything else keeps 16."""
    if experiment_open:
        _open_experiment(window, tmp_path)
    window.resize(1440, 810)
    window.show()
    _update(package)
    _one_check(qapp, window)
    qapp.processEvents()

    notice = window._code_notice
    [label] = notice.findChildren(QLabel)
    [button] = notice.findChildren(QPushButton)
    if _RENDER_DIR:
        name = "experiment" if experiment_open else "home"
        window.grab().save(str(Path(_RENDER_DIR) / f"window_1440x810_{name}.png"))
    assert (window.width(), window.height()) == (1440, 810), "the window was pushed"
    for widget in (notice, label, button):
        assert widget.isVisible(), f"{type(widget).__name__} is not on screen"
    top = _box(window._version_history, window)
    strip = _box(notice, window)
    assert top.bottom() < strip.top(), "the strip is not under the top buttons"
    assert strip.bottom() < _box(window._scroll, window).top(), "it covers the page"
    assert strip.height() <= 2 * button.height(), "a strip, not a panel"
    # The right end of the row above, whichever button is last on this page.
    above = [window._version_history, window._page_help]
    right = max(_box(w, window).right() for w in above if w.isVisible())
    assert abs(_box(button, window).right() - right) <= 2, "out of line with that row"
    assert _box(label, window).left() - strip.left() >= 8, "the text touches the edge"
    assert label.height() >= label.heightForWidth(
        label.width()
    ), "the line is cut short"


def test_the_notice_wraps_in_a_narrow_window_rather_than_widening_it(qapp):
    notice = StatusNotice("Restart Detail")
    notice.set_text(UPDATED)
    assert notice.minimumSizeHint().width() < 350


# --- its button: Detail closes and opens again -------------------------------------- #
def _click_restart(window) -> None:
    [button] = window._code_notice.findChildren(QPushButton)
    assert button.text() == "Restart Detail"
    button.click()


def test_restart_closes_the_window_and_asks_to_be_started_again(qapp, window):
    window.show()
    assert window.restart_wanted is False
    _click_restart(window)
    assert not window.isVisible()
    assert window.restart_wanted is True


def test_closing_the_window_any_other_way_does_not_start_detail_again(qapp, window):
    window.show()
    assert window.close()
    assert window.restart_wanted is False


@pytest.mark.parametrize("answer, closes", [("dont", False), ("leave", True)])
def test_restart_asks_about_runs_in_progress_as_quitting_does(
    qapp, window, monkeypatch, answer, closes
):
    asked = []
    monkeypatch.setattr(window, "_active_runs", lambda: {"run": ["run_001"]})
    monkeypatch.setattr(
        window,
        "_confirm_quit",
        lambda active, waiting: asked.append(active) or answer,
    )
    window.show()
    _click_restart(window)
    assert asked == [{"run": ["run_001"]}]
    assert window.isVisible() is not closes
    assert window.restart_wanted is closes, "a refused restart is remembered"
    window._active_runs = dict  # nothing left to ask about when the test closes it
    window.close()


def test_a_restart_that_waits_for_writes_is_still_a_restart(qapp, window, monkeypatch):
    """*Wait, then quit* closes the window later, by itself: what was asked for was a
    restart, and it must not turn into a quit on the way."""
    waiting = []
    monkeypatch.setattr(gui_app.run_writes, "pending", lambda: 0 if waiting else 1)
    monkeypatch.setattr(gui_app.run_writes, "when_all_idle", waiting.append)
    monkeypatch.setattr(window, "_confirm_unwritten", lambda count: "wait")
    window.show()
    _click_restart(window)
    assert window.isVisible() and window.restart_wanted is False
    [then] = waiting
    then()  # the last write landed
    assert not window.isVisible()
    assert window.restart_wanted is True


def _starts(monkeypatch, *command: str) -> list[tuple]:
    """Make a restart run ``command`` (a real process), and return the modules it asked
    to start in its place."""
    asked = []

    def module_command(module, *args):
        asked.append((module, *args))
        return list(command)

    monkeypatch.setattr(gui_main.child_python, "module_command", module_command)
    return asked


def test_a_restart_starts_the_app_and_leaves_it_running(qapp, monkeypatch, tmp_path):
    boxes = _critical_boxes(monkeypatch)
    ran = tmp_path / "ran"
    asked = _starts(
        monkeypatch,
        sys.executable,
        "-c",
        f"import pathlib; pathlib.Path({str(ran)!r}).touch()",
    )
    gui_main._start_again()
    assert asked == [("detail.gui",)]
    assert ran.exists()
    assert boxes == [], "a Detail that started was reported as failed"


def test_a_restart_does_not_wait_for_the_new_detail_to_end(qapp, monkeypatch):
    boxes = _critical_boxes(monkeypatch)
    started = []
    real = subprocess.Popen

    def popen(*args, **kwargs):
        started.append(real(*args, **kwargs))
        return started[-1]

    monkeypatch.setattr(gui_main.subprocess, "Popen", popen)
    monkeypatch.setattr(gui_main, "RESTART_WATCH_S", 0.2)
    _starts(monkeypatch, sys.executable, "-c", "import time; time.sleep(60)")
    try:
        gui_main._start_again()
        assert started[0].poll() is None, "the new Detail was ended"
        assert boxes == []
    finally:
        started[0].kill()
        started[0].wait()


@pytest.mark.parametrize("missing", [False, True], ids=["ends at once", "no such file"])
def test_a_detail_that_does_not_come_back_is_said(qapp, monkeypatch, tmp_path, missing):
    """The old window is gone: with nothing said, the user is left with an empty screen."""
    boxes = _critical_boxes(monkeypatch)
    command = (
        [str(tmp_path / "no_python")]
        if missing
        else [sys.executable, "-c", "raise SystemExit(3)"]
    )
    _starts(monkeypatch, *command)
    gui_main._start_again()
    [(title, text)] = boxes
    assert title == "Restart Detail"
    assert "start it yourself" in text.lower()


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
        "2 failed: mouse_a, mouse_b — Detail was updated. Restart Detail to start new "
        "runs. "
        "See them under Active processes."
    )
    assert window._import_bar.isHidden()
    assert window.statusBar().currentMessage() == ""


# --- the queue's notice -------------------------------------------------------------- #
#: The sentences, typed here so a change of wording fails a test.
ONE_CUT_OFF = "1 run was cut off by a restart. Resume it to run it again."
TWO_CUT_OFF = "2 runs were cut off by a restart. Resume them to run them again."
PUT_BACK_START = "The queue's file could not be read and was put back as it was at "
PUT_BACK_END = ". A run added after that is not in the queue: add it again."
ROUTE = "Show Active processes →"


@pytest.fixture
def no_wake(monkeypatch):
    """The app's two calls that set waiting work going are stood in for. Asked for
    before ``window``: these tests write queue files by hand, and neither the app's
    start nor the open of an experiment may start a scheduler on one."""
    monkeypatch.setattr(gui_app.queue_store, "pick_up_requests", lambda: None)
    monkeypatch.setattr(gui_app.queue_store, "wake", lambda: None)


def _elsewhere(tmp_path) -> Path:
    """An experiment that is not the open one: the queue is the computer's, and its
    notice is about every experiment's runs."""
    folder = tmp_path / "elsewhere"
    if (folder / "config.yaml").is_file():
        return folder
    return queue_stand_in.experiment(folder)


def _cut_off(tmp_path, run_id: str) -> dict:
    """The entry of a job a restart cut off, as the next scheduler lists it."""
    entry = queue_stand_in.job_entry(_elsewhere(tmp_path), run_id=run_id)
    return queue_files.listed(
        entry,
        state="cut_off",
        pieces={"job": {"state": "cut_off"}},
        paused=True,
        paused_reason="restart",
    )


def _waiting(tmp_path, run_id: str, **members) -> dict:
    entry = queue_stand_in.job_entry(_elsewhere(tmp_path), run_id=run_id)
    return queue_files.listed(entry, **members)


@pytest.mark.parametrize(
    "experiment_open", [False, True], ids=["none open", "one open"]
)
@pytest.mark.parametrize(
    "runs, sentence", [(1, ONE_CUT_OFF), (2, TWO_CUT_OFF)], ids=["one run", "two runs"]
)
def test_the_queues_notice_shows_within_one_check_of_a_restart(
    qapp, no_wake, window, tmp_path, experiment_open, runs, sentence
):
    if experiment_open:
        _open_experiment(window, tmp_path)
    assert window._queue_notice.isHidden()

    cut_off = [_cut_off(tmp_path, f"an_{n:02d}") for n in range(1, runs + 1)]
    queue_files.write_queue([*cut_off, _waiting(tmp_path, "an_09")])
    facts = _one_check(qapp, window)

    assert facts.queue_notice == sentence
    assert window._queue_notice.text() == sentence
    assert window._code_notice.isHidden(), "the other notice is not this one's"
    # It reports; it closes nothing and opens nothing.
    assert (window._experiment is not None) is experiment_open


def test_the_queues_notice_goes_when_no_run_is_cut_off(qapp, no_wake, window, tmp_path):
    queue_files.write_queue([_cut_off(tmp_path, "an_01")])
    _one_check(qapp, window)
    assert window._queue_notice.text() == ONE_CUT_OFF

    queue_files.write_queue([_waiting(tmp_path, "an_01")])  # it was resumed
    facts = _one_check(qapp, window)

    assert facts.queue_notice == ""
    assert window._queue_notice.isHidden() and window._queue_notice.text() is None


def test_a_users_own_pause_is_not_announced(qapp, no_wake, window, tmp_path):
    paused = _waiting(tmp_path, "an_01", paused=True, paused_reason="user")
    queue_files.write_queue([paused], paused=True, paused_reason="user")
    facts = _one_check(qapp, window)
    assert facts.queue_notice == ""
    assert window._queue_notice.isHidden()


def test_the_queues_notice_says_that_the_queue_was_put_back(
    qapp, no_wake, window, tmp_path
):
    queue_files.write_queue(
        [_waiting(tmp_path, "an_01")], rebuilt_at="2026-12-30T10:00:00Z"
    )
    _one_check(qapp, window)

    text = window._queue_notice.text()
    assert text == api_queue.Queue.local().rebuilt_notice()
    assert text.startswith(PUT_BACK_START) and text.endswith(PUT_BACK_END)


def test_both_at_once_the_restart_is_said_first_then_the_put_back(
    qapp, no_wake, window, tmp_path
):
    queue_files.write_queue(
        [_cut_off(tmp_path, "an_01")], rebuilt_at="2026-12-30T10:00:00Z"
    )
    _one_check(qapp, window)

    text = window._queue_notice.text()
    assert text.startswith(f"{ONE_CUT_OFF} {PUT_BACK_START}")
    assert text.endswith(PUT_BACK_END)


@pytest.mark.parametrize(
    "experiment_open", [False, True], ids=["none open", "one open"]
)
def test_the_queues_notice_leads_to_active_processes(
    qapp, no_wake, window, tmp_path, experiment_open
):
    if experiment_open:
        _open_experiment(window, tmp_path)
    queue_files.write_queue([_cut_off(tmp_path, "an_01")])
    _one_check(qapp, window)
    window.show()
    assert window._mode != "runs"

    [button] = window._queue_notice.findChildren(QPushButton)
    assert button.text() == ROUTE
    for rule in requirements.for_kind("button"):
        rule.check(button)
    button.click()

    assert window._mode == "runs"
    assert type(window._content.currentWidget()).__name__ == "ActiveProcessesPage"
    # The page says it itself, in its table. Still true, so still said anywhere else, and
    # a check made on this page does not bring it back here.
    assert window._queue_notice.isHidden()
    _one_check(qapp, window)
    assert window._queue_notice.isHidden()
    window._switch_mode("config")
    assert window._queue_notice.text() == ONE_CUT_OFF


def test_status_facts_reads_the_queue_fact(package, tmp_path):
    assert gui_app._status_facts(None).queue_notice == ""  # no queue file yet
    queue_files.write_queue([_cut_off(tmp_path, "an_01"), _cut_off(tmp_path, "an_02")])
    assert gui_app._status_facts(None).queue_notice == TWO_CUT_OFF


def _raises(error):
    def call(*_args, **_kwargs):
        raise error

    return call


@pytest.mark.parametrize(
    "how", ["a read that raises", "a queue file that cannot be read"]
)
def test_a_queue_read_that_fails_is_logged_and_hides_no_other_fact(
    package, tmp_path, monkeypatch, caplog, how
):
    experiment = Experiment.create("study", tmp_path)
    if how == "a read that raises":
        queue_files.write_queue([_cut_off(tmp_path, "an_01")])
        monkeypatch.setattr(
            gui_app.Queue, "restart_notice", _raises(OSError("the drive went away"))
        )
    else:
        # Each sentence of the API answers None for such a file, as for a queue with
        # nothing to say. The fact must still say that nothing could be read.
        queue_files.spoil_queue()
        assert api_queue.Queue.local().restart_notice() is None
    with caplog.at_level(logging.ERROR):
        facts = gui_app._status_facts(experiment.dir)
    assert facts == gui_app.StatusFacts(
        held=True, code_changed=False, queue_notice=None
    )
    assert "could not read the job queue for its notice" in caplog.text


def test_a_computer_with_no_id_has_no_queue_and_nothing_to_say(
    package, monkeypatch, caplog
):
    """No queue folder can be named there, so nothing is queued. That is an answer,
    not a read that failed: it is not logged at every check, for as long as the app
    is open."""
    monkeypatch.setattr(
        gui_app.queue_store,
        "read_queue",
        _raises(experiment_lock.ComputerIdError("this computer has no id")),
    )
    with caplog.at_level(logging.WARNING):
        facts = gui_app._status_facts(None)
    assert facts.queue_notice == ""
    assert "job queue" not in caplog.text


@pytest.mark.parametrize("showing", [False, True], ids=["hidden", "showing"])
def test_a_check_that_could_not_read_the_queue_leaves_its_notice_as_it_is(
    qapp, no_wake, window, tmp_path, showing
):
    if showing:
        queue_files.write_queue([_cut_off(tmp_path, "an_01")])
        _one_check(qapp, window)
    said = ONE_CUT_OFF if showing else None
    assert window._queue_notice.text() == said

    queue_files.spoil_queue()
    facts = _one_check(qapp, window)

    assert facts.queue_notice is None
    assert window._queue_notice.text() == said
    # The same answer by hand, with no experiment open: nothing read, nothing changed.
    window._on_status_facts(None, gui_app.StatusFacts(held=None, code_changed=None))
    assert window._queue_notice.text() == said


def test_both_notices_and_the_import_bar_fit_at_1440_by_810(
    qapp, no_wake, window, package, tmp_path
):
    """Every line the window can show about itself, at once, with an experiment open:
    the update line, the queue's line at its longest, and the import bar in the status
    bar. Nothing is cut off, and nothing pushes the window."""
    _open_experiment(window, tmp_path)
    window.resize(1440, 810)
    window.show()
    _update(package)
    queue_files.write_queue(
        [_cut_off(tmp_path, "an_01"), _cut_off(tmp_path, "an_02")],
        rebuilt_at="2026-12-30T10:00:00Z",
    )
    _one_check(qapp, window)
    window._import_bar.setValue(400)
    window._import_bar.show()
    window.statusBar().showMessage("Importing cam_a (1/2) — Copying")
    qapp.processEvents()

    if _RENDER_DIR:
        window.grab().save(str(Path(_RENDER_DIR) / "window_1440x810_both_notices.png"))
    assert (window.width(), window.height()) == (1440, 810), "the window was pushed"
    code, queue = window._code_notice, window._queue_notice
    assert queue.text().startswith(f"{TWO_CUT_OFF} {PUT_BACK_START}")
    [code_button] = code.findChildren(QPushButton)
    [queue_button] = queue.findChildren(QPushButton)
    [queue_label] = queue.findChildren(QLabel)
    for widget in (code, queue, queue_button, queue_label, window._import_bar):
        assert widget.isVisible(), f"{type(widget).__name__} is not on screen"
    top = _box(window._version_history, window)
    first, second = _box(code, window), _box(queue, window)
    assert top.bottom() < first.top(), "the update line is not under the top buttons"
    assert (
        first.bottom() < second.top()
    ), "the queue's line is not under the update line"
    assert second.bottom() < _box(window._scroll, window).top(), "it covers the page"
    assert second.height() <= 2 * queue_button.height(), "a strip, not a panel"
    # The two buttons end at the same place, and each is as wide as its text.
    assert (
        abs(_box(queue_button, window).right() - _box(code_button, window).right()) <= 2
    )
    assert queue_button.width() <= queue_button.sizeHint().width()
    assert queue_label.height() >= queue_label.heightForWidth(
        queue_label.width()
    ), "the queue's line is cut short"
    inside = window.rect()
    for widget in (queue_button, queue_label, window._import_bar):
        assert inside.contains(_box(widget, window)), "cut off by the window's edge"


def test_the_queues_notice_wraps_in_a_narrow_window_rather_than_widening_it(qapp):
    notice = StatusNotice(ROUTE)
    notice.set_text(f"{TWO_CUT_OFF} {PUT_BACK_START}10:00{PUT_BACK_END}")
    assert notice.minimumSizeHint().width() < 350
