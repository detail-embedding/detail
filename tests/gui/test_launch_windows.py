"""The fit windows and the run pages' Resume start their run off the UI thread (#274).

**The class.** *A launch called inside the click that asks for it.* A launch takes the
experiment's lock, imports the runner modules, checks its input against files that may sit on
a network share, writes the run's record and starts a process. Six windows did all of that in
the slot of their button: Generate dataset, Auto-label, Train model and Distill (on both its
branches, the detector's ``distill`` and the keypoint model's ``distill_keypoints``), and the
model and distill run pages' Resume. The window was frozen for as long as the launch took,
with nothing on it saying why, and a second click queued behind the first started a second
run.

**How it hid.** Every test of these windows stubbed the launch with a function that returns at
once, so no test ever saw one of them while its launch ran. The source scan that keeps slow
work off the UI thread (``tests/gui/test_ui_thread_blocking.py``) named reads, previews and
exports, and no launch.

**The rule.** A window starts its run through ``gui/launch.py::launch_in_background`` (a
dialog that closes on its run) or ``gui/busy.py::run_busy`` (a button on a page). What the
window checks itself is checked first, on the UI thread, and every field is read there. The
scan above has the launch methods among its seams now, which is the structural half. This
file is the behaviour, through the real windows with a real worker thread held at a gate:
the launch runs on another thread; a success ends as it did before; a refusal says why and
gives the form back, each row in the state it had; a second click while one launch runs starts
nothing; and closing a fit window during its launch never loses a run that did start.

**A second class: a button that offers a stop nothing can carry out.** The first version of
these windows gave the fit windows the launch dialogs' busy state whole: Cancel live, reading
**Stop**, and a close request answered *Stopping*. A stop lands on a launch's next progress
report, and none of these four launches reports any, so the stop never landed and the run
always started. The fit windows now say what is true, as the export window does: Cancel
keeps its label and is greyed with the reason, and a close request is answered *Still
starting the run* on the status line. One function greys the form for both kinds of window
(``launch.set_form_busy``), told by ``stoppable`` which of the two Cancel is, and the same
flag decides what a close request does, so the button and the answer cannot disagree. The
launch dialogs still read **Stop**, pinned here beside the fit windows.

Each window is also rendered while its launch is held, and each fit window again after Esc,
for the change's author to read (``gui-surface-change``): set ``DETAIL_LAUNCH_RENDER_DIR``
to keep the pictures.
"""

import os
import threading
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtCore import QTimer  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QAbstractSpinBox  # noqa: E402
from PyQt6.QtWidgets import QComboBox  # noqa: E402
from PyQt6.QtWidgets import QDialog  # noqa: E402
from PyQt6.QtWidgets import QLabel  # noqa: E402
from PyQt6.QtWidgets import QLineEdit  # noqa: E402
from PyQt6.QtWidgets import QListWidget  # noqa: E402
from PyQt6.QtWidgets import QMessageBox  # noqa: E402
from PyQt6.QtWidgets import QPushButton  # noqa: E402
from PyQt6.QtWidgets import QWidget  # noqa: E402

from detail.api.experiment import Experiment  # noqa: E402
from detail.gui import fit as fit_gui  # noqa: E402
from detail.gui import keypoint_distill as kd_gui  # noqa: E402
from detail.gui import pages as pages_gui  # noqa: E402
from detail.gui.busy import BusyOverlay  # noqa: E402
from detail.gui.launch import CANNOT_STOP_REASON  # noqa: E402
from detail.gui.launch import LaunchAnalysisDialog  # noqa: E402
from detail.gui.launch import LaunchRunDialog  # noqa: E402
from detail.gui.launch import STARTING_REASON  # noqa: E402
from detail.gui.launch import STILL_STARTING  # noqa: E402
from detail.gui.launch import STOPPING_LAUNCH  # noqa: E402
from detail.gui.lifetime import alive  # noqa: E402
from detail.gui.lifetime import discard  # noqa: E402
from detail.storage import code_copies  # noqa: E402
from detail.storage import distill_runs as distill_store  # noqa: E402
from detail.storage import locations  # noqa: E402
from detail.storage import models as models_store  # noqa: E402
from tests import code_package  # noqa: E402
from tests import waits  # noqa: E402
from tests.gui.conftest import drain_until  # noqa: E402
from tests.gui.conftest import pump_for  # noqa: E402
from tests.gui.launches import Launch  # noqa: E402
from tests.gui.launches import answered  # noqa: E402
from tests.gui.test_fit import _complete_dataset  # noqa: E402
from tests.gui.test_fit import _experiment_with_run  # noqa: E402
from tests.gui.test_fit import _model  # noqa: E402
from tests.gui.test_launch import _experiment_with_mixed_recordings  # noqa: E402
from tests.pipeline.test_keypoint_dataset import taught  # noqa: E402,F401 — fixture
from tests.pipeline.test_keypoint_detect import (
    tracked,
)  # noqa: E402,F401 — `taught` needs it

#: Where the pictures of each window mid-launch go, when the author asks for them.
_RENDER_DIR = os.environ.get("DETAIL_LAUNCH_RENDER_DIR")

#: What a person types into or picks from on a form: all of it is greyed during a launch.
_INPUTS = (QLineEdit, QComboBox, QAbstractSpinBox, QListWidget, QPushButton)


@dataclass
class _Window:
    """One of the six windows, built as the app builds it and ready to launch."""

    widget: QWidget
    launch: Launch  # the stand-in for the launch method its button calls
    button: QPushButton  # the button that starts the run
    title: str  # the title of its refusal box
    #: Called by the stub before it returns, as the real launch writes the run's record.
    marks_running: object = None
    #: Rows that are off before any launch: a refused launch must not bring them back live.
    off: list = field(default_factory=list)
    #: A page's button that says its run is running, on the page rebuilt after a resume.
    running: str = ""

    @property
    def is_dialog(self) -> bool:
        return isinstance(self.widget, QDialog)


def _class_row(dialog) -> None:
    dialog._class_rows[0][0].setText("mouse")
    dialog._class_rows[0][1].setText("a mouse")


def _generate(env) -> _Window:
    dialog = fit_gui.GenerateDatasetDialog(_experiment_with_run(env.tmp_path))
    dialog._name.setText("mouse set")
    launch = Launch(env.monkeypatch, Experiment, "generate_dataset")
    return _Window(
        dialog, launch, dialog._ok_button, "Generate dataset", off=[dialog._every_n]
    )


def _label(env) -> _Window:
    experiment = Experiment.create("p", env.tmp_path)
    experiment.create_recording("recording_001")
    dialog = fit_gui.GenerateLabelingDialog(experiment)
    dialog._name.setText("mouse set")
    _class_row(dialog)
    launch = Launch(env.monkeypatch, Experiment, "label_dataset")
    # sam3 has one size, so its size row is off.
    return _Window(
        dialog, launch, dialog._ok_button, "Label dataset", off=[dialog._variant]
    )


def _train(env) -> _Window:
    experiment = _experiment_with_run(env.tmp_path)
    _complete_dataset(experiment)
    dialog = fit_gui.TrainModelDialog(experiment)
    dialog._name.setText("mouse yolo")
    launch = Launch(env.monkeypatch, Experiment, "train_model")
    return _Window(dialog, launch, dialog._ok_button, "Train model")


def _distill(env) -> _Window:
    env.monkeypatch.setattr(locations, "experiments_root", lambda: env.tmp_path)
    experiment = Experiment.create("p", env.tmp_path)
    experiment.create_recording("recording_001")
    dialog = fit_gui.DistillDialog(experiment)
    # The keypoint half lists its teachers off the UI thread as the window opens. Let that
    # land first, so the only thing that changes the form below is the launch.
    form = dialog.keypoint_form()
    drain_until(env.qapp, lambda: not form._examples._reading and not form._reading)
    pump_for(env.qapp, 20)
    dialog._name.setText("mouse fast")
    _class_row(dialog)
    launch = Launch(env.monkeypatch, Experiment, "distill")
    return _Window(dialog, launch, dialog._ok_button, "Distill", off=[dialog._variant])


def _distill_keypoints(env) -> _Window:
    """Distill's other branch: *Model type: Keypoints*, taught by a finished detect run."""
    it, _recording = env.request.getfixturevalue("taught")
    # The form lists its teachers through `run_busy`; read them inline so they are listed
    # when the test looks. The launch under test goes through `gui/launch.py`, not this.
    env.monkeypatch.setattr(
        kd_gui, "run_busy", lambda target, fn, on_done, **k: on_done(fn())
    )
    dialog = fit_gui.DistillDialog(it.experiment, model_type="keypoints")
    form = dialog.keypoint_form()
    form._kind.setCurrentIndex(form._kind.findData("keypoint_detect"))
    dialog._name.setText("fast rats")
    form._score_cutoff.setValue(
        0.4
    )  # the fake method has no default: Distill waits on it
    launch = Launch(env.monkeypatch, Experiment, "distill_keypoints")
    return _Window(dialog, launch, dialog._ok_button, "Distill")


def _button(page, text: str) -> QPushButton:
    found = [b for b in page.findChildren(QPushButton) if b.text() == text]
    assert len(found) == 1, f"{len(found)} buttons read {text!r}"
    return found[0]


def _resume_training(env) -> _Window:
    experiment = _experiment_with_run(env.tmp_path)
    _model(experiment, "cancelled")  # killed mid-run: its checkpoint can resume
    page = pages_gui.ModelDetailPage(experiment, "model_001")

    def marks_running(exp) -> None:
        mdir = models_store.model_dir(exp.dir, "model_001")
        record = models_store.read_model_yaml(mdir)
        models_store.write_model_yaml(mdir, {**record, "status": "running"})

    launch = Launch(env.monkeypatch, Experiment, "resume_training")
    return _Window(
        page,
        launch,
        _button(page, "Resume training"),
        "Resume training",
        marks_running=marks_running,
        running="Cancel model",
    )


def _distill_record(status: str) -> dict:
    return {
        "id": "distill_001",
        "name": "m",
        "status": status,
        "stages": {
            "label": {"status": "complete", "dataset_id": "dataset_001"},
            "train": {"status": status},
        },
    }


def _resume_distill(env) -> _Window:
    experiment = _experiment_with_run(env.tmp_path)
    distill_store.write_run(experiment.dir, "distill_001", _distill_record("failed"))
    page = pages_gui.DistillRunDetail(experiment, "distill_001")

    def marks_running(exp) -> None:
        distill_store.write_run(exp.dir, "distill_001", _distill_record("running"))

    launch = Launch(env.monkeypatch, Experiment, "resume_distill")
    return _Window(
        page,
        launch,
        _button(page, "Resume distill"),
        "Resume distill",
        marks_running=marks_running,
        running="Cancel distill",
    )


_DIALOGS = {
    "generate dataset": _generate,
    "label dataset": _label,
    "train model": _train,
    "distill": _distill,
    "distill keypoints": _distill_keypoints,
}
_PAGES = {"resume training": _resume_training, "resume distill": _resume_distill}
_WINDOWS = {**_DIALOGS, **_PAGES}


@dataclass
class _Env:
    qapp: object
    tmp_path: Path
    monkeypatch: object
    request: object


@pytest.fixture
def env(qapp, tmp_path, monkeypatch, request) -> _Env:
    return _Env(qapp, tmp_path, monkeypatch, request)


@pytest.fixture
def refusals(monkeypatch) -> list:
    """Every refusal box shown, as ``(title, text)``, instead of a box that waits for a click."""
    shown: list = []
    monkeypatch.setattr(
        QMessageBox, "critical", lambda *a, **k: shown.append((a[1], a[2])) or None
    )
    return shown


@pytest.fixture
def open_windows(qapp):
    """Show a window, and take it down after the test whatever state its launch is in."""
    opened: list[_Window] = []

    def show(window: _Window) -> _Window:
        opened.append(window)
        if not window.is_dialog:
            window.widget.resize(900, 700)
        window.widget.show()
        qapp.processEvents()
        return window

    yield show
    for window in opened:
        window.launch.release()
        for worker in _workers(window):
            waits.finished(worker, "a worker the window started")
        pump_for(qapp, 50)
        discard(window.widget)
    pump_for(qapp, 50)


def _workers(window: _Window) -> list:
    if not alive(
        window.widget
    ):  # a test that tore its page down: nothing is held on it
        return []
    held = (getattr(window.widget, name, None) for name in ("_launch_call", "_worker"))
    return [worker for worker in held if worker is not None]


def _enabled(window: _Window) -> dict:
    """Whether each widget of the window answers input, by widget."""
    return {w: w.isEnabled() for w in window.widget.findChildren(QWidget)}


def _render(window: _Window, name: str) -> None:
    """The picture of the window as it is now, kept when the author asked for the pictures."""
    picture = window.widget.grab()
    assert not picture.isNull() and picture.width() > 100
    if _RENDER_DIR:
        assert picture.save(str(Path(_RENDER_DIR) / f"{name.replace(' ', '_')}.png"))


def _overlay_text(page) -> str:
    """What the page's busy cover says once it is showing, or empty."""
    shown = [o for o in page.findChildren(BusyOverlay) if o._revealed]
    return shown[0]._label.text() if shown else ""


# --- the launch runs off the UI thread, and a success is what it was ---------------- #
@pytest.mark.parametrize("name", _DIALOGS)
def test_a_fit_window_launches_off_the_ui_thread_and_closes_on_its_run(
    env, open_windows, refusals, name
):
    window = open_windows(_DIALOGS[name](env))
    dialog = window.widget

    window.button.click()
    answered(env.qapp, dialog)

    assert len(window.launch.threads) == 1
    assert (
        window.launch.threads[0] != threading.get_ident()
    ), f"{window.launch.method} ran on the UI thread"
    assert dialog.run_handle is window.launch.handle
    assert dialog.result() == QDialog.DialogCode.Accepted and not dialog.isVisible()
    assert refusals == []


@pytest.mark.parametrize("name", _PAGES)
def test_resume_launches_off_the_ui_thread_and_streams_the_run_on_its_page(
    env, open_windows, refusals, name
):
    window = open_windows(_PAGES[name](env))
    page = window.widget
    resume = window.button.text()
    window.launch.before_return = window.marks_running

    window.button.click()
    drain_until(env.qapp, lambda: getattr(page, "_worker", None) is not None)

    assert len(window.launch.threads) == 1
    assert (
        window.launch.threads[0] != threading.get_ident()
    ), f"{window.launch.method} ran on the UI thread"
    # As before: the page streams the handle the launch returned, and is rebuilt around a
    # run that is now running, so Resume is gone and its Cancel is there.
    assert page._worker._handle is window.launch.handle
    waits.finished(page._worker, "the page's progress worker")
    pump_for(env.qapp, 50)  # the ended run's own rebuild, and the old buttons' deletion
    texts = {b.text() for b in page.findChildren(QPushButton)}
    assert window.running in texts and resume not in texts
    assert _overlay_text(page) == "" and refusals == []


# --- a refusal says why and gives the form back -------------------------------------- #
@pytest.mark.parametrize("name", _WINDOWS)
def test_a_refusal_shows_its_message_and_gives_the_form_back(
    env, open_windows, refusals, name
):
    window = open_windows(_WINDOWS[name](env))
    before = _enabled(window)
    assert not any(row.isEnabled() for row in window.off)
    window.launch.refusal = ValueError("no such thing")

    window.button.click()
    drain_until(env.qapp, lambda: bool(refusals))

    assert refusals == [(window.title, "no such thing")]
    assert window.launch.threads[0] != threading.get_ident()
    assert window.widget.isVisible()
    # Every widget answers as it did before the click: what was off is still off.
    after = _enabled(window)
    assert {w: after.get(w) for w in before} == before
    assert not any(row.isEnabled() for row in window.off)
    assert window.button.isEnabled() and window.button.toolTip() == ""
    if window.is_dialog:
        dialog = window.widget
        assert dialog.result() != QDialog.DialogCode.Accepted
        assert dialog.run_handle is None
        assert dialog._status.text() == ""
        cancel = dialog._cancel_button
        assert cancel.text() == "Cancel" and cancel.isEnabled()
        assert cancel.toolTip() == ""
    else:
        pump_for(env.qapp, 300)  # past the cover's show delay: it must not appear now
        assert _overlay_text(window.widget) == ""
    # ...and the window launches again once the reason is gone.
    window.launch.refusal = None
    window.launch.before_return = window.marks_running
    window.button.click()
    if window.is_dialog:
        answered(env.qapp, window.widget)
        assert window.widget.run_handle is window.launch.handle
    else:
        page = window.widget
        drain_until(env.qapp, lambda: getattr(page, "_worker", None) is not None)
    assert len(window.launch.threads) == 2


def test_a_missing_file_refuses_a_keypoint_distill_in_its_own_words(
    env, open_windows, refusals
):
    """The keypoint branch reads a missing file and an unknown name as refusals, text alone
    (``start_keypoint_distill``), as it did when it launched inside the click."""
    window = open_windows(_distill_keypoints(env))
    window.launch.refusal = KeyError("no such set")

    window.button.click()
    drain_until(env.qapp, lambda: bool(refusals))

    assert refusals == [("Distill", "'no such set'")]  # not "KeyError: 'no such set'"
    assert window.button.isEnabled()


def test_the_real_launch_refuses_from_its_thread_and_the_page_says_so(
    env, open_windows, refusals
):
    """No stand-in here: the real ``resume_training`` runs on the launch thread, takes the
    experiment's lock there, reads the model's record and refuses a training that kept no
    job to resume. Its own sentence reaches the page, and Resume is live again."""
    experiment = _experiment_with_run(env.tmp_path)
    _model(experiment, "cancelled")
    page = pages_gui.ModelDetailPage(experiment, "model_001")
    page.resize(900, 700)
    page.show()
    button = _button(page, "Resume training")
    try:
        button.click()
        assert not button.isEnabled()
        drain_until(env.qapp, lambda: bool(refusals))

        ((title, text),) = refusals
        assert title == "Resume training"
        assert text.startswith(
            "model 'model_001' has no recorded training job to resume"
        )
        assert button.isEnabled() and button.toolTip() == ""
    finally:
        discard(page)
        pump_for(env.qapp, 50)


def test_a_launch_after_an_update_is_refused_in_the_window_and_can_be_tried_again(
    env, open_windows, refusals
):
    """No stand-in for the launch: Detail's code changed since this process started, and
    the real ``resume_training`` refuses on the launch thread. The window shows the one
    sentence in its box, and Resume stays live: one refusal, in the API, not a greying
    rule in every window (§6 *A run keeps its code*). The package is the stand-in of
    ``tests/code_package.py``, changed on disk."""
    package = code_package.make_package(env.tmp_path / "source")
    code_package.use_package(env.monkeypatch, package)
    env.monkeypatch.setenv(code_copies.COPIES_DIR_ENV, str(env.tmp_path / "copies"))
    experiment = _experiment_with_run(env.tmp_path)  # records the start
    _model(experiment, "cancelled")
    (package / "cli.py").write_text("# an update\n", encoding="utf-8")
    page = pages_gui.ModelDetailPage(experiment, "model_001")
    page.resize(900, 700)
    page.show()
    button = _button(page, "Resume training")
    try:
        button.click()
        drain_until(env.qapp, lambda: bool(refusals))

        assert refusals == [
            (
                "Resume training",
                "Detail was updated. Restart Detail to start new runs.",
            )
        ]
        assert button.isEnabled() and button.toolTip() == ""
        assert not (env.tmp_path / "copies").exists()
    finally:
        discard(page)
        pump_for(env.qapp, 50)


# --- while it launches --------------------------------------------------------------- #
@pytest.mark.parametrize("name", _DIALOGS)
def test_a_second_click_while_a_fit_window_launches_starts_nothing(
    env, open_windows, refusals, name
):
    window = open_windows(_DIALOGS[name](env))
    dialog = window.widget
    window.launch.hold()

    window.button.click()
    window.launch.wait_until_running()
    env.qapp.processEvents()

    # The form is greyed and the line under it says what is happening. Cancel is greyed
    # too and says why: this launch cannot be stopped, so nothing on the window reads Stop.
    inputs = [w for w in dialog.findChildren(QWidget) if isinstance(w, _INPUTS)]
    live = [w for w in inputs if w.isEnabled()]
    assert live == [], f"still live during the launch: {live}"
    assert not window.button.isEnabled()
    assert window.button.toolTip() == STARTING_REASON
    assert dialog._status.text() == "Starting…" and dialog._status.isEnabled()
    assert dialog._status.isVisible()
    cancel = dialog._cancel_button
    assert not cancel.isEnabled() and cancel.isVisible()
    assert cancel.text() == "Cancel"
    assert cancel.toolTip() == CANNOT_STOP_REASON
    assert CANNOT_STOP_REASON == (
        "The run is being started. It cannot be stopped part-way."
    )
    assert "Stop" not in {b.text() for b in dialog.findChildren(QPushButton)}
    _render(window, name)

    window.button.click()
    QTest.keyClick(dialog, Qt.Key.Key_Return)  # Enter is OK in a modal dialog
    env.qapp.processEvents()
    window.launch.release()
    answered(env.qapp, dialog)

    assert len(window.launch.calls) == 1, "a second run was started"
    assert dialog.run_handle is window.launch.handle and refusals == []


@pytest.mark.parametrize("name", _PAGES)
def test_a_second_click_while_a_page_resumes_starts_nothing(
    env, open_windows, refusals, name
):
    window = open_windows(_PAGES[name](env))
    page = window.widget
    window.launch.before_return = window.marks_running
    window.launch.hold()

    window.button.click()
    window.launch.wait_until_running()
    drain_until(env.qapp, lambda: _overlay_text(page) != "")

    # The page is covered, saying what is happening, and Resume is greyed with its reason.
    assert _overlay_text(page) == "Starting…"
    assert not window.button.isEnabled()
    assert window.button.toolTip() == "The run is being started."
    _render(window, name)

    window.button.click()
    QTest.keyClick(
        window.button, Qt.Key.Key_Space
    )  # the key that presses a focused button
    env.qapp.processEvents()
    window.launch.release()
    drain_until(env.qapp, lambda: getattr(page, "_worker", None) is not None)

    assert len(window.launch.calls) == 1, "a second run was started"
    assert refusals == []


#: How a user asks a fit window to close while its Cancel is greyed.
_CLOSE_REQUESTS = ("escape", "window close")


@pytest.mark.parametrize("how", _CLOSE_REQUESTS)
@pytest.mark.parametrize("name", _DIALOGS)
def test_closing_a_fit_window_while_it_launches_keeps_the_run_it_started(
    env, open_windows, refusals, name, how
):
    """None of these launches reports progress, so a stop has nothing to land on: the run
    starts. The window does not pretend otherwise. It stays open, its status line says the
    run is still starting and cannot be stopped, nothing is asked of the launch, and it
    closes as accepted with the run, as the export window does while it submits
    (``tests/gui/test_dialog_owns_its_work.py``).
    """
    window = open_windows(_DIALOGS[name](env))
    dialog = window.widget
    window.launch.hold()

    window.button.click()
    window.launch.wait_until_running()
    env.qapp.processEvents()
    assert dialog._status.text() == "Starting…"
    if how == "escape":
        QTest.keyClick(dialog, Qt.Key.Key_Escape)
    else:
        dialog.close()
    env.qapp.processEvents()

    assert dialog.isVisible(), "closed as cancelled while its run was being started"
    assert dialog._status.text() == (
        "Still starting the run. It cannot be stopped part-way; it opens on its own page "
        "in a moment."
    )
    assert STILL_STARTING == dialog._status.text() != STOPPING_LAUNCH
    assert dialog._status.isEnabled() and dialog._status.isVisible()
    assert not dialog._launch_call.cancel_requested(), "a stop was asked for"
    cancel = dialog._cancel_button
    assert cancel.text() == "Cancel" and not cancel.isEnabled()
    assert cancel.toolTip() == CANNOT_STOP_REASON
    if how == "escape":
        _render(window, f"{name} after esc")
    window.launch.release()
    answered(env.qapp, dialog)
    waits.until(env.qapp, lambda: not dialog.isVisible(), "the launched window closing")
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.run_handle is window.launch.handle
    assert refusals == []


def test_a_refusal_after_a_close_request_gives_the_form_and_cancel_back(
    env, open_windows, refusals
):
    """Esc while the run is being started, and then the launch is refused: the *still
    starting* line goes, the refusal is shown, and Cancel closes the window again."""
    window = open_windows(_generate(env))
    dialog = window.widget
    window.launch.refusal = ValueError("no such thing")
    window.launch.hold()

    window.button.click()
    window.launch.wait_until_running()
    QTest.keyClick(dialog, Qt.Key.Key_Escape)
    env.qapp.processEvents()
    assert dialog._status.text() == STILL_STARTING
    window.launch.release()
    drain_until(env.qapp, lambda: bool(refusals))

    assert refusals == [("Generate dataset", "no such thing")]
    assert dialog.isVisible() and dialog._status.text() == ""
    cancel = dialog._cancel_button
    assert cancel.isEnabled() and cancel.toolTip() == "" and cancel.text() == "Cancel"
    cancel.click()
    assert not dialog.isVisible()
    assert dialog.result() == QDialog.DialogCode.Rejected and dialog.run_handle is None


def test_distill_keeps_its_button_in_step_with_its_form_around_a_launch(
    env, open_windows, refusals
):
    """Distill's own step beside the shared greying (``DistillDialog._launching_changed``).
    The keypoint form reports whether it is ready from reads off the UI thread: a report
    landing while the run is being started must not light Distill again, and after a
    refusal Distill is what the form says of it now, greyed with the form's reason."""
    window = open_windows(_distill_keypoints(env))
    dialog = window.widget
    form = dialog.keypoint_form()
    window.launch.refusal = ValueError("no such thing")
    window.launch.hold()

    window.button.click()
    window.launch.wait_until_running()
    env.qapp.processEvents()
    form.readiness_changed.emit()

    assert (
        not window.button.isEnabled()
    ), "a report from the form lit Distill mid-launch"
    assert window.button.toolTip() == STARTING_REASON

    env.monkeypatch.setattr(form, "blocker", lambda: "Tick a teacher run.")
    window.launch.release()
    drain_until(env.qapp, lambda: bool(refusals))

    assert refusals == [("Distill", "no such thing")]
    assert not window.button.isEnabled()
    assert window.button.toolTip() == "Tick a teacher run."
    assert dialog.why_text() == "Tick a teacher run."
    assert dialog._cancel_button.isEnabled()


# --- the launch dialogs: the same function, and a stop that can land ----------------- #
def _stand_in_for_the_form(dialog) -> None:
    """Make the dialog's form one that takes any recordings and has nothing to refuse:
    these tests are about the window's launch, not about a module's form. Before the
    recordings are checked, because the window reads the form as they are (it greys Run
    with the form's reason), and the bare runs of this experiment are ones a real form
    cannot read."""
    form = dialog._config
    form.resolve_recordings = lambda recordings: None
    form.apply_recordings = lambda recordings, resolved: None
    form.validation_error = lambda: None
    form.config = lambda: {}
    form.covered_recording_ids = lambda: None


def _launch_dialog(env, dialog_class, method: str, title: str) -> _Window:
    dialog = dialog_class(_experiment_with_mixed_recordings(env.tmp_path))
    if dialog_class is LaunchRunDialog:
        dialog._module_combo.setCurrentIndex(dialog._module_combo.findData("detection"))
    _stand_in_for_the_form(dialog)
    dialog._select_all.click()
    launch = Launch(env.monkeypatch, Experiment, method)
    return _Window(dialog, launch, dialog._ok_button, title)


_LAUNCH_DIALOGS = {
    "launch run": (LaunchRunDialog, "run_processing", "Launch run"),
    "launch analysis": (LaunchAnalysisDialog, "run_analysis", "Launch analysis"),
}


#: Whether a stop can land on the launch: a processing launch reports each recording it
#: checks, an analysis launch reports nothing.
_CAN_BE_STOPPED = {"launch run": True, "launch analysis": False}


@pytest.mark.parametrize("name", _LAUNCH_DIALOGS)
def test_a_launch_dialog_greys_its_form_the_same_way_and_offers_the_stop_it_can_keep(
    env, open_windows, refusals, name
):
    """The launch dialogs grey their form through the function the fit windows use. The
    processing dialog keeps what is its own: Cancel stays live and reads **Stop**, and a
    close request asks the launch to stop. The analysis dialog's launch cannot be stopped,
    so its Cancel is greyed with why and a close request is answered on the status line.
    A refusal gives every row back as it was."""
    stoppable = _CAN_BE_STOPPED[name]
    window = open_windows(_launch_dialog(env, *_LAUNCH_DIALOGS[name]))
    dialog = window.widget
    before = _enabled(window)
    n_selected = len(dialog._selected_recordings())
    assert n_selected >= 1
    window.launch.refusal = ValueError("no such thing")
    window.launch.hold()

    window.button.click()
    window.launch.wait_until_running()
    env.qapp.processEvents()

    cancel = dialog._cancel_button
    inputs = [w for w in dialog.findChildren(QWidget) if isinstance(w, _INPUTS)]
    live = [w for w in inputs if w.isEnabled() and w is not cancel]
    assert live == [], f"still live during the launch: {live}"
    assert not dialog._start_from.isEnabled()  # a pick now would rebuild the form
    assert not window.button.isEnabled()
    assert window.button.toolTip() == STARTING_REASON
    assert dialog._status.text() == f"Validating {n_selected} recording(s)…"
    assert dialog._status.isEnabled() and dialog._status.isVisible()
    if stoppable:
        assert cancel.isEnabled() and cancel.text() == "Stop" and cancel.toolTip() == ""
    else:
        assert not cancel.isEnabled() and cancel.text() == "Cancel"
        assert cancel.toolTip() == CANNOT_STOP_REASON
    _render(window, name)

    window.launch.release()
    drain_until(env.qapp, lambda: bool(refusals))

    assert refusals == [(window.title, "no such thing")]
    after = _enabled(window)
    assert {w: after.get(w) for w in before} == before
    assert window.button.isEnabled() and window.button.toolTip() == ""
    assert cancel.isEnabled() and cancel.text() == "Cancel"
    assert dialog._status.text() == ""

    # Launched again, a close request asks this launch to stop, and says so.
    window.launch.refusal = None
    window.launch.hold()
    window.button.click()
    window.launch.wait_until_running()
    QTest.keyClick(dialog, Qt.Key.Key_Escape)
    env.qapp.processEvents()
    assert dialog.isVisible()
    assert dialog._launch_call.cancel_requested() is stoppable
    assert dialog._status.text() == (STOPPING_LAUNCH if stoppable else STILL_STARTING)
    assert not cancel.isEnabled() and cancel.text() == (
        "Stop" if stoppable else "Cancel"
    )
    # The stand-in reports nothing, so the stop has nowhere to land and the run starts.
    window.launch.release()
    answered(env.qapp, dialog)
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.run_handle is window.launch.handle


@pytest.mark.parametrize("name", _PAGES)
def test_leaving_a_page_while_it_resumes_touches_nothing_that_is_gone(
    env, open_windows, refusals, name
):
    """The shell swaps a page out with ``deleteLater``. A resume answering after that is
    dropped by its worker rather than rebuilding a page that no longer exists."""
    window = open_windows(_PAGES[name](env))
    page = window.widget
    streamed = []
    env.monkeypatch.setattr(page, "_start_live", streamed.append)
    window.launch.hold()

    window.button.click()
    window.launch.wait_until_running()
    discard(page)
    pump_for(env.qapp, 50)
    window.launch.release()
    pump_for(env.qapp, 300)

    assert len(window.launch.calls) == 1 and streamed == [] and refusals == []


# --- what a window checks itself is checked first, on the UI thread ------------------ #
@pytest.mark.parametrize("name", ["generate dataset", "label dataset", "train model"])
def test_a_missing_name_is_asked_for_before_anything_is_launched(
    env, open_windows, monkeypatch, name
):
    window = open_windows(_DIALOGS[name](env))
    dialog = window.widget
    asked = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: asked.append(a[2]))
    dialog._name.setText("")

    window.button.click()
    pump_for(env.qapp, 50)

    assert asked == ["Name is required."]
    assert window.launch.calls == [] and not hasattr(dialog, "_launch_call")
    assert window.button.isEnabled() and dialog._status.text() == ""


# --- through the page that opens each fit window ------------------------------------- #
def _datasets_page(env, handed):
    experiment = _experiment_with_run(env.tmp_path)
    return pages_gui.DatasetsPage(experiment, lambda _id: None, handed.append)


def _models_page(env, handed):
    env.monkeypatch.setattr(locations, "experiments_root", lambda: env.tmp_path)
    experiment = _experiment_with_run(env.tmp_path)
    _complete_dataset(experiment)
    return pages_gui.ModelsPage(
        experiment, lambda _id: None, handed.append, on_distill_launched=handed.append
    )


def _name_only(dialog) -> None:
    dialog._name.setText("made from the page")


def _name_and_class(dialog) -> None:
    _name_only(dialog)
    _class_row(dialog)


#: page builder, the page's button, the dialog it opens, how to fill it, the launch it makes.
_ENTRIES = {
    "generate dataset": (
        _datasets_page,
        "Generate dataset",
        fit_gui.GenerateDatasetDialog,
        _name_only,
        "generate_dataset",
    ),
    "label dataset": (
        _datasets_page,
        "Auto-label",
        fit_gui.GenerateLabelingDialog,
        _name_and_class,
        "label_dataset",
    ),
    "train model": (
        _models_page,
        "Train from dataset…",
        fit_gui.TrainModelDialog,
        _name_only,
        "train_model",
    ),
    "distill": (
        _models_page,
        "＋ Distill new model",
        fit_gui.DistillDialog,
        _name_and_class,
        "distill",
    ),
}


@pytest.mark.parametrize("name", _ENTRIES)
def test_the_page_that_opens_a_fit_window_is_handed_the_run_it_started(
    env, refusals, monkeypatch, name
):
    """The way a user reaches each fit window: a button on a page, a modal window, and the
    page handed the run when the window closes. The window is filled and its button pressed
    from inside its own modal loop, where the launch's answer is delivered."""
    build_page, opener, dialog_class, fill, method = _ENTRIES[name]
    handed: list = []
    page = build_page(env, handed)
    launch = Launch(monkeypatch, Experiment, method)
    seen = {}
    real_exec = dialog_class.exec

    def driven_exec(dialog):
        def press() -> None:
            seen["modal"] = dialog.isModal()
            fill(dialog)
            dialog._ok_button.click()

        QTimer.singleShot(0, press)
        # A failsafe, not a budget: a window that never answers is closed, and fails below.
        # Owned by the window, so it goes with it and never fires into a later test.
        failsafe = QTimer(dialog)
        failsafe.setSingleShot(True)
        failsafe.timeout.connect(lambda: dialog.done(QDialog.DialogCode.Rejected))
        failsafe.start(waits.WORKER_TIMEOUT_MS)
        return real_exec(dialog)

    monkeypatch.setattr(dialog_class, "exec", driven_exec)
    page.resize(800, 600)
    page.show()
    env.qapp.processEvents()
    try:
        _button(page, opener).click()
        assert handed == [launch.handle], "the page was not handed the run"
        assert seen == {"modal": True}
        assert launch.threads[0] != threading.get_ident()
        assert refusals == []
    finally:
        discard(page)
        pump_for(env.qapp, 50)


def test_the_status_line_is_there_before_a_launch_so_the_form_does_not_jump(
    env, open_windows
):
    """The line is on the form from the start, empty, as the launch dialogs keep theirs."""
    window = open_windows(_generate(env))
    status = window.widget._status
    assert isinstance(status, QLabel) and status.text() == ""
    assert status.isVisible() and status.height() > 0
