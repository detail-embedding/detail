"""The launch windows are one class with one shared body (#287 step 4).

**The class: two copies of one window.** ``LaunchRunDialog`` and ``LaunchAnalysisDialog``
each built their own module combo, Start from row and note, recordings list, config form
and status line, and the copies had drifted: only the processing window greyed the
recordings its chosen upstream run does not cover, and only the analysis window loaded a
run's settings without ticking its recordings. A fix made in one window reached the
other only when somebody remembered there were two.

They are one class now, ``LaunchWindow``, hosting one ``LaunchBody`` (Start from and the
module's form). What a family states is which modules it lists, what makes a recording
eligible, the call that launches, and whether a launch can be stopped. Every test here
that is about the window runs over both families, so the two cannot drift again without
one of them failing.

**Run is greyed, with its reason.** Run used to be live always, and said what was wrong
in a message box after the click. It is enabled now only when an available recording is
checked and the form has nothing to refuse; greyed, its tooltip and the status line give
the first reason. The check at the click stays.

**A queue that does not answer.** A launch that raises ``QueueNotAnsweringError`` has
added its run. The window shows the message and closes with no handle, so Run cannot be
clicked a second time and add a second run, and what opened the window refreshes its
list and opens no run page.
"""

from __future__ import annotations

import os
import pathlib

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtWidgets import QCheckBox  # noqa: E402
from PyQt6.QtWidgets import QDialog  # noqa: E402
from PyQt6.QtWidgets import QLabel  # noqa: E402
from PyQt6.QtWidgets import QMessageBox  # noqa: E402

from detail.api.experiment import Experiment  # noqa: E402
from detail.core.errors import QueueNotAnsweringError  # noqa: E402
from detail.gui import launch_body  # noqa: E402
from detail.gui import pages as gui_pages  # noqa: E402
from detail.gui.compute_target import ComputeTargetRow  # noqa: E402
from detail.gui.forms import AdvancedSection  # noqa: E402
from detail.gui.launch import SELECT_A_RECORDING  # noqa: E402
from detail.gui.launch import LaunchAnalysisDialog  # noqa: E402
from detail.gui.launch import LaunchRunDialog  # noqa: E402
from detail.gui.launch import LaunchWindow  # noqa: E402
from detail.gui.launch_body import LaunchBody  # noqa: E402
from detail.gui.modules.registry import ANALYSIS_GUI_MODULES  # noqa: E402
from detail.gui.modules.registry import GUI_MODULES  # noqa: E402
from detail.gui.modules.registry import ConfigWidget  # noqa: E402
from detail.gui.workers import BackgroundCall  # noqa: E402
from detail.storage import locations  # noqa: E402
from detail.storage import recording as recording_store  # noqa: E402
from tests import experiments  # noqa: E402
from tests import gpu_readings  # noqa: E402
from tests.gui import launches  # noqa: E402
from tests.gui.conftest import drain_until  # noqa: E402
from tests.gui.conftest import pump_for  # noqa: E402

#: Where the rendered windows go, when the author asks for them.
_RENDER_DIR = os.environ.get("DETAIL_LAUNCH_BODY_RENDER_DIR")

#: Each family: its window, the module a test opens it on, and the launch it calls.
FAMILIES = {
    "processing": (LaunchRunDialog, "tracking", "run_processing", "Launch run"),
    "analysis": (
        LaunchAnalysisDialog,
        "location_export",
        "run_analysis",
        "Launch analysis",
    ),
}


class _SyncBackgroundCall(BackgroundCall):
    """Run the callable inline, so a form's off-thread resolution lands at once."""

    def start(self):  # type: ignore[override]
        self.run()


@pytest.fixture(autouse=True)
def _resolve_inline(monkeypatch):
    monkeypatch.setattr(launch_body, "BackgroundCall", _SyncBackgroundCall)


_VIDEO = {
    "files": [
        {
            "index": 0,
            "id": "part_001",
            "file": "video/part_001.mp4",
            "timestamps": {"generated": None, "user": None, "active": "generated"},
        }
    ]
}


def _experiment(tmp_path) -> Experiment:
    """Three recordings. ``first`` and ``second`` each have a video, a detection run and
    a tracking run on it, but their detection runs were made at different settings, so no
    one upstream run is in both: a tracking run of one is not in the other. ``bare`` has
    nothing, so it is eligible for no module."""
    experiment = Experiment.create("p", tmp_path)
    for name, conf in (("first", 0.5), ("second", 0.1)):
        recording = experiment.create_recording(name)
        data = recording_store.read_recording(recording.dir)
        data["video"] = _VIDEO
        data["detection_runs"] = [
            experiments.run_entry(
                "detection", "det_01", model_id="sam3", conf_threshold=conf
            )
        ]
        data["tracking_runs"] = [
            experiments.run_entry(
                "tracking",
                "track_01",
                detection_run_id="det_01",
                tracker_id="anchor_tracker",
            )
        ]
        recording_store.write_recording(recording.dir, data)
    experiment.create_recording("bare")
    return experiment


def _open(family: str, tmp_path, seed=None):
    window_class, module_id, _method, _title = FAMILIES[family]
    dialog = window_class(_experiment(tmp_path), seed=seed)
    if seed is None:
        dialog._module_combo.setCurrentIndex(dialog._module_combo.findData(module_id))
    return dialog


def _row(dialog, recording_id: str):
    index = dialog._recording_ids.index(recording_id)
    item = dialog._recordings.item(index)
    return item, bool(item.flags() & Qt.ItemFlag.ItemIsEnabled)


def _check(dialog, *recording_ids: str) -> None:
    for recording_id in recording_ids:
        _row(dialog, recording_id)[0].setCheckState(Qt.CheckState.Checked)


def _checked(dialog) -> list[str]:
    return [
        dialog._recording_ids[i]
        for i in range(dialog._recordings.count())
        if dialog._recordings.item(i).checkState() == Qt.CheckState.Checked
    ]


def _greyed_with(dialog) -> str | None:
    """The reason Run is greyed with, or ``None`` when it is enabled. Greyed, the
    tooltip and the status line must say the same thing."""
    run = dialog._ok_button
    if run.isEnabled():
        assert run.toolTip() == ""
        return None
    assert run.toolTip() == dialog._status.text() != ""
    return run.toolTip()


# --------------------------------------------------------------------------- #
# one class, one body
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("family", FAMILIES)
def test_both_windows_are_the_one_class_and_hold_a_launch_body(qapp, tmp_path, family):
    window_class, module_id, _method, _title = FAMILIES[family]
    dialog = _open(family, tmp_path)
    assert isinstance(dialog, LaunchWindow) and isinstance(dialog, QDialog)
    assert window_class.family == family
    assert type(dialog).__init__ is LaunchWindow.__init__  # no window of its own
    assert type(dialog)._run is LaunchWindow._run
    body = dialog._body
    assert isinstance(body, LaunchBody)
    assert isinstance(body.form, ConfigWidget) and dialog._config is body.form
    registry = GUI_MODULES if family == "processing" else ANALYSIS_GUI_MODULES
    assert type(body.form) is type(registry[module_id].config_widget())
    assert dialog.fits_content


@pytest.mark.parametrize("family", FAMILIES)
def test_the_window_keeps_its_order_module_head_recordings_form_status(
    qapp, tmp_path, family
):
    """Module, the body's head (Start from and its note), the recordings list with
    Select all and Clear, the body's config area, the status line."""
    dialog = _open(family, tmp_path)
    dialog.resize(640, 800)
    dialog.show()
    qapp.processEvents()

    def top(widget) -> int:
        return widget.mapTo(dialog, widget.rect().topLeft()).y()

    body = dialog._body
    order = [
        dialog._module_combo,
        body.head,
        dialog._recordings,
        dialog._select_all,
        body.config_area,
        dialog._status,
        dialog._ok_button,
    ]
    tops = [top(widget) for widget in order]
    assert tops == sorted(tops) and len(set(tops)) == len(tops), tops
    assert dialog._select_all.text() == "Select all" and dialog._clear.text() == "Clear"
    assert dialog._ok_button.text() == "Run"
    # Start from sits in the head, under Module, on the same left edge.
    start_from = dialog._start_from.combo
    assert body.head.isAncestorOf(start_from)
    left = dialog._module_combo.mapTo(dialog, dialog._module_combo.rect().topLeft())
    assert start_from.mapTo(dialog, start_from.rect().topLeft()).x() == left.x()
    labels = [label.text() for label in body.config_area.findChildren(QLabel)]
    assert labels[0] == "Configuration:"
    dialog.close()


@pytest.mark.parametrize("family", FAMILIES)
def test_switching_the_module_rebuilds_the_bodys_form(qapp, tmp_path, family):
    """The form is replaced, not stacked: after the switch the body holds one form, and
    the old one is out of the window at once (it used to show under the new one until
    the event loop deleted it)."""
    dialog = _open(family, tmp_path)
    combo = dialog._module_combo
    if combo.count() < 2:
        pytest.skip("needs two modules to switch between")
    first = dialog._body.form
    other = next(i for i in range(combo.count()) if i != combo.currentIndex())
    combo.setCurrentIndex(other)
    body = dialog._body
    assert body.form is not first and first.parent() is None
    held = [
        body._holder.itemAt(i).widget()
        for i in range(body._holder.count())
        if isinstance(body._holder.itemAt(i).widget(), ConfigWidget)
    ]
    assert held == [body.form]
    registry = GUI_MODULES if family == "processing" else ANALYSIS_GUI_MODULES
    assert type(body.form) is type(registry[combo.currentData()].config_widget())


def test_set_module_rebuilds_the_form_at_its_defaults(qapp, tmp_path):
    body = LaunchBody(_experiment(tmp_path), "processing", "detection")
    defaults = body.launch_config()
    body.load({"conf_threshold": 0.42})
    assert body.launch_config()["conf_threshold"] == pytest.approx(0.42)
    body.set_module("detection")
    assert body.launch_config()["conf_threshold"] == defaults["conf_threshold"]
    body.set_module("tracking")
    assert type(body.form) is type(GUI_MODULES["tracking"].config_widget())


def test_the_body_says_when_a_setting_changes_and_once_for_a_pick(qapp, tmp_path):
    """``changed`` fires for an edit of the form, and once for a Start from pick or a
    module change, however many inputs those set."""
    body = LaunchBody(_experiment(tmp_path), "processing", "detection")
    fired = []
    body.changed.connect(lambda: fired.append(True))
    body.form._conf.setValue(0.33)
    assert len(fired) >= 1
    fired.clear()
    body.load({"conf_threshold": 0.42, "every_n_frames": 3, "batch_size": 1})
    assert len(fired) == 1
    fired.clear()
    body.set_module("tracking")
    assert len(fired) == 1


# --------------------------------------------------------------------------- #
# the two seeds, for both families
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("family", FAMILIES)
def test_a_next_step_seed_selects_the_module_and_pre_checks_the_recordings(
    qapp, tmp_path, family
):
    """ "Run tracking →" off a detection run's page: the module of the next step, and the
    recordings that run was made over. A recording the module cannot run over is not
    checked, though the seed names it."""
    _window, module_id, _method, _title = FAMILIES[family]
    dialog = _open(
        family,
        tmp_path,
        seed={"module_id": module_id, "recording_ids": ["first", "bare"]},
    )
    assert dialog._module_combo.currentData() == module_id
    assert _checked(dialog) == ["first"]
    assert dialog._selected_recordings() == ["first"]
    assert dialog._start_from_note.isHidden()
    # Selecting the seed's module replaced the form the window was built with: one form
    # is on screen, not two stacked.
    holder = dialog._body._holder
    forms = [holder.itemAt(i).widget() for i in range(holder.count())]
    assert forms == [dialog._config]


@pytest.mark.parametrize("family", FAMILIES)
def test_a_next_step_seed_does_not_carry_the_upstream_runs_settings(
    qapp, tmp_path, family
):
    """The seed's ``module_id`` is the *next* step, so the form on screen belongs to
    another module than the run it came from. It opens as a window opened by hand does,
    with the same recording checked: at that module's defaults."""
    _window, module_id, _method, _title = FAMILIES[family]
    by_hand = _open(family, tmp_path / "by_hand")
    _check(by_hand, "first")
    seeded = _open(
        family,
        tmp_path / "seeded",
        seed={"module_id": module_id, "recording_ids": ["first"]},
    )
    assert seeded._config.config() == by_hand._config.config()


def test_a_next_step_seed_hands_its_upstream_specs_to_the_form(
    qapp, tmp_path, monkeypatch
):
    """A next-step seed may name the settings of the run it came from, for a form's
    second upstream picker (embedding's keypoint track run). The form is told before
    the recordings are pushed in, so its picker can pick them when its groups arrive."""
    from detail.gui.modules.embedding import _EmbeddingConfig

    told = []
    monkeypatch.setattr(
        _EmbeddingConfig,
        "prefer_upstream_spec",
        lambda self, upstream, spec: told.append((upstream, spec)),
    )
    spec = {"module": "keypoint_track", "identity": {"n": 1}}
    dialog = LaunchRunDialog(
        _experiment(tmp_path),
        seed={
            "module_id": "embedding",
            "recording_ids": ["first"],
            "upstream_specs": {"keypoint_track": spec},
        },
    )
    assert dialog._module_combo.currentData() == "embedding"
    assert told == [("keypoint_track", spec)]


@pytest.mark.parametrize(
    ("family", "module_id", "params"),
    [
        ("processing", "detection", {"conf_threshold": 0.42, "every_n_frames": 3}),
        ("analysis", "temporal_clustering", {"track_id": 3}),
    ],
)
def test_a_run_seed_selects_the_module_and_loads_the_runs_settings(
    qapp, tmp_path, family, module_id, params
):
    """The *real* path a user takes, not ``load_config`` called directly: a run's record
    nests its knobs under ``params``, and the window flattens it once (``seed_config``).

    It does not pre-check the run's recordings, in either family. Recordings are a
    selection, chosen for the run about to be made; the processing window used to tick
    them, which was the half that disagreed with the rest of the design."""
    window_class = FAMILIES[family][0]
    dialog = window_class(
        _experiment(tmp_path),
        seed={
            "id": "run_007",
            "module_id": module_id,
            "status": "completed",
            "recording_ids": ["first"],
            "params": params,
        },
    )
    assert dialog._module_combo.currentData() == module_id
    assert _checked(dialog) == []
    config = dialog._config.config()
    for name, value in params.items():
        assert config[name] == pytest.approx(value)


# --------------------------------------------------------------------------- #
# coverage: both families grey what the chosen upstream run does not cover
# --------------------------------------------------------------------------- #
def test_the_analysis_window_greys_a_recording_its_chosen_upstream_run_does_not_cover(
    qapp, tmp_path
):
    """Only the processing window did this. The two recordings' tracking runs descend
    from different detection settings, so the form offers two sets of settings and ticks
    one: the recording of the other is greyed, with why, and cannot reach the run."""
    dialog = _open("analysis", tmp_path)
    _check(dialog, "first", "second")
    picker = dialog._config._tracking
    assert picker.widget.count() == 2 and len(picker.specs()) == 1
    covered = picker.covered()
    assert len(covered) == 1
    (inside,) = covered
    outside = "second" if inside == "first" else "first"

    item, enabled = _row(dialog, outside)
    assert not enabled
    assert item.text() == f"{outside}   (not in the selected run)"
    assert item.checkState() == Qt.CheckState.Checked  # the tick is kept
    assert dialog._selected_recordings() == [inside]
    assert _row(dialog, inside) == (_row(dialog, inside)[0], True)

    # Ticking the other settings too pools both: the recording comes back, unmarked.
    for row in range(picker.widget.count()):
        picker.widget.item(row).setCheckState(Qt.CheckState.Checked)
    item, enabled = _row(dialog, outside)
    assert enabled and item.text() == outside
    assert sorted(dialog._selected_recordings()) == ["first", "second"]


def test_the_processing_window_still_greys_what_its_upstream_run_does_not_cover(
    qapp, tmp_path
):
    dialog = _open("processing", tmp_path)
    _check(dialog, "first", "second")
    combo = dialog._config._detection
    assert combo.count() == 2
    for index in range(combo.count()):
        combo.setCurrentIndex(index)
        selected = dialog._selected_recordings()
        assert len(selected) == 1
        (inside,) = selected
        outside = "second" if inside == "first" else "first"
        item, enabled = _row(dialog, outside)
        assert not enabled and "not in the selected run" in item.text()


@pytest.mark.parametrize("family", FAMILIES)
def test_a_start_from_pick_marks_the_rows_for_the_new_forms_upstream_run(
    qapp, tmp_path, family
):
    """A Start from pick replaces the form with a new one. Each old window marked its
    rows again at the end of that rebuild; the one window marks them only when the new
    form says its coverage changed, so this pins that it does. The rows must follow the
    NEW form's chosen upstream run, which need not be the one chosen before the pick:
    rows left as they were would grey the wrong recording."""
    dialog = _open(family, tmp_path)
    _check(dialog, "first", "second")
    assert len(dialog._selected_recordings()) == 1
    old_form = dialog._body.form

    dialog._body.load(dialog._body.launch_config())  # what a Start from pick does

    assert dialog._body.form is not old_form  # the pick did rebuild the form
    covered = dialog._body.covered_recording_ids()
    assert covered is not None and len(covered) == 1  # the new form's own answer
    (inside,) = covered
    outside = "second" if inside == "first" else "first"
    item, enabled = _row(dialog, outside)
    assert not enabled
    assert item.text() == f"{outside}   (not in the selected run)"
    item, enabled = _row(dialog, inside)
    assert enabled and item.text() == inside
    assert dialog._selected_recordings() == [inside]


@pytest.mark.parametrize("family", FAMILIES)
def test_a_recording_that_is_not_checked_is_never_greyed_for_coverage(
    qapp, tmp_path, family
):
    """The form answers for the recordings it was handed, the checked ones. A recording
    outside them has no answer, which is not a "no"."""
    dialog = _open(family, tmp_path)
    _check(dialog, "first")
    item, enabled = _row(dialog, "second")
    assert enabled and item.text() == "second"
    _item, enabled = _row(dialog, "bare")
    assert not enabled  # ineligible for the module: not coverage's to re-enable


def test_a_recording_still_being_resolved_counts_as_covered(qapp, tmp_path):
    """Handed over and not yet resolved, a recording has no answer yet. It is not greyed
    while the form reads it."""
    pending = []

    class _Deferred(BackgroundCall):
        def start(self):  # type: ignore[override]
            pending.append(self)

    body = LaunchBody(_experiment(tmp_path), "processing", "tracking")
    first, second = body._experiment.recording_listing().items[:2]
    body.set_recordings([first])
    assert body.covered_recording_ids() in (None, {first.id})
    launch_body.BackgroundCall = _Deferred
    try:
        body.set_recordings([first, second])
        assert len(pending) == 1
        covered = body.covered_recording_ids()
        assert covered is None or second.id in covered
    finally:
        launch_body.BackgroundCall = _SyncBackgroundCall


# --------------------------------------------------------------------------- #
# Run, greyed with its reason
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("family", FAMILIES)
def test_run_is_greyed_until_a_recording_is_checked_then_follows_the_form(
    qapp, tmp_path, family
):
    """Greyed with ``Select at least one recording.`` as its tooltip and on the status
    line; then with the form's own error; and enabled when each clears."""
    dialog = _open(family, tmp_path)
    assert SELECT_A_RECORDING == "Select at least one recording."
    assert _greyed_with(dialog) == SELECT_A_RECORDING

    _check(dialog, "first")
    assert _greyed_with(dialog) is None
    assert dialog._status.text() == ""

    # The form's own error: read from the form, not written here.
    form = dialog._config
    form.validation_error = lambda: "Pick something else."
    form.changed.emit()
    assert _greyed_with(dialog) == "Pick something else."
    form.validation_error = lambda: None
    form.changed.emit()
    assert _greyed_with(dialog) is None

    dialog._clear.click()
    assert _greyed_with(dialog) == SELECT_A_RECORDING
    dialog._select_all.click()
    assert _greyed_with(dialog) is None


def test_run_follows_a_real_forms_own_error_as_its_inputs_change(qapp, tmp_path):
    """Through a real form and its own inputs, with nothing emitted by the test: the
    embedding form refuses an empty list of track ids, and takes it back when All tracks
    is ticked again."""
    dialog = LaunchRunDialog(_experiment(tmp_path))
    dialog._module_combo.setCurrentIndex(dialog._module_combo.findData("embedding"))
    _check(dialog, "first")
    form = dialog._config
    assert form.validation_error() is None, form.validation_error()
    assert _greyed_with(dialog) is None
    form._all_tracks.setChecked(False)
    form._tracks.setText("")
    reason = _greyed_with(dialog)
    assert reason == form.validation_error() and "track id" in reason
    form._tracks.setText("0")
    assert _greyed_with(dialog) is None
    form._tracks.setText("")
    assert _greyed_with(dialog) is not None
    form._all_tracks.setChecked(True)
    assert _greyed_with(dialog) is None


@pytest.mark.parametrize("family", FAMILIES)
def test_a_recording_greyed_for_coverage_is_not_an_available_one(
    qapp, tmp_path, family
):
    """Run asks for an *available* checked recording: one whose row is greyed because
    the chosen upstream run does not cover it does not count."""
    dialog = _open(family, tmp_path)
    _check(dialog, "first", "second")
    assert _greyed_with(dialog) is None  # one of the two is covered
    form = dialog._config
    form.covered_recording_ids = lambda: set()
    form.coverage_changed.emit()
    assert dialog._selected_recordings() == []
    assert _greyed_with(dialog) == SELECT_A_RECORDING


@pytest.mark.parametrize("family", FAMILIES)
def test_recordings_that_could_not_be_read_grey_run_with_that_reason(
    qapp, tmp_path, family, monkeypatch
):
    """A resolution that raises off the UI thread leaves the form as it was and says why,
    as before; it is now also the reason Run is greyed, until a selection resolves."""
    dialog = _open(family, tmp_path)
    form = dialog._config
    real = type(form).resolve_recordings

    def fail(self, recordings):
        raise OSError("the disk went away")

    monkeypatch.setattr(type(form), "resolve_recordings", fail)
    _check(dialog, "first")
    reason = "Could not read the selected recordings: the disk went away"
    assert _greyed_with(dialog) == reason
    monkeypatch.setattr(type(form), "resolve_recordings", real)
    _check(dialog, "second")
    assert _greyed_with(dialog) is None


@pytest.mark.parametrize("family", FAMILIES)
def test_the_check_at_the_click_still_refuses_a_form_that_became_invalid(
    qapp, tmp_path, family, monkeypatch
):
    """A resolution of the recordings may land between the last evaluation and the
    click, so the click checks again: nothing is launched, and the reason is said."""
    _window, _module, method, title = FAMILIES[family]
    launch = launches.Launch(monkeypatch, Experiment, method)
    warned = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: warned.append(a[1:3]))
    dialog = _open(family, tmp_path)
    _check(dialog, "first")
    assert dialog._ok_button.isEnabled()
    # The form turns invalid with nothing announcing it.
    dialog._config.validation_error = lambda: "Too late."
    dialog._run()
    assert warned == [(title, "Too late.")]
    assert launch.calls == [] and dialog.run_handle is None

    dialog._config.validation_error = lambda: None
    dialog._recordings.blockSignals(True)  # and the selection changed under the click
    _row(dialog, "first")[0].setCheckState(Qt.CheckState.Unchecked)
    dialog._recordings.blockSignals(False)
    dialog._run()
    assert warned[-1] == (title, SELECT_A_RECORDING)
    assert launch.calls == []


# --------------------------------------------------------------------------- #
# what is launched
# --------------------------------------------------------------------------- #
def test_launch_config_is_the_forms_config(qapp, tmp_path):
    body = LaunchBody(_experiment(tmp_path), "processing", "detection")
    assert body.launch_config() == body.form.config()


@pytest.mark.parametrize(
    ("family", "module_id"),
    [
        ("processing", "tracking"),
        ("processing", "keypoint_track"),
        ("analysis", "location_export"),
        ("analysis", "temporal_clustering"),
    ],
)
def test_a_form_without_a_compute_row_sends_no_compute_key(
    qapp, tmp_path, family, module_id
):
    body = LaunchBody(_experiment(tmp_path), family, module_id)
    assert body.form.findChildren(ComputeTargetRow) == []
    assert "compute" not in body.launch_config()


@pytest.mark.parametrize("module_id", ["detection", "embedding", "keypoint_detect"])
def test_a_form_with_a_compute_row_puts_its_target_there_itself(
    qapp, tmp_path, module_id
):
    body = LaunchBody(_experiment(tmp_path), "processing", module_id)
    (row,) = body.form.findChildren(ComputeTargetRow)
    config = body.launch_config()
    compute = config.get("compute") or config.get("label_compute")
    assert compute == row.compute_target()


@pytest.mark.parametrize("family", FAMILIES)
def test_run_launches_the_families_call_over_the_available_recordings(
    qapp, tmp_path, family, monkeypatch
):
    _window, module_id, method, _title = FAMILIES[family]
    launch = launches.Launch(monkeypatch, Experiment, method)
    dialog = _open(family, tmp_path)
    dialog.show()
    _check(dialog, "first")
    config = dialog._config.config()
    dialog._ok_button.click()
    launches.answered(qapp, dialog)
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.run_handle is launch.handle
    (args, kwargs), = launch.calls  # fmt: skip
    if family == "processing":
        assert args[:2] == (module_id, ["first"]) and "progress" in kwargs
        assert args[2] == config
    else:
        assert args == (module_id, {"source_recording_ids": ["first"], **config})


# --------------------------------------------------------------------------- #
# a queue that does not answer, and every other refusal
# --------------------------------------------------------------------------- #
NOT_ANSWERING = (
    "tracking run_014 was added, but the queue on this computer has not answered yet. "
    "It starts once the queue answers: do not add it again. See scheduler.log for why."
)


@pytest.fixture
def refusals(monkeypatch) -> list:
    """Every refusal box shown, as ``(title, text)``."""
    shown: list = []
    monkeypatch.setattr(
        QMessageBox, "critical", lambda *a, **k: shown.append((a[1], a[2])) or None
    )
    return shown


@pytest.mark.parametrize("family", FAMILIES)
def test_a_queue_that_does_not_answer_shows_its_message_and_closes_with_no_handle(
    qapp, tmp_path, family, monkeypatch, refusals
):
    """The run was added, so a second click on Run would add a second one. The window
    says what happened, in the launch's own words, and closes accepted with no handle.
    """
    _window, _module, method, title = FAMILIES[family]
    launch = launches.Launch(monkeypatch, Experiment, method)
    launch.refusal = QueueNotAnsweringError(NOT_ANSWERING)
    dialog = _open(family, tmp_path)
    dialog.show()
    _check(dialog, "first")
    dialog._ok_button.click()
    launches.answered(qapp, dialog)
    drain_until(qapp, lambda: not dialog.isVisible())
    assert refusals == [(title, NOT_ANSWERING)]
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.run_handle is None
    assert len(launch.calls) == 1


@pytest.mark.parametrize("family", FAMILIES)
def test_any_other_refusal_leaves_the_window_open_with_run_enabled(
    qapp, tmp_path, family, monkeypatch, refusals
):
    _window, _module, method, title = FAMILIES[family]
    launch = launches.Launch(monkeypatch, Experiment, method)
    launch.refusal = ValueError("no such thing")
    dialog = _open(family, tmp_path)
    dialog.show()
    _check(dialog, "first")
    dialog._ok_button.click()
    launches.answered(qapp, dialog)
    drain_until(qapp, lambda: bool(refusals))
    assert refusals == [(title, "no such thing")]
    assert dialog.isVisible() and dialog.run_handle is None
    assert _greyed_with(dialog) is None  # Run is live again, with nothing to say
    assert dialog._body.head.isEnabled() and dialog._body.config_area.isEnabled()
    dialog.close()


@pytest.mark.parametrize("family", FAMILIES)
def test_a_refusal_puts_back_the_reason_run_was_greyed_with(
    qapp, tmp_path, family, monkeypatch, refusals
):
    """A window whose form turned invalid while its launch ran gets Run back greyed,
    with the reason, not live with an empty status line."""
    _window, _module, method, _title = FAMILIES[family]
    launch = launches.Launch(monkeypatch, Experiment, method)
    launch.refusal = ValueError("no such thing")
    launch.hold()
    dialog = _open(family, tmp_path)
    dialog.show()
    _check(dialog, "first")
    dialog._ok_button.click()
    launch.wait_until_running()
    qapp.processEvents()
    assert not dialog._ok_button.isEnabled()
    assert dialog._status.text() == "Validating 1 recording(s)…"
    assert not dialog._body.head.isEnabled()
    assert not dialog._body.config_area.isEnabled()
    dialog._config.validation_error = lambda: "Not any more."
    dialog._config.changed.emit()  # while it launches: the status line is the launch's
    assert dialog._status.text() == "Validating 1 recording(s)…"
    launch.release()
    launches.answered(qapp, dialog)
    drain_until(qapp, lambda: bool(refusals))
    assert _greyed_with(dialog) == "Not any more."
    dialog.close()


def _shell(tmp_path, monkeypatch):
    from detail.gui.app import MainWindow

    monkeypatch.setattr(locations, "experiments_root", lambda: tmp_path)
    experiment = _experiment(tmp_path)
    window = MainWindow()
    window._open_experiment(experiment)
    return window, experiment


def _click_rail(window, kind: str) -> None:
    """Open one of the experiment's sections from the rail, as a click on it does."""
    from detail.gui.app import _ROLE

    tree = window._tree
    for index in range(tree.topLevelItemCount()):
        item = tree.topLevelItem(index)
        if item.data(0, _ROLE)[0] == kind:
            window._navigate(item)
            return
    raise AssertionError(f"the rail has no {kind} section")


@pytest.mark.parametrize(
    ("page_kind", "page_class", "launched"),
    [
        ("runs", "ExperimentRunsPage", "_on_run_launched"),
        ("analysis", "ExperimentAnalysisPage", "_on_analysis_launched"),
        ("datasets", "DatasetsPage", "_on_dataset_launched"),
        ("models", "ModelsPage", "_on_model_launched"),
        ("models", "ModelsPage", "_on_distill_launched"),
    ],
)
def test_a_window_that_closed_with_no_handle_refreshes_the_list_and_opens_no_run_page(
    qapp, tmp_path, monkeypatch, page_kind, page_class, launched
):
    """What the shell does with ``None``: the rail is read again, the list on screen is
    read again (a page that cannot re-read itself is shown again), and no run page is
    opened. The fit windows launch through the same function, so their pages do the
    same."""
    window, _experiment_ = _shell(tmp_path, monkeypatch)
    _click_rail(window, page_kind)
    before = window._content.currentWidget()
    assert type(before).__name__ == page_class
    rail, refreshed = [], []
    monkeypatch.setattr(window, "_refresh_active_experiment", lambda: rail.append(True))
    if hasattr(before, "refresh"):
        monkeypatch.setattr(before, "refresh", lambda: refreshed.append(True))
    getattr(window, launched)(None)
    after = window._content.currentWidget()
    assert rail == [True]
    assert type(after).__name__ == page_class  # the list, not a run's page
    assert refreshed == [True] or after is not before
    window.close()


def test_the_runs_page_hands_the_shell_a_window_that_closed_with_no_handle(
    qapp, tmp_path, monkeypatch
):
    """Through the page that opens the window: accepted with no handle still reaches the
    shell's handler, which is what refreshes the list."""
    handed = []
    page = gui_pages.ExperimentRunsPage(
        _experiment(tmp_path), on_open=lambda run_id: None, on_launched=handed.append
    )
    monkeypatch.setattr(
        LaunchRunDialog, "exec", lambda self: QDialog.DialogCode.Accepted
    )
    page._launch()
    assert handed == [None]


# --------------------------------------------------------------------------- #
# the picture
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("family", FAMILIES)
def test_the_window_with_run_greyed_is_laid_out_and_nothing_is_cut(
    qapp, tmp_path, family
):
    """Shown, with nothing checked: Run is greyed and the status line gives the reason
    in full. With ``DETAIL_LAUNCH_BODY_RENDER_DIR`` set the picture is saved there, for
    the author to read."""
    dialog = _open(family, tmp_path)
    dialog.show()
    qapp.processEvents()
    assert _greyed_with(dialog) == SELECT_A_RECORDING
    status = dialog._status
    assert status.isVisible()
    assert status.width() >= status.fontMetrics().horizontalAdvance(status.text())
    if _RENDER_DIR:
        name = f"launch_{family}_run_greyed.png"
        dialog.grab().save(str(pathlib.Path(_RENDER_DIR) / name))
    dialog.close()


#: A reason of two sentences' length (the embedding form's), to see the status line wrap.
LONG_REASON = (
    "Alignment needs a keypoint track run in the selected recordings — run keypoint "
    "detect and keypoint track first, or set Align to none."
)


def _detection_window_with_two_gpus(qapp, tmp_path, monkeypatch):
    """The window a user opens for a detection run on a computer with two GPUs, shown,
    with Advanced settings open, a recording checked and a long reason on the status
    line. Returns the window and its compute row."""
    gpu_readings.use(
        monkeypatch,
        tmp_path,
        gpu_readings.gpu(0, name="NVIDIA RTX A6000"),
        gpu_readings.gpu(1, name="NVIDIA GeForce RTX 2080 Ti"),
    )
    dialog = LaunchRunDialog(_experiment(tmp_path / "experiment"))
    dialog._module_combo.setCurrentIndex(dialog._module_combo.findData("detection"))
    dialog.show()
    (row,) = dialog.findChildren(ComputeTargetRow)
    drain_until(qapp, row.has_reading)
    for section in dialog.findChildren(AdvancedSection):
        section.set_expanded(True)
    _check(dialog, "first")
    form = dialog._config
    form.validation_error = lambda: LONG_REASON
    form.changed.emit()
    pump_for(qapp, 100)  # the window grows to its content a moment after it changes
    return dialog, row


def _cut_short(dialog, row) -> list[str]:
    """What the window shows less of than it needs at its width: the GPUs row, and any
    wrapped line of text. Empty when nothing is squeezed."""
    cut = []
    if row.gpus.height() < row.gpus.layout().heightForWidth(row.gpus.width()):
        cut.append("the GPUs row")
    for label in dialog.findChildren(QLabel):
        if label.isVisible() and label.wordWrap() and label.text():
            if label.height() < label.heightForWidth(label.width()):
                cut.append(label.text())
    return cut


def test_the_launch_window_shows_the_gpus_row_and_run_greyed_with_the_forms_reason(
    qapp, tmp_path, monkeypatch
):
    """The GPUs row under Advanced settings lists the computer's GPUs, read once for the
    window and off the UI thread, and Run is greyed with the form's own reason once a
    recording is checked. Nothing is squeezed to make room. Rendered when asked."""
    dialog, row = _detection_window_with_two_gpus(qapp, tmp_path, monkeypatch)
    boxes = [box for box in row.gpus.findChildren(QCheckBox) if box.isVisible()]
    assert [box.text() for box in boxes] == [
        "Any free GPU",
        "GPU 0 · NVIDIA RTX A6000",
        "GPU 1 · NVIDIA GeForce RTX 2080 Ti",
    ]
    assert len({box.y() for box in boxes}) == 2  # the row wraps at this width
    assert _greyed_with(dialog) == LONG_REASON
    assert dialog._status.wordWrap() and dialog._status.isVisible()
    assert _cut_short(dialog, row) == []
    if _RENDER_DIR:
        name = "launch_processing_gpus_row_run_greyed.png"
        dialog.grab().save(str(pathlib.Path(_RENDER_DIR) / name))
    dialog.close()


def test_the_cut_short_check_would_catch_a_gpus_row_sized_from_its_one_line_hint(
    qapp, tmp_path, monkeypatch
):
    """The bug the picture showed and no state assertion did: a window sizes its form
    from size hints, and a row that wraps hints at one line. With two lines of GPUs the
    window was a line short, and every row was squeezed to make it up. The control now
    asks for the height it needs at its width; without that, the check fails."""
    from detail.gui.compute_target import GpuChoice

    monkeypatch.setattr(GpuChoice, "_fit_height", lambda self: None)
    dialog, row = _detection_window_with_two_gpus(qapp, tmp_path, monkeypatch)
    assert _cut_short(dialog, row) != []
    dialog.close()
