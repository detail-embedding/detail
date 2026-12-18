"""Tests for launch-dialog logic: upstream eligibility + a config widget."""

import pytest

pytest.importorskip("PyQt6")

from detail.api.experiment import Experiment  # noqa: E402
from detail.core.registries import TRACKERS  # noqa: E402
from detail.gui.launch import _eligible  # noqa: E402
from detail.gui.workers import BackgroundCall, StageProgressWorker  # noqa: E402
from detail.storage import recording as recording_store  # noqa: E402


class _SyncBackgroundCall(BackgroundCall):
    """Run the launch inline so done/failed fire deterministically in the test
    thread (real QObject signals; only the OS thread is skipped)."""

    def start(self) -> None:  # type: ignore[override]
        self.run()


class _SyncStageProgressWorker(StageProgressWorker):
    """The launch's own worker (it reports progress), run inline the same way."""

    def start(self) -> None:  # type: ignore[override]
        self.run()


class _FakeRecording:
    def __init__(self, *, video=False, detection=False):
        self.video_parts = [{}] if video else []
        self.detection_runs = [{"status": "complete"}] if detection else []
        self.tracking_runs = []
        self.embedding_runs = []


def test_eligible_video_upstream():
    assert _eligible(_FakeRecording(video=True), "video") is True
    assert _eligible(_FakeRecording(video=False), "video") is False


def test_eligible_module_upstream():
    assert _eligible(_FakeRecording(detection=True), "detection") is True
    assert _eligible(_FakeRecording(detection=False), "detection") is False


def test_common_complete_run_ids_intersection():
    from detail.gui.modules._common import common_complete_run_ids

    class _S:
        def __init__(self, runs):
            self.detection_runs = runs

    s1 = _S(
        [
            {"id": "det_01", "status": "complete"},
            {"id": "det_02", "status": "complete"},
        ]
    )
    s2 = _S([{"id": "det_01", "status": "complete"}])
    s3 = _S([{"id": "det_01", "status": "running"}])  # not complete → excluded
    assert common_complete_run_ids([s1, s2], "detection") == ["det_01"]
    assert common_complete_run_ids([s1, s3], "detection") == []
    assert common_complete_run_ids([], "detection") == []


def test_detection_config_widget(qapp, monkeypatch, stub_yolo_model):
    from detail.core.dataclasses import ComputeTarget, Prompt
    from detail.gui.modules.detection import _DetectionConfig

    # pin a GPU so the backend default is deterministic across machines/CI
    monkeypatch.setattr("detail.core.utils.cuda_available", lambda: True)
    widget = _DetectionConfig()
    assert widget._model.findText("sam3") >= 0  # sam3 is offered
    widget._model.setCurrentText("sam3")  # default depends on registry order
    cfg = widget.config()
    assert cfg["model_id"] == "sam3"
    assert isinstance(cfg["prompt"], Prompt)
    assert cfg["prompt"].targets[0].class_name == "mouse"
    assert cfg["prompt"].targets[0].cue.text == "mouse"
    assert isinstance(cfg["compute"], ComputeTarget)
    assert cfg["compute"].backend == "cuda" and cfg["compute"].device_indices == [0]
    assert cfg["conf_threshold"] == 0.5 and cfg["every_n_frames"] == 1
    assert cfg["batch_size"] == 1  # sam3 does not batch → fixed at 1
    # A cpu backend clears the CUDA device index. SAM3 is cuda-only (its combo offers no
    # cpu), so exercise the non-cuda branch with a cpu-capable model — the backend combo
    # tracks the selected model.
    widget._model.setCurrentText(stub_yolo_model)
    widget._compute.backend.setCurrentText("cpu")
    assert widget.config()["compute"].device_indices is None


def test_detection_config_batch_default_by_model(qapp, stub_yolo_model):
    from detail.gui.modules.detection import _DetectionConfig

    widget = _DetectionConfig()
    widget._model.setCurrentText(
        stub_yolo_model
    )  # batch-capable → tunable, defaults to 4
    assert widget._batch.isEnabled()
    assert widget._batch.value() == 4
    widget._model.setCurrentText("sam3")  # not batch-capable → fixed 1, disabled
    assert not widget._batch.isEnabled()
    assert widget._batch.value() == 1
    assert widget.config()["batch_size"] == 1


def test_detection_config_variant_combo(qapp, stub_yolo_model):
    from detail.gui.modules.detection import _DetectionConfig

    widget = _DetectionConfig()
    widget._model.setCurrentText(stub_yolo_model)
    variants = [widget._variant.itemData(i) for i in range(widget._variant.count())]
    assert variants == ["11s", "11m", "11l"]
    assert widget._variant.isEnabled()
    widget._variant.setCurrentText("11m")
    assert widget.config()["model_variant"] == "11m"
    # a model with no size variants → disabled combo, variant None
    widget._model.setCurrentText("sam3")
    assert not widget._variant.isEnabled()
    assert widget.config()["model_variant"] is None


def test_tracking_config_widget(qapp):
    from detail.gui.modules.tracking import _TrackingConfig

    widget = _TrackingConfig()
    # A tracker the form offers: a form test has to drive the form through a choice a user
    # can actually make.
    assert widget._tracker.findText("iou_single_tracker") >= 0
    widget._tracker.setCurrentText("iou_single_tracker")
    # no recordings selected → no detection spec → invalid
    assert widget.validation_error() is not None
    assert widget.config()["detection_spec"] is None

    class _S:
        id = "s1"
        detection_runs = [{"id": "det_01", "status": "complete"}]
        arenas = [{"id": "arena_001", "name": "rig A camera"}]

    widget.on_recordings_changed([_S(), _S()])
    cfg = widget.config()
    # the picker carries a detection spec (not a per-recording run id); it resolves to
    # each recording's own detection run at launch
    assert cfg["detection_spec"] is not None
    assert cfg["detection_spec"]["module"] == "detection"
    assert widget.covered_recording_ids() == {"s1"}
    assert cfg["tracker_id"] == "iou_single_tracker"
    assert (
        cfg["hyperparams"] == TRACKERS["iou_single_tracker"].config_model().model_dump()
    )
    assert cfg["arena_name"] is None
    assert widget.validation_error() is None
    widget._arena.setCurrentIndex(widget._arena.findData("rig A camera"))
    assert widget.config()["arena_name"] == "rig A camera"


def test_the_tracking_form_opens_on_the_models_default_tracker(qapp):
    """The combo's opening selection is `configs/tracking.DEFAULT_TRACKER`, not sort order.

    It used to be `addItems(sorted(TRACKERS))` and whatever landed at index 0 — which happens
    to be the same tracker, and that is the whole hazard: registering one whose id sorts
    earlier would silently move the default with no edit to the GUI, and the CLI (which read
    its own hardcoded literal) would go on disagreeing. So this asserts the combo **resolved
    the id**, not merely that it sits on the tracker that sorts first.
    """
    from detail.configs.tracking import DEFAULT_TRACKER
    from detail.gui.modules.tracking import _TrackingConfig

    widget = _TrackingConfig()
    assert widget._tracker.currentText() == DEFAULT_TRACKER
    assert widget.config()["tracker_id"] == DEFAULT_TRACKER

    # The knobs on screen are that tracker's own, so the form a user sees and the run they
    # launch describe the same algorithm.
    model = TRACKERS[DEFAULT_TRACKER].config_model
    assert set(widget._hp_widgets) == set(model.model_fields)
    assert widget.config()["hyperparams"] == model().model_dump()


def test_the_forms_default_is_not_merely_the_first_tracker_alphabetically(qapp):
    """Guard the guard: the assertion above must be about the constant, not about sorting.

    With a tracker registered whose id sorts before the default, index 0 and the default are
    different trackers — and only a form that reads the constant still opens on the right one.
    """
    from pydantic import BaseModel

    from detail.configs.tracking import DEFAULT_TRACKER
    from detail.core.protocols import Tracker
    from detail.gui.modules.tracking import _TrackingConfig

    class _ProbeConfig(BaseModel):
        conf_threshold: float = 0.5

    class _Aardvark(Tracker):
        tracker_id = "aaa_probe_tracker"
        supported_backends = ["cpu"]
        config_model = _ProbeConfig

        def validate_hyperparams(self, hyperparams: dict) -> dict:
            return dict(hyperparams)

        def track(self, *args, **kwargs) -> None:  # pragma: no cover - never run
            raise AssertionError("probe tracker must not run")

    TRACKERS["aaa_probe_tracker"] = _Aardvark
    try:
        assert sorted(TRACKERS)[0] == "aaa_probe_tracker" != DEFAULT_TRACKER
        widget = _TrackingConfig()
        assert widget._tracker.currentText() == DEFAULT_TRACKER
    finally:
        TRACKERS.pop("aaa_probe_tracker", None)


def test_the_tracking_form_offers_only_surfaced_trackers(qapp):
    from detail import surfaces
    from detail.gui.modules.tracking import _TrackingConfig

    widget = _TrackingConfig()
    offered = [widget._tracker.itemText(i) for i in range(widget._tracker.count())]
    assert offered, "the picker offers nothing at all"
    hidden = [t for t in offered if not surfaces.is_surfaced(t)]
    assert not hidden, f"the form offers hidden trackers: {hidden}"
    # Every offered id is registered. This was a strict subset while `iou_tracker` was
    # registered and withheld; no tracker is withheld now that it has been deleted.
    assert set(offered) <= set(TRACKERS)


def test_a_run_that_used_a_hidden_tracker_says_so_rather_than_silently_defaulting(qapp):
    """Seeding from a run whose tracker this build does not offer must name the substitution.

    Leaving the form on its default under a row reading "seeded from this run" is the
    seeded-form failure `test_start_from.py` exists for — and it is quieter here than usual,
    because the knob loop in `load_config` then drops every key that tracker had (the widgets
    on screen are the default's), so the form ends up neither the run's settings nor visibly
    different from them.
    """
    from detail import surfaces
    from detail.gui.modules.tracking import _TrackingConfig

    # The multi-subject tracker was removed from the tree; tracking runs on disk still name it.
    hidden = "iou_tracker"
    assert hidden not in TRACKERS
    widget = _TrackingConfig()
    assert widget._tracker_note.isHidden(), "the note shows before anything is loaded"

    widget.load_config({"tracker_id": hidden, "hyperparams": {"iou_threshold": 0.9}})
    assert not widget._tracker_note.isHidden()
    text = widget._tracker_note.text()
    assert hidden in text, f"the note does not name the run's tracker: {text!r}"
    assert (
        widget._tracker.currentText() in text
    ), "the note does not say what is selected"
    # The form really is on something it can run, not on a stale id.
    selected = widget.config()["tracker_id"]
    assert surfaces.is_surfaced(selected)

    # And the note tells the truth: the substituted tracker is on **its own** defaults, not
    # carrying the run's value for a knob that merely shares a name. `iou_threshold` exists
    # on both and means frame-to-frame association on one, fragment overlap on the other, so
    # 0.9 travelling across leaves the form part one tracker and part another — with the note
    # above claiming otherwise. Caught by rendering the form and reading it, not by a test.
    assert (
        widget.config()["hyperparams"] == TRACKERS[selected].config_model().model_dump()
    ), "a substituted tracker inherited the previous tracker's knob values"


def test_seeding_from_an_offered_tracker_leaves_no_note(qapp):
    """Guard the guard: a note that is always visible says nothing."""
    from detail.configs.tracking import DEFAULT_TRACKER
    from detail.gui.modules.tracking import _TrackingConfig

    widget = _TrackingConfig()
    widget.load_config({"tracker_id": DEFAULT_TRACKER, "hyperparams": {}})
    assert widget._tracker_note.isHidden()


def test_tracking_anchor_tracker_hyperparams(qapp):
    """Selecting anchor_tracker emits its own keys (not the IoU tracker's), and the
    emitted dict is accepted by AnchorTracker.validate_hyperparams (regression: the
    form used to always send `max_missed_frames`, which anchor_tracker rejects)."""
    from detail.gui.modules.tracking import _TrackingConfig
    from detail.trackers.anchor_tracker import AnchorTracker

    widget = _TrackingConfig()
    assert widget._tracker.findText("anchor_tracker") >= 0
    widget._tracker.setCurrentText("anchor_tracker")
    hyperparams = widget.config()["hyperparams"]
    assert set(hyperparams) == set(AnchorTracker.config_model.model_fields)
    assert "max_missed_frames" not in hyperparams
    # The emitted dict must pass validation — the bug was that it did not.
    AnchorTracker().validate_hyperparams(hyperparams)


def test_tracking_conf_below_detection_warns(qapp):
    from detail.gui.modules.tracking import _TrackingConfig

    class _S:
        id = "s1"
        detection_runs = [{"id": "det_01", "status": "complete", "conf_threshold": 0.5}]
        arenas = []

    widget = _TrackingConfig()
    conf = widget._hp_widgets["conf_threshold"]  # built from the tracker's schema
    widget.on_recordings_changed([_S()])
    conf.setValue(0.2)  # below the detection run's 0.5
    warning = widget._conf_warnings["conf_threshold"]
    assert not warning.isHidden()  # isVisible() is False until shown
    conf.setValue(0.6)  # at/above → no warning
    assert warning.isHidden()


def test_tracking_secondary_conf_below_detection_warns(qapp):
    """A single-subject tracker's secondary_conf floor is also flagged when below the
    detection run's confidence — not just conf_threshold."""
    from detail.gui.modules.tracking import _TrackingConfig

    class _S:
        id = "s1"
        detection_runs = [{"id": "det_01", "status": "complete", "conf_threshold": 0.5}]
        arenas = []

    widget = _TrackingConfig()
    widget._tracker.setCurrentText("iou_single_tracker")  # exposes secondary_conf
    secondary = widget._hp_widgets["secondary_conf"]
    warning = widget._conf_warnings["secondary_conf"]
    widget.on_recordings_changed([_S()])
    secondary.setValue(0.05)  # below the detection run's 0.5
    assert not warning.isHidden()
    secondary.setValue(0.5)  # at/above → no warning
    assert warning.isHidden()


def test_embedding_config_widget(qapp):
    from detail.gui.modules.embedding import _EmbeddingConfig

    widget = _EmbeddingConfig()
    # no recordings → no tracking spec → invalid
    assert widget.validation_error() is not None
    assert widget.config()["tracking_spec"] is None

    class _S:
        id = "s1"
        tracking_runs = [{"id": "track_01", "status": "complete"}]

        def track_ids(self, run_id):
            return [0, 1, 2]

    widget.on_recordings_changed([_S(), _S()])
    cfg = widget.config()
    assert cfg["tracking_spec"] is not None
    assert cfg["tracking_spec"]["module"] == "tracking"
    assert cfg["track_ids"] == [0]
    assert cfg["all_tracks"] is False
    # the GUI sends a named constructor; the spec is resolved server-side per
    # recording (so centered recipes size their canvas to each recording's masks)
    assert cfg["constructor"] == "masked_color_centered_contrast"  # the default
    assert "renderer_spec" not in cfg
    assert widget.validation_error() is None
    widget._tracks.setText("")  # no track ids → invalid
    assert widget.validation_error() is not None
    widget._tracks.setText("0, 2, 5")
    assert widget.config()["track_ids"] == [0, 2, 5]
    # All tracks: track ids field is ignored + disabled; config flags it
    widget._all_tracks.setChecked(True)
    assert widget.validation_error() is None
    assert not widget._tracks.isEnabled()
    assert widget.config()["all_tracks"] is True
    assert "Available tracks" in widget._available.text()  # ids shown to the user


def _experiment_with_mixed_recordings(tmp_path):
    """Two fully-eligible recordings (video + complete detection/tracking/embedding runs) plus a
    bare recording that satisfies no module's upstream."""
    proj = Experiment.create("p", tmp_path)
    for sid in ("recording_001", "recording_002"):
        recording = proj.create_recording(sid)
        data = recording_store.read_recording(recording.dir)
        data["video"] = {
            "files": [
                {
                    "index": 0,
                    "file": "video/part_001.mp4",
                    "timestamps": {
                        "generated": None,
                        "user": None,
                        "active": "generated",
                    },
                }
            ]
        }
        for key in ("detection_runs", "tracking_runs", "embedding_runs"):
            data[key] = [{"id": f"{key[:-5]}_01", "status": "complete"}]
        recording_store.write_recording(recording.dir, data)
    proj.create_recording("recording_003")  # bare — eligible for nothing
    return proj


def test_launch_dialog_orders_and_numbers_modules(qapp, tmp_path):
    from detail.gui.launch import LaunchRunDialog

    dialog = LaunchRunDialog(Experiment.create("p", tmp_path))
    combo = dialog._module_combo
    ids = [combo.itemData(i) for i in range(combo.count())]
    labels = {combo.itemData(i): combo.itemText(i) for i in range(combo.count())}
    # pipeline order; the three core stages are numbered, pre/post steps are not
    assert ids.index("detection") < ids.index("tracking") < ids.index("embedding")
    assert labels["detection"].startswith("1. ")
    assert labels["tracking"].startswith("2. ")
    assert labels["embedding"].startswith("3. ")


def test_launch_dialog_seed_preselects_module_and_recordings(qapp, tmp_path):
    from detail.gui.launch import LaunchRunDialog

    proj = _experiment_with_mixed_recordings(tmp_path)  # 001/002 have video, 003 bare
    dialog = LaunchRunDialog(
        proj, seed={"module_id": "detection", "recording_ids": ["recording_001"]}
    )
    assert dialog._module_combo.currentData() == "detection"
    assert dialog._selected_recordings() == ["recording_001"]


def test_refine_carries_the_previous_runs_settings_into_the_form(qapp, tmp_path):
    """The *real* path a user takes, not `load_config` called directly.

    ``tests/gui/test_config_round_trip.py`` proves each form is its own inverse; this proves
    the dialog hands it something it can invert. A run record nests its knobs under ``params``
    and *also* promotes a few keys to the top level, so a form reading either level alone sees
    a config with holes — every implementation used to carry its own two-level fallback, and no
    two agreed on which keys survived. ``_seed_config`` flattens it once.

    The two existing seed tests assert the module and the recordings, which is what Refine got
    right the whole time; the settings, which is what it was for, went untested.
    """
    from detail.gui.launch import LaunchRunDialog

    proj = _experiment_with_mixed_recordings(tmp_path)
    dialog = LaunchRunDialog(
        proj,
        seed={
            "id": "run_007",
            "module_id": "detection",
            "status": "completed",
            "recording_ids": ["recording_001"],
            "params": {"conf_threshold": 0.42, "every_n_frames": 3},
        },
    )
    config = dialog._config.config()
    assert config["conf_threshold"] == pytest.approx(0.42)
    assert config["every_n_frames"] == 3


def test_seed_config_prefers_the_runs_own_params_over_a_promoted_copy(qapp):
    """A promoted top-level key is a *copy* of what ``params`` holds, so ``params`` wins.

    They agree on every run written today. They stop agreeing the moment a runner promotes a
    key it also enriches — and then the form would open on the pre-enrichment value while the
    record shows the resolved one, which is the silent half of this whole class.
    """
    from detail.gui.launch import seed_config

    flat = seed_config(
        {
            "id": "run_007",
            "module_id": "detection",
            "status": "completed",
            "conf_threshold": 0.1,
            "queries": [{"name": "rearing"}],
            "params": {"conf_threshold": 0.42},
        }
    )
    assert flat["conf_threshold"] == pytest.approx(0.42)
    assert flat["queries"] == [{"name": "rearing"}]  # promoted, not in params — kept
    # Record bookkeeping is not config and must not reach a form as if it were.
    assert "id" not in flat and "status" not in flat and "module_id" not in flat


def test_a_next_stage_launch_does_not_inherit_the_upstream_runs_settings(
    qapp, tmp_path
):
    """ "Run tracking →" seeds this dialog with the **detection** run it came from.

    The seed's ``module_id`` is the *next* stage, so the form on screen belongs to a different
    module than the record does. Pushing that record's parameters into it would be worse than
    not seeding at all — a next-step seed carries only recordings, and that absence is the
    signal ``_apply_seed`` keys on.
    """
    from detail.gui.launch import LaunchRunDialog

    proj = _experiment_with_mixed_recordings(tmp_path)
    fresh = LaunchRunDialog(proj)
    fresh._module_combo.setCurrentIndex(fresh._module_combo.findData("tracking"))
    defaults = fresh._config.config()

    seeded = LaunchRunDialog(
        proj,
        seed={"module_id": "tracking", "recording_ids": ["recording_001"]},
    )
    assert seeded._config.config()["every_n_frames"] == defaults["every_n_frames"]


def _config_forms(dialog):
    from detail.gui.modules.registry import ConfigWidget

    holder = dialog._config_holder
    widgets = [holder.itemAt(i).widget() for i in range(holder.count())]
    return [w for w in widgets if isinstance(w, ConfigWidget)]


def test_switching_module_replaces_the_config_form(qapp, tmp_path):
    """It used to *stack* them: tracking's launcher showed detection's arguments above
    its own.

    ``deleteLater`` only schedules the delete, and Qt runs a DeferredDelete solely in an
    event loop at the same or an outer level as the one that posted it. The dialog is
    built inside a slot (level 1) and then opened with ``exec()`` (level 2), so the old
    form survived — visible and laid out — for as long as the dialog was open. Hence the
    check for a *synchronous* removal: after the switch the holder must already be down
    to one form, with the old one unparented."""
    from detail.gui.launch import LaunchRunDialog

    dialog = LaunchRunDialog(_experiment_with_mixed_recordings(tmp_path))
    detection_form = dialog._config
    dialog._module_combo.setCurrentIndex(dialog._module_combo.findData("tracking"))

    assert _config_forms(dialog) == [dialog._config]
    assert detection_form.parent() is None


def test_seeding_a_downstream_module_replaces_the_config_form(qapp, tmp_path):
    """The path it was reported from: 'Run tracking →' off a detection run's page seeds
    the dialog, which builds detection's form and then switches to tracking."""
    from detail.gui.launch import LaunchRunDialog

    proj = _experiment_with_mixed_recordings(tmp_path)
    dialog = LaunchRunDialog(
        proj, seed={"module_id": "tracking", "recording_ids": ["recording_001"]}
    )
    assert _config_forms(dialog) == [dialog._config]


def test_switching_analysis_module_replaces_the_config_form(qapp, tmp_path):
    """Same swap, same bug, in the analysis launcher."""
    from detail.gui.launch import LaunchAnalysisDialog

    dialog = LaunchAnalysisDialog(_experiment_with_mixed_recordings(tmp_path))
    if dialog._module_combo.count() < 2:
        pytest.skip("needs two analysis modules to switch between")
    first_form = dialog._config
    dialog._module_combo.setCurrentIndex(1 - dialog._module_combo.currentIndex())

    assert _config_forms(dialog) == [dialog._config]
    assert first_form.parent() is None


def test_launch_run_select_all_checks_only_eligible(qapp, tmp_path):
    from detail.gui.launch import LaunchRunDialog

    dialog = LaunchRunDialog(_experiment_with_mixed_recordings(tmp_path))
    dialog._module_combo.setCurrentIndex(dialog._module_combo.findData("detection"))
    dialog._select_all.click()  # exercise the real button → slot wiring
    # both video recordings are checked; the bare one (needs video) is left unchecked
    assert set(dialog._selected_recordings()) == {"recording_001", "recording_002"}
    # the config form was told about the new selection (single update, signals blocked)
    assert dialog._config is not None


def test_launch_run_clear_unchecks_all(qapp, tmp_path):
    from detail.gui.launch import LaunchRunDialog

    dialog = LaunchRunDialog(_experiment_with_mixed_recordings(tmp_path))
    dialog._module_combo.setCurrentIndex(dialog._module_combo.findData("detection"))
    dialog._select_all.click()
    assert dialog._selected_recordings()  # something is checked
    dialog._clear.click()  # exercise the real button → slot wiring
    assert dialog._selected_recordings() == []


def test_launch_analysis_select_all_checks_only_eligible(qapp, tmp_path):
    # Name the module rather than taking whichever sorts first: the fixture's bare recording is
    # ineligible for `query` (it needs an embedding run), which is the property under test. Left
    # implicit, this asserted whatever the default module happened to require that week.
    from detail.gui.launch import LaunchAnalysisDialog

    dialog = LaunchAnalysisDialog(_experiment_with_mixed_recordings(tmp_path))
    dialog._module_combo.setCurrentIndex(dialog._module_combo.findData("query"))
    dialog._select_all_recordings()
    assert set(dialog._selected_recordings()) == {"recording_001", "recording_002"}


def test_launch_analysis_clear_unchecks_all(qapp, tmp_path):
    from detail.gui.launch import LaunchAnalysisDialog

    dialog = LaunchAnalysisDialog(_experiment_with_mixed_recordings(tmp_path))
    dialog._select_all.click()
    assert dialog._selected_recordings()  # something is checked
    dialog._clear.click()
    assert dialog._selected_recordings() == []


def test_launch_narrows_to_covered_recordings(qapp, tmp_path, monkeypatch):
    """A spec that only some selected recordings have narrows the run to those, after
    confirming the reduced set; declining aborts; full coverage runs untouched (§6.5).
    """
    from PyQt6.QtWidgets import QMessageBox

    from detail.gui.launch import LaunchRunDialog

    dialog = LaunchRunDialog(_experiment_with_mixed_recordings(tmp_path))
    selected = ["recording_001", "recording_002"]

    dialog._config.covered_recording_ids = lambda: {"recording_001"}
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes
    )
    assert dialog._narrow_to_covered(selected) == ["recording_001"]

    monkeypatch.setattr(
        QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.No
    )
    assert dialog._narrow_to_covered(selected) is None  # declined → abort

    dialog._config.covered_recording_ids = lambda: None  # all covered → no prompt
    assert dialog._narrow_to_covered(selected) == selected

    dialog._config.covered_recording_ids = lambda: set()  # none covered → warn + abort
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    assert dialog._narrow_to_covered(selected) is None


def test_launch_analysis_narrows_source_recording_ids(qapp, tmp_path, monkeypatch):
    """LaunchAnalysisDialog runs over only the recordings covered by the chosen spec —
    the narrowed set flows into `source_recording_ids` (§6.5)."""
    from PyQt6.QtWidgets import QMessageBox

    from detail.gui import launch
    from detail.gui.launch import LaunchAnalysisDialog

    monkeypatch.setattr(launch, "BackgroundCall", _SyncBackgroundCall)
    monkeypatch.setattr(launch, "StageProgressWorker", _SyncStageProgressWorker)
    dialog = LaunchAnalysisDialog(_experiment_with_mixed_recordings(tmp_path))
    monkeypatch.setattr(
        dialog, "_selected_recordings", lambda: ["recording_001", "recording_002"]
    )
    dialog._config.covered_recording_ids = lambda: {"recording_001"}
    dialog._config.validation_error = lambda: None
    dialog._config.config = lambda: {"tracking_spec": {"module": "tracking"}}
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes
    )

    captured = {}

    class _Run:
        id = "an_01"

    monkeypatch.setattr(
        type(dialog._experiment),
        "run_analysis",
        lambda self, module_id, config: (captured.update(config), _Run())[1],
    )
    dialog._run()
    assert captured["source_recording_ids"] == ["recording_001"]  # narrowed to covered


def test_launch_names_each_recording_as_it_validates(qapp, tmp_path, monkeypatch):
    """The status line is replaced by each progress report, so a validation that takes
    minutes says which recording it is on instead of one static line that reads as hung.
    Drives the real dialog through `_run` with a `run_processing` that reports the way the
    API does, and records the line after every report."""
    from detail.gui import launch
    from detail.gui.launch import LaunchRunDialog

    monkeypatch.setattr(launch, "BackgroundCall", _SyncBackgroundCall)
    monkeypatch.setattr(launch, "StageProgressWorker", _SyncStageProgressWorker)
    dialog = LaunchRunDialog(_experiment_with_mixed_recordings(tmp_path))
    dialog._module_combo.setCurrentIndex(dialog._module_combo.findData("detection"))
    dialog._select_all.click()
    dialog._config.validation_error = lambda: None
    dialog._config.config = lambda: {}
    dialog._config.covered_recording_ids = lambda: None
    seen, order = [], []

    class _Run:
        id = "run_001"

    def _reporting(self, mid, recordings, config, progress=None):
        for i, sid in enumerate(recordings):
            order.append(sid)
            progress("Validating", i / len(recordings), f"{sid} ({i + 1}/2)")
            seen.append(dialog._status.text())
        return _Run()

    monkeypatch.setattr(type(dialog._experiment), "run_processing", _reporting)
    monkeypatch.setattr(dialog, "accept", lambda: None)
    dialog._run()
    assert len(order) == 2
    assert seen == [f"Validating — {sid} ({i + 1}/2)" for i, sid in enumerate(order)]


def test_launch_run_spawns_off_thread(qapp, tmp_path, monkeypatch):
    """`_run` validates + spawns via a worker (off the UI thread), then on
    success stores the handle and accepts — no synchronous run_processing on the UI
    thread (the multi-second freeze this fixes)."""
    from detail.gui import launch
    from detail.gui.launch import LaunchRunDialog

    monkeypatch.setattr(launch, "BackgroundCall", _SyncBackgroundCall)
    monkeypatch.setattr(launch, "StageProgressWorker", _SyncStageProgressWorker)
    dialog = LaunchRunDialog(_experiment_with_mixed_recordings(tmp_path))
    dialog._module_combo.setCurrentIndex(dialog._module_combo.findData("detection"))
    dialog._select_all.click()
    dialog._config.validation_error = lambda: None
    dialog._config.config = lambda: {"model_id": "sam3"}
    dialog._config.covered_recording_ids = lambda: None  # all covered → no narrowing

    class _Run:
        id = "det_run_01"

    captured = {}
    monkeypatch.setattr(
        type(dialog._experiment),
        "run_processing",
        lambda self, mid, recordings, config, progress=None: (
            captured.update(mid=mid, recordings=list(recordings), config=config),
            _Run(),
        )[1],
    )
    accepted = []
    monkeypatch.setattr(dialog, "accept", lambda: accepted.append(True))
    dialog._run()
    assert captured["mid"] == "detection"
    assert set(captured["recordings"]) == {"recording_001", "recording_002"}
    assert captured["config"] == {"model_id": "sam3"}
    assert dialog.run_handle.id == "det_run_01"
    assert accepted == [True]


def test_launch_run_error_surfaces_and_reenables(qapp, tmp_path, monkeypatch):
    """A validation error raised by run_processing (off-thread) surfaces via a critical
    dialog and re-enables the form — it must not accept or leave the form frozen."""
    from PyQt6.QtWidgets import QMessageBox

    from detail.gui import launch
    from detail.gui.launch import LaunchRunDialog

    monkeypatch.setattr(launch, "BackgroundCall", _SyncBackgroundCall)
    monkeypatch.setattr(launch, "StageProgressWorker", _SyncStageProgressWorker)
    dialog = LaunchRunDialog(_experiment_with_mixed_recordings(tmp_path))
    dialog._module_combo.setCurrentIndex(dialog._module_combo.findData("detection"))
    dialog._select_all.click()
    dialog._config.validation_error = lambda: None
    dialog._config.config = lambda: {}
    dialog._config.covered_recording_ids = lambda: None

    def _boom(self, mid, recordings, config, progress=None):
        raise ValueError("no weights")

    monkeypatch.setattr(type(dialog._experiment), "run_processing", _boom)
    shown = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: shown.append(a[-1]))
    accepted = []
    monkeypatch.setattr(dialog, "accept", lambda: accepted.append(True))
    dialog._run()
    assert shown == ["no weights"]  # the ValueError message, surfaced verbatim
    assert accepted == []  # not accepted on failure
    assert dialog._ok_button.isEnabled()  # form re-enabled after the failure
    assert dialog._status.text() == ""  # busy status cleared


def test_covered_recording_ids_across_pickers(qapp):
    """Each picker's `covered_recording_ids` returns the set of selected recordings that
    have the chosen upstream spec — and `None` (all) for the root/"Original" choice."""
    from detail.gui.modules.analysis_location import _LocationExportConfig
    from detail.gui.modules.detection import _DetectionConfig
    from detail.gui.modules.embedding import _EmbeddingConfig

    trk = {
        "id": "track_01", "status": "complete",
        "tracker_id": "anchor_tracker", "arena_ids": [], "hyperparams": {},
    }  # fmt: skip

    class _S:
        video_fps = 30.0  # the detection form reads it for its stride note

        def __init__(self, sid, **runs):
            self.id = sid
            for key, value in runs.items():
                setattr(self, key, value)

        def track_ids(self, _run_id):
            return [0]

    # analysis (tracking spec): only s1 has a tracking run → covers {s1}
    loc = _LocationExportConfig()
    loc.on_recordings_changed(
        [_S("s1", tracking_runs=[trk]), _S("s2", tracking_runs=[])]
    )
    assert loc.covered_recording_ids() == {"s1"}

    # embedding (tracking spec): same
    emb = _EmbeddingConfig()
    emb.on_recordings_changed(
        [_S("s1", tracking_runs=[trk]), _S("s2", tracking_runs=[])]
    )
    assert emb.covered_recording_ids() == {"s1"}

    # detection reads the recording's video directly, so every selected recording is
    # covered whatever stride it runs at.
    det = _DetectionConfig()
    det.on_recordings_changed([_S("s1"), _S("s2")])
    assert det.covered_recording_ids() is None


# --- Stage 4: off-thread recording-change resolution -------------------------- #
def test_embedding_resolve_apply_split(qapp):
    """resolve_recordings gathers the spec groups + per-recording track ids WITHOUT
    touching widgets (it runs off the UI thread); apply_recordings installs them."""
    from detail.gui.modules.embedding import _EmbeddingConfig

    class _S:
        id = "s1"
        tracking_runs = [{"id": "track_01", "status": "complete"}]

        def track_ids(self, run_id):
            return [0, 1, 2]

    widget = _EmbeddingConfig()
    payload = widget.resolve_recordings([_S()])
    assert widget._tracking.count() == 0  # resolve did not mutate the UI
    assert payload["tracks"] == {("s1", "track_01"): [0, 1, 2]}

    widget.apply_recordings([_S()], payload)
    assert widget._tracking.count() >= 1  # combo populated on apply
    assert "Available tracks" in widget._available.text()


def test_launch_run_light_config_applies_inline(qapp, tmp_path, monkeypatch):
    """A config that does not override resolve_recordings (detection) applies on the UI
    thread — no BackgroundCall — since its per-selection work is cheap."""
    from detail.gui import launch
    from detail.gui.launch import LaunchRunDialog

    spawned = []

    class _RecordingCall(_SyncBackgroundCall):
        def start(self):  # type: ignore[override]
            spawned.append(True)
            super().start()

    monkeypatch.setattr(launch, "BackgroundCall", _RecordingCall)
    dialog = LaunchRunDialog(_experiment_with_mixed_recordings(tmp_path))
    dialog._module_combo.setCurrentIndex(dialog._module_combo.findData("detection"))
    seen = []
    dialog._config.on_recordings_changed = lambda recordings: seen.append(
        {s.id for s in recordings}
    )
    dialog._select_all.click()
    assert spawned == []  # light config → inline, no background thread
    assert seen and seen[-1] == {"recording_001", "recording_002"}


def test_launch_run_heavy_config_resolves_off_thread(qapp, tmp_path, monkeypatch):
    """A config that overrides resolve_recordings (like embedding) is resolved through
    BackgroundCall — resolve runs first (off-thread), then apply on the UI thread."""
    from detail.gui import launch
    from detail.gui.launch import LaunchRunDialog
    from detail.gui.modules.registry import ConfigWidget

    monkeypatch.setattr(launch, "BackgroundCall", _SyncBackgroundCall)
    dialog = LaunchRunDialog(_experiment_with_mixed_recordings(tmp_path))
    dialog._module_combo.setCurrentIndex(dialog._module_combo.findData("detection"))

    events = []

    class _Heavy(ConfigWidget):
        def resolve_recordings(self, recordings):
            events.append(("resolve", tuple(sorted(s.id for s in recordings))))
            return tuple(sorted(s.id for s in recordings))

        def apply_recordings(self, recordings, resolved):
            events.append(("apply", resolved))

    dialog._config = _Heavy()
    dialog._select_all.click()
    ids = ("recording_001", "recording_002")
    assert ("resolve", ids) in events and ("apply", ids) in events
    assert events.index(("resolve", ids)) < events.index(("apply", ids))


def test_stale_recording_resolution_is_dropped(qapp, tmp_path, monkeypatch):
    """When the selection changes again before an off-thread resolution finishes, the
    stale result is dropped (its apply is skipped) — the generation guard prevents an
    out-of-order combo."""
    from detail.gui import launch
    from detail.gui.launch import LaunchRunDialog
    from detail.gui.modules.registry import ConfigWidget

    pending = []

    class _Deferred(launch.BackgroundCall):
        def start(self):  # type: ignore[override]
            pending.append(self)  # capture; fire manually below

    monkeypatch.setattr(launch, "BackgroundCall", _Deferred)

    applied = []

    class _Heavy(ConfigWidget):
        def resolve_recordings(self, recordings):
            return tuple(sorted(s.id for s in recordings))

        def apply_recordings(self, recordings, resolved):
            applied.append(resolved)

    dialog = LaunchRunDialog(_experiment_with_mixed_recordings(tmp_path))
    dialog._module_combo.setCurrentIndex(dialog._module_combo.findData("detection"))
    dialog._config = _Heavy()

    dialog._select_all.click()  # generation 1 → pending[0]
    dialog._update_config_recordings()  # generation 2 → pending[1]
    assert len(pending) == 2

    pending[0].run()  # stale (gen 1); current is gen 2 → apply skipped
    assert applied == []
    pending[1].run()  # current (gen 2) → applied
    assert applied == [("recording_001", "recording_002")]


def test_a_failed_recording_resolution_says_so_on_the_form(qapp, tmp_path, monkeypatch):
    """A resolution that raises off the UI thread leaves the form as it was and says why: an
    empty form with no reason is what a user cannot act on."""
    from detail.gui import launch
    from detail.gui.launch import LaunchRunDialog
    from detail.gui.modules.registry import ConfigWidget

    monkeypatch.setattr(launch, "BackgroundCall", _SyncBackgroundCall)
    applied = []

    class _Heavy(ConfigWidget):
        def resolve_recordings(self, recordings):
            raise OSError("the disk went away")

        def apply_recordings(self, recordings, resolved):
            applied.append(resolved)

    dialog = LaunchRunDialog(_experiment_with_mixed_recordings(tmp_path))
    dialog._module_combo.setCurrentIndex(dialog._module_combo.findData("detection"))
    dialog._config = _Heavy()
    dialog._select_all.click()

    assert applied == []
    assert (
        dialog._status.text()
        == "Could not read the selected recordings: the disk went away"
    )


class _DetectedAt4:
    """A recording whose only detection run used every 4th frame of a 30 fps source."""

    id = "s1"
    video_fps = 30.0
    arenas: list = []
    detection_runs = [
        {
            "id": "det_01",
            "status": "complete",
            "model_id": "sam3",
            "conf_threshold": 0.5,
            "every_n_frames": 4,
        }
    ]


def test_tracking_form_shows_the_missed_tolerance_in_seconds(qapp):
    """A missed-frame tolerance counts *processed* frames, so 30 is 1 s at every frame and
    4 s at every 4th. The form says which, rather than leaving one number to mean
    different things on different runs.

    Driven through `iou_single_tracker`, whose spelling of the knob is `max_missed`; the
    other spelling, `max_missed_frames`, belongs to a tracker this build does not offer, and
    a form test has to use a tracker the form offers."""
    from detail.gui.modules.tracking import _TrackingConfig

    widget = _TrackingConfig()
    widget._tracker.setCurrentText("iou_single_tracker")
    widget.on_recordings_changed([_DetectedAt4()])

    assert widget._every_n.value() == 4  # inherited from the detection run
    widget._hp_widgets["max_missed"].setValue(30)
    assert widget._missed_notes["max_missed"].text() == "4.0 s at this rate"

    widget._every_n._spin.setValue(8)
    assert widget._missed_notes["max_missed"].text() == "8.0 s at this rate"


def test_tracking_form_refuses_a_cadence_its_detection_run_cannot_produce(qapp):
    from detail.gui.modules.tracking import _TrackingConfig

    widget = _TrackingConfig()
    widget.on_recordings_changed([_DetectedAt4()])
    assert widget.validation_error() is None
    assert widget.config()["every_n_frames"] == 4

    widget._every_n._spin.setValue(6)  # typed; the arrows step 4 -> 8 -> 12
    assert "use 4, 8, 12" in widget.validation_error()


def test_every_model_form_offers_its_declared_default_variant(qapp, monkeypatch):
    """The size picker must land on the size the model says is its default.

    `dinov3_convnext_base` lists tiny, small, base, large and declares *base*. Filling the
    combo in dict order and leaving it on index 0 meant a form nobody touched submitted
    `convnext_tiny` — a size the documented install never fetches — and the run failed
    validate with "is not downloaded". That is the walkthrough's "model not installed" bug.
    """
    from detail.core.registries import EMBEDDING_MODELS, MODELS
    from detail.gui.modules.detection import _DetectionConfig
    from detail.gui.modules.embedding import _EmbeddingConfig

    monkeypatch.setattr("detail.core.utils.cuda_available", lambda: True)

    for widget, registry in (
        (_EmbeddingConfig(), EMBEDDING_MODELS),
        (_DetectionConfig(), MODELS),
    ):
        for model_id, model_cls in sorted(registry.items()):
            if not model_cls.variants():
                continue
            widget._model.setCurrentText(model_id)
            assert widget._variant.currentData() == model_cls.default_variant(), (
                f"{model_id}: form offers {widget._variant.currentData()!r}, "
                f"model declares {model_cls.default_variant()!r}"
            )


def test_tracking_form_calls_the_polygon_a_field_of_view(qapp):
    """The concept is the field of view everywhere else — concepts, the glossary, the
    editor. This form was the last place still saying "Arena"."""
    from PyQt6.QtWidgets import QFormLayout, QLabel

    from detail.gui.modules.tracking import _TrackingConfig

    widget = _TrackingConfig()
    layout = widget.findChild(QFormLayout)
    labels = []
    for row in range(layout.rowCount()):
        item = layout.itemAt(row, QFormLayout.ItemRole.LabelRole)
        if item is not None and isinstance(item.widget(), QLabel):
            labels.append(item.widget().text())
        elif item is not None and item.widget() is not None:
            labels += [c.text() for c in item.widget().findChildren(QLabel)]
    assert any("Field of view" in text for text in labels), labels
    assert not any(text.startswith("Arena") for text in labels), labels


def test_multi_subject_is_advanced_but_still_recorded(qapp):
    """``num_subjects`` is a tracker knob like any other: reachable under the collapsed
    *Tracker parameters* section, not removed from the form.

    It used to have no widget at all, on the grounds that the trackers reject anything but
    1 — which left a real knob with no way to reach it and no way to see what it was set
    to. Its default still has to reach the config either way, because ``hyperparams`` is a
    run identity field and a config that omits it would not match one that states it.
    """
    from detail.gui.forms import AdvancedSection
    from detail.gui.modules.tracking import _KNOBS, _TrackingConfig
    from detail.trackers.anchor_tracker import AnchorTracker

    widget = _TrackingConfig()
    widget._tracker.setCurrentText("anchor_tracker")

    assert "num_subjects" in AnchorTracker.config_model.model_fields  # a real knob...
    assert "num_subjects" in widget._hp_widgets  # ...that now has a widget
    section = widget.findChild(AdvancedSection)
    assert _KNOBS in section.groups()  # ...under the Tracker parameters heading
    assert not section.is_expanded()  # ...inside the collapsed Advanced Settings
    hyperparams = widget.config()["hyperparams"]
    assert hyperparams["num_subjects"] == 1  # ...at its default in the config
    AnchorTracker().validate_hyperparams(hyperparams)


# --------------------------------------------------------------------------- #
# Upstream coverage is visible while you choose, not only at submit
# --------------------------------------------------------------------------- #
def _experiment_with_divergent_detections(tmp_path):
    """Two recordings whose detection runs differ: only one has the 0.10 run.

    The shape that produced "no complete detection run matching the selected spec in
    recording 'poopie2'" — both recordings are *eligible* (each has a complete detection
    run), but the run you pick exists in only one of them.
    """
    proj = Experiment.create("p", tmp_path)
    for sid, runs in (
        ("has_both", [("det_01", 0.1), ("det_02", 0.5)]),
        ("has_one", [("det_01", 0.5)]),
    ):
        recording = proj.create_recording(sid)
        data = recording_store.read_recording(recording.dir)
        data["video"] = {
            "files": [
                {
                    "index": 0,
                    "file": "video/part_001.mp4",
                    "timestamps": {
                        "generated": None,
                        "user": None,
                        "active": "generated",
                    },
                }
            ]
        }
        data["detection_runs"] = [
            {
                "id": run_id,
                "status": "complete",
                "model_id": "sam3",
                "model_variant": None,
                "weights_source": "pretrained",
                "conf_threshold": conf,
                "prompt_fingerprint": "fp",
                "prompt_classes": ["mouse"],
                "every_n_frames": 1,
                "created_at": f"2026-01-0{i + 1}T00:00:00Z",
            }
            for i, (run_id, conf) in enumerate(runs)
        ]
        recording_store.write_recording(recording.dir, data)
    return proj


def _row(dialog, recording_id):
    from PyQt6.QtCore import Qt

    for i in range(dialog._recordings.count()):
        if dialog._recording_ids[i] == recording_id:
            item = dialog._recordings.item(i)
            return item, bool(item.flags() & Qt.ItemFlag.ItemIsEnabled)
    raise AssertionError(f"{recording_id} not in the list")


def test_a_recording_you_have_not_checked_is_never_greyed(qapp, tmp_path, monkeypatch):
    """The form's coverage is an answer about the recordings it was given — the checked
    ones — so a row outside that set has no answer yet, not a "no". Read as "no", checking
    one recording greyed every other as "not in the selected run" (they had the same run),
    and unchecking one after *Select all* greyed it for good, since a greyed row cannot be
    checked again. Both recordings here share the 0.5 detection run."""
    from PyQt6.QtCore import Qt

    from detail.gui import launch
    from detail.gui.launch import LaunchRunDialog

    monkeypatch.setattr(launch, "BackgroundCall", _SyncBackgroundCall)
    dialog = LaunchRunDialog(_experiment_with_divergent_detections(tmp_path))
    dialog._module_combo.setCurrentIndex(dialog._module_combo.findData("tracking"))

    item, _ = _row(dialog, "has_one")
    item.setCheckState(Qt.CheckState.Checked)
    item, enabled = _row(dialog, "has_both")
    assert enabled and item.text() == "has_both"

    dialog._select_all.click()
    item.setCheckState(Qt.CheckState.Unchecked)
    item, enabled = _row(dialog, "has_both")
    assert enabled and item.text() == "has_both"
    item.setCheckState(Qt.CheckState.Checked)  # and it can come back
    assert set(dialog._selected_recordings()) == {"has_one", "has_both"}


def test_a_recording_without_the_chosen_upstream_run_is_greyed_out(
    qapp, tmp_path, monkeypatch
):
    """It used to stay checked and enabled, and you found out at submit — as a prompt, or
    (launching another way) as a ValueError from run_processing after pressing Run."""
    from PyQt6.QtCore import Qt

    from detail.gui import launch
    from detail.gui.launch import LaunchRunDialog

    # The tracking form resolves its selection off the UI thread now — it reads disk per
    # recording — so the detection combo is filled by a worker rather than inline. Run that
    # worker synchronously, which is what `_SyncBackgroundCall` is for.
    monkeypatch.setattr(launch, "BackgroundCall", _SyncBackgroundCall)

    proj = _experiment_with_divergent_detections(tmp_path)
    dialog = LaunchRunDialog(proj)
    dialog._module_combo.setCurrentIndex(dialog._module_combo.findData("tracking"))
    for i in range(dialog._recordings.count()):
        dialog._recordings.item(i).setCheckState(Qt.CheckState.Checked)

    combo = dialog._config._detection
    covering_one = next(i for i in range(combo.count()) if "1/2" in combo.itemText(i))
    combo.setCurrentIndex(covering_one)

    item, enabled = _row(dialog, "has_one")
    assert not enabled
    assert "not in the selected run" in item.text()
    assert "has_one" not in dialog._selected_recordings()  # cannot reach the run
    assert "has_both" in dialog._selected_recordings()


def test_switching_back_restores_the_recording(qapp, tmp_path, monkeypatch):
    """The first cut unchecked uncovered rows — which shrank the set the spec groups are
    computed from, so a row could never come back. It must recover."""
    from PyQt6.QtCore import Qt

    from detail.gui import launch
    from detail.gui.launch import LaunchRunDialog

    # As above: tracking's selection reaction is off-thread, so drive it inline here.
    monkeypatch.setattr(launch, "BackgroundCall", _SyncBackgroundCall)

    proj = _experiment_with_divergent_detections(tmp_path)
    dialog = LaunchRunDialog(proj)
    dialog._module_combo.setCurrentIndex(dialog._module_combo.findData("tracking"))
    for i in range(dialog._recordings.count()):
        dialog._recordings.item(i).setCheckState(Qt.CheckState.Checked)

    combo = dialog._config._detection
    combo.setCurrentIndex(
        next(i for i in range(combo.count()) if "1/2" in combo.itemText(i))
    )
    assert not _row(dialog, "has_one")[1]

    combo.setCurrentIndex(
        next(i for i in range(combo.count()) if "2/2" in combo.itemText(i))
    )
    item, enabled = _row(dialog, "has_one")
    assert enabled
    assert item.text() == "has_one"  # the marker is gone, not stacked
    assert set(dialog._selected_recordings()) == {"has_both", "has_one"}


def test_coverage_marking_leaves_ineligible_rows_alone(qapp, tmp_path):
    """A recording with no detection run at all is disabled for *eligibility*. Coverage
    must not resurrect it — two different reasons, one flag."""
    from PyQt6.QtCore import Qt

    from detail.gui.launch import LaunchRunDialog

    proj = _experiment_with_divergent_detections(tmp_path)
    proj.create_recording("bare")  # no runs at all
    dialog = LaunchRunDialog(proj)
    dialog._module_combo.setCurrentIndex(dialog._module_combo.findData("tracking"))
    for i in range(dialog._recordings.count()):
        item = dialog._recordings.item(i)
        if item.flags() & Qt.ItemFlag.ItemIsEnabled:
            item.setCheckState(Qt.CheckState.Checked)

    item, enabled = _row(dialog, "bare")
    assert not enabled
    assert "needs detection" in item.text()
    assert "bare" not in dialog._selected_recordings()


def test_the_analysis_picker_leads_with_the_modules_people_reach_for():
    """Order, not alphabet: the picker opened on `Clustering eval` because `c` sorts first.

    Location export, then pose clustering, then behavior scan — the order a study actually
    goes in. Everything else follows alphabetically so a new module has a defined place
    without anyone editing a list.
    """
    from detail.gui.launch import _ordered_analysis_ids

    ordered = _ordered_analysis_ids(
        ["zz_unlisted", "cluster_eval", "query", "location_export"]
    )
    assert ordered[:2] == ["location_export", "query"]
    assert ordered[2:] == ["cluster_eval", "zz_unlisted"]  # the rest, alphabetically


def test_the_analysis_picker_loses_nothing_to_the_ordering():
    """Every surfaced module still appears exactly once — an ordering that drops one is the
    bug a hand-written list invites."""
    from detail.gui.modules import registry
    from detail.gui.modules.registry import ANALYSIS_GUI_MODULES
    from detail.gui.launch import _ordered_analysis_ids

    surfaced = registry.surfaced(ANALYSIS_GUI_MODULES)
    ordered = _ordered_analysis_ids(surfaced)
    assert sorted(ordered) == sorted(surfaced)
    assert len(ordered) == len(set(ordered))


def test_a_pending_module_in_the_order_is_skipped_not_crashed():
    """`pose_clustering` (§22) is listed while it is not registered (removed, expected back), so it
    takes its slot the day it registers again. An id that is not there must simply not appear.
    """
    from detail.gui.launch import _ANALYSIS_ORDER, _ordered_analysis_ids

    assert "pose_clustering" in _ANALYSIS_ORDER
    assert _ordered_analysis_ids(["query"]) == ["query"]


def test_the_field_of_view_picker_offers_names_not_ids(qapp):
    """The dropdown showed `arena_001`, which is both unreadable and wrong.

    Unreadable because nobody named their field of view `arena_001`; wrong because the id is
    minted per recording, so one entry meant a different polygon on each of them. Both go
    away together — the label *is* the identity now.
    """
    from detail.gui.modules.tracking import _TrackingConfig

    class _R:
        def __init__(self, rid, arenas):
            self.id = rid
            self.detection_runs = [{"id": "det_01", "status": "complete"}]
            self.arenas = arenas

    # the cohort whose ids do not line up: one recording kept an old arena, so its copy of
    # the shared field of view is arena_002 while the other's is arena_001
    widget = _TrackingConfig()
    widget.on_recordings_changed(
        [
            _R(
                "tracked",
                [
                    {"id": "arena_001", "name": "old rig"},
                    {"id": "arena_002", "name": "rig A camera"},
                ],
            ),
            _R("fresh", [{"id": "arena_001", "name": "rig A camera"}]),
        ]
    )
    labels = [widget._arena.itemText(i) for i in range(widget._arena.count())]
    assert not any("arena_00" in label for label in labels), labels
    assert any(label.startswith("rig A camera") for label in labels)
    # coverage is surfaced per option, so a name only one recording has says so
    assert any("rig A camera  ·  2/2 recordings" == label for label in labels)
    assert any("old rig  ·  1/2 recordings" == label for label in labels)


def test_a_recording_without_the_chosen_field_of_view_is_narrowed_out(qapp):
    """Coverage intersects with the detection spec's — two independent narrowings.

    A recording with the detection run but no arena of that name would otherwise be
    launched and tracked whole-frame, which is a different run from the one asked for.
    """
    from detail.gui.modules.tracking import _TrackingConfig

    class _R:
        def __init__(self, rid, arenas):
            self.id = rid
            self.detection_runs = [{"id": "det_01", "status": "complete"}]
            self.arenas = arenas

    widget = _TrackingConfig()
    widget.on_recordings_changed(
        [
            _R("has_it", [{"id": "arena_001", "name": "rig A camera"}]),
            _R("lacks_it", [{"id": "arena_001", "name": "something else"}]),
        ]
    )
    # whole frame: both recordings are covered
    assert widget.covered_recording_ids() == {"has_it", "lacks_it"}

    widget._arena.setCurrentIndex(widget._arena.findData("rig A camera"))
    assert widget.covered_recording_ids() == {"has_it"}


def test_the_field_of_view_selection_survives_start_from_a_previous_run(qapp):
    """It used to be refused outright, and the docstring said why: the record stored
    `arena_001`, which is a different polygon on the next recording, so restoring it would
    bind to the wrong one without anything failing. A name is the same thing wherever it
    appears, so the selection can come back."""
    from detail.gui.modules.tracking import _TrackingConfig
    from detail.pipeline.tracking import TrackingModule

    class _R:
        id = "s1"
        detection_runs = [{"id": "det_01", "status": "complete"}]
        arenas = [{"id": "arena_002", "name": "rig A camera"}]

    widget = _TrackingConfig()
    widget.on_recordings_changed([_R()])
    widget._arena.setCurrentIndex(widget._arena.findData("rig A camera"))

    # through the real writer, not a hand-built dict: config() -> the run record
    record = TrackingModule().extra_record_fields(
        {**widget.config(), "detection_run_id": "det_01", "arena_ids": ["arena_002"]}
    )
    assert record["arena_name"] == "rig A camera"

    fresh = _TrackingConfig()
    fresh.on_recordings_changed([_R()])
    fresh.load_config(record)
    assert fresh.config()["arena_name"] == "rig A camera"


# --- one refusal function for every window that starts a run (#192) ----------------- #
def _launch_failing_with(qapp, tmp_path, monkeypatch, error):
    """Launch a run whose API call raises ``error``; return the message boxes shown."""
    from PyQt6.QtWidgets import QMessageBox

    from detail.gui import launch
    from detail.gui.launch import LaunchRunDialog

    monkeypatch.setattr(launch, "BackgroundCall", _SyncBackgroundCall)
    monkeypatch.setattr(launch, "StageProgressWorker", _SyncStageProgressWorker)
    dialog = LaunchRunDialog(_experiment_with_mixed_recordings(tmp_path))
    dialog._module_combo.setCurrentIndex(dialog._module_combo.findData("detection"))
    dialog._select_all.click()
    dialog._config.validation_error = lambda: None
    dialog._config.config = lambda: {}
    dialog._config.covered_recording_ids = lambda: None

    def _refuse(self, mid, recordings, config, progress=None):
        raise error

    monkeypatch.setattr(type(dialog._experiment), "run_processing", _refuse)
    shown = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: shown.append(a[1:]))
    accepted = []
    monkeypatch.setattr(dialog, "accept", lambda: accepted.append(True))
    dialog._run()
    assert accepted == [] and dialog._ok_button.isEnabled()
    return shown


def test_a_lock_refusal_shows_its_text_alone(qapp, tmp_path, monkeypatch):
    from detail.storage import experiment_lock as el

    text = el.taken_over_text("lab-ws-3")
    shown = _launch_failing_with(
        qapp, tmp_path, monkeypatch, el.ExperimentInUseError(text, None)
    )
    assert [message for _title, message in shown] == [text]


def test_no_machine_id_shows_its_text_alone(qapp, tmp_path, monkeypatch):
    from detail.storage import experiment_lock as el

    error = el.ComputerIdError(el.no_machine_id_text())
    shown = _launch_failing_with(qapp, tmp_path, monkeypatch, error)
    assert [message for _title, message in shown] == [str(error)]


def test_a_bug_keeps_its_type_in_the_message(qapp, tmp_path, monkeypatch):
    shown = _launch_failing_with(qapp, tmp_path, monkeypatch, KeyError("frames"))
    assert [message for _title, message in shown] == ["KeyError: 'frames'"]


#: §15's launch methods, as a window calls them, plus the keypoint panel's own ``launch``.
_LAUNCH_CALLS = frozenset(
    {
        "run_processing",
        "retry_run",
        "distill",
        "resume_distill",
        "distill_keypoints",
        "keypoint_dataset",
        "generate_dataset",
        "label_dataset",
        "train_model",
        "resume_training",
        "run_export",
        "run_analysis",
        "launch",
    }
)


def _handlers_that_miss_the_refusals(source: str) -> list[str]:
    """``try`` blocks that call a launch method and whose handlers do not catch
    ``LAUNCH_REFUSALS`` and show them through ``show_refusal``."""
    import ast

    out = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Try):
            continue
        calls = {
            call.func.attr
            for stmt in node.body
            for call in ast.walk(stmt)
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
        }
        launched = sorted(calls & _LAUNCH_CALLS)
        if not launched:
            continue
        for handler in node.handlers:
            # A handler that re-raises is translating an error for the window above it to
            # show (the keypoint panel's `launch`), not showing one itself.
            if any(
                isinstance(n, ast.Raise)
                for stmt in handler.body
                for n in ast.walk(stmt)
            ):
                continue
            caught = ast.unparse(handler.type) if handler.type is not None else ""
            shows = any(
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id == "show_refusal"
                for stmt in handler.body
                for call in ast.walk(stmt)
            )
            if caught != "LAUNCH_REFUSALS" or not shows:
                out.append(f"line {node.lineno}: {launched[0]} caught as {caught!r}")
    return out


def test_every_window_that_starts_a_run_shows_its_refusals_through_show_refusal():
    """No window catches only ``(ValueError, FileNotFoundError)`` around a launch any more: the
    experiment lock's refusals are ``RuntimeError``s, and escaped the Qt slot as a traceback.
    """
    import ast
    import pathlib

    gui = pathlib.Path(__file__).resolve().parents[2] / "detail" / "gui"
    problems = {}
    launching_tries = 0
    for path in sorted(gui.rglob("*.py")):
        source = path.read_text(encoding="utf-8-sig")
        found = _handlers_that_miss_the_refusals(source)
        if found:
            problems[path.name] = found
        launching_tries += source.count("except LAUNCH_REFUSALS as exc:")
    assert launching_tries >= 7, "the scan found too few launch sites to mean anything"
    assert not problems, problems

    # The launches that run off the UI thread report through a callback instead of a `try`.
    for name, function in (
        ("launch.py", "_launch_in_background"),
        ("pages.py", "_retry"),
        ("export.py", "_on_submit_failed"),
    ):
        source = (gui / name).read_text(encoding="utf-8-sig")
        [node] = [
            n
            for n in ast.walk(ast.parse(source))
            if isinstance(n, ast.FunctionDef) and n.name == function
        ]
        body = ast.get_source_segment(source, node)
        assert "show_refusal(" in body, f"{name}::{function} does not use show_refusal"


def test_the_scan_catches_a_window_that_catches_only_value_errors():
    source = """
def _run(self):
    try:
        self.run_handle = self._experiment.train_model(name)
    except (ValueError, FileNotFoundError) as exc:
        QMessageBox.critical(self, "Train model", str(exc))
"""
    assert _handlers_that_miss_the_refusals(source) == [
        "line 3: train_model caught as '(ValueError, FileNotFoundError)'"
    ]
    fixed = source.replace(
        "(ValueError, FileNotFoundError)", "LAUNCH_REFUSALS"
    ).replace(
        'QMessageBox.critical(self, "Train model", str(exc))',
        "show_refusal(self, 'Train model', exc)",
    )
    assert _handlers_that_miss_the_refusals(fixed) == []
