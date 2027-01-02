"""The ``track_clean`` launch form (§13): a track, and the file of frames to leave out.

The class it guards: a next-step launch that opens on another run than the one its button was
on. Two tracking runs of one recording cover the same recordings, so nothing on the form says
it opened on the wrong one.
"""

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QFileDialog  # noqa: E402

from detail.api import run_spec  # noqa: E402
from detail.api.experiment import Experiment  # noqa: E402
from detail.storage import recording as recording_store  # noqa: E402
from tests import experiments  # noqa: E402
from tests.gui.conftest import drain_until  # noqa: E402

_TRACKERS = {"track_01": "anchor_tracker", "track_02": "iou_single_tracker"}


@pytest.fixture
def experiment(tmp_path):
    made = Experiment.create("p", tmp_path)
    recording = made.create_recording("recording_001")
    data = recording_store.read_recording(recording.dir)
    data["detection_runs"] = [
        experiments.run_entry("detection", "det_01", model_id="sam3")
    ]
    data["tracking_runs"] = [
        experiments.run_entry(
            "tracking", run_id, detection_run_id="det_01", tracker_id=tracker
        )
        for run_id, tracker in _TRACKERS.items()
    ]
    recording_store.write_recording(recording.dir, data)
    return Experiment.open(made.dir)


@pytest.fixture
def form(qapp, experiment):
    from detail.gui.modules.registry import GUI_MODULES

    widget = GUI_MODULES["track_clean"].config_widget()
    widget.on_experiment_set(experiment)
    recordings = experiment.recordings
    widget.apply_recordings(recordings, widget.resolve_recordings(recordings))
    return widget


def _choose(qapp, monkeypatch, form, tmp_path, text):
    """Click Choose file… and pick a file holding ``text``; returns what the form then says."""
    path = tmp_path / "frames.csv"
    path.write_text(text, encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), ""))
    before = form._status.text()
    form._choose.click()
    assert drain_until(qapp, lambda: form._status.text() != before)
    return form._status.text()


def test_a_chosen_file_is_read_shown_and_sent(qapp, tmp_path, monkeypatch, form):
    assert "Choose a file" in form.validation_error()
    said = _choose(
        qapp,
        monkeypatch,
        form,
        tmp_path,
        "recording,class_name,first_frame,last_frame\nrecording_001,mouse,0,4\n"
        "recording_001,,7,7\n",
    )
    assert said == "frames.csv: 6 frames in 1 recording\nrecording_001: 5 mouse, 1"
    assert form.validation_error() is None
    assert form.covered_recording_ids() == {"recording_001"}
    frames = form.config()["frames"]
    assert [(s["class_name"], s["last_frame"]) for s in frames] == [
        ("mouse", 4),
        (None, 7),
    ]


def test_a_file_that_cannot_be_used_says_why_and_clears_the_last_one(
    qapp, tmp_path, monkeypatch, form
):
    good = "recording,frame_idx\nrecording_001,0\n"
    _choose(qapp, monkeypatch, form, tmp_path, good)
    assert form.validation_error() is None
    bad = "recording,frame_idx\nrecording_7,0\n"
    said = _choose(qapp, monkeypatch, form, tmp_path, bad)
    assert said.startswith("frames.csv: line 2: no recording 'recording_7'")
    assert form.config()["frames"] == []
    assert form.validation_error() is not None


@pytest.mark.parametrize("stage", ["tracking", "track_clean"])
@pytest.mark.parametrize("track_id", sorted(_TRACKERS))
def test_run_track_clean_from_a_run_opens_on_that_run(
    qapp, experiment, monkeypatch, stage, track_id
):
    from detail.gui import launch
    from detail.gui.pages import RunDetailPage
    from detail.storage import runs as runs_store

    recording = experiment.recordings[0]
    runs_store.write_run(
        experiment.dir,
        "run_001",
        {
            "id": "run_001",
            "module_id": stage,
            "status": "complete",
            "created_at": "2026-01-01T00:00:00Z",
            "recording_ids": [recording.id],
            "config": {},
            "per_recording": {recording.id: {"run_id": track_id, "status": "complete"}},
        },
    )
    page = RunDetailPage(experiment, "run_001")
    opened = []

    def _exec(dialog):
        drain_until(qapp, lambda: dialog._config._source.combo.count() == 2)
        opened.append(dialog._config.config()["source_spec"])
        return 0

    monkeypatch.setattr(launch.LaunchRunDialog, "exec", _exec)
    page._run_next_stage("track_clean")
    want = run_spec.spec_from_run(recording, "tracking", track_id)
    assert run_spec.freeze_spec(opened[0]) == run_spec.freeze_spec(want)
