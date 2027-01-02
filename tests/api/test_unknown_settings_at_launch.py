"""Every way a person starts something refuses a setting it does not have, before it writes.

The lists, and the words a refusal uses, are ``tests/configs/test_launch_settings.py``'s, which
also says what the bug was (issue #301). This file is the doors: each one makes the check, and
nothing is left behind by a refused launch. Reading settings back is the other half
(``test_unknown_settings_at_use.py``): a saved setup or batch is never refused for a setting
another version of Detail wrote.
"""

import pytest

from detail.api import tools
from detail.api.experiment import Experiment
from detail.api.experiment import RunOrchestrator
from detail.api.recording import Recording
from detail.core.errors import UnknownSettingError
from detail.core.errors import UserInputError
from detail.storage import stream_presets
from detail.storage import tool_runs

CSV = "t_sec,nose_x,extra\n0,1,5\n0.1,2,5\n"
MAPPING = {
    "time_column": "t_sec",
    "time_kind": "seconds",
    "channels": [{"column": "nose_x", "name": "nose_x"}],
}


@pytest.fixture
def experiment(tmp_path):
    made = Experiment.create("proj", tmp_path)
    made.create_recording("recording_001")
    return made


@pytest.fixture
def pose(tmp_path):
    path = tmp_path / "pose.csv"
    path.write_text(CSV, encoding="utf-8")
    return path


def _files(experiment) -> set[str]:
    return {
        p.relative_to(experiment.dir).as_posix()
        for p in experiment.dir.rglob("*")
        if not p.name.endswith(".lock")
    }


def _comparison(experiment):
    experiment.run_comparison(
        {"source_run_id": "an_01", "group_by": ["drug"], "agregate_to": ["animal"]}
    )


DOORS = {
    "a batch run": (
        lambda e: e.run_processing(
            "tracking",
            ["recording_001"],
            {"detection_run_id": "det_01", "every_n_framez": 5},
        ),
        "every_n_frames",
    ),
    "one recording": (
        lambda e: e.get_recording("recording_001").run(
            "keypoint_track", {"detect_run_id": "kd_01", "match_min_insid": 0.9}
        ),
        "match_min_inside",
    ),
    "an analysis": (
        lambda e: e.run_analysis(
            "location_export",
            {"source_recording_ids": ["recording_001"], "sample_fp": 5},
        ),
        "sample_fps",
    ),
    "a comparison": (_comparison, "aggregate_to"),
}


@pytest.mark.parametrize("door", DOORS)
def test_a_misspelled_setting_is_refused_and_nothing_is_written(experiment, door):
    launch, meant = DOORS[door]
    before = _files(experiment)
    with pytest.raises(UnknownSettingError, match=f"Did you mean '{meant}'"):
        launch(experiment)
    assert _files(experiment) == before


def test_an_export_is_refused_and_nothing_is_written(experiment, tmp_path):
    out = tmp_path / "out"
    for ask in (experiment.run_export, experiment.estimate_export):
        with pytest.raises(UserInputError, match="Did you mean 'include_video'"):
            ask("experiment", "", ["bundle"], out, include_vidoe=True)
    assert not out.exists()


def test_a_tool_is_refused_before_it_has_a_run():
    before = tool_runs.list_tool_runs()
    with pytest.raises(UnknownSettingError, match="Did you mean 'n_frames'"):
        tools.run_tool("quick_segment", {"n_frame": 5})
    assert tool_runs.list_tool_runs() == before


def test_a_batch_hands_each_recording_only_what_this_detail_knows(
    experiment, monkeypatch
):
    """A retried batch may have been stored by another version of Detail."""
    handed = {}

    def _capture(self, module_id, config):
        handed.update(config)
        raise RuntimeError("stop before a worker")

    monkeypatch.setattr(Recording, "run", _capture)
    stored = {"detection_run_id": "det_01", "detection_spec": {}, "reid_window_s": 4.0}
    batch = RunOrchestrator(
        experiment,
        "run_001",
        "tracking",
        ["recording_001"],
        stored,
        lambda progress: None,
        "",
    )
    batch._run_recording("recording_001")
    assert handed == {
        "detection_run_id": "det_01",
        "detection_spec": {},
        "processing_run_id": "run_001",
    }


# --- streams ------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "config, said",
    [
        ({"time_colum": "t_sec"}, "Did you mean 'time_column'"),
        (
            {**MAPPING, "channels": [{"column": "nose_x", "nam": "x"}]},
            r"'nam' in channels\[0\]. Did you mean 'name'",
        ),
    ],
)
def test_a_stream_mapping_is_refused_imported_or_saved(experiment, pose, config, said):
    recording = experiment.get_recording("recording_001")
    with pytest.raises(UnknownSettingError, match=said):
        recording.add_stream("p", pose, "timeseries_csv", config=config)
    for owner in (experiment, recording):
        with pytest.raises(UnknownSettingError, match=said):
            owner.save_stream_preset("rig", "timeseries_csv", config)
    assert not recording.streams and not stream_presets.list_presets(experiment.dir)


def test_a_saved_setup_from_another_version_is_still_used(experiment, pose):
    # as `import_preset` stores one: what a newer Detail exported, whole
    newer = {**MAPPING, "units": "mm"}
    stream_presets.save_preset(experiment.dir, "rig", "timeseries_csv", newer)
    recording = experiment.get_recording("recording_001")
    recording.add_stream_from_preset("p", pose, "rig")
    assert recording.streams[0]["columns"] == ["t_ns", "nose_x"]
