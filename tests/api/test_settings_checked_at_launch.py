"""A setting a dialog's box bounds is refused out of range where the run starts, from every
surface, before anything is written.

**The class** (#161): a setting whose range is declared where one surface reads it and checked
nowhere the run starts. The scan that stops a new box from writing its own range is Guard 3 of
``tests/gui/test_spin_widgets.py``; trackers, where it was reported, are swept in
``tests/trackers/test_tracker_params.py``. This file holds the two siblings that sweep found:

- **Dataset export** (``Experiment.generate_dataset``, ``detail dataset create``) had no model,
  so the dialog's boxes were its only bounds. A ``val_split`` of 1.5 put every frame in the
  validation set and left the training set empty, and a misspelled ``frame_selection`` mode
  exported every frame, both without a word. Now ``configs/dataset_export.py``; the cases are
  derived from that model's own bounds, so a setting added to it is covered without an edit.
- **Clip size** (``run_export``, ``estimate_export``, ``write_export``, ``detail export run
  --size``) was 64 to 4096 in the dialog alone, so 0 wrote 2-pixel clips, or failed inside the
  resize once cropped. Now ``clip_render.CLIP_SIZE_RANGE``, refused by
  ``exporters.check_request``, the one check every way into an export makes.
"""

import pytest
from click.testing import CliRunner

from detail.api import clip_render
from detail.api import export_targets  # noqa: F401  (registers the catalogue)
from detail.api import exporters
from detail.api.experiment import Experiment
from detail.cli import main
from detail.configs.dataset_export import DatasetExportConfig
from detail.configs.dataset_export import every_n_of
from detail.configs.dataset_export import frame_selection
from detail.configs.describe import describe_config


# --------------------------------------------------------------------------- #
# Dataset export
# --------------------------------------------------------------------------- #
def _past_bounds(field: dict) -> list:
    """Values just past each of a numeric field's own bounds; an exclusive bound is itself."""
    step = 1 if field["type"] == "integer" else 0.5
    values = []
    if field["minimum"] is not None:
        values.append(field["minimum"] - step)
    if field["exclusive_minimum"] is not None:
        values.append(field["exclusive_minimum"])
    if field["maximum"] is not None:
        values.append(field["maximum"] + step)
    if field["exclusive_maximum"] is not None:
        values.append(field["exclusive_maximum"])
    return values


CASES = [
    pytest.param(field["name"], value, id=f"{field['name']}={value}")
    for field in describe_config(DatasetExportConfig)
    for value in _past_bounds(field)
]


def _generate(experiment_dir, name: str, value) -> None:
    """``generate_dataset`` with one setting set, the way each surface passes it."""
    settings = {name: value}
    every_n = settings.pop("every_n", None)
    Experiment(experiment_dir).generate_dataset(
        "d",
        "run_001",  # never read: the settings are refused before the run is looked up
        frame_selection=frame_selection(every_n),
        **settings,
    )


def _datasets(experiment_dir) -> list:
    root = experiment_dir / "datasets"
    return sorted(root.iterdir()) if root.exists() else []


def test_the_dataset_cases_are_not_vacuous():
    names = {case.values[0] for case in CASES}
    assert set(DatasetExportConfig.model_fields) == names, (
        "every setting has a bound to step past; one without belongs in this check's "
        "reasoning, not silently out of it"
    )
    assert ("val_split", 1.0) in {tuple(case.values) for case in CASES}


@pytest.mark.parametrize("name,value", CASES)
def test_a_dataset_setting_out_of_range_is_refused_before_anything_is_written(
    experiment_dir, name, value
):
    with pytest.raises(ValueError, match=name):
        _generate(experiment_dir, name, value)
    assert _datasets(experiment_dir) == []


@pytest.mark.parametrize(
    "selection",
    [
        {"mode": "every_N", "n": 3},  # a misspelled mode exported every frame
        {"mode": "all", "n": 3},  # an n the runner never reads
        {"mode": "every_n"},  # no n
    ],
)
def test_a_frame_selection_of_another_shape_is_refused(experiment_dir, selection):
    with pytest.raises(ValueError, match="frame_selection must be"):
        Experiment(experiment_dir).generate_dataset(
            "d", "run_001", frame_selection=selection
        )
    assert _datasets(experiment_dir) == []


def test_the_frame_selection_a_run_records_keeps_its_shape():
    """The record's ``frame_selection`` is what it was before the model; only the check moved."""
    assert frame_selection(None) == {"mode": "all"}
    assert frame_selection(7) == {"mode": "every_n", "n": 7}
    for every_n in (None, 1, 7):
        assert every_n_of(frame_selection(every_n)) == every_n
    assert every_n_of(None) is None


def test_the_cli_refuses_a_dataset_setting_the_dialog_could_not_send(experiment_dir):
    result = CliRunner().invoke(
        main,
        [
            "dataset",
            "create",
            "--experiment",
            str(experiment_dir),
            "--name",
            "d",
            "--source-run",
            "run_001",
            "--val-split",
            "1.5",
        ],
    )
    assert result.exit_code != 0
    assert "val_split" in result.output, result.output
    assert _datasets(experiment_dir) == []


# --------------------------------------------------------------------------- #
# Clip size
# --------------------------------------------------------------------------- #
LOW, HIGH = clip_render.CLIP_SIZE_RANGE


@pytest.mark.parametrize("size", [LOW - 1, HIGH + 1, 0, -640, True, 640.0, "640"])
def test_a_clip_size_outside_the_range_is_refused(experiment_dir, size):
    subject = exporters.ExportSubject("experiment", experiment_dir, "")
    with pytest.raises(exporters.ExportError, match="clip size"):
        exporters.check_request(subject, [], None, {"size": size})


@pytest.mark.parametrize("size", [LOW, clip_render.CLIP_SIZE_PX, HIGH, None])
def test_a_clip_size_in_range_or_unset_passes(experiment_dir, size):
    subject = exporters.ExportSubject("experiment", experiment_dir, "")
    exporters.check_request(subject, [], None, {"size": size})


def test_every_way_into_an_export_refuses_it_before_anything_is_written(
    experiment_dir, tmp_path
):
    experiment = Experiment(experiment_dir)
    parent = tmp_path / "out"
    parent.mkdir()
    subject = exporters.ExportSubject("experiment", experiment_dir, "")
    metadata = exporters.target("experiment", "metadata")
    for start in (
        lambda: experiment.run_export("experiment", "", ["metadata"], parent, size=0),
        lambda: experiment.estimate_export("experiment", "", ["metadata"], size=0),
        lambda: exporters.write_export(subject, [metadata], parent, size=0),
    ):
        with pytest.raises(exporters.ExportError, match="clip size"):
            start()
    assert list(parent.iterdir()) == []


def test_the_cli_and_the_dialog_offer_the_range_the_export_checks():
    """Both read ``CLIP_SIZE_RANGE``; this pins the CLI's, whose type click builds."""
    export_run = main.commands["export"].commands["run"]
    [size] = [param for param in export_run.params if param.name == "size"]
    assert (size.type.min, size.type.max) == clip_render.CLIP_SIZE_RANGE
