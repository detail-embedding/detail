"""Every tracker refuses a setting out of range at launch, from every surface (#161).

**The class.** A setting whose range is declared where one surface reads it and checked nowhere
the run starts. Trackers kept their types and defaults in ``HYPERPARAMS_SCHEMA`` and their
labels and ranges in a separate table that only the GUI form and the docs read; launch
validation checked types. So the GUI's spin box stopped ``conf_threshold`` at 1 while the CLI
and the Python API started a run at 5, a negative ``max_secondary`` or an overlap of 1.5.

**The fix.** Each tracker declares a pydantic ``config_model`` (``configs/tracker_params.py``)
and ``validate_hyperparams`` resolves against it through ``resolve_method_params``, the door
trainers and query methods use. These tests derive their cases from each model's own bounds and
run over ``TRACKERS``, so a tracker added later, or a setting added to one, is covered without
an edit here; ``test_a_tracker_without_a_config_model_fails_here`` plants one that is not.

The no-tracks message is the second half: it is shared by every tracker, so it may name only
the settings the tracker it reports on actually has.
"""

import pytest
from click.testing import CliRunner

from detail.configs.describe import describe_config
from detail.core.protocols import Tracker
from detail.core.registries import TRACKERS
from detail.pipeline import tracking  # noqa: F401 — registers TRACKERS
from detail.trackers import _common

TRACKER_IDS = sorted(TRACKERS)


def _out_of_range(field: dict) -> list:
    """Values just past each of a numeric field's own declared bounds."""
    step = 1 if field["type"] == "integer" else 0.5
    values = []
    if field["minimum"] is not None:
        values.append(field["minimum"] - step)
    if field["maximum"] is not None:
        values.append(field["maximum"] + step)
    return values


def _cases():
    for tracker_id in TRACKER_IDS:
        for field in describe_config(TRACKERS[tracker_id].config_model):
            for value in _out_of_range(field):
                yield pytest.param(
                    tracker_id,
                    field["name"],
                    value,
                    id=f"{tracker_id}.{field['name']}={value}",
                )


CASES = list(_cases())


def test_every_tracker_declares_a_config_model_whose_defaults_validate():
    assert TRACKER_IDS, "no tracker registered; every test here would pass vacuously"
    for tracker_id in TRACKER_IDS:
        cls = TRACKERS[tracker_id]
        model = getattr(cls, "config_model", None)
        assert model is not None, f"{tracker_id} declares no config_model"
        assert cls().validate_hyperparams({}) == model().model_dump()


def test_the_cases_are_not_vacuous():
    # Every tracker contributes cases, and the issue's own examples are among them.
    assert {case.values[0] for case in CASES} == set(TRACKER_IDS)
    names = {(case.values[0], case.values[1]) for case in CASES}
    assert {
        ("anchor_tracker", "conf_threshold"),
        ("anchor_tracker", "max_secondary"),
        ("anchor_tracker", "iou_threshold"),
    } <= names


@pytest.mark.parametrize("tracker_id,name,value", CASES)
def test_a_value_out_of_range_is_refused_naming_the_tracker_and_setting(
    tracker_id, name, value
):
    with pytest.raises(ValueError, match=tracker_id) as caught:
        TRACKERS[tracker_id]().validate_hyperparams({name: value})
    assert name in str(caught.value)


@pytest.mark.parametrize("tracker_id", TRACKER_IDS)
def test_true_or_false_for_a_number_is_refused(tracker_id):
    for field in describe_config(TRACKERS[tracker_id].config_model):
        if field["type"] in ("integer", "number"):
            with pytest.raises(ValueError, match="not true/false"):
                TRACKERS[tracker_id]().validate_hyperparams({field["name"]: True})


@pytest.mark.parametrize("tracker_id", TRACKER_IDS)
def test_the_cli_refuses_an_out_of_range_setting_at_launch(
    tracker_id, processed_recording
):
    """The surface the issue is about: a ``--hyperparam`` the GUI could never send."""
    from detail.cli import main

    experiment = processed_recording.experiment
    result = CliRunner().invoke(
        main,
        [
            "tracking",
            "run",
            "--experiment",
            str(experiment.dir),
            "--recording",
            "recording_001",
            "--detection",
            "det_01",
            "--tracker",
            tracker_id,
            "--hyperparam",
            "conf_threshold=5",
        ],
    )
    assert result.exit_code != 0
    assert "conf_threshold" in result.output
    assert "less than or equal to 1" in result.output, result.output


def test_a_tracker_without_a_config_model_fails_here(monkeypatch):
    """Guard the guard: the registry sweep catches a tracker that declares no model."""

    class _Bare(Tracker):
        tracker_id = "bare_probe_tracker"
        supported_backends = ["cpu"]

        def validate_hyperparams(self, hyperparams):
            return dict(hyperparams or {})

        def track(self, *args, **kwargs):  # pragma: no cover - never run
            raise AssertionError

    monkeypatch.setitem(TRACKERS, "bare_probe_tracker", _Bare)
    monkeypatch.setattr(
        "tests.trackers.test_tracker_params.TRACKER_IDS", sorted(TRACKERS)
    )
    with pytest.raises(
        AssertionError, match="bare_probe_tracker declares no config_model"
    ):
        test_every_tracker_declares_a_config_model_whose_defaults_validate()


def test_the_no_tracks_message_names_only_settings_the_tracker_has():
    message = str(_common.zero_tracks_error(7, {"max_missed": 30}))
    assert "too strict" in message and "conf_threshold" not in message
    message = str(
        _common.zero_tracks_error(
            7, {"conf_threshold": 0.4, "require_contiguous": True}
        )
    )
    assert "conf_threshold=0.4" in message and "require_contiguous=True" in message


@pytest.mark.parametrize("tracker_id", TRACKER_IDS)
def test_the_no_tracks_message_builds_for_every_trackers_settings(tracker_id):
    params = TRACKERS[tracker_id]().validate_hyperparams({})
    assert "zero tracks produced from 3" in str(_common.zero_tracks_error(3, params))
