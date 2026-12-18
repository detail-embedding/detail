"""A setting a dialog's box bounds is refused out of range where the run starts, from every
surface, before anything is written.

**The class** (#161): a setting whose range is declared where one surface reads it and checked
nowhere the run starts. The scan that stops a new box from writing its own range is Guard 3 of
``tests/gui/test_spin_widgets.py``; trackers, where it was reported, are swept in
``tests/trackers/test_tracker_params.py``. This file holds the siblings found since:

- **Dataset export** (``Experiment.generate_dataset``, ``detail dataset create``) had no model,
  so the dialog's boxes were its only bounds. A ``val_split`` of 1.5 put every frame in the
  validation set and left the training set empty, and a misspelled ``frame_selection`` mode
  exported every frame, both without a word. Now ``configs/dataset_export.py``; the cases are
  derived from that model's own bounds, so a setting added to it is covered without an edit.
- **Clip size** (``run_export``, ``estimate_export``, ``write_export``, ``detail export run
  --size``) was 64 to 4096 in the dialog alone, so 0 wrote 2-pixel clips, or failed inside the
  resize once cropped. Now ``clip_render.CLIP_SIZE_RANGE``, refused by
  ``exporters.check_request``, the one check every way into an export makes.
- **A GIF's width and frame rate** (#212) were 64 to 3840 px and 1 to 50 fps in the **Export
  GIF…** dialog alone. ``detail analysis cluster-montage`` gave a GIF its mp4-wide 7680 and 60,
  and the API took any width and any positive rate. Past 50 fps a GIF stores some delays as one
  hundredth, which a browser plays as ten, so a 60 fps GIF played 2.8 times slower than real
  time. Now ``animation.ASKABLE``, per format, refused by ``animation.check_asked`` in the CLI
  before the experiment opens, in each API export before a clip is read, and in the writer. An
  mp4's own footage rate is never held to it: only a rate someone asked for is.
"""

import math

import numpy as np
import pytest
from click.testing import CliRunner

from detail.api import animation
from detail.api import clip_montage
from detail.api import clip_render
from detail.api import clip_views
from detail.api import export_targets  # noqa: F401  (registers the catalogue)
from detail.api import exporters
from detail.api.experiment import Experiment
from detail.cli import main
from detail.configs.dataset_export import DatasetExportConfig
from detail.configs.dataset_export import every_n_of
from detail.configs.dataset_export import frame_selection
from detail.configs.describe import describe_config
from detail.core.errors import UserInputError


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


# --------------------------------------------------------------------------- #
# Animation width and frame rate
# --------------------------------------------------------------------------- #
def _refused(kind: str) -> list:
    """Widths and rates just past ``kind``'s own ranges, and values of the wrong kind."""
    (low_w, high_w), (low_f, high_f) = animation.ASKABLE[kind]
    return [
        *({"max_width": w} for w in (low_w - 1, high_w + 1, 0, True, float(low_w))),
        *({"fps": f} for f in (low_f - 0.5, high_f + 0.5, math.nan, math.inf, True)),
    ]


ASKED_CASES = [
    pytest.param(kind, asked, id=f"{kind}-{asked}")
    for kind in animation.FORMATS
    for asked in _refused(kind)
]


def test_every_format_has_its_limits():
    assert set(animation.ASKABLE) == set(animation.FORMATS)
    assert len(ASKED_CASES) == 10 * len(animation.FORMATS)


@pytest.mark.parametrize(("kind", "asked"), ASKED_CASES)
def test_a_width_or_rate_past_a_formats_limits_is_refused(kind, asked):
    with pytest.raises(UserInputError, match="pixels wide|frames a second"):
        animation.check_asked(kind, **asked)


@pytest.mark.parametrize("kind", animation.FORMATS)
def test_a_width_or_rate_within_a_formats_limits_passes(kind):
    (low_w, high_w), (low_f, high_f) = animation.ASKABLE[kind]
    for width, fps in ((low_w, low_f), (high_w, high_f), (None, None)):
        animation.check_asked(kind, max_width=width, fps=fps)


def test_a_gifs_top_rate_is_the_fastest_a_browser_plays_as_written():
    """The ceiling is the format's, not a taste: up to it every delay a GIF stores is at least
    two hundredths, and a little past it one is a single hundredth, which a browser plays as
    ten (``gif_delays_ms``)."""
    low, high = animation.GIF_FPS_RANGE
    for fps in [low + (high - low) * i / 97 for i in range(98)]:
        assert min(animation.gif_delays_ms(500, fps)) >= 20, fps
    assert min(animation.gif_delays_ms(500, high * 1.01)) < 20


def _frames(n: int = 3):
    return iter([np.zeros((16, 16, 3), np.uint8)] * n)


@pytest.mark.parametrize(
    "name, asked",
    [
        ("a.gif", {"fps": animation.GIF_FPS_RANGE[1] + 10}),
        ("a.gif", {"fps": 12, "max_width": animation.GIF_WIDTH_RANGE[1] + 1}),
        ("a.mp4", {"fps": 12, "max_width": animation.MP4_WIDTH_RANGE[1] + 1}),
    ],
)
def test_the_writer_refuses_them_before_anything_is_written(tmp_path, name, asked):
    with pytest.raises(UserInputError):
        animation.write_animation(tmp_path / name, _frames(), count=3, **asked)
    assert list(tmp_path.iterdir()) == []


def test_the_writer_lets_an_mp4_keep_a_footage_rate_past_what_may_be_asked(tmp_path):
    """An mp4 written at its recording's own rate (a clip view's, unasked) can be faster than
    anyone may type: the writer holds only a GIF's rate to the limits. No frames, so no
    video is encoded; what is checked is that the refusal is "nothing to write", not the
    rate."""
    fast = animation.MP4_FPS_RANGE[1] * 2
    with pytest.raises(ValueError, match="nothing to write"):
        animation.write_animation(tmp_path / "a.mp4", iter([]), fps=fast, count=0)


def _montage(tmp_path) -> clip_montage.ClusterMontage:
    """A montage over an experiment that is not there: preparing it would fail, so a
    refusal that names the width or the rate came before anything was read."""
    clip = clip_montage.MontageClip(1, "recording_001", "r", 0, "e", 0, 1)
    return clip_montage.ClusterMontage(tmp_path / "absent", [clip], workers=1)


def _clip_view_kwargs(tmp_path) -> dict:
    return {
        "recording_id": "recording_001",
        "embed_run_id": "e",
        "track_id": 0,
        "first": 0,
        "last": 1,
        "settings": clip_views.ClipViewSettings(),
    }


def test_every_api_export_refuses_them_before_reading_a_clip(tmp_path):
    montage = _montage(tmp_path)
    layers = clip_montage.DEFAULT_LAYERS
    absent = tmp_path / "absent"
    too_fast = animation.GIF_FPS_RANGE[1] + 10
    starts = {
        "montage gif": lambda: montage.export(
            tmp_path / "m.gif", layers, ["a"], fps=too_fast
        ),
        "montage mp4": lambda: montage.export(
            tmp_path / "m.mp4", layers, ["a"], fps=animation.MP4_FPS_RANGE[1] + 1
        ),
        "per-clip gifs": lambda: montage.export_clip_gifs(
            tmp_path / "gifs", layers, ["a"], ["a"], fps=too_fast
        ),
        "clip pane": lambda: clip_views.export_clip_pane(
            absent,
            pane=clip_views.PANES[0],
            path=tmp_path / "p.gif",
            fps=too_fast,
            **_clip_view_kwargs(tmp_path),
        ),
        "clip view": lambda: clip_views.export_clip_view(
            absent,
            panes=False,
            path=tmp_path / "v.gif",
            fps=too_fast,
            **_clip_view_kwargs(tmp_path),
        ),
    }
    for name, start in starts.items():
        with pytest.raises(UserInputError, match="frames a second"):
            start()
    assert sorted(p.name for p in tmp_path.iterdir()) == [], "something was written"
    montage.close()


def _montage_cli(tmp_path, *extra: str):
    return CliRunner().invoke(
        main,
        [
            "analysis",
            "cluster-montage",
            "--experiment",
            str(tmp_path / "absent"),
            "--run",
            "an_01",
            "--node",
            "1",
            *extra,
        ],
    )


@pytest.mark.parametrize(
    "extra",
    [
        ("--out", "m.gif", "--fps", "60"),
        ("--per-clip-gifs", "gifs", "--max-width", "7680"),
        ("--out", "m.mp4", "--per-clip-gifs", "gifs", "--fps", "55"),
        ("--out", "m.avi"),
    ],
)
def test_the_cli_refuses_each_picture_past_its_own_formats_limits(tmp_path, extra):
    result = _montage_cli(tmp_path, *extra)
    assert result.exit_code == 2, result.output
    assert "could not open experiment" not in result.output, "refused too late"
    assert "Traceback" not in result.output


def test_the_cli_takes_an_mp4_past_a_gifs_limits(tmp_path):
    """60 fps and 7680 px are an mp4's to ask; the command gets as far as the experiment."""
    result = _montage_cli(
        tmp_path, "--out", "m.mp4", "--fps", "60", "--max-width", "7680"
    )
    assert result.exit_code == 1, result.output
    assert "could not open experiment" in result.output, result.output


def test_the_cli_flags_offer_the_widest_range_any_format_allows():
    """The flags cannot know --out's format, so they take the union and the command checks
    each picture at launch; the GIF dialog reads ``GIF_*_RANGE`` itself (Guard 3 of
    ``tests/gui/test_spin_widgets.py`` keeps a literal range out of it)."""
    command = main.commands["analysis"].commands["cluster-montage"]
    params = {param.name: param for param in command.params}
    widths = [w for w, _ in animation.ASKABLE.values()]
    rates = [f for _, f in animation.ASKABLE.values()]
    assert (params["max_width"].type.min, params["max_width"].type.max) == (
        min(w[0] for w in widths),
        max(w[1] for w in widths),
    )
    assert (params["fps"].type.min, params["fps"].type.max) == (
        min(f[0] for f in rates),
        max(f[1] for f in rates),
    )
