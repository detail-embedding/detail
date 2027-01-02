"""Testing a keypoint teacher before a distill (§12, *Test cut-off…*): frames drawn the way the
distill would, the teacher's placements on them, the held-out report in pixels, and nothing
written. The teacher is the fake keypoint method the detect tests use (an external inference
call is the one legitimate stand-in); the recording, zarrs, video and runs are real."""

import numpy as np
import pytest

from detail.pipeline import keypoint_preview as preview
from tests import gpu_memory
from tests import queue_files
from tests.pipeline.test_keypoint_dataset import (  # noqa: F401 — fixtures
    patch_teacher,
    taught,
    two_teachers,
)
from tests.pipeline.test_keypoint_detect import (
    tracked,
)  # noqa: F401 — `taught` needs it

DETECT = {
    "kind": "keypoint_detect",
    "detect_runs": {"recording_002": "kd_01"},
    "tracking_runs": {"recording_002": "track_01"},
    "match": {"min_inside": 0.5, "mask_grow": 0.05},
}


def _row(point, score, error_px, body_px=100.0):
    return {
        "frame": 0,
        "point": point,
        "score": score,
        "error_px": error_px,
        "body_px": body_px,
    }


def test_the_report_splits_at_the_cutoff_in_pixels_and_body_share():
    rows = [_row("nose", 0.9, 2.0) for _ in range(8)] + [
        _row("nose", 0.2, 30.0) for _ in range(3)
    ]
    report = preview.cutoff_report(rows, 0.5)
    above = report["overall"]["above"]
    assert above == {"n": 8, "median_px": 2.0, "median_pct": 2.0, "near": 1.0}
    assert report["overall"]["below"] == {
        "n": 3,
        "median_px": None,
        "median_pct": None,
        "near": None,
    }, "fewer than 8 placements: the count, never a median"
    assert set(report["points"]) == {"nose"}
    everything = preview.cutoff_report(rows, None)["overall"]
    assert everything["above"]["n"] == 11 and everything["below"]["n"] == 0
    missed = preview.cutoff_report([_row("tail", float("nan"), float("nan"))], 0.5)
    assert missed["overall"]["below"]["n"] == 0, "a point never placed is not an error"


def test_a_detect_run_teacher_is_tested_on_frames_drawn_like_the_distills(taught):
    it, recording = taught
    before = sorted(p.name for p in it.experiment.dir.rglob("*"))
    stages = []
    result = preview.run_teacher_test(
        it.experiment.dir,
        DETECT,
        n_frames=2,
        progress=lambda stage, fraction, detail: stages.append(stage),
    )
    assert (
        sorted(p.name for p in it.experiment.dir.rglob("*")) == before
    ), "writes nothing"
    frames = sorted(f.frame_idx for f in result.frames)
    assert (
        len(frames) == 2 and frames[0] in (0, 1) and frames[1] in (2, 3)
    ), "one frame from each half of the complete frames, spread over time"
    assert result.method == "fake_kp" and result.held_out is None, "no example set"
    assert result.score_meaning == "heatmap peak"
    first = result.frames[0]
    assert first.image.shape == (40, 40, 3)
    assert all(len(t[1]) == 2 for t in first.tracks.values())
    assert result.taught_visible(0.4) == result.taught_visible(None), "scores are 0.5"
    assert result.taught_visible(0.6)[0] == 0
    assert stages[0] == "reading tracked frames" and stages[-1] == "complete"
    assert "assigning teacher instances" in stages, "the drawn frames are assigned"
    other = preview.run_teacher_test(it.experiment.dir, DETECT, n_frames=2, seed=7)
    assert len(other.frames) == 2


def test_the_patch_teacher_labels_the_test_frames_itself(patch_teacher):
    it, _recording, set_id, seen = patch_teacher
    from detail.api import keypoint_distill

    teacher, compute = keypoint_distill.resolve_teacher(
        it.experiment,
        example_set=set_id,
        tracking=["recording_002"],
        model_id="fake_learner",
    )
    stages = []
    result = preview.run_teacher_test(
        it.experiment.dir,
        teacher,
        compute=compute,
        n_frames=4,
        progress=lambda stage, fraction, detail: stages.append(stage),
    )
    assert sorted(f.frame_idx for f in result.frames) == [0, 1, 2, 3]
    assert seen["devices"] == ["cpu"] and all(seen["masks"])
    assert "loading fake_learner" in stages
    assert result.held_out is None, "the fake has no score_held_out"
    assert np.isfinite(result.scores()).all() and len(result.scores()) > 0


def test_a_test_needs_a_frame(taught):
    it, _recording = taught
    with pytest.raises(ValueError, match="n_frames must be 1"):
        preview.run_teacher_test(it.experiment.dir, DETECT, n_frames=0)


def test_the_cli_tests_a_teacher_and_writes_nothing(taught):
    from click.testing import CliRunner

    from detail.cli import main

    it, _recording = taught
    before = sorted(p.name for p in it.experiment.dir.rglob("*"))
    result = CliRunner().invoke(
        main,
        [
            "keypoints",
            "test",
            "--experiment",
            str(it.experiment.dir),
            "--teacher",
            "detect",
            "--recording",
            "recording_002",
            "--n",
            "2",
            "--cutoff",
            "0.4",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "fake_kp on 2 of 2 frame(s)" in result.output
    assert "scores are heatmap peak, 0 to 1" in result.output
    assert (
        "cut-off 0.4:" in result.output and "would be taught visible" in result.output
    )
    assert "held-out check: not available" in result.output
    assert sorted(p.name for p in it.experiment.dir.rglob("*")) == before


@pytest.mark.parametrize("ending", sorted(queue_files.MODEL_RUN_ENDINGS))
def test_the_cli_test_tells_the_queue_it_is_there(taught, monkeypatch, ending):
    """An interactive tool is not queued: it says ``hello`` before its model runs and
    ``bye`` when it stops, also after an error and after Ctrl-C (§6 *Interactive
    tools*). ``tests/test_cli.py`` and ``tests/tools/test_quick_segment.py`` hold the
    other two commands."""
    from click.testing import CliRunner

    from detail.api.experiment import Experiment
    from detail.cli import main

    it, _recording = taught
    told = queue_files.watch_model_run(
        monkeypatch,
        Experiment,
        "test_keypoints",
        fails=queue_files.MODEL_RUN_ENDINGS[ending],
    )
    result = CliRunner().invoke(
        main,
        [
            "keypoints",
            "test",
            "--experiment",
            str(it.experiment.dir),
            "--teacher",
            "detect",
            "--recording",
            "recording_002",
            "--n",
            "2",
        ],
    )
    queue_files.assert_hello_then_bye(told, result, ending)


# --- out of GPU memory (§6 *Interactive tools*; tests/core/test_gpu_memory.py) --------- #
#: Where the patch teacher's model can run out: while it loads, in a batch that filled
#: while frames were still being read, or in the last batch.
_TEACHER_RUNS_OUT_AT = ("load", "a full batch", "the last batch")


def _learner_that_runs_out(monkeypatch, at: str) -> list[str]:
    """The fixture's learning stand-in (``fake_learner``), able to run on cuda, raising
    PyTorch's own out-of-memory error at ``at``. Returns the devices it was loaded on.
    """
    from detail.core.registries import KEYPOINT_MODELS

    loaded_on: list[str] = []
    batches: list[int] = []

    class RunsOut(KEYPOINT_MODELS["fake_learner"]):
        supported_backends = ["cuda", "cpu"]

        def load(self, device):
            loaded_on.append(device)
            if at == "load":
                raise gpu_memory.out_of_memory()
            super().load(device)

        def predict_batch(self, frames):
            batches.append(len(frames))
            first = len(batches) == 1
            if (at == "a full batch" and first) or (at == "the last batch"):
                raise gpu_memory.out_of_memory()
            return super().predict_batch(frames)

    monkeypatch.setitem(KEYPOINT_MODELS, "fake_learner", RunsOut)
    return loaded_on


def _on_the_tools_gpu():
    from detail.core.dataclasses import ComputeTarget

    return ComputeTarget("cuda", [gpu_memory.TOOL_GPU], None, None)


@pytest.mark.parametrize("at", _TEACHER_RUNS_OUT_AT)
def test_a_patch_teacher_that_runs_out_of_gpu_memory_raises_the_one_error_with_the_gpu(
    patch_teacher, monkeypatch, tmp_path, at
):
    """The model's own error is PyTorch's, and its text names PyTorch's number for the
    GPU. What leaves the test is ``GpuMemoryError`` with the number ``nvidia-smi``
    shows, wherever the teacher's model ran out: its load, a batch that filled while
    frames were still being read (one frame a batch here), or the last one."""
    from detail.configs.keypoint_detect import KeypointDetectConfig
    from detail.core.errors import GpuMemoryError

    it, _recording, set_id, _seen = patch_teacher
    gpu_memory.two_numberings(monkeypatch, tmp_path)
    loaded_on = _learner_that_runs_out(monkeypatch, at)
    if at == "a full batch":
        monkeypatch.setattr(
            KeypointDetectConfig.model_fields["batch_size"], "default", 1
        )
    with pytest.raises(GpuMemoryError) as raised:
        it.experiment.test_keypoints(
            example_set=set_id,
            tracking=["recording_002"],
            model_id="fake_learner",
            label_compute=_on_the_tools_gpu(),
            n_frames=4,
        )
    assert raised.value.gpu_index == gpu_memory.TOOL_GPU
    assert loaded_on == [str(gpu_memory.PYTORCHS_NUMBER)]
    assert str(raised.value) == str(gpu_memory.out_of_memory())


@pytest.mark.parametrize("at", ["load", "the held-out check"])
def test_a_detect_run_teachers_check_that_runs_out_of_gpu_memory_raises_the_one_error(
    taught, monkeypatch, tmp_path, at
):
    """A detect-run teacher runs a model too, when its method learns from an example
    set: the method is loaded to score its examples held out. Out of memory in that
    load, or in the scoring, leaves the test as the one error with the GPU's number."""
    from detail.core.errors import GpuMemoryError
    from detail.core.registries import KEYPOINT_MODELS

    it, _recording = taught
    gpu_memory.two_numberings(monkeypatch, tmp_path)
    loaded_on: list[str] = []

    class Scores(KEYPOINT_MODELS["fake_kp"]):
        supported_backends = ["cuda", "cpu"]
        needs_examples = True

        def load(self, device):
            loaded_on.append(device)
            if at == "load":
                raise gpu_memory.out_of_memory()

        def score_held_out(self, progress=None):
            raise gpu_memory.out_of_memory()

    monkeypatch.setitem(KEYPOINT_MODELS, "fake_kp", Scores)
    _record_an_example_set(it.experiment.dir, monkeypatch)
    with pytest.raises(GpuMemoryError) as raised:
        preview.run_teacher_test(
            it.experiment.dir, DETECT, compute=_on_the_tools_gpu(), n_frames=2
        )
    assert raised.value.gpu_index == gpu_memory.TOOL_GPU
    assert loaded_on == [str(gpu_memory.PYTORCHS_NUMBER)]


def _record_an_example_set(experiment_dir, monkeypatch) -> None:
    """Make the fixture's detect run one whose method learnt from an example set: its
    ``detect.yaml`` names one, and the method is built from its class alone, since the
    set it names is not there to be read. Only then is the method loaded for the
    held-out check."""
    import yaml

    from detail.models.resolve import keypoint_method_class
    from detail.pipeline import keypoint_detect

    (record,) = experiment_dir.rglob("kd_01/detect.yaml")
    body = yaml.safe_load(record.read_text(encoding="utf-8-sig"))
    body["example_set"] = {"id": "ex_01"}
    record.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
    monkeypatch.setattr(
        keypoint_detect,
        "build_method",
        lambda root, model_id, *_rest: keypoint_method_class(root, model_id)(),
    )


@pytest.mark.parametrize(
    "run_on", [gpu_memory.TOOL_GPU, gpu_memory.OTHER_GPU], ids=["held", "not held"]
)
def test_the_cli_test_that_runs_out_of_gpu_memory_prints_the_one_line(
    patch_teacher, monkeypatch, tmp_path, run_on
):
    """The command's one ``Error:`` line is the text both surfaces say, which names
    the run of the queue on that GPU when there is one, then the command that pauses
    the queue (§6 *Interactive tools, and running out of GPU memory*).
    ``tests/test_cli.py`` and ``tests/tools/test_quick_segment.py`` hold the other two
    commands."""
    from click.testing import CliRunner

    from detail.cli import main

    it, _recording, set_id, _seen = patch_teacher
    gpu_memory.two_numberings(monkeypatch, tmp_path)
    _learner_that_runs_out(monkeypatch, "the last batch")
    with gpu_memory.a_run_on(monkeypatch, it.experiment.dir, run_on) as text:
        result = CliRunner().invoke(
            main,
            [
                "keypoints",
                "test",
                "--experiment",
                str(it.experiment.dir),
                "--teacher",
                "patch",
                "--example-set",
                set_id,
                "--recording",
                "recording_002",
                "--model",
                "fake_learner",
                "--label-backend",
                "cuda",
                "--label-device",
                str(gpu_memory.TOOL_GPU),
                "--n",
                "2",
            ],
        )
    gpu_memory.assert_the_one_error_line(result, text, held=run_on == 1)


def test_the_cli_test_draws_the_way_the_distill_would(taught, monkeypatch):
    """`--every-n-frames` / `--exclude-audit-s` reach the test, as the GUI's Test cut-off…
    passes its form's: a test drawn differently from the distill is not a sample of it.
    """
    from click.testing import CliRunner

    from detail.api.experiment import Experiment
    from detail.cli import main

    it, _recording = taught
    seen = {}
    real = Experiment.test_keypoints

    def spy(self, *args, **kwargs):
        seen.update(kwargs)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Experiment, "test_keypoints", spy)
    result = CliRunner().invoke(
        main,
        [
            "keypoints",
            "test",
            "--experiment",
            str(it.experiment.dir),
            "--teacher",
            "detect",
            "--recording",
            "recording_002",
            "--n",
            "1",
            "--every-n-frames",
            "2",
            "--exclude-audit-s",
            "0.5",
        ],
    )
    assert result.exit_code == 0, result.output
    assert seen["every_n_frames"] == 2 and seen["exclude_audit_s"] == 0.5


def test_the_phases_say_whether_it_waits_on_frames_or_the_model(patch_teacher):
    """Reported from the app: Test cut-off sat on "loading" with the work apparently done. The
    bar was driven by frames *queued* for the model, so it reached 100% and then the whole batch
    ran unreported. Each phase is named, and "placing points" counts what the model returned.
    """
    it, _recording, set_id, _seen = patch_teacher
    from detail.api import keypoint_distill

    teacher, compute = keypoint_distill.resolve_teacher(
        it.experiment,
        example_set=set_id,
        tracking=["recording_002"],
        model_id="fake_learner",
    )
    events = []
    preview.run_teacher_test(
        it.experiment.dir,
        teacher,
        compute=compute,
        n_frames=4,
        progress=lambda stage, fraction, detail: events.append(
            (stage, fraction, detail)
        ),
    )
    stages = [s for s, _f, _d in events]
    firsts = [s for i, s in enumerate(stages) if s not in stages[:i]]
    assert firsts[:4] == [
        "reading tracked frames",
        "loading fake_learner",
        "decoding frames",
        "placing points",
    ], firsts
    placing = [(i, f) for i, (s, f, _d) in enumerate(events) if s == "placing points"]
    assert placing[0][1] < 1.0 and placing[-1][1] == 1.0
    last_decode = max(i for i, s in enumerate(stages) if s == "decoding frames")
    full = [i for i, f in placing if f == 1.0]
    assert min(full) > last_decode, "100% before the model had run"
    assert "on cpu" in events[full[0]][2], "says where the model runs"


def test_the_patch_teacher_carries_the_detect_forms_method_settings(patch_teacher):
    """*Test keypoints* on the detect form places points the way the run will: the form's
    decode / left-right rule / crop size reach the method the test builds, and a setting
    left out is the method's own default, as on a detect run."""
    it, _recording, set_id, _seen = patch_teacher
    from detail.api import keypoint_distill

    teacher, _compute = keypoint_distill.resolve_teacher(
        it.experiment,
        example_set=set_id,
        tracking=["recording_002"],
        model_id="fake_learner",
        settings={"decode": "per_point", "crop_px": 96},
    )
    assert teacher["settings"]["decode"] == "per_point"
    assert teacher["settings"]["crop_px"] == 96
    with pytest.raises(ValueError, match="unknown method setting"):
        keypoint_distill.resolve_teacher(
            it.experiment,
            example_set=set_id,
            tracking=["recording_002"],
            model_id="fake_learner",
            settings={"batch": 4},
        )
    with pytest.raises(ValueError, match="method settings are for the patch-method"):
        keypoint_distill.resolve_teacher(
            it.experiment, DETECT["detect_runs"], settings={"crop_px": 96}
        )


def test_the_cli_test_takes_the_detect_methods_settings(patch_teacher, monkeypatch):
    """`--decode` / `--side-rule` / `--crop-px` reach the patch teacher, as the detect
    form's Test keypoints passes its Advanced settings; a detect-run teacher refuses them.
    """
    from click.testing import CliRunner

    from detail.api.experiment import Experiment
    from detail.cli import main

    it, _recording, set_id, _seen = patch_teacher
    seen = {}
    monkeypatch.setattr(
        Experiment,
        "test_keypoints",
        lambda self, **kwargs: seen.update(kwargs)
        or (_ for _ in ()).throw(ValueError("stop here")),
    )
    base = ["keypoints", "test", "--experiment", str(it.experiment.dir)]
    patch = [
        "--teacher",
        "patch",
        "--example-set",
        set_id,
        "--tracking-run",
        "recording_002:track_01",
        "--model",
        "fake_learner",
    ]
    result = CliRunner().invoke(
        main, base + patch + ["--crop-px", "96", "--decode", "per_point"]
    )
    assert "stop here" in result.output, result.output
    assert seen["settings"] == {"crop_px": 96, "decode": "per_point"}

    seen.clear()
    CliRunner().invoke(main, base + patch)
    assert "settings" not in seen, "nothing typed, nothing sent: the method's defaults"

    result = CliRunner().invoke(
        main,
        base
        + ["--teacher", "detect", "--recording", "recording_002", "--crop-px", "96"],
    )
    assert result.exit_code != 0 and "are for --teacher patch" in result.output


def test_a_test_names_its_gpu_by_the_number_nvidia_smi_shows(
    patch_teacher, monkeypatch, tmp_path
):
    """The model is loaded on this process's own device number; what the app and the
    command print is the number a person knows the GPU by (#283)."""
    from detail.api import keypoint_distill
    from detail.core.dataclasses import ComputeTarget
    from detail.core.registries import KEYPOINT_MODELS
    from tests import gpu_readings

    it, _recording, set_id, seen = patch_teacher
    teacher, _compute = keypoint_distill.resolve_teacher(
        it.experiment,
        example_set=set_id,
        tracking=["recording_002"],
        model_id="fake_learner",
    )
    monkeypatch.setattr(KEYPOINT_MODELS["fake_learner"], "supported_backends", ["cuda"])
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0), gpu_readings.gpu(1))
    gpu_readings.visible_to_pytorch(monkeypatch, 1, 0)  # PyTorch puts GPU 1 first
    details = []
    result = preview.run_teacher_test(
        it.experiment.dir,
        teacher,
        compute=ComputeTarget("cuda", [1], None, None),
        n_frames=4,
        progress=lambda stage, fraction, detail: details.append(detail),
    )
    assert seen["devices"] == ["0"]
    assert result.device == "GPU 1"
    assert any(str(detail).endswith("frames on GPU 1") for detail in details), details


def test_a_test_reports_at_the_cutoff_the_distill_would_teach_at(
    two_teachers, monkeypatch
):
    """Left without ``--cutoff``, ``keypoints test`` counts at the cut-off a distill would
    resolve for the same teachers (``TeacherTest.distill_cutoff``): the method's distill
    default, not its display default, and none where the distill would refuse to pick one
    (a method that sets none, or two teachers whose methods differ)."""
    from click.testing import CliRunner

    from detail.cli import main
    from detail.core.keypoints import ScoreSpec
    from detail.core.registries import KEYPOINT_MODELS

    it, _recording, _other = two_teachers

    def tested(*recordings):
        args = ["keypoints", "test", "--experiment", str(it.experiment.dir)]
        args += ["--teacher", "detect", "--n", "2"]
        for recording_id in recordings:
            args += ["--recording", recording_id]
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, result.output
        return result.output

    assert "cut-off none: " in tested("recording_002"), "fake_kp sets none"
    monkeypatch.setattr(
        KEYPOINT_MODELS["fake_kp"],
        "score_spec",
        ScoreSpec("heatmap peak", 0.0, 1.0, None, distill_cutoff=0.6),
    )
    assert "cut-off 0.6: 0 of " in tested("recording_002"), "scores are 0.5"
    assert "cut-off 0.5: " in tested("recording_003"), "fake_pose's display default"
    for order in (
        ("recording_002", "recording_003"),
        ("recording_003", "recording_002"),
    ):
        assert "cut-off none: " in tested(*order), "0.6 and 0.5: never the first"
