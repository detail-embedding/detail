"""Heads trained once per example set and shared by every stage that uses them (§26 *Keypoint
heads*), through the real detect run, label stage and teacher test.

The backbone is the one stand-in (an external inference call); the head is a one-layer one, so
a training takes a fraction of a second. The recording, its zarrs and the video are real.

**The class behind these tests:** a step that trains as a side effect of loading. Each stage,
worker and recording then trains its own copy, the copies differ in their last digits (a GPU
does not add in a fixed order), and no run can say which one placed its points.
"""

import threading

import numpy as np
import pytest
import yaml

from detail.core.dataclasses import ComputeTarget
from detail.core.examples import ExampleMark
from detail.core.progress import OperationCancelled
from detail.models.keypoint_heads.dinov3_conv_head import DINOv3ConvHead
from detail.pipeline import keypoint_heads
from detail.pipeline import keypoint_preview
from detail.storage import keypoint_heads as store
from detail.storage.keypoint_runs import KeypointDetectRun, read_detect_yaml
from tests.models.test_keypoint_heads import _ColourBackbone, build, small_spec
from tests.pipeline.test_keypoint_dataset import _job, _label
from tests.pipeline.test_keypoint_detect import (  # noqa: F401 — a fixture
    SKELETON,
    _config,
    _run,
    tracked,
)


class _InstalledBackbone(_ColourBackbone):
    def is_installed(self):
        return True

    def readiness(self):
        from detail.core.dataclasses import ModelReadiness

        return ModelReadiness(True, "ok", "", None, None)


@pytest.fixture
def conv_head(tracked, monkeypatch):  # noqa: F811
    """The tracked recording, a two-frame example set, and the registered method itself over
    the colour backbone; ``trainings`` hears every training that runs."""
    pytest.importorskip("torch")
    it, recording = tracked
    proj = it.experiment
    made = proj.create_example_set("dots", SKELETON)
    for i, frame in enumerate((0, 1)):
        proj.add_example_frame(made.id, recording.id, "track_01", "part_001", frame, 0)
        proj.set_example_marks(
            made.id,
            i,
            [
                ExampleMark(target="nose", x=0.2, y=0.2),
                ExampleMark(target="tail", x=0.4, y=0.4),
            ],
        )
    monkeypatch.setattr(DINOv3ConvHead, "head", small_spec(steps=20))
    monkeypatch.setattr(
        DINOv3ConvHead, "_make_backbone", lambda self: _InstalledBackbone()
    )
    trainings = []
    real = DINOv3ConvHead.train

    def train(self, device, progress=None):
        trainings.append(self.examples.id)
        return real(self, device, progress)

    monkeypatch.setattr(DINOv3ConvHead, "train", train)
    return it, recording, made.id, trainings


def _detect(it, recording, set_id, run_id="kd_01", **kwargs):
    config = _config(model_id="dinov3_conv_head", example_set_id=set_id)
    return _run(it, recording, config, run_id=run_id, **kwargs)


def _head_files(it, set_id):
    return sorted(
        p.name for p in store.heads_dir(it.experiment.dir, set_id).glob("*.npz")
    )


def test_two_runs_share_one_training_and_record_it(conv_head):
    it, recording, set_id, trainings = conv_head
    _m, config, run_dir, events = _detect(it, recording, set_id)
    _m, _c, second_dir, _e = _detect(it, recording, set_id, run_id="kd_02")
    assert trainings == [set_id], "the second run found the first one's heads"
    [name] = _head_files(it, set_id)

    meta = read_detect_yaml(run_dir)
    heads = meta["resolved"]["heads"]
    assert heads["file"] == f"examples/{set_id}/heads/{name}"
    assert heads["sha256"].startswith(name.split(".")[1])
    assert (heads["head"], heads["recipe_version"]) == ("linear_for_tests", 1)
    assert (heads["examples"], heads["device"]) == (2, "cpu")
    assert read_detect_yaml(second_dir)["resolved"] == meta["resolved"]
    assert meta["matching"]["version"] == 1, "the whole recipe is on the record too"
    assert str(it.experiment.dir) not in (run_dir / "detect.yaml").read_text(
        encoding="utf-8-sig"
    )

    rows = [
        KeypointDetectRun(recording.dir, r).rows("part_001") for r in ("kd_01", "kd_02")
    ]
    assert len(rows[0]["points"]) == 9 and np.isfinite(rows[0]["points"]).all()
    np.testing.assert_array_equal(rows[0]["points"], rows[1]["points"])

    messages = [e.message for e in events]
    training = [m for m in messages if m.startswith("training the keypoint heads")]
    assert len(set(training)) > 1, "the message moves while the heads train"
    assert messages.index(training[-1]) < messages.index("placing keypoints")
    assert config["decode"] is None and config["side_rule"] is None


def test_an_edited_example_asks_for_other_heads_and_leaves_the_first(conv_head):
    it, recording, set_id, trainings = conv_head
    _detect(it, recording, set_id)
    it.experiment.set_example_marks(
        set_id,
        0,
        [
            ExampleMark(target="nose", x=0.25, y=0.2),
            ExampleMark(target="tail", x=0.4, y=0.4),
        ],
    )
    _detect(it, recording, set_id, run_id="kd_02")
    assert trainings == [set_id, set_id] and len(_head_files(it, set_id)) == 2


def test_the_test_window_the_label_stage_and_a_run_use_the_same_heads(conv_head):
    from detail.api import keypoint_distill

    it, recording, set_id, trainings = conv_head
    cfg, teacher, cutoff, compute = keypoint_distill.plan_keypoint_dataset(
        it.experiment,
        "dots",
        n_frames=2,
        val_split=0.0,
        exclude_audit_s=0.0,
        example_set=set_id,
        tracking=["recording_002"],
        label_compute=ComputeTarget("cpu", None, None, None),
    )
    assert teacher["model_id"] == "dinov3_conv_head", "the default teacher"
    assert cutoff == 0.5, "with its own cut-off, so none had to be given"

    result = keypoint_preview.run_teacher_test(
        it.experiment.dir, teacher, compute=compute, n_frames=2
    )
    assert trainings == [set_id]
    assert len(result.held_out) == 4, "two examples, two points, each held out once"
    again = keypoint_preview.run_teacher_test(
        it.experiment.dir, teacher, compute=compute, n_frames=2
    )
    assert again.held_out == result.held_out

    job = _job(
        it, teacher=teacher, compute=compute, n_frames=cfg.n_frames, score_cutoff=cutoff
    )
    _dir, record, _data, _events = _label(it, job)
    _m, _c, run_dir, _e = _detect(it, recording, set_id)
    assert trainings == [set_id], "one training behind the test, the labels and the run"
    assert (
        record["source"]["resolved"]["heads"]
        == read_detect_yaml(run_dir)["resolved"]["heads"]
    )


def test_the_held_out_check_is_run_once(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    model = build(monkeypatch, spec=small_spec(steps=20))
    first = keypoint_heads.score_held_out(tmp_path, model, "cpu")
    assert len(first) == 9
    monkeypatch.setattr(model, "held_out_rows", lambda *a: pytest.fail("ran again"))
    assert keypoint_heads.score_held_out(tmp_path, model, "cpu") == first


def test_a_stop_while_training_stores_nothing_and_the_next_run_trains(conv_head):
    it, recording, set_id, trainings = conv_head
    stop = threading.Event()
    stop.set()
    _m, _c, run_dir, events = _detect(it, recording, set_id, stop_event=stop)
    assert events[-1].message == "stopped" and _head_files(it, set_id) == []
    assert not (run_dir / "parts").exists() or not any((run_dir / "parts").iterdir())
    _detect(it, recording, set_id, run_id="kd_02")
    assert trainings == [set_id, set_id]
    assert (
        len(KeypointDetectRun(recording.dir, "kd_02").rows("part_001")["points"]) == 9
    )


def test_two_processes_that_want_the_same_heads_train_once(tmp_path, monkeypatch):
    """The lock is what makes it once: the second caller waits, says so, and reads the file."""
    pytest.importorskip("torch")
    started, trained = threading.Event(), []
    release = threading.Event()

    def make():
        model = build(monkeypatch, spec=small_spec(steps=20))
        real = model.train

        def train(device, report=None):
            trained.append(model.examples.id)
            started.set()
            assert release.wait(30)
            return real(device, report)

        model.train = train
        return model

    models, heard, errors = [make(), make()], [], []

    def go(model, report):
        try:
            keypoint_heads.load_method(tmp_path, model, "cpu", report)
        except Exception as exc:  # noqa: BLE001 — re-raised on the test's thread
            errors.append(exc)

    def report(stage, _fraction, _detail):
        heard.append(stage)
        if stage.startswith("waiting for another run"):
            release.set()

    first = threading.Thread(target=go, args=(models[0], None))
    first.start()
    assert started.wait(30)
    second = threading.Thread(target=go, args=(models[1], report))
    second.start()
    for thread in (first, second):
        thread.join(60)
        assert not thread.is_alive()
    assert not errors, errors
    assert trained == ["ex_01"]
    assert set(heard) == {"waiting for another run to train the keypoint heads"}
    assert models[0].resolved() == models[1].resolved()


def test_raising_from_the_report_releases_the_lock(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    model = build(monkeypatch, spec=small_spec(steps=20))

    def stop(stage, _fraction, _detail):
        raise OperationCancelled(stage)

    with pytest.raises(OperationCancelled):
        keypoint_heads.load_method(tmp_path, model, "cpu", stop)
    assert store.find(tmp_path, "ex_01", model.training_key()) is None
    keypoint_heads.load_method(tmp_path, model, "cpu")  # not left locked
    assert model.resolved()["heads"]["examples"] == 3


def test_a_method_that_trains_nothing_is_only_loaded(tmp_path):
    class Plain:
        def load(self, device):
            self.device = device

    model = Plain()
    keypoint_heads.load_method(tmp_path, model, "cpu")
    assert model.device == "cpu" and not any(tmp_path.iterdir())
    assert keypoint_heads.score_held_out(tmp_path, model, "cpu") is None


def test_the_record_survives_yaml(conv_head):
    """What a run records about its heads is plain data: no numpy scalar, no path object."""
    it, recording, set_id, _trainings = conv_head
    _m, _c, run_dir, _e = _detect(it, recording, set_id)
    text = (run_dir / "detect.yaml").read_text(encoding="utf-8-sig")
    assert "!!python" not in text and "\\\\" not in text
    assert yaml.safe_load(text)["resolved"]["heads"]["seconds"] >= 0
