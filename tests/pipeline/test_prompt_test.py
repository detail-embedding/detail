"""Tests for the prompt-test pipeline (Section 8).

Uses a mocked DetectionModel so no GPU / network is involved. Verifies sampling,
per-prompt result shape, save layout, and reproducibility under a seed.

**A class guarded here: a result identified by its position or by half its key (#26).** A
sample that does not decode is skipped, so the results are shorter than the samples and cannot
be paired with them by position; and ``frame_idx`` is local to its video part, so two parts'
frame 7 are different pictures. The overlay JPGs were named by ``frame_idx`` alone and the
second part's overwrote the first's. Each result carries ``part_index``, ``test.json``'s
``frame_results`` name it, and the overlays are named by both
(``test_two_parts_frame_with_the_same_number_keep_their_own_overlays``).
"""

import contextlib
import gc
import json
import weakref
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from detail.configs.display import KEEP_ALL_PROPOSALS
from detail.core.dataclasses import (
    ComputeTarget,
    Detection,
    FrameResult,
    ModelReadiness,
    Prompt,
    PromptTarget,
    PromptTestJob,
    TextCue,
)
from detail.core.protocols import DetectionModel
from detail.core.registries import (
    MODELS,
    TRAINED_LOADERS,
    register_model,
    register_trained_loader,
)
from detail.models.session import ModelSession
from detail.pipeline.prompt_test import _sample_frames, run_prompt_test
from detail.storage import models as models_store
from detail.storage import recording as recording_store
from tests import gpu_memory
from tests.experiments import build_recording_dir

H, W = 24, 32


class _FakeDetector(DetectionModel):
    model_id = "fake_pt_detector"
    supported_cue_types = [TextCue]
    supported_backends = ["cpu"]
    last_set_conf_threshold: float | None = None

    def load(self, device):
        pass

    def is_ready(self):
        return True

    def set_conf_threshold(self, threshold):
        type(self).last_set_conf_threshold = threshold

    def predict(self, frame, prompt):
        # one detection per call, with a small bbox in the upper-left and a mask
        # the size of the frame (so the overlay code has something to draw)
        h, w = frame.shape[:2]
        mask = np.zeros((h, w), dtype=bool)
        mask[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = True
        return FrameResult.from_detections(
            0, 0, [Detection(mask, (0.1, 0.1, 0.3, 0.3), "mouse", 0.9, None)]
        )

    def predict_batch(self, frames, prompts):
        return [self.predict(f, p) for f, p in zip(frames, prompts)]


@contextlib.contextmanager
def _registered_fake():
    register_model("fake_pt_detector")(_FakeDetector)
    try:
        yield
    finally:
        MODELS.pop("fake_pt_detector", None)


class _FakeClosedSet(_FakeDetector):
    """Trained (closed-set) model: no cues; one predict returns every class."""

    supported_cue_types = []

    def __init__(self, weights_path=None, classes=None, *, negative_class_ids=()):
        self._classes = list(classes or [])

    @property
    def classes(self):
        return list(self._classes)

    def readiness(self):
        return ModelReadiness(
            ready=True, reason="ok", message="", action_url=None, repo_id=None
        )

    def predict(self, frame, prompt):
        h, w = frame.shape[:2]
        mask = np.zeros((h, w), dtype=bool)
        mask[: h // 2, : w // 2] = True
        return FrameResult.from_detections(
            0,
            0,
            [
                Detection(mask, (0.1, 0.1, 0.3, 0.3), "mouse", 0.9, None),
                Detection(mask, (0.4, 0.4, 0.6, 0.6), "cage", 0.8, None),
            ],
        )

    def predict_batch(self, frames, prompts):
        return [self.predict(f, p) for f, p in zip(frames, prompts)]


@contextlib.contextmanager
def _registered_closed_set_loader():
    register_trained_loader("fake_closed")(_FakeClosedSet)
    try:
        yield
    finally:
        TRAINED_LOADERS.pop("fake_closed", None)


def _write_trained_model(experiment_root, classes=("mouse", "cage")):
    mdir = models_store.model_dir(experiment_root, "model_001")
    mdir.mkdir(parents=True, exist_ok=True)
    models_store.write_model_yaml(
        mdir,
        {
            "id": "model_001",
            "name": "m",
            "status": "complete",
            "model_family": "fake_closed",
            "classes": [{"id": i, "name": n} for i, n in enumerate(classes)],
            "weights": {"best": "best.pt", "last": None},
        },
    )


def _write_video(path, n_frames):
    path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (W, H))
    assert vw.isOpened()
    for i in range(n_frames):
        vw.write(np.full((H, W, 3), (i * 17) % 256, dtype=np.uint8))
    vw.release()


def _count_frames(path):
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    return n


def _seed_recording(recording_dir, *, n_parts=1, n_frames=8):
    """Drop n_parts video files into recording_dir with synthetic timestamps."""
    files = []
    cumulative = 0
    for i in range(n_parts):
        part_name = f"part_{i + 1:03d}"
        _write_video(recording_dir / "video" / f"{part_name}.mp4", n_frames)
        actual_n = _count_frames(recording_dir / "video" / f"{part_name}.mp4")
        ts_rel = f"video/timestamps/generated/{part_name}.csv"
        recording_store.write_timestamps_csv(
            recording_dir / ts_rel,
            np.arange(cumulative, cumulative + actual_n, dtype=np.int64) * 1000,
        )
        cumulative += actual_n
        files.append(
            {
                "index": i,
                "id": part_name,
                "file": f"video/{part_name}.mp4",
                "timestamps": {
                    "generated": ts_rel,
                    "user": None,
                    "active": "generated",
                },
            }
        )
    data = recording_store.read_recording(recording_dir)
    data["video"] = {"storage": "default", "files": files}
    recording_store.write_recording(recording_dir, data)
    return cumulative  # total frames in recording


def _job(prompts, *, n=2):
    return PromptTestJob(
        recording_id="recording_001",
        model_id="fake_pt_detector",
        prompts=prompts,
        n_sample_frames=n,
        compute=ComputeTarget("cpu", None, None, None),
    )


def _one_prompt():
    return Prompt(targets=[PromptTarget("mouse", TextCue("mouse"))])


# --- _sample_frames --------------------------------------------------------- #
def test_sample_frames_returns_requested_count():
    samples = _sample_frames([10, 10, 10], 5, seed=0)
    assert len(samples) == 5


def test_sample_frames_no_duplicates_within_part():
    samples = _sample_frames([10, 10, 10], 15, seed=0)
    assert len(set(samples)) == 15  # unique (part, frame) pairs


def test_sample_frames_seed_is_deterministic():
    a = _sample_frames([10, 10, 10], 5, seed=42)
    b = _sample_frames([10, 10, 10], 5, seed=42)
    assert a == b


def test_sample_frames_raises_when_n_exceeds_total():
    with pytest.raises(ValueError, match="exceeds total"):
        _sample_frames([5], 10, seed=0)


def test_sample_frames_spreads_across_parts():
    samples = _sample_frames([4, 4, 4], 9, seed=0)
    parts_hit = {p for p, _ in samples}
    assert parts_hit == {0, 1, 2}


# --- end-to-end (mocked model) --------------------------------------------- #
def test_returns_one_result_per_sampled_frame(recording_dir):
    _seed_recording(recording_dir, n_frames=8)
    with _registered_fake():
        results = run_prompt_test(
            recording_dir, _job([_one_prompt(), _one_prompt()], n=3), seed=0
        )
    assert len(results) == 3
    for r in results:
        assert set(r.results) == {"prompt_0", "prompt_1"}
        assert r.frame_image.shape == (H, W, 3)
        # each prompt produces a FrameResult with one Detection (per the fake)
        assert len(r.results["prompt_0"].detections()) == 1
        assert r.results["prompt_0"].frame_idx == r.frame_idx
        assert r.results["prompt_0"].t_ns == r.t_ns


def test_per_prompt_labels_are_sequential(recording_dir):
    _seed_recording(recording_dir, n_frames=4)
    prompts = [_one_prompt(), _one_prompt(), _one_prompt()]
    with _registered_fake():
        results = run_prompt_test(recording_dir, _job(prompts, n=2), seed=0)
    assert list(results[0].results) == ["prompt_0", "prompt_1", "prompt_2"]


def test_prompt_test_runs_the_model_wide_open(recording_dir):
    """SAM3 drops proposals inside its own processor before returning them, so a
    threshold pushed in here would destroy the low-confidence rows the display slider
    exists to show. The preview must ask for everything."""
    _seed_recording(recording_dir, n_frames=4)
    _FakeDetector.last_set_conf_threshold = None
    with _registered_fake():
        run_prompt_test(recording_dir, _job([_one_prompt()], n=2), seed=0)
    assert _FakeDetector.last_set_conf_threshold == KEEP_ALL_PROPOSALS


def test_results_keep_every_proposal_for_the_caller_to_filter(recording_dir):
    """Nothing is dropped on the way out: every detection comes back with its own
    confidence, and choosing a threshold is the reader's job."""
    _seed_recording(recording_dir, n_frames=4)
    with _registered_fake():
        results = run_prompt_test(recording_dir, _job([_one_prompt()], n=2), seed=0)
    for r in results:
        dets = r.results["prompt_0"].detections()
        assert dets  # the fake returns one detection at 0.9
        assert all(
            d.confidence == pytest.approx(0.9) for d in dets
        )  # float32 rows (§5)
        # The filtering a view does is a plain comparison over what came back.
        assert [d for d in dets if d.confidence >= 0.99] == []


def test_on_result_streams_and_stops_accumulating(recording_dir):
    """The memory guard: a caller that takes results one at a time gets them all, and
    the returned list stays empty so full-resolution masks are not held for every
    sampled frame at once."""
    _seed_recording(recording_dir, n_frames=6)
    seen = []
    with _registered_fake():
        returned = run_prompt_test(
            recording_dir,
            _job([_one_prompt()], n=3),
            seed=0,
            on_result=seen.append,
        )
    assert len(seen) == 3
    assert returned == []
    assert all(r.results["prompt_0"].detections() for r in seen)


def test_on_result_with_save_as_is_refused(recording_dir):
    _seed_recording(recording_dir, n_frames=4)
    with _registered_fake():
        with pytest.raises(ValueError, match="one or the other"):
            run_prompt_test(
                recording_dir,
                _job([_one_prompt()], n=2),
                save_as="x",
                on_result=lambda _r: None,
            )


def test_no_video_parts_raises(recording_dir):
    # The conftest fixture pre-populates one video file entry — clear it so the
    # "no video parts" path is reached.
    data = recording_store.read_recording(recording_dir)
    data["video"] = {"storage": "default", "files": []}
    recording_store.write_recording(recording_dir, data)
    with _registered_fake():
        with pytest.raises(ValueError, match="no video parts"):
            run_prompt_test(recording_dir, _job([_one_prompt()], n=1))


def test_unknown_model_id_raises(recording_dir):
    _seed_recording(recording_dir, n_frames=4)
    job = _job([_one_prompt()], n=1)
    job.model_id = "no_such_model"
    with pytest.raises(ValueError, match="unknown model"):
        run_prompt_test(recording_dir, job)


# --- closed-set (trained model) preview (#16) ------------------------------- #
def test_closed_set_splits_one_prediction_into_per_class_columns(recording_dir):
    _seed_recording(recording_dir, n_frames=6)
    experiment_root = recording_dir.parents[1]
    with _registered_closed_set_loader():
        _write_trained_model(experiment_root)
        job = PromptTestJob(
            recording_id="recording_001",
            model_id="model_001",  # resolves to the trained loader, not MODELS
            prompts=[
                Prompt(targets=[PromptTarget("mouse", TextCue("mouse"))]),
                Prompt(targets=[PromptTarget("cage", TextCue("cage"))]),
            ],
            n_sample_frames=2,
            compute=ComputeTarget("cpu", None, None, None),
        )
        results = run_prompt_test(recording_dir, job)
    assert results
    for r in results:  # each column filtered to its own class
        assert set(r.results) == {"prompt_0", "prompt_1"}
        assert [d.class_name for d in r.results["prompt_0"].detections()] == ["mouse"]
        assert [d.class_name for d in r.results["prompt_1"].detections()] == ["cage"]


def test_closed_set_save_writes_class_columns(recording_dir):
    _seed_recording(recording_dir, n_frames=6)
    with _registered_closed_set_loader():
        _write_trained_model(recording_dir.parents[1])
        job = PromptTestJob(
            recording_id="recording_001",
            model_id="model_001",
            prompts=[
                Prompt(targets=[PromptTarget("mouse", TextCue("mouse"))]),
                Prompt(targets=[PromptTarget("cage", TextCue("cage"))]),
            ],
            n_sample_frames=2,
            compute=ComputeTarget("cpu", None, None, None),
        )
        run_prompt_test(recording_dir, job, save_as="td01")
    out = recording_dir / "detections" / "prompt_tests" / "td01"
    meta = json.loads((out / "test.json").read_text(encoding="utf-8-sig"))
    # the grid header renders each column via its prompt's class_name.
    names = [p["prompt"]["targets"][0]["class_name"] for p in meta["prompts"]]
    assert names == ["mouse", "cage"]
    assert list((out / "frames").glob("*.jpg"))  # an overlay per (frame, column)


# --- save_as: test.json + overlay JPGs -------------------------------------- #
def test_save_writes_test_json_and_overlay_jpgs(recording_dir):
    _seed_recording(recording_dir, n_frames=8)
    with _registered_fake():
        results = run_prompt_test(
            recording_dir,
            _job([_one_prompt(), _one_prompt()], n=3),
            save_as="test_01",
            seed=0,
        )
    out = recording_dir / "detections" / "prompt_tests" / "test_01"
    assert (out / "test.json").is_file()
    test_json = json.loads((out / "test.json").read_text(encoding="utf-8-sig"))
    assert test_json["model_id"] == "fake_pt_detector"
    assert test_json["n_sample_frames"] == 3
    assert len(test_json["sampled_frames"]) == 3
    assert [p["label"] for p in test_json["prompts"]] == ["prompt_0", "prompt_1"]
    # color mapping per prompt, drawn from the Okabe-Ito palette
    assert set(test_json["prompt_colors"]) == {"prompt_0", "prompt_1"}
    for rgb in test_json["prompt_colors"].values():
        assert len(rgb) == 3 and all(0 <= c <= 255 for c in rgb)
    # different prompts get different colors (palette has > 1 entry; seeded)
    assert (
        test_json["prompt_colors"]["prompt_0"] != test_json["prompt_colors"]["prompt_1"]
    )

    # one JPG per (sample frame, prompt) pair
    frames_dir = out / "frames"
    jpgs = sorted(frames_dir.glob("*.jpg"))
    assert len(jpgs) == len(results) * 2
    # each JPG is readable and matches the source frame resolution
    img = cv2.imread(str(jpgs[0]))
    assert img is not None
    assert img.shape == (H, W, 3)


def test_save_omitted_by_default_no_disk_artifacts(recording_dir):
    _seed_recording(recording_dir, n_frames=4)
    with _registered_fake():
        run_prompt_test(recording_dir, _job([_one_prompt()], n=2), seed=0)
    assert not (recording_dir / "detections" / "prompt_tests").exists()


def test_does_not_register_in_recording_yaml(recording_dir):
    _seed_recording(recording_dir, n_frames=4)
    with _registered_fake():
        run_prompt_test(
            recording_dir, _job([_one_prompt()], n=2), save_as="test_01", seed=0
        )
    data = yaml.safe_load(
        (recording_dir / "recording.yaml").read_text(encoding="utf-8-sig")
    )
    assert "prompt_test_runs" not in data
    assert "detection_runs" not in data


def test_two_parts_frame_with_the_same_number_keep_their_own_overlays(
    recording_dir, monkeypatch
):
    """A recording with two parts samples part 0's frame k and part 1's frame k. Each
    keeps its own overlay JPG, and every result in ``test.json`` names its part (#26).
    Before the fix the JPG was named by the part-local frame number alone, so part 1's
    overlay overwrote part 0's; and ``frame_results`` (decoded only) could not be paired
    with ``sampled_frames`` (every request) once one sample failed to decode."""
    from detail.pipeline import prompt_test

    total = _seed_recording(recording_dir, n_parts=2, n_frames=8)
    real_read = prompt_test.read_frame_at
    part_1 = recording_dir / "video" / "part_002.mp4"

    def _part_1_frame_3_fails(path, frame_idx, *a, **k):
        if Path(path) == part_1 and frame_idx == 3:
            return None
        return real_read(path, frame_idx, *a, **k)

    monkeypatch.setattr(prompt_test, "read_frame_at", _part_1_frame_3_fails)
    with _registered_fake():
        results = run_prompt_test(
            recording_dir, _job([_one_prompt()], n=total), save_as="t", seed=0
        )
    assert len(results) == total - 1
    out = recording_dir / "detections" / "prompt_tests" / "t"
    assert len(list((out / "frames").glob("*.jpg"))) == total - 1
    test_json = json.loads((out / "test.json").read_text(encoding="utf-8-sig"))
    decoded = [(r["part_index"], r["frame_idx"]) for r in test_json["frame_results"]]
    assert len(set(decoded)) == total - 1
    assert (1, 3) not in decoded
    assert {p for p, _ in decoded} == {0, 1}
    assert [(r.part_index, r.frame_idx) for r in results] == decoded


# --- one load for several tests (models/session.py, #139) -------------------------- #
class _CountingDetector(_FakeDetector):
    """Records every load, and references itself so that only a collection frees it, as
    the weights of a real model can be after a load (``tests/models/test_session.py``).
    """

    supported_backends = ["cpu", "cuda"]
    VARIANTS = {"small": "s.pt", "large": "l.pt"}
    DEFAULT_VARIANT = "small"
    loads: list = []  # (weak reference, device, variant) per load

    def load(self, device):
        self.me = self
        type(self).loads.append((weakref.ref(self), device, self.variant))


@contextlib.contextmanager
def _registered_counting():
    """``_CountingDetector`` as ``fake_pt_detector``, with the collector on as in a script
    (a GUI test earlier in this worker's session turns it off for good)."""
    _CountingDetector.loads = []
    register_model("fake_pt_detector")(_CountingDetector)
    was_enabled = gc.isenabled()
    gc.enable()
    try:
        yield _CountingDetector.loads
    finally:
        MODELS.pop("fake_pt_detector", None)
        if not was_enabled:
            gc.disable()


def test_a_session_loads_the_model_once_for_several_tests(recording_dir):
    """The reported bug: the second prompt test loaded SAM 3 again, 8 GB at the peak for
    six frames."""
    _seed_recording(recording_dir, n_frames=8)
    with _registered_counting() as loads, ModelSession() as session:
        for seed in range(3):
            results = run_prompt_test(
                recording_dir, _job([_one_prompt()], n=2), seed=seed, session=session
            )
            assert len(results) == 2
        assert len(loads) == 1
        assert loads[0][0]() is not None  # still loaded: the session is open


def test_closing_the_session_frees_the_model(recording_dir):
    _seed_recording(recording_dir, n_frames=8)
    with _registered_counting() as loads:
        with ModelSession() as session:
            run_prompt_test(recording_dir, _job([_one_prompt()], n=2), session=session)
        assert [ref() for ref, _device, _variant in loads] == [None]


def test_without_a_session_each_test_loads_its_model_and_frees_it(recording_dir):
    """A caller who asked for nothing to be kept gets nothing kept: the model is gone
    when the call returns, not whenever the collector next runs."""
    _seed_recording(recording_dir, n_frames=8)
    with _registered_counting() as loads:
        run_prompt_test(recording_dir, _job([_one_prompt()], n=2), seed=0)
        assert [ref() for ref, _device, _variant in loads] == [None]
        run_prompt_test(recording_dir, _job([_one_prompt()], n=2), seed=1)
        assert [ref() for ref, _device, _variant in loads] == [None, None]


def test_a_session_loads_again_for_another_device(recording_dir):
    _seed_recording(recording_dir, n_frames=8)
    on_cpu = _job([_one_prompt()], n=2)
    on_gpu = PromptTestJob(
        recording_id="recording_001",
        model_id="fake_pt_detector",
        prompts=[_one_prompt()],
        n_sample_frames=2,
        compute=ComputeTarget("cuda", [1], None, None),
    )
    with _registered_counting() as loads, ModelSession() as session:
        run_prompt_test(recording_dir, on_cpu, session=session)
        run_prompt_test(recording_dir, on_gpu, session=session)
        assert [device for _ref, device, _variant in loads] == ["cpu", "1"]
        assert loads[0][0]() is None  # the first was freed, not kept beside the second


def test_a_session_loads_again_for_another_variant(recording_dir):
    _seed_recording(recording_dir, n_frames=8)

    def job(variant):
        return PromptTestJob(
            recording_id="recording_001",
            model_id="fake_pt_detector",
            prompts=[_one_prompt()],
            n_sample_frames=2,
            compute=ComputeTarget("cpu", None, None, None),
            model_variant=variant,
        )

    with _registered_counting() as loads, ModelSession() as session:
        run_prompt_test(recording_dir, job("small"), session=session)
        run_prompt_test(recording_dir, job("small"), session=session)
        run_prompt_test(recording_dir, job("large"), session=session)
        assert [variant for _ref, _device, variant in loads] == ["small", "large"]


def test_a_session_serves_every_recording_of_the_experiment(experiment_dir):
    """The window's recording picker: another recording is not another model."""
    first = build_recording_dir(experiment_dir)
    second = first.parent / "recording_002"
    (second / "video" / "timestamps" / "generated").mkdir(parents=True)
    recording_store.write_recording(
        second, {**recording_store.read_recording(first), "id": "recording_002"}
    )
    _seed_recording(first, n_frames=8)
    _seed_recording(second, n_frames=8)
    with _registered_counting() as loads, ModelSession() as session:
        run_prompt_test(first, _job([_one_prompt()], n=2), session=session)
        run_prompt_test(second, _job([_one_prompt()], n=2), session=session)
        assert len(loads) == 1


def test_a_test_that_fails_leaves_the_session_empty(recording_dir, monkeypatch):
    _seed_recording(recording_dir, n_frames=8)
    with _registered_counting() as loads, ModelSession() as session:
        monkeypatch.setattr(
            _CountingDetector,
            "predict",
            lambda self, frame, prompt: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        with pytest.raises(RuntimeError, match="boom"):
            run_prompt_test(recording_dir, _job([_one_prompt()], n=2), session=session)
        assert not session.loaded
        monkeypatch.undo()
        run_prompt_test(recording_dir, _job([_one_prompt()], n=2), session=session)
        assert len(loads) == 2


# --- out of GPU memory (§6 *Interactive tools*; tests/core/test_gpu_memory.py) --------- #
def _on_the_tools_gpu(prompts):
    """A prompt test of the stand-in that runs on cuda, told to use the tool's GPU by
    the number ``nvidia-smi`` shows."""
    return PromptTestJob(
        recording_id="recording_001",
        model_id=gpu_memory.DETECTION_MODEL_ID,
        prompts=prompts,
        n_sample_frames=2,
        compute=ComputeTarget("cuda", [gpu_memory.TOOL_GPU], None, None),
    )


@pytest.mark.parametrize("at", gpu_memory.RUNS_OUT_AT)
@pytest.mark.parametrize("kept", [False, True], ids=["own session", "a kept session"])
def test_a_prompt_test_that_runs_out_of_gpu_memory_raises_the_one_error_with_the_gpu(
    tmp_path, monkeypatch, at, kept
):
    """The model's own error is PyTorch's, and its text names PyTorch's number for the
    GPU. What leaves ``run_prompt_test`` is ``GpuMemoryError`` with the number
    ``nvidia-smi`` shows, whether the weights or a frame ran out, and with or without
    a session kept by the caller (the app's window keeps one)."""
    from detail.core.errors import GpuMemoryError

    gpu_memory.two_numberings(monkeypatch, tmp_path)
    loaded_on = gpu_memory.detection_model(monkeypatch, at)
    recording_dir = build_recording_dir(tmp_path)
    _seed_recording(recording_dir, n_frames=6)
    session = ModelSession() if kept else None
    with pytest.raises(GpuMemoryError) as raised:
        run_prompt_test(
            recording_dir, _on_the_tools_gpu([_one_prompt()]), session=session
        )
    assert raised.value.gpu_index == gpu_memory.TOOL_GPU
    assert loaded_on == [str(gpu_memory.PYTORCHS_NUMBER)]
    assert str(raised.value) == str(gpu_memory.out_of_memory())
    if session is not None:
        assert not session.loaded  # a failed run leaves nothing on the GPU
        session.close()


def test_a_prompt_test_that_fails_another_way_raises_what_it_raised(
    tmp_path, monkeypatch
):
    """Only the library's own out-of-memory class is turned into the one error. A model
    that fails with the same words under another type fails as it did before."""
    gpu_memory.two_numberings(monkeypatch, tmp_path)
    gpu_memory.detection_model(
        monkeypatch, "predict", error=lambda: RuntimeError("CUDA out of memory.")
    )
    recording_dir = build_recording_dir(tmp_path)
    _seed_recording(recording_dir, n_frames=6)
    with pytest.raises(RuntimeError) as raised:
        run_prompt_test(recording_dir, _on_the_tools_gpu([_one_prompt()]))
    assert type(raised.value) is RuntimeError
