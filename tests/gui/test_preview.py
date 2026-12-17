"""Prompt-test / render-preview dialog logic + the thumbnail grid.

The success path needs a GPU model/data box; here we exercise the parts that run
anywhere — the grid, dialog construction, and validation."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")


class _FakeRecording:
    id = "recording_001"
    name = "Fish tank A"  # pickers show the name (§11); the id is the data


def test_prompt_text_extracts_cue():
    from detail.gui.preview import _prompt_text

    text_prompt = {
        "targets": [{"class_name": "m", "cue_type": "text", "cue": "rodent"}]
    }
    assert _prompt_text(text_prompt) == "rodent"
    assert _prompt_text({"targets": []}) == "?"


def _compact_frames(confidences_per_frame):
    """Compact prompt-test frames carrying the given per-prompt confidences.

    Built through the real ``_CompactFrame``, so the RLE round-trip the dialog depends on
    is exercised rather than stubbed.
    """
    from detail.core.dataclasses import FrameResult, PromptTestResult
    from detail.gui.preview import _CompactFrame

    out = []
    for i, per_prompt in enumerate(confidences_per_frame):
        results = {}
        for label, confidences in per_prompt.items():
            results[label] = FrameResult.from_detections(
                frame_idx=i,
                t_ns=i,
                detections=[_detection(c, box=k) for k, c in enumerate(confidences)],
            )
        out.append(
            _CompactFrame(
                PromptTestResult(
                    part_index=0,
                    frame_idx=i,
                    t_ns=i,
                    frame_image=np.zeros((16, 16, 3), np.uint8),
                    results=results,
                )
            )
        )
    return out


def _detection(confidence, box=0):
    from detail.core.dataclasses import Detection

    mask = np.zeros((16, 16), np.uint8)
    mask[box : box + 3, box : box + 3] = 1
    return Detection(
        mask=mask,
        bbox=(0.1, 0.1, 0.4, 0.4),
        class_name="mouse",
        confidence=confidence,
        object_id=None,
    )


def test_prompt_matrix_builds_a_cell_per_frame_and_prompt(qapp):
    from detail.gui.preview import _PromptMatrix

    frames = _compact_frames(
        [
            {"prompt_0": [0.9, 0.8, 0.2], "prompt_1": []},
            {"prompt_0": [0.7, 0.1], "prompt_1": [0.95]},
        ]
    )
    prompts = [("prompt_0", "mouse"), ("prompt_1", "rat")]
    colors = {"prompt_0": (230, 159, 0), "prompt_1": (86, 180, 233)}
    matrix = _PromptMatrix(frames, prompts, colors, 0.0)
    assert matrix.cell_count() == 4  # 2 frames × 2 prompts
    assert _PromptMatrix([], prompts, colors, 0.0).cell_count() == 0  # no results


def test_prompt_matrix_threshold_changes_the_counts_it_shows(qapp):
    """The whole point of running wide open: the same result re-counts as the threshold
    moves. A matrix that kept the run's own totals would show one answer forever."""
    from detail.gui.preview import _PromptMatrix

    frames = _compact_frames(
        [
            {"prompt_0": [0.9, 0.8, 0.2], "prompt_1": []},
            {"prompt_0": [0.7, 0.1], "prompt_1": [0.95]},
        ]
    )
    prompts = [("prompt_0", "mouse"), ("prompt_1", "rat")]
    colors = {"prompt_0": (230, 159, 0), "prompt_1": (86, 180, 233)}
    matrix = _PromptMatrix(frames, prompts, colors, 0.0)

    assert matrix.counts(0.0) == (6, 6)  # everything the model proposed
    assert matrix.counts(0.5) == (4, 6)  # 0.9, 0.8, 0.7, 0.95
    assert matrix.counts(0.92) == (1, 6)  # only 0.95
    assert matrix.counts(1.0) == (0, 6)

    # The header follows the slider, not the run.
    matrix.set_min_conf(0.5)
    assert "3 total" in matrix._headers["prompt_0"]._label.text()
    matrix.set_min_conf(0.75)
    assert "2 total" in matrix._headers["prompt_0"]._label.text()


def test_the_prompt_grid_redraws_from_the_masks_runs(qapp, monkeypatch):
    """At a threshold of 0 the grid holds every proposal the model found, on up to a hundred
    frames, and redraws them all on the UI thread as the slider moves. Decoded to full-frame
    arrays and blended one at a time, that was about 2 ms a mask (#144); drawn from the runs
    it is one blend a cell. Put the decode back and this fails."""
    from pycocotools import mask as mask_utils

    from detail.core import rle
    from detail.core import visualize
    from detail.gui.preview import _PromptMatrix

    frames = _compact_frames([{"prompt_0": [0.9, 0.8, 0.2]}, {"prompt_0": [0.7]}])
    colors = {"prompt_0": (230, 159, 0)}
    matrix = _PromptMatrix(frames, [("prompt_0", "mouse")], colors, 0.5)
    calls, reached = [], []
    monkeypatch.setattr(mask_utils, "decode", lambda *a: calls.append("decode"))
    monkeypatch.setattr(
        visualize, "_blend_mask_into", lambda *a: calls.append("blend one")
    )
    real = rle.coverage
    monkeypatch.setattr(rle, "coverage", lambda *a: reached.append(1) or real(*a))
    matrix.set_min_conf(0.0)
    assert calls == []
    assert reached, "the grid drew nothing, so the check above proves nothing"


def test_compact_frame_round_trips_masks_through_rle(qapp):
    """Masks are stored encoded so the dialog can hold every proposal; a decode that
    lost the mask would draw an empty overlay and look like "no detections"."""
    from detail.core.utils import decode_mask
    from detail.core.visualize import draw_encoded_detections
    from detail.gui.preview import _CompactFrame  # noqa: F401  (built via helper)

    frame = _compact_frames([{"prompt_0": [0.9]}])[0]
    columns = frame.columns("prompt_0", 0.0)
    (confidence,) = columns["confidence"]
    assert confidence == pytest.approx(0.9)  # FrameResult rows are float32 (§5)
    (encoded,) = columns["mask_rle"]
    assert decode_mask(encoded, (16, 16)).sum() > 0  # the mask survived the round trip
    # And the grid's drawer reaches it: the overlay is not the bare frame.
    drawn = draw_encoded_detections(frame.frame_image, columns, (230, 159, 0))
    assert not np.array_equal(drawn, frame.frame_image)


def test_prompt_test_dialog(qapp):
    from detail.core.dataclasses import ComputeTarget
    from detail.gui.preview import PromptTestDialog

    dlg = PromptTestDialog(
        [_FakeRecording()],
        model_id="sam3",
        prompt_text="mouse\nrodent",
        compute=ComputeTarget("cpu", None, None, None),
    )
    assert dlg._recording.count() == 1
    assert len(dlg._prompt_list()) == 2  # two candidate prompts
    assert dlg._validate() is None
    dlg._prompts.setPlainText("   \n  ")  # blank → invalid
    assert dlg._validate() is not None


def test_prompt_test_dialog_closed_set(qapp):
    from PyQt6.QtCore import Qt

    from detail.core.dataclasses import ComputeTarget
    from detail.gui.preview import PromptTestDialog

    dlg = PromptTestDialog(
        [_FakeRecording()],
        model_id="model_001",
        prompt_text="",
        compute=ComputeTarget("cpu", None, None, None),
        closed_set=True,
        classes=["mouse", "cage"],
    )
    assert dlg._recording.count() == 1
    assert dlg._class_list.count() == 2  # a checkable item per trained class
    assert dlg._checked_classes() == ["mouse", "cage"]  # all checked by default
    assert dlg._validate() is None  # no prompt required in closed-set mode
    for i in range(dlg._class_list.count()):  # uncheck all → nothing to preview
        dlg._class_list.item(i).setCheckState(Qt.CheckState.Unchecked)
    assert dlg._validate() is not None


# --- one model per window, freed when it closes (models/session.py, #139) ------------- #
class _WindowModel:
    """What the window's tests need to see of the model: how often it loaded, whether it
    is still alive, and a gate ``predict`` can be held at or made to fail on."""

    def __init__(self):
        import threading

        self.loads = []  # a weak reference per load
        self.inside = threading.Event()  # set when a predict is in flight
        self.gate = None  # an Event predict waits on, when set
        self.fail = False


@pytest.fixture
def window_model(monkeypatch):
    """A fake pretrained detector registered as ``window_model``, reporting to a
    ``_WindowModel``. It references itself, so only a collection frees it, as the weights
    of a real model can be after a load (``tests/models/test_session.py``): letting go of
    it frees nothing by itself, which is the half of #139 the app's collector owns."""
    import weakref

    from detail.core.dataclasses import (
        Detection,
        FrameResult,
        ModelReadiness,
        TextCue,
    )
    from detail.core.protocols import DetectionModel
    from detail.core.registries import MODELS
    from tests.waits import WORKER_TIMEOUT_MS

    seen = _WindowModel()

    class _Model(DetectionModel):
        model_id = "window_model"
        supported_cue_types = [TextCue]
        supported_backends = ["cpu"]

        def readiness(self):
            return ModelReadiness(
                ready=True, reason="ok", message="", action_url=None, repo_id=None
            )

        def load(self, device):
            self.me = self
            seen.loads.append(weakref.ref(self))

        def predict(self, frame, prompt):
            seen.inside.set()
            if seen.gate is not None:
                assert seen.gate.wait(WORKER_TIMEOUT_MS / 1000)
            if seen.fail:
                raise RuntimeError("CUDA out of memory")
            h, w = frame.shape[:2]
            mask = np.zeros((h, w), dtype=bool)
            mask[: h // 2, : w // 2] = True
            return FrameResult.from_detections(
                0, 0, [Detection(mask, (0.1, 0.1, 0.5, 0.5), "mouse", 0.9, None)]
            )

        def predict_batch(self, frames, prompts):
            return [self.predict(f, p) for f, p in zip(frames, prompts)]

    monkeypatch.setitem(MODELS, "window_model", _Model)
    return seen


def _window(tmp_path):
    """The prompt-test window on a real one-recording experiment, on ``window_model``."""
    from detail.api.experiment import Experiment
    from detail.core.dataclasses import ComputeTarget
    from detail.gui.preview import PromptTestDialog
    from tests.experiments import write_video

    recording = Experiment.create("proj", tmp_path).create_recording("recording_001")
    recording.add_video_part(write_video(tmp_path / "clip.mp4", n_frames=8))
    dialog = PromptTestDialog(
        [recording],
        model_id="window_model",
        prompt_text="mouse",
        compute=ComputeTarget("cpu", None, None, None),
    )
    dialog._n.setValue(2)
    return dialog


def _run_a_test(qapp, dialog):
    from tests.waits import until

    dialog._start()
    until(qapp, dialog._run_btn.isEnabled, "the prompt test")


@pytest.fixture
def collections(monkeypatch):
    """Every collection the app runs for a dropped model, as ``True`` when it ran on the
    UI thread. Starts with no drop left over from an earlier test."""
    import threading

    from detail.gui import ui_thread_gc
    from detail.models import session as model_session

    model_session.take_dropped()
    ran = []
    real = ui_thread_gc.collect_now

    def collect_now():
        ran.append(threading.current_thread() is threading.main_thread())
        return real()

    monkeypatch.setattr(ui_thread_gc, "collect_now", collect_now)
    return ran


def test_a_second_test_in_the_window_does_not_load_the_model_again(
    qapp, tmp_path, window_model
):
    """The reported bug, through the door the app uses: **Run prompt test** twice in one
    window loaded SAM 3 twice, 8 GB at the peak each time (#139).
    ``tests/models/test_session.py`` has the class."""
    dialog = _window(tmp_path)
    assert dialog._running_text() == "Loading the model, then running…"
    _run_a_test(qapp, dialog)
    assert dialog._matrix.cell_count() == 2  # the test ran: 2 frames × 1 prompt
    assert dialog._running_text() == "Running…"  # nothing left to load
    dialog._prompts.setPlainText("black mouse")
    _run_a_test(qapp, dialog)
    _run_a_test(qapp, dialog)
    assert len(window_model.loads) == 1
    assert window_model.loads[0]() is not None  # kept while the window is open
    dialog.done(0)


def test_closing_the_window_frees_the_model_on_the_ui_thread(
    qapp, tmp_path, window_model, collections
):
    """Letting go of the model does not reliably free it, and never hands its memory back:
    this app's collector runs on the UI thread on a schedule, and nothing emptied torch's
    cache. Measured on SAM 3: 5.12 GB still reserved 15 s after the window closed."""
    from tests.waits import until

    dialog = _window(tmp_path)
    _run_a_test(qapp, dialog)
    qapp.processEvents()
    assert collections == []  # a test that worked dropped nothing: the model is kept
    dialog.done(0)
    until(qapp, lambda: window_model.loads[0]() is None, "freeing the model")
    assert collections == [True]


def test_a_window_closed_mid_test_frees_the_model_when_the_test_ends(
    qapp, tmp_path, window_model, collections
):
    """Closing does not wait for the test in flight, and the model that test is using is
    still freed, by the UI thread, once the test has let go of it."""
    import threading

    from PyQt6.QtTest import QTest

    from tests.waits import WORKER_TIMEOUT_MS, finished, until

    window_model.gate = threading.Event()
    dialog = _window(tmp_path)
    dialog._start()
    assert window_model.inside.wait(WORKER_TIMEOUT_MS / 1000)
    dialog.done(0)  # returns with the test still inside predict
    QTest.qWait(
        600
    )  # longer than a collector tick: nothing may be freed under the test
    assert window_model.loads[0]() is not None
    assert collections == []
    window_model.gate.set()
    finished(dialog._worker, "the prompt test's worker")
    until(qapp, lambda: window_model.loads[0]() is None, "freeing the model")
    assert collections == [True]


def test_a_failed_test_frees_the_model_and_the_next_loads_again(
    qapp, tmp_path, window_model, collections, monkeypatch
):
    from detail.gui import preview
    from tests.waits import until

    shown = []
    monkeypatch.setattr(
        preview.QMessageBox, "critical", lambda *args: shown.append(args[-1])
    )
    window_model.fail = True
    dialog = _window(tmp_path)
    _run_a_test(qapp, dialog)
    assert shown == ["RuntimeError: CUDA out of memory"]
    # Not left on the GPU beside the retry's.
    until(qapp, lambda: window_model.loads[0]() is None, "freeing the failed model")
    assert collections == [True]
    window_model.fail = False
    _run_a_test(qapp, dialog)
    assert len(window_model.loads) == 2
    assert dialog._matrix.cell_count() == 2
    dialog.done(0)
