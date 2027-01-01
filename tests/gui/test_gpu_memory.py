"""The window an interactive tool opens when its model runs out of GPU memory
(``gui/gpu_memory.py``; ``DESIGN_PLAN.md`` §6 *Interactive tools, and running out of GPU
memory*; §15, the table **In the app**).

The prompt test, Quick segment and the keypoint test run a model in the app's own
process, beside whatever the queue runs. When that model does not fit, the window names
the run of the queue that is on the GPU and offers **Pause queue**, a list of
the other GPUs with **Run again**, and **Close**.

**The classes these hold.**

- *A failure recognised by the words of its message* (``tests/core/test_gpu_memory.py``
  has the write-up). Each tool's window is handed the tool's error itself and tells it by
  its type. The stand-in models here raise PyTorch's own out-of-memory error, worded
  with PyTorch's number for the GPU, on a computer whose two numberings differ: a window
  that named the GPU of the text, or opened for an error that only says the words, fails.
- *A request sent inside a click.* Which run is on the GPU is a read of the queue's
  file, the GPUs are asked of the driver, and **Pause queue** is a request the queue's
  scheduler answers. Each is spied at its point of use and must run on another thread.
- *A capability that reached one tool of three.* The window is opened by each tool
  through the way a user reaches that tool, and each runs again on the GPU chosen.

No test starts a scheduler, and CI has no GPU: the failure, the computer's GPUs and the
queue's run are ``tests/gpu_memory.py``'s stand-ins.

The pictures are written to ``DETAIL_QUEUE_RENDER_DIR`` when it is set, for the change's
author to read (``gui-surface-change``).
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QComboBox  # noqa: E402
from PyQt6.QtWidgets import QDialog  # noqa: E402
from PyQt6.QtWidgets import QLabel  # noqa: E402
from PyQt6.QtWidgets import QPushButton  # noqa: E402

from detail.api import tools as api_tools  # noqa: E402
from detail.api.queue import Queue  # noqa: E402
from detail.configs.compute import ComputeChoice  # noqa: E402
from detail.core import gpu_state  # noqa: E402
from detail.core import gpus  # noqa: E402
from detail.core.dataclasses import ComputeTarget  # noqa: E402
from detail.core.errors import GpuMemoryError  # noqa: E402
from detail.core.errors import QueueRefusedError  # noqa: E402
from detail.core.gpu_state import GpuReading  # noqa: E402
from detail.core.gpu_state import GpuReadingState  # noqa: E402
from detail.gui import gpu_memory as window  # noqa: E402
from detail.gui import keypoint_test as test_gui  # noqa: E402
from detail.gui import pages as gui_pages  # noqa: E402
from detail.gui import preview as preview_gui  # noqa: E402
from detail.gui import refusals  # noqa: E402
from detail.gui import run_queue  # noqa: E402
from detail.gui.compute_target import ComputeTargetRow  # noqa: E402
from detail.gui.compute_target import share_gpu_reading  # noqa: E402
from detail.gui.gpu_memory import GpuMemoryDialog  # noqa: E402
from detail.storage import locations  # noqa: E402
from tests import gpu_memory  # noqa: E402
from tests import queue_stand_in  # noqa: E402
from tests import waits  # noqa: E402
from tests.experiments import write_video  # noqa: E402
from tests.gui.conftest import drain_busy_calls  # noqa: E402
from tests.gui.conftest import drain_until  # noqa: E402
from tests.pipeline.test_keypoint_dataset import (  # noqa: E402,F401 — fixtures
    patch_teacher,
)
from tests.pipeline.test_keypoint_detect import (  # noqa: E402,F401 — its fixture
    tracked,
)

#: The sentences, typed here so a change of wording fails a test.
WITH_A_RUN = (
    "GPU 1 ran out of memory. It is also being used by detection run_014 in "
    "open_field. Pause the queue, or choose another GPU. The GPU is free once the running "
    "work finishes."
)
WITHOUT_A_RUN = "GPU 1 ran out of memory. Pause the queue, or choose another GPU."
NO_RUN_ON_IT = "No run in the queue is using GPU 1."
NO_OTHER_GPU = "This computer has no other GPU."
A6000 = "NVIDIA RTX A6000"

#: Where the rendered windows go, when the author asks for them.
_RENDER_DIR = os.environ.get("DETAIL_QUEUE_RENDER_DIR")


def _save(widget, name: str) -> None:
    if _RENDER_DIR:
        Path(_RENDER_DIR).mkdir(parents=True, exist_ok=True)
        assert widget.grab().save(str(Path(_RENDER_DIR) / f"{name}.png"))


def _three_gpus(monkeypatch, tmp_path) -> GpuReading:
    """The computer of ``gpu_memory.two_numberings`` with GPU 0 nearly full, and its
    reading as a window is handed it."""
    gpu_memory.two_numberings(monkeypatch, tmp_path, used=gpu_memory.GPU_0_NEARLY_FULL)
    return gpu_state.read_gpus()


def _one_gpu() -> GpuReading:
    """A computer whose only GPU is the one the tool ran out on."""
    (gpu,) = (
        gpu_state.GpuState(
            index=gpu_memory.TOOL_GPU,
            uuid="GPU-00000001-d72c-4106-c12f-20bd9faed9f6",
            name=A6000,
            memory_total_bytes=48 * 2**30,
            memory_used_bytes=47 * 2**30,
            display_memory_bytes=0,
            compute_processes=(),
        ),
    )
    return GpuReading(GpuReadingState.READ, gpus=(gpu,))


def _shown(qapp, dialog: GpuMemoryDialog) -> GpuMemoryDialog:
    dialog.show()
    qapp.processEvents()
    return dialog


def _text(dialog: GpuMemoryDialog) -> str:
    """The window's sentence: its first label."""
    return dialog.findChildren(QLabel)[0].text()


def _button(dialog: GpuMemoryDialog, text: str) -> QPushButton:
    (button,) = [b for b in dialog.findChildren(QPushButton) if b.text() == text]
    return button


def _list(dialog: GpuMemoryDialog) -> QComboBox:
    """The list of the other GPUs."""
    (listed,) = dialog.findChildren(QComboBox)
    return listed


def _spy_on_pause(monkeypatch, *, refuses: BaseException | None = None, gate=None):
    """Stand in for the request, at its point of use: the threads it was sent on."""
    threads: list[threading.Thread] = []

    def pause(self) -> None:
        threads.append(threading.current_thread())
        if gate is not None:
            assert gate.wait(waits.WORKER_TIMEOUT_MS / 1000)
        if refuses is not None:
            raise refuses

    monkeypatch.setattr(Queue, "pause", pause)
    return threads


# --------------------------------------------------------------------------- #
# what the window says, and what it offers
# --------------------------------------------------------------------------- #
def test_with_a_run_on_the_gpu_the_window_names_it_and_offers_both_ways_out(
    qapp, monkeypatch, tmp_path
):
    """The other GPUs are listed at once, the free one picked; the GPU that ran out is
    not among them."""
    dialog = _shown(
        qapp,
        GpuMemoryDialog(
            gpu_memory.TOOL_GPU,
            gpu_memory.a_holder(),
            _three_gpus(monkeypatch, tmp_path),
            gpu_memory.FREE_GPU,
        ),
    )
    assert dialog.windowTitle() == "Out of GPU memory"
    assert _text(dialog) == WITH_A_RUN
    assert [b.text() for b in dialog.findChildren(QPushButton) if b.isVisible()] == [
        "Run again",
        "Pause queue",
        "Close",
    ]
    assert _button(dialog, "Pause queue").isEnabled()
    listed = _list(dialog)
    assert [listed.itemText(i) for i in range(listed.count())] == [
        f"GPU 0 · {A6000}",
        f"GPU 2 · {A6000}",
    ]
    assert listed.currentText() == f"GPU 2 · {A6000}"
    assert dialog.chosen_gpu is None
    _save(dialog, "gpu_memory_with_a_run")
    dialog.close()


def test_with_no_run_on_the_gpu_the_second_sentence_and_pause_queue_go(
    qapp, monkeypatch, tmp_path
):
    """The memory is another program's: pausing the queue would free nothing."""
    dialog = _shown(
        qapp,
        GpuMemoryDialog(gpu_memory.TOOL_GPU, None, _three_gpus(monkeypatch, tmp_path)),
    )
    assert _text(dialog) == WITHOUT_A_RUN
    pause = _button(dialog, "Pause queue")
    assert not pause.isEnabled() and pause.toolTip() == NO_RUN_ON_IT
    assert _button(dialog, "Run again").isEnabled()
    _save(dialog, "gpu_memory_without_a_run")
    dialog.close()


@pytest.mark.parametrize(
    "reading, reason",
    [
        (None, NO_OTHER_GPU),  # one GPU, the one that ran out
        (GpuReading(GpuReadingState.UNREADABLE, error="GPU is lost"), "GPU is lost"),
        (
            GpuReading(GpuReadingState.NONE, error=gpu_state.NO_DRIVER_LIBRARY),
            "no NVIDIA driver library (NVML) was found",
        ),
        (GpuReading(GpuReadingState.UNREADABLE, error=None), NO_OTHER_GPU),
    ],
    ids=["one GPU", "unreadable", "no driver library", "unreadable, no reason"],
)
def test_with_no_other_gpu_to_list_the_window_says_why(qapp, reading, reason):
    """The reason is the one a form's GPUs row gives for the same reading, never a claim
    that the computer has one GPU when its GPUs could not be read."""
    dialog = _shown(
        qapp,
        GpuMemoryDialog(
            gpu_memory.TOOL_GPU, gpu_memory.a_holder(), reading or _one_gpu()
        ),
    )
    assert dialog.findChildren(QComboBox) == []
    assert "Run again" not in [b.text() for b in dialog.findChildren(QPushButton)]
    assert reason in [
        label.text() for label in dialog.findChildren(QLabel) if label.isVisible()
    ]
    assert _button(dialog, "Pause queue").isEnabled()
    dialog.close()


def test_the_sentence_is_the_one_the_command_line_says(qapp, monkeypatch, tmp_path):
    """Called, not written again: a stand-in for the one function is what is shown."""
    said = []

    def text(gpu_index, holder):
        said.append((gpu_index, holder))
        return "the one sentence"

    monkeypatch.setattr(window, "gpu_memory_text", text)
    holder = gpu_memory.a_holder()
    dialog = GpuMemoryDialog(7, holder, _three_gpus(monkeypatch, tmp_path))
    assert _text(dialog) == "the one sentence"
    assert (7, holder) in said


# --------------------------------------------------------------------------- #
# Pause queue
# --------------------------------------------------------------------------- #
def test_pause_queue_sends_the_request_off_the_ui_thread_and_closes_on_its_answer(
    qapp, monkeypatch, tmp_path
):
    threads = _spy_on_pause(monkeypatch)
    dialog = _shown(
        qapp,
        GpuMemoryDialog(
            gpu_memory.TOOL_GPU,
            gpu_memory.a_holder(),
            _three_gpus(monkeypatch, tmp_path),
        ),
    )
    _button(dialog, "Pause queue").click()
    drain_until(qapp, lambda: not dialog.isVisible())
    assert len(threads) == 1 and threads[0] is not threading.main_thread()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.chosen_gpu is None  # nothing runs again: a pause frees nothing yet


def test_a_pause_the_queue_refuses_is_shown_and_leaves_the_window_open(
    qapp, monkeypatch, tmp_path
):
    shown = []
    monkeypatch.setattr(
        refusals.QMessageBox,
        "critical",
        lambda _parent, title, text: shown.append((title, text)),
    )
    _spy_on_pause(
        monkeypatch,
        refuses=QueueRefusedError(
            "The queue on this computer is run by an older Detail"
        ),
    )
    dialog = _shown(
        qapp,
        GpuMemoryDialog(
            gpu_memory.TOOL_GPU,
            gpu_memory.a_holder(),
            _three_gpus(monkeypatch, tmp_path),
        ),
    )
    pause = _button(dialog, "Pause queue")
    pause.click()
    assert not pause.isEnabled()
    assert pause.toolTip() == "Waiting for the queue…"  # greyed until the answer
    drain_until(qapp, lambda: bool(shown))
    assert shown == [("Queue", "The queue on this computer is run by an older Detail")]
    assert dialog.isVisible() and pause.isEnabled() and pause.toolTip() == ""
    dialog.close()


def test_a_close_while_the_pause_waits_keeps_the_window_until_the_answer(
    qapp, monkeypatch, tmp_path
):
    """The request cannot be taken back once sent, so the window does not close as
    cancelled on a queue that was then paused."""
    gate = threading.Event()
    threads = _spy_on_pause(monkeypatch, gate=gate)
    dialog = _shown(
        qapp,
        GpuMemoryDialog(
            gpu_memory.TOOL_GPU,
            gpu_memory.a_holder(),
            _three_gpus(monkeypatch, tmp_path),
        ),
    )
    _button(dialog, "Pause queue").click()
    drain_until(qapp, lambda: bool(threads))
    dialog.reject()  # Esc, the window's own close button, Close
    qapp.processEvents()
    assert dialog.isVisible()
    assert run_queue.STILL_WAITING in [
        label.text() for label in dialog.findChildren(QLabel) if label.isVisible()
    ]
    gate.set()
    drain_until(qapp, lambda: not dialog.isVisible())
    assert dialog.result() == QDialog.DialogCode.Accepted


# --------------------------------------------------------------------------- #
# another GPU
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("free, picked", [(2, 2), (0, 0), (None, 0)])
def test_run_again_gives_back_the_gpu_picked(qapp, monkeypatch, tmp_path, free, picked):
    """With no answer of which is free, the first of the others: never the GPU that ran
    out."""
    reading = _three_gpus(monkeypatch, tmp_path)
    dialog = _shown(qapp, GpuMemoryDialog(gpu_memory.TOOL_GPU, None, reading, free))
    assert _list(dialog).currentData() == picked
    _button(dialog, "Run again").click()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.chosen_gpu == picked


def test_another_gpu_can_be_picked_in_the_list(qapp, monkeypatch, tmp_path):
    reading = _three_gpus(monkeypatch, tmp_path)
    dialog = _shown(qapp, GpuMemoryDialog(gpu_memory.TOOL_GPU, None, reading, 2))
    _list(dialog).setCurrentText(f"GPU 0 · {A6000}")
    _button(dialog, "Run again").click()
    assert dialog.chosen_gpu == 0


def test_closing_the_window_chooses_nothing(qapp, monkeypatch, tmp_path):
    reading = _three_gpus(monkeypatch, tmp_path)
    dialog = _shown(qapp, GpuMemoryDialog(gpu_memory.TOOL_GPU, None, reading, 2))
    _button(dialog, "Close").click()
    assert dialog.result() == QDialog.DialogCode.Rejected
    assert dialog.chosen_gpu is None


def test_enter_never_pauses_the_queue(qapp, monkeypatch, tmp_path):
    """A window that opens over a tool the user was typing in. Enter is Close: it is
    never Pause queue, which stops every run's next piece."""
    threads = _spy_on_pause(monkeypatch)
    reading = _three_gpus(monkeypatch, tmp_path)
    dialog = GpuMemoryDialog(gpu_memory.TOOL_GPU, gpu_memory.a_holder(), reading)
    dialog.setModal(True)  # as `exec()` opens it
    _shown(qapp, dialog)
    assert not _button(dialog, "Pause queue").isDefault()
    QTest.keyClick(dialog, Qt.Key.Key_Return)
    drain_busy_calls(qapp)
    assert threads == []
    assert dialog.result() == QDialog.DialogCode.Rejected and not dialog.isVisible()

    # Some platforms give the first button of a new window the keyboard focus, and
    # that button is Pause queue. Enter is still Close.
    focused = GpuMemoryDialog(gpu_memory.TOOL_GPU, gpu_memory.a_holder(), reading)
    focused.setModal(True)
    _shown(qapp, focused)
    _button(focused, "Pause queue").setFocus()
    qapp.processEvents()
    assert not _button(focused, "Pause queue").isDefault()
    assert _button(focused, "Close").isDefault()
    QTest.keyClick(focused, Qt.Key.Key_Return)
    drain_busy_calls(qapp)
    assert threads == []
    assert focused.result() == QDialog.DialogCode.Rejected and not focused.isVisible()


# --------------------------------------------------------------------------- #
# the opener: nothing of the queue or the GPUs is asked on the UI thread
# --------------------------------------------------------------------------- #
class _Opened:
    """Stands in for ``GpuMemoryDialog.exec``: keeps each window that was opened, and
    answers it as ``answer`` says (``"close"``, or ``"choose"`` for Run again on the
    GPU that is picked)."""

    def __init__(self, qapp, monkeypatch, answer: str = "close") -> None:
        self.windows: list[GpuMemoryDialog] = []
        self.texts: list[str] = []
        self.behind: list[str] = []  # what a caller's `said` had been told by then
        opened = self

        def exec_(dialog: GpuMemoryDialog) -> int:
            opened.windows.append(dialog)
            opened.texts.append(_text(dialog))
            dialog.show()
            if answer == "choose":
                _button(dialog, "Run again").click()
            else:
                _button(dialog, "Close").click()
            return int(dialog.result())

        monkeypatch.setattr(GpuMemoryDialog, "exec", exec_)


def _spy_on_the_reads(monkeypatch) -> dict[str, list]:
    """The opener's two reads, each at its point of use: the threads they ran on."""
    threads: dict[str, list] = {"holder": [], "gpus": []}
    real_holder, real_gpus = window.gpu_memory_holder, gpu_state.read_gpus

    def holder(gpu_index):
        threads["holder"].append(threading.current_thread())
        return real_holder(gpu_index)

    def read_gpus():
        threads["gpus"].append(threading.current_thread())
        return real_gpus()

    monkeypatch.setattr(window, "gpu_memory_holder", holder)
    monkeypatch.setattr(window.gpu_state, "read_gpus", read_gpus)
    return threads


def test_the_opener_reads_the_holder_and_the_gpus_off_the_ui_thread(
    qapp, monkeypatch, tmp_path
):
    from PyQt6.QtWidgets import QWidget

    _three_gpus(monkeypatch, tmp_path)
    experiment_dir = queue_stand_in.experiment(tmp_path / "open_field")
    opened = _Opened(qapp, monkeypatch, "choose")
    parent = QWidget()
    parent.show()
    ran_on: list[int] = []
    said: list[str] = []
    with gpu_memory.a_run_on(monkeypatch, experiment_dir) as text:
        threads = _spy_on_the_reads(monkeypatch)
        window.offer(
            parent,
            GpuMemoryError(gpu_memory.TOOL_GPU, "CUDA out of memory."),
            ran_on.append,
            said=said.append,
        )
        assert opened.windows == []  # nothing is read, or opened, inside the call
        drain_until(qapp, lambda: bool(ran_on))
    assert opened.texts == [text] and said == [text]
    assert "It is also being used by detection run_014" in text
    main = threading.main_thread()
    assert len(threads["holder"]) == 1 and threads["holder"][0] is not main
    assert threads["gpus"] and all(thread is not main for thread in threads["gpus"])
    assert ran_on == [gpu_memory.FREE_GPU]
    assert opened.windows[0].parent() is parent
    parent.close()


def test_a_window_that_is_closed_runs_nothing_again(qapp, monkeypatch, tmp_path):
    from PyQt6.QtWidgets import QWidget

    _three_gpus(monkeypatch, tmp_path)
    opened = _Opened(qapp, monkeypatch, "close")
    parent = QWidget()
    parent.show()
    ran_on: list[int] = []
    window.offer(
        parent,
        GpuMemoryError(gpu_memory.TOOL_GPU, "CUDA out of memory."),
        ran_on.append,
    )
    drain_until(qapp, lambda: bool(opened.windows))
    drain_busy_calls(qapp)
    assert opened.texts == [WITHOUT_A_RUN] and ran_on == []
    parent.close()


def test_a_tool_run_again_is_handed_one_gpu_through_the_compute_choice():
    """Built by ``ComputeChoice``, like every target the app makes: cuda, that one GPU
    by the number ``nvidia-smi`` shows, and not any free GPU."""
    assert window.on_gpu(2) == ComputeTarget("cuda", [2], None, None)
    assert window.on_gpu(2) == ComputeChoice(backend="cuda", gpus=[2]).to_target(
        ["cuda"]
    )


# --------------------------------------------------------------------------- #
# through each tool, as a user reaches it
# --------------------------------------------------------------------------- #
def _on_the_tools_gpu() -> ComputeTarget:
    return ComputeTarget("cuda", [gpu_memory.TOOL_GPU], None, None)


def _prompt_test_window(tmp_path):
    """The prompt-test window on a real one-recording experiment, on the stand-in
    detector, told to use the tool's GPU."""
    from detail.api.experiment import Experiment

    experiment = Experiment.create("open_field", tmp_path)
    recording = experiment.create_recording("recording_001")
    recording.add_video_part(write_video(tmp_path / "clip.mp4", n_frames=8))
    dialog = preview_gui.PromptTestDialog(
        [recording],
        model_id=gpu_memory.DETECTION_MODEL_ID,
        prompt_text="mouse",
        compute=_on_the_tools_gpu(),
    )
    dialog._n.setValue(2)
    return experiment, dialog


@pytest.mark.parametrize("at", gpu_memory.RUNS_OUT_AT)
def test_a_prompt_test_that_runs_out_opens_the_window_and_runs_on_the_gpu_chosen(
    qapp, monkeypatch, tmp_path, at
):
    """**Run prompt test** on a GPU a queued run fills. The model's own error says
    "GPU 0", PyTorch's number: the window names GPU 1 and the run that is on it.
    Run again, on the GPU picked: the test runs on GPU 2 and its results are shown.
    The window keeps that GPU for its next test."""
    _three_gpus(monkeypatch, tmp_path)
    loaded_on = gpu_memory.detection_model(
        monkeypatch, at, only_on=str(gpu_memory.PYTORCHS_NUMBER)
    )
    boxes = []
    monkeypatch.setattr(
        preview_gui.QMessageBox, "critical", lambda *args: boxes.append(args[-1])
    )
    opened = _Opened(qapp, monkeypatch, "choose")
    experiment, dialog = _prompt_test_window(tmp_path)
    dialog.show()
    with gpu_memory.a_run_on(monkeypatch, experiment.dir) as text:
        dialog._run_btn.click()
        drain_until(qapp, lambda: len(loaded_on) == 2)
        waits.until(qapp, dialog._run_btn.isEnabled, "the prompt test, run again")
    assert opened.texts == [text]
    assert text == WITH_A_RUN
    assert loaded_on == [str(gpu_memory.PYTORCHS_NUMBER), gpu_memory.FREE_GPUS_DEVICE]
    assert dialog._matrix.cell_count() == 2  # 2 frames × 1 prompt: it ran
    assert boxes == []  # the failure was not also shown as today's message
    assert dialog._compute == window.on_gpu(gpu_memory.FREE_GPU)
    dialog.done(0)


def test_a_prompt_test_window_closed_on_the_message_runs_nothing_again(
    qapp, monkeypatch, tmp_path
):
    _three_gpus(monkeypatch, tmp_path)
    loaded_on = gpu_memory.detection_model(monkeypatch, "predict")
    boxes = []
    monkeypatch.setattr(
        preview_gui.QMessageBox, "critical", lambda *args: boxes.append(args[-1])
    )
    opened = _Opened(qapp, monkeypatch, "close")
    _experiment, dialog = _prompt_test_window(tmp_path)
    dialog.show()
    dialog._run_btn.click()
    drain_until(qapp, lambda: bool(opened.windows))
    drain_busy_calls(qapp)
    assert opened.texts == [WITHOUT_A_RUN]
    assert loaded_on == [str(gpu_memory.PYTORCHS_NUMBER)] and boxes == []
    assert dialog._run_btn.isEnabled() and dialog._status.text() == ""
    dialog.done(0)


def test_a_prompt_test_that_fails_another_way_shows_its_message_as_before(
    qapp, monkeypatch, tmp_path
):
    """An error that only says the words is not the library's out-of-memory error: no
    window, and the message box the test has always shown."""
    _three_gpus(monkeypatch, tmp_path)
    gpu_memory.detection_model(
        monkeypatch, "predict", error=lambda: RuntimeError("CUDA out of memory.")
    )
    boxes = []
    monkeypatch.setattr(
        preview_gui.QMessageBox, "critical", lambda *args: boxes.append(args[-1])
    )
    opened = _Opened(qapp, monkeypatch)
    _experiment, dialog = _prompt_test_window(tmp_path)
    dialog.show()
    dialog._run_btn.click()
    drain_until(qapp, lambda: bool(boxes))
    drain_busy_calls(qapp)
    assert boxes == ["RuntimeError: CUDA out of memory."]
    assert opened.windows == []
    dialog.done(0)


def _learner_that_runs_out_on(monkeypatch, device: str) -> list[str]:
    """The fixture's learning stand-in (``fake_learner``), able to run on cuda, running
    out of memory in its batches when it was loaded on ``device``."""
    from detail.core.registries import KEYPOINT_MODELS

    loaded_on: list[str] = []

    class RunsOut(KEYPOINT_MODELS["fake_learner"]):
        supported_backends = ["cuda", "cpu"]

        def load(self, device_):
            loaded_on.append(device_)
            self.runs_out = device_ == device
            super().load(device_)

        def predict_batch(self, frames):
            if self.runs_out:
                raise gpu_memory.out_of_memory()
            return super().predict_batch(frames)

    monkeypatch.setitem(KEYPOINT_MODELS, "fake_learner", RunsOut)
    return loaded_on


@pytest.mark.parametrize("opens", ["Test cut-off", "Test keypoints"])
def test_a_keypoint_test_that_runs_out_opens_the_window_and_runs_on_the_gpu_chosen(
    qapp, monkeypatch, tmp_path, patch_teacher, opens  # noqa: F811 — the fixture
):
    """Both windows of the keypoint test (the distill's *Test cut-off…*, which runs as
    it opens, and the detect form's *Test keypoints…*). The window's own line says the
    same sentence behind the message, and the result once it has run again."""
    it, _recording, set_id, _seen = patch_teacher
    _three_gpus(monkeypatch, tmp_path)
    loaded_on = _learner_that_runs_out_on(monkeypatch, str(gpu_memory.PYTORCHS_NUMBER))
    opened = _Opened(qapp, monkeypatch, "choose")
    teacher = {
        "example_set": set_id,
        "tracking": {"recording_002": "track_01"},
        "model_id": "fake_learner",
        "label_compute": _on_the_tools_gpu(),
        "n_frames": 2,
    }
    with gpu_memory.a_run_on(monkeypatch, it.experiment.dir) as text:
        if opens == "Test cut-off":
            dialog = test_gui.KeypointTestDialog(it.experiment, teacher)
            dialog.show()
        else:
            teacher.pop("n_frames")
            dialog = test_gui.KeypointDetectTestDialog(
                it.experiment, teacher, {"recording_002": "arena B"}
            )
            dialog._n.setValue(2)
            dialog.show()
            dialog._run_btn.click()
        drain_until(qapp, lambda: len(loaded_on) == 2)
        drain_until(qapp, lambda: dialog.teacher_test() is not None)
    assert opened.texts == [text]
    assert "GPU 1 ran out of memory. It is also being used by detection run_014" in text
    assert loaded_on == [str(gpu_memory.PYTORCHS_NUMBER), gpu_memory.FREE_GPUS_DEVICE]
    assert len(dialog.teacher_test().frames) == 2
    assert "fake_learner on 2 of 2 frames" in dialog._summary.text()
    assert "Ran on GPU 2." in dialog._summary.text()
    assert dialog._teacher["label_compute"] == window.on_gpu(gpu_memory.FREE_GPU)
    dialog.close()


def test_a_keypoint_test_window_closed_on_the_message_keeps_its_sentence(
    qapp, monkeypatch, tmp_path, patch_teacher  # noqa: F811 — the fixture
):
    """Closed with nothing chosen, the window still says why it has no result: the
    sentence of the message, not the model's own text with PyTorch's number in it."""
    it, _recording, set_id, _seen = patch_teacher
    _three_gpus(monkeypatch, tmp_path)
    loaded_on = _learner_that_runs_out_on(monkeypatch, str(gpu_memory.PYTORCHS_NUMBER))
    opened = _Opened(qapp, monkeypatch, "close")
    dialog = test_gui.KeypointTestDialog(
        it.experiment,
        {
            "example_set": set_id,
            "tracking": {"recording_002": "track_01"},
            "model_id": "fake_learner",
            "label_compute": _on_the_tools_gpu(),
            "n_frames": 2,
        },
    )
    dialog.show()
    drain_until(qapp, lambda: bool(opened.windows))
    drain_busy_calls(qapp)
    assert opened.texts == [WITHOUT_A_RUN]
    assert dialog._summary.text() == WITHOUT_A_RUN
    assert loaded_on == [str(gpu_memory.PYTORCHS_NUMBER)]
    assert dialog._another.isEnabled()  # Another sample runs the test again
    dialog.close()


def _quick_segment_page(qapp, monkeypatch, tmp_path, on_launched):
    """The Quick segment page, its form filled as a user fills it: a clip, a prompt,
    the stand-in detector, cuda, and GPU 1 ticked."""
    from detail.gui.tools.registry import import_tool_uis

    monkeypatch.setattr(locations, "experiments_root", lambda: tmp_path)
    import_tool_uis()
    video = write_video(tmp_path / "clip.mp4", n_frames=8)
    page = gui_pages.ToolRunPage("quick_segment", on_launched=on_launched)
    page.resize(900, 700)
    page.show()
    form = page._config
    form._videos.addItem(str(video))
    form._prompts.clear()
    form._prompts.addItem("mouse")
    form._model.setCurrentIndex(form._model.findData(gpu_memory.DETECTION_MODEL_ID))
    (row,) = page.findChildren(ComputeTargetRow)
    row.backend.setCurrentText("cuda")
    share_gpu_reading(page)  # as the shell does when it shows the page
    drain_until(qapp, row.has_reading)
    row.gpus.set_value([gpu_memory.TOOL_GPU])
    assert form.config()["compute"] == _on_the_tools_gpu()
    return page, row


@pytest.mark.parametrize("at", gpu_memory.RUNS_OUT_AT)
def test_quick_segment_that_runs_out_opens_the_window_and_runs_on_the_gpu_chosen(
    qapp, monkeypatch, tmp_path, at
):
    """**Run** on a GPU a queued run fills. Run again: the tool runs
    again on GPU 2, the form's GPUs row is ticked to match, and the run that worked is
    the one opened. The run that ran out stays saved as failed, with the library's own
    text, as before."""
    _three_gpus(monkeypatch, tmp_path)
    loaded_on = gpu_memory.detection_model(
        monkeypatch, at, only_on=str(gpu_memory.PYTORCHS_NUMBER)
    )
    boxes = []
    monkeypatch.setattr(
        gui_pages.QMessageBox, "critical", lambda *args: boxes.append(args[-1])
    )
    opened = _Opened(qapp, monkeypatch, "choose")
    launched: list[str] = []
    page, row = _quick_segment_page(qapp, monkeypatch, tmp_path, launched.append)
    experiment_dir = queue_stand_in.experiment(tmp_path / "open_field")
    with gpu_memory.a_run_on(monkeypatch, experiment_dir) as text:
        page._run_btn.click()
        drain_until(qapp, lambda: bool(launched))
    assert opened.texts == [text]
    assert "GPU 1 ran out of memory. It is also being used by detection run_014" in text
    assert loaded_on == [str(gpu_memory.PYTORCHS_NUMBER), gpu_memory.FREE_GPUS_DEVICE]
    assert boxes == []
    assert row.gpus.value() == [gpu_memory.FREE_GPU]  # the form shows where it ran
    runs = {run["id"]: run for run in api_tools.list_tool_runs()}
    assert len(runs) == 2
    worked = runs[launched[0]]
    assert worked["status"] == "complete"
    assert worked["compute"]["device_indices"] == [gpu_memory.FREE_GPU]
    (ran_out,) = [run for run in runs.values() if run["id"] != launched[0]]
    assert ran_out["status"] == "failed"
    assert ran_out["error"] == str(gpu_memory.out_of_memory())
    assert ran_out["compute"]["device_indices"] == [gpu_memory.TOOL_GPU]
    page.close()


def test_quick_segment_that_fails_another_way_shows_its_message_as_before(
    qapp, monkeypatch, tmp_path
):
    _three_gpus(monkeypatch, tmp_path)
    gpu_memory.detection_model(
        monkeypatch, "predict", error=lambda: RuntimeError("CUDA out of memory.")
    )
    boxes = []
    monkeypatch.setattr(
        gui_pages.QMessageBox, "critical", lambda *args: boxes.append(args[-1])
    )
    opened = _Opened(qapp, monkeypatch)
    page, _row = _quick_segment_page(qapp, monkeypatch, tmp_path, lambda run_id: None)
    page._run_btn.click()
    drain_until(qapp, lambda: bool(boxes))
    drain_busy_calls(qapp)
    assert boxes == ["CUDA out of memory."]
    assert opened.windows == []
    assert page._run_btn.isEnabled()
    page.close()
