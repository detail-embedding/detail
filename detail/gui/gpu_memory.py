"""An interactive tool ran out of GPU memory: the window that says which run of the queue
is using that GPU, and what to do about it (``DESIGN_PLAN.md`` §6 *Interactive tools, and
running out of GPU memory*; §15 *The job queue in the API, the CLI and the app*, the
table **In the app**).

The prompt test, Quick segment and the keypoint test run a model in the app's own
process, at once, beside whatever the queue is running. When that model does not fit, the
likeliest reason is a queued run on the same GPU, and the two ways out are to pause the
queue or to run the tool on another GPU. :class:`GpuMemoryDialog` says so and offers
both.

**How a tool's window knows.** It does not read the failure's text. Where the tool's
model runs, the GPU library's own out-of-memory error is caught by its type and raised as
one ``GpuMemoryError`` that carries the GPU's number (``core/gpus.py::GpuMemoryGuard``).
Each tool's window is handed that error itself by the thread that ran the tool, tells it
by its type, and calls :func:`offer`. Any other failure is shown as it was before.

**Nothing of the queue or of the GPUs is asked on the UI thread**
(``tests/gui/test_ui_thread_blocking.py``). :func:`offer` reads which run is on the GPU,
the computer's GPUs and which of the others is free off the UI thread, then opens the
window with all three. *Pause queue* is a request the queue's scheduler answers, so it
runs through ``run_busy``.

**One GPU is chosen, from a list.** A tool runs its model on one GPU, so the window does
not show the GPUs row of a form, whose tick boxes take several and *Any free GPU*.

**The sentence is not written here.** It is ``api.queue.gpu_memory_text``, which the
command line says too.
"""

from __future__ import annotations

from collections.abc import Callable

from PyQt6.QtWidgets import QComboBox
from PyQt6.QtWidgets import QDialogButtonBox
from PyQt6.QtWidgets import QHBoxLayout
from PyQt6.QtWidgets import QLabel
from PyQt6.QtWidgets import QPushButton
from PyQt6.QtWidgets import QWidget

from detail.api.queue import Queue
from detail.api.queue import QueueEntry
from detail.api.queue import gpu_memory_holder
from detail.api.queue import gpu_memory_text
from detail.configs.compute import ComputeChoice
from detail.core import gpu_state
from detail.core import gpus
from detail.core.dataclasses import ComputeTarget
from detail.core.errors import GpuMemoryError
from detail.core.gpu_state import GpuReading
from detail.core.gpu_state import GpuReadingState
from detail.core.gpu_state import GpuState
from detail.gui import run_queue
from detail.gui.busy import run_busy
from detail.gui.compute_target import gpu_label
from detail.gui.dialog import Dialog
from detail.gui.refusals import show_refusal
from detail.gui.sizing import set_available
from detail.gui.sizing import text_width
from detail.gui.status_color import MUTED
from detail.gui.status_color import set_label_color

#: The window's title: the name the design text gives this check (§6 *The checks and
#: their messages*).
TITLE = "Out of GPU memory"
#: The window's buttons, and the label of the list of GPUs.
PAUSE_QUEUE = "Pause queue"
RUN_ON = "Another GPU:"
RUN_AGAIN = "Run again"
#: What stands in the list's place on a computer whose only GPU is the one that ran out.
NO_OTHER_GPU = "This computer has no other GPU."


def no_run_on(gpu_index: int) -> str:
    """Why *Pause queue* is greyed: pausing the queue would free nothing on that GPU."""
    return f"No run in the queue is using GPU {gpu_index}."


def other_gpus(reading: GpuReading, gpu_index: int) -> list[GpuState]:
    """The GPUs of ``reading`` other than ``gpu_index``, in its order; none for a reading
    that lists no GPU by number."""
    if reading.state is not GpuReadingState.READ:
        return []
    return [gpu for gpu in reading.gpus if gpu.index != gpu_index]


def no_other_gpu_text(reading: GpuReading) -> str:
    """Why no GPU is listed: there is no other, or the computer's GPUs could not be
    read, in the words a GPUs row gives for such a reading."""
    if reading.state is GpuReadingState.UNREADABLE and reading.error:
        return reading.error
    if reading.state is GpuReadingState.NONE:
        return gpu_state.NO_DRIVER_LIBRARY
    return NO_OTHER_GPU


def on_gpu(gpu_index: int) -> ComputeTarget:
    """The compute target of a tool run again on one GPU, built by ``ComputeChoice``
    like every target the app makes."""
    return ComputeChoice(backend="cuda", gpus=[gpu_index]).to_target(["cuda"])


class GpuMemoryDialog(Dialog):
    """An interactive tool ran out of GPU memory: which run is using that GPU, and
    what to do about it.

    The text is ``gpu_memory_text(gpu, holder)``. Under it:

    - a list of the computer's other GPUs, ``free`` picked in it, and **Run again**, which
      closes the window with :attr:`chosen_gpu` set; the tool that opened the window then
      runs again on that GPU. With no other GPU, the reason in their place.
    - **Pause queue** sends ``Queue.pause`` off the UI thread, and the window closes on
      the queue's answer; a refusal is shown and leaves it open. With no ``holder`` (the
      memory is another program's) it is greyed, with :func:`no_run_on` as its reason.
    - **Close**, the default button: Enter never pauses the queue.

    Attributes:
        chosen_gpu: After ``exec()``, the GPU **Run again** was clicked for, by the number
            ``nvidia-smi`` shows; ``None`` when the window was closed any other way.
    """

    def __init__(
        self,
        gpu: int,
        holder: QueueEntry | None,
        reading: GpuReading,
        free: int | None = None,
        parent: QWidget | None = None,
    ) -> None:
        """``free`` is the GPU picked in the list when the window opens: the answer of
        ``gpus.pick_free_gpu_among`` for the others, or ``None`` when it had none."""
        super().__init__(parent)
        self.setWindowTitle(TITLE)
        self.chosen_gpu: int | None = None

        text = QLabel(gpu_memory_text(gpu, holder))
        text.setWordWrap(True)
        # As wide as the sentence is with no run to name, so that one is a line and the
        # one that names a run is two or three, not a column of words.
        text.setMinimumWidth(text_width(gpu_memory_text(gpu, None)))
        self.body().addWidget(text)

        others = other_gpus(reading, gpu)
        if others:
            self._gpus = QComboBox()
            for other in others:
                self._gpus.addItem(gpu_label(other.index, other.name), other.index)
            self._gpus.setCurrentIndex(max(0, self._gpus.findData(free)))
            again = QPushButton(RUN_AGAIN)
            again.clicked.connect(self._run_again)
            row = QHBoxLayout()
            row.addWidget(QLabel(RUN_ON))
            row.addWidget(self._gpus, 1)
            row.addWidget(again)
            self.body().addLayout(row)
        else:
            none_listed = QLabel(no_other_gpu_text(reading))
            set_label_color(none_listed, MUTED)
            self.body().addWidget(none_listed)

        self._status = QLabel("")
        self._status.setWordWrap(True)
        set_label_color(self._status, MUTED)
        self._status.hide()
        self.body().addWidget(self._status)

        buttons = QDialogButtonBox()
        self._pause = buttons.addButton(
            PAUSE_QUEUE, QDialogButtonBox.ButtonRole.ActionRole
        )
        buttons.addButton(QDialogButtonBox.StandardButton.Close)
        self._pause.clicked.connect(self._pause_queue)
        buttons.rejected.connect(self.reject)
        # Enter clicks a dialog's default button, and a button that may become it by
        # itself (auto-default) becomes it when it has the keyboard focus or is the
        # first in the window. Pause queue never may.
        self._pause.setAutoDefault(False)
        set_available(self._pause, holder is not None, no_run_on(gpu))
        self.set_buttons(buttons)
        buttons.button(QDialogButtonBox.StandardButton.Close).setDefault(True)

    # -- Pause queue --------------------------------------------------------- #
    def _pause_queue(self) -> None:
        set_available(self._pause, False, run_queue.WAITING_FOR_QUEUE)
        worker = run_busy(
            self,
            lambda: Queue.local().pause(),
            self._paused,
            label=run_queue.WAITING_FOR_QUEUE,
            on_error=self._refused,
        )
        # The request cannot be taken back once it is sent: a close waits for its
        # answer, so the window never closes as cancelled on a queue that was paused.
        self.hold_open_while(worker, self._still_waiting)

    def _paused(self, _answer: object) -> None:
        self.let_go()
        self.accept()

    def _refused(self, exc: BaseException) -> None:
        self.let_go()
        set_available(self._pause, True, "")
        self._status.hide()
        show_refusal(self, run_queue.REFUSAL_TITLE, exc)

    def _still_waiting(self) -> None:
        self._status.setText(run_queue.STILL_WAITING)
        self._status.show()

    def _run_again(self) -> None:
        self.chosen_gpu = self._gpus.currentData()
        self.accept()


def offer(
    parent: QWidget,
    error: GpuMemoryError,
    run_on_gpu: Callable[[int], None],
    *,
    said: Callable[[str], None] | None = None,
) -> None:
    """Open the window for a tool whose model ran out of memory on a GPU, and run the
    tool again when its user chose another one.

    The run of the queue that is on the GPU, and the computer's GPUs, are read off the UI
    thread first, behind a busy bar on ``parent``.

    Args:
        parent: The tool's window or page: the busy bar covers it, and the window opens
            over it.
        error: The tool's failure, which names the GPU.
        run_on_gpu: Runs the tool again on the GPU it is given (the number
            ``nvidia-smi`` shows). Called once the window has closed, and only when a
            GPU was chosen.
        said: Called with the window's sentence just before the window opens, for a
            tool whose own window keeps a line about its last failure.
    """
    gpu = error.gpu_index

    def facts() -> tuple[QueueEntry | None, GpuReading, int | None]:
        holder = gpu_memory_holder(gpu)  # off-thread
        reading = gpu_state.read_gpus()  # off-thread
        others = [other.index for other in other_gpus(reading, gpu)]
        return holder, reading, gpus.pick_free_gpu_among(others)  # off-thread

    def show(found: tuple[QueueEntry | None, GpuReading, int | None]) -> None:
        holder, reading, free = found
        if said is not None:
            said(gpu_memory_text(gpu, holder))
        dialog = GpuMemoryDialog(gpu, holder, reading, free, parent)
        dialog.exec()
        if dialog.chosen_gpu is not None:
            run_on_gpu(dialog.chosen_gpu)

    run_busy(parent, facts, show)
