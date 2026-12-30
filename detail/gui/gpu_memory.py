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
(``tests/gui/test_ui_thread_blocking.py``). :func:`offer` reads which run is on the GPU
and the computer's GPUs off the UI thread, then opens the window with both. *Pause queue*
is a request the queue's scheduler answers, and the pick under *Choose another GPU* asks
the GPU driver: each runs through ``run_busy``.

**The sentence is not written here.** It is ``api.queue.gpu_memory_text``, which the
command line says too.
"""

from __future__ import annotations

from collections.abc import Callable

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QResizeEvent
from PyQt6.QtWidgets import QDialogButtonBox
from PyQt6.QtWidgets import QFormLayout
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
from detail.gui import run_queue
from detail.gui._pydantic_form import field_meta
from detail.gui.busy import run_busy
from detail.gui.compute_target import GpuChoice
from detail.gui.dialog import Dialog
from detail.gui.refusals import show_refusal
from detail.gui.sizing import set_available
from detail.gui.sizing import text_width
from detail.gui.status_color import MUTED
from detail.gui.status_color import set_label_color

#: The window's title: the name the design text gives this check (§6 *The checks and
#: their messages*).
TITLE = "Out of GPU memory"
#: The three buttons the design text names.
PAUSE_QUEUE = "Pause queue"
CHOOSE_ANOTHER_GPU = "Choose another GPU"
#: What runs the tool again on the GPU ticked.
OK = "OK"
#: Why *Choose another GPU* is greyed on a computer whose only GPU is the one that ran
#: out. The design text gives no words for it: these are this module's.
NO_OTHER_GPU = "This computer has no other GPU."


def no_run_on(gpu_index: int) -> str:
    """Why *Pause queue* is greyed: pausing the queue would free nothing on that GPU."""
    return f"No run in the queue is using GPU {gpu_index}."


def other_gpus(reading: GpuReading, gpu_index: int) -> list[int]:
    """The numbers of the GPUs of ``reading`` other than ``gpu_index``, in its order;
    none for a reading that lists no GPU by number."""
    if reading.state is not GpuReadingState.READ:
        return []
    return [gpu.index for gpu in reading.gpus if gpu.index != gpu_index]


def no_other_gpu_text(reading: GpuReading) -> str:
    """Why *Choose another GPU* is greyed: there is no other GPU, or the computer's
    GPUs could not be read, in the words a GPUs row gives for such a reading."""
    if reading.state is GpuReadingState.UNREADABLE and reading.error:
        return reading.error
    if reading.state is GpuReadingState.NONE:
        return gpu_state.NO_DRIVER_LIBRARY
    return NO_OTHER_GPU


def on_gpu(gpu_index: int) -> ComputeTarget:
    """The compute target of a tool run again on one GPU, built by ``ComputeChoice``
    like every target the app makes."""
    return ComputeChoice(backend="cuda", gpus=[gpu_index]).to_target(["cuda"])


class _Sentence(QLabel):
    """The window's sentence, wrapped, asking for the height its lines need at the
    width it has.

    A wrapped label is taller than its size hint, which is its text on fewer lines. A
    window sizes its body from hints, so when the GPUs were shown under a sentence of
    two lines the window grew for the GPUs and one line of text, and the last line of
    tick boxes was under the window's buttons. The height is worked out from the width
    alone, so asking again settles (``compute_target.GpuChoice`` does the same for its
    row of tick boxes).
    """

    def __init__(self, text: str) -> None:
        super().__init__(text)
        self.setWordWrap(True)

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 — Qt's name
        super().resizeEvent(event)
        needed = self.heightForWidth(self.width())
        if needed != self.minimumHeight():
            self.setMinimumHeight(needed)


class GpuMemoryDialog(Dialog):
    """An interactive tool ran out of GPU memory: which run is using that GPU, and
    what to do about it.

    The text is ``gpu_memory_text(gpu, holder)``. Under it, three buttons:

    - **Pause queue** sends ``Queue.pause`` off the UI thread, and the window closes on
      the queue's answer; a refusal is shown and leaves it open. With no ``holder`` (the
      memory is another program's) it is greyed, with :func:`no_run_on` as its reason.
    - **Choose another GPU** shows a GPUs control of the reading's other GPUs with the
      answer of ``utils.pick_free_gpu`` among them ticked, and **OK** beside it, which
      closes the window with :attr:`chosen_gpu` set; the tool that opened the window
      then runs again on that GPU. Greyed where there is no other GPU.
    - **Close**.

    **One GPU comes back, whatever is ticked.** A tool runs its model on one GPU. With
    one GPU ticked it is that one. With several ticked it is the lowest-numbered, which
    is the one a tool given several uses. ``Any free GPU`` means any of the others, so
    it is the GPU ``pick_free_gpu`` answered: never the GPU that ran out.

    Enter never pauses the queue: **Close** is the default button until the GPUs are
    shown, and **OK** after, also with the keyboard focus on **Pause queue**.

    Attributes:
        chosen_gpu: After ``exec()``, the GPU picked under *Choose another GPU*, by the
            number ``nvidia-smi`` shows; ``None`` when the window was closed any other
            way.
    """

    #: The window grows when the GPUs are shown, so they are never under a scroll bar.
    fits_content = True

    def __init__(
        self,
        gpu: int,
        holder: QueueEntry | None,
        reading: GpuReading,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(TITLE)
        self.chosen_gpu: int | None = None
        self._others = other_gpus(reading, gpu)
        self._free: int | None = None

        text = _Sentence(gpu_memory_text(gpu, holder))
        # As wide as the sentence is with no run to name, so that one is a line and the
        # one that names a run is two or three, not a column of words.
        text.setMinimumWidth(text_width(gpu_memory_text(gpu, None)))
        self.body().addWidget(text)

        # The other GPUs and their OK, shown once Choose another GPU is clicked. The
        # label and the help are the model's, as on every form's GPUs row. OK sits in
        # the row it answers, not among the window's buttons, where the platform's
        # order put it before Pause queue.
        meta = field_meta(ComputeChoice, "gpus")
        self._choice = GpuChoice(leave_out=(gpu,))
        self._choice.set_help(meta["help"])
        self._choice.set_reading(reading)
        label = QLabel(f"{meta['label']}:")
        label.setToolTip(meta["help"])
        self._ok = QPushButton(OK)
        self._ok.clicked.connect(self._use_choice)
        chooser = QWidget()
        across = QHBoxLayout(chooser)
        across.setContentsMargins(0, 0, 0, 0)
        across.addWidget(self._choice, 1)  # the tick boxes take the spare width
        # At the top, beside the first line of tick boxes when they wrap to several.
        across.addWidget(self._ok, 0, Qt.AlignmentFlag.AlignTop)
        self._choice_row = QWidget()
        form = QFormLayout(self._choice_row)
        form.setContentsMargins(0, 0, 0, 0)
        form.addRow(label, chooser)
        self._choice_row.hide()
        self.body().addWidget(self._choice_row)

        self._status = QLabel("")
        self._status.setWordWrap(True)
        set_label_color(self._status, MUTED)
        self._status.hide()
        self.body().addWidget(self._status)

        buttons = QDialogButtonBox()
        self._pause = buttons.addButton(
            PAUSE_QUEUE, QDialogButtonBox.ButtonRole.ActionRole
        )
        self._choose = buttons.addButton(
            CHOOSE_ANOTHER_GPU, QDialogButtonBox.ButtonRole.ActionRole
        )
        self._close = buttons.addButton(QDialogButtonBox.StandardButton.Close)
        self._pause.clicked.connect(self._pause_queue)
        self._choose.clicked.connect(self._choose_gpu)
        buttons.rejected.connect(self.reject)
        # Enter never pauses the queue. A dialog's default button is the one Enter
        # clicks, and a button that may become it by itself (auto-default) becomes it
        # when it is the first in the window or has the keyboard focus. Close is the
        # only one left that may, so it is the default when the window opens, whichever
        # button the platform gives the focus to.
        for button in (self._pause, self._choose, self._ok):
            button.setAutoDefault(False)
        set_available(self._pause, holder is not None, no_run_on(gpu))
        set_available(self._choose, bool(self._others), no_other_gpu_text(reading))
        self.set_buttons(buttons)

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

    # -- Choose another GPU -------------------------------------------------- #
    def _choose_gpu(self) -> None:
        others = list(self._others)
        run_busy(self, lambda: gpus.pick_free_gpu_among(others), self._offer)

    def _offer(self, free: int | None) -> None:
        """Show the other GPUs with ``free`` ticked, and OK."""
        self._free = free
        self._choice.set_value("any" if free is None else [free])
        self._choice_row.show()
        self._ok.setDefault(True)

    def _use_choice(self) -> None:
        value = self._choice.value()
        if value == "any":
            self.chosen_gpu = self._others[0] if self._free is None else self._free
        else:
            self.chosen_gpu = value[0]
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

    The run of the queue that is on the GPU and the computer's GPUs are read off the UI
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

    def facts() -> tuple[QueueEntry | None, GpuReading]:
        holder = gpu_memory_holder(gpu)  # off-thread
        return holder, gpu_state.read_gpus()  # off-thread

    def show(found: tuple[QueueEntry | None, GpuReading]) -> None:
        holder, reading = found
        if said is not None:
            said(gpu_memory_text(gpu, holder))
        dialog = GpuMemoryDialog(gpu, holder, reading, parent)
        dialog.exec()
        if dialog.chosen_gpu is not None:
            run_on_gpu(dialog.chosen_gpu)

    run_busy(parent, facts, show)
