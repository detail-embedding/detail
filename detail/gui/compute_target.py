"""The "which device do I run on" pair of rows, in one place.

A Backend combo and the GPUs a run may use appear on every form that launches real work:
detection, embedding, keypoint detect, Quick segment, and each stage of the Distill flows.
Nine copies had drifted apart: five repeated the same one-line "grey the device box unless
the backend is cuda" slot, two repeated the combo rebuild verbatim, and one forgot the
greying entirely, so its device number stayed live on a Mac.

:class:`ComputeTargetRow` is not a QWidget: it adds its two rows to the caller's
``QFormLayout`` so the labels keep the form's own label column. Build it, ``add_to`` a
form, then read ``compute_target()``.

**The GPUs row is the computer's GPUs, ticked** (``DESIGN_PLAN.md`` §6 *The compute
choice*; §15 *In the app*). :class:`GpuChoice` is one tick box ``Any free GPU``, the
default of ``ComputeChoice`` (the one model of the compute choice), then one for each GPU
of the one reading of the computer's GPUs (``core/gpu_state.read_gpus``), by the numbers
``nvidia-smi`` shows. It was a number box from 0 to 8 before, which offered GPUs the
computer does not have and named none of them.

**One reading for each window, taken off the UI thread.** Asking the driver can take a
while and can hang, so no row asks. A window's rows share one reading
(:func:`share_gpu_reading`): it is taken once, in a ``BackgroundCall``, and handed to
every row the window holds, found with ``findChildren(ComputeTargetRow)``. ``Dialog``
asks for it when it is shown; a GPUs row asks too when it is shown with no reading, which
covers a form that is not in a dialog (Quick segment) and a form built after its window
was shown (a launch window's form, when the module is changed). Until the reading lands a
row offers ``Any free GPU`` alone, which is also what it offers when the GPUs could not
be read.

**Labels and help are ``ComputeChoice``'s** (``configs/compute.py``), read through
``_pydantic_form.field_meta``: neither is written here, so the app, the command line's
``--backend`` and ``--device`` and the Python API cannot describe the choice differently.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from PyQt6.QtCore import QObject
from PyQt6.QtCore import Qt
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtGui import QResizeEvent
from PyQt6.QtGui import QShowEvent
from PyQt6.QtWidgets import QCheckBox
from PyQt6.QtWidgets import QComboBox
from PyQt6.QtWidgets import QFormLayout
from PyQt6.QtWidgets import QLabel
from PyQt6.QtWidgets import QWidget

from detail.configs.compute import ComputeChoice
from detail.core import gpu_state
from detail.core.dataclasses import ComputeTarget
from detail.core.gpu_state import GpuReading
from detail.core.gpu_state import GpuReadingState
from detail.core.utils import available_backends, best_supported_backend
from detail.gui._pydantic_form import field_meta
from detail.gui.flow import FlowLayout
from detail.gui.lifetime import discard
from detail.gui.status_color import MUTED, set_label_color
from detail.gui.workers import BackgroundCall

_ALL_BACKENDS = ["cuda", "mps", "cpu"]
#: The tick box that stands for ``ComputeChoice``'s ``gpus="any"``.
ANY_FREE_GPU_TEXT = "Any free GPU"
#: Why the GPUs row is greyed while the backend is not cuda (its tooltip).
GPUS_NEED_CUDA = "GPUs apply to the cuda backend."
_NONE_AVAILABLE = "(none available)"


def gpu_label(index: int, name: str) -> str:
    """A GPU's tick box: ``GPU 0 · NVIDIA RTX A6000``, by the number ``nvidia-smi`` shows."""
    return f"GPU {index} · {name}"


class GpuChoice(QWidget):
    """The GPUs a run may use: any free GPU, or the GPUs ticked.

    One tick box ``Any free GPU``, then one for each GPU of the reading it was given
    (:meth:`set_reading`), in a row that wraps. Ticking a GPU unticks ``Any free GPU``;
    ticking ``Any free GPU`` unticks the GPUs; unticking the last GPU ticks ``Any free
    GPU`` again, so there is always a choice. It starts on ``ComputeChoice``'s default.

    With no reading yet, and with one that lists no GPU by number (``NONE``,
    ``UNREADABLE``), only ``Any free GPU`` is offered; the reading's reason is beside it.

    ``leave_out`` names GPUs that are never offered, whatever a reading lists: the
    window an interactive tool opens when it runs out of memory on a GPU offers the
    others (``gui/gpu_memory.py``). Every form's row leaves none out.
    """

    #: The choice changed: by a click, by :meth:`set_value`, or because a reading took
    #: away a GPU that was ticked.
    changed = pyqtSignal()

    def __init__(
        self, parent: QWidget | None = None, *, leave_out: Iterable[int] = ()
    ) -> None:
        super().__init__(parent)
        self._left_out = frozenset(leave_out)
        self._flow = FlowLayout(self)
        self._flow.setContentsMargins(0, 0, 0, 0)
        self._any = QCheckBox(ANY_FREE_GPU_TEXT)
        self._any.toggled.connect(self._on_any_toggled)
        self._flow.addWidget(self._any)
        self._boxes: dict[int, QCheckBox] = {}
        self._reason: QLabel | None = None
        self._help = ""
        self._off_reason: str | None = None  # why it is greyed; None while it is not
        self._has_reading = False
        self._syncing = False
        self.set_value(
            ComputeChoice().gpus
        )  # the model's default, not one written here

    # -- the choice --------------------------------------------------------- #
    def value(self) -> Literal["any"] | list[int]:
        """``"any"``, or the numbers of the GPUs ticked, lowest first."""
        if self._any.isChecked():
            return "any"
        return sorted(index for index, box in self._boxes.items() if box.isChecked())

    def set_value(self, value: Literal["any"] | list[int]) -> None:
        """Tick ``Any free GPU`` or the GPUs numbered. A number the reading does not list
        has no tick box and is left out; with none left, the choice is any free GPU."""
        before = self.value()
        wanted = set() if value == "any" else {n for n in value if n in self._boxes}
        self._syncing = True
        for index, box in self._boxes.items():
            box.setChecked(index in wanted)
        self._any.setChecked(not wanted)
        self._syncing = False
        if self.value() != before:
            self.changed.emit()

    def gpu_numbers(self) -> list[int]:
        """The numbers of the GPUs offered, in the reading's order."""
        return list(self._boxes)

    # -- the reading -------------------------------------------------------- #
    def set_reading(self, reading: GpuReading) -> None:
        """Offer the GPUs of ``reading``: a tick box for each GPU of a ``READ`` reading,
        labelled ``GPU {index} · {name}``, but those this control leaves out. Any other
        reading lists no GPU by number; for ``NONE`` and ``UNREADABLE`` its reason is
        shown beside ``Any free GPU``. A GPU that was ticked and is still listed stays
        ticked."""
        self._has_reading = True
        before = self.value()
        ticked = set() if before == "any" else set(before)
        for box in self._boxes.values():
            self._flow.removeWidget(box)
            discard(box)
        self._boxes = {}
        if self._reason is not None:
            self._flow.removeWidget(self._reason)
            discard(self._reason)
            self._reason = None
        self._syncing = True
        if reading.state is GpuReadingState.READ:
            for gpu in reading.gpus:
                if gpu.index in self._left_out:
                    continue
                box = QCheckBox(gpu_label(gpu.index, gpu.name))
                box.setChecked(gpu.index in ticked)
                box.toggled.connect(self._on_gpu_toggled)
                self._flow.addWidget(box)
                self._boxes[gpu.index] = box
        reason = _reason(reading)
        if reason:
            self._reason = QLabel(reason)
            set_label_color(self._reason, MUTED)
            self._reason.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
            )
            # As tall as the tick box it sits beside, so the two read on one line.
            self._reason.setMinimumHeight(self._any.sizeHint().height())
            self._flow.addWidget(self._reason)
        self._any.setChecked(not any(box.isChecked() for box in self._boxes.values()))
        self._syncing = False
        self._sync_tooltips()
        self._fit_height()
        self.updateGeometry()
        if self.value() != before:
            self.changed.emit()

    def reason(self) -> str:
        """The text beside ``Any free GPU`` that says why no GPU is listed; ``""`` when
        GPUs are listed, and before a reading."""
        return self._reason.text() if self._reason is not None else ""

    def has_reading(self) -> bool:
        return self._has_reading

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 — Qt's name
        super().resizeEvent(event)
        self._fit_height()

    def _fit_height(self) -> None:
        """Ask for the height the tick boxes need at this width.

        A row that wraps is taller than its size hint, which is one line of everything.
        A form inside a window's scroll is sized from hints, so without this a window
        with two lines of GPUs was one line short, and every row of the form was
        squeezed to make it up (a wrapped note above lost its second line). The height
        is worked out from the width alone, so asking again settles.
        """
        needed = self._flow.heightForWidth(self.width())
        if needed != self.minimumHeight():
            self.setMinimumHeight(needed)

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802 — Qt's name
        """Shown with no reading yet: ask the window for its one reading. This is what
        reaches a form that is not in a ``Dialog``, and one built after its window was
        shown. It does nothing for a control no compute row holds."""
        super().showEvent(event)
        if not self._has_reading:
            share_gpu_reading(self.window())

    # -- help, and greyed with its reason ----------------------------------- #
    def set_help(self, text: str) -> None:
        """The tooltip of the control and of each tick box while it is available."""
        self._help = text
        self._sync_tooltips()

    def set_available(self, available: bool, reason: str) -> None:
        """Enable the control, or grey it with ``reason`` as the tooltip of every tick
        box (``sizing.set_available``'s rule, kept for tick boxes built later too)."""
        self._off_reason = None if available else reason
        self.setEnabled(available)
        self._sync_tooltips()

    def _sync_tooltips(self) -> None:
        tip = self._help if self._off_reason is None else self._off_reason
        self.setToolTip(tip)
        for box in (self._any, *self._boxes.values()):
            box.setToolTip(tip)

    # -- the ticks ---------------------------------------------------------- #
    def _on_any_toggled(self, checked: bool) -> None:
        if self._syncing:
            return
        self._syncing = True
        if checked:
            for box in self._boxes.values():
                box.setChecked(False)
        elif not any(box.isChecked() for box in self._boxes.values()):
            self._any.setChecked(True)  # nothing else is ticked: it cannot be unticked
        self._syncing = False
        if checked:
            self.changed.emit()

    def _on_gpu_toggled(self, _checked: bool) -> None:
        if self._syncing:
            return
        self._syncing = True
        self._any.setChecked(not any(box.isChecked() for box in self._boxes.values()))
        self._syncing = False
        self.changed.emit()


def _reason(reading: GpuReading) -> str:
    """Why a reading lists no GPU by number, for the label beside ``Any free GPU``: the
    reading's error, and for ``NONE`` the one sentence for a computer with no NVIDIA
    driver library. Nothing for a reading that was read, and for a Mac's."""
    if reading.state is GpuReadingState.NONE:
        return gpu_state.NO_DRIVER_LIBRARY
    if reading.state is GpuReadingState.UNREADABLE:
        return reading.error or ""
    return ""


def _with_prefix(prefix: str, label: str) -> str:
    """A row's label: the model's (``Backend:``), or, for one of several targets on a
    form, after its stage (``Label backend:``, ``Train GPUs:``). A label that starts
    with an abbreviation keeps its capitals."""
    if not prefix:
        return f"{label}:"
    lowered = label if label[:2].isupper() else label[:1].lower() + label[1:]
    return f"{prefix} {lowered}:"


class ComputeTargetRow(QObject):
    """The Backend row and the GPUs row.

    A QObject parented to its Backend combo, so a window finds every row it holds with
    ``findChildren(ComputeTargetRow)`` and hands each the one reading of the computer's
    GPUs (:func:`share_gpu_reading`).

    Starts on the best backend this machine has, and on ``ComputeChoice``'s default for
    the GPUs: any free GPU. Call ``set_backends`` when the choice narrows to what a
    selected model supports; leave it alone for a form that offers all three.

    **Where a run runs is not restored by Start from** (``gui/modules/detection.py``,
    ``load_config``): it belongs to the computer the user sits at, not to the run being
    copied, so a pick leaves the row on any free GPU.
    """

    def __init__(self) -> None:
        super().__init__()
        self.backend = QComboBox()
        self.setParent(self.backend)
        self.gpus = GpuChoice()
        self._form: QFormLayout | None = None
        self._reading: GpuReading | None = None
        self._supported: list[str] = list(_ALL_BACKENDS)
        self.backend.setToolTip(field_meta(ComputeChoice, "backend")["help"])
        self.gpus.set_help(field_meta(ComputeChoice, "gpus")["help"])
        self.backend.currentTextChanged.connect(self._sync_gpus_row)
        self.set_backends(_ALL_BACKENDS)
        # A Mac's reading asks no driver and reads no file, so it is taken here: the GPUs
        # row is never shown there, not shown and then hidden.
        at_once = gpu_state.reading_without_asking()
        if at_once is not None:
            self.set_reading(at_once)

    def add_to(self, form: QFormLayout, prefix: str = "") -> None:
        """Add the two rows. ``prefix`` distinguishes several targets on one form (the
        Distill dialog labels its stages "Label" and "Train")."""
        backend = field_meta(ComputeChoice, "backend")
        gpus = field_meta(ComputeChoice, "gpus")
        backend_label = QLabel(_with_prefix(prefix, backend["label"]))
        backend_label.setToolTip(backend["help"])
        gpus_label = QLabel(_with_prefix(prefix, gpus["label"]))
        gpus_label.setToolTip(gpus["help"])
        form.addRow(backend_label, self.backend)
        form.addRow(gpus_label, self.gpus)
        self._form = form
        self._sync_gpus_row()

    def set_backends(self, backends: list[str]) -> None:
        """Offer the ones ``backends`` and this machine have in common, fastest selected.

        The intersection is the point. Offering a component's own list unfiltered put
        ``cuda`` in front of a Mac user for a cuda-only model, and Qt made it stick:
        ``best_supported_backend(["cuda"])`` falls back to ``"cpu"``, and
        ``setCurrentText("cpu")`` on a combo holding only ``"cuda"`` is a no-op, so the
        form sat on a device that does not exist here with its index box live.

        Nothing in common leaves a disabled placeholder — the caller is expected to have
        blocked the run already, by the same reasoning that left nothing to offer.
        """
        self._supported = list(backends)
        usable = [b for b in backends if b in available_backends()]
        self.backend.blockSignals(True)
        self.backend.clear()
        if usable:
            self.backend.addItems(usable)
            self.backend.setCurrentText(best_supported_backend(usable))
        else:
            self.backend.addItem(_NONE_AVAILABLE)
        self.backend.setEnabled(bool(usable))
        self.backend.blockSignals(False)
        self._sync_gpus_row()

    def current_backend(self) -> str:
        return self.backend.currentText() if self.backend.isEnabled() else ""

    def compute_target(self) -> ComputeTarget:
        """The target the two rows name, built by ``ComputeChoice``: on cuda, any free
        GPU or the GPUs ticked, by the reading's numbers (the ones ``nvidia-smi``
        shows). Any other backend names no GPU, whatever is ticked in the greyed row."""
        backend = self.current_backend()
        if not backend:
            # Nothing this computer has can run the component, which is not a choice
            # ``ComputeChoice`` can hold: the form has already blocked the run.
            return ComputeTarget("", None, None, None)
        gpus = self.gpus.value() if backend == "cuda" else "any"
        return ComputeChoice(backend=backend, gpus=gpus).to_target(self._supported)

    def choose_gpu(self, gpu_index: int) -> None:
        """Tick one GPU of the GPUs row, and no other: what *Choose another GPU* does
        to the form of the tool that ran out of GPU memory (``gui/gpu_memory.py``), so
        the form shows where the tool runs now. A GPU the row does not list leaves the
        row as it was."""
        if gpu_index in self.gpus.gpu_numbers():
            self.gpus.set_value([gpu_index])

    def set_reading(self, reading: GpuReading) -> None:
        """Show ``reading``'s GPUs in the GPUs row. On a Mac (``SKIPPED``) the row is
        hidden: cuda is never offered there."""
        self._reading = reading
        self.gpus.set_reading(reading)
        self._sync_gpus_row()

    def has_reading(self) -> bool:
        return self._reading is not None

    def _sync_gpus_row(self) -> None:
        # Greyed rather than hidden while another backend is chosen: the Backend combo is
        # one click away. Hidden only where cuda is never offered.
        self.gpus.set_available(self.backend.currentText() == "cuda", GPUS_NEED_CUDA)
        if self._form is None:
            return
        on_a_mac = (
            self._reading is not None and self._reading.state is GpuReadingState.SKIPPED
        )
        if self.gpus.isHidden() != on_a_mac:
            _set_row_visible(self._form, self.gpus, not on_a_mac)
            _recount_section(self.gpus)


def _set_row_visible(form: QFormLayout, field: QWidget, visible: bool) -> None:
    """Show or hide ``field``'s whole row of ``form``, its label included."""
    if hasattr(form, "setRowVisible"):
        form.setRowVisible(field, visible)
        return
    field.setVisible(visible)  # older Qt: hide the field and its label
    label = form.labelForField(field)
    if label is not None:
        label.setVisible(visible)


def _recount_section(widget: QWidget) -> None:
    """Tell the Advanced Settings section ``widget`` sits in, if any, that a row of it was
    shown or hidden: its header counts the rows on offer."""
    from detail.gui.forms import AdvancedSection

    parent = widget.parentWidget()
    while parent is not None:
        if isinstance(parent, AdvancedSection):
            parent.rows_changed()
            return
        parent = parent.parentWidget()


# --------------------------------------------------------------------------- #
# one reading for each window
# --------------------------------------------------------------------------- #
class _WindowGpus(QObject):
    """One window's reading of the computer's GPUs: taken once, off the UI thread, and
    handed to every compute row the window holds.

    A child of the window, so it dies with it and a reading that lands afterwards is
    dropped (it is the ``receiver`` of its ``BackgroundCall``).

    A reading is kept for the life of the window, but for one that could not be read
    (``UNREADABLE``): a driver that would not answer may answer later, so it is taken
    again when a row that has no reading yet asks, and the answer goes to every row. A
    row that was handed a reading never asks again, so nothing reads in a loop.
    """

    def __init__(self, window: QWidget) -> None:
        super().__init__(window)
        self._window = window
        self._reading: GpuReading | None = None
        self._call: BackgroundCall | None = None

    def share(self) -> None:
        """Hand the window's reading to every row; take it first when there is none."""
        kept = self._reading
        if kept is not None and kept.state is not GpuReadingState.UNREADABLE:
            # Only to the rows built since it was taken: a row that has it keeps its
            # tick boxes as they are.
            self._hand_out(kept, to_all=False)
            return
        if self._call is not None:
            return  # one read at a time: the rows that ask meanwhile get its answer
        call = BackgroundCall(gpu_state.read_gpus, receiver=self)
        self._call = call
        call.done.connect(self._landed)
        call.failed.connect(self._failed)
        call.start()

    def _landed(self, reading: GpuReading) -> None:
        self._call = None
        self._reading = reading
        self._hand_out(reading, to_all=True)

    def _failed(self, exc: BaseException) -> None:
        # Only a broken test seam raises (``read_gpus``): shown as a reading that could
        # not be read, with what was wrong, never as a computer with no GPU.
        self._landed(GpuReading(GpuReadingState.UNREADABLE, error=str(exc)))

    def _hand_out(self, reading: GpuReading, *, to_all: bool) -> None:
        for row in self._window.findChildren(ComputeTargetRow):
            if to_all or not row.has_reading():
                row.set_reading(reading)


def share_gpu_reading(widget: QWidget) -> None:
    """Give the compute rows of ``widget``'s window the window's one reading of the
    computer's GPUs, taking it off the UI thread the first time.

    ``widget`` is the window, or the part of it just shown (a page). Nothing is read
    for one that holds no compute row. Safe to call again: a window reads once, and a
    row built since the last call is handed the reading already taken.
    """
    if not widget.findChildren(ComputeTargetRow):
        return
    window = widget.window()
    holder = window.findChild(
        _WindowGpus, options=Qt.FindChildOption.FindDirectChildrenOnly
    )
    if holder is None:
        holder = _WindowGpus(window)
    holder.share()
