"""The app's GPUs control: any free GPU, or a tick box for each GPU the computer has
(#287), on every form that embeds a compute row.

**The class: a surface that spells the compute choice its own way.** The choice is written
once, in ``configs/compute.py::ComputeChoice``: its default (any free GPU), its labels and
its help. The computer's GPUs are read once, by ``core/gpu_state.read_gpus``, and every
GPU number Detail shows is that reading's: the number ``nvidia-smi`` shows.

The app's row (``gui/compute_target.py::ComputeTargetRow``) has gone wrong in each of
these ways. It had a number box that started at 0, so every run started from the app
named GPU 0 as a number somebody chose, while the same run from the command line asked
for any free GPU (#285). It offered the numbers 0 to 8 whatever the computer had, and its
labels and help were written in the widget.

**How it is held.**

- The control (:class:`GpuChoice`) offers ``Any free GPU`` and the reading's GPUs and
  nothing else, and its ticks always name a choice.
- The row takes its labels and help from ``ComputeChoice``, and builds its target through
  it.
- A window reads the GPUs once, off the UI thread, for every row it holds.
- Every embedder is built here as the app builds it, found by a scan for
  ``ComputeTargetRow()``, so a new one fails until it is added to the table. Two more
  scans keep a form from building the row another way or reaching into its controls,
  each with a negative case.
"""

from __future__ import annotations

import ast
import os
import pathlib
import threading

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QCheckBox  # noqa: E402
from PyQt6.QtWidgets import QFormLayout  # noqa: E402
from PyQt6.QtWidgets import QLabel  # noqa: E402
from PyQt6.QtWidgets import QToolButton  # noqa: E402
from PyQt6.QtWidgets import QWidget  # noqa: E402

import detail  # noqa: E402
from detail.api.experiment import Experiment  # noqa: E402
from detail.configs.compute import ComputeChoice  # noqa: E402
from detail.core import gpu_state  # noqa: E402
from detail.core.dataclasses import ComputeTarget  # noqa: E402
from detail.core.gpu_state import GpuReading  # noqa: E402
from detail.core.gpu_state import GpuReadingState  # noqa: E402
from detail.core.gpu_state import GpuState  # noqa: E402
from detail.gui import compute_target  # noqa: E402
from detail.gui import modules as _gui_modules  # noqa: E402,F401 (registers UIs)
from detail.gui import workers  # noqa: E402
from detail.gui._pydantic_form import field_meta  # noqa: E402
from detail.gui.compute_target import ANY_FREE_GPU_TEXT  # noqa: E402
from detail.gui.compute_target import GPUS_NEED_CUDA  # noqa: E402
from detail.gui.compute_target import ComputeTargetRow  # noqa: E402
from detail.gui.compute_target import GpuChoice  # noqa: E402
from detail.gui.compute_target import share_gpu_reading  # noqa: E402
from detail.gui.dialog import Dialog  # noqa: E402
from detail.gui.forms import AdvancedSection  # noqa: E402
from detail.gui.modules.registry import GUI_MODULES  # noqa: E402
from detail.gui.status_color import MUTED  # noqa: E402
from detail.gui.tools.registry import TOOL_GUIS  # noqa: E402
from detail.gui.tools.registry import import_tool_uis  # noqa: E402
from tests import gpu_readings  # noqa: E402
from tests.gui.conftest import drain_until  # noqa: E402

_GUI = pathlib.Path(detail.__file__).parent / "gui"
_ROW_FILE = "compute_target.py"
ANY_FREE_GPU = ComputeTarget("cuda", None, None, None, any_free_gpu=True)

#: Where the rendered forms go, when the author asks for them.
_RENDER_DIR = os.environ.get("DETAIL_COMPUTE_ROW_RENDER_DIR")

A6000 = "NVIDIA RTX A6000"
RTX2080 = "NVIDIA GeForce RTX 2080 Ti"


def _gpu(index: int, name: str = A6000) -> GpuState:
    return GpuState(
        index=index,
        uuid=gpu_readings.uuid(index),
        name=name,
        memory_total_bytes=48 * gpu_readings.GIB,
        memory_used_bytes=0,
        display_memory_bytes=0,
        compute_processes=(),
    )


TWO_GPUS = GpuReading(GpuReadingState.READ, gpus=(_gpu(0), _gpu(1, RTX2080)))
NO_DRIVER = GpuReading(GpuReadingState.NONE, error=gpu_state.NO_DRIVER_LIBRARY)
LOST = GpuReading(GpuReadingState.UNREADABLE, error="GPU is lost")
A_MAC = GpuReading(GpuReadingState.SKIPPED, gpus=(_gpu(0, "Apple GPU"),))


def _use_two_gpus(monkeypatch, tmp_path) -> None:
    """Make the test's computer one with two GPUs, for a reading a window takes itself."""
    gpu_readings.use(
        monkeypatch,
        tmp_path,
        gpu_readings.gpu(0, name=A6000),
        gpu_readings.gpu(1, name=RTX2080),
    )


def _box_texts(choice: GpuChoice) -> list[str]:
    """The control's tick boxes, in the order they are laid out."""
    return [box.text() for box in choice.findChildren(QCheckBox) if not box.isHidden()]


def _box(choice: GpuChoice, text: str) -> QCheckBox:
    return next(
        box
        for box in choice.findChildren(QCheckBox)
        if box.text() == text and not box.isHidden()
    )


class _Count:
    """How many times a signal fired."""

    def __init__(self, signal) -> None:
        self.n = 0
        signal.connect(self._bump)

    def _bump(self, *_args) -> None:
        self.n += 1


# --------------------------------------------------------------------------- #
# the control
# --------------------------------------------------------------------------- #
def test_the_control_starts_on_any_free_gpu_the_models_default(qapp):
    """What it shows before any reading is ``ComputeChoice``'s default and nothing else:
    no GPU is offered that nobody has read."""
    assert ComputeChoice().gpus == "any"
    choice = GpuChoice()
    assert _box_texts(choice) == [ANY_FREE_GPU_TEXT] == ["Any free GPU"]
    assert _box(choice, ANY_FREE_GPU_TEXT).isChecked()
    assert choice.value() == "any"
    assert choice.reason() == ""


def test_a_reading_of_two_gpus_shows_a_tick_box_for_each_by_its_number(qapp):
    choice = GpuChoice()
    choice.set_reading(TWO_GPUS)
    assert _box_texts(choice) == [
        "Any free GPU",
        "GPU 0 · NVIDIA RTX A6000",
        "GPU 1 · NVIDIA GeForce RTX 2080 Ti",
    ]
    assert choice.value() == "any"  # a reading changes what is offered, not the choice
    assert choice.gpu_numbers() == [0, 1]
    assert choice.reason() == ""


def test_the_tick_boxes_carry_the_readings_numbers_not_their_positions(qapp):
    """A computer whose driver lists GPUs 0 and 2 offers 0 and 2: the number ticked is
    the one ``nvidia-smi`` shows, never where the box sits in the row."""
    choice = GpuChoice()
    choice.set_reading(GpuReading(GpuReadingState.READ, gpus=(_gpu(0), _gpu(2))))
    _box(choice, "GPU 2 · NVIDIA RTX A6000").click()
    assert choice.value() == [2]


def test_ticking_a_gpu_unticks_any_free_gpu_and_the_reverse(qapp):
    choice = GpuChoice()
    choice.set_reading(TWO_GPUS)
    changed = _Count(choice.changed)
    any_free = _box(choice, ANY_FREE_GPU_TEXT)
    gpu0 = _box(choice, "GPU 0 · NVIDIA RTX A6000")
    gpu1 = _box(choice, "GPU 1 · NVIDIA GeForce RTX 2080 Ti")

    gpu1.click()
    assert not any_free.isChecked()
    assert choice.value() == [1] and changed.n == 1
    gpu0.click()
    assert choice.value() == [0, 1] and changed.n == 2  # lowest first, not click order
    any_free.click()
    assert any_free.isChecked() and not gpu0.isChecked() and not gpu1.isChecked()
    assert choice.value() == "any" and changed.n == 3


def test_unticking_the_last_gpu_ticks_any_free_gpu_again(qapp):
    choice = GpuChoice()
    choice.set_reading(TWO_GPUS)
    any_free = _box(choice, ANY_FREE_GPU_TEXT)
    gpu0 = _box(choice, "GPU 0 · NVIDIA RTX A6000")
    gpu1 = _box(choice, "GPU 1 · NVIDIA GeForce RTX 2080 Ti")
    gpu0.click()
    gpu1.click()
    gpu0.click()  # one left: any free GPU stays unticked
    assert choice.value() == [1] and not any_free.isChecked()
    gpu1.click()  # the last one
    assert any_free.isChecked() and choice.value() == "any"


def test_any_free_gpu_cannot_be_unticked_while_nothing_else_is(qapp):
    """There is always a choice: unticking the only ticked box would leave none."""
    choice = GpuChoice()
    choice.set_reading(TWO_GPUS)
    changed = _Count(choice.changed)
    _box(choice, ANY_FREE_GPU_TEXT).click()
    assert _box(choice, ANY_FREE_GPU_TEXT).isChecked()
    assert choice.value() == "any" and changed.n == 0


@pytest.mark.parametrize(
    ("reading", "reason"),
    [
        (NO_DRIVER, "no NVIDIA driver library (NVML) was found"),
        (LOST, "GPU is lost"),
        # A reading that says only "none" still says why: the one sentence for it.
        (GpuReading(GpuReadingState.NONE), "no NVIDIA driver library (NVML) was found"),
    ],
    ids=["none", "unreadable", "none with no error"],
)
def test_a_reading_with_no_gpus_offers_any_free_gpu_alone_with_its_reason(
    qapp, reading, reason
):
    host = QWidget()
    form = QFormLayout(host)
    choice = GpuChoice()
    choice.set_reading(TWO_GPUS)
    _box(choice, "GPU 1 · NVIDIA GeForce RTX 2080 Ti").click()
    form.addRow("GPUs:", choice)
    choice.set_reading(reading)  # the GPUs it listed are gone, and so is the tick
    host.resize(640, 80)
    host.show()
    qapp.processEvents()
    assert _box_texts(choice) == ["Any free GPU"]
    assert choice.value() == "any"
    assert choice.reason() == reason
    label = next(lb for lb in choice.findChildren(QLabel) if lb.text() == reason)
    assert label.isVisible()
    assert label.palette().color(label.foregroundRole()) == MUTED
    any_free = _box(choice, ANY_FREE_GPU_TEXT)
    # Beside the tick box: on its line, to its right.
    assert label.geometry().left() >= any_free.geometry().right()
    assert label.geometry().top() < any_free.geometry().bottom()
    host.close()


@pytest.mark.parametrize(
    "reading",
    [A_MAC, GpuReading(GpuReadingState.READ)],
    ids=["a Mac", "a driver that lists no GPU"],
)
def test_a_reading_that_lists_no_gpu_by_number_offers_none(qapp, reading):
    """A Mac's GPU is not a CUDA device, so it gets no tick box, and neither it nor a
    driver that answered with no GPU has a reason to give."""
    choice = GpuChoice()
    choice.set_reading(reading)
    assert _box_texts(choice) == ["Any free GPU"]
    assert choice.reason() == ""


def test_set_value_ticks_the_gpus_named_and_leaves_out_one_not_listed(qapp):
    choice = GpuChoice()
    choice.set_reading(TWO_GPUS)
    changed = _Count(choice.changed)
    choice.set_value([1])
    assert choice.value() == [1] and changed.n == 1
    assert not _box(choice, ANY_FREE_GPU_TEXT).isChecked()
    choice.set_value([1])  # no change: nothing is announced
    assert changed.n == 1
    choice.set_value([1, 7])  # this computer has no GPU 7
    assert choice.value() == [1]
    choice.set_value([7])
    assert choice.value() == "any" and _box(choice, ANY_FREE_GPU_TEXT).isChecked()
    choice.set_value([0, 1])
    choice.set_value("any")
    assert choice.value() == "any"


def test_a_gpu_the_control_leaves_out_is_never_offered_nor_ticked(qapp):
    """The window an interactive tool opens when it runs out of memory on a GPU offers
    the others (``gui/gpu_memory.py``). A GPU left out has no tick box under any
    reading, and cannot be ticked by number; every form's control leaves none out."""
    choice = GpuChoice(leave_out=[0])
    choice.set_reading(TWO_GPUS)
    assert _box_texts(choice) == ["Any free GPU", "GPU 1 · NVIDIA GeForce RTX 2080 Ti"]
    assert choice.gpu_numbers() == [1]
    choice.set_value([0, 1])
    assert choice.value() == [1]
    choice.set_value([0])
    assert choice.value() == "any"
    choice.set_reading(TWO_GPUS)  # read again: still left out
    assert choice.gpu_numbers() == [1]

    every = GpuChoice()
    every.set_reading(TWO_GPUS)
    assert every.gpu_numbers() == [0, 1]


def test_a_row_can_be_told_to_tick_one_gpu_and_no_other(qapp):
    """What *Choose another GPU* does to the form of the tool that ran out of GPU
    memory: the row shows where the tool runs now. A GPU the row does not list leaves
    it as it was."""
    _host, _form, row = _row_in_a_form()
    row.set_reading(TWO_GPUS)
    row.backend.setCurrentText("cuda")
    assert row.compute_target() == ANY_FREE_GPU
    row.choose_gpu(1)
    assert row.compute_target() == ComputeTarget("cuda", [1], None, None)
    row.choose_gpu(0)
    assert row.compute_target() == ComputeTarget("cuda", [0], None, None)
    row.choose_gpu(7)
    assert row.compute_target() == ComputeTarget("cuda", [0], None, None)


def test_a_new_reading_keeps_the_ticks_of_the_gpus_it_still_lists(qapp):
    choice = GpuChoice()
    choice.set_reading(TWO_GPUS)
    choice.set_value([0, 1])
    changed = _Count(choice.changed)
    choice.set_reading(TWO_GPUS)
    assert choice.value() == [0, 1] and changed.n == 0
    choice.set_reading(GpuReading(GpuReadingState.READ, gpus=(_gpu(1, RTX2080),)))
    assert choice.value() == [1] and changed.n == 1
    choice.set_reading(LOST)
    assert choice.value() == "any" and changed.n == 2


def test_greyed_every_tick_box_says_why_and_available_they_carry_the_help(qapp):
    """The rule for a greyed button (``requirements.a_disabled_button_says_why``) holds
    for each tick box, the ones a later reading builds included."""
    choice = GpuChoice()
    choice.set_help("which GPUs")
    choice.set_available(False, "not now")
    choice.set_reading(TWO_GPUS)  # built while greyed
    boxes = choice.findChildren(QCheckBox)
    assert len(boxes) == 3
    for box in boxes:
        assert not box.isEnabled() and box.toolTip() == "not now"
    choice.set_available(True, "")
    for box in choice.findChildren(QCheckBox):
        assert box.isEnabled() and box.toolTip() == "which GPUs"


# --------------------------------------------------------------------------- #
# the row
# --------------------------------------------------------------------------- #
def _row_in_a_form(prefix: str = "") -> tuple[QWidget, QFormLayout, ComputeTargetRow]:
    host = QWidget()
    form = QFormLayout(host)
    row = ComputeTargetRow()
    row.add_to(form, prefix=prefix)
    return host, form, row


def _label_texts(form: QFormLayout) -> list[str]:
    return [
        form.itemAt(i, QFormLayout.ItemRole.LabelRole).widget().text()
        for i in range(form.rowCount())
    ]


def test_the_row_starts_on_any_free_gpu_the_models_default(qapp):
    """What it shows and what it hands a run are ``ComputeChoice``'s default, not a
    second default written in the widget."""
    row = ComputeTargetRow()
    assert row.backend.currentText() == "cuda"
    assert row.gpus.value() == "any"
    assert row.gpus.isEnabled()
    assert row.compute_target() == ComputeChoice(backend="cuda").to_target(["cuda"])
    assert row.compute_target() == ANY_FREE_GPU


def test_the_rows_labels_and_help_are_the_models(qapp):
    """Neither is written in the widget: the labels are ``ComputeChoice``'s with a
    colon, the help is its descriptions, and the hand-written ``?`` is gone."""
    backend = field_meta(ComputeChoice, "backend")
    gpus = field_meta(ComputeChoice, "gpus")
    assert (backend["label"], gpus["label"]) == ("Backend", "GPUs")
    host, form, row = _row_in_a_form()
    assert _label_texts(form) == [f"{backend['label']}:", f"{gpus['label']}:"]
    assert _label_texts(form) == ["Backend:", "GPUs:"]
    labels = [
        form.itemAt(i, QFormLayout.ItemRole.LabelRole).widget() for i in range(2)
    ]  # fmt: skip
    assert backend["help"] and gpus["help"]
    assert labels[0].toolTip() == row.backend.toolTip() == backend["help"]
    assert labels[1].toolTip() == row.gpus.toolTip() == gpus["help"]
    for box in row.gpus.findChildren(QCheckBox):
        assert box.toolTip() == gpus["help"]
    assert host.findChildren(QToolButton) == []


def test_with_a_prefix_the_labels_name_the_stage(qapp):
    _host, form, _row = _row_in_a_form(prefix="Label")
    assert _label_texts(form) == ["Label backend:", "Label GPUs:"]
    _host, form, _row = _row_in_a_form(prefix="Train")
    assert _label_texts(form) == ["Train backend:", "Train GPUs:"]


def test_any_free_gpu_hands_the_run_no_gpu_number(qapp):
    row = ComputeTargetRow()
    row.set_reading(TWO_GPUS)
    target = row.compute_target()
    assert (target.any_free_gpu, target.device_indices) == (True, None)
    assert target == ANY_FREE_GPU


def test_ticked_gpus_hand_the_run_their_numbers(qapp):
    row = ComputeTargetRow()
    row.set_reading(TWO_GPUS)
    _box(row.gpus, "GPU 1 · NVIDIA GeForce RTX 2080 Ti").click()
    target = row.compute_target()
    assert (target.any_free_gpu, target.device_indices) == (False, [1])
    assert target == ComputeTarget("cuda", [1], None, None)
    assert target == ComputeChoice(backend="cuda", gpus=[1]).to_target(["cuda"])
    _box(row.gpus, "GPU 0 · NVIDIA RTX A6000").click()
    assert row.compute_target() == ComputeTarget("cuda", [0, 1], None, None)


@pytest.mark.parametrize("backend", ["mps", "cpu"])
def test_another_backend_greys_the_gpus_row_and_names_no_gpu(qapp, backend):
    """GPUs are for cuda only. Greyed, not hidden, with the reason on every tick box;
    and a run on a Mac's GPU or on the CPU holds no GPU number, whatever is ticked."""
    host, form, row = _row_in_a_form()
    row.set_reading(TWO_GPUS)
    _box(row.gpus, "GPU 1 · NVIDIA GeForce RTX 2080 Ti").click()
    row.backend.setCurrentText(backend)
    assert not row.gpus.isEnabled()
    assert not row.gpus.isHidden() and form.isRowVisible(row.gpus)
    assert GPUS_NEED_CUDA == "GPUs apply to the cuda backend."
    assert row.gpus.toolTip() == GPUS_NEED_CUDA
    for box in row.gpus.findChildren(QCheckBox):
        assert not box.isEnabled() and box.toolTip() == GPUS_NEED_CUDA
    assert row.compute_target() == ComputeTarget(backend, None, None, None)

    row.backend.setCurrentText("cuda")  # back: live again, the tick as it was left
    assert row.gpus.isEnabled()
    assert row.gpus.toolTip() == field_meta(ComputeChoice, "gpus")["help"]
    assert row.compute_target() == ComputeTarget("cuda", [1], None, None)


def test_a_computer_with_no_backend_in_common_hands_over_no_gpu(qapp):
    row = ComputeTargetRow()
    row.set_backends([])
    assert row.compute_target() == ComputeTarget("", None, None, None)
    assert not row.gpus.isEnabled() and row.gpus.toolTip() == GPUS_NEED_CUDA


def test_a_macs_reading_hides_the_gpus_row_label_and_all(qapp):
    """cuda is never offered on a Mac, so the row is not shown there at all."""
    host, form, row = _row_in_a_form()
    row.set_reading(TWO_GPUS)  # it has its reading, so showing it asks for none
    host.show()
    qapp.processEvents()
    label = form.labelForField(row.gpus)
    assert row.gpus.isVisible() and label.isVisible()
    row.set_reading(A_MAC)
    qapp.processEvents()
    assert not row.gpus.isVisible() and not label.isVisible()
    assert not form.isRowVisible(row.gpus)
    assert row.backend.isVisible()  # the Backend row stays
    assert row.compute_target().device_indices is None
    row.set_reading(TWO_GPUS)  # and it comes back for a reading with GPUs
    qapp.processEvents()
    assert row.gpus.isVisible() and label.isVisible()
    host.close()


def test_on_a_mac_the_gpus_row_is_never_shown_and_nothing_is_read(
    qapp, monkeypatch, real_machine
):
    """A Mac's reading asks no driver and reads no file, so the row takes it as it is
    built: the GPUs row is hidden from the first paint, and no thread is started."""
    monkeypatch.setattr("detail.core.utils.cuda_available", lambda: False)
    monkeypatch.setattr("detail.core.utils.mps_available", lambda: True)
    monkeypatch.delenv(gpu_state.STATE_FILE_ENV)
    monkeypatch.setattr(gpu_state, "_platform", lambda: "darwin")
    monkeypatch.setattr(gpu_state, "_machine", lambda: "arm64")
    started = []
    monkeypatch.setattr(
        compute_target.BackgroundCall, "start", lambda self: started.append(self)
    )
    host, form, row = _row_in_a_form()
    assert row.has_reading()
    assert not form.isRowVisible(row.gpus)
    host.show()
    qapp.processEvents()
    assert not row.gpus.isVisible()
    assert row.backend.currentText() == "mps"
    assert row.compute_target() == ComputeTarget("mps", None, None, None)
    assert started == []
    host.close()


def test_hiding_the_gpus_row_is_counted_by_its_advanced_section(qapp):
    """A hidden row is not a setting on offer, so "Advanced Settings (N)" drops it."""
    section = AdvancedSection()
    row = ComputeTargetRow()
    row.add_to(section.form())
    section.snapshot()
    assert "(2)" in section._header.text()
    row.set_reading(A_MAC)
    assert "(1)" in section._header.text()


def test_a_ticked_gpu_reads_as_a_changed_advanced_setting(qapp):
    section = AdvancedSection()
    row = ComputeTargetRow()
    row.add_to(section.form())
    row.set_reading(TWO_GPUS)
    section.snapshot()
    assert section.changed_count() == 0
    _box(row.gpus, "GPU 0 · NVIDIA RTX A6000").click()
    assert section.changed_count() == 1
    assert "1 changed" in section._header.text()


def test_a_window_finds_every_row_it_holds(qapp):
    """The row is a QObject parented to its Backend combo, which is how a window hands
    each of its rows the one reading."""
    host = QWidget()
    form = QFormLayout(host)
    label, train = ComputeTargetRow(), ComputeTargetRow()
    label.add_to(form, prefix="Label")
    train.add_to(form, prefix="Train")
    assert label.parent() is label.backend
    assert set(host.findChildren(ComputeTargetRow)) == {label, train}


# --------------------------------------------------------------------------- #
# one reading for each window, off the UI thread
# --------------------------------------------------------------------------- #
@pytest.fixture
def reads(monkeypatch):
    """Every call of ``read_gpus``, as the thread it ran on; the reading is the real one
    (the test's state file)."""
    real = gpu_state.read_gpus
    calls: list[threading.Thread] = []

    def counted():
        calls.append(threading.current_thread())
        return real()

    monkeypatch.setattr(gpu_state, "read_gpus", counted)
    return calls


def _all_read(host) -> bool:
    rows = host.findChildren(ComputeTargetRow)
    return bool(rows) and all(row.has_reading() for row in rows)


def test_a_window_with_several_rows_reads_the_gpus_once_off_the_ui_thread(
    qapp, monkeypatch, tmp_path, reads
):
    """Distill: a Label and a Train row for each kind of model, four rows in one
    window. Shown, the window takes one reading on a thread of its own and every row
    shows it."""
    from detail.gui.fit import DistillDialog

    _use_two_gpus(monkeypatch, tmp_path)
    dialog = DistillDialog(Experiment.create("p", tmp_path / "experiment"))
    rows = dialog.findChildren(ComputeTargetRow)
    assert len(rows) == 4
    assert reads == []  # building a window reads nothing
    assert not any(row.has_reading() for row in rows)
    dialog.show()
    drain_until(qapp, lambda: _all_read(dialog))
    assert len(reads) == 1
    assert reads[0] is not threading.main_thread()
    for row in rows:
        assert row.gpus.gpu_numbers() == [0, 1]
    # Opening Advanced settings, where the rows are, asks for nothing more.
    for section in dialog.findChildren(AdvancedSection):
        section.set_expanded(True)
    qapp.processEvents()
    assert len(reads) == 1
    dialog.close()


def test_a_row_built_after_the_window_was_shown_gets_the_reading_already_taken(
    qapp, monkeypatch, tmp_path, reads
):
    """A launch window builds a new form when the module is changed. Its row shows the
    window's reading as soon as it is on screen, with no second read."""
    _use_two_gpus(monkeypatch, tmp_path)
    dialog = Dialog()
    form = QFormLayout()
    dialog.body().addLayout(form)
    first = ComputeTargetRow()
    first.add_to(form)
    dialog.show()
    drain_until(qapp, first.has_reading)
    qapp.processEvents()  # the tick boxes a reading builds are shown a turn later
    _box(first.gpus, "GPU 0 · NVIDIA RTX A6000").click()
    kept = _box(first.gpus, "GPU 0 · NVIDIA RTX A6000")

    late = ComputeTargetRow()
    late.add_to(form)
    qapp.processEvents()  # the new rows are shown: the GPUs row asks its window
    assert late.has_reading() and late.gpus.gpu_numbers() == [0, 1]
    assert len(reads) == 1
    # The row that already had the reading keeps its tick boxes and its tick.
    assert _box(first.gpus, "GPU 0 · NVIDIA RTX A6000") is kept and kept.isChecked()
    dialog.close()


def test_a_form_that_is_not_in_a_dialog_reads_when_its_gpus_row_is_shown(
    qapp, monkeypatch, tmp_path, reads
):
    _use_two_gpus(monkeypatch, tmp_path)
    host, _form, row = _row_in_a_form()
    assert reads == []
    host.show()
    drain_until(qapp, row.has_reading)
    assert len(reads) == 1 and reads[0] is not threading.main_thread()
    assert row.gpus.gpu_numbers() == [0, 1]
    host.close()


def test_a_page_asks_for_its_rows_before_they_are_on_screen(
    qapp, monkeypatch, tmp_path, reads
):
    """``share_gpu_reading`` is what the shell calls for a page and ``Dialog`` for
    itself: the rows are read for even while Advanced settings, where they sit, is
    closed. A widget with no compute row reads nothing."""
    _use_two_gpus(monkeypatch, tmp_path)
    plain = QWidget()
    share_gpu_reading(plain)
    assert reads == [] and not plain.findChildren(compute_target._WindowGpus)

    host = QWidget()
    section = AdvancedSection(host)  # collapsed: its rows are not shown
    row = ComputeTargetRow()
    row.add_to(section.form())
    host.show()
    qapp.processEvents()
    assert reads == []
    share_gpu_reading(host)
    share_gpu_reading(host)  # asked again while the read runs: still one read
    drain_until(qapp, row.has_reading)
    assert len(reads) == 1
    host.close()


def test_the_quick_segment_page_has_its_gpus_read_when_the_shell_shows_it(
    qapp, monkeypatch, tmp_path, reads
):
    """Reached as a user reaches it: Quick tools, then Quick segment. The page is not a
    dialog, so the shell asks for its rows when it shows the page. The reading is taken
    once, off the UI thread, and is there before Advanced settings, where the row sits,
    is opened."""
    from detail.gui import pages as gui_pages
    from detail.gui.app import MainWindow
    from detail.storage import locations

    monkeypatch.setattr(locations, "experiments_root", lambda: tmp_path)
    _use_two_gpus(monkeypatch, tmp_path)
    window = MainWindow()
    window.resize(1440, 810)
    window.show()
    window._banner.button("tools").click()
    window._open_tool("quick_segment")
    page = window._content.currentWidget()
    assert isinstance(page, gui_pages.ToolRunPage)
    (row,) = page.findChildren(ComputeTargetRow)
    assert not row.gpus.isVisible()  # under Advanced settings, which is closed
    drain_until(qapp, row.has_reading)
    assert len(reads) == 1 and reads[0] is not threading.main_thread()
    for section in page.findChildren(AdvancedSection):
        section.set_expanded(True)
    qapp.processEvents()
    assert _box_texts(row.gpus) == [
        "Any free GPU",
        "GPU 0 · NVIDIA RTX A6000",
        "GPU 1 · NVIDIA GeForce RTX 2080 Ti",
    ]
    assert row.gpus.isVisible() and len(reads) == 1
    _nothing_cut(row.gpus)
    if _RENDER_DIR:
        window.grab().save(str(pathlib.Path(_RENDER_DIR) / "quick_segment_page.png"))
    window.close()


def test_gpus_that_could_not_be_read_are_read_again_for_a_new_row(
    qapp, monkeypatch, tmp_path, reads
):
    """A driver that would not answer may answer later. A row built afterwards asks
    again, and the answer goes to every row of the window."""
    gpu_readings.use(monkeypatch, tmp_path, state="unreadable", error="GPU is lost")
    host, form, first = _row_in_a_form()
    host.show()
    drain_until(qapp, first.has_reading)
    assert first.gpus.reason() == "GPU is lost" and first.gpus.gpu_numbers() == []

    _use_two_gpus(monkeypatch, tmp_path)
    late = ComputeTargetRow()
    late.add_to(form)
    drain_until(qapp, late.has_reading)
    assert len(reads) == 2
    assert late.gpus.gpu_numbers() == first.gpus.gpu_numbers() == [0, 1]
    assert first.gpus.reason() == ""
    host.close()


def test_a_read_that_raises_is_shown_as_gpus_that_could_not_be_read(
    qapp, monkeypatch, tmp_path
):
    """Only a broken state file raises. It must not read as a computer with no GPU,
    and it must not leave the row waiting."""
    monkeypatch.setenv(gpu_state.STATE_FILE_ENV, str(tmp_path / "missing.json"))
    host, _form, row = _row_in_a_form()
    host.show()
    drain_until(qapp, row.has_reading)
    assert _box_texts(row.gpus) == ["Any free GPU"]
    assert "missing.json" in row.gpus.reason()
    assert row.compute_target() == ANY_FREE_GPU
    host.close()


def test_a_reading_that_lands_after_its_window_is_gone_touches_nothing(
    qapp, monkeypatch, tmp_path
):
    """The window's reading is delivered to a child of the window, so one that lands
    after the window was destroyed is dropped (``workers.GuiWorker``)."""
    from PyQt6 import sip
    from PyQt6.QtCore import QEvent

    _use_two_gpus(monkeypatch, tmp_path)
    release = threading.Event()
    real = gpu_state.read_gpus

    def held():
        release.wait(5)
        return real()

    monkeypatch.setattr(gpu_state, "read_gpus", held)
    host, _form, row = _row_in_a_form()
    host.show()
    qapp.processEvents()
    holder = host.findChild(compute_target._WindowGpus)
    assert holder is not None
    host.close()
    host.deleteLater()
    qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert sip.isdeleted(holder) and sip.isdeleted(row)
    release.set()
    drain_until(qapp, lambda: not workers._IN_FLIGHT)
    qapp.processEvents()  # the delivery, dropped: no slot ran against a deleted row


# --------------------------------------------------------------------------- #
# every embedder
# --------------------------------------------------------------------------- #
def _embedding_classes(source: str) -> dict[str, int]:
    """``class name -> how many ``ComputeTargetRow(...)`` it builds``, in ``source``."""
    found = {}
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.ClassDef):
            continue
        built = sum(
            isinstance(call, ast.Call)
            and getattr(call.func, "id", getattr(call.func, "attr", None))
            == "ComputeTargetRow"
            for call in ast.walk(node)
        )
        if built:
            found[node.name] = built
    return found


def _embedders() -> dict[tuple[str, str], int]:
    """``(file, class) -> rows built`` for every class under ``detail/gui`` that embeds
    the row."""
    return {
        (path.relative_to(_GUI).as_posix(), name): built
        for path in sorted(_GUI.rglob("*.py"))
        if path.name != _ROW_FILE
        for name, built in _embedding_classes(
            path.read_text(encoding="utf-8-sig")
        ).items()
    }


def _module_form(module_id: str):
    return lambda experiment: GUI_MODULES[module_id].config_widget()


def _quick_segment(experiment):
    import_tool_uis()
    return TOOL_GUIS["quick_segment"].config_widget()


def _dialog(name: str):
    def build(experiment):
        from detail.gui import fit

        return getattr(fit, name)(experiment)

    return build


def _keypoint_distill(experiment):
    from detail.gui.keypoint_distill import KeypointDistillForm

    return KeypointDistillForm(experiment)


#: ``(file, class)`` -> how to build it, through the entry point the app uses.
BUILDERS = {
    ("modules/detection.py", "_DetectionConfig"): _module_form("detection"),
    ("modules/embedding.py", "_EmbeddingConfig"): _module_form("embedding"),
    ("modules/keypoint_detect.py", "_KeypointDetectConfig"): _module_form(
        "keypoint_detect"
    ),
    ("tools/quick_segment.py", "_QuickSegmentConfig"): _quick_segment,
    ("fit.py", "GenerateLabelingDialog"): _dialog("GenerateLabelingDialog"),
    ("fit.py", "TrainModelDialog"): _dialog("TrainModelDialog"),
    ("fit.py", "DistillDialog"): _dialog("DistillDialog"),
    ("keypoint_distill.py", "KeypointDistillForm"): _keypoint_distill,
}


def test_every_embedder_of_the_row_is_in_the_table():
    assert set(_embedders()) == set(BUILDERS), (
        "a form that embeds ComputeTargetRow is built by "
        "test_every_embedder_shows_the_gpus_row: add it to BUILDERS"
    )
    # Ten rows on eight screens (#287 step 1).
    assert sum(_embedders().values()) == 10


def test_the_embedder_scan_finds_a_planted_one():
    planted = (
        "class Planted(QWidget):\n"
        "    def __init__(self):\n"
        "        self._label = compute_target.ComputeTargetRow()\n"
        "        self._train = ComputeTargetRow()\n"
        "class Plain(QWidget):\n"
        "    pass\n"
    )
    assert _embedding_classes(planted) == {"Planted": 2}


@pytest.mark.parametrize("embedder", sorted(BUILDERS), ids=lambda e: "::".join(e))
def test_every_embedder_shows_the_gpus_row(
    qapp, monkeypatch, tmp_path, reads, embedder
):
    """Built as the app builds it, on a computer with two GPUs, and shown. The reading
    is taken once for the window and each of the embedder's rows offers cuda (the
    suite's GUI tests run as a computer with every backend), starts on any free GPU,
    shows a tick box for each GPU, and hands the run the GPU that is ticked."""
    _use_two_gpus(monkeypatch, tmp_path)
    host = BUILDERS[embedder](Experiment.create("p", tmp_path / "experiment"))
    rows = [
        value for value in vars(host).values() if isinstance(value, ComputeTargetRow)
    ]
    assert len(rows) == _embedders()[embedder]
    host.show()
    share_gpu_reading(host)  # what the shell does for a page, and Dialog for itself
    drain_until(qapp, lambda: _all_read(host))
    assert len(reads) == 1 and reads[0] is not threading.main_thread()
    for section in host.findChildren(AdvancedSection):
        section.set_expanded(True)
    qapp.processEvents()
    for row in rows:
        offered = [row.backend.itemText(i) for i in range(row.backend.count())]
        assert "cuda" in offered, offered
        row.backend.setCurrentText("cuda")
        assert row.gpus.isEnabled()
        assert _box_texts(row.gpus) == [
            "Any free GPU",
            "GPU 0 · NVIDIA RTX A6000",
            "GPU 1 · NVIDIA GeForce RTX 2080 Ti",
        ]
        assert row.compute_target() == ANY_FREE_GPU
        _box(row.gpus, "GPU 1 · NVIDIA GeForce RTX 2080 Ti").click()
        assert row.compute_target() == ComputeTarget("cuda", [1], None, None)
    host.close()


# --------------------------------------------------------------------------- #
# nothing builds the row another way, or reaches into its controls
# --------------------------------------------------------------------------- #
def _rows_built_with_arguments(source: str) -> int:
    return sum(
        isinstance(node, ast.Call)
        and getattr(node.func, "id", getattr(node.func, "attr", None))
        == "ComputeTargetRow"
        and bool(node.args or node.keywords)
        for node in ast.walk(ast.parse(source))
    )


def _gpus_control_uses(source: str) -> int:
    """Reads of a ``.gpus`` (or the old ``.device``) attribute of something whose name
    says it is a compute row (``self._compute.gpus``, ``self._train_compute.gpus``)."""
    return sum(
        isinstance(node, ast.Attribute)
        and node.attr in ("gpus", "device")
        and "compute" in ast.unparse(node.value)
        for node in ast.walk(ast.parse(source))
    )


def _targets_built_by_hand(source: str) -> int:
    """``ComputeTarget(...)`` calls: a widget builds its target through the row."""
    return sum(
        isinstance(node, ast.Call)
        and getattr(node.func, "id", getattr(node.func, "attr", None))
        == "ComputeTarget"
        for node in ast.walk(ast.parse(source))
    )


def _other_gui_sources() -> dict[str, str]:
    return {
        path.relative_to(_GUI).as_posix(): path.read_text(encoding="utf-8-sig")
        for path in sorted(_GUI.rglob("*.py"))
        if path.name != _ROW_FILE
    }


def test_no_form_builds_the_row_with_a_default_of_its_own():
    """The constructor takes nothing: a form cannot ask for another starting value."""
    offenders = [
        rel for rel, source in _other_gui_sources().items()
        if _rows_built_with_arguments(source)
    ]  # fmt: skip
    assert offenders == []
    assert _rows_built_with_arguments("row = ComputeTargetRow(gpus=[0])") == 1
    assert _rows_built_with_arguments("row = ComputeTargetRow()") == 0


def test_no_form_reaches_into_the_rows_gpus_control():
    """A form reads the row through ``compute_target()``. One that read the ticks itself
    would hand a run GPU numbers on a backend that takes none, and one that set them
    would name a GPU where the row says any free GPU."""
    offenders = [
        rel for rel, source in _other_gui_sources().items()
        if _gpus_control_uses(source)
    ]  # fmt: skip
    assert offenders == [], (
        "read a compute row through compute_target(), never through its GPUs control: "
        f"{offenders}"
    )
    assert _gpus_control_uses("self._compute.gpus.set_value([0])") == 1
    assert _gpus_control_uses("n = self._train_compute.gpus.value()") == 1
    assert _gpus_control_uses("self._compute.device.setValue(0)") == 1
    assert _gpus_control_uses("t = self._compute.compute_target()") == 0
    assert _gpus_control_uses("where = result.device or 'none'") == 0


def test_no_widget_builds_a_compute_target_by_hand():
    """A widget's target is a row's, which builds it through ``ComputeChoice``: nothing
    else under ``detail/gui`` spells one out."""
    offenders = [
        rel for rel, source in _other_gui_sources().items()
        if _targets_built_by_hand(source)
    ]  # fmt: skip
    assert offenders == []
    assert _targets_built_by_hand("t = ComputeTarget('cuda', [0], None, None)") == 1
    assert _targets_built_by_hand("t = self._compute.compute_target()") == 0


# --------------------------------------------------------------------------- #
# the picture
# --------------------------------------------------------------------------- #
def _nothing_cut(choice: GpuChoice) -> None:
    """Every tick box and the reason are inside the control and as wide as their text
    needs: none is cut short and none overlaps another."""
    placed = [box for box in choice.findChildren(QCheckBox) if box.isVisible()]
    placed += [label for label in choice.findChildren(QLabel) if label.isVisible()]
    for widget in placed:
        assert choice.rect().contains(widget.geometry()), widget.text()
        assert widget.width() >= widget.sizeHint().width(), widget.text()
    for a in placed:
        for b in placed:
            if a is not b:
                assert not a.geometry().intersects(b.geometry()), (a.text(), b.text())


# Wide enough for the three boxes on one line in any font a computer here uses.
@pytest.mark.parametrize("width", [1000, 300], ids=["wide", "narrow"])
def test_two_rows_with_two_gpus_are_laid_out_and_nothing_is_cut(qapp, width):
    """Shown and laid out at a width that takes the tick boxes on one line and at one
    that does not: the row wraps, and every box keeps its whole label. With
    ``DETAIL_COMPUTE_ROW_RENDER_DIR`` set the picture is saved there, for the author to
    read."""
    host = QWidget()
    form = QFormLayout(host)
    label, train = ComputeTargetRow(), ComputeTargetRow()
    label.add_to(form, prefix="Label")
    train.add_to(form, prefix="Train")
    for row in (label, train):
        row.set_reading(TWO_GPUS)
    _box(train.gpus, "GPU 1 · NVIDIA GeForce RTX 2080 Ti").click()
    host.resize(width, 10)
    host.show()
    qapp.processEvents()
    host.resize(width, host.heightForWidth(width))
    qapp.processEvents()
    assert label.gpus.isVisible() and train.gpus.isVisible()
    _nothing_cut(label.gpus)
    _nothing_cut(train.gpus)
    lines = {box.y() for box in train.gpus.findChildren(QCheckBox)}
    assert len(lines) == (1 if width == 1000 else 3)
    if _RENDER_DIR:
        host.grab().save(str(pathlib.Path(_RENDER_DIR) / f"compute_rows_{width}.png"))
    host.close()


def test_the_reason_beside_any_free_gpu_is_laid_out_and_nothing_is_cut(qapp):
    host = QWidget()
    form = QFormLayout(host)
    row, other = ComputeTargetRow(), ComputeTargetRow()
    row.add_to(form)
    other.add_to(form, prefix="Train")
    row.set_reading(NO_DRIVER)
    other.set_reading(LOST)
    other.backend.setCurrentText("cpu")  # and what the greyed row looks like
    host.resize(640, 10)
    host.show()
    qapp.processEvents()
    host.resize(640, host.heightForWidth(640))
    qapp.processEvents()
    _nothing_cut(row.gpus)
    _nothing_cut(other.gpus)
    if _RENDER_DIR:
        host.grab().save(str(pathlib.Path(_RENDER_DIR) / "compute_rows_no_gpus.png"))
    host.close()
