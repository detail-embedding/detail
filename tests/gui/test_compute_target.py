"""The app's compute row starts on "Any free GPU", on every form that embeds one (#285).

**The class: a surface that spells its own default for the GPUs.** With the job queue the
default on cuda is any free GPU, written once in ``configs/compute.py::ComputeChoice``.
The app's row (``gui/compute_target.py::ComputeTargetRow``) had a number box that started
at 0, so every run started from the app named GPU 0, as a number somebody chose, while
the same run from the command line or the Python API asked for any free GPU. Nothing
fails: the run runs. It only waits for GPU 0 while another GPU sits free, and on a
computer whose user hid GPU 0 from programs it is refused when its worker loads.

**How it is held.** The default is in the row's own constructor, which takes no argument,
so a form gets it without asking. Two things could still take it away, and each has its
test: a form that builds the row another way or reaches into its device box (the two
scans, each with a negative case), and a form whose row does not hand "any free GPU" to
the run it starts (every embedder is built here, found by a scan for
``ComputeTargetRow()``, so a new one fails until it is added to the table).

The control that lists the computer's GPUs with a tick box for each is #287's. Until
then the box names any free GPU or one GPU number.
"""

from __future__ import annotations

import ast
import os
import pathlib

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QFormLayout  # noqa: E402
from PyQt6.QtWidgets import QWidget  # noqa: E402

import detail  # noqa: E402
from detail.api.experiment import Experiment  # noqa: E402
from detail.configs.compute import ComputeChoice  # noqa: E402
from detail.core.dataclasses import ComputeTarget  # noqa: E402
from detail.gui import modules as _gui_modules  # noqa: E402,F401 (registers UIs)
from detail.gui.compute_target import ANY_FREE_GPU_TEXT  # noqa: E402
from detail.gui.compute_target import ComputeTargetRow  # noqa: E402
from detail.gui.modules.registry import GUI_MODULES  # noqa: E402
from detail.gui.tools.registry import TOOL_GUIS  # noqa: E402
from detail.gui.tools.registry import import_tool_uis  # noqa: E402

_GUI = pathlib.Path(detail.__file__).parent / "gui"
_ROW_FILE = "compute_target.py"
ANY_FREE_GPU = ComputeTarget("cuda", None, None, None, any_free_gpu=True)

#: Where the rendered forms go, when the author asks for them.
_RENDER_DIR = os.environ.get("DETAIL_COMPUTE_ROW_RENDER_DIR")


# --------------------------------------------------------------------------- #
# the row itself
# --------------------------------------------------------------------------- #
def test_the_row_starts_on_any_free_gpu_the_models_default(qapp):
    """What it shows and what it hands a run are ``ComputeChoice``'s default, not a
    second default written in the widget."""
    assert ComputeChoice().gpus == "any"
    row = ComputeTargetRow()
    assert row.backend.currentText() == "cuda"
    assert row.device.text() == ANY_FREE_GPU_TEXT == "Any free GPU"
    assert row.device.isEnabled()
    assert row.compute_target() == ComputeChoice(backend="cuda").to_target(["cuda"])
    assert row.compute_target() == ANY_FREE_GPU
    assert row.device.toolTip() == ComputeChoice.model_fields["gpus"].description


def test_stepping_the_box_up_names_one_gpu_and_back_down_is_any_free_gpu(qapp):
    row = ComputeTargetRow()
    row.device.stepUp()
    assert row.device.text() == "0"
    assert row.compute_target() == ComputeTarget("cuda", [0], None, None)
    assert row.compute_target().any_free_gpu is False
    row.device.setValue(3)
    assert row.compute_target() == ComputeChoice(backend="cuda", gpus=[3]).to_target(
        ["cuda"]
    )
    row.device.stepDown()
    row.device.stepDown()
    row.device.stepDown()
    row.device.stepDown()
    row.device.stepDown()  # past the bottom: it stays there
    assert row.device.text() == ANY_FREE_GPU_TEXT
    assert row.compute_target() == ANY_FREE_GPU


@pytest.mark.parametrize("backend", ["mps", "cpu"])
def test_another_backend_names_no_gpu_and_asks_for_none(qapp, backend):
    """Any free GPU is for cuda only: with the box left on it, or on a number, a run on
    a Mac's GPU or on the CPU holds neither."""
    row = ComputeTargetRow()
    row.backend.setCurrentText(backend)
    assert not row.device.isEnabled()  # greyed, not hidden
    assert row.compute_target() == ComputeTarget(backend, None, None, None)
    row.device.setValue(2)
    assert row.compute_target() == ComputeTarget(backend, None, None, None)


def test_a_computer_with_no_backend_in_common_hands_over_no_gpu(qapp):
    row = ComputeTargetRow()
    row.set_backends([])
    assert row.compute_target() == ComputeTarget("", None, None, None)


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
        "test_every_embedder_starts_on_any_free_gpu: add it to BUILDERS"
    )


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
def test_every_embedder_starts_on_any_free_gpu(qapp, tmp_path, embedder):
    """Built as the app builds it. Each of its rows offers cuda here (the suite's GUI
    tests run as a computer with every backend), shows "Any free GPU" in its device
    box, and hands that to the run."""
    host = BUILDERS[embedder](Experiment.create("p", tmp_path))
    rows = [
        value for value in vars(host).values() if isinstance(value, ComputeTargetRow)
    ]
    assert len(rows) == _embedders()[embedder]
    for row in rows:
        offered = [row.backend.itemText(i) for i in range(row.backend.count())]
        assert "cuda" in offered, offered
        row.backend.setCurrentText("cuda")
        assert row.device.isEnabled()
        assert row.device.text() == ANY_FREE_GPU_TEXT
        assert row.compute_target() == ANY_FREE_GPU


# --------------------------------------------------------------------------- #
# nothing builds the row another way, or reaches into its device box
# --------------------------------------------------------------------------- #
def _rows_built_with_arguments(source: str) -> int:
    return sum(
        isinstance(node, ast.Call)
        and getattr(node.func, "id", getattr(node.func, "attr", None))
        == "ComputeTargetRow"
        and bool(node.args or node.keywords)
        for node in ast.walk(ast.parse(source))
    )


def _device_box_uses(source: str) -> int:
    """Reads of a ``.device`` attribute of something whose name says it is a compute
    row (``self._compute.device``, ``self._train_compute.device``)."""
    return sum(
        isinstance(node, ast.Attribute)
        and node.attr == "device"
        and "compute" in ast.unparse(node.value)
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
    assert _rows_built_with_arguments("row = ComputeTargetRow(device=0)") == 1
    assert _rows_built_with_arguments("row = ComputeTargetRow()") == 0


def test_no_form_reaches_into_the_rows_device_box():
    """A form reads the row through ``compute_target()``. One that set the box's value,
    or read its number itself, would hand the run a GPU number where the row says any
    free GPU (-1 is the box's value for it, and is never a GPU)."""
    offenders = [
        rel for rel, source in _other_gui_sources().items() if _device_box_uses(source)
    ]
    assert offenders == [], (
        "read a compute row through compute_target(), never through its device box: "
        f"{offenders}"
    )
    assert _device_box_uses("self._compute.device.setValue(0)") == 1
    assert _device_box_uses("n = self._train_compute.device.value()") == 1
    assert _device_box_uses("t = self._compute.compute_target()") == 0
    assert _device_box_uses("where = result.device or 'none'") == 0


# --------------------------------------------------------------------------- #
# the picture
# --------------------------------------------------------------------------- #
def test_the_two_rows_are_laid_out_and_the_box_fits_its_text(qapp):
    """Shown and laid out, the box is wide enough for "Any free GPU": Qt sizes a spin
    box from its range and its special text, and a box sized for one digit would cut
    the words short. With ``DETAIL_COMPUTE_ROW_RENDER_DIR`` set the picture is saved
    there, for the author to read."""
    host = QWidget()
    form = QFormLayout(host)
    label, train = ComputeTargetRow(), ComputeTargetRow()
    label.add_to(form, prefix="Label")
    train.add_to(form, prefix="Train")
    train.device.setValue(1)
    host.resize(420, 180)
    host.show()
    qapp.processEvents()
    assert label.device.isVisible() and train.device.isVisible()
    needed = label.device.fontMetrics().horizontalAdvance(ANY_FREE_GPU_TEXT)
    assert label.device.lineEdit().width() >= needed
    if _RENDER_DIR:
        host.grab().save(str(pathlib.Path(_RENDER_DIR) / "compute_rows.png"))
