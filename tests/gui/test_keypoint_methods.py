"""What every form that offers a keypoint method shows about it (``gui/keypoint_methods.py``):
the default first, the settings only a method that takes them, and the few-examples line.
"""

import pytest

from detail.api.experiment import Experiment
from detail.core.examples import ExampleMark
from detail.core.keypoints import DEFAULT_KEYPOINT_METHOD
from detail.core.registries import KEYPOINT_MODELS
from detail.gui import fit as fit_gui
from detail.gui import keypoint_methods
from detail.gui.modules.registry import GUI_MODULES
from tests.gui.conftest import drain_until
from tests.pipeline.test_keypoint_dataset import patch_teacher  # noqa: F401 — fixture
from tests.pipeline.test_keypoint_detect import tracked  # noqa: F401 — fixture


def _select(form, model_id):
    form._method.setCurrentIndex(form._method.findData(model_id))


def _settled(qapp, picker):
    assert drain_until(qapp, lambda: not picker._reading), "the sets never loaded"


def _extend(experiment, recording, set_id, upto):
    """The set, which starts at video frame 0, marked on more frames up to ``upto``."""
    for frame in range(1, upto):
        experiment.add_example_frame(
            set_id, recording.id, "track_01", "part_001", frame, 0
        )
        experiment.set_example_marks(
            set_id,
            frame,
            [ExampleMark(target="nose", x=0.2, y=0.2)],
        )


@pytest.mark.parametrize("form_of", ["detect", "distill"])
def test_the_default_method_is_first_and_both_are_named(qapp, tmp_path, form_of):
    if form_of == "detect":
        combo = GUI_MODULES["keypoint_detect"].config_widget()._method
    else:
        experiment = Experiment.create("p", tmp_path)
        dialog = fit_gui.DistillDialog(experiment, model_type="keypoints")
        combo = dialog.keypoint_form()._method
    assert combo.itemData(0) == combo.currentData() == DEFAULT_KEYPOINT_METHOD
    assert combo.itemText(0).startswith("DINOv3 convolutional head (dinov3_conv_head)")
    assert combo.itemData(1) == "dinov3_match"
    assert combo.itemText(1).startswith("DINOv3 patch matching (dinov3_match)")


def test_every_method_that_learns_from_examples_can_teach():
    from detail.models.resolve import ensure_keypoint_methods

    ensure_keypoint_methods()
    learning = {m for m, c in KEYPOINT_MODELS.items() if c.needs_examples}
    assert {"dinov3_conv_head", "dinov3_match"} <= learning
    assert set(keypoint_methods.learning_methods()) == learning
    assert set(keypoint_methods.offered_methods()) == set(KEYPOINT_MODELS)


def test_a_methods_settings_show_only_for_a_method_that_takes_them(qapp):
    """`validate` refuses decode and the left/right rule for a method built without them, so a
    value left behind by another method is neither shown nor sent."""
    form = GUI_MODULES["keypoint_detect"].config_widget()
    form.show()
    _select(form, "dinov3_match")
    form._form.advanced().set_expanded(True)
    assert form._decode.isVisible() and form._side_rule.isVisible()
    form.load_config(
        {
            "model_id": "dinov3_match",
            "decode": "per_point",
            "side_rule": "hard",
            "crop_px": 672,
        }
    )
    assert form.config()["decode"] == "per_point"
    _select(form, "dinov3_conv_head")
    config = form.config()
    assert not form._decode.isVisible() and not form._side_rule.isVisible()
    assert form._crop_px.isVisible()
    assert (config["decode"], config["side_rule"], config["crop_px"]) == (
        None,
        None,
        672,
    )
    _select(form, "dinov3_match")
    assert form.config()["side_rule"] == "hard", "kept while hidden"


def test_the_detect_form_says_when_there_are_few_examples_and_changes_nothing(
    qapp, patch_teacher  # noqa: F811
):
    it, recording, set_id, _seen = patch_teacher
    form = GUI_MODULES["keypoint_detect"].config_widget()
    form.show()
    form.on_experiment_set(it.experiment)
    picker = form._example_picker
    _settled(qapp, picker)
    note = form._examples_note
    picker._set.setCurrentIndex(-1)
    qapp.processEvents()
    assert not note.isVisible(), "no set chosen, nothing to say"
    picker.select(set_id)
    qapp.processEvents()
    assert note.isVisible()
    assert note.text() == (
        "1 example frame: DINOv3 convolutional head does better with 3 or more. With this "
        "few, DINOv3 patch matching (dinov3_match) may place points better."
    )
    assert form._method.currentData() == "dinov3_conv_head", "said, never switched"
    _select(form, "dinov3_match")
    assert not note.isVisible()
    _select(form, "dinov3_conv_head")
    _extend(it.experiment, recording, set_id, 3)
    picker.refresh()
    _settled(qapp, picker)
    picker.select(set_id)
    qapp.processEvents()
    assert not note.isVisible(), "three are enough"


def test_the_distill_form_says_it_too_and_drops_the_other_methods_cut_off(
    qapp, patch_teacher  # noqa: F811
):
    it, _recording, set_id, _seen = patch_teacher
    dialog = fit_gui.DistillDialog(it.experiment, model_type="keypoints")
    form = dialog.keypoint_form()
    dialog.show()
    _settled(qapp, form._examples)
    form._examples.select(set_id)
    qapp.processEvents()
    assert form.teacher_kind() == "model"
    assert form._examples_note.isVisible()
    assert form._examples_note.text().startswith("1 example frame: ")
    form._score_cutoff.setValue(0.7)
    _select(form, "dinov3_match")
    assert not form._examples_note.isVisible()
    from detail.gui._pydantic_form import optional_value

    assert optional_value(form._score_cutoff) is None, "0.7 was on the other scale"
    form._kind.setCurrentIndex(form._kind.findData("keypoint_detect"))
    _select(form, "dinov3_conv_head")
    assert not form._examples_note.isVisible(), "a detect run's examples are settled"
