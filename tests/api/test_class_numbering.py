"""A labeling class list is refused before a run unless a YOLO dataset can hold it.

The class: **an id numbered by where a thing sits in a list that some members are dropped
from.** The Label a dataset and Distill forms numbered each class by its form row and
skipped a row left blank, so rows `a`, (blank), `c` became classes 0 and 2. The dataset's
`names` then had a gap, and Ultralytics refuses that at training, after the labeling run
has already spent its minutes (#155).

How it hid: every check sat downstream of where the id was made. The form handed the API
a list of `LabelingClass`es, and the API checked the list was not empty and that no two
classes shared a prompt, but never looked at the ids. The CLI numbered only the classes it
kept, so it was right, and its tests passed. The same review found a sibling with no
refusal at all: two classes with **one name** (two prompts for "mouse"). Labeling maps a
detection to its id by class name, so every label went to the second id, the first class
had none, and Ultralytics trained on it without a word.

The rule: ids are minted in one place, `configs.labeling.number_classes`, which the forms
and the CLI hand the rows they keep. One check, `configs.labeling.check_class_numbering`
(ids 0 to n-1, one each, and each name once), is read by the API before a run exists
(`check_classes`, from both `label_dataset` and `distill`) and by
`storage.datasets.write_data_yaml`, which every dataset source writes through. A caller
that numbers classes another way is refused at launch, in Detail's words.

Not fixed: a dataset already written with a gap or a repeated name stays as it is.
Training a gapped one stops at Ultralytics' own check, which names the indices; one with a
repeated name has an empty class, and labeling it again is the fix.
"""

import pytest

from detail.api.experiment import Experiment
from detail.configs.labeling import number_classes
from detail.core.dataclasses import LabelingClass
from detail.storage import datasets as datasets_store

_GAP = [LabelingClass(0, "a", "an a"), LabelingClass(2, "c", "a c")]
_REPEATED_ID = [LabelingClass(0, "a", "an a"), LabelingClass(0, "c", "a c")]
_REPEATED_NAME = [
    LabelingClass(0, "mouse", "white mouse"),
    LabelingClass(1, "mouse", "black mouse"),
]
_BAD = pytest.mark.parametrize(
    "classes, message",
    [
        ([], "labeling needs at least one class"),
        (_GAP, "class ids must be 0 to 1, one each; got 0, 2"),
        (_REPEATED_ID, "class ids must be 0 to 1, one each; got 0, 0"),
        (_REPEATED_NAME, "two classes are named 'mouse'"),
    ],
    ids=["none", "gap", "repeated-id", "repeated-name"],
)


def test_typed_rows_are_numbered_0_to_n_minus_1_in_order():
    """`number_classes` is where every id is minted from typed rows: 0 to n-1 in the order
    given, each name and prompt stripped. A caller drops blank rows before it, so there is
    no row index left to number by."""
    classes = number_classes([(" mouse ", "a mouse"), ("pellet", " a pellet ")])

    assert classes == [
        LabelingClass(0, "mouse", "a mouse"),
        LabelingClass(1, "pellet", "a pellet"),
    ]


def _label(experiment, classes):
    return experiment.label_dataset("d", classes, n_frames=4)


def _distill(experiment, classes):
    return experiment.distill("m", classes=classes, n_frames=4)


@_BAD
@pytest.mark.parametrize("launch", [_label, _distill], ids=["label", "distill"])
def test_a_class_list_a_dataset_cannot_hold_is_refused_before_the_run(
    tmp_path, launch, classes, message
):
    experiment = Experiment.create("p", tmp_path)
    with pytest.raises(ValueError, match=message):
        launch(experiment, classes)
    assert experiment.datasets == [] and experiment.distill_runs == []


@pytest.mark.parametrize("launch", [_label, _distill], ids=["label", "distill"])
def test_a_class_list_numbered_from_zero_gets_past_the_class_check(tmp_path, launch):
    """The negative case: well-numbered classes are not refused for their numbering, so
    the refusals above are about the ids and names and nothing else."""
    experiment = Experiment.create("p", tmp_path)
    good = [LabelingClass(0, "a", "an a"), LabelingClass(1, "c", "a c")]
    with pytest.raises(ValueError) as caught:
        launch(experiment, good)  # still refused, for having no video to label
    assert "class" not in str(caught.value)


@pytest.mark.parametrize(
    "names, message",
    [
        ({0: "a", 2: "c"}, "class ids must be 0 to 1, one each; got 0, 2"),
        ({0: "mouse", 1: "mouse"}, "two classes are named 'mouse'"),
    ],
    ids=["gap", "repeated-name"],
)
def test_a_dataset_is_never_written_with_names_ultralytics_cannot_train(
    tmp_path, names, message
):
    with pytest.raises(ValueError, match=message):
        datasets_store.write_data_yaml(tmp_path, names)
    assert not (tmp_path / "data.yaml").exists()
