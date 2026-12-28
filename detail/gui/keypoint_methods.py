"""The keypoint methods a form offers, and what it says about them (§26).

One order, one label and one note for every form where a method is chosen: keypoint detect and
the distill dialog. The default for new work
(``core.keypoints.DEFAULT_KEYPOINT_METHOD``) is first, so a form opens on it; the item's data is
always the method's id.
"""

from __future__ import annotations

from PyQt6.QtWidgets import QComboBox, QLabel

from detail import surfaces
from detail.core.keypoints import DEFAULT_KEYPOINT_METHOD
from detail.core.registries import KEYPOINT_MODELS
from detail.gui.status_color import MUTED, set_label_color


def offered_methods() -> list[str]:
    """Every registered method this build shows: the default, then the other methods that
    learn from an example set, then the rest."""

    def place(model_id: str):
        learns = getattr(KEYPOINT_MODELS[model_id], "needs_examples", False)
        return (model_id != DEFAULT_KEYPOINT_METHOD, not learns, model_id)

    return sorted(surfaces.surfaced(KEYPOINT_MODELS), key=place)


def learning_methods() -> list[str]:
    """The methods that learn from an example set: what can teach a student directly."""
    return [
        m
        for m in offered_methods()
        if getattr(KEYPOINT_MODELS[m], "needs_examples", False)
    ]


def method_label(model_id: str) -> str:
    """``DINOv3 patch matching (dinov3_match)``: the name, and the id a run records."""
    name = getattr(KEYPOINT_MODELS[model_id], "display_name", None)
    return f"{name} ({model_id})" if name else model_id


def add_methods(combo: QComboBox, model_ids: list[str]) -> None:
    for model_id in model_ids:
        combo.addItem(method_label(model_id), model_id)


class ExamplesNote(QLabel):
    """The line under a form's example set: that the chosen method does better with more
    frames than the set holds, and which method may do better with this few. Hidden when there
    is nothing to say; it never changes the choice (``resolve.few_examples_note``)."""

    def __init__(self, parent=None) -> None:
        super().__init__("", parent)
        self.setWordWrap(True)
        set_label_color(self, MUTED)
        self.hide()

    def show_for(self, model_id: str | None, picker) -> None:
        """``picker`` is the form's ``ExampleSetPicker``."""
        from detail.models.resolve import few_examples_note

        n = picker.n_teaching_frames()
        note = few_examples_note(model_id, n) if model_id and n else None
        self.setText(note or "")
        self.setVisible(bool(note))
