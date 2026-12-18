"""Dataset export config model (§12): a YOLO dataset built from a finished detection or
tracking run, with no new inference (``Experiment.generate_dataset``, ``detail dataset create``,
the *Generate a training dataset* dialog). The single source for its settings' type, bounds,
default and help.

**Why there is a model.** These settings had none: the dialog bounded them (from
``LabelingConfig``, or by hand for every Nth frame), and ``generate_dataset`` checked nothing.
So the CLI and the Python API started a run the dialog could never send: a ``val_split`` of 1.5
put every frame in the validation set and left the training set empty, with nothing said. The
same class as the tracker settings in ``configs/tracker_params.py`` (#161): a range declared
where one surface reads it and checked nowhere the run starts.

``val_split`` and ``min_contour_area`` mean the same thing for every dataset source, so they are
``LabelingConfig``'s own fields, declared once in ``configs/labeling.py``.

``frame_selection``, the dict the API takes and the run record keeps, is ``{"mode": "all"}`` or
``{"mode": "every_n", "n": N}``; :func:`every_n_of` and :func:`frame_selection` translate it to
and from this model's ``every_n``, so the record's shape does not change.
"""

from pydantic import BaseModel, ConfigDict, Field

from detail.configs.labeling import min_contour_area_field
from detail.configs.labeling import val_split_field


class DatasetExportConfig(BaseModel):
    """Export the frames of a detection or tracking run that have a detection (every Nth
    frame, or all of them) as a YOLO-seg dataset, the run's masks as its labels."""

    model_config = ConfigDict(extra="forbid")

    every_n: int | None = Field(
        None,
        ge=1,
        description="Keep only the frames whose number is a multiple of N. Leave empty to "
        "keep every frame that has a detection.",
        json_schema_extra={"label": "Every N frames", "ui_max": 100_000},
    )
    val_split: float = val_split_field()
    min_contour_area: int = min_contour_area_field()


def every_n_of(selection: dict | None) -> int | None:
    """The ``every_n`` a ``frame_selection`` asks for: ``None`` for all frames.

    Raises:
        ValueError: Any other shape. The runner read only ``mode == "every_n"``, so a misspelled
            mode, or an ``n`` beside ``"all"``, exported every frame without a word.
    """
    selection = selection or {"mode": "all"}
    if selection == {"mode": "all"}:
        return None
    if selection.get("mode") == "every_n" and set(selection) == {"mode", "n"}:
        return selection["n"]
    raise ValueError(
        "frame_selection must be {'mode': 'all'} or {'mode': 'every_n', 'n': N}; "
        f"got {selection!r}"
    )


def frame_selection(every_n: int | None) -> dict:
    """The ``frame_selection`` dict a run records for ``every_n``: :func:`every_n_of` reversed."""
    return {"mode": "all"} if every_n is None else {"mode": "every_n", "n": every_n}
