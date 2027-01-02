"""Track-clean config model (§13): the typed shape of a run that leaves frames out of a track.

Neither field is one a generic form can render. ``source_spec`` is an upstream *tracking* run
spec, the shape every other upstream picker emits, and ``frames`` is a list a person made
outside the tool and read through ``storage/frame_list.py``. ``TrackCleanModule.validate``
resolves the spec to this recording's own tracking run and writes ``source_run_id`` and
``detection_run_id`` back onto the config (Tenet 9)."""

from pydantic import BaseModel
from pydantic import Field
from pydantic import model_validator


class FrameSpan(BaseModel):
    """Consecutive frames to leave out of one recording's track, both ends included."""

    recording_id: str
    class_name: str | None = None  # None: every class
    first_frame: int = Field(ge=0)
    last_frame: int = Field(ge=0)
    reason: str = ""

    @model_validator(mode="after")
    def _ordered(self) -> "FrameSpan":
        if self.last_frame < self.first_frame:
            raise ValueError(
                f"last_frame {self.last_frame} is before first_frame {self.first_frame}"
            )
        return self


class TrackCleanConfig(BaseModel):
    source_spec: dict = Field(
        ...,
        description="The tracking run to make a cleaned copy of. The run itself is not "
        "changed.",
        json_schema_extra={"label": "Track to clean"},
    )
    frames: list[FrameSpan] = Field(
        ...,
        min_length=1,
        description="The frames to leave out, from a CSV file with a `recording` column and "
        "either `frame_idx` or `first_frame` and `last_frame` (both included). Frames count "
        "from 0 at the start of the recording. Optional columns: `class_name`, for a row that "
        "applies to one class only, and `reason`. One file can list several recordings.",
        json_schema_extra={"label": "Frames to leave out"},
    )
