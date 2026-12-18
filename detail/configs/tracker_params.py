"""Tracker settings (§13): one pydantic model per tracker, the single source for each setting's
type, bounds, default, label and help.

A tracker sets ``config_model`` to its model here, like a trainer or a query method does, and
everything that handles its settings reads that model: ``Tracker.validate_hyperparams`` (through
``configs/method_params.resolve_method_params``, which refuses an unknown name and a value out of
range at launch), the CLI's ``--hyperparam``, the GUI's tracker form and the generated settings
page (``modules/<tracker_id>.md``).

**Why this is a model and not a table.** Trackers used to declare ``{name: (type, default)}``
and keep their labels and ranges in a separate table here. The GUI form and the docs read the
table; launch validation checked types only. So a ``conf_threshold`` of 5 was refused by nothing
but the GUI's spin box: the CLI and the Python API started the run (#161). One model per
tracker means a range is checked wherever the setting is set.

A setting several trackers share is written once below (``_conf_threshold`` …), so its label,
help and bounds cannot drift between trackers; only its default is the tracker's own.

**Bounds are what is valid; ``ui_max`` is where the form's box stops.** A confidence or an
overlap is a fraction, so it is bounded 0–1 and a value outside is refused. A count or a weight
has no natural ceiling, so it is bounded below only, and ``ui_max`` caps the spin box without
refusing a larger number typed elsewhere.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator


def _conf_threshold(default: float):
    return Field(
        default,
        ge=0.0,
        le=1.0,
        description="Lowest detector confidence a detection needs to be a subject candidate. "
        "Detections below it are ignored when forming tracks.",
        json_schema_extra={"label": "Min detection confidence"},
    )


def _secondary_conf(default: float):
    return Field(
        default,
        ge=0.0,
        le=1.0,
        description="Lowest confidence for a secondary (fragment) detection to attach to the "
        "subject. Must be at most the main detection confidence.",
        json_schema_extra={"label": "Secondary confidence"},
    )


def _require_contiguous():
    return Field(
        False,
        description="Only accept a subject whose mask is a single connected region. On, a frame "
        "whose detections all have a split mask gets no subject at all, however confident the "
        "detector was. Usually leave this off.",
        json_schema_extra={"label": "Require contiguous mask"},
    )


class _SingleSubjectParams(BaseModel):
    """What every single-subject tracker's settings share: unknown names are refused, and the
    fragment floor may not sit above the subject floor."""

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def _secondary_at_most_subject(self):
        # A fragment floor above the subject floor leaves the secondary tier empty, which is
        # almost always a mistake. Equal is allowed and simply disables merging.
        if self.secondary_conf > self.conf_threshold:
            raise ValueError(
                "secondary_conf must be <= conf_threshold (got "
                f"secondary_conf={self.secondary_conf}, "
                f"conf_threshold={self.conf_threshold})"
            )
        return self


class AnchorTrackerConfig(_SingleSubjectParams):
    """Settings of ``anchor_tracker``: the most confident detection is the subject, and
    overlapping lower-confidence fragments of the same animal join it."""

    num_subjects: int = Field(
        1,
        ge=1,
        description="How many subjects (animals) to track. The anchor tracker currently "
        "supports a single subject.",
        json_schema_extra={"label": "Number of subjects", "ui_max": 16},
    )
    conf_threshold: float = _conf_threshold(0.1)
    secondary_conf: float = _secondary_conf(0.05)
    iou_threshold: float = Field(
        0.1,
        ge=0.0,
        le=1.0,
        description="Smallest box overlap (intersection over union) a lower-confidence "
        "detection needs with the subject to be merged into it as a fragment of the same "
        "animal.",
        json_schema_extra={"label": "Fragment overlap"},
    )
    max_secondary: int = Field(
        2,
        ge=0,
        description="Most lower-confidence secondary detections merged into the subject on a "
        "single frame.",
        json_schema_extra={"label": "Max secondary detections", "ui_max": 100},
    )
    # Off by default. On, this is a **veto**: `select_subject` walks candidates in score order
    # and skips every one whose mask is more than one connected region, so a frame where the
    # detector found the animal clearly can end up with no subject at all. On real recordings
    # of still animals it discarded confident, mid-frame detections. Keeping it as a
    # *preference* (take the best candidate when none is contiguous) is the better fix.
    require_contiguous: bool = _require_contiguous()


class IoUSingleTrackerConfig(_SingleSubjectParams):
    """Settings of ``iou_single_tracker``: the subject is followed by box overlap with where it
    was, and fragments merge into it."""

    conf_threshold: float = _conf_threshold(0.05)
    secondary_conf: float = _secondary_conf(0.05)
    merge_iou: float = Field(
        0.1,
        ge=0.0,
        le=1.0,
        description="Box-overlap pre-filter for merging fragments: a candidate whose box "
        "overlaps the subject less than this is not merged.",
        json_schema_extra={"label": "Merge box IoU"},
    )
    merge_mask_iou: float = Field(
        0.5,
        ge=0.0,
        le=1.0,
        description="Mask-overlap floor for merging a fragment into the subject. It rejects a "
        "reflection whose box overlaps but whose mask does not. 0 disables the mask gate.",
        json_schema_extra={"label": "Merge mask IoU"},
    )
    max_merge: int = Field(
        0,
        ge=0,
        description="Most detection fragments merged into one subject per frame. 0 keeps the "
        "single cleanest mask and merges nothing.",
        json_schema_extra={"label": "Max fragments merged", "ui_max": 20},
    )
    iou_weight: float = Field(
        1.0,
        ge=0.0,
        description="How strongly a candidate's overlap with the subject's previous box is "
        "favored when scoring matches. Higher keeps the track on the same animal through "
        "crowding.",
        json_schema_extra={
            "label": "Continuity weight",
            "ui_max": 10.0,
            "ui_step": 0.1,
        },
    )
    max_missed: int = Field(
        30,
        ge=0,
        description="Frames the subject may be absent, with no matching detection, before the "
        "track ends and must be re-acquired.",
        json_schema_extra={"label": "Max missed frames", "ui_max": 100_000},
    )
    # Off by default: IoU continuity already identifies the subject, so the contiguity gate
    # only hurts. On busy detection runs it rejects the subject's *split* mask and lets
    # selection fall through to a contiguous distractor. Off also skips the per-frame decode.
    require_contiguous: bool = _require_contiguous()
