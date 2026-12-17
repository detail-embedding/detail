"""One subject per frame: the merge of a track's detections on a frame (§13, §14).

A single-subject tracker (``anchor_tracker``, ``iou_single_tracker``) gives the subject's track
id to up to ``max_secondary`` extra detections on a frame: pieces of the same animal that the
detector split. The assignment store allows it (one ``object_id`` per detection row, repeated
within a frame), so **a track can have several rows on one frame, and they are one subject.**
Every reader that wants "the track on this frame" merges them the same way:

- the box is the **union** of the pieces' boxes;
- the mask is the **OR** of their masks;
- the class, confidence and representative row are the **highest-confidence** piece's (the
  first such row on a tie), which is what the embedding store's ``det_row`` names (§14).

This module is that merge, and the only copy of it. A reader that keys a track's rows by
frame and keeps one (the last piece wins), returns one entry per row (the frame appears once
per piece), or picks the track's first detection on a frame (the other pieces are dropped)
shows part of the animal, or the same frame twice (#154). ``tests/core/test_subject.py`` holds
the rule; ``tests/api/test_subject_readers.py`` runs every reader on a frame with two pieces.

Pure numpy and :func:`detail.core.utils.decode_mask`: no cv2, no backend.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from detail.core.dataclasses import Detection
from detail.core.utils import decode_mask


@dataclass(frozen=True)
class FrameGroups:
    """Detection rows grouped by frame: group ``i`` is frame ``frames[i]``'s rows.

    ``rows[starts[i]:starts[i + 1]]`` are its row indices, in their original order.
    """

    frames: np.ndarray  # (F,) int64, ascending, unique
    rows: np.ndarray  # (R,) int64 row indices, grouped by frame
    starts: np.ndarray  # (F + 1,) int64 offsets into ``rows``

    def __len__(self) -> int:
        return len(self.frames)

    def rows_of(self, i: int) -> np.ndarray:
        """Frame ``frames[i]``'s row indices, in their original order."""
        return self.rows[self.starts[i] : self.starts[i + 1]]


def group_by_frame(
    frame_idx: np.ndarray, rows: np.ndarray | None = None
) -> FrameGroups:
    """Group detection ``rows`` (all of ``frame_idx`` when ``None``) by their frame.

    ``rows`` is normally one track's rows (``np.flatnonzero(object_id == track_id)``).
    """
    frame_idx = np.asarray(frame_idx)
    rows = (
        np.arange(len(frame_idx), dtype=np.int64)
        if rows is None
        else np.asarray(rows, dtype=np.int64)
    )
    if not len(rows):
        empty = np.zeros(0, dtype=np.int64)
        return FrameGroups(empty, empty, np.zeros(1, dtype=np.int64))
    frames_of_rows = frame_idx[rows].astype(np.int64)
    order = np.argsort(frames_of_rows, kind="stable")
    rows, frames_of_rows = rows[order], frames_of_rows[order]
    first = np.flatnonzero(np.diff(frames_of_rows, prepend=frames_of_rows[0] - 1))
    return FrameGroups(
        frames=frames_of_rows[first],
        rows=rows,
        starts=np.append(first, len(rows)).astype(np.int64),
    )


def track_frames(
    frame_idx: np.ndarray, object_id: np.ndarray, track_id: int
) -> FrameGroups:
    """Track ``track_id``'s rows, grouped by frame."""
    rows = np.flatnonzero(np.asarray(object_id).astype(np.int64) == int(track_id))
    return group_by_frame(frame_idx, rows)


def union_box(boxes: np.ndarray) -> np.ndarray:
    """``(4,)`` union of one frame's ``(n, 4)`` ``(x0, y0, x1, y1)`` boxes, in their dtype."""
    boxes = np.asarray(boxes).reshape(-1, 4)
    return np.concatenate([boxes[:, :2].min(axis=0), boxes[:, 2:].max(axis=0)])


def union_boxes(bbox: np.ndarray, groups: FrameGroups) -> np.ndarray:
    """``(F, 4)`` boxes, each the union of its frame's rows' ``(x0, y0, x1, y1)`` boxes.

    Same dtype as ``bbox``: a minimum or maximum is one of its inputs, so nothing is rounded.
    """
    bbox = np.asarray(bbox)
    if not len(groups):
        return np.zeros((0, 4), dtype=bbox.dtype)
    boxes = bbox[groups.rows].reshape(-1, 4)
    at = groups.starts[:-1]
    return np.concatenate(
        [
            np.minimum.reduceat(boxes[:, :2], at, axis=0),
            np.maximum.reduceat(boxes[:, 2:], at, axis=0),
        ],
        axis=1,
    )


def lead_rows(confidence: np.ndarray, groups: FrameGroups) -> np.ndarray:
    """``(F,)`` row index per frame: its highest-confidence row, the first one on a tie."""
    confidence = np.asarray(confidence)
    out = np.empty(len(groups), dtype=np.int64)
    for i in range(len(groups)):
        rows = groups.rows_of(i)
        out[i] = rows[int(np.argmax(confidence[rows]))]
    return out


def union_mask(
    counts: Sequence[str],
    size: tuple[int, int],
    *,
    out: tuple[int, int] | None = None,
) -> np.ndarray:
    """The OR of a frame's pieces' masks (COCO-RLE ``counts``), as ``decode_mask`` decodes one.

    ``size`` is the size the masks were encoded at and ``out`` the size to resize to, as for
    :func:`~detail.core.utils.decode_mask`. An empty string is an empty mask.
    """
    merged = decode_mask(str(counts[0]), size, out=out)
    for piece in counts[1:]:
        merged |= decode_mask(str(piece), size, out=out)
    return merged


def merge_detections(pieces: Sequence[Detection]) -> Detection:
    """One subject from a track's detections on one frame: union box, OR mask, and the
    highest-confidence piece's class and confidence (the first one on a tie).

    A piece without a box or mask leaves the merged one without it only if every piece lacks
    it. One piece is returned as it is.

    Raises:
        ValueError: ``pieces`` is empty.
    """
    if not pieces:
        raise ValueError("no detections to merge")
    if len(pieces) == 1:
        return pieces[0]
    lead = max(pieces, key=lambda d: float(d.confidence))
    boxes = [d.bbox for d in pieces if d.bbox is not None]
    masks = [d.mask for d in pieces if d.mask is not None]
    bbox = (
        None
        if not boxes
        else (
            min(b[0] for b in boxes),
            min(b[1] for b in boxes),
            max(b[2] for b in boxes),
            max(b[3] for b in boxes),
        )
    )
    mask = None
    if masks:
        mask = masks[0].copy()
        for piece in masks[1:]:
            mask |= piece
    return Detection(
        mask=mask,
        bbox=bbox,
        class_name=lead.class_name,
        confidence=lead.confidence,
        object_id=lead.object_id,
    )


def subject_of(detections: Sequence[Detection], track_id: int) -> Detection | None:
    """Track ``track_id``'s subject among one frame's ``detections`` (its pieces merged), or
    ``None`` when the track has no detection on the frame."""
    pieces = [
        d
        for d in detections
        if d.object_id is not None and int(d.object_id) == int(track_id)
    ]
    return merge_detections(pieces) if pieces else None
