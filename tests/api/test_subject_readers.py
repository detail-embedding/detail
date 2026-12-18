"""Every reader of "the track on this frame" sees one subject when the tracker split it (#154).

``anchor_tracker`` (the default) gives the subject's id to up to ``max_secondary`` extra
detections on a frame: pieces of the same animal. Here frame 0 holds the subject in two
pieces, frame 1 in one, and another animal shares frame 0. Each reader must answer with one
entry for frame 0 whose box is the union of the pieces and whose mask is their OR.

On ``main`` before #154, ``track_rows`` kept only the last piece, ``subject_boxes`` and
``from_tracking`` listed frame 0 twice, and ``ClipFrame.subject`` kept the first piece. The
rule they share is ``core/subject.py``; ``tests/core/test_subject.py`` is its scan.
"""

import numpy as np
import pytest

from detail.api import clip_render
from detail.api import frame_slices
from detail.api.clip_views import ClipFrame
from detail.api.run_preview import TrackingPreview
from detail.core.dataclasses import Detection
from detail.pipeline import embedding
from detail.pipeline import subject_frames
from detail.storage.zarr_io import DetectionPartReader
from detail.storage.zarr_io import PartZarrReader

PIECE_A = (0.1, 0.1, 0.3, 0.3)
PIECE_B = (0.4, 0.4, 0.6, 0.6)
UNION = (0.1, 0.1, 0.6, 0.6)


@pytest.fixture
def split(processed_recording):
    """A recording whose track 0 is in two pieces on frame 0 and one on frame 1."""
    it = processed_recording
    a, b = it.square(4, 12, 4, 12), it.square(16, 24, 16, 24)
    other = it.square(30, 36, 30, 36)
    rec = it.add_recording(
        "recording_002",
        detections=[
            (0, 0, PIECE_A, a),
            (0, 1, (0.75, 0.75, 0.9, 0.9), other),
            (0, 2, PIECE_B, b),
            (1, 0, PIECE_A, a),
        ],
        object_ids=[0, 1, 0, 0],
    )
    return rec, a.astype(bool) | b.astype(bool), a.astype(bool)


def test_clip_render_crops_to_the_union_and_draws_every_piece(split):
    rec, both, _ = split
    rows = clip_render.track_rows(TrackingPreview(rec.dir, "track_01")._parts[0], 0)
    assert sorted(rows) == [0, 1]
    box, pieces = rows[0]
    np.testing.assert_allclose(box, UNION, atol=1e-6)
    mask = clip_render._mask_image((40, 40), pieces)[:, :, 0] > 0
    np.testing.assert_array_equal(mask, both)


def test_subject_boxes_has_one_union_box_per_frame(split):
    rec, _, _ = split
    frames, boxes = TrackingPreview(rec.dir, "track_01").subject_boxes(0, 0, 0, 1)
    assert frames.tolist() == [0, 1]
    np.testing.assert_allclose(boxes, [UNION, PIECE_A], atol=1e-6)


def test_subject_masks_ors_the_pieces(split):
    rec, both, single = split
    masks = TrackingPreview(rec.dir, "track_01").subject_masks(0, 0, [0, 1], (40, 40))
    np.testing.assert_array_equal(masks[0], both)
    np.testing.assert_array_equal(masks[1], single)


def test_frame_slices_have_one_row_per_frame(split):
    rec, _, _ = split
    sl = frame_slices.from_tracking(rec.dir, tracking_run_id="track_01", track_id=0)
    assert sl.frame_idx.tolist() == [0, 1]


def test_clip_frame_subject_is_every_piece():
    a = np.zeros((40, 40), bool)
    a[4:12, 4:12] = True
    b = np.zeros((40, 40), bool)
    b[16:24, 16:24] = True
    detections = [
        Detection(a, PIECE_A, "mouse", 0.9, 0),
        Detection(np.zeros((40, 40), bool), (0.75, 0.75, 0.9, 0.9), "mouse", 0.95, 1),
        Detection(b, PIECE_B, "mouse", 0.8, 0),
    ]
    frame = ClipFrame(None, (40, 40), detections, 0, 0, 0)
    assert frame.subject(0).bbox == UNION
    np.testing.assert_array_equal(frame.subject_mask(0), a | b)


def test_the_sampler_and_embedding_see_one_subject_per_frame(split):
    rec, both, _ = split
    det_dir = rec.dir / "detections" / "det_01"
    det = subject_frames._part_columns(DetectionPartReader(det_dir / "part_001.zarr"))
    assign = rec.dir / "tracking" / "track_01" / "assignments" / "part_001.zarr"
    object_id = PartZarrReader(assign, "track_assignment").column("object_id")[:]
    found = subject_frames.subject_frames(det, object_id, 0, 1)
    assert [f["frame_idx"] for f in found] == [0, 1]
    np.testing.assert_allclose(found[0]["bbox"], UNION, atol=1e-6)
    np.testing.assert_array_equal(
        subject_frames.subject_mask(det, found[0]["rows"], (40, 40)), both
    )
    frames, _ = embedding.track_frames_at_cadence(
        det_dir / "part_001.zarr", assign, 0, 1
    )
    assert frames.tolist() == [0, 1]
    # The canvas fits the union of the pieces: 0.5 of 40 px.
    assert embedding._largest_mask_px(rec.dir, "track_01", [0]) == 20
