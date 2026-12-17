"""The one-subject-per-frame merge, and the guard that every reader uses it (#154).

**The class.** A single-subject tracker gives the subject's id to several detections on one
frame (``anchor_tracker``'s secondaries: pieces of one animal the detector split). A reader
that wants "the track on this frame" and handles that rule itself gets it wrong in one of
three ways: it keys the rows by frame and the last piece wins (clip render cropped to one
piece), it returns a row per piece and the frame repeats (frame slices, the montage's crop
boxes), or it takes the track's first detection and drops the rest (clip footage, the masked
crops). Twelve readers had their own copy of the merge; three were wrong when #154 was filed,
and four more were found by sweeping for the shape.

**The guard.** The merge lives in ``detail/core/subject.py``. The source scan below fails on
any equality test against a detection's ``object_id`` (an attribute, or a column named for
it) anywhere else in ``detail/``, unless the site is listed in ``ALLOWED`` with why it does
not pick one subject. Picking a track's detections on a frame is how a reader starts its own
copy of the merge, so a new one fails here before it ships. The scan's own negative cases
are the three shapes above. ``tests/api/test_subject_readers.py`` runs the readers.
"""

import ast
from pathlib import Path

import numpy as np
import pytest

from detail.core import subject
from detail.core.dataclasses import Detection

PACKAGE = Path(__file__).resolve().parents[2] / "detail"

#: Sites that test a detection's ``object_id`` for equality and are not a subject merge.
ALLOWED = {
    # The mask pane colours every detection: the subject's pieces in the tint, other
    # animals grey. Every piece is drawn, so none is dropped.
    ("api/clip_views.py", "_is_subject"),
    # Per-track tables read from tracks.csv, which already has one row per (frame, track).
    ("analysis/location_plots.py", "read_tracks"),
    # Builds the preview cache's mask rows: one merged row per (frame, track) through
    # core/subject.py, grouping one frame's rows by track.
    ("api/previews.py", "_build_masks"),
    # Presence is a bool per frame; a second piece sets the same frame again.
    ("api/run_preview.py", "track_presence"),
    # Reads the preview cache's rows, which the builder above already merged.
    ("storage/previews.py", "rows_for"),
    # Selects the track's rows, then groups them with core/subject.group_by_frame.
    ("pipeline/embedding.py", "_turned_box_bounds"),
}


def _is_object_id(node: ast.AST) -> bool:
    if isinstance(node, ast.Attribute):
        return node.attr == "object_id" or _is_object_id(node.value)
    if isinstance(node, ast.Name):
        return "object_id" in node.id or node.id in ("ids", "oid", "oids")
    if isinstance(node, ast.Constant):
        return node.value == "object_id"  # column("object_id"), rows["object_id"]
    if isinstance(node, ast.Subscript):
        return _is_object_id(node.value) or _is_object_id(node.slice)
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute) and node.func.attr == "astype":
            return _is_object_id(node.func.value)
        return bool(node.args) and _is_object_id(node.args[0])
    return False


def _object_id_tests(source: str) -> list[tuple[str, int]]:
    """``(enclosing function, line)`` of every ``==`` / ``!=`` against an ``object_id``."""
    tree = ast.parse(source)
    found = []

    def visit(node: ast.AST, scope: str) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scope = node.name
        if isinstance(node, ast.Compare) and any(
            isinstance(op, (ast.Eq, ast.NotEq)) for op in node.ops
        ):
            if _is_object_id(node.left) or any(
                _is_object_id(c) for c in node.comparators
            ):
                found.append((scope, node.lineno))
        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    visit(tree, "<module>")
    return found


@pytest.mark.parametrize(
    "snippet",
    [
        # The first piece: what ClipFrame.subject and the masked crops did.
        "def f(dets, t):\n    return next(d for d in dets if d.object_id == int(t))",
        # The last piece wins, or the frame repeats: what track_rows and from_tracking did.
        "def f(object_id, t):\n    return np.flatnonzero(object_id == t)",
        "def f(a, t):\n    return a.column('object_id')[:].astype(int) == t",
    ],
)
def test_scan_catches_a_hand_written_subject_lookup(snippet):
    assert _object_id_tests(snippet) == [("f", 2)]


def test_scan_ignores_other_comparisons():
    assert _object_id_tests("def f(a, b):\n    return a.track_id == b") == []


def test_only_core_subject_picks_a_tracks_detections():
    found = []
    for path in sorted(PACKAGE.rglob("*.py")):
        rel = path.relative_to(PACKAGE).as_posix()
        if rel == "core/subject.py":
            continue
        for scope, line in _object_id_tests(path.read_text(encoding="utf-8-sig")):
            if (rel, scope) not in ALLOWED:
                found.append(f"detail/{rel}:{line} in {scope}()")
    assert not found, (
        "these pick a track's detections by hand; a track can have several on one frame, "
        "which are one subject. Use detail/core/subject.py (or list the site in ALLOWED "
        "with why it is not a subject merge):\n" + "\n".join(found)
    )


def test_every_allowed_site_still_exists():
    present = set()
    for path in sorted(PACKAGE.rglob("*.py")):
        rel = path.relative_to(PACKAGE).as_posix()
        for scope, _line in _object_id_tests(path.read_text(encoding="utf-8-sig")):
            present.add((rel, scope))
    assert ALLOWED <= present, f"stale ALLOWED entries: {sorted(ALLOWED - present)}"


# --------------------------------------------------------------------------- #
# The merge
# --------------------------------------------------------------------------- #
FRAME_IDX = np.array([0, 0, 0, 1, 2, 2], dtype=np.int64)
OBJECT_ID = np.array([0, 1, 0, 0, 0, 0], dtype=np.int32)
BBOX = np.array(
    [
        [0.1, 0.1, 0.3, 0.3],
        [0.0, 0.0, 0.9, 0.9],  # another animal on frame 0
        [0.4, 0.4, 0.6, 0.6],
        [0.2, 0.2, 0.4, 0.4],
        [0.5, 0.1, 0.7, 0.2],
        [0.1, 0.5, 0.2, 0.7],
    ],
    dtype=np.float32,
)


def test_track_frames_groups_a_tracks_rows_by_frame_in_row_order():
    groups = subject.track_frames(FRAME_IDX, OBJECT_ID, 0)
    assert groups.frames.tolist() == [0, 1, 2]
    assert [groups.rows_of(i).tolist() for i in range(3)] == [[0, 2], [3], [4, 5]]


def test_group_by_frame_keeps_row_order_when_frames_are_out_of_order():
    groups = subject.group_by_frame(np.array([5, 3, 5, 3]))
    assert groups.frames.tolist() == [3, 5]
    assert [groups.rows_of(i).tolist() for i in range(2)] == [[1, 3], [0, 2]]


def test_a_track_with_no_rows_has_no_frames():
    groups = subject.track_frames(FRAME_IDX, OBJECT_ID, 7)
    assert len(groups) == 0
    assert subject.union_boxes(BBOX, groups).shape == (0, 4)


def test_union_boxes_is_the_union_of_a_frames_pieces_in_their_dtype():
    boxes = subject.union_boxes(BBOX, subject.track_frames(FRAME_IDX, OBJECT_ID, 0))
    assert boxes.dtype == np.float32
    np.testing.assert_array_equal(
        boxes,
        np.array(
            [[0.1, 0.1, 0.6, 0.6], [0.2, 0.2, 0.4, 0.4], [0.1, 0.1, 0.7, 0.7]],
            dtype=np.float32,
        ),
    )
    np.testing.assert_array_equal(subject.union_box(BBOX[[4, 5]]), boxes[2])


def test_lead_rows_is_the_most_confident_piece_and_the_first_on_a_tie():
    confidence = np.array([0.5, 0.99, 0.8, 0.3, 0.6, 0.6], dtype=np.float32)
    groups = subject.track_frames(FRAME_IDX, OBJECT_ID, 0)
    assert subject.lead_rows(confidence, groups).tolist() == [2, 3, 4]


def _rle(mask: np.ndarray) -> str:
    from pycocotools import mask as mask_utils

    return mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))["counts"].decode(
        "ascii"
    )


def test_union_mask_ors_the_pieces_and_an_empty_piece_adds_nothing():
    a = np.zeros((8, 8), bool)
    a[1:3, 1:3] = True
    b = np.zeros((8, 8), bool)
    b[5:7, 4:8] = True
    merged = subject.union_mask([_rle(a), "", _rle(b)], (8, 8))
    np.testing.assert_array_equal(merged, a | b)
    resized = subject.union_mask([_rle(a), _rle(b)], (8, 8), out=(16, 16))
    assert resized.shape == (16, 16) and resized.sum() == 4 * (a | b).sum()


def _det(box, mask_cells, confidence, object_id=0):
    mask = np.zeros((4, 4), bool)
    for r, c in mask_cells:
        mask[r, c] = True
    return Detection(mask, box, "mouse", confidence, object_id)


def test_subject_of_merges_the_tracks_pieces_and_ignores_other_animals():
    pieces = [
        _det((0.1, 0.1, 0.3, 0.3), [(0, 0)], 0.4),
        _det((0.0, 0.0, 1.0, 1.0), [(3, 3)], 0.99, object_id=1),
        _det((0.5, 0.2, 0.6, 0.9), [(2, 1)], 0.7),
    ]
    merged = subject.subject_of(pieces, 0)
    assert merged.bbox == (0.1, 0.1, 0.6, 0.9)
    assert sorted(zip(*np.nonzero(merged.mask))) == [(0, 0), (2, 1)]
    assert merged.confidence == 0.7 and merged.object_id == 0
    assert pieces[0].mask.sum() == 1, "the merge must not write into a piece's mask"
    assert subject.subject_of(pieces, 5) is None


def test_one_piece_is_returned_unchanged_and_none_is_refused():
    only = _det((0.1, 0.1, 0.2, 0.2), [(1, 1)], 0.5)
    assert subject.merge_detections([only]) is only
    with pytest.raises(ValueError, match="no detections"):
        subject.merge_detections([])


def test_pieces_without_masks_or_boxes_merge_to_none_only_when_all_lack_them():
    bare = Detection(None, None, "mouse", 0.9, 0)
    boxed = _det((0.1, 0.1, 0.2, 0.2), [(1, 1)], 0.2)
    merged = subject.merge_detections([bare, boxed])
    assert merged.bbox == (0.1, 0.1, 0.2, 0.2) and merged.mask.sum() == 1
    assert subject.merge_detections([bare, bare]).mask is None
