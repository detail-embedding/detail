"""The CSV of frames to leave out of a track (§13), and the spans it becomes."""

import pytest

from detail.storage import frame_list

_IDS = {"session A": "recording_001", "session B": "recording_002"}


def _read(tmp_path, text):
    path = tmp_path / "frames.csv"
    path.write_text(text, encoding="utf-8")
    return frame_list.read_frame_list(path, _IDS.__getitem__)


def _pairs(spans):
    return [(s["first_frame"], s["last_frame"]) for s in spans]


def test_consecutive_frames_join_into_spans_in_any_order_and_repeated(tmp_path):
    spans = _read(
        tmp_path,
        "recording,frame_idx\nsession A,7\nsession A,5\nsession A,6\nsession A,6\n"
        "session A,9\n",
    )
    assert _pairs(spans) == [(5, 7), (9, 9)]
    assert spans[0]["recording_id"] == "recording_001"
    assert spans[0]["class_name"] is None


def test_spans_are_read_with_both_ends_included(tmp_path):
    spans = _read(
        tmp_path, "recording,first_frame,last_frame\nsession B,0,3\nsession B,4,4\n"
    )
    assert _pairs(spans) == [(0, 4)]
    assert frame_list.listed_frames(spans).tolist() == [0, 1, 2, 3, 4]
    assert frame_list.count_frames(spans) == 5


def test_class_and_reason_are_kept_apart_and_blank_rows_skipped(tmp_path):
    spans = _read(
        tmp_path,
        "Recording,Class_Name,frame_idx,t_ns,reason\n"
        'session A,resident,1,100,"hand, or sleeve"\n'
        ",,,,\n"
        "session A,intruder,2,200,\n"
        "session A,,3,300,\n",
    )
    assert [(s["class_name"], s["first_frame"], s["reason"]) for s in spans] == [
        ("resident", 1, "hand, or sleeve"),
        ("intruder", 2, ""),
        (None, 3, ""),
    ]


@pytest.mark.parametrize(
    "text, message",
    [
        ("recording,mouse,frame_idx\nsession A,x,1\n", r"unknown columns \['mouse'\]"),
        ("frame_idx\n1\n", "needs a recording column"),
        ("recording\nsession A\n", "either a frame_idx column, or both"),
        ("recording,first_frame\nsession A,1\n", "either a frame_idx column, or both"),
        (
            "recording,frame_idx,first_frame,last_frame\nsession A,1,1,1\n",
            "either a frame_idx column, or both",
        ),
        ("recording,frame_idx,frame_idx\nsession A,1,1\n", "more than once"),
        ("recording,frame_idx\n,1\n", "line 2 names no recording"),
        ("recording,frame_idx\nsession A,1\nsession A,-1\n", "line 3: frame_idx must"),
        ("recording,frame_idx\nsession A,1.0\n", "line 2: frame_idx must be a whole"),
        ("recording,frame_idx\nsession A,\n", "line 2: frame_idx must be a whole"),
        (
            "recording,first_frame,last_frame\nsession A,5,4\n",
            "line 2: last_frame 4 is",
        ),
        ("recording,frame_idx\nsession C,1\n", "line 2: session C"),
        ("recording,frame_idx\n", "lists no frames"),
    ],
)
def test_a_list_that_cannot_be_used_is_refused_by_line(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        _read(tmp_path, text)


def _span(first, last, recording="recording_001", class_name=None, reason=""):
    return {
        "recording_id": recording,
        "class_name": class_name,
        "first_frame": first,
        "last_frame": last,
        "reason": reason,
    }


def test_spans_for_takes_this_recording():
    spans = [_span(1, 1), _span(4, 4, recording="recording_002")]
    assert _pairs(frame_list.spans_for(spans, "recording_001")) == [(1, 1)]


def test_fingerprint_is_the_frames_not_how_they_were_written():
    one = frame_list.fingerprint([_span(1, 4)])
    split = [_span(3, 4, reason="x"), _span(1, 2), _span(2, 3)]
    assert frame_list.fingerprint(split) == one
    assert frame_list.fingerprint([_span(1, 5)]) != one
    assert frame_list.fingerprint([_span(1, 4, class_name="a")]) != one
    assert frame_list.fingerprint([_span(1, 4, recording="recording_002")]) != one
