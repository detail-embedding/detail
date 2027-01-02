"""A list of frames to leave out of a track: the CSV a person brings, and the spans it becomes.

One file can cover every recording of a batch. It is read once, where the run is launched, so a
misspelled recording or class is refused there rather than leaving a track silently uncleaned,
and the run keeps the frames themselves: nothing points back at the file (Tenet 9).

Frames are recording-global, as in ``tracks.csv``: 0 is the first frame of the first video part,
and later parts continue the count.
"""

import hashlib
import json
from collections.abc import Callable
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from detail.core.errors import UserInputError
from detail.importers._csv_common import read_rows
from detail.importers._csv_common import reject_duplicate_columns

RECORDING = "recording"
CLASS_NAME = "class_name"
FRAME = "frame_idx"
FIRST, LAST = "first_frame", "last_frame"
REASON = "reason"
#: Read past: a table exported by this tool carries it beside ``frame_idx``.
_IGNORED = frozenset({"t_ns"})
_KNOWN = frozenset({RECORDING, CLASS_NAME, FRAME, FIRST, LAST, REASON}) | _IGNORED


def read_frame_list(
    path: Path | str, resolve_recording: Callable[[str], str]
) -> list[dict]:
    """The file's frames as spans (``configs.track_clean.FrameSpan``), consecutive frames joined.

    Args:
        path: The CSV. It needs ``recording`` and either ``frame_idx`` or both ``first_frame``
            and ``last_frame``; ``class_name`` and ``reason`` are optional.
        resolve_recording: The recording id a name or id in the file means. Raises
            ``KeyError`` for one the experiment does not have.

    Raises:
        UserInputError: The header or a row cannot be used; a row is named by its line in the file.
    """
    header, rows = read_rows(Path(path))
    columns = [name.strip().lower() for name in header]
    reject_duplicate_columns(columns)
    _check_columns(columns)
    frames: dict[tuple[str, str | None, str], list[range]] = {}
    recordings: dict[str, str] = {}
    for raw in rows:
        line = raw.line
        row = {k: (raw.get(h) or "").strip() for k, h in zip(columns, header)}
        if not any(row.values()):
            continue
        name = row[RECORDING]
        if not name:
            raise UserInputError(f"line {line} names no recording")
        try:
            if name not in recordings:
                recordings[name] = resolve_recording(name)
        except KeyError as exc:
            raise UserInputError(f"line {line}: {exc.args[0]}") from exc
        key = (
            recordings[name],
            row.get(CLASS_NAME) or None,
            row.get(REASON, ""),
        )
        frames.setdefault(key, []).append(_row_frames(row, line))
    if not frames:
        raise UserInputError("the file lists no frames")
    return [
        {
            "recording_id": recording_id,
            "class_name": class_name,
            "first_frame": first,
            "last_frame": last,
            "reason": reason,
        }
        for (recording_id, class_name, reason), ranges in frames.items()
        for first, last in _joined(ranges)
    ]


def _check_columns(columns: list[str]) -> None:
    # Refused rather than skipped: a class column under another name ("mouse") would
    # otherwise leave one animal's frames out of every animal's track.
    unknown = sorted(set(columns) - _KNOWN)
    if unknown:
        raise UserInputError(
            f"unknown columns {unknown}; a frame list has {RECORDING}, {FRAME} (or {FIRST} "
            f"and {LAST}), and optionally {CLASS_NAME} and {REASON}"
        )
    if RECORDING not in columns:
        raise UserInputError(f"the file needs a {RECORDING} column")
    spans = {FIRST, LAST} & set(columns)
    if (FRAME in columns) == bool(spans) or len(spans) == 1:
        raise UserInputError(
            f"the file needs either a {FRAME} column, or both {FIRST} and {LAST}"
        )


def _row_frames(row: dict[str, str], line: int) -> range:
    names = (FRAME, FRAME) if FRAME in row else (FIRST, LAST)
    values = []
    for name in names:
        text = row[name]
        if not (text.isascii() and text.isdigit()):
            raise UserInputError(
                f"line {line}: {name} must be a whole number from 0, got {text!r}"
            )
        values.append(int(text))
    first, last = values
    if last < first:
        raise UserInputError(f"line {line}: {LAST} {last} is before {FIRST} {first}")
    return range(first, last + 1)


def _joined(ranges: Iterable[range]) -> list[tuple[int, int]]:
    """``ranges`` as sorted, non-overlapping ``(first, last)`` pairs, touching ones joined."""
    joined: list[list[int]] = []
    for first, last in sorted((r.start, r.stop - 1) for r in ranges):
        if joined and first <= joined[-1][1] + 1:
            joined[-1][1] = max(joined[-1][1], last)
        else:
            joined.append([first, last])
    return [(first, last) for first, last in joined]


def spans_for(spans: Iterable[dict], recording_id: str) -> list[dict]:
    """The spans of one recording."""
    return [s for s in spans if s["recording_id"] == recording_id]


def listed_frames(spans: Iterable[dict]) -> np.ndarray:
    """The distinct frames ``spans`` cover, sorted (int64)."""
    ranges = [np.arange(s["first_frame"], s["last_frame"] + 1) for s in spans]
    return np.unique(np.concatenate(ranges)) if ranges else np.empty(0, dtype=np.int64)


def count_frames(spans: Iterable[dict]) -> int:
    """How many distinct frames ``spans`` cover, without listing them."""
    joined = _joined(range(s["first_frame"], s["last_frame"] + 1) for s in spans)
    return sum(last - first + 1 for first, last in joined)


def fingerprint(spans: Iterable[dict]) -> str:
    """A short hash of *which frames of what* ``spans`` leave out: the same for the same frames
    however the file ordered, split or explained them."""
    frames: dict[tuple[str, str], list[range]] = {}
    for s in spans:
        key = (s["recording_id"], s.get("class_name") or "")
        frames.setdefault(key, []).append(range(s["first_frame"], s["last_frame"] + 1))
    canonical = [[*key, _joined(ranges)] for key, ranges in sorted(frames.items())]
    return hashlib.sha256(json.dumps(canonical).encode("utf-8")).hexdigest()[:16]
