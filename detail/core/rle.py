"""COCO run-length masks read as runs, not pixels (§26 *Assignment*).

A detection's mask is stored as a pycocotools compressed RLE string (§9). Two kinds of reader
want different things from it. A drawer, a crop or a shape statistic wants the ``(h, w)``
array, which is ``core.utils.decode_mask``. The keypoint track assignment wants to know
whether a handful of pixels around a pose's points are on the mask, and for that the array
is the wrong unit: an hour of one animal decoded 480k pixels 96,000 times to test 3 points
each time. :class:`RunMask` answers that question from the run lengths. ``ones_before(i)``
counts the mask's pixels before linear index ``i`` (column-major, as the format stores them)
by one binary search over the runs' ends, so "any pixel on in column ``x``, rows
``[y0, y1)``" is two searches whatever the frame size. A third reader, a view drawing every
proposal a model found, wants how many masks cover each pixel, and :func:`coverage` reads
that from the runs as well (``core.visualize.draw_encoded_detections``).

Pure numpy; this module imports neither cv2 nor pycocotools. The string format is
pycocotools' ``rleToString``: each run length is a sequence of 5-bit chunks, low bits first,
each chunk ``+ 48`` as a printable byte, ``0x20`` set on every chunk but the last, and
``0x10`` on the last chunk meaning the value is negative; from the fourth run on (index
``> 2``) the stored value is the difference from the run two before it. Runs are
column-major, alternate off / on, and start with an off run, which may be empty.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

# A run length needs at most this many 5-bit chunks before the shift below would leave
# int64; a longer sequence is a corrupt string, not a mask.
_MAX_CHUNKS = 12


def rle_counts(counts: str) -> np.ndarray:
    """Run lengths (``int64``) of a pycocotools compressed RLE string; ``""`` → empty.

    Raises:
        ValueError: The string is not a compressed RLE (a byte outside the printable range,
            a value cut off at the end, or a run that does not fit an ``int64``).
    """
    if not counts:
        return np.zeros(0, dtype=np.int64)
    code = np.frombuffer(counts.encode("ascii"), dtype=np.uint8).astype(np.int64) - 48
    if code.min() < 0 or code.max() > 63:
        raise ValueError("RLE string holds a byte outside the compressed range")
    bits = code & 0x1F
    last = (code & 0x20) == 0
    if not last[-1]:
        raise ValueError("RLE string ends inside a run length")
    first = np.concatenate(([True], last[:-1]))
    start = np.flatnonzero(first)
    chunk_in_value = np.arange(len(code)) - start[np.cumsum(first) - 1]
    if chunk_in_value.max() >= _MAX_CHUNKS:
        raise ValueError("RLE string holds a run length that does not fit an int64")
    partial = np.cumsum(bits << (5 * chunk_in_value))
    ends_at = np.flatnonzero(last)
    raw = partial[ends_at] - np.concatenate(([0], partial[ends_at[:-1]]))
    negative = (bits[ends_at] & 0x10) != 0
    raw[negative] -= np.int64(1) << (5 * (chunk_in_value[ends_at][negative] + 1))
    out = raw.copy()
    if len(out) > 3:
        out[3::2] = out[1] + np.cumsum(raw[3::2])
    if len(out) > 4:
        out[4::2] = out[2] + np.cumsum(raw[4::2])
    return out


def _grouped_cumsum(values: np.ndarray, group: np.ndarray) -> np.ndarray:
    """``np.cumsum`` of ``values``, restarted wherever ``group`` changes (groups contiguous)."""
    total = np.cumsum(values)
    starts = np.flatnonzero(np.concatenate(([True], group[1:] != group[:-1])))
    before = total[starts] - values[starts]
    return total - np.repeat(before, np.diff(np.append(starts, len(values))))


def runs_of_many(texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """``rle_counts`` of several strings in one pass: ``(counts, owner)``.

    ``counts`` holds every string's run lengths, string after string; ``owner`` says which
    string (its index in ``texts``) each run belongs to. An empty string has no runs. One
    numpy pass for the lot instead of a dozen small calls per string: at two hundred
    proposals a frame, those calls were most of the cost of reading the masks. A string's
    runs are exactly ``rle_counts``'s for it (``tests/core/test_rle.py`` holds the two
    together).

    Raises:
        ValueError: As ``rle_counts``, for any of the strings.
    """
    lengths = np.fromiter(map(len, texts), dtype=np.int64, count=len(texts))
    if not lengths.any():
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    text = "".join(texts).encode("ascii")
    code = np.frombuffer(text, dtype=np.uint8).astype(np.int64) - 48
    if code.min() < 0 or code.max() > 63:
        raise ValueError("RLE string holds a byte outside the compressed range")
    bits = code & 0x1F
    last = (code & 0x20) == 0
    nonempty = np.flatnonzero(lengths)
    string_ends = np.cumsum(lengths)[nonempty] - 1
    if not last[string_ends].all():
        raise ValueError("RLE string ends inside a run length")
    # From here as `rle_counts`: a string ends on a last chunk, so no value spans two strings.
    first = np.concatenate(([True], last[:-1]))
    start = np.flatnonzero(first)
    chunk_in_value = np.arange(len(code)) - start[np.cumsum(first) - 1]
    if chunk_in_value.max() >= _MAX_CHUNKS:
        raise ValueError("RLE string holds a run length that does not fit an int64")
    partial = np.cumsum(bits << (5 * chunk_in_value))
    ends_at = np.flatnonzero(last)
    raw = partial[ends_at] - np.concatenate(([0], partial[ends_at[:-1]]))
    negative = (bits[ends_at] & 0x10) != 0
    raw[negative] -= np.int64(1) << (5 * (chunk_in_value[ends_at][negative] + 1))
    owner = nonempty[np.searchsorted(string_ends, ends_at)]
    position = np.arange(len(raw)) - np.searchsorted(owner, owner)
    # From the fourth run on, a value is the difference from the run two before it, within
    # its own string: a running sum over the odd runs from the second, and over the even
    # runs from the third, each restarted at every string.
    out = raw.copy()
    for lead in (1, 2):
        picked = np.flatnonzero((position >= lead) & (position % 2 == lead % 2))
        if picked.size:
            out[picked] = _grouped_cumsum(raw[picked], owner[picked])
    return out, owner


@dataclass(frozen=True)
class Coverage:
    """How many masks cover each pixel, over the one box on the frame that holds them all.

    ``counts`` is that box, ``(rows, cols)`` ``int32``, placed at ``(y0, x0)``; every pixel
    outside it is covered by none. ``boxes`` are ``(y0, y1, x0, x1)`` boxes in ``counts`` that
    between them hold every covered pixel: the whole of it when the masks crowd together, or
    each mask's own box when they are scattered, so a reader can skip what nothing covers.
    They may overlap.
    """

    y0: int
    x0: int
    counts: np.ndarray
    boxes: tuple[tuple[int, int, int, int], ...]


def coverage(counts: Iterable[str], size: tuple[int, int]) -> Coverage | None:
    """How many of the masks cover each pixel, read from their runs without decoding one.

    The sum of the decoded masks, at a cost of their runs plus one pass over the pixels
    they reach, where summing decoded masks costs a full-frame decode and a pass per mask.
    That difference is what a view drawing every proposal a model found pays: two hundred
    masks on a 720p frame were two hundred decodes (#144).

    Each mask's on-runs are marked where they start (+1) and stop (−1) in a difference array
    over a box, and a running sum turns the marks into counts. Indices are column-major, as
    the format stores them. The box is chosen for cost: one box around every mask when the
    masks' own boxes would add up to more than it (crowded proposals, a threshold of 0), or
    each mask's own box when they add up to less (a few masks far apart, which one box
    around all of them would make a pass over most of the frame).

    ``None`` when no mask has a pixel; ``""`` is an all-off mask, as
    ``core.utils.decode_mask`` reads it.

    Raises:
        ValueError: A string is not a compressed RLE, or its runs cover another number of
            pixels than ``h * w`` (a mask of another size).
    """
    h, w = int(size[0]), int(size[1])
    runs, owner = runs_of_many(list(counts))
    if runs.size == 0:
        return None
    ends = _grouped_cumsum(runs, owner)
    firsts = np.flatnonzero(np.concatenate(([True], owner[1:] != owner[:-1])))
    covered = ends[np.append(firsts[1:], len(runs)) - 1]
    bad = (covered != h * w) | (np.minimum.reduceat(runs, firsts) < 0)
    if bad.any():
        pixels = int(covered[np.argmax(bad)])
        raise ValueError(
            f"RLE runs cover {pixels} pixels of a {h}x{w} mask, not {h * w}"
        )
    position = np.arange(len(runs)) - np.repeat(
        firsts, np.diff(np.append(firsts, len(runs)))
    )
    on = (position % 2 == 1) & (runs > 0)
    stop, mask = ends[on], owner[on]
    start = stop - runs[on]
    if start.size == 0:
        return None
    # A run that crosses into the next column covers that column's top and the last one's
    # bottom, so its rows are all of them; any other run sits in one column.
    col0, col1 = start // h, (stop - 1) // h
    wraps = col0 != col1
    row0 = np.where(wraps, 0, start % h)
    row1 = np.where(wraps, h, (stop - 1) % h + 1)
    groups = np.flatnonzero(np.concatenate(([True], mask[1:] != mask[:-1])))
    bx0 = np.minimum.reduceat(col0, groups)
    bx1 = np.maximum.reduceat(col1, groups) + 1
    by0 = np.minimum.reduceat(row0, groups)
    by1 = np.maximum.reduceat(row1, groups)
    y0, y1, x0, x1 = int(by0.min()), int(by1.max()), int(bx0.min()), int(bx1.max())
    out = np.zeros((y1 - y0, x1 - x0), dtype=np.int32)
    if int(((bx1 - bx0) * (by1 - by0)).sum()) >= (y1 - y0) * (x1 - x0):
        out[...] = _count_in_box(start, stop, (y0, y1, x0, x1), h)
        return Coverage(y0, x0, out, ((0, y1 - y0, 0, x1 - x0),))
    boxes = []
    for g, (a, b) in enumerate(zip(groups, np.append(groups[1:], len(mask)))):
        box = (int(by0[g]), int(by1[g]), int(bx0[g]), int(bx1[g]))
        local = (box[0] - y0, box[1] - y0, box[2] - x0, box[3] - x0)
        out[local[0] : local[1], local[2] : local[3]] += _count_in_box(
            start[a:b], stop[a:b], box, h
        )
        boxes.append(local)
    return Coverage(y0, x0, out, tuple(boxes))


def _count_in_box(
    start: np.ndarray, stop: np.ndarray, box: tuple[int, int, int, int], h: int
) -> np.ndarray:
    """How many of the runs ``[start, stop)`` cover each pixel of ``box`` ``(y0, y1, x0,
    x1)``, every run inside it: a difference array over the box's own column-major order.
    """
    y0, y1, x0, x1 = box
    rows = y1 - y0
    if rows == h:
        a, b = start - x0 * h, stop - x0 * h
    else:  # not full height, so no run wraps a column and each sits in one
        a = (start // h - x0) * rows + (start % h - y0)
        b = a + (stop - start)
    n = rows * (x1 - x0)
    marks = np.bincount(a, minlength=n + 1) - np.bincount(b, minlength=n + 1)
    return np.cumsum(marks[:n], dtype=np.int32).reshape(x1 - x0, rows).T


class RunMask:
    """A ``(h, w)`` bool mask held as its runs, counting exactly over pixel-index ranges.

    Pixel ``(y, x)`` has linear index ``x * h + y``. Runs alternate off / on from an off run.
    """

    __slots__ = (
        "size",
        "counts",
        "n_ones",
        "_ends",
        "_starts",
        "_ones_before",
        "_is_one",
    )

    def __init__(self, counts: np.ndarray, size: tuple[int, int]) -> None:
        h, w = int(size[0]), int(size[1])
        counts = np.asarray(counts, dtype=np.int64).reshape(-1)
        total = int(counts.sum()) if len(counts) else 0
        if (len(counts) and int(counts.min()) < 0) or total != h * w:
            raise ValueError(
                f"RLE runs cover {total} pixels of a {h}x{w} mask, not {h * w}"
            )
        n = len(counts)
        self.size = (h, w)
        self.counts = counts
        ends = np.cumsum(counts)
        is_one = (np.arange(n) & 1) == 1
        ones = np.where(is_one, counts, 0)
        self.n_ones = int(ones.sum())
        # One sentinel run past the end, so an index equal to h*w resolves to "after
        # everything" rather than off the arrays.
        self._ends = ends
        self._starts = np.concatenate((ends - counts, [h * w]))
        self._is_one = np.concatenate((is_one, [False]))
        self._ones_before = np.concatenate(([0], np.cumsum(ones)))

    @classmethod
    def from_counts_str(cls, counts: str, size: tuple[int, int]) -> "RunMask":
        """From the zarr's ``mask_rle`` string; ``""`` is an all-off mask, as ``decode_mask``."""
        h, w = int(size[0]), int(size[1])
        if not counts:
            return cls(np.array([h * w], dtype=np.int64), (h, w))
        return cls(rle_counts(counts), (h, w))

    @classmethod
    def from_box(
        cls, x0: int, y0: int, x1: int, y1: int, size: tuple[int, int]
    ) -> "RunMask":
        """The filled box ``[x0, x1) × [y0, y1)`` clipped to the grid; empty when degenerate."""
        h, w = int(size[0]), int(size[1])
        x0, x1 = max(int(x0), 0), min(max(int(x1), 0), w)
        y0, y1 = max(int(y0), 0), min(max(int(y1), 0), h)
        if x0 >= x1 or y0 >= y1:
            return cls(np.array([h * w], dtype=np.int64), (h, w))
        n_cols = x1 - x0
        counts = np.empty(2 * n_cols + 1, dtype=np.int64)
        counts[0] = x0 * h + y0
        counts[1::2] = y1 - y0
        counts[2::2] = (h - y1) + y0
        counts[-1] = (h - y1) + (w - x1) * h
        return cls(counts, (h, w))

    def ones_before(self, index: np.ndarray) -> np.ndarray:
        """On pixels with linear index ``< index``, for ``0 <= index <= h * w`` (vectorised)."""
        index = np.asarray(index, dtype=np.int64)
        run = np.searchsorted(self._ends, index, side="right")
        partial = np.where(self._is_one[run], index - self._starts[run], 0)
        return self._ones_before[run] + partial

    def any_in_columns(
        self, x: np.ndarray, y0: np.ndarray, y1: np.ndarray
    ) -> np.ndarray:
        """Whether column ``x`` has an on pixel in rows ``[y0, y1)``; inputs on the grid."""
        base = np.asarray(x, dtype=np.int64) * self.size[0]
        return (self.ones_before(base + y1) - self.ones_before(base + y0)) > 0

    def to_array(self) -> np.ndarray:
        """The ``(h, w)`` bool array: tests and debugging, never the hot path."""
        h, w = self.size
        flat = np.repeat(self._is_one[:-1], self.counts)
        return flat.reshape(w, h).T
