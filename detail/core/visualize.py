"""Shared mask / bbox / label drawing helpers (§15).

Pure functions over RGB uint8 frames — no Qt (Tenet 3), no model backends
(Tenet 13), no experiment state (Tenet 2). Callers compose by chaining: each
primitive returns a new ``np.ndarray`` and never mutates its input. The same
calls work from pipeline runners (prompt test, render preview, tracking preview)
and from a future GUI panel that wraps the resulting frame in a ``QImage``.

Scope is intentionally narrow — only the primitives an existing caller needs.
``draw_polygon`` (arenas / ROIs) and ``draw_point`` (PointCue handles, vertex
editing) land when their use cases are implemented, not speculatively. The
trail primitives at the end (``draw_fading_paths``, ``fade_weights``,
``draw_onion_skin``) came with their caller, the clip window
(``api/clip_views.py``), and the montage draws its mask outline through the
same ``fade_weights`` so the two agree about how a trail fades.
"""

import random
from typing import Iterable, Mapping, Sequence

import cv2
import numpy as np

from detail.core import rle
from detail.core.chart_theme import LIGHT, rgb
from detail.core.dataclasses import Detection
from detail.core.skeleton import Skeleton

RGB = tuple[int, int, int]
BboxXYXYNorm = tuple[float, float, float, float]


# The chart theme's identity colours (Okabe-Ito minus black and yellow), as RGB and in the
# theme's order — one palette, so a track or a cluster is the same colour on a video frame as
# in the chart beside it. This was a second copy in a *different* order, which made the first
# cluster orange on screen and blue in its exported figure. Canonical (light-theme) steps: a
# frame is not a chart surface and does not change with the application's theme.
PALETTE_OKABE_ITO: tuple[RGB, ...] = tuple(rgb(c) for c in LIGHT.categorical)

#: The default tint for a subject's mask when nothing names a colour — Okabe-Ito amber, which
#: was this palette's first slot before it took the chart order, kept by name so rendered clips
#: did not change colour when the charts did.
MASK_TINT: RGB = rgb(LIGHT.hue("orange"))


def assign_colors(
    keys: list[str],
    *,
    seed: int | None = None,
    palette: tuple[RGB, ...] = PALETTE_OKABE_ITO,
) -> dict[str, RGB]:
    """Assign one palette color per key.

    Deterministic given a seed (re-runs with the same seed produce the same
    mapping); random when ``seed`` is ``None``. Cycles the palette when
    ``len(keys) > len(palette)``.

    Raises:
        ValueError: If ``palette`` is empty.
    """
    if not palette:
        raise ValueError("palette must contain at least one color")
    rng = random.Random(seed)
    shuffled = list(palette)
    rng.shuffle(shuffled)
    return {key: shuffled[i % len(shuffled)] for i, key in enumerate(keys)}


def _blend_mask_into(
    out: np.ndarray, mask: np.ndarray | None, color: RGB, alpha: float
) -> None:
    """Blend a mask into ``out`` **in place** — the shared body of the two mask paths."""
    h, w = out.shape[:2]
    if mask is None or mask.shape != (h, w):
        return
    # Blend inside the mask's bounding box, not across the frame. A subject fills a small part
    # of an arena, and
    # `out[mask > 0]` builds a frame-sized boolean, scans it, gathers and scatters, all at full
    # resolution however small the animal is. The box is several times faster for
    # byte-identical output. It is the largest item in drawing a masked frame, and
    # at 40 frames a second it was the reason playback with masks could not reach 1x.
    rows = np.any(mask, axis=1)
    if not rows.any():
        return
    cols = np.any(mask, axis=0)
    y0 = int(np.argmax(rows))
    y1 = len(rows) - int(np.argmax(rows[::-1]))
    x0 = int(np.argmax(cols))
    x1 = len(cols) - int(np.argmax(cols[::-1]))
    window = out[y0:y1, x0:x1]
    pixels = mask[y0:y1, x0:x1] > 0
    tint = np.asarray(color, dtype=np.float32)
    window[pixels] = ((1.0 - alpha) * window[pixels] + alpha * tint).astype(np.uint8)


def _outline_bbox_into(
    out: np.ndarray,
    bbox_xyxy_norm: BboxXYXYNorm | None,
    color: RGB,
    label: str | None,
    thickness: int,
) -> None:
    """Outline a bbox on ``out`` **in place** (cv2's own draw calls already mutate)."""
    if bbox_xyxy_norm is None:
        return
    h, w = out.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy_norm
    p1 = (int(round(x1 * w)), int(round(y1 * h)))
    p2 = (int(round(x2 * w)), int(round(y2 * h)))
    cv2.rectangle(out, p1, p2, color, thickness)
    if label:
        cv2.putText(
            out,
            label,
            (p1[0], max(0, p1[1] - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )


def bgr_to_rgb(frame: np.ndarray) -> np.ndarray:
    """Swap a decoded BGR frame's channels, contiguously.

    ``frame[:, :, ::-1].copy()`` reads the same and costs 45x more: on a 1080p frame the
    numpy reverse-and-copy measures 5.36 ms against cv2's 0.12 ms, because cv2 has a SIMD
    path and a strided fancy-index copy does not. Per frame in a loop that is the whole
    difference between a clip that plays and one you wait for. The outputs are bit-identical.
    """
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def rgb_to_bgr(frame: np.ndarray) -> np.ndarray:
    """The inverse of :func:`bgr_to_rgb`. Same swap, same reason to use it."""
    return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)


def draw_mask(
    frame: np.ndarray,
    mask: np.ndarray | None,
    color: RGB,
    *,
    alpha: float = 0.5,
) -> np.ndarray:
    """Blend a translucent mask fill onto an RGB frame.

    Returns the input unchanged (copy) if ``mask`` is ``None`` or shape-mismatched.
    """
    out = frame.copy()
    _blend_mask_into(out, mask, color, alpha)
    return out


def draw_bbox(
    frame: np.ndarray,
    bbox_xyxy_norm: BboxXYXYNorm | None,
    color: RGB,
    *,
    label: str | None = None,
    thickness: int = 2,
) -> np.ndarray:
    """Outline a normalized [0,1] bbox; optional label above the top edge."""
    out = frame.copy()
    _outline_bbox_into(out, bbox_xyxy_norm, color, label, thickness)
    return out


def _label(class_name: str, confidence: float) -> str:
    return f"{class_name} {confidence:.2f}"


def _label_for(det: Detection) -> str:
    return _label(det.class_name, det.confidence)


def draw_detections(
    frame: np.ndarray,
    detections: Iterable[Detection],
    color: RGB,
    *,
    min_conf: float = 0.0,
) -> np.ndarray:
    """Recurring pattern: draw every detection in a list with one color.

    Mask fill + bbox outline + ``class_name conf`` label per detection. ``min_conf``
    draws only detections scoring at or above it; the default draws everything.

    Every mask first, then every outline and label on top of them. Drawn detection by
    detection, a later mask tinted the box and label of every detection before it, so where
    proposals overlap the text went half-hidden; and the order is what lets
    ``draw_encoded_detections`` draw the same picture byte for byte.

    Copies the frame **once**, not once per primitive: the previous form chained
    ``draw_mask`` / ``draw_bbox``, each of which copies, so a frame carrying N
    detections was copied 2N times. That is invisible at a threshold of 0.5 and
    ruinous at 0.0, where a frame can carry every proposal the model found.
    """
    return draw_detections_by_class(
        frame, detections, {}, default=color, min_conf=min_conf
    )


def draw_detections_by_class(
    frame: np.ndarray,
    detections: Iterable[Detection],
    colors: dict[str, RGB],
    *,
    default: RGB = (255, 255, 255),
    min_conf: float = 0.0,
) -> np.ndarray:
    """``draw_detections`` where each detection takes its class's own color.

    Exists so a multi-class overlay is one copy rather than one per detection — the
    per-detection ``draw_detections`` loop callers used to write was the 2N-copy shape
    described above.
    """
    out = frame.copy()
    kept = [det for det in detections if det.confidence >= min_conf]
    for det in kept:
        _blend_mask_into(out, det.mask, colors.get(det.class_name, default), 0.5)
    for det in kept:
        if det.bbox is not None:
            color = colors.get(det.class_name, default)
            _outline_bbox_into(out, det.bbox, color, _label_for(det), 2)
    return out


#: The column names of a detection zarr (§9) an encoded drawer reads.
ENCODED_COLUMNS = ("mask_rle", "bbox", "class_name", "confidence")

#: Blends past this many change nothing. After ``k`` blends at alpha 0.5 a pixel is
#: ``t + floor((v - t) / 2**k)``, and ``|v - t|`` is under ``2**8``, so from the eighth on it
#: stays at ``t`` (or ``t - 1`` below it). Eight also keeps ``v + t * (2**k - 1)`` in ``uint16``.
_SATURATED_BLENDS = 8


def draw_encoded_detections(
    frame: np.ndarray, columns: Mapping[str, Sequence], color: RGB
) -> np.ndarray:
    """``draw_detections`` for detections whose masks are still run-length encoded.

    The same picture, byte for byte, at a cost that does not grow with the number of
    masks the way decoding them does. ``columns`` is a detection zarr's
    ``ENCODED_COLUMNS`` (§9), one entry per detection, every one of which is drawn: filter
    on ``confidence`` before calling, so a row nobody will see costs nothing. ``color``
    is an integer RGB, as every palette here is.

    This is the drawer for a view that holds every proposal a model found and redraws at
    a threshold the user moves. Decoded one at a time, two hundred proposals on a 720p
    frame cost two hundred full-frame decodes and blends, about 2 ms each, and a 50-frame
    grid at a threshold of 0 took minutes (#144). Here the masks' runs give how many of
    them cover each pixel (``core.rle.coverage``) and one closed-form blend stands for all
    of them.

    Raises:
        ValueError: A mask is not a compressed RLE of ``frame``'s size.
    """
    n = len(columns["mask_rle"])
    return _draw_encoded(frame, columns, [color] * n)


def draw_encoded_detections_by_class(
    frame: np.ndarray,
    columns: Mapping[str, Sequence],
    colors: dict[str, RGB],
    *,
    default: RGB = (255, 255, 255),
) -> np.ndarray:
    """``draw_encoded_detections`` where each detection takes its class's own color —
    ``draw_detections_by_class``'s picture, byte for byte.

    Raises:
        ValueError: A mask is not a compressed RLE of ``frame``'s size.
    """
    names = columns["class_name"]
    return _draw_encoded(frame, columns, [colors.get(str(c), default) for c in names])


def _draw_encoded(
    frame: np.ndarray, columns: Mapping[str, Sequence], row_colors: list[RGB]
) -> np.ndarray:
    out = frame.copy()
    masks = columns["mask_rle"]
    # Consecutive detections of one colour fold into one blend; a change of colour starts the
    # next. Consecutive, never every row of a colour at once: where two colours overlap, the
    # one blended last is on top, and grouping across the change would reorder them.
    start = 0
    for stop in range(1, len(masks) + 1):
        if stop < len(masks) and row_colors[stop] == row_colors[start]:
            continue
        group = [str(m) for m in masks[start:stop]]
        covered = rle.coverage(group, out.shape[:2])
        if covered is not None:
            _blend_coverage_into(out, covered, row_colors[start])
        start = stop
    rows = zip(columns["bbox"], columns["class_name"], columns["confidence"])
    for (bbox, class_name, confidence), color in zip(rows, row_colors):
        if bbox is None:
            continue
        label = _label(str(class_name), float(confidence))
        _outline_bbox_into(out, tuple(float(x) for x in bbox), color, label, 2)
    return out


def _blend_coverage_into(out: np.ndarray, covered: rle.Coverage, color: RGB) -> None:
    """Blend ``color`` into ``out`` in place, as if each pixel's covering masks had been
    blended one after another at alpha 0.5 — and to the same bytes.

    One blend of ``_blend_mask_into`` at alpha 0.5 is ``(v + t) // 2`` exactly: it adds
    halves of integers, which floating point holds exactly, then truncates. ``k`` of them
    nest to ``(v + t * (2**k - 1)) >> k`` (``floor((floor(a / m) + c) / n)`` is
    ``floor((a + c * m) / (m * n))`` for integers), which ``tests/core/test_visualize.py``
    checks against the sequential blend for every ``v``, ``t`` and ``k``. ``k = 0`` leaves
    ``v`` as it is, so the formula runs over a whole box with no mask, and in ``uint16``.

    Empties ``covered.counts`` box by box as it goes, so a pixel in two overlapping boxes
    is blended once.

    One channel at a time: broadcast across all three at once, numpy's innermost loop is
    three elements long, and a 720p box took 22 ms where three planes take 8.
    """
    for y0, y1, x0, x1 in covered.boxes:
        counts = covered.counts[y0:y1, x0:x1]
        shift = np.minimum(counts, _SATURATED_BLENDS).astype(np.uint16)
        scale = (np.uint16(1) << shift) - np.uint16(1)
        top, left = covered.y0 + y0, covered.x0 + x0
        window = out[top : top + (y1 - y0), left : left + (x1 - x0)]
        for channel, tint in enumerate(color):
            plane = window[..., channel]
            plane[...] = (plane + scale * np.uint16(tint)) >> shift
        counts[...] = 0


# --------------------------------------------------------------------------- #
# Keypoints (§26)
# --------------------------------------------------------------------------- #
#: A keypoint's colour by its place in the skeleton: the left member of a pair is the palette's
#: blue and the right its vermillion, the two Okabe-Ito keeps apart under every colour-vision
#: deficiency, so a left/right swap is visible to everyone; a midline point (in no pair) is
#: green. There is no ``side`` on a skeleton (§26) — the role is read from ``pairs``.
KEYPOINT_COLORS: dict[str, RGB] = {
    "left": rgb(LIGHT.hue("blue")),
    "right": rgb(LIGHT.hue("vermillion")),
    "midline": rgb(LIGHT.hue("green")),
}
_KEYPOINT_DIM: RGB = (150, 150, 150)


def keypoint_roles(skeleton: Skeleton) -> list[str]:
    """``"left"`` / ``"right"`` / ``"midline"`` per skeleton point, in column order."""
    roles = ["midline"] * len(skeleton.names)
    for left, right in skeleton.pair_indices():
        roles[left] = "left"
        roles[right] = "right"
    return roles


def draw_keypoints(
    frame: np.ndarray,
    points: np.ndarray,
    skeleton: Skeleton,
    *,
    visible: np.ndarray | None = None,
    scores: np.ndarray | None = None,
    radius: int | None = None,
    hollow: np.ndarray | None = None,
    edge_color: RGB = (235, 235, 235),
) -> np.ndarray:
    """One subject's keypoints: the skeleton's edges as thin lines, then a dot per point
    coloured by its role (``KEYPOINT_COLORS``). Returns a new frame. ``edge_color`` is the
    skeleton's lines: near-white over footage, darker on a white background.

    ``points`` is ``(K, 2)`` normalized full-frame ``x, y`` in ``[0, 1]`` (what ``FrameResult``
    and the detect zarr hold); pixels are computed here, as ``draw_bbox`` does. A NaN point is
    not drawn, nor one ``visible`` marks False, and an edge is drawn only between two drawn
    points. ``scores`` in ``[0, 1]`` **dim** a point towards grey rather than hide it: every
    placed point stays on the picture, and low confidence is reported in the coverage rows.
    The dot scales with the frame so it reads on a 1080p frame and a 480p one alike.
    ``hollow`` (``(K,)`` bool) draws a point as a ring in its role colour instead of a dot:
    placed, but not taught as visible (a test's score cut-off).
    """
    out = frame.copy()
    xy = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if xy.shape[0] != len(skeleton.names):
        raise ValueError(
            f"{xy.shape[0]} points for a skeleton of {len(skeleton.names)} keypoints"
        )
    h, w = out.shape[:2]
    r = radius or max(2, round(min(h, w) / 160))
    ok = np.isfinite(xy).all(axis=1)
    if visible is not None:
        ok &= np.asarray(visible, dtype=bool).reshape(-1)
    px = np.zeros(xy.shape, dtype=np.int32)
    px[ok] = np.round(xy[ok] * np.array([w, h], dtype=np.float64)).astype(np.int32)
    for a, b in skeleton.edges:
        i, j = skeleton.index(a), skeleton.index(b)
        if ok[i] and ok[j]:
            cv2.line(
                out,
                (int(px[i, 0]), int(px[i, 1])),
                (int(px[j, 0]), int(px[j, 1])),
                tuple(int(c) for c in edge_color),
                max(1, r // 2),
                cv2.LINE_AA,
            )
    roles = keypoint_roles(skeleton)
    for k in np.flatnonzero(ok):
        color = KEYPOINT_COLORS[roles[k]]
        if scores is not None:
            s = float(np.clip(np.nan_to_num(float(scores[k]), nan=0.0), 0.0, 1.0))
            color = tuple(
                int(round(c * s + d * (1.0 - s))) for c, d in zip(color, _KEYPOINT_DIM)
            )
        centre = (int(px[k, 0]), int(px[k, 1]))
        if hollow is not None and bool(np.asarray(hollow).reshape(-1)[k]):
            cv2.circle(out, centre, r, (20, 20, 20), 3, cv2.LINE_AA)
            cv2.circle(out, centre, r, color, 1, cv2.LINE_8)
            continue
        cv2.circle(out, centre, r + 1, (20, 20, 20), -1, cv2.LINE_AA)
        cv2.circle(out, centre, r, color, -1, cv2.LINE_AA)
    return out


# --- trails: the clip window's keypoint paths and mask onion skin ----------------------- #

#: The onion skin's most opaque layer (the frame just before the one shown); older layers fade
#: linearly towards nothing. The montage's mask outline fades by the same rule.
ONION_ALPHA = 0.55


def draw_fading_paths(
    frame: np.ndarray, paths: np.ndarray, colours: Sequence[RGB]
) -> np.ndarray:
    """Lines through ``paths`` (``(n, K, 2)`` normalized, oldest first) on ``frame``, path
    ``k`` in ``colours[k]``, each fading from full at the newest point to nothing at the
    oldest; a NaN breaks a path. Returns a new frame.

    Blended one age at a time, and only over the box that age's segments cover: a segment is
    a few pixels long, and a whole-frame blend per segment (what this replaced, for one path)
    costs a frame copy for every point and every frame of the trail.
    """
    out = frame.copy()
    h, w = out.shape[:2]
    paths = np.asarray(paths, dtype=np.float64)
    n = len(paths)
    if n < 2:
        return out
    paths = paths.reshape(n, -1, 2)
    thickness = max(1, round(min(h, w) / 300))
    pad = thickness + 2
    px = paths * np.array([w, h], dtype=np.float64)
    for i in range(1, n):
        ok = np.isfinite(px[i - 1]).all(axis=1) & np.isfinite(px[i]).all(axis=1)
        # A point that did not move leaves no trail (a zero-length line would draw a dot).
        ok[ok] = np.hypot(*(px[i][ok] - px[i - 1][ok]).T) >= 0.5
        if not ok.any():
            continue
        ends = np.concatenate([px[i - 1][ok], px[i][ok]])
        x0 = int(max(np.floor(ends[:, 0].min()) - pad, 0))
        y0 = int(max(np.floor(ends[:, 1].min()) - pad, 0))
        x1 = int(min(np.ceil(ends[:, 0].max()) + pad + 1, w))
        y1 = int(min(np.ceil(ends[:, 1].max()) + pad + 1, h))
        if x1 <= x0 or y1 <= y0:
            continue
        roi = out[y0:y1, x0:x1]
        layer = roi.copy()
        for k in np.flatnonzero(ok):
            a, b = px[i - 1, k], px[i, k]
            cv2.line(
                layer,
                (int(round(a[0])) - x0, int(round(a[1])) - y0),
                (int(round(b[0])) - x0, int(round(b[1])) - y0),
                tuple(int(c) for c in colours[k]),
                thickness,
                cv2.LINE_AA,
            )
        weight = i / (n - 1)
        out[y0:y1, x0:x1] = cv2.addWeighted(layer, weight, roi, 1.0 - weight, 0)
    return out


def fade_weights(
    layers: Sequence[tuple[int, int, np.ndarray] | None], *, alpha: float = ONION_ALPHA
) -> tuple[np.ndarray, int, int] | None:
    """How much of a trail colour each pixel takes: ``layers`` (oldest first; each
    ``(y0, x0, crop)`` of a bool mask, or None) weighted from ``alpha`` for the newest down
    to ``alpha / n`` for the oldest, the newer layer winning where two overlap. Returns
    ``(weight, top, left)`` — a float32 array over the layers' bounding box and where that
    box sits on the frame — or None when no layer is present.

    This is the one fade rule: the masks pane's onion skin and the montage's mask outline
    both take their weights here, so the two cannot disagree about how a trail fades.
    """
    present = [layer for layer in layers if layer is not None]
    if not present:
        return None
    top = min(y0 for y0, _x0, _crop in present)
    left = min(x0 for _y0, x0, _crop in present)
    bottom = max(y0 + crop.shape[0] for y0, _x0, crop in present)
    right = max(x0 + crop.shape[1] for _y0, x0, crop in present)
    weight = np.zeros((bottom - top, right - left), dtype=np.float32)
    n = len(layers)
    for age, layer in enumerate(reversed(layers)):  # newest first
        if layer is None:
            continue
        y0, x0, crop = layer
        share = np.float32(alpha * (1.0 - age / n))
        region = weight[
            y0 - top : y0 - top + crop.shape[0], x0 - left : x0 - left + crop.shape[1]
        ]
        np.maximum(region, np.where(crop, share, np.float32(0.0)), out=region)
    return weight, top, left


def tint_by_weight(
    canvas: np.ndarray, weight: np.ndarray, colour: RGB, *, top: int = 0, left: int = 0
) -> np.ndarray:
    """``colour`` blended into ``canvas`` by ``weight`` (float32 in ``[0, 1]``), whose top-left
    sits at ``(top, left)``; the rest of the canvas is untouched. Returns a new frame.

    **Blended over the weight's box, not the frame.** Outside it every weight is zero, so a
    blend there returns the canvas unchanged; doing it anyway was a float32 pass over the whole
    1080p frame per picture — about half of a montage tile, the largest item in drawing
    the pass. The output is byte-identical.
    """
    out = canvas.copy()
    bottom, right = top + weight.shape[0], left + weight.shape[1]
    tint = np.asarray(colour, dtype=np.float32)
    share = weight[..., None]
    window = out[top:bottom, left:right]
    blended = window.astype(np.float32) * (1.0 - share) + tint * share
    window[...] = np.clip(np.round(blended), 0, 255).astype(np.uint8)
    return out


def draw_onion_skin(
    canvas: np.ndarray,
    layers: Sequence[tuple[int, int, np.ndarray] | None],
    colour: RGB,
    *,
    alpha: float = ONION_ALPHA,
) -> np.ndarray:
    """``layers`` (oldest first) as a fading onion skin in ``colour`` on ``canvas``: one blend
    for all of them (:func:`fade_weights` then :func:`tint_by_weight`), not one per layer.
    Returns the canvas itself when there is nothing to draw, a new frame otherwise.
    """
    faded = fade_weights(layers, alpha=alpha)
    if faded is None:
        return canvas
    weight, top, left = faded
    if not weight.any():
        return canvas
    return tint_by_weight(canvas, weight, colour, top=top, left=left)


def mask_outline(mask: np.ndarray, thickness: int) -> np.ndarray:
    """The ring ``thickness`` pixels wide just **outside** a bool ``mask``: the mask dilated,
    minus the mask. A line drawn with it sits round the animal and never covers a paw — the
    montage's Raw-on look, where a tint over the animal would hide the fur it is there to show.
    Returns a bool array the mask's shape.
    """
    thickness = max(int(thickness), 1)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * thickness + 1, 2 * thickness + 1)
    )
    inside = np.asarray(mask, dtype=bool)
    grown = cv2.dilate(inside.astype(np.uint8), kernel) > 0
    return grown & ~inside
