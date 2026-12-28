"""Changed copies of the example crops: what a head sees in place of thousands of labels.

Each example is seen as itself (copy 0) and as copies turned to any angle, resized a little,
sometimes mirrored, shifted, and made lighter or darker; a head's recipe says how many and how
far (``recipe["copies"]``). A copy is made
in one resampling step from the original frame, not from the crop, so nothing is blurred twice.

**Mirroring swaps the paired points.** The mirror image of an animal's left ear is where its
right ear would be, so a mirrored copy hands the left point's position to the right point and
the other way round. Without the swap half the mirrored copies teach the wrong side, and the
head learns to put both points of a pair in both places.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from detail.models.patch_match.view import View


@dataclass(frozen=True)
class Change:
    """One copy's change: degrees, zoom, mirrored, shift (share of the crop), light."""

    angle: float = 0.0
    zoom: float = 1.0
    mirror: bool = False
    dx: float = 0.0
    dy: float = 0.0
    brightness: float = 0.0
    contrast: float = 1.0


def draw_changes(n_examples: int, recipe: dict) -> list[list[Change]]:
    """``recipe["count"]`` lists of one :class:`Change` per example; the first list changes
    nothing. The same recipe and count of examples always draw the same changes."""
    rng = np.random.default_rng(recipe["seed"])
    out = [[Change() for _ in range(n_examples)]]
    for _copy in range(1, recipe["count"]):
        row = []
        for _i in range(n_examples):
            angle = rng.uniform(*recipe["angle"])
            zoom = rng.uniform(*recipe["scale"])
            mirror = bool(rng.integers(2)) if recipe["mirror"] else False
            dx, dy = rng.uniform(-recipe["shift"], recipe["shift"], 2)
            brightness = rng.uniform(-recipe["brightness"], recipe["brightness"])
            contrast = rng.uniform(*recipe["contrast"])
            row.append(Change(angle, zoom, mirror, dx, dy, brightness, contrast))
        out.append(row)
    return out


def partner_index(names: list[str], pairs: list) -> list[int]:
    """For each point, the point a mirrored copy turns it into: its partner, or itself."""
    where = {name: i for i, name in enumerate(names)}
    out = list(range(len(names)))
    for left, right in pairs:
        out[where[left]], out[where[right]] = where[right], where[left]
    return out


def render_copy(
    frame: np.ndarray,
    view: View,
    points: np.ndarray,
    change: Change,
    partners: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """One copy: its crop (RGB uint8) and its ``(K, 2)`` targets as shares of the crop.

    ``points`` are ``(K, 2)`` frame pixels, NaN where the user marked nothing visible; NaN
    stays NaN. A mirrored copy's targets are swapped between paired points (module docstring).
    """
    size = view.size
    matrix = np.vstack([view.matrix(), (0, 0, 1)])
    turn = np.vstack(
        [
            cv2.getRotationMatrix2D((size / 2, size / 2), change.angle, change.zoom),
            (0, 0, 1),
        ]
    )
    if change.mirror:
        turn = np.array([[-1, 0, size], [0, 1, 0], [0, 0, 1]], float) @ turn
    shift = np.array([[1, 0, change.dx * size], [0, 1, change.dy * size], [0, 0, 1]])
    full = (shift @ turn @ matrix)[:2]
    crop = cv2.warpAffine(frame, full, (size, size), flags=cv2.INTER_LINEAR)
    if change.brightness or change.contrast != 1.0:
        lit = (crop.astype(np.float32) - 128) * change.contrast
        crop = np.clip(lit + 128 + change.brightness, 0, 255).astype(np.uint8)
    targets = np.asarray(points, float) @ full[:, :2].T + full[:, 2]
    if change.mirror:
        targets = targets[partners]
    return crop, targets / size
