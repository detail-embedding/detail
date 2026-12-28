"""The convolutional head: its layers, and the recipe it is trained with.

It turns one crop's patch features (``C x g x g``) into one map per skeleton point at twice
the grid (``K x 2g x 2g``). ``torch`` is imported inside the function (Tenet 13).
"""

from __future__ import annotations

from detail.models.keypoint_heads.training import HeadSpec

#: Everything that decides what a training gives. ``version`` goes up when any of it, the
#: layers below or the way copies are made changes; it is saved with the heads and in every
#: run's record, and heads trained with another recipe are never reused.
RECIPE = {
    "head": "conv",
    "version": 1,
    "copies": {  # each example as itself, plus changed copies up to ``count``
        "count": 8,
        "seed": 8,
        "angle": [0, 360],
        "scale": [0.85, 1.15],
        "mirror": True,  # half of them
        "shift": 0.06,  # share of the crop, either way
        "brightness": 18,  # of 255, either way
        "contrast": [0.8, 1.2],
    },
    "seeds": [0, 1, 2],
    "steps": 700,
    "batch": 24,
    "width": 192,
    "dropout": 0.2,
    "learning_rate": 2e-3,
    "weight_decay": 0.05,
    "warmup": 0.1,
    "target_sigma": 0.022,  # share of the crop
    "readout_radius": 3,  # cells
}


def build(channels: int, n_points: int, width: int = RECIPE["width"]):
    """An untrained head, its first weights drawn from torch's global generator."""
    from torch import nn

    w = width
    return nn.Sequential(
        nn.Conv2d(channels, w, 1),
        nn.GroupNorm(8, w),
        nn.GELU(),
        nn.Dropout2d(RECIPE["dropout"]),
        nn.Conv2d(w, w, 3, padding=1),
        nn.GroupNorm(8, w),
        nn.GELU(),
        nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
        nn.Conv2d(w, w // 2, 3, padding=1),
        nn.GroupNorm(8, w // 2),
        nn.GELU(),
        nn.Conv2d(w // 2, n_points, 1),
    )


CONV_HEAD = HeadSpec(recipe=RECIPE, build=build)
