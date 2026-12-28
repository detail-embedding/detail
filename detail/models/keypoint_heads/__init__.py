"""Keypoint heads (§26 "Keypoint heads"): a small network trained on the marked examples.

::

    PatchFeatures backbone -> changed copies -> heads (stored)   -> point readout
      dinov3_vit, frozen      ``copies.py``     ``training.py``     softmax -> peak ->
      (any ViT later)                           one head's layers   soft-argmax, candidates
                                                ``conv_head.py``

What every head shares is apart from any one head. ``copies.py`` makes each example's turned,
resized and mirrored copies; ``training.py`` trains a head and reads points out of its maps;
``engine.py`` is ``KeypointHeadMethod``, the keypoint method that strings them together over
any ``PatchFeatures`` backbone; ``pipeline/keypoint_heads.py`` trains once per example set and
``storage/keypoint_heads.py`` keeps the result. A head is a ``HeadSpec`` (its layers and its
versioned recipe): ``conv_head.py`` is the one there is, and ``dinov3_conv_head.py`` the one
registered method. Another head is another ``HeadSpec`` and another registered class.
Importing this package registers the method (``api/_runner_modules.py`` names the package).
"""

from detail.models.keypoint_heads import (  # noqa: F401
    dinov3_conv_head as _registered,
)
