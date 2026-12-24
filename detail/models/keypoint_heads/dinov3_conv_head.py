"""``dinov3_conv_head``: the convolutional head on ``dinov3_vit`` (§26 "Keypoint heads").

Like ``dinov3_match``, the downloaded weights are DINOv3 ViT's (same repos, same cache, same
Meta gate), so this method installs nothing of its own and declares ``shares_weights_with``.
What it adds, the trained heads, belongs to an example set and is stored with it.
"""

from __future__ import annotations

from detail.core.registries import register_keypoint_model
from detail.models.keypoint_heads.conv_head import CONV_HEAD
from detail.models.keypoint_heads.engine import KeypointHeadMethod


@register_keypoint_model("dinov3_conv_head")
class DINOv3ConvHead(KeypointHeadMethod):
    """Small convolutional heads on frozen DINOv3 patch features, trained on a few marked
    example frames."""

    model_id = "dinov3_conv_head"
    display_name = "DINOv3 convolutional head"
    head = CONV_HEAD
    #: What the heads are trained with, recorded on every run under ``matching:`` (§26).
    matching = CONV_HEAD.recipe
    gated = True
    hf_gate = "dinov3"
    shares_weights_with = "dinov3_vit"
    VARIANTS = {"vit_large": "vit_large", "vit_base": "vit_base"}
    DEFAULT_VARIANT = "vit_large"

    @classmethod
    def backbone_class(cls) -> type:
        from detail.models.dinov3 import DINOv3ViT

        return DINOv3ViT

    @property
    def hf_repo(self) -> str:
        return self._make_backbone().hf_repo
