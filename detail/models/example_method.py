"""``BackboneExampleMethod``: what the example-set keypoint methods over a frozen backbone share.

Two methods learn a skeleton from a few marked example frames and read one backbone's patch
features: ``PatchMatch`` (``patch_match/``, the closest example wins) and
``KeypointHeadMethod`` (``keypoint_heads/``, small heads trained on the examples). They differ
in what they learn and how they read a point out; this holds what they do not differ in — the
example set they are built with, the backbone they borrow, and that they install nothing of
their own (``shares_weights_with``).
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence

import numpy as np

from detail.core.dataclasses import ModelReadiness
from detail.core.examples import ExampleSet
from detail.core.protocols import KeypointModel
from detail.core.skeleton import Skeleton

#: Example crops run through the backbone this many at a time.
_EXAMPLE_BATCH = 16


class BackboneExampleMethod(KeypointModel):
    """A keypoint method built with an example set, over a ``PatchFeatures`` backbone."""

    architecture = "vit"
    supported_backends = ["cuda", "mps", "cpu"]
    needs_examples = True
    per_detection = True  # one instance per detection: a crop around each (§26 *View*)

    def _take_examples(
        self,
        examples: ExampleSet | None,
        example_images: Sequence[np.ndarray] | None,
    ) -> None:
        """Check and keep the example set and its pictures.

        Raises:
            ValueError: One of the pair is missing, or not one image per frame.
        """
        if (examples is None) != (example_images is None):
            raise ValueError("pass examples and example_images together")
        if examples is not None and len(example_images) != len(examples.frames):
            raise ValueError(
                f"one image per example frame: {len(examples.frames)} frames, "
                f"{len(example_images)} images"
            )
        self.examples = examples
        self._example_images = (
            [np.asarray(im) for im in example_images]
            if example_images is not None
            else None
        )
        self._backbone = None

    def skeleton(self) -> Skeleton:
        if self.examples is None:
            raise ValueError(
                f"{self.model_id}'s skeleton is its example set's; construct it with one"
            )
        return self.examples.skeleton

    # -- the backbone ------------------------------------------------------- #
    @classmethod
    @abstractmethod
    def backbone_class(cls) -> type:
        """The ``EmbeddingModel`` with ``PatchFeatures`` this method reads (imported lazily)."""

    @property
    def patch_size(self) -> int:
        return int(self.backbone_class().patch_size)

    def _make_backbone(self):
        return self.backbone_class()(variant=self.weight)

    def readiness(self) -> ModelReadiness:
        return self._make_backbone().readiness()

    def is_installed(self) -> bool:
        return self._make_backbone().is_installed()

    def install(self, progress_cb=None) -> None:
        self._make_backbone().install(progress_cb)

    def _grids(self, images: list[np.ndarray]) -> list:
        out: list = []
        for i in range(0, len(images), _EXAMPLE_BATCH):
            out.extend(self._backbone.patch_grids(images[i : i + _EXAMPLE_BATCH]))
        return out
