"""``KeypointHeadMethod``: keypoints from small heads trained on a few marked example frames.

One crop per detection, the same view ``PatchMatch`` uses; the backbone's frozen patch
features; the recipe's heads, which differ only in their seed, their probabilities averaged; each
point read from the averaged map (``head.read_points``). The score is the share of a point's
probability that lies within a few cells of where it was placed: 0 to 1, and not comparable
with a patch-matching score.

**Training and loading are separate.** ``load()`` never trains: it raises when it was handed
no heads. ``pipeline/keypoint_heads.py::load_method`` finds the heads stored for an example
set, or trains and stores them (``train``), and hands them over (``use_heads``), so every
recording, worker, preview and later run on the same set reads the same heads.

Masks are not used: a head sees the whole crop, so with animals in contact the neighbor is in
view, and it learns which animal the crop is centered on from the examples alone.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Sequence
from typing import ClassVar

import numpy as np

from detail.core.dataclasses import FrameResult
from detail.core.examples import ExampleSet
from detail.core.installed import is_importable
from detail.core.keypoints import InstanceFrame, ScoreSpec
from detail.core.progress import format_duration
from detail.core.utils import torch_device
from detail.models.example_method import BackboneExampleMethod
from detail.models.patch_match.view import (
    DEFAULT_CROP_PX,
    body_scale,
    make_view,
    render,
)
from detail.models.keypoint_heads import copies
from detail.models.keypoint_heads import training

#: Crops read through the backbone per call while training.
_FEATURE_BATCH = 16
#: Held-out scoring trains this many heads, each without its share of the examples.
HELD_OUT_FOLDS = 4

#: ``progress(stage, fraction, detail)``; raising from it stops the training.
Progress = Callable[[str, float, str], None]


class KeypointHeadMethod(BackboneExampleMethod):
    """Keypoints by small heads trained on a backbone's patch features of the examples. A
    registered method names its ``head`` (layers and recipe) and its backbone."""

    head: ClassVar[training.HeadSpec]

    needs_mask = False
    n_candidates = training.N_CANDIDATES
    score_spec = ScoreSpec(
        meaning="probability near the point", low=0.0, high=1.0, default_cutoff=0.5
    )
    default_track_method = "temporal_decode"
    trains_on_examples = True
    advised_examples = 3

    def __init__(
        self,
        variant: str | None = None,
        *,
        examples: ExampleSet | None = None,
        example_images: Sequence[np.ndarray] | None = None,
        crop_px: int | None = None,
    ) -> None:
        """Built with the example set its heads are trained on. ``crop_px`` left ``None``
        is the crop the recipe was set on."""
        super().__init__(variant)
        size = DEFAULT_CROP_PX if crop_px is None else int(crop_px)
        if size % self.patch_size:
            raise ValueError(
                f"crop_px must be a multiple of {self.patch_size}; got {size}"
            )
        self.settings = {"crop_px": size}
        self._take_examples(examples, example_images)
        self._trained: dict | None = None  # the arrays it was handed, and their record
        self._heads: tuple[list, np.ndarray] | None = None  # built, on the device
        self._backbone_device: str | None = None  # a torch device string
        self._device: str | None = None  # as ``load`` was given it

    # -- which heads -------------------------------------------------------- #
    def training_key(self) -> str:
        """A digest of everything the heads learn from: the frames' pixels, boxes and visible
        points, the points' names and pairs, the crop, the backbone and the recipe. Same key,
        same training."""
        set_, images = self.examples, self._example_images
        skeleton = set_.skeleton
        content = {
            "recipe": self.head.recipe,
            "backbone": [self.shares_weights_with, self.weight, self.patch_size],
            "crop_px": self.settings["crop_px"],
            "names": list(skeleton.names),
            "pairs": [list(p) for p in skeleton.pairs],
            "frames": [
                {
                    "pixels": hashlib.sha256(np.ascontiguousarray(rgb)).hexdigest(),
                    "shape": list(rgb.shape),
                    "bbox": [float(v) for v in frame.bbox],
                    "points": {k: list(v) for k, v in _visible(set_, frame).items()},
                }
                for frame, rgb in zip(set_.frames, images)
            ],
        }
        blob = json.dumps(content, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    def use_heads(self, arrays: dict[str, np.ndarray], record: dict) -> None:
        """Hand over the set's trained heads; ``record`` is what a run writes about them."""
        self._trained = {"arrays": arrays, "record": dict(record)}

    # -- training ----------------------------------------------------------- #
    def train(
        self, device: str, progress: Progress | None = None
    ) -> tuple[dict[str, np.ndarray], dict]:
        """Train the set's heads: ``(arrays, facts)``, the facts for the stored file's record.

        Raises:
            ValueError: No example marks any point visible inside its crop.
        """
        start = time.monotonic()
        grids, points = self._training_data(device, progress)
        seeds = self.head.recipe["seeds"]
        heads = [
            self._fit(
                grids,
                points,
                seed,
                f"training the keypoint heads: head {i + 1} of {len(seeds)}",
                i,
                len(seeds),
                progress,
            )
            for i, seed in enumerate(seeds)
        ]
        arrays = training.to_arrays(heads)
        arrays["taught"] = _taught(points)
        arrays["channels"] = np.array(grids.shape[2], np.int64)
        return arrays, {
            "head": self.head.recipe["head"],
            "recipe_version": int(self.head.recipe["version"]),
            "examples": int(grids.shape[1]),
            "device": str(self._backbone_device),
            "seconds": round(time.monotonic() - start, 1),
        }

    def _training_data(self, device: str, progress: Progress | None):
        """Every copy's patch features and targets, on the CPU at half precision."""
        import torch

        set_, images = self.examples, self._example_images
        set_.check_runnable()
        backbone = self._load_backbone(device)
        names = list(set_.skeleton.names)
        partners = copies.partner_index(names, set_.skeleton.pairs)
        n = len(set_.frames)
        recipe = self.head.recipe["copies"]
        marks = []
        for frame, rgb in zip(set_.frames, images):
            wh = (rgb.shape[1], rgb.shape[0])
            view = make_view(frame.bbox, wh, self.settings["crop_px"], self.patch_size)
            seen = _visible(set_, frame)
            marks.append(
                (view, np.array([seen.get(k, (np.nan, np.nan)) for k in names]) * wh)
            )
        jobs = [
            (v, i, change)
            for v, row in enumerate(copies.draw_changes(n, recipe))
            for i, change in enumerate(row)
        ]
        g = self.settings["crop_px"] // self.patch_size
        grids = None
        targets = np.full((recipe["count"], n, len(names), 2), np.nan, np.float32)
        for at in range(0, len(jobs), _FEATURE_BATCH):
            if progress is not None:
                progress("reading the example frames", at / len(jobs), "")
            crops = []
            for v, i, change in jobs[at : at + _FEATURE_BATCH]:
                view, pts = marks[i]
                crop, targets[v, i] = copies.render_copy(
                    images[i], view, pts, change, partners
                )
                crops.append(crop)
            for (v, i, _c), grid in zip(jobs[at:], backbone.patch_grids(crops)):
                if grids is None:
                    grids = torch.empty(
                        (recipe["count"], n, grid.shape[0], g, g), dtype=torch.float16
                    )
                grids[v, i] = grid.half().cpu()
        if not _taught(targets).any():
            raise ValueError(
                f"example set {set_.id!r} marks no point visible inside its animal's crop; "
                "there is nothing to train on"
            )
        return grids, torch.from_numpy(targets)

    def _fit(self, grids, points, seed, stage, index, of, progress):
        """One head, its steps reported as part ``index`` of ``of``, with the time left."""
        start = time.monotonic()

        def on_step(done: int, steps: int) -> None:
            if progress is None:
                return
            here = done / steps
            per_head = (time.monotonic() - start) / here
            left = per_head * (of - index - here)
            detail = f"step {done} of {steps}"
            if done > steps // 20 or index:
                detail += f", about {format_duration(left)} left"
            progress(stage, (index + here) / of, detail)

        return training.fit(
            self.head,
            grids,
            points,
            seed=seed,
            device=self._backbone_device,
            on_step=on_step,
        )

    # -- load --------------------------------------------------------------- #
    def _load_backbone(self, device: str):
        if not is_importable("torch"):
            raise RuntimeError(
                f"{self.model_id} needs PyTorch: install it with "
                "`uv pip install -e '.[torch]'`."
            )
        where = torch_device(device)
        if self._backbone is None or self._backbone_device != where:
            backbone = self._make_backbone()
            backbone.load(device)  # local files only, never the network (§5)
            self._backbone, self._backbone_device = backbone, where
            self._device = device
        return self._backbone

    def load(self, device: str) -> None:
        if self.examples is None:
            raise ValueError(f"{self.model_id} needs an example set to load")
        if self._trained is None:
            raise RuntimeError(
                f"{self.model_id} has no trained heads for {self.examples.id}; load it through "
                "pipeline.keypoint_heads.load_method, which trains or finds them"
            )
        self._load_backbone(device)
        arrays = dict(self._trained["arrays"])
        taught = np.asarray(arrays.pop("taught"), bool)
        channels = int(arrays.pop("channels"))
        n_points = len(self.examples.skeleton.names)
        heads = training.from_arrays(
            self.head, arrays, channels, n_points, self._backbone_device
        )
        self._heads = (heads, taught)

    # -- predict ------------------------------------------------------------- #
    # Split as PatchMatch is, for keypoint_detect's stages (§26 *Execution*).
    def predict_batch(self, frames: list[InstanceFrame]) -> list[FrameResult]:
        return self.finish_batch(self.run_prepared(self.prepare_batch(frames)))

    def prepare_batch(self, frames: list[InstanceFrame]) -> tuple:
        """Each detection's view and crop: CPU only."""
        if self._heads is None:
            raise RuntimeError(
                f"{type(self).__name__}.load() must run before predict_batch()"
            )
        dets: list[tuple] = []  # (frame index, detection_row, view)
        crops: list[np.ndarray] = []
        for fi, sf in enumerate(frames):
            wh = (sf.frame.shape[1], sf.frame.shape[0])
            for det_row in sorted(sf.boxes):
                view = make_view(
                    sf.boxes[det_row], wh, self.settings["crop_px"], self.patch_size
                )
                crops.append(render(sf.frame, view))
                dets.append((fi, det_row, view))
        return frames, dets, crops

    def run_prepared(self, prepared: tuple) -> tuple:
        """The backbone and the heads over the crops: ``(frames, dets, places, scores)``,
        places as shares of each crop, numpy only."""
        frames, dets, crops = prepared
        if not crops:
            return frames, dets, None, None
        import torch

        places, scores = self._read(self._heads, torch.stack(self._grids(crops)))
        return frames, dets, places, scores

    def _read(self, trained: tuple, grids) -> tuple[np.ndarray, np.ndarray]:
        """Places and scores for a stack of grids; a point no example taught is never placed."""
        heads, taught = trained
        places, scores = training.read_points(
            training.probability(heads, grids),
            self.head.recipe["readout_radius"],
            self.n_candidates,
        )
        places[:, ~taught] = np.nan
        scores[:, ~taught] = np.nan
        return places, scores

    def finish_batch(self, raw: tuple) -> list[FrameResult]:
        """Shares of the crop to shares of the frame, and one ``FrameResult`` per frame."""
        frames, dets, places, scores = raw
        k, n_cand = len(self.examples.skeleton.names), self.n_candidates
        results = []
        for fi, sf in enumerate(frames):
            rows = [i for i, d in enumerate(dets) if d[0] == fi]
            n = len(rows)
            h, w = sf.frame.shape[:2]
            candidates = np.zeros((n, k, n_cand, 2), np.float32)
            candidate_scores = np.zeros((n, k, n_cand), np.float32)
            for at, i in enumerate(rows):
                view = dets[i][2]
                x, y = view.to_source(
                    places[i, ..., 0] * view.size, places[i, ..., 1] * view.size
                )
                candidates[at] = np.stack([x / w, y / h], -1)
                candidate_scores[at] = scores[i]
            results.append(
                FrameResult(
                    frame_idx=sf.frame_idx,
                    t_ns=sf.t_ns,
                    n=n,
                    confidence=np.full(n, np.nan, np.float32),
                    bbox=np.asarray(
                        [sf.boxes[dets[i][1]] for i in rows], np.float32
                    ).reshape(n, 4),
                    detection_row=np.asarray([dets[i][1] for i in rows], np.int32),
                    points=candidates[:, :, 0].copy(),
                    point_scores=candidate_scores[:, :, 0].copy(),
                    candidates=candidates,
                    candidate_scores=candidate_scores,
                )
            )
        return results

    # -- held out ------------------------------------------------------------ #
    def score_held_out(self, progress=None) -> list[dict]:
        """``PatchMatch.score_held_out``'s rows: each example frame read by a head that never
        saw it. ``progress(done, total)`` counts the share of the training done, of 1.
        """
        if self._device is None:
            raise RuntimeError(f"{type(self).__name__}.load() must run first")

        def report(_stage, fraction, _detail):
            if progress is not None:
                progress(fraction, 1)

        return self.held_out_rows(self._device, report)

    def held_out_rows(
        self, device: str, progress: Progress | None = None
    ) -> list[dict]:
        """The examples scored by heads trained without them.

        The frames are split into up to ``HELD_OUT_FOLDS`` groups; for each group one head
        (the recipe's first seed) is trained on the others. A run averages three heads
        trained on every example, so it does a little better than this says. Rows as
        ``PatchMatch.score_held_out``: ``frame``, ``point``, ``score``, ``error_px``,
        ``body_px``. Empty with fewer than two example frames. Needs no ``load()``: it
        trains heads of its own.
        """
        import torch

        set_, images = self.examples, self._example_images
        n = len(set_.frames)
        if n < 2:
            return []
        names = list(set_.skeleton.names)
        grids, points = self._training_data(device, progress)
        folds = min(HELD_OUT_FOLDS, n)
        out: list[dict] = []
        for fold in range(folds):
            held = list(range(fold, n, folds))
            rest = [i for i in range(n) if i not in held]
            taught = _taught(points[:, rest])
            if not taught.any():
                continue  # no other example marks anything visible
            head = self._fit(
                grids[:, rest],
                points[:, rest],
                self.head.recipe["seeds"][0],
                f"checking against your example clicks: part {fold + 1} of {folds}",
                fold,
                folds,
                progress,
            )
            places, scores = self._read(
                ([head], taught),
                torch.stack([grids[0, i] for i in held]).to(self._backbone_device),
            )
            for at, i in enumerate(held):
                frame, rgb = set_.frames[i], images[i]
                wh = (rgb.shape[1], rgb.shape[0])
                view = make_view(
                    frame.bbox, wh, self.settings["crop_px"], self.patch_size
                )
                for name, (cx, cy) in _visible(set_, frame).items():
                    j = names.index(name)
                    x, y = view.to_source(*(places[at, j, 0] * view.size))
                    out.append(
                        {
                            "frame": i,
                            "point": name,
                            "score": float(scores[at, j, 0]),
                            "error_px": float(np.hypot(x - cx * wh[0], y - cy * wh[1])),
                            "body_px": float(body_scale(frame.bbox, wh)),
                        }
                    )
        return sorted(out, key=lambda r: (r["frame"], names.index(r["point"])))

    # -- record -------------------------------------------------------------- #
    def resolved(self) -> dict:
        """Which heads ran: their stored file, content hash and key, how many examples they
        were trained on, where and when. Empty before ``load``."""
        if self._heads is None:
            return {}
        return {
            "heads": dict(self._trained["record"]),
            "matching": dict(self.matching),
        }


def _visible(set_: ExampleSet, frame) -> dict[str, tuple[float, float]]:
    """The frame's points marked visible, ``{name: (x, y)}`` normalized."""
    names = set_.skeleton.names
    return {
        m.target: (float(m.x), float(m.y))
        for m in frame.marks
        if m.kind == "point" and m.visible and m.positive and m.target in names
    }


def _taught(points) -> np.ndarray:
    """Which points some copy of some example shows inside its crop, ``(K,)`` bool."""
    p = np.asarray(points)
    with np.errstate(invalid="ignore"):
        inside = np.isfinite(p).all(-1) & (p > 0).all(-1) & (p < 1).all(-1)
    return inside.any(axis=(0, 1))
