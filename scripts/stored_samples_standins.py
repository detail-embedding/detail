"""Stand-in models for the stored samples build (``DESIGN_PLAN.md`` section 28).

``scripts/build_stored_samples.py`` makes a sample of every kind of file Detail writes by
running every module through the public API. The machines that build and test those
samples have no GPU, no downloaded weights and no network, so each external model call is
replaced here by a deterministic CPU function. Everything else in a build (storage,
runners, the executor, every writer) is Detail's own code.

Importing this module registers a stand-in under each real id: ``sam3``,
``dinov3_convnext_base``, ``dinov3_vit``, ``dinov3_match``, ``dinov3_conv_head``, the
``yolo`` trained loader and the ``ultralytics_yolo`` trainer. A second registration under
an id replaces the first, and this module is imported last (it is named in
``DETAIL_EXTRA_RUNNER_MODULES``, which ``detail/api/_runner_modules.py`` appends to
``PIPELINE_RUNNERS``), so every process of a build uses the stand-ins. The distilled keypoint student is built by the resolver, not
looked up in a registry, so its class is replaced on its module. A stand-in reaches only a
call that looks its model up that way; ``tests/models/test_models_reached_by_registry.py``
keeps ``detail/`` from building a model by naming its class.

Each stand-in subclasses the real class and overrides only what touches a backend or a
weights file. What a model declares (its id, variants, output sizes, what it records in a
run) is therefore the real model's. A stand-in "checkpoint" is a small JSON file: the
trainer stand-in writes one, and the loader stand-ins read it.

Nothing in ``detail/`` names this module, and it must never be imported by a test or by
the app.
"""

from __future__ import annotations

import csv
import functools
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from detail.core.dataclasses import Detection
from detail.core.dataclasses import FrameResult
from detail.core.dataclasses import ModelReadiness
from detail.core.dataclasses import Prompt
from detail.core.dataclasses import TrainingProgressEvent
from detail.core.registries import register_embedding_model
from detail.core.registries import register_keypoint_model
from detail.core.registries import register_model
from detail.core.registries import register_trained_loader
from detail.core.registries import register_trainer
from detail.models import yolo_pose
from detail.models.dinov3 import DINOv3ConvNextBase
from detail.models.dinov3 import DINOv3ViT
from detail.models.keypoint_heads import conv_head
from detail.models.keypoint_heads.dinov3_conv_head import DINOv3ConvHead
from detail.models.keypoint_heads.training import HeadSpec
from detail.models.patch_match.dinov3_match import DINOv3Match
from detail.models.sam3 import SAM3
from detail.models.trained_yolo import TrainedYOLO
from detail.trainers.ultralytics_yolo import UltralyticsYOLOTrainer

#: The first bytes of a stand-in checkpoint, so a real ``.pt`` is never read as one.
CHECKPOINT_MARK = "detail-stand-in-checkpoint"
#: How many features a stand-in patch grid has per patch. The real grid has the backbone's
#: width; nothing stores a patch grid, so its width is not part of any stored file.
_PATCH_FEATURES = 16
_EVERY_BACKEND = ["cpu", "cuda", "mps"]


def _ready() -> ModelReadiness:
    return ModelReadiness(
        ready=True, reason="ok", message="", action_url=None, repo_id=None
    )


def _blob(frame: np.ndarray, which: int) -> tuple[np.ndarray, tuple, float]:
    """One deterministic object in a frame: its mask, its normalized box and a score.

    ``which`` 0 is the largest connected group of the frame's darkest pixels, 1 the
    brightest, and so on alternately with a tighter cut, so two classes get two different
    objects. A frame with no such group gets a centred ellipse, so every frame has an
    object.
    """
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    share = 12.0 / (1 + which // 2)
    if which % 2 == 0:
        picked = gray <= np.percentile(gray, share)
    else:
        picked = gray >= np.percentile(gray, 100.0 - share)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        picked.astype(np.uint8), connectivity=8
    )
    mask = np.zeros((h, w), dtype=bool)
    if count > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[largest, cv2.CC_STAT_AREA] >= 16 and stats[
            largest, cv2.CC_STAT_AREA
        ] <= 0.5 * (h * w):
            mask = labels == largest
    if not mask.any():
        yy, xx = np.mgrid[0:h, 0:w]
        mask = ((xx - w / 2) / (w / 6)) ** 2 + ((yy - h / 2) / (h / 6)) ** 2 <= 1.0
    ys, xs = np.nonzero(mask)
    bbox = (
        float(xs.min()) / w,
        float(ys.min()) / h,
        float(xs.max() + 1) / w,
        float(ys.max() + 1) / h,
    )
    return mask, bbox, round(0.9 - 0.05 * which, 2)


def _detections(frame: np.ndarray, class_names: list[str], conf: float) -> FrameResult:
    found = []
    for which, name in enumerate(class_names):
        mask, bbox, score = _blob(frame, which)
        if score >= conf:
            found.append(
                Detection(
                    mask=mask,
                    bbox=bbox,
                    class_name=name,
                    confidence=score,
                    object_id=None,
                )
            )
    return FrameResult.from_detections(frame_idx=0, t_ns=0, detections=found)


# --------------------------------------------------------------------------- #
# Detection: SAM 3
# --------------------------------------------------------------------------- #
@register_model("sam3")
class StandInSAM3(SAM3):
    """SAM 3's declarations, with one deterministic object per prompt target."""

    supported_backends = _EVERY_BACKEND  # the real model needs CUDA; a build has none

    def readiness(self) -> ModelReadiness:
        return _ready()

    def is_installed(self) -> bool:
        return True

    def install(self, progress_cb=None, token=None) -> None:
        return None

    def load(self, device: str) -> None:
        self._device = "cpu"
        self._processor = self
        self._conf = 0.0

    def set_conf_threshold(self, threshold: float) -> None:
        self._conf = float(threshold)

    def predict(self, frame: np.ndarray, prompt: Prompt) -> FrameResult:
        names = [target.class_name for target in prompt.targets]
        return _detections(frame, names, self._conf)


# --------------------------------------------------------------------------- #
# Embedding: DINOv3
# --------------------------------------------------------------------------- #
def _projection(rows: int, columns: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((rows, columns), np.float32)


class _StandInDINOv3:
    """The parts of a DINOv3 backbone that read weights, replaced by a fixed projection of
    the image shrunk to 8x8."""

    def readiness(self) -> ModelReadiness:
        return _ready()

    def is_installed(self) -> bool:
        return True

    def install(self, progress_cb=None, token=None) -> None:
        return None

    def load(self, device: str) -> None:
        self._device = "cpu"
        self._model = self
        self._processor = self
        self._num_prefix = 5 if self._has_prefix_tokens else 0
        doubled = self.readout in ("gap_gmp", "cls_patch")
        self.output_dim = self.VARIANT_OUTPUT_DIMS[self.variant] * (2 if doubled else 1)

    def prepare_batch(self, images: list[np.ndarray]) -> object:
        self._require_loaded()
        return [np.asarray(image, dtype=np.uint8) for image in images]

    def embed_prepared(self, prepared: object):
        import torch

        self._require_loaded()
        weights = _projection(8 * 8 * 3, self.output_dim, seed=len(self.model_id))
        rows = []
        for image in prepared:
            if image.ndim == 2:
                image = np.stack([image] * 3, axis=-1)
            small = cv2.resize(image, (8, 8), interpolation=cv2.INTER_AREA)
            rows.append(small.astype(np.float32).reshape(-1) / 255.0 - 0.5)
        features = np.stack(rows) @ weights
        return torch.from_numpy(np.round(features, 4).astype(np.float32))


@register_embedding_model("dinov3_convnext_base")
class StandInDINOv3ConvNext(_StandInDINOv3, DINOv3ConvNextBase):
    """DINOv3 ConvNeXt's declarations over the stand-in features."""


@register_embedding_model("dinov3_vit")
class StandInDINOv3ViT(_StandInDINOv3, DINOv3ViT):
    """DINOv3 ViT's declarations over the stand-in features, with a stand-in patch grid."""

    def patch_grids(self, images) -> list:
        import torch

        if self._model is None:
            raise RuntimeError("DINOv3ViT.load() must be called before patch_grids()")
        weights = _projection(3 + 2, _PATCH_FEATURES, seed=7)
        out = []
        for image in images:
            image = np.asarray(image, dtype=np.uint8)
            height, width = image.shape[:2]
            if height % self.patch_size or width % self.patch_size:
                raise ValueError(
                    f"patch_grids needs sides that are multiples of {self.patch_size}; "
                    f"got {width}x{height}"
                )
            gh, gw = height // self.patch_size, width // self.patch_size
            colour = image.astype(np.float32).reshape(
                gh, self.patch_size, gw, self.patch_size, 3
            )
            colour = colour.mean(axis=(1, 3)) / 255.0 - 0.5
            # Where a patch sits, so two patches of one colour still differ.
            yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
            place = np.stack([yy / max(gh, 1) - 0.5, xx / max(gw, 1) - 0.5], axis=-1)
            grid = np.concatenate([colour, 0.25 * place], axis=-1) @ weights
            tensor = torch.from_numpy(grid.astype(np.float32)).permute(2, 0, 1)
            out.append(torch.nn.functional.normalize(tensor, dim=0))
        return out


# --------------------------------------------------------------------------- #
# Keypoints: dinov3_match and dinov3_conv_head
# --------------------------------------------------------------------------- #
@register_keypoint_model("dinov3_match")
class StandInDINOv3Match(DINOv3Match):
    """The real patch matcher, run over the stand-in backbone's patch grid."""

    @classmethod
    def backbone_class(cls) -> type:
        return StandInDINOv3ViT


_HEAD_WIDTH = 16


@register_keypoint_model("dinov3_conv_head")
class StandInDINOv3ConvHead(DINOv3ConvHead):
    """The real heads, layers, copies and training over the stand-in backbone's patch grid,
    narrow and trained for a few steps: a build has no GPU, and a set has a size limit.
    """

    head = HeadSpec(
        recipe={**conv_head.RECIPE, "width": _HEAD_WIDTH, "steps": 5},
        build=functools.partial(conv_head.build, width=_HEAD_WIDTH),
    )
    matching = head.recipe

    @classmethod
    def backbone_class(cls) -> type:
        return StandInDINOv3ViT


# --------------------------------------------------------------------------- #
# Stand-in checkpoints, their trainer and their loaders
# --------------------------------------------------------------------------- #
def write_checkpoint(path: Path | str, spec: dict) -> None:
    """Write a stand-in checkpoint: one JSON object after the mark line.

    Written as bytes: :func:`read_checkpoint` splits the bytes on ``\\n``, and a text-mode
    write ends each line with ``\\r\\n`` on Windows.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = CHECKPOINT_MARK + "\n" + json.dumps(spec, sort_keys=True) + "\n"
    path.write_bytes(text.encode("utf-8"))


def read_checkpoint(path: Path | str) -> dict:
    """Read a stand-in checkpoint.

    Raises:
        FileNotFoundError: ``path`` does not exist.
        ValueError: The file is not a stand-in checkpoint.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no checkpoint at {path}")
    mark, _, body = path.read_bytes().partition(b"\n")
    if mark.decode("utf-8", "replace") != CHECKPOINT_MARK:
        raise ValueError(f"{path} is not a stand-in checkpoint")
    return json.loads(body.decode("utf-8"))


def _weights_readiness(path: Path) -> ModelReadiness:
    if path.is_file():
        return _ready()
    return ModelReadiness(
        ready=False,
        reason="missing_weights",
        message=f"trained weights not found at {path}",
        action_url=None,
        repo_id=None,
    )


@register_trainer("ultralytics_yolo")
class StandInYOLOTrainer(UltralyticsYOLOTrainer):
    """The YOLO trainer's declarations and readers, with a training call that writes the
    files Ultralytics leaves behind (``run/args.yaml``, ``run/results.csv``,
    ``run/weights/{best,last}.pt``) without training anything."""

    def is_ready(self) -> bool:
        return True

    def train(
        self, job, dataset_dir, model_dir, device, progress_cb=None, stop_event=None
    ) -> None:
        hp = self.validate_hyperparams(job.hyperparams)
        self.prepare_dataset(dataset_dir, model_dir)
        self.check_base_model(job.base_model, dataset_dir)
        spec = yaml.safe_load(
            (Path(dataset_dir) / "data.yaml").read_text(encoding="utf-8-sig")
        )
        names = spec.get("names") or {}
        classes = (
            [names[key] for key in sorted(names)]
            if isinstance(names, dict)
            else list(names)
        )
        task = self.dataset_task(dataset_dir)
        run_dir = Path(model_dir) / "run"
        run_dir.mkdir(parents=True, exist_ok=True)
        args = {
            "task": task,
            "mode": "train",
            "model": str(job.base_model),
            "epochs": hp["epochs"],
            "batch": hp["batch_size"],
            "imgsz": hp["imgsz"],
            "patience": hp["patience"],
            "name": "run",
            "exist_ok": True,
            "verbose": False,
        }
        with open(run_dir / "args.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(args, f, sort_keys=False)
        columns = ["epoch", "metrics/mAP50(B)"]
        columns.append("metrics/mAP50(P)" if task == "pose" else "metrics/mAP50(M)")
        epochs = int(hp["epochs"])
        with open(run_dir / "results.csv", "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(columns)
            for epoch in range(1, epochs + 1):
                score = round(0.5 + 0.4 * epoch / epochs, 4)
                writer.writerow([epoch, score, round(score - 0.05, 4)])
                if progress_cb is not None:
                    progress_cb(
                        TrainingProgressEvent(
                            epoch=epoch,
                            total_epochs=epochs,
                            metrics={"metrics/mAP50(B)": score},
                            elapsed_s=0.0,
                            eta_s=0.0,
                        )
                    )
                if stop_event is not None and stop_event.is_set():
                    break
        checkpoint = {"task": task, "names": classes}
        if task == "pose":
            checkpoint["kpt_shape"] = list(spec["kpt_shape"])
            checkpoint["flip_idx"] = spec.get("flip_idx")
        for name in ("best.pt", "last.pt"):
            write_checkpoint(run_dir / "weights" / name, checkpoint)

    def resume(
        self, job, dataset_dir, model_dir, device, progress_cb=None, stop_event=None
    ) -> None:
        raise ValueError(
            "the stand-in trainer finishes every training, so there is nothing to resume"
        )


@register_trained_loader("yolo")
class StandInTrainedYOLO(TrainedYOLO):
    """A trained YOLO model's declarations, reading a stand-in checkpoint and returning one
    deterministic object per class it outputs."""

    @staticmethod
    def introspect(weights_path: Path | str) -> tuple[list[str], str]:
        spec = read_checkpoint(weights_path)
        if not spec.get("names"):
            raise ValueError(f"no class names found in {weights_path}")
        return list(spec["names"]), str(spec.get("task", "detect"))

    def readiness(self) -> ModelReadiness:
        return _weights_readiness(self._weights_path)

    def load(self, device: str) -> None:
        self._device = "cpu"
        self._model = read_checkpoint(self._weights_path)
        self._split = None

    def predict(self, frame: np.ndarray, prompt: Prompt) -> FrameResult:
        return self.predict_batch([frame], [prompt])[0]

    def prepare_batch(self, frames: list[np.ndarray], prompts: list[Prompt]) -> object:
        if self._model is None:
            raise RuntimeError("TrainedYOLO.load() must be called before predict()")
        return list(frames)

    def run_prepared(self, prepared: object) -> object:
        return prepared

    def finish_batch(self, raw: object) -> list[FrameResult]:
        kept = [
            name
            for index, name in enumerate(self._classes)
            if index not in self._negative_class_ids
        ]
        return [_detections(frame, kept, self._conf) for frame in raw]


class StandInTrainedYoloPose(yolo_pose.TrainedYoloPose):
    """The distilled keypoint student's declarations, reading a stand-in checkpoint and
    placing its skeleton along the frame's one deterministic object."""

    @staticmethod
    def introspect(weights_path: Path | str) -> tuple[int, list[int] | None]:
        spec = read_checkpoint(weights_path)
        if str(spec.get("task", "")) != "pose":
            raise ValueError(
                f"{weights_path} is a {spec.get('task', 'unknown')!s} model, not a "
                "pose model; a keypoint student is trained from a -pose base checkpoint"
            )
        if not spec.get("kpt_shape"):
            raise ValueError(f"{weights_path} carries no kpt_shape")
        flip = spec.get("flip_idx")
        return int(spec["kpt_shape"][0]), (list(flip) if flip else None)

    def readiness(self) -> ModelReadiness:
        return _weights_readiness(self._weights_path)

    def load(self, device: str) -> None:
        self._device = "cpu"
        self._model = read_checkpoint(self._weights_path)
        self._split = None

    def prepare_batch(self, frames: list) -> object:
        if self._model is None:
            raise RuntimeError(
                "TrainedYoloPose.load() must be called before predict_batch()"
            )
        return list(frames)

    def run_prepared(self, prepared: object) -> object:
        k = len(self._skeleton)
        raw = []
        for frame in prepared:
            _mask, bbox, score = _blob(cv2.cvtColor(frame.frame, cv2.COLOR_RGB2GRAY), 0)
            x1, y1, x2, y2 = bbox
            steps = (np.arange(k, dtype=np.float32) + 0.5) / k
            xyn = np.stack(
                [x1 + (x2 - x1) * steps, np.full(k, (y1 + y2) / 2.0)], axis=-1
            )
            arrays = (
                np.asarray([bbox], dtype=np.float32),
                np.asarray([score], dtype=np.float32),
                xyn[None].astype(np.float32),
                np.full((1, k), score, dtype=np.float32),
            )
            raw.append((frame, arrays))
        return raw


# The resolver builds the student from ``detail.models.yolo_pose.TrainedYoloPose``, looked
# up on the module each time, so this is its "registration".
yolo_pose.TrainedYoloPose = StandInTrainedYoloPose
