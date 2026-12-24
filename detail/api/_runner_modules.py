"""Modules the executor worker imports so its runners and model backends self-register.

Shared between ``Experiment`` (so ``check_model_access`` / ``install_model`` see every
first-party model) and ``Recording`` (so the worker subprocess registers the right
runners). Backend imports inside these modules are lazy (Tenet 13), so listing a
module here is safe even when its backend is not installed.

A build that wants to exclude a backend drops it from ``_BASE_RUNNERS``; a config-driven
registry is the cleanup that the "Decision to revisit" note in DESIGN_PLAN tracks.

``DETAIL_EXTRA_RUNNER_MODULES`` names modules to import after the base ones, in every
process of a run. It exists because ``DETAIL_RUNNER_MODULES`` cannot do that job: a worker
and a coordinator import the modules that variable names, but every spawn sets it from the
launching executor's own list, which every launch takes from ``PIPELINE_RUNNERS``, so a
value put there by hand is lost at the first spawn. A module named in
``DETAIL_EXTRA_RUNNER_MODULES`` is part of ``PIPELINE_RUNNERS`` itself, so the launcher,
each coordinator and each worker import it. Its one user is the stored samples build
(``DESIGN_PLAN.md`` §28 *The stand-ins*), which registers stand-in models there.
"""

import os
from collections.abc import Mapping

EXTRA_RUNNER_MODULES_ENV = "DETAIL_EXTRA_RUNNER_MODULES"

_BASE_RUNNERS: tuple[str, ...] = (
    "detail.pipeline.tracking",
    "detail.pipeline.detection",
    "detail.pipeline.embedding",
    "detail.pipeline.keypoint_detect",
    "detail.pipeline.keypoint_track",  # also registers the two track methods
    "detail.pipeline.keypoint_dataset",  # the label stage of a keypoint distill (§12)
    "detail.pipeline.dataset_export",
    "detail.pipeline.export_run",
    "detail.pipeline.labeling",
    "detail.pipeline.training",
    "detail.pipeline.location_analysis",
    "detail.pipeline.query",
    "detail.pipeline.temporal_clustering",
    "detail.trainers.ultralytics_yolo",
    "detail.models.sam3",
    "detail.models.trained_yolo",
    "detail.models.dinov3",
    "detail.models.patch_match",  # dinov3_match (§26); its package import registers it
    "detail.models.keypoint_heads",  # dinov3_conv_head (§26), the default for new work
    "detail.models.yolo_pose",  # the distilled keypoint student (§12), resolved by record
)


def extra_runner_modules(environ: Mapping[str, str]) -> tuple[str, ...]:
    """The comma-separated module names in ``DETAIL_EXTRA_RUNNER_MODULES``, in order."""
    names = environ.get(EXTRA_RUNNER_MODULES_ENV, "").split(",")
    return tuple(name.strip() for name in names if name.strip())


PIPELINE_RUNNERS: tuple[str, ...] = _BASE_RUNNERS + extra_runner_modules(os.environ)
