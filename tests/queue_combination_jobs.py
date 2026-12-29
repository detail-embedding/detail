"""The stand-in job types of the job queue's combination test (``DESIGN_PLAN.md`` §6
*The job queue*, *The tests*, **The combination test**).

**Never imported by a test.** It is imported by the processes of a stand-in run: the
surface process that adds the run (``tests/queue_combination_surface.py``), the run's
coordinator and its workers. They find it through ``DETAIL_EXTRA_RUNNER_MODULES``, as a
real launch finds a stand-in model. ``tests/queue_combinations.py`` is the test's side.

**One stand-in for each step of the pipeline** (:data:`STEPS`): detection, tracking,
keypoints, embedding, training and analysis. A stand-in does no work: it writes a small
file for each part of its step and blocks where it is told to. What the queue acts on
is **read from the real module or job registered for the step** (:data:`REAL`), so a
change to a real module's declaration changes the test:

- a processing step is a ``ProcessingModule`` whose ``runs_key``, ``upstream``,
  ``lineage_ref``, ``aux_refs`` and ``resumes`` are the real module's, and whose
  ``gpus_wanted`` asks the real module's;
- a single job (training, analysis) is registered with the real job's ``RunnerSpec``,
  with only the runner and the run directory replaced: its ``set_record_status``,
  ``run_again`` and ``cancel_status`` are the real ones.

Keypoints is one stand-in for two real modules, keypoint detect and then keypoint
track: it wants the more GPUs of the two, resumes only if both do, reads what either
reads from outside the pair, and writes one file for each.

**The named points a stand-in blocks at** are files in the run directory of the queue
entry it works for (``runs/<run_id>``, ``models/<id>``, ``analysis/<id>``):
``hold-<point>-<key>``, where ``<key>`` is the piece's key in the queue (the recording's
id, or ``job``). While the file is there the stand-in waits at that point, and it says
so by writing ``at-<point>-<key>`` beside it. The points:

- ``starting``: the piece was given its GPUs or its slot, and its worker has not
  started its job. For a recording, the coordinator's check of the recording
  (``validate``); for a single job, whose worker the scheduler starts itself, the
  worker's import of this module, before it holds its experiment or writes its pid.
- ``running``: the runner has started. A stop request ends the wait, and the runner
  returns with nothing written, as a runner that honours a stop does.
- ``finishing``: the runner has written everything and is about to return. Nothing ends
  this wait but the file going: a runner that has returned cannot be stopped.

Each worker also appends what it was given to ``told.json`` in its own run directory.
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys
import time
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path

from detail.core.dataclasses import ComputeTarget
from detail.core.dataclasses import JobStatus
from detail.core.dataclasses import register_job_type
from detail.core.utils import utc_timestamp
from detail.executor.runners import EXPERIMENT_DIR_ENV
from detail.executor.runners import JOB_RUNNERS
from detail.executor.runners import PROCESSING_MODULES
from detail.executor.runners import ProcessingModule
from detail.executor.runners import RunnerSpec
from detail.executor.runners import import_runner_modules
from detail.executor.runners import register_processing_module
from detail.storage import analysis_runs as analysis_store
from detail.storage import experiment as experiment_store
from detail.storage import models as models_store
from detail.storage import runs as runs_store

#: The steps of the pipeline, in the design text's order.
STEPS = ("detection", "tracking", "keypoints", "embedding", "training", "analysis")

#: Each step's real modules: what to import, and the ids they register.
REAL = {
    "detection": (("detail.pipeline.detection",), ("detection",)),
    "tracking": (("detail.pipeline.tracking",), ("tracking",)),
    "keypoints": (
        ("detail.pipeline.keypoint_detect", "detail.pipeline.keypoint_track"),
        ("keypoint_detect", "keypoint_track"),
    ),
    "embedding": (("detail.pipeline.embedding",), ("embedding",)),
    "training": (("detail.pipeline.training",), ("training",)),
    "analysis": (("detail.pipeline.location_analysis",), ("location_export",)),
}

#: The single jobs: the kind of their step in the queue, and where their record is.
SINGLE_JOBS = {
    "training": ("model", models_store.model_dir),
    "analysis": ("analysis", analysis_store.analysis_dir),
}

#: The job type of a job that only holds what it was given: it keeps a GPU, or a slot,
#: from the run a test wants to see wait.
BLOCKER = "combination_blocker"
BLOCKERS_DIRNAME = "queue_blockers"

#: The piece of a single job, as the queue names it.
JOB_KEY = "job"

POINTS = ("starting", "running", "finishing")

#: A stand-in that is never let go gives up: nothing waits for ever.
_HOLD_LIMIT_S = 120.0
_POLL_S = 0.02


def module_id(step: str) -> str:
    """The id a step's stand-in is registered under: its module id and its job type."""
    return f"combination_{step}"


def per_recording(step: str) -> bool:
    """Whether the step runs one job for each recording, under a coordinator."""
    return step not in SINGLE_JOBS


# --------------------------------------------------------------------------- #
# the named points
# --------------------------------------------------------------------------- #
def hold_file(entry_dir: Path | str, point: str, key: str) -> Path:
    """The file that keeps the piece ``key`` at ``point`` while it is there."""
    return Path(entry_dir) / f"hold-{point}-{key}"


def at_file(entry_dir: Path | str, point: str, key: str) -> Path:
    """The file a stand-in writes when the piece ``key`` has reached ``point``."""
    return Path(entry_dir) / f"at-{point}-{key}"


def _write_json(path: Path, body) -> None:
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    part.write_text(json.dumps(body), encoding="utf-8")
    os.replace(part, path)


def _wait_at(entry_dir: Path, point: str, key: str, stop_event=None, **said) -> bool:
    """Say that ``key`` has reached ``point``, and wait there while its file is there.

    Returns:
        Whether the wait ended because a stop was requested (only with ``stop_event``).
    """
    held = hold_file(entry_dir, point, key)
    if not held.exists():
        return False
    _write_json(at_file(entry_dir, point, key), {"pid": os.getpid(), **said})
    deadline = time.monotonic() + _HOLD_LIMIT_S
    while held.exists():
        if stop_event is not None and stop_event.is_set():
            return True
        if time.monotonic() > deadline:
            raise RuntimeError(f"{key} was never let go of at the point {point}")
        time.sleep(_POLL_S)
    return False


def _hold_at(entry_dir: Path, point: str, key: str, stop_event=None, **said) -> None:
    """:func:`_wait_at`, for a point where the caller does the same whether the wait
    ended by being let go or by a stop."""
    if _wait_at(entry_dir, point, key, stop_event, **said):
        return


def _tell(run_dir: Path) -> None:
    """Append what this worker was given to ``told.json`` in its run directory: one
    row for each worker that ran the job there."""
    path = run_dir / "told.json"
    rows = json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else []
    rows.append(
        {
            "pid": os.getpid(),
            "restarted": "--restarted" in sys.argv[2:],
            "gpus": os.environ.get("DETAIL_GPUS"),
            "visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "entry": os.environ.get("DETAIL_QUEUE_ENTRY"),
            "piece": os.environ.get("DETAIL_QUEUE_PIECE"),
        }
    )
    _write_json(path, rows)


# --------------------------------------------------------------------------- #
# the job, and its runner
# --------------------------------------------------------------------------- #
@dataclass
class _Job:
    job_id: str
    step: str
    recording_id: str | None  # None for a single job
    run_id: str | None  # the processing run a recording's job belongs to
    compute: dict | None
    created_at: str

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> _Job:
        return cls(**data)


def _job_class(name: str) -> type:
    """A job type of its own for each stand-in: a job class has one type tag."""
    return dataclass(type(name, (_Job,), {}))


def parts(step: str) -> tuple[str, ...]:
    """The files a completed job of the step leaves in its run directory: one for each
    real module the step stands in for."""
    return tuple(f"out-{real}.txt" for real in REAL[step][1])


def _entry_dir(job: _Job, run_dir: Path) -> Path:
    """The run directory of the queue entry the job works for: the processing run's
    for a recording's job, its own for a single job."""
    if job.recording_id is None or job.run_id is None:
        return run_dir
    return runs_store.run_dir(os.environ[EXPERIMENT_DIR_ENV], job.run_id)


def _run(job: _Job, run_dir, progress_cb, stop_event) -> None:
    """Every stand-in's runner."""
    run_dir = Path(run_dir)
    key = job.recording_id or JOB_KEY
    entry_dir = _entry_dir(job, run_dir)
    where = run_dir.relative_to(os.environ[EXPERIMENT_DIR_ENV]).as_posix()
    _tell(run_dir)
    if _wait_at(entry_dir, "running", key, stop_event, run_dir=where):
        return
    for name in parts(job.step):
        (run_dir / name).write_text(f"{job.step} {job.job_id}\n", encoding="utf-8")
    if job.step in SINGLE_JOBS:
        # A single job's runner writes its record's outcome itself, as its last write.
        JOB_RUNNERS[module_id(job.step)].set_record_status(
            run_dir, JobStatus.COMPLETE.value
        )
    _hold_at(entry_dir, "finishing", key, run_dir=where)


def _block(job: _Job, run_dir, progress_cb, stop_event) -> None:
    """The blocker's runner: it holds what it was given until it is let go."""
    run_dir = Path(run_dir)
    _tell(run_dir)
    _hold_at(run_dir, "running", JOB_KEY, stop_event)


# --------------------------------------------------------------------------- #
# the stand-ins of the processing steps
# --------------------------------------------------------------------------- #
def _reals(step: str) -> list:
    modules, ids = REAL[step]
    import_runner_modules(modules)
    registry = PROCESSING_MODULES if per_recording(step) else JOB_RUNNERS
    return [registry[real_id] for real_id in ids]


def _outside_refs(reals: list) -> tuple[tuple[str, str] | None, tuple]:
    """What a stand-in for ``reals`` reads from outside them: its lineage parent (the
    first module's) and its auxiliary inputs (every module's, and the lineage parent of
    a later module unless that parent is one of the modules themselves)."""
    own = {real.module_id for real in reals}
    lineage = reals[0].lineage_ref
    aux = []
    for index, real in enumerate(reals):
        candidates = list(real.aux_refs)
        if index and real.lineage_ref is not None:
            candidates.insert(0, real.lineage_ref)
        aux.extend(ref for ref in candidates if ref[0] not in own and ref != lineage)
    return lineage, tuple(dict.fromkeys(aux))


def _processing_stand_in(step: str) -> type:
    reals = _reals(step)
    first = reals[0]
    lineage, aux = _outside_refs(reals)
    job_class = _job_class(f"{step.capitalize()}Job")
    stand_in_id = module_id(step)

    class StandIn(ProcessingModule):
        module_id = stand_in_id
        id_prefix = f"c{first.id_prefix}"
        runs_key = first.runs_key
        upstream = first.upstream
        lineage_ref = lineage
        aux_refs = aux
        resumes = all(real.resumes for real in reals)
        progress_counts_frames = False

        def validate(self, recording_dir, recording_data, config):
            recording_dir = Path(recording_dir)
            run_id = config.get("processing_run_id")
            if run_id is not None:
                entry_dir = runs_store.run_dir(recording_dir.parents[1], run_id)
                _hold_at(entry_dir, "starting", recording_dir.name)
            return config

        def build_job(self, recording_id, run_id, config):
            compute = config.get("compute")
            return job_class(
                job_id=run_id,
                step=step,
                recording_id=recording_id,
                run_id=config.get("processing_run_id"),
                compute=None if compute is None else compute.to_dict(),
                created_at=utc_timestamp(),
            )

        def runner(self, job, run_dir, progress_cb, stop_event):
            _run(job, run_dir, progress_cb, stop_event)

        def run_dir_for(self, experiment_root, job):
            recording = experiment_store.recording_path(
                experiment_root, job.recording_id
            )
            return recording / stand_in_id / job.job_id

        def output_path(self, run_id):
            return f"{stand_in_id}/{run_id}/"

        def gpus_wanted(self, recording_dir, recording_data, config):
            return max(
                real.gpus_wanted(recording_dir, recording_data, each)
                for real, each in zip(reals, configs(step, config), strict=True)
            )

    StandIn.job_class = job_class
    StandIn.__name__ = f"{step.capitalize()}StandIn"
    return register_processing_module(StandIn)


#: Which of a step's real modules do their work on a GPU, when the run is given one:
#: the others' work runs on the CPU, and their configs carry no compute.
_ON_A_GPU = {
    "detection": (True,),
    "tracking": (False,),
    "keypoints": (True, False),
    "embedding": (True,),
    "training": (True,),
    "analysis": (False,),
}


def uses_a_gpu(step: str) -> bool:
    """Whether a run of the step is launched on a GPU in this test."""
    return any(_ON_A_GPU[step])


def configs(step: str, config: dict) -> list[dict]:
    """The config each real module of the step is asked about, for a stand-in run
    launched with ``config``: the run's own, less its compute for a module whose work
    runs on the CPU."""
    asked = []
    for on_a_gpu in _ON_A_GPU[step]:
        each = dict(config)
        if not on_a_gpu:
            each.pop("compute", None)
        asked.append(each)
    return asked


def run_config(step: str, gpus: list[int]) -> dict:
    """What a stand-in run of the step is launched with: its compute (these GPUs, for
    a step that uses one) and the id of each run its real modules would read."""
    config: dict = {}
    if uses_a_gpu(step):
        config["compute"] = ComputeTarget("cuda", list(gpus), None, None)
    if per_recording(step):
        module = PROCESSING_MODULES[module_id(step)]
        refs = ([] if module.lineage_ref is None else [module.lineage_ref]) + list(
            module.aux_refs
        )
        for upstream, ref_field in refs:
            config[ref_field] = f"{upstream}_01"
        if step == "embedding":
            config["track_ids"] = [0]
    return config


def inputs(step: str, recording_id: str | None, config: dict) -> list[dict]:
    """The existing runs one recording's job of the step reads, as a launch lists them
    in the entry: through the stand-in's ``lineage_ref`` and ``aux_refs``, which are the
    real modules'."""
    if not per_recording(step):
        return []
    module = PROCESSING_MODULES[module_id(step)]
    refs = ([] if module.lineage_ref is None else [module.lineage_ref]) + list(
        module.aux_refs
    )
    return [
        {"recording_id": recording_id, "module_id": upstream, "run_id": config[field]}
        for upstream, field in refs
        if config.get(field)
    ]


# --------------------------------------------------------------------------- #
# the stand-ins of the single jobs
# --------------------------------------------------------------------------- #
_SINGLE_JOB_CLASSES: dict[str, type] = {}


def _single_job_stand_in(step: str) -> None:
    (real,) = _reals(step)
    _kind, run_dir_of = SINGLE_JOBS[step]
    job_class = _job_class(f"{step.capitalize()}Job")
    _SINGLE_JOB_CLASSES[step] = job_class
    # The real job's spec, with the runner and the run directory replaced: the record's
    # setter, how it runs again after a restart and what a cancel is recorded as are
    # the real ones.
    JOB_RUNNERS[module_id(step)] = dataclasses.replace(
        real,
        run=_run,
        run_dir_for=lambda root, job: run_dir_of(root, job.job_id),
    )
    register_job_type(module_id(step), job_class)


def single_job(step: str, run_id: str, gpus: list[int]) -> _Job:
    """The job of a single-job stand-in run."""
    compute = run_config(step, gpus).get("compute")
    return _SINGLE_JOB_CLASSES[step](
        job_id=run_id,
        step=step,
        recording_id=None,
        run_id=None,
        compute=None if compute is None else compute.to_dict(),
        created_at=utc_timestamp(),
    )


_BLOCKER_JOB = _job_class("BlockerJob")


def blocker_job(job_id: str, gpus: list[int]) -> _Job:
    """A blocker's job: it takes ``gpus`` (a slot when there is none) and holds them."""
    compute = ComputeTarget("cuda", list(gpus), None, None) if gpus else None
    return _BLOCKER_JOB(
        job_id=job_id,
        step=BLOCKER,
        recording_id=None,
        run_id=None,
        compute=None if compute is None else compute.to_dict(),
        created_at=utc_timestamp(),
    )


# --------------------------------------------------------------------------- #
# what a test reads of the real declarations
# --------------------------------------------------------------------------- #
def declared(step: str) -> dict:
    """What the step's stand-in took from the real modules, for the test's side: the
    outcomes it expects go by these."""
    spec = JOB_RUNNERS[module_id(step)]
    said = {
        "module_id": module_id(step),
        "per_recording": per_recording(step),
        "uses_a_gpu": uses_a_gpu(step),
        "parts": list(parts(step)),
        "cancel_status": (
            None if spec.cancel_status is None else spec.cancel_status.value
        ),
        "runs_again": spec.run_again is not None,
    }
    if per_recording(step):
        module = PROCESSING_MODULES[module_id(step)]
        said.update(
            runs_key=module.runs_key,
            upstream=module.upstream,
            lineage_ref=module.lineage_ref,
            aux_refs=list(module.aux_refs),
            # A cancelled run can be picked up where it stopped.
            resumes=module.resumes,
            step_kind="processing",
        )
    else:
        said.update(
            # A cut-off job that has no way to run again as a new run resumes in its
            # own folder (training).
            resumes=spec.run_again is None,
            step_kind=SINGLE_JOBS[step][0],
        )
    return said


# --------------------------------------------------------------------------- #
# registration, and the worker of a single job held as it starts
# --------------------------------------------------------------------------- #
def _hold_a_starting_worker() -> None:
    """Hold a single job's worker that is importing this module, while its run
    directory holds the point ``starting``.

    The scheduler starts a single job's worker itself, so nothing of a stand-in runs
    between the grant and the worker's start but this import, which the worker makes
    before it holds its experiment, writes its pid or looks at its job.
    """
    if len(sys.argv) < 2 or Path(sys.argv[0]).name != "worker.py":
        return
    run_dir = Path(sys.argv[1])
    if run_dir.is_dir():
        _hold_at(run_dir, "starting", JOB_KEY)


for _step in STEPS:
    if per_recording(_step):
        _processing_stand_in(_step)
    else:
        _single_job_stand_in(_step)

JOB_RUNNERS[BLOCKER] = RunnerSpec(
    run=_block,
    run_dir_for=lambda root, job: Path(root) / BLOCKERS_DIRNAME / job.job_id,
)
register_job_type(BLOCKER, _BLOCKER_JOB)

_hold_a_starting_worker()
