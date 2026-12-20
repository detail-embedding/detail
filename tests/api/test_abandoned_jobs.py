"""A driver that stops following a job it started stops the job too (#260).

**The class.** A run's coordinator starts a job (a worker process, often on the GPU), follows it
with ``progress()`` and ``wait()``, and records how the run ended. If anything other than the
job's own outcome makes it leave that loop, an exception from ``wait()``, a Ctrl-C, an error in
a write, its last-resort handler writes a terminal status (``failed``, ``cancelled``) and
returns, and **the job's worker keeps running**. Nothing ever looks at it again:
reconcile-on-open skips a run whose record is already terminal, and the coordinator that held
its handle has exited.

**How it hid.** Each driver's handler is narrow (``DistillOrchestrator.run`` catches only
``_StageFailed``) or sits in the coordinator module, which never holds the handle; the
backstop's own docstring promises "never leave the run running" and it keeps that promise
about the *record*. Every test of the drivers used a handle whose ``wait()`` returned.

**The incident.** A distill on the EMBER pilot: the coordinator's ``wait()`` on the labeling
job raised ``FileNotFoundError`` (its ``job.json`` had vanished on a WSL drvfs mount, #257),
the run was recorded ``failed``, and the SAM 3 labeling worker went on for 9.5 minutes, 1,044
of 5,000 frames, on a GPU whose memory the CPU shares, until it was killed by hand. Even a
cancel would not have stopped it then: ``cancel_run_dir`` found the worker's pid in the
``job.json`` that was gone. The process-level half of the fix, a cancel that stops a worker
this process spawned without reading its envelope, is guarded in
``tests/executor/test_local_cancel.py``.

**The rule.** A driver that leaves a job's loop for any reason but the job ending stops the
job, and records the status it stopped with, before anything writes the run's terminal status:
``DistillOrchestrator._following`` for the distill stages, ``RunOrchestrator._run_recording``
and ``_stop_live_jobs`` for a processing run's recordings, all through
``api/experiment.py::_stop_abandoned_job``. A job that already ended is left alone, so a
failed ``wait()`` on a finished job cancels nothing (#289's
``test_a_failing_wait_does_not_take_down_the_run`` still holds).

**Where it stops.** The ``register`` stage runs inside the coordinator and has no job. A
batch processing module runs inside the coordinator too. Launching a coordinator
(``spawn_coordinator``) hands back a process that drives its own run to a terminal status. A
process with no handle (a cancel from a fresh process) can find a worker only through its
envelope, so a worker whose ``job.json`` is gone is stoppable only by the process that
spawned it.

This is #289's neighbour, not its regression: #289 kept a *bookkeeping* error from skipping
``wait()``. Here the error is in ``wait()`` itself, or anywhere else on the way out.
"""

import pytest

from detail.api import experiment as experiment_api
from detail.api.experiment import Experiment, RunOrchestrator
from detail.api.recording import Recording
from detail.core.dataclasses import ACTIVE_STATUSES
from detail.core.utils import default_compute
from detail.executor import distill_coordinator
from detail.storage import distill_runs as distill_store
from detail.storage import runs as runs_store

#: What the coordinator's ``wait()`` raised in the incident.
VANISHED = FileNotFoundError(2, "No such file or directory", "datasets/x/job.json")


class _Job:
    """A stage job handle: ``wait()`` returns once the job ended, or raises ``wait_raises``
    while the job is still running. ``cancel()`` is what stopping it means to its driver.
    """

    def __init__(self, id: str, *, wait_raises: BaseException | None = None):
        self.id = id
        self.status = "running" if wait_raises is not None else "complete"
        self.error = None
        self.cancelled = False
        self._wait_raises = wait_raises

    def progress(self):
        return iter(())

    def wait(self):
        if self._wait_raises is not None:
            raise self._wait_raises
        return self

    def cancel(self) -> None:
        self.cancelled = True
        if self.status in ACTIVE_STATUSES:
            self.status = "cancelled"


# --------------------------------------------------------------------------- #
# distill: every stage that runs a job, through the real coordinator backstop
# --------------------------------------------------------------------------- #
#: The distill stages that start a job, and the ``Experiment`` method each starts it with, by
#: kind. ``register`` is not here: it runs inside the coordinator and has no job to stop.
_JOB_STAGES = {
    ("detection", "label"): "label_dataset",
    ("detection", "train"): "train_model",
    ("keypoints", "label"): "keypoint_dataset",
    ("keypoints", "train"): "train_model",
}
_NO_JOB = {"register"}


def test_every_distill_stage_that_runs_a_job_is_covered_here():
    """A new stage is a new job a driver can abandon: it joins ``_JOB_STAGES`` or ``_NO_JOB``."""
    declared = {
        (kind, stage)
        for kind, stages in experiment_api.DISTILL_STAGES_BY_KIND.items()
        for stage in stages
        if stage not in _NO_JOB
    }
    assert declared == set(_JOB_STAGES)


def _config(kind: str) -> dict:
    compute = default_compute(["cpu"]).to_dict()
    cfg = {
        "name": "m",
        "base_model": "yolo11s-seg.pt",
        "trainer_id": "faketrainer",
        "training": {"epochs": 5, "batch_size": 2, "imgsz": 64, "patience": 5},
        "label_compute": compute,
        "train_compute": compute,
    }
    if kind == "keypoints":
        return {**cfg, "teacher": {"kind": "model"}, "keypoint_dataset": {}}
    return {
        **cfg,
        "classes": [{"class_id": 0, "name": "mouse", "prompt": "a mouse"}],
        "source_recording_ids": ["recording_001"],
        "labeling": {
            "model_id": "sam3",
            "model_variant": None,
            "n_frames": 4,
            "sampling": "stratified",
            "logit_threshold": 0.5,
            "min_contour_area": 100,
            "val_split": 0.15,
        },
    }


def _distill_that_abandons(tmp_path, monkeypatch, kind, stage, exc):
    """A reserved distill whose ``stage`` job is still running when ``wait()`` raises ``exc``;
    every earlier stage's job completes. Returns (experiment, the abandoned job)."""
    experiment = Experiment.create("p", tmp_path)
    stages = experiment_api.DISTILL_STAGES_BY_KIND[kind]
    distill_store.write_run(
        experiment.dir,
        "distill_001",
        {
            "id": "distill_001",
            "name": "m",
            "kind": kind,
            "status": "running",
            "created_at": "2026-01-01T00:00:00Z",
            "config": _config(kind),
            "stages": {name: {"status": "pending"} for name in stages},
            "resume": False,
        },
    )
    abandoned = _Job(f"{stage}_job", wait_raises=exc)
    for (k, s), method in _JOB_STAGES.items():
        if k != kind:
            continue
        job = abandoned if s == stage else _Job(f"{s}_job")
        monkeypatch.setattr(Experiment, method, lambda self, _job=job, **_kw: _job)
    return experiment, abandoned


@pytest.mark.parametrize("kind,stage", sorted(_JOB_STAGES))
def test_a_distill_that_fails_mid_stage_stops_the_stage_job(
    tmp_path, monkeypatch, kind, stage
):
    """The incident: ``wait()`` raises while the stage's worker runs, and the run fails."""
    experiment, job = _distill_that_abandons(
        tmp_path, monkeypatch, kind, stage, VANISHED
    )

    code = distill_coordinator.main(
        [str(distill_store.run_dir(experiment.dir, "distill_001"))]
    )

    record = distill_store.read_run(experiment.dir, "distill_001")
    assert code == 1
    assert record["status"] == "failed"
    assert "FileNotFoundError" in record["error"], "the backstop still says why"
    assert job.cancelled, f"the {stage} job was left running under a failed run"
    assert record["stages"][stage]["status"] == "cancelled", (
        "the record says the stage is "
        f"{record['stages'][stage]['status']!r}: it must say how it really ended"
    )


@pytest.mark.parametrize("stage", ["label", "train"])
def test_an_interrupted_distill_stops_the_stage_job(tmp_path, monkeypatch, stage):
    """Ctrl-C (SIGINT) on the coordinator records ``cancelled``; the job must agree."""
    experiment, job = _distill_that_abandons(
        tmp_path, monkeypatch, "detection", stage, KeyboardInterrupt()
    )

    distill_coordinator.main(
        [str(distill_store.run_dir(experiment.dir, "distill_001"))]
    )

    assert distill_store.read_run(experiment.dir, "distill_001")["status"] == (
        "cancelled"
    )
    assert job.cancelled


def test_a_stage_that_fails_on_its_own_is_not_cancelled(tmp_path, monkeypatch):
    """The other side of the line: a job that ended ``failed`` is a stage failure, and its
    status is the job's own. Stopping it would overwrite that reason with ``cancelled``.
    """
    experiment, _ = _distill_that_abandons(
        tmp_path, monkeypatch, "detection", "label", VANISHED
    )
    failed = _Job("label_job")
    failed.status, failed.error = "failed", "CUDA error: unknown error"
    monkeypatch.setattr(Experiment, "label_dataset", lambda self, **_kw: failed)

    distill_coordinator.main(
        [str(distill_store.run_dir(experiment.dir, "distill_001"))]
    )

    record = distill_store.read_run(experiment.dir, "distill_001")
    assert not failed.cancelled
    assert record["stages"]["label"]["status"] == "failed"
    assert "CUDA error" in record["error"]


# --------------------------------------------------------------------------- #
# processing runs: the recordings a coordinator has in flight
# --------------------------------------------------------------------------- #
def _orchestrator(tmp_path, monkeypatch, job) -> tuple[Experiment, RunOrchestrator]:
    experiment = Experiment.create("p", tmp_path)
    experiment.create_recording("recording_001")
    monkeypatch.setattr(Recording, "run", lambda self, mid, cfg: job)
    orchestrator = RunOrchestrator(
        experiment,
        "run_001",
        "detection",
        ["recording_001"],
        {},
        lambda _p: None,
        "2026-01-01T00:00:00Z",
    )
    return experiment, orchestrator


def _entry(experiment) -> dict:
    return runs_store.read_run(experiment.dir, "run_001")["per_recording"][
        "recording_001"
    ]


def test_a_processing_run_does_not_move_on_beside_a_job_it_cannot_wait_for(
    tmp_path, monkeypatch
):
    """``wait()`` raising was swallowed and the next recording launched, with this one's worker
    still on the GPU (#289's two-detections-on-one-GPU, by another door) and, with its envelope
    unreadable, recorded ``failed`` while it ran."""
    job = _Job("det_01", wait_raises=VANISHED)
    experiment, orchestrator = _orchestrator(tmp_path, monkeypatch, job)

    orchestrator._run_recording("recording_001")

    assert job.cancelled
    assert _entry(experiment)["status"] == "cancelled"


def test_an_interrupted_processing_run_stops_its_live_jobs(tmp_path, monkeypatch):
    """Anything leaving ``RunOrchestrator.run`` while a recording is in flight."""

    class _Interrupted(_Job):
        def progress(self):
            raise KeyboardInterrupt

    job = _Interrupted("det_01", wait_raises=VANISHED)
    experiment, orchestrator = _orchestrator(tmp_path, monkeypatch, job)

    with pytest.raises(KeyboardInterrupt):
        orchestrator.run()

    record = runs_store.read_run(experiment.dir, "run_001")
    assert job.cancelled
    assert _entry(experiment)["status"] == "cancelled"
    assert record["status"] == "cancelled"


def test_a_job_that_already_ended_is_not_stopped(tmp_path, monkeypatch):
    """``wait()`` can fail on a job that finished (its last read, not its work): stopping
    it then would write ``cancelled`` over a recording that completed."""
    job = _Job("det_01", wait_raises=VANISHED)
    job.status = "complete"
    experiment, orchestrator = _orchestrator(tmp_path, monkeypatch, job)

    orchestrator._run_recording("recording_001")

    assert not job.cancelled
    assert _entry(experiment)["status"] == "complete"
