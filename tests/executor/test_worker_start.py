"""What a worker does when it starts, under the job queue (``DESIGN_PLAN.md`` §6 *What a
worker does when it starts*, #285).

A launch starts nothing any more: the queue's scheduler starts a single job's worker, and
a run's coordinator starts each recording's. So the worker does for itself what its
launcher used to do for it, and what nothing did before. Each test here is one step of
``worker.main``:

- it writes its own ``pid``, and the GPUs it was given (``gpus``), before its runner;
- a job cancelled while it waited runs nothing;
- the libraries check, against the reference of the click;
- a job a restart cut off (``--restarted``) runs again as a new run when it cannot
  resume in its own folder, and only once the two checks above have passed;
- a single job's worker tells the queue of its own end, however it ended; a recording's
  worker and a worker the queue did not start tell it nothing.

**The classes these hold.**

- *A GPU that is never given again.* The scheduler frees a single job's GPUs at its
  ``finished``. A way out of ``main`` that sends none (a job refused by a check, a job
  that was cancelled, a worker refused its experiment) leaves the GPU taken until the
  scheduler notices the process is gone, and a status the scheduler has to guess.
- *A cancel that is undone by the start.* A run cancelled while it waits has no process
  to stop; only its record and its cancel marker say so. A worker that set ``running``
  without looking ran the job anyway.
- *A second run nobody asked for.* A cut-off job that was cancelled, or whose libraries
  changed, must not leave a new, empty run behind.

**Most cases enter ``main`` in this process**, as a single job's worker the scheduler
started (the queue's variables are set for the test), with no scheduler: a request the
worker sends stays in the test's queue folder, where it is read. The cases that are about
what a started process is given start a real worker through ``LocalExecutor.start``, and
one lets a real scheduler run two jobs on one stand-in GPU.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from detail.api.experiment import Experiment
from detail.core.dataclasses import _JOB_TAGS
from detail.core.dataclasses import _JOB_TYPES
from detail.core.dataclasses import ComputeTarget
from detail.core.dataclasses import DetectionJob
from detail.core.dataclasses import JobStatus
from detail.core.dataclasses import LabelingJob
from detail.core.dataclasses import Prompt
from detail.core.dataclasses import PromptTarget
from detail.core.dataclasses import TextCue
from detail.core.dataclasses import TrainingJob
from detail.core.gpus import GrantedGpu
from detail.executor import local
from detail.executor import rundir
from detail.executor import worker
from detail.executor.runners import ANALYSIS_MODULES
from detail.executor.runners import EXPERIMENT_DIR_ENV
from detail.executor.runners import JOB_RUNNERS
from detail.executor.runners import PROCESSING_MODULES
from detail.executor.runners import AnalysisModule
from detail.executor.runners import register_analysis_module
from detail.executor.runners import register_runner
from detail.storage import analysis_runs as analysis_store
from detail.storage import datasets as datasets_store
from detail.storage import distill_runs as distill_store
from detail.storage import experiment as experiment_store
from detail.storage import experiment_lock as el
from detail.storage import models as models_store
from detail.storage import queue_store
from detail.storage import recording as recording_store
from detail.storage import run_facts
from detail.storage import runs as runs_store
from tests import code_stand_in
from tests import experiments
from tests import gpu_readings
from tests import lock_stand_in as other
from tests import queue_stand_in

_ENTRY = "q3f9a1c"
_TIMEOUT_S = 60.0


# --------------------------------------------------------------------------- #
# this process as a worker
# --------------------------------------------------------------------------- #
@pytest.fixture(autouse=True)
def _what_a_worker_leaves_in_its_process():
    """``main`` entered in this process names it a worker, holds an experiment and keeps
    the job's folder; a stand-in registered here replaces a real runner. All of it is
    put back."""
    registries = (JOB_RUNNERS, ANALYSIS_MODULES, _JOB_TYPES, _JOB_TAGS)
    saved = [dict(registry) for registry in registries]
    yield
    for registry, before in zip(registries, saved):
        registry.clear()
        registry.update(before)
    other.forget_holds()
    worker._HOLD_LOST.clear()
    worker._JOB_ENDED.clear()
    worker._job_dir = None


@pytest.fixture
def no_scheduler(monkeypatch):
    """No scheduler is started for a request: it stays in the test's queue folder. And
    this process is given nothing of a run but what the test sets."""
    monkeypatch.setattr(queue_store, "ensure_scheduler", lambda code=None: None)
    for name in (*local.RUN_ENV_VARIABLES, "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(name, raising=False)


def _started_by_the_queue(monkeypatch, piece: str = queue_store.JOB_PIECE) -> None:
    """This process is a worker the queue started for ``piece`` of the entry: a single
    job's, unless ``piece`` is a recording's id."""
    monkeypatch.setenv(queue_store.QUEUE_ENTRY_ENV, _ENTRY)
    monkeypatch.setenv(queue_store.QUEUE_STEP_ENV, "1")
    monkeypatch.setenv(queue_store.QUEUE_PIECE_ENV, piece)


def _requests() -> list[tuple[str, dict]]:
    """Every request in the test's queue folder, in the order it was sent."""
    sent = [queue_store.read_request(path) for path in queue_store.request_paths()]
    assert all(request["pid"] == os.getpid() for request in sent)
    return [(request["kind"], request["body"]) for request in sent]


def _finished(status: str, error: str | None) -> tuple[str, dict]:
    """The ``finished`` a single job's worker sends for its piece."""
    return (
        "finished",
        {
            "entry_id": _ENTRY,
            "step": "1",
            "key": "job",
            "status": status,
            "error": error,
        },
    )


def _detection_job(job_id: str = "det_01", backend: str = "cpu") -> DetectionJob:
    return DetectionJob(
        job_id=job_id,
        recording_id="recording_001",
        model_id="sam3",
        prompt=Prompt(targets=[PromptTarget("mouse", TextCue("mouse"))]),
        conf_threshold=0.5,
        compute=ComputeTarget(backend, None, None, None),
        created_at="2026-01-01T00:00:00Z",
    )


class _Runner:
    """A stand-in runner registered as ``detection``: it writes down what its job's
    folder holds at the moment it starts, and then does what the test says."""

    def __init__(self, raises: Exception | None = None) -> None:
        self.raises = raises
        self.calls: list[dict] = []
        register_runner(
            "detection", run_dir_for=lambda root, job: Path(root) / "runs" / job.job_id
        )(self)

    def __call__(self, job, run_dir, progress_cb, stop_event) -> None:
        run_dir = Path(run_dir)
        self.calls.append(
            {
                "job": job,
                "run_dir": run_dir,
                "envelope": rundir.read_envelope(run_dir),
                "build": (run_dir / run_facts.BUILD_FILENAME).is_file(),
            }
        )
        if self.raises is not None:
            raise self.raises


def _job_folder(root: Path, monkeypatch, job=None) -> Path:
    """A single job's run folder as its launch leaves it: ``job.json`` (pending) and the
    libraries reference of the click. This process then reads as running the run's copy.
    """
    job = _detection_job() if job is None else job
    run_dir = root / "runs" / job.job_id
    run_dir.mkdir(parents=True)
    rundir.init_run_dir(run_dir, job)
    code_stand_in.prepare_run(run_dir, monkeypatch)
    return run_dir


# --------------------------------------------------------------------------- #
# its pid and its GPUs, before its runner
# --------------------------------------------------------------------------- #
def test_a_worker_writes_its_pid_and_its_gpus_before_its_runner_starts(
    tmp_path, monkeypatch, no_scheduler
):
    runner = _Runner()
    run_dir = _job_folder(tmp_path, monkeypatch)
    _started_by_the_queue(monkeypatch)

    assert worker.main([str(run_dir)]) == 0

    (call,) = runner.calls
    at_start = call["envelope"]
    assert (at_start["status"], at_start["pid"]) == ("running", os.getpid())
    assert at_start["gpus"] == [] and call["build"]
    assert rundir.read_status(run_dir) == JobStatus.COMPLETE
    assert _requests() == [_finished("complete", None)]


def _given_two(monkeypatch, tmp_path):
    gpu_readings.use(
        monkeypatch,
        tmp_path,
        gpu_readings.gpu(0),
        gpu_readings.gpu(3, name="NVIDIA GeForce RTX 2080 Ti"),
    )
    monkeypatch.setenv(
        "CUDA_VISIBLE_DEVICES", f"{gpu_readings.uuid(3)},{gpu_readings.uuid(0)}"
    )
    monkeypatch.setenv("DETAIL_GPUS", "3,0")
    return "cuda", [
        {
            "index": 3,
            "uuid": gpu_readings.uuid(3),
            "name": "NVIDIA GeForce RTX 2080 Ti",
        },
        {"index": 0, "uuid": gpu_readings.uuid(0), "name": "NVIDIA RTX A6000"},
    ]


def _on_a_macs_gpu(monkeypatch, tmp_path):
    return "mps", [{"index": 0, "uuid": "mps", "name": "Apple GPU"}]


def _on_the_cpu_under_a_variable_the_user_set(monkeypatch, tmp_path):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", gpu_readings.uuid(0))
    return "cpu", []


@pytest.mark.parametrize(
    "given",
    [_given_two, _on_a_macs_gpu, _on_the_cpu_under_a_variable_the_user_set],
)
def test_a_worker_records_the_gpus_it_was_given(
    given, tmp_path, monkeypatch, no_scheduler
):
    """The one record of the GPUs a job used: what it was given, in the order given;
    the ``mps`` entry on a Mac's GPU; none for work on the CPU."""
    runner = _Runner()
    backend, recorded = given(monkeypatch, tmp_path)
    run_dir = _job_folder(tmp_path, monkeypatch, _detection_job(backend=backend))

    assert worker.main([str(run_dir)]) == 0

    assert runner.calls[0]["envelope"]["gpus"] == recorded
    assert rundir.read_envelope(run_dir)["gpus"] == recorded


# --------------------------------------------------------------------------- #
# a job already cancelled runs nothing
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "status, error",
    [
        (JobStatus.CANCELLED, "cancelled by user"),
        (JobStatus.FAILED, "not in the queue"),
        (JobStatus.PARTIAL, None),
        (JobStatus.COMPLETE, None),
    ],
)
def test_a_job_whose_status_is_terminal_runs_nothing_and_keeps_it(
    status, error, tmp_path, monkeypatch, no_scheduler
):
    """Cancelled while it waited, failed by reconcile while its ``add`` waited for a
    scheduler, or already run: the status stays as it is, and the queue is told."""
    runner = _Runner()
    run_dir = _job_folder(tmp_path, monkeypatch)
    rundir.set_status(run_dir, status, error=error)
    _started_by_the_queue(monkeypatch)

    assert worker.main([str(run_dir)]) == (0 if status == JobStatus.COMPLETE else 1)

    assert runner.calls == []
    envelope = rundir.read_envelope(run_dir)
    assert (envelope["status"], envelope["error"]) == (status.value, error)
    assert "gpus" not in envelope
    assert not (run_dir / run_facts.BUILD_FILENAME).exists()
    assert _requests() == [_finished(status.value, error)]


def test_a_job_cancelled_while_it_waited_runs_nothing_and_ends_cancelled(
    tmp_path, monkeypatch, no_scheduler
):
    """A cancel that reached the run while it waited left only its marker: there was no
    process to stop. ``run_job`` set ``running`` without looking."""
    runner = _Runner()
    run_dir = _job_folder(tmp_path, monkeypatch)
    rundir.request_cancel(run_dir)
    _started_by_the_queue(monkeypatch)

    assert worker.main([str(run_dir)]) == 1

    assert runner.calls == []
    envelope = rundir.read_envelope(run_dir)
    assert (envelope["status"], envelope["error"]) == (
        "cancelled",
        "cancelled before it started",
    )
    assert not (run_dir / run_facts.BUILD_FILENAME).exists()
    assert _requests() == [_finished("cancelled", "cancelled before it started")]


def test_a_cancel_recorded_between_the_start_check_and_the_start_is_not_written_over(
    tmp_path, monkeypatch, no_scheduler
):
    """The class: **a status written without a look at the one it replaces**. The cancel
    read the job's pid before the worker had written it, so it had nothing to stop. Its
    marker could not be written (a full disk) and is passed over, and it recorded
    ``cancelled``, after the worker had checked for that and before it said
    ``running``. The worker wrote ``running`` over it and ran the job."""
    runner = _Runner()
    run_dir = _job_folder(tmp_path, monkeypatch)
    _started_by_the_queue(monkeypatch)
    record_build = run_facts.record_build

    def no_space(_run_dir) -> None:
        raise OSError(28, "No space left on device")

    def then_a_cancel_lands(folder) -> None:
        record_build(folder)  # the worker's first step after its check
        with monkeypatch.context() as cancelling:
            cancelling.setattr(rundir, "request_cancel", no_space)
            cancelling.setattr(rundir, "read_pid", lambda _run_dir: None)
            local.cancel_run_dir(run_dir)
        assert rundir.read_status(run_dir) == JobStatus.CANCELLED

    monkeypatch.setattr(run_facts, "record_build", then_a_cancel_lands)

    assert worker.main([str(run_dir)]) == 1

    assert runner.calls == []
    assert not rundir.cancel_requested(run_dir)  # nothing but the status said it
    envelope = rundir.read_envelope(run_dir)
    assert (envelope["status"], envelope["error"]) == ("cancelled", "cancelled by user")
    assert _requests() == [_finished("cancelled", "cancelled by user")]


@pytest.mark.parametrize("status", list(JobStatus))
def test_a_job_is_set_running_only_while_nothing_has_ended_it(tmp_path, status):
    """From ``pending``; and from ``running``, which a training that a restart cut off
    still says when its worker carries on in the same folder."""
    rundir.init_run_dir(tmp_path, _detection_job())
    rundir.set_status(tmp_path, status)
    starts = status in (JobStatus.PENDING, JobStatus.RUNNING)
    assert rundir.set_running(tmp_path) == (None if starts else status)
    after = rundir.read_status(tmp_path)
    assert after == (JobStatus.RUNNING if starts else status)


# --------------------------------------------------------------------------- #
# one recording of a run that was cancelled runs nothing
# --------------------------------------------------------------------------- #
# The class: a cancel that reads who to stop, and then stops the one who starts them. A
# cancel of a whole run kills the run's coordinator and cancels each recording the
# run's record names. A recording the coordinator started just before it was killed is
# not in the record yet: nothing writes its job's own marker, its worker runs on, and
# its GPU is given to the next run. The run's marker is written before the coordinator
# is killed, so the worker looks at it too, at its start.
def _a_recordings_job(root: Path, monkeypatch, *, of_run: str | None) -> Path:
    """One recording's job as its run's coordinator leaves it just before it starts the
    worker: the entry reserved in ``recording.yaml``, naming the processing run
    ``of_run`` (none for ``None``), and ``job.json``, pending. Two processing runs have
    records, ``run_001`` and ``run_002``. This process is then the recording's worker,
    with its experiment named."""
    for run_id in ("run_001", "run_002"):
        runs_store.write_run(
            root,
            run_id,
            {
                "id": run_id,
                "module_id": "detection",
                "recording_ids": ["recording_001"],
                "config": {},
                "per_recording": {},
                "status": "running",
                "created_at": "2026-01-01T00:00:00Z",
            },
        )
    recording_dir = experiments.build_recording_dir(root)
    reserved = {
        "id": "det_01",
        "status": "pending",
        "output": "detection/det_01/",
        "created_at": "2026-01-01T00:00:00Z",
    }
    if of_run is not None:
        reserved["processing_run_id"] = of_run

    def reserve(recording: dict) -> None:
        recording.setdefault("detection_runs", []).append(reserved)

    recording_store.update_recording(recording_dir, reserve)
    run_dir = recording_dir / "detection" / "det_01"
    run_dir.mkdir(parents=True)
    rundir.init_run_dir(run_dir, _detection_job())
    code_stand_in.prepare_run(run_dir, monkeypatch)
    # The worker finds its recording's list of runs through its job's module.
    monkeypatch.setitem(
        PROCESSING_MODULES, "detection", SimpleNamespace(runs_key="detection_runs")
    )
    monkeypatch.setenv(EXPERIMENT_DIR_ENV, str(root))
    _started_by_the_queue(monkeypatch, piece="recording_001")
    return run_dir


def test_a_recording_whose_run_was_cancelled_runs_nothing_and_ends_cancelled(
    tmp_path, monkeypatch, no_scheduler
):
    """The run's marker is set and the job's own is not: the cancel killed the
    coordinator before the run's record named this recording's job."""
    runner = _Runner()
    root = queue_stand_in.experiment(tmp_path / "study")
    run_dir = _a_recordings_job(root, monkeypatch, of_run="run_001")
    runs_store.request_cancel(root, "run_001")
    assert not rundir.cancel_requested(run_dir)

    assert worker.main([str(run_dir)]) == 1

    assert runner.calls == []
    envelope = rundir.read_envelope(run_dir)
    assert (envelope["status"], envelope["error"]) == (
        "cancelled",
        "cancelled before it started",
    )
    assert envelope["pid"] == os.getpid()  # a later cancel still finds the worker
    assert "gpus" not in envelope
    assert not (run_dir / run_facts.BUILD_FILENAME).exists()
    assert _requests() == []  # a recording's worker tells the queue nothing


def _no_cancel(root: Path, run_dir: Path) -> None:
    pass


def _another_run_was_cancelled(root: Path, run_dir: Path) -> None:
    runs_store.request_cancel(root, "run_002")


def _its_recording_cannot_be_read(root: Path, run_dir: Path) -> None:
    runs_store.request_cancel(root, "run_001")
    recording_dir = experiment_store.recording_path(root, "recording_001")
    (recording_dir / recording_store.RECORDING_FILENAME).write_text(
        "{cut sho", encoding="utf-8"
    )


@pytest.mark.parametrize(
    "of_run, arrange",
    [
        ("run_001", _no_cancel),
        ("run_001", _another_run_was_cancelled),
        (None, _another_run_was_cancelled),  # an entry that names no run
        ("run_001", _its_recording_cannot_be_read),  # says nothing: the job goes on
    ],
)
def test_a_recording_whose_own_run_was_not_cancelled_runs(
    of_run, arrange, tmp_path, monkeypatch, no_scheduler
):
    runner = _Runner()
    root = queue_stand_in.experiment(tmp_path / "study")
    run_dir = _a_recordings_job(root, monkeypatch, of_run=of_run)
    arrange(root, run_dir)

    assert worker.main([str(run_dir)]) == 0

    assert len(runner.calls) == 1
    assert rundir.read_status(run_dir) == JobStatus.COMPLETE


# --------------------------------------------------------------------------- #
# a stage of a distill that was cancelled runs nothing
# --------------------------------------------------------------------------- #
# The same class, for the other run that has a coordinator. A distill's coordinator
# starts a stage's worker and then writes the stage in the distill's record; a cancel
# that kills it between the two finds no stage to cancel, and the training ran on, on a
# GPU the queue then gave to the next run. No entry names the run a stage's job is
# part of: its worker knows it from its environment, by the libraries reference its
# coordinator names.
_STAGE_FOLDERS = {
    "label": ("labeling", datasets_store.dataset_dir, "dataset_001"),
    "train": ("training", models_store.model_dir, "model_001"),
}


def _stage_job(stage: str):
    cpu = ComputeTarget("cpu", None, None, None)
    made = "2026-01-01T00:00:00Z"
    if stage == "train":
        return TrainingJob(
            job_id="model_001",
            model_id="model_001",
            dataset_id="dataset_001",
            trainer_id="ultralytics_yolo",
            base_model="yolo11s-seg.pt",
            hyperparams={"epochs": 3},
            compute=cpu,
            created_at=made,
        )
    return LabelingJob(
        job_id="dataset_001",
        dataset_id="dataset_001",
        name="labels",
        source_recording_ids=[],
        classes=[],
        n_frames=2,
        logit_threshold=0.5,
        min_contour_area=100,
        val_split=0.0,
        compute=cpu,
        created_at=made,
    )


def _a_stages_job(
    root: Path, monkeypatch, stage: str, *, of_distill: str | None
) -> tuple[Path, list]:
    """A stage's job as its distill's coordinator leaves it just after it started the
    worker: ``job.json`` pending, and the stage not yet in the distill's record. Two
    distill runs have records, ``distill_001`` and ``distill_002``. This process is then
    the stage's worker, given the libraries reference of ``of_distill`` as a coordinator
    gives it (``None``: a single job, which is given none). Returns the job's folder and
    what its runner was called with."""
    for run_id in ("distill_001", "distill_002"):
        distill_store.write_run(
            root,
            run_id,
            {
                "id": run_id,
                "name": "m",
                "status": "running",
                "created_at": "2026-01-01T00:00:00Z",
                "config": {},
                "stages": {
                    "label": {"status": "pending", "dataset_id": None},
                    "train": {"status": "pending", "model_id": None},
                },
                "resume": False,
            },
        )
    tag, folder, art_id = _STAGE_FOLDERS[stage]
    run_dir = folder(root, art_id)
    calls = []
    register_runner(tag, run_dir_for=lambda _root, _job: run_dir)(
        lambda job, *_rest: calls.append(job.job_id)
    )
    run_dir.mkdir(parents=True)
    rundir.init_run_dir(run_dir, _stage_job(stage))
    code_stand_in.prepare_run(run_dir, monkeypatch)
    if of_distill is not None:
        reference = code_stand_in.give_libraries(
            distill_store.run_dir(root, of_distill).resolve()
        )
        monkeypatch.setenv(rundir.LIBRARIES_FILE_ENV, str(reference))
    monkeypatch.setenv(EXPERIMENT_DIR_ENV, str(root))
    _started_by_the_queue(
        monkeypatch, piece=queue_store.JOB_PIECE if of_distill is None else stage
    )
    return run_dir, calls


@pytest.mark.parametrize("stage", sorted(_STAGE_FOLDERS))
def test_a_stage_whose_distill_was_cancelled_runs_nothing_and_ends_cancelled(
    stage, tmp_path, monkeypatch, no_scheduler
):
    """The distill is cancelled between the start of the stage's worker and the stage's
    record, by the real cancel: it has no stage to stop."""
    root = queue_stand_in.experiment(tmp_path / "study")
    run_dir, calls = _a_stages_job(root, monkeypatch, stage, of_distill="distill_001")
    Experiment.open(root).cancel_distill("distill_001")
    assert distill_store.read_run(root, "distill_001")["status"] == "cancelled"
    assert not rundir.cancel_requested(run_dir)
    assert rundir.read_status(run_dir) == JobStatus.PENDING

    assert worker.main([str(run_dir)]) == 1

    assert calls == []
    envelope = rundir.read_envelope(run_dir)
    assert (envelope["status"], envelope["error"]) == (
        "cancelled",
        "cancelled before it started",
    )
    assert "gpus" not in envelope
    assert not (run_dir / run_facts.BUILD_FILENAME).exists()
    assert _requests() == []  # a stage's worker tells the queue nothing


@pytest.mark.parametrize(
    "of_distill, cancelled",
    [
        ("distill_001", None),
        ("distill_001", "distill_002"),
        (None, "distill_001"),  # a training of its own is no distill's stage
    ],
)
def test_a_stage_whose_own_distill_was_not_cancelled_runs(
    of_distill, cancelled, tmp_path, monkeypatch, no_scheduler
):
    root = queue_stand_in.experiment(tmp_path / "study")
    run_dir, calls = _a_stages_job(root, monkeypatch, "train", of_distill=of_distill)
    if cancelled is not None:
        distill_store.request_cancel(root, cancelled)

    assert worker.main([str(run_dir)]) == 0

    assert calls == ["model_001"]
    assert rundir.read_status(run_dir) == JobStatus.COMPLETE


# --------------------------------------------------------------------------- #
# the libraries check
# --------------------------------------------------------------------------- #
def _reinstall_since_the_click(run_dir: Path) -> None:
    """The run's reference holds another Python than this process: what a reinstall
    between the click and the start leaves."""
    path = run_dir / run_facts.LIBRARIES_FILENAME
    recorded = run_facts.read_libraries(path)
    run_facts.copy_libraries(
        path, {**recorded, "python": "0.0.1"}, entry=recorded["entry"]
    )


def test_a_library_that_changed_since_the_click_fails_the_job_and_the_queue_is_told(
    tmp_path, monkeypatch, no_scheduler
):
    runner = _Runner()
    run_dir = _job_folder(tmp_path, monkeypatch)
    _reinstall_since_the_click(run_dir)
    _started_by_the_queue(monkeypatch)

    assert worker.main([str(run_dir)]) == 1

    assert runner.calls == []
    envelope = rundir.read_envelope(run_dir)
    assert envelope["status"] == "failed"
    assert envelope["error"].startswith(
        f"{run_facts.LIBRARIES_CHANGED} Changed: python 0.0.1"
    )
    # What it was started with is written down before the check, and it never ran.
    assert (run_dir / run_facts.BUILD_FILENAME).is_file() and "gpus" not in envelope
    assert _requests() == [_finished("failed", envelope["error"])]


# --------------------------------------------------------------------------- #
# its end is told to the queue, by a single job's worker and by no other
# --------------------------------------------------------------------------- #
def test_a_job_that_fails_is_reported_with_its_error(
    tmp_path, monkeypatch, no_scheduler
):
    _Runner(raises=RuntimeError("boom"))
    run_dir = _job_folder(tmp_path, monkeypatch)
    _started_by_the_queue(monkeypatch)
    assert worker.main([str(run_dir)]) == 1
    assert _requests() == [_finished("failed", "RuntimeError: boom")]


def test_a_recordings_worker_reports_nothing_its_coordinator_does(
    tmp_path, monkeypatch, no_scheduler
):
    """A coordinator started it for one recording of its run, and sends ``started`` and
    ``finished`` for it. The worker still writes its pid and its GPUs."""
    runner = _Runner()
    run_dir = _job_folder(tmp_path, monkeypatch)
    _started_by_the_queue(monkeypatch, piece="recording_001")

    assert worker.main([str(run_dir)]) == 0

    assert runner.calls[0]["envelope"]["pid"] == os.getpid()
    assert rundir.read_envelope(run_dir)["gpus"] == []
    assert _requests() == []


def test_a_worker_the_queue_did_not_start_reports_nothing(
    tmp_path, monkeypatch, no_scheduler
):
    _Runner()
    run_dir = _job_folder(tmp_path, monkeypatch)
    monkeypatch.setenv(queue_store.QUEUE_PIECE_ENV, "job")  # and no entry
    assert worker.main([str(run_dir)]) == 0
    assert _requests() == []
    assert not queue_store.queue_dir(create=False).exists()


def test_a_worker_that_does_not_run_its_runs_copy_fails_its_job_and_says_so(
    tmp_path, monkeypatch, no_scheduler
):
    runner = _Runner()
    run_dir = _job_folder(tmp_path, monkeypatch)
    monkeypatch.delenv("DETAIL_CODE_COPY")  # started some other way than from its copy
    _started_by_the_queue(monkeypatch)

    assert worker.main([str(run_dir)]) == 1

    assert runner.calls == []
    envelope = rundir.read_envelope(run_dir)
    assert envelope["status"] == "failed"
    assert envelope["error"] == (
        "This process was not started from a run's copy of Detail's code."
    )
    # Recorded, and nothing else of a start: no pid, no build, no GPUs.
    assert not {"pid", "gpus"} & set(envelope)
    assert not (run_dir / run_facts.BUILD_FILENAME).exists()
    assert _requests() == [_finished("failed", envelope["error"])]


@pytest.mark.parametrize("piece", ["job", "recording_001"])
def test_a_worker_refused_its_experiment_writes_nothing_there_and_tells_the_queue(
    piece, tmp_path, monkeypatch, no_scheduler
):
    """Another computer took the experiment while the job waited. The worker writes
    nothing in the experiment; a single job's worker tells the queue, so its GPUs are
    free and its entry does not wait for a process that is gone."""
    runner = _Runner()
    root = queue_stand_in.experiment(tmp_path / "study")
    run_dir = _job_folder(root, monkeypatch)
    other.other_holds(root, age=5)
    with pytest.raises(el.ExperimentInUseError) as refused:
        el.hold(root)
    assert "other-pc" in str(refused.value)
    before = other.tree_bytes(root)
    monkeypatch.setenv(EXPERIMENT_DIR_ENV, str(root))
    _started_by_the_queue(monkeypatch, piece=piece)

    assert worker.main([str(run_dir)]) == 1

    assert runner.calls == []
    assert other.tree_bytes(root) == before
    told = [_finished("cancelled", str(refused.value))] if piece == "job" else []
    assert _requests() == told


# --------------------------------------------------------------------------- #
# a job a restart cut off
# --------------------------------------------------------------------------- #
@dataclass
class _StandInAnalysisJob:
    job_id: str
    setting: int
    created_at: str

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "setting": self.setting,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "_StandInAnalysisJob":
        return cls(**d)


def _stand_in_analysis() -> list[dict]:
    """Register a stand-in analysis module, as every analysis module is registered: so
    with ``analysis.yaml``'s setter and with how an analysis run runs again. Returns
    what its runner writes down each time it starts."""
    calls: list[dict] = []

    class StandInAnalysis(AnalysisModule):
        module_id = "stand_in_analysis"
        id_prefix = "an"
        requires: list[str] = []
        job_class = _StandInAnalysisJob
        phases = ("running",)
        progress_counts_frames = False

        def validate(self, experiment_dir, config):
            return config

        def build_job(self, run_id, config):
            return _StandInAnalysisJob(run_id, 7, "2026-01-01T00:00:00Z")

        def runner(self, job, run_dir, progress_cb, stop_event):
            run_dir = Path(run_dir)
            calls.append(
                {
                    "job": job,
                    "run_dir": run_dir,
                    "envelope": rundir.read_envelope(run_dir),
                    "record": analysis_store.read_analysis_yaml(run_dir),
                    "build": (run_dir / run_facts.BUILD_FILENAME).is_file(),
                }
            )

        def run_dir_for(self, experiment_root, job):
            return analysis_store.analysis_dir(experiment_root, job.job_id)

        def output_manifest(self, run_id, config):
            return []

    register_analysis_module(StandInAnalysis)
    return calls


def _cut_off_analysis(root: Path, monkeypatch) -> Path:
    """An analysis run as a restart of the computer leaves it: its record and its
    ``job.json`` say ``running``, its worker is gone, and its launch's reference names
    its queue entry. This process is then the worker its resumed entry is given."""
    run_id = analysis_store.reserve_analysis_id(root)
    run_dir = analysis_store.analysis_dir(root, run_id)
    analysis_store.write_analysis_yaml(
        run_dir,
        {
            "id": run_id,
            "module_id": "stand_in_analysis",
            "recording_ids": ["recording_001"],
            "status": "running",
            "created_at": "2026-01-01T00:00:00Z",
        },
    )
    rundir.init_run_dir(run_dir, _StandInAnalysisJob(run_id, 7, "2026-01-01T00:00:00Z"))
    rundir.set_status(run_dir, JobStatus.RUNNING)
    code = code_stand_in.prepare_run(run_dir, monkeypatch)
    run_facts.record_libraries(
        run_dir / run_facts.LIBRARIES_FILENAME, entry=_ENTRY, copy_root=code.root
    )
    monkeypatch.setenv(EXPERIMENT_DIR_ENV, str(root))
    _started_by_the_queue(monkeypatch)
    return run_dir


def _analysis_runs(root: Path) -> list[str]:
    return sorted(path.name for path in (root / "analysis").iterdir() if path.is_dir())


def test_a_cut_off_job_that_cannot_resume_runs_again_as_a_new_run(
    tmp_path, monkeypatch, no_scheduler
):
    calls = _stand_in_analysis()
    root = queue_stand_in.experiment(tmp_path / "study")
    cut_off = _cut_off_analysis(root, monkeypatch)
    reference = run_facts.read_libraries(cut_off / run_facts.LIBRARIES_FILENAME)

    assert worker.main([str(cut_off), "--restarted"]) == 0

    # A new run, with the same settings, and the worker carried on in its folder.
    assert _analysis_runs(root) == ["an_01", "an_02"]
    new_dir = analysis_store.analysis_dir(root, "an_02")
    (call,) = calls
    assert call["run_dir"] == new_dir
    assert (call["job"].job_id, call["job"].setting) == ("an_02", 7)
    assert call["job"].created_at > "2026-01-01T00:00:00Z"
    # There it wrote its pid, its GPUs and its build again, and the new run's record
    # turned running, all before the runner started.
    at_start = call["envelope"]
    assert (at_start["status"], at_start["pid"]) == ("running", os.getpid())
    assert at_start["gpus"] == [] and call["build"]
    # And the folder this process was started on, from the experiment: its command
    # line keeps the cut-off run's folder, and only the new run's own job.json says so.
    assert at_start["started_on"] == "analysis/an_01"
    assert "started_on" not in rundir.read_envelope(cut_off)
    assert (call["record"]["id"], call["record"]["status"]) == ("an_02", "running")
    assert call["record"]["recording_ids"] == ["recording_001"]
    # The same click: the cut-off run's reference, unchanged.
    assert run_facts.read_libraries(new_dir / run_facts.LIBRARIES_FILENAME) == reference
    assert reference["entry"] == _ENTRY
    # The cut-off run says what became of it, in its job.json and in its record.
    said = "cut off by a restart; run again as an_02"
    envelope = rundir.read_envelope(cut_off)
    assert (envelope["status"], envelope["error"]) == ("failed", said)
    record = analysis_store.read_analysis_yaml(cut_off)
    assert (record["status"], record["error"]) == ("failed", said)
    # The queue is told that the entry's step is the new run, then of the job's end.
    moved = {
        "entry_id": _ENTRY,
        "step": "1",
        "key": "job",
        "run_id": "an_02",
        "run_dir": "analysis/an_02",
    }
    assert _requests() == [("moved", moved), _finished("complete", None)]
    assert rundir.read_status(new_dir) == JobStatus.COMPLETE


def test_the_new_run_names_the_folder_before_it_holds_the_workers_pid(
    tmp_path, monkeypatch, no_scheduler
):
    """A cancel knows the worker of a job run again by ``started_on`` (``local.py``,
    ``_run_again_in``). A pid written first would be, for a moment, the pid of a
    process no look could tell from another program's: ``started_on`` is the first
    thing written into the new run's ``job.json``, before ``moved`` and before the pid.
    """
    _stand_in_analysis()
    root = queue_stand_in.experiment(tmp_path / "study")
    cut_off = _cut_off_analysis(root, monkeypatch)
    new_dir = analysis_store.analysis_dir(root, "an_02")
    seen = []

    def envelope_at(what):
        def note(*_args, **_kwargs) -> None:
            envelope = rundir.read_envelope(new_dir) if new_dir.is_dir() else {}
            seen.append((what, envelope.get("started_on"), envelope.get("pid")))

        return note

    set_pid, tell = rundir.set_pid, worker._tell_queue

    def pid_written(run_dir, pid) -> None:
        if Path(run_dir) == new_dir:
            envelope_at("pid")()
        set_pid(run_dir, pid)

    def queue_told(kind, **body):
        if kind == "moved":
            envelope_at("moved")()
        return tell(kind, **body)

    monkeypatch.setattr(rundir, "set_pid", pid_written)
    monkeypatch.setattr(worker, "_tell_queue", queue_told)

    assert worker.main([str(cut_off), "--restarted"]) == 0

    assert seen == [("moved", "analysis/an_01", None), ("pid", "analysis/an_01", None)]
    assert rundir.read_pid(new_dir) == os.getpid()


def test_a_cut_off_folder_outside_the_experiment_makes_no_new_run(
    tmp_path, monkeypatch, no_scheduler
):
    """``started_on`` is a path from the experiment's folder, and no experiment file
    holds an absolute path. A worker started by hand on a folder of another experiment
    has no such path to write: it says so before it makes anything."""
    calls = _stand_in_analysis()
    root = queue_stand_in.experiment(tmp_path / "study")
    cut_off = _cut_off_analysis(root, monkeypatch)
    elsewhere = queue_stand_in.experiment(tmp_path / "another_study")
    monkeypatch.setenv(EXPERIMENT_DIR_ENV, str(elsewhere))

    with pytest.raises(ValueError, match="is not in the experiment"):
        worker._run_again(cut_off, str(elsewhere))

    assert calls == [] and _analysis_runs(root) == ["an_01"]
    assert _analysis_runs(elsewhere) == []
    assert rundir.read_status(cut_off) == JobStatus.RUNNING


@pytest.mark.skipif(os.name == "nt", reason="a link needs a right of its own there")
def test_the_folder_is_named_from_the_experiment_through_a_link(tmp_path):
    """Two ways a link comes into it. A folder of the experiment is itself a link
    (``analysis`` kept on a larger disk): the path is taken as the two are spelled,
    since resolving it would take the folder out of the experiment. And the worker was
    started on another spelling of the experiment's folder: then the links of both are
    resolved."""
    root = queue_stand_in.experiment(tmp_path / "study")
    kept = tmp_path / "a_larger_disk" / "analysis"
    kept.parent.mkdir()
    (root / "analysis").rename(kept)
    (root / "analysis").symlink_to(kept, target_is_directory=True)
    (kept / "an_01").mkdir()
    assert worker._started_on(root / "analysis" / "an_01", root) == "analysis/an_01"

    plain = queue_stand_in.experiment(tmp_path / "plain_study")
    (plain / "analysis" / "an_01").mkdir()
    spelled = tmp_path / "another_spelling"
    spelled.symlink_to(plain, target_is_directory=True)
    assert worker._started_on(spelled / "analysis" / "an_01", plain) == "analysis/an_01"
    assert worker._started_on(plain / "analysis" / "an_01", spelled) == "analysis/an_01"


def test_a_job_started_for_the_first_time_makes_no_new_run(
    tmp_path, monkeypatch, no_scheduler
):
    """Without ``--restarted`` the same job runs in its own folder: the scheduler says
    which start it is."""
    calls = _stand_in_analysis()
    root = queue_stand_in.experiment(tmp_path / "study")
    run_dir = _cut_off_analysis(root, monkeypatch)
    # As its launch left it at the add: the record and the job.json both pending.
    rundir.set_status(run_dir, JobStatus.PENDING)
    analysis_store.set_analysis_status(run_dir, "pending")

    assert worker.main([str(run_dir)]) == 0

    assert _analysis_runs(root) == ["an_01"] and calls[0]["run_dir"] == run_dir
    assert "started_on" not in calls[0]["envelope"]  # only a job run again names one
    # The record turned running when the worker started, before its runner.
    assert calls[0]["record"]["status"] == "running"
    assert _requests() == [_finished("complete", None)]


def _cancelled(run_dir: Path) -> tuple[str, str]:
    rundir.set_status(run_dir, JobStatus.CANCELLED, error="cancelled by user")
    return "cancelled", "cancelled by user"


def _cancel_marker_set(run_dir: Path) -> tuple[str, str]:
    rundir.request_cancel(run_dir)
    return "cancelled", "cancelled before it started"


def _libraries_changed(run_dir: Path) -> tuple[str, str]:
    _reinstall_since_the_click(run_dir)
    return "failed", f"{run_facts.LIBRARIES_CHANGED} Changed: python 0.0.1"


@pytest.mark.parametrize(
    "stopped", [_cancelled, _cancel_marker_set, _libraries_changed]
)
def test_a_cut_off_job_that_is_cancelled_or_refused_makes_no_new_run(
    stopped, tmp_path, monkeypatch, no_scheduler
):
    """The new run is made only once the job would run: after the look at the cancel
    and after the libraries check."""
    calls = _stand_in_analysis()
    root = queue_stand_in.experiment(tmp_path / "study")
    cut_off = _cut_off_analysis(root, monkeypatch)
    status, error = stopped(cut_off)

    assert worker.main([str(cut_off), "--restarted"]) == 1

    assert calls == [] and _analysis_runs(root) == ["an_01"]
    envelope = rundir.read_envelope(cut_off)
    assert envelope["status"] == status and envelope["error"].startswith(error)
    assert _requests() == [_finished(status, envelope["error"])]


def test_a_cut_off_training_runs_on_in_its_own_run_directory(
    tmp_path, monkeypatch, no_scheduler
):
    """Training resumes from its last checkpoint in its own folder, so its runner is
    registered with no ``run_again``: no new run, and no ``moved``."""
    calls = []

    def train(job, run_dir, progress_cb, stop_event):
        calls.append((Path(run_dir), job.model_id))

    register_runner(
        "training",
        run_dir_for=lambda root, job: models_store.model_dir(root, job.model_id),
    )(train)
    assert JOB_RUNNERS["training"].run_again is None
    root = queue_stand_in.experiment(tmp_path / "study")
    model_id = models_store.next_model_id(root)
    model_dir = models_store.model_dir(root, model_id)
    models_store.write_model_yaml(model_dir, {"id": model_id, "status": "running"})
    rundir.init_run_dir(
        model_dir,
        TrainingJob(
            job_id=model_id,
            model_id=model_id,
            dataset_id="dataset_001",
            trainer_id="ultralytics_yolo",
            base_model="yolo11s-seg.pt",
            hyperparams={"epochs": 3},
            compute=ComputeTarget("cpu", None, None, None),
            created_at="2026-01-01T00:00:00Z",
        ),
    )
    rundir.set_status(model_dir, JobStatus.RUNNING)
    code_stand_in.prepare_run(model_dir, monkeypatch)
    monkeypatch.setenv(EXPERIMENT_DIR_ENV, str(root))
    _started_by_the_queue(monkeypatch)

    assert worker.main([str(model_dir), "--restarted"]) == 0

    assert calls == [(model_dir, model_id)]
    # Its command line names its own folder, so it has no other folder to name.
    assert "started_on" not in rundir.read_envelope(model_dir)
    assert models_store.read_model_yaml(model_dir)["status"] == "running"
    assert [path.name for path in (root / "models").iterdir() if path.is_dir()] == [
        model_id
    ]
    assert rundir.read_status(model_dir) == JobStatus.COMPLETE
    assert _requests() == [_finished("complete", None)]


def test_a_restarted_worker_that_names_no_experiment_makes_no_new_run(
    tmp_path, monkeypatch, no_scheduler
):
    """Only the scheduler passes ``--restarted``, and it always names the experiment. A
    worker started by hand without one has nowhere to make a new run."""
    calls = _stand_in_analysis()
    root = queue_stand_in.experiment(tmp_path / "study")
    cut_off = _cut_off_analysis(root, monkeypatch)
    monkeypatch.delenv(EXPERIMENT_DIR_ENV)

    assert worker.main([str(cut_off), "--restarted"]) == 0

    assert _analysis_runs(root) == ["an_01"] and calls[0]["run_dir"] == cut_off


# --------------------------------------------------------------------------- #
# what a started worker is given: real processes
# --------------------------------------------------------------------------- #
@pytest.fixture
def stand_in_job(tmp_path, monkeypatch):
    """The stand-in job runner of ``tests/queue_stand_in.py``, where this process and
    the workers it starts find it. It writes what its process was given into
    ``told.json``."""
    folder = queue_stand_in.write_job_runner(tmp_path / "stand_ins")
    monkeypatch.syspath_prepend(str(folder))
    monkeypatch.setenv(
        "PYTHONPATH", code_stand_in.path_with(folder, os.environ.get("PYTHONPATH"))
    )
    # Imported afresh, so that it registers itself in this process too.
    sys.modules.pop(queue_stand_in.JOB_RUNNER, None)
    yield queue_stand_in.JOB_RUNNER
    sys.modules.pop(queue_stand_in.JOB_RUNNER, None)


def _run_to_its_end(executor: local.LocalExecutor, job_id: str) -> dict:
    """Wait for the worker ``executor`` started, and return what it was told."""
    proc = executor._procs[job_id]
    try:
        assert proc.wait(timeout=_TIMEOUT_S) == 0
    finally:
        if proc.poll() is None:
            local._kill_tree(proc.pid, force=True)
            proc.wait(timeout=_TIMEOUT_S)
    return code_stand_in.read_json(executor._runs[job_id] / "told.json")


def _queue_variables(env: dict) -> dict:
    return {name: value for name, value in env.items() if "QUEUE" in name}


def test_a_worker_started_with_no_entry_has_its_gpus_and_none_of_the_queues_variables(
    tmp_path, monkeypatch, stand_in_job
):
    """``Grant.entry_id`` is ``None`` only for a worker a test starts on a hand-built run
    folder with no scheduler: it is given its GPUs and sends the queue nothing."""
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0), gpu_readings.gpu(3))
    # This process's own place in a queue is never passed on.
    _started_by_the_queue(monkeypatch)
    root = queue_stand_in.experiment(tmp_path / "study")
    executor = local.LocalExecutor(root, runner_modules=(stand_in_job,))
    grant = local.Grant(
        None, 1, "job", (GrantedGpu(3, gpu_readings.uuid(3), "NVIDIA RTX A6000"),)
    )
    run_dir = root / "analysis" / "det_01"
    run_dir.mkdir(parents=True)
    code_stand_in.give_libraries(run_dir)

    job_id = executor.start(_detection_job(), grant, code=code_stand_in.session_copy())
    told = _run_to_its_end(executor, job_id)

    assert (told["env"]["CUDA_VISIBLE_DEVICES"], told["env"]["DETAIL_GPUS"]) == (
        gpu_readings.uuid(3),
        "3",
    )
    assert _queue_variables(told["env"]) == {}
    envelope = rundir.read_envelope(run_dir)
    assert envelope["status"] == "complete"
    assert envelope["gpus"] == [
        {"index": 3, "uuid": gpu_readings.uuid(3), "name": "NVIDIA RTX A6000"}
    ]
    # The worker that ran wrote its own pid. It is the process that was started, or its
    # child where the Python of a virtual environment is a launcher (uv's on Windows).
    assert envelope["pid"] == told["pid"]
    assert executor._procs[job_id].pid in (told["pid"], told["parent_pid"])
    assert queue_store.request_paths() == []


def test_a_piece_that_needs_no_gpu_gets_none_of_its_coordinators_and_records_none(
    tmp_path, monkeypatch, stand_in_job
):
    """A coordinator that was given GPUs starts a recording that needs none: the worker
    sees no GPU of the coordinator's grant, and is told which piece of which entry it
    is. It reports nothing itself: its coordinator does."""
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", gpu_readings.uuid(0))
    monkeypatch.setenv("DETAIL_GPUS", "0")
    root = queue_stand_in.experiment(tmp_path / "study")
    executor = local.LocalExecutor(root, runner_modules=(stand_in_job,))
    run_dir = root / "analysis" / "det_01"
    run_dir.mkdir(parents=True)
    code_stand_in.give_libraries(run_dir)

    job_id = executor.start(
        _detection_job(),
        local.Grant(_ENTRY, 1, "recording_001", ()),
        code=code_stand_in.session_copy(),
    )
    told = _run_to_its_end(executor, job_id)

    assert not {"CUDA_VISIBLE_DEVICES", "DETAIL_GPUS"} & set(told["env"])
    assert _queue_variables(told["env"]) == {
        "DETAIL_QUEUE_DIR": str(queue_store.queue_dir(create=False)),
        "DETAIL_QUEUE_ENTRY": _ENTRY,
        "DETAIL_QUEUE_STEP": "1",
        "DETAIL_QUEUE_PIECE": "recording_001",
    }
    assert rundir.read_envelope(run_dir)["gpus"] == []
    assert queue_store.request_paths() == []


# --------------------------------------------------------------------------- #
# with a real scheduler: a finished frees the job's GPU
# --------------------------------------------------------------------------- #
@pytest.fixture
def real():
    """For a test that lets a real scheduler run: at its end the scheduler of the
    test's folder, and everything it started, is stopped and reaped."""
    yield
    queue_stand_in.stop_left_running(queue_store.queue_dir(create=False))


def test_the_finished_of_a_job_refused_by_a_check_frees_its_gpu_for_the_next_job(
    real, tmp_path, monkeypatch
):
    """Two single jobs wait for the one GPU. The first is refused by the libraries
    check and never runs; its worker still reports ``finished``, so the second is given
    the GPU, and records it."""
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(3))
    stand_ins = queue_stand_in.write_job_runner(tmp_path / "stand_ins")
    monkeypatch.setenv(
        "PYTHONPATH", code_stand_in.path_with(stand_ins, os.environ.get("PYTHONPATH"))
    )
    code = code_stand_in.session_copy()
    exp = queue_stand_in.experiment(tmp_path / "study")
    launch = queue_stand_in.launch((queue_stand_in.JOB_RUNNER,))
    first = queue_stand_in.job_entry(exp, run_id="an_01", gpus_wanted=1, launch_=launch)
    second = queue_stand_in.job_entry(
        exp, run_id="an_02", gpus_wanted=1, launch_=launch
    )
    first_dir = queue_stand_in.prepare_job(first)
    second_dir = queue_stand_in.prepare_job(second)
    _reinstall_since_the_click(first_dir)
    for entry in (first, second):
        queue_store.write_launch_env(entry["id"])
        assert queue_store.ask("add", entry, code=code)["ok"]

    code_stand_in.until((second_dir / "told.json").exists, "the second job to run")

    refused = rundir.read_envelope(first_dir)
    assert refused["status"] == "failed"
    assert refused["error"].startswith(run_facts.LIBRARIES_CHANGED)
    assert not (first_dir / "told.json").exists()
    told = code_stand_in.read_json(second_dir / "told.json")
    assert told["env"]["DETAIL_GPUS"] == "3"
    code_stand_in.until(
        lambda: rundir.read_status(second_dir) == JobStatus.COMPLETE,
        "the second job to end",
    )
    ran = rundir.read_envelope(second_dir)
    assert ran["gpus"] == [
        {"index": 3, "uuid": gpu_readings.uuid(3), "name": "NVIDIA RTX A6000"}
    ]
    assert ran["pid"] == told["pid"]
    # Each worker reported its own end: four requests, each applied.
    queue = queue_stand_in.wait_queue(
        lambda q: q["entries"] == [] and len(q["answers"]) == 4,
        "both jobs' finished to be applied",
    )
    assert all(answer["ok"] for answer in queue["answers"].values())
