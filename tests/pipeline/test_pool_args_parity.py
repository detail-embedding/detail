"""A run on two or more GPUs makes the same worker call a run on one device makes.

**The class.** A stage that runs inline on one device and in a process pool on several calls
its worker from two places. When the pool's arguments are written out by hand (a dict of
fields per unit, a tuple of job fields for the initializer), a field added to the worker and
to the inline call can be left out of the pool's copy, and the worker gets its default. Nothing
fails on one GPU, on a CPU, or in CI, which has no GPU; on two or more GPUs the run quietly does
something else.

**How it hid (#150).** It happened twice in embedding. Temporal stacking added
``temporal_stack_s`` and a stacked run embedded single frames on multi-GPU only; the fix added
the field to the dict and a comment warning that "a job field that stops here is silently
dropped on the multi-GPU path only". Alignment then added ``heading`` to the worker, the inline
call and the pool task's ``args.get("heading")``, but not to the dict. On two or more GPUs an
``align: rotate`` run failed every unit and an ``align: mirror`` run embedded every frame
unflipped, recording ``align: mirror`` (reproduced on three RTX 2080 Ti). The model setup had
the same shape: the pool's initializer took ``model_variant``, ``readout`` and ``input_size``
one by one, where the inline path read them from the job.

**The rule.** There is nothing to copy. Each pool worker is handed the job itself and each unit
whole, and both paths call the worker module's ``load_worker(job, ...)`` and
``run_unit(state, unit)`` (embedding and detection alike). These tests hold that shape:

- no pool initializer takes a parameter named after a job field, read from the job dataclass,
  so a field added tomorrow is covered;
- a run on two (fake, in-process) GPUs calls ``run_unit`` with the same job and the same
  units as a run on one device.

Behaviour on top: ``test_embedding.py::test_an_aligned_run_on_two_gpus_is_the_run_on_one``.
"""

from __future__ import annotations

import dataclasses
import inspect
from pathlib import Path

import pytest

from detail.core.dataclasses import ComputeTarget
from detail.core.dataclasses import DetectionJob
from detail.core.dataclasses import EmbeddingJob
from detail.executor import rundir
from detail.pipeline import _detection_worker
from detail.pipeline import _embedding_worker
from detail.pipeline import detection
from detail.pipeline import embedding
from tests.pipeline import test_detection as det_helpers
from tests.pipeline import test_embedding as emb_helpers


@pytest.mark.parametrize(
    "initializer, job_cls",
    [
        (_embedding_worker.pool_initializer, EmbeddingJob),
        (_detection_worker.pool_initializer, DetectionJob),
    ],
    ids=["embedding", "detection"],
)
def test_a_pool_initializer_takes_the_job_and_none_of_its_fields(initializer, job_cls):
    params = set(inspect.signature(initializer).parameters)
    fields = {f.name for f in dataclasses.fields(job_cls)}
    assert "job" in params
    assert not params & fields, (
        f"{initializer.__module__}.pool_initializer takes job fields one by one: "
        f"{sorted(params & fields)}. Read them from the job, as the inline path does."
    )


def _record_run_unit(monkeypatch, worker_module) -> list[tuple]:
    """Every ``run_unit(state, unit)`` call, as (job, unit); the real call still runs."""
    calls: list[tuple] = []
    real = worker_module.run_unit

    def recording(state, unit):
        calls.append((state["job"], dict(unit)))
        return real(state, unit)

    monkeypatch.setattr(worker_module, "run_unit", recording)
    return calls


def _relative(unit: dict, run_dir: Path) -> dict:
    """The unit with paths inside the run folder written relative to it."""
    out = {}
    for key, value in unit.items():
        if isinstance(value, Path) and value.is_relative_to(run_dir):
            value = value.relative_to(run_dir).as_posix()
        out[key] = value
    return out


def test_embedding_on_two_gpus_makes_the_call_one_device_makes(tmp_path, monkeypatch):
    recording_dir = emb_helpers._setup_multi_part(tmp_path, [[0, 0], [0, 0]])
    calls = _record_run_unit(monkeypatch, _embedding_worker)
    emb_helpers._patch_pool(monkeypatch)
    seen = {}
    with emb_helpers._registered_embedder():
        for run_id, compute in (
            ("emb_one", ComputeTarget("cpu", None, None, None)),
            ("emb_two", ComputeTarget("cuda", [0, 1], None, None)),
        ):
            job = dataclasses.replace(
                emb_helpers._multi_gpu_job([0, 1]), embedding_run_id=run_id
            )
            job = dataclasses.replace(job, compute=compute)
            run_dir = recording_dir / "embeddings" / run_id
            run_dir.mkdir(parents=True)
            calls.clear()
            embedding.run(job, run_dir, progress_cb=lambda e: None, stop_event=None)
            assert calls, f"{run_id}: run_unit was never called"
            assert all(called_job is job for called_job, _ in calls)
            seen[run_id] = [_relative(unit, run_dir) for _, unit in calls]
    assert seen["emb_two"] == seen["emb_one"]


def test_detection_on_two_gpus_makes_the_call_one_device_makes(tmp_path, monkeypatch):
    recording_dir, _ = det_helpers._setup(tmp_path)
    calls = _record_run_unit(monkeypatch, _detection_worker)
    det_helpers._patch_pool(monkeypatch)
    seen = {}
    with det_helpers._registered_model():
        for run_id, compute in (
            ("det_one", ComputeTarget("cpu", None, None, None)),
            ("det_two", ComputeTarget("cuda", [0, 1], None, None)),
        ):
            job = dataclasses.replace(
                det_helpers._multi_gpu_job([0, 1]), job_id=run_id, compute=compute
            )
            run_dir = recording_dir / "detections" / run_id
            run_dir.mkdir(parents=True)
            rundir.init_run_dir(run_dir, job)
            calls.clear()
            detection.run(job, run_dir, progress_cb=lambda e: None, stop_event=None)
            assert calls, f"{run_id}: run_unit was never called"
            assert all(called_job is job for called_job, _ in calls)
            seen[run_id] = [_relative(unit, run_dir) for _, unit in calls]
    assert seen["det_two"] == seen["det_one"]
