"""Every argument the inline path passes a worker also reaches a pool worker.

**The class.** A stage that runs one way on one device and another way on several calls the
same worker function from two places: inline, with keyword arguments, and from a process pool,
where the coordinator packs the arguments into a dict and the pool task unpacks it. When the
two are written by hand, a parameter added to the worker and to the inline call can be left out
of the dict, and the pool task's ``args.get(...)`` hands the worker its default. Nothing fails
on one GPU, on a CPU, or in CI, which has no GPU; on two or more GPUs the run quietly does
something else.

**How it hid (#150).** Embedding's alignment added ``heading`` to ``embed_one`` and to the inline
call, and the pool task read ``args.get("heading")``, but the coordinator never put it in the
dict. On two or more GPUs an ``align: rotate`` run failed every unit and an ``align: mirror`` run
embedded every frame unflipped while recording ``align: mirror``. The comment beside the dict
already named the risk ("a job field that stops here is silently dropped on the multi-GPU path
only"), and the retired temporal stack had hit it once before.

**The rule.** Embedding builds the per-unit arguments once (``embedding._unit_call_args``); both
paths call ``embed_one`` with them, the pool worker adding only ``PER_PROCESS_ARGS``. Detection
still writes its two calls by hand; they agree today and the second test keeps them agreeing.
Both tests read the worker's signature, so a parameter added tomorrow is covered the day it is
added: it either travels to the pool or is declared per-process.
"""

from __future__ import annotations

import inspect

from detail.executor import rundir
from detail.pipeline import _detection_worker
from detail.pipeline import _embedding_worker
from detail.pipeline import detection
from detail.pipeline import embedding
from tests.pipeline import test_detection as det_helpers
from tests.pipeline import test_embedding as emb_helpers


def _parameters(fn) -> set[str]:
    return set(inspect.signature(fn).parameters)


def _capture_submitted(monkeypatch, module, name: str) -> list[dict]:
    """Record every ``args`` dict submitted to ``module.name``, then run it."""
    submitted: list[dict] = []
    real = getattr(module, name)

    def recording(args):
        submitted.append(dict(args))
        return real(args)

    monkeypatch.setattr(module, name, recording)
    return submitted


def test_every_embed_one_argument_reaches_a_pool_worker(tmp_path, monkeypatch):
    recording_dir = emb_helpers._setup_multi_part(tmp_path, [[0, 0], [0, 0]])
    run_dir = recording_dir / "embeddings" / "emb_01"
    run_dir.mkdir(parents=True)
    emb_helpers._patch_pool(monkeypatch)
    submitted = _capture_submitted(monkeypatch, _embedding_worker, "pool_run_one")
    with emb_helpers._registered_embedder():
        embedding.run(
            emb_helpers._multi_gpu_job([0, 1]),
            run_dir,
            progress_cb=lambda e: None,
            stop_event=None,
        )

    expected = _parameters(_embedding_worker.embed_one) - embedding.PER_PROCESS_ARGS
    assert len(submitted) == 2
    for args in submitted:
        assert set(args) == expected, (
            f"missing from the pool's args: {sorted(expected - set(args))}; "
            f"unknown to embed_one: {sorted(set(args) - expected)}"
        )


def test_the_unit_arguments_are_exactly_what_embed_one_takes_from_a_unit():
    """The per-process set names real parameters, so it cannot excuse a typo."""
    assert embedding.PER_PROCESS_ARGS <= _parameters(_embedding_worker.embed_one)


def test_every_run_part_argument_reaches_a_detection_pool_worker(tmp_path, monkeypatch):
    recording_dir, _ = det_helpers._setup(tmp_path)
    run_dir = recording_dir / "detections" / "det_01"
    run_dir.mkdir(parents=True)
    det_helpers._patch_pool(monkeypatch)
    submitted = _capture_submitted(monkeypatch, _detection_worker, "pool_run_part")
    job = det_helpers._multi_gpu_job([0, 1])
    rundir.init_run_dir(run_dir, job)
    with det_helpers._registered_model():
        detection.run(job, run_dir, progress_cb=lambda e: None, stop_event=None)

    assert detection.PER_PROCESS_ARGS <= _parameters(_detection_worker.run_part)
    expected = _parameters(_detection_worker.run_part) - detection.PER_PROCESS_ARGS
    assert submitted
    for args in submitted:
        assert set(args) == expected, (
            f"missing from the pool's args: {sorted(expected - set(args))}; "
            f"unknown to run_part: {sorted(set(args) - expected)}"
        )
