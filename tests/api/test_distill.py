"""Tests for the durable distill run — label → train (§12).

**A default selection that includes what the operation refuses** (#35). "No recordings named"
meant every recording, so one metadata-only recording — which Add recordings allows — refused
the whole labeling or distill job, and named itself by id. It means every recording *with
video* now, resolved once in ``Experiment._sampling_recordings`` so the CLI and GUI agree; a
recording that is *named* and has no video is still refused, by its name. The GUI pickers grey
such a recording and say how many selecting nothing uses.
"""

import json
import types

import pytest

from detail.api.experiment import DistillOrchestrator, Experiment
from detail.api.experiment import distill_allowed_gpus
from detail.core.errors import QueueRefusedError
from detail.executor import local
from detail.executor.queue_link import QueueLink
from detail.core.dataclasses import (
    ComputeTarget,
    LabelingClass,
    LabelingProgressEvent,
    TrainingProgressEvent,
)
from detail.core.registries import TRAINERS
from detail.core.utils import default_compute
from detail.storage import distill_runs as distill_store
from detail.storage import models as models_store
from detail.storage import runs as runs_store
from tests import gpu_readings
from tests import queue_stand_in


# --- fakes / helpers -------------------------------------------------------- #
@pytest.fixture(autouse=True)
def _no_scheduler(monkeypatch):
    """An orchestrator driven in this process has no scheduler behind it. Its two stages
    are given their pieces at once (``queue_stand_in.GivesInTurn``), so each starts when
    the orchestrator reaches it, and its looks at the queue come without a wait."""
    monkeypatch.setattr(
        QueueLink,
        "from_environment",
        classmethod(
            lambda cls: queue_stand_in.GivesInTurn("label", "train", at_once=2)
        ),
    )
    monkeypatch.setattr("detail.api.experiment.SCHEDULER_TICK_S", 0.01)


class _FakeRun:
    """Stand-in for the DatasetRun / ModelRun handle the orchestrator drives."""

    def __init__(self, id, events, status="complete", error=None):
        self.id = id
        self._events = events
        self.status = status
        self.error = error

    def progress(self):
        return iter(self._events)

    def wait(self):
        return self


class _FakeTrainer:
    supported_backends = ["cpu"]

    def is_ready(self):
        return True

    def validate_hyperparams(self, hyperparams):
        return dict(hyperparams)


def _compute():
    return default_compute(["cpu"]).to_dict()


def _config(**over):
    cfg = {
        "name": "m",
        "base_model": "yolo11s-seg.pt",
        "trainer_id": "faketrainer",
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
            "background_share": 0.1,
        },
        "training": {"epochs": 5, "batch_size": 2, "imgsz": 64, "patience": 5},
        "label_compute": _compute(),
        "train_compute": _compute(),
    }
    cfg.update(over)
    return cfg


def _reserve(
    experiment, run_id="distill_001", stages=None, status="running", resume=False
):
    record = {
        "id": run_id,
        "name": "m",
        "status": status,
        "created_at": "2026-01-01T00:00:00Z",
        "config": _config(),
        "stages": stages
        or {
            "label": {"status": "pending", "dataset_id": None},
            "train": {"status": "pending", "model_id": None},
        },
        "resume": resume,
    }
    distill_store.write_run(experiment.dir, run_id, record)
    return record


def _write_job_json(run_dir, status, pid=None):
    run_dir.mkdir(parents=True, exist_ok=True)
    envelope = {"schema_version": 1, "status": status, "job": {}, "error": None}
    if pid is not None:
        envelope["pid"] = pid
    (run_dir / "job.json").write_text(json.dumps(envelope), encoding="utf-8")


# --- up-front validation (fail-fast, no models needed) ---------------------- #
def test_distill_requires_a_class(tmp_path):
    proj = Experiment.create("p", tmp_path)
    with pytest.raises(ValueError, match="at least one class"):
        proj.distill("m", classes=[], n_frames=4)


def test_distill_rejects_duplicate_prompts(tmp_path):
    proj = Experiment.create("p", tmp_path)
    classes = [LabelingClass(0, "a", "same"), LabelingClass(1, "b", "same")]
    with pytest.raises(ValueError, match="share a text prompt"):
        proj.distill("m", classes=classes, n_frames=4)


def test_distill_rejects_non_prompt_capable_label_model(tmp_path):
    proj = Experiment.create("p", tmp_path)
    with pytest.raises(ValueError, match="cannot label"):
        proj.distill(
            "m",
            classes=[LabelingClass(0, "mouse", "a mouse")],
            n_frames=4,
            label_model_id="not_a_prompt_model",
        )


# --- reserve + spawn (durable-run glue; validation stubbed, no models) ------ #
def _pass_validation(proj, monkeypatch):
    """Stub the model/trainer/frame gates so ``distill`` reaches reserve+spawn."""
    proj.create_recording("recording_001")
    import detail.storage.recording as rec_store

    monkeypatch.setattr("detail.api.models.prompt_capable_models", lambda: ["sam3"])
    monkeypatch.setattr("detail.api.models.supported_backends", lambda mid: ["cpu"])
    monkeypatch.setattr(
        proj,
        "check_model_access",
        lambda mid: types.SimpleNamespace(ready=True, message="ok"),
    )
    monkeypatch.setitem(TRAINERS, "faketrainer", _FakeTrainer)
    monkeypatch.setattr(
        rec_store,
        "read_recording",
        lambda d: {"name": "recording_001", "video": {"files": ["video/part_001.mp4"]}},
    )
    monkeypatch.setattr(
        rec_store, "load_active_timestamps", lambda d, data, i: list(range(100))
    )


def test_distill_writes_its_record_pending_then_adds_the_run_to_the_queue(
    tmp_path, monkeypatch
):
    proj = Experiment.create("p", tmp_path)
    _pass_validation(proj, monkeypatch)
    added = queue_stand_in.adds_nothing(monkeypatch)
    proj.distill(
        "m",
        classes=[LabelingClass(0, "mouse", "a mouse")],
        n_frames=2,
        source_recording_ids=["recording_001"],
        trainer_id="faketrainer",
    )
    # One entry of kind distill: one step, its two stages as the pieces. The compute
    # here is the CPU, so neither piece wants a GPU.
    [entry] = added
    [step] = entry["steps"]
    assert (entry["kind"], entry["label"], step["kind"]) == (
        "distill",
        "distill",
        "distill",
    )
    assert (step["run_id"], step["run_dir"]) == ("distill_001", "distill/distill_001")
    assert [(p["key"], p["gpus_wanted"]) for p in step["pieces"]] == [
        ("label", 0),
        ("train", 0),
    ]
    assert (step["allowed_gpus"], entry["record_before"]) == ([], None)
    # It reads its source recordings' video, so none can be deleted while it waits.
    assert step["inputs"] == [
        {
            "recording_id": "recording_001",
            "module_id": "recording",
            "run_id": "recording_001",
        }
    ]
    # The launch started nothing: the record waits, and no coordinator has a pid.
    rec = distill_store.read_run(proj.dir, "distill_001")
    assert rec["status"] == "pending"
    assert rec["stages"]["label"]["status"] == "pending"
    assert rec["stages"]["train"]["status"] == "pending"
    assert rec["config"]["classes"][0]["prompt"] == "a mouse"
    assert distill_store.read_coordinator_pid(proj.dir, "distill_001") is None


def test_a_distill_the_queue_refuses_leaves_no_record(tmp_path, monkeypatch):
    proj = Experiment.create("p", tmp_path)
    _pass_validation(proj, monkeypatch)

    def _refused(run_dir, entry, *, code):
        raise QueueRefusedError("an older Detail is still finishing its work")

    monkeypatch.setattr(local, "add_run", _refused)
    with pytest.raises(QueueRefusedError, match="an older Detail"):
        proj.distill(
            "m",
            classes=[LabelingClass(0, "mouse", "a mouse")],
            n_frames=2,
            source_recording_ids=["recording_001"],
            trainer_id="faketrainer",
        )
    assert distill_store.list_runs(proj.dir) == []
    assert not distill_store.run_dir(proj.dir, "distill_001").exists()


# --- orchestrator: fold + phase order + failure + resume -------------------- #
def test_orchestrator_folds_progress_and_advances_phases(tmp_path, monkeypatch):
    proj = Experiment.create("p", tmp_path)
    record = _reserve(proj)
    label_events = [
        LabelingProgressEvent(1, 4, 0, 1, 0.1, 5.0, "labeling frames"),
        LabelingProgressEvent(4, 4, 1, 1, 0.2, 0.0, None),
    ]
    train_events = [
        TrainingProgressEvent(1, 5, {}, 0.1, 4.0, None),
        TrainingProgressEvent(5, 5, {"box_map50": 0.9}, 0.5, 0.0, None),
    ]
    monkeypatch.setattr(
        proj, "_start_label_dataset", lambda **kw: _FakeRun("dataset_001", label_events)
    )
    monkeypatch.setattr(
        proj, "_start_train_model", lambda **kw: _FakeRun("model_001", train_events)
    )

    emitted = []
    DistillOrchestrator(proj, "distill_001", record, emitted.append).run()

    # Phases never interleave: stage_index is non-decreasing (labeling then training).
    assert [e.stage_index for e in emitted] == sorted(e.stage_index for e in emitted)
    messages = [e.message for e in emitted]
    assert "starting labeling" in messages  # forced phase-boundary emit
    assert "starting training" in messages
    assert messages.index("starting labeling") < messages.index("starting training")
    assert len(set(messages)) >= 3  # not frozen on one label
    # a real intermediate fraction with an ETA
    assert any(0.0 < e.overall_fraction < 1.0 and e.eta_s is not None for e in emitted)
    assert emitted[-1].overall_fraction == pytest.approx(1.0)

    rec = distill_store.read_run(proj.dir, "distill_001")
    assert rec["status"] == "complete"
    assert rec["stages"]["label"] == {"status": "complete", "dataset_id": "dataset_001"}
    assert rec["stages"]["train"] == {"status": "complete", "model_id": "model_001"}


def test_orchestrator_fails_the_run_when_a_stage_fails(tmp_path, monkeypatch):
    proj = Experiment.create("p", tmp_path)
    record = _reserve(proj)
    trained = []
    monkeypatch.setattr(
        proj,
        "_start_label_dataset",
        lambda **kw: _FakeRun("dataset_001", [], status="failed", error="boom"),
    )
    monkeypatch.setattr(proj, "_start_train_model", lambda **kw: trained.append(kw))

    DistillOrchestrator(proj, "distill_001", record, lambda _p: None).run()

    rec = distill_store.read_run(proj.dir, "distill_001")
    assert rec["status"] == "failed"
    assert "labeling failed" in rec["error"]
    assert not trained  # training never started


def test_orchestrator_resume_skips_a_complete_dataset(tmp_path, monkeypatch):
    proj = Experiment.create("p", tmp_path)
    record = _reserve(
        proj,
        stages={
            "label": {"status": "complete", "dataset_id": "dataset_007"},
            "train": {"status": "pending", "model_id": None},
        },
        resume=True,
    )

    def _label(**kw):
        raise AssertionError("labeling should be skipped on resume")

    train_calls = []

    def _train(**kw):
        train_calls.append(kw)
        return _FakeRun("model_002", [TrainingProgressEvent(5, 5, {}, 0.1, 0.0, None)])

    monkeypatch.setattr(proj, "_start_label_dataset", _label)
    monkeypatch.setattr(proj, "_start_train_model", _train)

    DistillOrchestrator(proj, "distill_001", record, lambda _p: None).run()

    assert train_calls and train_calls[0]["dataset_id"] == "dataset_007"
    rec = distill_store.read_run(proj.dir, "distill_001")
    assert rec["status"] == "complete"
    assert rec["stages"]["train"]["model_id"] == "model_002"


class _CheckpointTrainer(_FakeTrainer):
    """Finds a checkpoint the way the real trainer does: by its file."""

    def checkpoint_path(self, model_dir):
        last = model_dir / "last.pt"
        return last if last.is_file() else None


@pytest.mark.parametrize("status", ["cancelled", "failed"])
@pytest.mark.parametrize("has_checkpoint", [True, False])
def test_orchestrator_resume_trains_again_when_no_checkpoint_was_saved(
    status, has_checkpoint, tmp_path, monkeypatch
):
    """A training stopped before its first saved epoch leaves nothing to continue from.

    The libraries check stops one there every time: it runs before the first epoch, and
    its message says to start the rest again. Resume read only the model's status and
    handed it to ``resume_training``, which refuses a model with no checkpoint, so the
    distill failed on every Resume.
    """
    monkeypatch.setitem(TRAINERS, "faketrainer", _CheckpointTrainer)
    proj = Experiment.create("p", tmp_path)
    mdir = models_store.model_dir(proj.dir, "model_001")
    mdir.mkdir(parents=True)
    models_store.write_model_yaml(
        mdir, {"id": "model_001", "status": status, "trainer_id": "faketrainer"}
    )
    if has_checkpoint:
        (mdir / "last.pt").write_bytes(b"weights")
    record = _reserve(
        proj,
        stages={
            "label": {"status": "complete", "dataset_id": "dataset_007"},
            "train": {"status": status, "model_id": "model_001"},
        },
        resume=True,
    )
    started = []

    def _run(kind, model_id):
        started.append(kind)
        return _FakeRun(model_id, [TrainingProgressEvent(5, 5, {}, 0.1, 0.0, None)])

    monkeypatch.setattr(
        proj, "_start_train_model", lambda **kw: _run("train", "model_002")
    )
    monkeypatch.setattr(
        proj,
        "_start_resume_training",
        lambda mid, grant, *, code: _run("resume", mid),
    )

    DistillOrchestrator(proj, "distill_001", record, lambda _p: None).run()

    assert started == (["resume"] if has_checkpoint else ["train"])
    rec = distill_store.read_run(proj.dir, "distill_001")
    assert rec["status"] == "complete"
    model_id = "model_001" if has_checkpoint else "model_002"
    assert rec["stages"]["train"] == {"status": "complete", "model_id": model_id}


# --- reconcile on open (SIGKILL backstop) ----------------------------------- #
def test_reconcile_distill_adopts_terminal_stage_status(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "detail.api.experiment.coordinator_alive", lambda _rd, _p: False
    )
    proj = Experiment.create("p", tmp_path)
    _reserve(
        proj,
        stages={
            "label": {"status": "complete", "dataset_id": "dataset_001"},
            "train": {"status": "running", "model_id": "model_001"},
        },
    )
    runs_store.set_coordinator_pid(
        distill_store.run_dir(proj.dir, "distill_001"), 12345
    )
    _write_job_json(proj.dir / "models" / "model_001", "complete")
    proj.reconcile_distill_runs()
    rec = distill_store.read_run(proj.dir, "distill_001")
    assert rec["status"] == "complete"
    assert rec["stages"]["train"]["status"] == "complete"


def test_reconcile_distill_fails_dead_orphan(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "detail.api.experiment.coordinator_alive", lambda _rd, _p: False
    )
    monkeypatch.setattr("detail.api.experiment.worker_alive", lambda _rd: False)
    proj = Experiment.create("p", tmp_path)
    _reserve(
        proj,
        stages={
            "label": {"status": "complete", "dataset_id": "dataset_001"},
            "train": {"status": "running", "model_id": "model_001"},
        },
    )
    runs_store.set_coordinator_pid(
        distill_store.run_dir(proj.dir, "distill_001"), 12345
    )
    _write_job_json(proj.dir / "models" / "model_001", "running", pid=999999)
    proj.reconcile_distill_runs()
    rec = distill_store.read_run(proj.dir, "distill_001")
    assert rec["status"] == "failed"
    assert rec["stages"]["train"]["status"] == "failed"
    assert "interrupted" in rec["stages"]["train"]["error"]


def test_reconcile_distill_leaves_live_coordinator(tmp_path, monkeypatch):
    monkeypatch.setattr("detail.api.experiment.coordinator_alive", lambda _rd, _p: True)
    proj = Experiment.create("p", tmp_path)
    _reserve(
        proj,
        stages={
            "label": {"status": "running", "dataset_id": "dataset_001"},
            "train": {"status": "pending", "model_id": None},
        },
    )
    runs_store.set_coordinator_pid(
        distill_store.run_dir(proj.dir, "distill_001"), 12345
    )
    proj.reconcile_distill_runs()
    rec = distill_store.read_run(proj.dir, "distill_001")
    assert rec["status"] == "running"


# --- resume guards ---------------------------------------------------------- #
def test_resume_distill_refuses_a_running_run(tmp_path, monkeypatch):
    monkeypatch.setattr("detail.api.experiment.coordinator_alive", lambda _rd, _p: True)
    proj = Experiment.create("p", tmp_path)
    _reserve(proj)
    runs_store.set_coordinator_pid(
        distill_store.run_dir(proj.dir, "distill_001"), 12345
    )
    with pytest.raises(ValueError, match="still running"):
        proj.resume_distill("distill_001")


def test_resume_distill_refuses_a_complete_run(tmp_path):
    proj = Experiment.create("p", tmp_path)
    _reserve(
        proj,
        status="complete",
        stages={
            "label": {"status": "complete", "dataset_id": "dataset_001"},
            "train": {"status": "complete", "model_id": "model_001"},
        },
    )
    with pytest.raises(ValueError, match="already complete"):
        proj.resume_distill("distill_001")


def test_delete_distill_missing_raises(tmp_path):
    proj = Experiment.create("p", tmp_path)
    with pytest.raises(FileNotFoundError):
        proj.delete_distill("distill_999")


# --- the ETA is the running stage's, not the weighted bar's ------------------ #
class _Clock:
    """A scripted monotonic clock, so an ETA assertion is exact instead of timing-dependent."""

    def __init__(self):
        self.t = 0.0

    def monotonic(self):
        return self.t

    def sleep(self, seconds):
        """A no-op. **The script owns this clock; a poll must not add to it.**

        This used to do ``self.t += seconds``, with a comment saying it was never called on this
        path. It is called -- just not on a quiet box. `experiment.py`'s poll loops
        (`time.sleep(self._poll)`, three of them) only iterate when a run is not already finished,
        and the fake runs here finish immediately, so on an idle machine the comment was true. Under
        `-n auto` the loops do iterate, each one advancing this clock by a poll interval, and the
        scripted 1238s read as **1281s** -- 43 seconds of invented time (#574).

        That is why both ETA tests flaked at roughly 1 run in 14, and why checking "is sleep called?"
        in isolation said no. The clock is a script: only `_TimedRun.progress` moves it.
        """


class _TimedRun:
    """A fake run whose events advance the clock, the way a real stage's do."""

    def __init__(self, id, steps, clock, status="complete", error=None):
        self.id = id
        self._steps = steps  # (seconds_to_advance, event)
        self._clock = clock
        self.status = status
        self.error = error

    def progress(self):
        for advance, event in self._steps:
            self._clock.t += advance
            yield event

    def wait(self):
        return self


def _distill_at_epoch_14(proj, monkeypatch, *, train_eta):
    """Drive the orchestrator to the reported screenshot: ~370s of labeling, then epoch
    14 of 100 at ~62s per epoch. Returns the emitted events."""
    clock = _Clock()
    monkeypatch.setattr("detail.api.experiment.time", clock)
    record = _reserve(proj)
    label = _TimedRun(
        "dataset_001",
        [(370.0, LabelingProgressEvent(4, 4, 1, 1, 370.0, 0.0, None))],
        clock,
    )
    train = _TimedRun(
        "model_001",
        [(14 * 62.0, TrainingProgressEvent(14, 100, {}, 868.0, train_eta, None))],
        clock,
    )
    monkeypatch.setattr(proj, "_start_label_dataset", lambda **kw: label)
    monkeypatch.setattr(proj, "_start_train_model", lambda **kw: train)
    emitted = []
    DistillOrchestrator(proj, "distill_001", record, emitted.append).run()
    return emitted


def test_training_eta_tracks_the_real_remaining_time(tmp_path, monkeypatch):
    """The reported bug, with its own numbers.

    At epoch 14/100 with ~62s epochs, ~86 epochs (~89 min) remain. The fold used to feed
    the *nominal* stage weights into a time extrapolation — bar 0.45 + 0.55·0.14 = 0.527,
    ETA = 1238·(1−0.527)/0.527 ≈ 1111s — far short of the time actually left.
    """
    proj = Experiment.create("p", tmp_path)
    # The trainer computes an exact per-epoch estimate; the fold used to discard it.
    emitted = _distill_at_epoch_14(proj, monkeypatch, train_eta=5332.0)
    at_epoch = [e for e in emitted if e.phase == "training" and e.inner_fraction > 0]
    assert at_epoch, "no training progress was emitted"
    eta = at_epoch[-1].eta_s

    assert eta == pytest.approx(86 * 62.0, rel=0.02)  # ~89 min, the truth
    assert eta > 4000  # and emphatically not the old ~1111s (~18m31s)
    # The whole-run clock is still reported as elapsed — it is the ETA that must not use it.
    assert at_epoch[-1].elapsed_s == pytest.approx(1238.0)


def test_training_eta_falls_back_to_the_stage_clock_not_the_run_clock(
    tmp_path, monkeypatch
):
    """A runner that supplies no eta_s still must not be timed against the whole run.

    Same instant as above, so the two estimates are directly comparable: over the stage's
    own clock 868·(1−0.14)/0.14 ≈ 5332s (right); over the run clock with the weighted
    fraction 1238·(1−0.527)/0.527 ≈ 1111s (the bug).
    """
    proj = Experiment.create("p", tmp_path)
    emitted = _distill_at_epoch_14(proj, monkeypatch, train_eta=None)
    at_epoch = [e for e in emitted if e.phase == "training" and e.inner_fraction > 0]
    eta = at_epoch[-1].eta_s

    # **Which clock**, asserted as a comparison rather than a tolerance. That is the whole claim,
    # and the two candidates are 4.8x apart, so this can never be a close call:
    over_stage_clock = 868 * (1 - 0.14) / 0.14  # ~5332s, right
    over_run_clock = 1238 * (1 - 0.527) / 0.527  # ~1111s, the bug
    assert abs(eta - over_stage_clock) < abs(eta - over_run_clock), (
        f"eta {eta:.0f}s is nearer the run clock ({over_run_clock:.0f}s) than the stage clock "
        f"({over_stage_clock:.0f}s) — the fold is timing against the whole run again"
    )

    # And a sanity bound. A tight tolerance here was flaky under `-n auto` (#574), for a
    # cause not resolved: the sibling test above pins `elapsed_s` exactly and does not flake,
    # so the clock itself is faithful. An ETA is an estimate; the comparison above is what
    # this test asserts.
    assert eta == pytest.approx(over_stage_clock, rel=0.01)
    assert eta > 4000


def test_the_bar_still_uses_the_stage_weights(tmp_path, monkeypatch):
    """The weighted fold is deliberately kept for the *bar* — only the ETA stopped using
    it. Pinned so a later reader doesn't 'fix' the fraction to match the ETA."""
    proj = Experiment.create("p", tmp_path)
    emitted = _distill_at_epoch_14(proj, monkeypatch, train_eta=5332.0)
    at_epoch = [e for e in emitted if e.phase == "training" and e.inner_fraction > 0]
    assert at_epoch[-1].overall_fraction == pytest.approx(0.45 + 0.55 * 0.14)
    assert at_epoch[-1].inner_fraction == pytest.approx(0.14)


def test_a_resumed_distill_keeps_its_prior_elapsed(tmp_path, monkeypatch):
    """The bar keeps the prior attempt's progress on resume, so the clock has to keep its
    elapsed too — otherwise elapsed and the bar describe different runs (the distill twin of
    ProcessingProgress.recordings_at_start)."""
    proj = Experiment.create("p", tmp_path)
    record = _reserve(proj)
    record["resume"] = True
    distill_store.write_progress(
        proj.dir,
        record["id"],
        {
            "phase": "training",
            "stage_index": 1,
            "stage_count": 2,
            "inner_fraction": 0.4,
            "overall_fraction": 0.67,
            "elapsed_s": 3600.0,  # an hour already spent
            "eta_s": None,
            "message": "epoch 40/100",
        },
    )

    clock = _Clock()
    monkeypatch.setattr("detail.api.experiment.time", clock)
    orchestrator = DistillOrchestrator(proj, record["id"], record, lambda e: None)

    # the clock is seeded back by the prior elapsed, so "now" is already an hour in
    assert orchestrator._start == pytest.approx(-3600.0)


def test_a_fresh_distill_starts_its_clock_at_zero(tmp_path, monkeypatch):
    proj = Experiment.create("p", tmp_path)
    record = _reserve(proj)
    clock = _Clock()
    monkeypatch.setattr("detail.api.experiment.time", clock)
    orchestrator = DistillOrchestrator(proj, record["id"], record, lambda e: None)
    assert orchestrator._start == pytest.approx(0.0)  # the identity for a fresh run


def test_distill_with_no_recordings_named_samples_those_with_video(
    tmp_path, monkeypatch
):
    """#35 finding 5, the Distill twin of `label_dataset`'s: "none = all" means every recording
    with video, so a metadata-only recording no longer refuses the whole distill."""
    from pathlib import Path

    import detail.storage.recording as rec_store

    proj = Experiment.create("p", tmp_path)
    proj.create_recording("recording_002")  # metadata only
    _pass_validation(proj, monkeypatch)  # recording_001, with video
    monkeypatch.setattr(
        rec_store,
        "read_recording",
        lambda d: {
            "name": Path(d).name,
            "video": {
                "files": (
                    ["video/part_001.mp4"] if Path(d).name == "recording_001" else []
                )
            },
        },
    )
    queue_stand_in.adds_nothing(monkeypatch)
    proj.distill(
        "m",
        classes=[LabelingClass(0, "mouse", "a mouse")],
        n_frames=2,
        trainer_id="faketrainer",
    )
    rec = distill_store.read_run(proj.dir, "distill_001")
    assert rec["config"]["source_recording_ids"] == ["recording_001"]


# --- §12 *Negative prompt* -------------------------------------------------- #
def test_a_distill_records_its_negative_prompt_and_labels_with_it(
    tmp_path, monkeypatch
):
    """The prompt is recorded on the run and reaches the label stage, which adds the class."""
    proj = Experiment.create("p", tmp_path)
    _pass_validation(proj, monkeypatch)
    queue_stand_in.adds_nothing(monkeypatch)
    proj.distill(
        "m",
        classes=[LabelingClass(0, "mouse", "a mouse")],
        n_frames=2,
        source_recording_ids=["recording_001"],
        trainer_id="faketrainer",
        negative_prompt=" cable ",
    )
    record = distill_store.read_run(proj.dir, "distill_001")
    assert record["config"]["labeling"]["negative_prompt"] == "cable"
    # The user's classes stay as typed: the label stage adds the negative one.
    assert [c["name"] for c in record["config"]["classes"]] == ["mouse"]

    labelled = {}
    monkeypatch.setattr(
        proj,
        "_start_label_dataset",
        lambda **kw: labelled.update(kw) or _FakeRun("dataset_001", [], "failed"),
    )
    DistillOrchestrator(proj, "distill_001", record, lambda _p: None).run()
    assert labelled["negative_prompt"] == "cable"


def test_a_distill_recorded_before_the_field_labels_without_one(tmp_path, monkeypatch):
    proj = Experiment.create("p", tmp_path)
    record = _reserve(proj)  # its labeling block has no "negative_prompt"
    assert "negative_prompt" not in record["config"]["labeling"]
    labelled = {}
    monkeypatch.setattr(
        proj,
        "_start_label_dataset",
        lambda **kw: labelled.update(kw) or _FakeRun("dataset_001", [], "failed"),
    )
    DistillOrchestrator(proj, "distill_001", record, lambda _p: None).run()
    assert labelled["negative_prompt"] is None


def test_a_negative_prompt_that_is_a_class_is_refused_before_the_run_exists(
    tmp_path,
):
    proj = Experiment.create("p", tmp_path)
    classes = [LabelingClass(0, "mouse", "a mouse"), LabelingClass(1, "cable", "wire")]
    with pytest.raises(ValueError, match="negative prompt 'cable' is also class"):
        proj.distill("m", classes=classes, n_frames=4, negative_prompt="cable")
    assert not distill_store.list_runs(proj.dir)


def test_label_dataset_adds_the_negative_class_to_the_job(tmp_path, monkeypatch):
    proj = Experiment.create("p", tmp_path)
    _pass_validation(proj, monkeypatch)
    submitted = []
    monkeypatch.setattr(
        "detail.api.experiment.LocalExecutor.submit",
        lambda self, job, code, entry: submitted.append(job),
    )
    proj.label_dataset(
        "d",
        [LabelingClass(0, "mouse", "a mouse")],
        n_frames=2,
        source_recording_ids=["recording_001"],
        negative_prompt="cable",
    )
    (job,) = submitted
    assert [(c.class_id, c.name, c.prompt) for c in job.classes] == [
        (0, "mouse", "a mouse"),
        (1, "cable", "cable"),
    ]
    assert job.negative_classes == ["cable"]


# --- the GPUs a distill's one step may use (§6 *Handing out GPUs*) ------------ #
# The class: one stage's GPUs named, and the launch refused. A distill has two
# computes and its step in the queue has one list for both. "Any free GPU" names no
# number, so it never differs from the numbers the other stage names: since it became
# what a stage left out means, a refusal there refused `--label-device 0` alone.
def _cuda(numbers=None, *, any_free_gpu=False) -> ComputeTarget:
    return ComputeTarget("cuda", numbers, None, None, any_free_gpu=any_free_gpu)


_ANY = _cuda(any_free_gpu=True)
_CPU = ComputeTarget.cpu()


@pytest.mark.parametrize(
    "labeling, training, allowed",
    [
        (_ANY, _ANY, "any"),
        (_cuda([0]), _ANY, [0]),  # --label-device 0, the training device left out
        (_ANY, _cuda([1, 2]), [1, 2]),  # --train-device 1,2 alone
        (_cuda([0, 1]), _cuda([0, 1]), [0, 1]),
        (_cuda(None), _ANY, [0]),  # an old record names no GPU: GPU 0
        (_cuda(None), _cuda([0]), [0]),
        (_CPU, _cuda([1]), [1]),  # labeling needs no GPU: the training's
        (_ANY, _CPU, "any"),
        (_CPU, _CPU, []),
        (None, None, []),
    ],
)
def test_a_distills_step_may_use_the_gpus_its_two_computes_name(
    labeling, training, allowed, monkeypatch
):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert distill_allowed_gpus(labeling, training) == allowed


@pytest.mark.parametrize(
    "labeling, training, named",
    [
        (_cuda([0]), _cuda([1]), "labeling GPU 0, training GPU 1"),
        (_cuda([0, 1]), _cuda([0]), "labeling GPU 0, 1, training GPU 0"),
        # A record made before the queue names no GPU, which is GPU 0.
        (_cuda(None), _cuda([1]), "labeling GPU 0, training GPU 1"),
    ],
)
def test_a_distill_whose_computes_name_different_gpu_numbers_is_refused(
    labeling, training, named, monkeypatch
):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    with pytest.raises(ValueError) as refused:
        distill_allowed_gpus(labeling, training)
    assert str(refused.value) == (
        "A distill's labeling and its training use the same GPUs, and these differ: "
        f"{named}. Choose the same for both."
    )


def test_a_cuda_visible_devices_the_user_set_still_limits_a_distill(
    monkeypatch, tmp_path
):
    """The limit is read through ``gpus.allowed_gpus``: any free GPU is then the GPUs
    the variable names, and a named GPU it hides is refused, also when the other stage
    says any."""
    gpu_readings.use(
        monkeypatch, tmp_path, *(gpu_readings.gpu(number) for number in range(3))
    )
    monkeypatch.delenv("DETAIL_GPUS", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,0")
    assert distill_allowed_gpus(_ANY, _ANY) == [2, 0]
    assert distill_allowed_gpus(_cuda([0]), _ANY) == [0]
    assert distill_allowed_gpus(_ANY, _cuda([2])) == [2]
    assert distill_allowed_gpus(_CPU, _ANY) == [2, 0]
    with pytest.raises(ValueError) as refused:
        distill_allowed_gpus(_ANY, _cuda([1]))
    assert str(refused.value) == (
        "GPU 1 is hidden from Detail by CUDA_VISIBLE_DEVICES (2,0). Choose one of "
        "GPU 0, 2, or start Detail without that variable."
    )
    with pytest.raises(
        ValueError, match="these differ: labeling GPU 2, training GPU 0"
    ):
        distill_allowed_gpus(_cuda([2]), _cuda([0]))


# --- a resume counts only the stages that still have to run ------------------- #
# The class: a rule about a run's two stages, asked of a stage that is done. A distill
# made before the queue could label on one GPU and train on another. Its step in the
# queue has one list of GPUs, so two that differ are refused at a launch. A resume
# whose labeling is complete runs the training alone: asked about both, it could never
# be resumed, whatever the user chose.
def _resumed_step(
    experiment, monkeypatch, *, labeling, training, stages, keypoints=False
) -> dict:
    """Resume a failed distill whose record names those two computes, with its stages
    as given, and return the one step of the entry the resume adds. A keypoint
    distill's labeling compute is its teacher's."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    record = _reserve(experiment, status="failed", stages=stages)
    record["config"].update(
        label_compute=labeling.to_dict(), train_compute=training.to_dict()
    )
    if keypoints:
        record["kind"] = "keypoints"
        record["config"]["teacher"] = {"kind": "model", "compute": labeling.to_dict()}
    distill_store.write_run(experiment.dir, "distill_001", record)
    added = queue_stand_in.adds_nothing(monkeypatch)
    experiment.resume_distill("distill_001")
    [entry] = added
    [step] = entry["steps"]
    return step


_LABELED = {"status": "complete", "dataset_id": "dataset_001"}


@pytest.mark.parametrize(
    "labeling, training, allowed",
    [
        (_cuda([0]), _cuda([1]), [1]),  # --label-device 0 --train-device 1, before
        (_cuda([0, 1]), _cuda([2]), [2]),
        (_cuda([0]), _ANY, "any"),  # not held to the GPU the labeling ran on
        (_cuda(None), _cuda([1]), [1]),  # an old record names no GPU for labeling
    ],
)
def test_a_distill_whose_labeling_is_done_resumes_on_the_training_compute_alone(
    tmp_path, monkeypatch, labeling, training, allowed
):
    experiment = Experiment.create("p", tmp_path)
    step = _resumed_step(
        experiment,
        monkeypatch,
        labeling=labeling,
        training=training,
        stages={
            "label": dict(_LABELED),
            "train": {"status": "failed", "model_id": "model_001"},
        },
    )
    assert step["allowed_gpus"] == allowed
    assert [(piece["key"], piece["gpus_wanted"]) for piece in step["pieces"]] == [
        ("train", 1)
    ]
    assert distill_store.read_run(experiment.dir, "distill_001")["status"] == "pending"


def test_a_distill_with_nothing_left_to_train_resumes_on_no_gpu(tmp_path, monkeypatch):
    """A keypoint distill that failed at its register stage has no job left to start:
    neither compute counts, and two that differ refuse nothing."""
    experiment = Experiment.create("p", tmp_path)
    step = _resumed_step(
        experiment,
        monkeypatch,
        labeling=_cuda([0]),
        training=_cuda([1]),
        stages={
            "label": dict(_LABELED),
            "train": {"status": "complete", "model_id": "model_001"},
            "register": {"status": "failed"},
        },
        keypoints=True,
    )
    assert step["allowed_gpus"] == []
    assert [(piece["key"], piece["gpus_wanted"]) for piece in step["pieces"]] == [
        ("train", 0)
    ]


@pytest.mark.parametrize(
    "label_stage",
    [
        {"status": "failed", "dataset_id": "dataset_001"},
        {"status": "pending", "dataset_id": None},
        {"status": "complete", "dataset_id": None},  # complete, and names no dataset
    ],
)
def test_a_distill_whose_labeling_still_has_to_run_is_refused_for_two_gpu_numbers(
    tmp_path, monkeypatch, label_stage
):
    experiment = Experiment.create("p", tmp_path)
    with pytest.raises(ValueError) as refused:
        _resumed_step(
            experiment,
            monkeypatch,
            labeling=_cuda([0]),
            training=_cuda([1]),
            stages={
                "label": label_stage,
                "train": {"status": "pending", "model_id": None},
            },
        )
    assert str(refused.value) == (
        "A distill's labeling and its training use the same GPUs, and these differ: "
        "labeling GPU 0, training GPU 1. Choose the same for both."
    )
    # Refused with its check: nothing was written, and nothing was added.
    assert distill_store.read_run(experiment.dir, "distill_001")["status"] == "failed"
