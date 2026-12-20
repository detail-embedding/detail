"""A run holding a setting this Detail does not know is listed, read and used.

A stored run whose settings hold a key this Detail has no field for is still a run: it
is listed, its status is read, its outputs open, "Start from" offers it, a retry reaches
the same validation as any other run, and a stored job holding such a key is read
(``DESIGN_PLAN.md`` §2 *Members this Detail does not know*). The format's number is what
refuses a file; a change an older Detail would misread raises it. The registry-wide
guard is ``tests/core/test_unknown_settings.py``; this file is the three uses.

These once asserted the opposite: each use refused, naming the setting. That refusal
came from hand-kept lists, and a gap in a list refused real experiments.
"""

from __future__ import annotations

import json

import pytest

from detail.api.experiment import Experiment
from detail.core.dataclasses import ComputeTarget
from detail.core.dataclasses import TrainingJob
from detail.core.errors import NewerFormatError
from detail.executor import rundir
from detail.gui import start_from
from detail.storage import models as models_store
from detail.storage import runs as runs_store

KNOWN = {"detection_run_id": "det_01", "tracker_id": "anchor_tracker"}


def _run(experiment, run_id: str, config: dict) -> None:
    runs_store.write_run(
        experiment.dir,
        run_id,
        {
            "id": run_id,
            "module_id": "tracking",
            "recording_ids": ["recording_001"],
            "config": config,
            "per_recording": {"recording_001": {"run_id": None, "status": "failed"}},
            "status": "failed",
            "created_at": "2026-01-01T00:00:00Z",
        },
    )


@pytest.fixture
def experiment(tmp_path):
    """One run as this Detail stores it, and one holding a setting it does not know."""
    made = Experiment.create("proj", tmp_path)
    made.create_recording("recording_001")
    _run(made, "run_001", dict(KNOWN))
    _run(made, "run_002", {**KNOWN, "reid_window_s": 4.0})
    return made


def test_a_run_with_an_unknown_setting_is_listed_and_its_status_read(experiment):
    listed = {run["id"]: run for run in experiment.processing_runs}
    assert sorted(listed) == ["run_001", "run_002"]
    assert listed["run_002"]["status"] == "failed"
    assert listed["run_002"]["config"]["reid_window_s"] == 4.0  # read, not dropped
    assert runs_store.read_run(experiment.dir, "run_002")["module_id"] == "tracking"


def test_start_from_offers_it_with_its_settings(experiment):
    runs = {
        run["id"]: run for run in start_from.processing_runs_for(experiment, "tracking")
    }
    _label, settings = start_from._run_item("tracking", runs["run_001"])
    assert settings == KNOWN
    label, settings = start_from._run_item("tracking", runs["run_002"])
    assert settings == {**KNOWN, "reid_window_s": 4.0}
    assert label.startswith("run_002") and "newer" not in label


def test_a_retry_reaches_the_same_validation_as_any_run(experiment):
    refusals = {}
    for run_id in ("run_001", "run_002"):
        with pytest.raises(ValueError) as refused:
            experiment.retry_run(run_id)
        assert not isinstance(refused.value, NewerFormatError)
        refusals[run_id] = str(refused.value).replace(run_id, "<run>")
        assert runs_store.read_run(experiment.dir, run_id)["status"] == "failed"
    # Both stop where a fresh launch would: the fixture's detection run does not exist.
    assert "det_01" in refusals["run_001"]
    assert refusals["run_002"] == refusals["run_001"]


def test_a_stored_job_with_an_unknown_key_is_read(experiment):
    mdir = models_store.model_dir(experiment.dir, "model_001")
    mdir.mkdir(parents=True)
    job = TrainingJob(
        job_id="model_001",
        model_id="model_001",
        dataset_id="dataset_001",
        trainer_id="ultralytics_yolo",
        base_model="yolo11s-seg.pt",
        hyperparams={"epochs": 2},
        compute=ComputeTarget("cpu", None, None, None),
        created_at="2026-07-10T00:00:00Z",
    )
    rundir.init_run_dir(mdir, job)
    path = mdir / rundir.JOB_FILENAME
    envelope = json.loads(path.read_text(encoding="utf-8-sig"))
    envelope["job"]["freeze_layers"] = 10  # what a newer Detail's trainer stored
    path.write_text(json.dumps(envelope), encoding="utf-8")
    assert rundir.read_job(mdir) == job
