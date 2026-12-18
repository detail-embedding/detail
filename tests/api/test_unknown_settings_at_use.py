"""A run a newer Detail made is listed and read; its settings are refused where used.

A stored run whose settings hold one this Detail does not know is still a run: it is
listed, its status is read, its outputs open. What may not happen is *using* those
settings, since the config model would drop the unknown one and the run would start
again with the older default: "Start from" offers the run greyed, naming the setting; a
retry refuses, naming it; and a training resume refuses a stored job with a key its
reader does not know (``DESIGN_PLAN.md`` §2 *Closed and open parts*). The registry-wide
guard is ``tests/core/test_unknown_settings.py``; this file is the three uses.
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


def test_start_from_offers_it_greyed_naming_the_setting(experiment):
    runs = {
        run["id"]: run for run in start_from.processing_runs_for(experiment, "tracking")
    }
    assert start_from.settings_refusal(runs["run_001"]) == ""
    assert start_from.settings_refusal(runs["run_002"]) == (
        "made by a newer Detail: unknown setting 'config.reid_window_s'"
    )
    label, settings = start_from._run_item("tracking", runs["run_001"])
    assert settings == KNOWN
    label, settings = start_from._run_item("tracking", runs["run_002"])
    assert settings is None, "a form would be seeded without the unknown setting"
    assert (
        label.startswith("run_002")
        and "unknown setting 'config.reid_window_s'" in label
    )


def test_a_retry_refuses_it_naming_the_setting(experiment):
    with pytest.raises(NewerFormatError) as refused:
        experiment.retry_run("run_002")
    assert str(refused.value) == (
        "This run was made by a newer Detail. Update Detail to open it."
    )
    assert refused.value.detail == (
        "runs/run_002/run.yaml: unknown setting 'config.reid_window_s'"
    )
    assert runs_store.read_run(experiment.dir, "run_002")["status"] == "failed"
    # the same run without the setting gets past this check, to the real validation
    with pytest.raises(ValueError) as other:
        experiment.retry_run("run_001")
    assert not isinstance(other.value, NewerFormatError)


def test_a_training_resume_refuses_a_job_with_an_unknown_key(experiment):
    mdir = models_store.model_dir(experiment.dir, "model_001")
    (mdir / "run" / "weights").mkdir(parents=True)
    (mdir / "run" / "weights" / "last.pt").write_bytes(b"prior")
    models_store.write_model_yaml(
        mdir, {"id": "model_001", "status": "failed", "trainer_id": "ultralytics_yolo"}
    )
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
    with pytest.raises(NewerFormatError) as refused:
        experiment.resume_training("model_001")
    assert refused.value.detail == "TrainingJob: unknown setting 'freeze_layers'"
