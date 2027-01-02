"""Tests for experiment-level processing-run records (§15)."""

import pytest

from detail.storage import experiment as experiment_store
from detail.storage import runs as runs_store


def test_next_run_id_monotonic(tmp_path):
    proj = experiment_store.create_experiment(tmp_path, "proj")
    assert runs_store.next_run_id(proj) == "run_001"
    runs_store.write_run(proj, "run_001", {"id": "run_001", "status": "complete"})
    assert runs_store.next_run_id(proj) == "run_002"


def test_write_run_forces_schema_version_first(tmp_path):
    proj = experiment_store.create_experiment(tmp_path, "proj")
    runs_store.write_run(
        proj, "run_001", {"id": "run_001", "module_id": "downsampling", "status": "x"}
    )
    rec = runs_store.read_run(proj, "run_001")
    assert rec["schema_version"] == 1
    assert rec["module_id"] == "downsampling"


def test_discover_and_list_runs_sorted(tmp_path):
    proj = experiment_store.create_experiment(tmp_path, "proj")
    assert runs_store.discover_runs(proj) == []
    runs_store.write_run(proj, "run_002", {"id": "run_002", "status": "complete"})
    runs_store.write_run(proj, "run_001", {"id": "run_001", "status": "complete"})
    assert runs_store.discover_runs(proj) == ["run_001", "run_002"]
    assert [r["id"] for r in runs_store.list_runs(proj)] == ["run_001", "run_002"]


def test_read_run_missing_raises(tmp_path):
    proj = experiment_store.create_experiment(tmp_path, "proj")
    with pytest.raises(FileNotFoundError):
        runs_store.read_run(proj, "run_999")


def test_a_run_queued_again_drops_the_pid_of_its_earlier_coordinator(tmp_path):
    """A waiting run has no process: it must not carry the pid of an attempt that is
    gone, or reconcile reads it as a coordinator that died (#285)."""
    proj = experiment_store.create_experiment(tmp_path, "proj")
    runs_store.write_run(proj, "run_001", {"id": "run_001", "status": "failed"})
    assert runs_store.read_coordinator_pid(proj, "run_001") is None
    runs_store.set_coordinator_pid(runs_store.run_dir(proj, "run_001"), 4321)
    assert runs_store.read_coordinator_pid(proj, "run_001") == 4321
    runs_store.clear_coordinator_pid(proj, "run_001")
    assert runs_store.read_coordinator_pid(proj, "run_001") is None
    assert not (runs_store.run_dir(proj, "run_001") / "coordinator.pid").exists()
    # Idempotent, and it makes no folder for a run that has none.
    runs_store.clear_coordinator_pid(proj, "run_001")
    runs_store.clear_coordinator_pid(proj, "run_009")
    assert not runs_store.run_dir(proj, "run_009").exists()
    assert runs_store.read_run(proj, "run_001")["status"] == "failed"
