import pytest

from detail.core.dataclasses import (
    ComputeTarget,
    DetectionJob,
    DetectionProgressEvent,
    JobStatus,
    Prompt,
    PromptTarget,
    TextCue,
)
from detail.executor import rundir


def _detection_job(job_id="det_01"):
    return DetectionJob(
        job_id=job_id,
        recording_id="recording_001",
        model_id="sam3",
        prompt=Prompt(targets=[PromptTarget("mouse", TextCue("mouse"))]),
        conf_threshold=0.5,
        compute=ComputeTarget("cpu", None, None, None),
        created_at="2026-01-01T00:00:00Z",
    )


def test_envelope_round_trip(tmp_path):
    job = _detection_job()
    rundir.init_run_dir(tmp_path, job)
    assert rundir.read_status(tmp_path) == JobStatus.PENDING
    assert rundir.read_job(tmp_path) == job
    assert rundir.read_progress(tmp_path) is None
    assert rundir.read_envelope(tmp_path)["schema_version"] == 1


def test_set_status_and_error(tmp_path):
    rundir.init_run_dir(tmp_path, _detection_job())
    rundir.set_status(tmp_path, JobStatus.FAILED, error="oops")
    env = rundir.read_envelope(tmp_path)
    assert env["status"] == "failed"
    assert env["error"] == "oops"


def test_a_job_queued_again_drops_the_pid_of_its_earlier_worker(tmp_path):
    """A job that waits in the queue has no process. Only the pid goes: the status, the
    error and what the runner kept in the envelope stay (#285)."""
    rundir.init_run_dir(tmp_path, _detection_job())
    rundir.set_pid(tmp_path, 4321)
    rundir.set_status(tmp_path, JobStatus.CANCELLED, error="cancelled by user")
    rundir.update_payload(tmp_path, parts=[{"id": "part_001"}])
    before = rundir.read_envelope(tmp_path)

    rundir.clear_pid(tmp_path)

    assert rundir.read_pid(tmp_path) is None
    assert rundir.read_envelope(tmp_path) == {
        key: value for key, value in before.items() if key != "pid"
    }
    rundir.clear_pid(tmp_path)  # idempotent
    assert "pid" not in rundir.read_envelope(tmp_path)


def test_the_folder_a_run_again_was_started_on_is_kept_beside_what_is_there(tmp_path):
    """The new run of a job a restart cut off names the folder its worker was started
    on (``worker._run_again``), as it was given: a path from the experiment's folder.
    Every other member stays, and a later write keeps it."""
    rundir.init_run_dir(tmp_path, _detection_job())
    assert rundir.read_started_on(tmp_path) is None  # no other run names one
    before = rundir.read_envelope(tmp_path)

    rundir.set_started_on(tmp_path, "analysis/an_01")

    assert rundir.read_started_on(tmp_path) == "analysis/an_01"
    assert rundir.read_envelope(tmp_path) == {**before, "started_on": "analysis/an_01"}
    rundir.set_pid(tmp_path, 4321)
    rundir.set_status(tmp_path, JobStatus.RUNNING)
    assert rundir.read_started_on(tmp_path) == "analysis/an_01"


def test_set_and_read_progress(tmp_path):
    rundir.init_run_dir(tmp_path, _detection_job())
    rundir.set_progress(tmp_path, DetectionProgressEvent(1, 2, 3, 4, 5.0, None))
    event = rundir.read_progress(tmp_path)
    assert isinstance(event, DetectionProgressEvent)
    assert event.parts_done == 1
    assert event.eta_s is None


def test_read_envelope_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        rundir.read_envelope(tmp_path)


def test_cancel_flag(tmp_path):
    assert not rundir.cancel_requested(tmp_path)
    rundir.request_cancel(tmp_path)
    assert rundir.cancel_requested(tmp_path)


def test_atomic_write_leaves_no_tmp(tmp_path):
    rundir.init_run_dir(tmp_path, _detection_job())
    rundir.set_status(tmp_path, JobStatus.RUNNING)
    assert (tmp_path / "job.json").exists()
    # The doorway's temp is `job.json.<pid>.<hex>.tmp`; `job.json.tmp` was never written.
    assert not list(tmp_path.glob("*.tmp"))


# --- worker.log: the spawned process's own output (#279) --------------------- #
def test_open_log_appends_so_a_reused_run_dir_keeps_the_failed_attempt(tmp_path):
    """A run dir is reused across attempts, so the log must append, never truncate.

    ``resume_training`` re-submits into the same ``models/<id>/``. Truncating on the
    resume would destroy the log of the attempt that *failed* — which is the only one
    anyone opens the file to read. The header line is what keeps two attempts apart.
    """
    with rundir.open_log(tmp_path) as handle:
        handle.write(b"first attempt output\n")
    with rundir.open_log(tmp_path) as handle:
        handle.write(b"second attempt output\n")

    text = rundir.log_path(tmp_path).read_text(encoding="utf-8-sig")
    assert "first attempt output" in text  # the failed attempt survived the resume
    assert "second attempt output" in text
    assert text.count("attempt started") == 2  # each attempt is delimited


def test_open_log_keeps_the_coordinator_separate_from_the_worker(tmp_path):
    """A durable run has both a coordinator and workers; their output must not interleave
    into one unreadable file."""
    with rundir.open_log(tmp_path, rundir.COORDINATOR_LOG_FILENAME) as handle:
        handle.write(b"coordinator says\n")
    with rundir.open_log(tmp_path) as handle:
        handle.write(b"worker says\n")

    assert "coordinator says" in rundir.log_path(
        tmp_path, rundir.COORDINATOR_LOG_FILENAME
    ).read_text(encoding="utf-8-sig")
    worker_log = rundir.log_path(tmp_path).read_text(encoding="utf-8-sig")
    assert "worker says" in worker_log
    assert "coordinator says" not in worker_log
