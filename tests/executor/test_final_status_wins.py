"""A job's own outcome is what its record says, whatever happens to the worker around it.

**The class.** *Work that finished is recorded as something else, because the outcome was
written after a step that can end the process, or was written over by a process that decided
from an older look.* Two shapes:

- **Written too late.** ``run_job`` described the computer (``run_facts.record``) before it
  wrote the status. On Windows that step asks the system through CPython's ``_wmi``, whose
  helper thread can crash the process (0xC0000005, python/cpython#163380). No Python handler
  runs, so a completed job stayed ``running`` and its follower then recorded ``failed: worker
  exited without completing``. The status is now written first, for every outcome.
- **Written over.** Every process that settles another's job reads an active status, finds the
  worker gone and writes ``failed``. A worker that finished between the two was overwritten.
  They all go through ``rundir.settle`` now, or read again once the worker is gone.

**How it hid.** Both need a moment nobody waits for: the crash was seen in three or four of
about 1,200 processes, and only with 160 at once.

Status first has a cost of its own, covered here too: for a moment a job reads as finished while
its worker still writes ``machine.yaml``. A cancel must not kill it there, and a new attempt in
the same folder must not have its files replaced.
"""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

import detail.api.experiment as experiment_mod
from detail.api._runner_modules import PIPELINE_RUNNERS
from detail.api.experiment import Experiment
from detail.core import hostinfo
from detail.core.dataclasses import JobStatus
from detail.executor import local as local_mod
from detail.executor import rundir
from detail.executor.local import LocalExecutor
from detail.executor.runners import PROCESSING_MODULES
from detail.executor.runners import import_runner_modules
from detail.executor.worker import run_job
from detail.storage import analysis_runs as analysis_store
from detail.storage import distill_runs as distill_store
from detail.storage import models as models_store
from detail.storage import recording as recording_store
from detail.storage import run_facts
from detail.storage import runs as runs_store
from tests import code_stand_in
from tests.executor.test_local import _detection_job
from tests.executor.test_local import _init
from tests.executor.test_local import _registered
from tests.executor.test_local import _runner_module

import_runner_modules(PIPELINE_RUNNERS)


# --- the status is written first ------------------------------------------- #
def _completes(job, run_dir, progress_cb, stop_event):
    pass


def _raises(job, run_dir, progress_cb, stop_event):
    raise RuntimeError("boom")


def _interrupted(job, run_dir, progress_cb, stop_event):
    raise KeyboardInterrupt


def _cancelled(job, run_dir, progress_cb, stop_event):
    rundir.request_cancel(run_dir)


def _stopped_and_kept(job, run_dir, progress_cb, stop_event):
    rundir.request_stop(run_dir)


@pytest.mark.parametrize(
    ("runner", "outcome"),
    [
        (_completes, "complete"),
        (_raises, "failed"),
        (_interrupted, "cancelled"),
        (_cancelled, "partial"),
        (_stopped_and_kept, "complete"),
    ],
)
def test_every_outcome_is_recorded_before_the_computer_is_described(
    tmp_path, monkeypatch, runner, outcome
):
    run_dir = _init(tmp_path)
    seen = []
    real = hostinfo.collect

    def collect(**kwargs):
        seen.append(rundir.read_status(run_dir).value)
        return real(**kwargs)

    monkeypatch.setattr(hostinfo, "collect", collect)
    with _registered(runner):
        assert run_job(run_dir).value == outcome

    assert seen == [outcome]
    assert run_facts.read_machine(run_dir) is not None
    assert run_facts.read_resources(run_dir) is not None


def test_a_worker_that_crashes_after_its_job_leaves_it_complete(tmp_path, monkeypatch):
    """The crash as it happens: a real worker whose process ends, with Windows' code for an
    access violation, inside the call that describes the computer."""
    # As a signed number: `os._exit` takes a C int, and 0xC0000005 itself is an ordinary
    # OverflowError that never ends the worker.
    code = 0xC0000005 - 2**32 if os.name == "nt" else 139
    body = (
        "import os\n"
        "from detail.core import hostinfo\n"
        f"hostinfo.collect = lambda **k: os._exit({code})"
    )
    with _runner_module(tmp_path, monkeypatch, "dummy_crash_at_end", body):
        ex = LocalExecutor(
            tmp_path, runner_modules=("dummy_crash_at_end",), poll_interval=0.02
        )
        job_id = ex.submit(_detection_job(), code=code_stand_in.session_copy())
        list(ex.stream_progress(job_id))
        assert ex._procs[job_id].wait(timeout=30) in (code, 0xC0000005)
        assert ex.status(job_id) == JobStatus.COMPLETE
    run_dir = tmp_path / "runs" / job_id
    assert rundir.read_envelope(run_dir)["error"] is None
    assert run_facts.read_machine(run_dir) is None  # it did die there


def test_a_newer_attempt_in_the_folder_keeps_its_own_files(tmp_path, monkeypatch):
    """A training resumed the moment its status is final runs in the same folder, while the
    old worker is still describing the computer."""
    run_dir = _init(tmp_path)

    def collect(**kwargs):
        rundir.init_run_dir(run_dir, _detection_job())  # the resume's launch
        (run_dir / run_facts.MACHINE_FILENAME).write_text("new\n", encoding="utf-8")
        (run_dir / run_facts.RESOURCES_FILENAME).write_text("new\n", encoding="utf-8")
        return {"os": "the old worker's"}

    monkeypatch.setattr(hostinfo, "collect", collect)
    with _registered(_completes):
        assert run_job(run_dir) == JobStatus.COMPLETE

    for name in (run_facts.MACHINE_FILENAME, run_facts.RESOURCES_FILENAME):
        assert (run_dir / name).read_text(encoding="utf-8-sig") == "new\n"


def test_a_folder_deleted_meanwhile_does_not_come_back(tmp_path, monkeypatch):
    import shutil

    run_dir = _init(tmp_path)

    def collect(**kwargs):
        shutil.rmtree(run_dir)
        return {"os": "x"}

    monkeypatch.setattr(hostinfo, "collect", collect)
    with _registered(_completes):
        assert run_job(run_dir) == JobStatus.COMPLETE
    assert not run_dir.exists()


# --- a cancel lets a finished worker leave ---------------------------------- #
def _envelope(run_dir: Path, status: str, **extra) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    body = {
        "schema_version": 1,
        "status": status,
        "job": {"job_id": "x_01", "config": {}},
        "progress": None,
        "error": None,
        **extra,
    }
    (run_dir / "job.json").write_text(json.dumps(body), encoding="utf-8")
    return run_dir


def _finish(run_dir: Path, status: str = "complete") -> None:
    rundir.set_status(run_dir, JobStatus(status))


def test_a_cancel_waits_for_a_worker_that_has_its_final_status(tmp_path, monkeypatch):
    run_dir = _envelope(tmp_path / "r", "partial")
    looks = iter([True, True, True, False, False])
    killed = []
    monkeypatch.setattr(local_mod, "_alive", lambda pid: next(looks))
    monkeypatch.setattr(
        local_mod, "_kill_tree", lambda pid, *, force: killed.append(force)
    )

    local_mod.cancel_run_dir(run_dir, grace_s=30.0, pid=4242)

    assert killed == []
    assert rundir.read_status(run_dir) == JobStatus.PARTIAL


def test_a_worker_that_finishes_late_in_the_grace_has_its_own_time_to_leave(
    tmp_path, monkeypatch
):
    """The status lands 0.3 s into a grace of 0.4 s, and leaving takes 1 s."""
    run_dir = _envelope(tmp_path / "r", "running")
    start = time.monotonic()
    killed = []

    def alive(pid):
        passed = time.monotonic() - start
        if passed >= 0.3 and rundir.read_status(run_dir) == JobStatus.RUNNING:
            _finish(run_dir, "partial")
        return passed < 1.3

    monkeypatch.setattr(local_mod, "_alive", alive)
    monkeypatch.setattr(
        local_mod, "_kill_tree", lambda pid, *, force: killed.append(force)
    )
    local_mod.cancel_run_dir(run_dir, grace_s=0.4, pid=4242)
    assert killed == []
    assert rundir.read_status(run_dir) == JobStatus.PARTIAL


def test_a_finished_worker_that_never_leaves_is_killed_after_its_time_to_leave(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(local_mod, "_LEAVE_S", 0.3)
    run_dir = _envelope(tmp_path / "r", "partial")
    alive = [True]
    killed_after = []
    start = time.monotonic()

    def kill(pid, *, force):
        killed_after.append(time.monotonic() - start)
        alive[0] = False

    monkeypatch.setattr(local_mod, "_alive", lambda pid: alive[0])
    monkeypatch.setattr(local_mod, "_kill_tree", kill)

    local_mod.cancel_run_dir(run_dir, grace_s=60.0, pid=4242)

    assert len(killed_after) == 1 and 0.3 <= killed_after[0] < 30
    assert rundir.read_status(run_dir) == JobStatus.PARTIAL


# --- a job settled by another process --------------------------------------- #
def test_settle_records_only_over_an_active_status(tmp_path):
    run_dir = _envelope(tmp_path / "a", "running")
    assert rundir.settle(run_dir, JobStatus.FAILED, "gone") == JobStatus.FAILED
    assert rundir.read_envelope(run_dir)["error"] == "gone"

    run_dir = _envelope(tmp_path / "b", "complete")
    assert rundir.settle(run_dir, JobStatus.FAILED, "gone") == JobStatus.COMPLETE
    assert rundir.read_envelope(run_dir)["error"] is None


def _dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def _finishes_while_asked(run_dir: Path, on_call: int = 1):
    """A liveness check during which the worker writes ``complete`` and exits: the moment
    between a caller's read of ``running`` and its own write."""
    calls = []

    def check(*_args) -> bool:
        calls.append(1)
        if len(calls) == on_call:
            _finish(run_dir)
        return False

    return check


def test_a_follower_keeps_the_outcome(tmp_path, monkeypatch):
    """``LocalExecutor.stream_progress`` over a job it did not start."""
    Experiment.create("p", tmp_path)
    ex = LocalExecutor(tmp_path / "p", poll_interval=0.01)
    run_dir = _envelope(tmp_path / "p" / "r", "running", pid=_dead_pid())
    ex._runs["x_01"] = run_dir
    settled = []
    real = rundir.settle

    def settle(rd, status, error):
        _finish(run_dir)  # after the follower's own last read
        settled.append(status)
        return real(rd, status, error)

    monkeypatch.setattr(rundir, "settle", settle)
    list(ex.stream_progress("x_01"))
    assert settled == [JobStatus.FAILED]
    assert rundir.read_status(run_dir) == JobStatus.COMPLETE


def test_a_cancel_keeps_the_outcome(tmp_path, monkeypatch):
    run_dir = _envelope(tmp_path / "r", "running")
    monkeypatch.setattr(local_mod, "_alive", _finishes_while_asked(run_dir))
    local_mod.cancel_run_dir(run_dir, grace_s=1.0, pid=4242)
    assert rundir.read_status(run_dir) == JobStatus.COMPLETE


def _analysis(proj) -> Path:
    run_dir = analysis_store.analysis_dir(proj.dir, "an_01")
    _envelope(run_dir, "running", pid=_dead_pid())
    analysis_store.write_analysis_yaml(run_dir, {"id": "an_01", "status": "running"})
    return run_dir


def test_a_reattached_run_keeps_the_outcome(tmp_path, monkeypatch):
    proj = Experiment.create("p", tmp_path)
    run_dir = _analysis(proj)
    attached = proj.attach_analysis_run("an_01")
    # Believed only at the second dead read, so that is when the worker finishes.
    monkeypatch.setattr(
        experiment_mod, "pid_alive", _finishes_while_asked(run_dir, on_call=2)
    )
    attached.wait()
    assert rundir.read_status(run_dir) == JobStatus.COMPLETE
    assert analysis_store.read_analysis_yaml(run_dir)["status"] == "complete"


def test_reconciling_a_job_keeps_the_outcome(tmp_path, monkeypatch):
    proj = Experiment.create("p", tmp_path)
    run_dir = _analysis(proj)
    monkeypatch.setattr(experiment_mod, "pid_alive", _finishes_while_asked(run_dir))
    assert proj.reconcile_analysis_run("an_01") is True
    assert rundir.read_status(run_dir) == JobStatus.COMPLETE
    record = analysis_store.read_analysis_yaml(run_dir)
    assert record["status"] == "complete" and not record.get("error")


def _recording_run(proj, recording) -> Path:
    module = PROCESSING_MODULES["detection"]
    data = recording_store.read_recording(recording.dir)
    data.setdefault(module.runs_key, []).append({"id": "det_01", "status": "pending"})
    recording_store.write_recording(recording.dir, data)
    return _envelope(
        recording.dir / module.output_path("det_01"), "running", pid=_dead_pid()
    )


def _recorded(recording) -> str:
    data = recording_store.read_recording(recording.dir)
    return data[PROCESSING_MODULES["detection"].runs_key][0]["status"]


def test_reconciling_one_recordings_run_keeps_the_outcome(tmp_path, monkeypatch):
    proj = Experiment.create("p", tmp_path)
    recording = proj.create_recording("rec")
    run_dir = _recording_run(proj, recording)
    monkeypatch.setattr(experiment_mod, "worker_alive", _finishes_while_asked(run_dir))
    proj.reconcile_recording_runs()
    assert rundir.read_status(run_dir) == JobStatus.COMPLETE
    assert _recorded(recording) == "complete"


def test_reconciling_a_processing_run_keeps_the_outcome(tmp_path, monkeypatch):
    proj = Experiment.create("p", tmp_path)
    recording = proj.create_recording("rec")
    run_dir = _recording_run(proj, recording)
    record = {
        "id": "run_001",
        "module_id": "detection",
        "recording_ids": [recording.id],
        "config": {},
        "per_recording": {recording.id: {"run_id": "det_01", "status": "running"}},
        "status": "running",
        "created_at": "2026-01-01T00:00:00Z",
    }
    runs_store.write_run(proj.dir, "run_001", record)
    runs_store.set_coordinator_pid(runs_store.run_dir(proj.dir, "run_001"), _dead_pid())
    monkeypatch.setattr(experiment_mod, "worker_alive", _finishes_while_asked(run_dir))

    assert proj._reconcile_run(runs_store.read_run(proj.dir, "run_001")) is True

    after = runs_store.read_run(proj.dir, "run_001")
    assert after["status"] == "complete"
    assert "error" not in after["per_recording"][recording.id]
    assert _recorded(recording) == "complete"


def test_reconciling_a_distill_run_keeps_the_outcome(tmp_path, monkeypatch):
    proj = Experiment.create("p", tmp_path)
    run_dir = _envelope(
        models_store.model_dir(proj.dir, "model_001"), "running", pid=_dead_pid()
    )
    distill_store.write_run(
        proj.dir,
        "distill_001",
        {
            "id": "distill_001",
            "status": "running",
            "config": {},
            "stages": {
                "label": {"status": "complete", "dataset_id": "dataset_001"},
                "train": {"status": "running", "model_id": "model_001"},
            },
        },
    )
    runs_store.set_coordinator_pid(
        distill_store.run_dir(proj.dir, "distill_001"), _dead_pid()
    )
    monkeypatch.setattr(experiment_mod, "worker_alive", _finishes_while_asked(run_dir))

    proj._reconcile_distill_run(distill_store.read_run(proj.dir, "distill_001"))

    after = distill_store.read_run(proj.dir, "distill_001")
    assert after["status"] == "complete"
    assert "error" not in after["stages"]["train"]


# --- the scan ---------------------------------------------------------------- #
_SET_STATUS = re.compile(r"\brundir\.set_status\(")
#: Who may write a status without looking: the worker, about its own job, and the launch
#: whose worker never started.
_MAY_SET = {"executor/worker.py": None, "executor/local.py": 1}


def _unguarded(sources: dict[str, str]) -> list[str]:
    found = []
    for rel, text in sources.items():
        count = len(_SET_STATUS.findall(text))
        allowed = _MAY_SET.get(rel, 0)
        if allowed is not None and count > allowed:
            found.append(rel)
    return found


def test_only_a_jobs_own_worker_writes_its_status_unasked():
    package = Path(local_mod.__file__).resolve().parents[1]
    sources = {
        p.relative_to(package).as_posix(): p.read_text(encoding="utf-8-sig")
        for p in package.rglob("*.py")
    }
    assert "executor/worker.py" in sources
    assert _unguarded(sources) == [], "use rundir.settle: the worker may have finished"


def test_the_scan_rejects_a_planted_write():
    planted = "rundir.set_status(run_dir, JobStatus.FAILED)\n"
    assert _unguarded({"api/experiment.py": planted}) == ["api/experiment.py"]
    assert _unguarded({"executor/local.py": planted * 2}) == ["executor/local.py"]
