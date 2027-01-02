import contextlib
import contextlib
import json
import os
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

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
from detail.core.errors import NewerFormatError
from detail.core.errors import QueueNotAnsweringError
from detail.core.errors import QueueRefusedError
from detail.executor import local as local_mod
from detail.executor import rundir
from detail.executor.local import LocalExecutor
from detail.executor.local import QueueEntrySpec
from detail.executor.runners import JOB_RUNNERS, register_runner
from detail.executor.worker import run_job
from detail.storage import experiment_lock as el
from detail.storage import queue_store
from detail.storage import run_facts
from tests import lock_stand_in as other
from tests import queue_stand_in
from tests.file_handles import read_refused
from tests.concurrency import join_all
from tests import code_stand_in

_TERMINAL = {JobStatus.COMPLETE, JobStatus.FAILED, JobStatus.PARTIAL}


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


def _run_dir_for(experiment_root, job):
    return Path(experiment_root) / "runs" / job.job_id


@contextlib.contextmanager
def _detection_runner_override():
    """Save the real 'detection' runner, then restore it on exit — the runner
    registry is process-global and the real module may already be registered."""
    prior = JOB_RUNNERS.get("detection")
    try:
        yield
    finally:
        if prior is not None:
            JOB_RUNNERS["detection"] = prior
        else:
            JOB_RUNNERS.pop("detection", None)


@contextlib.contextmanager
def _registered(run_fn):
    with _detection_runner_override():
        register_runner("detection", run_dir_for=_run_dir_for)(run_fn)
        yield


def _init(tmp_path, job_id="det_01"):
    run_dir = tmp_path / "runs" / job_id
    run_dir.mkdir(parents=True)
    rundir.init_run_dir(run_dir, _detection_job(job_id))
    return run_dir


# --- in-process run_job ----------------------------------------------------- #
def test_run_job_success_records_progress_and_complete(tmp_path):
    run_dir = _init(tmp_path)

    def runner(job, rd, progress_cb, stop_event):
        progress_cb(DetectionProgressEvent(1, 2, 50, 100, 1.0, 1.0))
        progress_cb(DetectionProgressEvent(2, 2, 100, 100, 2.0, 0.0))

    with _registered(runner):
        assert run_job(run_dir) == JobStatus.COMPLETE
    assert rundir.read_status(run_dir) == JobStatus.COMPLETE
    assert rundir.read_progress(run_dir).parts_done == 2


def test_run_job_failure_records_error(tmp_path):
    run_dir = _init(tmp_path)

    def runner(job, rd, progress_cb, stop_event):
        raise RuntimeError("boom")

    with _registered(runner):
        assert run_job(run_dir) == JobStatus.FAILED
    env = rundir.read_envelope(run_dir)
    assert env["status"] == "failed"
    assert "boom" in env["error"]


def test_run_job_keyboard_interrupt_records_cancelled(tmp_path):
    run_dir = _init(tmp_path)

    def runner(job, rd, progress_cb, stop_event):
        raise KeyboardInterrupt  # Ctrl-C reaches the worker mid-run

    with _registered(runner):
        assert run_job(run_dir) == JobStatus.CANCELLED
    # terminal (not in ACTIVE_STATUSES), so it won't block the next run
    assert rundir.read_status(run_dir) == JobStatus.CANCELLED


def test_run_job_cancel_marks_partial_and_sets_stop_event(tmp_path):
    run_dir = _init(tmp_path)

    def runner(job, rd, progress_cb, stop_event):
        rundir.request_cancel(rd)  # a cancel arrives
        assert stop_event.wait(3.0)  # the watcher propagates it

    with _registered(runner):
        assert run_job(run_dir) == JobStatus.PARTIAL
    assert rundir.read_status(run_dir) == JobStatus.PARTIAL


def test_run_job_stop_and_keep_stops_the_runner_and_lands_complete(tmp_path):
    """The twin of the cancel case, and the difference is the whole point: a stop-and-keep is
    a finish the user chose, so the runner stops the same way and the run is **complete**.
    It shared cancel's marker until #486, and every stopped run landed partial."""
    run_dir = _init(tmp_path)

    def runner(job, rd, progress_cb, stop_event):
        rundir.request_stop(rd)
        assert stop_event.wait(
            3.0
        )  # the watcher propagates a stop exactly like a cancel

    with _registered(runner):
        assert run_job(run_dir) == JobStatus.COMPLETE
    assert rundir.read_status(run_dir) == JobStatus.COMPLETE


def test_run_job_no_runner_fails(tmp_path):
    run_dir = _init(tmp_path)
    with _detection_runner_override():
        JOB_RUNNERS.pop("detection", None)
        assert run_job(run_dir) == JobStatus.FAILED
        assert "no runner" in rundir.read_envelope(run_dir)["error"]


def _entry_spec(experiment_dir, **changes) -> QueueEntrySpec:
    """What a launch says of a stand-in single job when it adds it to the queue."""
    spec = {
        "experiment_dir": Path(experiment_dir),
        "record_kind": "analysis",
        "run_id": "det_01",
        "label": "stand-in analysis",
        "gpus_wanted": 0,
        "allowed_gpus": [],
        "inputs": [
            {"recording_id": "recording_001", "module_id": "tracking", "run_id": "t1"}
        ],
    }
    return QueueEntrySpec(**{**spec, **changes})


# --- LocalExecutor over a real subprocess ----------------------------------- #
def _write_runner_module(mod_dir: Path, name: str, body: str) -> None:
    mod_dir.mkdir(parents=True, exist_ok=True)
    (mod_dir / f"{name}.py").write_text(
        "from pathlib import Path\n"
        "from detail.core.dataclasses import DetectionProgressEvent\n"
        "from detail.executor import rundir\n"
        "from detail.executor.runners import register_runner\n\n"
        "def _run_dir_for(experiment_root, job):\n"
        "    return Path(experiment_root) / 'runs' / job.job_id\n\n"
        f"@register_runner('detection', run_dir_for=_run_dir_for)\n"
        f"def run(job, run_dir, progress_cb, stop_event):\n{textwrap.indent(body, '    ')}\n",
        encoding="utf-8",
    )


@contextlib.contextmanager
def _runner_module(tmp_path, monkeypatch, name, body):
    mod_dir = tmp_path / "pkg"
    _write_runner_module(mod_dir, name, body)
    monkeypatch.syspath_prepend(str(mod_dir))  # parent (executor) can import it
    monkeypatch.setenv(
        "PYTHONPATH", str(mod_dir) + os.pathsep + os.environ.get("PYTHONPATH", "")
    )  # worker subprocess can import it
    with _detection_runner_override():
        yield


def _wait_terminal(ex, job_id, timeout=20):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if ex.status(job_id) in _TERMINAL:
            return ex.status(job_id)
        time.sleep(0.05)
    raise AssertionError(
        f"job {job_id} never reached terminal (last={ex.status(job_id)})"
    )


def test_local_executor_runs_job_to_completion(tmp_path, monkeypatch):
    body = "progress_cb(DetectionProgressEvent(1, 1, 10, 10, 0.1, 0.0))"
    with _runner_module(tmp_path, monkeypatch, "dummy_ok", body):
        ex = LocalExecutor(tmp_path, runner_modules=("dummy_ok",), poll_interval=0.02)
        job_id = code_stand_in.start_job(ex, _detection_job(), monkeypatch)
        events = list(ex.stream_progress(job_id))
        assert ex.status(job_id) == JobStatus.COMPLETE
        assert events[-1].parts_done == 1


def test_local_executor_cancel_marks_partial(tmp_path, monkeypatch):
    body = "stop_event.wait(30)"  # block until cancelled
    with _runner_module(tmp_path, monkeypatch, "dummy_wait", body):
        ex = LocalExecutor(tmp_path, runner_modules=("dummy_wait",), poll_interval=0.02)
        job_id = code_stand_in.start_job(ex, _detection_job(), monkeypatch)
        # A job cancelled before its worker started runs nothing and ends `cancelled`
        # (tests/executor/test_worker_start.py); this is the cancel of a running job.
        code_stand_in.until(
            lambda: ex.status(job_id) == JobStatus.RUNNING, "the job to run"
        )
        ex.cancel(job_id)
        assert _wait_terminal(ex, job_id) == JobStatus.PARTIAL


def test_local_executor_start_without_runner_raises(tmp_path, monkeypatch):
    with _detection_runner_override():
        JOB_RUNNERS.pop("detection", None)
        ex = LocalExecutor(tmp_path, poll_interval=0.02)
        with pytest.raises(ValueError, match="no runner registered"):
            code_stand_in.start_job(ex, _detection_job(), monkeypatch)
        with pytest.raises(ValueError, match="no runner registered"):
            ex.submit(
                _detection_job(),
                code=code_stand_in.session_copy(),
                entry=_entry_spec(tmp_path),
            )
        assert not (tmp_path / "runs").exists()


def test_stream_progress_ends_when_a_reattached_worker_dies(tmp_path, monkeypatch):
    """A handle with no live ``Popen`` must not poll forever.

    ``stream_progress`` left the loop on a terminal status or on its own ``Popen``
    reporting an exit. A handle this process did not spawn — a reattach (§15), or any
    handle built outside the launcher — holds no ``Popen``, so the second exit could never
    fire and a terminal status became the only one. A worker killed before it wrote one
    left the caller polling a process that was already gone.

    The class: **a wait whose only exit is a message the other side may never send.** It is
    invisible to a behavioural test because nothing is wrong at the line where it is
    written and nothing raises — the run simply never ends, which reads as a slow machine.
    So the assertion here is that the call *returns*, not that it returns something.

    The launcher holds the experiment, as every launch does (§15): only there is a run whose
    worker is gone settled (§6, *Reconcile writes only where the experiment is held*).
    """
    body = "stop_event.wait(30)"  # park the worker so it never writes a terminal status
    el.hold(tmp_path)
    with contextlib.ExitStack() as stack:
        stack.callback(el.release, tmp_path)
        stack.enter_context(_runner_module(tmp_path, monkeypatch, "dummy_wait", body))
        ex = LocalExecutor(tmp_path, runner_modules=("dummy_wait",), poll_interval=0.02)
        job_id = code_stand_in.start_job(ex, _detection_job(), monkeypatch)
        run_dir = ex._runs[job_id]
        # The worker writes its own pid when it starts: wait for it to be up.
        code_stand_in.until(
            lambda: rundir.read_pid(run_dir) is not None, "the worker to start"
        )

        # Reattach: drop the Popen the way a fresh process would never have had one, then
        # kill the worker so nothing will ever write the status the loop is waiting for.
        proc = ex._procs.pop(job_id)
        proc.kill()
        proc.wait()

        drained: list = []
        # daemon: without the fix this thread never returns, and a non-daemon one would
        # then wedge interpreter shutdown on top of the failure it is there to report.
        poller = threading.Thread(
            target=lambda: drained.extend(ex.stream_progress(job_id)), daemon=True
        )
        poller.start()
        join_all([poller])  # names the hang instead of parking the run in it
        assert ex.status(job_id) == JobStatus.FAILED
        assert "without completing" in (ex.error(job_id) or "")


def test_stream_progress_keeps_waiting_on_a_reattached_worker_that_is_alive(
    tmp_path, monkeypatch
):
    """Guard the guard: the liveness check must not call a *live* worker dead.

    A check that concluded "no Popen, therefore gone" would end every reattached run the
    moment it was watched — passing the test above for the wrong reason, and turning §15's
    durable runs into instant failures.
    """
    body = "progress_cb(DetectionProgressEvent(1, 1, 10, 10, 0.1, 0.0))"
    with _runner_module(tmp_path, monkeypatch, "dummy_ok", body):
        ex = LocalExecutor(tmp_path, runner_modules=("dummy_ok",), poll_interval=0.02)
        job_id = code_stand_in.start_job(ex, _detection_job(), monkeypatch)
        # Reattach: no handle on a worker that is running fine. Hold the Popen so this
        # test reaps what it took away from the executor — dropping it unreaped raises a
        # ResourceWarning, which `filterwarnings = error` turns into a failure.
        proc = ex._procs.pop(job_id)
        try:
            events = list(ex.stream_progress(job_id))
            assert ex.status(job_id) == JobStatus.COMPLETE
            assert events[-1].parts_done == 1
        finally:
            proc.wait(timeout=20)


# --- the worker's own output survives the launching console (#279) ----------- #
def test_worker_stdout_and_stderr_land_in_the_run_dir_log(tmp_path, monkeypatch):
    """A spawned worker's output is captured to ``run_dir/worker.log``.

    Without the redirect the worker inherits whatever stdout the launcher had, so the
    backend's own log — the one artifact naming where a stalled stage stopped — lives
    only in the launching terminal's scrollback and dies with the window. That is what
    left #279 undiagnosable. Assert the bytes are on disk, not that the call returned.
    """
    body = (
        "import sys\n"
        "print('MARKER-ON-STDOUT', flush=True)\n"
        "sys.stderr.write('MARKER-ON-STDERR\\n')\n"
        "sys.stderr.flush()\n"
    )
    with _runner_module(tmp_path, monkeypatch, "dummy_log", body):
        ex = LocalExecutor(tmp_path, runner_modules=("dummy_log",), poll_interval=0.02)
        job_id = code_stand_in.start_job(ex, _detection_job(), monkeypatch)
        assert _wait_terminal(ex, job_id) == JobStatus.COMPLETE

    log = (tmp_path / "runs" / job_id / "worker.log").read_text(encoding="utf-8-sig")
    assert "MARKER-ON-STDOUT" in log
    assert "MARKER-ON-STDERR" in log  # stderr is folded into the same file


def test_a_crashing_worker_leaves_its_traceback_in_the_log(tmp_path, monkeypatch):
    """The failure case is the one the log exists for. ``job.json``'s ``error`` carries
    only the exception's ``repr``; the traceback that says *where* is on stderr, and
    without the redirect it is discarded exactly when it is needed."""
    body = "raise RuntimeError('boom-in-the-worker')"
    with _runner_module(tmp_path, monkeypatch, "dummy_boom", body):
        ex = LocalExecutor(tmp_path, runner_modules=("dummy_boom",), poll_interval=0.02)
        job_id = code_stand_in.start_job(ex, _detection_job(), monkeypatch)
        assert _wait_terminal(ex, job_id) == JobStatus.FAILED

    log = (tmp_path / "runs" / job_id / "worker.log").read_text(encoding="utf-8-sig")
    assert "boom-in-the-worker" in log


# --- what the job ran on, and how much memory it used ----------------------- #
@pytest.mark.parametrize("outcome", ["complete", "failed"])
def test_run_job_records_its_machine_and_peak_memory(tmp_path, outcome):
    """The worker is where the work happens, so it is the one that can say what it ran on and
    how much memory it took — a failed job included, since "it ran out of memory" is the
    question a failure most often raises."""
    from detail.storage import run_facts

    run_dir = _init(tmp_path)

    def runner(job, rd, progress_cb, stop_event):
        if outcome == "failed":
            raise RuntimeError("boom")

    with _registered(runner):
        run_job(run_dir)
    machine = run_facts.read_machine(run_dir)
    resources = run_facts.read_resources(run_dir)
    assert machine is not None and machine["os"]
    assert resources is not None and resources["peak_ram_bytes"] > 0


def test_a_failed_facts_write_cannot_fail_the_job(tmp_path, monkeypatch):
    """A report *about* the job is bookkeeping; a write that raises must not reach the
    worker's isolation boundary and be recorded as the job failing (#289's class)."""
    from detail.storage import state_yaml

    def broken(*_a, **_k):
        raise PermissionError("share went away")

    monkeypatch.setattr(state_yaml, "write_state_yaml", broken)
    run_dir = _init(tmp_path)

    def runner(job, rd, progress_cb, stop_event):
        pass

    with _registered(runner):
        assert run_job(run_dir) == JobStatus.COMPLETE
    assert rundir.read_status(run_dir) == JobStatus.COMPLETE


def test_a_job_reads_its_own_build_when_started_from_a_folder_holding_a_detail_folder(
    tmp_path, monkeypatch
):
    # The worker is a child Python. Started from a folder that holds a folder named
    # `detail` (a home folder holding the clone), it must still import this install's
    # package: every real run records the machine and build (`storage/run_facts.py`),
    # which reads `detail.__version__`.
    start = tmp_path / "start"
    (start / "detail").mkdir(parents=True)
    monkeypatch.chdir(start)
    body = (
        "from detail.core import hostinfo\n"
        "hostinfo.collect(load_torch=False)\n"
        "progress_cb(DetectionProgressEvent(1, 1, 10, 10, 0.1, 0.0))"
    )
    with _runner_module(tmp_path, monkeypatch, "dummy_elsewhere", body):
        ex = LocalExecutor(
            tmp_path, runner_modules=("dummy_elsewhere",), poll_interval=0.02
        )
        job_id = code_stand_in.start_job(ex, _detection_job(), monkeypatch)
        assert _wait_terminal(ex, job_id) == JobStatus.COMPLETE


# --- start_detached: the one way a detached Detail process starts (§6, #190) ------- #
def _env_probe(tmp_path):
    """A module that writes its environment to ``argv[1]`` and prints a line."""
    folder = tmp_path / "probe_pkg"
    folder.mkdir()
    (folder / "env_probe.py").write_text(
        textwrap.dedent("""
            import json, os, sys
            keep = ("DETAIL_EXPERIMENT_DIR", "DETAIL_RUNNER_MODULES", "PROBE_EXTRA")
            with open(sys.argv[1], "w", encoding="utf-8") as handle:
                json.dump({k: os.environ.get(k) for k in keep}, handle)
            print("probe ran")
            """),
        encoding="utf-8",
    )
    return folder


def _probe_result(out):
    import json

    deadline = time.time() + 30
    while time.time() < deadline:
        if out.exists() and out.read_text(encoding="utf-8-sig"):
            return json.loads(out.read_text(encoding="utf-8-sig"))
        time.sleep(0.02)
    raise AssertionError("the detached process never ran")


def test_start_detached_tells_the_child_its_experiment_and_returns_its_handle(
    tmp_path, monkeypatch
):
    from detail.executor import local

    folder = _env_probe(tmp_path)
    out = tmp_path / "env.json"
    log = tmp_path / "logs" / "probe.log"
    log.parent.mkdir()
    experiment_dir = tmp_path / "experiment"
    proc = local.start_detached(
        "env_probe",
        [str(out)],
        code=code_stand_in.session_copy(),
        experiment_dir=experiment_dir,
        runner_modules=("mod_a", "mod_b"),
        log_path=log,
        env={"PYTHONPATH": str(folder), "PROBE_EXTRA": "1"},
    )
    assert isinstance(proc, subprocess.Popen)
    assert (
        proc in local._OWN_CHILDREN
    ), "not registered, so `_alive` could probe a zombie"
    assert _probe_result(out) == {
        "DETAIL_EXPERIMENT_DIR": str(experiment_dir),
        "DETAIL_RUNNER_MODULES": "mod_a,mod_b",
        "PROBE_EXTRA": "1",
    }
    proc.wait(timeout=30)
    assert "probe ran" in log.read_text(encoding="utf-8-sig")

    # No runner modules: the variable is set empty, so the launcher's own never reaches it.
    monkeypatch.setenv("DETAIL_RUNNER_MODULES", "left_over")
    out2 = tmp_path / "env2.json"
    proc = local.start_detached(
        "env_probe",
        [str(out2)],
        code=code_stand_in.session_copy(),
        experiment_dir=experiment_dir,
        runner_modules=(),
        log_path=log,
        env={"PYTHONPATH": str(folder)},
    )
    assert _probe_result(out2)["DETAIL_RUNNER_MODULES"] == ""
    proc.wait(timeout=30)


def test_a_worker_starts_through_start_detached(tmp_path, monkeypatch):
    """A coordinator starts a recording's worker through ``LocalExecutor.start``, which
    goes through ``start_detached``. (A coordinator itself is started by the queue's
    scheduler, through the same call: ``tests/executor/test_scheduler.py``.)"""
    from detail.executor import local

    real = local.start_detached
    started = []

    def spy(module, args, **kwargs):
        proc = real(module, args, **kwargs)
        started.append((module, Path(kwargs["experiment_dir"]), proc))
        return proc

    monkeypatch.setattr(local, "start_detached", spy)

    body = "progress_cb(DetectionProgressEvent(1, 1, 10, 10, 0.1, 0.0))"
    with _runner_module(tmp_path, monkeypatch, "dummy_detached", body):
        ex = LocalExecutor(
            tmp_path, runner_modules=("dummy_detached",), poll_interval=0.02
        )
        job_id = code_stand_in.start_job(ex, _detection_job(), monkeypatch)
        assert _wait_terminal(ex, job_id) == JobStatus.COMPLETE
    [(module, experiment_dir, proc)] = started
    assert (module, experiment_dir) == ("detail.executor.worker", tmp_path)
    assert ex._procs[job_id] is proc
    # What the coordinator tells the queue in the piece's `started`.
    assert local.started_worker_pid(tmp_path / "runs" / job_id) == proc.pid
    assert local.started_worker_pid(tmp_path / "runs" / "no_such_job") is None


# --- the experiment lock in a real worker (§6, #190) --------------------------- #
def _until(condition, what: str, timeout: float = 60.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.02)


def test_a_detached_job_is_told_its_experiment_and_holds_it_until_it_ends(
    tmp_path, monkeypatch
):
    from detail.api.experiment import Experiment

    experiment = Experiment.create("study", tmp_path)
    seen = tmp_path / "seen.txt"
    go = tmp_path / "go"
    body = (
        "import os, time\n"
        f"Path({str(seen)!r}).write_text(os.environ.get('DETAIL_EXPERIMENT_DIR', ''), "
        "encoding='utf-8')\n"
        f"while not Path({str(go)!r}).exists():\n"
        "    time.sleep(0.02)\n"
    )
    try:
        with _runner_module(tmp_path, monkeypatch, "lock_wait", body):
            ex = LocalExecutor(
                experiment.dir, runner_modules=("lock_wait",), poll_interval=0.02
            )
            job_id = code_stand_in.start_job(ex, _detection_job(), monkeypatch)
            _until(seen.exists, "the job to start")
            assert seen.read_text(encoding="utf-8-sig") == str(experiment.dir)

            # Its own holder file, by kind: not by the `Popen` pid, which on Windows is a
            # venv's launcher, not the interpreter that writes the file.
            assert "worker" in Experiment.lock_holder(experiment.dir).kinds

            # The launcher stops cleanly: the job still writes, so it stays held.
            experiment.close()
            assert (
                el._read_lock_file(el._lock_path(experiment.dir))["released"] is False
            )

            go.touch()
            assert _wait_terminal(ex, job_id) == JobStatus.COMPLETE
            _until(
                lambda: el._read_lock_file(el._lock_path(experiment.dir))["released"],
                "the job's own clean stop to release the experiment",
            )
    finally:
        other.forget_holds()


def test_a_worker_refused_at_start_is_not_failed_by_its_launcher(tmp_path, monkeypatch):
    """§6: a worker refused at start writes nothing and exits 1; the experiment is another
    computer's, which settles the record. The launcher, which no longer holds it either, must
    not settle it in its place ("worker exited without completing")."""
    with _runner_module(tmp_path, monkeypatch, "dummy_refused", "pass"):
        ex = LocalExecutor(
            tmp_path, runner_modules=("dummy_refused",), poll_interval=0.02
        )
        other.other_holds(tmp_path)  # another computer has the experiment
        job_id = code_stand_in.start_job(ex, _detection_job(), monkeypatch)
        assert ex._procs[job_id].wait(timeout=60) == 1
        before = other.tree_bytes(tmp_path / "runs")

        list(ex.stream_progress(job_id))

    assert other.tree_bytes(tmp_path / "runs") == before


def test_a_worker_whose_job_ignores_its_lost_hold_exits_without_writing_more(
    tmp_path, monkeypatch
):
    """§6: a worker whose job has not stopped ``LOST_HOLD_EXIT_S`` after its lost-hold cancel
    exits 1 and writes nothing more, which is what makes a forced take-over's wait enough.
    """
    started = tmp_path / "started"
    go = tmp_path / "go"
    body = (
        "import time\n"
        "from detail.storage import experiment_lock\n"
        f"Path({str(started)!r}).touch()\n"
        f"while not Path({str(go)!r}).exists():\n"
        "    time.sleep(0.02)\n"
        "experiment_lock.LockKeeper.refresh_all()  # the keeper's next refresh, now\n"
        "time.sleep(120)  # a blocking backend: the cancel never reaches it\n"
    )
    with _runner_module(tmp_path, monkeypatch, "dummy_stubborn", body):
        ex = LocalExecutor(
            tmp_path, runner_modules=("dummy_stubborn",), poll_interval=0.02
        )
        job_id = code_stand_in.start_job(ex, _detection_job(), monkeypatch)
        run_dir = ex._runs[job_id]
        proc = ex._procs[job_id]
        try:
            _until(started.exists, "the job to start")
            other.other_takes_over(tmp_path)
            go.touch()
            assert proc.wait(timeout=60) == 1
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()

    assert rundir.cancel_requested(run_dir)  # the one write a lost hold makes
    assert rundir.read_status(run_dir) == JobStatus.RUNNING, "it wrote after the loss"


# --- submit adds to the queue and starts nothing (§6 *Adding work*, #285) ------------- #
@pytest.fixture
def queued(tmp_path, monkeypatch):
    """An experiment, and a stand-in runner its jobs run. At the test's end a scheduler
    the test's requests started is stopped, with whatever it started."""
    experiment_dir = queue_stand_in.experiment(tmp_path / "study")
    body = (
        "import json, os\n"
        "(Path(run_dir) / 'ran.json').write_text(json.dumps({\n"
        "    'pid': os.getpid(),\n"
        "    'env': {k: v for k, v in os.environ.items() if k.startswith('DETAIL_')},\n"
        "}), encoding='utf-8')\n"
    )
    # Imported afresh by each test's executor, so that it registers itself each time.
    sys.modules.pop("dummy_queued", None)
    with _runner_module(tmp_path, monkeypatch, "dummy_queued", body):
        yield experiment_dir
    sys.modules.pop("dummy_queued", None)
    queue_stand_in.stop_left_running(queue_store.queue_dir(create=False))
    other.forget_holds()


def _adds_seen(monkeypatch, run_dir: Path) -> list[dict]:
    """Write down what is on disk at the moment each ``add`` request is sent."""
    seen: list[dict] = []
    send_request = queue_store.send_request

    def send_and_note(kind, body=None, *, code=None):
        if kind == "add":
            env_file = queue_store.queue_dir() / "env" / f"{body['id']}.json"
            seen.append(
                {
                    "entry": dict(body),
                    "code": code,
                    "envelope": rundir.read_envelope(run_dir),
                    "env_file": env_file.is_file(),
                    "libraries": run_facts.read_libraries(
                        run_dir / run_facts.LIBRARIES_FILENAME
                    ),
                }
            )
        return send_request(kind, body, code=code)

    monkeypatch.setattr(queue_store, "send_request", send_and_note)
    return seen


def test_submit_adds_the_job_to_the_queue_and_starts_nothing(queued, monkeypatch):
    """A launch starts nothing. ``submit`` writes ``job.json`` (pending), the entry's
    environment file and the libraries reference with the entry's id, and sends one
    ``add``; a real scheduler then starts the job's worker, which runs the job and
    reports ``finished`` itself."""
    code = code_stand_in.session_copy()
    run_dir = queued / "runs" / "det_01"
    seen = _adds_seen(monkeypatch, run_dir)
    started = []
    start_detached = local_mod.start_detached

    def start_and_note(module, args, **kwargs):
        started.append(module)
        return start_detached(module, args, **kwargs)

    monkeypatch.setattr(local_mod, "start_detached", start_and_note)
    ex = LocalExecutor(queued, runner_modules=("dummy_queued",), poll_interval=0.02)

    job_id = ex.submit(_detection_job(), code=code, entry=_entry_spec(queued))

    # This process started the queue's scheduler, and no process of the job.
    assert started == ["detail.executor.scheduler"]
    assert ex._procs == {} and ex._runs == {job_id: run_dir}
    # What was on disk when the one `add` was sent.
    (add,) = seen
    entry = add["entry"]
    assert add["code"] is code
    assert (add["envelope"]["status"], add["envelope"].get("pid")) == ("pending", None)
    assert add["env_file"]
    assert add["libraries"]["entry"] == entry["id"]
    assert sorted(add["libraries"]) == [
        "computer_id",
        "entry",
        "libraries",
        "python",
        "queue",
        "reads",
        "schema_version",
    ]
    # A single job is on no recording; what it reads is the entry's inputs.
    assert add["libraries"]["queue"] == queue_store.queue_id(create=False)
    assert add["libraries"]["reads"] == {
        "inputs": entry["steps"][0]["inputs"],
        "recordings": [],
    }
    # The entry: a single job, one step of the record's kind, one piece.
    assert (entry["kind"], entry["label"], entry["added_from"]) == (
        "job",
        "stand-in analysis",
        "api",
    )
    assert entry["experiment_dir"] == queue_store.experiment_key(queued)
    assert entry["record_before"] is None
    assert entry["launch"] == code.to_launch(runner_modules=("dummy_queued",))
    (step,) = entry["steps"]
    assert (step["kind"], step["module_id"], step["run_id"], step["run_dir"]) == (
        "analysis",
        "detection",
        "det_01",
        "runs/det_01",
    )
    assert step["allowed_gpus"] == [] and step["inputs"] == [
        {"recording_id": "recording_001", "module_id": "tracking", "run_id": "t1"}
    ]
    assert [
        (p["key"], p["recording_id"], p["gpus_wanted"]) for p in step["pieces"]
    ] == [("job", None, 0)]

    # The scheduler starts the worker, with the queue's variables, and the job runs.
    assert _wait_terminal(ex, job_id) == JobStatus.COMPLETE
    ran = code_stand_in.read_json(run_dir / "ran.json")
    assert ran["env"]["DETAIL_QUEUE_ENTRY"] == entry["id"]
    assert (ran["env"]["DETAIL_QUEUE_STEP"], ran["env"]["DETAIL_QUEUE_PIECE"]) == (
        "1",
        "job",
    )
    envelope = rundir.read_envelope(run_dir)
    # The worker wrote its own pid and the GPUs it was given: none, for work on the CPU.
    assert (envelope["pid"], envelope["gpus"]) == (ran["pid"], [])
    assert ran["pid"] != os.getpid()
    # It reported its own end: the entry left at its `finished`, which was answered
    # `ok`. A scheduler that had found the process gone first would refuse it.
    queue = queue_stand_in.wait_queue(
        lambda q: queue_stand_in.entry_of(q, entry["id"]) is None
        and len(q["answers"]) == 2,
        "the job's finished to be applied",
    )
    assert [answer["ok"] for answer in queue["answers"].values()] == [True, True]
    log = (queue_store.queue_dir() / "scheduler.log").read_text(encoding="utf-8-sig")
    assert "refused request" not in log


def test_a_resumed_job_keeps_its_job_json_and_waits_without_its_old_pid(
    queued, monkeypatch
):
    """``entry.resume`` (a resumed training): the ``job.json`` already in the run
    directory is kept, its status goes back to pending and the pid of its earlier
    attempt is removed, so the waiting job never carries the pid of a process that is
    gone. What the resume replaced travels in the entry."""
    run_dir = queued / "runs" / "det_01"
    run_dir.mkdir(parents=True)
    rundir.init_run_dir(run_dir, _detection_job())
    rundir.set_pid(run_dir, 4321)
    rundir.update_payload(run_dir, kept_by_the_runner={"epochs_done": 3})
    rundir.set_status(run_dir, JobStatus.CANCELLED, error="cancelled by user")
    seen = _adds_seen(monkeypatch, run_dir)
    before = {"status": "cancelled", "job_status": "cancelled", "libraries": None}
    ex = LocalExecutor(queued, runner_modules=("dummy_queued",), poll_interval=0.02)

    job_id = ex.submit(
        _detection_job(),
        code=code_stand_in.session_copy(),
        entry=_entry_spec(queued, resume=True, record_before=before),
    )

    (add,) = seen
    assert (add["envelope"]["status"], "pid" in add["envelope"]) == ("pending", False)
    assert add["envelope"]["kept_by_the_runner"] == {"epochs_done": 3}
    assert add["entry"]["record_before"] == before
    assert _wait_terminal(ex, job_id) == JobStatus.COMPLETE


def _no_scheduler_answers(monkeypatch):
    """Stand in for the scheduler: none is started, and the wait for an answer is
    short. The request stays in the folder, as it does when no scheduler answers."""
    monkeypatch.setattr(queue_store, "ensure_scheduler", lambda code=None: None)
    monkeypatch.setattr(queue_store, "ANSWER_WAIT_S", 0.05)


def test_an_add_that_nothing_answers_says_the_run_was_added(queued, monkeypatch):
    _no_scheduler_answers(monkeypatch)
    ex = LocalExecutor(queued, runner_modules=("dummy_queued",), poll_interval=0.02)
    log = queue_store.queue_dir(create=False) / "scheduler.log"

    with pytest.raises(QueueNotAnsweringError) as refused:
        ex.submit(
            _detection_job(),
            code=code_stand_in.session_copy(),
            entry=_entry_spec(queued),
        )

    assert str(refused.value) == (
        "stand-in analysis was added, but the queue on this computer has not answered "
        "yet. It starts once the queue answers: do not add it again. See "
        f"{log} for why."
    )
    # The run stays as it was added: pending, its request and its environment kept for
    # the scheduler that will apply it, and found by its run through the request.
    run_dir = queued / "runs" / "det_01"
    assert rundir.read_status(run_dir) == JobStatus.PENDING
    (request,) = queue_store.request_paths()
    entry = queue_store.read_request(request)["body"]
    assert (queue_store.queue_dir() / "env" / f"{entry['id']}.json").is_file()
    assert queue_store.find_entry(queued, "analysis", "det_01") == entry
    assert queue_store.entry_of_run_dir(run_dir) == entry


def _answering(monkeypatch, ok: bool, message: str | None = None) -> list[str]:
    """Stand in for the scheduler: none is started, and when the sender first looks for
    its answer, a ``queue.json`` appears that holds it. Returns the kinds of the
    requests that were answered."""
    answered: list[str] = []

    def answer(_seconds: float) -> None:
        (request,) = queue_store.request_paths()
        sent = queue_store.read_request(request)
        answered.append(sent["kind"])
        answers = {sent["id"]: {"ok": ok, "message": message, "at": "now"}}
        (queue_store.queue_dir() / "queue.json").write_text(
            json.dumps({"schema_version": 1, "entries": [], "answers": answers}),
            encoding="utf-8",
        )

    monkeypatch.setattr(queue_store, "ensure_scheduler", lambda code=None: None)
    monkeypatch.setattr(queue_store, "_sleep", answer)
    return answered


def test_a_refused_add_raises_the_schedulers_words_and_leaves_no_environment_file(
    queued, monkeypatch
):
    """An older Detail's scheduler, still finishing its work, refuses the ``add``."""
    message = (
        "The queue on this computer is run by an older Detail that is still finishing "
        "its work. Add this again when that work is done."
    )
    _answering(monkeypatch, False, message)
    ex = LocalExecutor(queued, runner_modules=("dummy_queued",), poll_interval=0.02)

    with pytest.raises(QueueRefusedError) as refused:
        ex.submit(
            _detection_job(),
            code=code_stand_in.session_copy(),
            entry=_entry_spec(queued),
        )

    assert str(refused.value) == message
    assert list((queue_store.queue_dir() / "env").iterdir()) == []


# The class: an error that does not say whether the run was added. `add_run` writes the
# entry's environment, the libraries reference and the request, then makes sure a
# scheduler runs and waits. An error raised once the request is written leaves a run
# that is queued and will start: raised as it was, it read as a failed launch and
# invited a second one. An error raised before leaves nothing, and the caller's record
# must not stay `pending`. So what `add_run` raises says which of the two it is.
def test_an_add_whose_scheduler_cannot_be_started_says_the_run_was_added(
    queued, monkeypatch
):
    """The request is written, and then no scheduler can be started for it."""

    def cannot_start(folder, *, code):
        raise OSError("[Errno 11] Resource temporarily unavailable")

    monkeypatch.setattr(local_mod, "start_scheduler", cannot_start)
    ex = LocalExecutor(queued, runner_modules=("dummy_queued",), poll_interval=0.02)
    log = queue_store.queue_dir(create=False) / "scheduler.log"

    with pytest.raises(QueueNotAnsweringError) as refused:
        ex.submit(
            _detection_job(),
            code=code_stand_in.session_copy(),
            entry=_entry_spec(queued),
        )

    assert str(refused.value) == (
        "stand-in analysis was added, but the queue on this computer has not answered "
        "yet. It starts once the queue answers: do not add it again. See "
        f"{log} for why."
    )
    # Why no scheduler answers is kept, for whoever reads the traceback.
    cause = refused.value.__cause__
    assert type(cause) is OSError
    assert str(cause) == "[Errno 11] Resource temporarily unavailable"
    # The run is queued: its request and its environment wait for the next scheduler.
    run_dir = queued / "runs" / "det_01"
    assert rundir.read_status(run_dir) == JobStatus.PENDING
    (request,) = queue_store.request_paths()
    entry = queue_store.read_request(request)["body"]
    assert (queue_store.queue_dir() / "env" / f"{entry['id']}.json").is_file()
    assert queue_store.entry_of_run_dir(run_dir) == entry


def test_an_add_whose_answer_cannot_be_read_says_the_run_was_added(queued, monkeypatch):
    """A queue file a newer Detail wrote stops the wait for the answer, after the
    request was written: the same, with that refusal as the cause."""
    monkeypatch.setattr(queue_store, "ensure_scheduler", lambda code=None: None)
    (queue_store.queue_dir() / "queue.json").write_text(
        json.dumps({"schema_version": 99, "entries": [], "answers": {}}),
        encoding="utf-8",
    )
    entry = queue_stand_in.run_entry(queued, ("recording_001",))
    run_dir = queue_stand_in.make_run_dirs(entry)

    with pytest.raises(QueueNotAnsweringError, match="was added, but") as refused:
        local_mod.add_run(run_dir, entry, code=code_stand_in.session_copy())

    assert isinstance(refused.value.__cause__, NewerFormatError)
    (request,) = queue_store.request_paths()
    assert queue_store.read_request(request)["body"] == entry
    assert (queue_store.queue_dir() / "env" / f"{entry['id']}.json").is_file()


def test_an_add_whose_request_cannot_be_read_back_says_the_run_was_added(
    queued, monkeypatch
):
    """No scheduler could be started, and another program has the request open, so it
    cannot be told whether it is this ``add``. It is taken for added: undone, the run
    would start with no record."""
    held = contextlib.ExitStack()

    def not_started(code=None):
        (request,) = queue_store.request_paths()
        held.enter_context(read_refused(request))
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(queue_store, "ensure_scheduler", not_started)
    entry = queue_stand_in.run_entry(queued, ("recording_001",))
    run_dir = queue_stand_in.make_run_dirs(entry)
    with held:
        with pytest.raises(QueueNotAnsweringError, match="was added, but"):
            local_mod.add_run(run_dir, entry, code=code_stand_in.session_copy())
    assert (queue_store.queue_dir() / "env" / f"{entry['id']}.json").is_file()


@pytest.mark.parametrize("fails", ["the reference", "the request"])
def test_an_add_that_fails_before_its_request_is_written_leaves_nothing_and_says_so(
    queued, monkeypatch, fails
):
    """Nothing was added: the error is raised as it was, and the entry's environment
    file, which nothing will ever read, is deleted. The caller undoes its record."""

    def disk_full(*_args, **_kwargs):
        raise OSError("[Errno 28] No space left on device")

    if fails == "the reference":
        monkeypatch.setattr(run_facts, "record_libraries", disk_full)
    else:
        monkeypatch.setattr(queue_store, "send_request", disk_full)
    monkeypatch.setattr(
        queue_store,
        "ensure_scheduler",
        lambda code=None: pytest.fail("no request was written to start one for"),
    )
    code = code_stand_in.session_copy()
    entry = queue_stand_in.run_entry(queued, ("recording_001",))
    queue_stand_in.env_file(entry).unlink()  # the stand-in's: `add_run` saves its own
    run_dir = queue_stand_in.make_run_dirs(entry)
    env_written = []
    write_launch_env = queue_store.write_launch_env

    def write_and_note(entry_id):
        path = write_launch_env(entry_id)
        env_written.append(path.is_file())
        return path

    monkeypatch.setattr(queue_store, "write_launch_env", write_and_note)

    with pytest.raises(OSError) as failed:
        local_mod.add_run(run_dir, entry, code=code)

    assert type(failed.value) is OSError
    assert str(failed.value) == "[Errno 28] No space left on device"
    assert queue_store.request_paths() == []
    # The environment file is the last thing written before the request. Where the
    # reference failed there was none yet; where the request did, the file was there,
    # and is gone: nothing will ever read it.
    assert env_written == ([True] if fails == "the request" else [])
    assert list((queue_store.queue_dir() / "env").iterdir()) == []


def test_add_run_writes_the_reference_then_the_environment_and_returns_the_entrys_id(
    queued, monkeypatch
):
    """A run that a coordinator runs is added by ``add_run``: the same steps as for a
    single job, on the run's own folder, and nothing is started.

    **The environment file comes last before the request**, with nothing slow between
    the two: a scheduler that starts takes an environment file that no ``add`` names
    for five seconds as a killed launch's, and deletes it
    (``test_scheduler.py::test_a_launch_that_is_slow_before_its_add_does_not_lose_its_environment_file``).
    """
    code = code_stand_in.session_copy()
    entry = queue_stand_in.run_entry(queued, ("recording_001", "recording_002"))
    run_dir = queue_stand_in.make_run_dirs(entry)
    order = _answering(monkeypatch, True)
    write_launch_env = queue_store.write_launch_env
    record_libraries = run_facts.record_libraries

    def write_and_note(entry_id):
        order.append("environment")
        return write_launch_env(entry_id)

    def record_and_note(path, **kwargs):
        order.append("reference")
        return record_libraries(path, **kwargs)

    monkeypatch.setattr(queue_store, "write_launch_env", write_and_note)
    monkeypatch.setattr(run_facts, "record_libraries", record_and_note)
    monkeypatch.setattr(
        local_mod,
        "start_detached",
        lambda *_a, **_k: pytest.fail("add_run started a process"),
    )

    assert local_mod.add_run(run_dir, entry, code=code) == entry["id"]

    assert order == ["reference", "environment", "add"]
    reference = run_facts.read_libraries(run_dir / run_facts.LIBRARIES_FILENAME)
    assert reference["entry"] == entry["id"]
    # Where the run waits, for another account of this computer: this computer, this
    # queue's id and what the run will read. No name of a person or an account.
    assert {name: reference[name] for name in run_facts.WAITS_MEMBERS} == {
        "computer_id": el.computer_id(),
        "queue": queue_store.queue_id(create=False),
        "reads": {"inputs": [], "recordings": ["recording_001", "recording_002"]},
    }
    assert not local_mod.another_accounts(run_dir)  # this account added it
    (request,) = queue_store.request_paths()
    assert queue_store.read_request(request)["body"] == entry
    assert (queue_store.queue_dir() / "env" / f"{entry['id']}.json").is_file()


# --------------------------------------------------------------------------- #
# a run that waits in another account's queue on this computer
# --------------------------------------------------------------------------- #
def _reference(run_dir: Path, **members) -> Path:
    """A libraries reference in ``run_dir`` with those members beside the libraries."""
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / run_facts.LIBRARIES_FILENAME
    run_facts.copy_libraries(
        path, {"python": "3.12.0", "libraries": {}, **members}, entry="q3f9a1c"
    )
    return path


_READS = {
    "inputs": [{"recording_id": None, "module_id": "model", "run_id": "model_002"}],
    "recordings": ["recording_001"],
}
_ELSEWHERE = "0a0b0c0d0e0f0a0b"


def _waits_in(queue: str, computer_id: str | None = None) -> dict:
    return {
        "computer_id": el.computer_id() if computer_id is None else computer_id,
        "queue": queue,
        "reads": _READS,
    }


def test_a_run_whose_reference_names_another_queue_of_this_computer_is_another_accounts(
    tmp_path,
):
    """The one rule every reconciler, every handle and every delete asks."""
    own = queue_store.queue_id()
    run_dir = tmp_path / "experiment" / "runs" / "run_001"
    _reference(run_dir, **_waits_in(_ELSEWHERE))
    assert local_mod.another_accounts(run_dir) is True
    assert local_mod.another_accounts_reads(run_dir) == _READS
    assert local_mod._queue_lists(run_dir) is True  # so no backstop fails it

    _reference(run_dir, **_waits_in(own))  # this account's own queue
    assert local_mod.another_accounts(run_dir) is False
    assert local_mod.another_accounts_reads(run_dir) is None
    assert local_mod._queue_lists(run_dir) is False


def test_an_account_that_never_added_a_run_still_tells_another_accounts(tmp_path):
    """It has no queue folder and so no id: every queue a reference names is another."""
    run_dir = tmp_path / "experiment" / "runs" / "run_001"
    _reference(run_dir, **_waits_in(_ELSEWHERE))
    assert queue_store.queue_id(create=False) is None
    assert local_mod.another_accounts(run_dir) is True
    assert not queue_store.queue_dir(create=False).exists()  # and asking made nothing


@pytest.mark.parametrize(
    "members",
    [
        {},
        {"computer_id": "7e577e577e57"},
        {"queue": _ELSEWHERE},
        {"computer_id": "7e577e577e57", "queue": None, "reads": _READS},
        {"computer_id": "7e577e577e57", "queue": "", "reads": _READS},
        {"computer_id": None, "queue": _ELSEWHERE, "reads": _READS},
    ],
    ids=[
        "none of the members",
        "no queue",
        "no computer",
        "a null queue",
        "an empty queue",
        "a null computer",
    ],
)
def test_a_reference_that_does_not_say_where_its_run_waits_is_this_accounts_own(
    tmp_path, members
):
    """Written before a reference said it: read as before, as this account's."""
    queue_store.queue_id()
    run_dir = tmp_path / "experiment" / "analysis" / "an_01"
    _reference(run_dir, **members)
    assert local_mod.another_accounts(run_dir) is False
    assert local_mod.another_accounts_reads(run_dir) is None


def test_a_run_of_another_computers_queue_is_not_another_accounts(tmp_path):
    """After a take-over the old computer's waiting runs are failed here as ``not in
    the queue``, as before: nothing on this computer waits for them."""
    run_dir = tmp_path / "experiment" / "runs" / "run_001"
    _reference(run_dir, **_waits_in(_ELSEWHERE, computer_id="0ther0c0mput"))
    assert local_mod.another_accounts(run_dir) is False
    assert local_mod.another_accounts_reads(run_dir) is None


def test_a_run_folder_with_no_reference_or_one_that_cannot_be_read_is_this_accounts_own(
    tmp_path,
):
    run_dir = tmp_path / "experiment" / "runs" / "run_001"
    assert local_mod.another_accounts(run_dir) is False  # no folder at all
    run_dir.mkdir(parents=True)
    assert local_mod.another_accounts(run_dir) is False  # no reference
    (run_dir / run_facts.LIBRARIES_FILENAME).write_text(
        "schema_version: 1\nqueue: [cut sho", encoding="utf-8"
    )
    assert local_mod.another_accounts(run_dir) is False
    assert local_mod.another_accounts_reads(run_dir) is None


def test_with_no_computer_id_no_run_is_another_accounts(tmp_path, monkeypatch):
    run_dir = tmp_path / "experiment" / "runs" / "run_001"
    _reference(run_dir, **_waits_in(_ELSEWHERE))

    def no_id():
        raise el.ComputerIdError("no machine id")

    monkeypatch.setattr(el, "computer_id", no_id)
    assert local_mod.another_accounts(run_dir) is False


def test_when_this_queues_own_id_cannot_be_read_a_run_of_some_queue_is_left_alone(
    tmp_path,
):
    """It cannot be told whether the queue the reference names is this one. As with a
    queue file that cannot be read, nothing is failed while that lasts."""
    run_dir = tmp_path / "experiment" / "runs" / "run_001"
    _reference(run_dir, **_waits_in(_ELSEWHERE))
    id_file = queue_store.queue_dir() / queue_store.QUEUE_ID_FILENAME
    id_file.write_text("schema_version: 1\n", encoding="utf-8")
    assert local_mod.another_accounts(run_dir) is True
    assert id_file.read_text(encoding="utf-8-sig") == "schema_version: 1\n"


@pytest.mark.parametrize(
    "reads, read",
    [
        (None, {"inputs": [], "recordings": []}),
        ({"inputs": "det_01", "recordings": None}, {"inputs": [], "recordings": []}),
        (
            {"inputs": [_READS["inputs"][0], "det_01"], "recordings": ["r1", 2]},
            {"inputs": _READS["inputs"], "recordings": ["r1"]},
        ),
        ({"from_a_later_detail": 1}, {"inputs": [], "recordings": []}),
    ],
    ids=["no reads", "not lists", "mixed", "other keys"],
)
def test_what_another_accounts_run_reads_is_taken_by_name_and_by_type(
    tmp_path, reads, read
):
    """A newer Detail may write more: what this one does not know is passed over."""
    run_dir = tmp_path / "experiment" / "runs" / "run_001"
    waits = {**_waits_in(_ELSEWHERE), "reads": reads}
    _reference(run_dir, **waits)
    assert local_mod.another_accounts(run_dir) is True
    assert local_mod.another_accounts_reads(run_dir) == read


@pytest.mark.parametrize(
    "kind, surface", [("app", "gui"), ("command", "cli"), ("script", "api")]
)
def test_an_entry_says_which_surface_added_it(kind, surface, monkeypatch):
    monkeypatch.setattr(el, "_kind", kind)
    assert local_mod.added_from() == surface


def test_a_stand_in_coordinator_starts_from_the_copy_with_its_runs_reference(tmp_path):
    """``code_stand_in.start_coordinator``: what the scheduler does for a run it gives
    something to, for a test of a coordinator alone."""
    folder = _env_probe(tmp_path)
    run_dir = tmp_path / "experiment" / "runs" / "run_001"
    run_dir.mkdir(parents=True)
    out = run_dir / "env.json"
    (folder / "probe_coordinator.py").write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "keep = ('DETAIL_EXPERIMENT_DIR', 'DETAIL_RUNNER_MODULES', 'DETAIL_CODE_COPY')\n"
        "(Path(sys.argv[1]) / 'env.json').write_text(\n"
        "    json.dumps({k: os.environ.get(k) for k in keep}), encoding='utf-8')\n",
        encoding="utf-8",
    )
    code = code_stand_in.session_copy()
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PYTHONPATH", str(folder))
        proc = code_stand_in.start_coordinator(
            run_dir, ("mod_a",), entrypoint="probe_coordinator", code=code
        )
    code_stand_in.wait_for_coordinator(proc)

    assert proc.returncode == 0 and proc not in code_stand_in._coordinators
    assert _probe_result(out) == {
        "DETAIL_EXPERIMENT_DIR": str(tmp_path / "experiment"),
        "DETAIL_RUNNER_MODULES": "mod_a",
        "DETAIL_CODE_COPY": str(code.root),
    }
    reference = run_facts.read_libraries(run_dir / run_facts.LIBRARIES_FILENAME)
    assert reference["entry"] is None
    assert (run_dir / rundir.COORDINATOR_LOG_FILENAME).is_file()
