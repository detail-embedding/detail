"""Opening an experiment holds it; launching needs it; reading takes nothing (#190).

**What is checked.** DESIGN_PLAN §15: `Experiment.open`, `create`, `import_archive` and `hold`
take the experiment lock; `read_only=True` and the bare constructor take nothing. Every launch
method calls `require_experiment_lock` first, so a launch on a computer that does not hold the
experiment is refused before anything is written. §6: a detached job is told its experiment
and holds it itself; a worker or coordinator whose hold is lost or refused stops without
writing; reconcile writes only where the experiment is held.

A second computer is `tests/lock_stand_in.py`. The launch table below is §15's table: a new
launch method is added to both.

**The class: a step that deletes the whole experiment, which the lock's rule about writing
does not reach.** The lock is held by whoever opened the experiment and asked for by every
launch, so a write is covered by one or the other. A step that removes the folder is neither:
it needs no open, and it takes the lock folder with it. An import that replaces an experiment
asked the lock first (#190); `Experiment.delete` did not, so `Experiment(dir).delete()` on a
second computer removed an experiment the first was working in (found reviewing #267). Both
call `refuse_if_held_elsewhere`, and both let go of this process's own hold afterwards, or
the next experiment made at that path waits `UNREADABLE_WAIT_S` for a lock.yaml that is gone.
Swept: every `rmtree` and rename in `detail/`; these two are the only ones that take a whole
experiment, and nothing renames one.
"""

import ast
import inspect
import textwrap
import threading
import time
from pathlib import Path

import pytest

from detail.api import active
from detail.api.experiment import Experiment
from detail.api.recording import Recording
from detail.core.dataclasses import ComputeTarget
from detail.core.dataclasses import DetectionJob
from detail.core.dataclasses import JobStatus
from detail.core.dataclasses import Prompt
from detail.core.dataclasses import PromptTarget
from detail.core.dataclasses import TextCue
from detail.executor import coordinator
from detail.executor import distill_coordinator
from detail.executor import rundir
from detail.executor import worker
from detail.executor.runners import EXPERIMENT_DIR_ENV
from detail.executor.runners import JOB_RUNNERS
from detail.executor.runners import register_runner
from detail.storage import distill_runs as distill_store
from detail.storage import experiment_lock as el
from detail.storage import export as export_store
from detail.storage import locations
from detail.storage import runs as runs_store
from tests import lock_stand_in as other
from tests import code_stand_in

#: §15's table: the launch methods `require_experiment_lock` guards.
EXPERIMENT_LAUNCHES = (
    "run_processing",
    "retry_run",
    "distill",
    "resume_distill",
    "distill_keypoints",
    "keypoint_dataset",
    "generate_dataset",
    "label_dataset",
    "train_model",
    "resume_training",
    "run_export",
    "run_analysis",
    "run_comparison",
)
LAUNCHES = [("Experiment", name) for name in EXPERIMENT_LAUNCHES] + [
    ("Recording", "run")
]


@pytest.fixture(autouse=True)
def _no_holds_left_behind():
    yield
    other.forget_holds()
    worker._HOLD_LOST.clear()
    worker._JOB_ENDED.clear()


@pytest.fixture
def experiment(tmp_path):
    made = Experiment.create("study", tmp_path)
    made.create_recording("recording_000")
    return made


def _held_by(experiment_dir) -> str | None:
    record = el._read_lock_file(el._lock_path(Path(experiment_dir)))
    return None if record is None else record["computer_id"]


def _mine() -> str:
    return el.computer_id()


# --- open, create, import, hold, close ---------------------------------------- #
def test_create_and_open_take_the_experiment(experiment):
    assert _held_by(experiment.dir) == _mine()
    assert el.held_here(experiment.dir)
    experiment.close()
    assert not el.held_here(experiment.dir)
    experiment.close()  # safe to call twice

    Experiment.open(experiment.dir)
    assert el.held_here(experiment.dir)
    assert Experiment.lock_holder(experiment.dir).state == "here"


def test_the_bare_constructor_and_a_read_only_open_take_nothing(tmp_path):
    made = Experiment.create("study", tmp_path)
    made.close()
    other.forget_holds()
    before = other.tree_bytes(made.dir)

    bare = Experiment(made.dir)
    assert bare.name == "study"
    read = Experiment.open(made.dir, read_only=True)
    assert read.name == "study"

    assert not el.held_here(made.dir)
    assert other.tree_bytes(made.dir) == before
    with pytest.raises(ValueError, match="read_only=True takes nothing"):
        Experiment.open(made.dir, read_only=True, take_over=True)


def test_hold_takes_it_for_an_object_already_built(experiment):
    experiment.close()
    bare = Experiment(experiment.dir)
    assert not el.held_here(bare.dir)
    bare.hold()
    assert el.held_here(bare.dir)


def test_open_refuses_another_computers_experiment_and_takes_over_a_left_open_one(
    experiment,
):
    experiment.close()
    other.forget_holds()
    other.other_takes_over(experiment.dir, age=5)
    with pytest.raises(el.ExperimentInUseError, match="in use on other-pc"):
        Experiment.open(experiment.dir)
    assert Experiment.lock_holder(experiment.dir).computer == "other-pc"

    other.other_takes_over(experiment.dir, age=3600)
    with pytest.raises(el.ExperimentLeftOpenError, match="left open on other-pc"):
        Experiment.open(experiment.dir)
    opened = Experiment.open(experiment.dir, take_over=True)
    assert _held_by(opened.dir) == _mine()


def test_a_forced_open_takes_an_experiment_in_use_and_reports_the_wait(
    experiment, monkeypatch
):
    experiment.close()
    other.forget_holds()
    other.other_takes_over(experiment.dir, age=5)
    monkeypatch.setattr(el, "LOCK_FORCE_WAIT_S", 0.2)
    with pytest.raises(el.ExperimentInUseError, match="in use on other-pc"):
        Experiment.open(experiment.dir, take_over=True)  # take_over alone never forces
    seen = []
    forced = Experiment.force_take_over(
        experiment.dir,
        progress=lambda fraction, message: seen.append((fraction, message)),
    )
    assert forced.name == "study"
    assert _held_by(experiment.dir) == _mine()
    assert seen[-1][0] == 1.0 and "Waiting for other-pc" in seen[-1][1]


def test_import_archive_takes_the_imported_experiment(
    experiment, tmp_path, monkeypatch
):
    archive = experiment.export(tmp_path / "study.tar")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(locations, "experiments_root", lambda: workspace)
    imported = Experiment.import_archive(archive)
    assert imported.dir.parent == workspace
    assert el.held_here(imported.dir)


def _imported_copy(experiment, tmp_path, monkeypatch):
    """An archive of ``experiment`` and its copy in a workspace, held by nothing."""
    archive = experiment.export(tmp_path / "study.tar")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(locations, "experiments_root", lambda: workspace)
    copy = Experiment.import_archive(archive)
    copy.close()
    other.forget_holds()
    return archive, copy.dir


@pytest.mark.parametrize(
    "age,error,text",
    [
        (5, el.ExperimentInUseError, "in use on other-pc"),
        (3600, el.ExperimentLeftOpenError, "left open on other-pc"),
    ],
    ids=["in use", "left open"],
)
def test_an_import_does_not_replace_an_experiment_another_computer_holds(
    experiment, tmp_path, monkeypatch, age, error, text
):
    archive, there = _imported_copy(experiment, tmp_path, monkeypatch)
    other.other_takes_over(there, age=age)
    before = other.tree_bytes(there)
    stages = []
    with pytest.raises(error, match=text):
        Experiment.import_archive(
            archive, replace=True, progress=lambda stage, *_: stages.append(stage)
        )
    assert other.tree_bytes(there) == before
    assert export_store.STAGE_EXTRACTING not in stages, "refused only after the extract"


def test_an_import_asks_again_just_before_it_deletes_what_it_replaces(
    experiment, tmp_path, monkeypatch
):
    archive, there = _imported_copy(experiment, tmp_path, monkeypatch)
    before = {}

    def taken_meanwhile(stage, *_):
        if stage == export_store.STAGE_EXTRACTING and not before:
            other.other_takes_over(there, age=5)
            before.update(other.tree_bytes(there))

    with pytest.raises(el.ExperimentInUseError, match="in use on other-pc"):
        Experiment.import_archive(archive, replace=True, progress=taken_meanwhile)
    assert before, "the import never reported extracting"
    assert other.tree_bytes(there) == before


def test_an_import_replaces_an_experiment_this_process_holds_without_waiting(
    experiment, tmp_path, monkeypatch
):
    archive, there = _imported_copy(experiment, tmp_path, monkeypatch)
    Experiment.open(there)
    # Waiting for the replaced experiment's lock.yaml would wait this long; see it does not.
    monkeypatch.setattr(el, "UNREADABLE_WAIT_S", 60.0)
    start = time.monotonic()
    replaced = Experiment.import_archive(archive, replace=True)
    assert time.monotonic() - start < 30
    assert replaced.dir == there
    assert _held_by(there) == _mine()


@pytest.mark.parametrize(
    "age,error,text",
    [
        (5, el.ExperimentInUseError, "in use on other-pc"),
        (3600, el.ExperimentLeftOpenError, "left open on other-pc"),
    ],
    ids=["in use", "left open"],
)
def test_delete_does_not_remove_an_experiment_another_computer_holds(
    experiment, age, error, text
):
    """The other step that deletes an experiment rather than writing in it. An import that
    replaces one asked first; ``delete`` did not, so a script on a bare ``Experiment(dir)``,
    or the app in the seconds before it notices a take-over, removed the folder another
    computer was working in."""
    other.other_takes_over(experiment.dir, age=age)
    before = other.tree_bytes(experiment.dir)
    with pytest.raises(error, match=text):
        Experiment(experiment.dir).delete()
    assert other.tree_bytes(experiment.dir) == before


def test_delete_removes_an_experiment_this_process_holds_and_forgets_the_hold(
    experiment, tmp_path, monkeypatch
):
    there = experiment.dir
    # A hold left behind waits this long for the deleted lock.yaml when the name is used
    # again (New experiment, right after Delete experiment); see it does not.
    monkeypatch.setattr(el, "UNREADABLE_WAIT_S", 60.0)
    experiment.delete()
    assert not there.exists()
    assert not el.held_here(there)
    start = time.monotonic()
    again = Experiment.create("study", tmp_path)
    assert time.monotonic() - start < 30
    assert again.dir == there
    assert _held_by(there) == _mine()


def test_delete_removes_an_experiment_nothing_holds(experiment):
    experiment.close()
    other.forget_holds()
    Experiment(experiment.dir).delete()
    assert not experiment.dir.exists()


def test_the_api_package_re_exports_the_lock_types():
    import detail.api as api

    assert api.ExperimentInUseError is el.ExperimentInUseError
    assert api.ExperimentLeftOpenError is el.ExperimentLeftOpenError
    assert api.ComputerIdError is el.ComputerIdError
    assert api.LockHolder is el.LockHolder


def test_closing_after_a_lost_hold_writes_nothing(experiment):
    other.other_takes_over(experiment.dir)
    before = other.tree_bytes(el.lock_dir(experiment.dir))
    el.LockKeeper.refresh_all()
    experiment.close()
    assert other.tree_bytes(el.lock_dir(experiment.dir)) == before


# --- every launch path --------------------------------------------------------- #
class _Checked(Exception):
    """Raised by the spy, so the launch stops right after its first call."""


def _launch(experiment, owner, name):
    """Call one launch method with ``None`` for every argument it requires."""
    target = (
        Recording(experiment.dir, "recording_000")
        if owner == "Recording"
        else experiment
    )
    method = getattr(target, name)
    required = [
        p
        for p in inspect.signature(method).parameters.values()
        if p.default is p.empty and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
    ]
    return method(**{p.name: None for p in required})


def test_the_launch_table_names_real_methods():
    for owner, name in LAUNCHES:
        cls = Experiment if owner == "Experiment" else Recording
        assert callable(getattr(cls, name, None)), f"{owner}.{name} does not exist"


@pytest.mark.parametrize("owner,name", LAUNCHES, ids=[f"{o}.{n}" for o, n in LAUNCHES])
def test_every_launch_asks_for_the_lock_before_anything_else(
    experiment, monkeypatch, owner, name
):
    calls = []

    def spy(experiment_dir):
        calls.append(Path(experiment_dir))
        raise _Checked

    monkeypatch.setattr(el, "require_experiment_lock", spy)
    # Every argument is None: the launch can only get as far as its first line.
    with pytest.raises(_Checked):
        _launch(experiment, owner, name)
    assert calls == [experiment.dir]


@pytest.mark.parametrize("owner,name", LAUNCHES, ids=[f"{o}.{n}" for o, n in LAUNCHES])
def test_a_launch_is_refused_and_writes_nothing_when_another_computer_holds(
    experiment, owner, name
):
    experiment.close()
    other.forget_holds()
    other.other_takes_over(experiment.dir, age=5)
    before = other.tree_bytes(experiment.dir)
    with pytest.raises(el.ExperimentInUseError, match="in use on other-pc"):
        _launch(Experiment(experiment.dir), owner, name)
    assert other.tree_bytes(experiment.dir) == before


def test_a_launch_from_a_bare_experiment_takes_a_free_one(experiment, monkeypatch):
    experiment.close()
    other.forget_holds()
    bare = Experiment(experiment.dir)
    with pytest.raises(Exception) as caught:  # noqa: B017, PT011 — any refusal of None
        bare.run_analysis(None, None)
    assert not isinstance(caught.value, el.ExperimentInUseError)
    assert el.held_here(bare.dir), "the launch path did not take the lock"


# --- a detached job holds its experiment --------------------------------------- #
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


@pytest.fixture
def detection_runner():
    """Restore the real ``detection`` runner after a test registers a stand-in."""
    prior = JOB_RUNNERS.get("detection")
    yield
    if prior is not None:
        JOB_RUNNERS["detection"] = prior
    else:
        JOB_RUNNERS.pop("detection", None)


#: What adds a run to the job queue, or starts a detached process: an executor built
#: (`LocalExecutor`), a run that has a coordinator added (`add_run`), a process started
#: (`start_detached`). A call of a method `submit` that is handed the copy (`code=`) counts
#: too: only `LocalExecutor.submit` takes one, and it adds a single job. Their own module
#: (`executor/local.py`) is the mechanism, not a launch, and is not scanned.
_STARTS = {"LocalExecutor", "add_run", "start_detached"}
_REPO = Path(__file__).resolve().parents[2]


def _adds_or_starts(call: ast.Call) -> bool:
    """Whether ``call`` adds a run to the queue or starts a detached process."""
    name = (
        call.func.attr
        if isinstance(call.func, ast.Attribute)
        else getattr(call.func, "id", None)
    )
    if name in _STARTS:
        return True
    return name == "submit" and any(keyword.arg == "code" for keyword in call.keywords)


def _launches(source: str, where: str) -> dict[str, bool]:
    """Each function in ``source`` that adds a run to the queue or starts a detached
    process, and whether it asks for the experiment lock. A method is named
    ``Class.method``; a nested function counts as the function it is in."""
    found = {}

    def visit(body, prefix: str) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                visit(node.body, f"{prefix}{node.name}.")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                calls = [c for c in ast.walk(node) if isinstance(c, ast.Call)]
                if any(map(_adds_or_starts, calls)):
                    asks = any(
                        isinstance(call.func, ast.Attribute)
                        and call.func.attr == "require_experiment_lock"
                        or getattr(call.func, "id", None) == "require_experiment_lock"
                        for call in calls
                    )
                    found[f"{where}::{prefix}{node.name}"] = asks

    visit(ast.parse(source).body, "")
    return found


def test_every_function_that_adds_to_the_queue_asks_for_the_lock():
    """The table above names today's launches; this finds tomorrow's. A function that adds
    a run to the queue is a launch, and asks for the lock itself (§15); so does each start
    form, which starts a worker for a run's coordinator."""
    launches = {}
    for path in sorted((_REPO / "detail").rglob("*.py")):
        rel = path.relative_to(_REPO).as_posix()
        if rel != "detail/executor/local.py":
            launches.update(_launches(path.read_text(encoding="utf-8-sig"), rel))
    assert {
        "detail/api/experiment.py::Experiment.run_processing",
        "detail/api/experiment.py::Experiment._queue_job",
        "detail/api/experiment.py::Experiment._add_distill",
        "detail/api/recording.py::Recording._start",
        "detail/api/keypoint_distill.py::_start_keypoint_dataset",
    } <= set(launches), f"the scan stopped finding launches: {sorted(launches)}"
    assert not [name for name, asks in launches.items() if not asks]


def test_the_launch_scan_would_catch_one_that_does_not_ask():
    planted = textwrap.dedent("""
        class Experiment:
            def run_new_thing(self, job):
                executor = LocalExecutor(self._dir)
                return executor.submit(job, code=code, entry=entry)

            def run_asked(self, job):
                experiment_lock.require_experiment_lock(self.dir)
                return local.add_run(run_dir, entry, code=code)

            def adds_a_run(self, entry):
                return add_run(run_dir, entry, code=code)

            def queues_a_job(self, executor, job):
                return executor.submit(job, code=code, entry=entry)

            def uses_a_pool(self, pool, work):
                return pool.submit(work, 1)

        def helper(experiment):
            def start():
                return local.start_detached("m", [], experiment_dir=experiment.dir)
            return start()
        """)
    assert _launches(planted, "x.py") == {
        "x.py::Experiment.run_new_thing": False,
        "x.py::Experiment.run_asked": True,
        "x.py::Experiment.adds_a_run": False,
        "x.py::Experiment.queues_a_job": False,
        "x.py::helper": False,
    }


# --- a hold that is lost, or refused at start ---------------------------------- #
def test_a_worker_that_loses_its_hold_ends_its_run_cancelled(
    experiment, monkeypatch, detection_runner
):
    # In-process, the worker's give-up would end the test runner itself: the job here stops
    # on its cancel, and the give-up is tested in a real worker (tests/executor/test_local.py).
    monkeypatch.setattr(worker, "LOST_HOLD_EXIT_S", 600.0)
    experiment.close()
    other.forget_holds()
    run_dir = experiment.dir / "runs" / "det_01"
    run_dir.mkdir(parents=True)
    rundir.init_run_dir(run_dir, _detection_job())
    code_stand_in.prepare_run(run_dir, monkeypatch)
    started = threading.Event()

    def runner(job, rd, progress_cb, stop_event):
        started.set()
        stop_event.wait(60)

    register_runner("detection", run_dir_for=_run_dir_for)(runner)
    monkeypatch.setenv(EXPERIMENT_DIR_ENV, str(experiment.dir))
    result = []
    thread = threading.Thread(target=lambda: result.append(worker.main([str(run_dir)])))
    thread.start()
    try:
        assert started.wait(30), "the job never started"
        assert "worker" in Experiment.lock_holder(experiment.dir).kinds
        other.other_takes_over(experiment.dir)
        el.LockKeeper.refresh_all()  # the keeper's next refresh sees the take-over
    finally:
        thread.join(timeout=30)
    assert not thread.is_alive(), "the worker did not stop"
    assert result == [1]
    envelope = rundir.read_envelope(run_dir)
    assert envelope["status"] == JobStatus.CANCELLED.value
    assert "taken over by other-pc" in envelope["error"]


def test_a_worker_refused_at_start_writes_nothing_and_exits_1(
    experiment, monkeypatch, detection_runner
):
    experiment.close()
    other.forget_holds()
    run_dir = experiment.dir / "runs" / "det_01"
    run_dir.mkdir(parents=True)
    rundir.init_run_dir(run_dir, _detection_job())
    code_stand_in.prepare_run(run_dir, monkeypatch)
    register_runner("detection", run_dir_for=_run_dir_for)(
        lambda *a: pytest.fail("a refused worker ran its job")
    )
    other.other_takes_over(experiment.dir, age=5)  # taken while the worker waited
    before = other.tree_bytes(experiment.dir)
    monkeypatch.setenv(EXPERIMENT_DIR_ENV, str(experiment.dir))

    assert worker.main([str(run_dir)]) == 1
    assert other.tree_bytes(experiment.dir) == before


def test_a_worker_started_without_its_experiment_holds_nothing(
    experiment, monkeypatch, detection_runner
):
    experiment.close()
    other.forget_holds()
    run_dir = experiment.dir / "runs" / "det_01"
    run_dir.mkdir(parents=True)
    rundir.init_run_dir(run_dir, _detection_job())
    code_stand_in.prepare_run(run_dir, monkeypatch)
    register_runner("detection", run_dir_for=_run_dir_for)(lambda *a: None)
    monkeypatch.delenv(EXPERIMENT_DIR_ENV, raising=False)
    lock_before = other.tree_bytes(el.lock_dir(experiment.dir))

    assert worker.main([str(run_dir)]) == 0
    assert other.tree_bytes(el.lock_dir(experiment.dir)) == lock_before


def _processing_run(experiment, run_id="run_001"):
    runs_store.write_run(
        experiment.dir,
        run_id,
        {
            "id": run_id,
            "module_id": "detection",
            "recording_ids": [],
            "config": {},
            "per_recording": {},
            "status": "running",
            "created_at": "2026-01-01T00:00:00Z",
        },
    )
    return runs_store.run_dir(experiment.dir, run_id)


def _distill_run(experiment, run_id="distill_001"):
    distill_store.write_run(
        experiment.dir,
        run_id,
        {
            "id": run_id,
            "status": "running",
            "stages": [],
            "created_at": "2026-01-01T00:00:00Z",
        },
    )
    return distill_store.run_dir(experiment.dir, run_id)


COORDINATORS = [
    pytest.param(coordinator, _processing_run, runs_store, id="processing"),
    pytest.param(distill_coordinator, _distill_run, distill_store, id="distill"),
]


@pytest.mark.parametrize("module,make_run,store", COORDINATORS)
def test_a_coordinator_refused_at_start_writes_nothing_and_exits_1(
    experiment, monkeypatch, module, make_run, store
):
    run_dir = make_run(experiment)
    code_stand_in.prepare_run(run_dir, monkeypatch)
    experiment.close()
    other.forget_holds()
    other.other_takes_over(experiment.dir, age=5)
    before = other.tree_bytes(experiment.dir)

    assert module.main([str(run_dir)]) == 1
    assert other.tree_bytes(experiment.dir) == before, (
        "a refused coordinator must not mark the run failed: the experiment is another "
        "computer's"
    )


#: How a real orchestrator ends once its run is cancelled under it: a processing run records
#: itself cancelled; a distill whose stage was cancelled under it records a failure
#: (`_StageFailed`); one that launches its next stage after the loss is refused, and the
#: refusal reaches the coordinator's backstop.
ENDINGS = ("cancelled", "failed", "refused")


@pytest.mark.parametrize("ending", ENDINGS)
@pytest.mark.parametrize("module,make_run,store", COORDINATORS)
def test_a_coordinator_that_loses_its_hold_cancels_its_run_and_says_why(
    experiment, monkeypatch, module, make_run, store, ending
):
    run_dir = make_run(experiment)
    code_stand_in.prepare_run(run_dir, monkeypatch)
    run_id = run_dir.name
    experiment.close()
    other.forget_holds()
    running = threading.Event()

    class _Orchestrator:
        """Stands in for the real orchestrator: runs until its run is cancelled."""

        def __init__(self, held, *args, **kwargs):
            self._experiment = held

        def run(self):
            running.set()
            deadline = time.monotonic() + 60
            while not store.cancel_requested(experiment.dir, run_id):
                assert time.monotonic() < deadline, "the run was never cancelled"
                time.sleep(0.02)
            if ending == "refused":
                _launch(self._experiment, "Experiment", "train_model")
            record = store.read_run(experiment.dir, run_id)
            record["status"] = ending
            if ending == "failed":
                record["error"] = "labeling cancelled: stopped"
            store.write_run(experiment.dir, run_id, record)

    name = "RunOrchestrator" if module is coordinator else "DistillOrchestrator"
    monkeypatch.setattr(module, name, _Orchestrator)
    result = []
    thread = threading.Thread(target=lambda: result.append(module.main([str(run_dir)])))
    thread.start()
    try:
        assert running.wait(30), "the coordinator never started its run"
        assert "coordinator" in Experiment.lock_holder(experiment.dir).kinds
        other.other_takes_over(experiment.dir)
        el.LockKeeper.refresh_all()
    finally:
        thread.join(timeout=60)
    assert result == [1]
    record = store.read_run(experiment.dir, run_id)
    assert record["status"] == "cancelled"
    assert "taken over by other-pc" in record["error"]


# --- reading takes nothing, and reconcile writes only where it is held --------- #
def _stale_distill(experiment):
    """An active distill run whose coordinator is gone: what reconcile would settle."""
    run_dir = _distill_run(experiment)
    runs_store.set_coordinator_pid(
        distill_store.run_dir(experiment.dir, run_dir.name), 99999999
    )
    return run_dir


def test_reading_another_computers_experiment_writes_nothing(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(locations, "experiments_root", lambda: workspace)
    monkeypatch.setattr(
        locations, "list_experiment_dirs", lambda: sorted(workspace.iterdir())
    )
    experiment = Experiment.create("study", workspace)
    _stale_distill(experiment)
    experiment.close()
    other.forget_holds()
    other.other_takes_over(experiment.dir, age=5)
    before = other.tree_bytes(experiment.dir)

    assert [e.dir for e in Experiment.list_all()] == [experiment.dir]
    assert Experiment.listing_all().items[0].name == "study"
    runs = active.list_active()
    assert [run.run_id for run in runs] == ["distill_001"]
    assert runs[0].status == "running", "a reader settled another computer's run"
    assert Experiment.lock_holder(experiment.dir).state == "in_use"
    assert (
        Experiment.runs_in_progress(experiment.dir) == []
    )  # no live run process there
    read = Experiment.open(experiment.dir, read_only=True)
    assert [record["status"] for record in read.distill_runs] == ["running"]

    assert other.tree_bytes(experiment.dir) == before


def test_reconcile_settles_a_stale_run_only_where_the_experiment_is_held(experiment):
    _stale_distill(experiment)
    experiment.close()
    other.forget_holds()
    before = other.tree_bytes(experiment.dir)

    bare = Experiment(experiment.dir)
    record = distill_store.read_run(bare.dir, "distill_001")
    assert bare._reconcile_distill_run(record) is False
    assert bare._reconcile_run({"id": "run_x", "status": "running"}) is False
    assert bare._reconcile_one_recording("recording_000") == 0
    assert bare._reconcile_job_run("analysis", "an_01") is False
    assert bare.reconcile_imports() is None
    assert [r["status"] for r in bare.distill_runs] == ["running"]
    assert other.tree_bytes(experiment.dir) == before

    # The same record, in a process that holds the experiment, is settled: the gate, not the
    # fixture, is why nothing was written above.
    held = Experiment.open(experiment.dir)
    assert [r["status"] for r in held.distill_runs] != ["running"]


def test_runs_in_progress_lists_runs_only_when_a_run_process_is_alive_there(
    experiment,
):
    _stale_distill(experiment)
    experiment.close()
    other.forget_holds()
    other.other_takes_over(experiment.dir, age=5, kind="coordinator")
    runs = Experiment.runs_in_progress(experiment.dir)
    assert [(run.run_id, run.status) for run in runs] == [("distill_001", "running")]

    other.other_takes_over(experiment.dir, age=5, kind="app")
    assert Experiment.runs_in_progress(experiment.dir) == []
