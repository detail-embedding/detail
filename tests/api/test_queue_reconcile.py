"""Reconcile on open and the attach backstops ask the queue first (``DESIGN_PLAN.md`` §6
*Reconcile on open and the attach backstops*).

**The class: a healthy run failed as dead.** A run that waits in the job queue has a
record that says ``pending`` and no process, and a run a restart cut off has a record
that says ``running`` and a process that is gone. Every backstop that fails a record
whose process it cannot find would fail both. So each asks the queue first: a record
this computer's queue lists as unfinished is the queue's to settle, and is left alone.
And the other way round, **nothing waits for ever**: a ``pending`` record that no queue
lists, and whose process never ran, is failed as ``not in the queue``, once it was
last written more than a minute ago. A handle that waits on such a run settles it
itself, so that its ``wait()`` ends.

**The reason the queue kept is copied.** When the scheduler cannot start a run's
process (its copy of the code is gone, say), the entry leaves the queue and the
scheduler keeps why (``queue.json``'s ``not_started``). Failed as ``not in the queue``,
the run would hide that. So a record that is about to be failed is failed with the
kept reason, at once, when the reason is the one of the entry the run was last added
as.

**A stage's job of a listed distill run is the queue's too.** A distill's labeling and
training are a dataset and a model with jobs of their own, which no entry names. While
the queue lists their distill run they are left alone like it.

**A run that waits in another account's queue is that account's to settle** (§6 *Two
accounts on one computer*). There is one queue per user account, and two accounts of
a computer can open one experiment. Neither can read the other's queue, so a run the
other account added is listed by no queue this process can ask: without more, it is
failed as ``not in the queue`` a minute after it was written, by whoever opens the
experiment. The run's libraries reference says which queue it waits in, and a run of
another queue of this computer is left alone by every backstop, at any age. A
reference that names another computer changes nothing: after a take-over that
computer's waiting runs are failed here, as before.

The cases are driven over one table of the backstops (:data:`BACKSTOPS`), so a new
kind of run comes with its case. No scheduler runs here: each test writes
``queue.json`` and the run's record by hand (``tests/queue_files.py``).
"""

from __future__ import annotations

import ast
import concurrent.futures
import inspect
import logging
import textwrap
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

from detail import cli
from detail.api import experiment as api_experiment
from detail.api import queue as api_queue
from detail.api.experiment import Experiment
from detail.api.recording import RecordingRun
from detail.core import atomic
from detail.core.dataclasses import JobStatus
from detail.executor import local
from detail.executor import rundir
from detail.storage import distill_runs as distill_store
from detail.storage import queue_store
from detail.storage import runs as runs_store
from tests import queue_files
from tests import queue_stand_in
from tests.file_handles import read_refused

_NOT_LISTED = "not in the queue"
_REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def experiment(tmp_path) -> Experiment:
    """An experiment this process holds, with one recording."""
    made = Experiment.create("open_field", tmp_path)
    made.create_recording("recording_001")
    return made


@pytest.fixture(autouse=True)
def _nothing_said_yet(monkeypatch):
    """Each test starts as a process that has not yet met a queue file it cannot read."""
    monkeypatch.setattr(api_experiment, "_queue_unreadable", False)


# --------------------------------------------------------------------------- #
# the backstops, as one table
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Backstop:
    """One reconciler, and a run it looks at.

    ``make(experiment, state)`` writes the run's record as it is while it waits
    (``state`` ``waiting``: ``pending``, no process yet) or after a restart cut it off
    (``cut_off``: ``running``, its process gone), and returns the run's queue entry and
    the file whose age says how long ago the record was written.
    """

    name: str
    make: Callable[[Experiment, str], tuple[dict, Path]]
    reconcile: Callable[[Experiment], object]
    status: Callable[[Experiment], str]
    error: Callable[[Experiment], str | None]
    #: What the backstop says of the cut-off run once the queue no longer lists it.
    gone: str
    #: The handle a person follows the run with, for what its ``waiting`` says; and
    #: ``None`` for one recording's job, which has none of its own and is followed
    #: through its run. It has no default: a new reconciler says which it is.
    handle: Callable[[Experiment], object] | None
    #: What it says of the waiting run then. ``not in the queue``, and only for a
    #: record written more than a minute ago, but for one recording's run: that one is
    #: a job its coordinator started, and is failed as any job whose worker is gone.
    unlisted: str = _NOT_LISTED


def _processing(experiment: Experiment, state: str) -> tuple[dict, Path]:
    path = queue_files.processing_run(
        experiment,
        "run_001",
        ("recording_001",),
        status="pending" if state == "waiting" else "running",
        coordinator_pid=None if state == "waiting" else queue_files.dead_pid(),
    )
    entry = queue_stand_in.run_entry(
        experiment.dir, run_id="run_001", module_id="tracking"
    )
    return entry, path


def _distill(experiment: Experiment, state: str) -> tuple[dict, Path]:
    path = queue_files.distill_run(
        experiment,
        "distill_001",
        status="pending" if state == "waiting" else "running",
        stages={"label": {"status": "pending" if state == "waiting" else "running"}},
    )
    if state == "cut_off":
        runs_store.set_coordinator_pid(
            distill_store.run_dir(experiment.dir, "distill_001"),
            queue_files.dead_pid(),
        )
    entry = queue_stand_in.run_entry(
        experiment.dir,
        run_id="distill_001",
        module_id="distill",
        entry_kind="distill",
        pieces=(("label", None, 1), ("train", None, 1)),
    )
    return entry, path


def _job(kind: str) -> Callable[[Experiment, str], tuple[dict, Path]]:
    def make(experiment: Experiment, state: str) -> tuple[dict, Path]:
        run_dir = queue_files.job_run(
            experiment,
            kind,
            "x_01",
            status="pending" if state == "waiting" else "running",
            pid=None if state == "waiting" else queue_files.dead_pid(),
        )
        return queue_files.job_entry(experiment, kind, "x_01"), run_dir / "job.json"

    return make


def _job_dir(experiment: Experiment, kind: str) -> Path:
    return queue_files.JOB_KINDS[kind][0](experiment.dir, "x_01")


def _job_status(kind: str) -> Callable[[Experiment], str]:
    def status(experiment: Experiment) -> str:
        # The record and the job's envelope end together.
        record = queue_files.job_record(experiment, kind, "x_01")["status"]
        assert record == queue_files.read_job_json(_job_dir(experiment, kind))["status"]
        return record

    return status


def _job_error(kind: str) -> Callable[[Experiment], str | None]:
    def error(experiment: Experiment) -> str | None:
        said = queue_files.read_job_json(_job_dir(experiment, kind))["error"]
        assert queue_files.job_record(experiment, kind, "x_01").get("error") == said
        return said

    return error


def _one_recording(experiment: Experiment, state: str) -> tuple[dict, Path]:
    """One recording's job of a processing run, as its coordinator left it: reserved
    and not yet started by a worker, or running when its worker went."""
    status = "pending" if state == "waiting" else "running"
    job_dir = queue_files.recording_job(
        experiment,
        "recording_001",
        "track_01",
        processing_run_id="run_001",
        status=status,
        pid=None if state == "waiting" else queue_files.dead_pid(),
    )
    entry = queue_stand_in.run_entry(
        experiment.dir, run_id="run_001", module_id="tracking"
    )
    return entry, job_dir / "job.json"


def _recording_job_dir(experiment: Experiment) -> Path:
    return experiment.get_recording("recording_001").dir / "tracking" / "track_01"


_WORKER_GONE = "worker exited without completing"

BACKSTOPS = [
    Backstop(
        name="_reconcile_run",
        make=_processing,
        reconcile=Experiment.reconcile_runs,
        status=lambda e: runs_store.read_run(e.dir, "run_001")["status"],
        error=lambda e: runs_store.read_run(e.dir, "run_001")["per_recording"][
            "recording_001"
        ]["error"],
        gone="interrupted: coordinator gone before launch",
        handle=lambda e: e.attach_run("run_001"),
    ),
    Backstop(
        name="_reconcile_distill_run",
        make=_distill,
        reconcile=Experiment.reconcile_distill_runs,
        status=lambda e: distill_store.read_run(e.dir, "distill_001")["status"],
        error=lambda e: (
            distill_store.read_run(e.dir, "distill_001").get("error")
            or distill_store.read_run(e.dir, "distill_001")["stages"]["label"]["error"]
        ),
        gone="interrupted: coordinator gone (reconciled on open)",
        handle=lambda e: e.attach_distill_run("distill_001"),
    ),
    *(
        Backstop(
            name=f"_reconcile_job_run({kind})",
            make=_job(kind),
            reconcile=Experiment.reconcile_job_runs,
            status=_job_status(kind),
            error=_job_error(kind),
            gone=_WORKER_GONE,
            handle=lambda e, kind=kind: e.attach_job_run(kind, "x_01"),
        )
        for kind in sorted(queue_files.JOB_KINDS)
    ),
    Backstop(
        name="_reconcile_one_recording",
        make=_one_recording,
        reconcile=Experiment.reconcile_recording_runs,
        status=lambda e: queue_files.recording_entry(e, "recording_001", "track_01")[
            "status"
        ],
        error=lambda e: queue_files.read_job_json(_recording_job_dir(e))["error"],
        gone=f"{_WORKER_GONE} (reconciled on open)",
        handle=None,
        unlisted=f"{_WORKER_GONE} (reconciled on open)",
    ),
]

_each = pytest.mark.parametrize("backstop", BACKSTOPS, ids=lambda b: b.name)
_ACTIVE = {"waiting": "pending", "cut_off": "running"}


def test_every_kind_of_single_job_has_its_backstop_here():
    """A new kind in the API's table comes with its case."""
    assert set(queue_files.JOB_KINDS) == set(Experiment._JOB_RUN_KINDS)
    assert {b.name for b in BACKSTOPS if "job_run" in b.name} == {
        f"_reconcile_job_run({kind})" for kind in Experiment._JOB_RUN_KINDS
    }


@_each
@pytest.mark.parametrize("state", ["waiting", "cut_off"])
def test_a_record_the_queue_lists_is_left_alone(experiment, backstop, state):
    """However long ago it was written: it is the queue's to settle."""
    entry, path = backstop.make(experiment, state)
    queue_files.age(path)
    queue_files.write_queue([queue_files.listed(entry)])
    backstop.reconcile(experiment)
    assert backstop.status(experiment) == _ACTIVE[state]


@_each
@pytest.mark.parametrize("state", ["waiting", "cut_off"])
def test_a_run_listed_under_another_name_of_its_folder_is_left_alone(
    experiment, backstop, state
):
    """One folder can have two names that resolving links does not join (another letter
    case on macOS, a share mounted at two places). The run was added under one and its
    experiment is opened by the other: the run's own reference names its entry."""
    entry, path = backstop.make(experiment, state)
    reference = queue_files.waits_in(entry, queue=None)
    queue_files.age(path, reference)
    listed = queue_files.listed(entry)
    listed["experiment_dir"] = str(experiment.dir) + "-by-its-other-name"
    queue_files.write_queue([listed])
    backstop.reconcile(experiment)
    assert backstop.status(experiment) == _ACTIVE[state]


@_each
def test_a_run_listed_only_through_its_waiting_add_is_left_alone(
    experiment, backstop, monkeypatch
):
    """A launch no scheduler has answered yet: only its request names the run."""
    entry, path = backstop.make(experiment, "waiting")
    queue_files.age(path)
    with queue_files.no_scheduler_answers(monkeypatch):
        queue_store.send_request("add", entry)
    backstop.reconcile(experiment)
    assert backstop.status(experiment) == "pending"


@_each
def test_a_cut_off_run_the_queue_no_longer_lists_is_failed_as_before(
    experiment, backstop
):
    entry, _path = backstop.make(experiment, "cut_off")
    queue_files.write_queue([queue_files.listed(entry)])
    backstop.reconcile(experiment)
    assert backstop.status(experiment) == "running"
    queue_files.write_queue([])  # dropped from the queue
    backstop.reconcile(experiment)
    assert backstop.status(experiment) == "failed"
    assert backstop.error(experiment) == backstop.gone


@_each
def test_a_waiting_run_no_queue_lists_is_failed_as_not_in_the_queue(
    experiment, backstop
):
    """Nothing waits for ever: its process never ran, and no queue will start it."""
    entry, path = backstop.make(experiment, "waiting")
    queue_files.write_queue([queue_files.listed(entry)])
    queue_files.age(path)
    backstop.reconcile(experiment)
    assert backstop.status(experiment) == "pending"
    queue_files.write_queue([])  # dropped from the queue
    queue_files.age(path)
    backstop.reconcile(experiment)
    assert backstop.status(experiment) == "failed"
    assert backstop.error(experiment) == backstop.unlisted


_AGED = [b for b in BACKSTOPS if b.unlisted == _NOT_LISTED]


@pytest.mark.parametrize("backstop", _AGED, ids=lambda b: b.name)
def test_a_run_whose_cancel_has_told_the_queue_ends_cancelled(experiment, backstop):
    """A cancel writes its marker, tells the queue, and then ends the record. Whoever
    follows the run may look in between: no queue lists it, and it has not failed. And
    the cancel may itself be stopped there (Ctrl-C, a crash), so a run that has its
    marker is ended, not left to a cancel that may never come back."""
    entry, path = backstop.make(experiment, "waiting")
    folder = Path(entry["experiment_dir"]) / entry["steps"][0]["run_dir"]
    (folder / "cancel").write_text("", encoding="utf-8")
    queue_files.write_queue([])
    backstop.reconcile(experiment)
    assert backstop.status(experiment) == "pending"  # written a moment ago
    queue_files.age(path)
    backstop.reconcile(experiment)
    assert backstop.status(experiment) == "cancelled"


@pytest.mark.parametrize("backstop", _AGED, ids=lambda b: b.name)
def test_a_wait_ends_for_a_run_whose_cancel_was_stopped_half_way(experiment, backstop):
    entry, path = backstop.make(experiment, "waiting")
    folder = Path(entry["experiment_dir"]) / entry["steps"][0]["run_dir"]
    (folder / "cancel").write_text("", encoding="utf-8")
    queue_files.write_queue([])
    queue_files.age(path)
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        pool.submit(backstop.handle(experiment).wait).result(timeout=20)
    assert backstop.status(experiment) == "cancelled"


@pytest.mark.parametrize(
    "run_status, ends",
    [("cancelled", "cancelled"), ("running", "pending"), (None, "cancelled")],
)
def test_an_entry_whose_job_was_never_written_ends_with_its_run(
    experiment, run_status, ends
):
    """A cancel stops a coordinator that has reserved a recording's entry and not yet
    written its job. The entry said ``pending`` for good, and its recording could not be
    deleted. ``None``: the run's record is gone too."""
    if run_status is not None:
        queue_files.processing_run(
            experiment,
            "run_001",
            ("recording_001",),
            status=run_status,
            coordinator_pid=queue_files.dead_pid(),
        )
    folder = queue_files.recording_job(
        experiment,
        "recording_001",
        "track_01",
        processing_run_id="run_001",
        status="pending",
    )
    (folder / "job.json").unlink()
    queue_files.write_queue([])
    experiment.reconcile_recording_runs()
    entry = queue_files.recording_entry(experiment, "recording_001", "track_01")
    assert entry["status"] == ends
    if ends == "cancelled":
        experiment.delete_recording("recording_001")


@pytest.mark.parametrize("backstop", _AGED, ids=lambda b: b.name)
def test_not_in_the_queue_only_for_a_record_last_written_over_a_minute_ago(
    experiment, backstop
):
    """A launch between writing its record and sending its ``add`` is never caught.
    The time is the file's, not the record's ``created_at``: a retry or a resume sets
    an old record back to ``pending``, and these records say they were made long ago."""
    _entry, path = backstop.make(experiment, "waiting")
    backstop.reconcile(experiment)  # written a moment ago, with no queue file at all
    assert backstop.status(experiment) == "pending"
    queue_files.age(path, by_s=queue_store.NOT_LISTED_AFTER_S - 20)
    backstop.reconcile(experiment)
    assert backstop.status(experiment) == "pending"
    queue_files.age(path, by_s=queue_store.NOT_LISTED_AFTER_S + 20)
    backstop.reconcile(experiment)
    assert backstop.status(experiment) == "failed"
    assert backstop.error(experiment) == _NOT_LISTED


def test_a_waiting_run_with_a_coordinator_pid_is_not_one_that_never_ran(experiment):
    """``not in the queue`` is for a run whose coordinator never ran. One that left a
    pid file ran and is gone: it is failed in the words of that."""
    path = queue_files.processing_run(
        experiment,
        "run_001",
        ("recording_001",),
        coordinator_pid=queue_files.dead_pid(),
    )
    queue_files.age(path)
    experiment.reconcile_runs()
    record = runs_store.read_run(experiment.dir, "run_001")
    assert record["status"] == "failed"
    assert record["per_recording"]["recording_001"]["error"] == (
        "interrupted: coordinator gone before launch"
    )


def test_a_single_job_with_a_live_worker_is_not_one_that_never_ran(
    experiment, tmp_path
):
    """A job the queue no longer lists whose worker has just written its pid."""
    run_dir = _job_dir(experiment, "analysis")
    worker = queue_stand_in.sleeper(tmp_path, str(run_dir))
    try:
        queue_files.job_run(experiment, "analysis", "x_01", pid=worker.pid)
        queue_files.age(run_dir / "job.json")
        experiment.reconcile_job_runs()
        assert queue_files.read_job_json(run_dir)["status"] == "pending"
    finally:
        queue_stand_in.stop(worker)


def test_a_retried_runs_recordings_are_failed_with_the_run(experiment):
    """A retry sets each recording it runs again back to ``pending``. Dropped from the
    queue, those end ``failed`` with the run; a recording that finished keeps what it
    has."""
    experiment.create_recording("recording_002")
    path = queue_files.processing_run(
        experiment,
        "run_001",
        ("recording_001", "recording_002"),
        per_recording={
            "recording_001": {"run_id": "track_01", "status": "complete"},
            "recording_002": {"run_id": None, "status": "pending"},
        },
    )
    queue_files.age(path)
    experiment.reconcile_runs()
    record = runs_store.read_run(experiment.dir, "run_001")
    assert record["status"] == "failed"
    assert record["per_recording"] == {
        "recording_001": {"run_id": "track_01", "status": "complete"},
        "recording_002": {"run_id": None, "status": "failed", "error": _NOT_LISTED},
    }


@_each
@pytest.mark.parametrize("state", ["waiting", "cut_off"])
def test_a_queue_file_that_is_gone_for_a_moment_is_not_an_empty_queue(
    experiment, backstop, state, monkeypatch
):
    """On Windows the name can be missing for some milliseconds while the scheduler
    replaces the file. Read then as no queue, the run was failed while it was listed."""
    entry, path = backstop.make(experiment, state)
    queue_files.age(path)
    queue_files.write_queue([queue_files.listed(entry)])
    monkeypatch.setattr(atomic, "_NAME_CAN_BLINK", True)
    real, missed = queue_store._read_queue_file, []

    def read(path):
        if not missed:
            missed.append(path)
            raise FileNotFoundError(path)
        return real(path)

    monkeypatch.setattr(queue_store, "_read_queue_file", read)
    backstop.reconcile(experiment)
    assert missed, "the queue's file was never read"
    assert backstop.status(experiment) == _ACTIVE[state]


@_each
@pytest.mark.parametrize("state", ["waiting", "cut_off"])
def test_a_queue_file_that_cannot_be_read_changes_nothing(experiment, backstop, state):
    """It cannot be told which runs wait, so none is failed this time."""
    _entry, path = backstop.make(experiment, state)
    queue_files.age(path)
    queue_files.spoil_queue()
    backstop.reconcile(experiment)
    assert backstop.status(experiment) == _ACTIVE[state]


def test_a_queue_file_that_cannot_be_read_is_said_once(experiment, caplog):
    for backstop in BACKSTOPS:
        if backstop.make is not _one_recording:  # it shares its run with another case
            backstop.make(experiment, "waiting")
    queue_files.spoil_queue()
    with caplog.at_level(logging.WARNING, logger=api_experiment.__name__):
        experiment.reconcile_runs()
        experiment.reconcile_job_runs()
        experiment.reconcile_distill_runs()
    (said,) = [record.getMessage() for record in caplog.records]
    assert said.startswith("The queue file could not be read (")
    assert "queue.json cannot be read" in said
    assert said.endswith("); waiting runs were left as they are.")
    # Read again, it is said again the next time it cannot be read.
    queue_files.write_queue([])
    experiment.reconcile_runs()
    queue_files.spoil_queue()
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=api_experiment.__name__):
        experiment.reconcile_job_runs()
    assert len(caplog.records) == 1


@_each
@pytest.mark.parametrize("state", ["waiting", "cut_off"])
def test_a_queue_file_whose_read_is_refused_changes_nothing(
    experiment, backstop, state
):
    """Another program has the file open (on Windows, a virus scanner or a backup): it
    answers as a damaged one does, and opening the experiment does not fail."""
    entry, path = backstop.make(experiment, state)
    queue_files.age(path)
    with read_refused(queue_files.write_queue([entry])):
        backstop.reconcile(experiment)
    assert backstop.status(experiment) == _ACTIVE[state]


@_each
def test_a_request_whose_read_is_refused_changes_nothing(
    experiment, backstop, monkeypatch
):
    """The refused request may be the very ``add`` that lists the run."""
    entry, path = backstop.make(experiment, "waiting")
    queue_files.age(path)
    queue_files.write_queue([])
    with queue_files.no_scheduler_answers(monkeypatch):
        queue_store.send_request("add", entry)
    (request,) = queue_store.request_paths()
    with read_refused(request):
        backstop.reconcile(experiment)
    assert backstop.status(experiment) == _ACTIVE["waiting"]


@_each
@pytest.mark.parametrize("state", ["waiting", "cut_off"])
def test_a_process_that_does_not_hold_the_experiment_writes_nothing(
    experiment, backstop, state
):
    """Another computer's queue never has its work failed here: reconcile writes only
    where the experiment is held, listed or not."""
    _entry, path = backstop.make(experiment, state)
    queue_files.age(path)
    queue_files.write_queue([])
    experiment.close()
    backstop.reconcile(experiment)
    assert backstop.status(experiment) == _ACTIVE[state]


# --------------------------------------------------------------------------- #
# the reason the queue kept for a process it could not start
# --------------------------------------------------------------------------- #
_COPY_MISSING = "This run's copy of Detail's code is missing. Start the run again."

_kept = pytest.mark.parametrize("backstop", _AGED, ids=lambda b: b.name)


def _could_not_be_started(
    experiment: Experiment, backstop: Backstop, state: str = "waiting", **row
) -> Path:
    """A run whose process the scheduler could not start: its entry has left the
    queue, which keeps why. ``row`` replaces members of the kept row. Returns the file
    whose age says how long ago the run's record was written."""
    entry, path = backstop.make(experiment, state)
    queue_files.added_as(path.parent, entry)
    kept = queue_files.not_started_row(entry, _COPY_MISSING, **row)
    queue_files.write_queue([], not_started=[kept])
    return path


@_kept
def test_a_run_that_could_not_be_started_is_failed_with_the_kept_reason_at_once(
    experiment, backstop
):
    """Its record was written a moment ago. The queue has said what happened, so the
    minute is not waited, and the reason is not hidden behind ``not in the queue``."""
    _could_not_be_started(experiment, backstop)
    backstop.reconcile(experiment)
    assert backstop.status(experiment) == "failed"
    assert backstop.error(experiment) == _COPY_MISSING


@_kept
def test_a_cut_off_run_that_could_not_be_started_again_says_the_kept_reason(
    experiment, backstop
):
    """A restart took its process, and on the resume the scheduler could not start
    one: the kept reason, in place of the text for a process that is gone."""
    _could_not_be_started(experiment, backstop, "cut_off")
    backstop.reconcile(experiment)
    assert backstop.status(experiment) == "failed"
    assert backstop.error(experiment) == _COPY_MISSING
    assert backstop.error(experiment) != backstop.gone


@_kept
def test_a_listed_run_is_left_alone_whatever_reason_is_kept(experiment, backstop):
    entry, path = backstop.make(experiment, "waiting")
    queue_files.added_as(path.parent, entry)
    queue_files.age(path)
    kept = queue_files.not_started_row(entry, _COPY_MISSING)
    queue_files.write_queue([queue_files.listed(entry)], not_started=[kept])
    backstop.reconcile(experiment)
    assert backstop.status(experiment) == "pending"


_NOT_THIS_RUNS = {
    "the entry of an earlier attempt": {"entry_id": "q_earlier"},
    "another run": {"run_id": "another"},
    "a run of another kind": {"step_kind": "another"},
    "another experiment": {"experiment_dir": "another_experiment"},
}


@_kept
@pytest.mark.parametrize("row", sorted(_NOT_THIS_RUNS))
def test_a_reason_kept_for_something_else_is_not_this_runs(experiment, backstop, row):
    """A run queued again has a new entry, and the row of an earlier attempt says
    nothing about it. Such a run is failed as any that no queue lists."""
    path = _could_not_be_started(experiment, backstop, **_NOT_THIS_RUNS[row])
    backstop.reconcile(experiment)
    assert backstop.status(experiment) == "pending"  # left its minute
    queue_files.age(path)
    backstop.reconcile(experiment)
    assert backstop.status(experiment) == "failed"
    assert backstop.error(experiment) == _NOT_LISTED


@_kept
def test_a_run_with_no_libraries_reference_takes_no_kept_reason(experiment, backstop):
    """The reference is what says which entry the run was added as. Without one, a
    kept row cannot be told to be this attempt's."""
    entry, path = backstop.make(experiment, "waiting")
    kept = queue_files.not_started_row(entry, _COPY_MISSING)
    queue_files.write_queue([], not_started=[kept])
    backstop.reconcile(experiment)
    assert backstop.status(experiment) == "pending"
    queue_files.age(path)
    backstop.reconcile(experiment)
    assert backstop.status(experiment) == "failed"
    assert backstop.error(experiment) == _NOT_LISTED


@_kept
def test_a_record_written_after_its_reference_is_not_failed_at_once(
    experiment, backstop
):
    """A retry writes the record ``pending`` first, and the reference, with its new
    entry, a moment later. In between, the reference still names the entry of the
    earlier attempt, whose reason is still kept. That is a launch about to send its
    ``add``: it is left its minute, like any other."""
    entry, path = backstop.make(experiment, "waiting")
    reference = queue_files.added_as(path.parent, entry)
    queue_files.age(reference, by_s=30)  # written by the earlier attempt
    kept = queue_files.not_started_row(entry, _COPY_MISSING)
    queue_files.write_queue([], not_started=[kept])
    backstop.reconcile(experiment)
    assert backstop.status(experiment) == "pending"
    # No ``add`` came in a minute, and the reference still names that entry.
    queue_files.age(reference, by_s=7200)
    queue_files.age(path)
    backstop.reconcile(experiment)
    assert backstop.status(experiment) == "failed"
    assert backstop.error(experiment) == _COPY_MISSING


def test_a_distill_cut_off_between_its_stages_has_the_kept_reason_in_its_record(
    experiment,
):
    """Its labeling had finished and its training had not started, so no stage is
    active to carry the reason: the run's own error says it."""
    path = queue_files.distill_run(
        experiment,
        "distill_001",
        status="running",
        stages={"label": {"status": "complete", "dataset_id": "dataset_001"}},
    )
    runs_store.set_coordinator_pid(
        distill_store.run_dir(experiment.dir, "distill_001"), queue_files.dead_pid()
    )
    entry = queue_stand_in.run_entry(
        experiment.dir,
        run_id="distill_001",
        module_id="distill",
        entry_kind="distill",
        pieces=(("train", None, 1),),
    )
    queue_files.added_as(path.parent, entry)
    kept = queue_files.not_started_row(entry, _COPY_MISSING)
    queue_files.write_queue([], not_started=[kept])
    experiment.reconcile_distill_runs()
    record = distill_store.read_run(experiment.dir, "distill_001")
    assert record["status"] == "failed"
    assert record["error"] == _COPY_MISSING
    assert record["stages"]["label"] == {
        "status": "complete",
        "dataset_id": "dataset_001",
    }


# --------------------------------------------------------------------------- #
# a stage's job of a listed distill run is the queue's too
# --------------------------------------------------------------------------- #
#: A single job's kind → the distill stage it can be, and the member of the stage
#: that names it in the distill's record.
_STAGES = {"dataset": ("label", "dataset_id"), "model": ("train", "model_id")}

_stage = pytest.mark.parametrize("kind", sorted(_STAGES))


def _stage_job(experiment: Experiment, kind: str, state: str) -> tuple[dict, Path]:
    """A distill run in its labeling (``dataset``) or its training (``model``). Its
    record names the stage's job, ``x_01``, as its coordinator writes it once it has
    started the job. The job is between its ``job.json`` and its worker's pid
    (``waiting``), or was running when a restart took its worker (``cut_off``).
    Returns the distill's entry and the job's ``job.json``."""
    stage, id_field = _STAGES[kind]
    run_dir = queue_files.job_run(
        experiment,
        kind,
        "x_01",
        status="pending" if state == "waiting" else "running",
        pid=None if state == "waiting" else queue_files.dead_pid(),
    )
    queue_files.distill_run(
        experiment,
        "distill_001",
        status="running",
        stages={stage: {"status": "running", id_field: "x_01"}},
    )
    entry = queue_stand_in.run_entry(
        experiment.dir,
        run_id="distill_001",
        module_id="distill",
        entry_kind="distill",
        pieces=(("label", None, 1), ("train", None, 1)),
    )
    return entry, run_dir / "job.json"


@_stage
@pytest.mark.parametrize("state", ["waiting", "cut_off"])
def test_a_stage_job_of_a_listed_distill_run_is_left_alone(experiment, kind, state):
    """No entry names the dataset or the model: the entry's step names the distill
    run. A slow start past the minute, or a restart, must not have the job failed
    under the run that owns it. Once the queue no longer lists the distill run, the
    job is settled as before."""
    entry, path = _stage_job(experiment, kind, state)
    queue_files.age(path)
    queue_files.write_queue([queue_files.listed(entry, state="running")])
    experiment.reconcile_job_runs()
    assert _job_status(kind)(experiment) == _ACTIVE[state]
    queue_files.write_queue([])
    experiment.reconcile_job_runs()
    assert _job_status(kind)(experiment) == "failed"
    assert _job_error(kind)(experiment) == (
        _NOT_LISTED if state == "waiting" else _WORKER_GONE
    )


@_stage
def test_a_listed_distill_run_protects_only_the_jobs_its_record_names(experiment, kind):
    entry, path = _stage_job(experiment, kind, "cut_off")
    another = queue_files.job_run(
        experiment, kind, "x_02", status="running", pid=queue_files.dead_pid()
    )
    queue_files.write_queue([queue_files.listed(entry, state="running")])
    experiment.reconcile_job_runs()
    assert queue_files.read_job_json(path.parent)["status"] == "running"
    assert queue_files.read_job_json(another)["status"] == "failed"
    assert queue_files.read_job_json(another)["error"] == _WORKER_GONE


def test_a_recordings_job_of_a_listed_run_is_left_alone_by_every_reconciler(
    experiment,
):
    """One recording's job between its ``job.json`` and its worker's pid: its
    ``recording.yaml`` entry names its run, and that is what the queue is asked
    about. No reconciler of the open fails it while the run is listed."""
    entry, path = _one_recording(experiment, "waiting")
    run = queue_files.processing_run(
        experiment,
        "run_001",
        ("recording_001",),
        status="running",
        per_recording={"recording_001": {"run_id": "track_01", "status": "pending"}},
    )
    queue_files.age(path, run)
    queue_files.write_queue([queue_files.listed(entry, state="running")])

    def open_reconciles() -> tuple[str, str, str]:
        experiment.reconcile_runs()
        experiment.reconcile_job_runs()
        experiment.reconcile_distill_runs()
        experiment.reconcile_recording_runs()
        told = queue_files.recording_entry(experiment, "recording_001", "track_01")
        return (
            told["status"],
            queue_files.read_job_json(path.parent)["status"],
            runs_store.read_run(experiment.dir, "run_001")["status"],
        )

    assert open_reconciles() == ("pending", "pending", "running")
    queue_files.write_queue([])  # the rule is the listing: without it, it is failed
    assert open_reconciles()[:2] == ("failed", "failed")


# --------------------------------------------------------------------------- #
# the attach backstops: a listed run keeps being polled
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Attached:
    """One attach backstop: a handle's poll loop that fails a run once its process
    looks gone. ``follow(experiment)`` returns the call that follows the run to its
    end; ``finish(experiment)`` ends the run as its own process would."""

    name: str
    run: Backstop
    follow: Callable[[Experiment], Callable[[], object]]
    finish: Callable[[Experiment], object]
    gone: str
    status: Callable[[Experiment], str] | None = None
    error: Callable[[Experiment], str | None] | None = None


def _follow_processing(experiment: Experiment):
    handle = experiment.attach_run("run_001")
    handle._poll = 0.01
    return handle.wait


def _finish_processing(experiment: Experiment) -> None:
    record = runs_store.read_run(experiment.dir, "run_001")
    runs_store.write_run(experiment.dir, "run_001", {**record, "status": "complete"})


def _follow_distill(experiment: Experiment):
    handle = experiment.attach_distill_run("distill_001")
    handle._poll = 0.01
    return handle.wait


def _finish_distill(experiment: Experiment) -> None:
    record = distill_store.read_run(experiment.dir, "distill_001")
    distill_store.write_run(
        experiment.dir, "distill_001", {**record, "status": "complete"}
    )


def _follow_job(kind: str):
    def follow(experiment: Experiment):
        handle = experiment.attach_job_run(kind, "x_01")
        handle._poll = 0.01
        return handle.wait

    return follow


def _finish_job(kind: str):
    def finish(experiment: Experiment) -> None:
        rundir.set_status(_job_dir(experiment, kind), JobStatus.COMPLETE)

    return finish


def _follow_in_the_executor(experiment: Experiment):
    """The executor's own poll of a job this process did not start: what the handle a
    launch returns waits through."""
    executor = local.LocalExecutor(experiment.dir, poll_interval=0.01)
    executor._runs["x_01"] = _job_dir(experiment, "analysis")
    executor._queued["x_01"] = ("analysis", "x_01")  # as its submit leaves it
    return lambda: list(executor.stream_progress("x_01"))


def _envelope(member: str) -> Callable[[Experiment], str]:
    return lambda e: queue_files.read_job_json(_job_dir(e, "analysis"))[member]


_BY_NAME = {backstop.name: backstop for backstop in BACKSTOPS}

ATTACHED = [
    Attached(
        name="AttachedRun.progress",
        run=_BY_NAME["_reconcile_run"],
        follow=_follow_processing,
        finish=_finish_processing,
        gone=_BY_NAME["_reconcile_run"].gone,
    ),
    Attached(
        name="AttachedDistillRun.progress",
        run=_BY_NAME["_reconcile_distill_run"],
        follow=_follow_distill,
        finish=_finish_distill,
        gone=_BY_NAME["_reconcile_distill_run"].gone,
    ),
    *(
        Attached(
            name=f"AttachedJobRun.progress({kind})",
            run=_BY_NAME[f"_reconcile_job_run({kind})"],
            follow=_follow_job(kind),
            finish=_finish_job(kind),
            gone=_WORKER_GONE,
        )
        for kind in sorted(queue_files.JOB_KINDS)
    ),
    Attached(
        name="LocalExecutor._settle_exited_worker",
        run=_BY_NAME["_reconcile_job_run(analysis)"],
        follow=_follow_in_the_executor,
        finish=_finish_job("analysis"),
        gone=_WORKER_GONE,
        # The executor settles the job's envelope; the run's record is its handle's.
        status=_envelope("status"),
        error=_envelope("error"),
    ),
]

_attached = pytest.mark.parametrize("attached", ATTACHED, ids=lambda a: a.name)


def _leaves_the_queue_after(monkeypatch, looks: int, still: Callable[[], str]) -> list:
    """Stand in for the scheduler dropping the entry: the queue is empty once it has
    been looked at ``looks`` times. Returns what ``still()`` said at each of those."""
    seen: list = []
    real = queue_store.listed_entries

    def listed_entries():
        if len(seen) < looks:
            seen.append(still())
            if len(seen) == looks:
                listed = real()
                queue_files.write_queue([])
                return listed
        return real()

    monkeypatch.setattr(queue_store, "listed_entries", listed_entries)
    return seen


@_attached
def test_a_listed_run_whose_process_is_gone_keeps_being_polled(
    experiment, attached, monkeypatch
):
    """Cut off by a restart, say: the queue has it, paused, until a person resumes or
    cancels it. Whoever follows it goes on following, and fails nothing. Once the
    queue no longer lists it, the same poll settles it as before."""
    status = attached.status or attached.run.status
    error = attached.error or attached.run.error
    entry, _path = attached.run.make(experiment, "cut_off")
    queue_files.write_queue([queue_files.listed(entry, state="cut_off")])
    seen = _leaves_the_queue_after(monkeypatch, 4, lambda: status(experiment))
    attached.follow(experiment)()
    assert seen == ["running"] * 4  # looked at while listed, and left as it was
    assert status(experiment) == "failed"
    assert error(experiment) == attached.gone


@_attached
def test_wait_waits_through_the_queue(experiment, attached):
    """A run that waits has no process, and that is nothing to conclude from: its
    handle waits until the queue has started it and it has run."""
    status = attached.status or attached.run.status
    entry, path = attached.run.make(experiment, "waiting")
    queue_files.age(path)
    queue_files.write_queue([queue_files.listed(entry)])
    ends = threading.Timer(0.3, attached.finish, args=(experiment,))
    ends.start()
    try:
        attached.follow(experiment)()
        # Had the wait given up on the run, it would have returned before the run ended.
        assert status(experiment) == "complete"
    finally:
        ends.join()


def _ends(follow: Callable[[], object], give_up: Callable[[], object]) -> None:
    """Follow a run to its end, and fail when the follow has not returned in half a
    minute: it waits for ever. ``give_up()`` then ends the run as its own process
    would, so that the thread that follows it stops too."""
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    following = pool.submit(follow)
    try:
        following.result(timeout=30.0)
    except concurrent.futures.TimeoutError:
        give_up()
        pytest.fail("the handle still waits for a run that nothing will ever start")
    finally:
        pool.shutdown(wait=True)


@_attached
def test_a_handle_on_a_waiting_run_no_queue_lists_does_not_wait_for_ever(
    experiment, attached
):
    """The run is ``pending``, no process ever ran for it, and no queue lists it (the
    queue's file was put back from before it was added, say). Nothing will start it,
    so nothing but the handle itself can end its ``wait()``: it settles the run."""
    status = attached.status or attached.run.status
    error = attached.error or attached.run.error
    _entry, path = attached.run.make(experiment, "waiting")
    queue_files.age(path)
    queue_files.write_queue([])
    _ends(attached.follow(experiment), lambda: attached.finish(experiment))
    assert status(experiment) == "failed"
    assert error(experiment) == _NOT_LISTED


@_attached
def test_a_handle_on_a_run_that_could_not_be_started_ends_at_once_with_the_reason(
    experiment, attached
):
    """Its record was written a moment ago: the kept reason ends the wait at once."""
    status = attached.status or attached.run.status
    error = attached.error or attached.run.error
    _could_not_be_started(experiment, attached.run)
    _ends(attached.follow(experiment), lambda: attached.finish(experiment))
    assert status(experiment) == "failed"
    assert error(experiment) == _COPY_MISSING


@_attached
def test_a_handle_waits_for_a_launch_that_has_not_sent_its_add_yet(
    experiment, attached
):
    """Written a moment ago and listed nowhere: a launch between its record and its
    ``add``. The handle fails nothing, and follows the run once it runs."""
    status = attached.status or attached.run.status
    attached.run.make(experiment, "waiting")
    queue_files.write_queue([])
    ends = threading.Timer(0.3, attached.finish, args=(experiment,))
    ends.start()
    try:
        attached.follow(experiment)()
        assert status(experiment) == "complete"
    finally:
        ends.join()


@_stage
def test_a_handle_on_a_stage_job_of_a_listed_distill_run_keeps_polling(
    experiment, kind, monkeypatch
):
    """The attach backstop of a dataset or a model that is a stage of a distill run a
    restart cut off: the queue has the distill run, so the job is left as it is. Once
    the queue no longer lists the run, the same poll settles the job as before."""
    entry, _path = _stage_job(experiment, kind, "cut_off")
    queue_files.write_queue([queue_files.listed(entry, state="cut_off")])
    status = _job_status(kind)
    seen = _leaves_the_queue_after(monkeypatch, 4, lambda: status(experiment))
    _follow_job(kind)(experiment)()
    assert seen == ["running"] * 4
    assert status(experiment) == "failed"
    assert _job_error(kind)(experiment) == _WORKER_GONE


@_stage
def test_a_handle_waits_while_a_stage_job_of_a_listed_distill_run_starts(
    experiment, kind
):
    """Between the job's ``job.json`` and its worker's pid, however long that takes."""
    entry, path = _stage_job(experiment, kind, "waiting")
    queue_files.age(path)
    queue_files.write_queue([queue_files.listed(entry, state="running")])
    ends = threading.Timer(0.3, _finish_job(kind), args=(experiment,))
    ends.start()
    try:
        _follow_job(kind)(experiment)()
        assert _job_status(kind)(experiment) == "complete"
    finally:
        ends.join()


# --------------------------------------------------------------------------- #
# a run that waits in another account's queue on this computer
# --------------------------------------------------------------------------- #
_A_YEAR_S = 365 * 24 * 3600.0
_IN_ANOTHER_ACCOUNTS_QUEUE = (
    "waiting in another queue on this computer, another account's or one that was "
    "removed. Cancel it if it is not wanted."
)

#: A libraries reference, by what it says of where its run waits → whether the run is
#: then another account's, and left alone. Every other one is settled as before.
_REFERENCES = {
    "another queue of this computer": (
        lambda entry: queue_files.waits_in(entry),
        True,
    ),
    "this account's own queue": (
        lambda entry: queue_files.waits_in(entry, queue=None),
        False,
    ),
    "a queue of another computer": (
        lambda entry: queue_files.waits_in(
            entry, computer_id=queue_files.ANOTHER_COMPUTER
        ),
        False,
    ),
    "none of the members": (
        lambda entry: queue_files.added_as(_reference_folder(entry), entry),
        False,
    ),
    "one that cannot be read": (
        lambda entry: _spoiled_reference(entry),
        False,
    ),
}
_NOT_ANOTHER_ACCOUNTS = sorted(
    name for name, (_write, elsewhere) in _REFERENCES.items() if not elsewhere
)


def _reference_folder(entry: dict) -> Path:
    """The folder of the run's record, where its launch writes the reference."""
    folder = Path(entry["experiment_dir"]) / entry["steps"][0]["run_dir"]
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _spoiled_reference(entry: dict) -> Path:
    path = _reference_folder(entry) / "libraries.yaml"
    path.write_text("schema_version: 1\nqueue: [cut sho", encoding="utf-8")
    return path


def _files_of(folder: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in folder.iterdir() if path.is_file()}


def _added_long_ago(backstop: Backstop, experiment, state: str, reference: str):
    """The run, as it is while it waits or after a restart cut it off, with that
    reference, both last written a year ago; and this account's queue, which lists
    nothing. Returns the run's entry."""
    entry, path = backstop.make(experiment, state)
    queue_files.age(path, _REFERENCES[reference][0](entry), by_s=_A_YEAR_S)
    queue_files.write_queue([])
    return entry


def test_the_table_of_references_has_both_answers():
    assert _REFERENCES["another queue of this computer"][1] is True
    assert len(_NOT_ANOTHER_ACCOUNTS) == len(_REFERENCES) - 1


@_each
@pytest.mark.parametrize("state", ["waiting", "cut_off"])
def test_another_accounts_run_is_left_alone_at_any_age(experiment, backstop, state):
    """Listed by no queue this account can ask, and written a year ago: it is the
    other account's to settle, whether it still waits there or a restart cut it off
    there. Nothing of it is written."""
    entry = _added_long_ago(
        backstop, experiment, state, "another queue of this computer"
    )
    before = _files_of(_reference_folder(entry))

    for _ in range(2):
        backstop.reconcile(experiment)

    assert backstop.status(experiment) == _ACTIVE[state]
    assert _files_of(_reference_folder(entry)) == before


@pytest.mark.parametrize(
    "backstop",
    [b for b in BACKSTOPS if b.name.startswith("_reconcile_job_run(")],
    ids=lambda b: b.name,
)
@pytest.mark.parametrize("ended_as", ["failed", "complete", "cancelled"])
def test_a_job_that_has_ended_is_adopted_whoever_queued_it(
    experiment, backstop, ended_as
):
    """Its worker wrote its last status into ``job.json``. Whose queue it waited in no
    longer matters, and that queue cannot be asked from here, where its entry would never
    be seen to leave: left alone, a job that failed in another account's queue went on
    reading as waiting, and a copy of an experiment, which carries the references of the
    queue its runs were made in, showed a failed run as it was before it failed."""
    entry = _added_long_ago(
        backstop, experiment, "waiting", "another queue of this computer"
    )
    queue_files.write_job_json(_reference_folder(entry), ended_as)

    backstop.reconcile(experiment)

    assert backstop.status(experiment) == ended_as


@pytest.mark.parametrize("ended_as", ["failed", "complete", "cancelled"])
def test_a_recordings_job_that_has_ended_is_adopted_whoever_queued_its_run(
    experiment, ended_as
):
    """The same for one recording of a processing run: its entry in ``recording.yaml``.
    A copy of an experiment showed a finished detection as running, for good."""
    (backstop,) = [b for b in BACKSTOPS if b.make is _one_recording]
    _added_long_ago(backstop, experiment, "cut_off", "another queue of this computer")
    queue_files.write_job_json(_recording_job_dir(experiment), ended_as)

    backstop.reconcile(experiment)

    assert backstop.status(experiment) == ended_as


@_each
@pytest.mark.parametrize("state", ["waiting", "cut_off"])
@pytest.mark.parametrize("reference", _NOT_ANOTHER_ACCOUNTS)
def test_a_run_that_is_not_another_accounts_is_settled_as_before(
    experiment, backstop, state, reference
):
    """The rule is the reference naming this computer and another queue, and nothing
    wider: a run of another computer's queue (after a take-over), one this account
    added, one whose reference says nothing of a queue (written before it did) and
    one whose reference cannot be read are failed as they were."""
    _added_long_ago(backstop, experiment, state, reference)
    backstop.reconcile(experiment)
    assert backstop.status(experiment) == "failed"
    assert backstop.error(experiment) == (
        backstop.unlisted if state == "waiting" else backstop.gone
    )


_followed = pytest.mark.parametrize(
    "backstop", [b for b in BACKSTOPS if b.handle is not None], ids=lambda b: b.name
)


def test_only_one_recordings_job_has_no_handle_of_its_own():
    assert [b.name for b in BACKSTOPS if b.handle is None] == [
        "_reconcile_one_recording"
    ]


@_followed
def test_a_handle_says_a_run_waits_in_another_accounts_queue(experiment, backstop):
    """This account cannot read why the run waits there, nor whether it is still
    wanted. So the run has a text of its own, while its record says it waits."""
    entry = _added_long_ago(
        backstop, experiment, "waiting", "another queue of this computer"
    )
    assert backstop.handle(experiment).waiting == _IN_ANOTHER_ACCOUNTS_QUEUE
    assert api_queue.WAITS_IN_ANOTHER_QUEUE == _IN_ANOTHER_ACCOUNTS_QUEUE
    # This account's own queue is asked first, and says why the run waits in it.
    queue_files.write_queue([queue_files.listed(entry)])
    assert backstop.handle(experiment).waiting == "waiting for a GPU"


@_followed
def test_a_run_whose_own_queue_was_removed_reads_as_one_in_another_queue(
    experiment, backstop
):
    """A queue's id names no account, so a run added to this account's queue, whose
    folder was then removed and made again, cannot be told from another account's.
    It is left alone at any age, and its text names both causes and the way out."""
    entry = _added_long_ago(backstop, experiment, "waiting", "this account's own queue")
    made_in = queue_store.queue_id()
    before = _files_of(_reference_folder(entry))

    (queue_store.queue_dir() / queue_store.QUEUE_ID_FILENAME).unlink()
    assert queue_store.queue_id() != made_in
    backstop.reconcile(experiment)

    assert backstop.status(experiment) == "pending"
    assert _files_of(_reference_folder(entry)) == before
    said = backstop.handle(experiment).waiting
    assert said == _IN_ANOTHER_ACCOUNTS_QUEUE
    assert "one that was removed" in said and "Cancel it" in said


@_followed
def test_a_run_that_has_started_in_another_accounts_queue_does_not_wait(
    experiment, backstop
):
    """``waiting`` is ``None`` once a run has started, in whichever queue: the
    record says ``running``."""
    _added_long_ago(backstop, experiment, "cut_off", "another queue of this computer")
    assert backstop.handle(experiment).waiting is None


@_followed
@pytest.mark.parametrize("reference", _NOT_ANOTHER_ACCOUNTS)
def test_a_handle_says_nothing_of_a_run_that_no_queue_lists(
    experiment, backstop, reference
):
    entry, _path = backstop.make(experiment, "waiting")
    _REFERENCES[reference][0](entry)
    queue_files.write_queue([])
    assert backstop.handle(experiment).waiting is None


def test_one_recordings_handle_says_its_run_waits_in_another_accounts_queue(
    experiment,
):
    """``Recording.run``'s handle is a handle on its processing run."""
    _added_long_ago(
        _BY_NAME["_reconcile_run"],
        experiment,
        "waiting",
        "another queue of this computer",
    )
    experiment.reconcile_runs()
    handle = RecordingRun(experiment.dir, "recording_001", "run_001")
    assert handle.waiting == _IN_ANOTHER_ACCOUNTS_QUEUE
    # A command that waits for the recording's id asks this, again and again.
    assert [handle.ended() for _ in range(4)] == [False] * 4
    assert handle.status == "pending"


@_attached
@pytest.mark.parametrize("state", ["waiting", "cut_off"])
def test_a_handle_on_another_accounts_run_keeps_following_it(
    experiment, attached, state
):
    """Every attach backstop: the run has no process this account's queue explains,
    and its record is a year old. The handle fails nothing, however often it looks,
    and follows the run to the end its own account gives it."""
    status = attached.status or attached.run.status
    _added_long_ago(attached.run, experiment, state, "another queue of this computer")
    ends = threading.Timer(0.4, attached.finish, args=(experiment,))
    ends.start()
    try:
        attached.follow(experiment)()
        # Had the handle settled the run, it would have ended `failed`, at once.
        assert status(experiment) == "complete"
    finally:
        ends.join()


@_attached
def test_a_handle_on_a_run_of_another_computers_queue_settles_it_as_before(
    experiment, attached
):
    status = attached.status or attached.run.status
    error = attached.error or attached.run.error
    _added_long_ago(attached.run, experiment, "waiting", "a queue of another computer")
    _ends(attached.follow(experiment), lambda: attached.finish(experiment))
    assert status(experiment) == "failed"
    assert error(experiment) == _NOT_LISTED


@_stage
@pytest.mark.parametrize("state", ["waiting", "cut_off"])
def test_a_stage_job_of_another_accounts_distill_run_is_left_alone(
    experiment, kind, state
):
    """A distill's labeling and training have no reference of their own: their
    distill run's says which queue they wait in."""
    entry, path = _stage_job(experiment, kind, state)
    queue_files.age(path, queue_files.waits_in(entry), by_s=_A_YEAR_S)
    queue_files.write_queue([])
    experiment.reconcile_job_runs()
    experiment.reconcile_distill_runs()
    assert _job_status(kind)(experiment) == _ACTIVE[state]
    assert distill_store.read_run(experiment.dir, "distill_001")["status"] == "running"
    # The handle of the stage's job follows it, and fails nothing.
    ends = threading.Timer(0.3, _finish_job(kind), args=(experiment,))
    ends.start()
    try:
        _follow_job(kind)(experiment)()
        assert _job_status(kind)(experiment) == "complete"
    finally:
        ends.join()


# --------------------------------------------------------------------------- #
# both surfaces wake the queue before they reconcile
# --------------------------------------------------------------------------- #
_RECONCILERS = {
    "reconcile_imports",
    "reconcile_runs",
    "reconcile_job_runs",
    "reconcile_recording_runs",
    "reconcile_distill_runs",
}


def _queue_first(source: str) -> list[str]:
    """What is wrong with the order of a reconcile on open, given the source of the
    function that does it: it calls ``queue_store.pick_up_requests()``, then
    ``queue_store.wake()``, and both before its first reconciler. Empty when right."""
    calls = []
    for node in ast.walk(ast.parse(textwrap.dedent(source))):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        owner = node.func.value
        name = node.func.attr
        if isinstance(owner, ast.Name) and owner.id == "queue_store":
            calls.append((node.lineno, node.col_offset, f"queue_store.{name}"))
        elif name in _RECONCILERS:
            calls.append((node.lineno, node.col_offset, name))
    order = [name for _line, _column, name in sorted(calls)]
    problems = []
    for needed in ("queue_store.pick_up_requests", "queue_store.wake"):
        if needed not in order:
            problems.append(f"it never calls {needed}()")
    if problems:
        return problems
    reconcilers = [place for place, name in enumerate(order) if name in _RECONCILERS]
    if not reconcilers:
        return ["it calls no reconciler"]
    pick_up = order.index("queue_store.pick_up_requests")
    wake = order.index("queue_store.wake")
    if wake < pick_up:
        problems.append("it wakes the queue before it picks up the requests left")
    if max(pick_up, wake) > reconcilers[0]:
        problems.append(f"it calls {order[reconcilers[0]]}() before the queue's calls")
    return problems


def _app_activation() -> str:
    tree = ast.parse((_REPO / "detail/gui/app.py").read_text(encoding="utf-8-sig"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_activate_experiment":
            return ast.unparse(node)
    raise AssertionError("detail/gui/app.py has no _activate_experiment")


def test_the_command_line_wakes_the_queue_before_it_reconciles():
    assert _queue_first(inspect.getsource(cli._open_experiment)) == []


def test_the_app_wakes_the_queue_before_it_reconciles():
    """Read as text: the app's module needs Qt, and this file runs without it."""
    assert _queue_first(_app_activation()) == []


def test_the_app_wakes_the_queue_once_when_it_starts_off_the_ui_thread():
    """After a restart of the computer nothing else starts a scheduler. A scheduler
    that has to be started is waited for, so the call is handed to a worker thread."""
    tree = ast.parse((_REPO / "detail/gui/app.py").read_text(encoding="utf-8-sig"))
    handed = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "BackgroundCall"
        and node.args
        and ast.unparse(node.args[0]) == "queue_store.wake"
    ]
    assert len(handed) == 1


def test_the_order_scan_would_catch_a_surface_that_reconciles_first():
    right = """
        def open_it(experiment):
            queue_store.pick_up_requests()
            queue_store.wake()
            experiment.reconcile_runs()
            experiment.reconcile_imports()
    """
    assert _queue_first(right) == []
    assert _queue_first(right.replace("queue_store.wake()", "pass")) == [
        "it never calls queue_store.wake()"
    ]
    assert _queue_first(right.replace("queue_store.pick_up_requests()", "pass")) == [
        "it never calls queue_store.pick_up_requests()"
    ]
    reconciles_first = """
        def open_it(experiment):
            experiment.reconcile_recording_runs()
            queue_store.pick_up_requests()
            queue_store.wake()
    """
    assert _queue_first(reconciles_first) == [
        "it calls reconcile_recording_runs() before the queue's calls"
    ]
    between = """
        def open_it(experiment):
            queue_store.pick_up_requests()
            experiment.reconcile_job_runs()
            queue_store.wake()
    """
    assert _queue_first(between) == [
        "it calls reconcile_job_runs() before the queue's calls"
    ]
    wakes_first = """
        def open_it(experiment):
            queue_store.wake()
            queue_store.pick_up_requests()
            experiment.reconcile_runs()
    """
    assert _queue_first(wakes_first) == [
        "it wakes the queue before it picks up the requests left"
    ]
    assert _queue_first("def open_it(experiment):\n    queue_store.wake()\n") == [
        "it never calls queue_store.pick_up_requests()"
    ]
