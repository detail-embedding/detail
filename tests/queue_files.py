"""Hand-written queue files and run records, for the tests of what reads the job queue
without a scheduler (``DESIGN_PLAN.md`` §6 *The job queue*): ``Queue``'s read side,
reconcile and the attach backstops, the delete refusals, the cancels.

A test here writes ``queue.json`` as a scheduler would have left it
(:func:`write_queue`), with entries the one builder of an entry made
(``tests/queue_stand_in.py``) and what the scheduler writes of them beside
(:func:`listed`). It writes a run's record and its ``job.json`` as a launch would have
(:func:`job_run`, :func:`processing_run`, :func:`recording_job`), and the run's
libraries reference, which names the entry the run was added as (:func:`added_as`), or
that and the queue the run waits in, for a run another account of the computer added
(:func:`waits_in`).
What the scheduler keeps of an entry whose process it could not start is
:func:`not_started_row`. **No scheduler is
started**: a test whose code sends a request holds ``scheduler.lock`` itself, so none is
started and none answers (:func:`no_scheduler_answers`).
"""

from __future__ import annotations

import contextlib
import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

from detail.core import atomic
from detail.core.utils import utc_timestamp
from detail.storage import analysis_runs as analysis_store
from detail.storage import datasets as datasets_store
from detail.storage import distill_runs as distill_store
from detail.storage import export_runs as export_runs_store
from detail.storage import models as models_store
from detail.storage import queue_store
from detail.storage import recording as recording_store
from detail.storage import run_facts
from detail.storage import runs as runs_store
from tests import experiments

#: A single job's kind in ``Experiment._JOB_RUN_KINDS`` → (its run directory, the writer
#: of its record, the reader of its record, the kind of its step in ``queue.json``, its
#: kind in ``api/active.py::RUN_KINDS``).
JOB_KINDS = {
    "analysis": (
        analysis_store.analysis_dir,
        analysis_store.write_analysis_yaml,
        analysis_store.read_analysis_yaml,
        "analysis",
        "analysis_run",
    ),
    "dataset": (
        datasets_store.dataset_dir,
        datasets_store.write_dataset_yaml,
        datasets_store.read_dataset_yaml,
        "dataset",
        "dataset",
    ),
    "model": (
        models_store.model_dir,
        models_store.write_model_yaml,
        models_store.read_model_yaml,
        "model",
        "model",
    ),
    "export": (
        export_runs_store.export_dir,
        export_runs_store.write_export_yaml,
        export_runs_store.read_export_yaml,
        "export",
        "export",
    ),
}


# --- queue.json -------------------------------------------------------------------- #
def write_queue(entries=(), **changes) -> Path:
    """Write ``queue.json`` as a scheduler that has since exited left it, holding
    ``entries`` in that order. ``changes`` replace its other members."""
    body = {
        "schema_version": 1,
        "computer": "test-computer",
        "scheduler": None,
        "paused": False,
        "paused_reason": None,
        "paused_at": None,
        "rebuilt_at": None,
        "rebuilt_from_nothing": False,
        "settings": {"cpu_slots": 2},
        "gpus": [],
        "gpu_reading": {"state": "none", "error": None},
        "interactive": [],
        "entries": list(entries),
        "answers": {},
    }
    body.update(changes)
    path = queue_store.queue_dir() / queue_store.QUEUE_FILENAME
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def spoil_queue() -> Path:
    """Leave a ``queue.json`` that cannot be read: cut short, as a full disk leaves one."""
    path = queue_store.queue_dir() / queue_store.QUEUE_FILENAME
    path.write_text('{"schema_version": 1, "entries": [{"id": "q3f', encoding="utf-8")
    return path


def listed(entry: dict, *, state: str = "waiting", pieces=None, **members) -> dict:
    """An entry as the scheduler lists it: with the members a new entry does not carry
    filled in, its ``state``, and why it waits. ``pieces`` maps a piece's key to the
    members that differ (``{"recording_001": {"state": "cut_off"}}``); ``members``
    replace the entry's own."""
    waiting = {"code": "gpu", "text": "waiting for a GPU"}
    out = {
        **entry,
        "paused": False,
        "paused_reason": None,
        "state": state,
        "waiting_for": waiting if state == "waiting" else None,
        "status_text": waiting["text"] if state == "waiting" else "",
        **members,
    }
    out["steps"] = [
        {
            **step,
            "pieces": [
                {
                    **piece,
                    "gpus": [],
                    "pid": None,
                    "coordinator_pid": None,
                    "stage_run_id": None,
                    "run_dir": None,
                    "status": None,
                    "reason": None,
                    "granted_at": None,
                    "started_at": None,
                    "ended_at": None,
                    **(pieces or {}).get(piece["key"], {}),
                }
                for piece in step["pieces"]
            ],
        }
        for step in entry["steps"]
    ]
    return out


def not_started_row(entry: dict, reason: str, **changes) -> dict:
    """The row the scheduler keeps in ``queue.json``'s ``not_started`` for an entry
    whose process it could not start (``write_queue(not_started=[...])``). ``changes``
    replace its members."""
    step = entry["steps"][0]
    return {
        "entry_id": entry["id"],
        "experiment_dir": entry["experiment_dir"],
        "step_kind": step["kind"],
        "run_id": step["run_id"],
        "label": entry["label"],
        "reason": reason,
        "at": utc_timestamp(),
        **changes,
    }


@contextlib.contextmanager
def no_scheduler_answers(monkeypatch) -> Iterator[None]:
    """While this holds, a request that is sent starts no scheduler and gets no answer:
    the test has ``scheduler.lock``, as a live scheduler would, and a sender gives up
    after a twentieth of a second. The request's file stays in the folder."""
    monkeypatch.setattr(queue_store, "ANSWER_WAIT_S", 0.05)
    # The lock is the test's and names no scheduler: a sender would give it two seconds
    # to come free, as it gives the lock of a scheduler that was killed.
    monkeypatch.setattr(queue_store, "SCHEDULER_LOCK_WAIT_S", 0.05)
    lock = queue_store.queue_dir() / queue_store.SCHEDULER_LOCK_FILENAME
    with atomic.file_lock(lock):
        yield


def requests(kind: str | None = None) -> list[dict]:
    """The requests waiting in the folder, in the order they were sent, each as
    ``{kind, body}``; only those of ``kind`` when one is given."""
    sent = [queue_store.read_request(path) for path in queue_store.request_paths()]
    return [
        {"kind": request["kind"], "body": request["body"]}
        for request in sent
        if kind is None or request["kind"] == kind
    ]


# --- an interactive tool's hello and bye -------------------------------------------- #
def said_to_the_queue() -> list[tuple[str, str | None, int]]:
    """The ``hello`` and ``bye`` requests waiting in the folder, in the order they were
    sent, each as ``(hello or bye, the kind of process, its pid)``; a ``bye`` names no
    kind. With no scheduler running they stay there: neither starts one (§6 *Interactive tools*).
    """
    return [
        (request["kind"], request["body"].get("kind"), request["body"]["pid"])
        for request in requests()
        if request["kind"] in ("hello", "bye")
    ]


def watch_model_run(
    monkeypatch, owner: object, name: str, *, fails: BaseException | None = None
) -> list[list[tuple[str, str | None, int]]]:
    """Stand before the call a command runs its model through (``owner.name``): each
    time it is called, keep what the queue had been told by then
    (:func:`said_to_the_queue`), then run it, or raise ``fails`` in its place. Returns
    the list those readings are kept in."""
    real = getattr(owner, name)
    told: list[list[tuple[str, str | None, int]]] = []

    def run(*args, **kwargs):
        told.append(said_to_the_queue())
        if fails is not None:
            raise fails
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, name, run)
    return told


#: How the model run of an interactive command can go: it returns, it raises an error
#: the command reports, or the user presses Ctrl-C.
MODEL_RUN_ENDINGS = {
    "runs": None,
    "raises": ValueError("the model stopped"),
    "interrupted": KeyboardInterrupt(),
}


def assert_hello_then_bye(told: list, result, ending: str) -> None:
    """What every command that runs a model in its own process does (§6 *Interactive
    tools*): one ``hello`` of kind ``command`` for this process before the model runs,
    and one ``bye`` after it, however the run ended. ``told`` is
    :func:`watch_model_run`'s list and ``result`` the command's."""
    me = os.getpid()
    assert told == [[("hello", "command", me)]], told
    assert said_to_the_queue() == [("hello", "command", me), ("bye", None, me)]
    if ending == "runs":
        assert result.exit_code == 0, result.output
    else:
        assert result.exit_code == 1, result.output
    if ending == "raises":
        assert "the model stopped" in result.output


# --- run records, as a launch leaves them ------------------------------------------ #
def added_as(run_dir: Path, entry: dict | str) -> Path:
    """The libraries reference of the run in ``run_dir``, as its launch writes it just
    before its ``add``: it names the entry the run was added as. Returns the file."""
    path = Path(run_dir) / run_facts.LIBRARIES_FILENAME
    run_facts.copy_libraries(
        path,
        {"python": platform.python_version(), "libraries": {}},
        entry=entry if isinstance(entry, str) else entry["id"],
    )
    return path


#: The id of a queue that is not this test's own: another account's, on this computer.
ANOTHER_QUEUE = "0a0b0c0d0e0f0a0b"
#: The id of a computer that is not the suite's stand-in computer.
ANOTHER_COMPUTER = "0ther0c0mput"


def waits_in(
    entry: dict,
    *,
    queue: str | None = ANOTHER_QUEUE,
    computer_id: str | None = None,
    reads: dict | None = None,
) -> Path:
    """The libraries reference of an entry's run, in the run's folder (made), as the
    launch that added the entry writes it: it names the entry, the computer, the queue
    the run waits in, and what the run reads (``DESIGN_PLAN.md`` §6 *Two accounts on
    one computer*). Returns the file.

    By default the queue is :data:`ANOTHER_QUEUE`, so the run is one another account of
    this computer added. ``queue=None`` is this test's own queue, whose id is made as
    a launch makes it. ``computer_id`` stands in another computer, and ``reads``
    replaces what the entry says it reads.
    """
    waits = queue_store.where_it_waits(entry)
    if queue is not None:
        waits["queue"] = queue
    if computer_id is not None:
        waits["computer_id"] = computer_id
    if reads is not None:
        waits["reads"] = reads
    run_dir = Path(entry["experiment_dir"]) / entry["steps"][0]["run_dir"]
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / run_facts.LIBRARIES_FILENAME
    run_facts.copy_libraries(
        path,
        {"python": platform.python_version(), "libraries": {}, **waits},
        entry=entry["id"],
    )
    return path


def dead_pid() -> int:
    """The pid of a process that has ended."""
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def write_job_json(run_dir: Path, status: str, *, pid: int | None = None) -> Path:
    """A ``job.json`` in ``run_dir`` (made) with that status, and that pid when given."""
    run_dir.mkdir(parents=True, exist_ok=True)
    envelope = {
        "schema_version": 1,
        "status": status,
        "job": {"job_id": run_dir.name, "config": {}},
        "progress": None,
        "error": None,
    }
    if pid is not None:
        envelope["pid"] = pid
    path = run_dir / "job.json"
    path.write_text(json.dumps(envelope), encoding="utf-8")
    return path


def read_job_json(run_dir: Path) -> dict:
    return json.loads((run_dir / "job.json").read_text(encoding="utf-8-sig"))


def job_run(
    experiment,
    kind: str,
    run_id: str,
    status: str = "pending",
    *,
    pid: int | None = None,
    **record,
) -> Path:
    """A single job's run as its launch leaves it: its record, then its ``job.json``,
    both with ``status``. Returns the run directory."""
    run_dir = JOB_KINDS[kind][0](experiment.dir, run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    JOB_KINDS[kind][1](run_dir, {"id": run_id, "status": status, **record})
    write_job_json(run_dir, status, pid=pid)
    return run_dir


def job_record(experiment, kind: str, run_id: str) -> dict:
    return JOB_KINDS[kind][2](JOB_KINDS[kind][0](experiment.dir, run_id))


def job_entry(experiment, kind: str, run_id: str, **more) -> dict:
    """The queue entry of a single job of that kind, as its launch adds it."""
    from tests import queue_stand_in

    run_dir = JOB_KINDS[kind][0](experiment.dir, run_id)
    return queue_stand_in.job_entry(
        experiment.dir,
        run_id=run_id,
        run_dir=run_dir.relative_to(experiment.dir).as_posix(),
        kind=JOB_KINDS[kind][3],
        label=more.pop("label", kind),
        **more,
    )


def processing_run(
    experiment,
    run_id: str,
    recording_ids,
    *,
    status: str = "pending",
    module_id: str = "tracking",
    per_recording: dict | None = None,
    coordinator_pid: int | None = None,
) -> Path:
    """A processing run's record as its launch leaves it. Returns ``run.yaml``."""
    runs_store.write_run(
        experiment.dir,
        run_id,
        {
            "id": run_id,
            "module_id": module_id,
            "recording_ids": list(recording_ids),
            "config": {},
            "per_recording": dict(per_recording or {}),
            "status": status,
            "created_at": "2026-01-01T00:00:00Z",
        },
    )
    if coordinator_pid is not None:
        runs_store.set_coordinator_pid(
            runs_store.run_dir(experiment.dir, run_id), coordinator_pid
        )
    return runs_store.run_dir(experiment.dir, run_id) / runs_store.RUN_FILENAME


def distill_run(
    experiment, run_id: str, *, status: str = "pending", stages: dict | None = None
) -> Path:
    """A distill run's record as its launch leaves it. Returns ``distill.yaml``."""
    distill_store.write_run(
        experiment.dir,
        run_id,
        {
            "id": run_id,
            "status": status,
            "config": {},
            "stages": dict(stages or {}),
            "created_at": "2026-01-01T00:00:00Z",
        },
    )
    return (
        distill_store.run_dir(experiment.dir, run_id) / distill_store.DISTILL_FILENAME
    )


def recording_job(
    experiment,
    recording_id: str,
    stage_run_id: str,
    *,
    processing_run_id: str | None,
    status: str = "running",
    pid: int | None = None,
) -> Path:
    """One recording's tracking run as its coordinator leaves it mid-flight: the entry
    in ``recording.yaml`` and the job's ``job.json``. Returns the job's folder."""
    rdir = experiment.get_recording(recording_id).dir
    config = {"detection_run_id": "det_01", "tracker_id": "stand_in"}
    if processing_run_id is not None:
        config["processing_run_id"] = processing_run_id
    entry = experiments.run_entry("tracking", stage_run_id, status=status, **config)

    def change(recording: dict) -> None:
        recording.setdefault("tracking_runs", []).append(entry)

    recording_store.update_recording(rdir, change)
    run_dir = rdir / "tracking" / stage_run_id
    write_job_json(run_dir, status, pid=pid)
    return run_dir


def recording_entry(experiment, recording_id: str, stage_run_id: str) -> dict:
    """That run's entry in ``recording.yaml``."""
    data = recording_store.read_recording(experiment.get_recording(recording_id).dir)
    return next(
        entry
        for entry in recording_store.run_entries(data, "tracking_runs")
        if entry["id"] == stage_run_id
    )


def age(*paths: Path, by_s: float = 3600.0) -> None:
    """Make each file look last written ``by_s`` seconds ago."""
    then = time.time() - by_s
    for path in paths:
        os.utime(path, (then, then))
