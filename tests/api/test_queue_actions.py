"""``Queue``'s changes, each through a real scheduler (``DESIGN_PLAN.md`` §6 *Managing
the queue*, *Restarts*; §15 *The job queue in the API, the CLI and the app*).

``tests/api/test_queue.py`` holds what each change writes and what it refuses before
it writes anything, from hand-written queue files. **Here a scheduler answers.** Each
test lets ``Queue`` start a real one, which starts stand-in jobs as real worker
processes (``tests/queue_stand_in.py``: a runner that waits while a file ``hold`` is in
its run directory), on a stand-in computer's GPUs (``tests/gpu_readings.py``). No test
calls ``run_processing`` or ``run_analysis``.

**The classes these hold.**

- *A change that is answered and does nothing.* Each action is followed to what the
  queue then does: which run is given the next GPU or slot, in which order, and which
  is not.
- *A remove that deletes a run that holds results.* Removing a new run's entry leaves
  nothing of the run and nothing else changed; removing a retry's or a resume's entry
  deletes nothing and puts the record back, with its libraries reference.
- *A remove of something that started.* Refused in the scheduler's words, with every
  record untouched, also for a run a restart cut off.
- *A restart that needs a person for everything.* After one, a run that waited starts
  by itself; only what was cut off waits for a resume, and then goes first.

**What a change selects this file through** (``tests/impact.py`` reads a test file for
the modules it names): ``detail.api.queue``, ``detail.executor.scheduler``,
``detail.executor.worker``, ``detail.executor.local`` and
``detail.storage.queue_store``.

Runs alone in about 32 s on the computer it was written on (32 cores), measured
with ``--durations``: no test takes 5 s.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from detail.api import experiment as api_experiment
from detail.api import queue as api_queue
from detail.api.experiment import Experiment
from detail.api.queue import Queue
from detail.core import atomic
from detail.core.dataclasses import JobStatus
from detail.core.errors import QueueError
from detail.core.errors import QueueNotAnsweringError
from detail.core.errors import QueueRefusedError
from detail.executor import local
from detail.executor import rundir
from detail.storage import distill_runs as distill_store
from detail.storage import experiment_lock
from detail.storage import models as models_store
from detail.storage import queue_store
from detail.storage import removal
from detail.storage import run_facts
from detail.storage import runs as runs_store
from tests import code_stand_in
from tests import gpu_readings
from tests import lock_stand_in
from tests import queue_files
from tests import queue_stand_in

GIB = gpu_readings.GIB


@pytest.fixture(autouse=True)
def _nothing_is_left_running():
    """At a test's end the scheduler of its queue folder, and everything it started,
    is stopped and reaped, and this process's holds are forgotten."""
    yield
    queue_stand_in.stop_left_running(queue_store.queue_dir(create=False))
    lock_stand_in.forget_holds()


@pytest.fixture
def experiment(tmp_path) -> Experiment:
    """An experiment this process holds, with three recordings."""
    made = Experiment.create("open_field", tmp_path)
    for recording_id in ("recording_001", "recording_002", "recording_003"):
        made.create_recording(recording_id)
    return made


@pytest.fixture
def stand_in(tmp_path, monkeypatch) -> dict:
    """The stand-in runner, on the import path of every process this test's queue
    starts. Returns the ``launch`` of an entry whose worker imports it."""
    folder = queue_stand_in.write_job_runner(tmp_path / "stand_ins")
    monkeypatch.setenv(
        "PYTHONPATH", code_stand_in.path_with(folder, os.environ.get("PYTHONPATH"))
    )
    return queue_stand_in.launch((queue_stand_in.JOB_RUNNER,))


def _one_gpu(monkeypatch, tmp_path) -> None:
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0))


def _add(experiment, launch: dict, run_id: str, *, gpus: int = 0) -> tuple[dict, Path]:
    """Add a stand-in job that runs until its ``hold`` file is removed. Returns its
    entry and its run directory."""
    entry = queue_stand_in.job_entry(
        experiment.dir, run_id=run_id, gpus_wanted=gpus, launch_=launch
    )
    run_dir = queue_stand_in.prepare_job(entry, hold=True)
    answer = queue_store.ask("add", entry, code=code_stand_in.session_copy())
    assert answer["ok"], answer
    return entry, run_dir


def _piece(queue: dict, entry: dict) -> dict | None:
    """The one piece of a job's entry in a reading of the queue; ``None`` once the
    entry has left."""
    if queue_stand_in.entry_of(queue, entry["id"]) is None:
        return None
    return queue_stand_in.piece_of(queue, entry["id"])


def _wait_running(entry: dict, run_dir: Path) -> dict:
    """Wait until the job's runner runs. Returns that reading of the queue."""
    queue = queue_stand_in.wait_queue(
        lambda q: (_piece(q, entry) or {}).get("state") == "running",
        f"{entry['steps'][0]['run_id']} to run",
    )
    code_stand_in.until((run_dir / "told.json").exists, "its runner to start")
    return queue


def _let_finish(entry: dict, run_dir: Path) -> None:
    """Let a held job return, and wait until its entry has left the queue."""
    (run_dir / "hold").unlink()
    queue_stand_in.wait_queue(
        lambda q: _piece(q, entry) is None, f"{run_dir.name} to finish"
    )
    assert rundir.read_status(run_dir) == rundir.JobStatus.COMPLETE


def _order() -> list[str]:
    return [entry.id for entry in Queue.local().state().entries]


def _states(*entries: dict) -> list[str]:
    queue = queue_store.read_queue()
    return [(_piece(queue, entry) or {"state": "gone"})["state"] for entry in entries]


# --------------------------------------------------------------------------- #
# pause and resume, of the queue and of one run
# --------------------------------------------------------------------------- #
def test_pause_gives_nothing_more_and_lets_what_runs_finish(
    experiment, stand_in, monkeypatch, tmp_path
):
    _one_gpu(monkeypatch, tmp_path)
    running, running_dir = _add(experiment, stand_in, "an_01", gpus=1)
    _wait_running(running, running_dir)

    Queue.local().pause()
    # A slot is free for this one, and it is given nothing.
    waiting, waiting_dir = _add(experiment, stand_in, "an_02")
    state = Queue.local().state()
    assert state.paused_reason == "user"
    assert state.headline == "Queue is paused. 1 waiting."
    listed = Queue.local().entry(waiting["id"])
    assert listed.waiting_for == ("queue_paused", "waiting: the queue is paused")
    # Nothing is stopped midway: the running piece goes on, and finishes.
    assert _states(running, waiting) == ["running", "waiting"]
    _let_finish(running, running_dir)
    # A GPU and a slot are free now, for a whole tick, and still nothing is given:
    # the answer to a request is written with that tick's hand-out.
    Queue.local().pause()
    assert _states(waiting) == ["waiting"]
    assert not (waiting_dir / "told.json").exists()

    Queue.local().resume()
    assert Queue.local().state().paused_reason is None
    _wait_running(waiting, waiting_dir)
    _let_finish(waiting, waiting_dir)


def test_a_paused_run_waits_while_the_run_after_it_starts(
    experiment, stand_in, monkeypatch, tmp_path
):
    _one_gpu(monkeypatch, tmp_path)
    first, first_dir = _add(experiment, stand_in, "an_01", gpus=1)
    _wait_running(first, first_dir)
    paused, paused_dir = _add(experiment, stand_in, "an_02", gpus=1)
    after, after_dir = _add(experiment, stand_in, "an_03", gpus=1)

    Queue.local().pause_entry(paused["id"])
    listed = Queue.local().entry(paused["id"])
    assert (listed.paused, listed.paused_reason, listed.state) == (
        True,
        "user",
        "paused",
    )
    assert listed.waiting_for == ("paused", "paused")
    assert Queue.local().state().paused_reason is None  # the queue itself is not
    # The GPU comes free: it goes past the paused run, to the one after it.
    _let_finish(first, first_dir)
    _wait_running(after, after_dir)
    assert _states(paused) == ["waiting"]

    Queue.local().resume_entry(paused["id"])
    listed = Queue.local().entry(paused["id"])
    assert (listed.paused, listed.paused_reason) == (False, None)
    assert listed.position == 1  # it kept its place
    assert listed.waiting_for == ("gpu", "waiting for a GPU")
    _let_finish(after, after_dir)
    _wait_running(paused, paused_dir)
    _let_finish(paused, paused_dir)


# --------------------------------------------------------------------------- #
# move
# --------------------------------------------------------------------------- #
def test_a_move_gives_the_order_the_next_hand_out_follows(
    experiment, stand_in, monkeypatch, tmp_path
):
    """Three runs wait for the one GPU. Each move gives the order the queue lists, a
    place past either end is that end, and the GPU then goes down that order."""
    _one_gpu(monkeypatch, tmp_path)
    Queue.local().pause()
    added = [_add(experiment, stand_in, f"an_0{n}", gpus=1) for n in (1, 2, 3)]
    (a, a_dir), (b, b_dir), (c, c_dir) = added
    ids = {a["id"]: "a", b["id"]: "b", c["id"]: "c"}
    order = lambda: "".join(ids[entry_id] for entry_id in _order())  # noqa: E731
    assert order() == "abc"

    queue = Queue.local()
    queue.move(c["id"], by=-1)
    assert order() == "acb"
    queue.move(b["id"], to=1)
    assert order() == "bac"
    queue.move(b["id"], to=3)
    assert order() == "acb"
    # Past an end is that end.
    queue.move(a["id"], by=5)
    assert order() == "cba"
    queue.move(a["id"], by=-99)
    assert order() == "acb"
    queue.move(a["id"], to=99)
    assert order() == "cba"
    queue.move(b["id"], to=0)
    assert order() == "bca"
    assert [entry.position for entry in queue.state().entries] == [1, 2, 3]

    queue.resume()
    by_name = {"a": (a, a_dir), "b": (b, b_dir), "c": (c, c_dir)}
    for place, name in enumerate("bca"):
        entry, run_dir = by_name[name]
        _wait_running(entry, run_dir)
        later = [by_name[each][0] for each in "bca"[place + 1 :]]
        assert _states(*later) == ["waiting"] * len(later), f"after {name} started"
        _let_finish(entry, run_dir)


# --------------------------------------------------------------------------- #
# the one setting
# --------------------------------------------------------------------------- #
def test_one_more_slot_starts_one_more_run_that_needs_no_gpu(experiment, stand_in):
    """The suite's computer has four cores, so two slots."""
    jobs = [_add(experiment, stand_in, f"an_0{n}") for n in (1, 2, 3)]
    for entry, run_dir in jobs[:2]:
        _wait_running(entry, run_dir)
    assert Queue.local().state().cpu_slots == 2
    assert _states(jobs[2][0]) == ["waiting"]

    Queue.local().set_cpu_slots(3)
    assert Queue.local().state().cpu_slots == 3
    _wait_running(*jobs[2])
    for entry, run_dir in jobs:
        _let_finish(entry, run_dir)


# --------------------------------------------------------------------------- #
# Start anyway
# --------------------------------------------------------------------------- #
def test_start_anyway_lets_one_run_take_a_gpu_another_program_uses(
    experiment, stand_in, monkeypatch, tmp_path
):
    another_program = queue_files.dead_pid()
    busy = gpu_readings.gpu(0, used=20 * GIB, processes=((another_program, 20 * GIB),))
    gpu_readings.use(monkeypatch, tmp_path, busy)
    queue = Queue.local()
    queue.set_cpu_slots(1)
    wanted, wanted_dir = _add(experiment, stand_in, "an_01", gpus=1)
    second, _second_dir = _add(experiment, stand_in, "an_02", gpus=1)
    in_the_slot, slot_dir = _add(experiment, stand_in, "an_03")
    _wait_running(in_the_slot, slot_dir)
    for_a_slot, for_a_slot_dir = _add(experiment, stand_in, "an_04")

    # It waits, and for another reason: refused in the scheduler's words.
    assert queue.entry(for_a_slot["id"]).waiting_for[0] != "gpu_other"
    with pytest.raises(QueueRefusedError, match="is not waiting for a GPU"):
        api_queue.start_anyway_offer(for_a_slot["id"])
    with pytest.raises(QueueRefusedError) as refused:
        queue.start_anyway(for_a_slot["id"])
    assert str(refused.value) == (
        "analysis is not waiting for a GPU that another program is using."
    )

    waits = queue.entry(wanted["id"])
    assert waits.waiting_for == (
        "gpu_other",
        "waiting for GPU 0, in use by another program",
    )
    assert waits.use_busy_gpus is False
    # The question a surface asks first, with the figures of that GPU.
    offer = api_queue.start_anyway_offer(wanted["id"])
    assert offer.gpu_index == 0 and offer.question == (
        "GPU 0 is being used by another program (20.0 of 48.0 GB in use). Starting "
        "analysis there may make it, or the other program, run out of memory. Start "
        "anyway?"
    )

    queue.start_anyway(wanted["id"], offer.gpu_index)
    reading = _wait_running(wanted, wanted_dir)
    assert _piece(reading, wanted)["gpus"] == [0]
    assert queue.entry(wanted["id"]).use_busy_gpus is True
    assert queue.gpu_holder(0).id == wanted["id"]
    # Still one Detail piece on a GPU: the second run waits for it, as before.
    assert _states(second) == ["waiting"]
    assert queue.entry(second["id"]).use_busy_gpus is False
    told = code_stand_in.read_json(wanted_dir / "told.json")
    assert told["env"]["DETAIL_GPUS"] == "0"
    for entry, run_dir in ((wanted, wanted_dir), (in_the_slot, slot_dir)):
        _let_finish(entry, run_dir)
    _wait_running(for_a_slot, for_a_slot_dir)
    _let_finish(for_a_slot, for_a_slot_dir)


# --------------------------------------------------------------------------- #
# remove
# --------------------------------------------------------------------------- #
def _files(folder: Path) -> dict[str, bytes]:
    """Every file under ``folder`` with its bytes, but the experiment's lock, which
    whoever holds the experiment keeps writing."""
    return {
        path.relative_to(folder).as_posix(): path.read_bytes()
        for path in sorted(folder.rglob("*"))
        if path.is_file() and experiment_lock.LOCK_DIRNAME not in path.parts
    }


def _new_run(experiment, kind: str) -> tuple[dict, Path, tuple[str, str]]:
    """A run of one kind of record as its launch leaves it, ``pending``, with its
    libraries reference. Returns its entry, its record's folder, and what
    ``Queue.find`` finds it by."""
    if kind == "run":
        record = queue_files.processing_run(
            experiment, "run_001", ("recording_001", "recording_002")
        )
        entry = queue_stand_in.run_entry(
            experiment.dir, ("recording_001", "recording_002"), run_id="run_001"
        )
        found_by = ("run", "run_001")
    elif kind == "distill":
        record = queue_files.distill_run(experiment, "distill_001")
        entry = queue_stand_in.run_entry(
            experiment.dir,
            run_id="distill_001",
            entry_kind="distill",
            module_id="distill",
            pieces=(("label", None, 1), ("train", None, 1)),
        )
        found_by = ("distill", "distill_001")
    else:
        run_id = f"{kind}_001"
        record = queue_files.job_run(experiment, kind, run_id) / "record"
        entry = queue_files.job_entry(experiment, kind, run_id)
        found_by = (queue_files.JOB_KINDS[kind][4], run_id)
    queue_files.added_as(record.parent, entry)
    return entry, record.parent, found_by


_RECORD_KINDS = ("run", "analysis", "dataset", "model", "export", "distill")


def test_removing_a_new_runs_entry_leaves_nothing_of_the_run(experiment):
    """Over the six kinds of record, in one queue that is paused so that nothing
    starts: the entry is gone, the record's folder is gone, and the rest of the
    experiment is as it was before the run was added."""
    assert set(api_queue.STEP_KINDS) == {
        "run",
        "analysis_run",
        "dataset",
        "model",
        "export",
        "distill",
    }, "a kind of record the queue lists is not removed here"
    queue = Queue.local()
    queue.pause()
    before = _files(experiment.dir)
    runs = {kind: _new_run(experiment, kind) for kind in _RECORD_KINDS}
    for entry, _folder, _found_by in runs.values():
        assert queue_store.ask("add", entry, code=code_stand_in.session_copy())["ok"]
    assert len(queue.state().entries) == len(_RECORD_KINDS)
    assert _files(experiment.dir) != before

    for kind, (entry, folder, found_by) in runs.items():
        assert folder.is_dir() and queue.find(experiment.dir, *found_by) is not None
        queue.remove(entry["id"])
        assert queue.find(experiment.dir, *found_by) is None, kind
        assert not folder.exists(), f"{kind}: the launch's record is still there"

    assert queue.state().entries == ()
    assert _files(experiment.dir) == before
    assert experiment_lock.held_here(experiment.dir)


def _queued_again(entry: dict, before: dict) -> dict:
    """The entry of a launch that queued an existing run again: it carries what the
    launch replaced."""
    return {**entry, "record_before": before}


def _a_retried_run(experiment) -> tuple[dict, dict]:
    """A processing run that failed on one of three recordings, retried: its entry,
    and what must be as it was once the entry is removed."""
    queue_files.recording_job(
        experiment,
        "recording_001",
        "track_01",
        processing_run_id="run_001",
        status="complete",
    )
    per_recording = {
        "recording_001": {"run_id": "track_01", "status": "complete"},
        "recording_002": {
            "run_id": "track_02",
            "status": "failed",
            "error": "ValueError: no frames",
        },
    }
    queue_files.processing_run(
        experiment,
        "run_001",
        ("recording_001", "recording_002", "recording_003"),
        status="failed",
        per_recording=per_recording,
    )
    run_dir = runs_store.run_dir(experiment.dir, "run_001")
    reference = queue_files.added_as(run_dir, "q0ld000")
    was = {
        "record": runs_store.read_run(experiment.dir, "run_001"),
        "reference": reference.read_bytes(),
    }
    # What ``retry_run`` keeps, and then writes.
    before = {
        "status": "failed",
        "per_recording": {"recording_002": dict(per_recording["recording_002"])},
        "libraries": run_facts.read_libraries(reference),
    }
    record = runs_store.read_run(experiment.dir, "run_001")
    for recording_id in ("recording_002", "recording_003"):
        record["per_recording"][recording_id] = {"run_id": None, "status": "pending"}
    record["status"] = "pending"
    runs_store.write_run(experiment.dir, "run_001", record)
    entry = queue_stand_in.run_entry(
        experiment.dir,
        ("recording_002", "recording_003"),
        run_id="run_001",
        module_id="tracking",
    )
    queue_files.added_as(run_dir, entry)
    assert reference.read_bytes() != was["reference"]
    return _queued_again(entry, before), was


def _a_resumed_training(experiment) -> tuple[dict, dict]:
    """A training that was cancelled partway, resumed. Its run had no libraries
    reference before: the resume wrote the first."""
    model_dir = queue_files.job_run(experiment, "model", "model_001", status="partial")
    queue_files.write_job_json(model_dir, "cancelled")
    (model_dir / "weights").mkdir()
    (model_dir / "weights" / "last.pt").write_bytes(b"\x00checkpoint\x01")
    was = {"record": queue_files.job_record(experiment, "model", "model_001")}
    before = {"status": "partial", "job_status": "cancelled", "libraries": None}
    # What ``resume_training`` then writes.
    queue_files.job_run(experiment, "model", "model_001", status="pending")
    entry = queue_files.job_entry(experiment, "model", "model_001", label="training")
    queue_files.added_as(model_dir, entry)
    return _queued_again(entry, before), was


def _a_resumed_distill(experiment) -> tuple[dict, dict]:
    stages = {"label": {"status": "complete", "dataset_id": "dataset_001"}}
    queue_files.distill_run(experiment, "distill_001", status="failed", stages=stages)
    run_dir = distill_store.run_dir(experiment.dir, "distill_001")
    reference = queue_files.added_as(run_dir, "q0ld000")
    was = {
        "record": distill_store.read_run(experiment.dir, "distill_001"),
        "reference": reference.read_bytes(),
    }
    before = {"status": "failed", "libraries": run_facts.read_libraries(reference)}
    queue_files.distill_run(experiment, "distill_001", status="pending", stages=stages)
    entry = queue_stand_in.run_entry(
        experiment.dir,
        run_id="distill_001",
        entry_kind="distill",
        module_id="distill",
        pieces=(("train", None, 1),),
    )
    queue_files.added_as(run_dir, entry)
    return _queued_again(entry, before), was


def test_removing_a_retrys_or_a_resumes_entry_deletes_nothing_and_puts_the_run_back(
    experiment,
):
    """The run already holds results. The entry goes; the record's status, each
    recording the retry reset, the status of a resumed training's ``job.json`` and
    the libraries reference are as they were before the retry or the resume, and a
    reference the run did not have before is deleted. Every output is still there,
    byte for byte."""
    queue = Queue.local()
    queue.pause()
    retried, run_was = _a_retried_run(experiment)
    resumed, model_was = _a_resumed_training(experiment)
    distill, distill_was = _a_resumed_distill(experiment)
    outputs = _files(experiment.dir)
    run_dir = runs_store.run_dir(experiment.dir, "run_001")
    model_dir = queue_files.JOB_KINDS["model"][0](experiment.dir, "model_001")
    distill_dir = distill_store.run_dir(experiment.dir, "distill_001")
    for entry in (retried, resumed, distill):
        assert queue_store.ask("add", entry, code=code_stand_in.session_copy())["ok"]
        assert api_queue.remove_question(entry["id"]).endswith(
            "Nothing of this retry has run; the run stays as it was."
        )

    for entry in (retried, resumed, distill):
        queue.remove(entry["id"])
    assert queue.state().entries == ()

    # The retried run: its status, and each recording the retry reset. The recording
    # the retry gave an entry for the first time has none again.
    assert runs_store.read_run(experiment.dir, "run_001") == run_was["record"]
    reference = run_dir / run_facts.LIBRARIES_FILENAME
    assert reference.read_bytes() == run_was["reference"]
    assert run_facts.read_libraries(reference)["entry"] == "q0ld000"
    # The resumed training: its record, the status its job.json had, and no
    # reference, since it had none.
    assert queue_files.job_record(experiment, "model", "model_001") == (
        model_was["record"]
    )
    assert queue_files.read_job_json(model_dir)["status"] == "cancelled"
    assert not (model_dir / run_facts.LIBRARIES_FILENAME).exists()
    # The resumed distill.
    assert distill_store.read_run(experiment.dir, "distill_001") == (
        distill_was["record"]
    )
    reference = distill_dir / run_facts.LIBRARIES_FILENAME
    assert reference.read_bytes() == distill_was["reference"]
    # Nothing was deleted, and every output is as it was.
    after = _files(experiment.dir)
    for folder in (run_dir, model_dir, distill_dir):
        assert folder.is_dir()
    weights = "models/model_001/weights/last.pt"
    assert after[weights] == outputs[weights] == b"\x00checkpoint\x01"
    job = "recordings/recording_001/tracking/track_01/job.json"
    assert after[job] == outputs[job]


def test_a_removal_from_an_experiment_that_cannot_be_opened_never_reaches_the_queue(
    experiment, monkeypatch
):
    """What the launch wrote is undone in the experiment, so it is opened first: asked
    first, the queue would drop the entry and nothing could undo the rest."""
    queue = Queue.local()
    queue.pause()
    entry, _was = _a_retried_run(experiment)
    assert queue_store.ask("add", entry, code=code_stand_in.session_copy())["ok"]
    before = _files(experiment.dir)

    def in_use(_raw):
        raise experiment_lock.ExperimentInUseError("in use on another computer")

    monkeypatch.setattr(queue, "_experiment_of", in_use)
    with pytest.raises(experiment_lock.ExperimentInUseError):
        queue.remove(entry["id"])

    assert [listed.id for listed in queue.state().entries] == [entry["id"]]
    assert _files(experiment.dir) == before


def _is_as_it_was(experiment, was: dict) -> bool:
    """Whether the retried run's record and libraries reference are as before it."""
    run_dir = runs_store.run_dir(experiment.dir, "run_001")
    return (
        runs_store.read_run(experiment.dir, "run_001") == was["record"]
        and (run_dir / run_facts.LIBRARIES_FILENAME).read_bytes() == was["reference"]
    )


# --------------------------------------------------------------------------- #
# a removal that stops half way
# --------------------------------------------------------------------------- #
# The class: two halves of one change, done by two programs, with nothing left to go on
# from when the second does not happen. Remove is two halves: the queue lets go of the
# run, and the remover undoes on disk what its launch wrote. The entry left first, and
# with it the only copy of what the run's record said before. So an undo that failed, or
# a remover that was stopped, left the run to be failed as `not in the queue`, over the
# error and the results' link the retry had kept. The entry now stays, marked, until the
# undo is done, and asking again goes on from wherever it stopped.
def _add_paused(*entries: dict) -> Queue:
    queue = Queue.local()
    queue.pause()
    for entry in entries:
        assert queue_store.ask("add", entry, code=code_stand_in.session_copy())["ok"]
    return queue


def _being_removed(queue: Queue, entry: dict) -> None:
    held = queue.entry(entry["id"])
    assert (held.state, held.status_text) == ("removing", "being removed")
    assert held.why_not_removed is None, "it could not be finished"
    state = queue.state()
    assert state.removing == 1
    assert state.headline == "Queue is paused. 0 waiting. 1 being removed."


class _Stopped(BaseException):
    """The remover's process is killed at this point."""


def _stop_at(monkeypatch, owner, name: str, *, after: bool) -> None:
    """Kill the remover at its first call of ``owner.name``: before it, or once it is
    done."""
    real = getattr(owner, name)

    def stopped(*args, **kwargs):
        if after:
            real(*args, **kwargs)
        raise _Stopped

    monkeypatch.setattr(owner, name, stopped)


_WRITES = [
    pytest.param(owner, name, after, id=f"{'after' if after else 'before'}-{name}")
    for owner, name in (
        (runs_store, "write_run"),
        (run_facts, "copy_libraries"),
    )
    for after in (False, True)
]


@pytest.mark.parametrize("owner, name, after", _WRITES)
def test_a_retrys_removal_that_was_stopped_is_finished_by_removing_again(
    experiment, monkeypatch, owner, name, after
):
    entry, was = _a_retried_run(experiment)
    queue = _add_paused(entry)
    with monkeypatch.context() as killed:
        _stop_at(killed, owner, name, after=after)
        with pytest.raises(_Stopped):
            queue.remove(entry["id"])
    _being_removed(queue, entry)
    # Meanwhile the run is left alone: not failed as `not in the queue`, and not
    # queued again.
    queue_files.age(runs_store.run_dir(experiment.dir, "run_001") / "run.yaml")
    experiment.reconcile_runs()
    with pytest.raises(QueueError, match="Remove it again to finish"):
        experiment.retry_run("run_001")

    queue.remove(entry["id"])
    assert queue.state().entries == () and _is_as_it_was(experiment, was)


@pytest.mark.parametrize("after", [False, True], ids=["before", "after"])
@pytest.mark.parametrize("write", ["job.json", "model.yaml", "reference"])
def test_a_resumed_trainings_removal_that_was_stopped_is_finished_by_removing_again(
    experiment, monkeypatch, write, after
):
    entry, was = _a_resumed_training(experiment)
    queue = _add_paused(entry)
    owner, name = {
        "job.json": (rundir, "set_status"),
        "model.yaml": (models_store, "set_model_status"),
        "reference": (atomic, "unlink"),  # it had none before, so its undo is a delete
    }[write]
    with monkeypatch.context() as killed:
        if write == "reference":
            real = atomic.unlink

            def unlink(path):
                if Path(path).name != run_facts.LIBRARIES_FILENAME:
                    return real(path)
                if after:
                    real(path)
                raise _Stopped

            killed.setattr(atomic, "unlink", unlink)
        else:
            _stop_at(killed, owner, name, after=after)
        with pytest.raises(_Stopped):
            queue.remove(entry["id"])
    _being_removed(queue, entry)

    queue.remove(entry["id"])
    assert queue.state().entries == ()
    model_dir = models_store.model_dir(experiment.dir, "model_001")
    assert queue_files.job_record(experiment, "model", "model_001") == was["record"]
    assert queue_files.read_job_json(model_dir)["status"] == "cancelled"
    assert not (model_dir / run_facts.LIBRARIES_FILENAME).exists()


@pytest.mark.parametrize("kind", _RECORD_KINDS)
def test_a_new_run_whose_folder_cannot_be_taken_away_stays_listed_and_whole(
    experiment, monkeypatch, kind
):
    """A program has a file of it open, which Windows refuses to move. Deleted file by
    file, the run was left half there; and four of the six deletes passed the refusal
    over, so Remove said yes and left a ``pending`` run for good."""
    entry, folder, _found_by = _new_run(experiment, kind)
    queue = _add_paused(entry)
    before = _files(experiment.dir)

    def refuse(source, target):
        raise PermissionError(13, "Access is denied", str(source))

    with monkeypatch.context() as open_elsewhere:
        open_elsewhere.setattr(os, "rename", refuse)
        open_elsewhere.setattr(removal, "RETRY_S", 0.05)
        with pytest.raises(QueueError) as refused:
            queue.remove(entry["id"])
    said = str(refused.value)
    assert folder.name in said and str(experiment.dir) not in said
    assert "Nothing was deleted." in said
    assert said.endswith("Until then the run is listed as being removed.")
    _being_removed(queue, entry)
    assert _files(experiment.dir) == before

    queue.remove(entry["id"])
    assert queue.state().entries == () and not folder.exists()


@pytest.mark.skipif(
    os.name == "nt" or os.geteuid() == 0,
    reason="needs a folder this user may not change",
)
def test_a_run_in_a_folder_that_may_not_be_changed_stays_listed_and_says_so(experiment):
    """Nobody has a file of it open, and closing a program would not help."""
    entry, folder, _found_by = _new_run(experiment, "analysis")
    queue = _add_paused(entry)
    before = _files(experiment.dir)
    parent = folder.parent
    parent.chmod(0o555)
    try:
        with pytest.raises(QueueError) as refused:
            queue.remove(entry["id"])
    finally:
        parent.chmod(0o755)
    said = str(refused.value)
    assert "open in another" not in said and parent.name in said, said
    assert said.endswith("Until then the run is listed as being removed.")
    _being_removed(queue, entry)
    assert _files(experiment.dir) == before
    queue.remove(entry["id"])
    assert not folder.exists() and queue.state().entries == ()


def test_a_removal_nobody_answers_undoes_nothing_and_can_be_finished(
    experiment, monkeypatch
):
    """No scheduler answered. The request stays and may be applied later: all it then
    does is to mark the run, and the message says so."""
    entry, was = _a_retried_run(experiment)
    queue = _add_paused(entry)
    queue_stand_in.stop_left_running(queue_store.queue_dir())
    before = _files(experiment.dir)
    with (
        monkeypatch.context() as silent,  # its short wait ends with the block
        queue_files.no_scheduler_answers(silent),
    ):
        with pytest.raises(QueueNotAnsweringError) as told:
            queue.remove(entry["id"])
    assert "may still show as being removed. Remove it again" in str(told.value)
    assert _files(experiment.dir) == before
    queue.remove(entry["id"])
    assert queue.state().entries == () and _is_as_it_was(experiment, was)


def test_the_last_step_that_nobody_answers_is_applied_later(experiment, monkeypatch):
    entry, was = _a_retried_run(experiment)
    queue = _add_paused(entry)
    ask = queue_store.ask

    def second_not_answered(kind, *args, **kwargs):
        if kind == "removed":
            queue_store.send_request(kind, *args)
            raise QueueNotAnsweringError("no answer")
        return ask(kind, *args, **kwargs)

    with monkeypatch.context() as slow:
        slow.setattr(queue_store, "ask", second_not_answered)
        queue.remove(entry["id"])
    assert _is_as_it_was(experiment, was)
    code_stand_in.until(lambda: queue.state().entries == (), "the entry to leave")


def test_a_slow_remover_never_undoes_what_was_launched_since(experiment, monkeypatch):
    """Two processes remove one run. The first is held up before its undo. The second
    waits for it and says so; and once the entry is gone and the run was queued again,
    the first finds nothing of its own."""
    entry, _was = _a_retried_run(experiment)
    queue = _add_paused(entry)
    monkeypatch.setattr(queue_store, "REMOVE_LOCK_WAIT_S", 0.3)
    with queue_store.remove_lock():
        with pytest.raises(QueueError, match="Another Detail window or command"):
            queue.remove(entry["id"])
        # A cancel of it waits for the same lock: it lets the run be queued again.
        with pytest.raises(QueueError, match="Another Detail window or command"):
            queue.cancel(entry["id"])
    raw = queue._raw(entry["id"])
    queue.remove(entry["id"])
    again, _was = _a_retried_run_again(experiment)
    _add_paused(again)
    before = _files(experiment.dir)
    api_queue._undo_launch(experiment, raw)  # the slow one, at last
    assert _files(experiment.dir) == before
    with pytest.raises(QueueError, match="is not in the queue"):
        queue.remove(entry["id"])


def _a_retried_run_again(experiment) -> tuple[dict, dict]:
    record = runs_store.read_run(experiment.dir, "run_001")
    before = {
        "status": record["status"],
        "per_recording": {
            "recording_002": dict(record["per_recording"]["recording_002"])
        },
        "libraries": None,
    }
    was = {"record": record}
    record = runs_store.read_run(experiment.dir, "run_001")
    record["per_recording"]["recording_002"] = {"run_id": None, "status": "pending"}
    record["status"] = "pending"
    runs_store.write_run(experiment.dir, "run_001", record)
    entry = queue_stand_in.run_entry(
        experiment.dir, ("recording_002",), run_id="run_001", module_id="tracking"
    )
    queue_files.added_as(runs_store.run_dir(experiment.dir, "run_001"), entry)
    return _queued_again(entry, before), was


def test_a_cancel_of_a_run_that_is_being_removed_ends_it(experiment, monkeypatch):
    entry, _was = _a_retried_run(experiment)
    queue = _add_paused(entry)
    with monkeypatch.context() as killed:
        _stop_at(killed, runs_store, "write_run", after=False)
        with pytest.raises(_Stopped):
            queue.remove(entry["id"])
    queue.cancel(entry["id"])
    assert queue.state().entries == ()
    assert runs_store.read_run(experiment.dir, "run_001")["status"] == "cancelled"


@pytest.mark.parametrize("status", ["complete", "failed", "cancelled", "running"])
@pytest.mark.parametrize("kind", ["run", "distill", "analysis"])
def test_a_removal_touches_no_run_that_is_not_pending(experiment, kind, status):
    """The queue's file was put back from an earlier copy, which says ``waiting`` of a
    run that has run since. Removed then, a finished run's record was deleted."""
    entry, folder, _found_by = _new_run(experiment, kind)
    queue = _add_paused(entry)
    if kind == "run":
        record = runs_store.read_run(experiment.dir, "run_001")
        runs_store.write_run(experiment.dir, "run_001", {**record, "status": status})
    elif kind == "distill":
        queue_files.distill_run(experiment, "distill_001", status=status)
    else:
        queue_files.job_run(experiment, kind, "analysis_001", status=status)
    before = _files(folder)
    queue.remove(entry["id"])
    assert _files(folder) == before and queue.state().entries == ()


def test_a_retrys_removal_leaves_a_run_that_failed_again_since(experiment):
    """``failed`` before the retry and ``failed`` now, and not the same failure: the
    record is compared, not its status."""
    entry, was = _a_retried_run(experiment)
    queue = _add_paused(entry)
    record = runs_store.read_run(experiment.dir, "run_001")
    for recording_id in ("recording_002", "recording_003"):
        record["per_recording"][recording_id] = {
            "run_id": "track_07",
            "status": "failed",
            "error": "RuntimeError: another reason",
        }
    record["status"] = "failed"
    runs_store.write_run(experiment.dir, "run_001", record)
    before = _files(experiment.dir)
    queue.remove(entry["id"])
    assert _files(experiment.dir) == before and queue.state().entries == ()
    assert not _is_as_it_was(experiment, was)


@pytest.mark.parametrize("ran", ["record", "job"])
def test_a_resumes_removal_leaves_a_training_that_ran_since(experiment, ran):
    """Either of the two files says so: the record, or its ``job.json``."""
    entry, _was = _a_resumed_training(experiment)
    queue = _add_paused(entry)
    model_dir = models_store.model_dir(experiment.dir, "model_001")
    if ran == "record":
        models_store.set_model_status(model_dir, "complete")
    else:
        rundir.set_status(model_dir, JobStatus.COMPLETE)
    before = _files(experiment.dir)
    queue.remove(entry["id"])
    assert _files(experiment.dir) == before and queue.state().entries == ()


@pytest.mark.parametrize("kept", ["nonsense", 3, ["status"]])
def test_what_a_launch_kept_that_cannot_be_read_deletes_nothing(experiment, kept):
    entry, folder, _found_by = _new_run(experiment, "analysis")
    queue = _add_paused({**entry, "record_before": kept})
    before = _files(experiment.dir)
    queue.remove(entry["id"])
    assert folder.is_dir() and _files(experiment.dir) == before
    assert queue.state().entries == ()


def test_a_reference_that_cannot_be_read_keeps_the_run_listed(experiment):
    entry, folder, _found_by = _new_run(experiment, "analysis")
    queue = _add_paused(entry)
    reference = folder / run_facts.LIBRARIES_FILENAME
    whole = reference.read_bytes()
    reference.write_bytes(b"{")
    with pytest.raises(QueueError, match="libraries.yaml cannot be read"):
        queue.remove(entry["id"])
    _being_removed(queue, entry)
    reference.write_bytes(whole)
    queue.remove(entry["id"])
    assert not folder.exists() and queue.state().entries == ()


@pytest.mark.parametrize("what", ["remove", "cancel"])
def test_a_run_of_an_experiment_that_is_gone_just_leaves_the_queue(
    experiment, tmp_path, what
):
    """Its folder was moved or deleted. There is nothing to undo and no record to end;
    both raised, and the run could not be got rid of."""
    other = Experiment.create("other", tmp_path)
    other.create_recording("recording_001")
    entry, _folder, _found_by = _new_run(other, "run")
    other.close()
    queue = _add_paused(entry)
    os.rename(other.dir, tmp_path / "moved")
    getattr(queue, what)(entry["id"])
    assert queue.state().entries == ()
    left = Path(other.dir)
    assert not (left / "config.yaml").exists() and not (left / "runs").exists()


def test_a_move_that_nobody_answered_asked_twice_moves_once(experiment, monkeypatch):
    entries = [
        queue_stand_in.job_entry(experiment.dir, run_id=f"an_0{n}") for n in range(4)
    ]
    queue = _add_paused(*entries)
    last = entries[-1]["id"]
    queue_stand_in.stop_left_running(queue_store.queue_dir())
    with (
        monkeypatch.context() as silent,  # its short wait ends with the block
        queue_files.no_scheduler_answers(silent),
    ):
        for _again in range(2):
            with pytest.raises(QueueNotAnsweringError) as told:
                queue.move(last, by=-1)
    assert "as soon as it answers: do not ask again" in str(told.value)
    queue.pause()  # starts the next scheduler, which applies both
    assert _order().index(last) == 2


def _a_run_whose_processes_are_gone(experiment, state: str) -> dict:
    """A tracking run of two recordings that a restart took: its entry as the queue's
    file has it, ``state`` being what it says of both pieces."""
    recordings = ("recording_001", "recording_002")
    dead = queue_files.dead_pid()
    listed = {
        each: {"run_id": f"track_0{n}", "status": "running"}
        for n, each in enumerate(recordings, 1)
    }
    for each, info in listed.items():
        queue_files.recording_job(
            experiment, each, info["run_id"], processing_run_id="run_001", pid=dead
        )
    queue_files.processing_run(
        experiment,
        "run_001",
        recordings,
        status="running",
        coordinator_pid=dead,
        per_recording=listed,
    )
    entry = queue_stand_in.run_entry(
        experiment.dir, recordings, run_id="run_001", module_id="tracking"
    )
    pieces = {
        each: {
            "state": state,
            "granted_at": "x",
            "stage_run_id": info["run_id"],
            "run_dir": f"recordings/{each}/tracking/{info['run_id']}",
        }
        for each, info in listed.items()
    }
    more = {}
    for piece in pieces.values():
        if state == "cut_off":
            piece["reason"] = "cut off by a restart"
            more = {"paused": True, "paused_reason": "restart"}
        else:
            piece.update(pid=dead, coordinator_pid=dead)
    entry = queue_files.listed(entry, state=state, pieces=pieces, **more)
    queue_files.write_queue([entry], scheduler={"pid": dead, "create_time": 1.0})
    return entry


def test_one_recording_cancelled_first_thing_after_a_restart_ends_everywhere(
    experiment,
):
    """The cancel is what starts the next scheduler, which only then finds out that the
    run was cut off. The queue said cancelled, and the run's record went on saying
    ``running`` of a recording nothing would ever run again."""
    entry = _a_run_whose_processes_are_gone(experiment, "running")
    queue = Queue.local()
    queue.cancel(entry["id"], recording_id="recording_001")
    record = runs_store.read_run(experiment.dir, "run_001")
    assert record["per_recording"]["recording_001"]["status"] == "cancelled"
    first, second = queue.entry(entry["id"]).steps[0].pieces
    assert (first.state, second.state) == ("cancelled", "cut_off")


def test_a_failed_cancel_of_a_cut_off_recording_can_be_repeated(
    experiment, monkeypatch
):
    """The queue was told and the disk was full. Asked again, the queue no longer calls
    the recording cut off, and its records went on saying ``running``."""
    entry = _a_run_whose_processes_are_gone(experiment, "cut_off")
    queue = Queue.local()

    def full(*_args, **_kwargs):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as disk:
        disk.setattr(api_experiment, "mark_cut_off_cancelled", full)
        with pytest.raises(OSError, match="No space left"):
            queue.cancel(entry["id"], recording_id="recording_001")
    queue.cancel(entry["id"], recording_id="recording_001")
    record = runs_store.read_run(experiment.dir, "run_001")
    assert record["per_recording"]["recording_001"]["status"] == "cancelled"
    assert record["per_recording"]["recording_002"]["status"] == "running"


def test_remove_of_another_experiments_entry_lets_go_of_that_experiment(
    experiment, tmp_path
):
    """The app removes an entry of an experiment it does not have open: it goes on
    holding only the experiment it had."""
    other = Experiment.create("other", tmp_path)
    entry, folder, found_by = _new_run(other, "analysis")
    other.close()
    assert not experiment_lock.held_here(other.dir)
    queue = Queue.local()
    queue.pause()
    assert queue_store.ask("add", entry, code=code_stand_in.session_copy())["ok"]

    queue.remove(entry["id"])

    assert queue.find(other.dir, *found_by) is None and not folder.exists()
    assert experiment_lock.held_here(experiment.dir)
    assert not experiment_lock.held_here(other.dir)


# --------------------------------------------------------------------------- #
# what started is not removed; after a restart
# --------------------------------------------------------------------------- #
_STARTED = "analysis has started, so it cannot be removed. Cancel it instead."


def _kill_everything(*pids: int) -> None:
    """The restart: the scheduler and every piece killed outright."""
    for pid in pids:
        local._kill_tree(pid, force=True)
    code_stand_in.until(
        lambda: all(not local.pid_alive(pid) for pid in pids), "all to be gone"
    )
    assert not queue_store.scheduler_alive()
    # A killed process lets go of its lock a moment after it reads as gone.
    lock = queue_store.queue_dir() / queue_store.SCHEDULER_LOCK_FILENAME
    code_stand_in.until(lambda: not queue_store._lock_taken(lock), "its lock")


@pytest.mark.parametrize("resume", ["resume", "resume_entry"])
def test_after_a_restart_what_waited_starts_and_what_was_cut_off_waits_for_a_resume(
    experiment, stand_in, monkeypatch, tmp_path, resume
):
    """Remove is refused for a run that started, and for the same run once a restart
    has cut it off; its files are untouched both times. After the restart the queue
    is not paused, the run that waited starts with no resume, and the resume puts the
    cut-off run first and runs it again."""
    _one_gpu(monkeypatch, tmp_path)
    queue = Queue.local()
    cut, cut_dir = _add(experiment, stand_in, "an_01", gpus=1)
    reading = _wait_running(cut, cut_dir)
    waited, waited_dir = _add(experiment, stand_in, "an_02", gpus=1)

    # It has started.
    files = _files(cut_dir)
    with pytest.raises(QueueRefusedError) as refused:
        queue.remove(cut["id"])
    assert str(refused.value) == _STARTED
    assert _files(cut_dir) == files and _states(cut) == ["running"]
    assert queue.restart_notice() is None

    _kill_everything(reading["scheduler"]["pid"], _piece(reading, cut)["pid"])
    (cut_dir / "told.json").unlink()
    queue_store.wake()  # what the next Detail to open does

    # The run that waited has the GPU, with no resume.
    _wait_running(waited, waited_dir)
    state = queue.state()
    assert (state.paused_reason, state.cut_off) == (None, 1)
    assert state.headline == (
        "Queue: running. 1 running, 0 waiting. 1 run was cut off by a restart."
    )
    listed = queue.entry(cut["id"])
    assert (listed.state, listed.paused, listed.paused_reason) == (
        "cut_off",
        True,
        "restart",
    )
    assert queue.restart_notice() == (
        "1 run was cut off by a restart. Resume it to run it again."
    )
    assert queue.restart_notice(for_command=True) == (
        '1 run was cut off by a restart. Run "detail queue resume" to run it again.'
    )
    assert not (cut_dir / "told.json").exists()  # it waits for a person
    # Cut off, it has started all the same.
    files = _files(cut_dir)
    with pytest.raises(QueueRefusedError) as refused:
        queue.remove(cut["id"])
    assert str(refused.value) == _STARTED
    assert _files(cut_dir) == files and rundir.read_status(cut_dir).value == "running"

    if resume == "resume":
        queue.resume()
    else:
        queue.resume_entry(cut["id"])
    # To the front, and it waits there for the GPU the other run has.
    assert _order() == [cut["id"], waited["id"]]
    listed = queue.entry(cut["id"])
    assert (listed.paused, listed.paused_reason) == (False, None)
    assert queue.state().cut_off == 0 and queue.restart_notice() is None
    _let_finish(waited, waited_dir)
    _wait_running(cut, cut_dir)
    told = code_stand_in.read_json(cut_dir / "told.json")
    assert told["argv"][-2:] == [str(cut_dir), "--restarted"]  # it runs again
    _let_finish(cut, cut_dir)
