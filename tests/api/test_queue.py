"""``Queue``: the job queue's read side and its cancel, from hand-written queue files
(``DESIGN_PLAN.md`` §15 *The job queue in the API, the CLI and the app*).

**No scheduler runs here.** A test writes ``queue.json`` as a scheduler would have left
it, and the records of the runs it names as their launches would have
(``tests/queue_files.py``). Where the code under test sends a request, the test holds
``scheduler.lock`` itself, so none is started and none answers: that is also the case
"a scheduler that does not answer does not stop a cancel". What a real scheduler makes
of a ``cancel`` is ``tests/executor/test_scheduler.py``'s, and cancelling one recording
of a run that a real coordinator runs is tested with the coordinators
(``tests/executor/``).

**The classes these hold.**

- *A reader that guesses.* Every member of the four dataclasses is read off
  ``queue.json`` by name, and a key or an entry this Detail does not know stops no read.
- *A run nobody knows is waiting.* ``find`` is what "the queue lists this run" means:
  it takes each kind of run, finds a run whose ``add`` no scheduler has answered, and
  finds it however the experiment's folder is spelled.
- *A cancel that only marks the record.* Every cancel tells the queue first, so a run
  cancelled while it waits is never started; and a cancel is never stopped by a
  scheduler that does not answer, or by a queue file that cannot be read.
- *A cancel that says the wrong thing.* What a restart cut off ends ``cancelled`` with
  ``cut off by a restart, then cancelled``, not as cancelled by the user.
- *A record written only at the end of work that can raise half way.* A run's cancel
  tries every process and then raises the first failure. The run's record was written
  after that point alone, so the recordings the cancel had stopped went on saying
  ``running`` in the run's ``per_recording`` beside jobs that said ``cancelled``. What
  was stopped is written before the error is raised, and the run's own status stays
  active. Not when it is the coordinator that could not be stopped: it is alive and
  writes the record itself.
- *A cancel the queue never hears of.* Made while no scheduler runs and none can be
  started, a cancel still stops the run, and the file still lists the entry, which
  only a scheduler can take out. The request stays in the folder for the next one.
"""

from __future__ import annotations

import dataclasses
import inspect
import os
import re
from datetime import datetime
from datetime import timezone
from pathlib import Path

import pydantic
import pytest

import detail.api
from detail.api import active
from detail.api import queue as api_queue
from detail.api import recording as api_recording
from detail.api.experiment import AnalysisRun
from detail.api.experiment import AttachedDistillRun
from detail.api.experiment import AttachedJobRun
from detail.api.experiment import AttachedRun
from detail.api.experiment import DatasetRun
from detail.api.experiment import Experiment
from detail.api.experiment import ExportRun
from detail.api.experiment import ModelRun
from detail.api.queue import Queue
from detail.api.queue import QueueEntry
from detail.api.queue import QueuePiece
from detail.api.queue import QueueState
from detail.api.queue import QueueStep
from detail.api.recording import RecordingRun
from detail.core import processes
from detail.core.errors import CodeChangedError
from detail.core.errors import CodeCopyError
from detail.core.errors import QueueError
from detail.core.errors import QueueNotAnsweringError
from detail.core.errors import QueueRefusedError
from detail.core.errors import UnreadableFileError
from detail.core.errors import StillRunningError
from detail.executor import local
from detail.executor import rundir
from detail.executor.handles import ExecutorRunHandle
from detail.storage import distill_runs as distill_store
from detail.storage import experiment_lock
from detail.storage import queue_store
from detail.storage import runs as runs_store
from tests import queue_files
from tests import queue_stand_in

_CUT_OFF = {
    "code": "cut_off",
    "text": "cut off by a restart; resume it to run it again",
}
_THEN_CANCELLED = "cut off by a restart, then cancelled"
_NOT_RUN = "not run: the run was cancelled first"


@pytest.fixture
def experiment(tmp_path) -> Experiment:
    """An experiment this process holds, with three recordings."""
    made = Experiment.create("open_field", tmp_path)
    for recording_id in ("recording_001", "recording_002", "recording_003"):
        made.create_recording(recording_id)
    return made


# --------------------------------------------------------------------------- #
# the dataclasses, whole
# --------------------------------------------------------------------------- #
def test_the_dataclasses_have_the_design_texts_members_in_its_order():
    names = lambda cls: [field.name for field in dataclasses.fields(cls)]  # noqa: E731
    assert names(QueuePiece) == [
        "key",
        "recording_id",
        "state",
        "gpus",
        "stage_run_id",
        "status",
        "reason",
    ]
    assert names(QueueStep) == [
        "index",
        "module_id",
        "run_id",
        "state",
        "done",
        "total",
        "pieces",
    ]
    assert names(QueueEntry) == [
        "id",
        "position",
        "kind",
        "experiment_dir",
        "experiment_name",
        "label",
        "run_id",
        "state",
        "status_text",
        "waiting_for",
        "gpus",
        "paused",
        "paused_reason",
        "use_busy_gpus",
        "why_not_removed",
        "added_at",
        "started_at",
        "steps",
    ]
    assert names(QueueState) == [
        "paused_reason",
        "cut_off",
        "removing",
        "scheduler_alive",
        "headline",
        "entries",
        "gpus",
        "cpu_slots",
        "rebuilt_at",
    ]
    for cls in (QueuePiece, QueueStep, QueueEntry, QueueState):
        assert cls.__dataclass_params__.frozen, cls


def _two_entries(experiment) -> tuple[dict, dict]:
    """A processing run with one recording running on GPU 1 and one waiting, and an
    analysis job a restart cut off, for which Start anyway was said."""
    run = queue_stand_in.run_entry(
        experiment.dir,
        ("recording_001", "recording_002", "recording_003"),
        run_id="run_014",
        module_id="detection",
    )
    run = queue_files.listed(
        run,
        state="running",
        status_text="detection · 1 of 3",
        # A running entry still says why its other pieces wait.
        waiting_for={"code": "gpu", "text": "waiting for a GPU"},
        pieces={
            "recording_001": {
                "state": "running",
                "gpus": [1],
                "stage_run_id": "det_04",
                "started_at": "2026-12-15T09:43:14Z",
            },
            "recording_003": {
                "state": "done",
                "gpus": [0],
                "stage_run_id": "det_03",
                "status": "complete",
                "started_at": "2026-12-15T09:43:11Z",
            },
        },
    )
    job = queue_stand_in.job_entry(experiment.dir, run_id="an_03", label="location")
    job = queue_files.listed(
        job,
        state="cut_off",
        paused=True,
        paused_reason="restart",
        use_busy_gpus=True,
        waiting_for=_CUT_OFF,
        status_text=_CUT_OFF["text"],
        pieces={
            "job": {
                "state": "cut_off",
                "reason": "cut off by a restart",
                "was_cut_off": True,
            }
        },
    )
    return run, job


def _expected(experiment, run: dict, job: dict) -> tuple[QueueEntry, QueueEntry]:
    folder = Path(queue_store.experiment_key(experiment.dir))
    return (
        QueueEntry(
            id=run["id"],
            position=1,
            kind="run",
            experiment_dir=folder,
            experiment_name="open_field",
            label="detection",
            run_id="run_014",
            state="running",
            status_text="detection · 1 of 3",
            waiting_for=("gpu", "waiting for a GPU"),
            gpus=(1,),  # a piece that is done has given its GPU back
            paused=False,
            paused_reason=None,
            use_busy_gpus=False,
            why_not_removed=(
                "detection has started, so it cannot be removed. Cancel it instead."
            ),
            added_at=run["added_at"],
            started_at="2026-12-15T09:43:11Z",
            steps=(
                QueueStep(
                    index=1,
                    module_id="detection",
                    run_id="run_014",
                    state="ready",
                    done=1,
                    total=3,
                    pieces=(
                        QueuePiece(
                            key="recording_001",
                            recording_id="recording_001",
                            state="running",
                            gpus=(1,),
                            stage_run_id="det_04",
                            status=None,
                            reason=None,
                        ),
                        QueuePiece(
                            key="recording_002",
                            recording_id="recording_002",
                            state="waiting",
                            gpus=(),
                            stage_run_id=None,
                            status=None,
                            reason=None,
                        ),
                        QueuePiece(
                            key="recording_003",
                            recording_id="recording_003",
                            state="done",
                            gpus=(0,),
                            stage_run_id="det_03",
                            status="complete",
                            reason=None,
                        ),
                    ),
                ),
            ),
        ),
        QueueEntry(
            id=job["id"],
            position=2,
            kind="job",
            experiment_dir=folder,
            experiment_name="open_field",
            label="location",
            run_id="an_03",
            state="cut_off",
            status_text=_CUT_OFF["text"],
            waiting_for=("cut_off", _CUT_OFF["text"]),
            gpus=(),
            paused=True,
            paused_reason="restart",
            use_busy_gpus=True,
            why_not_removed=(
                "location has started, so it cannot be removed. Cancel it instead."
            ),
            added_at=job["added_at"],
            started_at=None,
            steps=(
                QueueStep(
                    index=1,
                    module_id="location",
                    run_id="an_03",
                    state="ready",
                    done=0,
                    total=1,
                    pieces=(
                        QueuePiece(
                            key="job",
                            recording_id=None,
                            state="cut_off",
                            gpus=(),
                            stage_run_id=None,
                            status=None,
                            reason="cut off by a restart",
                        ),
                    ),
                ),
            ),
        ),
    )


_GPUS = [
    {
        "index": 0,
        "uuid": "GPU-8932f937",
        "name": "NVIDIA RTX A6000",
        "memory_gb": 48.0,
        "memory_used_gb": 21.4,
        "use": "free",
        "other_pids": [],
    },
    {
        "index": 1,
        "uuid": "GPU-1c0e",
        "name": "NVIDIA RTX A6000",
        "memory_gb": 48.0,
        "memory_used_gb": 11.2,
        "use": "detail",
        "other_pids": [],
    },
]


def test_state_gives_every_member_of_the_queue_and_of_its_entries(experiment):
    run, job = _two_entries(experiment)
    queue_files.write_queue(
        [run, job],
        gpus=_GPUS,
        settings={"cpu_slots": 3},
        rebuilt_at="2026-12-15T09:00:00Z",
    )
    assert Queue.local().state() == QueueState(
        paused_reason=None,
        cut_off=1,
        removing=0,
        scheduler_alive=False,
        headline="Queue: running. 1 running, 0 waiting. 1 run was cut off by a restart.",
        entries=_expected(experiment, run, job),
        gpus=tuple(_GPUS),
        cpu_slots=3,
        rebuilt_at="2026-12-15T09:00:00Z",
    )


def test_entry_gives_one_entry_by_its_id_with_its_place(experiment):
    run, job = _two_entries(experiment)
    queue_files.write_queue([run, job])
    first, second = _expected(experiment, run, job)
    assert Queue.local().entry(run["id"]) == first
    assert Queue.local().entry(job["id"]) == second


def test_entry_of_an_id_the_queue_does_not_have_says_so(experiment):
    queue_files.write_queue(_two_entries(experiment))
    with pytest.raises(QueueError) as refused:
        Queue.local().entry("q000000")
    assert str(refused.value) == "q000000 is not in the queue."


def test_with_no_queue_file_the_queue_is_empty_and_has_this_computers_slots():
    """No scheduler has run yet. The suite's computer has four cores, so two slots."""
    assert Queue.local().state() == QueueState(
        paused_reason=None,
        cut_off=0,
        removing=0,
        scheduler_alive=False,
        headline="Queue: running. 0 running, 0 waiting.",
        entries=(),
        gpus=(),
        cpu_slots=2,
        rebuilt_at=None,
    )


def test_state_says_whether_the_scheduler_the_file_names_is_alive():
    queue_files.write_queue(
        scheduler={
            "pid": os.getpid(),
            "create_time": processes.process_start(os.getpid()),
        }
    )
    assert Queue.local().state().scheduler_alive is True
    queue_files.write_queue(scheduler={"pid": queue_files.dead_pid(), "create_time": 1})
    assert Queue.local().state().scheduler_alive is False


def test_a_reader_stops_on_nothing_it_does_not_know(experiment):
    """The file passes between copies of Detail: a key this one does not know is read
    past at every level, and so is an entry that is no entry."""
    run, _job = _two_entries(experiment)
    run["from_a_later_detail"] = {"anything": 1}
    run["steps"][0]["from_a_later_detail"] = [1]
    run["steps"][0]["pieces"][0]["from_a_later_detail"] = "kept"
    odd = {"id": "q0dd000", "steps": "none", "waiting_for": "soon", "paused": None}
    queue_files.write_queue([run, "not an entry", odd], from_a_later_detail=True)
    state = Queue.local().state()
    assert [entry.id for entry in state.entries] == [run["id"], "q0dd000"]
    assert state.entries[1].steps == () and state.entries[1].waiting_for is None
    assert state.entries[1].state == "waiting" and state.entries[1].run_id is None


def test_a_queue_file_that_cannot_be_read_is_not_an_empty_queue():
    queue_files.spoil_queue()
    with pytest.raises(UnreadableFileError, match="queue.json cannot be read"):
        Queue.local().state()


# --------------------------------------------------------------------------- #
# the headline
# --------------------------------------------------------------------------- #
def _entries_in(experiment, states: str) -> list[dict]:
    """One entry for each letter: ``r`` running, ``w`` waiting, ``p`` paused by the
    user, ``c`` cut off by a restart."""
    members = {
        "r": {"state": "running"},
        "w": {"state": "waiting"},
        "p": {"state": "paused", "paused": True, "paused_reason": "user"},
        "c": {"state": "cut_off", "paused": True, "paused_reason": "restart"},
    }
    return [
        queue_files.listed(
            queue_stand_in.job_entry(experiment.dir, run_id=f"an_{place:02d}"),
            **members[letter],
        )
        for place, letter in enumerate(states, 1)
    ]


@pytest.mark.parametrize(
    "states, paused, headline, cut_off",
    [
        ("", False, "Queue: running. 0 running, 0 waiting.", 0),
        ("rww", False, "Queue: running. 1 running, 2 waiting.", 0),
        # A run the user paused waits, like any run that has not started.
        ("rrwp", False, "Queue: running. 2 running, 2 waiting.", 0),
        ("rww", True, "Queue is paused. 2 waiting.", 0),
        (
            "rwc",
            False,
            "Queue: running. 1 running, 1 waiting. 1 run was cut off by a restart.",
            1,
        ),
        (
            "wcc",
            False,
            "Queue: running. 0 running, 1 waiting. 2 runs were cut off by a restart.",
            2,
        ),
        (
            "wccc",
            True,
            "Queue is paused. 1 waiting. 3 runs were cut off by a restart.",
            3,
        ),
    ],
)
def test_the_headline_has_three_texts(experiment, states, paused, headline, cut_off):
    queue_files.write_queue(
        _entries_in(experiment, states),
        paused=paused,
        paused_reason="user" if paused else None,
    )
    state = Queue.local().state()
    assert state.headline == headline
    assert state.cut_off == cut_off
    # A restart pauses no queue: only the user's pause is the queue's own.
    assert state.paused_reason == ("user" if paused else None)


# --------------------------------------------------------------------------- #
# find: what "the queue lists this run" means
# --------------------------------------------------------------------------- #
def _an_entry_of_each_kind(experiment) -> dict[str, tuple[str, dict]]:
    """For each kind ``find`` takes: the id of a run of that kind, and its entry."""
    out = {
        "run": ("run_014", queue_stand_in.run_entry(experiment.dir, run_id="run_014")),
        "distill": (
            "distill_002",
            queue_stand_in.run_entry(
                experiment.dir,
                run_id="distill_002",
                module_id="distill",
                entry_kind="distill",
                pieces=(("label", None, 1), ("train", None, 1)),
            ),
        ),
    }
    for kind, (*_others, _step, listing) in queue_files.JOB_KINDS.items():
        run_id = f"{kind}_003"
        out[listing] = (run_id, queue_files.job_entry(experiment, kind, run_id))
    return out


def test_find_takes_every_kind_of_run_the_listing_has_but_an_import():
    """An import is not queued; every other family of run is."""
    listed = {kind.kind for kind in active.RUN_KINDS} - {"import"}
    assert set(api_queue.STEP_KINDS) == listed


@pytest.mark.parametrize("kind", sorted(api_queue.STEP_KINDS))
def test_find_finds_a_run_of_each_kind_in_the_queue_file(experiment, kind):
    entries = _an_entry_of_each_kind(experiment)
    queue_files.write_queue(
        [queue_files.listed(entry) for _id, entry in entries.values()]
    )
    run_id, entry = entries[kind]
    found = Queue.local().find(experiment.dir, kind, run_id)
    assert (found.id, found.run_id) == (entry["id"], run_id)
    assert found.position == list(entries).index(kind) + 1
    assert found.waiting_for == ("gpu", "waiting for a GPU")
    # The run's id under another kind, and another id under this one, name no entry.
    other = next(each for each in api_queue.STEP_KINDS if each != kind)
    assert Queue.local().find(experiment.dir, other, run_id) is None
    assert Queue.local().find(experiment.dir, kind, "nothing_404") is None


def test_find_finds_a_run_whose_add_no_scheduler_has_answered(experiment, monkeypatch):
    """Its record says ``pending`` and only its request names it. It has no place yet."""
    entry = queue_files.job_entry(experiment, "analysis", "an_03")
    with queue_files.no_scheduler_answers(monkeypatch):
        queue_store.send_request("add", entry)
    found = Queue.local().find(experiment.dir, "analysis_run", "an_03")
    assert (found.id, found.position, found.state) == (entry["id"], 0, "waiting")
    assert found.waiting_for is None and found.status_text == ""
    assert Queue.local().entry(entry["id"]) == found
    # Once a scheduler lists it, the file's entry is the one given.
    queue_files.write_queue([queue_files.listed(entry)])
    assert Queue.local().find(experiment.dir, "analysis_run", "an_03").position == 1


def test_find_knows_an_experiment_by_any_spelling_of_its_folder(
    experiment, tmp_path, monkeypatch
):
    link = tmp_path / "shortcut"
    try:
        link.symlink_to(experiment.dir, target_is_directory=True)
    except OSError:
        pytest.skip("this user may not make a symbolic link")
    monkeypatch.chdir(experiment.dir.parent)
    entry = queue_stand_in.run_entry(experiment.dir, run_id="run_014")
    queue_files.write_queue([queue_files.listed(entry)])
    for spelling in (experiment.dir, str(experiment.dir), link, experiment.dir.name):
        assert Queue.local().find(spelling, "run", "run_014").id == entry["id"]
    another = Experiment.create("another", tmp_path)
    assert Queue.local().find(another.dir, "run", "run_014") is None


def test_find_refuses_a_kind_that_is_no_kind_of_run(experiment):
    with pytest.raises(ValueError) as refused:
        Queue.local().find(experiment.dir, "analysis", "an_03")
    assert str(refused.value) == (
        "'analysis' is not a kind of run the queue lists; give one of run, "
        "analysis_run, dataset, model, export, distill"
    )


# --------------------------------------------------------------------------- #
# readers_of
# --------------------------------------------------------------------------- #
def _reading(entry: dict, *inputs: tuple) -> dict:
    entry["steps"][0]["inputs"] = [
        {"recording_id": recording_id, "module_id": module_id, "run_id": run_id}
        for recording_id, module_id, run_id in inputs
    ]
    return entry


def test_readers_of_gives_the_entries_that_read_a_run_a_recording_or_anything(
    experiment, tmp_path, monkeypatch
):
    tracking = _reading(
        queue_stand_in.run_entry(
            experiment.dir,
            ("recording_001", "recording_002"),
            run_id="run_015",
            module_id="tracking",
        ),
        ("recording_001", "detection", "det_04"),
        ("recording_002", "detection", "det_04"),
        (None, "model", "model_002"),
    )
    training = _reading(
        queue_files.job_entry(experiment, "model", "model_003", label="training"),
        (None, "dataset", "dataset_004"),
    )
    dataset = _reading(
        queue_files.job_entry(experiment, "dataset", "dataset_005"),
        (None, "processing", "run_014"),
    )
    another = Experiment.create("another", tmp_path)
    elsewhere = _reading(
        queue_stand_in.run_entry(another.dir, run_id="run_015", module_id="tracking"),
        ("recording_001", "detection", "det_04"),
    )
    queue_files.write_queue(
        [
            queue_files.listed(elsewhere),
            queue_files.listed(
                tracking,
                pieces={"recording_002": {"state": "done", "status": "complete"}},
            ),
            queue_files.listed(training),
        ]
    )
    with queue_files.no_scheduler_answers(monkeypatch):
        queue_store.send_request(
            "add", dataset
        )  # not answered yet: it reads all the same

    def readers(**target) -> list[str]:
        return [
            entry.id for entry in Queue.local().readers_of(experiment.dir, **target)
        ]

    # A run, as a step's `inputs` name it.
    assert readers(run=("model", "model_002")) == [tracking["id"]]
    assert readers(run=("dataset", "dataset_004")) == [training["id"]]
    assert readers(run=("processing", "run_014")) == [dataset["id"]]
    assert readers(run=("detection", "det_04")) == [tracking["id"]]
    assert readers(run=("detection", "det_05")) == []
    assert readers(run=("tracking", "det_04")) == []
    # A run on one recording: a per-recording id is one recording's.
    on = lambda rid: readers(
        recording_id=rid, run=("detection", "det_04")
    )  # noqa: E731
    assert on("recording_001") == [tracking["id"]]
    assert on("recording_003") == []
    assert readers(recording_id="recording_003", run=("model", "model_002")) == [
        tracking["id"]
    ]  # a model is no recording's
    # A recording: a piece on it that has not ended.
    assert readers(recording_id="recording_001") == [tracking["id"]]
    assert readers(recording_id="recording_002") == []  # its piece is done
    assert readers(recording_id="recording_003") == []
    # Neither: every unfinished entry of the experiment, in queue order, then the adds.
    assert readers() == [tracking["id"], training["id"], dataset["id"]]
    assert [entry.position for entry in Queue.local().readers_of(experiment.dir)] == [
        2,
        3,
        0,
    ]
    assert [entry.id for entry in Queue.local().readers_of(another.dir)] == [
        elsewhere["id"]
    ]


# --------------------------------------------------------------------------- #
# a handle's `waiting`
# --------------------------------------------------------------------------- #
def _handles(experiment) -> dict[str, tuple]:
    """Each handle that answers ``waiting`` from the queue: the kind and id ``find``
    is asked, and the handle."""
    out = {
        "AttachedRun": ("run", "run_014", AttachedRun(experiment, "run_014")),
        "RecordingRun": (
            "run",
            "run_014",
            RecordingRun(experiment.dir, "recording_001", "run_014"),
        ),
        "AttachedDistillRun": (
            "distill",
            "distill_002",
            AttachedDistillRun(experiment, "distill_002"),
        ),
        "DatasetRun": (
            "dataset",
            "dataset_003",
            DatasetRun(None, experiment, "dataset_003"),
        ),
        "ModelRun": ("model", "model_003", ModelRun(None, experiment, "model_003")),
        "AnalysisRun": (
            "analysis_run",
            "analysis_003",
            AnalysisRun(None, experiment, "analysis_003"),
        ),
        "ExportRun": (
            "export",
            "export_003",
            ExportRun(None, experiment, "export_003"),
        ),
    }
    for kind, (*_others, _step, listing) in queue_files.JOB_KINDS.items():
        run_id = f"{kind}_003"
        out[f"attach_job_run({kind})"] = (
            listing,
            run_id,
            experiment.attach_job_run(kind, run_id),
        )
    return out


_HANDLES = [
    "AttachedRun",
    "RecordingRun",
    "AttachedDistillRun",
    "DatasetRun",
    "ModelRun",
    "AnalysisRun",
    "ExportRun",
    "attach_job_run(analysis)",
    "attach_job_run(dataset)",
    "attach_job_run(model)",
    "attach_job_run(export)",
]


def test_every_handle_that_asks_the_queue_is_tried_here(experiment):
    assert sorted(_handles(experiment)) == sorted(_HANDLES)
    assert {name for name in _HANDLES if name.startswith("attach_job_run")} == {
        f"attach_job_run({kind})" for kind in Experiment._JOB_RUN_KINDS
    }


@pytest.mark.parametrize("name", _HANDLES)
def test_a_handles_waiting_is_the_queues_text_until_the_run_has_started(
    experiment, name
):
    kind, run_id, handle = _handles(experiment)[name]
    entry = _an_entry_of_each_kind(experiment)[kind][1]
    assert handle.waiting is None  # no queue file: nothing lists it

    waits = {"code": "same_recording", "text": "waiting for run_013, which runs it"}
    queue_files.write_queue(
        [queue_files.listed(entry, waiting_for=waits, status_text=waits["text"])]
    )
    assert handle.waiting == "waiting for run_013, which runs it"

    # Started: `running`, also while others of its pieces still wait.
    queue_files.write_queue(
        [queue_files.listed(entry, state="running", waiting_for=waits)]
    )
    assert handle.waiting is None

    # Cut off by a restart: it waits for a person, and says so.
    queue_files.write_queue(
        [queue_files.listed(entry, state="cut_off", waiting_for=_CUT_OFF)]
    )
    assert handle.waiting == _CUT_OFF["text"]

    queue_files.write_queue([])  # it left the queue
    assert handle.waiting is None
    queue_files.spoil_queue()  # a file that cannot be read says nothing
    assert handle.waiting is None


def test_a_handle_that_does_not_ask_the_queue_waits_for_nothing(experiment, tmp_path):
    """``RunHandle.waiting`` is ``None`` by default."""
    assert ExecutorRunHandle(None, "an_01").waiting is None
    bare = AttachedJobRun(tmp_path, "an_01", experiment_dir=experiment.dir)
    assert bare.waiting is None


# --------------------------------------------------------------------------- #
# cancel
# --------------------------------------------------------------------------- #
def _cancels_sent() -> list[dict]:
    return [request["body"] for request in queue_files.requests("cancel")]


def test_cancel_of_another_experiments_entry_lets_go_of_that_experiment(
    experiment, tmp_path, monkeypatch
):
    """The app cancels an entry of an experiment it does not have open: it goes on
    holding only the experiment it had."""
    other = Experiment.create("other", tmp_path)
    other.close()
    run_dir = queue_files.job_run(other, "analysis", "an_01")
    entry = queue_files.job_entry(other, "analysis", "an_01")
    queue_files.write_queue([queue_files.listed(entry)])
    assert not experiment_lock.held_here(other.dir)

    with queue_files.no_scheduler_answers(monkeypatch):
        Queue.local().cancel(entry["id"])

    assert _cancels_sent() == [{"entry_id": entry["id"]}]  # told, and told once
    assert queue_files.read_job_json(run_dir)["status"] == "cancelled"
    assert queue_files.job_record(other, "analysis", "an_01")["status"] == "cancelled"
    assert rundir.cancel_requested(run_dir)  # a worker started later runs nothing
    assert experiment_lock.held_here(experiment.dir)
    assert not experiment_lock.held_here(other.dir)


def test_cancel_of_another_experiments_entry_keeps_it_when_it_was_opened_meanwhile(
    experiment, tmp_path, monkeypatch
):
    """The app cancels an entry of an experiment it does not have open, and the user
    opens that experiment while the cancel still runs. The cancel let go of it at its
    end, since it had not been held before: the app then showed an experiment open
    that it no longer held. It is kept now (``release_unless_asked_again``)."""
    other = Experiment.create("other", tmp_path)
    other.close()
    queue_files.job_run(other, "analysis", "an_01")
    entry = queue_files.job_entry(other, "analysis", "an_01")
    queue_files.write_queue([queue_files.listed(entry)])
    assert not experiment_lock.held_here(other.dir)
    opened = []
    cancel_analysis = Experiment.cancel_analysis

    def cancel_while_the_app_opens_it(self, run_id):
        opened.append(Experiment.open(other.dir))  # what the app's open does
        return cancel_analysis(self, run_id)

    monkeypatch.setattr(Experiment, "cancel_analysis", cancel_while_the_app_opens_it)
    with queue_files.no_scheduler_answers(monkeypatch):
        Queue.local().cancel(entry["id"])

    assert opened  # the stand-in ran: with none, the line below proves nothing
    assert experiment_lock.held_here(other.dir)
    opened[0].close()  # the app's own close still lets go
    assert not experiment_lock.held_here(other.dir)


def test_cancel_keeps_an_experiment_this_process_had(experiment, monkeypatch):
    run_dir = queue_files.job_run(experiment, "analysis", "an_01")
    entry = queue_files.job_entry(experiment, "analysis", "an_01")
    queue_files.write_queue([queue_files.listed(entry)])
    with queue_files.no_scheduler_answers(monkeypatch):
        Queue.local().cancel(entry["id"])
    assert queue_files.read_job_json(run_dir)["status"] == "cancelled"
    assert experiment_lock.held_here(experiment.dir)


def test_cancel_of_an_entry_the_queue_does_not_have_does_nothing(experiment):
    """Not an error, unlike ``entry``: there is nothing left to cancel."""
    queue_files.write_queue(_two_entries(experiment))
    Queue.local().cancel("q000000")
    assert queue_files.requests() == []


def test_cancel_tells_the_queue_of_an_entry_whose_record_has_ended(
    experiment, monkeypatch
):
    """Its own cancel does nothing for a record that ended, and so tells the queue
    nothing. The entry must still leave, or it would be started."""
    queue_files.job_run(experiment, "analysis", "an_01", status="failed")
    entry = queue_files.job_entry(experiment, "analysis", "an_01")
    queue_files.write_queue([queue_files.listed(entry)])
    with queue_files.no_scheduler_answers(monkeypatch):
        Queue.local().cancel(entry["id"])
    assert _cancels_sent() == [{"entry_id": entry["id"]}]
    assert queue_files.job_record(experiment, "analysis", "an_01")["status"] == "failed"


def test_cancel_of_an_entry_whose_experiment_is_gone_still_tells_the_queue(
    experiment, tmp_path, monkeypatch
):
    entry = queue_files.job_entry(experiment, "analysis", "an_01")
    entry["experiment_dir"] = str(tmp_path / "deleted")
    queue_files.write_queue([queue_files.listed(entry)])
    with queue_files.no_scheduler_answers(monkeypatch):
        Queue.local().cancel(entry["id"])  # it has no record left to end
    assert _cancels_sent() == [{"entry_id": entry["id"]}]


def _cut_off_run(experiment) -> tuple[dict, Path]:
    """A processing run a restart cut off while its first recording ran: that
    recording's job still says ``running`` and its worker is gone, the second never
    started, and the third was cancelled alone while it waited."""
    gone = queue_files.dead_pid()
    job_dir = queue_files.recording_job(
        experiment, "recording_001", "track_01", processing_run_id="run_001", pid=gone
    )
    queue_files.processing_run(
        experiment,
        "run_001",
        ("recording_001", "recording_002", "recording_003"),
        status="running",
        per_recording={"recording_001": {"run_id": "track_01", "status": "running"}},
        coordinator_pid=gone,
    )
    entry = queue_stand_in.run_entry(
        experiment.dir,
        ("recording_001", "recording_002", "recording_003"),
        run_id="run_001",
        module_id="tracking",
        gpus_wanted=0,
    )
    entry = queue_files.listed(
        entry,
        state="cut_off",
        paused=True,
        paused_reason="restart",
        waiting_for=_CUT_OFF,
        pieces={
            "recording_001": {
                "state": "cut_off",
                "reason": "cut off by a restart",
                "was_cut_off": True,
                "stage_run_id": "track_01",
            },
            "recording_003": {"state": "cancelled", "status": "cancelled"},
        },
    )
    return entry, job_dir


def _assert_the_cut_off_run_ended_cancelled(experiment, job_dir: Path) -> None:
    job = queue_files.read_job_json(job_dir)
    assert (job["status"], job["error"]) == ("cancelled", _THEN_CANCELLED)
    told = queue_files.recording_entry(experiment, "recording_001", "track_01")
    assert told["status"] == "cancelled"
    record = runs_store.read_run(experiment.dir, "run_001")
    assert record["status"] == "cancelled"
    assert record["per_recording"] == {
        "recording_001": {
            "run_id": "track_01",
            "status": "cancelled",
            "error": _THEN_CANCELLED,
        },
        "recording_002": {"run_id": None, "status": "cancelled", "error": _NOT_RUN},
        "recording_003": {
            "run_id": None,
            "status": "cancelled",
            "error": "not run: cancelled before it started",
        },
    }
    assert runs_store.cancel_requested(experiment.dir, "run_001")


def test_cancel_is_the_way_out_of_a_run_a_restart_cut_off(experiment, monkeypatch):
    """What still said ``running`` ends ``cancelled``, saying that a restart cut it
    off: the cut-off recording's job and entry, and the run's record. A recording that
    waited ends as after any cancel of the run."""
    entry, job_dir = _cut_off_run(experiment)
    queue_files.write_queue([entry])
    with queue_files.no_scheduler_answers(monkeypatch):
        Queue.local().cancel(entry["id"])
    assert _cancels_sent() == [{"entry_id": entry["id"]}]
    _assert_the_cut_off_run_ended_cancelled(experiment, job_dir)


def test_cancel_run_itself_ends_a_cut_off_run_the_same_way(experiment, monkeypatch):
    """The app's Cancel run reaches ``Experiment.cancel_run``, not ``Queue.cancel``."""
    entry, job_dir = _cut_off_run(experiment)
    queue_files.write_queue([entry])
    with queue_files.no_scheduler_answers(monkeypatch):
        experiment.cancel_run("run_001")
    assert _cancels_sent() == [{"entry_id": entry["id"]}]
    _assert_the_cut_off_run_ended_cancelled(experiment, job_dir)


def test_a_piece_that_waits_again_after_a_resume_is_still_a_cut_off_one(
    experiment, monkeypatch
):
    """Resumed, a cut-off piece waits again and keeps its reason until it starts: its
    job still says ``running`` with no worker behind it."""
    entry, job_dir = _cut_off_run(experiment)
    entry["steps"][0]["pieces"][0]["state"] = "waiting"
    queue_files.write_queue([{**entry, "state": "waiting", "paused": False}])
    with queue_files.no_scheduler_answers(monkeypatch):
        experiment.cancel_run("run_001")
    assert queue_files.read_job_json(job_dir)["error"] == _THEN_CANCELLED


def test_cancel_of_one_cut_off_recording_ends_that_recording_saying_so(
    experiment, monkeypatch
):
    """One recording of a run a restart cut off is cancelled, and the run goes on for
    the others. The queue is told of that recording; its job, its entry in
    ``recording.yaml`` and its entry in the run's record end ``cancelled``, saying
    that a restart cut it off. No coordinator lives to copy that into the run's
    record, so the cancel writes it. The run stays as it was, to be resumed."""
    entry, job_dir = _cut_off_run(experiment)
    queue_files.write_queue([entry])
    with queue_files.no_scheduler_answers(monkeypatch):
        Queue.local().cancel(entry["id"], recording_id="recording_001")
    assert _cancels_sent() == [
        {"entry_id": entry["id"], "recording_id": "recording_001"}
    ]
    job = queue_files.read_job_json(job_dir)
    assert (job["status"], job["error"]) == ("cancelled", _THEN_CANCELLED)
    told = queue_files.recording_entry(experiment, "recording_001", "track_01")
    assert told["status"] == "cancelled"
    record = runs_store.read_run(experiment.dir, "run_001")
    assert record["status"] == "running"  # the run itself was not cancelled
    assert record["per_recording"] == {
        "recording_001": {
            "run_id": "track_01",
            "status": "cancelled",
            "error": _THEN_CANCELLED,
        }
    }
    assert not runs_store.cancel_requested(experiment.dir, "run_001")


def _cancels_one(experiment, monkeypatch, entry) -> None:
    with queue_files.no_scheduler_answers(monkeypatch):
        Queue.local().cancel(entry["id"], recording_id="recording_001")


def test_that_cancel_leaves_the_runs_record_to_a_coordinator_that_lives(
    experiment, monkeypatch
):
    """The record has one writer. A coordinator that is there copies the recording's
    end itself, and a write from here could take back what it had just written."""
    entry, job_dir = _cut_off_run(experiment)
    queue_files.write_queue([entry])
    before = runs_store.read_run(experiment.dir, "run_001")
    monkeypatch.setattr("detail.api.experiment.coordinator_alive", lambda *_a: True)
    _cancels_one(experiment, monkeypatch, entry)
    assert queue_files.read_job_json(job_dir)["status"] == "cancelled"
    assert runs_store.read_run(experiment.dir, "run_001") == before


def test_that_cancel_writes_over_nothing_the_record_says_by_then(
    experiment, monkeypatch
):
    """Stopping the recording takes a while, so the record is read again before it is
    written: what another recording's end added meanwhile stays."""
    entry, _job_dir = _cut_off_run(experiment)
    queue_files.write_queue([entry])
    stop = Experiment._cancel_recording_of_run

    def meanwhile(self, *args, **kwargs):
        stop(self, *args, **kwargs)
        record = runs_store.read_run(self.dir, "run_001")
        record["per_recording"]["recording_002"] = {"run_id": None, "status": "failed"}
        runs_store.write_run(self.dir, "run_001", record)

    monkeypatch.setattr(Experiment, "_cancel_recording_of_run", meanwhile)
    _cancels_one(experiment, monkeypatch, entry)
    recordings = runs_store.read_run(experiment.dir, "run_001")["per_recording"]
    assert recordings["recording_001"]["status"] == "cancelled"
    assert recordings["recording_002"] == {"run_id": None, "status": "failed"}


def test_that_cancel_leaves_another_attempt_at_the_recording_alone(
    experiment, monkeypatch
):
    """The recording runs again by then, as another run of its own: that one was not
    cancelled."""
    entry, _job_dir = _cut_off_run(experiment)
    queue_files.write_queue([entry])
    stop = Experiment._cancel_recording_of_run
    again = {"run_id": "track_02", "status": "running"}

    def meanwhile(self, *args, **kwargs):
        stop(self, *args, **kwargs)
        record = runs_store.read_run(self.dir, "run_001")
        record["per_recording"]["recording_001"] = dict(again)
        runs_store.write_run(self.dir, "run_001", record)

    monkeypatch.setattr(Experiment, "_cancel_recording_of_run", meanwhile)
    _cancels_one(experiment, monkeypatch, entry)
    recordings = runs_store.read_run(experiment.dir, "run_001")["per_recording"]
    assert recordings["recording_001"] == again


def _raises(error):
    def fail(*_args, **_kwargs):
        raise error

    return fail


def test_a_one_recording_cancel_the_queue_was_not_told_of_is_an_error(
    experiment, monkeypatch
):
    """No scheduler runs, and none can be started from this process's code, which
    changed since the process started: the request is not sent. The run goes on, so
    nothing but the queue keeps that recording from starting. The cancel says so; it
    used to return as if it had been done."""
    queue_files.processing_run(
        experiment, "run_001", ("recording_001", "recording_002")
    )
    entry = queue_stand_in.run_entry(
        experiment.dir,
        ("recording_001", "recording_002"),
        run_id="run_001",
        module_id="tracking",
    )
    queue_files.write_queue([queue_files.listed(entry)])
    updated = "Detail was updated. Restart Detail to start new runs."
    monkeypatch.setattr(queue_store, "ask", _raises(CodeChangedError(updated)))

    with pytest.raises(CodeChangedError) as refused:
        Queue.local().cancel(entry["id"], recording_id="recording_002")
    assert str(refused.value) == updated
    record = runs_store.read_run(experiment.dir, "run_001")
    assert (record["status"], record["per_recording"]) == ("pending", {})

    # A cancel of the whole run is not stopped by the same thing: its record and its
    # marker are written, and a coordinator started later runs nothing.
    Queue.local().cancel(entry["id"])
    assert runs_store.read_run(experiment.dir, "run_001")["status"] == "cancelled"
    assert runs_store.cancel_requested(experiment.dir, "run_001")


def test_a_one_recording_cancel_of_an_experiment_that_cannot_be_opened_says_that(
    experiment, monkeypatch
):
    """The entry's experiment cannot be opened, and the queue cannot be told either
    (no scheduler runs, and none can be started from code that changed). The error
    the caller gets is the first one, about the experiment: the second, raised while
    the first was being handled, used to take its place."""
    entry = queue_stand_in.run_entry(
        experiment.dir,
        ("recording_001", "recording_002"),
        run_id="run_001",
        module_id="tracking",
    )
    queue_files.write_queue([queue_files.listed(entry)])
    updated = "Detail was updated. Restart Detail to start new runs."
    monkeypatch.setattr(queue_store, "ask", _raises(CodeChangedError(updated)))
    in_use = experiment_lock.ExperimentInUseError("in use on another computer")
    monkeypatch.setattr(Queue, "_experiment_of", _raises(in_use))

    with pytest.raises(experiment_lock.ExperimentInUseError):
        Queue.local().cancel(entry["id"], recording_id="recording_002")


def test_a_run_cancelled_with_no_entry_is_cancelled_by_the_user(experiment):
    """The same records, and no queue that says a restart cut them off: today's cancel,
    in today's words."""
    _entry, job_dir = _cut_off_run(experiment)
    experiment.cancel_run("run_001")
    job = queue_files.read_job_json(job_dir)
    assert (job["status"], job["error"]) == ("cancelled", "cancelled by user")
    record = runs_store.read_run(experiment.dir, "run_001")
    assert record["per_recording"]["recording_001"] == {
        "run_id": "track_01",
        "status": "cancelled",
    }
    assert record["per_recording"]["recording_003"]["error"] == _NOT_RUN
    assert queue_files.requests() == []  # nothing lists it, so nothing is sent


@pytest.mark.parametrize("kind", sorted(queue_files.JOB_KINDS))
def test_cancel_ends_a_cut_off_single_job_saying_so(experiment, monkeypatch, kind):
    run_dir = queue_files.job_run(
        experiment, kind, "x_01", status="running", pid=queue_files.dead_pid()
    )
    entry = queue_files.listed(
        queue_files.job_entry(experiment, kind, "x_01"),
        state="cut_off",
        paused=True,
        paused_reason="restart",
        waiting_for=_CUT_OFF,
        pieces={
            "job": {
                "state": "cut_off",
                "reason": "cut off by a restart",
                "was_cut_off": True,
            }
        },
    )
    queue_files.write_queue([entry])
    with queue_files.no_scheduler_answers(monkeypatch):
        Queue.local().cancel(entry["id"])
    assert _cancels_sent() == [{"entry_id": entry["id"]}]
    job = queue_files.read_job_json(run_dir)
    assert (job["status"], job["error"]) == ("cancelled", _THEN_CANCELLED)
    assert queue_files.job_record(experiment, kind, "x_01")["status"] == "cancelled"


def test_cancel_run_of_a_run_that_still_waits_tells_the_queue_first(
    experiment, monkeypatch
):
    """A waiting run has no coordinator and no worker. It ends ``cancelled``, each
    recording not run, and its record stays, as after any cancel."""
    queue_files.processing_run(
        experiment, "run_001", ("recording_001", "recording_002")
    )
    entry = queue_stand_in.run_entry(
        experiment.dir,
        ("recording_001", "recording_002"),
        run_id="run_001",
        module_id="tracking",
    )
    seen = []
    real = queue_store.tell_cancel

    def tell(entry_id, **kwargs):
        # The queue is told before the run's record is written, and after its cancel
        # marker: a coordinator that sees the entry gone must find why.
        seen.append(
            (
                runs_store.read_run(experiment.dir, "run_001")["status"],
                runs_store.cancel_requested(experiment.dir, "run_001"),
            )
        )
        return real(entry_id, **kwargs)

    monkeypatch.setattr(queue_store, "tell_cancel", tell)
    queue_files.write_queue([queue_files.listed(entry)])
    with queue_files.no_scheduler_answers(monkeypatch):
        experiment.cancel_run("run_001")
    assert seen == [("pending", True)]
    assert _cancels_sent() == [{"entry_id": entry["id"]}]
    record = runs_store.read_run(experiment.dir, "run_001")
    assert record["status"] == "cancelled"
    assert record["per_recording"] == {
        recording_id: {"run_id": None, "status": "cancelled", "error": _NOT_RUN}
        for recording_id in ("recording_001", "recording_002")
    }
    assert runs_store.cancel_requested(experiment.dir, "run_001")


@pytest.mark.parametrize(
    "error",
    [OSError(28, "No space left on device"), CodeCopyError("the copy failed")],
    ids=["a full disk", "no copy"],
)
def test_a_cancel_with_no_scheduler_to_start_leaves_its_request_for_the_next_one(
    experiment, monkeypatch, error
):
    """No scheduler runs, and none can be started. The cancel goes on to the run's
    record and marker. ``queue.json`` still lists the entry, since only a scheduler
    writes that file; the queue is told all the same, by the request left in its
    folder, which the next scheduler applies before it gives anything
    (``tests/executor/test_scheduler.py::test_a_cancel_left_with_no_scheduler_is_applied_before_anything_is_started``).
    """
    queue_files.processing_run(experiment, "run_001", ("recording_001",))
    entry = queue_stand_in.run_entry(
        experiment.dir, run_id="run_001", module_id="tracking"
    )
    queue_files.write_queue([queue_files.listed(entry)])

    def cannot_start(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(local, "start_scheduler", cannot_start)
    experiment.cancel_run("run_001")
    assert runs_store.read_run(experiment.dir, "run_001")["status"] == "cancelled"
    assert runs_store.cancel_requested(experiment.dir, "run_001")
    assert [each["id"] for each in queue_store.read_queue()["entries"]] == [entry["id"]]
    assert _cancels_sent() == [{"entry_id": entry["id"]}]


def test_a_handles_cancel_is_the_same_call(experiment, monkeypatch):
    queue_files.processing_run(experiment, "run_001", ("recording_001",))
    entry = queue_stand_in.run_entry(
        experiment.dir, run_id="run_001", module_id="tracking"
    )
    queue_files.write_queue([queue_files.listed(entry)])
    with queue_files.no_scheduler_answers(monkeypatch):
        experiment.attach_run("run_001").cancel()
    assert _cancels_sent() == [{"entry_id": entry["id"]}]
    assert runs_store.read_run(experiment.dir, "run_001")["status"] == "cancelled"


def test_cancel_distill_tells_the_queue_first_and_says_what_was_cut_off(
    experiment, monkeypatch
):
    """Its ``label`` stage was cut off by a restart; ``train`` never started."""
    dataset_dir = queue_files.job_run(
        experiment,
        "dataset",
        "dataset_001",
        status="running",
        pid=queue_files.dead_pid(),
    )
    queue_files.distill_run(
        experiment,
        "distill_001",
        status="running",
        stages={
            "label": {"status": "running", "dataset_id": "dataset_001"},
            "train": {"status": "pending"},
        },
    )
    entry = queue_stand_in.run_entry(
        experiment.dir,
        run_id="distill_001",
        module_id="distill",
        entry_kind="distill",
        pieces=(("label", None, 1), ("train", None, 1)),
    )
    entry = queue_files.listed(
        entry,
        state="cut_off",
        paused=True,
        paused_reason="restart",
        pieces={
            "label": {
                "state": "cut_off",
                "reason": "cut off by a restart",
                "was_cut_off": True,
            }
        },
    )
    queue_files.write_queue([entry])
    with queue_files.no_scheduler_answers(monkeypatch):
        experiment.cancel_distill("distill_001")
    assert _cancels_sent() == [{"entry_id": entry["id"]}]
    job = queue_files.read_job_json(dataset_dir)
    assert (job["status"], job["error"]) == ("cancelled", _THEN_CANCELLED)
    record = distill_store.read_run(experiment.dir, "distill_001")
    assert record["status"] == "cancelled"
    assert record["stages"]["label"] == {
        "status": "cancelled",
        "dataset_id": "dataset_001",
        "error": _THEN_CANCELLED,
    }
    assert record["stages"]["train"] == {"status": "cancelled"}
    assert distill_store.cancel_requested(experiment.dir, "distill_001")


def test_a_distill_whose_coordinator_cannot_be_stopped_has_its_stage_stopped_all_the_same(
    experiment, monkeypatch
):
    """And its record stays active, so that its cancel can be asked for again."""
    dataset_dir = queue_files.job_run(
        experiment, "dataset", "dataset_001", status="running"
    )
    stages = {
        "label": {"status": "running", "dataset_id": "dataset_001"},
        "train": {"status": "pending"},
    }
    queue_files.distill_run(experiment, "distill_001", status="running", stages=stages)

    def still_runs(*_args):
        raise StillRunningError("still runs")

    with monkeypatch.context() as broken:
        broken.setattr("detail.api.experiment.kill_coordinator", still_runs)
        with pytest.raises(StillRunningError):
            experiment.cancel_distill("distill_001")
    assert queue_files.read_job_json(dataset_dir)["status"] == "cancelled"
    assert distill_store.read_run(experiment.dir, "distill_001")["status"] == "running"

    experiment.cancel_distill("distill_001")
    record = distill_store.read_run(experiment.dir, "distill_001")
    assert record["status"] == "cancelled"


def test_a_cancel_that_raises_has_recorded_what_it_stopped(experiment, monkeypatch):
    """Three recordings run, and the first one's worker cannot be stopped. The other
    two are stopped, and the run's record says so when the error is raised: the run
    itself stays ``running``, so that its cancel can be asked for again."""
    recordings = ("recording_001", "recording_002", "recording_003")
    per_recording = {}
    for number, recording_id in enumerate(recordings, 1):
        queue_files.recording_job(
            experiment, recording_id, f"track_0{number}", processing_run_id="run_001"
        )
        per_recording[recording_id] = {
            "run_id": f"track_0{number}",
            "status": "running",
        }
    queue_files.processing_run(
        experiment, "run_001", recordings, status="running", per_recording=per_recording
    )
    cancel = api_recording.cancel_run_dir

    def one_will_not_stop(run_dir, *args, **kwargs):
        if Path(run_dir).name == "track_01":
            raise StillRunningError("still runs")
        return cancel(run_dir, *args, **kwargs)

    monkeypatch.setattr(api_recording, "cancel_run_dir", one_will_not_stop)
    with pytest.raises(StillRunningError):
        experiment.cancel_run("run_001")
    record = runs_store.read_run(experiment.dir, "run_001")
    assert record["status"] == "running"
    assert {
        recording_id: info["status"]
        for recording_id, info in record["per_recording"].items()
    } == {
        "recording_001": "running",
        "recording_002": "cancelled",
        "recording_003": "cancelled",
    }


def test_a_queue_file_that_cannot_be_read_does_not_stop_a_cancel(experiment):
    queue_files.processing_run(experiment, "run_001", ("recording_001",))
    run_dir = queue_files.job_run(experiment, "analysis", "an_01")
    queue_files.spoil_queue()
    experiment.cancel_run("run_001")
    experiment.cancel_analysis("an_01")
    assert runs_store.read_run(experiment.dir, "run_001")["status"] == "cancelled"
    assert queue_files.read_job_json(run_dir)["status"] == "cancelled"


def test_cancel_of_one_running_recording_stops_it_and_leaves_the_others(
    experiment, tmp_path, monkeypatch
):
    """The entry stays for its other recordings: only that recording is named to the
    queue, and only its worker is stopped. The run's coordinator, not this call, copies
    how the recording ended into the run's record."""
    job_dir = experiment.get_recording("recording_001").dir / "tracking" / "track_01"
    worker = queue_stand_in.sleeper(tmp_path, str(job_dir))
    try:
        queue_files.recording_job(
            experiment,
            "recording_001",
            "track_01",
            processing_run_id="run_001",
            pid=worker.pid,
        )
        queue_files.processing_run(
            experiment,
            "run_001",
            ("recording_001", "recording_002"),
            status="running",
            per_recording={
                "recording_001": {"run_id": "track_01", "status": "running"}
            },
        )
        entry = queue_stand_in.run_entry(
            experiment.dir,
            ("recording_001", "recording_002"),
            run_id="run_001",
            module_id="tracking",
        )
        entry = queue_files.listed(
            entry, state="running", pieces={"recording_001": {"state": "running"}}
        )
        queue_files.write_queue([entry])
        # Patched where the recording's cancel reads it.
        monkeypatch.setattr(
            api_recording, "cancel_run_dir", _cancel_at_once(local.cancel_run_dir)
        )
        with queue_files.no_scheduler_answers(monkeypatch):
            Queue.local().cancel(entry["id"], recording_id="recording_001")
        assert worker.wait(timeout=queue_stand_in.WAIT_S) is not None
    finally:
        queue_stand_in.stop(worker)
    assert _cancels_sent() == [
        {"entry_id": entry["id"], "recording_id": "recording_001"}
    ]
    assert queue_files.read_job_json(job_dir)["status"] == "cancelled"
    told = queue_files.recording_entry(experiment, "recording_001", "track_01")
    assert told["status"] == "cancelled"
    record = runs_store.read_run(experiment.dir, "run_001")
    assert record["status"] == "running"  # the run goes on
    assert not runs_store.cancel_requested(experiment.dir, "run_001")


def _cancel_at_once(cancel):
    """``cancel_run_dir`` without its wait for a runner that stops by itself: the
    stand-in worker never does."""
    return lambda run_dir, **kwargs: cancel(run_dir, grace_s=0.0, **kwargs)


def test_cancelling_the_last_waiting_recording_ends_a_run_no_coordinator_ran(
    experiment, monkeypatch
):
    """Every recording of a run cancelled one by one before any started: the entry
    leaves the queue, and no coordinator ever starts to end the run. Its record is
    rolled up then, each recording as cancelled before it started."""
    queue_files.processing_run(
        experiment, "run_001", ("recording_001", "recording_002")
    )
    entry = queue_stand_in.run_entry(
        experiment.dir,
        ("recording_001", "recording_002"),
        run_id="run_001",
        module_id="tracking",
    )
    entry = queue_files.listed(
        entry, pieces={"recording_001": {"state": "cancelled", "status": "cancelled"}}
    )
    queue_files.write_queue([entry])

    def scheduler_applies(entry_id, *, recording_id=None):
        # As a scheduler does for an entry with no coordinator whose last piece ended.
        assert (entry_id, recording_id) == (entry["id"], "recording_002")
        queue_files.write_queue([])
        return True

    monkeypatch.setattr(queue_store, "tell_cancel", scheduler_applies)
    Queue.local().cancel(entry["id"], recording_id="recording_002")
    record = runs_store.read_run(experiment.dir, "run_001")
    assert record["status"] == "cancelled"
    assert record["per_recording"] == {
        recording_id: {
            "run_id": None,
            "status": "cancelled",
            "error": "not run: cancelled before it started",
        }
        for recording_id in ("recording_001", "recording_002")
    }


# --------------------------------------------------------------------------- #
# the changes: one request each, and what is refused before any request
# --------------------------------------------------------------------------- #
#: Every public method of ``Queue`` that takes an entry, but ``entry`` (the read) and
#: ``cancel`` (for which an entry the queue does not have is no error): how to call it.
_OF_AN_ENTRY = {
    "pause_entry": lambda queue, entry_id: queue.pause_entry(entry_id),
    "resume_entry": lambda queue, entry_id: queue.resume_entry(entry_id),
    "start_anyway": lambda queue, entry_id: queue.start_anyway(entry_id),
    "move": lambda queue, entry_id: queue.move(entry_id, by=1),
    "remove": lambda queue, entry_id: queue.remove(entry_id),
}
#: The two functions beside the class that take an entry.
_FUNCTIONS_OF_AN_ENTRY = {
    "start_anyway_offer": api_queue.start_anyway_offer,
    "remove_question": api_queue.remove_question,
}


def test_every_method_that_takes_an_entry_is_tried_here():
    """A method ``Queue`` gains joins the table below, or this says it is missing."""
    takes_an_entry = {
        name
        for name, member in vars(Queue).items()
        if not name.startswith("_")
        and callable(member)
        and "entry_id" in inspect.signature(member).parameters
    }
    assert takes_an_entry - {"entry", "cancel"} == set(_OF_AN_ENTRY)


@pytest.mark.parametrize("name", sorted(_OF_AN_ENTRY))
def test_an_entry_the_queue_does_not_have_is_refused_before_any_request(
    experiment, name
):
    queue_files.write_queue(_two_entries(experiment))
    with pytest.raises(QueueError) as refused:
        _OF_AN_ENTRY[name](Queue.local(), "q000000")
    assert str(refused.value) == "q000000 is not in the queue."
    assert type(refused.value) is QueueError  # the queue's own, not a scheduler's
    assert queue_files.requests() == []


@pytest.mark.parametrize("name", sorted(_FUNCTIONS_OF_AN_ENTRY))
def test_a_question_about_an_entry_the_queue_does_not_have_is_refused(experiment, name):
    queue_files.write_queue(_two_entries(experiment))
    with pytest.raises(QueueError) as refused:
        _FUNCTIONS_OF_AN_ENTRY[name]("q000000")
    assert str(refused.value) == "q000000 is not in the queue."


@pytest.mark.parametrize("places", [{"by": 1, "to": 2}, {}], ids=["both", "neither"])
def test_a_move_takes_exactly_one_of_by_and_to(experiment, places):
    run, job = _two_entries(experiment)
    queue_files.write_queue([run, job])
    with pytest.raises(QueueError) as refused:
        Queue.local().move(run["id"], **places)
    assert str(refused.value) == "Give a move either by or to, and only one of them."
    assert queue_files.requests() == []


@pytest.mark.parametrize("slots", [0, 65])
def test_slots_outside_the_settings_range_are_refused_by_the_model(slots):
    with pytest.raises(pydantic.ValidationError, match="cpu_slots") as refused:
        Queue.local().set_cpu_slots(slots)
    assert isinstance(refused.value, ValueError)
    assert queue_files.requests() == []


def _waiting_job(experiment, run_id: str = "an_01") -> tuple[dict, Path]:
    """An analysis job that waits, as its launch left it: its record, its ``job.json``
    and its entry."""
    run_dir = queue_files.job_run(experiment, "analysis", run_id)
    entry = queue_files.job_entry(experiment, "analysis", run_id)
    return queue_files.listed(entry), run_dir


#: Each change: how to make it of an entry, and the one request it writes.
_CHANGES = {
    "pause": (lambda queue, entry_id: queue.pause(), "pause_queue", {}),
    "resume": (lambda queue, entry_id: queue.resume(), "resume_queue", {}),
    "pause_entry": (_OF_AN_ENTRY["pause_entry"], "pause_entry", {"entry_id": None}),
    "resume_entry": (_OF_AN_ENTRY["resume_entry"], "resume_entry", {"entry_id": None}),
    "start_anyway": (_OF_AN_ENTRY["start_anyway"], "start_anyway", {"entry_id": None}),
    "move_by": (
        lambda queue, entry_id: queue.move(entry_id, by=-1),
        "move",
        {"entry_id": None, "to": 1},  # as a place: sent twice, it moves once
    ),
    "move_to": (
        lambda queue, entry_id: queue.move(entry_id, to=3),
        "move",
        {"entry_id": None, "to": 3},
    ),
    "remove": (_OF_AN_ENTRY["remove"], "remove", {"entry_id": None}),
    "set_cpu_slots": (
        lambda queue, entry_id: queue.set_cpu_slots(3),
        "set",
        {"cpu_slots": 3},
    ),
}


@pytest.mark.parametrize("name", sorted(_CHANGES))
def test_every_change_is_one_request_and_a_scheduler_that_does_not_answer_is_said(
    experiment, monkeypatch, name
):
    """Each change writes exactly one request, of its kind, with its body, and waits
    for the answer. Here none comes: the error names the scheduler's log, and nothing
    was changed on disk, whatever was asked."""
    change, kind, body = _CHANGES[name]
    entry, run_dir = _waiting_job(experiment)
    queue_files.write_queue([entry])
    before = queue_files.job_record(experiment, "analysis", "an_01")
    if "entry_id" in body:
        body = {**body, "entry_id": entry["id"]}

    with queue_files.no_scheduler_answers(monkeypatch):
        with pytest.raises(QueueNotAnsweringError) as unanswered:
            change(Queue.local(), entry["id"])

    log = queue_store.queue_dir() / "scheduler.log"
    # What becomes of the request is said with it: it stays, and is applied later.
    still = (
        "The run may still show as being removed. Remove it again to finish."
        if kind == "remove"
        else "It does what you asked as soon as it answers: do not ask again."
    )
    assert str(unanswered.value) == (
        f"The queue on this computer did not answer. {still} See {log} for why."
    )
    assert queue_files.requests() == [{"kind": kind, "body": body}]
    assert queue_files.job_record(experiment, "analysis", "an_01") == before
    assert queue_files.read_job_json(run_dir)["status"] == "pending"


def test_every_change_of_the_queue_is_tried_above():
    """A public method of ``Queue`` that sends a request is in ``_CHANGES``, or is one
    of the three that have their own tests: ``cancel``, ``hello`` and ``bye``."""
    sends = {
        name
        for name, member in vars(Queue).items()
        if not name.startswith("_")
        and callable(member)
        and re.search(
            r"_ask|\bask_|tell_cancel|send_request", inspect.getsource(member)
        )
    }
    tried = {name.removesuffix("_by").removesuffix("_to") for name in _CHANGES}
    assert sends - {"cancel", "hello", "bye"} == tried


def test_a_refusal_is_raised_with_the_schedulers_own_words(experiment, monkeypatch):
    """An answer ``ok: false`` is a ``QueueRefusedError`` whose message is the
    scheduler's, unchanged. The answer is written here as a scheduler writes one."""
    entry, _run_dir = _waiting_job(experiment)
    queue_files.write_queue([entry])
    said = "analysis is not waiting for a GPU that another program is using."

    def answered(kind, body=None, *, code=None):
        request_id = _SEND_REQUEST(kind, body, code=code)
        queue_files.write_queue(
            [entry], answers={request_id: {"ok": False, "message": said, "at": ""}}
        )
        return request_id

    monkeypatch.setattr(queue_store, "send_request", answered)
    with queue_files.no_scheduler_answers(monkeypatch):
        with pytest.raises(QueueRefusedError) as refused:
            Queue.local().start_anyway(entry["id"])
    assert str(refused.value) == said


_SEND_REQUEST = queue_store.send_request


# --------------------------------------------------------------------------- #
# which run is on a GPU, and the three sentences
# --------------------------------------------------------------------------- #
def test_gpu_holder_is_the_entry_with_a_starting_or_running_piece_on_the_gpu(
    experiment,
):
    """``_two_entries``: recording_001 runs on GPU 1, and recording_003 is done and
    still lists GPU 0, which it no longer has. A piece that is starting has its GPU."""
    run, job = _two_entries(experiment)
    run["steps"][0]["pieces"][1].update(state="starting", gpus=[2])
    queue_files.write_queue([job, run])
    queue = Queue.local()
    assert queue.gpu_holder(1) == queue.entry(run["id"])
    assert queue.gpu_holder(2) == queue.entry(run["id"])
    assert queue.gpu_holder(0) is None  # a piece that ended holds nothing
    assert queue.gpu_holder(3) is None


def test_the_out_of_memory_text_names_the_run_on_the_gpu_or_leaves_it_out(experiment):
    run, job = _two_entries(experiment)
    queue_files.write_queue([run, job])
    holder = Queue.local().gpu_holder(1)
    assert api_queue.gpu_memory_text(1, holder) == (
        "GPU 1 ran out of memory. It is also being used by detection run_014 in "
        "open_field. Pause the queue, or choose another GPU. The GPU is free once the "
        "running work finishes."
    )
    # The memory is another program's: the sentences about the run are gone.
    assert api_queue.gpu_memory_text(0, Queue.local().gpu_holder(0)) == (
        "GPU 0 ran out of memory. Pause the queue, or choose another GPU."
    )


def _gpu(index: int, use: str, used: float | None, total: float | None) -> dict:
    return {
        "index": index,
        "uuid": f"GPU-{index}",
        "name": "NVIDIA RTX A6000",
        "memory_gb": total,
        "memory_used_gb": used,
        "use": use,
        "other_pids": [],
    }


@pytest.mark.parametrize(
    "used, total, in_use",
    [
        (11.2, 48, " (11.2 of 48.0 GB in use)"),
        (7, 10.75, " (7.0 of 10.8 GB in use)"),  # one decimal, whatever the reading
        (None, None, ""),  # a reading that gave no figures
    ],
)
def test_the_start_anyway_question_names_the_gpu_the_scheduler_would_give(
    experiment, used, total, in_use
):
    """The scheduler wrote the GPU down; nothing here chooses one again."""
    entry = queue_stand_in.run_entry(experiment.dir, run_id="run_001")
    entry = queue_files.listed({**entry, "label": "detection"}, start_anyway_gpu=1)
    gpus = [_gpu(0, "other", 40.0, 48.0), _gpu(1, "other", used, total)]
    queue_files.write_queue([entry], gpus=gpus)
    offer = api_queue.start_anyway_offer(entry["id"])
    assert (offer.entry_id, offer.gpu_index) == (entry["id"], 1)
    assert offer.question == (
        f"GPU 1 is being used by another program{in_use}. Starting detection there "
        "may make it, or the other program, run out of memory. Start anyway?"
    )


@pytest.mark.parametrize(
    "members, top, text",
    [
        (
            {"start_anyway_gpu": None},
            {},
            "detection is not waiting for a GPU that another program is using.",
        ),
        ({}, {}, "detection is not waiting for a GPU that another program is using."),
        (
            {"start_anyway_gpu": 1},
            {"paused": True},
            "The queue is paused. Resume it first.",
        ),
        (
            {"start_anyway_gpu": 1, "paused": True},
            {},
            "detection is paused. Resume it first.",
        ),
    ],
    ids=["not-busy", "not-said", "queue-paused", "run-paused"],
)
def test_start_anyway_is_refused_before_it_is_asked_in_the_schedulers_words(
    experiment, members, top, text
):
    entry = queue_stand_in.run_entry(experiment.dir, run_id="run_001")
    entry = queue_files.listed({**entry, "label": "detection"}, **members)
    queue_files.write_queue([entry], **top)
    with pytest.raises(QueueRefusedError) as refused:
        api_queue.start_anyway_offer(entry["id"])
    assert str(refused.value) == text


def test_an_entry_says_itself_whether_it_may_be_removed(experiment):
    """The rule the scheduler refuses by, so that no surface offers what it refuses. A
    run that was cut off, resumed and waits again has started."""
    waits = queue_files.listed(queue_stand_in.job_entry(experiment.dir, run_id="an_01"))
    again = queue_files.listed(
        queue_stand_in.job_entry(experiment.dir, run_id="an_02"),
        pieces={"job": {"reason": "cut off by a restart"}},
    )
    removing = queue_files.listed(
        queue_stand_in.job_entry(experiment.dir, run_id="an_03"), removing=True
    )
    queue_files.write_queue([waits, again, removing])
    first, second, third = Queue.local().state().entries
    assert first.why_not_removed is None and third.why_not_removed is None
    assert second.why_not_removed == (
        "analysis has started, so it cannot be removed. Cancel it instead."
    )
    assert (first.state, third.state) == ("waiting", "removing")


@pytest.mark.parametrize(
    "step",
    [
        {"kind": ["analysis"], "run_id": "an_01"},
        {"kind": "analysis", "run_id": ["an_01"]},
        {"kind": {}, "run_id": {}, "pieces": "none"},
    ],
)
def test_one_damaged_entry_hides_no_other(experiment, step):
    """Every listing of runs asks the queue: a member of a type that is no key ended
    them all."""
    good = queue_files.listed(queue_stand_in.job_entry(experiment.dir, run_id="an_07"))
    bad = {"id": "q000bad", "experiment_dir": good["experiment_dir"], "steps": [step]}
    queue_files.write_queue([bad, good])
    (key,) = api_queue.listed_runs()
    assert key == (good["experiment_dir"], "analysis_run", "an_07")
    found = Queue.local().readers_of(experiment.dir)
    assert [entry.id for entry in found] == ["q000bad", good["id"]]


def test_a_run_that_is_being_removed_protects_nothing_from_a_delete(experiment):
    entry = queue_stand_in.run_entry(experiment.dir, ("recording_001",))
    queue_files.write_queue([queue_files.listed(entry)])
    queue = Queue.local()
    assert queue.readers_of(experiment.dir, recording_id="recording_001")
    queue_files.write_queue([queue_files.listed(entry, removing=True)])
    assert queue.readers_of(experiment.dir, recording_id="recording_001") == []


@pytest.mark.parametrize(
    "piece, text",
    [
        (
            {},
            "model m is used by tracking run_001 waiting in the queue (tracking). "
            "Remove that work from the queue, or let it finish, first.",
        ),
        (
            {"state": "running", "granted_at": "x"},
            "model m is used by tracking run_001 (tracking), which has started. Cancel "
            "that run, or let it finish, first.",
        ),
    ],
    ids=["waits", "runs"],
)
def test_a_delete_is_told_what_can_be_done_about_the_run_that_reads(
    experiment, piece, text
):
    """Of work that runs it said to remove it from the queue, which is refused."""
    entry = queue_stand_in.run_entry(
        experiment.dir, ("recording_001",), run_id="run_001"
    )
    entry = queue_files.listed(
        {**entry, "label": "tracking"}, pieces={"recording_001": piece}
    )
    queue_files.write_queue([entry])
    with pytest.raises(ValueError) as refused:
        api_queue.refuse_if_read("model m", Queue.local().state().entries)
    assert str(refused.value) == text


def test_the_remove_question_has_two_texts_by_what_the_launch_kept(experiment):
    new, _run_dir = _waiting_job(experiment)
    retried = queue_stand_in.run_entry(experiment.dir, run_id="run_001")
    retried = queue_files.listed(
        {**retried, "label": "tracking", "record_before": {"status": "failed"}}
    )
    queue_files.write_queue([new, retried])
    assert api_queue.remove_question(new["id"]) == (
        "Remove analysis from the queue? Nothing has run; its settings are not kept."
    )
    assert api_queue.remove_question(retried["id"]) == (
        "Remove tracking from the queue? Nothing of this retry has run; the run stays "
        "as it was."
    )


# --------------------------------------------------------------------------- #
# the two notices
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "states, app, command",
    [
        ("", None, None),
        ("rwp", None, None),  # a user's own pause is not announced
        (
            "wc",
            "1 run was cut off by a restart. Resume it to run it again.",
            '1 run was cut off by a restart. Run "detail queue resume" to run it '
            "again.",
        ),
        (
            "cwc",
            "2 runs were cut off by a restart. Resume them to run them again.",
            '2 runs were cut off by a restart. Run "detail queue resume" to run them '
            "again.",
        ),
    ],
)
def test_the_restart_notice_has_four_texts(experiment, states, app, command):
    queue_files.write_queue(
        _entries_in(experiment, states),
        # Paused by the user, in the case that has no cut-off run.
        paused="c" not in states and bool(states),
        paused_reason="user" if "c" not in states and states else None,
    )
    assert Queue.local().restart_notice() == app
    assert Queue.local().restart_notice(for_command=True) == command


def test_the_rebuilt_notice_has_two_texts_while_rebuilt_at_is_set(experiment):
    scheduler = {"pid": 1, "create_time": 1.0, "started_at": "2026-12-15T09:40:00Z"}
    queue_files.write_queue(scheduler=scheduler)
    assert Queue.local().rebuilt_notice() is None  # rebuilt_at is null

    # Put back from the earlier copy: its time, worded as the lock words a time.
    queue_files.write_queue(scheduler=scheduler, rebuilt_at="2026-12-15T09:39:10Z")
    at = experiment_lock.format_since(
        datetime(2026, 12, 15, 9, 39, 10, tzinfo=timezone.utc)
    )
    assert Queue.local().rebuilt_notice() == (
        f"The queue's file could not be read and was put back as it was at {at}. A "
        "run added after that is not in the queue: add it again."
    )
    assert re.fullmatch(r"\d+ [A-Z][a-z]{2} \d\d:\d\d", at)  # not today: with its day

    # Started from nothing, whichever scheduler runs by now.
    queue_files.write_queue(
        scheduler=scheduler,
        rebuilt_at="2026-12-15T09:39:10Z",
        rebuilt_from_nothing=True,
    )
    assert Queue.local().rebuilt_notice() == (
        "The queue's file could not be read, and no earlier copy of it was found. "
        "Runs that were waiting are not in the queue: add them again."
    )


def _reads_of_the_queue(monkeypatch) -> list:
    reads = []
    read_queue = queue_store.read_queue

    def counted():
        reads.append(1)
        return read_queue()

    monkeypatch.setattr(queue_store, "read_queue", counted)
    return reads


def test_a_notice_reads_the_queue_file_once_and_sends_nothing(experiment, monkeypatch):
    queue_files.write_queue(
        _entries_in(experiment, "c"), rebuilt_at="2026-12-15T09:39:10Z"
    )
    reads = _reads_of_the_queue(monkeypatch)
    assert Queue.local().restart_notice() is not None
    assert Queue.local().rebuilt_notice() is not None
    assert len(reads) == 2
    assert queue_files.requests() == []


def test_a_notice_is_never_an_error_and_makes_no_queue_folder(monkeypatch):
    """Every command asks for both before it does anything else. No queue folder, a
    queue file that cannot be read and a computer whose id cannot be read all mean no
    notice."""
    folder = queue_store.queue_dir(create=False)
    assert not folder.exists()
    assert Queue.local().restart_notice(for_command=True) is None
    assert Queue.local().rebuilt_notice() is None
    assert not folder.exists()

    queue_files.spoil_queue()
    with pytest.raises(UnreadableFileError):
        Queue.local().state()  # the read itself does say so
    assert Queue.local().restart_notice() is None
    assert Queue.local().rebuilt_notice() is None

    def no_id():
        raise experiment_lock.ComputerIdError("this computer's id cannot be read")

    monkeypatch.setattr(experiment_lock, "computer_id", no_id)
    assert Queue.local().restart_notice() is None
    assert Queue.local().rebuilt_notice() is None


# --------------------------------------------------------------------------- #
# hello and bye
# --------------------------------------------------------------------------- #
def test_hello_and_bye_write_their_request_start_no_scheduler_and_do_not_wait(
    monkeypatch,
):
    started = []
    monkeypatch.setattr(
        queue_store, "ensure_scheduler", lambda code=None: started.append(code)
    )

    def waited(*args, **kwargs):
        raise AssertionError("hello and bye wait for no answer")

    monkeypatch.setattr(queue_store, "wait_answer", waited)
    me = {"pid": os.getpid(), "create_time": processes.process_start(os.getpid())}

    Queue.local().hello("command")
    Queue.local().bye()
    Queue.local().hello("app")

    assert queue_files.requests() == [
        {"kind": "hello", "body": {**me, "kind": "command"}},
        {"kind": "bye", "body": {"pid": os.getpid()}},
        {"kind": "hello", "body": {**me, "kind": "app"}},
    ]
    assert started == []
    assert queue_store.read_queue() is None  # and no scheduler wrote a queue
    # The same seam does start one for a request that is not one of these two.
    queue_store.send_request("pause_queue")
    assert started == [None]


def test_hello_takes_one_of_two_kinds():
    with pytest.raises(
        ValueError, match="'worker' is not a kind of process"
    ) as refused:
        Queue.local().hello("worker")
    assert "app, command" in str(refused.value)
    assert queue_files.requests() == []


# --------------------------------------------------------------------------- #
# what `detail.api` gives a script
# --------------------------------------------------------------------------- #
def test_the_api_gives_the_queue_its_dataclasses_and_its_errors():
    for name, value in {
        "Queue": Queue,
        "QueueState": QueueState,
        "QueueEntry": QueueEntry,
        "QueueStep": QueueStep,
        "QueuePiece": QueuePiece,
        "QueueError": QueueError,
        "QueueRefusedError": QueueRefusedError,
        "QueueNotAnsweringError": QueueNotAnsweringError,
    }.items():
        assert getattr(detail.api, name) is value
        assert name in detail.api.__all__
    assert issubclass(QueueError, ValueError)  # a launch window shows it as a refusal
