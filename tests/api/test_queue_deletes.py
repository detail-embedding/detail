"""What waits in the job queue is protected from deletion (``DESIGN_PLAN.md`` §6 *What
waits is protected from deletion*).

**The class: work that starts on something that is gone.** A run that waits was
checked when it was added, and is not checked again before it starts. So every delete
that refuses while an active run depends on its target also refuses while an
unfinished queue entry will read the target: "refuse, don't orphan", for queued work.
The queue is asked first, and nothing is deleted.

**An entry whose run has ended reads nothing more.** A run writes how it ended, then
tells the scheduler, which takes its entry out of the queue at its next tick. For that
moment the queue still lists the entry, and a delete right after a run completed was
refused for about a second. So an entry protects what it reads only while its run's
record is ``pending`` or ``running``; the record's status is read, and nothing is
waited for.

**What a delete removes is more than what it names.** A recording goes with every run
on it, and a recording's own run is a part of the processing run that made it. So a
queued step that reads a recording (labeling, a distill, an export of it), or a whole
processing run (a dataset from it, an export of it), is asked about by the delete of
each thing that would go from under it. The processing run is found where the delete
asks (a recording's run names its ``processing_run_id``), not by listing every
recording's run when the work is added. An example set is read by a keypoint run when
it starts, which is after it has waited.

One test for each row of the design text's table (:data:`ROWS`). Each writes
``queue.json`` by hand with the entry that reads the target, as its launch would have
added it, and the record of that entry's run (``tests/queue_files.py``). No scheduler
runs here.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

from detail.api.experiment import Experiment
from detail.core.dataclasses import ACTIVE_STATUSES
from detail.core.errors import UnreadableFileError
from detail.core.skeleton import Skeleton
from detail.storage import example_sets as example_store
from detail.storage import queue_store
from tests import queue_files
from tests import queue_stand_in

_FIRST = " Remove that work from the queue, or let it finish, first."

#: The statuses a run's record ends with.
_ENDED = ("complete", "failed", "cancelled")


@pytest.fixture
def experiment(tmp_path) -> Experiment:
    """An experiment this process holds, with one recording."""
    made = Experiment.create("open_field", tmp_path)
    made.create_recording("recording_001")
    return made


def _reading(entry: dict, *inputs: tuple) -> dict:
    """``entry``, with what its step reads as the launch resolved it at the ``add``."""
    entry["steps"][0]["inputs"] = [
        {"recording_id": recording_id, "module_id": module_id, "run_id": run_id}
        for recording_id, module_id, run_id in inputs
    ]
    return entry


def _finished_tracking_run(experiment: Experiment) -> Path:
    """A finished processing run over the recording, with its per-recording run."""
    job_dir = queue_files.recording_job(
        experiment,
        "recording_001",
        "track_01",
        processing_run_id="run_001",
        status="complete",
    )
    queue_files.processing_run(
        experiment,
        "run_001",
        ("recording_001",),
        status="complete",
        per_recording={"recording_001": {"run_id": "track_01", "status": "complete"}},
    )
    return job_dir


def _a_queued_detection(experiment: Experiment, *inputs: tuple) -> dict:
    return _reading(
        queue_stand_in.run_entry(
            experiment.dir, run_id="run_015", module_id="detection"
        ),
        *inputs,
    )


@dataclass(frozen=True)
class Row:
    """One row of the table: a delete, what it would remove, and the queued work that
    reads it.

    ``make(experiment)`` writes the target and returns the entry that reads it and a
    path that is gone once the delete went through. ``reader(experiment, status)``
    writes the record of that entry's run with that status. ``own`` says the entry is
    the target's own: the run that would be deleted is the one that waits.
    """

    name: str
    make: Callable[[Experiment], tuple[dict, Path]]
    reader: Callable[[Experiment, str], object]
    delete: Callable[[Experiment], object]
    refusal: str
    own: bool = False


def _job_record(kind: str, run_id: str) -> Callable[[Experiment, str], object]:
    """The writer of a single job's record (and its ``job.json``) with a status."""
    return lambda experiment, status: queue_files.job_run(
        experiment, kind, run_id, status
    )


def _detection_record(experiment: Experiment, status: str) -> None:
    """The record of the queued detection of :func:`_a_queued_detection`."""
    queue_files.processing_run(
        experiment, "run_015", ("recording_001",), status=status, module_id="detection"
    )


def _distill_record(experiment: Experiment, status: str) -> None:
    queue_files.distill_run(experiment, "distill_001", status=status)


def _keypoint_record(experiment: Experiment, status: str) -> None:
    """The record of the queued keypoint detection of
    :func:`_example_set_a_keypoint_run_reads`."""
    queue_files.processing_run(
        experiment,
        "run_015",
        ("recording_001",),
        status=status,
        module_id="keypoint_detect",
    )


def _run_read_as_a_whole(experiment: Experiment) -> tuple[dict, Path]:
    _finished_tracking_run(experiment)
    entry = _reading(
        queue_files.job_entry(experiment, "dataset", "dataset_005"),
        (None, "processing", "run_001"),
    )
    return entry, experiment.dir / "runs" / "run_001"


def _run_read_on_a_recording(experiment: Experiment) -> tuple[dict, Path]:
    job_dir = _finished_tracking_run(experiment)
    entry = _reading(
        queue_files.job_entry(experiment, "analysis", "an_03", label="location"),
        ("recording_001", "tracking", "track_01"),
    )
    return entry, job_dir


def _recording_with_a_piece(experiment: Experiment) -> tuple[dict, Path]:
    return (
        _a_queued_detection(experiment),
        experiment.get_recording("recording_001").dir,
    )


def _dataset_a_training_reads(experiment: Experiment) -> tuple[dict, Path]:
    run_dir = queue_files.job_run(experiment, "dataset", "dataset_001", "complete")
    entry = _reading(
        queue_files.job_entry(experiment, "model", "model_003", label="training"),
        (None, "dataset", "dataset_001"),
    )
    return entry, run_dir


def _model_a_detection_uses(experiment: Experiment) -> tuple[dict, Path]:
    run_dir = queue_files.job_run(experiment, "model", "model_001", "complete")
    return _a_queued_detection(experiment, (None, "model", "model_001")), run_dir


def _recordings_run_in_a_run_read_as_a_whole(experiment: Experiment) -> tuple:
    """A dataset from ``run_001`` waits; what would go is one recording's own run of
    that processing run."""
    job_dir = _finished_tracking_run(experiment)
    entry, _run_dir = _run_read_as_a_whole_entry(experiment)
    return entry, job_dir


def _run_read_as_a_whole_entry(experiment: Experiment) -> tuple[dict, Path]:
    entry = _reading(
        queue_files.job_entry(experiment, "dataset", "dataset_005"),
        (None, "processing", "run_001"),
    )
    return entry, experiment.dir / "runs" / "run_001"


def _recording_in_a_run_read_as_a_whole(experiment: Experiment) -> tuple[dict, Path]:
    """An export of ``run_001`` waits; what would go is a recording of that run."""
    _finished_tracking_run(experiment)
    entry = _reading(
        queue_files.job_entry(experiment, "export", "export_01", label="export"),
        (None, "processing", "run_001"),
    )
    return entry, experiment.get_recording("recording_001").dir


def _recording_read_by(kind: str, run_id: str, label: str):
    """A single job that reads the recording itself waits: labeling, or an export of
    the recording."""

    def make(experiment: Experiment) -> tuple[dict, Path]:
        entry = _reading(
            queue_files.job_entry(experiment, kind, run_id, label=label),
            ("recording_001", "recording", "recording_001"),
        )
        return entry, experiment.get_recording("recording_001").dir

    return make


def _recording_a_distill_reads(experiment: Experiment) -> tuple[dict, Path]:
    entry = _reading(
        queue_stand_in.run_entry(
            experiment.dir,
            run_id="distill_001",
            module_id="distill",
            entry_kind="distill",
            pieces=(("label", None, 1), ("train", None, 1)),
        ),
        ("recording_001", "recording", "recording_001"),
    )
    return entry, experiment.get_recording("recording_001").dir


def _example_set_a_keypoint_run_reads(experiment: Experiment) -> tuple[dict, Path]:
    made = experiment.create_example_set(
        "rats", Skeleton(names=("nose", "tail_base"), edges=(("nose", "tail_base"),))
    )
    assert made.id == "ex_01"
    entry = _reading(
        queue_stand_in.run_entry(
            experiment.dir, run_id="run_015", module_id="keypoint_detect"
        ),
        ("recording_001", "detection", "det_01"),
        (None, "example_set", "ex_01"),
    )
    return entry, example_store.set_dir(experiment.dir, "ex_01")


def _own_entry(kind: str, run_id: str, label: str):
    def make(experiment: Experiment) -> tuple[dict, Path]:
        run_dir = queue_files.job_run(experiment, kind, run_id, "pending")
        return queue_files.job_entry(experiment, kind, run_id, label=label), run_dir

    return make


def _own_distill_entry(experiment: Experiment) -> tuple[dict, Path]:
    path = queue_files.distill_run(experiment, "distill_001", status="pending")
    entry = queue_stand_in.run_entry(
        experiment.dir,
        run_id="distill_001",
        module_id="distill",
        entry_kind="distill",
        pieces=(("label", None, 1), ("train", None, 1)),
    )
    return entry, path.parent


def _whole_experiment(experiment: Experiment) -> tuple[dict, Path]:
    return _a_queued_detection(experiment), experiment.dir


ROWS = [
    Row(
        name="Experiment.delete_run, the run itself",
        make=_run_read_as_a_whole,
        reader=_job_record("dataset", "dataset_005"),
        delete=lambda e: e.delete_run("run_001"),
        refusal="tracking run run_001 is used by dataset dataset_005 waiting in the "
        "queue (dataset).",
    ),
    Row(
        name="Experiment.delete_run, one of its recordings' runs",
        make=_run_read_on_a_recording,
        reader=_job_record("analysis", "an_03"),
        delete=lambda e: e.delete_run("run_001"),
        refusal="tracking run track_01 is used by location an_03 waiting in the queue "
        "(location).",
    ),
    Row(
        name="Recording.delete_run",
        make=_run_read_on_a_recording,
        reader=_job_record("analysis", "an_03"),
        delete=lambda e: e.get_recording("recording_001").delete_run(
            "tracking", "track_01"
        ),
        refusal="tracking run track_01 is used by location an_03 waiting in the queue "
        "(location).",
    ),
    Row(
        name="Experiment.delete_recording",
        make=_recording_with_a_piece,
        reader=_detection_record,
        delete=lambda e: e.delete_recording("recording_001"),
        refusal="recording recording_001 is used by detection run_015 waiting in the "
        "queue (detection).",
    ),
    Row(
        name="Recording.delete_run, a run of a processing run read as a whole",
        make=_recordings_run_in_a_run_read_as_a_whole,
        reader=_job_record("dataset", "dataset_005"),
        delete=lambda e: e.get_recording("recording_001").delete_run(
            "tracking", "track_01"
        ),
        refusal="tracking run track_01 is used by dataset dataset_005 waiting in the "
        "queue (dataset).",
    ),
    Row(
        name="Experiment.delete_recording, a recording of a run read as a whole",
        make=_recording_in_a_run_read_as_a_whole,
        reader=_job_record("export", "export_01"),
        delete=lambda e: e.delete_recording("recording_001"),
        refusal="recording recording_001 is used by export export_01 waiting in the "
        "queue (export).",
    ),
    Row(
        name="Experiment.delete_recording, a recording labeling reads",
        make=_recording_read_by("dataset", "dataset_005", "labeling"),
        reader=_job_record("dataset", "dataset_005"),
        delete=lambda e: e.delete_recording("recording_001"),
        refusal="recording recording_001 is used by labeling dataset_005 waiting in "
        "the queue (labeling).",
    ),
    Row(
        name="Experiment.delete_recording, a recording an export reads",
        make=_recording_read_by("export", "export_01", "export"),
        reader=_job_record("export", "export_01"),
        delete=lambda e: e.delete_recording("recording_001"),
        refusal="recording recording_001 is used by export export_01 waiting in the "
        "queue (export).",
    ),
    Row(
        name="Experiment.delete_recording, a recording a distill reads",
        make=_recording_a_distill_reads,
        reader=_distill_record,
        delete=lambda e: e.delete_recording("recording_001"),
        refusal="recording recording_001 is used by distill distill_001 waiting in "
        "the queue (distill).",
    ),
    Row(
        name="Experiment.delete_example_set",
        make=_example_set_a_keypoint_run_reads,
        reader=_keypoint_record,
        delete=lambda e: e.delete_example_set("ex_01"),
        refusal="example set ex_01 is used by keypoint_detect run_015 waiting in the "
        "queue (keypoint_detect).",
    ),
    Row(
        name="Experiment.delete_dataset",
        make=_dataset_a_training_reads,
        reader=_job_record("model", "model_003"),
        delete=lambda e: e.delete_dataset("dataset_001"),
        refusal="dataset dataset_001 is used by training model_003 waiting in the "
        "queue (training).",
    ),
    Row(
        name="Experiment.delete_model",
        make=_model_a_detection_uses,
        reader=_detection_record,
        delete=lambda e: e.delete_model("model_001"),
        refusal="model model_001 is used by detection run_015 waiting in the queue "
        "(detection).",
    ),
    Row(
        name="Experiment.delete_analysis",
        make=_own_entry("analysis", "an_01", "location"),
        reader=_job_record("analysis", "an_01"),
        delete=lambda e: e.delete_analysis("an_01"),
        refusal="analysis run an_01 is used by location an_01 waiting in the queue "
        "(location).",
        own=True,
    ),
    Row(
        name="Experiment.delete_export",
        make=_own_entry("export", "export_01", "export"),
        reader=_job_record("export", "export_01"),
        delete=lambda e: e.delete_export("export_01"),
        refusal="export run export_01 is used by export export_01 waiting in the "
        "queue (export).",
        own=True,
    ),
    Row(
        name="Experiment.delete_distill",
        make=_own_distill_entry,
        reader=_distill_record,
        delete=lambda e: e.delete_distill("distill_001"),
        refusal="distill run distill_001 is used by distill distill_001 waiting in "
        "the queue (distill).",
        own=True,
    ),
    Row(
        name="Experiment.delete",
        make=_whole_experiment,
        reader=_detection_record,
        delete=lambda e: e.delete(),
        refusal="experiment open_field is used by detection run_015 waiting in the "
        "queue (detection).",
    ),
]

_rows = pytest.mark.parametrize("row", ROWS, ids=lambda row: row.name)


def _files(experiment: Experiment) -> set[str]:
    """Every file of the experiment but its lock's, which its holder keeps writing."""
    return {
        path.relative_to(experiment.dir).as_posix()
        for path in experiment.dir.rglob("*")
        if ".detail_lock" not in path.parts
    }


@_rows
@pytest.mark.parametrize("status", ACTIVE_STATUSES)
def test_a_delete_is_refused_while_queued_work_reads_its_target(
    experiment, row, status
):
    """The refusal stands while the record of the entry's run is ``pending`` or
    ``running``, whatever the entry's own state."""
    entry, target = row.make(experiment)
    row.reader(experiment, status)
    state = "waiting" if status == "pending" else "running"
    queue_files.write_queue([queue_files.listed(entry, state=state)])
    before = _files(experiment)
    with pytest.raises(ValueError) as refused:
        row.delete(experiment)
    assert str(refused.value) == row.refusal + _FIRST
    assert "waiting in the queue" in str(refused.value)
    assert _files(experiment) == before  # nothing was deleted

    row.reader(experiment, "complete")  # the work finished,
    queue_files.write_queue([])  # and its entry is gone
    row.delete(experiment)
    assert not target.exists()


@pytest.mark.parametrize(
    "row", [row for row in ROWS if not row.own], ids=lambda row: row.name
)
def test_queued_work_whose_record_is_not_there_still_protects_what_it_reads(
    experiment, row
):
    """What cannot be told refuses: an entry with no record of its run is not taken
    for one that has ended. (A run that would be deleted itself has a record, or there
    is nothing to delete.)"""
    entry, target = row.make(experiment)
    queue_files.write_queue([queue_files.listed(entry)])
    with pytest.raises(ValueError) as refused:
        row.delete(experiment)
    assert str(refused.value) == row.refusal + _FIRST
    assert target.exists()


@_rows
@pytest.mark.parametrize("status", _ENDED)
def test_an_entry_whose_run_has_ended_refuses_no_delete(experiment, row, status):
    """A run writes how it ended a moment before the scheduler takes its entry out, so
    the queue still lists it, running. It reads nothing more: the delete goes through,
    at once, with nothing waited for."""
    entry, target = row.make(experiment)
    row.reader(experiment, status)
    queue_files.write_queue([queue_files.listed(entry, state="running")])
    row.delete(experiment)
    assert not target.exists()


@_rows
def test_work_whose_add_no_scheduler_has_answered_protects_what_it_reads(
    experiment, row, monkeypatch
):
    """A launch that has just sent its ``add``: only its request names what it reads."""
    entry, target = row.make(experiment)
    with queue_files.no_scheduler_answers(monkeypatch):
        queue_store.send_request("add", entry)
    with pytest.raises(ValueError, match="waiting in the queue"):
        row.delete(experiment)
    assert target.exists()


@_rows
def test_another_experiments_queued_work_protects_nothing_here(
    experiment, row, tmp_path
):
    """The same ids, in another experiment: an entry reads its own experiment's runs."""
    entry, target = row.make(experiment)
    another = Experiment.create("another", tmp_path)
    entry["experiment_dir"] = queue_store.experiment_key(another.dir)
    queue_files.write_queue([queue_files.listed(entry)])
    if row.own:
        # Its own record still says it waits, so today's refusal stands: it is the
        # record's, and names no queue.
        with pytest.raises(ValueError, match="still") as refused:
            row.delete(experiment)
        assert "waiting in the queue" not in str(refused.value)
        row.reader(experiment, "cancelled")
    row.delete(experiment)
    assert not target.exists()


@_rows
def test_a_queue_file_that_cannot_be_read_refuses_the_delete(experiment, row):
    """It cannot be told what waits, so nothing is removed from under it."""
    _entry, target = row.make(experiment)
    queue_files.spoil_queue()
    with pytest.raises(UnreadableFileError, match="queue.json cannot be read"):
        row.delete(experiment)
    assert target.exists()


def test_a_delete_asks_the_queue_by_any_spelling_of_the_experiment(
    experiment, monkeypatch
):
    entry, target = _dataset_a_training_reads(experiment)
    queue_files.write_queue([queue_files.listed(entry)])
    monkeypatch.chdir(experiment.dir.parent)
    with pytest.raises(ValueError, match="waiting in the queue"):
        Experiment(experiment.dir.name).delete_dataset("dataset_001")
    assert target.exists()


# --------------------------------------------------------------------------- #
# a run that itself still waits keeps today's refusal
# --------------------------------------------------------------------------- #
def test_a_run_that_itself_waits_is_refused_in_todays_words(experiment):
    """Its own entry is no reader of it. A training queued again names its own model
    among what it reads, and that is no reader either."""
    queue_files.processing_run(experiment, "run_001", ("recording_001",))
    run = queue_stand_in.run_entry(
        experiment.dir, run_id="run_001", module_id="tracking"
    )
    dataset_dir = queue_files.job_run(experiment, "dataset", "dataset_001")
    dataset = queue_files.job_entry(experiment, "dataset", "dataset_001")
    model_dir = queue_files.job_run(experiment, "model", "model_001")
    resume = _reading(
        queue_files.job_entry(experiment, "model", "model_001", label="training"),
        (None, "dataset", "dataset_009"),
        (None, "model", "model_001"),
    )
    queue_files.write_queue(
        [queue_files.listed(entry) for entry in (run, dataset, resume)]
    )
    with pytest.raises(ValueError) as refused:
        experiment.delete_run("run_001")
    assert str(refused.value) == (
        "run 'run_001' is still active — wait for it to finish"
    )
    with pytest.raises(ValueError) as refused:
        experiment.delete_dataset("dataset_001")
    assert str(refused.value) == (
        "dataset 'dataset_001' is still being generated — wait for it"
    )
    with pytest.raises(ValueError) as refused:
        experiment.delete_model("model_001")
    assert str(refused.value) == "model 'model_001' is still training — wait for it"
    assert dataset_dir.exists() and model_dir.exists()
    assert (experiment.dir / "runs" / "run_001").exists()


def test_a_run_on_a_recording_is_no_reading_of_the_recording_itself(experiment):
    """The queue is asked about a recording for the pieces on it and for the steps
    that name the recording itself. A step that reads one run on it has, here, ended
    its piece on that recording: the recording is not the queue's to keep."""
    entry = _a_queued_detection(experiment, ("recording_001", "tracking", "track_01"))
    done = {"recording_001": {"state": "done", "status": "complete"}}
    queue_files.write_queue([queue_files.listed(entry, state="running", pieces=done)])
    experiment.delete_recording("recording_001")
    assert not (experiment.dir / "recordings" / "recording_001").exists()


def test_a_recordings_run_that_names_no_processing_run_asks_for_itself_alone(
    experiment,
):
    """An older run's entry names no ``processing_run_id``: nothing to look up, and a
    dataset that reads some processing run does not keep it."""
    job_dir = queue_files.recording_job(
        experiment,
        "recording_001",
        "track_07",
        processing_run_id=None,
        status="complete",
    )
    entry, _run_dir = _run_read_as_a_whole_entry(experiment)
    queue_files.write_queue([queue_files.listed(entry)])
    experiment.get_recording("recording_001").delete_run("tracking", "track_07")
    assert not job_dir.exists()


def test_a_piece_that_has_ended_no_longer_protects_its_recording(experiment):
    """A recording is protected while a piece on it has not ended."""
    entry = _a_queued_detection(experiment)
    done = {"recording_001": {"state": "done", "status": "complete"}}
    queue_files.write_queue([queue_files.listed(entry, state="running", pieces=done)])
    experiment.delete_recording("recording_001")
    assert not (experiment.dir / "recordings" / "recording_001").exists()
