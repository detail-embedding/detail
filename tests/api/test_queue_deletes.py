"""What waits in the job queue is protected from deletion (``DESIGN_PLAN.md`` §6 *What
waits is protected from deletion*).

**The class: work that starts on something that is gone.** A run that waits was
checked when it was added, and is not checked again before it starts. So every delete
that refuses while an active run depends on its target also refuses while an
unfinished queue entry will read the target: "refuse, don't orphan", for queued work.
The queue is asked first, and nothing is deleted.

One test for each row of the design text's table (:data:`ROWS`). Each writes
``queue.json`` by hand with the entry that reads the target, as its launch would have
added it (``tests/queue_files.py``). No scheduler runs here.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

from detail.api.experiment import Experiment
from detail.core.errors import UnreadableFileError
from detail.storage import queue_store
from tests import queue_files
from tests import queue_stand_in

_FIRST = " Remove that work from the queue, or let it finish, first."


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
    path that is gone once the delete went through.
    """

    name: str
    make: Callable[[Experiment], tuple[dict, Path]]
    delete: Callable[[Experiment], object]
    refusal: str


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


def _own_entry(kind: str, run_id: str, label: str):
    def make(experiment: Experiment) -> tuple[dict, Path]:
        # Its record has ended (it was failed on another computer, say), and this
        # computer's queue still has its entry.
        run_dir = queue_files.job_run(experiment, kind, run_id, "failed")
        return queue_files.job_entry(experiment, kind, run_id, label=label), run_dir

    return make


def _own_distill_entry(experiment: Experiment) -> tuple[dict, Path]:
    path = queue_files.distill_run(experiment, "distill_001", status="failed")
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
        delete=lambda e: e.delete_run("run_001"),
        refusal="tracking run run_001 is used by dataset dataset_005 waiting in the "
        "queue (dataset).",
    ),
    Row(
        name="Experiment.delete_run, one of its recordings' runs",
        make=_run_read_on_a_recording,
        delete=lambda e: e.delete_run("run_001"),
        refusal="tracking run track_01 is used by location an_03 waiting in the queue "
        "(location).",
    ),
    Row(
        name="Recording.delete_run",
        make=_run_read_on_a_recording,
        delete=lambda e: e.get_recording("recording_001").delete_run(
            "tracking", "track_01"
        ),
        refusal="tracking run track_01 is used by location an_03 waiting in the queue "
        "(location).",
    ),
    Row(
        name="Experiment.delete_recording",
        make=_recording_with_a_piece,
        delete=lambda e: e.delete_recording("recording_001"),
        refusal="recording recording_001 is used by detection run_015 waiting in the "
        "queue (detection).",
    ),
    Row(
        name="Experiment.delete_dataset",
        make=_dataset_a_training_reads,
        delete=lambda e: e.delete_dataset("dataset_001"),
        refusal="dataset dataset_001 is used by training model_003 waiting in the "
        "queue (training).",
    ),
    Row(
        name="Experiment.delete_model",
        make=_model_a_detection_uses,
        delete=lambda e: e.delete_model("model_001"),
        refusal="model model_001 is used by detection run_015 waiting in the queue "
        "(detection).",
    ),
    Row(
        name="Experiment.delete_analysis",
        make=_own_entry("analysis", "an_01", "location"),
        delete=lambda e: e.delete_analysis("an_01"),
        refusal="analysis run an_01 is used by location an_01 waiting in the queue "
        "(location).",
    ),
    Row(
        name="Experiment.delete_export",
        make=_own_entry("export", "export_01", "export"),
        delete=lambda e: e.delete_export("export_01"),
        refusal="export run export_01 is used by export export_01 waiting in the "
        "queue (export).",
    ),
    Row(
        name="Experiment.delete_distill",
        make=_own_distill_entry,
        delete=lambda e: e.delete_distill("distill_001"),
        refusal="distill run distill_001 is used by distill distill_001 waiting in "
        "the queue (distill).",
    ),
    Row(
        name="Experiment.delete",
        make=_whole_experiment,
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
def test_a_delete_is_refused_while_queued_work_reads_its_target(experiment, row):
    entry, target = row.make(experiment)
    queue_files.write_queue([queue_files.listed(entry)])
    before = _files(experiment)
    with pytest.raises(ValueError) as refused:
        row.delete(experiment)
    assert str(refused.value) == row.refusal + _FIRST
    assert "waiting in the queue" in str(refused.value)
    assert _files(experiment) == before  # nothing was deleted

    queue_files.write_queue([])  # the entry is gone: removed, or the work finished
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


def test_a_piece_that_has_ended_no_longer_protects_its_recording(experiment):
    """A recording is protected while a piece on it has not ended."""
    entry = _a_queued_detection(experiment)
    done = {"recording_001": {"state": "done", "status": "complete"}}
    queue_files.write_queue([queue_files.listed(entry, state="running", pieces=done)])
    experiment.delete_recording("recording_001")
    assert not (experiment.dir / "recordings" / "recording_001").exists()
