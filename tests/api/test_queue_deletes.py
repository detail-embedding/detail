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

**What another account's waiting run reads is protected too** (§6 *Two accounts on
one computer*). There is one queue per user account, and this account cannot read
another's. A run the other account added says, in its libraries reference in the
experiment, which queue it waits in and what it will read. So each delete also counts
the experiment's own unfinished runs that wait in another account's queue, as it
counts an entry's inputs and pieces, and says so in words of its own: only a cancel
of that run ends it from here. Those records are looked at once for a delete, and only
when this account's queue would let the delete go ahead.

**Four ways round the table, found in review and closed here.** Each removed or
changed what waiting work reads without being one of the deletes that asked:

- *An import that replaces the experiment* deletes the same folder ``Experiment.delete``
  does, and asked nothing: the waiting run's record went, its entry stayed, and the next
  run made in the new folder could get the same id.
- *What a distill makes* (its dataset, its model) is named by the distill's record, not
  by its entry, so a distill that waited to be resumed did not keep them.
- *Resuming a model's training by hand* deletes nothing, and put a second trainer in the
  folder of a model a waiting distill was about to resume.
- *An arena* is read by a tracking run when its job starts, and was locked only by the
  tracking runs ``recording.yaml`` lists. A waiting run has no entry there, and arena
  ids are given out again: cleared and redrawn, the arena came back under the same id
  and the run kept to the new region without a word.

**An analysis was one more.** An export of an analysis lists the analysis among what it
reads, as every export lists its subject, and the delete of an analysis asked only
whether the analysis itself waits. It went ahead, and the export found nothing to write.

**A model of the computer's catalog was another.** A detection run or a keypoint run
that names an imported or a promoted model said nothing of it to the queue: only a model
trained in the experiment was listed. And the catalog's own delete asked nobody. It
belongs to no experiment, so it asks about the queued work of all of them.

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

from detail.api import experiment as api_experiment
from detail.api import models as api_models
from detail.api import queue as api_queue
from detail.api.experiment import Experiment
from detail.core.dataclasses import ACTIVE_STATUSES
from detail.core.errors import UnreadableFileError
from detail.core.skeleton import Skeleton
from detail.executor.runners import PROCESSING_MODULES
from detail.models import imported as imported_store
from detail.storage import example_sets as example_store
from detail.storage import export as export_store
from detail.storage import locations
from detail.storage import models as models_store
from detail.executor import local
from detail.storage import queue_store
from detail.storage import spatial as spatial_store
from tests import queue_files
from tests import queue_stand_in

_FIRST = " Remove that work from the queue, or let it finish, first."
#: The same for work that waits in another account's queue on this computer.
_IN_THE_QUEUE = "waiting in the queue"
_IN_ANOTHER_ACCOUNTS = (
    "waiting in another queue on this computer, another account's or one that was "
    "removed"
)
_CANCEL_FIRST = " Cancel that run, or let it finish, first."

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

    ``elsewhere`` is what the reader is called when it waits in another account's
    queue, where that is not the label its launch gave its entry: this account has no
    entry to read a label from, so the run is called by the module its record names,
    or by its kind. A labeling's record is a dataset's.
    """

    name: str
    make: Callable[[Experiment], tuple[dict, Path]]
    reader: Callable[[Experiment, str], object]
    delete: Callable[[Experiment], object]
    refusal: str
    own: bool = False
    elsewhere: tuple[str, str] | None = None

    def refusal_elsewhere(self) -> str:
        """The refusal when the reader waits in another account's queue."""
        said = self.refusal.replace(_IN_THE_QUEUE, _IN_ANOTHER_ACCOUNTS)
        assert said != self.refusal
        if self.elsewhere is not None:
            label, called = self.elsewhere
            assert label in said
            said = said.replace(label, called)
        return said + _CANCEL_FIRST


def _job_record(
    kind: str, run_id: str, **record
) -> Callable[[Experiment, str], object]:
    """The writer of a single job's record (and its ``job.json``) with a status."""
    return lambda experiment, status: queue_files.job_run(
        experiment, kind, run_id, status, **record
    )


#: The module the stand-in analysis runs name, as an analysis run's record does: its
#: launch labels its queue entry with it.
_LOCATION = {"module_id": "location"}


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


_SQUARE = [(0, [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)])]


def _arena_a_tracking_run_reads(experiment: Experiment) -> tuple[dict, Path]:
    """A recording's arena, and a queued tracking run that will keep to it: its launch
    listed the arena among what the recording's job reads."""
    recording = experiment.get_recording("recording_001")
    assert recording.define_arena("field", _SQUARE) == "arena_001"
    entry = _reading(
        queue_stand_in.run_entry(
            experiment.dir, run_id="run_015", module_id="tracking"
        ),
        ("recording_001", "detection", "det_01"),
        ("recording_001", "arena", "arena_001"),
    )
    return entry, spatial_store.arena_keyframes_path(recording.dir, "arena_001")


def _tracking_record(experiment: Experiment, status: str) -> None:
    """The record of the queued tracking run of :func:`_arena_a_tracking_run_reads`."""
    queue_files.processing_run(
        experiment, "run_015", ("recording_001",), status=status, module_id="tracking"
    )


def _analysis_an_export_reads(experiment: Experiment) -> tuple[dict, Path]:
    run_dir = queue_files.job_run(
        experiment, "analysis", "an_01", "complete", **_LOCATION
    )
    entry = _reading(
        queue_files.job_entry(experiment, "export", "export_01", label="export"),
        (None, "analysis", "an_01"),
    )
    return entry, run_dir


def _own_entry(kind: str, run_id: str, label: str, **record):
    def make(experiment: Experiment) -> tuple[dict, Path]:
        run_dir = queue_files.job_run(experiment, kind, run_id, "pending", **record)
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
        reader=_job_record("analysis", "an_03", **_LOCATION),
        delete=lambda e: e.delete_run("run_001"),
        refusal="tracking run track_01 is used by location an_03 waiting in the queue "
        "(location).",
    ),
    Row(
        name="Recording.delete_run",
        make=_run_read_on_a_recording,
        reader=_job_record("analysis", "an_03", **_LOCATION),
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
        elsewhere=("labeling", "dataset"),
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
        name="Recording.delete_arena",
        make=_arena_a_tracking_run_reads,
        reader=_tracking_record,
        delete=lambda e: e.get_recording("recording_001").delete_arena("arena_001"),
        refusal="arena arena_001 is used by tracking run_015 waiting in the queue "
        "(tracking).",
    ),
    Row(
        name="Recording.clear_arenas",
        make=_arena_a_tracking_run_reads,
        reader=_tracking_record,
        delete=lambda e: e.get_recording("recording_001").clear_arenas(),
        refusal="arena arena_001 is used by tracking run_015 waiting in the queue "
        "(tracking).",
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
        make=_own_entry("analysis", "an_01", "location", **_LOCATION),
        reader=_job_record("analysis", "an_01", **_LOCATION),
        delete=lambda e: e.delete_analysis("an_01"),
        refusal="analysis run an_01 is used by location an_01 waiting in the queue "
        "(location).",
        own=True,
    ),
    Row(
        name="Experiment.delete_analysis, an analysis an export reads",
        make=_analysis_an_export_reads,
        reader=_job_record("export", "export_01"),
        delete=lambda e: e.delete_analysis("an_01"),
        refusal="analysis run an_01 is used by export export_01 waiting in the "
        "queue (export).",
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
# a model of the computer's catalog, which no experiment holds
# --------------------------------------------------------------------------- #
@pytest.fixture
def catalog_model() -> Path:
    """A model of the catalog, as an import or a promote leaves it."""
    folder = imported_store.model_dir("rat_v2")
    models_store.write_model_yaml(folder, {"id": "rat_v2", "status": "complete"})
    return folder


def _a_detection_with_the_catalog_model(experiment: Experiment) -> dict:
    """The entry of a detection run that will use it, its ``inputs`` made as its launch
    makes them, from the recording's checked config."""
    reads = api_experiment._processing_inputs(
        PROCESSING_MODULES["detection"],
        "recording_001",
        {"weights_source": "imported", "model_id": "rat_v2"},
    )
    entry = _a_queued_detection(experiment)
    entry["steps"][0]["inputs"] = reads
    return entry


@pytest.mark.parametrize("remove", ["the catalog's", "the experiment's"])
def test_a_catalog_model_is_not_removed_while_queued_work_will_use_it(
    experiment, catalog_model, remove
):
    entry = _a_detection_with_the_catalog_model(experiment)
    _detection_record(experiment, "pending")
    queue_files.write_queue([queue_files.listed(entry)])
    delete = (
        api_models.remove_imported_model
        if remove == "the catalog's"
        else experiment.remove_imported_model
    )
    with pytest.raises(ValueError) as refused:
        delete("rat_v2")
    assert str(refused.value) == (
        "model rat_v2 is used by detection run_015 waiting in the queue (detection)."
        + _FIRST
    )
    assert catalog_model.exists()

    _detection_record(experiment, "cancelled")  # its entry is still listed for a tick
    delete("rat_v2")
    assert not catalog_model.exists()


def test_a_catalog_model_is_kept_for_the_queued_work_of_every_experiment(
    experiment, catalog_model, tmp_path
):
    """The model that goes is every experiment's, so the first entry that uses it
    refuses, whichever experiment it is of; and one that uses another does not."""
    another = Experiment.create("another", tmp_path)
    unrelated = _a_queued_detection(experiment, (None, "model", "mouse_v1"))
    entry = _a_detection_with_the_catalog_model(experiment)
    entry["experiment_dir"] = queue_store.experiment_key(another.dir)
    queue_files.write_queue([queue_files.listed(unrelated), queue_files.listed(entry)])
    with pytest.raises(ValueError, match="model rat_v2 is used by detection run_015"):
        api_models.remove_imported_model("rat_v2")
    queue_files.write_queue([queue_files.listed(unrelated)])
    api_models.remove_imported_model("rat_v2")
    assert not catalog_model.exists()


# --------------------------------------------------------------------------- #
# what another account's waiting run reads
# --------------------------------------------------------------------------- #
def _waits_elsewhere(experiment: Experiment, row: Row, status: str, **where) -> Path:
    """The row's reader as another account of this computer added it: its record with
    ``status``, and its libraries reference, which names that account's queue and what
    the run reads. Both were last written an hour ago, and this account's queue lists
    nothing. Returns what the delete would remove."""
    entry, target = row.make(experiment)
    row.reader(experiment, status)
    reference = queue_files.waits_in(entry, **where)
    queue_files.age(*(path for path in reference.parent.iterdir() if path.is_file()))
    queue_files.write_queue([])
    return target


@_rows
@pytest.mark.parametrize("status", ACTIVE_STATUSES)
def test_a_delete_is_refused_while_another_accounts_run_reads_its_target(
    experiment, row, status
):
    """Every row of the table: the run waits in a queue this account cannot read, and
    its reference says what it reads. The refusal says where it waits, and that a
    cancel is the way out. Nothing is deleted, and nothing of the run is written: a
    delete that reconciles first must not fail the run on its way."""
    target = _waits_elsewhere(experiment, row, status)
    before = _files(experiment)
    with pytest.raises(ValueError) as refused:
        row.delete(experiment)
    assert str(refused.value) == row.refusal_elsewhere()
    assert _IN_THE_QUEUE not in str(refused.value)
    assert _files(experiment) == before  # nothing was deleted, nothing was failed
    assert target.exists()


@_rows
@pytest.mark.parametrize("ended", ["complete", "cancelled"])
def test_the_delete_goes_through_once_another_accounts_run_has_ended_or_is_cancelled(
    experiment, row, ended
):
    """The reference of a run that ended still names the other queue and what the run
    read. Only a record that says ``pending`` or ``running`` is counted."""
    target = _waits_elsewhere(experiment, row, "pending")
    with pytest.raises(ValueError, match=_IN_ANOTHER_ACCOUNTS):
        row.delete(experiment)
    row.reader(experiment, ended)
    row.delete(experiment)
    assert not target.exists()


_NOT_ELSEWHERE = {
    "this account's own queue": {"queue": None},
    "a queue of another computer": {"computer_id": queue_files.ANOTHER_COMPUTER},
}


@_rows
@pytest.mark.parametrize("where", sorted(_NOT_ELSEWHERE))
def test_a_run_that_is_not_another_accounts_is_counted_by_the_queue_alone(
    experiment, row, where
):
    """A run this account added is protected by its entry in this account's queue,
    and one of another computer's queue (after a take-over) by nothing here: only a
    reference that names this computer and another queue is counted."""
    _waits_elsewhere(experiment, row, "pending", **_NOT_ELSEWHERE[where])
    assert api_queue.queued_readers(experiment.dir) == []


@_rows
def test_a_run_with_a_reference_from_before_is_counted_by_the_queue_alone(
    experiment, row
):
    """Written before a reference said where its run waits: this account's own."""
    entry, _target = row.make(experiment)
    row.reader(experiment, "pending")
    queue_files.added_as(experiment.dir / entry["steps"][0]["run_dir"], entry)
    queue_files.write_queue([])
    assert api_queue.queued_readers(experiment.dir) == []


def _counted(monkeypatch) -> list[Path]:
    """Every look at the experiment's records for another account's runs, as the
    experiment each was made of."""
    looks: list[Path] = []
    look = api_queue._other_accounts_runs

    def counted(experiment_dir: Path) -> list[dict]:
        looks.append(experiment_dir)
        return look(experiment_dir)

    monkeypatch.setattr(api_queue, "_other_accounts_runs", counted)
    return looks


@_rows
def test_this_accounts_queue_is_asked_first_and_answers_in_its_own_words(
    experiment, row, monkeypatch
):
    """A question this account's own queue answers is asked of nothing else: no record
    of the experiment is read for another account's runs. And the refusal is this
    queue's, whatever a reference says."""
    entry, target = row.make(experiment)
    row.reader(experiment, "pending")
    queue_files.waits_in(entry)  # a reference that names another queue all the same
    queue_files.write_queue([queue_files.listed(entry)])
    looks = _counted(monkeypatch)
    assert [e.id for e in api_queue.queued_readers(experiment.dir)] == [entry["id"]]
    assert looks == []
    with pytest.raises(ValueError) as refused:
        row.delete(experiment)
    assert str(refused.value) == row.refusal + _FIRST
    assert len(looks) <= 1  # at most the one look of a delete that asks several times
    assert target.exists()


def _a_run_over_three_recordings(experiment: Experiment) -> None:
    """A finished tracking run over three recordings, each with its own run."""
    per_recording = {}
    for number in (1, 2, 3):
        recording_id = f"recording_{number:03d}"
        if number > 1:
            experiment.create_recording(recording_id)
        queue_files.recording_job(
            experiment,
            recording_id,
            f"track_{number:02d}",
            processing_run_id="run_001",
            status="complete",
        )
        per_recording[recording_id] = {
            "run_id": f"track_{number:02d}",
            "status": "complete",
        }
    queue_files.processing_run(
        experiment,
        "run_001",
        tuple(per_recording),
        status="complete",
        per_recording=per_recording,
    )


@pytest.mark.parametrize("own_queue", ["empty", "holds other work"])
def test_a_delete_looks_at_the_other_accounts_runs_once(
    experiment, monkeypatch, own_queue
):
    """A delete of a run asks about the run and about each of its recordings' runs.
    The experiment's records are read once for all of those questions, not once for
    each: whether this account's queue holds nothing of the experiment, or holds work
    that reads none of what is asked about."""
    _a_run_over_three_recordings(experiment)
    unrelated = _a_queued_detection(experiment)
    if own_queue == "holds other work":
        _detection_record(experiment, "pending")
        queue_files.write_queue([queue_files.listed(unrelated)])
    else:
        queue_files.write_queue([])
    looks = _counted(monkeypatch)
    experiment.delete_run("run_001")
    assert len(looks) == 1
    assert not (experiment.dir / "runs" / "run_001").exists()


def test_the_same_holds_for_a_recordings_own_run_and_for_a_recording(
    experiment, monkeypatch
):
    _a_run_over_three_recordings(experiment)
    _detection_record(experiment, "pending")
    unrelated = _a_queued_detection(experiment)
    unrelated["steps"][0]["pieces"] = []  # on no recording, and it reads nothing
    queue_files.write_queue([queue_files.listed(unrelated)])
    looks = _counted(monkeypatch)
    experiment.get_recording("recording_002").delete_run("tracking", "track_02")
    assert len(looks) == 1
    del looks[:]
    assert experiment._queued_readers_of_recording("recording_003") == []
    assert len(looks) == 1


def test_only_the_reference_of_a_run_that_has_not_ended_is_read(
    experiment, monkeypatch
):
    """One small file for each record that says ``pending`` or ``running``, and none
    for a run that ended, whatever its reference says."""
    asked: list[str] = []
    reads = local.another_accounts_reads

    def noted(run_dir):
        asked.append(Path(run_dir).name)
        return reads(run_dir)

    monkeypatch.setattr(local, "another_accounts_reads", noted)
    for run_id, status in (
        ("an_01", "complete"),
        ("an_02", "failed"),
        ("an_03", "pending"),
        ("an_04", "cancelled"),
        ("an_05", "running"),
    ):
        queue_files.job_run(experiment, "analysis", run_id, status)
        queue_files.waits_in(queue_files.job_entry(experiment, "analysis", run_id))
    queue_files.processing_run(
        experiment, "run_001", ("recording_001",), status="failed"
    )
    queue_files.waits_in(queue_stand_in.run_entry(experiment.dir, run_id="run_001"))
    queue_files.write_queue([])

    found = api_queue.queued_readers(experiment.dir)

    assert sorted(asked) == ["an_03", "an_05"]
    assert [(type(entry), entry.run_id) for entry in found] == [
        (api_queue.OtherAccountsRun, "an_03"),
        (api_queue.OtherAccountsRun, "an_05"),
    ]


def test_another_accounts_run_is_counted_as_an_entry_is(experiment):
    """Its ``reads`` are the step's inputs and the recordings its pieces are on: a run
    it reads on a recording, something of the experiment as a whole, and the recordings
    it is on. A run it reads on a recording is no reading of the recording itself."""
    experiment.create_recording("recording_002")
    entry = _reading(
        queue_stand_in.run_entry(
            experiment.dir, ("recording_002",), run_id="run_015", module_id="tracking"
        ),
        ("recording_001", "detection", "det_01"),
        (None, "model", "model_001"),
    )
    queue_files.processing_run(
        experiment, "run_015", ("recording_002",), module_id="tracking"
    )
    queue_files.waits_in(entry)
    queue_files.write_queue([])

    def readers(**target) -> list[str]:
        return [e.run_id for e in api_queue.queued_readers(experiment.dir, **target)]

    assert readers() == ["run_015"]
    assert readers(recording_id="recording_002") == ["run_015"]  # a piece is on it
    assert readers(recording_id="recording_001") == []
    assert readers(recording_id="recording_001", run=("detection", "det_01")) == [
        "run_015"
    ]
    assert readers(recording_id="recording_002", run=("detection", "det_01")) == []
    assert readers(run=("model", "model_001")) == ["run_015"]
    assert readers(run=("model", "model_002")) == []
    assert readers(run=("model", "model_001"), but="run_015") == []
    (found,) = api_queue.queued_readers(experiment.dir)
    assert (found.label, found.kind, found.id, found.position) == (
        "tracking",
        "run",
        entry["id"],
        0,
    )
    assert found.experiment_dir == Path(queue_store.experiment_key(experiment.dir))


def test_a_run_of_another_account_that_itself_waits_is_refused_in_todays_words(
    experiment,
):
    """As for this account's queue: a run that would be deleted is no reader of
    itself, whatever its reference names. Its own record refuses its delete."""
    model_dir = queue_files.job_run(experiment, "model", "model_001")
    resume = _reading(
        queue_files.job_entry(experiment, "model", "model_001", label="training"),
        (None, "model", "model_001"),
    )
    queue_files.waits_in(resume)
    queue_files.write_queue([])
    with pytest.raises(ValueError) as refused:
        experiment.delete_model("model_001")
    assert str(refused.value) == "model 'model_001' is still training — wait for it"
    assert model_dir.exists()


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


# --- an import that replaces the experiment -------------------------------------- #
# It deletes the experiment's folder, as ``Experiment.delete`` does, so it is refused
# for the same work. Before this it went ahead: the waiting run's record went with the
# folder, its entry stayed in the queue, and the next run made in the new folder could
# be given the same id, so a cancel of that new run reached the old entry.

_THE_EXPERIMENT_IS_USED = (
    "experiment open_field is used by detection run_015 waiting in the queue "
    "(detection)."
)


def _an_archive_and_its_copy(experiment, tmp_path, monkeypatch) -> tuple:
    """An archive of ``experiment``, and the experiment an import made from it: the one
    an import with ``replace`` would delete."""
    archive = experiment.export(tmp_path / "study.tar")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(locations, "experiments_root", lambda: workspace)
    return archive, Experiment.import_archive(archive)


@pytest.mark.parametrize("status", ACTIVE_STATUSES)
def test_an_import_does_not_replace_an_experiment_that_has_queued_work(
    experiment, tmp_path, monkeypatch, status
):
    archive, there = _an_archive_and_its_copy(experiment, tmp_path, monkeypatch)
    as_imported = _files(there)
    entry = _a_queued_detection(there)
    _detection_record(there, status)
    state = "waiting" if status == "pending" else "running"
    queue_files.write_queue([queue_files.listed(entry, state=state)])
    before = _files(there)
    assert before != as_imported  # the waiting run's record is in the folder
    stages = []
    with pytest.raises(ValueError) as refused:
        Experiment.import_archive(
            archive, replace=True, progress=lambda stage, *_: stages.append(stage)
        )
    assert str(refused.value) == _THE_EXPERIMENT_IS_USED + _FIRST
    assert export_store.STAGE_EXTRACTING not in stages, "refused only after the extract"
    assert _files(there) == before  # nothing was deleted

    _detection_record(there, "complete")  # the work finished,
    queue_files.write_queue([])  # and its entry is gone
    replaced = Experiment.import_archive(archive, replace=True)
    assert replaced.dir == there.dir
    assert _files(replaced) == as_imported


def test_an_import_asks_the_queue_again_just_before_it_deletes_what_it_replaces(
    experiment, tmp_path, monkeypatch
):
    """An extract takes minutes on a large experiment, and a run can be added in that
    time."""
    archive, there = _an_archive_and_its_copy(experiment, tmp_path, monkeypatch)
    before: set[str] = set()

    def added_meanwhile(stage, *_):
        if stage == export_store.STAGE_EXTRACTING and not before:
            _detection_record(there, "pending")
            queue_files.write_queue([queue_files.listed(_a_queued_detection(there))])
            before.update(_files(there))

    with pytest.raises(ValueError) as refused:
        Experiment.import_archive(archive, replace=True, progress=added_meanwhile)
    assert before, "the import never reported extracting"
    assert str(refused.value) == _THE_EXPERIMENT_IS_USED + _FIRST
    assert _files(there) == before
    assert not list(there.dir.parent.glob(".import-*")), "the extract was left behind"


# --- what a waiting distill will use --------------------------------------------- #
# A distill's entry reads the recordings its labeling draws from. The dataset it
# labeled and the model it trains are made while it runs, so no entry can name them
# when it is added: the distill's record does (``stages.label.dataset_id``,
# ``stages.train.model_id``). A distill that waits to be resumed will train on that
# dataset and go on from that model's checkpoint. Before this, both could be deleted
# from under it, and the model's training could be resumed by hand beside it: two
# trainers in one folder.

_RESUMED_STAGES = {
    "label": {"status": "complete", "dataset_id": "dataset_001"},
    "train": {"status": "failed", "model_id": "model_001"},
}


def _a_distill_to_resume(experiment: Experiment, status: str, stages=None) -> dict:
    """The dataset and the model of a distill whose training failed, the distill's
    record with ``status``, and the entry its resume adds."""
    queue_files.job_run(experiment, "dataset", "dataset_001", "complete")
    queue_files.job_run(experiment, "model", "model_001", "failed")
    queue_files.distill_run(
        experiment, "distill_001", status=status, stages=stages or _RESUMED_STAGES
    )
    return queue_stand_in.run_entry(
        experiment.dir,
        run_id="distill_001",
        module_id="distill",
        entry_kind="distill",
        pieces=(("train", None, 1),),
    )


def _resume_the_model(experiment: Experiment) -> None:
    """Resume the model's training by hand. Past the refusal for a distill, the
    stand-in model has no recorded training job, which is the next thing a resume
    checks: that error says the resume got that far, and any other is raised."""
    try:
        experiment.resume_training("model_001")
    except ValueError as raised:
        if "no recorded training job" not in str(raised):
            raise
    else:
        raise AssertionError("the stand-in model's training was resumed")


#: What a waiting distill keeps from being changed under it: the call, what it says
#: when refused, and the folder a delete would remove.
_A_DISTILL_USES = {
    "delete_dataset": (
        lambda e: e.delete_dataset("dataset_001"),
        "dataset dataset_001",
        "datasets/dataset_001",
    ),
    "delete_model": (
        lambda e: e.delete_model("model_001"),
        "model model_001",
        "models/model_001",
    ),
    "resume_training": (_resume_the_model, "model model_001", None),
}
_USED_BY_THE_DISTILL = " is used by distill distill_001 waiting in the queue (distill)."
_uses = pytest.mark.parametrize("use", sorted(_A_DISTILL_USES))


@_uses
@pytest.mark.parametrize("status", ACTIVE_STATUSES)
def test_what_a_waiting_distill_will_use_is_not_deleted_or_resumed_beside_it(
    experiment, use, status
):
    act, target, folder = _A_DISTILL_USES[use]
    entry = _a_distill_to_resume(experiment, status)
    state = "waiting" if status == "pending" else "running"
    queue_files.write_queue([queue_files.listed(entry, state=state)])
    before = _files(experiment)
    with pytest.raises(ValueError) as refused:
        act(experiment)
    assert str(refused.value) == target + _USED_BY_THE_DISTILL + _FIRST
    assert _files(experiment) == before  # nothing was deleted or queued
    assert not queue_store.request_paths()

    queue_files.distill_run(  # the distill was cancelled,
        experiment, "distill_001", status="cancelled", stages=_RESUMED_STAGES
    )
    queue_files.write_queue([])  # and its entry is gone
    act(experiment)
    if folder is not None:
        assert not (experiment.dir / folder).exists()


@_uses
def test_a_distill_that_waits_in_another_accounts_queue_keeps_them_too(experiment, use):
    act, target, _folder = _A_DISTILL_USES[use]
    entry = _a_distill_to_resume(experiment, "pending")
    queue_files.waits_in(entry)
    queue_files.write_queue([])
    with pytest.raises(ValueError) as refused:
        act(experiment)
    assert str(refused.value) == (
        f"{target} is used by distill distill_001 {_IN_ANOTHER_ACCOUNTS} (distill)."
        + _CANCEL_FIRST
    )


@_uses
def test_a_distill_whose_add_no_scheduler_has_answered_keeps_them_too(
    experiment, use, monkeypatch
):
    act, _target, _folder = _A_DISTILL_USES[use]
    entry = _a_distill_to_resume(experiment, "pending")
    with queue_files.no_scheduler_answers(monkeypatch):
        queue_store.send_request("add", entry)
    with pytest.raises(ValueError, match="waiting in the queue"):
        act(experiment)


@_uses
def test_a_queue_file_that_cannot_be_read_keeps_what_a_distill_names(experiment, use):
    act, _target, _folder = _A_DISTILL_USES[use]
    _a_distill_to_resume(experiment, "pending")
    queue_files.spoil_queue()
    with pytest.raises(UnreadableFileError, match="queue.json cannot be read"):
        act(experiment)


@_uses
@pytest.mark.parametrize(
    "status,stages",
    [
        ("failed", _RESUMED_STAGES),
        (
            "pending",
            {
                "label": {"status": "complete", "dataset_id": "dataset_002"},
                "train": {"status": "failed", "model_id": "model_002"},
            },
        ),
    ],
    ids=["a distill that has ended", "a waiting distill of another dataset and model"],
)
def test_a_distill_that_does_not_wait_for_them_keeps_nothing(
    experiment, use, status, stages
):
    act, _target, folder = _A_DISTILL_USES[use]
    entry = _a_distill_to_resume(experiment, status, stages)
    queue_files.write_queue([queue_files.listed(entry)] if status == "pending" else [])
    act(experiment)
    if folder is not None:
        assert not (experiment.dir / folder).exists()


@_uses
def test_a_distill_that_has_not_ended_and_is_in_no_queue_keeps_them_too(
    experiment, use
):
    """A launch writes its record a moment before it sends its ``add``: for that
    moment only the record says the distill is on its way."""
    act, target, _folder = _A_DISTILL_USES[use]
    _a_distill_to_resume(experiment, "pending")
    queue_files.write_queue([])
    with pytest.raises(ValueError) as refused:
        act(experiment)
    assert str(refused.value) == (
        f"{target} is used by distill run distill_001, which has not finished. "
        "Cancel that run, or let it finish, first."
    )


# --- an arena a waiting tracking run will keep to -------------------------------- #
def test_an_arena_of_another_recording_is_not_kept_by_the_run(experiment):
    """Arena ids are numbered within a recording: ``arena_001`` of one recording is
    not the ``arena_001`` a run on another reads."""
    entry, _target = _arena_a_tracking_run_reads(experiment)
    _tracking_record(experiment, "pending")
    other = experiment.create_recording("recording_002")
    assert other.define_arena("field", _SQUARE) == "arena_001"
    queue_files.write_queue([queue_files.listed(entry)])
    other.delete_arena("arena_001")
    assert other.arenas == []
    assert [a["id"] for a in experiment.get_recording("recording_001").arenas] == [
        "arena_001"
    ]
