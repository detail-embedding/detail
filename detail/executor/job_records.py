"""A single job's record: its status while the job runs, and how a job that a restart
cut off runs again as a new run (``DESIGN_PLAN.md`` §6 *Adding work*).

A single job (an analysis run, a dataset, a training, an export) has a record beside its
``job.json``: ``analysis.yaml``, ``dataset.yaml``, ``model.yaml`` or ``export_run.yaml``.
Its launch writes the record ``pending`` and adds the job to the queue. Two things then
happen in the job's worker, and this module holds what the worker needs for each, by job
type (:data:`SINGLE_JOB_RECORDS`, :data:`ANALYSIS_RECORD`):

- **The record turns ``running`` when the worker starts**, through the record's own
  setter (``RunnerSpec.set_record_status``).
- **A job that a restart cut off and that cannot resume in its own folder runs again as
  a new run** (``RunnerSpec.run_again``): a new id from the kind's own allocator, the
  cut-off run's record and job written again under it, both ``pending``, and the
  cut-off run's libraries reference copied, since it is the same click. A training has
  none: its runner resumes in its own folder from its last checkpoint.

``runners.register_runner`` and ``runners.register_analysis_module`` read this table, so
a runner is registered with its record's functions by its job type alone. A recording's
job in a processing run is not here: its record is its ``recording.yaml`` entry, which its
run's coordinator writes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from detail.core.dataclasses import JobStatus
from detail.core.dataclasses import job_from_dict
from detail.core.utils import utc_timestamp
from detail.executor import rundir
from detail.storage import analysis_runs as analysis_store
from detail.storage import datasets as datasets_store
from detail.storage import export_runs as export_runs_store
from detail.storage import models as models_store
from detail.storage import run_facts


@dataclass(frozen=True)
class JobRecord:
    """What a single job's runner is registered with, beside the runner itself."""

    #: ``(run_dir, status, error=None)``: the setter of the record in the job's folder.
    set_record_status: Callable[..., None]
    #: ``(experiment_root, cut_off_run_dir) -> new run directory``, or ``None`` for a
    #: job that resumes in its own folder.
    run_again: Callable[[Path, Path], Path] | None


@dataclass(frozen=True)
class _Kind:
    """One kind of record, as its store reads, writes and numbers it."""

    claim: Callable[[Path], str]  # the kind's allocator: a new id, never reused
    run_dir: Callable[[Path, str], Path]
    read: Callable[[Path], dict]
    write: Callable[[Path, dict], None]
    #: The fields of the job that hold the run's id.
    id_fields: tuple[str, ...]


def _again(kind: _Kind) -> Callable[[Path, Path], Path]:
    """The ``run_again`` of one kind of record."""

    def run_again(experiment_root: Path, cut_off_run_dir: Path) -> Path:
        """Make the new run of a cut-off job, with the same settings, and return its
        run directory.

        The settings are those the cut-off job's ``job.json`` and record hold, and are
        not checked again. The new record and the new ``job.json`` are ``pending``; the
        job carries the new id and a new ``created_at``. Nothing of the cut-off run is
        changed here: the worker marks it.
        """
        experiment_root, cut_off = Path(experiment_root), Path(cut_off_run_dir)
        new_id = kind.claim(experiment_root)
        new_dir = kind.run_dir(experiment_root, new_id)
        created_at = utc_timestamp()

        record = dict(kind.read(cut_off))
        record["id"] = new_id
        record["status"] = JobStatus.PENDING.value
        record.pop("error", None)
        if "created_at" in record:
            record["created_at"] = created_at
        kind.write(new_dir, record)

        job = dict(rundir.read_envelope(cut_off)["job"])
        for name in kind.id_fields:
            job[name] = new_id
        if "created_at" in job:
            job["created_at"] = created_at
        rundir.init_run_dir(new_dir, job_from_dict(job))

        # The same click as the cut-off run, so the same reference, unchanged: the
        # libraries installed now are not read.
        reference = run_facts.read_libraries(cut_off / run_facts.LIBRARIES_FILENAME)
        if reference is not None:
            run_facts.copy_libraries(
                new_dir / run_facts.LIBRARIES_FILENAME,
                reference,
                entry=reference.get("entry"),
            )
        return new_dir

    return run_again


_ANALYSIS = _Kind(
    claim=analysis_store.reserve_analysis_id,
    run_dir=analysis_store.analysis_dir,
    read=analysis_store.read_analysis_yaml,
    write=analysis_store.write_analysis_yaml,
    id_fields=("job_id",),
)
_DATASET = _Kind(
    claim=datasets_store.next_dataset_id,
    run_dir=datasets_store.dataset_dir,
    read=datasets_store.read_dataset_yaml,
    write=datasets_store.write_dataset_yaml,
    id_fields=("job_id", "dataset_id"),
)
_EXPORT = _Kind(
    claim=export_runs_store.reserve_export_id,
    run_dir=export_runs_store.export_dir,
    read=export_runs_store.read_export_yaml,
    write=export_runs_store.write_export_yaml,
    id_fields=("job_id",),
)

#: Every analysis module's record (``analysis.yaml``).
ANALYSIS_RECORD = JobRecord(analysis_store.set_analysis_status, _again(_ANALYSIS))

#: The record of each single job that is no analysis module, by job type. The three
#: dataset jobs share ``dataset.yaml``. A training resumes in its own folder.
SINGLE_JOB_RECORDS: dict[str, JobRecord] = {
    "training": JobRecord(models_store.set_model_status, None),
    "dataset_export": JobRecord(datasets_store.set_dataset_status, _again(_DATASET)),
    "labeling": JobRecord(datasets_store.set_dataset_status, _again(_DATASET)),
    "keypoint_dataset": JobRecord(datasets_store.set_dataset_status, _again(_DATASET)),
    "export": JobRecord(export_runs_store.set_export_status, _again(_EXPORT)),
}


def for_job_type(job_type: str) -> JobRecord | None:
    """The record of the single job registered as ``job_type``, or ``None`` for a job
    type with no record of its own (a recording's job in a processing run)."""
    return SINGLE_JOB_RECORDS.get(job_type)
