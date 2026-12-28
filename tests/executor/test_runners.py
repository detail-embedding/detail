"""The registry of runners, and what a single job's runner is registered with
(``DESIGN_PLAN.md`` §6 *Adding work*).

**The class the record half holds: a record that says one thing while the job does
another.** A single job waits in the queue with its record ``pending``, and only its
worker knows when it starts. So each single job's runner is registered with its record's
setter (``RunnerSpec.set_record_status``), and, unless it resumes in its own folder, with
how it runs again as a new run after a restart cut it off (``RunnerSpec.run_again``). A
job type registered with neither would wait as ``pending`` while it ran, or run again
into a folder that holds half a run. The tests are data-driven over the registrations,
so a new kind of single job comes with its case, or fails here.
"""

from pathlib import Path

import pytest

from detail.api._runner_modules import PIPELINE_RUNNERS
from detail.core import codefiles
from detail.core.dataclasses import DatasetExportJob
from detail.core.dataclasses import ExportJob
from detail.core.dataclasses import JobStatus
from detail.core.dataclasses import LabelingClass
from detail.core.dataclasses import LabelingJob
from detail.core.dataclasses import ComputeTarget
from detail.core.dataclasses import job_to_dict
from detail.core.keypoints import KeypointDatasetJob
from detail.executor import job_records
from detail.executor import rundir
from detail.executor import runners
from detail.executor import worker
from detail.executor.runners import JOB_RUNNERS, RunnerSpec, register_runner
from detail.pipeline.location_analysis import LocationAnalysisJob
from detail.storage import analysis_runs as analysis_store
from detail.storage import datasets as datasets_store
from detail.storage import export_runs as export_runs_store
from detail.storage import models as models_store
from detail.storage import run_facts
from tests import code_stand_in
from tests import experiments


def test_register_runner_stores_runner_and_resolver():
    def resolver(experiment_root, job):
        return Path(experiment_root)

    @register_runner("ttype", run_dir_for=resolver)
    def run(job, run_dir, progress_cb, stop_event):
        pass

    try:
        spec = JOB_RUNNERS["ttype"]
        assert isinstance(spec, RunnerSpec)
        assert spec.run is run
        assert spec.run_dir_for is resolver
        # A job type with no record of its own: nothing to set, and it does not run again.
        assert (spec.set_record_status, spec.run_again) == (None, None)
    finally:
        JOB_RUNNERS.pop("ttype", None)


# --- the runner modules a launch passes on (#285) ------------------------------------- #
def test_a_launch_passes_on_its_own_list_of_runner_modules(monkeypatch):
    """A launch runs from a checkout or an install: whatever the variable holds there
    (a shell that inherited it from a worker) is not what it was started with."""
    monkeypatch.setenv(runners.RUNNER_MODULES_ENV, "left.over,from.a.worker")
    assert codefiles.running_copy() is None
    assert runners.launch_runner_modules(["mod_a", "mod_b"]) == ("mod_a", "mod_b")


def test_a_runs_own_process_passes_on_the_list_it_was_started_with(monkeypatch):
    """A coordinator runs from its run's copy, and was started with the modules its
    launch chose: each worker it starts imports those, a stand-in module included."""
    root = code_stand_in.session_copy().root
    monkeypatch.setattr(codefiles, "running_copy", lambda: root)
    monkeypatch.setenv(runners.RUNNER_MODULES_ENV, "detail.pipeline.tracking,stand_in")
    assert runners.launch_runner_modules(["mod_a"]) == (
        "detail.pipeline.tracking",
        "stand_in",
    )
    # Started with none: none, not the launch site's list.
    monkeypatch.setenv(runners.RUNNER_MODULES_ENV, "")
    assert runners.launch_runner_modules(["mod_a"]) == ()
    # A process of a run that was not told any (it was not started by start_detached).
    monkeypatch.delenv(runners.RUNNER_MODULES_ENV)
    assert runners.launch_runner_modules(["mod_a"]) == ("mod_a",)


# --- a single job's record (#285) ------------------------------------------------------ #
#: Each setter a runner is registered with: the record it sets, as its store writes and
#: reads it. A new kind of single job adds its setter here, with its record.
_RECORDS = {
    analysis_store.set_analysis_status: (
        analysis_store.write_analysis_yaml,
        analysis_store.read_analysis_yaml,
    ),
    datasets_store.set_dataset_status: (
        datasets_store.write_dataset_yaml,
        datasets_store.read_dataset_yaml,
    ),
    models_store.set_model_status: (
        models_store.write_model_yaml,
        models_store.read_model_yaml,
    ),
    export_runs_store.set_export_status: (
        export_runs_store.write_export_yaml,
        export_runs_store.read_export_yaml,
    ),
}


def _single_jobs() -> list[str]:
    """The job types registered with a record's setter, among every runner the app
    registers. Read when the tests are collected, so the modules are imported here: the
    fixture that fills the registries for every test has not run yet."""
    runners.import_runner_modules(PIPELINE_RUNNERS)
    return sorted(t for t, spec in JOB_RUNNERS.items() if spec.set_record_status)


def test_every_single_job_is_registered_with_its_records_setter():
    """The analysis modules with ``analysis.yaml``'s, training with ``model.yaml``'s, the
    three dataset jobs with ``dataset.yaml``'s, export with ``export_run.yaml``'s; a
    processing module with none, since a recording's record is its ``recording.yaml``
    entry, which its run's coordinator writes."""
    assert runners.ANALYSIS_MODULES and runners.PROCESSING_MODULES
    expected = {
        "training": models_store.set_model_status,
        "dataset_export": datasets_store.set_dataset_status,
        "labeling": datasets_store.set_dataset_status,
        "keypoint_dataset": datasets_store.set_dataset_status,
        "export": export_runs_store.set_export_status,
        **{
            module_id: analysis_store.set_analysis_status
            for module_id in runners.ANALYSIS_MODULES
        },
    }
    found = {t: JOB_RUNNERS[t].set_record_status for t in _single_jobs()}
    assert found == expected
    for module_id in runners.PROCESSING_MODULES:
        spec = JOB_RUNNERS[module_id]
        assert (spec.set_record_status, spec.run_again) == (None, None), module_id


def test_only_training_resumes_in_its_own_folder():
    """Every other single job runs again as a new run after a restart cut it off."""
    assert [t for t in _single_jobs() if JOB_RUNNERS[t].run_again is None] == [
        "training"
    ]


@pytest.mark.parametrize("job_type", _single_jobs())
def test_a_single_jobs_record_turns_running_through_its_registration(
    job_type, tmp_path
):
    """What the worker calls right after it writes ``running`` into ``job.json``."""
    spec = JOB_RUNNERS[job_type]
    assert spec.set_record_status in _RECORDS, (
        f"{job_type} is registered with a setter this test does not know: add its "
        "record's writer and reader to _RECORDS"
    )
    write, read = _RECORDS[spec.set_record_status]
    run_dir = tmp_path / "the_run"
    run_dir.mkdir()
    write(run_dir, {"id": "the_run", "status": "pending"})

    worker._set_record_status(spec, run_dir, JobStatus.RUNNING)
    assert (read(run_dir)["status"], "error" in read(run_dir)) == ("running", False)

    said = "cut off by a restart; run again as the_next_run"
    worker._set_record_status(spec, run_dir, JobStatus.FAILED, said)
    assert (read(run_dir)["status"], read(run_dir)["error"]) == ("failed", said)


@pytest.mark.parametrize("job_type", _single_jobs())
def test_a_job_with_no_record_beside_it_is_skipped(job_type, tmp_path):
    """A run folder built by hand, as tests of ``run_job`` build one."""
    worker._set_record_status(JOB_RUNNERS[job_type], tmp_path, JobStatus.RUNNING)
    assert list(tmp_path.iterdir()) == []


def test_a_cancelled_job_is_partial_only_when_its_runner_can_resume():
    """``partial`` means "interrupted, and it can be resumed". A runner that returned
    after a cancel was recorded ``partial`` for every single job, an analysis among
    them, which can only be run again as a new run. Data-driven over the registrations,
    so a new job type is covered the day it is registered."""
    after_cancel = {
        job_type: worker._status_after_cancel(JOB_RUNNERS[job_type])
        for job_type in _single_jobs()
    }
    assert {t for t, status in after_cancel.items() if status is JobStatus.PARTIAL} == {
        t for t in _single_jobs() if JOB_RUNNERS[t].run_again is None
    }
    assert after_cancel["training"] is JobStatus.PARTIAL  # it resumes in its folder
    assert set(after_cancel.values()) == {JobStatus.PARTIAL, JobStatus.CANCELLED}
    for module_id in runners.ANALYSIS_MODULES:
        assert after_cancel[module_id] is JobStatus.CANCELLED, module_id
    # A processing module says which it is, and that stands.
    for module_id, module in runners.PROCESSING_MODULES.items():
        spec = JOB_RUNNERS[module_id]
        assert worker._status_after_cancel(spec) is spec.cancel_status, module_id
    # A job type with neither (a stand-in a test registers) keeps today's answer.
    assert (
        worker._status_after_cancel(RunnerSpec(run=None, run_dir_for=None))
        is JobStatus.PARTIAL
    )


def test_a_job_type_with_no_record_sets_nothing(tmp_path):
    worker._set_record_status(
        RunnerSpec(run=None, run_dir_for=None), tmp_path, JobStatus.RUNNING
    )
    assert list(tmp_path.iterdir()) == []


# --- a cut-off job runs again as a new run (#285) -------------------------------------- #
def _analysis_job(run_id: str) -> LocationAnalysisJob:
    return LocationAnalysisJob.from_dict(
        {
            "job_id": run_id,
            "source_recording_ids": ["recording_001"],
            "tracking_run_ids": {"recording_001": "track_02"},
            "created_at": "2026-01-01T00:00:00Z",
            "sample_fps": 5.0,
        }
    )


def _dataset_export_job(run_id: str) -> DatasetExportJob:
    return DatasetExportJob(
        job_id=run_id,
        dataset_id=run_id,
        name="from tracking",
        source_run_id="run_003",
        frame_selection={"mode": "every_n", "n": 4},
        val_split=0.2,
        min_contour_area=64,
        created_at="2026-01-01T00:00:00Z",
    )


def _labeling_job(run_id: str) -> LabelingJob:
    return LabelingJob(
        job_id=run_id,
        dataset_id=run_id,
        name="mouse labels",
        source_recording_ids=["recording_001"],
        classes=[LabelingClass(class_id=0, name="mouse", prompt="mouse")],
        n_frames=200,
        logit_threshold=0.5,
        min_contour_area=64,
        val_split=0.1,
        compute=ComputeTarget("cuda", None, None, None, any_free_gpu=True),
        created_at="2026-01-01T00:00:00Z",
    )


def _keypoint_dataset_job(run_id: str) -> KeypointDatasetJob:
    return KeypointDatasetJob(
        job_id=run_id,
        dataset_id=run_id,
        name="rats",
        teacher={"kind": "keypoint_detect", "detect_runs": {"recording_001": "kd_01"}},
        n_frames=4,
        val_split=0.0,
        score_cutoff=0.4,
        exclude_audit_s=0.0,
        every_n_frames=1,
        created_at="2026-01-01T00:00:00Z",
    )


def _export_job(run_id: str) -> ExportJob:
    return ExportJob(
        job_id=run_id,
        subject_kind="analysis_run",
        subject_id="an_01",
        target_ids=["instances_csv"],
        destination={"root": "exports", "rel": "week_1"},
        folder="an_01_instances",
        created_at="2026-01-01T00:00:00Z",
        scope={"recordings": ["recording_001"]},
    )


#: For each job that runs again as a new run: its job, the kind's allocator and folder,
#: its record as its launch writes it (``pending`` at the add), and the job's fields
#: that hold the run's id.
_RUNS_AGAIN = {
    "location_export": (
        _analysis_job,
        analysis_store.reserve_analysis_id,
        analysis_store.analysis_dir,
        lambda run_id: {
            "id": run_id,
            "module_id": "location_export",
            "recording_ids": ["recording_001"],
            "status": "running",
            "created_at": "2026-01-01T00:00:00Z",
        },
        ("job_id",),
    ),
    "dataset_export": (
        _dataset_export_job,
        datasets_store.next_dataset_id,
        datasets_store.dataset_dir,
        lambda run_id: {
            "id": run_id,
            "name": "from tracking",
            "source": {"kind": "run_export", "run_id": "run_003"},
            "status": "running",
        },
        ("job_id", "dataset_id"),
    ),
    "labeling": (
        _labeling_job,
        datasets_store.next_dataset_id,
        datasets_store.dataset_dir,
        lambda run_id: {
            "id": run_id,
            "name": "mouse labels",
            "source": {"kind": "labeling", "model": "sam3"},
            "status": "running",
        },
        ("job_id", "dataset_id"),
    ),
    "keypoint_dataset": (
        _keypoint_dataset_job,
        datasets_store.next_dataset_id,
        datasets_store.dataset_dir,
        lambda run_id: {
            "id": run_id,
            "name": "rats",
            "source": {"kind": "keypoint_detect"},
            "status": "running",
        },
        ("job_id", "dataset_id"),
    ),
    "export": (
        _export_job,
        export_runs_store.reserve_export_id,
        export_runs_store.export_dir,
        lambda run_id: {
            "id": run_id,
            "subject_kind": "analysis_run",
            "subject_id": "an_01",
            "target_ids": ["instances_csv"],
            "folder": "an_01_instances",
            "destination": {"root": "exports", "rel": "week_1"},
            "params": {"subject_kind": "analysis_run", "scope": {}},
            "status": "running",
            "created_at": "2026-01-01T00:00:00Z",
        },
        ("job_id",),
    ),
}


def test_every_job_that_runs_again_has_its_case():
    """A new analysis module runs again as every analysis run does (one registration,
    ``job_records.ANALYSIS_RECORD``); a new kind of single job adds its case here."""
    analysis = set(runners.ANALYSIS_MODULES)
    again = {t for t in _single_jobs() if JOB_RUNNERS[t].run_again is not None}
    assert again - analysis == set(_RUNS_AGAIN) - {"location_export"}
    assert {JOB_RUNNERS[t].run_again for t in analysis} == {
        job_records.ANALYSIS_RECORD.run_again
    }


@pytest.mark.parametrize("job_type", sorted(_RUNS_AGAIN))
def test_a_cut_off_job_runs_again_as_a_new_run_with_the_same_settings(
    job_type, tmp_path
):
    make_job, claim, run_dir_of, make_record, id_fields = _RUNS_AGAIN[job_type]
    spec = JOB_RUNNERS[job_type]
    write, read = _RECORDS[spec.set_record_status]
    root = experiments.build_experiment_dir(tmp_path)
    cut_off_id = claim(root)
    cut_off = run_dir_of(root, cut_off_id)
    # The cut-off run as a restart leaves it: its record and its job.json say running,
    # its runner had written something of its own into job.json, and its launch's
    # libraries reference names its queue entry.
    write(cut_off, make_record(cut_off_id))
    rundir.init_run_dir(cut_off, make_job(cut_off_id))
    rundir.set_status(cut_off, JobStatus.RUNNING)
    rundir.set_pid(cut_off, 4321)
    rundir.update_payload(cut_off, written_by_the_runner=[1, 2, 3])
    reference = cut_off / run_facts.LIBRARIES_FILENAME
    reference.write_text(
        "schema_version: 1\nentry: q3f9a1c\npython: '3.0.1'\n"
        "libraries:\n  not-installed-here: '9.9'\n",
        encoding="utf-8",
    )
    before = {path.name: path.read_bytes() for path in cut_off.iterdir()}

    new_dir = spec.run_again(root, cut_off)

    # A new id from the kind's own allocator: the next one, in the kind's own folder.
    new_id = new_dir.name
    assert new_id != cut_off_id and new_dir == run_dir_of(root, new_id)
    assert claim(root) not in (cut_off_id, new_id)
    # The record, with the cut-off run's settings, pending, under the new id.
    was, now = make_record(cut_off_id), dict(read(new_dir))
    now.pop("schema_version")
    assert (now.pop("id"), now.pop("status")) == (new_id, "pending")
    assert (was.pop("id"), was.pop("status")) == (cut_off_id, "running")
    if "created_at" in was:
        assert now.pop("created_at") > was.pop("created_at")
    assert now == was
    # The job, with the same settings, a new id and a new created_at, pending, and
    # nothing of what the cut-off attempt wrote into its job.json.
    envelope = rundir.read_envelope(new_dir)
    assert sorted(envelope) == ["error", "job", "progress", "schema_version", "status"]
    assert (envelope["status"], envelope["error"]) == ("pending", None)
    old_job, new_job = job_to_dict(make_job(cut_off_id)), dict(envelope["job"])
    assert new_job.pop("created_at") > old_job.pop("created_at")
    for name in id_fields:
        assert (old_job.pop(name), new_job.pop(name)) == (cut_off_id, new_id)
    assert new_job == old_job
    assert rundir.read_job(new_dir) is not None
    # The same click, so the same reference, unchanged: the libraries installed now
    # are not read.
    assert run_facts.read_libraries(new_dir / run_facts.LIBRARIES_FILENAME) == {
        "schema_version": 1,
        "entry": "q3f9a1c",
        "python": "3.0.1",
        "libraries": {"not-installed-here": "9.9"},
    }
    # Nothing of the cut-off run is changed here: the worker marks it.
    assert {path.name: path.read_bytes() for path in cut_off.iterdir()} == before


def test_a_cut_off_run_with_no_reference_gets_none(tmp_path):
    """A run made before runs kept their libraries: nothing to copy, and nothing is
    made up from what is installed now."""
    spec = JOB_RUNNERS["location_export"]
    root = experiments.build_experiment_dir(tmp_path)
    cut_off = analysis_store.analysis_dir(
        root, analysis_store.reserve_analysis_id(root)
    )
    analysis_store.write_analysis_yaml(
        cut_off, {"id": cut_off.name, "status": "running"}
    )
    rundir.init_run_dir(cut_off, _analysis_job(cut_off.name))
    new_dir = spec.run_again(root, cut_off)
    assert not (new_dir / run_facts.LIBRARIES_FILENAME).exists()
    assert analysis_store.read_analysis_yaml(new_dir)["status"] == "pending"
