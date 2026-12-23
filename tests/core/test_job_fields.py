"""Every job class says where it runs: it has a ``compute`` field.

The class: **a job class registered with no ``compute``.** The queue (#281) reads a job's need
for a GPU from one place, the job's ``compute`` (a ``ComputeTarget``). Seven job classes had
none before #283, because their work runs on the CPU: tracking, the dataset built from a run,
export, keypoint tracking and the three analysis modules. A job with no such field cannot be
asked, and nothing fails where the class is written: the job is built, stored and run as
before. So this sweeps the registry of job types, the same registry ``job_from_dict`` reads,
after the pipeline runners have registered theirs.

Only classes defined under ``detail/`` are swept. Test files register stand-in job types of
their own, some at import, and every test worker imports every test file, so the registry
also holds those; a stand-in is not a job a user can launch.

A class that needs no GPU gives the field a default of ``ComputeTarget.cpu()`` and writes it
only when it is anything else (``core.dataclasses.optional_compute_entry``), so its stored
form does not change: ``tests/core/test_dataclasses.py`` holds that half.
"""

import dataclasses

from detail.api._runner_modules import PIPELINE_RUNNERS
from detail.core import dataclasses as core_dataclasses
from detail.core.dataclasses import ComputeTarget
from detail.executor.runners import _BatchNoJob
from detail.executor.runners import import_runner_modules

#: The job classes with no ``compute``, each with its reason. A claim, checked below: an
#: entry for a class that has since gained fields fails.
_NO_COMPUTE = {
    _BatchNoJob: "a batch module's placeholder: it has no fields at all and is never "
    "stored or run as a job (the coordinator calls run_batch itself), so there is no "
    "job to give a GPU to",
}

#: The job types Detail registers today. The sweep must reach each one, or it is passing
#: over an empty registry.
_EXPECTED_TAGS = {
    "detection",
    "labeling",
    "training",
    "dataset_export",
    "tracking",
    "embedding",
    "export",
    "keypoint_detect",
    "keypoint_track",
    "keypoint_dataset",
    "location_export",
    "query",
    "temporal_clustering",
}


def jobs_without_compute(job_types: dict[str, type]) -> dict[str, str]:
    """``{tag: class name}`` for each job class in ``job_types`` with no ``compute`` field
    that is not a named exception. Pure, so the negative case can hand it a literal."""
    missing = {}
    for tag, cls in job_types.items():
        if cls in _NO_COMPUTE:
            continue
        names = {field.name for field in dataclasses.fields(cls)}
        if "compute" not in names:
            missing[tag] = cls.__name__
    return missing


def _detail_job_types() -> dict[str, type]:
    """The registered job types whose class is defined under ``detail/``."""
    import_runner_modules(PIPELINE_RUNNERS)
    return {
        tag: cls
        for tag, cls in core_dataclasses._JOB_TYPES.items()
        if cls.__module__.split(".")[0] == "detail"
    }


def test_every_registered_job_class_has_a_compute_field():
    missing = jobs_without_compute(_detail_job_types())
    assert not missing, (
        "these job classes have no `compute` field, so the queue cannot tell whether "
        "their work needs a GPU. Give the class `compute: ComputeTarget`; for work that "
        "runs on the CPU, default it to `ComputeTarget.cpu()` and write it with "
        f"`optional_compute_entry` so the stored job does not change: {missing}"
    )


def test_the_sweep_reaches_every_job_type_detail_registers():
    """A sweep over an empty registry passes by testing nothing."""
    assert _EXPECTED_TAGS <= set(_detail_job_types())


def test_a_job_class_built_without_a_compute_is_on_this_computers_cpu():
    """The field is not only present: a class that defaults it defaults it to the CPU, so
    a job built with no compute is never read as one that wants a GPU."""
    defaulted = set()
    for tag, cls in _detail_job_types().items():
        if cls in _NO_COMPUTE:
            continue
        field = next(f for f in dataclasses.fields(cls) if f.name == "compute")
        if field.default_factory is not dataclasses.MISSING:
            assert field.default_factory() == ComputeTarget.cpu(), tag
            defaulted.add(cls.__name__)
    assert defaulted == {
        "DatasetExportJob",
        "ExportJob",
        "KeypointTrackJob",
        "LocationAnalysisJob",
        "QueryJob",
        "TemporalClusteringJob",
        "TrackingJob",
    }


def test_the_sweep_would_catch_a_job_class_with_no_compute():
    """The negative case, through the real registry: register a job class of ``detail/``
    that has no ``compute`` and the sweep names it."""

    @dataclasses.dataclass
    class _ForgotComputeJob:
        job_id: str

    # As a class written in a pipeline module would be: the sweep leaves out stand-ins
    # that tests register, by the package their class is defined in.
    _ForgotComputeJob.__module__ = "detail.pipeline.made_up"
    core_dataclasses.register_job_type("made_up", _ForgotComputeJob)
    try:
        assert jobs_without_compute(_detail_job_types()) == {
            "made_up": "_ForgotComputeJob"
        }
    finally:
        core_dataclasses._JOB_TYPES.pop("made_up", None)
        core_dataclasses._JOB_TAGS.pop(_ForgotComputeJob, None)
    assert "made_up" not in _detail_job_types()


def test_the_sweep_would_catch_a_literal_and_passes_one_with_the_field():
    @dataclasses.dataclass
    class _NoCompute:
        job_id: str

    @dataclasses.dataclass
    class _WithCompute:
        job_id: str
        compute: ComputeTarget

    found = jobs_without_compute({"bare": _NoCompute, "fine": _WithCompute})
    assert found == {"bare": "_NoCompute"}


def test_a_stand_in_job_type_a_test_registered_is_not_swept():
    @dataclasses.dataclass
    class _StandInJob:
        job_id: str

    core_dataclasses.register_job_type("stand_in_for_a_test", _StandInJob)
    try:
        assert "stand_in_for_a_test" not in _detail_job_types()
    finally:
        core_dataclasses._JOB_TYPES.pop("stand_in_for_a_test", None)
        core_dataclasses._JOB_TAGS.pop(_StandInJob, None)


def test_the_exception_is_still_a_job_with_no_fields():
    """A stale exemption is the same bug one level up: the placeholder is excused because
    it has no fields, so the day it gains one it has to be looked at again."""
    for cls, reason in _NO_COMPUTE.items():
        assert dataclasses.fields(cls) == (), cls.__name__
        assert reason
