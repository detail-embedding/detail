"""The experiment's number: 1 when made, raised by one call, never lowered.

``config.yaml``'s ``schema_version`` is the experiment's number (``DESIGN_PLAN.md`` §3
*The experiment's number*). 2 means the experiment holds a feature a copy of Detail
older than ``v1.1.0`` would misread; such a copy reads only 1 and refuses the experiment
whole. So ``config.yaml`` is the one file whose writer does not always write the current
number: ``create_experiment`` writes 1, every other write keeps the number the file
carries, and only ``require_number`` raises it.

The tests of the number itself plant a row of their own, so they do not depend on which
features exist. Each real feature brings its own case to ``FEATURE_CASES``: a test here
that writes the feature through a launch and finds ``config.yaml`` at 2.

**The class a feature's case guards: a feature written into an experiment still at 1.**
Nothing is wrong at the line that writes the file, and nothing fails on this computer.
A lab mate's older copy of Detail opens the experiment, because its number is one that
copy reads, and then misreads the file or stops on it with a raw error. The raise is one
call a launch makes by hand (``storage/experiment.require_features``), so it is tested
where it is made: real launches below, stopped where their process would start, and
every launch's source in ``tests/api/test_launch_after_update.py``.

**``compute_field``** (#283) is the first: a compute block that holds ``any_free_gpu``.
No test here starts a process or reads this computer's GPUs: a launch's executor and
coordinator are stood in where the launch reads them, the GPUs come from a file through
``DETAIL_GPU_STATE_FILE``, and PyTorch's answer is stood in where the check reads it.
"""

from __future__ import annotations

import contextlib
import json
import multiprocessing
import sys
import types

import pytest
import yaml

from detail.api import experiment as api_experiment
from detail.api import file_check
from detail.api import recording as api_recording
from detail.api.experiment import Experiment
from detail.api.recording import Recording
from detail.core import formats
from detail.core import gpu_state
from detail.core import stored_features
from detail.core import utils as core_utils
from detail.core.dataclasses import ComputeTarget
from detail.core.dataclasses import Prompt
from detail.core.dataclasses import PromptTarget
from detail.core.dataclasses import TextCue
from detail.core.dataclasses import job_to_dict
from detail.core.errors import CodeCopyError
from detail.core.errors import NewerFormatError
from detail.core.protocols import DetectionModel
from detail.core.registries import register_model
from detail.storage import code_copies
from detail.storage import experiment as experiment_store
from detail.storage import records
from detail.storage import runs as runs_store
from tests import lock_stand_in

SENTENCE = "This experiment was made by a newer Detail. Update Detail to open it."

PLANTED = formats.ExperimentFeature(
    id="planted_feature",
    label="a planted feature",
    stored="nowhere: a test's stand-in",
    why="an older copy would drop it (tests/api/test_experiment_number.py:1)",
    owner="this test",
    raised_by="tests.api.test_experiment_number:test_require_number_raises_1_to_2",
    detector="detail.core.stored_features:job_features",
)


@pytest.fixture
def feature(monkeypatch):
    monkeypatch.setitem(formats.EXPERIMENT_FEATURES, PLANTED.id, PLANTED)
    return PLANTED.id


@pytest.fixture
def experiment_dir(tmp_path):
    return experiment_store.create_experiment(tmp_path, "cohort")


def _number(experiment_dir) -> int:
    return records.record_number(experiment_dir / "config.yaml", "experiment_config")


def _stored(experiment_dir) -> dict:
    text = (experiment_dir / "config.yaml").read_text(encoding="utf-8-sig")
    return yaml.safe_load(text)


def test_a_new_experiment_is_at_1_though_this_detail_reads_2(experiment_dir):
    assert formats.current("experiment_config") == 2
    assert list(_stored(experiment_dir))[0] == "schema_version"
    assert _stored(experiment_dir)["schema_version"] == 1


def test_every_way_a_new_config_is_written_is_at_1(tmp_path):
    """A ``config.yaml`` written as a new file is at 1 whichever doorway writes it, not at
    the highest number this Detail reads: only ``require_number`` raises it."""
    path = tmp_path / "config.yaml"

    def written() -> int:
        return yaml.safe_load(path.read_text(encoding="utf-8-sig"))["schema_version"]

    records.write_record(path, "experiment_config", {"name": "p"})
    assert written() == 1
    path.write_text("name: [unclosed\n", encoding="utf-8")  # cannot be parsed: replaced
    records.save_record(path, "experiment_config", {"name": "p"})
    assert written() == 1
    path.write_text("# nothing filled in yet\n", encoding="utf-8")
    records.update_record(
        path, "experiment_config", lambda held: held.update(name="p"), empty_ok=True
    )
    assert written() == 1


def test_the_other_writers_keep_the_number(experiment_dir, feature):
    assert experiment_store.next_recording_id(experiment_dir) == "recording_000"
    experiment_store.set_metadata(experiment_dir, name="renamed")
    assert _number(experiment_dir) == 1
    experiment_store.require_number(experiment_dir, 2, feature)
    assert experiment_store.next_recording_id(experiment_dir) == "recording_001"
    experiment_store.set_metadata(experiment_dir, description="day 3")
    stored = _stored(experiment_dir)
    assert stored["schema_version"] == 2 and list(stored)[0] == "schema_version"
    assert stored["name"] == "renamed" and stored["next_recording_index"] == 2


def test_require_number_raises_1_to_2(experiment_dir, feature):
    experiment_store.require_number(experiment_dir, 2, feature)
    assert _number(experiment_dir) == 2
    before = (experiment_dir / "config.yaml").read_bytes()
    experiment_store.require_number(experiment_dir, 2, feature)  # already there
    experiment_store.require_number(experiment_dir, 1, feature)  # never back
    assert (experiment_dir / "config.yaml").read_bytes() == before
    assert experiment_store.read_config(experiment_dir)["name"] == "cohort"  # it opens


def test_an_unknown_feature_is_a_code_bug(experiment_dir):
    with pytest.raises(KeyError, match="not an experiment feature"):
        experiment_store.require_number(experiment_dir, 2, "never_registered")
    assert _number(experiment_dir) == 1


def test_a_config_above_current_is_refused_with_the_experiments_sentence(
    experiment_dir, feature
):
    stored = _stored(experiment_dir)
    stored["schema_version"] = 3
    (experiment_dir / "config.yaml").write_text(
        yaml.safe_dump(stored, sort_keys=False), encoding="utf-8"
    )
    with pytest.raises(NewerFormatError) as refused:
        experiment_store.require_number(experiment_dir, 2, feature)
    assert str(refused.value) == SENTENCE
    with pytest.raises(NewerFormatError) as refused:
        experiment_store.read_config(experiment_dir)
    assert str(refused.value) == SENTENCE
    assert refused.value.detail == "config.yaml: number 3; this Detail reads up to 2"


def test_a_copy_that_reads_only_1_refuses_an_experiment_at_2(
    experiment_dir, feature, monkeypatch
):
    experiment_store.require_number(experiment_dir, 2, feature)
    older = formats.get("experiment_config")
    monkeypatch.setitem(
        formats.FORMATS,
        "experiment_config",
        type(older)(**{**older.__dict__, "current": 1}),
    )
    with pytest.raises(NewerFormatError) as refused:
        experiment_store.read_config(experiment_dir)
    assert str(refused.value) == SENTENCE
    assert refused.value.detail == "config.yaml: number 2; this Detail reads up to 1"


def test_only_require_number_may_change_the_number(experiment_dir):
    path = experiment_dir / "config.yaml"
    with pytest.raises(ValueError, match="only goes up"):
        records.update_record(path, "experiment_config", lambda held: None, number=3)
    records.update_record(path, "experiment_config", lambda held: None, number=2)
    with pytest.raises(ValueError, match="only goes up"):
        records.update_record(path, "experiment_config", lambda held: None, number=1)
    run = experiment_dir / "runs" / "run.yaml"
    records.write_record(run, "processing_run", {"id": "run_001"})
    with pytest.raises(ValueError, match="never changed by a rewrite"):
        records.update_record(run, "processing_run", lambda held: None, number=1)


# --------------------------------------------------------------------------- #
# two processes: no change is lost
# --------------------------------------------------------------------------- #
def _mint(experiment_dir: str, count: int, out) -> None:
    out.put([experiment_store.next_recording_id(experiment_dir) for _ in range(count)])


def _raise(experiment_dir: str, count: int) -> None:
    formats.EXPERIMENT_FEATURES[PLANTED.id] = PLANTED
    for _ in range(count):
        experiment_store.require_number(experiment_dir, 2, PLANTED.id)
        experiment_store.set_metadata(experiment_dir, description="still here")


def test_a_raise_beside_new_recordings_loses_neither(experiment_dir):
    """Two read-modify-writes of ``config.yaml`` in two processes: without the shared
    lock each writes back what it read, and either the number goes back to 1 or an id is
    handed out twice."""
    context = multiprocessing.get_context("spawn")
    out = context.Queue()
    count = 25
    minter = context.Process(target=_mint, args=(str(experiment_dir), count, out))
    raiser = context.Process(target=_raise, args=(str(experiment_dir), count))
    minter.start()
    raiser.start()
    ids = out.get(timeout=120)
    minter.join(60)
    raiser.join(60)
    assert (minter.exitcode, raiser.exitcode) == (0, 0)
    assert ids == [f"recording_{index:03d}" for index in range(count)]
    stored = _stored(experiment_dir)
    assert stored["schema_version"] == 2
    assert stored["next_recording_index"] == count
    assert stored["description"] == "still here"


# --------------------------------------------------------------------------- #
# every feature raises the number on every launch path
# --------------------------------------------------------------------------- #
#: feature id -> the test function here that writes the feature through a launch and
#: finds ``config.yaml`` at 2. A feature without its case fails
#: ``test_every_feature_has_its_case``.
FEATURE_CASES: dict[str, str] = {
    "compute_field": "test_a_launch_asked_for_any_free_gpu_raises_the_number_first",
}


def test_every_feature_has_its_case():
    assert sorted(formats.EXPERIMENT_FEATURES) == sorted(FEATURE_CASES)
    for name in FEATURE_CASES.values():
        assert callable(globals().get(name)), f"{name} is not a test in this file"


def test_a_feature_with_no_case_would_be_caught(feature):
    assert sorted(formats.EXPERIMENT_FEATURES) != sorted(FEATURE_CASES)


# --------------------------------------------------------------------------- #
# require_features: the one call a launch makes
# --------------------------------------------------------------------------- #
ANY_FREE_GPU = ComputeTarget("cuda", None, None, None, any_free_gpu=True)
#: ``device_indices: null`` as every record made before #283 holds it: GPU 0 alone.
OLD_NULL = {
    "backend": "cuda",
    "device_indices": None,
    "cloud_provider": None,
    "cloud_instance": None,
}


def test_bodies_that_hold_no_feature_raise_nothing_and_write_nothing(experiment_dir):
    """Most launches: the CPU, GPU numbers, the old null. Not even ``config.yaml``'s
    lock file is touched."""
    before = lock_stand_in.tree_bytes(experiment_dir)
    experiment_store.require_features(experiment_dir)
    experiment_store.require_features(
        experiment_dir,
        {"compute": ComputeTarget.cpu()},
        {"config": {"compute": OLD_NULL}},
        ComputeTarget("cuda", [0, 1], None, None),
        None,  # a launch whose job needs no compute target passes none
    )
    assert _number(experiment_dir) == 1
    assert lock_stand_in.tree_bytes(experiment_dir) == before


@pytest.mark.parametrize(
    "body",
    [
        {"config": {"compute": ANY_FREE_GPU.to_dict()}},  # as it is stored
        {"model_id": "sam3", "compute": ANY_FREE_GPU},  # a checked config, still typed
        ANY_FREE_GPU,  # a compute target a launch resolved
        {"stages": [{"compute": ANY_FREE_GPU}]},
    ],
    ids=["stored", "typed config", "compute target", "in a list"],
)
def test_a_body_that_holds_any_free_gpu_raises_the_number(experiment_dir, body):
    """Stored or as the launch holds it before it is: a config that still holds a
    ``ComputeTarget`` must not read as holding no compute block."""
    experiment_store.require_features(experiment_dir, {"compute": OLD_NULL}, body)
    assert _number(experiment_dir) == 2


def test_at_a_number_already_reached_the_call_writes_nothing(experiment_dir):
    """Inside a run's own process (a coordinator calling ``Recording.run``) the launch
    already raised the number. The process holds the experiment, and may ask again."""
    experiment = Experiment.open(experiment_dir)  # this process holds the experiment
    experiment_store.require_features(experiment.dir, ANY_FREE_GPU)
    assert _number(experiment_dir) == 2
    before = lock_stand_in.tree_bytes(experiment_dir)
    experiment_store.require_features(experiment.dir, ANY_FREE_GPU)
    experiment_store.require_number(experiment.dir, 2, "compute_field")
    assert lock_stand_in.tree_bytes(experiment_dir) == before


# --------------------------------------------------------------------------- #
# compute_field: a launch asked for any free GPU raises the number (#283)
# --------------------------------------------------------------------------- #
_GIB = 2**30


class _Stopped(Exception):
    """Raised by a stand-in where a launch would start its process."""


class _StandInDetector(DetectionModel):
    """A detector that runs on the CPU or an NVIDIA GPU. Never loaded: every launch
    here stops where its process would start."""

    model_id = "stand_in_detector"
    supported_cue_types = [TextCue]
    supported_backends = ["cpu", "cuda"]

    def load(self, device):
        raise AssertionError("a launch test loaded the model")

    def is_ready(self):
        return True

    def predict(self, frame, prompt):
        raise NotImplementedError

    def predict_batch(self, frames, prompts):
        raise NotImplementedError


def _prompt() -> Prompt:
    return Prompt(targets=[PromptTarget("mouse", TextCue("mouse"))])


@pytest.fixture
def two_gpus(tmp_path, monkeypatch):
    """A computer with two idle NVIDIA GPUs that PyTorch can use, as a launch's checks
    see it: never this computer's own.

    The reading comes from a file through ``DETAIL_GPU_STATE_FILE``. PyTorch's answer is
    stood in where ``resolve_compute`` reads it. The stand-in ``torch`` answers the count
    of devices for the check of listed GPU numbers, where that check still asks PyTorch.
    """
    reading = {
        "state": "read",
        "error": None,
        "gpus": [
            {
                "index": index,
                "uuid": f"GPU-0000000{index}-0000-0000-0000-000000000000",
                "name": "NVIDIA RTX A6000",
                "memory_total_bytes": 48 * _GIB,
                "memory_used_bytes": 0,
                "display_memory_bytes": 0,
                "compute_processes": [],
            }
            for index in (0, 1)
        ],
    }
    path = tmp_path / "gpus.json"
    path.write_text(json.dumps(reading), encoding="utf-8")
    monkeypatch.setenv(gpu_state.STATE_FILE_ENV, str(path))
    monkeypatch.setattr(core_utils, "cuda_available", lambda: True)
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(
        device_count=lambda: 2, is_available=lambda: True
    )
    torch.backends = types.SimpleNamespace(
        mps=types.SimpleNamespace(is_available=lambda: False)
    )
    monkeypatch.setitem(sys.modules, "torch", torch)


@pytest.fixture
def study(experiment_dir, recording_dir, two_gpus):
    """An experiment at 1 with one recording that has a video part, and a detector that
    runs on the CPU or a GPU. The video is never decoded: no process starts."""
    (recording_dir / "video" / "part_001.mp4").write_bytes(b"never decoded")
    register_model(_StandInDetector.model_id)(_StandInDetector)
    return Experiment(experiment_dir)


@pytest.fixture
def launched(study, monkeypatch) -> dict:
    """Follows a one-recording launch and starts nothing.

    ``numbers``: the experiment's number each time the launch reserved its run, read
    before the run record was written. ``jobs``: the jobs it handed its executor, which
    is stood in and stops the launch there.
    """
    seen = {"numbers": [], "jobs": []}
    reserve = Recording._reserve_run

    def reserve_after_reading_the_number(self, key, prefix, make_record):
        seen["numbers"].append(_number(study.dir))
        return reserve(self, key, prefix, make_record)

    class NoProcess:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def submit(self, job, *, code) -> None:
            seen["jobs"].append(job)
            raise _Stopped

    monkeypatch.setattr(Recording, "_reserve_run", reserve_after_reading_the_number)
    monkeypatch.setattr(api_recording, "LocalExecutor", NoProcess)
    return seen


def _detect(study, compute, prompt=None) -> None:
    recording = study.get_recording("recording_001")
    recording.run_detection(
        _StandInDetector.model_id, _prompt() if prompt is None else prompt, compute
    )


def test_a_launch_asked_for_any_free_gpu_raises_the_number_first(study, launched):
    """``FEATURE_CASES``' case for ``compute_field``: the number is 2 before the launch's
    run record exists, and the job it then writes is one that holds the feature."""
    with pytest.raises(_Stopped):
        _detect(study, ANY_FREE_GPU)
    assert launched["numbers"] == [2]
    (job,) = launched["jobs"]
    assert job.compute == ANY_FREE_GPU
    assert stored_features.job_features(job_to_dict(job)) == {"compute_field"}
    assert _number(study.dir) == 2


@pytest.mark.parametrize(
    "compute",
    [
        ComputeTarget.cpu(),
        ComputeTarget("cuda", [0], None, None),
        ComputeTarget("cuda", [0, 1], None, None),
        ComputeTarget("cuda", None, None, None),
    ],
    ids=["cpu", "gpu 0", "gpus 0 and 1", "the old null"],
)
def test_the_same_launch_on_the_cpu_or_named_gpus_stays_at_1(study, launched, compute):
    with pytest.raises(_Stopped):
        _detect(study, compute)
    assert launched["numbers"] == [1]
    (job,) = launched["jobs"]
    assert stored_features.job_features(job_to_dict(job)) == set()
    assert _number(study.dir) == 1


def test_a_launch_its_check_refuses_raises_nothing(study, launched):
    """Asked for any free GPU, and refused for its prompt: the number is raised after
    the launch's full check, so a refused launch leaves the experiment as it was."""
    before = (study.dir / "config.yaml").read_bytes()
    with pytest.raises(ValueError, match="requires at least one prompt target"):
        _detect(study, ANY_FREE_GPU, prompt=Prompt(targets=[]))
    assert launched == {"numbers": [], "jobs": []}
    assert (study.dir / "config.yaml").read_bytes() == before
    assert _number(study.dir) == 1


def test_a_launch_refused_its_copy_raises_nothing(study, launched, monkeypatch):
    """The number is raised inside the launch's copy block, never above it: a launch
    that cannot have its copy of the code has written nothing in the experiment."""

    @contextlib.contextmanager
    def no_copy(progress=None):
        raise CodeCopyError("Could not copy Detail's code for this run")
        yield

    monkeypatch.setattr(code_copies, "for_launch", no_copy)
    with pytest.raises(CodeCopyError):
        _detect(study, ANY_FREE_GPU)
    assert launched == {"numbers": [], "jobs": []}
    assert _number(study.dir) == 1


def _config(compute) -> dict:
    return {
        "model_id": _StandInDetector.model_id,
        "prompt": _prompt(),
        "compute": compute,
        "conf_threshold": 0.5,
    }


@pytest.fixture
def no_coordinator(monkeypatch) -> list:
    """The coordinator's start, stood in: the run folders a launch asked one for."""
    asked = []

    def stop(run_dir, *args, **kwargs):
        asked.append(run_dir)
        raise _Stopped

    monkeypatch.setattr(api_experiment, "spawn_coordinator", stop)
    return asked


def _drive(study, run_id: str) -> None:
    """What the run's coordinator does with the stored record, in this process."""
    record = runs_store.read_run(study.dir, run_id)
    api_experiment.RunOrchestrator(
        study,
        run_id,
        record["module_id"],
        record["recording_ids"],
        record["config"],
        lambda progress: None,
        record.get("created_at", ""),
        per_recording=record.get("per_recording") or {},
    ).run()


def test_a_processing_run_asked_for_any_free_gpu_raises_the_number(
    study, launched, no_coordinator
):
    """The launch of a run over recordings stores the choice in ``run.yaml``. Its
    coordinator then launches each recording with the number already raised: that call
    writes nothing, and the file check finds the feature in an experiment at 2."""
    with pytest.raises(_Stopped):
        study.run_processing("detection", ["recording_001"], _config(ANY_FREE_GPU))
    (run_dir,) = no_coordinator
    stored = runs_store.read_run(study.dir, run_dir.name)["config"]
    assert stored["compute"] == ANY_FREE_GPU.to_dict()
    assert _number(study.dir) == 2

    config_before = (study.dir / "config.yaml").read_bytes()
    _drive(study, run_dir.name)
    assert launched["numbers"] == [2]
    assert [job.compute for job in launched["jobs"]] == [ANY_FREE_GPU]
    assert (study.dir / "config.yaml").read_bytes() == config_before

    report = file_check.check_experiment_files(study.dir)
    assert report.features == ("compute_field",) and report.feature_problems == ()


def _stored_run(study, compute: dict, run_id: str = "run_001") -> str:
    """A failed processing run as its record was stored, with ``compute`` as its
    config's compute block."""
    runs_store.write_run(
        study.dir,
        run_id,
        {
            "id": run_id,
            "module_id": "detection",
            "recording_ids": ["recording_001"],
            "config": {
                "model_id": _StandInDetector.model_id,
                "prompt": _prompt().to_dict(),
                "compute": dict(compute),
                "conf_threshold": 0.5,
            },
            "per_recording": {"recording_001": {"run_id": None, "status": "failed"}},
            "status": "failed",
            "created_at": "2026-01-01T00:00:00Z",
        },
    )
    return run_id


def test_a_retry_of_a_run_stored_with_a_null_gpu_builds_jobs_for_gpu_0(
    study, launched, no_coordinator
):
    """**The guard that ``device_indices: null`` keeps its meaning.** Every cuda run
    stored before #283 that named no GPU holds ``null``, and it ran on GPU 0. "Any free
    GPU" is its own key so that a retry of such a run, or a script built from its stored
    config, still means GPU 0: read as any free GPU it would take another card, raise
    the experiment's number and lock older copies out, for a run nobody changed."""
    run_id = _stored_run(study, OLD_NULL)
    with pytest.raises(_Stopped):
        study.retry_run(run_id)
    assert runs_store.read_run(study.dir, run_id)["config"]["compute"] == OLD_NULL
    _drive(study, run_id)
    (job,) = launched["jobs"]
    assert job.compute == ComputeTarget("cuda", None, None, None)
    assert job.compute.any_free_gpu is False
    assert job_to_dict(job)["compute"] == OLD_NULL
    assert launched["numbers"] == [1]
    assert _number(study.dir) == 1


def test_a_retry_of_a_run_stored_with_any_free_gpu_raises_the_number(
    study, no_coordinator
):
    """A run folder that holds the feature in an experiment still at 1 (copied in from
    another experiment, say): the retry checks the stored config again and raises the
    number before it rewrites the record."""
    run_id = _stored_run(study, ANY_FREE_GPU.to_dict())
    with pytest.raises(_Stopped):
        study.retry_run(run_id)
    assert _number(study.dir) == 2


@pytest.fixture
def no_preview(study, monkeypatch) -> list:
    """The prompt preview's own work, stood in: the experiment's number each time a
    preview got as far as running, which is before it writes ``test.json``."""
    numbers = []

    def run(recording_dir, job, **options):
        numbers.append(_number(study.dir))
        return []

    monkeypatch.setattr(api_recording._prompt_test_pipeline, "run_prompt_test", run)
    return numbers


def _preview(study, compute, **options) -> None:
    study.get_recording("recording_001").run_prompt_test(
        _StandInDetector.model_id, [_prompt()], 2, compute, **options
    )


def test_a_saved_prompt_preview_asked_for_any_free_gpu_raises_the_number(
    study, no_preview
):
    """A preview saved with ``save_as`` stores its compute in ``test.json``. One that is
    not saved stores nothing, and one on the CPU stores no feature."""
    _preview(study, ANY_FREE_GPU)
    _preview(study, ComputeTarget.cpu(), save_as="on_the_cpu")
    # Refused by the pipeline (``save_as`` with ``on_result``), which writes nothing.
    _preview(study, ANY_FREE_GPU, save_as="both", on_result=lambda result: None)
    assert no_preview == [1, 1, 1]
    _preview(study, ANY_FREE_GPU, save_as="any_free")
    assert no_preview == [1, 1, 1, 2]
