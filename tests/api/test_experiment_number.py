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
import dataclasses
import json
import multiprocessing
import pathlib

import numpy as np
import pydantic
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
from detail.core.dataclasses import LabelingClass
from detail.core.dataclasses import Prompt
from detail.core.dataclasses import PromptTarget
from detail.core.dataclasses import TextCue
from detail.core.dataclasses import job_to_dict
from detail.core.errors import CodeCopyError
from detail.core.errors import NewerFormatError
from detail.core.errors import QueueNotAnsweringError
from detail.core.protocols import DetectionModel
from detail.core.registries import TRAINERS
from detail.core.registries import register_model
from detail.executor import local
from detail.executor.runners import PROCESSING_MODULES
from detail.executor.runners import ProcessingModule
from detail.storage import code_copies
from detail.storage import distill_runs as distill_store
from detail.storage import experiment as experiment_store
from detail.storage import records
from detail.storage import runs as runs_store
from tests import lock_stand_in
from tests import queue_stand_in
from tests.experiments import add_video_parts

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


# --- what require_features reads, and what it refuses ----------------------------------- #
# **The class: a body passed through unread.** A value the call did not know how to read
# was skipped without a word, so a launch could hand it its job in a shape of its own and
# store a feature in an experiment still at 1, with nothing wrong at the line that did it.
# Every kind of body is now read or refused.


class _SettingsModel(pydantic.BaseModel):
    """A config model that holds a compute block, as a stage's settings could."""

    n_frames: int = 4
    compute: dict | None = None


@dataclasses.dataclass
class _NoToDict:
    """A typed value the call cannot read: it has no ``to_dict``."""

    compute: ComputeTarget


@pytest.mark.parametrize(
    "body",
    [
        None,
        {},
        {"model_id": "sam3", "n_frames": 4, "ratio": 0.5, "resume": False},
        [],
        ({"compute": OLD_NULL}, None, "text"),
        "sam3",
        7,
        0.25,
        True,
        np.int64(3),  # a number a check computed
        pathlib.Path("exports") / "week_1",
        ComputeTarget("cuda", [0, 1], None, None),
        _SettingsModel(),
        _SettingsModel(compute=dict(OLD_NULL)),
        {"labeling": _SettingsModel(), "where": pathlib.PurePosixPath("a/b")},
    ],
    ids=[
        "None",
        "an empty mapping",
        "a mapping of plain values",
        "an empty list",
        "a tuple of bodies",
        "text",
        "a whole number",
        "a fraction",
        "true",
        "a numpy number",
        "a path",
        "a typed value",
        "a config model",
        "a config model with the old null",
        "a model and a path in a mapping",
    ],
)
def test_every_kind_of_body_is_read_and_one_without_the_feature_raises_nothing(
    experiment_dir, body
):
    before = lock_stand_in.tree_bytes(experiment_dir)
    experiment_store.require_features(experiment_dir, body)
    assert _number(experiment_dir) == 1
    assert lock_stand_in.tree_bytes(experiment_dir) == before


@pytest.mark.parametrize(
    "body",
    [
        [{"compute": ANY_FREE_GPU}],
        ({"model_id": "sam3"}, ANY_FREE_GPU),
        [[{"stage": {"compute": ANY_FREE_GPU.to_dict()}}]],
        _SettingsModel(compute=ANY_FREE_GPU.to_dict()),
        {"labeling": _SettingsModel(compute=ANY_FREE_GPU.to_dict())},
        [_SettingsModel(compute=ANY_FREE_GPU.to_dict())],
    ],
    ids=[
        "a list of bodies",
        "a tuple of bodies",
        "a list in a list",
        "a config model",
        "a config model in a mapping",
        "a config model in a list",
    ],
)
def test_a_feature_is_found_in_a_list_of_bodies_and_in_a_config_model(
    experiment_dir, body
):
    """A list or tuple handed over as one body was skipped whole, and a config model was
    passed through unread: both held a compute block nobody looked at."""
    experiment_store.require_features(experiment_dir, body)
    assert _number(experiment_dir) == 2


def _cannot_read(name: str) -> str:
    return (
        f"require_features cannot read a body of type {name}; pass what the launch "
        "will write"
    )


@pytest.mark.parametrize(
    "body,name",
    [
        (_NoToDict(ANY_FREE_GPU), "_NoToDict"),
        (object(), "object"),
        ({ANY_FREE_GPU.backend}, "set"),
        (b"compute", "bytes"),
        ({"config": {"compute": _NoToDict(ANY_FREE_GPU)}}, "_NoToDict"),
        ([{"stages": (_NoToDict(ANY_FREE_GPU),)}], "_NoToDict"),
        (_SettingsModel(compute={"held": {1, 2}}), "set"),
    ],
    ids=[
        "a typed value with no to_dict",
        "an object",
        "a set",
        "bytes",
        "inside a mapping",
        "inside a list",
        "inside a config model",
    ],
)
def test_a_body_it_cannot_read_is_refused_and_nothing_is_raised(
    experiment_dir, body, name
):
    """Refused by its type's name, at any depth, and before anything is raised: another
    body of the same call holds the feature, and the experiment stays at 1."""
    before = lock_stand_in.tree_bytes(experiment_dir)
    with pytest.raises(TypeError) as refused:
        experiment_store.require_features(experiment_dir, ANY_FREE_GPU, body)
    assert str(refused.value) == _cannot_read(name)
    assert _number(experiment_dir) == 1
    assert lock_stand_in.tree_bytes(experiment_dir) == before


# --------------------------------------------------------------------------- #
# compute_field: a launch asked for any free GPU raises the number (#283)
# --------------------------------------------------------------------------- #
_GIB = 2**30


class _Stopped(QueueNotAnsweringError):
    """Raised by a stand-in where a launch would start its process.

    As the error of an ``add`` that was made and has no answer yet, after which a
    launch keeps its record: these tests read that record. Any other error from the
    add says that nothing was added, and the launch takes its record back."""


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
    stood in where ``resolve_compute`` reads it. The check of listed GPU numbers reads the
    reading, never PyTorch.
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


@pytest.fixture
def study(experiment_dir, recording_dir, two_gpus):
    """An experiment at 1 with one recording that has a video part, and a detector that
    runs on the CPU or a GPU. The video is never decoded: no process starts."""
    (recording_dir / "video" / "part_001.mp4").write_bytes(b"never decoded")
    register_model(_StandInDetector.model_id)(_StandInDetector)
    return Experiment(experiment_dir)


@pytest.fixture
def added(monkeypatch) -> dict:
    """The add to the job queue, stood in: a launch stops there, so its record is
    written and no scheduler starts. ``run_dirs``: the run folders launches asked to
    add. ``entries``: the queue entries they built."""
    seen = {"run_dirs": [], "entries": []}

    def stop(run_dir, entry, *, code):
        seen["run_dirs"].append(run_dir)
        seen["entries"].append(dict(entry))
        raise _Stopped

    monkeypatch.setattr(local, "add_run", stop)
    monkeypatch.setattr(api_experiment, "SCHEDULER_TICK_S", 0.01)
    return seen


@pytest.fixture
def launched(study, added, monkeypatch) -> dict:
    """Follows a one-recording run and starts nothing.

    The launch stops at its add to the queue (``added``). ``copies``: the experiment's
    number each time a launch took its copy of the code. ``records``: the number each
    time a launch wrote its run's record, read before the record was written.

    What the run's coordinator then does with the recording is ``_drive``.
    ``numbers``: the experiment's number each time it reserved the recording's own run.
    ``jobs``: the jobs it handed its executor, which is stood in and stops it there.
    """
    seen = {"copies": [], "records": [], "numbers": [], "jobs": []}
    reserve = Recording._reserve_run
    for_launch = code_copies.for_launch
    write_run = runs_store.write_run

    def reserve_after_reading_the_number(self, key, prefix, make_record):
        seen["numbers"].append(_number(study.dir))
        return reserve(self, key, prefix, make_record)

    @contextlib.contextmanager
    def copy_after_reading_the_number(progress=None):
        with for_launch(progress) as code:
            seen["copies"].append(_number(study.dir))
            yield code

    def write_after_reading_the_number(experiment_dir, run_id, record):
        if not seen["jobs"] and not seen["numbers"]:  # the launch's own write
            seen["records"].append(_number(study.dir))
        return write_run(experiment_dir, run_id, record)

    class NoProcess:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def start(self, job, grant, *, code) -> None:
            seen["jobs"].append(job)
            raise _Stopped

    monkeypatch.setattr(Recording, "_reserve_run", reserve_after_reading_the_number)
    monkeypatch.setattr(code_copies, "for_launch", copy_after_reading_the_number)
    monkeypatch.setattr(runs_store, "write_run", write_after_reading_the_number)
    monkeypatch.setattr(api_recording, "LocalExecutor", NoProcess)
    return seen


def _nothing_followed(launched: dict) -> bool:
    return not any(launched.values())


def _detect(study, compute, prompt=None) -> None:
    recording = study.get_recording("recording_001")
    recording.run_detection(
        _StandInDetector.model_id, _prompt() if prompt is None else prompt, compute
    )


def test_a_launch_asked_for_any_free_gpu_raises_the_number_first(study, launched):
    """``FEATURE_CASES``' case for ``compute_field``: the number is raised after the
    launch has its copy of the code and before its run record exists, and the job the
    run's coordinator then writes is one that holds the feature."""
    with pytest.raises(_Stopped):
        _detect(study, ANY_FREE_GPU)
    # Still 1 when the copy was taken: a launch refused its copy raises nothing. And 2
    # before the record: no file holds the feature in an experiment at 1.
    assert launched["copies"] == [1]
    assert launched["records"] == [2]
    _drive(study, "run_001")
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
    assert (launched["copies"], launched["records"]) == ([1], [1])
    _drive(study, "run_001")
    assert launched["numbers"] == [1]
    (job,) = launched["jobs"]
    assert stored_features.job_features(job_to_dict(job)) == set()
    assert _number(study.dir) == 1


def test_a_launch_with_nothing_chosen_writes_any_free_gpu_and_raises_the_number_first(
    study, launched, added
):
    """**The default is any free GPU from #285 on**, so the first GPU run an experiment
    makes with nothing chosen holds the feature. No compute is named here. The
    recording's check fills in the default, and the launch raises the number from that
    checked config: after it has its copy of the code, and before its record exists.
    The job the run's coordinator then writes says ``any_free_gpu: true``, in an
    experiment already at 2, and the queue is told the run may have any GPU."""
    with pytest.raises(_Stopped):
        _detect(study, None)
    assert launched["copies"] == [1]
    assert launched["records"] == [2]
    (entry,) = added["entries"]
    assert entry["steps"][0]["allowed_gpus"] == "any"
    # The run's own record names no compute: only the recording's checked config does.
    assert runs_store.read_run(study.dir, "run_001")["config"]["compute"] is None
    _drive(study, "run_001")
    assert launched["numbers"] == [2]
    (job,) = launched["jobs"]
    assert job.compute == ANY_FREE_GPU
    assert job_to_dict(job)["compute"]["any_free_gpu"] is True
    assert stored_features.job_features(job_to_dict(job)) == {"compute_field"}
    assert _number(study.dir) == 2


def test_the_same_launch_where_pytorch_sees_no_gpu_runs_on_the_cpu_and_stays_at_1(
    study, launched, added, monkeypatch
):
    """The default is the fastest backend the computer has, and any free GPU only on
    cuda: with no NVIDIA GPU the run is on the CPU, holds no feature, and an experiment
    used only there stays one an older Detail opens."""
    monkeypatch.setattr(core_utils, "cuda_available", lambda: False)
    with pytest.raises(_Stopped):
        _detect(study, None)
    assert (launched["copies"], launched["records"]) == ([1], [1])
    (entry,) = added["entries"]
    assert entry["steps"][0]["allowed_gpus"] == []
    _drive(study, "run_001")
    (job,) = launched["jobs"]
    assert job.compute == ComputeTarget.cpu()
    assert stored_features.job_features(job_to_dict(job)) == set()
    assert _number(study.dir) == 1


def test_a_launch_its_check_refuses_raises_nothing(study, launched):
    """Asked for any free GPU, and refused for its prompt: the number is raised after
    the launch's full check, so a refused launch leaves the experiment as it was."""
    before = (study.dir / "config.yaml").read_bytes()
    with pytest.raises(ValueError, match="requires at least one prompt target"):
        _detect(study, ANY_FREE_GPU, prompt=Prompt(targets=[]))
    assert _nothing_followed(launched)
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
    assert _nothing_followed(launched)
    assert _number(study.dir) == 1


def _config(compute) -> dict:
    return {
        "model_id": _StandInDetector.model_id,
        "prompt": _prompt(),
        "compute": compute,
        "conf_threshold": 0.5,
    }


@pytest.fixture
def no_coordinator(added) -> list:
    """No coordinator is ever started: a launch stops at its add to the queue
    (``added``). The run folders launches asked to add."""
    return added["run_dirs"]


def _launch_over_the_recording(study, module_id: str, config: dict) -> None:
    """A launch over the study's one recording, which stops at its add to the queue
    (``no_coordinator``): the record is written and no process starts. The one
    place this file calls the launch, so none of its tests is a real run."""
    with pytest.raises(_Stopped):
        study.run_processing(module_id, ["recording_001"], config)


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
        # No scheduler: each recording is given its piece in turn.
        queue=queue_stand_in.GivesInTurn(*record["recording_ids"]),
    ).run()


def test_a_processing_run_asked_for_any_free_gpu_raises_the_number(
    study, launched, no_coordinator
):
    """The launch of a run over recordings stores the choice in ``run.yaml``. Its
    coordinator then launches each recording with the number already raised: that call
    writes nothing, and the file check finds the feature in an experiment at 2."""
    _launch_over_the_recording(study, "detection", _config(ANY_FREE_GPU))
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
    study, launched, no_coordinator, added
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
    # The queue is told the same: the retry's step may use GPU 0 and no other.
    (entry,) = added["entries"]
    assert entry["steps"][0]["allowed_gpus"] == [0]
    assert entry["record_before"]["status"] == "failed"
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


# --- a default the launch's own check fills in (#283) ------------------------------------ #
# **The class: the number raised from what the caller gave, not from what is stored.** A
# launch over recordings stores the shared config, and each recording's check fills in
# what was left out: its compute, for one. Handed the shared config, ``require_features``
# never saw that compute, so once a check fills in "any free GPU" (the default from #285
# on) the run's jobs would hold the feature in an experiment still at 1. So each launch
# passes what it will store after every default is filled in. "Any free GPU" is the
# default from #285 on (``core.utils.default_compute``): the distill launches below resolve
# the real one, and a stand-in module's check fills it in for the launches over
# recordings, so those do not depend on a real stage.


@dataclasses.dataclass
class _FilledInJob:
    job_id: str
    recording_id: str
    compute: ComputeTarget

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "recording_id": self.recording_id,
            "compute": self.compute.to_dict(),
        }


class _FillsInAnyFreeGpu(ProcessingModule):
    """A stage whose check fills in the compute a config left out, as every model-backed
    stage's does (``resolve_compute``), here with "any free GPU": the default #285 gives.
    Never run: every launch here stops where its process would start."""

    module_id = "fills_in_any_free_gpu"
    id_prefix = "fill"
    runs_key = "fills_in_runs"
    upstream = "video"
    job_class = _FilledInJob
    progress_counts_frames = False
    resumes = False

    def validate(self, recording_dir, recording_data, config):
        if config.get("compute") is None:
            config["compute"] = ANY_FREE_GPU
        return config

    def build_job(self, recording_id, run_id, config):
        return _FilledInJob(run_id, recording_id, config["compute"])

    def runner(self, job, run_dir, progress_cb, stop_event):
        raise AssertionError("a launch test ran the stage")

    def run_dir_for(self, experiment_root, job):
        raise AssertionError("a launch test asked for a run folder")

    def output_path(self, run_id):
        return f"fills_in/{run_id}/"


@pytest.fixture
def filling_module(study, monkeypatch) -> str:
    """The stand-in stage, registered for this test alone."""
    module = _FillsInAnyFreeGpu()
    monkeypatch.setitem(PROCESSING_MODULES, module.module_id, module)
    return module.module_id


@pytest.fixture
def run_records(study, monkeypatch) -> list:
    """The experiment's number each time a launch wrote a processing run's record, read
    before the record was written."""
    numbers = []
    write_run = runs_store.write_run

    def write_after_reading_the_number(experiment_dir, run_id, record):
        numbers.append(_number(study.dir))
        return write_run(experiment_dir, run_id, record)

    monkeypatch.setattr(runs_store, "write_run", write_after_reading_the_number)
    return numbers


def test_a_default_a_recordings_check_fills_in_raises_the_number_at_the_launch(
    study, filling_module, run_records, no_coordinator
):
    """The config names no compute, the record stores none, and the recording's check
    fills in "any free GPU". The number is 2 before the run's record exists: raised from
    the recording's checked config, the only place the choice is."""
    _launch_over_the_recording(study, filling_module, {})
    assert run_records[0] == 2
    (run_dir,) = no_coordinator
    stored = runs_store.read_run(study.dir, run_dir.name)["config"]
    assert "compute" not in stored  # the record alone would have raised nothing
    assert _number(study.dir) == 2


def test_the_same_launch_with_a_compute_named_stays_at_1(
    study, filling_module, run_records, no_coordinator
):
    """The check fills in only what was left out: a launch that names the CPU, or GPU
    numbers, holds no feature in any recording's checked config."""
    for compute in (ComputeTarget.cpu(), ComputeTarget("cuda", [0, 1], None, None)):
        _launch_over_the_recording(study, filling_module, {"compute": compute})
    assert set(run_records) == {1} and _number(study.dir) == 1


def test_a_retry_whose_check_fills_in_a_default_raises_the_number_first(
    study, filling_module, run_records, no_coordinator
):
    """The stored config of a run started with nothing chosen holds no compute. The
    retry checks each pending recording again, and that check fills the default in."""
    runs_store.write_run(
        study.dir,
        "run_001",
        {
            "id": "run_001",
            "module_id": filling_module,
            "recording_ids": ["recording_001"],
            "config": {},
            "per_recording": {"recording_001": {"run_id": None, "status": "failed"}},
            "status": "failed",
            "created_at": "2026-01-01T00:00:00Z",
        },
    )
    assert run_records == [1] and _number(study.dir) == 1  # the record, as stored
    with pytest.raises(_Stopped):
        study.retry_run("run_001")
    assert run_records[1] == 2  # before the retry rewrote the record
    assert "compute" not in runs_store.read_run(study.dir, "run_001")["config"]


class _StandInTrainer:
    """A trainer that runs on the CPU or an NVIDIA GPU. Never run."""

    supported_backends = ["cpu", "cuda"]

    def is_ready(self) -> bool:
        return True

    def validate_hyperparams(self, hyperparams: dict) -> dict:
        return dict(hyperparams)


@pytest.fixture
def distill_records(study, recording_dir, monkeypatch) -> list:
    """A study whose recording has frames to label and a trainer to train with, and the
    experiment's number each time a launch wrote a distill run's record, read before the
    record was written. The first is the launch's own write, the one that makes the
    record; a launch stopped where its coordinator would start writes it again, as
    failed."""
    add_video_parts(recording_dir, [8])
    monkeypatch.setitem(TRAINERS, "stand_in_trainer", _StandInTrainer)
    numbers = []
    write_run = distill_store.write_run

    def write_after_reading_the_number(experiment_dir, run_id, record):
        numbers.append(_number(study.dir))
        return write_run(experiment_dir, run_id, record)

    monkeypatch.setattr(distill_store, "write_run", write_after_reading_the_number)
    return numbers


def _distill(study, **compute) -> None:
    study.distill(
        "fast",
        classes=[LabelingClass(0, "mouse", "a mouse")],
        n_frames=2,
        source_recording_ids=["recording_001"],
        label_model_id=_StandInDetector.model_id,
        trainer_id="stand_in_trainer",
        **compute,
    )


def test_a_distill_left_to_the_default_of_any_free_gpu_raises_the_number_first(
    study, distill_records, no_coordinator
):
    """Neither stage's compute is named. The launch resolves both, and passes them as
    resolved, never the ``None`` the caller gave: the default is "any free GPU", so the
    number is 2 before the run's record exists, and the record holds the choice for both
    stages."""
    with pytest.raises(_Stopped):
        _distill(study)
    assert distill_records[0] == 2
    (run_dir,) = no_coordinator
    stored = distill_store.read_run(study.dir, run_dir.name)["config"]
    assert stored["label_compute"] == ANY_FREE_GPU.to_dict()
    assert stored["train_compute"] == ANY_FREE_GPU.to_dict()
    assert _number(study.dir) == 2


@pytest.mark.parametrize("left_out", ["label_compute", "train_compute"])
def test_one_distill_stage_left_to_the_default_is_enough(
    study, distill_records, no_coordinator, left_out
):
    named = {"label_compute": ComputeTarget.cpu(), "train_compute": ComputeTarget.cpu()}
    del named[left_out]
    with pytest.raises(_Stopped):
        _distill(study, **named)
    assert distill_records[0] == 2


def test_a_distill_left_to_the_default_where_pytorch_sees_no_gpu_stays_at_1(
    study, distill_records, no_coordinator, monkeypatch
):
    """The default is any free GPU only on cuda. On a computer with no NVIDIA GPU both
    stages resolve to the CPU, which holds no feature: nothing is raised."""
    monkeypatch.setattr(core_utils, "cuda_available", lambda: False)
    with pytest.raises(_Stopped):
        _distill(study)
    assert set(distill_records) == {1}
    (run_dir,) = no_coordinator
    stored = distill_store.read_run(study.dir, run_dir.name)["config"]
    assert stored["label_compute"] == ComputeTarget.cpu().to_dict()
    assert stored["train_compute"] == ComputeTarget.cpu().to_dict()
    assert _number(study.dir) == 1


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
