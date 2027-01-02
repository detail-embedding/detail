"""Every launch adds its run to the job queue, in one order, and starts nothing
(``DESIGN_PLAN.md`` §6 *Adding work*).

**The class: a launch that does one step of the order in the wrong place.** Each launch
method places the steps by hand: the lock, the update check, its full check, the copy
of the code, the experiment's number, the record written ``pending``, the ``add``. A
step moved breaks nothing a test of the run's outcome would see. A record written
before the copy is left behind by a launch the copy refuses. A number raised before the
copy stays raised for a run that was never added. A record written ``running``, or an
``add`` that is skipped, is a run the queue never starts. So the order is read from
every launch method's source, and followed through the launches that a stand-in can
take past their full check.

Three kinds of test:

- **the order, in the source**, over the lock's table of launch methods (``LAUNCHES``),
  less ``run_comparison``, with a planted launch for each way to get it wrong;
- **the order, at run time**, with a seam on each step, over the launches a stand-in
  takes past its check; with what each one adds (the entry's kind and label, the record
  ``pending``, what a run queued again says it replaced);
- **what happens around the add**, through real requests: the reference and the
  environment file, a refused ``add``, a scheduler that does not answer, a run queued
  again that reconcile leaves alone, and a single job started by a real scheduler with
  the runner module its launch named.

**What a launch says its step reads** (the step's ``inputs``) is what keeps a delete
from taking something away from under work that waits (``tests/api/test_queue_deletes.py``
is the delete's side). A launch that leaves a thing out breaks nothing until someone
deletes that thing while the run waits, and then the run fails when it starts. So every
launch's list is checked here, each against a config that names everything the launch
can read.

That a launch writes nothing when a second computer has the experiment, or when the
code changed since the process started, is held for every launch method by
``tests/api/test_experiment_open_lock.py`` and ``tests/api/test_launch_after_update.py``.
"""

from __future__ import annotations

import ast
import contextlib
import json
import subprocess
import textwrap
import types
from pathlib import Path

import pytest
import yaml

from detail.api import experiment as api_experiment
from detail.api import exporters
from detail.api import keypoint_distill
from detail.api.experiment import Experiment
from detail.api.queue import Queue
from detail.api.recording import Recording
from detail.configs.labeling import LabelingConfig
from detail.core import atomic
from detail.core import child_python
from detail.core import codefiles
from detail.core.dataclasses import ComputeTarget
from detail.core.dataclasses import JobStatus
from detail.core.dataclasses import LabelingClass
from detail.core.dataclasses import TrainingJob
from detail.core.errors import QueueNotAnsweringError
from detail.core.errors import ItemInUseError
from detail.core.errors import QueueRefusedError
from detail.executor import local
from detail.executor import rundir
from detail.executor.runners import ANALYSIS_MODULES
from detail.executor.runners import AnalysisModule
from detail.executor.runners import import_runner_modules
from detail.executor.runners import PROCESSING_MODULES
from detail.executor.runners import ProcessingModule
from detail.storage import analysis_runs as analysis_store
from detail.storage import code_copies
from detail.storage import datasets as datasets_store
from detail.storage import distill_runs as distill_store
from detail.storage import experiment as experiment_store
from detail.storage import experiment_lock
from detail.storage import export_runs as export_runs_store
from detail.storage import models as models_store
from detail.storage import queue_store
from detail.storage import run_facts
from detail.storage import runs as runs_store
from tests import code_stand_in
from tests import queue_stand_in
from tests.api.test_distill import _pass_validation
from tests.api.test_experiment_open_lock import LAUNCHES
from tests.executor.test_coordinator_queue import _paused
from tests.executor.test_coordinator_queue import _resumed
from tests.executor.test_coordinator_queue import scene  # noqa: F401 — the fixture

_REPO = Path(__file__).resolve().parents[2]
#: Every launch that adds a run to the queue.
QUEUED = [launch for launch in LAUNCHES if launch[1] != "run_comparison"]
_SOURCES = {
    "Experiment": "detail/api/experiment.py",
    "Recording": "detail/api/recording.py",
}
#: The launches that are a thin call of a function in another module.
_DELEGATED = {
    "keypoint_dataset": "detail/api/keypoint_distill.py",
    "distill_keypoints": "detail/api/keypoint_distill.py",
}
#: What adds a run to the queue: a run that has a coordinator, a single job, a distill.
_ADDS = {"add_run", "_queue_job", "_add_distill"}
#: Calls that write a run's record.
_RECORD_WORDS = ("write_", "_reserve_", "set_model_status")


# --------------------------------------------------------------------------- #
# the order, in the source
# --------------------------------------------------------------------------- #
def _called(call: ast.Call) -> str:
    target = call.func
    return (
        target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", "")
    )


def _calls_in(nodes) -> list[str]:
    """The name of every call under ``nodes``, in the order of the source."""
    found = [
        (call.lineno, call.col_offset, _called(call))
        for node in nodes
        for call in ast.walk(node)
        if isinstance(call, ast.Call)
    ]
    return [name for _line, _column, name in sorted(found)]


def order_problems(function: ast.FunctionDef) -> list[str]:
    """What is wrong with the order of a launch method's steps, read from its source.

    Right is: its first call asks for the experiment lock and its second makes the
    update check; a ``with code_copies.for_launch(...)`` block follows, whose first
    statement raises the experiment's number; inside the block a record is written
    before the run is added; the add is in the block, and nothing after the block
    writes or adds.
    """
    calls = _calls_in(function.body)
    problems = []
    if calls[:1] != ["require_experiment_lock"]:
        problems.append("does not ask for the lock first")
    if calls[1:2] != ["require_unchanged"]:
        problems.append("does not make the update check second")
    blocks = [
        statement
        for statement in function.body
        if isinstance(statement, ast.With)
        and any(
            isinstance(item.context_expr, ast.Call)
            and _called(item.context_expr) == "for_launch"
            for item in statement.items
        )
    ]
    if len(blocks) != 1:
        return [*problems, "takes no copy, or more than one"]
    block = blocks[0]
    inside = _calls_in(block.body)
    if inside[:1] != ["require_features"]:
        problems.append("does not raise the number first inside its copy")
    adds = [index for index, name in enumerate(inside) if name in _ADDS]
    if not adds:
        problems.append("does not add the run inside its copy")
    else:
        written = [
            index
            for index, name in enumerate(inside)
            if any(word in name for word in _RECORD_WORDS)
        ]
        if not written or min(written) > adds[0]:
            problems.append("adds the run before it writes the record")
    after = function.body[function.body.index(block) + 1 :]
    late = [
        name
        for name in _calls_in(after)
        if name in _ADDS or any(word in name for word in _RECORD_WORDS)
    ]
    if late:
        problems.append(f"writes or adds after its copy: {late}")
    return problems


def _function(source: str, name: str, owner: str | None) -> ast.FunctionDef:
    tree = ast.parse(source)
    scope = tree.body
    if owner is not None:
        (scope,) = [
            node.body
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == owner
        ]
    (function,) = [
        node
        for node in scope
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    return function


@pytest.mark.parametrize("owner,name", QUEUED, ids=[f"{o}.{n}" for o, n in QUEUED])
def test_every_launch_method_keeps_the_order_in_its_source(owner, name):
    if name in _DELEGATED:
        source = (_REPO / _DELEGATED[name]).read_text(encoding="utf-8-sig")
        function = _function(source, name, None)
    else:
        source = (_REPO / _SOURCES[owner]).read_text(encoding="utf-8-sig")
        function = _function(source, name, owner)
    if (owner, name) == ("Recording", "run"):
        # One recording's run is `Experiment.run_processing` over that recording, and
        # nothing else: it places no step of its own.
        assert sorted(_calls_in(function.body)) == [
            "Experiment",
            "RecordingRun",
            "run_processing",
        ]
        return
    assert order_problems(function) == []


_RIGHT = """
def launch(self, config):
    experiment_lock.require_experiment_lock(self.dir)
    codefiles.require_unchanged()
    config = module.validate(self._dir, dict(config))
    with code_copies.for_launch() as code:
        experiment_store.require_features(self._dir, config)
        runs_store.write_run(self._dir, run_id, record)
        local.add_run(run_dir, entry, code=code)
    return self.attach_run(run_id)
"""


def _planted(old: str, new: str) -> ast.FunctionDef:
    assert old in _RIGHT
    return _function(textwrap.dedent(_RIGHT.replace(old, new)), "launch", None)


def test_the_order_scan_passes_a_launch_that_keeps_it():
    assert order_problems(_function(textwrap.dedent(_RIGHT), "launch", None)) == []


@pytest.mark.parametrize(
    "old, new, problem",
    [
        (
            "    experiment_lock.require_experiment_lock(self.dir)\n",
            "",
            "does not ask for the lock first",
        ),
        (
            "    codefiles.require_unchanged()\n    config = module.validate(self._dir, dict(config))\n",
            "    config = module.validate(self._dir, dict(config))\n    codefiles.require_unchanged()\n",
            "does not make the update check second",
        ),
        (
            "        experiment_store.require_features(self._dir, config)\n        runs_store.write_run(self._dir, run_id, record)\n",
            "        runs_store.write_run(self._dir, run_id, record)\n        experiment_store.require_features(self._dir, config)\n",
            "does not raise the number first inside its copy",
        ),
        (
            "        runs_store.write_run(self._dir, run_id, record)\n        local.add_run(run_dir, entry, code=code)\n",
            "        local.add_run(run_dir, entry, code=code)\n        runs_store.write_run(self._dir, run_id, record)\n",
            "adds the run before it writes the record",
        ),
        (
            "        local.add_run(run_dir, entry, code=code)\n",
            "        pid = spawn(run_dir, code=code)\n",
            "does not add the run inside its copy",
        ),
        (
            "    return self.attach_run(run_id)\n",
            "    runs_store.set_coordinator_pid(run_dir, pid)\n    local.add_run(run_dir, entry, code=code)\n",
            "writes or adds after its copy",
        ),
        (
            "    with code_copies.for_launch() as code:\n",
            "    if True:\n",
            "takes no copy",
        ),
    ],
)
def test_the_order_scan_would_catch_each_step_out_of_place(old, new, problem):
    problems = order_problems(_planted(old, new))
    assert any(problem in found for found in problems), problems


# --------------------------------------------------------------------------- #
# the order, at run time
# --------------------------------------------------------------------------- #
class _Followed:
    """What a launch did, in order: each step's seam writes its name down."""

    def __init__(self) -> None:
        self.steps: list[str] = []
        self.entries: list[dict] = []  # each run added through `add_run`
        self.specs: list[local.QueueEntrySpec] = []  # each single job added

    def first(self, step: str) -> int:
        assert step in self.steps, f"the launch never reached `{step}`: {self.steps}"
        return self.steps.index(step)

    def in_order(self) -> None:
        """The steps came in the order of the design text."""
        order = ["lock", "update check", "check", "copy", "number", "record", "add"]
        firsts = [self.first(step) for step in order]
        assert firsts == sorted(firsts), self.steps
        assert self.steps[0] == "lock"
        # Nothing was written in the experiment before the copy was taken.
        assert "record" not in self.steps[: self.first("copy")]
        assert "number" not in self.steps[: self.first("copy")]


@pytest.fixture
def followed(monkeypatch) -> _Followed:
    """A seam on each step of a launch but its full check, which is each launch's own:
    the lock, the update check, the copy, the experiment's number, the record, and the
    add, which is stood in, so that nothing is sent and no scheduler starts."""
    seen = _Followed()

    def noting(step: str, real):
        def call(*args, **kwargs):
            seen.steps.append(step)
            return real(*args, **kwargs)

        return call

    for_launch = code_copies.for_launch

    @contextlib.contextmanager
    def copy(progress=None):
        with for_launch(progress) as code:
            seen.steps.append("copy")
            yield code

    def add_run(run_dir, entry, *, code):
        seen.steps.append("add")
        seen.entries.append(dict(entry))
        return entry["id"]

    def submit(self, job, *, code, entry):
        seen.steps.append("add")
        seen.specs.append(entry)
        return job.job_id

    monkeypatch.setattr(
        experiment_lock,
        "require_experiment_lock",
        noting("lock", experiment_lock.require_experiment_lock),
    )
    monkeypatch.setattr(
        codefiles,
        "require_unchanged",
        noting("update check", codefiles.require_unchanged),
    )
    monkeypatch.setattr(code_copies, "for_launch", copy)
    monkeypatch.setattr(
        experiment_store,
        "require_features",
        noting("number", experiment_store.require_features),
    )
    for store, writer in (
        (runs_store, "write_run"),
        (distill_store, "write_run"),
        (datasets_store, "write_dataset_yaml"),
        (models_store, "write_model_yaml"),
        (models_store, "set_model_status"),
        (analysis_store, "write_analysis_yaml"),
        (export_runs_store, "write_export_yaml"),
    ):
        monkeypatch.setattr(store, writer, noting("record", getattr(store, writer)))
    monkeypatch.setattr(local, "add_run", add_run)
    monkeypatch.setattr(local.LocalExecutor, "submit", submit)
    return seen


class _Probe(ProcessingModule):
    """A stand-in stage whose check passes, and says it was made."""

    module_id = "launch_probe"
    id_prefix = "probe"
    runs_key = "detection_runs"
    upstream = None
    job_class = object
    progress_counts_frames = False
    resumes = False

    def __init__(self, steps: list[str]) -> None:
        self._steps = steps

    def validate(self, recording_dir, recording_data, config):
        self._steps.append("check")
        return config

    def build_job(self, recording_id, run_id, config):
        raise AssertionError("a launch builds no job: its run's coordinator does")

    def runner(self, job, run_dir, progress_cb, stop_event):
        raise AssertionError("no job runs here")

    def run_dir_for(self, experiment_root, job):
        raise AssertionError("no job runs here")

    def output_path(self, run_id):
        return f"launch_probe/{run_id}/"


class _AnalysisProbe(AnalysisModule):
    """A stand-in analysis whose check passes, and says it was made."""

    module_id = "analysis_probe"
    id_prefix = "an"
    requires: list[str] = []
    job_class = object
    phases = ("running",)
    progress_counts_frames = False

    def __init__(self, steps: list[str]) -> None:
        self._steps = steps

    def validate(self, experiment_dir, config):
        self._steps.append("check")
        return config

    def build_job(self, run_id, config):
        return _Job(run_id)

    def runner(self, job, run_dir, progress_cb, stop_event):
        raise AssertionError("no job runs here")

    def run_dir_for(self, experiment_root, job):
        return Path(experiment_root) / "analysis" / job.job_id

    def output_manifest(self, run_id, config):
        return []


class _Job:
    def __init__(self, job_id: str) -> None:
        self.job_id = job_id


@pytest.fixture
def experiment(tmp_path):
    made = Experiment.create("study", tmp_path)
    made.create_recording("recording_000")
    return made


def _failed_run_record(module_id: str) -> dict:
    """A run whose coordinator ended it: it has an error of its own beside its
    recording's (``coordinator._mark_terminal``)."""
    return {
        "id": "run_001",
        "module_id": module_id,
        "recording_ids": ["recording_000"],
        "config": {},
        "per_recording": {
            "recording_000": {
                "run_id": "probe_01",
                "status": "failed",
                "error": "it failed",
            }
        },
        "status": "failed",
        "error": "coordinator error: OSError: it stopped",
        "created_at": "2026-01-01T00:00:00Z",
    }


def _failed_run(experiment, module_id: str) -> None:
    runs_store.write_run(experiment.dir, "run_001", _failed_run_record(module_id))


def _training_job(model_id: str = "model_001") -> TrainingJob:
    return TrainingJob(
        job_id=model_id,
        model_id=model_id,
        dataset_id="dataset_001",
        trainer_id="trainer",
        base_model="base.pt",
        hyperparams={},
        compute=ComputeTarget("cuda", None, None, None),
        created_at="2026-01-01T00:00:00Z",
    )


def _failed_model(experiment) -> Path:
    """A model whose training failed: its record, and its job.json with a dead pid."""
    mdir = models_store.model_dir(experiment.dir, "model_001")
    mdir.mkdir(parents=True)
    models_store.write_model_yaml(
        mdir,
        {"id": "model_001", "name": "m", "status": "failed", "error": "it failed"},
    )
    rundir.init_run_dir(mdir, _training_job())
    rundir.set_pid(mdir, 999_999)
    rundir.set_status(mdir, JobStatus.FAILED, error="it failed")
    return mdir


def _labeling_plan() -> dict:
    return {
        "name": "labels",
        "cfg": LabelingConfig.model_validate(
            {
                "model_id": "sam3",
                "model_variant": None,
                "n_frames": 2,
                "sampling": "stratified",
                "logit_threshold": 0.5,
                "min_contour_area": 100,
                "val_split": 0.15,
                "background_share": 0.1,
                "negative_prompt": None,
            }
        ),
        "classes": [LabelingClass(0, "mouse", "a mouse")],
        "negative_classes": [],
        "recording_ids": ["recording_000"],
        "compute": ComputeTarget("cuda", [1], None, None),
    }


def _call(experiment, launch: str, *args, **kwargs):
    """Call one launch method by its name, as the lock's table names it. None of this
    file's launches is a run of a real module: each is of a stand-in, and all but the
    last test's stop at an add that is stood in or not answered."""
    return getattr(experiment, launch)(*args, **kwargs)


def _launch_run_processing(experiment, followed, monkeypatch):
    monkeypatch.setitem(PROCESSING_MODULES, "launch_probe", _Probe(followed.steps))
    return _processing_run(experiment, "launch_probe", ["recording_000"], {})


def _processing_run(experiment, module_id, recordings, config, **kwargs):
    return _call(experiment, "run_processing", module_id, recordings, config, **kwargs)


def _launch_recording_run(experiment, followed, monkeypatch):
    monkeypatch.setitem(PROCESSING_MODULES, "launch_probe", _Probe(followed.steps))
    return Recording(experiment.dir, "recording_000").run("launch_probe", {})


def _launch_retry_run(experiment, followed, monkeypatch):
    monkeypatch.setitem(PROCESSING_MODULES, "launch_probe", _Probe(followed.steps))
    _failed_run(experiment, "launch_probe")
    followed.steps.clear()  # what building the failed run wrote is not the launch's
    return experiment.retry_run("run_001")


def _launch_run_analysis(experiment, followed, monkeypatch):
    monkeypatch.setitem(
        ANALYSIS_MODULES, "analysis_probe", _AnalysisProbe(followed.steps)
    )
    return _analysis_run(experiment, "analysis_probe", {})


def _analysis_run(experiment, module_id, config):
    return _call(experiment, "run_analysis", module_id, config)


def _launch_generate_dataset(experiment, followed, monkeypatch):
    _failed_run(experiment, "detection")
    record = runs_store.read_run(experiment.dir, "run_001")
    runs_store.write_run(experiment.dir, "run_001", {**record, "status": "complete"})
    followed.steps.clear()
    read_run = runs_store.read_run

    def checked(experiment_dir, run_id):
        followed.steps.append("check")  # the source run's check reads its record
        return read_run(experiment_dir, run_id)

    monkeypatch.setattr(runs_store, "read_run", checked)
    return experiment.generate_dataset("frames", "run_001")


def _launch_label_dataset(experiment, followed, monkeypatch):
    def check(self, **settings):
        followed.steps.append("check")
        return _labeling_plan()

    monkeypatch.setattr(Experiment, "_check_label_dataset", check)
    return experiment.label_dataset("labels", [LabelingClass(0, "mouse", "a mouse")], 2)


def _launch_train_model(experiment, followed, monkeypatch):
    def check(self, dataset_id, trainer_id, base_model, hyperparams, compute):
        followed.steps.append("check")
        return {"epochs": 1}, ComputeTarget("cuda", [0, 1], None, None)

    monkeypatch.setattr(Experiment, "_check_train_model", check)
    return experiment.train_model("m", "dataset_001", "trainer", "base.pt")


def _launch_resume_training(experiment, followed, monkeypatch):
    mdir = _failed_model(experiment)
    followed.steps.clear()

    def check(self, model_id):
        followed.steps.append("check")
        return mdir, "failed", _training_job()

    monkeypatch.setattr(Experiment, "_check_resume_training", check)
    return experiment.resume_training("model_001")


def _noting_the_last_check(followed, monkeypatch) -> None:
    """A distill's last check is of the GPUs its two stages may use."""
    allowed = api_experiment.distill_allowed_gpus

    def check(label_compute, train_compute):
        followed.steps.append("check")
        return allowed(label_compute, train_compute)

    monkeypatch.setattr(api_experiment, "distill_allowed_gpus", check)


def _launch_distill(experiment, followed, monkeypatch):
    _pass_validation(experiment, monkeypatch)
    followed.steps.clear()  # what building the study did is not the launch's
    _noting_the_last_check(followed, monkeypatch)
    return experiment.distill(
        "m",
        classes=[LabelingClass(0, "mouse", "a mouse")],
        n_frames=2,
        source_recording_ids=["recording_001"],
        trainer_id="faketrainer",
    )


def _failed_distill_record() -> dict:
    cpu = ComputeTarget.cpu().to_dict()
    return {
        "id": "distill_001",
        "name": "m",
        "status": "failed",
        "error": "training failed",
        "created_at": "2026-01-01T00:00:00Z",
        "config": {
            "source_recording_ids": ["recording_000"],
            "label_compute": cpu,
            "train_compute": cpu,
        },
        "stages": {
            "label": {"status": "complete", "dataset_id": "dataset_001"},
            "train": {"status": "failed", "model_id": "model_001"},
        },
        "resume": False,
    }


def _write_failed_distill(experiment) -> None:
    distill_store.write_run(experiment.dir, "distill_001", _failed_distill_record())


def _launch_resume_distill(experiment, followed, monkeypatch):
    _write_failed_distill(experiment)
    followed.steps.clear()
    _noting_the_last_check(followed, monkeypatch)
    return experiment.resume_distill("distill_001")


#: Each launch a stand-in takes past its full check, with what it adds: the entry's
#: kind, its label, the step's kind, and the status the launch found in a record it
#: queued again (none for a launch that made its record).
_FOLLOWED = {
    "run_processing": (
        _launch_run_processing,
        "run",
        "launch_probe",
        "processing",
        None,
    ),
    "run": (_launch_recording_run, "run", "launch_probe", "processing", None),
    "retry_run": (_launch_retry_run, "run", "launch_probe", "processing", "failed"),
    "run_analysis": (_launch_run_analysis, "job", "analysis_probe", "analysis", None),
    "generate_dataset": (_launch_generate_dataset, "job", "dataset", "dataset", None),
    "label_dataset": (_launch_label_dataset, "job", "labeling", "dataset", None),
    "train_model": (_launch_train_model, "job", "training", "model", None),
    "resume_training": (_launch_resume_training, "job", "training", "model", "failed"),
    "distill": (_launch_distill, "distill", "distill", "distill", None),
    "resume_distill": (
        _launch_resume_distill,
        "distill",
        "distill",
        "distill",
        "failed",
    ),
}
#: The launches no stand-in takes past its check here: each needs a real subject (an
#: export's targets, a keypoint teacher). Their order is held by the source scan above,
#: and each is followed through a real run by its own tests.
_ONLY_IN_THE_SOURCE = {"run_export", "keypoint_dataset", "distill_keypoints"}


def test_every_launch_is_followed_at_run_time_or_named_as_read_from_its_source():
    assert set(_FOLLOWED) | _ONLY_IN_THE_SOURCE == {name for _owner, name in QUEUED}
    assert not set(_FOLLOWED) & _ONLY_IN_THE_SOURCE


@pytest.mark.parametrize("name", sorted(_FOLLOWED))
def test_a_launch_makes_its_steps_in_order_and_adds_a_pending_run(
    experiment, followed, monkeypatch, name
):
    launch, kind, label, step_kind, replaced = _FOLLOWED[name]

    launch(experiment, followed, monkeypatch)

    followed.in_order()
    assert followed.steps.count("add") == 1
    if kind == "job":
        [spec] = followed.specs
        added = (spec.label, spec.record_kind, spec.record_before)
        assert Path(spec.experiment_dir) == experiment.dir
    else:
        [entry] = followed.entries
        [step] = entry["steps"]
        assert (entry["kind"], step["state"]) == (kind, "ready")
        assert all(piece["state"] == "waiting" for piece in step["pieces"])
        # How the entry's processes start is the launch's copy: the session's.
        code = code_stand_in.session_copy()
        assert entry["launch"]["code_key"] == code.key
        assert entry["launch"]["pythonpath"] == str(code.root)
        added = (entry["label"], step["kind"], entry["record_before"])
    assert added[:2] == (label, step_kind)
    # A launch that made its record says nothing of an earlier one; a run queued
    # again says what it replaced.
    assert (added[2] or {}).get("status") == replaced


def test_each_launch_writes_its_record_pending_and_says_what_its_step_may_use(
    experiment, followed, monkeypatch
):
    _launch_run_processing(experiment, followed, monkeypatch)
    assert runs_store.read_run(experiment.dir, "run_001")["status"] == "pending"
    assert runs_store.read_coordinator_pid(experiment.dir, "run_001") is None
    [entry] = followed.entries
    [step] = entry["steps"]
    assert (step["run_id"], step["run_dir"]) == ("run_001", "runs/run_001")
    assert step["pieces"] == [
        {
            "key": "recording_000",
            "recording_id": "recording_000",
            "gpus_wanted": 0,
            "state": "waiting",
        }
    ]
    assert (step["allowed_gpus"], step["inputs"]) == ([], [])

    # Training on two named GPUs: one piece that wants both, and may use only those.
    _launch_train_model(experiment, followed, monkeypatch)
    [spec] = followed.specs
    assert (spec.run_id, spec.gpus_wanted, spec.allowed_gpus) == (
        "model_001",
        2,
        [0, 1],
    )
    assert spec.inputs == [
        {"recording_id": None, "module_id": "dataset", "run_id": "dataset_001"}
    ]
    record = models_store.read_model_yaml(
        models_store.model_dir(experiment.dir, "model_001")
    )
    assert record["status"] == "pending"

    # Labeling on GPU 1, which reads no run: it reads its source recordings' video.
    _launch_label_dataset(experiment, followed, monkeypatch)
    spec = followed.specs[-1]
    assert (spec.gpus_wanted, spec.allowed_gpus) == (1, [1])
    assert spec.inputs == [_read("recording_000", "recording", "recording_000")]
    record = datasets_store.read_dataset_yaml(
        datasets_store.dataset_dir(experiment.dir, spec.run_id)
    )
    assert record["status"] == "pending"


def test_a_run_queued_again_says_what_it_replaced(experiment, followed, monkeypatch):
    _launch_retry_run(experiment, followed, monkeypatch)
    [entry] = followed.entries
    # The record's status and error, each reset recording's entry as it was, and the
    # runs the record said its recordings read.
    assert entry["record_before"] == {
        "status": "failed",
        "error": "coordinator error: OSError: it stopped",
        "per_recording": {
            "recording_000": {
                "run_id": "probe_01",
                "status": "failed",
                "error": "it failed",
            }
        },
        "upstream_runs": None,  # it names nothing it reads by its settings
        "libraries": None,  # the run had no reference before this click
    }
    # Its pieces are the recordings that were not complete, reset in the record.
    assert [piece["key"] for piece in entry["steps"][0]["pieces"]] == ["recording_000"]
    record = runs_store.read_run(experiment.dir, "run_001")
    assert record["status"] == "pending"
    assert record["per_recording"] == {
        "recording_000": {"run_id": None, "status": "pending"}
    }
    # Start anyway was said for one entry and ends with it: a retry's entry is new.
    assert "use_busy_gpus" not in entry

    _launch_resume_training(experiment, followed, monkeypatch)
    [spec] = followed.specs
    assert spec.resume is True
    assert spec.record_before == {
        "status": "failed",
        "job_status": "failed",
        "libraries": None,
    }
    # A resumed training reads its dataset and its own model: neither can be deleted.
    assert spec.inputs == [
        {"recording_id": None, "module_id": "dataset", "run_id": "dataset_001"},
        {"recording_id": None, "module_id": "model", "run_id": "model_001"},
    ]
    # An old record that names no GPU still means GPU 0, and no other.
    assert spec.allowed_gpus == [0]


def test_a_launch_whose_full_check_fails_takes_no_copy_and_writes_nothing(
    experiment, followed, monkeypatch
):
    class _Refuses(_Probe):
        def validate(self, recording_dir, recording_data, config):
            raise ValueError("the check refuses this")

    monkeypatch.setitem(PROCESSING_MODULES, "launch_probe", _Refuses(followed.steps))
    with pytest.raises(ValueError, match="the check refuses this"):
        _processing_run(experiment, "launch_probe", ["recording_000"], {})
    assert followed.steps == ["lock", "update check"]
    assert runs_store.list_runs(experiment.dir) == []


def test_a_launch_reports_adding_to_the_queue_after_its_other_stages(
    experiment, followed, monkeypatch
):
    monkeypatch.setitem(PROCESSING_MODULES, "launch_probe", _Probe(followed.steps))
    stages: list[str] = []

    def progress(stage, fraction, detail) -> None:
        stages.append(stage)

    _processing_run(
        experiment, "launch_probe", ["recording_000"], {}, progress=progress
    )
    assert stages[-1] == "Adding to the queue"
    assert "Validating" in stages[:-1]

    # A retry reports it too, after it has checked each recording again.
    _failed_run(experiment, "launch_probe")
    stages.clear()
    experiment.retry_run("run_001", progress=progress)
    assert stages[-1] == "Adding to the queue"
    assert "Validating" in stages[:-1]


# --------------------------------------------------------------------------- #
# what each launch says its step reads
# --------------------------------------------------------------------------- #
def _read(recording_id: str | None, module_id: str, run_id: str) -> dict:
    """One member of a step's ``inputs``."""
    return {"recording_id": recording_id, "module_id": module_id, "run_id": run_id}


def _recording(recording_id: str) -> dict:
    """A recording itself, as a step's ``inputs`` name it."""
    return _read(recording_id, "recording", recording_id)


class _ReadingProbe(_Probe):
    """A stand-in stage that reads everything a stage can: the run it builds on, a run
    beside it, a trained model and an example set."""

    lineage_ref = ("detection", "detection_run_id")
    aux_refs = (("keypoint_track", "keypoint_run_id"),)


_STAGE_CONFIG = {
    "detection_run_id": "det_02",
    "keypoint_run_id": "kpt_01",
    "weights_source": "trained",
    "model_id": "model_004",
    "example_set_id": "ex_01",
}
_STAGE_READS = [
    _read("recording_000", "detection", "det_02"),
    _read("recording_000", "keypoint_track", "kpt_01"),
    _read(None, "model", "model_004"),
    _read(None, "example_set", "ex_01"),
]


class _ReadingAnalysisProbe(_AnalysisProbe):
    """A stand-in analysis that selects a tracking run in each recording and reads a
    keypoint tracking run beside it, as the location export does."""

    selects = ("tracking", "tracking_run_id")
    aux_refs = (("keypoint_track", "keypoint_run_id"),)


_ANALYSIS_CONFIG = {
    "source_recording_ids": ["recording_000", "recording_001"],
    "tracking_run_id": None,  # the recordings' runs differ
    "tracking_run_ids": {"recording_000": "track_01", "recording_001": "track_03"},
    "keypoint_run_ids": {"recording_001": "kpt_02"},
}
_ANALYSIS_READS = [
    _read("recording_000", "tracking", "track_01"),
    _read("recording_001", "tracking", "track_03"),
    _read("recording_001", "keypoint_track", "kpt_02"),
]


def _reads_of_run_processing(experiment, followed, monkeypatch):
    monkeypatch.setitem(
        PROCESSING_MODULES, "launch_probe", _ReadingProbe(followed.steps)
    )
    _processing_run(experiment, "launch_probe", ["recording_000"], dict(_STAGE_CONFIG))


def _reads_of_recording_run(experiment, followed, monkeypatch):
    monkeypatch.setitem(
        PROCESSING_MODULES, "launch_probe", _ReadingProbe(followed.steps)
    )
    Recording(experiment.dir, "recording_000").run("launch_probe", dict(_STAGE_CONFIG))


def _reads_of_retry_run(experiment, followed, monkeypatch):
    monkeypatch.setitem(
        PROCESSING_MODULES, "launch_probe", _ReadingProbe(followed.steps)
    )
    _failed_run(experiment, "launch_probe")
    record = runs_store.read_run(experiment.dir, "run_001")
    runs_store.write_run(
        experiment.dir, "run_001", {**record, "config": dict(_STAGE_CONFIG)}
    )
    experiment.retry_run("run_001")


def _reads_of_run_analysis(experiment, followed, monkeypatch):
    monkeypatch.setitem(
        ANALYSIS_MODULES, "analysis_probe", _ReadingAnalysisProbe(followed.steps)
    )
    _analysis_run(experiment, "analysis_probe", dict(_ANALYSIS_CONFIG))


def _reads_of_an_export(subject_kind: str, subject_id: str):
    """An export of that subject, past checks that are stood in: what an export may
    write is not this file's subject."""

    def launch(experiment, followed, monkeypatch):
        monkeypatch.setattr(
            exporters,
            "target",
            lambda kind, target_id: types.SimpleNamespace(id=target_id, label="CSV"),
        )
        monkeypatch.setattr(exporters, "unavailable_reason", lambda target, of: None)
        monkeypatch.setattr(exporters, "check_request", lambda *request: None)
        monkeypatch.setattr(
            Experiment, "_check_export_recordings", lambda self, subject, scope: None
        )
        experiment.run_export(
            subject_kind, subject_id, ["csv"], experiment.dir.parent / "exported"
        )

    return launch


#: Every launch that a stand-in takes to its add, with the ``inputs`` its step must
#: hold: ``(the launch, where the list is, the list)``. A run a coordinator runs is
#: added as an entry (``entries``); a single job through its spec (``specs``).
_READS = {
    "run_processing": (_reads_of_run_processing, "entries", _STAGE_READS),
    "run": (_reads_of_recording_run, "entries", _STAGE_READS),
    "retry_run": (_reads_of_retry_run, "entries", _STAGE_READS),
    "run_analysis": (_reads_of_run_analysis, "specs", _ANALYSIS_READS),
    "generate_dataset": (
        _launch_generate_dataset,
        "specs",
        [_read(None, "processing", "run_001")],
    ),
    "label_dataset": (_launch_label_dataset, "specs", [_recording("recording_000")]),
    "train_model": (
        _launch_train_model,
        "specs",
        [_read(None, "dataset", "dataset_001")],
    ),
    "resume_training": (
        _launch_resume_training,
        "specs",
        [_read(None, "dataset", "dataset_001"), _read(None, "model", "model_001")],
    ),
    "distill": (_launch_distill, "entries", [_recording("recording_001")]),
    "resume_distill": (
        _launch_resume_distill,
        "entries",
        [_recording("recording_000")],
    ),
    "run_export of a run": (
        _reads_of_an_export("run", "run_007"),
        "specs",
        [_read(None, "processing", "run_007")],
    ),
    "run_export of an analysis run": (
        _reads_of_an_export("analysis_run", "an_03"),
        "specs",
        [_read(None, "analysis", "an_03")],
    ),
    "run_export of a recording": (
        _reads_of_an_export("recording", "recording_000"),
        "specs",
        [_recording("recording_000")],
    ),
    # Every unfinished entry keeps its experiment from deletion, so it names nothing.
    "run_export of the experiment": (
        _reads_of_an_export("experiment", ""),
        "specs",
        [],
    ),
}
#: The launches whose list is read through the function that builds it, and from their
#: source: a keypoint teacher cannot be stood in short of a real one.
_READS_THROUGH_THE_TEACHER = {"keypoint_dataset", "distill_keypoints"}


def test_the_inputs_of_every_launch_are_checked():
    checked = {name.split(" ")[0] for name in _READS} | _READS_THROUGH_THE_TEACHER
    assert checked == {name for _owner, name in QUEUED}


@pytest.mark.parametrize("name", sorted(_READS))
def test_a_launch_says_everything_its_step_reads(
    experiment, followed, monkeypatch, name
):
    launch, where, reads = _READS[name]
    launch(experiment, followed, monkeypatch)
    if where == "specs":
        [spec] = followed.specs
        assert list(spec.inputs) == reads
    else:
        [entry] = followed.entries
        [step] = entry["steps"]
        assert step["inputs"] == reads


def test_a_stage_reads_the_runs_it_builds_on_its_own_model_and_an_example_set():
    """Each real stage, by what it declares (``lineage_ref`` and ``aux_refs``) and the
    two things a config names beside runs. What a config leaves empty is not read."""
    import_runner_modules(api_experiment._PIPELINE_RUNNERS)
    reads = api_experiment._processing_inputs
    on = "recording_000"
    assert reads(PROCESSING_MODULES["detection"], on, {"model_id": "sam3"}) == []
    assert reads(
        PROCESSING_MODULES["detection"],
        on,
        {"weights_source": "trained", "model_id": "model_004"},
    ) == [_read(None, "model", "model_004")]
    # A model of the computer's catalog, imported or promoted, is read the same.
    for module_id in ("detection", "keypoint_detect"):
        config = {"weights_source": "imported", "model_id": "rat_v2"}
        assert _read(None, "model", "rat_v2") in reads(
            PROCESSING_MODULES[module_id], on, config
        )
    assert (
        reads(
            PROCESSING_MODULES["detection"],
            on,
            {"weights_source": "pretrained", "model_id": "sam3"},
        )
        == []
    )
    assert reads(
        PROCESSING_MODULES["tracking"], on, {"detection_run_id": "det_02"}
    ) == [_read(on, "detection", "det_02")]
    assert reads(
        PROCESSING_MODULES["embedding"],
        on,
        {"tracking_run_id": "track_01", "keypoint_run_id": "kpt_01"},
    ) == [_read(on, "tracking", "track_01"), _read(on, "keypoint_track", "kpt_01")]
    assert reads(
        PROCESSING_MODULES["embedding"],
        on,
        {"tracking_run_id": "track_01", "keypoint_run_id": None},
    ) == [_read(on, "tracking", "track_01")]
    assert reads(
        PROCESSING_MODULES["keypoint_track"],
        on,
        {"detect_run_id": "kd_01", "tracking_run_id": "track_01"},
    ) == [_read(on, "keypoint_detect", "kd_01"), _read(on, "tracking", "track_01")]
    # A keypoint run reads its example set's frames when it starts.
    assert reads(
        PROCESSING_MODULES["keypoint_detect"],
        on,
        {"detection_run_id": "det_02", "example_set_id": "ex_01"},
    ) == [_read(on, "detection", "det_02"), _read(None, "example_set", "ex_01")]
    assert reads(
        PROCESSING_MODULES["keypoint_detect"],
        on,
        {"detection_run_id": "det_02", "example_set_id": None},
    ) == [_read(on, "detection", "det_02")]
    # A batch module's one piece is no recording's.
    assert reads(
        PROCESSING_MODULES["tracking"], None, {"detection_run_id": "det_02"}
    ) == [_read(None, "detection", "det_02")]
    # A tracking run keeps to the arena its checked config names, in that recording:
    # the region is read when the job starts, and arena ids are given out again.
    assert reads(
        PROCESSING_MODULES["tracking"],
        on,
        {"detection_run_id": "det_02", "arena_ids": ["arena_001"]},
    ) == [_read(on, "detection", "det_02"), _read(on, "arena", "arena_001")]
    assert reads(
        PROCESSING_MODULES["tracking"],
        on,
        {"detection_run_id": "det_02", "arena_ids": []},
    ) == [_read(on, "detection", "det_02")]


def test_an_analysis_reads_every_run_its_checked_config_names():
    """The location export selects a tracking run in each recording and also reads the
    keypoint tracking runs its checked config names. Listed by what it selects alone,
    a keypoint run could be deleted from under an export that waits."""
    import_runner_modules(api_experiment._PIPELINE_RUNNERS)
    reads = api_experiment._analysis_inputs
    location = ANALYSIS_MODULES["location_export"]
    assert reads(location, _ANALYSIS_CONFIG) == _ANALYSIS_READS
    without_keypoints = {**_ANALYSIS_CONFIG, "keypoint_run_ids": {}}
    assert reads(location, without_keypoints) == _ANALYSIS_READS[:2]
    # One run id for every recording, as a query names its embedding run.
    assert reads(
        ANALYSIS_MODULES["query"],
        {
            "source_recording_ids": ["recording_000", "recording_001"],
            "embed_run_id": "emb_01",
        },
    ) == [
        _read("recording_000", "embedding", "emb_01"),
        _read("recording_001", "embedding", "emb_01"),
    ]
    clustering = ANALYSIS_MODULES["temporal_clustering"]
    assert reads(
        clustering,
        {"embed_run_id": None, "embed_run_ids": {"recording_001": "emb_02"}},
    ) == [_read("recording_001", "embedding", "emb_02")]


def test_a_keypoint_teacher_reads_its_runs_its_example_set_and_their_recordings():
    """What a keypoint dataset and a keypoint distill read, whichever the teacher."""
    detect_runs = {
        "kind": "keypoint_detect",
        "detect_runs": {"recording_000": "kd_01", "recording_001": "kd_04"},
        "tracking_runs": {"recording_000": "track_01", "recording_001": "track_02"},
    }
    assert keypoint_distill.teacher_inputs(detect_runs) == [
        _read("recording_000", "keypoint_detect", "kd_01"),
        _read("recording_001", "keypoint_detect", "kd_04"),
        _read("recording_000", "tracking", "track_01"),
        _read("recording_001", "tracking", "track_02"),
        _recording("recording_000"),
        _recording("recording_001"),
    ]
    # The patch method labels from an example set, whose frames it reads at its start.
    patch_method = {
        "kind": "model",
        "model_id": "dinov3_match",
        "example_set": {"id": "ex_01", "digest": "sha256:0"},
        "tracking_runs": {"recording_001": "track_02"},
    }
    assert keypoint_distill.teacher_inputs(patch_method) == [
        _read("recording_001", "tracking", "track_02"),
        _read(None, "example_set", "ex_01"),
        _recording("recording_001"),
    ]
    assert keypoint_distill.teacher_inputs({}) == []


@pytest.mark.parametrize("name", sorted(_READS_THROUGH_THE_TEACHER))
def test_a_keypoint_launch_hands_the_queue_what_its_teacher_reads(name):
    """Read from the source: the launch's add is given ``teacher_inputs(teacher)``."""
    source = (_REPO / _DELEGATED[name]).read_text(encoding="utf-8-sig")
    handed = [
        ast.unparse(keyword.value)
        for call in ast.walk(_function(source, name, None))
        if isinstance(call, ast.Call)
        for keyword in call.keywords
        if keyword.arg == "inputs"
    ]
    assert handed == ["teacher_inputs(teacher)"]


def test_a_resumed_keypoint_distill_reads_what_its_teacher_reads(
    experiment, followed, monkeypatch
):
    teacher = {
        "kind": "model",
        "example_set": {"id": "ex_01", "digest": "sha256:0"},
        "tracking_runs": {"recording_000": "track_01"},
        "compute": ComputeTarget.cpu().to_dict(),
    }
    distill_store.write_run(
        experiment.dir,
        "distill_001",
        {
            "id": "distill_001",
            "name": "m",
            "kind": "keypoints",
            "status": "failed",
            "created_at": "2026-01-01T00:00:00Z",
            "config": {
                "teacher": teacher,
                "train_compute": ComputeTarget.cpu().to_dict(),
            },
            "stages": {
                "label": {"status": "failed", "dataset_id": None},
                "train": {"status": "pending", "model_id": None},
                "register": {"status": "pending"},
            },
            "resume": False,
        },
    )
    experiment.resume_distill("distill_001")
    [entry] = followed.entries
    assert entry["steps"][0]["inputs"] == [
        _read("recording_000", "tracking", "track_01"),
        _read(None, "example_set", "ex_01"),
        _recording("recording_000"),
    ]


# --------------------------------------------------------------------------- #
# around the add, through real requests
# --------------------------------------------------------------------------- #
@pytest.fixture
def probe_module(monkeypatch):
    """The stand-in stage, registered for this test alone, with the real add."""
    steps: list[str] = []
    monkeypatch.setitem(PROCESSING_MODULES, "launch_probe", _Probe(steps))
    return "launch_probe"


@pytest.fixture
def no_scheduler_answers(monkeypatch):
    """No scheduler runs, and none can start: the lock a scheduler holds is taken here.
    A sender waits a moment for its answer, not ten seconds."""
    monkeypatch.setattr(queue_store, "ANSWER_WAIT_S", 0.3)
    folder = queue_store.queue_dir()
    with atomic.file_lock(folder / queue_store.SCHEDULER_LOCK_FILENAME):
        yield folder


def _env_files() -> list[str]:
    folder = queue_store.queue_dir() / queue_store.ENV_DIRNAME
    return sorted(path.name for path in folder.iterdir())


def test_a_launch_no_scheduler_answers_says_it_was_added_and_stays_listed(
    experiment, probe_module, no_scheduler_answers
):
    with pytest.raises(QueueNotAnsweringError) as not_answered:
        _processing_run(experiment, probe_module, ["recording_000"], {})

    # The text of an `add`: the run was added, and must not be added a second time.
    assert str(not_answered.value) == (
        "launch_probe was added, but the queue on this computer has not answered yet. "
        "It starts once the queue answers: do not add it again. See "
        f"{queue_store.scheduler_log_path()} for why."
    )
    # The record stays, pending, and the request stays for the next scheduler. The
    # queue lists the run through it, so reconcile leaves the record alone.
    assert runs_store.read_run(experiment.dir, "run_001")["status"] == "pending"
    [request] = [queue_store.read_request(p) for p in queue_store.request_paths()]
    assert request["kind"] == "add"
    entry = queue_store.find_entry(experiment.dir, "processing", "run_001")
    assert entry["id"] == request["body"]["id"]
    # The libraries reference names the entry, and the entry's environment is kept.
    reference = run_facts.read_libraries(
        runs_store.run_dir(experiment.dir, "run_001") / run_facts.LIBRARIES_FILENAME
    )
    assert reference["entry"] == entry["id"]
    assert _env_files() == [f"{entry['id']}.json"]
    experiment.reconcile_runs()
    assert runs_store.read_run(experiment.dir, "run_001")["status"] == "pending"


def test_a_run_queued_again_carries_no_pid_of_its_earlier_attempt(
    experiment, probe_module, no_scheduler_answers
):
    """A retried run waits with no process. With the pid file of the coordinator that
    ran it before, reconcile would read a dead coordinator and fail the waiting run."""
    _failed_run(experiment, probe_module)
    runs_store.set_coordinator_pid(
        runs_store.run_dir(experiment.dir, "run_001"), 999_999
    )

    with pytest.raises(QueueNotAnsweringError):
        experiment.retry_run("run_001")

    assert runs_store.read_coordinator_pid(experiment.dir, "run_001") is None
    experiment.reconcile_runs()
    record = runs_store.read_run(experiment.dir, "run_001")
    assert record["status"] == "pending"
    assert record["per_recording"]["recording_000"] == {
        "run_id": None,
        "status": "pending",
    }


@pytest.fixture
def refused(monkeypatch):
    """The scheduler refuses every ``add``, as an older Detail's does."""
    text = (
        "The queue on this computer is run by an older Detail that is still finishing "
        "its work, and it cannot do this. Try again when that work is done."
    )
    asked = []

    def ask(kind, body=None, *, code=None, timeout_s=0):
        # What is on disk when the `add` is sent: the entry's environment file.
        asked.append((kind, _env_files()))
        raise QueueRefusedError(text)

    monkeypatch.setattr(queue_store, "ask", ask)
    return asked, text


def test_a_refused_add_leaves_no_record_of_a_new_run(experiment, probe_module, refused):
    asked, text = refused
    with pytest.raises(QueueRefusedError) as refusal:
        _processing_run(experiment, probe_module, ["recording_000"], {})
    assert str(refusal.value) == text
    # The environment file was there before the add, and is gone after the refusal.
    [(kind, env_files)] = asked
    assert kind == "add" and len(env_files) == 1
    assert _env_files() == []
    # The record the launch made is gone, with the libraries reference beside it.
    assert runs_store.list_runs(experiment.dir) == []
    assert not runs_store.run_dir(experiment.dir, "run_001").exists()


def test_a_refused_add_is_the_error_also_when_the_new_run_cannot_be_deleted(
    experiment, probe_module, refused, monkeypatch
):
    """Another program has a file of it open. The delete says so now, and it is not why
    the run was not added."""

    def in_use(*_args):
        raise ItemInUseError("a file in it is open")

    monkeypatch.setattr(runs_store, "delete_run", in_use)
    with pytest.raises(QueueRefusedError):
        _processing_run(experiment, probe_module, ["recording_000"], {})


def test_a_refused_add_puts_a_retried_run_back_as_it_was(
    experiment, probe_module, refused
):
    _failed_run(experiment, probe_module)
    run_dir = runs_store.run_dir(experiment.dir, "run_001")
    earlier = code_stand_in.give_libraries(run_dir)
    before = (
        runs_store.read_run(experiment.dir, "run_001"),
        run_facts.read_libraries(earlier),
    )

    with pytest.raises(QueueRefusedError):
        experiment.retry_run("run_001")

    record = runs_store.read_run(experiment.dir, "run_001")
    assert record == before[0]
    # The reference the retry replaced is back, as the earlier start wrote it: the
    # retry's own named another entry.
    assert run_facts.read_libraries(earlier) == before[1]
    assert before[1]["entry"] is None
    assert _env_files() == []


def test_a_refused_add_puts_a_resumed_training_back_as_it_was(
    experiment, refused, monkeypatch
):
    mdir = _failed_model(experiment)
    monkeypatch.setattr(
        Experiment,
        "_check_resume_training",
        lambda self, model_id: (mdir, "failed", _training_job()),
    )
    assert not (mdir / run_facts.LIBRARIES_FILENAME).exists()

    with pytest.raises(QueueRefusedError):
        experiment.resume_training("model_001")

    # The record's status, job.json's status and the reference the run did not have.
    assert models_store.read_model_yaml(mdir)["status"] == "failed"
    assert rundir.read_status(mdir) == JobStatus.FAILED
    assert not (mdir / run_facts.LIBRARIES_FILENAME).exists()
    assert _env_files() == []


# --------------------------------------------------------------------------- #
# a run queued again and then removed from the queue: the real launch, the real queue
# --------------------------------------------------------------------------- #
# What a launch keeps of the record it replaces is what a removal puts back. Written by
# hand in the removal's own tests, it said what those tests expect; here the launch
# writes it. A retry and a resumed distill took the run's error away and kept no word of
# it, so a run that was queued again and removed had failed for no reason.
@pytest.fixture
def paused_queue():
    """A real queue that gives nothing: its scheduler and what it started end with the
    test."""
    queue = Queue.local()
    queue.pause()
    yield queue
    queue_stand_in.stop_left_running(queue_store.queue_dir(create=False))


def _bytes_of(folder: Path) -> dict[str, bytes]:
    """Every file of a run that a launch may change."""
    return {
        path.relative_to(folder).as_posix(): path.read_bytes()
        for path in folder.rglob("*")
        if path.suffix in (".yaml", ".json") and path.name != "progress.json"
    }


@pytest.mark.parametrize("libraries", [True, False], ids=["with-reference", "without"])
@pytest.mark.parametrize("launch", ["retry_run", "resume_training", "resume_distill"])
def test_a_run_queued_again_and_removed_is_as_it_was(
    experiment, probe_module, paused_queue, monkeypatch, launch, libraries
):
    if launch == "retry_run":
        _failed_run(experiment, probe_module)
        folder, run_id = runs_store.run_dir(experiment.dir, "run_001"), "run_001"
        record = runs_store.read_run(experiment.dir, run_id)
        runs_store.write_run(
            experiment.dir, run_id, {**record, "error": "the run failed"}
        )
    elif launch == "resume_training":
        folder, run_id = _failed_model(experiment), "model_001"
        models_store.set_model_status(folder, "failed", error="it failed")
        rundir.clear_pid(folder)  # of a process that is gone: a removal leaves it out
        monkeypatch.setattr(
            Experiment,
            "_check_resume_training",
            lambda self, model_id: (folder, "failed", _training_job()),
        )
    else:
        run_id = "distill_001"
        folder = distill_store.run_dir(experiment.dir, run_id)
        _write_failed_distill(experiment)
    if libraries:
        code_stand_in.give_libraries(folder)
    before = _bytes_of(folder)

    getattr(experiment, launch)(run_id)
    (entry,) = paused_queue.state().entries
    assert entry.run_id == run_id and _bytes_of(folder) != before

    paused_queue.remove(entry.id)
    assert paused_queue.state().entries == ()
    after = _bytes_of(folder)
    assert {name: yaml.safe_load(text) for name, text in after.items()} == {
        name: yaml.safe_load(text) for name, text in before.items()
    }


# --------------------------------------------------------------------------- #
# an add that fails: what the launch leaves says whether the run was added
# --------------------------------------------------------------------------- #
# The class: a launch that undoes its record for one error and for no other. Each
# launch wrote its record `pending`, then built the entry and added it, and took its
# record back only when the queue refused the add. Any other error on the way (the
# entry could not be built, the entry's environment or the libraries reference could
# not be written) left the record `pending` with nothing in the queue: failed a minute
# later as `not in the queue`, and for a run queued again with what each recording had
# ended with wiped. And an error raised once the request was written came out as it
# was, though the run was queued, which invites a second launch of it.
#
# **The class again, for the error that is no ``Exception``**: a Ctrl-C in the terminal
# (``KeyboardInterrupt``). Each of these handlers caught ``Exception``, so a launch
# interrupted before its request was written left its record ``pending`` with nothing in
# the queue (a retried run with its earlier results' run ids wiped), and one interrupted
# after it left a run that was queued though the command had been stopped without a
# word. So every failure point below is tried with both.
_DISK_FULL = "[Errno 28] No space left on device"
_STOPS = {
    "a full disk": lambda: OSError(_DISK_FULL),
    "Ctrl-C": KeyboardInterrupt,
}


def _raises(stop: str):
    def raising(*_args, **_kwargs):
        raise _STOPS[stop]()

    return raising


def _raised_as_it_was(stop: str, raised: BaseException) -> None:
    expected = _STOPS[stop]()
    assert (type(raised), str(raised)) == (type(expected), str(expected))


#: What can fail before the `add` request is written, and where the launch reads it.
_BEFORE_THE_REQUEST = {
    "the modules its processes load": (api_experiment, "launch_runner_modules"),
    "building the entry": (queue_store, "entry_for_run"),
    "the entry's environment": (queue_store, "write_launch_env"),
    "the libraries reference": (run_facts, "record_libraries"),
    "the request": (queue_store, "send_request"),
}


class _Steps:
    """What a launch's stand-ins write their steps to, for a test that reads none."""

    def __init__(self) -> None:
        self.steps: list[str] = []


def _no_new_run(experiment) -> None:
    assert runs_store.list_runs(experiment.dir) == []
    assert not runs_store.run_dir(experiment.dir, "run_001").exists()


def _no_new_model(experiment) -> None:
    assert not models_store.model_dir(experiment.dir, "model_001").exists()


def _no_new_dataset(experiment) -> None:
    assert not datasets_store.dataset_dir(experiment.dir, "dataset_001").exists()


def _no_new_distill(experiment) -> None:
    assert distill_store.list_runs(experiment.dir) == []
    assert not distill_store.run_dir(experiment.dir, "distill_001").exists()


def _said(record: dict) -> dict:
    """A record as its launch or its test wrote it: without the format's number."""
    return {key: value for key, value in record.items() if key != "schema_version"}


def _the_retried_run_is_back(experiment) -> None:
    record = runs_store.read_run(experiment.dir, "run_001")
    # The record compared whole: the run's own error was dropped by the retry, and lost
    # by an undo that did not know of it.
    assert _said(record) == _failed_run_record("launch_probe")
    run_dir = runs_store.run_dir(experiment.dir, "run_001")
    assert not (run_dir / run_facts.LIBRARIES_FILENAME).exists()


def _the_resumed_model_is_back(experiment) -> None:
    mdir = models_store.model_dir(experiment.dir, "model_001")
    model = models_store.read_model_yaml(mdir)
    assert (model["status"], model["error"]) == ("failed", "it failed")
    envelope = rundir.read_envelope(mdir)
    assert (envelope["status"], envelope["error"]) == ("failed", "it failed")
    assert not (mdir / run_facts.LIBRARIES_FILENAME).exists()


def _the_resumed_distill_is_back(experiment) -> None:
    record = distill_store.read_run(experiment.dir, "distill_001")
    # Its error and its ``resume`` too, which the resume replaced.
    assert _said(record) == _failed_distill_record()
    run_dir = distill_store.run_dir(experiment.dir, "distill_001")
    assert not (run_dir / run_facts.LIBRARIES_FILENAME).exists()


#: Each way a launch adds its run (``add_run`` from a new run and from a retry, a
#: single job new and resumed, a distill new and resumed), with what must be true of
#: the experiment once the launch has undone its record.
_UNDONE = {
    "run_processing": (_launch_run_processing, _no_new_run),
    "retry_run": (_launch_retry_run, _the_retried_run_is_back),
    "train_model": (_launch_train_model, _no_new_model),
    "label_dataset": (_launch_label_dataset, _no_new_dataset),
    "resume_training": (_launch_resume_training, _the_resumed_model_is_back),
    "distill": (_launch_distill, _no_new_distill),
    "resume_distill": (_launch_resume_distill, _the_resumed_distill_is_back),
}


@pytest.mark.parametrize("stop", sorted(_STOPS))
@pytest.mark.parametrize("fails", sorted(_BEFORE_THE_REQUEST))
@pytest.mark.parametrize("name", sorted(_UNDONE))
def test_a_launch_that_fails_before_its_request_is_written_undoes_its_record(
    experiment, monkeypatch, name, fails, stop
):
    """The error is raised as it was, nothing is left in the queue's folder, and the
    record is as a refused ``add`` leaves it: gone for a new run, put back for a run
    queued again."""
    launch, undone = _UNDONE[name]
    owner, function = _BEFORE_THE_REQUEST[fails]
    monkeypatch.setattr(owner, function, _raises(stop))
    monkeypatch.setattr(
        queue_store,
        "ensure_scheduler",
        lambda code=None: pytest.fail("no request was written to start one for"),
    )

    with pytest.raises((OSError, KeyboardInterrupt)) as failed:
        launch(experiment, _Steps(), monkeypatch)

    _raised_as_it_was(stop, failed.value)
    assert queue_store.request_paths() == []
    env_folder = queue_store.queue_dir() / queue_store.ENV_DIRNAME
    assert not env_folder.exists() or _env_files() == []
    undone(experiment)


#: What a launch that queues an existing run again writes before its add, in order, and
#: where the launch reads it. Its undo was opened only around the add, so an error at
#: any of these but the first left the record `pending` with nothing in the queue, and
#: for a retry with what each recording had ended with wiped.
_WRITES_OF_A_RUN_QUEUED_AGAIN = {
    "retry_run": {
        "its record": (runs_store, "write_run"),
        "its cancel marker": (runs_store, "clear_cancel"),
        "its progress": (runs_store, "write_progress"),
    },
    "resume_training": {
        "its record": (models_store, "set_model_status"),
        "its cancel marker": (rundir, "clear_cancel"),
    },
    "resume_distill": {
        "its record": (distill_store, "write_run"),
        "its cancel marker": (distill_store, "clear_cancel"),
    },
}


def _fails_for_a_pending_record(write, fails):
    """``write`` that ``fails`` only for a record that says ``pending``: the launch's
    own write. The test's of the earlier attempt, and the undo's, are made."""

    def guarded(*args, **kwargs):
        said = args[-1]["status"] if isinstance(args[-1], dict) else args[-1]
        return (fails if said == "pending" else write)(*args, **kwargs)

    return guarded


@pytest.mark.parametrize("stop", sorted(_STOPS))
@pytest.mark.parametrize(
    "name, fails",
    [
        (name, fails)
        for name, writes in _WRITES_OF_A_RUN_QUEUED_AGAIN.items()
        for fails in writes
    ],
)
def test_a_run_queued_again_is_put_back_when_a_write_before_its_add_fails(
    experiment, monkeypatch, name, fails, stop
):
    launch, put_back = _UNDONE[name]
    owner, function = _WRITES_OF_A_RUN_QUEUED_AGAIN[name][fails]
    fake = _raises(stop)
    if fails == "its record":
        fake = _fails_for_a_pending_record(getattr(owner, function), fake)
    monkeypatch.setattr(owner, function, fake)

    with pytest.raises((OSError, KeyboardInterrupt)) as failed:
        launch(experiment, _Steps(), monkeypatch)

    _raised_as_it_was(stop, failed.value)
    assert queue_store.request_paths() == []
    put_back(experiment)


def _the_wait_is_interrupted(monkeypatch) -> None:
    """No scheduler starts, and the first look for the answer is interrupted."""
    monkeypatch.setattr(queue_store, "ensure_scheduler", lambda code=None: None)
    monkeypatch.setattr(queue_store, "_sleep", _raises("Ctrl-C"))


#: What can stop a launch once its ``add`` request is written, with the error it is.
_AFTER_THE_REQUEST = {
    "no scheduler can be started": (
        lambda monkeypatch: monkeypatch.setattr(
            local, "start_scheduler", _raises("a full disk")
        ),
        OSError,
    ),
    "Ctrl-C while the scheduler starts": (
        lambda monkeypatch: monkeypatch.setattr(
            local, "start_scheduler", _raises("Ctrl-C")
        ),
        KeyboardInterrupt,
    ),
    "Ctrl-C while it waits for the answer": (
        _the_wait_is_interrupted,
        KeyboardInterrupt,
    ),
}


@pytest.mark.parametrize("stopped", sorted(_AFTER_THE_REQUEST))
@pytest.mark.parametrize("name", sorted(_UNDONE))
def test_a_launch_stopped_once_its_request_is_written_says_it_was_added_and_keeps_its_record(
    experiment, monkeypatch, name, stopped
):
    """The request is written, and then no scheduler can be started for it, or the user
    presses Ctrl-C. The run is queued and starts with the next scheduler, so the launch
    says that it was added, with the error as its cause, and undoes nothing."""
    launch, _undone = _UNDONE[name]
    stop, cause = _AFTER_THE_REQUEST[stopped]
    stop(monkeypatch)

    # A raw Ctrl-C is caught too: let out, it would end the test run, not this test.
    with pytest.raises((QueueNotAnsweringError, KeyboardInterrupt)) as not_answered:
        launch(experiment, _Steps(), monkeypatch)

    assert type(not_answered.value) is QueueNotAnsweringError

    said = str(not_answered.value)
    if cause is KeyboardInterrupt:
        # The user ended the wait, so the log has no reason to look for.
        assert said.endswith(" was added to the queue. Do not add it again.")
    else:
        assert " was added, but the queue on this computer has not answered yet" in said
        assert said.endswith(
            "It starts once the queue answers: do not add it again. See "
            f"{queue_store.scheduler_log_path()} for why."
        )
    assert type(not_answered.value.__cause__) is cause
    # Queued: one `add`, with its environment, and the record waits for it.
    [request] = [queue_store.read_request(p) for p in queue_store.request_paths()]
    assert request["kind"] == "add"
    entry = request["body"]
    assert _env_files() == [f"{entry['id']}.json"]
    step = entry["steps"][0]
    assert queue_store.find_entry(experiment.dir, step["kind"], step["run_id"]) == entry
    records = {
        "processing": lambda: runs_store.read_run(experiment.dir, step["run_id"]),
        "distill": lambda: distill_store.read_run(experiment.dir, step["run_id"]),
        "model": lambda: models_store.read_model_yaml(experiment.dir / step["run_dir"]),
        "dataset": lambda: datasets_store.read_dataset_yaml(
            experiment.dir / step["run_dir"]
        ),
    }
    assert records[step["kind"]]()["status"] == "pending"
    reference = run_facts.read_libraries(
        experiment.dir / step["run_dir"] / run_facts.LIBRARIES_FILENAME
    )
    assert reference["entry"] == entry["id"]


# --------------------------------------------------------------------------- #
# one run queued again by two launches at once
# --------------------------------------------------------------------------- #
# The class: a check and the write it allows, with room for somebody else between them.
# A retry reads that the run has ended, checks it, takes its copy of the code (seconds),
# and then writes the record `pending`. The experiment lock is one for each computer, so
# the app and a command both have it, and both pass. Both were queued: two coordinators
# in one run folder. The scheduler, which every add goes through, refuses the second.
# And the second's undo must not put the record back over the first's.
def _a_failed_training(experiment, monkeypatch) -> None:
    mdir = _failed_model(experiment)
    monkeypatch.setattr(
        Experiment,
        "_check_resume_training",
        lambda self, model_id: (mdir, "failed", _training_job()),
    )


#: Each launch that queues an existing run again: what makes the run, the launch, its
#: step's kind, the run's folder, and the label its entry carries.
_QUEUED_AGAIN = {
    "retry_run": (
        lambda experiment, monkeypatch: _failed_run(experiment, "launch_probe"),
        lambda experiment: experiment.retry_run("run_001"),
        ("processing", "run_001", "runs/run_001"),
        "launch_probe",
    ),
    "resume_training": (
        _a_failed_training,
        lambda experiment: experiment.resume_training("model_001"),
        ("model", "model_001", "models/model_001"),
        "training",
    ),
    "resume_distill": (
        lambda experiment, monkeypatch: distill_store.write_run(
            experiment.dir, "distill_001", _failed_distill_record()
        ),
        lambda experiment: experiment.resume_distill("distill_001"),
        ("distill", "distill_001", "distill/distill_001"),
        "distill",
    ),
}


def _another_launch_at(monkeypatch, owner, name: str, launch) -> None:
    """The next call of ``owner.name`` is made, and then ``launch`` is, whole, before
    the call returns: the other process, at that point of this one's launch."""
    real = getattr(owner, name)

    def call(*args, **kwargs):
        monkeypatch.setattr(owner, name, real)
        result = real(*args, **kwargs)
        launch()
        return result

    monkeypatch.setattr(owner, name, call)


def _files_of(folder: Path) -> dict[str, bytes]:
    return {
        path.relative_to(folder).as_posix(): path.read_bytes()
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


@pytest.mark.parametrize("name", sorted(_QUEUED_AGAIN))
def test_a_run_another_launch_has_just_queued_is_refused_and_stays_that_launchs(
    experiment, probe_module, monkeypatch, name
):
    """The other launch comes at the worst moment: this one has made its last look at
    the record and is about to write it. This one's ``add`` is refused, and the run
    stays as the other launch left it: ``pending``, with a libraries reference that
    names the entry that is listed. Undone, the record would say ``failed`` while the
    run waits, and the coordinator that starts for it would run nothing."""
    make_run, launch, (kind, run_id, folder), label = _QUEUED_AGAIN[name]
    make_run(experiment, monkeypatch)
    _paused()  # a real scheduler, which gives nothing
    run_dir = experiment.dir / folder
    left = {}

    def the_other_launch() -> None:
        launch(experiment)
        left.update(_files_of(run_dir))

    _another_launch_at(
        monkeypatch, api_experiment, "_refuse_if_queued_meanwhile", the_other_launch
    )

    with pytest.raises(QueueRefusedError) as refused:
        launch(experiment)

    assert str(refused.value) == f"{label} is already in the queue."
    (entry,) = queue_store.read_queue()["entries"]
    assert queue_store.find_entry(experiment.dir, kind, run_id)["id"] == entry["id"]
    assert _env_files() == [f"{entry['id']}.json"]
    assert _files_of(run_dir) == left
    reference = run_facts.read_libraries(run_dir / run_facts.LIBRARIES_FILENAME)
    assert reference["entry"] == entry["id"]


@pytest.mark.parametrize("name", sorted(_QUEUED_AGAIN))
def test_a_run_another_launch_queued_while_this_one_checked_it_is_not_written_at_all(
    experiment, probe_module, monkeypatch, name
):
    """The checks and the copy take seconds, in which the other launch's run may be at
    work already. Written then, the record of a run that runs would say ``pending``,
    with what its coordinator had recorded wiped and its pid file gone."""
    make_run, launch, (_kind, _run_id, folder), label = _QUEUED_AGAIN[name]
    make_run(experiment, monkeypatch)
    _paused()
    run_dir = experiment.dir / folder
    left = {}

    def the_other_launch() -> None:
        launch(experiment)
        (run_dir / "coordinator.pid").write_text("999999", encoding="utf-8")
        left.update(_files_of(run_dir))

    _another_launch_at(
        monkeypatch, experiment_store, "require_features", the_other_launch
    )

    with pytest.raises(QueueRefusedError) as refused:
        launch(experiment)

    assert str(refused.value) == f"{label} is already in the queue."
    assert len(queue_store.read_queue()["entries"]) == 1
    assert _files_of(run_dir) == left


# --------------------------------------------------------------------------- #
# a stage whose start raises ends its record failed, with the error
# --------------------------------------------------------------------------- #
# The class: a record written `pending` for a start that then raises. A distill's
# coordinator starts its labeling and its training itself, through four start forms.
# Each wrote the dataset's or the model's record `pending` and then started the
# worker. When the start raised, the distill failed with the error and the stage's
# record stayed `pending` with no worker, to be failed by reconcile later as `not in
# the queue`, which says nothing of what happened.
_NO_PROCESS = "[Errno 11] Resource temporarily unavailable"


def _start_labeling(experiment, monkeypatch) -> None:
    monkeypatch.setattr(
        Experiment, "_check_label_dataset", lambda self, **settings: _labeling_plan()
    )
    experiment._start_label_dataset(
        name="labels",
        classes=[LabelingClass(0, "mouse", "a mouse")],
        n_frames=2,
        source_recording_ids=None,
        logit_threshold=0.5,
        min_contour_area=100,
        val_split=0.15,
        compute=None,
        sampling="stratified",
        model_id="sam3",
        model_variant=None,
        background_share=0.1,
        negative_prompt=None,
        grant=queue_stand_in.grant("label"),
        code=code_stand_in.session_copy(),
    )


def _start_keypoint_dataset(experiment, monkeypatch) -> None:
    from detail.api import keypoint_distill
    from detail.configs.keypoint_dataset import KeypointDatasetConfig

    teacher = {
        "kind": "keypoint_detect",
        "detect_runs": {"recording_000": "kd_01"},
        "tracking_runs": {"recording_000": "track_01"},
    }
    planned = (
        KeypointDatasetConfig.model_validate({"n_frames": 4}),
        teacher,
        0.4,
        ComputeTarget.cpu(),
    )
    monkeypatch.setattr(
        keypoint_distill, "plan_keypoint_dataset", lambda *args, **settings: planned
    )
    keypoint_distill._start_keypoint_dataset(
        experiment,
        "poses",
        {"recording_000": "kd_01"},
        4,
        queue_stand_in.grant("label"),
        code=code_stand_in.session_copy(),
    )


def _start_training(experiment, monkeypatch) -> None:
    monkeypatch.setattr(
        Experiment,
        "_check_train_model",
        lambda self, *settings: ({"epochs": 1}, ComputeTarget.cpu()),
    )
    experiment._start_train_model(
        name="m",
        dataset_id="dataset_001",
        trainer_id="trainer",
        base_model="base.pt",
        hyperparams=None,
        compute=None,
        grant=queue_stand_in.grant("train"),
        code=code_stand_in.session_copy(),
    )


def _start_resumed_training(experiment, monkeypatch) -> None:
    mdir = _failed_model(experiment)
    monkeypatch.setattr(
        Experiment,
        "_check_resume_training",
        lambda self, model_id: (mdir, "failed", _training_job()),
    )
    experiment._start_resume_training(
        "model_001", queue_stand_in.grant("train"), code=code_stand_in.session_copy()
    )


def _dataset_record(experiment) -> tuple[dict, Path]:
    folder = datasets_store.dataset_dir(experiment.dir, "dataset_001")
    return datasets_store.read_dataset_yaml(folder), folder


def _model_record(experiment) -> tuple[dict, Path]:
    folder = models_store.model_dir(experiment.dir, "model_001")
    return models_store.read_model_yaml(folder), folder


_START_FORMS = {
    "labeling": (_start_labeling, _dataset_record),
    "the keypoint dataset": (_start_keypoint_dataset, _dataset_record),
    "training": (_start_training, _model_record),
    "the resume of a training": (_start_resumed_training, _model_record),
}


@pytest.mark.parametrize("form", sorted(_START_FORMS))
@pytest.mark.parametrize("job_json_written", [False, True])
def test_a_stage_whose_start_raises_ends_its_record_failed_with_the_error(
    experiment, monkeypatch, form, job_json_written
):
    """The start raises before it writes ``job.json`` (no libraries reference is named
    for the worker), or after (the worker's process cannot be started)."""
    start, record_of = _START_FORMS[form]

    def no_process(*_args, **_kwargs):
        raise OSError(_NO_PROCESS)

    if job_json_written:
        monkeypatch.setattr(local, "start_detached", no_process)
    else:
        monkeypatch.setattr(local, "_run_libraries_file", no_process)

    with pytest.raises(OSError) as failed:
        start(experiment, monkeypatch)

    assert str(failed.value) == _NO_PROCESS  # raised as it was, for the distill
    record, folder = record_of(experiment)
    assert (record["status"], record.get("error")) == (
        "failed",
        f"OSError: {_NO_PROCESS}",
    )
    # The job's own file says the same, where there is one: none is left `pending`.
    if job_json_written or form == "the resume of a training":
        envelope = rundir.read_envelope(folder)
        assert (envelope["status"], envelope["error"]) == (
            "failed",
            f"OSError: {_NO_PROCESS}",
        )
    else:
        assert not (folder / rundir.JOB_FILENAME).exists()


# --------------------------------------------------------------------------- #
# a single job, started by a real scheduler
# --------------------------------------------------------------------------- #
_ANALYSIS_MODULE = """
import json
import os
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path

from detail.executor.runners import AnalysisModule
from detail.executor.runners import register_analysis_module


@dataclass
class ProbeAnalysisJob:
    job_id: str
    created_at: str

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        return cls(**data)


@register_analysis_module
class QueueProbeAnalysis(AnalysisModule):
    module_id = "queue_probe_analysis"
    id_prefix = "an"
    requires = []
    job_class = ProbeAnalysisJob
    phases = ("running",)
    progress_counts_frames = False

    def validate(self, experiment_dir, config):
        return config

    def build_job(self, run_id, config):
        return ProbeAnalysisJob(job_id=run_id, created_at="2026-01-01T00:00:00Z")

    def runner(self, job, run_dir, progress_cb, stop_event):
        told = {
            "pid": os.getpid(),
            "piece": os.environ.get("DETAIL_QUEUE_PIECE"),
            "entry": os.environ.get("DETAIL_QUEUE_ENTRY"),
            "libraries": os.environ.get("DETAIL_LIBRARIES_FILE"),
            "modules": os.environ.get("DETAIL_RUNNER_MODULES"),
        }
        Path(run_dir, "told.json").write_text(json.dumps(told), encoding="utf-8")

    def run_dir_for(self, experiment_root, job):
        return Path(experiment_root) / "analysis" / job.job_id

    def output_manifest(self, run_id, config):
        return []
"""

#: argv: the experiment's folder, the file to write the run's id to. Adds one analysis
#: run and ends: the run waits, and runs, without the launcher.
_ANALYSIS_LAUNCHER = """
import json
import sys
from pathlib import Path

from detail.api.experiment import Experiment

root, out = Path(sys.argv[1]), Path(sys.argv[2])
experiment = Experiment.open(root)
run = experiment.run_analysis("queue_probe_analysis", {})
out.write_text(json.dumps({"run_id": run.id}), encoding="utf-8")
experiment.close()
"""


def test_a_single_job_is_started_by_the_scheduler_with_the_module_its_launch_named(
    scene, tmp_path  # noqa: F811
):
    stand_in = scene._stand_ins / "queue_probe_analysis_module.py"
    stand_in.write_text(_ANALYSIS_MODULE, encoding="utf-8")
    env = scene._env()
    env["DETAIL_EXTRA_RUNNER_MODULES"] += ",queue_probe_analysis_module"
    out = tmp_path / "analysis_launch.json"
    _paused()
    done = subprocess.run(
        [
            child_python.interpreter(),
            "-P",
            "-c",
            _ANALYSIS_LAUNCHER,
            str(scene.dir),
            str(out),
        ],
        env=env,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
        **local.new_process_group_kwargs(),
    )
    assert done.returncode == 0, done.stdout + done.stderr
    run_id = json.loads(out.read_text(encoding="utf-8-sig"))["run_id"]
    adir = analysis_store.analysis_dir(scene.dir, run_id)

    # Added, and nothing started: the record and the job wait, with no pid.
    entry = queue_store.find_entry(scene.dir, "analysis", run_id)
    assert (entry["kind"], entry["label"]) == ("job", "queue_probe_analysis")
    assert analysis_store.read_analysis_yaml(adir)["status"] == "pending"
    waiting = rundir.read_envelope(adir)
    assert waiting["status"] == "pending" and "pid" not in waiting
    assert run_facts.read_libraries(adir / run_facts.LIBRARIES_FILENAME)["entry"] == (
        entry["id"]
    )
    assert _env_files() == [f"{entry['id']}.json"]

    _resumed()
    code_stand_in.until(
        lambda: rundir.read_envelope(adir)["status"] == "complete", "the job to run"
    )
    queue_stand_in.wait_queue(
        lambda queue: not queue["entries"], "the job's entry to leave the queue"
    )
    told = code_stand_in.read_json(adir / "told.json")
    # The scheduler started the worker, as the job's one piece, with no libraries file
    # named: it compared with the reference in its own folder. The module that only the
    # launch's `DETAIL_EXTRA_RUNNER_MODULES` named is among the ones it was told.
    assert (told["piece"], told["entry"], told["libraries"]) == (
        "job",
        entry["id"],
        None,
    )
    assert "queue_probe_analysis_module" in told["modules"].split(",")
    # The worker wrote its own pid and the GPUs it was given, and turned the job's
    # record `running` when it started. (The stand-in runner writes no record of its
    # own, as a real analysis does when it ends.)
    ended = rundir.read_envelope(adir)
    assert (ended["pid"], ended["gpus"]) == (told["pid"], [])
    assert analysis_store.read_analysis_yaml(adir)["status"] == "running"
    # Its environment file went with its entry.
    assert _env_files() == []
