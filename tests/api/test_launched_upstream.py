"""A run that waits reads the upstream run it was launched with (``DESIGN_PLAN.md`` §6
*What a waiting run reads is decided at its launch*).

**The class: a choice made at the launch, made again at the start from what the disk
holds by then.** A run over several recordings names what it reads by its settings (a
*spec*, §6.5), and each recording's own run with those settings is looked up. The launch
looked it up, checked it, and told the queue to keep it from being deleted. Then each
recording's start looked it up again and took the newest match. With no wait between the
two that was the same run. A run that waits in the job queue can wait for days: a second
detection run with the same settings, made meanwhile, was the one tracking read, though
the launch had checked the first and the first was what the user chose.

It hid because both runs match, so nothing failed and the run's own record looked right.
The record of a processing run now holds the run each recording reads (``upstream_runs``),
written by the launch. The start, a retry and a recording that runs again after a restart
all take it from there. When that run cannot be read any more, the recording fails with
that run's id in the message: another match is never taken in its place.

The launch and the coordinator here are the real ones, in the test's own process: the
launch stops at its ``add`` (``queue_stand_in.adds_nothing``), and the coordinator is given
its pieces by a stand-in for the queue. No worker is started: the job each recording's
start built is written down instead.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

from detail.api import recording as api_recording
from detail.api import run_spec
from detail.api._runner_modules import PIPELINE_RUNNERS
from detail.api.experiment import Experiment
from detail.core.dataclasses import JobStatus
from detail.core.errors import QueueRefusedError
from detail.executor import coordinator
from detail.executor import local
from detail.executor import rundir
from detail.executor.runners import PROCESSING_MODULES
from detail.executor.runners import import_runner_modules
from detail.storage import recording as recording_store
from detail.storage import runs as runs_store
from tests import code_stand_in
from tests import experiments
from tests import queue_stand_in

import_runner_modules(PIPELINE_RUNNERS)

_RECORDINGS = ("recording_001", "recording_002")


def _detected(recording, run_id: str, created_at: str) -> None:
    """Add a complete detection run to the recording, every one with the same settings,
    and the output folder a check looks for."""
    entry = experiments.run_entry(
        "detection", run_id, model_id="sam3", conf_threshold=0.25
    )
    entry["created_at"] = created_at
    recording_store.update_recording(
        recording.dir, lambda data: data.setdefault("detection_runs", []).append(entry)
    )
    (recording.dir / "detections" / run_id / "part_000.zarr").mkdir(parents=True)


@pytest.fixture
def added(monkeypatch) -> list[dict]:
    """The entries launches added to the queue, where they wait for ever."""
    return queue_stand_in.adds_nothing(monkeypatch)


@pytest.fixture
def study(tmp_path, added) -> Experiment:
    """Two recordings, each with one detection run, ``det_01``."""
    made = Experiment.create("open_field", tmp_path)
    for recording_id in _RECORDINGS:
        made.create_recording(recording_id)
        _detected(made.get_recording(recording_id), "det_01", "2026-01-01T00:00:00Z")
    return made


@pytest.fixture
def jobs(monkeypatch) -> list:
    """Every job a recording's start handed its executor. The job is recorded as
    complete at once, with no worker."""
    started: list = []

    def start(self, job, grant, *, code) -> str:
        started.append(job)
        run_dir = (
            self._experiment_root
            / "recordings"
            / job.recording_id
            / "tracking"
            / job.job_id
        )
        rundir.init_run_dir(run_dir, job)
        rundir.set_status(run_dir, JobStatus.COMPLETE)
        self._runs[job.job_id] = run_dir
        return job.job_id

    monkeypatch.setattr(api_recording.LocalExecutor, "start", start)
    return started


def _launch(study) -> str:
    """Track every recording from the detection run ``det_01`` names the settings of."""
    spec = run_spec.spec_from_run(
        study.get_recording("recording_001"), "detection", "det_01"
    )
    return study.run_processing(
        "tracking", list(_RECORDINGS), {"detection_spec": spec}
    ).id


def _detect_again(study) -> None:
    """While the run waits: a second detection run, newer, with the same settings."""
    for recording_id in _RECORDINGS:
        _detected(study.get_recording(recording_id), "det_02", "2026-02-02T00:00:00Z")


def _start(study, run_id: str, monkeypatch) -> dict:
    """The run's coordinator, as the scheduler starts it, given each piece in turn."""
    pieces = queue_stand_in.GivesInTurn(*_RECORDINGS)
    monkeypatch.setattr(
        coordinator.QueueLink, "from_environment", classmethod(lambda cls: pieces)
    )
    monkeypatch.setattr(coordinator, "start_run_process", lambda: None)
    monkeypatch.setattr("detail.api.experiment.SCHEDULER_TICK_S", 0.01)
    monkeypatch.setattr(
        "detail.api.experiment.code_copies.current_copy", code_stand_in.session_copy
    )
    coordinator.main([str(runs_store.run_dir(study.dir, run_id))])
    return runs_store.read_run(study.dir, run_id)


def _read(jobs: list) -> dict[str, str]:
    return {job.recording_id: job.detection_run_id for job in jobs}


def test_a_waiting_run_reads_the_run_it_was_launched_with_not_a_newer_match(
    study, jobs, monkeypatch
):
    run_id = _launch(study)
    _detect_again(study)

    record = _start(study, run_id, monkeypatch)

    assert _read(jobs) == dict.fromkeys(_RECORDINGS, "det_01")
    assert record["status"] == "complete"


def test_the_launch_keeps_what_each_recording_reads_and_the_run_carries_it(
    study, jobs, monkeypatch
):
    """The run each recording reads is that recording's own, under whatever id it has
    there. It is in the record from the launch on, beside the settings that found it,
    and the coordinator, which writes the record anew at every step, keeps it."""
    _detect_again(study)
    kept = study.get_recording("recording_002")
    recording_store.remove_run_entry(kept.dir, "detection_runs", "det_02")

    run_id = _launch(study)

    chosen = {
        "recording_001": {"detection_run_id": "det_02"},
        "recording_002": {"detection_run_id": "det_01"},
    }
    waiting = runs_store.read_run(study.dir, run_id)
    assert waiting["upstream_runs"] == chosen
    assert "detection_spec" in waiting["config"]
    ended = _start(study, run_id, monkeypatch)
    assert _read(jobs) == {"recording_001": "det_02", "recording_002": "det_01"}
    assert ended["upstream_runs"] == chosen


def test_a_run_that_names_its_run_by_id_keeps_nothing_beside_it(
    study, jobs, monkeypatch
):
    """The one-recording commands and calls name a run, not settings: the id is in the
    config, which is what is read."""
    run = study.get_recording("recording_001").run_tracking("det_01", "anchor_tracker")
    _detect_again(study)
    record = runs_store.read_run(study.dir, run.processing_run_id)
    assert "upstream_runs" not in record
    _start(study, run.processing_run_id, monkeypatch)
    assert _read(jobs) == {"recording_001": "det_01"}


def test_a_recording_whose_run_is_gone_fails_and_names_it(study, jobs, monkeypatch):
    """The deletes refuse to take a run from under a waiting one, so this is a run
    removed by hand. A newer match is there, and is not read."""
    run_id = _launch(study)
    _detect_again(study)
    gone = study.get_recording("recording_001")
    recording_store.remove_run_entry(gone.dir, "detection_runs", "det_01")

    record = _start(study, run_id, monkeypatch)

    assert _read(jobs) == {"recording_002": "det_01"}
    failed = record["per_recording"]["recording_001"]
    assert (failed["run_id"], failed["status"]) == (None, "failed")
    assert failed["error"] == (
        "ValueError: detection run 'det_01' not found in recording 'recording_001'"
    )


def _ended(study, run_id: str, status: str, **per_recording) -> None:
    record = runs_store.read_run(study.dir, run_id)
    record.update(status=status, per_recording=per_recording)
    runs_store.write_run(study.dir, run_id, record)


def test_a_retry_reads_the_run_the_run_was_launched_with(study, jobs, monkeypatch):
    run_id = _launch(study)
    _ended(study, run_id, "failed", recording_002={"run_id": None, "status": "failed"})
    _detect_again(study)

    study.retry_run(run_id)
    _start(study, run_id, monkeypatch)

    assert _read(jobs) == dict.fromkeys(_RECORDINGS, "det_01")


def test_a_retry_whose_run_is_gone_is_refused_and_changes_nothing(study):
    run_id = _launch(study)
    _ended(study, run_id, "cancelled")
    _detect_again(study)
    gone = study.get_recording("recording_001")
    recording_store.remove_run_entry(gone.dir, "detection_runs", "det_01")
    before = runs_store.read_run(study.dir, run_id)

    with pytest.raises(ValueError, match="recording_001: ValueError: .*'det_01'"):
        study.retry_run(run_id)
    assert runs_store.read_run(study.dir, run_id) == before


def test_a_retry_of_a_run_made_before_the_record_kept_them_chooses_at_the_click(
    study, jobs, added, monkeypatch
):
    """An older record says only the settings. The retry is a click like a launch: it
    chooses then, keeps what it chose, and what is made after it is not read."""
    run_id = _launch(study)
    record = runs_store.read_run(study.dir, run_id)
    del record["upstream_runs"]
    runs_store.write_run(study.dir, run_id, {**record, "status": "failed"})
    old = runs_store.read_run(study.dir, run_id)

    study.retry_run(run_id)
    _detect_again(study)
    # Removed from the queue again: the record is put back as it was.
    queued = runs_store.read_run(study.dir, run_id)
    study._put_run_back(run_id, added[-1]["record_before"])
    assert runs_store.read_run(study.dir, run_id) == old

    runs_store.write_run(study.dir, run_id, queued)
    _start(study, run_id, monkeypatch)
    assert _read(jobs) == dict.fromkeys(_RECORDINGS, "det_01")


@pytest.mark.parametrize("kept", [True, False], ids=["names its runs", "older"])
@pytest.mark.parametrize("ends", ["refused", "removed"])
def test_a_retry_that_does_not_run_leaves_the_runs_it_reads_as_they_were(
    study, added, monkeypatch, ends, kept
):
    """A retry the queue refuses writes back the whole record it read; one that is
    removed from the queue has only what its entry kept. Both put ``upstream_runs`` back
    to what it was, or to nothing for a record made before there was one."""
    run_id = _launch(study)
    _ended(study, run_id, "failed", recording_002={"run_id": None, "status": "failed"})
    record = {**runs_store.read_run(study.dir, run_id), "error": "it failed"}
    if not kept:
        del record["upstream_runs"]
    runs_store.write_run(study.dir, run_id, record)
    before = runs_store.read_run(study.dir, run_id)
    _detect_again(study)

    if ends == "refused":

        def refuse(run_dir, entry, *, code) -> str:
            asked = runs_store.read_run(study.dir, run_id)
            assert ("upstream_runs" in asked, "error" in asked) == (True, False)
            raise QueueRefusedError("the queue refused it")

        monkeypatch.setattr(local, "add_run", refuse)
        with pytest.raises(QueueRefusedError, match="the queue refused it"):
            study.retry_run(run_id)
    else:
        study.retry_run(run_id)
        assert "upstream_runs" in runs_store.read_run(study.dir, run_id)
        study._put_run_back(run_id, added[-1]["record_before"])
        before.pop("error")  # in no other place once the retry is in the queue

    assert runs_store.read_run(study.dir, run_id) == before


def test_a_recording_a_restart_cut_off_runs_again_on_the_same_run(
    study, jobs, monkeypatch
):
    """The next coordinator settles the cut-off recording and starts it again, with a
    newer match there by then."""
    run_id = _launch(study)
    _ended(
        study,
        run_id,
        "running",
        recording_001={"run_id": "track_01", "status": "running"},
    )
    _detect_again(study)

    record = _start(study, run_id, monkeypatch)

    assert _read(jobs) == dict.fromkeys(_RECORDINGS, "det_01")
    assert record["status"] == "complete"


def test_a_start_whose_record_names_no_run_fails_and_looks_nothing_up(
    study, jobs, monkeypatch
):
    """No launch writes such a record. If one is there all the same, a match exists
    and is not guessed at."""
    run_id = _launch(study)
    record = runs_store.read_run(study.dir, run_id)
    del record["upstream_runs"]
    runs_store.write_run(study.dir, run_id, record)

    ended = _start(study, run_id, monkeypatch)

    assert jobs == []
    assert ended["per_recording"]["recording_001"]["error"] == (
        "ValueError: this run's record does not say which detection run of recording "
        "'recording_001' it was launched with; start a new run"
    )


def test_the_shared_settings_are_resolved_on_the_runs_that_will_be_read(
    study, monkeypatch
):
    """A launch reads every recording before its check reads them again, which can take
    minutes. A run finished in between is read by neither step."""
    module = PROCESSING_MODULES["tracking"]
    asked = {}

    def shared(experiment_dir, ids, config, on_recording=None, *, upstream_runs):
        asked.update(
            {recording_id: upstream_runs(recording_id) for recording_id in ids}
        )
        _detect_again(study)
        return config

    monkeypatch.setattr(module, "resolve_shared_config", shared)
    run_id = _launch(study)
    assert asked == dict.fromkeys(_RECORDINGS, {"detection_run_id": "det_01"})
    assert runs_store.read_run(study.dir, run_id)["upstream_runs"] == asked


@pytest.mark.parametrize(
    "module_id",
    sorted(
        module_id
        for module_id, module in PROCESSING_MODULES.items()
        if module.lineage_ref is not None or module.aux_refs
    ),
)
def test_every_run_a_module_builds_on_is_read_as_it_was_chosen(module_id):
    """The lineage parent and each auxiliary input alike. Nothing is looked up: the
    function is given no recording to look in."""
    module = PROCESSING_MODULES[module_id]
    refs = [r for r in (module.lineage_ref, *module.aux_refs) if r is not None]
    spec = {"module": "x", "identity": {}, "parent": {"root": True}}
    chosen = {ref_field: f"{upstream}_07" for upstream, ref_field in refs}
    config = {f"{upstream}_spec": spec for upstream, _ in refs}
    assert (
        run_spec.with_upstream_runs(module, "recording_001", dict(config), chosen)
        == chosen
    )
    for upstream, ref_field in refs:
        rest = {ref: run for ref, run in chosen.items() if ref != ref_field}
        with pytest.raises(ValueError, match=f"which {upstream} run of recording"):
            run_spec.with_upstream_runs(module, "recording_001", dict(config), rest)
        # An input the run was launched without stays absent: nothing is chosen for it.
        without = {f"{upstream}_spec": dict(run_spec.ROOT_SPEC)}
        assert run_spec.with_upstream_runs(module, "recording_001", without, {}) == {
            ref_field: None
        }


# --------------------------------------------------------------------------- #
# nothing after the launch looks a run up by its settings
# --------------------------------------------------------------------------- #
#: What finds a recording's run by its settings, as the recording is at that moment.
_LOOKUPS = frozenset(
    {
        "choose_upstream_runs",
        "resolve_spec_for_recording",
        "resolve_spec_in_recording",
    }
)

#: Who may call one, by module and function, and why it is no start of a waiting run.
_MAY_LOOK_UP = {
    (
        "api/experiment.py",
        "of",
    ): "_UpstreamRuns: the launch's one choice, which it keeps",
    ("api/run_spec.py", "choose_upstream_runs"): "the choice itself",
    ("api/run_spec.py", "resolve_spec_for_recording"): "the same, for a form",
    ("api/run_spec.py", "resolve_analysis_selection"): "an analysis's launch",
    ("api/run_spec.py", "_resolve_across_specs"): "an analysis's launch",
    ("pipeline/location_analysis.py", "_resolve_keypoints"): "an analysis's launch",
}


def lookups(source: str) -> list[str]:
    """The functions of a module's source that call one of ``_LOOKUPS``, each once."""
    found = []

    def visit(node, function: str) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function = node.name
        if isinstance(node, ast.Call):
            called = node.func
            name = getattr(called, "attr", None) or getattr(called, "id", None)
            if name in _LOOKUPS and function not in found:
                found.append(function)
        for child in ast.iter_child_nodes(node):
            visit(child, function)

    visit(ast.parse(source), "")
    return found


def test_only_a_launch_looks_a_run_up_by_its_settings():
    root = pathlib.Path(api_recording.__file__).parents[1]
    found = {
        (path.relative_to(root).as_posix(), function)
        for path in root.rglob("*.py")
        if "gui" not in path.relative_to(root).parts  # a form shows; it starts nothing
        for function in lookups(path.read_text(encoding="utf-8-sig"))
    }
    assert found == set(_MAY_LOOK_UP)


def test_the_lookup_scan_would_catch_a_start_that_looks_one_up():
    planted = """
class Recording:
    def _start(self, module, config):
        chosen = run_spec.choose_upstream_runs(module, self.dir, data, config)

    def _quiet(self):
        return with_upstream_runs(module, "r", config, {})
"""
    assert lookups(planted) == ["_start"]
    assert lookups("def begin():\n    return resolve_spec_in_recording(d, 'x', s)") == [
        "begin"
    ]
