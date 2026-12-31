"""Deleting a run: its output in every recording and its own folder, or none of it.

The class is in ``tests/storage/test_removal.py`` (#295). A run is the item that is more than
one folder: a refusal at the last recording used to leave the ones before it deleted, and
their entries gone from ``recording.yaml``.
"""

import contextlib
import functools
import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from detail.api._runner_modules import PIPELINE_RUNNERS
from detail.api.experiment import Experiment
from detail.core.errors import ItemInUseError
from detail.executor.runners import PROCESSING_MODULES
from detail.executor.runners import import_runner_modules
from detail.storage import analysis_runs
from detail.storage import recording as recording_store
from detail.storage import removal
from detail.storage import runs

import_runner_modules(PIPELINE_RUNNERS)


@pytest.fixture
def held(monkeypatch):
    """``with held(file):`` keeps every folder above ``file`` from moving, as a program that
    has it open does on Windows."""

    @contextlib.contextmanager
    def hold(file: Path):
        if os.name == "nt":
            with open(file, "rb"):
                yield
            return
        real = os.rename
        original = Path(file)

        def rename(src, dst):
            if Path(src) == original or Path(src) in original.parents:
                raise PermissionError(13, "open elsewhere", str(src))
            real(src, dst)

        with monkeypatch.context() as patched:
            patched.setattr(removal.os, "rename", rename)
            yield

    return hold


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(removal, "RETRY_S", 0.2)


def _files(root: Path) -> list[str]:
    """Every file under ``root`` but the ones that name a computer or a counter."""
    return sorted(
        rel
        for p in root.rglob("*")
        if p.is_file()
        and not (rel := p.relative_to(root).as_posix()).startswith(".lock")
        and not p.name.startswith(".ids")
        and not p.name.endswith(".lock")
    )


def _aside(root: Path) -> list[str]:
    return sorted(p.name for p in root.rglob("*") if removal.is_moved_aside(p.name))


# --- a run, which is a folder in every recording and one of its own ----------- #
def _run(proj, n: int = 3) -> tuple[list[Path], Path]:
    module = PROCESSING_MODULES["detection"]
    outputs, per = [], {}
    for i in range(n):
        recording = proj.create_recording(f"rec {i}")
        data = recording_store.read_recording(recording.dir)
        data.setdefault(module.runs_key, []).append(
            {"id": "det_01", "status": "complete"}
        )
        recording_store.write_recording(recording.dir, data)
        out = recording.dir / module.output_path("det_01").rstrip("/")
        out.mkdir(parents=True)
        (out / "job.json").write_text(
            json.dumps({"schema_version": 1, "status": "complete"}), encoding="utf-8"
        )
        outputs.append(out)
        per[recording.id] = {"run_id": "det_01", "status": "complete"}
    runs.write_run(
        proj.dir,
        "run_001",
        {
            "id": "run_001",
            "module_id": "detection",
            "recording_ids": list(per),
            "config": {},
            "per_recording": per,
            "status": "complete",
            "created_at": "2026-01-01T00:00:00Z",
        },
    )
    return outputs, runs.run_dir(proj.dir, "run_001")


def _entries(proj) -> list[str]:
    key = PROCESSING_MODULES["detection"].runs_key
    return [
        e["id"]
        for r in proj.recordings
        for e in recording_store.read_recording(r.dir).get(key, [])
    ]


@pytest.mark.parametrize("where", ["the last recording's output", "the run's folder"])
def test_a_run_with_one_file_open_keeps_every_recordings_output(tmp_path, held, where):
    """A refusal at the last recording used to leave the ones before it deleted."""
    proj = Experiment.create("p", tmp_path)
    outputs, own = _run(proj)
    before = _files(proj.dir)
    file = own / "run.yaml" if where == "the run's folder" else outputs[-1] / "job.json"

    with held(file):
        with pytest.raises(ItemInUseError, match="Nothing was deleted"):
            proj.delete_run("run_001")

    assert _files(proj.dir) == before
    assert _entries(proj) == ["det_01"] * 3
    assert _aside(proj.dir) == []

    proj.delete_run("run_001")
    assert not own.exists() and not any(o.exists() for o in outputs)
    assert _entries(proj) == [] and _aside(proj.dir) == []


def test_a_failed_record_update_puts_the_outputs_back(tmp_path, monkeypatch):
    proj = Experiment.create("p", tmp_path)
    outputs, own = _run(proj)
    real = recording_store.remove_run_entry
    calls = []

    def second_fails(*args):
        calls.append(1)
        if len(calls) == 2:
            raise OSError("disk full")
        return real(*args)

    monkeypatch.setattr(recording_store, "remove_run_entry", second_fails)
    with pytest.raises(OSError, match="disk full"):
        proj.delete_run("run_001")
    assert own.is_dir() and all(o.is_dir() for o in outputs)

    monkeypatch.setattr(recording_store, "remove_run_entry", real)
    proj.delete_run("run_001")
    assert _entries(proj) == [] and _aside(proj.dir) == []


def test_a_run_folder_opened_at_the_last_moment_stays_listed(tmp_path, monkeypatch):
    """The run's own folder agreed to go, then something opened it: its outputs are gone,
    the message says so, and the run is still there to delete."""
    proj = Experiment.create("p", tmp_path)
    outputs, own = _run(proj)
    real = os.rename
    asked = []

    def rename(src, dst):
        if Path(src) == own:
            asked.append(1)
            if len(asked) > 1:
                raise PermissionError(13, "open elsewhere", str(src))
        real(src, dst)

    with monkeypatch.context() as patched:
        patched.setattr(removal.os, "rename", rename)
        with pytest.raises(ItemInUseError) as refused:
            proj.delete_run("run_001")
    assert "but not run run_001 itself" in str(refused.value)
    assert "Nothing was deleted" not in str(refused.value)
    assert [r["id"] for r in proj.processing_runs] == ["run_001"]
    assert _aside(proj.dir) == []
    proj.delete_run("run_001")
    assert proj.processing_runs == [] and not own.exists()


# --- a delete whose process dies ---------------------------------------------- #
_DIES = """
    import os, sys
    from pathlib import Path
    from detail.api._runner_modules import PIPELINE_RUNNERS
    from detail.executor.runners import import_runner_modules
    import_runner_modules(PIPELINE_RUNNERS)
    from detail.api.experiment import Experiment
    from detail.storage import recording as recording_store
    real, calls = recording_store.remove_run_entry, []
    def dies(*args):
        calls.append(1)
        if len(calls) == int(sys.argv[2]):
            os._exit(7)
        return real(*args)
    recording_store.remove_run_entry = dies
    Experiment(Path(sys.argv[1])).delete_run("run_001")
"""


@pytest.mark.parametrize("at", [1, 3])
def test_a_run_whose_delete_died_stays_listed_and_can_be_deleted(tmp_path, at):
    proj = Experiment.create("p", tmp_path)
    outputs, own = _run(proj)
    died = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(_DIES), str(proj.dir), str(at)],
        cwd=Path(removal.__file__).resolve().parents[2],
        capture_output=True,
        text=True,
    )
    assert died.returncode == 7, died.stderr
    assert not any(o.exists() for o in outputs) and len(_aside(proj.dir)) == 3

    again = Experiment.open(proj.dir)
    assert [r["id"] for r in again.processing_runs] == ["run_001"]
    assert len(again.recordings) == 3
    again.delete_run("run_001")
    assert again.processing_runs == [] and _entries(again) == []
    assert _aside(proj.dir) == []


# --- what else walks an experiment --------------------------------------------- #
def test_a_moved_folder_is_in_no_listing_bundle_or_check(tmp_path):
    from detail.api import file_check
    from detail.storage import export

    proj = Experiment.create("p", tmp_path)
    outputs, own = _run(proj)
    folder = analysis_runs.analysis_dir(proj.dir, "x_01")
    folder.mkdir(parents=True)
    analysis_runs.write_analysis_yaml(folder, {"id": "x_01", "status": "complete"})
    packed = functools.partial(
        export._included_files, proj.dir, include_video=True, include_datasets=True
    )
    clean = packed()
    for each, state in ((folder, "removing"), (outputs[0], "removed")):
        holder = each.with_name(f".{state}-{each.name}-abc123")
        holder.mkdir()
        shutil.copytree(each, holder / each.name)
    recording = proj.recordings[0].dir
    holder = recording.with_name(f".removing-{recording.name}-abc123")
    shutil.copytree(recording, holder / recording.name)

    assert [r.id for r in proj.analysis_runs] == ["x_01"]
    assert len(proj.recordings) == 3
    assert packed() == clean
    assert not [p for p in file_check._walk(proj.dir) if "abc123" in p]
