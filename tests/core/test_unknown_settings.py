"""A reader never drops, or stops on, a setting it does not know: it names it.

The class: **a typed reader that silently drops, or stops on, a member it does not
know.** A job's ``from_dict`` that picks its fields by name reads a job a newer Detail
wrote and quietly runs it without the new setting; one that builds its class with
``cls(**d)`` stops on the same job with a raw ``TypeError``; and a config model ignores
an unknown key, so a "Start from" or a retry of a newer run would run with the older
default. Nothing is wrong at the line where any of these is written, and every test that
writes a job with today's writer and reads it with today's reader passes.

The rule (``DESIGN_PLAN.md`` §2 *Closed and open parts*): every ``from_dict`` of a stored
dataclass calls ``records.check_keys``, which raises ``NewerFormatError`` naming the key;
keys only older shapes had are listed on the class as ``RETIRED_KEYS`` and accepted; and
every module a run record's settings can name lists them in ``stored_config_members()``,
which ``records.check_config`` checks when the settings are used.

Each sweep is data-driven over a registry (the job types, the progress events, the
modules), so a new member is covered the day it is registered, and each has a planted
case that shows it can fail.

The inverse is the same bug: a key only an older Detail wrote, refused as a newer one's.
Such keys are retired, by name, on the class that reads them, and a reader that builds
with ``cls(**d)`` builds from what ``check_keys`` returns, which leaves them out. The
older keys here are ones real experiments made before the samples hold.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import pathlib

import pytest
import yaml

from detail.configs.describe import iter_config_models
from detail.core import dataclasses as core
from detail.core import records
from detail.core.errors import NewerFormatError
from detail.executor import runners
from tests.stored_samples import place

_PKG = pathlib.Path(__file__).resolve().parents[2] / "detail"

iter_config_models()  # imports every runner module, which registers its job type

JOB_TAGS = sorted(core._JOB_TYPES)
EVENT_TAGS = sorted(core._PROGRESS_EVENT_TYPES)
MODULES = sorted(
    [("processing_run", name) for name in runners.PROCESSING_MODULES]
    + [("analysis_run", name) for name in runners.ANALYSIS_MODULES]
)


@pytest.fixture(scope="module", params=place.set_names())
def placed(request, tmp_path_factory):
    """Each stored sample set in turn: real stored jobs and settings of every type."""
    name = request.param
    return place.place_set(name, tmp_path_factory.mktemp("set") / name)


@pytest.fixture(scope="module")
def stored_jobs(placed) -> dict[str, dict]:
    """One stored job per type, as ``job.json`` holds it (with its ``type`` tag)."""
    found: dict[str, dict] = {}
    for path in sorted(placed.rglob("job.json")):
        job = json.loads(path.read_text(encoding="utf-8-sig")).get("job") or {}
        found.setdefault(job.get("type"), job)
    return found


def _refused(call, key: str, owner: str) -> None:
    with pytest.raises(NewerFormatError) as refused:
        call()
    assert str(refused.value) == (
        "This run was made by a newer Detail. Update Detail to open it."
    )
    assert refused.value.detail == f"{owner}: unknown setting '{key}'"


# --------------------------------------------------------------------------- #
# jobs
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("tag", JOB_TAGS)
def test_a_job_refuses_a_setting_it_does_not_know(stored_jobs, tag):
    assert tag in stored_jobs, f"no stored sample holds a {tag!r} job"
    stored = stored_jobs[tag]
    cls = core._JOB_TYPES[tag]
    assert isinstance(core.job_from_dict(stored), cls)  # the stored one reads
    newer = {**stored, "not_a_setting": 1}
    _refused(lambda: core.job_from_dict(newer), "not_a_setting", cls.__name__)
    untagged = {k: v for k, v in newer.items() if k != "type"}
    _refused(lambda: cls.from_dict(untagged), "not_a_setting", cls.__name__)


@pytest.mark.parametrize("tag", JOB_TAGS)
def test_a_job_writes_only_keys_its_reader_knows(stored_jobs, tag):
    """The other direction: a key ``to_dict`` writes and ``check_keys`` does not know
    would make every job this Detail writes unreadable by this Detail."""
    cls = core._JOB_TYPES[tag]
    written = core.job_to_dict(core.job_from_dict(stored_jobs[tag]))
    # "type" is the union's tag beside the fields; `job_from_dict` takes it off first.
    records.check_keys({k: v for k, v in written.items() if k != "type"}, cls)


def test_a_retired_key_is_accepted():
    retired = {
        cls: cls.RETIRED_KEYS
        for cls in core._JOB_TYPES.values()
        if getattr(cls, "RETIRED_KEYS", None)
    }
    assert retired, "no job class lists a retired key; this test has nothing to check"
    for cls, keys in retired.items():
        records.check_keys(dict.fromkeys(keys), cls)
        _refused(
            lambda: records.check_keys({**dict.fromkeys(keys), "later": 1}, cls),
            "later",
            cls.__name__,
        )


def _class_built_readers(stored_jobs) -> list[tuple[type, object, dict]]:
    """``(class, read, a stored mapping)`` for every reader that builds its class with
    ``cls(**d)``, where an accepted key would still stop the constructor."""
    compute = stored_jobs["detection"]["compute"]
    out = [
        (core.ComputeTarget, core.ComputeTarget.from_dict, compute),
        (
            core.LabelingClass,
            core.LabelingClass.from_dict,
            stored_jobs["labeling"]["classes"][0],
        ),
    ]
    for tag in ("keypoint_detect", "keypoint_track"):
        cls = core._JOB_TYPES[tag]
        untagged = {k: v for k, v in stored_jobs[tag].items() if k != "type"}
        out.append((cls, cls.from_dict, untagged))
    for tag, cls in sorted(core._PROGRESS_EVENT_TYPES.items()):
        stored = {"type": tag, **{f.name: None for f in dataclasses.fields(cls)}}
        out.append((cls, core.progress_event_from_dict, stored))
    return out


def test_a_retired_key_never_reaches_a_constructor(stored_jobs, monkeypatch):
    """A key a class retires is accepted by ``check_keys`` and must then be left out of
    ``cls(**d)``: a reader that checked and built from the stored mapping as it was would
    stop on the key it had just accepted, with the raw ``TypeError``."""
    for cls, read, stored in _class_built_readers(stored_jobs):
        monkeypatch.setattr(cls, "RETIRED_KEYS", frozenset({"gone"}), raising=False)
        assert isinstance(read({**stored, "gone": 1}), cls), cls.__name__


def test_an_older_detection_run_reads(stored_jobs, placed):
    """A detection run made before the public repository, as a real experiment holds it: its
    job has a per-class threshold override and an end time, its compute target names a
    remote machine, and its settings hold the override and a teacher window. Each is an
    older Detail's key, and was refused as a newer one's until its class retired it."""
    stored = stored_jobs["detection"]
    older = {
        **stored,
        "class_conf_thresholds": {"Mouse": 0.5},
        "t_end_ns": None,
        "compute": {**stored["compute"], "remote_target": None},
    }
    assert isinstance(core.job_from_dict(older), core.DetectionJob)
    for path, format, record in _stored_runs(placed):
        if record["module_id"] == "detection":
            config = {
                **record["config"],
                "class_conf_thresholds": {"Mouse": 0.5},
                "teacher_window_s": None,
            }
            runners.check_stored_settings({**record, "config": config}, format, path)
            return
    pytest.fail("no stored sample holds a detection run")


def test_the_parts_of_a_job_refuse_an_unknown_key(stored_jobs):
    prompt = stored_jobs["detection"]["prompt"]
    compute = stored_jobs["detection"]["compute"]
    assert core.Prompt.from_dict(prompt).targets
    _refused(
        lambda: core.Prompt.from_dict({**prompt, "negative": []}), "negative", "Prompt"
    )
    target = {**prompt["targets"][0], "weight": 2.0}
    _refused(
        lambda: core.Prompt.from_dict({"targets": [target]}), "weight", "PromptTarget"
    )
    assert core.ComputeTarget.from_dict(compute).backend == compute["backend"]
    _refused(
        lambda: core.ComputeTarget.from_dict({**compute, "node": "a"}),
        "node",
        "ComputeTarget",
    )
    labeling = stored_jobs["labeling"]["classes"][0]
    assert core.LabelingClass.from_dict(labeling)
    _refused(
        lambda: core.LabelingClass.from_dict({**labeling, "color": "red"}),
        "color",
        "LabelingClass",
    )


@pytest.mark.parametrize("tag", EVENT_TAGS)
def test_a_progress_event_refuses_a_key_it_does_not_know(tag):
    cls = core._PROGRESS_EVENT_TYPES[tag]
    stored = {"type": tag, **{f.name: None for f in dataclasses.fields(cls)}}
    assert isinstance(core.progress_event_from_dict(stored), cls)
    _refused(
        lambda: core.progress_event_from_dict({**stored, "gpu_w": 310}),
        "gpu_w",
        cls.__name__,
    )


# --------------------------------------------------------------------------- #
# every from_dict in the package
# --------------------------------------------------------------------------- #
_KEEPS = "keeps what it does not know in `extra` and writes it back (an open part)"
_FILE = "read from a record whose closed parts the record doorway already checked"

#: A ``from_dict`` that does not call ``check_keys``, and why that is right.
UNCHECKED_READERS = {
    "core/examples.py::ExampleMark": _KEEPS,
    "core/examples.py::ExampleFrame": _KEEPS,
    "core/examples.py::ExampleSet": _KEEPS,
    "core/skeleton.py::Skeleton": (
        "a skeleton a person may hand in: its own reader names an unknown key"
    ),
    "core/dataclasses.py::CheckResult": "a readiness result, never stored",
    "storage/query_runs.py::Behavior": _FILE,
    "storage/query_runs.py::QueryState": _FILE,
    "storage/run_labels.py::LabelOrigin": _FILE,
    "storage/temporal_runs.py::TemporalClusteringState": _FILE,
}


def unchecked_readers(source: str, rel: str) -> list[str]:
    """Classes in ``source`` whose ``from_dict`` never calls ``check_keys``."""
    out = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.ClassDef):
            continue
        for item in node.body:
            if isinstance(item, ast.FunctionDef) and item.name == "from_dict":
                calls = {
                    call.func.attr
                    for call in ast.walk(item)
                    if isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Attribute)
                }
                if "check_keys" not in calls:
                    out.append(f"{rel}::{node.name}")
    return out


def _all_unchecked() -> list[str]:
    found = []
    for path in sorted(_PKG.rglob("*.py")):
        rel = path.relative_to(_PKG).as_posix()
        found += unchecked_readers(path.read_text(encoding="utf-8-sig"), rel)
    return found


def test_every_from_dict_checks_its_keys_or_says_why_not():
    assert sorted(set(_all_unchecked()) - set(UNCHECKED_READERS)) == []


def test_every_excused_reader_still_exists_unchecked():
    assert sorted(set(UNCHECKED_READERS) - set(_all_unchecked())) == []


def test_the_scan_would_catch_a_reader_that_drops_unknown_keys():
    planted = (
        "class StrideJob:\n"
        "    @classmethod\n"
        "    def from_dict(cls, d):\n"
        "        return cls(job_id=d['job_id'], stride=d.get('stride', 1))\n"
    )
    assert unchecked_readers(planted, "pipeline/x.py") == ["pipeline/x.py::StrideJob"]
    checked = planted.replace(
        "        return cls(", "        records.check_keys(d, cls)\n        return cls("
    )
    assert unchecked_readers(checked, "pipeline/x.py") == []


# --------------------------------------------------------------------------- #
# a run's stored settings, closed by its module
# --------------------------------------------------------------------------- #
def _module(format: str, name: str):
    return runners.settings_module(format, name)


@pytest.mark.parametrize("format, name", MODULES)
def test_a_module_names_its_stored_settings_and_refuses_another(format, name):
    module = _module(format, name)
    members = module.stored_config_members()
    assert (
        members
    ), f"{name} declares no stored settings: every stored run would be refused"
    part = "params" if format == "analysis_run" else "config"
    record = {"id": "r_01", "module_id": name, part: dict.fromkeys(members)}
    runners.check_stored_settings(record, format, "r_01")
    record[part]["not_a_setting"] = 1
    with pytest.raises(NewerFormatError) as refused:
        runners.check_stored_settings(record, format, "r_01")
    assert refused.value.detail == f"r_01: unknown setting '{part}.not_a_setting'"


def _stored_runs(placed):
    for file_name, format in (
        ("run.yaml", "processing_run"),
        ("analysis.yaml", "analysis_run"),
    ):
        for path in sorted(placed.rglob(file_name)):
            record = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
            if isinstance(record, dict) and "module_id" in record:
                yield path, format, record


def test_every_stored_run_passes_its_modules_settings_check(placed):
    """The looping read over the samples: no setting a released Detail stored is one
    this Detail would call unknown. A run of a module since removed is refused before
    its settings are read."""
    checked, removed = set(), set()
    for path, format, record in _stored_runs(placed):
        if _module(format, record["module_id"]) is None:
            with pytest.raises(ValueError, match="this Detail has no such module"):
                runners.check_stored_settings(record, format, path)
            removed.add(record["module_id"])
            continue
        runners.check_stored_settings(record, format, path)
        checked.add((format, record["module_id"]))
    assert checked == set(MODULES), "a module with no stored run in the samples"
    assert removed == {"query_eval"}


def test_a_module_that_declares_no_outside_keys_would_be_caught(placed, monkeypatch):
    """The negative case: detection as it would be if it forgot ``prompt`` and
    ``compute``, the keys its stored config holds beside the model."""
    module = runners.PROCESSING_MODULES["detection"]
    monkeypatch.setattr(type(module), "config_keys_outside_model", frozenset())
    refused = []
    for path, format, record in _stored_runs(placed):
        if record["module_id"] == "detection":
            with pytest.raises(NewerFormatError) as error:
                runners.check_stored_settings(record, format, path)
            refused.append(error.value.detail.rpartition("'config.")[2])
    assert refused and set(refused) <= {"prompt'", "compute'", "weights_source'"}
