"""A typed reader reads past a key it does not know: it neither stops nor refuses.

The class: **a typed reader that stops on a member it does not know, or a file refused
because it holds one.** A stored dataclass built with ``cls(**d)`` stops with a raw
``TypeError`` on a key the class has no field for. The first fix refused every such key
by name, from lists of what each class and each part of each file may hold; the lists
were taken from the stored samples, so a key only an older Detail wrote, or one written
on a path no sample takes, was refused as a newer Detail's, and real experiments stopped
opening. A false refusal locks a person out of their own data.

The rule (``DESIGN_PLAN.md`` §2 *Members this Detail does not know*): a member this Detail
does not know is read past and kept, and the format's number is what refuses a file. So
every reader that builds its class with ``cls(**d)`` builds from
``records.known_keys(d, cls)``; a reader that picks its fields by name needs nothing.

Each sweep is data-driven over a registry (the job types, the progress events), so a new
member is covered the day it is registered, and the scan and the mechanism each have a
planted case that shows they can fail.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import pathlib

import pytest

from detail.configs.describe import iter_config_models
from detail.core import dataclasses as core
from detail.core import records
from tests.stored_samples import place

_PKG = pathlib.Path(__file__).resolve().parents[2] / "detail"

iter_config_models()  # imports every runner module, which registers its job type

JOB_TAGS = sorted(core._JOB_TYPES)

#: The first sample set that holds a job type added after the first set was built.
FIRST_SET = {"track_clean": "v1.4.0"}
EVENT_TAGS = sorted(core._PROGRESS_EVENT_TYPES)


@pytest.fixture(scope="module", params=place.set_names())
def placed(request, tmp_path_factory):
    """Each stored sample set in turn: real stored jobs of every type."""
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


# --------------------------------------------------------------------------- #
# jobs
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("tag", JOB_TAGS)
def test_a_job_reads_past_a_setting_it_does_not_know(placed, stored_jobs, tag):
    sets = place.set_names()
    if tag in FIRST_SET and sets.index(placed.name) < sets.index(FIRST_SET[tag]):
        assert tag not in stored_jobs, f"{placed.name} holds a {tag!r} job"
        return
    assert tag in stored_jobs, f"no stored sample holds a {tag!r} job"
    stored = stored_jobs[tag]
    cls = core._JOB_TYPES[tag]
    job = core.job_from_dict(stored)
    assert isinstance(job, cls)
    newer = core.job_from_dict({**stored, "not_a_setting": 1})
    assert core.job_to_dict(newer) == core.job_to_dict(job)
    untagged = {k: v for k, v in stored.items() if k != "type"}
    direct = cls.from_dict({**untagged, "not_a_setting": 1})
    assert core.job_to_dict(direct) == core.job_to_dict(job)


def test_an_older_detection_job_reads(stored_jobs):
    """A detection job made before the public repository, as a real experiment holds it:
    a per-class threshold override, an end time, and a compute target naming a remote
    machine. Each is an older Detail's key, and was refused as a newer one's while keys
    were checked against a list."""
    stored = stored_jobs["detection"]
    older = {
        **stored,
        "class_conf_thresholds": {"Mouse": 0.5},
        "t_end_ns": None,
        "compute": {**stored["compute"], "remote_target": None},
    }
    job = core.job_from_dict(older)
    assert core.job_to_dict(job) == core.job_to_dict(core.job_from_dict(stored))


def test_the_parts_of_a_job_read_past_an_unknown_key(stored_jobs):
    prompt = stored_jobs["detection"]["prompt"]
    compute = stored_jobs["detection"]["compute"]
    known = core.Prompt.from_dict(prompt)
    assert known.targets
    assert core.Prompt.from_dict({**prompt, "negative": []}) == known
    target = {**prompt["targets"][0], "weight": 2.0}
    assert len(core.Prompt.from_dict({"targets": [target]}).targets) == 1
    assert core.ComputeTarget.from_dict(
        {**compute, "node": "a"}
    ) == core.ComputeTarget.from_dict(compute)
    labeling = stored_jobs["labeling"]["classes"][0]
    assert core.LabelingClass.from_dict(
        {**labeling, "color": "red"}
    ) == core.LabelingClass.from_dict(labeling)


@pytest.mark.parametrize("tag", EVENT_TAGS)
def test_a_progress_event_reads_past_a_key_it_does_not_know(tag):
    cls = core._PROGRESS_EVENT_TYPES[tag]
    stored = {"type": tag, **{f.name: None for f in dataclasses.fields(cls)}}
    event = core.progress_event_from_dict(stored)
    assert isinstance(event, cls)
    assert core.progress_event_from_dict({**stored, "gpu_w": 310}) == event


def test_known_keys_is_what_keeps_a_class_built_reader_from_stopping(
    stored_jobs, monkeypatch
):
    """The negative case for the mechanism: without ``known_keys`` the same read is the
    raw ``TypeError`` this class of bug began with."""
    compute = {**stored_jobs["detection"]["compute"], "node": "a"}
    assert core.ComputeTarget.from_dict(compute)
    monkeypatch.setattr(records, "known_keys", lambda data, owner, **_: dict(data))
    with pytest.raises(TypeError, match="node"):
        core.ComputeTarget.from_dict(compute)


def test_known_keys_keeps_the_fields_and_drops_the_rest():
    kept = records.known_keys(
        {"backend": "cpu", "device_indices": None, "later": 1}, core.ComputeTarget
    )
    assert kept == {"backend": "cpu", "device_indices": None}
    assert records.known_keys({"a": 1, "b": 2}, core.ComputeTarget, known=["a"]) == {
        "a": 1
    }


# --------------------------------------------------------------------------- #
# every reader in the package that builds its class from the stored mapping
# --------------------------------------------------------------------------- #
#: A reader that unpacks a mapping into its class without ``known_keys``, and why that
#: is right.
_BY_NAME = "unpacks a mapping it built itself from named keys, not the stored one"
UNFILTERED_READERS: dict[str, str] = {
    "pipeline/location_analysis.py::from_dict": _BY_NAME,
    "storage/run_labels.py::from_dict": _BY_NAME,
}


def unfiltered_readers(source: str, rel: str) -> list[str]:
    """``from_dict`` readers in ``source`` that call ``cls(**mapping)`` and never call
    ``known_keys``: an unknown key would stop them with a ``TypeError``."""
    out = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.FunctionDef) or not node.name.endswith("from_dict"):
            continue
        calls = [call for call in ast.walk(node) if isinstance(call, ast.Call)]
        unpacks = any(
            isinstance(call.func, ast.Name)
            and call.func.id == "cls"
            and any(keyword.arg is None for keyword in call.keywords)
            for call in calls
        )
        filtered = any(
            isinstance(call.func, ast.Attribute) and call.func.attr == "known_keys"
            for call in calls
        )
        if unpacks and not filtered:
            out.append(f"{rel}::{node.name}@{node.lineno}")
    return out


def _all_unfiltered() -> list[str]:
    found = []
    for path in sorted(_PKG.rglob("*.py")):
        rel = path.relative_to(_PKG).as_posix()
        found += unfiltered_readers(path.read_text(encoding="utf-8-sig"), rel)
    return [name.rpartition("@")[0] for name in found]


def test_every_class_built_reader_drops_the_keys_it_does_not_know():
    assert sorted(set(_all_unfiltered()) - set(UNFILTERED_READERS)) == []


def test_every_excused_reader_still_exists_unfiltered():
    assert sorted(set(UNFILTERED_READERS) - set(_all_unfiltered())) == []


def test_the_scan_would_catch_a_reader_that_stops_on_an_unknown_key():
    planted = (
        "class StrideJob:\n"
        "    @classmethod\n"
        "    def from_dict(cls, d):\n"
        "        return cls(**d)\n"
    )
    assert unfiltered_readers(planted, "pipeline/x.py") == [
        "pipeline/x.py::from_dict@3"
    ]
    filtered = planted.replace("cls(**d)", "cls(**records.known_keys(d, cls))")
    assert unfiltered_readers(filtered, "pipeline/x.py") == []
    by_name = planted.replace("cls(**d)", "cls(job_id=d['job_id'])")
    assert unfiltered_readers(by_name, "pipeline/x.py") == []
