"""The stored sample sets stay complete and frozen (``DESIGN_PLAN.md`` section 28).

The class this guards: **a capability that writes files and has no stored sample**. The
old-data tests read the committed sets, so a module, tracker, importer or method that the
build script never runs is a kind of file no test will ever read back after a change to
its reader. Nothing fails where the capability is added; the gap shows months later, on a
user's old experiment.

- ``test_the_plan_covers_every_registry``: the ids ``SAMPLE_PLAN`` names include every id
  registered, and every id it names exists. A registry member added without a step fails
  here on the day it is added (the planted id below is the negative case).
- A set is frozen: its zip matches the hash in its manifest, and is within the size limits.
- No text file in a set holds a path on any computer, or a credential other than the fake.

No test here builds samples or starts an executor run.
"""

from __future__ import annotations

import hashlib
import re
import zipfile

import pytest
import yaml

from scripts import build_stored_samples as build
from tests.stored_samples import place

#: A drive path or a home folder: what an absolute path on some computer looks like. The
#: placeholder is the one root a set's paths may start from.
ABSOLUTE_PATH = re.compile(
    r"/home/|/Users/|/root/|/tmp/|/var/|(?<![A-Za-z])[A-Za-z]:(?:\\|/(?!/))"
)
#: What a real credential looks like where ``credentials.yaml`` or a record would hold one.
CREDENTIAL = re.compile(r"hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}")

#: The copies Detail keeps of a file a person handed in. Their bytes are that person's, not
#: a format of Detail's: the MedPC session file in the sets is the committed sample
#: (``docs/assets/sample-data/PX22.txt``), whose first line is the path MedPC saved it to
#: on the rig. A set may hold it as it is; nothing Detail writes may hold a path.
INPUT_COPIES = re.compile(r"/streams/[^/]+/raw/")

SETS = place.set_names()


def registered() -> dict[str, set[str]]:
    """Every id of every registry a build must exercise, with the registries filled."""
    from detail.api import exporters
    from detail.configs.describe import iter_config_models
    from detail.core import registries
    from detail.executor import runners
    from detail.storage import notes
    from detail.transforms import constructors

    iter_config_models()  # imports every module that registers a member
    return {
        "PROCESSING_MODULES": set(runners.PROCESSING_MODULES),
        "ANALYSIS_MODULES": set(runners.ANALYSIS_MODULES),
        "TRACKERS": set(registries.TRACKERS),
        "STREAM_IMPORTERS": set(registries.STREAM_IMPORTERS),
        "KEYPOINT_TRACK_METHODS": set(registries.KEYPOINT_TRACK_METHODS),
        "QUERY_METHODS": set(registries.QUERY_METHODS),
        "TEMPORAL_CLUSTER_METHODS": set(registries.TEMPORAL_CLUSTER_METHODS),
        "TOOLS": set(registries.TOOLS),
        "TRAINERS": set(registries.TRAINERS),
        "CONSTRUCTORS": set(constructors.CONSTRUCTORS),
        "EXPORT_TARGETS": {target.id for target in exporters.all_targets()},
        "NOTE_KINDS": set(notes.KINDS),
    }


def planned() -> dict[str, set[str]]:
    """The ids ``SAMPLE_PLAN`` names, by registry."""
    named: dict[str, set[str]] = {}
    for step in build.SAMPLE_PLAN:
        for registry, ids in step.exercises.items():
            named.setdefault(registry, set()).update(ids)
    return named


def gaps(registry_ids: dict[str, set[str]], plan: dict[str, set[str]]) -> list[str]:
    """One line per id registered and not planned, or planned and not registered."""
    found = []
    for registry, ids in sorted(registry_ids.items()):
        named = plan.get(registry, set())
        found += [f"{registry}: no step exercises {i!r}" for i in sorted(ids - named)]
        found += [
            f"{registry}: a step names {i!r}, which is not registered"
            for i in sorted(named - ids)
        ]
    return found


def test_the_plan_covers_every_registry():
    assert gaps(registered(), planned()) == []


def test_a_registered_id_no_step_names_is_reported():
    ids = registered()
    ids["TRACKERS"] = ids["TRACKERS"] | {"planted_tracker"}
    assert gaps(ids, planned()) == ["TRACKERS: no step exercises 'planted_tracker'"]


def test_a_planned_id_that_is_not_registered_is_reported():
    plan = planned()
    plan["TOOLS"] = plan["TOOLS"] | {"removed_tool"}
    assert gaps(registered(), plan) == [
        "TOOLS: a step names 'removed_tool', which is not registered"
    ]


def test_there_is_a_stored_set():
    assert (
        SETS
    ), "tests/stored_samples/ holds no set; the old-data tests would read nothing"


@pytest.mark.parametrize("set_name", SETS)
def test_a_set_is_frozen_and_within_the_limits(set_name):
    zip_path = place.SETS_DIR / f"{set_name}.zip"
    manifest = yaml.safe_load(
        (place.SETS_DIR / f"{set_name}.yaml").read_text(encoding="utf-8-sig")
    )
    data = zip_path.read_bytes()
    assert list(manifest)[0] == "schema_version"
    assert manifest["set"] == set_name
    assert manifest["placeholder"] == place.PLACEHOLDER
    assert hashlib.sha256(data).hexdigest() == manifest["sha256"], (
        f"{zip_path.name} is not the zip its manifest describes. A set is frozen: a "
        "change to what Detail writes adds a new set"
    )
    assert manifest["bytes"] == len(data) <= build.MAX_ZIP_BYTES
    with zipfile.ZipFile(zip_path) as archive:
        assert manifest["files"] == len(archive.namelist()) <= build.MAX_FILES
    # Not held to today's SAMPLE_PLAN: a step taken out later stays in an old set's plan.
    assert manifest["plan"]


def machine_text_in(text: str) -> list[str]:
    """Every absolute path or credential a text holds, with the placeholder's paths left out."""
    found = []
    for number, line in enumerate(text.splitlines(), start=1):
        bare = line.replace(place.PLACEHOLDER, "")
        if ABSOLUTE_PATH.search(bare):
            found.append(f"{number}: an absolute path: {line.strip()[:120]}")
        if CREDENTIAL.search(line):
            found.append(f"{number}: a credential: {line.strip()[:40]}")
    return found


@pytest.mark.parametrize(
    ("line", "kind"),
    [
        ("root: /home/someone/work", "an absolute path"),
        ("source_video: C:\\Users\\someone\\clip.mp4", "an absolute path"),
        ("token: hf_abcdefghijklmnopqrstuvwxyz", "a credential"),
    ],
)
def test_the_scan_finds_a_path_or_a_credential(line, kind):
    assert kind in machine_text_in("schema_version: 1\n" + line + "\n")[0]


def test_the_scan_passes_the_placeholder_and_the_fake_credential():
    text = f"root: {place.PLACEHOLDER}/workspace\ntoken: {build.FAKE_TOKEN}\n"
    assert machine_text_in(text) == []


@pytest.mark.parametrize("set_name", SETS)
def test_no_text_file_holds_a_path_or_a_credential(set_name):
    found = []
    with zipfile.ZipFile(place.SETS_DIR / f"{set_name}.zip") as archive:
        for info in archive.infolist():
            data = archive.read(info)
            if not build.is_text(data) or INPUT_COPIES.search(info.filename):
                continue
            text = data.decode("utf-8")
            found += [f"{info.filename}:{line}" for line in machine_text_in(text)]
            if info.filename.endswith("credentials.yaml"):
                assert build.FAKE_TOKEN in text, info.filename
    assert found == []
