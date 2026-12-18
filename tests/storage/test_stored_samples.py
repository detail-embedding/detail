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
- **Samples coverage**: every file of every set matches exactly one line of the table of
  formats (``core/formats.py``); every saved shape has its ``ShapeChange`` and every
  ``ShapeChange`` its saved shape and a set holding a file of it; and every member a closed
  part lists appears in a stored sample. So a line nobody can show a file for, and a file
  no line describes, both fail here.

No test here builds samples or starts an executor run.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
import zipfile

import pytest
import yaml

from detail.core import format_members
from detail.core import formats
from detail.storage import format_shapes
from scripts import build_stored_samples as build
from tests.stored_samples import place
from tests.stored_samples import shapes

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


# --------------------------------------------------------------------------- #
# Samples coverage: the sets and the table of formats describe the same files.
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module", params=SETS)
def placed(request, tmp_path_factory):
    """One set, placed once for this module's read-only tests."""
    return place.place_set(
        request.param, tmp_path_factory.mktemp("set") / request.param
    )


def test_every_file_matches_exactly_one_line(placed):
    _, unplaced = shapes.units(placed)
    assert unplaced == [], (
        "files the table of formats does not place exactly once; every kind of file "
        "Detail writes has one line in core/formats.py"
    )


def saved_shape_gaps(table: dict[str, formats.Format]) -> list[str]:
    """Shape changes with no saved shape or no set, and saved shapes with no change."""
    out = []
    expected = set()
    for name, row in table.items():
        for change in row.shapes:
            path = shapes.shape_path(name, change)
            expected.add(path)
            if not path.is_file():
                out.append(f"{name} {change.number}.{change.revision}: no saved shape")
            if change.sample_set not in SETS:
                out.append(
                    f"{name} {change.number}.{change.revision}: its sample set "
                    f"{change.sample_set!r} is not a committed set"
                )
    for path in sorted(shapes.SHAPES_DIR.glob("*/*.json")):
        if path not in expected:
            out.append(f"{path.parent.name}/{path.name}: no ShapeChange has this shape")
    return out


def test_every_shape_change_has_its_saved_shape_and_its_set():
    assert saved_shape_gaps(formats.FORMATS) == []


def test_a_shape_change_with_no_saved_shape_is_reported():
    row = formats.get("track_record")
    added = formats.ShapeChange(1, 2, "a planted change", sample_set="v9.9.9")
    planted = {
        **formats.FORMATS,
        row.name: dataclasses.replace(row, shapes=(*row.shapes, added)),
    }
    assert saved_shape_gaps(planted) == [
        "track_record 1.2: no saved shape",
        "track_record 1.2: its sample set 'v9.9.9' is not a committed set",
    ]
    without = {
        name: row for name, row in formats.FORMATS.items() if name != "comparison"
    }
    assert saved_shape_gaps(without) == [
        "comparison/1.1.json: no ShapeChange has this shape"
    ]


def test_every_shape_change_has_a_file_in_its_set(placed):
    held = set(shapes.derive_set(placed))
    wanted = {
        name
        for name, row in formats.FORMATS.items()
        if any(change.sample_set == placed.name for change in row.shapes)
    }
    assert (
        wanted - held == set()
    ), "shape changes whose set holds no file of that format"


def closed_members_never_stored(
    table: dict[str, formats.Format],
    held: dict[str, dict[str, dict]],
    excused: dict[str, dict[str, frozenset[str]]],
) -> list[str]:
    """Members a closed part lists that no stored sample holds, apart from ``excused``."""
    out = []
    for name, row in table.items():
        stored = shapes.stored_parts(row, held.get(name, {}))
        for part, members in row.closed.items():
            missing = members - stored.get(part, set())
            missing -= excused.get(name, {}).get(part, frozenset())
            out += [f"{name} {part or 'top level'}: {m}" for m in sorted(missing)]
    return out


def excused_members_a_sample_holds(
    held: dict[str, dict[str, dict]],
    excused: dict[str, dict[str, frozenset[str]]],
) -> list[str]:
    """Members listed as in no sample that a sample does hold: a stale excuse."""
    out = []
    for name, by_part in excused.items():
        stored = shapes.stored_parts(formats.get(name), held.get(name, {}))
        for part, members in by_part.items():
            found = members & stored.get(part, set())
            out += [f"{name} {part or 'top level'}: {m}" for m in sorted(found)]
    return out


def test_every_closed_member_appears_in_a_stored_sample(placed):
    """...or is listed in ``format_members.NOT_IN_A_SAMPLE``, which only comes down."""
    held = shapes.derive_set(placed)
    excused = format_members.NOT_IN_A_SAMPLE
    assert closed_members_never_stored(formats.FORMATS, held, excused) == []
    assert excused_members_a_sample_holds(held, excused) == []
    assert sum(len(m) for by in excused.values() for m in by.values()) <= 62


def test_a_closed_member_no_sample_holds_is_reported(placed):
    row = formats.get("frame_view")
    closed = {"arrays": row.closed["arrays"] | {"confidence"}}
    planted = {**formats.FORMATS, row.name: dataclasses.replace(row, closed=closed)}
    held = shapes.derive_set(placed)
    excused = format_members.NOT_IN_A_SAMPLE
    assert closed_members_never_stored(planted, held, excused) == [
        "frame_view arrays: confidence"
    ]
    nested = formats.get("recording_record")
    closed = {**nested.closed, "video": nested.closed["video"] | {"rotation"}}
    planted = {
        **formats.FORMATS,
        nested.name: dataclasses.replace(nested, closed=closed),
    }
    assert closed_members_never_stored(planted, held, excused) == [
        "recording_record video: rotation"
    ]
    assert excused_members_a_sample_holds(
        held, {"recording_record": {"video": frozenset({"files"})}}
    ) == ["recording_record video: files"]


def test_every_part_a_sample_holds_is_named_closed_or_open(placed):
    """No part is left unchecked by accident: each block of each stored file is in its
    line's ``closed`` (with every member the samples hold there) or below a part the line
    names open, is a module's settings (``config_parts``), or is one of
    ``recording.yaml``'s per-entry lists."""
    unnamed = []
    for name, by_key in shapes.derive_set(placed).items():
        row = formats.get(name)
        for part, members in shapes.stored_parts(row, by_key).items():
            listed = row.closed.get(part)
            if listed is None and part in row.open:
                continue  # open, with no members of Detail's own
            if part in format_members.UNCHECKED.get(name, {}):
                continue  # left unchecked on purpose, with its reason
            if listed is None:
                unnamed.append(f"{name} {part or 'top level'}: not named")
            elif members - listed:
                unnamed.append(f"{name} {part}: {sorted(members - listed)} not listed")
    assert unnamed == []


def test_a_shaped_file_is_one_the_shape_code_reads(placed):
    found, _ = shapes.units(placed)
    unread = [
        unit
        for unit, match in found.items()
        if match.format.kind in formats.UNSHAPED_KINDS
        and format_shapes.has_shape(placed / unit, match.format)
    ]
    assert unread == []
