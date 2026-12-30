"""The stored sample sets stay complete and frozen (``DESIGN_PLAN.md`` section 28).

The class this guards: **a capability that writes files and has no stored sample**. The
old-data tests read the committed sets, so a module, tracker, importer or method that the
build script never runs is a kind of file no test will ever read back after a change to
its reader. Nothing fails where the capability is added; the gap shows months later, on a
user's old experiment.

- ``test_the_plan_covers_every_registry``: the ids ``SAMPLE_PLAN`` names include every id
  registered, and every id it names exists. A registry member added without a step fails
  here on the day it is added (the planted id below is the negative case).
- Which registries are compared is not a hand-kept list. It was one, and it left out the
  four model registries that ``SAMPLE_PLAN`` named and ``DESIGN_PLAN.md`` said were
  compared: a step's ``exercises`` key that nothing compared was skipped without a word.
  Now every registry of ``detail/core/registries.py`` is compared unless ``NOT_COMPARED``
  says why its members write no file, every job type with a runner is compared, and a
  registry a step names that nothing compares is a gap.
- A set is frozen: its zip matches the hash in its manifest, and is within the size limits.
- No text file in a set holds a path on any computer, or a credential other than the fake.
  **A text inside a file read as binary escapes a text scan**: an exported experiment is a
  ``.tar`` or ``.tar.gz``, its ``export.yaml`` records the exporting machine's video roots,
  and the first set carried its builder's folder in three of them, past the build's scan
  and this one. Both now read an archive member by member (``place.texts``), and so do the
  build's placeholder pass and ``place_set`` (``place.rewrite_texts``). Deliberately not
  read inside: zarr chunks, HDF5 (``.h5``, ``.nwb``), ``.npz``, PDF, PNG and MP4. Swept by
  hand for the first set (every zarr string array, every HDF5 string and attribute, every
  ``.npz`` member, every PDF stream): no path in any, and each holds numbers, masks or
  pictures, not records a machine path goes into.
- **Samples coverage**: every file of every set matches exactly one line of the table of
  formats (``core/formats.py``); every saved shape has its ``ShapeChange`` and every
  ``ShapeChange`` its saved shape and a set holding a file of it. So a line nobody can
  show a file for, and a file no line describes, both fail here.

No test here builds samples or starts an executor run.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
import zipfile

import pytest
import yaml

from detail.core import formats
from detail.storage import format_shapes
from detail.storage import records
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


#: The registries of ``detail/core/registries.py`` whose members write no file of their own,
#: so no step has to run them. Every other registry there is compared, a new one included
#: the day it is added.
NOT_COMPARED = {
    "TRANSFORMS": "the steps an input image is made of; the input images, CONSTRUCTORS, "
    "are compared, and an embedding run records its input image, not its steps",
    "CHECKS": "readiness checks: they read an experiment and write nothing",
    "STREAM_CONSUMERS": "callbacks that list the runs built on a stream; they write nothing",
}


def core_registries() -> dict[str, dict]:
    """Every registry ``detail/core/registries.py`` declares, by name."""
    from detail.core import registries

    return {
        name: value
        for name, value in vars(registries).items()
        if name.isupper() and isinstance(value, dict)
    }


def registered() -> dict[str, set[str]]:
    """Every id of every registry a build must exercise, with the registries filled."""
    from detail.api import exporters
    from detail.configs.describe import iter_config_models
    from detail.executor import runners
    from detail.storage import notes
    from detail.transforms import constructors

    iter_config_models()  # imports every module that registers a member
    modules = set(runners.PROCESSING_MODULES) | set(runners.ANALYSIS_MODULES)
    return {
        **{
            name: set(members)
            for name, members in core_registries().items()
            if name not in NOT_COMPARED
        },
        "PROCESSING_MODULES": set(runners.PROCESSING_MODULES),
        "ANALYSIS_MODULES": set(runners.ANALYSIS_MODULES),
        # A job with a runner that is not a module: a dataset, a distill stage, a
        # training run, an export. Each writes a run folder of its own.
        "JOB_TYPES": set(runners.JOB_RUNNERS) - modules,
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
    """One line per id registered and not planned, or planned and not registered, and
    per registry the plan names that is not compared at all."""
    found = [
        f"{registry}: a step names this registry, which this test does not compare"
        for registry in sorted(set(plan) - set(registry_ids))
    ]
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


def test_a_registry_the_plan_names_and_nothing_compares_is_reported():
    ids = registered()
    del ids["MODELS"]
    assert gaps(ids, planned()) == [
        "MODELS: a step names this registry, which this test does not compare"
    ]


def test_a_new_core_registry_is_compared(monkeypatch):
    from detail.core import registries

    monkeypatch.setattr(
        registries, "PLANTED_METHODS", {"planted": object}, raising=False
    )
    assert gaps(registered(), planned()) == [
        "PLANTED_METHODS: no step exercises 'planted'"
    ]


def test_every_registry_left_out_exists():
    assert set(NOT_COMPARED) <= set(core_registries())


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


def machine_text_in_set(zip_path) -> list[str]:
    """Every absolute path or credential in a set's text files and in its archives' text
    members (``<file>[!<member>]:<line>: ...``), a copy of a person's input file left out.
    """
    found = []
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            for where, data in place.texts(info.filename, archive.read(info)):
                if INPUT_COPIES.search(where):
                    continue
                text = data.decode("utf-8")
                found += [f"{where}:{line}" for line in machine_text_in(text)]
                if where.endswith("credentials.yaml") and build.FAKE_TOKEN not in text:
                    found.append(f"{where}: holds no fake credential")
    return found


@pytest.mark.parametrize("set_name", SETS)
def test_no_text_file_holds_a_path_or_a_credential(set_name):
    assert machine_text_in_set(place.SETS_DIR / f"{set_name}.zip") == []


@pytest.mark.parametrize("suffix", place.ARCHIVE_SUFFIXES)
def test_a_path_inside_an_archive_is_found(tmp_path, suffix):
    import io
    import tarfile

    manifest = b"schema_version: 1\nvideo_roots:\n  videos: /home/someone/videos\n"
    packed = io.BytesIO()
    with tarfile.open(
        fileobj=packed, mode="w:gz" if suffix.endswith(".gz") else "w"
    ) as tar:
        info = tarfile.TarInfo("export.yaml")
        info.size = len(manifest)
        tar.addfile(info, io.BytesIO(manifest))
    zip_path = tmp_path / "v0.0.0.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(f"exports/samples{suffix}", packed.getvalue())
    assert machine_text_in_set(zip_path) == [
        f"exports/samples{suffix}!export.yaml:3: an absolute path: "
        "videos: /home/someone/videos"
    ]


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
            if (name, change.number, change.revision) in shapes.NO_SAMPLE_YET:
                # Named, with its reason; no set holds it yet, so nothing has been
                # built that its saved shape could be written from.
                continue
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


def test_the_shapes_no_set_holds_are_named_and_still_missing(placed):
    """The exceptions are named lines, and each goes when a set holds its file: the
    experiment at 2, and the job queue's two files, which the set built by the queue's
    last part (#287) will hold. An entry's environment file stays: it is a user's own
    environment, so no set holds one. The experiment lock's two files were one until
    v1.2.0's set.

    Two lines are a new revision of a number the sets do hold: a worker's ``gpus`` in
    ``job.json`` and the ``run.yaml`` of a one-recording run, both written from #285
    on. A set holds such a file at its number, so what is checked for them is the
    shape: no set's files of the format add up to the revision that waits.

    What a waiting run says of its queue (#285) adds one of each: the queue's id file,
    one more file of the queue's folder, and a new revision of a run's libraries
    reference, with the members that say where the run waits. And ``run.yaml`` has a
    second one, with the runs each recording was launched with: both of its revisions
    are after the one the sets hold."""
    assert sorted(shapes.NO_SAMPLE_YET) == [
        ("experiment_config", 2, 1),
        ("job_envelope", 1, 3),
        ("processing_run", 1, 2),
        ("processing_run", 1, 3),
        ("queue_env", 1, 1),
        ("queue_file", 1, 1),
        ("queue_id", 1, 1),
        ("queue_request", 1, 1),
        ("run_libraries", 1, 2),
    ]
    found = shapes.units(placed)[0]
    derived = shapes.derive_set(placed)
    for name, number, revision in shapes.NO_SAMPLE_YET:
        row = formats.get(name)
        assert row.current == number
        (waiting,) = [
            change
            for change in row.shapes
            if (change.number, change.revision) == (number, revision)
        ]
        in_a_set = shapes.in_a_set(row)
        # Every revision after the one the sets hold waits, up to the newest.
        assert waiting.revision >= in_a_set.revision
        if in_a_set != waiting:
            assert shapes.load(name, waiting) != derived.get(name), (
                f"a set holds {name} at {number}.{revision}: name the set on its "
                "ShapeChange and remove the line from NO_SAMPLE_YET"
            )
            continue
        held = {
            records.record_number(placed / unit, name)
            for unit, match in found.items()
            if match.format.name == name
        }
        assert number not in held, (
            f"a set holds {name} at {number}: name the set on its ShapeChange and "
            "remove the line from NO_SAMPLE_YET"
        )


def test_a_shape_change_with_no_saved_shape_is_reported():
    row = formats.get("track_record")
    added = formats.ShapeChange(
        1, 2, "a planted change", raises=False, sample_set="v9.9.9"
    )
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


def _blocks(body, part: str) -> list[dict]:
    """The mappings ``part`` (``""``, ``a``, ``a.*``, ``a.b``) names in ``body``."""
    if not part:
        return [body] if isinstance(body, dict) else []
    head, _, rest = part.partition(".")
    children = list(body.values()) if head == "*" else [body.get(head)]
    return [block for child in children if child for block in _blocks(child, rest)]


#: Members experiments made by a Detail older than the samples hold, by format and part:
#: found by reading such experiments through the doorway while it refused a member it
#: did not know, which refused each of these as made by a newer Detail.
OLDER_MEMBERS = {
    "audit_bins": {"": {"stratified_by"}, "bins.*": {"seed"}},
    "comparison": {"location_export": {"remove_thin_parts", "thin_part_scale"}},
    "job_envelope": {"": {"completed_at", "started_at"}},
    "location_export_manifest": {"": {"thin_part_opening_px", "thin_part_scale"}},
    "processing_run": {
        "": {"compute", "duration_s", "parallelism"},
        "per_recording.*": {"compute", "duration_s"},
    },
    "run_progress": {"": {"live"}},
    "snapshot": {"state": {"cache_floor_s"}},
    "temporal_state": {"": {"cache_floor_s"}},
}


def test_a_file_an_older_detail_wrote_reads(placed):
    """Each member an older Detail wrote, planted at its part in a sample file of its
    format, reads, and so does one nobody has written yet planted beside it: a member
    this Detail does not know is never why a file is refused."""
    found, _ = shapes.units(placed)
    unplanted = []
    for name, by_part in sorted(OLDER_MEMBERS.items()):
        row = formats.get(name)
        paths = sorted(unit for unit, match in found.items() if match.format is row)
        for part, members in sorted(by_part.items()):
            for unit in paths:
                body = records.parse_record(placed / unit, name)
                blocks = _blocks(body, part)
                if not blocks:
                    continue
                for block in blocks:
                    block.update(dict.fromkeys(members, 1))
                blocks[0]["not_a_member"] = 1
                number = records.record_number(placed / unit, name)
                assert records.check_body(body, name, placed / unit) == number
                break
            else:
                unplanted.append(f"{name} {part or 'top level'}")
    assert unplanted == [], "no sample file holds these parts to plant into"


#: Members of ``recording.yaml``'s run entries an older Detail wrote. They were found in
#: every detection run of a real experiment made before #239, each run refused as made by
#: a newer Detail while an entry's members were checked against a list.
#: ``downsampling_run_id`` is not here: one that names a run is the pre-release form a
#: marker refuses (``tests/storage/test_pre_release_refusals.py``).
OLDER_ENTRY_MEMBERS = {
    "detection_runs": {
        "class_conf_thresholds",
        "class_conf_thresholds_fingerprint",
        "completed_at",
        "compute",
        "duration_s",
        "started_at",
        "t_end_ns",
        "teacher_window_s",
    },
}


def test_a_run_entry_an_older_detail_wrote_reads(placed):
    """Each member an older Detail wrote, planted in every entry of its list, leaves the
    entry usable, and so does one nobody has written yet planted beside it."""
    from detail.storage import recording as recording_store

    path = sorted(placed.rglob("recordings/*/recording.yaml"))[0]
    body = records.parse_record(path, "recording_record")
    for list_name, members in sorted(OLDER_ENTRY_MEMBERS.items()):
        entries = body[list_name]
        assert len(entries) > 1, f"{path} has too few {list_name} to plant into"
        for entry in entries:
            entry.update(dict.fromkeys(members, 1))
        entries[0]["not_a_member"] = 1
        assert recording_store.run_entries(body, list_name) == entries


def test_a_patch_matching_teacher_reads(placed):
    """A distill run whose teacher is a patch-matching method stores members the samples'
    run (a keypoint detect teacher) does not. Real experiments hold them, and a list of
    members taken from the samples refused each such run and its model as made by a newer
    Detail. The members are the ones ``keypoint_distill._resolve_patch_teacher`` and
    ``resolve_method`` write."""
    patch_teacher = {
        "kind": "model",
        "model_id": "dinov3_match",
        "model_variant": "vit_large",
        "settings": {"crop_px": 448, "decode": "skeleton", "side_rule": "off"},
        "example_set": {"id": "ex_01", "digest": "b70427597a649c67"},
        "skeleton": {"names": ["head", "tail"], "edges": [[0, 1]]},
        "skeleton_ref": None,
        "tracking_runs": {"recording_000": "track_01"},
        "match": {"mask_grow": 0.05, "min_inside": 0.5},
        "compute": {"backend": "cuda", "device_indices": [0]},
    }
    run = sorted(placed.rglob("distill/*/distill.yaml"))[0]
    body = records.parse_record(run, "distill_run")
    body["config"]["teacher"] = patch_teacher
    records.check_body(body, "distill_run", run)
    model = next(
        path
        for path in sorted(placed.rglob("models/*/model.yaml"))
        if "teacher" in records.parse_record(path, "model_record")
    )
    body = records.parse_record(model, "model_record")
    body["teacher"] = {
        "kind": "model",
        "distill_run_id": "distill_002",
        "dataset_id": "dataset_002",
        "model_id": "dinov3_match",
        "example_set": {"id": "ex_01", "digest": "b70427597a649c67"},
        "tracking_runs": {"recording_000": "track_01"},
    }
    records.check_body(body, "model_record", model)


def test_a_shaped_file_is_one_the_shape_code_reads(placed):
    found, _ = shapes.units(placed)
    unread = [
        unit
        for unit, match in found.items()
        if match.format.kind in formats.UNSHAPED_KINDS
        and format_shapes.has_shape(placed / unit, match.format)
    ]
    assert unread == []
