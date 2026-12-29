"""The table of formats is well formed (``DESIGN_PLAN.md`` section 2 *Stored formats*).

The class this guards: **a line of the table that cannot be acted on**. Every doorway,
check and docs page reads ``core/formats.py``; a line that names a writer that does not
exist, a path two lines both claim, or a number with no shape recorded for it is wrong
silently, because nothing fails where the line is written. Each test below has a planted
line as its negative case, so the check is known to be able to fail. An ``entry_lists``
name is a list's key, ``runs``: ``storage/recording.run_entries`` looks the list up by it,
so a name spelled as a part path, ``runs[]``, names no list at all.

**A setting on a line that its saved shape does not show** is the same class. ``open``,
``dims`` and ``column_types`` keep out of a shape what differs from one experiment or
computer to the next: a user's columns, an embedding's width, the trainer's version where
it is installed. A key that names nothing does nothing, and the value it was meant to hide
is saved as if it were fixed. ``query_background``'s ``dims`` named an array
``embeddings`` where the file holds ``vectors``, so its saved shape recorded the stand-in
model's width, 384, as part of the format, and the test of the npz reader had been written
against the same wrong name. So every such key must show in the saved shape: an open part
as open, a named axis by its name, a stated type as that type.

**A pre-release marker that cannot act** is the same class again: a misspelled test or
scope makes a condition the doorway cannot evaluate, which holds for no file, so the marker
refuses nothing; a marker with no condition refuses every file of its number.

No test here builds samples or reads a sample set; the saved shapes are read as files.
"""

from __future__ import annotations

import dataclasses
import importlib

import pytest

from detail.core import formats
from tests.stored_samples import shapes

KINDS = formats.SHAPED_KINDS + formats.UNSHAPED_KINDS


def problems(table: dict[str, formats.Format]) -> list[str]:
    """Everything wrong with a table of formats, one line each."""
    out: list[str] = []
    for name, row in table.items():
        if name != row.name:
            out.append(f"{name}: filed under a name that is not its own ({row.name})")
        if row.kind not in KINDS:
            out.append(f"{name}: unknown kind {row.kind!r}")
        if not row.title or not row.noun:
            out.append(f"{name}: a line needs a title and a noun")
        if row.current < 1:
            out.append(f"{name}: current is {row.current}")
        for root, _ in row.places:
            if root not in formats.ROOTS:
                out.append(f"{name}: unknown root {root!r}")
        for dotted in (row.writer, *row.readers):
            if dotted and not resolves(dotted):
                out.append(f"{name}: {dotted} does not resolve")
        if row.numbered_by:
            other = table.get(row.numbered_by)
            if other is None or other.kind not in formats.RECORD_KINDS:
                out.append(f"{name}: numbered_by {row.numbered_by!r} is not a record")
        for key in row.entry_lists:
            if not key.isidentifier():
                out.append(f"{name}: entry_lists {key!r} is not a list's key")
        for marker in row.pre_release:
            out += marker_problems(row, marker)
        out += shape_problems(row)
    return out


def marker_problems(row: formats.Format, marker: formats.PreReleaseMarker) -> list[str]:
    """What would make a pre-release marker refuse nothing, or every file of its number.

    A condition the doorway cannot evaluate holds for no file, so a misspelled test or
    scope refuses nothing and nothing says so.
    """
    out: list[str] = []
    if row.kind not in (*formats.RECORD_KINDS, "zarr"):
        out.append(
            f"{row.name}: a marker on a {row.kind} line, which no doorway checks"
        )
    if marker.scope not in ("file", "entry"):
        out.append(f"{row.name}: a marker of unknown scope {marker.scope!r}")
    if marker.scope == "entry" and not row.entry_lists:
        out.append(f"{row.name}: an entry marker on a line with no entry_lists")
    if not 1 <= marker.number <= row.current:
        out.append(f"{row.name}: a marker for number {marker.number}, not on this line")
    if not marker.when:
        out.append(f"{row.name}: a marker with no condition refuses every file")
    if not marker.what:
        out.append(f"{row.name}: a marker that does not say which form it is")
    lists = {f"{name}[]" for name in (*row.entry_lists, "*")}
    for condition in marker.when:
        if condition.test not in formats.CONDITION_TESTS:
            out.append(f"{row.name}: a condition of unknown test {condition.test!r}")
        if condition.part == formats.FOLDER_PART:
            if row.kind not in formats.RECORD_KINDS or marker.scope != "file":
                out.append(f"{row.name}: a folder condition off a record file")
            if condition.test not in ("has", "lacks"):
                out.append(f"{row.name}: a folder condition tests has or lacks only")
        elif marker.scope == "entry" and condition.part.split(".")[0] not in lists:
            out.append(
                f"{row.name}: an entry condition on {condition.part!r}, which names "
                "none of the line's entry_lists"
            )
    return out


def resolves(dotted: str) -> bool:
    module, _, name = dotted.partition(":")
    try:
        return hasattr(importlib.import_module(module), name)
    except ImportError:
        return False


def shape_problems(row: formats.Format) -> list[str]:
    out: list[str] = []
    by_number: dict[int, list[formats.ShapeChange]] = {}
    for change in row.shapes:
        by_number.setdefault(change.number, []).append(change)
    if not row.shapes:
        if row.kind in formats.SHAPED_KINDS and row.places[0][0] != "user_file":
            out.append(f"{row.name}: a {row.kind} line with no shape recorded")
        return out
    if sorted(by_number) != list(range(1, row.current + 1)):
        out.append(
            f"{row.name}: shapes for the numbers {sorted(by_number)}, "
            f"but current is {row.current}"
        )
    for number, changes in by_number.items():
        revisions = [change.revision for change in changes]
        if revisions != list(range(1, len(changes) + 1)):
            out.append(f"{row.name}: number {number} has the revisions {revisions}")
        if number > 1 and not changes[0].raises:
            out.append(f"{row.name}: number {number}'s first shape is not raises=True")
        if any(change.raises for change in changes[1:]) or (
            number == 1 and changes[0].raises
        ):
            out.append(f"{row.name}: raises=True on a shape that raises nothing")
    return out


def _marker(*, test="has", when=None, **changes) -> formats.PreReleaseMarker:
    """A well-formed marker for ``track_record``, with one thing changed."""
    marker = formats.PreReleaseMarker(
        number=1,
        scope="file",
        when=(formats.Condition("", test, "old_key"),),
        what="it holds old_key",
    )
    if when is not None:
        changes["when"] = when
    return dataclasses.replace(marker, **changes)


def planted(**changes) -> dict[str, formats.Format]:
    """The real table with one line changed."""
    row = dataclasses.replace(formats.get("track_record"), **changes)
    return {**formats.FORMATS, row.name: row}


def test_every_line_is_well_formed():
    assert problems(formats.FORMATS) == []


@pytest.mark.parametrize(
    ("changes", "fragment"),
    [
        ({"writer": "detail.trackers._common:no_such_writer"}, "does not resolve"),
        ({"readers": ("detail.no_such_module:read",)}, "does not resolve"),
        ({"kind": "toml"}, "unknown kind"),
        ({"current": 0}, "current is 0"),
        ({"current": 2}, "but current is 2"),
        ({"numbered_by": "detection_part"}, "is not a record"),
        ({"entry_lists": ("runs[]",)}, "is not a list's key"),
        ({"places": (("laptop", "x.yaml"),)}, "unknown root"),
        ({"shapes": ()}, "no shape recorded"),
        ({"pre_release": (_marker(test="present"),)}, "unknown test 'present'"),
        ({"pre_release": (_marker(scope="files"),)}, "unknown scope 'files'"),
        ({"pre_release": (_marker(scope="entry"),)}, "no entry_lists"),
        ({"pre_release": (_marker(number=2),)}, "number 2, not on this line"),
        ({"pre_release": (_marker(when=()),)}, "refuses every file"),
        ({"pre_release": (_marker(what=""),)}, "does not say which form"),
        (
            {
                "kind": "zarr",
                "pre_release": (
                    _marker(when=(formats.Condition("<folder>", "has", "old"),)),
                ),
            },
            "a folder condition off a record file",
        ),
        (
            {
                "pre_release": (
                    _marker(when=(formats.Condition("<folder>", "set", "old"),)),
                ),
            },
            "tests has or lacks only",
        ),
        (
            {
                "entry_lists": ("runs",),
                "pre_release": (_marker(scope="entry"),),
            },
            "names none of the line's entry_lists",
        ),
        (
            {
                "shapes": (
                    formats.ShapeChange(1, 2, "skipped a revision", raises=False),
                )
            },
            "has the revisions [2]",
        ),
        (
            {
                "current": 2,
                "shapes": (
                    formats.ShapeChange(1, 1, "first", raises=False),
                    formats.ShapeChange(2, 1, "second, not marked", raises=False),
                ),
            },
            "is not raises=True",
        ),
    ],
)
def test_a_malformed_line_is_reported(changes, fragment):
    found = problems(planted(**changes))
    assert any(fragment in line for line in found), found


def test_no_two_lines_share_a_name():
    names = [row.name for row in formats._ROWS]
    assert len(names) == len(set(names))


def test_an_unknown_format_is_named():
    with pytest.raises(KeyError, match="no_such_format"):
        formats.get("no_such_format")
    assert formats.current("track_record") == 1


@pytest.mark.parametrize(
    ("rel_path", "root", "expected"),
    [
        ("config.yaml", "experiment", "experiment_config"),
        ("recordings/recording_000/recording.yaml", "experiment", "recording_record"),
        (
            "recordings/recording_000/tracking/track_01/track.yaml",
            "experiment",
            "track_record",
        ),
        # A zarr store is matched by its own path and by every file inside it.
        (
            "recordings/recording_000/detections/det_01/part_000.zarr",
            "experiment",
            "detection_part",
        ),
        (
            "recordings/recording_000/detections/det_01/part_000.zarr/bbox/c/0/0",
            "experiment",
            "detection_part",
        ),
        ("analysis/an_01/recording_000/tracks.csv", "experiment", "location_tables"),
        ("analysis/an_01/snapshots/snap_01/audit.csv", "experiment", "audit_log"),
        # A pattern that names a dot-segment literally matches it.
        ("datasets/.ids.yaml", "experiment", "id_marks"),
        (".ids.yaml", "experiment", "id_marks"),
        ("storage.yaml", "config_dir", "machine_storage"),
        ("proxies/123-abc/frames.zarr/zarr.json", "preview_cache", "preview_frames"),
        # The remainder line takes what no other line of its root does.
        ("tables/comparison.csv", "export_folder", "export_files"),
        ("export.yaml", "export_folder", "export_manifest"),
        ("hub/models--facebook--sam3/config.json", "model_cache", "model_weights"),
    ],
)
def test_a_path_matches_its_line(rel_path, root, expected):
    assert [hit.format.name for hit in formats.matches(rel_path, root)] == [expected]
    assert formats.match(rel_path, root).name == expected


@pytest.mark.parametrize(
    ("rel_path", "root"),
    [
        ("my_notes.docx", "experiment"),
        # A placeholder never matches a segment that starts with a dot.
        ("recordings/.trash/recording.yaml", "experiment"),
        ("recordings/recording_000/tracking/.hidden/track.yaml", "experiment"),
        ("config.yaml", "config_dir"),
        ("anything.yaml", "user_file"),
    ],
)
def test_a_path_no_line_places_matches_nothing(rel_path, root):
    assert formats.match(rel_path, root) is None


def test_a_path_two_lines_claim_is_reported():
    twin = dataclasses.replace(formats.get("track_record"), name="track_record_twin")
    table = {**formats.FORMATS, twin.name: twin}
    path = "recordings/recording_000/tracking/track_01/track.yaml"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(formats, "FORMATS", table)
        names = sorted(hit.format.name for hit in formats.matches(path, "experiment"))
    assert names == ["track_record", "track_record_twin"]
    assert len(formats.matches(path, "experiment")) == 1


def test_an_entry_that_describes_a_start_is_marked():
    at_start = [e for e in formats.MAY_WRITE_IN_RUN if e.how.startswith("at start")]
    assert [entry.pattern for entry in at_start] == [
        "run.yaml",
        "libraries.yaml",
        "build.yaml",
    ]
    assert all(entry.why for entry in formats.MAY_WRITE_IN_RUN)


# --------------------------------------------------------------------------- #
# Every open part, named axis and stated type shows in the line's saved shape.
# --------------------------------------------------------------------------- #


def _steps(dotted: str) -> list[str]:
    """A part path as steps: ``"streams[].metadata"`` is ``streams``, ``[]``, ``metadata``."""
    out: list[str] = []
    for segment in dotted.split(".") if dotted else []:
        name = segment.replace("[]", "")
        if name:
            out.append(name)
        out += ["[]"] * segment.count("[]")
    return out


def _alternatives(value: object) -> list:
    if isinstance(value, dict) and "any_of" in value:
        return list(value["any_of"])
    return [value]


def _at(value: object, dotted: str) -> list:
    """Every value a saved record shape holds at ``dotted`` (``""`` is the top level)."""
    found = [value]
    for step in _steps(dotted):
        inner = []
        for alternative in (a for v in found for a in _alternatives(v)):
            if not isinstance(alternative, dict):
                continue
            if step == "[]" and "list" in alternative:
                inner.append(alternative["list"])
            elif step == "*" and "map" in alternative:
                inner.append(alternative["map"])
            elif step in alternative.get("members", {}):
                inner.append(alternative["members"][step])
        found = inner
    return found


def _records(unit: dict) -> list:
    """The record shapes in one saved unit: itself, a folder's records, a JSONL line."""
    if "files" in unit:
        return list(unit["files"].values())
    if "line" in unit:
        return [unit["line"]]
    return [unit]


def _arrays(unit: dict) -> dict:
    """Every named array of an npz or a zarr group, its subgroups' included."""
    out = dict(unit.get("arrays") or {})
    for child in (unit.get("groups") or {}).values():
        if isinstance(child, dict):
            out.update(_arrays(child))
    return out


def _is_open(unit: dict, part: str) -> bool:
    if "order" in unit:
        return part == "columns"
    if "groups" in unit:
        # "arrays", "groups/<name>", "groups/<name>/arrays", ... (format_shapes._group)
        steps = part.split("/")
        group = unit
        for name in steps[1:-1:2]:
            group = group["groups"].get(name, {})
        if steps[-1] == "arrays":
            return group.get("open_arrays") is not None
        return group.get("groups", {}).get(steps[-1]) == "open"
    return any(
        isinstance(alternative, dict) and "map" in alternative
        for record in _records(unit)
        for value in _at(record, part)
        for alternative in _alternatives(value)
    )


def _stated(kinds: str) -> object:
    names = sorted(kinds.split("|"))
    return names[0] if len(names) == 1 else {"any_of": names}


def _has_type(unit: dict, member: str, expected: object) -> bool:
    if "order" in unit:
        return unit["columns"]["members"].get(member) == expected
    if "groups" in unit:
        name = member.removeprefix("attrs.")
        return member != name and expected in _at(unit["attrs"], name)
    return any(expected in _at(record, member) for record in _records(unit))


def unshown_settings(row: formats.Format, saved: dict[str, dict]) -> list[str]:
    """The ``open``, ``dims`` and ``column_types`` keys of ``row`` its saved shape does
    not show: a part that is not open, an array not sized by the names given, a member
    or column whose type is not the one stated."""
    units = list(saved.values())
    out = []
    for part in row.open:
        if not any(_is_open(unit, part) for unit in units):
            out.append(f"{row.name}: open part {part!r} is not open in the saved shape")
    for array, names in row.dims.items():
        named = [name for name in names if not name.isdigit()]
        sized = [_arrays(unit).get(array) for unit in units]
        if not any(a and all(name in a["shape"] for name in named) for a in sized):
            out.append(
                f"{row.name}: dims {array!r} is not an array sized by {named} in the "
                "saved shape"
            )
    for member, kinds in row.column_types.items():
        if not any(_has_type(unit, member, _stated(kinds)) for unit in units):
            out.append(
                f"{row.name}: column_types {member!r} is not {kinds} in the saved shape"
            )
    return out


def _saved(row: formats.Format) -> dict[str, dict]:
    return shapes.load(row.name, shapes.newest(row))


def _no_saved_shape_yet(row: formats.Format) -> bool:
    """A line whose newest shape no sample set holds yet, so that no saved shape of it
    has been written: named, with its reason, in ``shapes.NO_SAMPLE_YET``. Until the set
    is built, the tests of the line's writer hold its settings against a file that
    writer wrote (the job queue's lines: ``tests/storage/test_queue_store.py``). The
    samples check passes the same lines over, by the same rule."""
    return shapes.waits_for_its_shape(row)


def test_every_setting_on_a_line_shows_in_its_saved_shape():
    found = [
        problem
        for row in formats.FORMATS.values()
        if row.shapes and (row.open or row.dims or row.column_types)
        if not _no_saved_shape_yet(row)
        for problem in unshown_settings(row, _saved(row))
    ]
    assert found == []


def test_only_a_line_no_set_holds_yet_may_lack_its_saved_shape():
    """The one way past the test above, and it closes by itself: the experiment's
    number 2 is on the list and has its saved shape, so it is still held."""
    waiting = sorted(
        row.name
        for row in formats.FORMATS.values()
        if row.shapes and _no_saved_shape_yet(row)
    )
    assert waiting == ["queue_env", "queue_file", "queue_id", "queue_request"]
    assert not _no_saved_shape_yet(formats.get("experiment_config"))
    assert not _no_saved_shape_yet(formats.get("track_record"))
    # A revision recorded ahead of its set has its saved shape, written from a fresh
    # build, so the samples check still compares every file of it.
    assert not _no_saved_shape_yet(formats.get("job_envelope"))
    assert not _no_saved_shape_yet(formats.get("processing_run"))
    assert not _no_saved_shape_yet(formats.get("run_libraries"))


@pytest.mark.parametrize(
    ("name", "changes", "fragment"),
    [
        # The name query_background's line had: the file's array is "vectors".
        (
            "query_background",
            {"dims": {"embeddings": ("D",)}},
            "dims 'embeddings' is not an array",
        ),
        (
            "model_record",
            {"column_types": {"trained_with.versoin": "null|str"}},
            "column_types 'trained_with.versoin'",
        ),
        (
            "run_machine",
            {"column_types": {"cpu_cores": "int"}},
            "column_types 'cpu_cores' is not int",
        ),
        ("track_record", {"open": {"hyperparam": "typo"}}, "open part 'hyperparam'"),
        (
            "keypoint_detect_part",
            {"open": {"groups/extra": "typo"}},
            "open part 'groups/extra'",
        ),
        (
            "recordings_table",
            {"column_types": {"recording": "str"}},
            "column_types 'recording'",
        ),
    ],
)
def test_a_setting_the_saved_shape_does_not_show_is_reported(name, changes, fragment):
    row = formats.get(name)
    assert unshown_settings(row, _saved(row)) == []
    found = unshown_settings(dataclasses.replace(row, **changes), _saved(row))
    assert any(fragment in line for line in found), found
