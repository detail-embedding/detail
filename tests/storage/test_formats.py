"""The table of formats is well formed (``DESIGN_PLAN.md`` section 2 *Stored formats*).

The class this guards: **a line of the table that cannot be acted on**. Every doorway,
check and docs page reads ``core/formats.py``; a line that names a writer that does not
exist, a path two lines both claim, or a number with no shape recorded for it is wrong
silently, because nothing fails where the line is written. Each test below has a planted
line as its negative case, so the check is known to be able to fail.

No test here builds samples or reads a sample set.
"""

from __future__ import annotations

import dataclasses
import importlib

import pytest

from detail.core import formats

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
        out += shape_problems(row)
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
        ({"places": (("laptop", "x.yaml"),)}, "unknown root"),
        ({"shapes": ()}, "no shape recorded"),
        (
            {"shapes": (formats.ShapeChange(1, 2, "skipped a revision"),)},
            "has the revisions [2]",
        ),
        (
            {
                "current": 2,
                "shapes": (
                    formats.ShapeChange(1, 1, "first"),
                    formats.ShapeChange(2, 1, "second, not marked"),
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
    assert [entry.pattern for entry in at_start] == ["run.yaml"]
    assert all(entry.why for entry in formats.MAY_WRITE_IN_RUN)
