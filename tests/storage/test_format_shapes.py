"""A format's saved shape is what its sample files hold, and a difference is found.

**The comparison** (``DESIGN_PLAN.md`` section 28). The saved shapes are generated from a
fresh build of today's code, and the committed sample set is frozen. This test derives the
shapes of the newest committed set and holds them equal to the saved ones, so the two can
never drift: a saved shape nobody could have built, or a set whose files the table no
longer describes, fails here.

The class this guards: **a writer that changes what it writes without recording it**.
``scripts/check_stored_samples.py`` catches that on a fresh build; these are the cases that
prove the comparison it relies on can fail: an extra array, a changed dtype, a changed
chunk shape, an extra member, an extra column, and a member that is gone.

No test here builds samples or starts an executor run.
"""

from __future__ import annotations

import copy
import json
import re

import numpy as np
import pytest

from detail.core import formats
from detail.storage import format_shapes
from detail.storage import zarr_store
from scripts import check_stored_samples
from tests.stored_samples import place
from tests.stored_samples import shapes

NEWEST = place.set_names()[-1]


@pytest.fixture(scope="module")
def placed(tmp_path_factory):
    """The newest set, placed once for this module's read-only tests."""
    return place.place_set(NEWEST, tmp_path_factory.mktemp("set") / NEWEST)


@pytest.fixture(scope="module")
def derived(placed):
    return shapes.derive_set(placed)


def test_the_saved_shapes_are_the_newest_sets(derived):
    for name, by_key in derived.items():
        change = shapes.newest(formats.get(name))
        if (name, change.number, change.revision) not in shapes.NO_SAMPLE_YET:
            assert change.sample_set == NEWEST, name
        assert shapes.load(name, change) == by_key, (
            f"{name}: the saved shape is not the shape of {NEWEST}'s files. Saved shapes "
            "are generated (scripts/build_stored_samples.py --save-shapes), never edited"
        )


def test_every_shaped_format_has_a_shape_in_the_set(derived):
    shaped = {name for name, row in formats.FORMATS.items() if row.shapes}
    assert shaped - set(derived) == set()


def test_the_set_matches_the_saved_shapes(placed):
    assert shapes.differences(placed) == {}
    assert check_stored_samples.compare(placed) == 0


def _unit(placed, name: str):
    """One unit of the format ``name`` in the placed set, with its saved shape."""
    found, _ = shapes.units(placed)
    row = formats.get(name)
    unit, match = next(
        (unit, match)
        for unit, match in sorted(found.items())
        if match.format.name == name and format_shapes.has_shape(placed / unit, row)
    )
    saved = shapes.load(name, shapes.newest(row))[shapes.unit_key(match)]
    return placed / unit, row, saved


def test_an_extra_array_is_reported(placed, tmp_path):
    path, row, saved = _unit(placed, "detection_part")
    copied = tmp_path / path.name
    zarr_store.open_group(copied, mode="w", format="detection_part").attrs[
        "schema_version"
    ] = 1
    source = zarr_store.open_group(path, mode="r", format="detection_part")
    target = zarr_store.open_group(copied, mode="a", format="detection_part")
    for name, array in source.arrays():
        target.create_array(
            name, shape=array.shape, chunks=array.chunks, dtype=array.dtype
        )
    target.create_array("extra", shape=(0,), chunks=(10,), dtype="int32")
    found = format_shapes.shape_matches(format_shapes.derive_shape(copied, row), saved)
    assert found == ["array 'extra' is not in the saved shape"]


def test_a_changed_dtype_and_chunk_shape_are_reported(placed):
    path, row, saved = _unit(placed, "embedding_part")
    derived = format_shapes.derive_shape(path, row)
    assert format_shapes.shape_matches(derived, saved) == []
    changed = copy.deepcopy(derived)
    changed["arrays"]["embedding"]["dtype"] = "float64"
    changed["arrays"]["embedding"]["chunks"] = [500, "D"]
    assert format_shapes.shape_matches(changed, saved) == [
        "array 'embedding': dtype float64 where the saved shape has float32",
        "array 'embedding': chunks [500, 'D'] where the saved shape has [1000, 'D']",
    ]


def test_a_named_dimension_is_not_part_of_the_shape(placed):
    path, row, saved = _unit(placed, "embedding_part")
    derived = format_shapes.derive_shape(path, row)
    assert derived["arrays"]["embedding"]["shape"] == ["N", "D"]
    assert derived["arrays"]["embedding"]["chunks"] == [1000, "D"]


def test_an_extra_and_a_missing_member_are_reported(placed, tmp_path):
    path, row, saved = _unit(placed, "track_record")
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    kept = [line for line in lines if not line.startswith("tracker_id:")]
    assert len(kept) == len(lines) - 1
    copied = tmp_path / "track.yaml"
    copied.write_text("\n".join([*kept, "smoothing: 3"]) + "\n", encoding="utf-8")
    found = format_shapes.shape_matches(format_shapes.derive_shape(copied, row), saved)
    assert found == [
        "member 'smoothing' is not in the saved shape",
        "member 'tracker_id' of the saved shape is missing",
    ]


def test_a_member_of_an_open_part_is_not_part_of_the_shape(placed, tmp_path):
    path, row, saved = _unit(placed, "track_record")
    text = path.read_text(encoding="utf-8-sig")
    assert "hyperparams:\n" in text
    copied = tmp_path / "track.yaml"
    copied.write_text(
        text.replace("hyperparams:\n", "hyperparams:\n  a_new_knob: 1.5\n"),
        encoding="utf-8",
    )
    derived = format_shapes.derive_shape(copied, row)
    assert "map" in derived["members"]["hyperparams"]
    assert format_shapes.shape_matches(derived, saved) == []


def test_a_changed_type_is_reported_in_words(placed, tmp_path):
    path, row, saved = _unit(placed, "experiment_config")
    text = path.read_text(encoding="utf-8-sig")
    copied = tmp_path / "config.yaml"
    changed = re.sub(
        r"(?m)^next_recording_index: .*$", "next_recording_index: [4]", text
    )
    assert changed != text
    copied.write_text(changed, encoding="utf-8")
    body = format_shapes.derive_shape(copied, row)
    assert format_shapes.shape_matches(body, saved) == [
        "next_recording_index: a list of int where the saved shape has int"
    ]


def test_an_extra_column_is_reported(placed, tmp_path):
    path, row, saved = _unit(placed, "timestamp_map")
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    copied = tmp_path / path.name
    copied.write_text(
        "\n".join([lines[0] + ",exposure", *(line + ",1" for line in lines[1:])])
        + "\n",
        encoding="utf-8",
    )
    found = format_shapes.shape_matches(format_shapes.derive_shape(copied, row), saved)
    assert found[0] == "column 'exposure' is not in the saved shape"
    assert found[1].startswith("columns in the order ")


def test_a_users_own_column_is_not_part_of_the_shape(placed, tmp_path):
    path, row, saved = _unit(placed, "recordings_table")
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    copied = tmp_path / path.name
    copied.write_text(
        "\n".join([lines[0] + ",cage", *(line + ",B" for line in lines[1:])]) + "\n",
        encoding="utf-8",
    )
    assert (
        format_shapes.shape_matches(format_shapes.derive_shape(copied, row), saved)
        == []
    )


def test_a_stated_type_holds_whatever_the_file_has(tmp_path):
    """A value that depends on the computer has the type its line states: the trainer
    backend's version is a string where the backend is installed and null where it is
    not, and the same writer must not have two shapes (found by the first CI run)."""
    row = formats.get("model_record")
    assert row.column_types["trained_with.version"] == "null|str"
    shapes_seen = []
    for version in ("8.3.0", "null"):
        path = tmp_path / f"model_{version}.yaml"
        path.write_text(
            f"schema_version: 1\ntrained_with:\n  backend: ultralytics\n"
            f"  version: {version}\n",
            encoding="utf-8",
        )
        shapes_seen.append(format_shapes.derive_shape(path, row))
    assert shapes_seen[0] == shapes_seen[1]
    assert shapes_seen[0]["members"]["trained_with"]["members"] == {
        "backend": "str",
        "version": {"any_of": ["null", "str"]},
    }


def test_an_npz_is_described_from_its_headers(tmp_path):
    row = formats.get("query_background")
    path = tmp_path / "background.npz"
    np.savez(path, embeddings=np.zeros((5, 8), dtype="float32"), ids=np.arange(5))
    assert format_shapes.derive_shape(path, row) == {
        "arrays": {
            "embeddings": {"dtype": "float32", "shape": ["N", "D"]},
            "ids": {"dtype": "int64", "shape": ["N"]},
        }
    }


def test_merging_marks_what_only_some_files_hold():
    one = {"members": {"a": "int", "b": "str"}, "optional": []}
    other = {"members": {"a": "float"}, "optional": []}
    assert format_shapes.merge_shapes([one, other]) == {
        "members": {"a": {"any_of": ["float", "int"]}, "b": "str"},
        "optional": ["b"],
    }
    with pytest.raises(ValueError, match="no shapes to merge"):
        format_shapes.merge_shapes([])


def test_a_kind_with_no_shape_is_refused(tmp_path):
    with pytest.raises(ValueError, match="has no shape"):
        format_shapes.derive_shape(tmp_path / "notes.md", formats.get("notes"))


def test_the_check_names_the_format_that_changed(placed, tmp_path, capsys):
    copy_root = place.place_set(NEWEST, tmp_path / "copy")
    record = next(copy_root.glob("workspace/samples/runs/*/run.yaml"))
    with open(record, "a", encoding="utf-8") as handle:
        handle.write("priority: 3\n")
    assert check_stored_samples.compare(copy_root) == 1
    printed = capsys.readouterr().out
    assert printed.startswith(
        "processing_run: this Detail now writes a different shape "
        "(member 'priority' is not in the saved shape). If that is intended, add a "
        "ShapeChange to core/formats.py"
    )
    assert printed.count("\n") == 1


def test_the_check_names_a_file_no_line_places(placed, tmp_path, capsys):
    copy_root = place.place_set(NEWEST, tmp_path / "copy")
    stray = copy_root / "workspace" / "samples" / "runs" / "run_001" / "plan.toml"
    stray.write_text("x = 1\n", encoding="utf-8")
    assert check_stored_samples.compare(copy_root) == 1
    assert "runs/run_001/plan.toml: matched by no line" in capsys.readouterr().out


def test_a_saved_shape_is_never_rewritten(placed, tmp_path, monkeypatch):
    monkeypatch.setattr(shapes, "SHAPES_DIR", tmp_path / "shapes")
    written = shapes.save_shapes(placed)
    assert written and shapes.save_shapes(placed) == []
    saved = json.loads(written[0].read_text(encoding="utf-8-sig"))
    assert list(saved) == ["format", "number", "revision", "shapes"]
    written[0].write_text("{}\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="a saved shape is never rewritten"):
        shapes.save_shapes(placed)
