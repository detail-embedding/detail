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

**And the comparison must not fail on a file nothing changed.** A saved shape is built on
one computer from one experiment, so what is the computer's (GPU peaks, a pool worker's
GPU, the commit Detail ran from, an installed backend's version) or the experiment's (an
embedding's width, a count of bouts) is written here with its other values, and another
computer's or experiment's file must still match. A saved shape is also the merge of a
whole set's files, so it must not depend on the order they were merged in. The rule for the
table's side of this is in ``tests/storage/test_formats.py``'s docstring.

No test here builds samples or starts an executor run.
"""

from __future__ import annotations

import copy
import dataclasses
import itertools
import json
import re

import numpy as np
import pytest
import yaml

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
    # A format's newest change names the set it was first built in. A later set adds a
    # change only for the formats it changed; every other format still names its own
    # set, and its saved shape must still be what the newest set's files hold. A
    # revision that waits for its set is ahead of every set: the newest set holds the
    # revision before it, and is held to that one.
    for name, by_key in derived.items():
        change = shapes.in_a_set(formats.get(name))
        if (name, change.number, change.revision) not in shapes.NO_SAMPLE_YET:
            assert change.sample_set in place.set_names(), name
        assert shapes.load(name, change) == by_key, (
            f"{name}: the saved shape is not the shape of {NEWEST}'s files. Saved shapes "
            "are generated (scripts/build_stored_samples.py --save-shapes), never edited"
        )


def test_a_revision_waiting_for_its_set_leaves_the_sets_to_the_one_before(monkeypatch):
    """A new revision of a number that sets already hold can be recorded before the
    set that holds it is built: the worker's ``gpus`` in ``job.json``, written from
    #285 on, with the set coming in #287. The sets are then held to the revision
    before it, and only while the line says so."""

    def held(name: str) -> tuple[int, int]:
        change = shapes.in_a_set(formats.get(name))
        return change.number, change.revision

    assert held("job_envelope") == (1, 2)
    assert held("processing_run") == (1, 1)
    assert held("run_libraries") == (1, 1)
    # A format with nothing waiting: the newest shape is the one the sets hold.
    assert shapes.in_a_set(formats.get("track_record")) == shapes.newest(
        formats.get("track_record")
    )
    # The first shape of a number has none before it: the experiment at 2 waits for
    # its set too, and is still compared with the shape saved for it.
    assert held("experiment_config") == (2, 1)
    # Once its line is gone, a revision is the one the newest set must hold.
    monkeypatch.delitem(shapes.NO_SAMPLE_YET, ("job_envelope", 1, 3))
    assert held("job_envelope") == (1, 3)


def test_every_shaped_format_has_a_shape_in_the_set(derived):
    # A format no set holds yet is named, with its reason, in NO_SAMPLE_YET.
    shaped = {
        name
        for name, row in formats.FORMATS.items()
        if any(
            (name, change.number, change.revision) not in shapes.NO_SAMPLE_YET
            for change in row.shapes
        )
    }
    assert shaped - set(derived) == set()


def test_the_set_matches_the_saved_shapes(placed):
    # Against the newest shapes, the ones that wait for their set included: a shape
    # recorded ahead of its set only adds to the one before it (a member every older
    # file lacks is optional), so the files of the newest set still match it.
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


def _members_at(body: object, dotted: str) -> list[tuple[dict, str]]:
    """``(mapping, key)`` for every place ``dotted`` names in a parsed record; ``a[].b``
    is ``b`` in every entry of the list ``a``."""
    head, _, rest = dotted.partition(".")
    if head.endswith("[]"):
        entries = body.get(head[:-2]) or []
        return [place for entry in entries for place in _members_at(entry, rest)]
    if rest:
        return _members_at(body.get(head) or {}, rest) if head in body else []
    return [(body, head)] if head in body else []


#: Members whose value depends on the computer that wrote the file, with every value
#: their writer can put there (``core/hostinfo.py``, ``core/resource_peaks.py``, the
#: pool's ``gpu_idx``, ``core/buildinfo.head_sha``, the trainer's installed version).
OTHER_COMPUTERS = [
    ("run_machine", "gpu_memory_gb", (31.8, "shared", "not loaded by this run")),
    ("run_machine", "ram_gb", (63.4, "unknown")),
    ("run_machine", "cpu_cores", (24, "unknown")),
    ("run_resources", "gpu_backend", ("cuda", "mps", None)),
    ("run_resources", "peak_gpu_reserved_bytes", (2**30, None)),
    ("run_resources", "peak_gpu_allocated_bytes", (2**30, None)),
    ("run_resources", "peak_ram_bytes", (2**30, None)),
    ("job_envelope", "parts[].gpu", (0, None)),
    ("analysis_run", "provenance.code_sha", ("0" * 40, None)),
    ("behavior_output_manifest", "provenance.code_sha", ("0" * 40, None)),
    ("comparison", "provenance.code_sha", ("0" * 40, None)),
    ("comparison_report_manifest", "provenance.code_sha", ("0" * 40, None)),
    ("snapshot", "code_sha", ("0" * 40, None)),
    ("model_record", "trained_with.version", ("8.3.0", None)),
]


@pytest.mark.parametrize(
    ("name", "member", "values"),
    OTHER_COMPUTERS,
    ids=[f"{name}:{member}" for name, member, _ in OTHER_COMPUTERS],
)
def test_another_computers_record_matches_the_saved_shape(
    placed, tmp_path, name, member, values
):
    """The set was built on one computer. A member whose value is the computer's has
    the type its line states, so the same writer on another computer (a GPU, an Apple
    GPU, an installed copy with no git checkout) writes a file of the same shape."""
    row = formats.get(name)
    found, _ = shapes.units(placed)
    for unit, match in sorted(found.items()):
        if match.format.name != name or not format_shapes.has_shape(placed / unit, row):
            continue
        text = (placed / unit).read_text(encoding="utf-8-sig")
        body = yaml.safe_load(text) if row.kind == "yaml" else json.loads(text)
        if _members_at(body, member):
            break
    else:
        pytest.fail(f"no {name} file in {NEWEST} holds {member}")
    saved = shapes.load(name, shapes.newest(row))[shapes.unit_key(match)]
    for value in values:
        for mapping, key in _members_at(body, member):
            mapping[key] = value
        copied = tmp_path / (placed / unit).name
        copied.write_text(
            (
                yaml.safe_dump(body, sort_keys=False)
                if row.kind == "yaml"
                else json.dumps(body)
            ),
            encoding="utf-8",
        )
        derived = format_shapes.derive_shape(copied, row)
        assert format_shapes.shape_matches(derived, saved) == [], (name, member, value)


def test_a_stated_type_applies_to_a_jsonl_line_and_a_zarr_attribute(tmp_path):
    """``column_types`` holds for every record Detail stores, not only YAML and JSON: a
    JSONL line is a record, and a zarr attribute is named ``attrs.<name>``."""
    history = dataclasses.replace(
        formats.get("authored_history"), column_types={"op": "null|str"}
    )
    path = tmp_path / "history.jsonl"
    path.write_text('{"op": "fit"}\n', encoding="utf-8")
    line = format_shapes.derive_shape(path, history)["line"]
    assert line["members"]["op"] == {"any_of": ["null", "str"]}

    frames = dataclasses.replace(
        formats.get("preview_frames"), column_types={"attrs.codec": "null|str"}
    )
    store = tmp_path / "frames.zarr"
    root = zarr_store.open_group(store, mode="w", format="preview_frames")
    root.attrs["codec"] = "avc1"
    attrs = format_shapes.derive_shape(store, frames)["attrs"]
    assert attrs["members"]["codec"] == {"any_of": ["null", "str"]}


def _group(arrays: dict, groups: dict | None = None) -> dict:
    return {
        "attrs": {"members": {"schema_version": "int"}, "optional": []},
        "arrays": arrays,
        "open_arrays": None,
        "groups": groups or {},
    }


_RECORD = {"members": {"a": "int"}, "optional": []}
_INDEX = {"dtype": "int64", "shape": ["N"], "chunks": [1000]}

#: For each kind of unit, three files of one format: one lacks what the others hold.
_UNIT_SETS = {
    "folder": [
        {"files": {"test.json": _RECORD, "extra.json": _RECORD}},
        {"files": {"test.json": _RECORD}},
        {"files": {"test.json": _RECORD, "extra.json": _RECORD}},
    ],
    "zarr": [
        _group({"t_ns": _INDEX, "score": _INDEX}, {"extras": _group({})}),
        _group({"t_ns": _INDEX}),
        _group({"t_ns": _INDEX, "score": _INDEX}, {"extras": _group({})}),
    ],
    "npz": [
        {"arrays": {"rows": {"dtype": "int64", "shape": ["N"]}}},
        {"arrays": {}},
        {"arrays": {"rows": {"dtype": "int64", "shape": ["N"]}}},
    ],
    "record": [
        {"members": {"a": "int", "b": "str"}, "optional": []},
        {"members": {"a": "float"}, "optional": []},
        {"members": {"a": "int", "b": "str"}, "optional": []},
    ],
    "csv": [
        {
            "columns": {"members": {"a": "int", "b": "str"}, "optional": []},
            "order": ["a", "b"],
            "open_columns": None,
        },
        {
            "columns": {"members": {"a": "int"}, "optional": []},
            "order": ["a"],
            "open_columns": None,
        },
        {
            "columns": {"members": {"a": "int", "b": "str"}, "optional": []},
            "order": ["a", "b"],
            "open_columns": None,
        },
    ],
}


@pytest.mark.parametrize("kind", sorted(_UNIT_SETS))
def test_merging_does_not_depend_on_the_order_of_the_files(kind):
    """A saved shape is the merge of a whole set's files, taken in whatever order the
    set lists them. What one file lacks stays optional after a later file holds it
    again, so the same files give the same saved shape in any order, and a file that
    lacks it still matches."""
    units = _UNIT_SETS[kind]
    merged = {
        json.dumps(format_shapes.merge_shapes(order), sort_keys=True)
        for order in itertools.permutations(copy.deepcopy(units))
    }
    assert len(merged) == 1, merged
    saved = json.loads(merged.pop())
    for unit in units:
        assert format_shapes.shape_matches(unit, saved) == []


def test_an_npz_is_described_from_its_headers(tmp_path):
    row = formats.get("query_background")
    path = tmp_path / "background.npz"
    np.savez(path, vectors=np.zeros((5, 8), dtype="float32"), rows=np.arange(5))
    assert format_shapes.derive_shape(path, row) == {
        "arrays": {
            "vectors": {"dtype": "float32", "shape": ["N", "D"]},
            "rows": {"dtype": "int64", "shape": ["N"]},
        }
    }


@pytest.mark.parametrize(
    ("name", "unit", "arrays"),
    [
        # Another model's embedding width.
        ("query_background", "background.npz", {"vectors": (128, 768)}),
        # Another experiment's bouts, and another codebook's sample.
        (
            "temporal_fit",
            "fit.npz",
            {"dist": (40, 40), "sample": (12, 1024), "levels": (2, 12)},
        ),
    ],
)
def test_another_experiments_arrays_match_the_saved_shape(name, unit, arrays, tmp_path):
    """An axis whose length is the experiment's or the model's is named in the line's
    ``dims``, so another experiment's file is not a different shape."""
    saved = shapes.load(name, shapes.newest(formats.get(name)))[unit]
    path = tmp_path / unit
    np.savez(
        path,
        **{
            array: np.zeros(size, dtype=saved["arrays"][array]["dtype"])
            for array, size in arrays.items()
        },
    )
    derived = format_shapes.derive_shape(path, formats.get(name))
    assert set(derived["arrays"]) == set(arrays)
    found = format_shapes.shape_matches(derived, {"arrays": saved["arrays"]})
    assert [line for line in found if "of the saved shape is missing" not in line] == []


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
