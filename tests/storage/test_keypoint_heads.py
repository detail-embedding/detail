"""Where trained keypoint heads are kept (§26 *Keypoint heads*): content-named files beside the
example set, never overwritten, read back whole or refused."""

import numpy as np
import pytest

from detail.core.errors import UnreadableFileError
from detail.storage import keypoint_heads as store

ARRAYS = {
    "head_0/0.weight": np.arange(6, dtype=np.float32).reshape(2, 3),
    "taught": np.array([True, False]),
    "channels": np.array(8, np.int64),
}
FACTS = {
    "head": "conv",
    "recipe_version": 1,
    "examples": 3,
    "device": "cpu",
    "seconds": 1.5,
    "trained_at": "2026-12-24T10:00:00Z",
}


def test_what_is_written_reads_back_and_the_record_is_relative(tmp_path):
    record = store.write(tmp_path, "ex_01", "abc", ARRAYS, FACTS)
    sha = store.content_sha256(ARRAYS)
    assert record == {
        "file": f"examples/ex_01/heads/abc.{sha[:12]}.npz",
        "key": "abc",
        "sha256": sha,
        **FACTS,
    }
    arrays, again = store.find(tmp_path, "ex_01", "abc")
    assert again == record
    assert set(arrays) == set(ARRAYS)
    for name, value in ARRAYS.items():
        np.testing.assert_array_equal(arrays[name], value)
        assert arrays[name].dtype == value.dtype
    assert store.find(tmp_path, "ex_01", "other") is None
    assert store.find(tmp_path, "ex_02", "abc") is None
    held = store.heads_dir(tmp_path, "ex_01")
    assert sorted(p.name for p in held.iterdir()) == [
        f"abc.{sha[:12]}.npz",
        f"abc.{sha[:12]}.yaml",
    ], "no temporary file is left"
    text = (held / f"abc.{sha[:12]}.yaml").read_text(encoding="utf-8-sig")
    assert text.startswith("schema_version: 1\n")


def test_a_second_training_never_replaces_the_first_and_every_reader_takes_one(
    tmp_path,
):
    later = {**ARRAYS, "head_0/0.weight": ARRAYS["head_0/0.weight"] + 1}
    second = store.write(
        tmp_path, "ex_01", "abc", later, {**FACTS, "trained_at": "2026-12-24T11:00:00Z"}
    )
    first = store.write(tmp_path, "ex_01", "abc", ARRAYS, FACTS)
    assert first["file"] != second["file"]
    assert store.find(tmp_path, "ex_01", "abc")[1] == first, "the one trained first"
    arrays, _record = store.read(tmp_path, tmp_path / second["file"])
    np.testing.assert_array_equal(arrays["head_0/0.weight"], later["head_0/0.weight"])


def test_the_same_weights_written_again_leave_the_file_alone(tmp_path):
    record = store.write(tmp_path, "ex_01", "abc", ARRAYS, FACTS)
    path = tmp_path / record["file"]
    before = path.read_bytes()
    store.write(tmp_path, "ex_01", "abc", ARRAYS, {**FACTS, "seconds": 9.0})
    assert path.read_bytes() == before


def test_weights_whose_record_was_never_written_are_not_found(tmp_path):
    """The record goes last, so a write that stopped between the two leaves nothing to read,
    and writing again completes it."""
    record = store.write(tmp_path, "ex_01", "abc", ARRAYS, FACTS)
    (tmp_path / record["file"]).with_suffix(".yaml").unlink()
    assert store.find(tmp_path, "ex_01", "abc") is None
    assert store.write(tmp_path, "ex_01", "abc", ARRAYS, FACTS) == record
    assert store.find(tmp_path, "ex_01", "abc")[1] == record


@pytest.mark.parametrize("damage", ["cut", "empty", "changed", "gone"])
def test_a_damaged_file_is_named_and_never_used(tmp_path, damage):
    record = store.write(tmp_path, "ex_01", "abc", ARRAYS, FACTS)
    path = tmp_path / record["file"]
    if damage == "cut":
        path.write_bytes(path.read_bytes()[:-40])
    elif damage == "empty":
        path.write_bytes(b"")
    elif damage == "gone":
        path.unlink()
    else:  # readable, but not the weights it was written with
        with np.load(path) as data:
            held = {k: data[k] for k in data.files}
        held["head_0/0.weight"] = held["head_0/0.weight"] + 1
        with path.open("wb") as f:
            np.savez(f, **held)
    with pytest.raises(UnreadableFileError, match=r"abc\..*Delete it"):
        store.find(tmp_path, "ex_01", "abc")


def test_the_held_out_rows_round_trip(tmp_path):
    rows = [{"frame": 0, "point": "nose", "score": 0.9, "error_px": 1.5, "body_px": 80}]
    assert store.read_held_out(tmp_path, "ex_01", "abc") is None
    store.write_held_out(tmp_path, "ex_01", "abc", rows)
    assert store.read_held_out(tmp_path, "ex_01", "abc") == rows
    assert store.find(tmp_path, "ex_01", "abc") is None, "not mistaken for heads"
