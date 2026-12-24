"""Where the heads trained on an example set are kept (§26 "Keypoint heads").

```
<experiment>/examples/ex_01/heads/
├── <key>.<sha12>.npz          one training: every head's weights
├── <key>.<sha12>.yaml         its record: what it was trained on, where, when, how long
├── <key>.held_out.json        the held-out check of that training's examples, when it was run
└── <key>.lock                 held while the heads for <key> are being trained
```

``key`` is a digest of everything the heads learn from (``KeypointHeadMethod.training_key``),
so editing a mark, the skeleton or the recipe asks for other heads and leaves these alone.
``sha12`` begins the hash of the weights themselves: two trainings of one key can differ in
their last digits (a GPU does not add in a fixed order), so a file is named by what it holds,
is **never overwritten**, and a run records the exact one it used. The weights are written
first and the record last, so weights with no record (a stopped write) are read by nothing.

Beside the example set, not in a run or a machine's cache: every recording's run, the test
window and the label stage read the same file, it travels with the experiment, and it goes
when the set is deleted (refused while a run lists the set).
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np

from detail.core import atomic
from detail.core.errors import UnreadableFileError
from detail.core.records import display_path
from detail.storage import example_sets
from detail.storage import records

HEADS_DIR = "heads"
#: The lines of the two records in ``core/formats.py``.
HEADS_RECORD = "keypoint_heads"
CHECK_RECORD = "keypoint_heads_check"
_SHA_NAME = 12


def heads_dir(experiment_dir: Path | str, set_id: str) -> Path:
    return example_sets.set_dir(experiment_dir, set_id) / HEADS_DIR


def lock_path(experiment_dir: Path | str, set_id: str, key: str) -> Path:
    """The lock a trainer holds for ``key``; makes the folder it lives in."""
    folder = heads_dir(experiment_dir, set_id)
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{key}.lock"


def content_sha256(arrays: dict[str, np.ndarray]) -> str:
    """The hash of the weights: names, types, shapes and bytes, in name order."""
    h = hashlib.sha256()
    for name in sorted(arrays):
        a = np.asarray(arrays[name])
        h.update(f"{name}|{a.dtype.str}|{a.shape}|".encode("utf-8"))
        h.update(a.tobytes())
    return h.hexdigest()


def write(
    experiment_dir: Path | str,
    set_id: str,
    key: str,
    arrays: dict[str, np.ndarray],
    facts: dict,
) -> dict:
    """Store one training and return its record (:func:`read`'s second value)."""
    sha = content_sha256(arrays)
    folder = heads_dir(experiment_dir, set_id)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{key}.{sha[:_SHA_NAME]}.npz"
    if not path.is_file():
        buffer = io.BytesIO()
        np.savez(buffer, **arrays)
        # Its own name per hash, so two processes training one key never share a temp file.
        tmp = folder / (path.name + ".tmp")
        tmp.write_bytes(buffer.getvalue())
        atomic.replace(tmp, path)
    record = path.with_suffix(".yaml")
    if not record.is_file():
        records.write_record(record, HEADS_RECORD, {"key": key, "sha256": sha, **facts})
    return _record(experiment_dir, path)


def _record(experiment_dir: Path | str, path: Path) -> dict:
    """What a run records about the weights at ``path``: their file, then their record."""
    held = records.read_record(path.with_suffix(".yaml"), HEADS_RECORD)
    return {
        "file": path.relative_to(Path(experiment_dir)).as_posix(),
        **{k: v for k, v in held.items() if k != "schema_version"},
    }


def _damaged(path: Path, what: str) -> UnreadableFileError:
    shown = display_path(path)
    return UnreadableFileError(
        f"{shown}, trained keypoint heads, cannot be read: {what}. Delete it and the .yaml "
        "beside it and run again: the heads are trained from the example set.",
        path=shown,
        format=HEADS_RECORD,
    )


def read(experiment_dir: Path | str, path: Path) -> tuple[dict[str, np.ndarray], dict]:
    """``(arrays, record)`` of the weights at ``path``.

    Raises:
        StoredFormatError: The record is damaged, or a newer Detail made it.
        UnreadableFileError: The weights cannot be read, or are not the ones the record was
            written for.
    """
    record = _record(experiment_dir, path)
    try:
        with np.load(io.BytesIO(path.read_bytes()), allow_pickle=False) as data:
            arrays = {name: data[name] for name in data.files}
    except (ValueError, KeyError, EOFError, OSError, zipfile.BadZipFile) as exc:
        raise _damaged(path, "the file is damaged or gone") from exc
    if content_sha256(arrays) != record.get("sha256"):
        raise _damaged(path, "it does not hold the weights its record was written for")
    return arrays, record


def find(
    experiment_dir: Path | str, set_id: str, key: str
) -> tuple[dict[str, np.ndarray], dict] | None:
    """The heads stored for ``key``, or None. Where one key was trained twice, every
    reader takes the one trained first (then the lower hash), so they all agree."""
    paths = sorted(heads_dir(experiment_dir, set_id).glob(f"{key}.*.yaml"))
    if not paths:
        return None
    stored = [read(experiment_dir, path.with_suffix(".npz")) for path in paths]
    return min(stored, key=lambda s: (str(s[1].get("trained_at")), s[1]["sha256"]))


def read_held_out(experiment_dir: Path | str, set_id: str, key: str) -> list | None:
    """The stored held-out rows for ``key``, or None when the check has not been run."""
    path = heads_dir(experiment_dir, set_id) / f"{key}.held_out.json"
    if not path.is_file():
        return None
    return records.read_record(path, CHECK_RECORD)["rows"]


def write_held_out(
    experiment_dir: Path | str, set_id: str, key: str, rows: list[dict]
) -> None:
    folder = heads_dir(experiment_dir, set_id)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{key}.held_out.json"
    records.write_record(path, CHECK_RECORD, {"rows": rows})
