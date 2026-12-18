"""What using Detail may write into a run folder, and the check that nothing else changed.

The rule the rewrite test holds (``DESIGN_PLAN.md`` section 28): opening an experiment made
by an older Detail, looking at it, exporting from it and noting on it never rewrites a
result. A run folder is a folder holding one of ``RUN_RECORDS``. ``MAY_WRITE`` is the whole
list of files the app may touch inside one without the user editing anything, and how; a
change to any other file, or a change of another kind, is a rewrite.

``how`` is one of:

- ``any``: created, replaced or deleted (logs, locks, live progress, the user's note);
- ``keys``: a record that may change only in the named keys (a status adopted by a
  reconcile). The two parsed records are compared with those keys removed;
- ``replace``: a cache, rebuilt from the result it sits beside;
- ``add``: a new file may appear; an existing one never changes (a pinned snapshot);
- ``append``: the old bytes stay as the start of the new (a log of human decisions).
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import yaml

#: A folder holding one of these is a run folder.
RUN_RECORDS = (
    "job.json",
    "run.yaml",
    "analysis.yaml",
    "distill.yaml",
    "export_run.yaml",
    "comparison.yaml",
    "model.yaml",
    "dataset.yaml",
    "tool.yaml",
)


@dataclass(frozen=True)
class MayWrite:
    """One kind of file the app may write in a run folder.

    ``pattern`` is matched against the file's path from the run folder (``*`` crosses
    folders). ``keys`` lists what a ``keys`` entry may change, as dotted paths where ``*``
    stands for any one key.
    """

    pattern: str
    how: str
    why: str
    keys: tuple[str, ...] = ()


_STATUS = "status adopted by a reconcile"

MAY_WRITE: tuple[MayWrite, ...] = (
    MayWrite("notes.md", "any", "the user's note"),
    MayWrite(
        "job.json",
        "keys",
        "status adopted by a reconcile, a stop or a cancel",
        ("status", "error", "progress", "pid"),
    ),
    MayWrite(
        "run.yaml",
        "keys",
        "status adopted by a reconcile or a cancel",
        ("status", "per_recording.*.status", "per_recording.*.error"),
    ),
    MayWrite("analysis.yaml", "keys", _STATUS, ("status", "error")),
    MayWrite("model.yaml", "keys", _STATUS, ("status", "error")),
    MayWrite("dataset.yaml", "keys", _STATUS, ("status", "error")),
    MayWrite("export_run.yaml", "keys", _STATUS, ("status", "error")),
    MayWrite(
        "distill.yaml",
        "keys",
        _STATUS,
        ("status", "error", "stages.*.status", "stages.*.error"),
    ),
    MayWrite("node_cache.zarr/*", "replace", "a cache"),
    MayWrite("frames/*", "replace", "a cache"),
    MayWrite("snapshots/*", "add", "an export or a comparison pins a result"),
    MayWrite("audit.csv", "append", "human decisions"),
    MayWrite("clip_review.csv", "append", "human decisions"),
    MayWrite("history.jsonl", "append", "the log of edits"),
    MayWrite("activity.csv", "append", "the activity log"),
    MayWrite("worker.log", "any", "a log"),
    MayWrite("coordinator.log", "any", "a log"),
    MayWrite("*.lock", "any", "a lock"),
    MayWrite(".ids.yaml", "any", "the id mark"),
    MayWrite(".ids.lock", "any", "a lock"),
    MayWrite("cancel", "any", "a request to cancel"),
    MayWrite("stop", "any", "a request to stop"),
    MayWrite("coordinator.pid", "any", "live process state"),
    MayWrite("progress.json", "any", "live progress"),
    MayWrite("parts/*.json", "any", "live progress"),
)


def run_folders(root: Path) -> list[Path]:
    """Every run folder under ``root``, sorted."""
    found = {
        path.parent
        for name in RUN_RECORDS
        for path in root.rglob(name)
        if path.is_file()
    }
    return sorted(found)


def run_folder_of(path: Path, folders: set[Path]) -> Path | None:
    """The innermost run folder a file is in, or ``None``."""
    for parent in path.parents:
        if parent in folders:
            return parent
    return None


def snapshot(root: Path) -> dict[str, bytes]:
    """``{path from root: bytes}`` for every file in every run folder under ``root``.

    The bytes and not only a hash, so an ``append`` or ``keys`` entry can be checked.
    """
    files: dict[str, bytes] = {}
    for folder in run_folders(root):
        for path in folder.rglob("*"):
            if path.is_file():
                files[path.relative_to(root).as_posix()] = path.read_bytes()
    return files


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _parse(name: str, data: bytes) -> dict:
    text = data.decode("utf-8-sig")
    parsed = json.loads(text) if name.endswith(".json") else yaml.safe_load(text)
    if not isinstance(parsed, dict):
        raise ValueError(f"{name} does not hold a mapping")
    return parsed


def _without(record, keys: list[list[str]]):
    """``record`` with every dotted path in ``keys`` removed."""
    if not isinstance(record, dict):
        return record
    out = {}
    for key, value in record.items():
        deeper = []
        dropped = False
        for path in keys:
            if path[0] not in ("*", key):
                continue
            if len(path) == 1:
                dropped = True
            else:
                deeper.append(path[1:])
        if dropped:
            continue
        kept = _without(value, deeper) if deeper else value
        if deeper and kept == {}:
            # An entry that held nothing but the keys that may change: one a reconcile
            # added (a recording the coordinator never started) reads the same as none.
            continue
        out[key] = kept
    return out


def _entry_for(relative_in_run: str) -> MayWrite | None:
    name = relative_in_run.rsplit("/", 1)[-1]
    for entry in MAY_WRITE:
        if "/" in entry.pattern:
            if fnmatch.fnmatchcase(relative_in_run, entry.pattern):
                return entry
        elif fnmatch.fnmatchcase(name, entry.pattern):
            return entry
    return None


def _judge(entry: MayWrite, name: str, old: bytes | None, new: bytes | None) -> str:
    """Why this change is not one ``entry`` allows, or ``""`` when it is."""
    if entry.how in ("any", "replace"):
        return ""
    if entry.how == "add":
        return "" if old is None else "an existing pinned file changed or was removed"
    if entry.how == "append":
        if new is None:
            return "was removed"
        return "" if new.startswith(old or b"") else "earlier rows changed"
    if old is None or new is None:
        return "was added" if old is None else "was removed"
    keys = [key.split(".") for key in entry.keys]
    if _without(_parse(name, old), keys) == _without(_parse(name, new), keys):
        return ""
    return f"changed outside {', '.join(entry.keys)}"


def rewrites(
    before: dict[str, bytes], after: dict[str, bytes], root: Path
) -> list[str]:
    """Every change between two snapshots that ``MAY_WRITE`` does not allow, one line each.

    A file in a run folder that exists only in ``after`` belongs to the run folder it was
    in before (a new export or a new run is not part of this check, and its folder is
    skipped).
    """
    folders = {root / path for path in _folders_of(before)}
    found = []
    for relative in sorted(set(before) | set(after)):
        old, new = before.get(relative), after.get(relative)
        if old == new:
            continue
        folder = run_folder_of(root / relative, folders)
        if folder is None:
            continue
        in_run = (root / relative).relative_to(folder).as_posix()
        entry = _entry_for(in_run)
        if entry is None:
            what = "added" if old is None else "removed" if new is None else "changed"
            found.append(f"{relative}: {what}, and nothing allows it")
            continue
        why = _judge(entry, in_run, old, new)
        if why:
            found.append(f"{relative}: {why} (allowed: {entry.how}, {entry.why})")
    return found


def _folders_of(files: dict[str, bytes]) -> set[str]:
    """The run folders a snapshot's files show, as paths from the root."""
    folders = set()
    for relative in files:
        head, _, name = relative.rpartition("/")
        if name in RUN_RECORDS:
            folders.add(head)
    return folders
