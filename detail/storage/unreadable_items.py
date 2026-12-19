"""Every item of an experiment that cannot be read, with its reason.

**The class.** *A file that cannot be read costs more than the item it belongs to, or
costs it without a word.* Only ``config.yaml`` can stop an experiment from opening
(``DESIGN_PLAN.md`` §3 *One unreadable item stays small*). Any other file that is damaged,
or was made by a newer Detail, costs exactly its item, and the item is listed where it
would have been with its reason. A listing that reads only what it can read is half of
that: this module is the other half, the list of what it could not.

It reads what the listings read and nothing more: each item's own record, a run's
envelope and the files kept beside a run's outputs (``machine.yaml``, ``resources.yaml``).
It writes nothing, starts no reconcile, and finds each file's format in the table of
formats (``core/formats.py``), so a new kind of record is covered when its line is added.

The kinds are ``storage/notes.py:KINDS`` without ``experiment`` (Home's), plus:

- ``recording_run``: a recording's detection, tracking, embedding, keypoint detect or
  keypoint track run, whose entry in ``recording.yaml``, record or envelope cannot be read;
- ``stream``: a stream whose entry in ``recording.yaml`` cannot be read;
- ``example_set``; ``experiment_store`` (a store at the experiment's root);
- ``run_file``: a file beside a run's outputs that reading the outputs does not need. It
  costs only itself: the run is still listed and offered.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from collections.abc import Iterable
from pathlib import Path

from detail.core import formats
from detail.storage import analysis_runs
from detail.storage import comparisons
from detail.storage import datasets
from detail.storage import dirscan
from detail.storage import distill_runs
from detail.storage import example_sets
from detail.storage import experiment as experiment_store
from detail.storage import export_runs
from detail.storage import models
from detail.storage import recording as recording_store
from detail.storage import records
from detail.storage import runs

#: The stage name every progress report carries.
STAGE = "Reading records"

#: The formats of the files kept beside a run's outputs that reading them does not need.
RUN_FILE_FORMATS = frozenset({"run_machine", "run_resources"})

#: Kind → (the ids of its items, the folder of one). The experiment-level items.
_ITEM_KINDS: dict[str, tuple[Callable, Callable]] = {
    "run": (runs.discover_runs, runs.run_dir),
    "analysis_run": (analysis_runs.discover_analyses, analysis_runs.analysis_dir),
    "dataset": (datasets.discover_datasets, datasets.dataset_dir),
    "model": (models.discover_models, models.model_dir),
    "distill": (distill_runs.discover_runs, distill_runs.run_dir),
    "export_run": (export_runs.discover_exports, export_runs.export_dir),
    "comparison": (comparisons.discover_comparisons, comparisons.comparison_dir),
    "example_set": (example_sets.discover_sets, example_sets.set_dir),
}

#: Kind → the format of the one record its listing reads. With ``files=False`` this is
#: the only file of the item that is read.
_OWN_RECORD: dict[str, str] = {
    "run": "processing_run",
    "analysis_run": "analysis_run",
    "dataset": "dataset_record",
    "model": "model_record",
    "distill": "distill_run",
    "export_run": "export_run",
    "comparison": "comparison",
    "example_set": "example_set",
}

#: The kinds a recording's own listing holds.
_RECORDING_KINDS = ("recording", "recording_run", "stream")

#: Every kind :func:`unreadable_entries` can return, in the order it returns them.
KINDS: tuple[str, ...] = (
    *_RECORDING_KINDS,
    *_ITEM_KINDS,
    "experiment_store",
    "run_file",
)

_RECORD_KINDS = ("yaml", "json")


def _file_entry(
    experiment_dir: Path, path: Path, kind: str, item_id: str
) -> dirscan.UnreadableEntry | None:
    """The entry for ``path`` if the table places it and its reader refuses it."""
    rel = path.relative_to(experiment_dir).as_posix()
    row = formats.match(rel, "experiment")
    if row is None or row.kind not in _RECORD_KINDS:
        return None
    try:
        records.read_record(path, row.name)
    except dirscan.REPORTED_RECORD_ERRORS as refused:
        if row.name in RUN_FILE_FORMATS:
            kind = "run_file"
        return dirscan.unreadable_entry(kind, item_id, rel, refused)
    return None


def folder_entries(
    experiment_dir: Path | str, folder: Path | str, kind: str, item_id: str
) -> list[dirscan.UnreadableEntry]:
    """An entry for each record directly in ``folder`` that cannot be read: the item's own
    record and envelope as ``kind``, a file beside its outputs as ``run_file``."""
    experiment_dir = Path(experiment_dir)
    try:
        with os.scandir(folder) as scan:
            names = sorted(e.name for e in scan if e.name.endswith((".yaml", ".json")))
    except (FileNotFoundError, NotADirectoryError):
        return []
    found = []
    for name in names:
        entry = _file_entry(experiment_dir, Path(folder) / name, kind, item_id)
        if entry is not None:
            found.append(entry)
    return found


def own_record_entries(
    experiment_dir: Path | str, folder: Path | str, kind: str, item_id: str
) -> list[dirscan.UnreadableEntry]:
    """The entry for the item's own record if it cannot be read, and no other file.

    The record is the one file the item's listing reads, read here through the same
    cache, so after a listing this opens no file for an item that reads.
    """
    experiment_dir = Path(experiment_dir)
    row = formats.get(_OWN_RECORD[kind])
    place = next(pattern for where, pattern in row.places if where == "experiment")
    path = Path(folder) / place.rsplit("/", 1)[-1]
    try:
        records.read_record(path, row.name, cached=True)
    except FileNotFoundError:
        return []
    except dirscan.REPORTED_RECORD_ERRORS as refused:
        rel = path.relative_to(experiment_dir).as_posix()
        return [dirscan.unreadable_entry(kind, item_id, rel, refused)]
    return []


def recording_run_entries(
    experiment_dir: Path | str, recording_dir: Path | str, recording: dict
) -> list[dirscan.UnreadableEntry]:
    """The ``recording_run``, ``stream`` and ``run_file`` entries of one recording whose
    ``recording.yaml`` reads: each run-list or stream entry that is refused, then each
    readable run's record, envelope and run files."""
    recording_dir = Path(recording_dir)
    found = recording_store.unreadable_run_entries(
        recording_dir, recording, experiment_dir
    )
    for runs_key in recording_store.RUN_LISTS:
        for entry in recording_store.run_entries(recording, runs_key):
            output = entry.get("output")
            if not isinstance(output, str) or not output:
                continue
            found += folder_entries(
                experiment_dir,
                recording_dir / output,
                "recording_run",
                str(entry.get("id", "")),
            )
    return found


def run_file_entries(
    experiment_dir: Path | str, kind: str, item_id: str, record: dict | None = None
) -> list[dirscan.UnreadableEntry]:
    """The ``run_file`` entries of one run, for its page: the files beside its outputs
    that cannot be read.

    ``kind`` is an experiment-level kind (``run``, ``analysis_run``, ``dataset``, ...).
    A processing run keeps its run files in each recording's own run folder, so with its
    ``record`` those folders are read too, found through the run's ``per_recording``.
    """
    experiment_dir = Path(experiment_dir)
    _discover, folder_of = _ITEM_KINDS[kind]
    found = folder_entries(
        experiment_dir, folder_of(experiment_dir, item_id), kind, item_id
    )
    per_recording = (record or {}).get("per_recording")
    for recording_id, stage in (
        per_recording.items() if isinstance(per_recording, dict) else ()
    ):
        stage_id = stage.get("run_id") if isinstance(stage, dict) else None
        if not stage_id:
            continue
        found += recording_run_file_entries(experiment_dir, recording_id, stage_id)
    return [entry for entry in found if entry.kind == "run_file"]


def recording_run_file_entries(
    experiment_dir: Path | str, recording_id: str, run_id: str
) -> list[dirscan.UnreadableEntry]:
    """The ``run_file`` entries of one recording's run ``run_id`` (any stage)."""
    experiment_dir = Path(experiment_dir)
    recording_dir = experiment_store.recording_path(experiment_dir, recording_id)
    try:
        recording = recording_store.read_recording(recording_dir)
    except dirscan.REPORTED_RECORD_ERRORS:
        return []  # the recording itself is the unreadable item, listed as one
    found = []
    for runs_key in recording_store.RUN_LISTS:
        for entry in recording_store.run_entries(recording, runs_key):
            output = entry.get("output")
            if entry.get("id") == run_id and isinstance(output, str) and output:
                found += folder_entries(
                    experiment_dir, recording_dir / output, "recording_run", run_id
                )
    return [entry for entry in found if entry.kind == "run_file"]


def _recording_entries(
    experiment_dir: Path, recording_id: str, descend: bool, files: bool = True
) -> list[dirscan.UnreadableEntry]:
    recording_dir = experiment_store.recording_path(experiment_dir, recording_id)
    path = recording_dir / recording_store.RECORDING_FILENAME
    try:
        recording = recording_store.read_recording(recording_dir)
    except dirscan.REPORTED_RECORD_ERRORS as refused:
        return [
            dirscan.unreadable_entry(
                "recording",
                recording_id,
                path.relative_to(experiment_dir).as_posix(),
                refused,
            )
        ]
    if not descend:
        return []
    if not files:
        return recording_store.unreadable_run_entries(
            recording_dir, recording, experiment_dir
        )
    return recording_run_entries(experiment_dir, recording_dir, recording)


def _store_entries(experiment_dir: Path) -> list[dirscan.UnreadableEntry]:
    """A store at the experiment's root that cannot be read (``config.yaml`` is not one:
    it is the experiment, and stops it from opening)."""
    found = []
    for path in sorted(experiment_dir.glob("*.yaml")):
        if path.name == experiment_store.CONFIG_FILENAME:
            continue
        entry = _file_entry(experiment_dir, path, "experiment_store", path.name)
        if entry is not None:
            found.append(entry)
    return found


def check_kinds(kinds: Iterable[str] | None) -> frozenset[str]:
    """``kinds`` as a set, every kind when ``None``.

    Raises:
        ValueError: a kind this module does not list; the message names them.
    """
    if kinds is None:
        return frozenset(KINDS)
    wanted = frozenset(kinds)
    unknown = sorted(wanted - set(KINDS))
    if unknown:
        raise ValueError(
            f"unknown kind of item {', '.join(map(repr, unknown))}; "
            f"the kinds are {', '.join(KINDS)}"
        )
    return wanted


def unreadable_entries(
    experiment_dir: Path | str,
    progress: Callable[[str, float, str], None] | None = None,
    *,
    kinds: Iterable[str] | None = None,
    files: bool = True,
) -> list[dirscan.UnreadableEntry]:
    """Every item of the experiment that cannot be read.

    Args:
        experiment_dir: The experiment.
        progress: Called ``(STAGE, fraction of items read, the item's id)`` per item.
        kinds: Limit the answer to these kinds, and the reading to the listings that hold
            them (``{"recording"}`` reads each ``recording.yaml`` and no run folder).
            ``None`` is every kind.
        files: Read every record in each item's folder (its envelope and run files, and
            each run folder of a recording). ``False`` reads each item's own record and
            nothing else, the file its listing already reads: what a page drawn on every
            open may afford. It then finds no ``run_file`` entry, and a run of a
            recording only where its entry in ``recording.yaml`` is refused.

    Raises:
        ValueError: an unknown kind.
    """
    experiment_dir = Path(experiment_dir)
    wanted = check_kinds(kinds)
    per_item = folder_entries if files else own_record_entries
    work: list[tuple[str, Callable[[], list[dirscan.UnreadableEntry]]]] = []
    if wanted & {*_RECORDING_KINDS, "run_file"}:
        descend = bool(wanted - {"recording"})
        for recording_id in experiment_store.discover_recordings(experiment_dir):
            work.append(
                (
                    recording_id,
                    lambda rid=recording_id: _recording_entries(
                        experiment_dir, rid, descend, files
                    ),
                )
            )
    for kind, (discover, folder_of) in _ITEM_KINDS.items():
        if not wanted & {kind, "run_file"}:
            continue
        for item_id in discover(experiment_dir):
            work.append(
                (
                    item_id,
                    lambda k=kind, i=item_id, f=folder_of: per_item(
                        experiment_dir, f(experiment_dir, i), k, i
                    ),
                )
            )
    if "experiment_store" in wanted:
        work.append(("stores", lambda: _store_entries(experiment_dir)))
    found: list[dirscan.UnreadableEntry] = []
    for index, (item_id, read) in enumerate(work):
        if progress is not None:
            progress(STAGE, index / len(work), item_id)
        found += [entry for entry in read() if entry.kind in wanted]
    if progress is not None:
        progress(STAGE, 1.0, "")
    order = {kind: index for index, kind in enumerate(KINDS)}
    return sorted(found, key=lambda entry: order[entry.kind])
