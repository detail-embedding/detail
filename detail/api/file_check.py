"""The file check: read every record, table and array of an experiment, and report.

``check_experiment_files`` walks an experiment's folder, finds each file's format in the
table of formats (``core/formats.py``), reads it the way Detail reads it, and returns a
:class:`FileCheckReport` naming every file this Detail cannot read, with the reason
(``DESIGN_PLAN.md`` §15 *Unreadable items and the file check*).

**It writes nothing.** No file is written, renamed or deleted, no run is reconciled, and no
cache or log is written. It does not open the experiment either: it is handed a folder, so
it works on an experiment this Detail refuses to open, where a newer ``config.yaml`` is
reported and nothing below it is read.

What "read" means, by the kind of file:

- a record (YAML, JSON): the record doorway, then its typed reader where it has one (a
  run's job through ``job_from_dict``);
- a CSV, JSONL or npz file: parsed whole, every row and every array
  (``format_shapes.derive_shape``). That shows the file is whole and well formed; it is
  not the format's own reader, which differs from one format to the next;
- a zarr store: the zarr doorway, then each array's metadata and one chunk (every chunk
  with ``deep``). A store is one row, not one per chunk file;
- media, text, markers and files made for other programs: ``listed``, never opened. They
  are counted apart from the files that were read, so "read" means read.

A file no line of the table places is ``not_detail``: something a person put there. It is
listed and is never a problem.
"""

from __future__ import annotations

import csv
import dataclasses
import importlib
import os
import time
import zipfile
import zlib
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from detail.core import buildinfo
from detail.core import formats
from detail.core import records as core_records
from detail.core.dataclasses import is_job_type
from detail.core.dataclasses import job_from_dict
from detail.core.errors import NewerFormatError
from detail.core.errors import PreReleaseFormatError
from detail.core.errors import StoredFormatError
from detail.core.errors import UnreadableFileError
from detail.storage import dirscan
from detail.storage import experiment as experiment_store
from detail.storage import experiment_lock
from detail.storage import format_shapes
from detail.storage import records
from detail.storage import removal
from detail.storage import unreadable_items
from detail.storage import zarr_store

LISTING = "Listing files"
READING = "Reading"

OK = "ok"
LISTED = "listed"
NEWER = "newer"
PRE_RELEASE = "pre_release"
UNREADABLE = "unreadable"
NOT_DETAIL = "not_detail"

#: The statuses that make a report not ``ok``.
PROBLEMS = (NEWER, PRE_RELEASE, UNREADABLE)

#: What the counts line calls each status, in the order it lists them.
STATUS_WORDS = {
    OK: "read",
    LISTED: "listed only",
    NOT_DETAIL: "not Detail files",
    NEWER: "made by a newer Detail",
    PRE_RELEASE: "made by a pre-release Detail",
    UNREADABLE: "cannot be read",
}

NO_RECORD = "a run folder with no record: an id claimed and never written"

_RECORD_KINDS = ("yaml", "json")
_TABLE_KINDS = ("csv", "jsonl", "npz")

Progress = Callable[[str, float, str], None]


@dataclass(frozen=True)
class FileResult:
    """One file (or one zarr store) the check found, and what reading it gave."""

    path: str  # relative POSIX
    format: str | None  # None for a file that matches no line
    number: int | None  # None when not read or not numbered
    # "ok" (read) | "listed" (Detail's, never opened: media, text, a marker) | "newer"
    # | "pre_release" | "unreadable" | "not_detail"
    status: str
    reason: str  # "" for ok, else the sentence
    detail: str  # the one-line detail, or ""


@dataclass(frozen=True)
class FileCheckReport:
    """What a file check found."""

    experiment: str  # the folder name
    experiment_number: int | None  # None when config.yaml cannot be read
    detail_version: str  # core/buildinfo.py's name for this copy
    files: tuple[FileResult, ...]  # every file found, in path order
    features: tuple[str, ...]  # ids of EXPERIMENT_FEATURES found
    feature_problems: tuple[str, ...]
    elapsed_s: float

    @property
    def counts(self) -> dict[str, int]:
        """How many files have each status, every status present."""
        found = {status: 0 for status in STATUS_WORDS}
        for result in self.files:
            found[result.status] += 1
        return found

    @property
    def ok(self) -> bool:
        """No newer, pre-release or unreadable file, and no feature problem."""
        return not self.feature_problems and not self.problems

    @property
    def problems(self) -> tuple[FileResult, ...]:
        """The files that make the report not ok."""
        return tuple(result for result in self.files if result.status in PROBLEMS)

    def as_mapping(self) -> dict:
        """The report as plain data, for ``--json``."""
        body = dataclasses.asdict(self)
        body["files"] = [dataclasses.asdict(result) for result in self.files]
        body["features"] = list(self.features)
        body["feature_problems"] = list(self.feature_problems)
        body["counts"] = self.counts
        body["ok"] = self.ok
        return body


# --------------------------------------------------------------------------- #
# reading one unit
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class _Unit:
    """One file, or one zarr store or folder read as a whole."""

    rel: str  # from the experiment folder
    format: formats.Format | None
    size: int


def _refusal(rel: str, row: formats.Format, exc: BaseException) -> FileResult:
    if isinstance(exc, NewerFormatError):
        status = NEWER
    elif isinstance(exc, PreReleaseFormatError):
        status = PRE_RELEASE
    else:
        status = UNREADABLE
    entry = dirscan.unreadable_entry("", "", rel, exc)
    found = exc.found if isinstance(exc, StoredFormatError) else None
    detail = entry.detail if entry.detail != entry.reason else ""
    return FileResult(rel, row.name, found, status, entry.reason, detail)


def _number(body: Mapping, row: formats.Format) -> int | None:
    if not row.numbered:
        return None
    found = body.get(core_records.NUMBER_KEY, 1)
    return found if isinstance(found, int) else None


def _read_record(path: Path, row: formats.Format) -> tuple[int | None, Mapping]:
    """Read a record through the doorway, then through its typed reader."""
    body = records.read_record(path, row.name)
    job = body.get("job") if row.name == "job_envelope" else None
    if isinstance(job, Mapping):
        _runner_modules()
        # A job of a module this Detail no longer has is still a readable record: its
        # settings belong to a type that is gone, so there is nothing to read them with.
        if is_job_type(job.get("type")):
            try:
                job_from_dict(dict(job))
            except KeyError as missing:
                raise _damaged(path, row, f"its job has no {missing}") from missing
            except TypeError as wrong:
                raise _damaged(path, row, f"its job does not read: {wrong}") from wrong
    return _number(body, row), body


def _damaged(path: Path, row: formats.Format, what: str) -> UnreadableFileError:
    """A record that parses and that its typed reader cannot build from: a member it
    needs is missing or is not what it expects. Raised only around the typed reader, so
    the same errors anywhere else in the check are the check's own bugs and are not
    reported as a person's damaged file."""
    shown = core_records.display_path(path)
    return UnreadableFileError(
        f"{shown} cannot be read: {what}.", path=shown, format=row.name
    )


def _runner_modules():
    """``executor.runners`` with every runner module imported, so each has registered
    its job type and its settings. Lazily: the runner modules import the stages, which a
    listing of files has no use for."""
    from detail.api._runner_modules import PIPELINE_RUNNERS
    from detail.executor import runners

    runners.import_runner_modules(PIPELINE_RUNNERS)
    return runners


def _read_store(path: Path, row: formats.Format, deep: bool) -> int | None:
    """Open a zarr store through the doorway and read one chunk of each array (every
    chunk with ``deep``)."""
    group = zarr_store.open_group(path, mode="r", format=row.name)
    for _name, array in _arrays(group):
        if not array.size:
            continue
        if deep:
            array[...]
        else:
            array[tuple(slice(0, chunk) for chunk in array.chunks)]
    found = group.attrs.get(core_records.NUMBER_KEY, 1) if row.numbered else None
    return found if isinstance(found, int) else None


def _arrays(group) -> Iterable[tuple[str, object]]:
    for name, member in group.members():
        if hasattr(member, "members"):
            yield from _arrays(member)
        else:
            yield name, member


#: What damaged data raises from the readers below besides the doorways' own errors: an
#: ``.npz`` that is not a zip, a compressed zarr chunk that does not decompress (its codec
#: raises ``RuntimeError``), a file cut short, a CSV field past the csv module's limit (a
#: zero-filled file), and an OS error such as EIO or a folder where a file should be. Each
#: is that file's problem: reported on its line, and the check goes on. ``KeyError`` and
#: ``TypeError`` are not here: from the check's own code they are bugs, not damage.
_DAMAGED_DATA_ERRORS = (
    OSError,
    EOFError,
    zipfile.BadZipFile,
    zlib.error,
    csv.Error,
    RuntimeError,
)


def _read_unit(root: Path, unit: _Unit, deep: bool) -> tuple[FileResult, Mapping]:
    """Read one unit; the record's body is returned for the feature detectors."""
    row = unit.format
    if row is None:
        return FileResult(unit.rel, None, None, NOT_DETAIL, "", ""), {}
    path = root / unit.rel
    number: int | None = None
    body: Mapping = {}
    try:
        if row.kind in _RECORD_KINDS and path.suffix in (".yaml", ".yml", ".json"):
            number, body = _read_record(path, row)
        elif row.kind == "zarr":
            number = _read_store(path, row, deep)
        elif row.kind in _TABLE_KINDS and format_shapes.has_shape(path, row):
            format_shapes.derive_shape(path, row)
        else:
            return FileResult(unit.rel, row.name, None, LISTED, "", ""), {}
    except dirscan.REPORTED_RECORD_ERRORS + _DAMAGED_DATA_ERRORS as refused:
        return _refusal(unit.rel, row, refused), {}
    return FileResult(unit.rel, row.name, number, OK, "", ""), body


# --------------------------------------------------------------------------- #
# listing
# --------------------------------------------------------------------------- #
def _units(
    root: Path, rel_paths: Iterable[str], progress: Progress | None
) -> list[_Unit]:
    """The units ``rel_paths`` fall into: a file, or the store or folder it is in."""
    found: dict[str, _Unit] = {}
    for count, rel in enumerate(rel_paths, start=1):
        if progress is not None and count % 200 == 0:
            progress(LISTING, 0.0, f"{count:,} files")
        try:
            size = (root / rel).stat().st_size
        except OSError:
            size = 0
        place = formats.match_place(rel, "experiment")
        if place is None:
            found[rel] = _Unit(rel, None, size)
            continue
        key = place.unit if place.format.kind in formats.FOLDER_KINDS else rel
        held = found.get(key)
        found[key] = _Unit(key, place.format, size + (held.size if held else 0))
    if progress is not None:
        progress(LISTING, 0.0, f"{len(found):,} files")
    return [found[key] for key in sorted(found)]


def _walk(root: Path) -> Iterable[str]:
    """Every file under ``root``, but none in the lock folder: it names one computer at one
    moment and is not part of the experiment (``DESIGN_PLAN.md`` §6, *Export, import, and
    older copies*), and it changes while Detail runs anywhere on the drive."""
    for folder, dirs, names in os.walk(root):
        if Path(folder) == root and experiment_lock.LOCK_DIRNAME in dirs:
            dirs.remove(experiment_lock.LOCK_DIRNAME)
        dirs[:] = [name for name in dirs if not removal.is_moved_aside(name)]
        for name in names:
            yield (Path(folder) / name).relative_to(root).as_posix()


def _folders_with_no_record(experiment_dir: Path) -> list[FileResult]:
    """A row for each run folder that holds no record: an id claimed and never written.
    Ids are never reused, so the folder stays; it is listed and is never a problem."""
    found = []
    for _kind, (discover, folder_of) in unreadable_items.ITEM_KINDS.items():
        parent = folder_of(experiment_dir, "_").parent
        with_record = set(discover(experiment_dir))
        for folder in dirscan.child_dirs(parent):
            if folder.name not in with_record and not removal.is_moved_aside(
                folder.name
            ):
                rel = folder.relative_to(experiment_dir).as_posix() + "/"
                found.append(FileResult(rel, None, None, NOT_DETAIL, "", NO_RECORD))
    return found


# --------------------------------------------------------------------------- #
# features
# --------------------------------------------------------------------------- #
def _detectors() -> dict[str, Callable[[Mapping], object]]:
    found = {}
    for feature in formats.EXPERIMENT_FEATURES.values():
        module_name, _, name = feature.detector.partition(":")
        found[feature.id] = getattr(importlib.import_module(module_name), name)
    return found


def _features_in(body: Mapping, detectors: Mapping[str, Callable]) -> set[str]:
    """The features ``body`` holds. A detector answers yes or no, or with the ids it
    found (``stored_features.job_features``)."""
    held = set()
    for feature_id, detect in detectors.items():
        answer = detect(body)
        if answer is True or (
            isinstance(answer, (set, frozenset, list, tuple)) and feature_id in answer
        ):
            held.add(feature_id)
    return held


# --------------------------------------------------------------------------- #
# the check
# --------------------------------------------------------------------------- #
def _check(
    root: Path,
    rel_paths: Iterable[str],
    progress: Progress | None,
    *,
    deep: bool,
) -> tuple[list[FileResult], dict[str, list[str]]]:
    units = _units(root, rel_paths, progress)
    total = sum(unit.size for unit in units if unit.format is not None) or 1
    detectors = _detectors()
    results: list[FileResult] = []
    held: dict[str, list[str]] = {}
    read = 0
    for unit in units:
        if progress is not None:
            progress(READING, min(read / total, 1.0), unit.rel)
        result, body = _read_unit(root, unit, deep)
        results.append(result)
        for feature_id in _features_in(body, detectors) if body else ():
            held.setdefault(feature_id, []).append(unit.rel)
        if unit.format is not None:
            read += unit.size
    if progress is not None:
        progress(READING, 1.0, "")
    return results, held


def _version() -> str:
    return f"v{buildinfo.build_info().version}"


def check_experiment_files(
    experiment_dir: Path | str,
    progress: Progress | None = None,
    *,
    deep: bool = False,
) -> FileCheckReport:
    """Read every file of the experiment through its reader and report; write nothing.

    Args:
        experiment_dir: The experiment's folder. It is not opened as an experiment, so
            one this Detail refuses to open can still be checked.
        progress: Called ``(stage, fraction, detail)``: ``"Listing files"`` with the count
            so far, then ``"Reading"`` with the fraction of bytes read and the file being
            read. Raising ``OperationCancelled`` from it stops the check.
        deep: Also read every chunk of every array (slow on a large experiment); without
            it, each store's metadata and one chunk of each array.

    Returns:
        The report: every file found, with what reading it gave.

    Raises:
        FileNotFoundError: ``experiment_dir`` is not a folder holding a ``config.yaml``.
    """
    started = time.monotonic()
    experiment_dir = Path(experiment_dir)
    config = experiment_dir / experiment_store.CONFIG_FILENAME
    if not config.is_file():
        raise FileNotFoundError(
            f"{experiment_dir} is not an experiment: it holds no "
            f"{experiment_store.CONFIG_FILENAME}"
        )
    row = formats.get("experiment_config")
    name = experiment_dir.name

    def report(number, files, features=(), problems=()) -> FileCheckReport:
        return FileCheckReport(
            experiment=name,
            experiment_number=number,
            detail_version=_version(),
            files=tuple(sorted(files, key=lambda result: result.path)),
            features=tuple(sorted(features)),
            feature_problems=tuple(problems),
            elapsed_s=time.monotonic() - started,
        )

    try:
        number = records.record_number(config, row.name)
    except NewerFormatError as refused:
        # A newer experiment: this Detail would misread what is below, so none of it is read.
        return report(refused.found, [_refusal(config.name, row, refused)])
    except dirscan.REPORTED_RECORD_ERRORS:
        number = None  # damaged: reported with the rest, which is still read
    results, held = _check(experiment_dir, _walk(experiment_dir), progress, deep=deep)
    results += _folders_with_no_record(experiment_dir)
    problems = []
    if number is not None and number < 2:
        for feature_id in sorted(held):
            label = formats.EXPERIMENT_FEATURES[feature_id].label
            problems.append(
                f"{label} in {held[feature_id][0]}, but "
                f"{experiment_store.CONFIG_FILENAME} is at {number}"
            )
    return report(number, results, held, problems)


# --------------------------------------------------------------------------- #
# the one renderer
# --------------------------------------------------------------------------- #
def summary_line(report: FileCheckReport) -> str:
    """``Checked 2,314 files in samples (experiment number 1) with Detail v1.1.0``."""
    count = len(report.files)
    files = "1 file" if count == 1 else f"{count:,} files"
    number = (
        f" (experiment number {report.experiment_number})"
        if report.experiment_number is not None
        else ""
    )
    return (
        f"Checked {files} in {report.experiment}{number} "
        f"with Detail {report.detail_version}"
    )


def counts_line(report: FileCheckReport) -> str:
    """``2,301 read · 1,840 listed only · 12 not Detail files · 1 cannot be read``: read
    always, the rest when there are any. "Listed only" is a file of Detail's that the
    check never opens (a video, an image, a log)."""
    counts = report.counts
    return " · ".join(
        f"{counts[status]:,} {words}"
        for status, words in STATUS_WORDS.items()
        if status == OK or counts[status]
    )


def result_text(result: FileResult) -> str:
    """What the Result column and the report say for one file: ``read``, the reason, or
    for a file that is not Detail's, that."""
    if result.status == OK:
        return "read"
    if result.status == LISTED:
        return "listed, not opened"
    if result.status == NOT_DETAIL:
        return result.detail or "not a Detail file"
    # A damaged file's reason starts with its path, which is already beside it.
    lead = f"{result.path} "
    return (
        result.reason[len(lead) :] if result.reason.startswith(lead) else result.reason
    )


def detail_text(result: FileResult) -> str:
    """The one-line detail without the path it starts with: the path is on the line
    above it (the report) or in the column beside it (the table)."""
    detail = result.detail
    for lead in (f"{result.path}: ", f"{result.path.rsplit('/', 1)[-1]}: "):
        if detail.startswith(lead):
            return detail[len(lead) :]
    return detail


def report_text(report: FileCheckReport, *, all_files: bool = False) -> str:
    """The report as text: what the CLI prints. The one renderer, so a surface added
    later prints the same text.

    Args:
        report: The report.
        all_files: List every file, not only the ones that could not be read.
    """
    lines = [summary_line(report), f"  {counts_line(report)}"]
    lines += [f"  {problem}" for problem in report.feature_problems]
    for result in report.files if all_files else report.problems:
        lines.append(f"  {result.path}")
        lines.append(f"    {result_text(result)}")
        if result.status in PROBLEMS and detail_text(result):
            lines.append(f"    {detail_text(result)}")
    return "\n".join(lines)
