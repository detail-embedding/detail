"""Recording directory: recording.yaml read/write and timestamp maps (Section 3).

`recording.yaml` is append-only — each pipeline stage adds its section as it
completes. This module handles identity + the ``video`` section and the per-part
``frame_idx -> t_ns`` timestamp maps; later sections (streams, spatial,
detection_runs, ...) are added by their stages. All paths in recording.yaml are
relative to the recording directory.
"""

from collections.abc import Callable
from collections.abc import Mapping
import contextlib
import copy
import csv
import os
import stat
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from detail.core import atomic
from detail.core import formats
from detail.core.errors import StoredFormatError
from detail.core.errors import UserInputError
from detail.storage import dirscan
from detail.storage import experiment
from detail.storage import owner_file
from detail.storage import read_cache
from detail.storage import records
from detail.storage import video

RECORDING_FILENAME = "recording.yaml"
STREAMS_LIST = "streams"
#: The importing process's owner file (``storage/owner_file.py``), beside ``recording.yaml``
#: while its ``import_status`` says the import is going (:data:`ACTIVE_IMPORT_STATUSES`).
IMPORT_OWNER_FILENAME = "import.pid"
#: The ``import_status`` values that say an import is still to come or under way.
ACTIVE_IMPORT_STATUSES = ("queued", "importing")

# recording.yaml is read a lot on the UI thread — every Recording property re-reads it,
# so a batch over N recordings parses it hundreds of times. Memoize the parsed dict
# keyed by (resolved path, mtime_ns): a stat is ~1000x cheaper than a read+parse, and
# the mtime key keeps it fresh across background-worker writes (atomic os.replace
# always bumps the mtime). read_recording returns a deep copy so callers can freely
# mutate their result without corrupting the cache.
_RECORDING_CACHE: dict[str, tuple[int, dict]] = {}
_RECORDING_CACHE_LOCK = threading.Lock()

#: The recordings whose :func:`recording_lock` this thread holds, by cache key.
_HELD_LOCKS = threading.local()


def clear_recording_cache() -> None:
    """Drop the whole recording.yaml cache (test isolation / forced reload)."""
    with _RECORDING_CACHE_LOCK:
        _RECORDING_CACHE.clear()


def _cache_key(recording_dir: Path | str) -> str:
    """Normalized cache key for a recording dir's ``recording.yaml``. Read and write key
    through this same helper so a relative vs absolute spelling of the same directory
    can't split the entry (mtime keeps correctness regardless; this bounds duplicate
    growth). ``abspath`` normalizes without the symlink I/O of ``resolve``."""
    return os.path.abspath(Path(recording_dir) / RECORDING_FILENAME)


RECORDING_SUBDIRS = (
    "video/timestamps/generated",
    "detections",
    "tracking",
    "embeddings",
)


def create_recording(
    experiment_dir: Path | str,
    recording_id: str | None,
    name: str | None = None,
    created_at: str | None = None,
    *,
    suffix_taken: bool = False,
) -> Path:
    """Create a recording directory under the experiment and return its path.

    Writes a minimal recording.yaml (identity only); the ``video`` section is added
    when video is imported. The name is checked against every other recording's and saved
    under one lock (``experiment.recording_names_lock``), so no caller has to check first.

    Args:
        recording_id: The id, or ``None`` to mint the next one.
        name: The name; the id when not given.
        suffix_taken: Save a taken name as ``name_2``, ``name_3``, … instead of refusing it.

    Raises:
        ValueError: If ``recording_id`` is empty, there is neither an id nor a name,
            another recording has the name, or another recording's name cannot be read.
        FileExistsError: If a recording already exists at the target path.
    """
    if recording_id is None and not name:
        raise ValueError("a recording needs an id or a name")
    if recording_id is not None and not recording_id:
        raise ValueError("recording_id must be non-empty")
    with experiment.recording_names_lock(experiment_dir):
        if recording_id is not None:
            sdir = experiment.recording_path(experiment_dir, recording_id)
            if (sdir / RECORDING_FILENAME).exists():
                raise FileExistsError(f"a recording already exists at {sdir}")
        if name is None:
            name = recording_id
        names = recording_names(experiment_dir)
        if suffix_taken:
            name = _free_name(names, name)
        elif refusal := name_refusal(names, name):
            raise ValueError(refusal)
        if recording_id is None:  # after the check, so a refused name uses up no id
            recording_id = experiment.next_recording_id(experiment_dir)
            sdir = experiment.recording_path(experiment_dir, recording_id)
        for sub in RECORDING_SUBDIRS:
            (sdir / sub).mkdir(parents=True, exist_ok=True)
        if created_at is None:
            created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        write_recording(
            sdir, {"id": recording_id, "name": name, "created_at": created_at}
        )
    return sdir


def recording_names(experiment_dir: Path | str) -> dict[str, str]:
    """``{recording_id: name}`` of every recording, for a check that must not miss one.

    Raises:
        ValueError: If a ``recording.yaml`` cannot be read, naming it: its name is in that
            file, so no name can be shown to be free.
    """
    return {
        recording_id: read_recording(
            experiment.recording_path(experiment_dir, recording_id)
        )["name"]
        for recording_id in experiment.discover_recordings(experiment_dir)
    }


def read_recording(recording_dir: Path | str) -> dict:
    """Read and validate a recording's ``recording.yaml``.

    **One round trip to the presence check.** The existence probe and the cache's mtime are
    the same ``stat``: asking ``is_file()`` first and then ``stat()`` pays twice to learn one
    fact, and this is read once per recording by every listing there is. Locally that is
    ~28 µs and invisible; on the network share these workspaces live on it was a third of the
    project rail's whole cost (#316).

    That leaves one round trip **per call**, and every ``Recording`` property is its own call —
    so a caller wanting several fields pays per field. Inside ``read_cache.pinned()`` a hit
    skips the stat entirely; see that function for the trade and its bounds.

    Raises:
        FileNotFoundError: If ``recording.yaml`` is absent.
        ValueError: If it is malformed, has the wrong ``schema_version``, or has
            no ``id``.
    """
    path = Path(recording_dir) / RECORDING_FILENAME
    if read_cache.is_pinned():
        with _RECORDING_CACHE_LOCK:
            cached = _RECORDING_CACHE.get(_cache_key(recording_dir))
        if cached is not None:
            return copy.deepcopy(cached[1])
    try:
        # Retried as the read is: a stat in a drvfs replace window finds no file (#257).
        info = atomic.retry_on_lock(path.stat, path=path)
    except (FileNotFoundError, NotADirectoryError):
        raise FileNotFoundError(f"no {RECORDING_FILENAME} in {recording_dir}") from None
    # `is_file()` refused a directory (or a socket) of that name; keep that, off the stat
    # already in hand, or the failure moves to `read_text` as an IsADirectoryError.
    if not stat.S_ISREG(info.st_mode):
        raise FileNotFoundError(f"no {RECORDING_FILENAME} in {recording_dir}")
    key = _cache_key(recording_dir)
    mtime = info.st_mtime_ns
    with _RECORDING_CACHE_LOCK:
        cached = _RECORDING_CACHE.get(key)
    if cached is not None and cached[0] == mtime:
        return copy.deepcopy(cached[1])
    # Per key: threads that miss one record together wait for a single parse rather than
    # each parsing it (`read_cache.computing`); a thread wanting another record is not held.
    with read_cache.computing(("recording", key)):
        with _RECORDING_CACHE_LOCK:
            cached = _RECORDING_CACHE.get(key)
        if cached is not None and cached[0] == mtime:
            return copy.deepcopy(cached[1])
        recording = _parse_recording(path)
        with _RECORDING_CACHE_LOCK:
            _RECORDING_CACHE[key] = (mtime, recording)
    return copy.deepcopy(recording)


def _parse_recording(path: Path) -> dict:
    """``recording.yaml`` at ``path``, read and validated: the parse the cache guards."""
    recording = records.read_record(path, "recording_record")
    if not recording.get("id"):
        raise UserInputError(f"{path} has no 'id'")
    return recording


def write_recording(recording_dir: Path | str, recording: dict) -> None:
    """Write ``recording.yaml`` with ``schema_version`` forced to the first key (Tenet 7).

    For a **new** record. An edit of one that exists goes through :func:`update_recording`:
    reading it, changing it and writing it back here drops whatever another process wrote
    in between (``tests/storage/test_recording_write_lock.py``).

    Atomic (tmp + ``os.replace``) because the import worker thread rewrites the
    recording while the GUI thread reads it (e.g. ``Experiment.recordings`` rebuilding
    the tree); a reader never sees a torn, half-truncated file. Routed through
    ``core.atomic`` so the replace rides out the transient Windows lock a
    concurrent reader provokes — ``os.replace`` there is not atomic against an
    open handle the way POSIX ``rename`` is."""
    if not recording.get("id"):
        raise ValueError("recording must have a non-empty 'id'")
    records.save_record(
        Path(recording_dir) / RECORDING_FILENAME, "recording_record", recording
    )
    # Drop the cache entry so a read right after this write (before the mtime clock
    # necessarily advances) re-reads the just-written file rather than a stale parse.
    _forget_recording(recording_dir)


def update_recording(
    recording_dir: Path | str,
    change: Callable[[dict], Any],
    *,
    removing: tuple[str, str] | None = None,
) -> dict:
    """Read ``recording.yaml``, let ``change`` edit it, and write it back, all under
    :func:`recording_lock`.

    **The one way to edit a recording that exists.** It is the read-modify-write of the
    record (``records.update_record``): it keeps the file's number and everything the file
    holds that this Detail does not know, and it does not refuse a record for what a *use*
    of it would refuse. ``change`` is handed the file as it is under the lock, so it decides
    there whatever depends on the record (a free id, a name not taken). Keep it short: every
    other writer of the recording waits for it.

    Args:
        removing: ``(list name, entry name)`` of the one entry this write deletes on
            purpose (a run's ``id``, a stream's ``name``). It may be dropped even when
            this Detail cannot use it: a delete never waits on the version that made the
            entry.

    Returns:
        The mapping written.

    Raises:
        FileNotFoundError: If ``recording.yaml`` is absent.
        StoredFormatError: If it is damaged, or was made by a newer Detail; or ``change``
            changed, or dropped without naming it in ``removing``, a run or stream entry
            this Detail cannot use (that entry's own refusal).
    """
    path = Path(recording_dir) / RECORDING_FILENAME

    def checked(body: dict):
        # An entry the file already held that this Detail cannot use (not a mapping, or a
        # pre-release form) is carried through unchanged: a change that edits it, or
        # drops it without saying so in `removing`, is refused with its reason, nothing
        # written. One this write adds is a writer bug: say so here, not at the next read.
        held = [
            item
            for item in _refused_entries(body)
            if removing is None or not _is_entry(item[1], *removing)
        ]
        returned = change(body)
        after = returned if isinstance(returned, dict) else body
        kept = _refused_entries(after)
        for list_name, entry, refused in held:
            if not any(entry == was for name, was, _ in kept if name == list_name):
                raise refused
        for list_name, entry, refused in kept:
            if not any(entry == was for name, was, _ in held if name == list_name):
                raise ValueError(
                    f"{list_name} entry {entry.get('id') or entry.get('name')!r}: "
                    f"{refused.detail}"
                )
        return returned

    try:
        with recording_lock(recording_dir):
            written = records.update_record(path, "recording_record", checked)
            _forget_recording(recording_dir)
    except FileNotFoundError:
        raise FileNotFoundError(f"no {RECORDING_FILENAME} in {recording_dir}") from None
    return written


def _forget_recording(recording_dir: Path | str) -> None:
    """Drop one recording's cache entry, so the next read parses the file."""
    with _RECORDING_CACHE_LOCK:
        _RECORDING_CACHE.pop(_cache_key(recording_dir), None)


@contextlib.contextmanager
def recording_lock(recording_dir: Path | str):
    """Serialize a recording.yaml read-modify-write across processes (an exclusive lock).

    Concurrent runs on one recording — several embedding runs pinned to different GPUs, say —
    each allocate a run id and append/update their record in recording.yaml. That read-modify-write
    has no natural atomicity, so without serialization two runs collide on the id and lose-update
    each other's records. The same holds for every other edit: a calibration set in the app
    beside a run recording its status. This advisory lock (a sibling ``recording.yaml.lock``) makes
    them mutually exclusive. :func:`update_recording` takes it for one edit; a caller holds it
    itself only when several steps must be one (a region's id, its keyframes and its entry).

    **Re-entrant within a thread**, so an edit inside a held lock goes ahead instead of waiting
    for itself. Another thread waits, as another process does.

    Readers do not take it: every write is atomic, so a read always sees a whole file. The cached
    parse is dropped on taking it, so ``read_recording`` inside sees another process's last write
    even when both landed within one tick of the file system's clock.
    """
    held = _HELD_LOCKS.__dict__.setdefault("keys", set())
    key = _cache_key(recording_dir)
    if key in held:
        yield
        return
    with atomic.file_lock(Path(recording_dir) / (RECORDING_FILENAME + ".lock")):
        held.add(key)
        try:
            _forget_recording(recording_dir)
            yield
        finally:
            held.discard(key)


def name_refusal(
    names: Mapping[str, str], name: str, *, exclude: str | None = None
) -> str | None:
    """Why no recording may be given ``name``, or ``None`` when it is free.

    The one rule: :func:`create_recording` and :func:`set_name` apply it as they save, and a
    bundle's check asks it first, to report every taken id before importing anything (#220).

    Args:
        names: :func:`recording_names`.
        name: The name wanted.
        exclude: The recording being named, whose own name is not a collision.
    """
    for recording_id, existing in names.items():
        if existing == name and recording_id != exclude:
            return (
                f"another recording is already named {name!r} (id {recording_id}); "
                "names identify recordings to you, so they have to be unique"
            )
    return None


def _free_name(names: Mapping[str, str], name: str) -> str:
    """``name``, or the first ``name_2`` / ``name_3`` … no recording has."""
    taken = set(names.values())
    free, suffix = name, 2
    while free in taken:
        free, suffix = f"{name}_{suffix}", suffix + 1
    return free


def set_name(recording_dir: Path | str, name: str) -> None:
    """Edit a recording's display name in recording.yaml (id/dir unchanged), checked against
    every other recording's under the lock that covers the save.

    Raises:
        ValueError: If ``name`` is empty, another recording has it, or another recording's
            name cannot be read.
        FileNotFoundError: If there is no such recording.
    """
    if not name:
        raise ValueError("recording name must be non-empty")
    recording_dir = Path(recording_dir)
    read_recording(recording_dir)  # a missing one is refused before a lock file is made
    experiment_dir = recording_dir.parent.parent
    with experiment.recording_names_lock(experiment_dir):
        names = recording_names(experiment_dir)
        if refusal := name_refusal(names, name, exclude=recording_dir.name):
            raise ValueError(refusal)
        update_recording(recording_dir, lambda recording: recording.update(name=name))


def import_owner_path(recording_dir: Path | str) -> Path:
    """The recording's import owner file: present while its import is queued or under way."""
    return Path(recording_dir) / IMPORT_OWNER_FILENAME


def set_import_status(
    recording_dir: Path | str, status: str, *, reason: str | None = None
) -> None:
    """Set the recording's ``import_status`` (``ready`` | ``queued`` | ``importing`` |
    ``failed`` | ``cancelled``), and ``import_error`` to ``reason`` (removed when ``None``).

    Persisted so a crashed/interrupted import is visible + deletable, not stuck.
    Absent on older recordings → ``ready`` (read via ``.get``).

    **Setting an active status makes this process the import's owner** (#54): it writes the
    owner file before the status says the import is going, and removes it once a status says
    the import ended. Every status change goes through here, so the owner file can never
    outlive the import or be missing while it runs; ``Experiment.reconcile_imports`` reads it
    to tell an import killed outright from one still going in another window or terminal.
    """
    owner = import_owner_path(recording_dir)
    if status in ACTIVE_IMPORT_STATUSES:
        owner_file.claim(owner)

    def change(recording: dict) -> None:
        recording["import_status"] = status
        if reason is None:
            recording.pop("import_error", None)
        else:
            recording["import_error"] = reason

    update_recording(recording_dir, change)
    if status not in ACTIVE_IMPORT_STATUSES:
        owner_file.release(owner)


#: ``recording.yaml``'s run lists, in the order the stages run: the table's
#: ``entry_lists`` other than ``streams``.
RUN_LISTS: tuple[str, ...] = tuple(
    name for name in formats.get("recording_record").entry_lists if name != STREAMS_LIST
)


def _entry_refusal(entry: object, list_name: str, path: Path | str):
    """Why ``entry`` of ``list_name`` cannot be used, or ``None`` when it can."""
    if not isinstance(entry, dict):
        return ValueError(f"{list_name}: an entry is not a mapping")
    try:
        records.check_entry(entry, "recording_record", path, list_name)
    except StoredFormatError as refused:
        return refused
    return None


def _refused_entries(recording: Mapping) -> list[tuple[str, dict, StoredFormatError]]:
    """``(list, entry, why)`` for each mapping entry of a per-entry list that is refused."""
    found = []
    for list_name in formats.get("recording_record").entry_lists:
        for entry in _list_entries(recording, list_name):
            refused = _entry_refusal(entry, list_name, RECORDING_FILENAME)
            if isinstance(refused, StoredFormatError):
                found.append((list_name, copy.deepcopy(entry), refused))
    return found


def _list_entries(recording: Mapping, list_name: str) -> list:
    if list_name not in formats.get("recording_record").entry_lists:
        raise KeyError(f"{list_name!r} is not a per-entry list of recording.yaml")
    held = recording.get(list_name)
    return held if isinstance(held, list) else []


def run_entries(recording: Mapping, runs_key: str) -> list[dict]:
    """The entries of ``recording[runs_key]`` this Detail can use.

    **The one reader of a recording's run lists** (and, with ``"streams"``, of its
    streams: ``storage/streams.list_streams``). Each entry is checked on its own
    (``records.check_entry``): one that is not a mapping, or has a pre-release form, is
    left out, and the recording and its other runs still read. It is not lost:
    :func:`unreadable_run_entries` lists it with its reason, and a rewrite carries it
    through unchanged (``update_recording``). A member this Detail does not know is no
    reason to leave an entry out: it is read past and kept.

    Raises:
        KeyError: ``runs_key`` is not one of the lists checked per entry.
    """
    return [
        entry
        for entry in _list_entries(recording, runs_key)
        if _entry_refusal(entry, runs_key, RECORDING_FILENAME) is None
    ]


def every_entry(recording: Mapping, list_name: str) -> list[dict]:
    """Every entry of ``recording[list_name]``, the ones :func:`run_entries` leaves out
    included.

    **Only for a check that must not miss one**: a name or an id already taken, or a run
    that depends on something. An entry this Detail cannot use is still the user's (a
    newer Detail wrote it), so a new stream must not take its name and its folder, and an
    arena it names must not be deleted under it. Never use what this returns as a run or a
    stream: that is :func:`run_entries`.

    Raises:
        KeyError: ``list_name`` is not one of the lists checked per entry.
    """
    return [
        entry
        for entry in _list_entries(recording, list_name)
        if isinstance(entry, dict)
    ]


def _is_entry(entry: object, list_name: str, name: str) -> bool:
    """Whether ``entry`` of ``list_name`` is the one called ``name`` (a stream's
    ``name``, a run's ``id``). An entry that is not a mapping is none of them."""
    key = "name" if list_name == STREAMS_LIST else "id"
    return isinstance(entry, dict) and entry.get(key) == name


def unreadable_run_entries(
    recording_dir: Path | str, recording: Mapping, experiment_dir: Path | str
) -> list[dirscan.UnreadableEntry]:
    """An entry for each run or stream of ``recording`` that :func:`run_entries` leaves
    out: kind ``recording_run`` (``stream`` for a stream), the id the entry carries, the
    reason, and ``recording.yaml``'s path from the experiment."""
    path = Path(recording_dir) / RECORDING_FILENAME
    try:
        shown = path.relative_to(experiment_dir).as_posix()
    except ValueError:
        shown = path.as_posix()
    found = []
    for list_name in formats.get("recording_record").entry_lists:
        kind = "stream" if list_name == STREAMS_LIST else "recording_run"
        key = "name" if list_name == STREAMS_LIST else "id"
        for index, entry in enumerate(_list_entries(recording, list_name)):
            refused = _entry_refusal(entry, list_name, path)
            if refused is None:
                continue
            named = entry.get(key) if isinstance(entry, dict) else None
            found.append(
                dirscan.unreadable_entry(
                    kind, str(named or f"{list_name}[{index}]"), shown, refused
                )
            )
    return found


def run_entry_count(recording: Mapping) -> int:
    """How many run entries ``recording`` holds, the ones this Detail cannot use
    included: what a guard that refuses to change a recording with runs counts."""
    return sum(len(_list_entries(recording, name)) for name in RUN_LISTS)


def remove_run_entry(recording_dir: Path | str, runs_key: str, run_id: str) -> bool:
    """Drop the ``run_id`` entry from ``recording.yaml[runs_key]``, one this Detail
    cannot use included. Returns whether an entry was removed."""
    runs = read_recording(recording_dir).get(runs_key, [])
    if not any(_is_entry(r, runs_key, run_id) for r in runs):
        return False

    def change(recording: dict) -> None:
        recording[runs_key] = [
            r for r in recording.get(runs_key, []) if not _is_entry(r, runs_key, run_id)
        ]

    update_recording(recording_dir, change, removing=(runs_key, run_id))
    return True


#: Where an upstream stage keeps one run's output under a recording, and the file (a glob)
#: whose presence says the output is there: ``{kind: (folder, pattern)}``.
RUN_OUTPUTS = {
    "detection": ("detections", "part_*.zarr"),
    "tracking": ("tracking", "tracks.zarr"),
}


def require_run_output(recording_dir: Path | str, kind: str, run_id: str) -> Path:
    """The folder of a ``kind`` run recorded as complete, refused when its output is gone.

    A stage's ``validate()`` reads the run record, which says ``complete`` whether or not
    the folder is still on disk (deleted by hand, a copy without it). Checked here, the run
    is refused before it is submitted, rather than submitted and failed with the cause only
    in ``job.json`` (#31).

    Raises:
        UserInputError: the folder, or the output in it, is missing.
    """
    folder, pattern = RUN_OUTPUTS[kind]
    run_dir = Path(recording_dir) / folder / run_id
    if not run_dir.is_dir() or not any(run_dir.glob(pattern)):
        raise UserInputError(
            f"{kind} run {run_id!r} is recorded as complete but its output is not on "
            f"disk ({folder}/{run_id}/{pattern} in recording {Path(recording_dir).name!r}); "
            f"run {kind} again, or delete that run"
        )
    return run_dir


def set_run_status(
    recording_dir: Path | str, runs_key: str, run_id: str, status: str
) -> bool:
    """Set the ``run_id`` entry's ``status`` in ``recording.yaml[runs_key]``. Returns
    whether an entry was updated."""
    runs = every_entry(read_recording(recording_dir), runs_key)
    if all(entry.get("id") != run_id for entry in runs):
        return False

    def change(recording: dict) -> None:
        for entry in every_entry(recording, runs_key):
            if entry.get("id") == run_id:
                entry["status"] = status

    update_recording(recording_dir, change)
    return True


def reorder_video_parts(recording_dir: Path | str, new_order: list[int]) -> None:
    """Reorder a recording's video parts and re-offset global timestamps (Tenet 8).

    ``new_order`` is the current part indices in the desired sequence (a
    permutation of ``range(n)``). Each part keeps its file and timestamp CSV, but
    the list is reordered + re-indexed and every part's active timestamp map is
    rewritten so global ``t_ns`` reflects the new ordering (each part offset by
    the cumulative duration of the parts now before it). Offsets accumulate in
    integer ns, exactly as ``video_end_ns`` computes the next part's offset at import,
    so reordering into the order a recording already has rewrites nothing.

    Raises:
        ValueError: If ``new_order`` is not a permutation of the current parts.
    """
    # One hold from the read to the write: the parts it reorders, and the timestamp maps it
    # rewrites, are the ones it read.
    with recording_lock(recording_dir):
        _reorder_video_parts(Path(recording_dir), new_order)


def _reorder_video_parts(recording_dir: Path, new_order: list[int]) -> None:
    data = read_recording(recording_dir)
    files = (data.get("video") or {}).get("files", [])
    n = len(files)
    if sorted(new_order) != list(range(n)):
        raise ValueError(
            f"new_order must be a permutation of 0..{n - 1}, got {new_order}"
        )
    fps = float(data["video"]["fps_actual"])

    # Per (old) part: local timestamps (relative to its own start) + duration.
    locals_, durations_ns = [], []
    for entry in files:
        active = entry["timestamps"][entry["timestamps"]["active"]]
        values = TimestampMap.from_csv(recording_dir / active).values
        locals_.append(values - values[0])
        # Measured span, not len/fps_actual. This rewrites every part's timestamps
        # below, so using the advertised rate here would *degrade* a correct recording.
        durations_ns.append(video.part_duration_ns(values, fps))

    new_files = []
    offset_ns = 0
    for new_idx, old_idx in enumerate(new_order):
        entry = dict(files[old_idx])
        entry["index"] = new_idx
        active = entry["timestamps"][entry["timestamps"]["active"]]
        global_t_ns = locals_[old_idx] + offset_ns
        write_timestamps_csv(recording_dir / active, global_t_ns.astype(np.int64))
        offset_ns += durations_ns[old_idx]
        new_files.append(entry)

    update_recording(recording_dir, lambda held: held["video"].update(files=new_files))


class TimestampMap:
    """Per-part ``frame_idx -> t_ns`` map (Section 3, Tenet 8).

    Backed by a dense int64 array indexed by frame_idx (the maps are contiguous
    from frame 0).
    """

    def __init__(self, t_ns: np.ndarray) -> None:
        self._t_ns = np.asarray(t_ns, dtype=np.int64)

    @classmethod
    def from_csv(cls, path: Path | str) -> "TimestampMap":
        """Load a ``frame_idx,t_ns`` CSV.

        Raises:
            ValueError: If the frame_idx column is not contiguous from 0.
        """
        with atomic.open_text(path) as f:
            next(f, None)  # header
            lines = [line for line in f if line.strip()]
        if not lines:
            return cls(np.zeros(0, dtype=np.int64))
        # Parsed in numpy, not row by row: an hour at 30 fps is 108,000 rows, and a page over
        # a large study reads one map per recording.
        table = np.loadtxt(
            lines,
            dtype=np.int64,
            delimiter=",",
            usecols=(0, 1),
            comments=None,
            quotechar='"',
            ndmin=2,
        )
        frames, t_ns = table[:, 0], table[:, 1]
        if not np.array_equal(frames, np.arange(len(frames), dtype=np.int64)):
            raise ValueError(f"timestamp map {path} frame_idx is not contiguous from 0")
        return cls(t_ns.copy())

    def t_ns(self, frame_idx: int) -> int:
        if not 0 <= frame_idx < len(self._t_ns):
            raise IndexError(
                f"frame_idx {frame_idx} out of range [0, {len(self._t_ns)})"
            )
        return int(self._t_ns[frame_idx])

    @property
    def values(self) -> np.ndarray:
        """The full int64 t_ns array, indexed by frame_idx."""
        return self._t_ns

    def __len__(self) -> int:
        return len(self._t_ns)


def write_timestamps_csv(path: Path | str, t_ns: np.ndarray) -> None:
    """Write a ``frame_idx,t_ns`` CSV; frame_idx is the row position (0-based).

    Atomic (tmp + ``core.atomic.replace``): ``reorder_video_parts`` rewrites a map the
    GUI may be reading through ``load_active_timestamps_cached`` at that moment.
    """
    path = Path(path)
    values = np.asarray(t_ns, dtype=np.int64)
    tmp = path.parent / (path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["frame_idx", "t_ns"])
        for i, t in enumerate(values):
            writer.writerow([i, int(t)])
    atomic.replace(tmp, path)


def video_end_ns(recording_dir: Path | str, recording: dict) -> int:
    """Where the next video part starts: the summed measured durations of every part.

    Integer ns from each part's active map (``video.part_duration_ns``), never the
    float ``total_duration_s``, so a part appended later lands on exactly the offset
    ``reorder_video_parts`` would give it.
    """
    video_meta = recording.get("video") or {}
    fps = float(video_meta.get("fps_actual") or 0.0)
    return sum(
        video.part_duration_ns(
            load_active_timestamps(recording_dir, recording, i).values, fps
        )
        for i in range(len(video_meta.get("files", [])))
    )


def active_timestamp_csv(
    recording_dir: Path | str, recording: dict, part_index: int
) -> Path:
    """Resolve the active (generated or user) timestamp CSV path for a video part."""
    part = recording["video"]["files"][part_index]
    timestamps = part["timestamps"]
    active = timestamps["active"]  # "generated" | "user"
    relative = timestamps[active]
    if relative is None:
        raise ValueError(f"part {part_index}: active timestamp map {active!r} is null")
    return Path(recording_dir) / relative


def load_active_timestamps(
    recording_dir: Path | str, recording: dict, part_index: int
) -> TimestampMap:
    """Load the active timestamp map for a video part."""
    return TimestampMap.from_csv(
        active_timestamp_csv(recording_dir, recording, part_index)
    )


def video_files(recording: dict) -> list[dict]:
    """The recording's per-part video files — the one source every stage reads.

    There is exactly one frame space per recording: a stage that processes fewer frames
    does so with a ``every_n_frames`` over *these* files, so ``frame_idx`` always indexes
    the source video (§4). Empty for a recording with no video yet.
    """
    return recording.get("video", {}).get("files", [])


def part_stem(part: dict) -> str:
    """A part's stable identifier — used for zarr/progress-file names and run records.

    An explicit ``id`` on every part, because a reference-in-place part has no
    recording-relative ``file`` to take one from.
    """
    return part["id"]


def resolve_part_video_path(
    recording_dir: Path | str, part: dict, *, verify: bool = True
) -> Path:
    """The absolute path to a part's video file.

    A **copied** part stores a recording-relative ``file`` (joined onto the recording dir); a
    **reference-in-place** part stores a ``source`` ``{root, rel}`` that resolves through the
    machine-local video-root registry. Every video reader (the run workers, previews, the
    presence gate) goes through here so reference mode is transparent to them. Does not check the
    file exists — that is the caller's presence check.

    **A referenced file that is there is checked against its recorded fingerprint**, and
    `video_roots.VideoNotRecordedError` raised when it differs. A root alias resolves by name,
    and a name this machine already uses for another folder can hold a different video at the
    same relative path, which every reader used to open: previews, frame reads and clip exports
    showed another animal against this recording's timestamps. The run gate
    (`video_integrity.validate_source_videos`) always checked; the readers trusted presence.
    The fingerprint is cached per state of the file (`integrity.cached_fingerprint`), so a
    reader resolving on every frame pays a ``stat``. ``verify=False`` is for a caller that only
    shows the path, or that makes the comparison itself.
    """
    source = part.get("source")
    if source is not None:
        from detail.storage import integrity
        from detail.storage import video_roots

        path = video_roots.resolve_video_ref(source)
        recorded = part.get("fingerprint")
        if verify and recorded:
            try:
                current = integrity.cached_fingerprint(path)
            except FileNotFoundError:
                return path
            if not integrity.same_content(current, recorded):
                raise video_roots.VideoNotRecordedError(
                    f"{path} is not the video recorded for part {part_stem(part)!r}: its "
                    "content differs. If the video moved, point the part at it with "
                    "`detail recording relink` (Locate video in the app); if it was edited, "
                    "remove and re-add the recording."
                )
        return path
    return Path(recording_dir) / part["file"]


def load_active_timestamps_cached(
    recording_dir: Path | str, recording: dict, part_index: int
) -> TimestampMap:
    """:func:`load_active_timestamps`, memoized on the CSV's mtime.

    For a loop that resolves one frame at a time — the prompt test, the render
    preview, embedding's mean-colour pass — the map is both the seek index handed to
    ``read_frame_at`` and the ``t_ns`` source, so without this it re-parses a
    100k-row CSV per frame. A written map is immutable; the mtime key picks up a
    re-import. Shared **by reference** (``read_cache``) — treat the result as
    read-only.
    """
    path = active_timestamp_csv(recording_dir, recording, part_index)
    return read_cache.cached_read(
        ("active_timestamps", str(path)), path, lambda: TimestampMap.from_csv(path)
    )


def session_span_ns(recording_dir: Path | str) -> tuple[int, int] | None:
    """``(first_ns, last_ns)``: the recording's first and last frame on its active timestamp map.

    The whole recording, first part to last: ``t_ns`` runs from the start of the first part
    (Tenet 8), so the first part's first time and the last part's last time bound it. ``None``
    when the recording has no video manifest, no map, or an empty one. Read through
    :func:`load_active_timestamps_cached`.
    """
    try:
        data = read_recording(recording_dir)
    except FileNotFoundError:
        return None
    files = (data.get("video") or {}).get("files") or []
    if not files:
        return None
    try:
        first = load_active_timestamps_cached(recording_dir, data, 0).values
        last = load_active_timestamps_cached(recording_dir, data, len(files) - 1).values
    except (FileNotFoundError, ValueError):
        return None
    if not len(first) or not len(last):
        return None
    return int(first[0]), int(last[-1])


def part_start_frames(
    recording_dir: Path | str, recording: dict | None = None
) -> dict[str, int] | None:
    """``{part stem: the recording frame its local frame 0 is}`` — the one part-offset
    mechanism.

    Every per-part store (detections, assignments, embeddings, kinematics, keypoints) counts
    ``frame_idx`` from 0 inside its own part (§5 ``FrameResult.frame_idx``), while a frame a
    user scrubs to, an importer reads or a clip cutter seeks is counted across the recording.
    Add ``part_start_frames(...)[stem]`` to a part-local frame to get the recording one.

    **Keyed by part stem, never by position**: a reader that skips an empty part and counts
    the rest positionally places every later part one part too early. The counts come from
    each part's timestamp map, the authoritative frame count (Tenet 8); a stage's
    ``every_n_frames`` thins the rows it writes but never renumbers them, so there is one set
    of offsets for every stage. ``None`` if the recording has no video manifest (synthetic
    direct-call tests); a caller decides what that means for it.
    """
    if recording is None:
        try:
            recording = read_recording(recording_dir)
        except FileNotFoundError:
            return None
    files = (recording.get("video") or {}).get("files")
    if not files:
        return None
    offsets: dict[str, int] = {}
    total = 0
    for part_index, file in enumerate(files):
        offsets[part_stem(file)] = total
        if part_index < len(files) - 1:  # the last part's length offsets nothing
            total += len(
                load_active_timestamps_cached(
                    recording_dir, recording, part_index
                ).values
            )
    return offsets


def part_frame_offsets(recording_dir: Path | str) -> list[int] | None:
    """`part_start_frames` in play order: ``part_frame_offsets[i]`` is where the part
    ``recording.yaml`` lists at position ``i`` starts. Index it with a play index from
    `parts_in_play_order`, never with a position in a sorted folder listing.
    ``None`` if the recording has no video manifest."""
    offsets = part_start_frames(recording_dir)
    return None if offsets is None else list(offsets.values())


def parts_in_play_order(
    recording_dir: Path | str, folder: Path | str, recording: dict | None = None
) -> list[tuple[int, Path]]:
    """The ``part_*.zarr`` stores in ``folder``, as ``(play index, path)`` in play order.

    **Play order is ``recording.yaml``'s part list, not the file names.** A stage names each
    part's store after the part's stem, and *Move up / Move down*
    (`reorder_video_parts`) reorders the list while every stem stays, so after a move the
    sorted folder listing (``part_001``, ``part_002``, …) is not the order the parts play
    in. A reader that walks the sorted listing and indexes the part list, its offsets, its
    timestamp maps or its videos by position reads another part's. The play index this
    returns is the one to index ``video_files``, `part_frame_offsets` and
    ``load_active_timestamps`` with; a part with no store in ``folder`` is simply absent.

    With no video manifest (a synthetic direct-call test) the sorted listing is the only
    order there is, and is returned with its positions.

    Raises:
        ValueError: ``folder`` holds a store for a part the recording does not list.
    """
    folder = Path(folder)
    found = {path.stem: path for path in folder.glob("part_*.zarr")}
    if recording is None:
        try:
            recording = read_recording(recording_dir)
        except FileNotFoundError:
            recording = None
    files = ((recording or {}).get("video") or {}).get("files")
    if not files:
        return list(enumerate(path for _stem, path in sorted(found.items())))
    stems = [part_stem(file) for file in files]
    unlisted = sorted(set(found) - set(stems))
    if unlisted:
        raise ValueError(
            f"{Path(recording_dir).name}: {folder} holds part store(s) {unlisted} that "
            "recording.yaml does not list, so their place in the recording is unknown"
        )
    return [(index, found[stem]) for index, stem in enumerate(stems) if stem in found]
