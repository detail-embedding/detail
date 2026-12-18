"""Experiment directory: config.yaml read/write and path resolution (Sections 1-2).

An experiment is a portable directory — `config.yaml` (identity only) plus the
`recordings/ analysis/ models/ datasets/` tree. It contains no absolute paths, no
machine-specific config, and no credentials (Tenet 6, Tenet 14). Recordings are
discovered by scanning `recordings/`, never listed in config.
"""

import contextlib
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath


from detail.core import atomic
from detail.core import formats
from detail.core.errors import UserInputError
from detail.storage import dirscan
from detail.storage import read_cache
from detail.storage import records

CONFIG_FILENAME = "config.yaml"
CONFIG_LOCK_FILENAME = "config.yaml.lock"
SUBDIRS = ("recordings", "analysis", "models", "datasets", "runs")


def create_experiment(
    parent_dir: Path | str, name: str, created_at: str | None = None
) -> Path:
    """Create a new experiment directory under ``parent_dir`` and return its path.

    Raises:
        ValueError: If ``name`` is empty.
        FileExistsError: If an experiment already exists at the target path.
    """
    if not name:
        raise ValueError("experiment name must be non-empty")
    experiment_dir = Path(parent_dir) / name
    if (experiment_dir / CONFIG_FILENAME).exists():
        raise FileExistsError(f"an experiment already exists at {experiment_dir}")
    experiment_dir.mkdir(parents=True, exist_ok=True)
    for sub in SUBDIRS:
        (experiment_dir / sub).mkdir(exist_ok=True)
    if created_at is None:
        created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    write_config(experiment_dir, {"name": name, "created_at": created_at})
    return experiment_dir


#: What every surface says for an experiment whose ``config.yaml`` number is above the one
#: this Detail reads: a later release raised it when the experiment first used a feature an
#: older copy would misread.
NEWER_DETAIL = records.newer_sentence("experiment")


def _refuse_legacy_layout(exp_dir: Path) -> None:
    if (exp_dir / "sessions").is_dir() and not (exp_dir / "recordings").is_dir():
        raise ValueError(
            f"{exp_dir} uses the legacy 'sessions/' layout (before the "
            f"Session->Recording rename). It was written by a pre-release version and "
            f"has to be migrated before it can be opened."
        )


def _parse_config(exp_dir: Path, path: Path) -> dict:
    _refuse_legacy_layout(exp_dir)
    config = records.read_record(path, "experiment_config")
    if not config.get("name"):
        raise UserInputError(f"{path} has no 'name'")
    return config


def read_config(experiment_dir: Path | str) -> dict:
    """Read and validate an experiment's ``config.yaml``.

    Memoized against the file's mtime + size (``storage.read_cache``). ``Experiment.name``
    and ``.description`` are separate properties over this one file, so a surface that shows
    both reads it twice, and Home does that once per card — four round trips per experiment
    for a value that changes when someone renames it. The validation runs on the miss, so a
    malformed or legacy-layout experiment still raises on every call (an error is never
    cached).

    Raises:
        FileNotFoundError: If ``config.yaml`` is absent.
        ValueError: If it is malformed, has the wrong ``schema_version``, or has
            no ``name``. A ``schema_version`` above the one this Detail reads raises a
            ``UserInputError`` whose first line is :data:`NEWER_DETAIL` and whose second
            names the number found and the number read.
    """
    exp_dir = Path(experiment_dir)
    path = exp_dir / CONFIG_FILENAME
    try:
        return read_cache.cached_document(path, lambda: _parse_config(exp_dir, path))
    except FileNotFoundError:
        # The legacy check is what turns "no config.yaml" into an actionable message, so it
        # runs on the failing path rather than costing two stats on every successful read.
        _refuse_legacy_layout(exp_dir)
        raise FileNotFoundError(f"no {CONFIG_FILENAME} in {experiment_dir}") from None


def write_config(experiment_dir: Path | str, config: dict) -> None:
    """Write ``config.yaml`` with ``schema_version`` forced to the literal first key (Tenet 7).

    Atomic, because it is rewritten while it is read — Home reads it for every experiment
    card — and with a temp name **unique to this writer**, because it has more than one:
    ``set_metadata`` from the GUI and ``next_recording_id`` from any process that adds a
    recording (a CLI import beside the GUI). On a shared ``config.yaml.tmp`` the second
    ``os.replace`` finds the first already moved it; ``roots._write`` is the same case.
    """
    if not config.get("name"):
        raise ValueError("config must have a non-empty 'name'")
    path = Path(experiment_dir) / CONFIG_FILENAME
    if path.is_file():
        records.save_record(path, "experiment_config", config)  # keeps its number
    else:
        # A new experiment is at 1, whatever the highest number this Detail reads: it
        # holds no feature that raises it (`require_number`).
        records.write_record(path, "experiment_config", config, number=1)


@contextlib.contextmanager
def _config_lock(experiment_dir: Path | str):
    """The lock every read-modify-write of ``config.yaml`` holds: without it two of them
    (a recording added from the CLI beside a rename in the app, or either beside
    ``require_number``) each write back what they read and one change is lost."""
    lock = atomic.file_lock(Path(experiment_dir) / CONFIG_LOCK_FILENAME)
    try:
        lock.__enter__()
    except PermissionError as error:
        # Name the experiment, not the lock file beside its config: the folder is what a
        # person can do something about (a read-only share, another user's files).
        raise PermissionError(
            error.errno, error.strerror, str(Path(experiment_dir))
        ) from error
    try:
        yield
    finally:
        lock.__exit__(None, None, None)


def require_number(experiment_dir: Path | str, number: int, feature: str) -> None:
    """Raise ``config.yaml``'s number to at least ``number``, because ``feature`` is
    about to be written (``DESIGN_PLAN.md`` §3 *The experiment's number*).

    A copy of Detail older than the one that added ``feature`` would read a file holding
    it and do the wrong thing without an error. Raising the experiment's number first
    makes every such copy refuse the experiment whole, with the newer-Detail sentence.

    **Where a launch calls this:** in the launch path every launch goes through, after
    the launch's full check has passed (a refused launch raises nothing) and before the
    first run record, job or ``recording.yaml`` entry is written, on every path that
    writes a run record: a new run, a one-recording run, a retry, "Start from", a
    labeling or distill launch, the keypoint launches. No launch calls it yet; the first
    feature in ``formats.EXPERIMENT_FEATURES`` adds the call with its row.

    This is the one write that changes ``config.yaml``'s number. It is a no-op when the
    number is already there, and the number never goes back, even if the run that needed
    it is cancelled or deleted. Nothing records which feature raised it: the file check
    finds the features by reading the files.

    Args:
        experiment_dir: The experiment.
        number: The number the feature needs.
        feature: The feature's id in ``formats.EXPERIMENT_FEATURES``.

    Raises:
        KeyError: ``feature`` is not in ``EXPERIMENT_FEATURES`` (a code bug).
        NewerFormatError: ``config.yaml`` is already above what this Detail reads.
        ValueError: ``number`` is above what this Detail reads (a code bug).
    """
    if feature not in formats.EXPERIMENT_FEATURES:
        raise KeyError(
            f"{feature!r} is not an experiment feature; add its row to "
            "core/formats.py::EXPERIMENT_FEATURES"
        )
    path = Path(experiment_dir) / CONFIG_FILENAME
    with _config_lock(experiment_dir):
        if records.record_number(path, "experiment_config") >= number:
            return
        records.update_record(
            path, "experiment_config", lambda _held: None, number=number
        )


RECORDING_ID_PREFIX = "recording_"
_RECORDING_ID_DIGITS = 3


def next_recording_id(experiment_dir: Path | str) -> str:
    """Mint the next recording id (``recording_000``, ``recording_001``, …).

    The counter lives in ``config.yaml`` and only ever goes **up**, so an id is never
    reused. Deriving it from the highest existing id instead would hand a deleted
    recording's id to the next one, and every run record, export and analysis row that
    named it would silently point at a different animal.

    Absent from ``config.yaml`` (every experiment made before ids were generated) it
    starts at 0, and any id already on disk is skipped — so a hand-made ``recording_000``
    cannot be collided with. Zero-padded, so ``discover_recordings``' sort is creation
    order.
    """
    exp_dir = Path(experiment_dir)
    with _config_lock(exp_dir):
        # Read under the lock, and from the file: a counter read before another writer's
        # bump would hand the same id out twice.
        config = records.read_record(exp_dir / CONFIG_FILENAME, "experiment_config")
        index = int(config.get("next_recording_index", 0))
        existing = set(discover_recordings(exp_dir))
        while True:
            recording_id = f"{RECORDING_ID_PREFIX}{index:0{_RECORDING_ID_DIGITS}d}"
            index += 1
            if recording_id not in existing:
                break
        records.update_record(
            exp_dir / CONFIG_FILENAME,
            "experiment_config",
            lambda held: held.update(next_recording_index=index),
        )
    return recording_id


def set_metadata(
    experiment_dir: Path | str,
    name: str | None = None,
    description: str | None = None,
) -> None:
    """Edit experiment identity in config.yaml. Only the given fields change.

    ``name`` is a display field decoupled from the directory — the folder is not
    renamed.

    Raises:
        ValueError: If ``name`` is given but empty.
    """
    if name is not None and not name:
        raise ValueError("experiment name must be non-empty")

    def change(config: dict) -> None:
        if name is not None:
            config["name"] = name
        if description is not None:
            config["description"] = description

    with _config_lock(experiment_dir):
        records.update_record(
            Path(experiment_dir) / CONFIG_FILENAME, "experiment_config", change
        )


def discover_recordings(experiment_dir: Path | str) -> list[str]:
    """Return the sorted ids of recordings (subdirs of ``recordings/`` holding a recording.yaml)."""
    return dirscan.discover_ids(recordings_dir(experiment_dir), "recording.yaml")


def recordings_dir(experiment_dir: Path | str) -> Path:
    return Path(experiment_dir) / "recordings"


def analysis_dir(experiment_dir: Path | str) -> Path:
    return Path(experiment_dir) / "analysis"


def models_dir(experiment_dir: Path | str) -> Path:
    return Path(experiment_dir) / "models"


def datasets_dir(experiment_dir: Path | str) -> Path:
    return Path(experiment_dir) / "datasets"


# -- keypoints (§26): the path helpers land with their first caller, after this line --
def heading_definitions_path(experiment_dir: Path | str) -> Path:
    """Saved heading definitions (§14 *Egocentric alignment*), the stream-preset pattern."""
    return Path(experiment_dir) / "heading_definitions.yaml"


def examples_dir(experiment_dir: Path | str) -> Path:
    """Example sets (§26): ``examples/<id>/examples.yaml`` + ``frames/<sha>.png``. Audit sets
    (``purpose: audit``) share the directory; the purpose, not the folder, keeps them apart.
    """
    return Path(experiment_dir) / "examples"


def exports_dir(experiment_dir: Path | str) -> Path:
    """Export **run records**, not exported files — those go to the user's own folder (#354)."""
    return Path(experiment_dir) / "exports"


def recording_path(experiment_dir: Path | str, recording_id: str) -> Path:
    return recordings_dir(experiment_dir) / recording_id


def _is_absolute_any_os(relative: Path | str) -> bool:
    """True if ``relative`` is absolute under POSIX *or* Windows rules.

    ``Path.is_absolute()`` is OS-native: on Windows it returns False for a
    POSIX path like ``/Users/x`` (no drive), so the native check alone lets
    foreign-OS absolute paths slip past the Tenet 6 guard.
    """
    text = str(relative)
    return PurePosixPath(text).is_absolute() or PureWindowsPath(text).is_absolute()


def experiment_path(experiment_dir: Path | str, relative: Path | str) -> Path:
    """Resolve an experiment-relative path to an absolute one.

    Raises:
        ValueError: If ``relative`` is absolute — experiment files store paths
            relative to the experiment root (Tenet 6).
    """
    if _is_absolute_any_os(relative):
        raise ValueError(
            f"path {str(relative)!r} is absolute; experiment files store paths "
            "relative to the experiment root (Tenet 6)"
        )
    return Path(experiment_dir) / Path(relative)
