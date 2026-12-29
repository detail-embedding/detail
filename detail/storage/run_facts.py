"""What a job ran on and how much memory it used, kept in the job's own run directory.

**Why at run time.** A performance report used to describe the machine doing the *export*, so a
run moved to another computer — or exported from a laptop after it ran on a GPU box — reported
the wrong hardware beside its timings. The job now writes the machine it ran on, and the report
reads that.

Both files are written once, by the worker, when the job ends (``executor/worker.py``), and read
by the Performance report (``api/export_targets.py``). A run from before they existed has
neither; a reader gets ``None`` and says so rather than guessing.

**The code and the libraries** (``DESIGN_PLAN.md`` §6 *What each run records*). Every job
also writes ``build.yaml`` when it starts: the build, the Python version and the exact
versions of the libraries it ran with, so a run's code travels with its results. And every
run has one ``libraries.yaml``, written by the launch that started it: the reference each
of its workers compares the installed libraries with before it does any work
(:func:`check_libraries`). The libraries are one shared environment and are not copied
with the code, so a reinstall under a running run is caught there instead.

**The reference also says where its run waits** (§6 *Two accounts on one computer*):
the computer, the id of the job queue the launch added the run to, and what the run
will read (:data:`WAITS_MEMBERS`). A queue belongs to one user account, and another
account of the same computer cannot read it. It reads these instead, so it leaves the
run alone and does not delete what the run reads. A reference written before this has
none of them, and is read as the reader's own account's.
"""

from __future__ import annotations

import platform
from collections.abc import Mapping
from pathlib import Path

from detail.core import buildinfo
from detail.core import hostinfo
from detail.core import progress as core_progress
from detail.core import resource_peaks
from detail.core.errors import LibrariesChangedError
from detail.core.errors import StoredFormatError
from detail.storage import records
from detail.storage import state_yaml

MACHINE_FILENAME = "machine.yaml"
RESOURCES_FILENAME = "resources.yaml"
BUILD_FILENAME = "build.yaml"
LIBRARIES_FILENAME = "libraries.yaml"

#: The members of a libraries reference that say where its run waits: this computer's
#: id, as the experiment lock writes it; the id of the queue the run was added to (a
#: random token, no name of a person or an account); and what the run will read,
#: ``{inputs, recordings}``.
WAITS_MEMBERS = ("computer_id", "queue", "reads")

LIBRARIES_CHANGED = (
    "The libraries changed while this run was going. Start the rest again."
)
LIBRARIES_RECORD_MISSING = (
    "The record of the libraries this run started with is missing, so they cannot be "
    "checked. Start the rest again."
)
LIBRARIES_UNREADABLE = (
    "The libraries installed here could not be read, so they cannot be checked. Start "
    "the rest again."
)


@core_progress.best_effort("run facts")
def record(run_dir: Path | str, sampler: "resource_peaks.PeakSampler") -> None:
    """Stop ``sampler`` and write both files. Best-effort: a report about the job must never
    fail the job, so the probes and the writes all sit inside the guard.

    Read at the end rather than the start, so a GPU job's torch is already loaded and is
    described, while a CPU-only job is not made to import one (``load_torch=False``).
    """
    resources = sampler.stop()
    machine = hostinfo.collect(load_torch=False)
    state_yaml.write_state_yaml(
        Path(run_dir) / MACHINE_FILENAME, machine, "run_machine"
    )
    state_yaml.write_state_yaml(
        Path(run_dir) / RESOURCES_FILENAME, resources, "run_resources"
    )


def _read(path: Path, format: str) -> dict | None:
    if not path.is_file():
        return None
    try:
        return state_yaml.read_state_yaml(path, format)
    except Exception:  # noqa: BLE001 — a torn or foreign file reads as "not recorded"
        return None


def read_machine(run_dir: Path | str) -> dict | None:
    """The machine the job ran on, or ``None`` if it did not record one."""
    return _read(Path(run_dir) / MACHINE_FILENAME, "run_machine")


def read_resources(run_dir: Path | str) -> dict | None:
    """The job's peak memory, or ``None`` if it did not record any."""
    return _read(Path(run_dir) / RESOURCES_FILENAME, "run_resources")


@core_progress.best_effort("the build record")
def record_build(run_dir: Path | str) -> None:
    """Write ``build.yaml`` into a job's run folder: the build, the Python version and the
    exact library versions this process runs with.

    Written when the job starts, before its runner, so a job that fails still says what
    code it was. Best-effort, like ``machine.yaml``: a record about the work never fails
    the work. A job started again in its own run folder replaces it. The GPUs a job used
    are not here; ``machine.yaml`` holds the machine.
    """
    build = buildinfo.build_info()
    records.write_record(
        Path(run_dir) / BUILD_FILENAME,
        "run_build",
        {
            "label": build.release_label,
            "changes_since_label": build.changes_since_label,
            "local_changes": build.local_changes,
            "fingerprint": build.fingerprint,
            "commit": build.commit,
            "commit_sha": build.commit_sha,
            "described": build.described(),
            "python": platform.python_version(),
            "libraries": dict(hostinfo.package_versions()),
        },
    )


def record_libraries(
    path: Path | str,
    *,
    entry: str | None,
    copy_root: Path | str,
    waits: Mapping | None = None,
) -> dict:
    """Write a run's libraries reference at ``path`` and return what was written.

    The python and the libraries of the process that starts the run, under the package
    names the run's copy of the code lists (``copy_root``), which are the names every
    process of the run will list. Replaces a file already there: a retry and a resume
    are new starts.

    Args:
        entry: The id of the queue entry the reference belongs to: the one its launch
            adds. ``None`` for a run no queue entry names (one a test builds by hand).
        copy_root: The root of the run's copy of Detail's code.
        waits: Where the run waits, as ``queue_store.where_it_waits`` gives it for the
            entry: ``computer_id``, ``queue`` and ``reads`` (:data:`WAITS_MEMBERS`).
            Every launch passes it. ``None`` writes none of the three, which is how a
            reference from before they existed reads.

    Raises:
        KeyError: ``waits`` lacks one of the three members. Nothing is written.
    """
    body: dict = {"entry": entry}
    if waits is not None:
        body.update({name: waits[name] for name in WAITS_MEMBERS})
    body["python"] = platform.python_version()
    body["libraries"] = dict(hostinfo.package_versions(names_from=Path(copy_root)))
    records.write_record(Path(path), "run_libraries", body)
    return body


def copy_libraries(path: Path, recorded: Mapping, *, entry: str | None) -> None:
    """Write ``recorded`` (a click's python and libraries, as a run's own reference holds
    them) as the reference at ``path``, unchanged, never reading the libraries installed
    now.

    Its two uses: the new run of a single job that a restart cut off, which is the same
    click as the cut-off run and so keeps its reference; and putting a run's earlier
    reference back when a retry's or a resume's queue entry is removed, or its ``add`` is
    refused (``DESIGN_PLAN.md`` §6 *Adding work*). :func:`record_libraries` is for a new
    click: it reads what is installed.

    Where the run waits (:data:`WAITS_MEMBERS`) is kept as ``recorded`` holds it, like
    everything but ``entry``: both uses stay in the queue the reference names.

    Args:
        path: Where the reference is written. A file already there is replaced.
        recorded: The body of a reference, as :func:`read_libraries` gives it.
        entry: The queue entry the written reference belongs to.
    """
    # The doorway writes the format's number itself, whatever the body holds.
    kept = {key: value for key, value in recorded.items() if key != "entry"}
    records.write_record(Path(path), "run_libraries", {"entry": entry, **kept})


def read_libraries(path: Path | str) -> dict | None:
    """The libraries reference at ``path``, or ``None`` when there is none: a run from
    before runs kept their code.

    Raises:
        StoredFormatError: the file is there and cannot be read.
    """
    try:
        return records.read_record(Path(path), "run_libraries")
    except FileNotFoundError:
        return None


def check_libraries(path: Path | str) -> None:
    """Refuse to work when this process's python and libraries are not those of the
    reference at ``path``.

    A check that cannot run does not let the work go ahead: a reference that is missing
    or cannot be read refuses too.

    Raises:
        LibrariesChangedError: with the lines that changed; or saying the record is
            missing; or saying this process's own libraries could not be read (the list
            of names in the copy it runs from is damaged), with that error as its cause.
    """
    try:
        recorded = read_libraries(path)
    except (OSError, StoredFormatError):
        recorded = None
    if recorded is None or not isinstance(recorded.get("libraries"), Mapping):
        raise LibrariesChangedError(LIBRARIES_RECORD_MISSING)
    try:
        changed = hostinfo.libraries_changed(recorded)
    except (OSError, StoredFormatError) as unreadable:
        raise LibrariesChangedError(LIBRARIES_UNREADABLE) from unreadable
    if changed:
        raise LibrariesChangedError(
            f"{LIBRARIES_CHANGED} Changed: {'; '.join(changed)}."
        )
