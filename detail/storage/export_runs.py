"""Experiment-level export-run records: ``exports/<run_id>/export_run.yaml`` (#354).

An *export run* is one thing a user asked for — a subject, some targets, a scope — carried out
as a single executor job so it survives the app closing. ``Experiment.run_export`` submits it;
its run directory ``exports/<run_id>/`` holds the executor envelope (``job.json``) and the
record. The **exported files do not live here**: they go to the folder the user chose, outside
the experiment, and the record names it through a machine-local alias (Tenet 6). Runs are
discovered by scanning ``exports/`` — no central mutable list, the same as analyses and datasets.

**One request is one run**, however many targets it covers. Eight targets are eight *units* of
one run, with one folder and one manifest between them, because that is what the user asked for
once. The per-target outcomes live in the record so a `partial` run can say which target failed
and why.

Cloned from ``analysis_runs.py`` and not from ``datasets``/``models``: those predate the
atomic-write rule and their own sibling calls them "borderline, not a template here". The record
is written **atomically** (a sibling temp + ``atomic.replace``, through the record doorway) because the runner subprocess
rewrites it on completion while the GUI's progress view reads it.

The filename is ``export_run.yaml``, not ``export.yaml``: that name is already taken twice — by
``storage/export.py``'s bundle manifest and by the manifest ``write_export`` drops in every
export folder — and three documents behind one name is how a reader stops trusting any of them.
"""

from pathlib import Path


from detail.storage import dirscan
from detail.storage import experiment as experiment_store
from detail.storage import id_allocator
from detail.storage import records
from detail.storage import removal

EXPORT_FILENAME = "export_run.yaml"


def export_dir(experiment_dir: Path | str, run_id: str) -> Path:
    return experiment_store.exports_dir(experiment_dir) / run_id


def discover_exports(experiment_dir: Path | str) -> list[str]:
    """Sorted ids of export runs (subdirs of ``exports/`` holding the record)."""
    root = experiment_store.exports_dir(experiment_dir)
    return dirscan.discover_ids(root, EXPORT_FILENAME)


def reserve_export_id(experiment_dir: Path | str) -> str:
    """Claim the next ``export_NNN`` id by creating its directory — safe under concurrency, and
    a deleted export's id is never handed out again (``storage/id_allocator.py``)."""
    return id_allocator.claim_dir(
        experiment_store.exports_dir(experiment_dir), "export", digits=3
    )


def write_export_yaml(run_dir: Path | str, record: dict) -> None:
    """Write ``export_run.yaml`` with ``schema_version`` as the first key (Tenet 7).

    Atomic (through the record doorway: a unique temp + ``atomic.replace``) — the runner subprocess rewrites this on completion while the
    GUI detail page reads it; a reader never sees a torn file.
    """
    rdir = Path(run_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    records.save_record(rdir / EXPORT_FILENAME, "export_run", record)


def read_export_yaml(run_dir: Path | str) -> dict:
    """Read one export-run record.

    Raises:
        FileNotFoundError: If the record is absent.
    """
    path = Path(run_dir) / EXPORT_FILENAME
    try:
        return records.read_record(path, "export_run", cached=True)
    except FileNotFoundError:
        raise FileNotFoundError(f"no {EXPORT_FILENAME} in {run_dir}") from None


def set_export_status(
    run_dir: Path | str, status: str, error: str | None = None
) -> None:
    """Update the ``status`` field of an existing record, in place.

    ``error`` is recorded so a surface can say why a run failed. Nothing validates ``status``:
    the reconciler writes whatever the executor envelope settled on, and a store that argued
    with it would be a second opinion about a fact it does not own.
    """

    def change(record: dict) -> None:
        record["status"] = status
        if error is not None:
            record["error"] = error

    records.update_record(Path(run_dir) / EXPORT_FILENAME, "export_run", change)


def delete_export(experiment_dir: Path | str, run_id: str) -> None:
    """Remove an export run's directory. Idempotent.

    Deletes the *record*, never the exported files: those are in the user's own folder, outside
    the experiment, and deleting a run is not a request to delete what it produced.
    """
    removal.remove_folder(
        export_dir(experiment_dir, run_id), f"the record of export {run_id}"
    )
