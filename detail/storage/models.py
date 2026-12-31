"""Trained-model storage (Section 12).

A trained model lives in ``models/<model_id>/`` with ``model.yaml`` (full
metadata, ``schema_version`` first — Tenet 7) and ``run/`` (the trainer's own
output: weights, logs). ``run/`` is trainer-owned scratch and may contain
machine-local paths; DETAIL's authoritative files (``model.yaml``, the
weight paths it records relative to the model dir) are what every other stage
reads. Models are discovered by **scanning** ``models/`` — no central mutable
list (the same pattern as recordings, runs, datasets, and analysis §16).
"""

from pathlib import Path


from detail.storage import dirscan
from detail.storage import experiment as experiment_store
from detail.storage import id_allocator
from detail.storage import records
from detail.storage import removal

MODEL_FILENAME = "model.yaml"


def model_dir(experiment_dir: Path | str, model_id: str) -> Path:
    return experiment_store.models_dir(experiment_dir) / model_id


def discover_models(experiment_dir: Path | str) -> list[str]:
    """Sorted ids of models (subdirs of ``models/`` holding a model.yaml)."""
    root = experiment_store.models_dir(experiment_dir)
    return dirscan.discover_ids(root, MODEL_FILENAME)


def next_model_id(experiment_dir: Path | str) -> str:
    """Claim the next ``model_NNN`` id (creating its directory); a deleted model's id is never
    handed out again (``storage/id_allocator.py``)."""
    return id_allocator.claim_dir(
        experiment_store.models_dir(experiment_dir), "model", digits=3
    )


def write_model_yaml(model_dir: Path | str, record: dict) -> None:
    """Write ``model.yaml`` with ``schema_version`` as the first key (Tenet 7).

    Atomic (tmp + Windows-safe ``core.atomic.replace``): the training worker subprocess rewrites
    the authoritative status here while the GUI reads it, so a plain truncating write would let a
    reader parse an empty file — the atomic-write hard rule."""
    records.save_record(Path(model_dir) / MODEL_FILENAME, "model_record", record)


def read_model_yaml(model_dir: Path | str) -> dict:
    path = Path(model_dir) / MODEL_FILENAME
    try:
        return records.read_record(path, "model_record", cached=True)
    except FileNotFoundError:
        raise FileNotFoundError(f"no {MODEL_FILENAME} in {model_dir}") from None


def set_model_status(
    model_dir: Path | str, status: str, error: str | None = None
) -> None:
    """Update the ``status`` field of an existing ``model.yaml``, in place.

    ``error`` (a failure message) is recorded into the record so readers — the
    GUI detail page in particular — can show why a run failed.
    """

    def change(record: dict) -> None:
        record["status"] = status
        if error is not None:
            record["error"] = error

    records.update_record(Path(model_dir) / MODEL_FILENAME, "model_record", change)


def delete_model(experiment_dir: Path | str, model_id: str) -> None:
    """Remove a model's directory (model.yaml + trainer run scratch + weights).
    Idempotent — a missing directory is a no-op (the store owns its dir ops)."""
    removal.remove_folder(model_dir(experiment_dir, model_id), f"model {model_id}")
