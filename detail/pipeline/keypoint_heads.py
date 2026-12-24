"""Loading a keypoint method, training its heads first when it needs them (§26 "Keypoint heads").

Three places load a keypoint method: ``keypoint_detect``, the distill label stage and the test
window. All three call :func:`load_method`. For a method that ``trains_on_examples`` it looks
in the example set's ``heads/`` folder (``storage/keypoint_heads.py``), trains only when
nothing is stored for exactly these examples, and hands the heads to the method; for every
other method it is ``model.load(device)``.

Training is **once per example set, not per recording or per worker**: a second process that
wants the same heads waits for the first (saying so) and then reads its file. On a drive that
does not carry locks, two may both train; both files are kept, every later reader takes the
first, and each run records which it used.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from detail.core import atomic
from detail.core.utils import utc_timestamp
from detail.storage import keypoint_heads as heads_store

#: ``(stage, fraction, detail)``. Raising from it (``OperationCancelled``) stops the training.
Report = Callable[[str, float, str], None]


def load_method(
    experiment_dir: Path | str,
    model,
    device: str,
    report: Report | None = None,
) -> None:
    """``model.load(device)``, its heads found or trained first.

    Args:
        report: Hears the training as it goes; raising from it stores nothing.
    """
    if not getattr(model, "trains_on_examples", False):
        model.load(device)
        return
    arrays, record = _find_or_train(experiment_dir, model, device, report)
    model.use_heads(arrays, record)
    model.load(device)


def _find_or_train(experiment_dir, model, device: str, report):
    set_id, key = model.examples.id, model.training_key()
    stored = heads_store.find(experiment_dir, set_id, key)
    if stored is not None:
        return stored

    def waiting() -> None:
        if report is not None:
            report("waiting for another run to train the keypoint heads", 0.0, "")

    lock = heads_store.lock_path(experiment_dir, set_id, key)
    with atomic.file_lock(lock, waiting=waiting):
        stored = heads_store.find(experiment_dir, set_id, key)
        if stored is not None:  # the run waited for has stored them
            return stored
        arrays, facts = model.train(device, report)
        facts = {**facts, "trained_at": utc_timestamp()}
        heads_store.write(experiment_dir, set_id, key, arrays, facts)
    # Read back, not returned: where another process trained too, every reader agrees on one.
    return heads_store.find(experiment_dir, set_id, key)


def score_held_out(
    experiment_dir: Path | str, model, device: str, report: Report | None = None
) -> list[dict] | None:
    """How a method does on its own example frames, each scored without itself; None for a
    method with nothing to hold out. A method that trains heads trains a few more for this, so
    its answer is stored beside the heads and read back the next time, and it need not be
    loaded first; any other must be."""
    if not hasattr(model, "score_held_out"):
        return None
    if not getattr(model, "trains_on_examples", False):

        def counted(done: int, total: int) -> None:
            if report is not None:
                report(
                    "checking against your example clicks",
                    done / max(total, 1),
                    f"{done}/{total} example frames",
                )

        return model.score_held_out(progress=counted)
    set_id, key = model.examples.id, model.training_key()
    rows = heads_store.read_held_out(experiment_dir, set_id, key)
    if rows is None:
        rows = model.held_out_rows(device, report)
        heads_store.write_held_out(experiment_dir, set_id, key, rows)
    return rows
