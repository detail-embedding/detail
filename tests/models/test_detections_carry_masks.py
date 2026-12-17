"""Every detection carries a mask, so an empty mask is never read as an absent one.

The class: **"no mask" and "an empty mask" stored the same way, and read as the same
thing.** A YOLO ``detect`` checkpoint imported into the catalog was accepted as a detection
model (any task but ``pose`` was). Its detections had no mask, and the detection writer
stored that as ``""``, which decodes to an all-off mask, the same as a detection whose mask
has no pixels. Keypoint matching then needed the two to differ: an absent mask means "the
method reads no masks, allow every cell", an empty one means "nothing is there, allow no
cell" (§26 step 3). It could not tell them apart, so it treated every empty mask as absent
and placed keypoints anywhere in the crop (#160).

How it hid: each half was right on its own terms. ``allowed_cells`` read "empty" as
"absent" because that is what a box-only detection looked like, so box-only runs got
keypoints, and the tests held the empty case to "no constraint". The design already said
every detection has a mask (§17 *Import requires masks*: ``mask_rle`` is not nullable,
embedding renders the silhouette), but the model import path never asked.

The rule: a detection model predicts masks. ``imported.refuse_maskless`` refuses a checkpoint
whose task is not ``segment`` at import, and the same check refuses a catalog record imported
before it, where a detection model is built (``resolve._load_from_model_yaml``), before any run
starts. The detection writer refuses a detection without a mask, so ``""`` is never written.
With absence impossible in a stored run, ``allowed_cells`` reads ``None`` (the method takes no
masks) as no constraint and an empty mask as no cell.

Not changed: a box-only run already on disk reads as empty masks everywhere. It could only
come from a ``detect`` checkpoint imported before this change; detection with that model is
now refused, and re-running detection with a segmentation model is the fix. The example-set
sampler's ``subject_frames.shape_row`` still lets the box stand in for an empty mask, because a
shape needs pixels; it used to say the box was there for a box-only detector, and such a frame
is never offered (``tests/pipeline/test_subject_frames.py``).
"""

import numpy as np
import pytest

from detail.core.registries import TRAINED_LOADERS
from detail.models import imported as imported_store
from detail.models.patch_match import view as vw
from detail.models.resolve import resolve_detection_model
from detail.pipeline import _detection_worker
from detail.storage import experiment as experiment_store
from detail.storage import models as models_store
from tests.models.test_resolve import _StubTrainedLoader

_BOX_ONLY_TASKS = ["detect", "obb", "classify"]


def _stub_loader(task: str):
    class _Loader(_StubTrainedLoader):
        @staticmethod
        def introspect(weights_path):
            return ["mouse"], task

    return _Loader


@pytest.mark.parametrize("task", _BOX_ONLY_TASKS)
def test_a_checkpoint_that_predicts_no_masks_is_refused_at_import(
    tmp_path, monkeypatch, task
):
    monkeypatch.setitem(TRAINED_LOADERS, "stubfam", _stub_loader(task))
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    with pytest.raises(
        ValueError, match=f"'{task}' checkpoint, which predicts no masks"
    ):
        imported_store.import_model(weights, family="stubfam", name="box_only")
    assert imported_store.discover() == []


def test_a_segmentation_checkpoint_still_imports(tmp_path, monkeypatch):
    """The negative case: the refusal is about the task, not every import."""
    monkeypatch.setitem(TRAINED_LOADERS, "stubfam", _stub_loader("segment"))
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    assert imported_store.import_model(weights, family="stubfam", name="seg") == "seg"


def _catalog_record(model_id: str, task: str | None) -> None:
    mdir = imported_store.model_dir(model_id)
    (mdir / "weights").mkdir(parents=True)
    (mdir / imported_store.WEIGHTS_RELPATH).write_bytes(b"weights")
    record = {
        "id": model_id,
        "name": model_id,
        "source": "imported",
        "model_family": "stubfam",
        "classes": [{"id": 0, "name": "mouse"}],
        "weights": {"best": imported_store.WEIGHTS_RELPATH},
        "status": "complete",
    }
    if task is not None:
        record["task"] = task
    models_store.write_model_yaml(mdir, record)


@pytest.mark.parametrize(
    "task, refused",
    [("detect", True), ("segment", False), (None, False)],
    ids=["box-only", "segment", "no-task-recorded"],
)
def test_a_box_only_model_already_in_the_catalog_runs_no_detection(
    tmp_path, monkeypatch, task, refused
):
    monkeypatch.setitem(TRAINED_LOADERS, "stubfam", _StubTrainedLoader)
    proj = experiment_store.create_experiment(tmp_path, "p")
    _catalog_record("old_import", task)
    if refused:
        with pytest.raises(ValueError, match="predicts no masks"):
            resolve_detection_model(proj, "old_import", "imported")
    else:
        model = resolve_detection_model(proj, "old_import", "imported")
        assert isinstance(model, _StubTrainedLoader)


def test_the_detection_writer_never_stores_an_absent_mask():
    with pytest.raises(ValueError, match="no mask"):
        _detection_worker._encode_mask(None)
    # an empty mask is stored as its runs, never as the "" an absent one used to be
    assert _detection_worker._encode_mask(np.zeros((48, 64), dtype=bool)) != ""


def test_an_empty_mask_allows_no_cell_and_an_absent_one_every_cell():
    view = vw.View(0.0, 0.0, 1.0, 320, 16)
    empty = vw.allowed_cells(np.zeros((320, 320), dtype=bool), view, (320, 320))
    assert empty.shape == (20, 20) and not empty.any()
    assert vw.allowed_cells(None, view, (320, 320)) is None


@pytest.mark.parametrize("task", ["detect", "segment"])
def test_the_import_dialogs_check_refuses_what_the_import_refuses(
    tmp_path, monkeypatch, task
):
    """The Import model dialog reads a file through ``inspect_checkpoint`` and greys Import
    on its error, so a box-only file is refused there, not after the click."""
    from detail.api import models as api_models

    api_models._ensure_registered()
    monkeypatch.setitem(
        TRAINED_LOADERS, imported_store._PROBE_FAMILY, _stub_loader(task)
    )
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    if task == "detect":
        with pytest.raises(ValueError, match="predicts no masks"):
            api_models.inspect_checkpoint(weights)
    else:
        assert api_models.inspect_checkpoint(weights)["task"] == "segment"
