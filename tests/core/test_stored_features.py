"""Which experiment features a stored body holds, and that no sample holds one.

``core/stored_features.job_features`` says which features of
``formats.EXPERIMENT_FEATURES`` a body holds. Every sample set was made before any
feature existed, so the answer for every body in every set is none. A feature brings its
case; if that case fired on an older sample it would raise the number of experiments
that hold no such feature.

**``compute_field``** (#281) is the first: a compute block that holds ``any_free_gpu``.
A copy of Detail older than ``v1.1.0`` builds its ``ComputeTarget`` from every key of the
block and stops on that one, so the experiment's number has to be raised before the first
such block is written, and the detector is what tells a launch, and the file check, that
a body holds one. Two mistakes it must not make: missing a block wherever a record keeps
one (a job, a stored config, a record's settings, at any depth), and firing on a block
with GPU numbers or on the CPU, which every experiment made so far holds and every older
copy reads. The blocks here are written by ``ComputeTarget.to_dict``, so the detector is
tested against what the writer writes.
"""

from __future__ import annotations

import json

import pytest
import yaml

from detail.core import formats
from detail.core import stored_features
from detail.core.dataclasses import ComputeTarget
from detail.core.dataclasses import DetectionJob
from detail.core.dataclasses import Prompt
from detail.core.dataclasses import PromptTarget
from detail.core.dataclasses import TextCue
from detail.core.dataclasses import job_to_dict
from tests.stored_samples import place


@pytest.fixture(scope="module", params=place.set_names())
def placed(request, tmp_path_factory):
    name = request.param
    return place.place_set(name, tmp_path_factory.mktemp("set") / name)


def _bodies(placed):
    for path in sorted(placed.rglob("job.json")):
        yield path, json.loads(path.read_text(encoding="utf-8-sig"))
    for name in ("run.yaml", "analysis.yaml", "recording.yaml", "distill.yaml"):
        for path in sorted(placed.rglob(name)):
            body = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
            if isinstance(body, dict):
                yield path, body


def test_a_sample_holds_a_feature_only_where_its_experiment_is_at_number_2(placed):
    """The runs on any free GPU in the sets from v1.4.0 on, and nothing before it."""
    numbers = {
        path.parent: yaml.safe_load(path.read_text(encoding="utf-8-sig"))[
            "schema_version"
        ]
        for path in placed.glob("workspace/*/config.yaml")
    }
    seen, holding = 0, set()
    for path, body in _bodies(placed):
        seen += 1
        found = stored_features.job_features(body)
        if found:
            assert found == {"compute_field"}, path
            holding |= {folder for folder in numbers if folder in path.parents}
    assert seen > 50, "the walk found too few bodies to mean anything"
    assert holding == {folder for folder, number in numbers.items() if number == 2}


def test_it_is_pure_and_finds_only_listed_features():
    body = {"job": {"type": "detection", "prompt": {"targets": []}}}
    before = json.dumps(body, sort_keys=True)
    assert stored_features.job_features(body) <= set(formats.EXPERIMENT_FEATURES)
    assert json.dumps(body, sort_keys=True) == before


def test_a_case_is_run_and_its_ids_returned(monkeypatch):
    """The negative case for the walk above: a planted case that finds a feature in every
    detection job makes it fail."""
    monkeypatch.setattr(
        stored_features,
        "_CASES",
        (lambda body: {"planted"} if "prompt" in (body.get("job") or {}) else set(),),
    )
    assert stored_features.job_features({"job": {"prompt": {}}}) == {"planted"}
    assert stored_features.job_features({"job": {}}) == set()


# --------------------------------------------------------------------------- #
# compute_field: a compute block that holds `any_free_gpu`
# --------------------------------------------------------------------------- #
ANY_FREE_GPU = ComputeTarget("cuda", None, None, None, any_free_gpu=True)
#: The compute choices every experiment made so far holds: none is the feature.
NOT_THE_FEATURE = {
    "GPU numbers": ComputeTarget("cuda", [0, 1], None, None),
    "GPU 0, the old null": ComputeTarget("cuda", None, None, None),
    "the CPU": ComputeTarget.cpu(),
    "an Apple GPU": ComputeTarget("mps", None, None, None),
}


def _stored_with(compute: ComputeTarget) -> dict[str, dict]:
    """One body per place a record keeps a compute block, each holding ``compute`` as
    ``to_dict`` writes it."""
    block = compute.to_dict()
    job = job_to_dict(
        DetectionJob(
            job_id="det_01",
            recording_id="recording_000",
            model_id="sam3",
            prompt=Prompt(targets=[PromptTarget("mouse", TextCue("mouse"))]),
            conf_threshold=0.5,
            compute=compute,
            created_at="2026-01-01T00:00:00Z",
        )
    )
    return {
        "a tagged job dict": job,
        "a job.json envelope": {
            "status": "pending",
            "job": job,
            "progress": None,
            "error": None,
        },
        "a stored processing config": {
            "id": "run_001",
            "module_id": "detection",
            "recording_ids": ["recording_000"],
            "config": {"model_id": "sam3", "compute": block},
            "per_recording": {},
            "status": "running",
        },
        "a record's params": {
            "id": "emb_01",
            "status": "complete",
            "params": {"model_id": "dinov3", "batch_size": 32, "compute": block},
        },
        "a distill config, beside a block on the CPU": {
            "id": "distill_001",
            "config": {
                "train_compute": ComputeTarget.cpu().to_dict(),
                "label_compute": block,
            },
        },
        "a list of stages": {"stages": [{"name": "label"}, {"compute": block}]},
        "the block itself": block,
    }


_PLACES = sorted(_stored_with(ANY_FREE_GPU))


def test_the_writer_writes_the_key_only_for_any_free_gpu():
    """What the cases below stand on: the key is there for any free GPU and for nothing
    else, so finding the key is finding the choice."""
    assert ANY_FREE_GPU.to_dict()["any_free_gpu"] is True
    for name, compute in NOT_THE_FEATURE.items():
        assert "any_free_gpu" not in compute.to_dict(), name


@pytest.mark.parametrize("place_", _PLACES)
def test_any_free_gpu_is_found_wherever_a_record_keeps_a_compute_block(place_):
    body = _stored_with(ANY_FREE_GPU)[place_]
    before = json.dumps(body, sort_keys=True)
    assert stored_features.job_features(body) == {"compute_field"}
    assert json.dumps(body, sort_keys=True) == before  # the walk changes nothing


@pytest.mark.parametrize("place_", _PLACES)
@pytest.mark.parametrize("choice", sorted(NOT_THE_FEATURE))
def test_gpu_numbers_and_the_cpu_are_found_as_nothing(choice, place_):
    body = _stored_with(NOT_THE_FEATURE[choice])[place_]
    assert stored_features.job_features(body) == set()


def test_the_key_is_what_counts_not_its_value():
    """An older copy stops on the key whatever it holds, so a block that holds
    ``any_free_gpu: false`` is the feature too (no writer writes one)."""
    block = {**ComputeTarget.cpu().to_dict(), "any_free_gpu": False}
    assert stored_features.job_features({"compute": block}) == {"compute_field"}


def test_a_mapping_that_is_not_a_compute_block_is_found_as_nothing():
    """A compute block is a mapping with ``backend`` and ``device_indices``. The key
    alone, in a user's metadata or a method's settings, is no older reader's trouble."""
    assert stored_features.job_features({"any_free_gpu": True}) == set()
    assert stored_features.job_features({"metadata": {"any_free_gpu": True}}) == set()
    lone = {"backend": "cuda", "any_free_gpu": True}
    assert stored_features.job_features({"settings": lone}) == set()
    # The three keys in three mappings are not one block.
    split = {"backend": "cuda", "a": {"device_indices": None}, "any_free_gpu": True}
    assert stored_features.job_features({"settings": split}) == set()
