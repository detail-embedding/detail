"""No stored job, settings or record of the samples holds an experiment feature.

``core/stored_features.job_features`` says which features of
``formats.EXPERIMENT_FEATURES`` a body holds. The list is empty, and every sample set was
made before any feature existed, so the answer for every body in every set is none. A
feature added later brings its case; if that case fired on an older sample it would raise
the number of experiments that hold no such feature.
"""

from __future__ import annotations

import json

import pytest
import yaml

from detail.core import formats
from detail.core import stored_features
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


def test_no_body_in_a_sample_holds_a_feature(placed):
    seen = 0
    for path, body in _bodies(placed):
        assert stored_features.job_features(body) == set(), path
        seen += 1
    assert seen > 50, "the walk found too few bodies to mean anything"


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
