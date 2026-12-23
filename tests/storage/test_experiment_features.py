"""Every feature that raises the experiment's number says why, who raises it and how it
is found.

``formats.EXPERIMENT_FEATURES`` (``DESIGN_PLAN.md`` §2) is the list of things a copy of
Detail older than ``v1.1.0`` would misread. A row is a promise with four parts: *why* an
older copy gets it wrong (with the line that does), *who* raises the number before the
first file is written, *how* a stored file is told to hold it (for the file check), and a
test that raises it through every launch path. A row missing one is a feature that an
older copy quietly misreads, or one the file check cannot find.

The check runs on the real rows (the first is ``compute_field``, #281) and is shown to
work on planted ones.
"""

from __future__ import annotations

import dataclasses
import importlib
import re

from detail.core import formats
from tests.api import test_experiment_number

GOOD = formats.ExperimentFeature(
    id="planted_feature",
    label="a planted feature",
    stored="a job's `planted` member",
    why="an older copy drops it (detail/core/dataclasses.py:423)",
    owner="#000",
    raised_by="detail.storage.experiment:require_number",
    detector="detail.core.stored_features:job_features",
)


def _resolves(target: str) -> bool:
    module_name, _, name = target.partition(":")
    try:
        return callable(getattr(importlib.import_module(module_name), name, None))
    except ImportError:
        return False


def problems(features: dict, cases: dict) -> list[str]:
    """What is wrong with each row, in words."""
    out = []
    for key, row in features.items():
        if row.id != key:
            out.append(f"{key}: its id is {row.id!r}")
        for name in ("label", "stored", "owner"):
            if not getattr(row, name).strip():
                out.append(f"{key}: no {name}")
        if not re.search(r"[\w/]+\.py:\d+", row.why):
            out.append(f"{key}: `why` names no file:line an older copy misreads it at")
        for name in ("raised_by", "detector"):
            if not _resolves(getattr(row, name)):
                out.append(f"{key}: `{name}` is not an importable module:function")
        if key not in cases:
            out.append(f"{key}: no test raises it (FEATURE_CASES)")
    return out


def test_every_row_is_complete():
    cases = test_experiment_number.FEATURE_CASES
    assert problems(formats.EXPERIMENT_FEATURES, cases) == []


def test_a_complete_row_passes():
    assert problems({GOOD.id: GOOD}, {GOOD.id: "a_test"}) == []


def test_a_row_missing_any_part_is_reported():
    cases = {GOOD.id: "a_test"}

    def broken(**changes) -> list[str]:
        return problems({GOOD.id: dataclasses.replace(GOOD, **changes)}, cases)

    assert broken(owner=" ") == ["planted_feature: no owner"]
    assert broken(why="an older copy drops it") == [
        "planted_feature: `why` names no file:line an older copy misreads it at"
    ]
    assert broken(raised_by="detail.storage.experiment:no_such_call") == [
        "planted_feature: `raised_by` is not an importable module:function"
    ]
    assert broken(detector="no_such_module:find") == [
        "planted_feature: `detector` is not an importable module:function"
    ]
    assert problems({GOOD.id: GOOD}, {}) == [
        "planted_feature: no test raises it (FEATURE_CASES)"
    ]
    assert broken(id="another") == ["planted_feature: its id is 'another'"]
