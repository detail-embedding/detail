"""``DETAIL_EXTRA_RUNNER_MODULES`` adds modules to every process of a run, and nothing else.

The stored samples build (``DESIGN_PLAN.md`` section 28) registers stand-in models in the
launcher, each coordinator and each worker by naming one module in this variable. These
tests hold the two halves of that seam: the names are read as written, and a Detail that
does not set the variable imports exactly the modules it imported before the seam existed.
"""

import importlib

import pytest

from detail.api import _runner_modules
from detail.api._runner_modules import EXTRA_RUNNER_MODULES_ENV
from detail.api._runner_modules import extra_runner_modules


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, ()),
        ("", ()),
        ("one", ("one",)),
        ("one,two", ("one", "two")),
        ("two,one", ("two", "one")),
        (" one , ,two,", ("one", "two")),
    ],
)
def test_extra_runner_modules_are_read_in_order_without_blanks(value, expected):
    environ = {} if value is None else {EXTRA_RUNNER_MODULES_ENV: value}
    assert extra_runner_modules(environ) == expected


def test_unset_leaves_the_runner_list_as_the_base_modules(monkeypatch):
    monkeypatch.delenv(EXTRA_RUNNER_MODULES_ENV, raising=False)
    try:
        module = importlib.reload(_runner_modules)
        assert module.PIPELINE_RUNNERS == module._BASE_RUNNERS
    finally:
        monkeypatch.undo()
        importlib.reload(_runner_modules)


def test_named_modules_follow_the_base_modules(monkeypatch):
    monkeypatch.setenv(EXTRA_RUNNER_MODULES_ENV, "stand_ins")
    try:
        module = importlib.reload(_runner_modules)
        assert module.PIPELINE_RUNNERS == module._BASE_RUNNERS + ("stand_ins",)
    finally:
        monkeypatch.undo()
        importlib.reload(_runner_modules)
