"""The setup checks answer the same whatever folder Detail was started from."""

import pytest

from detail.api import checks
from detail.checks import import_checks
from detail.core.registries import CHECKS


@pytest.fixture
def folder_holding_a_detail_folder(tmp_path, monkeypatch):
    """A start folder like a home folder that holds the clone: it has a ``detail`` folder
    that is not the package (no ``__init__.py``)."""
    (tmp_path / "detail").mkdir()
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_the_probe_answers_from_a_folder_that_holds_a_detail_folder(
    folder_holding_a_detail_folder,
):
    import_checks()
    ids = [k for k in CHECKS if CHECKS[k].isolation == "subprocess"]
    assert ids  # the probe has checks to run
    results = checks._run_in_subprocess(ids)
    unanswered = {
        cid: result.detail
        for cid, result in results.items()
        if result.detail == "readiness probe unavailable"
    }
    assert unanswered == {}
