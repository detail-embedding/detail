"""A failed test says so when Detail's code changed under the test run
(``tests/conftest.py::pytest_runtest_makereport``).

Once runs keep their code, the test process is refused its launches after any edit under
``detail/``, as the app is. Without the note, every such failure reads
*Detail was updated. Restart Detail to start new runs.* and nothing says the cause was an
edit made while the suite ran.
"""

import dataclasses
import types

import pytest

from detail.core import buildinfo
from tests import code_stand_in
from tests import conftest


def _report_of(when: str, failed: bool) -> types.SimpleNamespace:
    """Run the hook around a report, as pytest does, and return the report."""
    report = types.SimpleNamespace(when=when, failed=failed, sections=[])
    outcome = types.SimpleNamespace(get_result=lambda: report)
    hook = conftest.pytest_runtest_makereport(item=None, call=None)
    next(hook)
    with pytest.raises(StopIteration):
        hook.send(outcome)
    return report


@pytest.fixture
def edited(monkeypatch):
    """The session's copy says one fingerprint and the package now has another: what an
    edit under ``detail/`` during the run leaves."""
    stale = dataclasses.replace(
        code_stand_in.session_copy(), fingerprint="sha256:" + "0" * 64
    )
    monkeypatch.setattr(code_stand_in, "_session_copy", stale)


def test_an_unchanged_package_adds_nothing():
    assert conftest._code_changed_under_the_run() == ""
    assert _report_of("call", failed=True).sections == []


def test_a_failure_after_an_edit_says_the_code_changed(edited):
    ((title, note),) = _report_of("call", failed=True).sections
    assert title == "Detail's code changed during this test run"
    assert "Detail was updated. Restart Detail to start new runs." in note
    assert "Run the tests again" in note


def test_a_file_that_goes_while_the_note_is_made_does_not_end_the_run(monkeypatch):
    """The hook reads the code while somebody may be rewriting it, which is what it is
    there to say. An error that left it ended the whole session with an
    ``INTERNALERROR``, and the summary counted the passes and dropped the failure."""
    real = buildinfo.package_files
    # Undone before this test's own report is made, which goes through the same hook.
    with monkeypatch.context() as patched:
        patched.setattr(
            buildinfo, "package_files", lambda package: [*real(package), "went.py"]
        )
        ((title, _note),) = _report_of("call", failed=True).sections
    assert title == "Detail's code changed during this test run"


def test_a_passing_test_and_a_setup_failure_get_no_note(edited):
    assert _report_of("call", failed=False).sections == []
    assert _report_of("setup", failed=True).sections == []
