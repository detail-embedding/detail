"""A pytest run that a test starts keeps its temp files in a folder of its own.

**The class.** A pytest run given no ``--basetemp`` makes a numbered folder under the
machine's shared ``pytest-of-<user>`` folder, and when it exits it deletes the numbered
folders of runs more than three back. A run a test starts exits before the suite that
started it, so it is the one that does that deletion: a one-test run inherits the removal
of a whole earlier full suite's temp files.

**How it hid.** The inner run passes; only its exit is slow, and only when an old full
suite's folder is due. With the stored samples in the suite that folder is large: on one
machine the deletion took 58 seconds with nothing else running, and the same inner run
given ``--basetemp`` took 2. Under a full suite's load it ran past the per-test limit
(``faulthandler_timeout``), and the suite reported a crashed worker in
``test_suite_progress.py::test_an_xdist_run_counts_every_test``, the first inner run that
makes a temp folder (``-n 2`` does, for its workers), three full runs in a row.

**The rule.** A test file that builds a ``python -m pytest`` command passes
``--basetemp`` with a folder under its own ``tmp_path``, so the inner run deletes nothing
it did not make. This scan fails on a file that starts one without it.
"""

from __future__ import annotations

from pathlib import Path
import re

import pytest

TESTS = Path(__file__).resolve().parents[1]

#: A command list that runs pytest as a module: ``"-m", "pytest"``, on one line or two.
_STARTS_PYTEST = re.compile(r"""["']-m["'],\s*["']pytest["']""")


def starts_pytest_without_its_own_temp(source: str) -> bool:
    """Whether ``source`` builds a ``-m pytest`` command and never passes ``--basetemp``."""
    return bool(_STARTS_PYTEST.search(source)) and "--basetemp" not in source


def test_every_inner_pytest_run_has_its_own_temp_folder():
    found = [
        path.relative_to(TESTS).as_posix()
        for path in sorted(TESTS.rglob("*.py"))
        if path != Path(__file__).resolve()
        and starts_pytest_without_its_own_temp(path.read_text(encoding="utf-8-sig"))
    ]
    assert found == [], (
        f"{found} start a pytest run with no --basetemp: when that run exits it deletes "
        "an earlier full suite's temp folder from the shared one, which can take "
        'minutes. Add "--basetemp", str(tmp_path / "inner-tmp") to the command.'
    )


def test_the_scan_finds_the_files_that_start_pytest():
    """The scan is looking at something: these three start an inner run today."""
    starters = {
        path.name
        for path in TESTS.rglob("*.py")
        if _STARTS_PYTEST.search(path.read_text(encoding="utf-8-sig"))
        and path != Path(__file__).resolve()
    }
    assert {
        "test_suite_progress.py",
        "test_flaky_report.py",
        "test_suite_watchdog.py",
    } <= starters


@pytest.mark.parametrize(
    "source",
    [
        'cmd = [sys.executable, "-m", "pytest", "-q", "test_sample.py"]',
        "cmd = [sys.executable, '-m', 'pytest']",
        'cmd = [\n    sys.executable,\n    "-m",\n    "pytest",\n]',
    ],
)
def test_the_scan_catches_a_run_with_no_temp_folder(source):
    assert starts_pytest_without_its_own_temp(source)


def test_the_scan_passes_a_run_with_its_own_temp_folder():
    source = 'cmd = [sys.executable, "-m", "pytest", "--basetemp", str(tmp / "t")]'
    assert not starts_pytest_without_its_own_temp(source)
