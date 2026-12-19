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

**The rule.** A test starts pytest only through ``tests/inner_pytest.py::pytest_command``,
which passes ``--basetemp`` with a folder under the test's own ``tmp_path``, so the inner
run deletes nothing it did not make. This scan fails on a test file that starts one itself:
``"-m", "pytest"`` in a command list, ``pytest.main(``, or ``"pytest"`` as a command's
first word. Its first version passed any file that mentioned ``--basetemp``, so a second
run started in the same file without it would have passed too.

**Where it stops.** A command written as one string (``"python -m pytest -q"``) is not
matched: the strings of that shape under ``tests/`` are inputs to the pytest reminder hook,
never run. Pytester's ``runpytest`` passes a ``--basetemp`` of its own.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

from tests.inner_pytest import pytest_command

TESTS = Path(__file__).resolve().parents[1]
HELPER = TESTS / "inner_pytest.py"

#: The ways a test starts pytest: ``"-m", "pytest"`` in a command list (on one line or
#: two), ``pytest.main(``, and ``"pytest"`` as the first word of a command list.
_STARTS_PYTEST = re.compile(
    r"""["']-m["'],\s*["']pytest["']"""
    r"""|\bpytest\.main\("""
    r"""|\[\s*["']pytest["']\s*,"""
)


def starts_pytest(source: str) -> bool:
    """Whether ``source`` starts a pytest run itself, not through ``pytest_command``."""
    return bool(_STARTS_PYTEST.search(source))


def test_every_inner_pytest_run_is_started_through_the_helper():
    found = [
        path.relative_to(TESTS).as_posix()
        for path in sorted(TESTS.rglob("*.py"))
        if path not in (HELPER, Path(__file__).resolve())
        and starts_pytest(path.read_text(encoding="utf-8-sig"))
    ]
    assert found == [], (
        f"{found} start a pytest run themselves. One given no --basetemp deletes an "
        "earlier full suite's temp folder from the shared one when it exits, which can "
        "take minutes. Build the command with tests.inner_pytest.pytest_command."
    )


def test_the_helper_keeps_the_run_inside_the_tests_own_folder(tmp_path):
    cmd = pytest_command(tmp_path, "-q")
    assert cmd[:3] == [sys.executable, "-m", "pytest"]
    basetemp = Path(cmd[cmd.index("--basetemp") + 1])
    # Strictly inside: pytest empties the --basetemp folder when it starts.
    assert basetemp.is_relative_to(tmp_path) and basetemp != tmp_path, cmd


def test_the_scan_is_looking_at_the_real_command():
    """The helper's own spelling is one the scan flags, and the three files that start an
    inner run today use the helper."""
    assert starts_pytest(HELPER.read_text(encoding="utf-8-sig"))
    users = {
        path.name
        for path in TESTS.rglob("*.py")
        if "pytest_command(" in path.read_text(encoding="utf-8-sig")
    }
    assert {
        "test_suite_progress.py",
        "test_flaky_report.py",
        "test_suite_watchdog.py",
    } <= users


@pytest.mark.parametrize(
    "source",
    [
        'cmd = [sys.executable, "-m", "pytest", "-q", "test_sample.py"]',
        "cmd = [sys.executable, '-m', 'pytest']",
        'cmd = [\n    sys.executable,\n    "-m",\n    "pytest",\n]',
        # The first version's blind spot: the flag in the file, a run started without it.
        '# pass --basetemp\ncmd = [sys.executable, "-m", "pytest", "-q"]',
        'pytest.main(["-q", "test_sample.py"])',
        'subprocess.run(["pytest", "-q"], check=True)',
    ],
)
def test_the_scan_catches_each_way_of_starting_pytest(source):
    assert starts_pytest(source)


@pytest.mark.parametrize(
    "source",
    [
        'cmd = pytest_command(tmp_path, "-q", "-p", "no:cacheprovider")',
        'options = tomllib.load(f)["tool"]["pytest"]["ini_options"]',
        '"timeout 600 python -m pytest -q $(python scripts/select_tests.py)",',
    ],
)
def test_the_scan_passes_what_does_not_start_pytest(source):
    assert not starts_pytest(source)
