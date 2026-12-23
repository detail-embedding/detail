"""The app and the command line record the code they started with, and the app sweeps the
copies of Detail's code once at its start (``DESIGN_PLAN.md`` §6 *A run keeps its code*).

A launch is refused once the code under its process has changed, which needs a record
made when the process started: first thing in the entry point, before anything else has
had the time to import a file an update is about to rewrite. The sweep comes after it,
off the UI thread: it reads folders and removes them, and the window must not wait on it.
"""

import inspect
import threading

from click.testing import CliRunner

from detail import cli as cli_module
from detail.core import codefiles
from detail.gui import __main__ as entry
from detail.storage import code_copies
from tests import code_package


def test_the_app_records_its_start_first_and_sweeps_after_it():
    source = inspect.getsource(entry.main)
    statements = [
        line.strip()
        for line in source.splitlines()[1:]
        if line.strip() and not line.strip().startswith("#")
    ]
    assert statements[0] == "codefiles.note_started_code()"
    assert statements[1] == "_sweep_code_copies()"
    assert source.index("_sweep_code_copies()") < source.index("QApplication(")


def test_the_apps_sweep_runs_off_the_thread_that_starts_it(monkeypatch):
    swept = []
    done = threading.Event()

    def sweep():
        swept.append(threading.get_ident())
        done.set()
        return []

    monkeypatch.setattr(code_copies, "sweep", sweep)
    entry._sweep_code_copies()
    assert done.wait(30), "the sweep never ran"
    assert swept != [threading.get_ident()]


def test_every_command_records_the_code_it_started_with(tmp_path, monkeypatch):
    package = code_package.make_package(tmp_path / "source")
    code_package.use_package(monkeypatch, package)
    assert codefiles.started_code() is None
    result = CliRunner().invoke(cli_module.main, ["--help"])
    assert result.exit_code == 0
    started = codefiles.started_code()
    assert started.stats == codefiles.read_state(package).stats
    assert started.fingerprint is None  # no run was started: the files were not read
