"""The app and the command line record the code they started with, and the app sweeps the
copies of Detail's code once at its start (``DESIGN_PLAN.md`` §6 *A run keeps its code*).

A launch is refused once the code under its process has changed, which needs a record
made when the process started: first thing in the entry point, before anything else has
had the time to import a file an update is about to rewrite. The sweep comes after it,
off the UI thread: it reads folders and removes them, and the window must not wait on it.

**The app tells the job queue that it is open** (§6 *Interactive tools*; §15 *In the
app*). An interactive tool of the app can load a model on a GPU without being in the
queue, so the app says ``hello`` once its window is built and ``bye`` as it stops, and
the queue does not take the app's own use of a GPU for another program's. Each is one
small file in the queue's folder, written on a thread of its own, starting no scheduler;
a folder that cannot be written is logged and stops nothing.
"""

import inspect
import logging
import os
import threading

import pytest
from click.testing import CliRunner

from detail import cli as cli_module
from detail.api import queue as api_queue
from detail.core import codefiles
from detail.core import processes
from detail.gui import __main__ as entry
from detail.storage import code_copies
from detail.storage import experiment_lock
from detail.storage import queue_store
from tests import code_package
from tests import queue_files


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


# --- the app tells the queue that it is open --------------------------------------- #
def test_the_app_says_hello_once_its_window_is_built_and_bye_as_it_stops():
    """Where in the entry point: the hello after the window, the bye after the event
    loop has ended, and the hello waited for first, so that the two files are written
    in the order they are meant in."""
    source = inspect.getsource(entry.main)
    order = [
        source.index(each)
        for each in (
            "window = MainWindow()",
            "hello = _say_hello()",
            "code = app.exec()",
            "hello.join(",
            "_say_bye()",
            "_start_again()",
        )
    ]
    assert order == sorted(order), order


@pytest.fixture
def _forget_the_hello():
    """What ``Queue.hello`` keeps for the ``bye`` of this process is module state."""
    yield
    api_queue._said_hello_as = None


def test_hello_and_bye_are_one_request_each_off_the_ui_thread_and_start_no_scheduler(
    monkeypatch, _forget_the_hello
):
    here = threading.get_ident()
    wrote_on = []
    send = queue_store.send_request

    def spied(kind, body=None, **more):
        wrote_on.append((kind, threading.get_ident() != here))
        return send(kind, body, **more)

    monkeypatch.setattr(queue_store, "send_request", spied)

    hello = {
        "pid": os.getpid(),
        "create_time": processes.process_start(os.getpid()),
        "kind": "app",
    }
    said = entry._say_hello()
    said.join(30)
    assert not said.is_alive()
    assert queue_files.requests() == [{"kind": "hello", "body": hello}]
    assert queue_files.requests()[0]["body"]["pid"] == os.getpid()

    entry._say_bye()  # returns once the bye is written
    assert queue_files.requests() == [
        {"kind": "hello", "body": hello},
        {"kind": "bye", "body": {"pid": os.getpid()}},
    ]
    assert wrote_on == [("hello", True), ("bye", True)]
    # Neither started a scheduler, and neither waited for one: the files are still
    # in the folder, and nothing wrote a queue file.
    assert not queue_store.scheduler_alive()
    assert queue_store.read_queue() is None


@pytest.mark.parametrize(
    "error",
    [
        experiment_lock.ComputerIdError("this computer has no id"),
        PermissionError("the folder cannot be written"),
    ],
    ids=["no computer id", "a folder that cannot be written"],
)
def test_a_queue_that_cannot_be_told_is_logged_and_stops_nothing(
    monkeypatch, caplog, error, _forget_the_hello
):
    def refuse(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(queue_store, "send_request", refuse)
    with caplog.at_level(logging.ERROR, logger=entry.__name__):
        said = entry._say_hello()
        said.join(30)
        entry._say_bye()
    assert not said.is_alive()
    assert "could not send hello to the job queue" in caplog.text
    assert "could not send bye to the job queue" in caplog.text
    assert str(error) in caplog.text


def test_a_bye_that_hangs_does_not_keep_the_app_from_closing(monkeypatch):
    """The folder of the queue may be on a share that does not answer. The app waits
    ``BYE_WAIT_S`` for its bye and then closes; the thread is a daemon."""
    release = threading.Event()
    monkeypatch.setattr(entry, "BYE_WAIT_S", 0.05)
    monkeypatch.setattr(api_queue.Queue, "bye", lambda self: release.wait(30) and None)
    try:
        entry._say_bye()  # returns, though the bye has not
    finally:
        release.set()
    told = entry._tell_queue(lambda: None, "nothing")
    assert told.daemon
    told.join(30)
