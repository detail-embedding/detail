"""Opening an experiment in the app asks the job queue off the UI thread (#285).

**The class: a call that can wait for another process, made inside an open or a click.**
When an experiment becomes active the app picks up requests that were left with no
scheduler and sets waiting work going (``DESIGN_PLAN.md`` §6 *Reconcile on open and the
attach backstops*). Both calls are a read of one small file while nothing waits. When
work waits and no scheduler runs they start one, and then wait for it: for a lock
another process has, for the new scheduler to name itself, and for a copy of Detail's
code to be made. Made inside the open, the window stood still for that long, with
nothing on screen to say why.

So the open hands both to a worker thread, in that order, and goes on without them.
**Reconcile does not need their effect**: it leaves alone every run the queue lists,
and a run is listed whether or not a scheduler runs, also one whose ``add`` nothing has
answered yet.

``tests/gui/test_ui_thread_blocking.py`` is the source scan that keeps either call out
of an open or a click; this file is the behaviour, through the app's own open.
"""

import logging
import threading

import pytest

pytest.importorskip("PyQt6")

from detail.api.experiment import Experiment  # noqa: E402
from detail.gui import app as gui_app  # noqa: E402
from detail.gui.app import MainWindow  # noqa: E402
from detail.storage import locations  # noqa: E402
from tests.gui.conftest import drain_until  # noqa: E402

#: How long a stand-in for a queue call waits for the open to return. The open returns
#: at once when the call is off the UI thread, so this is waited out only by a failure.
_WAIT_S = 5.0


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(locations, "experiments_root", lambda: tmp_path)
    made = MainWindow()
    made._status_timer.stop()
    yield made
    made._status_timer.stop()


def test_opening_an_experiment_asks_the_queue_off_the_ui_thread(
    window, qapp, tmp_path, monkeypatch
):
    """Each stand-in waits until the open has returned, as a scheduler that is being
    started is waited for. Inside the open, neither could see it return."""
    ui_thread = threading.get_ident()
    opened = threading.Event()
    calls = []

    def stand_in(name):
        def call():
            calls.append(
                (name, threading.get_ident() != ui_thread, opened.wait(_WAIT_S))
            )

        return call

    # After the window is built: its wake at start is not this test's.
    monkeypatch.setattr(
        gui_app.queue_store, "pick_up_requests", stand_in("pick_up_requests")
    )
    monkeypatch.setattr(gui_app.queue_store, "wake", stand_in("wake"))
    experiment = Experiment.create("mine", tmp_path)

    assert window._open_experiment(Experiment(experiment.dir)) is True
    # The experiment is open and reconciled while the queue is still being asked.
    assert window._experiment.dir == experiment.dir
    opened.set()

    drain_until(qapp, lambda: len(calls) == 2)
    # (the call, off the UI thread, the open had returned while it waited), in order.
    assert calls == [("pick_up_requests", True, True), ("wake", True, True)]


def test_a_queue_that_cannot_be_woken_stops_no_open(
    window, qapp, tmp_path, monkeypatch, caplog
):
    """A scheduler that cannot be started is logged, and the experiment opens all the
    same. The first call's error ends the two, as it did inside the open."""
    calls = []

    def pick_up_requests():
        calls.append("pick_up_requests")
        raise OSError("the scheduler's process could not be started")

    monkeypatch.setattr(gui_app.queue_store, "pick_up_requests", pick_up_requests)
    monkeypatch.setattr(gui_app.queue_store, "wake", lambda: calls.append("wake"))
    experiment = Experiment.create("mine", tmp_path)
    text = (
        "the job queue's scheduler could not be started: the scheduler's process "
        "could not be started"
    )

    with caplog.at_level(logging.WARNING, logger=gui_app.__name__):
        assert window._open_experiment(Experiment(experiment.dir)) is True
        drain_until(qapp, lambda: text in caplog.messages)

    assert window._experiment.dir == experiment.dir
    assert calls == ["pick_up_requests"]
