"""The app's one reader of the job queue, by itself (``gui/queue_reader.py``): what it
does with a read that is slow, that fails, or that a change overtakes, and with a place
that goes. What each place shows is in its own file (``test_active_processes.py``,
``test_run_queue.py``, ``test_status_notices.py``). That nothing else reads the queue on
a timer is ``test_one_queue_reader.py``'s."""

import logging
import threading

import pytest

pytest.importorskip("PyQt6")

from PyQt6 import sip  # noqa: E402
from PyQt6.QtWidgets import QWidget  # noqa: E402

from detail.gui import queue_reader as reader_module  # noqa: E402
from detail.gui.queue_reader import QUEUE_POLL_S  # noqa: E402
from detail.gui.queue_reader import queue_reader  # noqa: E402
from tests.gui.conftest import drain_until  # noqa: E402
from tests.gui.conftest import pump_for  # noqa: E402


class _Listening(QWidget):
    """One place: it reads ``says["now"]``, waiting at ``gate`` when it is given one, and
    keeps what it was told."""

    def __init__(self, window, says=None) -> None:
        super().__init__(window)
        self.says = says if says is not None else {"now": "as it was"}
        self.gate: threading.Event | None = None
        self.entered = threading.Event()
        self.threads: list[int] = []
        self.told: list[object] = []
        self.failures: list[Exception] = []

    def read(self) -> object:
        self.threads.append(threading.get_ident())
        now = self.says["now"]  # before the wait: a slow read of the queue as it was
        gate = self.gate
        self.entered.set()
        if gate is not None:
            assert gate.wait(30)
        if isinstance(now, Exception):
            raise now
        return now

    def listen(self, **more) -> None:
        queue_reader(self).listen(
            self,
            self.read,
            found=self.told.append,
            failed=self.failures.append,
            **more,
        )


@pytest.fixture
def window(qapp):
    made = QWidget()
    yield made
    if not sip.isdeleted(made):
        for place in made.findChildren(_Listening):
            if place.gate is not None:
                place.gate.set()
        drain_until(qapp, lambda: not queue_reader(made)._running)
        queue_reader(made)._timer.stop()


def _idle(qapp, window) -> None:
    drain_until(qapp, lambda: not queue_reader(window)._running)


def test_a_place_is_told_at_once_and_is_read_for_off_the_ui_thread(qapp, window):
    place = _Listening(window)
    place.listen()
    _idle(qapp, window)
    assert place.told == ["as it was"] and place.failures == []
    assert place.threads and threading.get_ident() not in place.threads


def test_the_places_of_a_window_share_one_reader_and_one_read(
    qapp, window, monkeypatch
):
    calls = []
    call = reader_module.BackgroundCall
    monkeypatch.setattr(
        reader_module,
        "BackgroundCall",
        lambda *a, **kw: calls.append(1) or call(*a, **kw),
    )
    first, second = _Listening(window), _Listening(window)
    assert queue_reader(first) is queue_reader(second) is queue_reader(window)
    first.listen()
    _idle(qapp, window)
    second.listen()
    _idle(qapp, window)
    for kept in (first.told, second.told, calls):
        kept.clear()

    queue_reader(window)._tick()
    _idle(qapp, window)
    assert first.told == second.told == ["as it was"]
    assert calls == [1]


def test_the_timer_is_as_fast_as_the_most_impatient_place_and_stops_with_the_last(
    qapp, window
):
    slow, fast = _Listening(window), _Listening(window)
    timer = queue_reader(window)._timer
    assert not timer.isActive(), "nobody listens yet"

    slow.listen(every_s=10)
    assert timer.isActive() and timer.interval() == 10_000
    fast.listen()
    assert timer.isActive() and timer.interval() == QUEUE_POLL_S * 1000 == 2000
    queue_reader(window).leave(fast)
    assert timer.isActive() and timer.interval() == 10_000
    queue_reader(window).leave(slow)
    assert not timer.isActive()

    # With no listener nothing is read, however it is asked for.
    _idle(qapp, window)
    before = len(slow.threads) + len(fast.threads)
    queue_reader(window).read_again()
    queue_reader(window)._tick()
    assert not queue_reader(window)._running
    assert len(slow.threads) + len(fast.threads) == before


def test_the_timer_itself_reads(qapp, window):
    place = _Listening(window)
    place.listen()
    _idle(qapp, window)
    queue_reader(window)._timer.setInterval(10)
    drain_until(qapp, lambda: len(place.told) >= 3)


def test_a_tick_starts_no_read_while_a_slow_one_runs(qapp, window):
    place = _Listening(window)
    place.gate = threading.Event()
    place.listen()
    drain_until(qapp, place.entered.is_set)
    queue_reader(window)._tick()
    queue_reader(window)._tick()
    place.gate.set()
    _idle(qapp, window)
    assert len(place.threads) == 1 and place.told == ["as it was"]


@pytest.mark.parametrize("overtaken", ["as it was", OSError("the drive went away")])
def test_a_read_asked_for_after_a_change_never_answers_with_what_was_before_it(
    qapp, window, overtaken
):
    """Nor does it tell of a failure from before the change."""
    place = _Listening(window, says={"now": overtaken})
    place.gate = threading.Event()
    place.listen()
    drain_until(qapp, place.entered.is_set)

    place.says["now"] = "changed"
    queue_reader(window).read_again()
    queue_reader(window).read_again()  # two changes: still one more read
    place.gate.set()
    drain_until(qapp, lambda: place.told or place.failures)
    _idle(qapp, window)
    assert place.told == ["changed"] and place.failures == []
    assert len(place.threads) == 2


def test_a_place_that_joins_during_a_read_is_told_what_holds_after_it_joined(
    qapp, window
):
    says = {"now": "as it was"}
    first, second = _Listening(window, says), _Listening(window, says)
    first.gate = threading.Event()
    first.listen()
    drain_until(qapp, first.entered.is_set)
    says["now"] = "changed"
    second.listen()
    first.gate.set()
    drain_until(qapp, lambda: second.told)
    assert first.told == second.told == ["changed"]


def test_a_read_that_fails_is_told_once_to_its_place_and_logged_once_for_each_reason(
    qapp, window, caplog
):
    whole, broken = _Listening(window), _Listening(window)
    whole.listen()
    _idle(qapp, window)
    whole.told.clear()
    error = broken.says["now"] = OSError("the drive went away")

    with caplog.at_level(logging.WARNING, logger=reader_module.__name__):
        broken.listen()
        _idle(qapp, window)
        assert broken.failures == [error] and broken.told == []
        assert whole.told == [
            "as it was"
        ], "one place's failure cost the other its read"
        queue_reader(window)._tick()
        _idle(qapp, window)
        assert broken.failures == [error, error]
        said = "could not read the job queue: OSError: the drive went away"
        assert caplog.messages == [said]

        # Good again, then the same failure: that is news.
        broken.says["now"] = "mended"
        queue_reader(window)._tick()
        _idle(qapp, window)
        assert broken.told == ["mended"]
        broken.says["now"] = error
        queue_reader(window)._tick()
        _idle(qapp, window)
        assert caplog.messages == [said, said]


@pytest.mark.parametrize("how", ["left", "destroyed"])
def test_a_place_that_goes_during_a_read_is_told_nothing_and_stops_counting(
    qapp, window, how
):
    place = _Listening(window)
    place.gate = threading.Event()
    told = place.told
    place.listen()
    drain_until(qapp, place.entered.is_set)
    if how == "left":
        queue_reader(window).leave(place)
    else:
        sip.delete(place)
    place.gate.set()
    _idle(qapp, window)
    assert told == []

    reads = len(place.threads)
    queue_reader(window)._tick()
    assert not queue_reader(window)._running and len(place.threads) == reads
    assert not queue_reader(window)._timer.isActive()


def test_nothing_outlives_the_window(qapp):
    """The window is destroyed while a read runs: the read lands on nothing."""
    window = QWidget()
    place = _Listening(window)
    place.gate = threading.Event()
    place.listen()
    drain_until(qapp, place.entered.is_set)
    reader, timer = queue_reader(window), queue_reader(window)._timer
    sip.delete(window)
    assert sip.isdeleted(reader) and sip.isdeleted(timer)
    place.gate.set()
    pump_for(qapp, 100)
    assert place.told == [] and place.failures == [] and len(place.threads) == 1
