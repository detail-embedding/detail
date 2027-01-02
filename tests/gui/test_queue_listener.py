"""How a place follows the job queue, by itself (``gui/queue_listener.py``): a read that
is slow, that fails, that hangs, or that a change overtakes, and a place that goes. What
each place shows is in its own file (``test_active_processes.py``,
``test_run_queue.py``, ``test_status_notices.py``). That nothing else reads the queue on
a timer is ``test_queue_timers.py``'s."""

import logging
import threading

import pytest

pytest.importorskip("PyQt6")

from PyQt6 import sip  # noqa: E402
from PyQt6.QtCore import QObject  # noqa: E402

from detail.gui import queue_listener  # noqa: E402
from detail.gui.queue_listener import QUEUE_POLL_S  # noqa: E402
from detail.gui.queue_listener import QueueListener  # noqa: E402
from tests.gui import queue_reads  # noqa: E402
from tests.gui.conftest import drain_until  # noqa: E402
from tests.gui.conftest import pump_for  # noqa: E402


class _Place(QObject):
    """It reads ``now``, which waits at ``gate`` while that is closed, and keeps what it
    was told."""

    def __init__(self, **more) -> None:
        super().__init__()
        self.now: object = "as it was"
        self.gate = threading.Event()
        self.gate.set()
        self.entered = threading.Event()
        self.threads: list[int] = []
        self.told: list[object] = []
        self.failures: list[BaseException] = []
        self._listener = QueueListener(
            self,
            self.read,
            found=self.told.append,
            failed=self.failures.append,
            **more,
        )

    def read(self) -> object:
        self.threads.append(threading.get_ident())
        now = self.now  # before the wait: a slow read of the queue as it was
        self.entered.set()
        assert self.gate.wait(30)
        if isinstance(now, BaseException):
            raise now
        return now


@pytest.fixture
def places(qapp):
    made: list[_Place] = []

    def one(**more) -> _Place:
        made.append(_Place(**more))
        return made[-1]

    yield one
    for place in made:
        place.gate.set()
        if not sip.isdeleted(place):
            place._listener.stop()
            queue_reads.wait(qapp, place)


def _held(qapp, place) -> None:
    """Start a read of ``place`` that waits at its gate."""
    place.gate.clear()
    place._listener.start()
    drain_until(qapp, place.entered.is_set)


def test_a_place_reads_at_once_off_the_ui_thread_then_at_each_tick(qapp, places):
    place = places()
    assert place._listener.timer.interval() == QUEUE_POLL_S * 1000 == 2000
    assert places(every_s=10)._listener.timer.interval() == 10_000
    assert not place._listener.timer.isActive() and place.threads == []

    place._listener.start()
    queue_reads.wait(qapp, place)
    assert place.told == ["as it was"] and place.failures == []
    assert threading.get_ident() not in place.threads
    place._listener.timer.setInterval(10)
    drain_until(qapp, lambda: len(place.told) >= 3)


def test_a_place_that_does_not_listen_reads_nothing(qapp, places):
    place = places()
    place._listener.read_again()
    place._listener._tick()
    assert not queue_reads.reading(place) and place.threads == []


def test_a_tick_starts_no_read_while_a_slow_one_runs(qapp, places):
    place = places()
    _held(qapp, place)
    place._listener._tick()
    place._listener._tick()
    place.gate.set()
    queue_reads.wait(qapp, place)
    assert len(place.threads) == 1 and place.told == ["as it was"]


def test_a_read_that_hangs_keeps_no_other_place_waiting(qapp, places):
    """One place's folder is on a drive that is gone. The others are answered, also one
    that starts to listen meanwhile, and go on being read for."""
    hangs, other, opened = places(), places(), places()
    other._listener.start()
    queue_reads.wait(qapp, other)
    _held(qapp, hangs)

    opened._listener.start()
    drain_until(qapp, lambda: opened.told == ["as it was"])
    other.now = "changed"
    queue_reads.read_again(qapp, other)
    assert other.told == ["as it was", "changed"]
    assert queue_reads.reading(hangs) and hangs.told == []


@pytest.mark.parametrize("overtaken", ["as it was", OSError("the drive went away")])
def test_a_read_asked_for_after_a_change_never_answers_with_what_was_before_it(
    qapp, places, overtaken
):
    """Nor does it tell of a failure from before the change."""
    place = places()
    place.now = overtaken
    _held(qapp, place)

    place.now = "changed"
    place._listener.read_again()
    place._listener.read_again()  # two changes: still one more read
    place.gate.set()
    drain_until(qapp, lambda: place.told or place.failures)
    queue_reads.wait(qapp, place)
    assert place.told == ["changed"] and place.failures == []
    assert len(place.threads) == 2


def test_a_read_that_fails_is_told_once_and_logged_once_for_each_reason(
    qapp, places, caplog
):
    place = places()
    error = place.now = OSError("the drive went away")
    said = "could not read the job queue: OSError: the drive went away"

    with caplog.at_level(logging.WARNING, logger=queue_listener.__name__):
        place._listener.start()
        queue_reads.wait(qapp, place)
        assert place.failures == [error] and place.told == []
        queue_reads.read_again(qapp, place)
        assert place.failures == [error, error]
        assert caplog.messages == [said]

        # Good again, then the same failure: that is news.
        place.now = "mended"
        queue_reads.read_again(qapp, place)
        assert place.told == ["mended"]
        place.now = error
        queue_reads.read_again(qapp, place)
        assert caplog.messages == [said, said]


@pytest.mark.parametrize("error", [ValueError("odd"), SystemExit(1), GeneratorExit()])
def test_a_place_reads_again_after_anything_its_read_raised(qapp, places, error):
    """Also what is no ``Exception``, which ``BackgroundCall`` lets out of its thread
    without a word to the place."""
    place = places()
    place.now = error
    place._listener.start()
    queue_reads.wait(qapp, place)
    assert place.failures == [error]
    place.now = "mended"
    queue_reads.read_again(qapp, place)
    assert place.told == ["mended"]


def test_a_place_that_stops_during_a_read_is_told_nothing_until_it_reads_again(
    qapp, places
):
    place = places()
    _held(qapp, place)
    place._listener.stop()
    place.gate.set()
    queue_reads.wait(qapp, place)
    assert place.told == [] and not place._listener.timer.isActive()

    # Stopped and started during one read: what it is told was read since the start.
    _held(qapp, place)
    place._listener.stop()
    place.now = "changed"
    place._listener.start()
    place.gate.set()
    drain_until(qapp, lambda: place.told)
    assert place.told == ["changed"]


def test_a_place_destroyed_during_a_read_is_told_nothing(qapp, places):
    place = places()
    _held(qapp, place)
    listener, timer = place._listener, place._listener.timer
    sip.delete(place)
    assert sip.isdeleted(listener) and sip.isdeleted(timer)
    place.gate.set()
    pump_for(qapp, 100)
    assert place.told == [] and place.failures == [] and len(place.threads) == 1
