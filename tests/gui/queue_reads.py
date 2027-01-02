"""What a test asks of a place that follows the job queue (Active processes, the queue's
line on a run's page, the main window), through its ``QueueListener``
(``gui/queue_listener.py``): no ticks by themselves, and one more read."""

from tests.gui.conftest import drain_until


def stop_ticks(place) -> None:
    """The place goes on listening, and from here on the test asks for each read."""
    place._listener.timer.blockSignals(True)


def reading(place) -> bool:
    """Whether a read of the queue is running, or has not landed yet."""
    return place._listener._running


def wait(qapp, place) -> None:
    """Wait until the read that runs, if one does, has landed."""
    drain_until(qapp, lambda: not reading(place))


def read_again(qapp, place) -> None:
    """One more read of the queue, as the timer starts it, landed."""
    wait(qapp, place)
    place._listener._tick()
    wait(qapp, place)
