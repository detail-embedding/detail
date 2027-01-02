"""What a test asks of the window's reader of the job queue (``gui/queue_reader.py``):
stop its timer, and have it read once more."""

from detail.gui.queue_reader import queue_reader
from tests.gui.conftest import drain_until


def stop_timer(widget) -> None:
    """Stop the timer that reads the queue for ``widget``'s window: from here on the test
    asks for each read itself."""
    queue_reader(widget)._timer.stop()


def reading(widget) -> bool:
    """Whether a read of the queue is running, or has not landed yet."""
    return queue_reader(widget)._running


def wait(qapp, widget) -> None:
    """Wait until the read that runs, if one does, has landed."""
    drain_until(qapp, lambda: not reading(widget))


def read_again(qapp, widget) -> None:
    """One more read of the queue, as the timer starts it, landed."""
    wait(qapp, widget)
    queue_reader(widget)._tick()
    wait(qapp, widget)
