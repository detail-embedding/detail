"""How a place in the app follows the job queue (``DESIGN_PLAN.md`` §15 *In the app*).

Three places do: Active processes (``gui/active_processes.py``), the queue's line on a
run's page (``gui/run_queue.py``) and the strip under the top buttons (``gui/app.py``).
Each has a :class:`QueueListener` of its own, so a read that hangs (``Queue.find``
resolves the experiment's folder, which can take half a minute on a network drive that
is gone) keeps nothing waiting but its own place.

No other file under ``detail/gui/`` reads the queue on a timer. Guard:
``tests/gui/test_queue_timers.py``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from PyQt6.QtCore import QObject
from PyQt6.QtCore import QTimer

from detail.gui.workers import BackgroundCall

_log = logging.getLogger(__name__)

#: How often a page on screen reads the queue, in seconds (``DESIGN_PLAN.md`` §6 *The
#: listing*).
QUEUE_POLL_S = 2


def _answer(read: Callable[[], object]) -> tuple[object, BaseException | None]:
    """What ``read`` returned, or what it raised, whatever that is: ``BackgroundCall``
    says nothing of an error that is no ``Exception``, and the listener would wait for
    that read for good."""
    try:
        return read(), None
    except BaseException as exc:  # noqa: BLE001 — boundary: told to the place
        return None, exc


class QueueListener(QObject):
    """One place's reading of the queue: now, and again at each tick, while started.

    One read at a time, off the UI thread. It is a child of the place, so it goes with it,
    and a read that lands afterwards is dropped.
    """

    def __init__(
        self,
        owner: QObject,
        read: Callable[[], object],
        *,
        found: Callable[[object], None],
        failed: Callable[[BaseException], None],
        every_s: int = QUEUE_POLL_S,
    ) -> None:
        """``read`` runs off the UI thread; ``found`` is called with what it returned, or
        ``failed`` with what it raised. A failure is logged once for each reason."""
        super().__init__(owner)
        self._read, self._found, self._failed = read, found, failed
        self._running = False
        #: The running read is out of date: it is dropped, and another one started.
        self._again = False
        self._logged: str | None = None
        #: Ticks while started. The place may have more to do at each tick.
        self.timer = QTimer(self)
        self.timer.setInterval(every_s * 1000)
        self.timer.timeout.connect(self._tick)

    def start(self) -> None:
        """Read now, and go on reading."""
        self.timer.start()
        self.read_again()

    def stop(self) -> None:
        """Read no more, and tell nothing of a read that still runs."""
        self.timer.stop()

    def read_again(self) -> None:
        """Something in the queue was just changed: read it as it is from now on. A read
        already running may have been before the change, so its answer is dropped."""
        self._again = self._running
        self._tick()

    def _tick(self) -> None:
        if self._running or not self.timer.isActive():
            return
        self._running = True
        read = self._read
        call = BackgroundCall(lambda: _answer(read), receiver=self)
        call.done.connect(self._landed)
        call.start()

    def _landed(self, answer: tuple[object, BaseException | None]) -> None:
        self._running = False
        if self._again:
            self.read_again()
            return
        if not self.timer.isActive():
            return
        found, error = answer
        reason = None if error is None else f"{type(error).__name__}: {error}"
        if reason not in (None, self._logged):
            _log.warning("could not read the job queue: %s", reason, exc_info=error)
        self._logged = reason
        if error is None:
            self._found(found)
        else:
            self._failed(error)
