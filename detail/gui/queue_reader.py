"""The app's one reader of the job queue (``DESIGN_PLAN.md`` §15 *In the app*).

Three places show what the queue is doing: Active processes
(``gui/active_processes.py``), the queue's line on a run's page (``gui/run_queue.py``)
and the strip under the top buttons (``gui/app.py``). Each had its own timer and its own
flags for a read that is slow, that fails, or that is out of date when it lands. Now each
says what it reads and what to do with the answer, and the window's :class:`QueueReader`
does the rest:

- **One read at a time, off the UI thread**: each place's part of it in turn, in one
  ``BackgroundCall``.
- **One timer**, as fast as the most impatient place needs (every :data:`QUEUE_POLL_S`
  seconds while a page that shows the queue is on screen), and stopped while nothing
  listens.
- **A read asked for after a change never answers with what was read before it**
  (:meth:`QueueReader.read_again`): a read that was already running is dropped when it
  lands, and another starts in its place. A place that starts to listen asks the same way.
- **A read that fails is told to the place whose part failed**, once for each read, and
  is logged once for each reason. What to show then is the place's own business.

**One reader for each window**, its child, as the GPUs' reading is
(``gui/compute_target.py::share_gpu_reading``): it goes with the window, and a read that
lands afterwards is dropped.

No other file under ``detail/gui/`` reads the queue on a timer. Guard:
``tests/gui/test_one_queue_reader.py``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from collections.abc import Sequence
from dataclasses import dataclass

from PyQt6.QtCore import QObject
from PyQt6.QtCore import Qt
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QWidget

from detail.gui.lifetime import alive
from detail.gui.workers import BackgroundCall

_log = logging.getLogger(__name__)

#: How often the queue is read while a page that shows it is on screen, in seconds
#: (``DESIGN_PLAN.md`` §6 *The listing*).
QUEUE_POLL_S = 2


@dataclass(frozen=True)
class _Place:
    """One place that listens: what it reads, and who is told."""

    owner: QWidget
    read: Callable[[], object]
    found: Callable[[object], None]
    failed: Callable[[Exception], None]
    every_s: int


def _read_each(places: Sequence[_Place]) -> list[tuple[object, Exception | None]]:
    """Each place's own reading, or its error. Runs off the UI thread."""
    answers: list[tuple[object, Exception | None]] = []
    for place in places:
        try:
            answers.append((place.read(), None))
        except Exception as exc:  # noqa: BLE001 — boundary: told to the place
            answers.append((None, exc))
    return answers


class QueueReader(QObject):
    """One window's reader of the job queue (the module docstring)."""

    def __init__(self, window: QWidget) -> None:
        super().__init__(window)
        self._places: dict[QWidget, _Place] = {}
        self._running = False
        #: The running read is out of date: it is dropped, and another one started.
        self._again = False
        #: The reasons of the last read's failures, which are not logged again.
        self._logged: set[str] = set()
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)

    def listen(
        self,
        owner: QWidget,
        read: Callable[[], object],
        *,
        found: Callable[[object], None],
        failed: Callable[[Exception], None],
        every_s: int = QUEUE_POLL_S,
    ) -> None:
        """Read the queue for ``owner`` now, and from now on until it leaves.

        Args:
            owner: The widget the reading is for. One that is destroyed has left.
            read: Reads what the place needs. Called off the UI thread.
            found: Called with what ``read`` returned.
            failed: Called with what ``read`` raised.
            every_s: The longest the place may wait for the next read, in seconds.
        """
        self._places[owner] = _Place(owner, read, found, failed, every_s)
        self._keep_time()
        self.read_again()

    def leave(self, owner: QWidget) -> None:
        """Read nothing more for ``owner``, and tell it nothing more."""
        self._places.pop(owner, None)
        self._keep_time()

    def read_again(self) -> None:
        """Read the queue as it is from now on: something in it was just changed."""
        if self._running:
            self._again = True
        else:
            self._read_now()

    def _keep_time(self) -> None:
        if not self._places:
            self._timer.stop()
            return
        interval = min(place.every_s for place in self._places.values()) * 1000
        if not self._timer.isActive() or self._timer.interval() != interval:
            self._timer.start(interval)

    def _tick(self) -> None:
        if not self._running:
            self._read_now()

    def _read_now(self) -> None:
        for owner in [owner for owner in self._places if not alive(owner)]:
            self.leave(owner)
        places = list(self._places.values())
        if not places:
            return
        self._running = True
        self._again = False
        call = BackgroundCall(lambda: _read_each(places), receiver=self)
        call.done.connect(lambda answers: self._landed(places, answers))
        call.start()

    def _landed(
        self, places: list[_Place], answers: list[tuple[object, Exception | None]]
    ) -> None:
        self._running = False
        if self._again:
            self._read_now()
            return
        self._log_failures([error for _found, error in answers if error is not None])
        for place, (found, error) in zip(places, answers):
            # One that left while the read ran is told nothing.
            if self._places.get(place.owner) is not place or not alive(place.owner):
                continue
            if error is None:
                place.found(found)
            else:
                place.failed(error)

    def _log_failures(self, errors: list[Exception]) -> None:
        said = {f"{type(error).__name__}: {error}": error for error in errors}
        for text, error in said.items():
            if text not in self._logged:
                _log.warning("could not read the job queue: %s", text, exc_info=error)
        self._logged = set(said)


def queue_reader(widget: QWidget) -> QueueReader:
    """The reader of the window ``widget`` is in."""
    window = widget.window()
    found = window.findChild(
        QueueReader, options=Qt.FindChildOption.FindDirectChildrenOnly
    )
    return found if found is not None else QueueReader(window)
