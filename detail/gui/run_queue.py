"""A run's page while the run waits in the job queue (``DESIGN_PLAN.md`` §15 *The job
queue in the API, the CLI and the app*, the table **In the app**; the mechanism is §6
*Managing the queue*).

Every run a user starts joins the queue of this computer, and its page opens while it
still waits. :class:`QueueRunRow` is the queue's line on that page: why the run waits
and where it is in the queue (``waiting for a GPU · number 3 in the queue``), with
**Remove from queue** and **Pause** or **Resume**. It is on every run page, under the
page's heading, and it is hidden while the queue does not list the run, so the page of
a run that is not in the queue is the page it was.

**The row reads; the page renders its run.** The row draws no bar for the wait: the
page's own bar, log and per-recording detail start when the run starts. When the
entry starts, changes or leaves, the row says so (``changed``) and the page reads its
record again.

**Remove from queue is here, not under the queue's table.** It deletes a waiting run's
record and its settings, and a delete lives on the page of what it deletes
(``docs/gui_design.md`` §1.1). The API answers which of two things a remove does, and
the row asks the question that fits (``api.queue.remove_question``): a run whose record
the launch created is deleted, and the page is left (``removed``); a retry's or a
resume's entry is dropped and the run's record put back as it was, and the page stays.

**The page's own cancel button is the row's to grey** (:meth:`QueueRunRow.govern_cancel`).
A run nothing of which has started is taken out with Remove from queue, so its Cancel
button is greyed and says so. Only the app does this: the API and the command line
still cancel a run that has not started.

**Nothing here is read or asked on the UI thread.** The row reads no file when it is
built. While the page that holds it is shown, a timer every :data:`QUEUE_POLL_S`
seconds starts one ``Queue.find`` in a ``BackgroundCall``, unless the last is still
running. Each button's request may wait for the scheduler, so each runs through
``busy.run_busy`` with both buttons greyed until the answer; a refusal is shown in a
box titled ``Queue``, with the refusal's own words.

**A run whose add no scheduler has answered yet** has no place in the queue and no
waiting text (``QueueEntry.position`` is 0). What its page should say is not settled,
so the row stays hidden for it until the scheduler has listed the run.
"""

from __future__ import annotations

import logging
from pathlib import Path

from PyQt6.QtCore import QEvent
from PyQt6.QtCore import QObject
from PyQt6.QtCore import Qt
from PyQt6.QtCore import QTimer
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtGui import QResizeEvent
from PyQt6.QtWidgets import QHBoxLayout
from PyQt6.QtWidgets import QLabel
from PyQt6.QtWidgets import QMessageBox
from PyQt6.QtWidgets import QPushButton
from PyQt6.QtWidgets import QSizePolicy
from PyQt6.QtWidgets import QWidget

from detail.api import queue as api_queue
from detail.api.queue import Queue
from detail.api.queue import QueueEntry
from detail.gui import sizing
from detail.gui.busy import run_busy
from detail.gui.lifetime import alive
from detail.gui.refusals import show_refusal
from detail.gui.workers import BackgroundCall

_log = logging.getLogger(__name__)

#: How often a shown page reads the queue for its run, in seconds.
QUEUE_POLL_S = 2

#: The title of the box a refusal of the queue is shown in.
REFUSAL_TITLE = "Queue"

#: Why Remove from queue is greyed for a run the queue does not list.
NOT_IN_QUEUE = "This run is not in the queue."
#: Why Pause is greyed for a run the queue does not list.
NOT_PAUSABLE = "Only work in the queue can be paused."
#: Why a page's own cancel button is greyed for an entry nothing of which has started
#: (§6 *The checks and their messages*, *Nothing started*).
NOTHING_STARTED = "Nothing has started yet; Remove from queue takes it out."
#: Why both buttons are greyed between a click and the scheduler's answer.
ASKING = "Waiting for the queue to answer."
#: While a request of a window or of Active processes waits for the queue's answer: the
#: busy label, and why the button that sent it is greyed meanwhile.
WAITING_FOR_QUEUE = "Waiting for the queue…"
#: What a window says when it is closed while its request still waits.
STILL_WAITING = (
    "Still waiting for the queue to answer. This window closes when it does."
)

#: A piece in one of these states has not started and was not cancelled: it waits.
_WAITING = "waiting"


def nothing_started(entry: QueueEntry) -> bool:
    """Whether no piece of the entry ever left ``waiting``: what Remove from queue
    takes, and what a page's own cancel button is greyed for."""
    return all(piece.state == _WAITING for step in entry.steps for piece in step.pieces)


def remove_refusal(entry: QueueEntry) -> str | None:
    """Why Remove from queue does not apply to an entry, in the words the scheduler
    refuses it with (§6 *The checks and their messages*: *Started*, *Cancelled
    recording*); ``None`` when it applies."""
    states = {piece.state for step in entry.steps for piece in step.pieces}
    if states <= {_WAITING}:
        return None
    if states <= {_WAITING, "cancelled"}:
        return (
            f"{entry.label} has a cancelled recording, so it cannot be removed. "
            "Cancel the run instead."
        )
    return f"{entry.label} has started, so it cannot be removed. Cancel it instead."


def queue_line(entry: QueueEntry) -> str:
    """The queue's line for an entry: its waiting text, then its place in the queue
    (``waiting for a GPU · number 3 in the queue``). An entry that waits for nothing
    says its place alone, and a paused one says ``paused`` first."""
    waits = entry.waiting_for[1] if entry.waiting_for is not None else None
    if waits is None and entry.paused:
        waits = "paused"
    place = f"number {entry.position} in the queue"
    return place if not waits else f"{waits} · {place}"


def _facts(entry: QueueEntry | None) -> tuple | None:
    """What a page's record follows of an entry: which entry it is, its state, and
    whether anything of it has started."""
    if entry is None:
        return None
    return entry.id, entry.state, nothing_started(entry)


class _Line(QLabel):
    """One line of text that takes the width it is given and never pushes back.

    A waiting text can be long (it can quote an error), and a label that asked for its
    text's width would widen the page under it. So the line is cut where it does not
    fit, with an ellipsis that says so, and then has the whole line as its tooltip.
    """

    def __init__(self) -> None:
        super().__init__("")
        self._whole = ""
        self.setWordWrap(False)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        # Set here too, though the shell makes a page's text selectable when it shows
        # the page: a user quotes this line when they ask what it means.
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

    def line(self) -> str:
        """The whole line, cut or not."""
        return self._whole

    def set_line(self, text: str) -> None:
        self._whole = text
        self._fit()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        shown = self.fontMetrics().elidedText(
            self._whole, Qt.TextElideMode.ElideRight, self.width()
        )
        if shown != self.text():
            self.setText(shown)
        self.setToolTip("" if shown == self._whole else self._whole)


class QueueRunRow(QWidget):
    """The queue's line for one run, while the queue lists it as unfinished."""

    #: The entry started, changed or left: the page reads its record again.
    changed = pyqtSignal()
    #: Remove from queue deleted the never-started record: the page is left.
    removed = pyqtSignal()

    def __init__(self, experiment, kind: str, run_id: str) -> None:
        """``kind`` is the run's kind in ``api/active.py::RUN_KINDS``, as
        ``Queue.find`` takes it."""
        super().__init__()
        self._experiment_dir = Path(experiment.dir)
        self._kind = kind
        self._run_id = run_id
        self._entry: QueueEntry | None = None
        #: Whether a read has landed: the first one tells the page nothing new.
        self._read_once = False
        self._call: BackgroundCall | None = None
        #: Whether ``_call``'s answer is still to land.
        self._awaited = False
        #: A request is with the queue: both buttons are greyed until its answer.
        self._asking = False
        #: A read that started before the last answer is out of date when it lands.
        self._stale = False
        #: Remove from queue deleted the record: nothing more is read.
        self._gone = False
        self._read_error: str | None = None
        #: The last read of the queue failed: ``_entry`` is the last good reading's.
        self._unread = False
        self._watched: QWidget | None = None
        self._cancel: QPushButton | None = None
        self._cancel_was: tuple[bool, str] = (True, "")

        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self._line = _Line()
        row.addWidget(self._line, 1)
        self._remove = QPushButton("Remove from queue")
        self._remove.clicked.connect(self._ask_to_remove)
        row.addWidget(self._remove)
        self._pause = QPushButton("Pause")
        self._pause.clicked.connect(self._pause_or_resume)
        row.addWidget(self._pause)

        self._timer = QTimer(self)
        self._timer.setInterval(QUEUE_POLL_S * 1000)
        self._timer.timeout.connect(self._read)
        self._show_entry()

    # -- the page that holds the row: read while it is shown ----------------- #
    def event(self, event: QEvent) -> bool:
        """Follow the widget this row was put in. The row is hidden while the queue
        does not list its run, so its own show and hide say nothing: the page's do."""
        if event.type() == QEvent.Type.ParentChange:
            self._watch(self.parentWidget())
        return super().event(event)

    def _watch(self, holder: QWidget | None) -> None:
        if self._watched is not None and alive(self._watched):
            self._watched.removeEventFilter(self)
        self._watched = holder
        self._timer.stop()
        if holder is None:
            return
        holder.installEventFilter(self)
        if holder.isVisible():
            self._start_reading()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self._watched:
            if event.type() == QEvent.Type.Show:
                self._start_reading()
            elif event.type() == QEvent.Type.Hide:
                self._timer.stop()
        return super().eventFilter(watched, event)

    def _start_reading(self) -> None:
        if self._gone:
            return
        self._read()
        self._timer.start()

    def _reading(self) -> bool:
        """Whether a read is running whose answer has not landed yet."""
        call = self._call
        return self._awaited and call is not None and alive(call) and call.isRunning()

    def _read(self) -> None:
        """Start one read of the queue for this run, unless the last is still running."""
        if self._gone or self._reading():
            return
        experiment_dir, kind, run_id = self._experiment_dir, self._kind, self._run_id
        call = BackgroundCall(
            lambda: Queue.local().find(experiment_dir, kind, run_id), receiver=self
        )
        call.done.connect(self._found)
        call.failed.connect(self._not_read)
        self._call = call
        self._awaited = True
        self._stale = False
        call.start()

    def _landed_out_of_date(self) -> bool:
        """Note that the awaited read has landed. ``True`` when it started before the
        queue's last answer: it is dropped, and the read that says what holds now is
        started in its place."""
        self._awaited = False
        if not self._stale:
            return False
        self._read()
        return True

    def _found(self, entry: QueueEntry | None) -> None:
        if self._gone or self._landed_out_of_date():
            return
        self._read_error = None
        self._unread = False
        if entry is not None and entry.position == 0:
            entry = None  # no scheduler has listed it yet (the module docstring)
        before, first = self._entry, not self._read_once
        self._read_once = True
        self._entry = entry
        self._show_entry()
        if not first and _facts(before) != _facts(entry):
            self.changed.emit()

    def _not_read(self, error: BaseException) -> None:
        """The queue could not be read for this run: the row stays as it was. Logged
        once for each reason, not once for each read.

        The page's own cancel button is given back all the same. "Nothing has started
        yet" was what the last good reading said, and the run may have started since;
        the page's cancel does not go through the queue, so it must not wait for it.
        """
        if self._gone or self._landed_out_of_date():
            return
        self._unread = True
        self._grey_cancel()
        text = f"{type(error).__name__}: {error}"
        if text != self._read_error:
            self._read_error = text
            _log.warning(
                "could not read the job queue for %s %s: %s",
                self._kind,
                self._run_id,
                text,
            )

    # -- what the row shows --------------------------------------------------- #
    def _show_entry(self) -> None:
        entry = self._entry
        self.setVisible(entry is not None)
        if entry is None:
            self._line.set_line("")
            self._pause.setText("Pause")
            sizing.set_available(self._remove, False, NOT_IN_QUEUE)
            sizing.set_available(self._pause, False, NOT_PAUSABLE)
        else:
            self._line.set_line(queue_line(entry))
            self._pause.setText("Resume" if entry.paused else "Pause")
            if self._asking:
                sizing.set_available(self._remove, False, ASKING)
                sizing.set_available(self._pause, False, ASKING)
            else:
                refusal = remove_refusal(entry)
                sizing.set_available(self._remove, refusal is None, refusal or "")
                sizing.set_available(self._pause, True, "")
        self._grey_cancel()

    def govern_cancel(self, button: QPushButton) -> None:
        """Take the page's own cancel button, each time the page builds one: it is
        greyed, with its reason, while the queue lists the run with nothing started.

        The button's own state and tooltip are kept and given back when that no
        longer holds, so a button its page greyed for a reason of its own stays so.
        """
        self._cancel = button
        self._cancel_was = (button.isEnabled(), button.toolTip())
        self._grey_cancel()

    def _grey_cancel(self) -> None:
        button = self._cancel
        if button is None or not alive(button):
            return
        # Greyed only on a reading that is the queue's now (`_not_read`).
        if (
            self._entry is not None
            and not self._unread
            and nothing_started(self._entry)
        ):
            sizing.set_available(button, False, NOTHING_STARTED)
            return
        enabled, tip = self._cancel_was
        button.setEnabled(enabled)
        button.setToolTip(tip)

    # -- the two buttons: one request each, off the UI thread ---------------- #
    def _cover(self) -> QWidget:
        """What a request's wait covers: the page the row is on."""
        holder = self.parentWidget()
        return holder if holder is not None else self

    def _set_asking(self, asking: bool) -> None:
        self._asking = asking
        self._show_entry()

    def _answered(self) -> None:
        """The queue answered, or refused: give the buttons back and read again."""
        if not alive(self):
            return
        self._set_asking(False)
        if self._reading():
            self._stale = True
        else:
            self._read()

    def _refused(self, error: BaseException) -> None:
        if not alive(self):
            return
        self._answered()
        show_refusal(self, REFUSAL_TITLE, error)

    def _pause_or_resume(self) -> None:
        entry = self._entry
        if entry is None or self._asking:
            return
        entry_id, resume = entry.id, entry.paused

        def ask() -> None:
            queue = Queue.local()  # off-thread: `run_busy` runs this
            if resume:
                queue.resume_entry(entry_id)  # off-thread
            else:
                queue.pause_entry(entry_id)  # off-thread

        self._set_asking(True)
        run_busy(
            self._cover(),
            ask,
            lambda _answer: self._answered(),
            label="Resuming…" if resume else "Pausing…",
            on_error=self._refused,
        )

    def _ask_to_remove(self) -> None:
        """Read the question that fits the entry, off the UI thread, then ask it."""
        entry = self._entry
        if entry is None or self._asking:
            return
        entry_id = entry.id
        self._set_asking(True)
        run_busy(
            self._cover(),
            lambda: api_queue.remove_question(entry_id),
            lambda question: self._confirm_remove(entry_id, str(question)),
            on_error=self._refused,
        )

    def _confirm_remove(self, entry_id: str, question: str) -> None:
        if not alive(self):
            return
        answer = QMessageBox.question(self, "Remove from queue", question)
        if answer != QMessageBox.StandardButton.Yes:
            self._answered()
            return
        experiment_dir, kind, run_id = self._experiment_dir, self._kind, self._run_id

        def remove() -> bool:
            """Remove the entry. Whether the run's record went with it: it does for a
            run whose record the launch created, and not for a retry or a resume."""
            Queue.local().remove(entry_id)  # off-thread: `run_busy` runs this
            folder = api_queue.run_folder(experiment_dir, kind, run_id)
            return folder is not None and not folder.exists()

        run_busy(
            self._cover(),
            remove,
            lambda deleted: self._removed(bool(deleted)),
            label="Removing from the queue…",
            on_error=self._refused,
        )

    def _removed(self, record_deleted: bool) -> None:
        if not alive(self):
            return
        if not record_deleted:
            # A retry's or a resume's entry: the run's record was put back as it was.
            # The next read finds no entry, and says so to the page.
            self._answered()
            return
        self._gone = True
        self._timer.stop()
        self._asking = False
        self._entry = None
        self._show_entry()
        self.removed.emit()
