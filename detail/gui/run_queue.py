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

**Remove from queue is one flow, for this row and for Active processes**
(:func:`remove_from_queue`): the question, the removal and the refusal. The API answers
which of two things a remove does, and the question says it
(``api.queue.remove_question``): a run whose record the launch created is deleted, and its
page is left (``removed``); a retry's or a resume's entry is dropped and the run's record
put back as it was, and the page stays.

**A page shows its own Cancel, and Stop and keep, once the run has started**
(:meth:`QueueRunRow.hide_until_started`). Until then there is nothing to stop: the way out
of a run that waits is Remove from queue, and two buttons for one thing, one of them
greyed, only asked which. Only the app does this: the API and the command line still cancel
a run that has not started.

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
from collections.abc import Callable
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
from detail.storage import queue_store

_log = logging.getLogger(__name__)

#: How often a shown page reads the queue for its run, in seconds.
QUEUE_POLL_S = 2

#: The title of the box a refusal of the queue is shown in.
REFUSAL_TITLE = "Queue"

#: Why Remove from queue is greyed for a run the queue does not list.
NOT_IN_QUEUE = "This run is not in the queue."
#: Why Pause is greyed for a run the queue does not list.
NOT_PAUSABLE = "Only work in the queue can be paused."
#: Why both buttons are greyed between a click and the scheduler's answer.
ASKING = "Waiting for the queue to answer."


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
    whether Remove from queue still takes it."""
    if entry is None:
        return None
    return entry.id, entry.state, entry.why_not_removed is None


def remove_from_queue(
    parent: QWidget,
    cover: QWidget,
    entry_id: str,
    *,
    removed: Callable[[object], None],
    declined: Callable[[], None],
    refused: Callable[[BaseException], None],
    then: Callable[[], object] | None = None,
) -> None:
    """Ask the question that fits an entry, then take the entry out of the queue.

    The one flow behind **Remove from queue**, on a run's page and under Active
    processes' table. The question is the queue's (what a remove would undo is in its
    file), so it is read off the UI thread before it is shown, and the removal runs off
    it too. The caller greys its buttons before, and gives them back in the three
    answers; none is called once ``parent`` is gone.

    Args:
        parent: What the question belongs to.
        cover: What the wait covers.
        entry_id: The queue entry's id.
        removed: Called with what ``then`` returned once the entry is out.
        declined: Called when the user says no.
        refused: Called with the error when the queue refuses, or cannot be asked.
        then: Run off the UI thread right after the removal.
    """

    def remove() -> object:
        Queue.local().remove(entry_id)  # off-thread: `run_busy` runs this
        return None if then is None else then()

    def confirm(question: object) -> None:
        if not alive(parent):
            return
        answer = QMessageBox.question(parent, "Remove from queue", str(question))
        if answer != QMessageBox.StandardButton.Yes:
            declined()
            return
        run_busy(
            cover,
            remove,
            removed,
            label="Removing from the queue…",
            on_error=refused,
        )

    run_busy(
        cover,
        lambda: api_queue.remove_question(entry_id),
        confirm,
        on_error=refused,
    )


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
        #: The page's own buttons for a run that goes, and those of them hidden here.
        self._once_started: list[QPushButton] = []
        self._hidden: list[QPushButton] = []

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

        The page's own buttons are shown all the same. That nothing had started was what
        the last good reading said, and the run may have started since; the page's cancel
        does not go through the queue, so it must not wait for it.
        """
        if self._gone or self._landed_out_of_date():
            return
        self._unread = True
        self._sync_once_started()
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
                refusal = entry.why_not_removed
                sizing.set_available(self._remove, refusal is None, refusal or "")
                # A removal that stopped half way: only Remove is left, to finish it.
                removing = entry.state == "removing"
                why = queue_store.BEING_REMOVED_TEXT if removing else ""
                sizing.set_available(self._pause, not removing, why)
        self._sync_once_started()

    def hide_until_started(self, button: QPushButton) -> None:
        """Take one of the page's own buttons for a run that goes, each time the page
        builds one: it is hidden while the queue lists the run with nothing started."""
        self._once_started = [b for b in self._once_started if alive(b)] + [button]
        self._sync_once_started()

    def _sync_once_started(self) -> None:
        # Hidden only on a reading that is the queue's now (`_not_read`).
        waits = (
            self._entry is not None
            and not self._unread
            and self._entry.why_not_removed is None
        )
        # Only what was hidden here is shown again: a button the page has not put in its
        # layout yet would open as a window of its own.
        hidden = [button for button in self._hidden if alive(button)]
        for button in self._once_started:
            if not alive(button):
                continue
            if waits and button not in hidden:
                button.hide()
                hidden.append(button)
            elif not waits and button in hidden:
                button.show()
                hidden.remove(button)
        self._hidden = hidden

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
        entry = self._entry
        if entry is None or self._asking:
            return
        experiment_dir, kind, run_id = self._experiment_dir, self._kind, self._run_id

        def record_gone() -> bool:
            """Whether the run's record went with the entry: it does for a run whose
            record the launch created, and not for a retry or a resume."""
            folder = api_queue.run_folder(experiment_dir, kind, run_id)
            return folder is not None and not folder.exists()

        self._set_asking(True)
        remove_from_queue(
            self,
            self._cover(),
            entry.id,
            removed=lambda deleted: self._removed(bool(deleted)),
            declined=self._answered,
            refused=self._refused,
            then=record_gone,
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


#: A run's kind in ``api/active.py::RUN_KINDS`` -> the ``Experiment`` method that gives
#: a handle for a run of that kind while it is still going, and ``None`` once it has
#: ended. One for each kind the job queue lists (``api/queue.py::STEP_KINDS``).
ATTACH_ACTIVE = {
    "run": "attach_active_run",
    "analysis_run": "attach_active_analysis_run",
    "distill": "attach_active_distill_run",
    "dataset": "attach_active_dataset_run",
    "model": "attach_active_model_run",
    "export": "attach_active_export_run",
}


def run_row(page, experiment, kind: str, run_id: str) -> QueueRunRow:
    """The job queue's line for the run a page shows, wired to the page: both run-page scaffolds (``gui/pages.py``) build theirs here."""
    row = QueueRunRow(experiment, kind, run_id)
    row.changed.connect(lambda: _queue_changed(page, experiment, kind, run_id))
    row.removed.connect(lambda: _removed_from_queue(page))
    return row


def _queue_changed(page, experiment, kind: str, run_id: str) -> None:
    """The queue's entry for a page's run started, changed or left: the page reads its
    record again, and streams the run when it is going and nothing streams it yet (a
    run that was queued again from somewhere else while its page was open)."""
    worker = getattr(page, "_worker", None)
    streaming = alive(worker) and worker.isRunning()
    live = None if streaming else getattr(experiment, ATTACH_ACTIVE[kind])(run_id)
    if live is not None:
        page._start_live(live)
    else:
        page._build()


def _removed_from_queue(page) -> None:
    """Remove from queue deleted the record of a page's run: leave for the run's
    index, as the page's own delete does."""
    on_deleted = getattr(page, "_on_deleted", None)
    if on_deleted is not None:
        on_deleted()
    else:
        page._build()
