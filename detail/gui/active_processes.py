"""Active processes — everything going on, across every experiment, in one place.

**The question this answers.** Five detail pages each knew whether the one run they were showing
was still going. Nothing knew whether *anything* was, so finding out whether last night's
detection finished meant remembering which experiment it was in and opening it. The records were
always there; nobody was asking across them.

**Processes, not runs.** A processing run is one family of the things in flight here; an export
(#354) is another, and a tool run will be a third. They are shown as **titled sections of one
page** rather than one flat table, because their columns genuinely differ: a run's useful row is
what it is and how far along, an export's is *where it is going* — a question no run has. One
table would force the lowest common denominator on both, and a `kind` column plus a sort is not
the same as saying what the two things are.

One page rather than a rail or a drill-in: this screen exists to be read at a glance, and
sub-navigation would hide half of what it is for behind a click.

**It routes rather than reports.** A row says what, where, how far along the status is, and since
when — enough to recognise a run and rank it — and opening one hands over to that run's own page,
where the bar, the activity log and the per-recording detail already live. Drawing a second live
bar here would be the second event→render mapping DESIGN_PLAN.md:1351 warns about, and it would
be the one nobody tests.

**Failed runs are listed with the active ones**, deliberately. A run that stopped overnight is
exactly as urgent as one still going, and it is the other thing somebody opening this screen is
looking for. It is also the case that is hardest to find otherwise: an active run at least has a
page you remember launching.

**The scan is off the UI thread**, because it walks every experiment's run records — the shape
this package has a recorded class about, where an O(N) sweep of individually-cheap reads is
nothing locally and seconds over a share. Milliseconds on a local disk is exactly the
number that makes it tempting to do inline.

**The Runs section is the job queue's screen** (``DESIGN_PLAN.md`` §6 *Managing the queue*,
*The listing*; §15 *In the app*). A line above the table says what the queue is doing
(:class:`QueueBar`); the table shows each run's place in the order, why it waits and which
GPU it is on; the buttons under the table move, pause, start, cancel or remove the selected
run. Cancel run and Remove from queue are one button, which reads what applies: a run that has
not started is taken out, and any other is cancelled.

**Two reads, both off the UI thread.** While the page is shown it reads the queue's state
every :data:`QUEUE_POLL_S` seconds (one small file) and writes what changed into the rows
it has, where they are, so the selection, the scroll and the column widths stay. The scan
of every experiment's records runs again only when the queue's entries, their order or
their states differ from what the last scan saw: that is when a run has left the list or a
failed one has joined it. A row's identity is its queue entry, or its kind, experiment and
run id when it is not in the queue, never its place in the list, which every refill moves.

**Every change of the queue is a request another process answers**, within up to ten
seconds, so each goes through ``run_busy`` with the buttons greyed until the answer. What
the queue refuses is shown in a box titled *Queue*, in the queue's own words.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Callable
from dataclasses import dataclass

from PyQt6.QtCore import QTimer
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtGui import QHideEvent
from PyQt6.QtGui import QShowEvent
from PyQt6.QtGui import QStandardItem
from PyQt6.QtWidgets import QAbstractItemView
from PyQt6.QtWidgets import QDialogButtonBox
from PyQt6.QtWidgets import QFormLayout
from PyQt6.QtWidgets import QHBoxLayout
from PyQt6.QtWidgets import QLabel
from PyQt6.QtWidgets import QMessageBox
from PyQt6.QtWidgets import QPushButton
from PyQt6.QtWidgets import QVBoxLayout
from PyQt6.QtWidgets import QWidget

from detail.api import active
from detail.api import queue as api_queue
from detail.api.experiment import Experiment
from detail.api.queue import Queue
from detail.api.queue import QueueEntry
from detail.api.queue import QueueState
from detail.configs.queue import QueueSettings
from detail.core.dataclasses import JobStatus
from detail.gui import run_queue
from detail.gui import unreadable as unreadable_ui
from detail.gui._pydantic_form import field_meta
from detail.gui._pydantic_form import field_widget
from detail.gui.busy import run_busy
from detail.gui.dialog import Dialog
from detail.gui.pages import CANCEL_QUESTIONS
from detail.gui.pages import IndexTable
from detail.gui.pages import _confirm_and_cancel
from detail.gui.pages import _heading
from detail.gui.pages import _instructions
from detail.gui.pages import cancel_question
from detail.gui.refusals import LAUNCH_REFUSALS
from detail.gui.refusals import show_refusal
from detail.gui.sizing import set_available
from detail.gui.status_color import ERROR
from detail.gui.status_color import MUTED
from detail.gui.status_color import set_label_color
from detail.gui.tables import fit_table_height
from detail.gui.tables import give_slack_to
from detail.gui.tables import num_cell
from detail.gui.tables import row_id
from detail.gui.workers import BackgroundCall
from detail.storage import dirscan
from detail.storage import experiment_lock
from detail.storage import queue_store

#: How often the page reads the queue's state while it is shown, in seconds
#: (``DESIGN_PLAN.md`` §6 *The listing*): the one number, also a waiting run's page's
#: (``gui/run_queue.py``, which this module imports and which cannot import this one).
QUEUE_POLL_S = run_queue.QUEUE_POLL_S

#: How long a failed run stays in the Runs table, in days (:func:`_belongs_here`). It stays
#: on its experiment's own page until it is deleted.
FAILED_SHOWN_DAYS = 7

#: A run's row: the columns of ``detail queue list``. An export's differs — see
#: `_EXPORT_COLUMNS` — which is the argument for sections.
_COLUMNS = ["order", "experiment", "what", "run", "status", "GPU", "started"]

#: An export's row carries **to** as well: the folder its files went to. That column is the
#: reason a finished export is listed here at all — the files are outside the experiment, so
#: "where are they" is a question no run id answers, and it is the last question of every export.
_EXPORT_COLUMNS = ["experiment", "exporting", "to", "run", "status", "started"]

#: The kind `api.active.RUN_KINDS` gives an export run. Named once so the split is one constant
#: rather than a string repeated at each of the three places that sort rows into a section.
_EXPORT_KIND = "export"

#: An import's row carries no run id, because an import is not a run — it is a recording being
#: filled in. So the two identifying columns are the recording's **name**, which is what the
#: user called it, and its id, which is what the CLI and every run record speak (§11). There is
#: no "what" column: every row in this section is the same verb.
_IMPORT_COLUMNS = ["experiment", "recording", "id", "status", "started"]

#: The kind `api.active.RUN_KINDS` gives a recording import.
_IMPORT_KIND = "import"

#: The identity of the Imports section's one row that is no import: the open experiment's
#: preview builds. It opens nothing.
_PREVIEW_ROW = "preview builds"

#: The title of the box a refusal of the queue is shown in: the one a waiting run's page
#: uses.
QUEUE_TITLE = run_queue.REFUSAL_TITLE
#: The queue's line above the Runs table.
QUEUE_RUNNING = "Queue running"
QUEUE_PAUSED = "Queue paused"

# --- why a button under the Runs table is greyed (its tooltip) --------------------------- #
#: The buttons and two of these texts are the design text's (§6 *Managing the queue*, *The
#: checks and their messages*); the others are #287's wording.
SELECT_A_RUN = "Select a run in the list first."
NOT_MOVABLE = "Only work in the queue can be moved."
ALREADY_FIRST = "Already first in the queue."
ALREADY_LAST = "Already last in the queue."
NOT_PAUSABLE = "Only work in the queue can be paused."
HAS_ENDED = "This run has ended."
#: A run of a kind ``pages.CANCEL_QUESTIONS`` or ``RUN_KINDS`` names no cancel for. No kind
#: the app lists is one: ``tests/gui/test_active_processes.py`` holds both tables together.
NO_CANCEL = "Detail has no cancel for this kind of run."
#: While a request waits for the queue's answer: the busy label, and why every button of
#: the queue is greyed meanwhile.
WAITING_FOR_QUEUE = "Waiting for the queue…"
#: What Queue settings says when it is closed while its request still waits.
STILL_WAITING = (
    "Still waiting for the queue to answer. This window closes when it does."
)


def not_waiting_for_a_busy_gpu(label: str) -> str:
    """Why Start anyway is greyed: the queue's own refusal of it, word for word."""
    return f"{label} is not waiting for a GPU that another program is using."


def unreadable_text(error: object) -> str:
    """What the queue's line says when the queue file cannot be read. The read's own
    sentence goes between the brackets without its full stop."""
    return f"The queue file could not be read ({str(error).rstrip('.')})."


def preview_text(built: int, total: int) -> str:
    """The Status cell of the preview builds' row."""
    return f"building previews · {built} of {total}"


def _row_key(run: active.ActiveRun):
    """A row's identity: its queue entry's id, or its kind, experiment and run id when
    the queue does not list it. Never its place in the list, which a refill moves."""
    return run.entry_id or _record_key(run)


def _record_key(run: active.ActiveRun) -> tuple:
    """The record a row is about, whether or not the queue lists it."""
    return (run.kind, run.experiment_dir, run.run_id)


def _started(run: active.ActiveRun) -> str:
    """When a run started: blank for one in the queue that has not. A run that is not in
    the queue has only the time it was created."""
    at = run.created_at if run.position is None else run.started_at
    return (at or "").replace("T", " ")[:16]


def _run_cells(run: active.ActiveRun) -> tuple:
    """A run's row. Order is blank for a row that is not in the queue and sorts after
    every place in it; Status is the queue's own text for a row in the queue (why it
    waits, or how far along it is), else the record's status."""
    listed = run.position is not None
    return (
        num_cell(run.position) if listed else num_cell(float("inf"), ""),
        run.experiment_name,
        run.label,
        run.run_id,
        (run.status_text or run.status) if listed else run.status,
        ", ".join(f"{gpu}" for gpu in run.gpus),
        _started(run),
    )


def _export_cells(run: active.ActiveRun) -> tuple:
    return (
        run.experiment_name,
        run.label,
        run.detail,
        run.run_id,
        run.status,
        _started(run),
    )


def _import_cells(run: active.ActiveRun) -> tuple:
    return (run.experiment_name, run.label, run.run_id, run.status, _started(run))


class _Section(QWidget):
    """One titled listing — a heading, a caption, and a table that says when it is empty.

    ``above`` sits between the heading and the caption and ``below`` under the table: the
    Runs section's queue line and its row of buttons.
    """

    #: The selected row changed, or the rows were filled again.
    selection_changed = pyqtSignal()

    def __init__(
        self,
        title: str,
        columns: list[str],
        empty_text: str,
        on_open,
        *,
        cells: Callable[[active.ActiveRun], tuple],
        stretch: int = 0,
        above: QWidget | None = None,
        below: QWidget | None = None,
    ) -> None:
        super().__init__()
        self._on_open = on_open
        #: The runs listed, by their row's identity (:func:`_row_key`), in listing order.
        self._runs: dict = {}
        #: Which column takes the slack — the one whose content genuinely varies in length. For
        #: runs that is the experiment name; for exports it is the destination path, which is
        #: both the longest thing in the row and the thing being read.
        self._stretch = stretch
        #: What a run's row says, column by column. A section says so rather than the page
        #: branching on which section it is building.
        self._cells = cells
        self._title = title

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(_heading(title))
        if above is not None:
            layout.addWidget(above)
        self._caption = _instructions("Reading every experiment…")
        layout.addWidget(self._caption)
        self._table = IndexTable(columns, empty_text=empty_text, navigable=True)
        # `view.doubleClicked` + `row_id`, not `index.row()`: every table sorts now, so a row's
        # position stops meaning what it meant the moment someone clicks a header.
        self._table.view.doubleClicked.connect(lambda idx: self._open(row_id(idx)))
        self._table.view.selectionModel().selectionChanged.connect(
            lambda *_changed: self.selection_changed.emit()
        )
        self._columns = columns
        self._size_columns()
        layout.addWidget(self._table)
        if below is not None:
            layout.addWidget(below)
        # Hidden until the scan lands. `IndexTable` swaps in its notice at zero rows, and zero
        # rows before the read is not a claim about the workspace — it is a claim about the
        # clock. Rendered, the page said "Reading every experiment…" and "(nothing is running)"
        # one line apart: the recorded empty-state class, invisible on a local disk and the
        # first thing you see on a share, where the caption alone is the weaker of the two
        # messages on screen.
        self._table.hide()

    @property
    def view(self):
        """The section's table view."""
        return self._table.view

    def _size_columns(self) -> None:
        """Give `self._stretch` the slack; every column stays user-resizable.

        `_table` gives the slack to the last data column, which here is a fixed-width timestamp —
        so the widest thing on screen would be the one whose content never varies, while the
        experiment names that actually differ in length get truncated.

        **This used to set every other column to `ResizeToContents` and this one to `Stretch`**,
        which locked every column: `ResizeToContents` refuses a drag, and so does `Stretch`, which
        also made a column to its right grow leftward when dragged. `tables.give_slack_to` keeps
        them all `Interactive`, and `IndexTable.set_rows` re-fits it after every fill.
        """
        give_slack_to(self._table.view, self._stretch)

    def runs(self) -> list[active.ActiveRun]:
        """The runs listed, in listing order."""
        return list(self._runs.values())

    def selected(self) -> active.ActiveRun | None:
        """The run of the selected row; ``None`` with no row selected, and for a row
        that is no run."""
        chosen = self._table.view.selectionModel().selectedRows()
        return self._runs.get(row_id(chosen[0])) if chosen else None

    def select(self, run: active.ActiveRun) -> bool:
        """Select the row of the record ``run`` is about; ``False`` when it is not listed."""
        model = self._table.view.model()
        wanted = _record_key(run)
        for r in range(model.rowCount()):
            listed = self._runs.get(row_id(model.index(r, 0)))
            if listed is not None and _record_key(listed) == wanted:
                self._table.view.selectRow(r)
                return True
        return False

    def set_runs(
        self, runs, summary: str, *, extra: tuple[object, tuple] | None = None
    ) -> None:
        """Show ``runs``, and after them ``extra``: the identity and the cells of one row
        that is no run and opens nothing.

        **The selection and the scroll survive the refill.** A row is found again by the
        record it is about, so a selected run stays selected when it changes place, and
        when it joins or leaves the queue.
        """
        view = self._table.view
        kept = self.selected()
        scrolled = view.verticalScrollBar().value()
        runs = list(runs)
        ids = [_row_key(run) for run in runs]
        self._runs = dict(zip(ids, runs))
        self._table.show()  # the read has happened, so an empty table now means something
        rows = [self._cells(run) for run in runs]
        if extra is not None:
            ids.append(extra[0])
            rows.append(extra[1])
        self._table.set_rows(rows, ids=ids)
        if extra is not None:
            self._open_nothing(extra[0])
        # And then re-derive the height, because `set_rows` already derived one — against the
        # *natural* column widths `resizeColumnsToContents` had just set, which for a destination
        # path are wider than the view. `fit_table_height` reserves a horizontal scrollbar when
        # the columns overrun, `set_rows` then re-fits the slack column back inside the view, and
        # the bar never appears: 18px of empty grid under the last row of the exports table,
        # visible only in a render. Whoever changes the columns after the fill owns the height.
        fit_table_height(view)
        # The hint goes with the rows: inviting a double-click on a table with none is the
        # empty-state class this page's own notice exists to avoid.
        hint = " — double-click a row to open it" if runs else ""
        self._caption.setText(summary + hint if summary else "")
        self._caption.setVisible(bool(summary))
        if kept is not None and self.select(kept):
            view.verticalScrollBar().setValue(scrolled)
        self.selection_changed.emit()

    def update_runs(self, runs) -> None:
        """Write each of ``runs`` into the row it already has, where it is.

        Each is a listed run with some of its cells changed (the queue's columns, read
        again). Nothing is removed or added: that is :meth:`set_runs`.
        """
        for run in runs:
            key = _row_key(run)
            if key in self._runs and self._table.update_row(key, self._cells(run)):
                self._runs[key] = run

    def _open_nothing(self, key) -> None:
        """Take the cue that a row opens something off the row stamped ``key``."""
        model = self._table.view.model()
        for r in range(model.rowCount()):
            if row_id(model.index(r, 0)) == key:
                model.setItem(r, len(self._columns), QStandardItem(""))

    def set_failed(self, entry: dirscan.UnreadableEntry) -> None:
        """Say the read failed where *Reading every experiment…* was, never leave it up (#157).

        The table stays hidden: nothing was read, so its empty notice would claim that nothing
        is running.
        """
        self._runs = {}
        self._caption.show()
        self._caption.setText(
            unreadable_ui.table_notice(f"The {self._title.lower()}", entry)
        )
        self.selection_changed.emit()

    def _open(self, key) -> None:
        run = self._runs.get(key)
        if self._on_open is not None and run is not None:
            self._on_open(run)


class QueueBar(QWidget):
    """The queue's line above the Runs table: what the queue is doing, and its buttons.

    The line says ``Queue running`` or ``Queue paused`` and nothing else: how many runs
    there are, and which were cut off, the table shows. Then **Pause queue** or **Resume
    queue**, **Resume cut-off runs** while a restart has paused runs, and **Queue
    settings…**.
    Under the line, in a muted colour, the *Queue put back* text while it applies.

    It reads nothing and sends nothing: the page gives it each reading
    (:meth:`set_state`, :meth:`set_unreadable`) and acts on its buttons. It is hidden
    until the first reading, so it never says something of a queue nobody has read.
    """

    def __init__(self) -> None:
        super().__init__()
        #: Why the buttons are greyed, when the queue file cannot be read.
        self._unreadable: str | None = None
        self._busy = False

        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self._headline = QLabel("")
        self._headline.setWordWrap(True)
        self._plain = self._headline.palette()
        row.addWidget(self._headline, 1)
        self.pause = QPushButton("Pause queue")
        self.resume_cut_off = QPushButton("Resume cut-off runs")
        self.settings = QPushButton("Queue settings…")
        for button in (self.pause, self.resume_cut_off, self.settings):
            row.addWidget(button)
        column.addLayout(row)
        self._notice = QLabel("")
        self._notice.setWordWrap(True)
        set_label_color(self._notice, MUTED)
        column.addWidget(self._notice)
        self.resume_cut_off.hide()
        self._notice.hide()
        self.hide()

    def headline(self) -> str:
        """The line as shown."""
        return self._headline.text()

    def notice(self) -> str:
        """The text under the line; ``""`` when there is none."""
        return "" if self._notice.isHidden() else self._notice.text()

    def set_state(self, state: QueueState, rebuilt_notice: str | None) -> None:
        """Show one reading of the queue, and the *Queue put back* text when there is
        one (what ``Queue.rebuilt_notice`` returns)."""
        self._unreadable = None
        self._headline.setPalette(self._plain)
        paused = state.paused_reason is not None
        self._headline.setText(QUEUE_PAUSED if paused else QUEUE_RUNNING)
        self.pause.setText("Resume queue" if paused else "Pause queue")
        self.resume_cut_off.setVisible(state.cut_off > 0)
        self._notice.setText(rebuilt_notice or "")
        self._notice.setVisible(bool(rebuilt_notice))
        self._sync()
        self.show()

    def set_unreadable(self, error: object) -> None:
        """The queue file could not be read: say so in the line, and grey its buttons
        with that sentence as their reason."""
        self._unreadable = unreadable_text(error)
        set_label_color(self._headline, ERROR)
        self._headline.setText(self._unreadable)
        self.resume_cut_off.hide()
        self._notice.hide()
        self._sync()
        self.show()

    def set_busy(self, busy: bool) -> None:
        """Grey the buttons while a request waits for the queue's answer."""
        self._busy = busy
        self._sync()

    def _sync(self) -> None:
        reason = self._unreadable or (WAITING_FOR_QUEUE if self._busy else "")
        for button in (self.pause, self.resume_cut_off, self.settings):
            set_available(button, not reason, reason)


class QueueSettingsDialog(Dialog):
    """The queue's one setting: how many runs that need no GPU may run at once.

    One row, built from ``configs.queue.QueueSettings.cpu_slots``: its label, its bounds
    and its help are the model's, and none is written here. It opens on the queue's
    current number. OK sends it (``Queue.set_cpu_slots``) off the UI thread and the
    window closes on the queue's answer; a refusal is shown and leaves it open.
    """

    def __init__(self, cpu_slots: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Queue settings")
        meta = field_meta(QueueSettings, "cpu_slots")
        self._slots = field_widget(QueueSettings, "cpu_slots")
        self._slots.setValue(cpu_slots)
        label = QLabel(f"{meta['label']}:")
        label.setToolTip(meta["help"])
        form = QFormLayout()
        form.addRow(label, self._slots)
        self.body().addLayout(form)
        self._status = QLabel("")
        self._status.setWordWrap(True)
        set_label_color(self._status, MUTED)
        self._status.hide()
        self.body().addWidget(self._status)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._send)
        buttons.rejected.connect(self.reject)
        self._ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.set_buttons(buttons)

    def cpu_slots(self) -> int:
        """The number in the box."""
        return int(self._slots.value())

    def _send(self) -> None:
        slots = self.cpu_slots()
        set_available(self._ok, False, WAITING_FOR_QUEUE)
        worker = run_busy(
            self,
            lambda: Queue.local().set_cpu_slots(slots),
            self._sent,
            label=WAITING_FOR_QUEUE,
            on_error=self._refused,
        )
        # The request cannot be taken back once it is sent: a close waits for its answer,
        # so the window never closes as cancelled on a setting that was changed.
        self.hold_open_while(worker, self._still_waiting)

    def _sent(self, _answer: object) -> None:
        self.let_go()
        self.accept()

    def _refused(self, exc: BaseException) -> None:
        self.let_go()
        set_available(self._ok, True, "")
        self._status.hide()
        show_refusal(self, QUEUE_TITLE, exc)

    def _still_waiting(self) -> None:
        self._status.setText(STILL_WAITING)
        self._status.show()


@dataclass(frozen=True)
class RowButtons:
    """What the buttons under the Runs table offer for one selected row.

    Each of the five is ``""`` when the button applies, else why it is greyed (its
    tooltip). ``resumes`` is whether the one Pause / Resume button reads **Resume**, and
    ``removes`` whether the last one reads **Remove from queue** and not **Cancel run**:
    a run nothing of which has started is taken out, and any other is cancelled.
    """

    move_up: str
    move_down: str
    pause: str
    start_anyway: str
    cancel: str
    resumes: bool = False
    removes: bool = False


def _cancel_reason(run: active.ActiveRun, entry: QueueEntry | None) -> str:
    cancels = {spec.kind for spec in active.RUN_KINDS}
    if run.kind not in CANCEL_QUESTIONS or run.kind not in cancels:
        return NO_CANCEL
    if entry is not None:
        return ""
    return "" if run.is_active else HAS_ENDED


def row_buttons(
    run: active.ActiveRun | None, entry: QueueEntry | None, queued: int
) -> RowButtons:
    """What the buttons under the Runs table offer for the selected row.

    Args:
        run: The selected row's run, or ``None`` with no row selected.
        entry: Its queue entry in the last reading of the queue, or ``None`` when the
            queue does not list it.
        queued: How many entries that reading holds.

    Returns:
        Each button's state. Start anyway goes by the code of the entry's
        ``waiting_for``, never by its sentence.
    """
    if run is None:
        return RowButtons(*([SELECT_A_RUN] * 5))
    if entry is not None and entry.state == "removing":
        # A removal that stopped half way: removing it again finishes it.
        return RowButtons(*([queue_store.BEING_REMOVED_TEXT] * 4), "", removes=True)
    label = run.label if entry is None else entry.label
    busy_gpu = entry is not None and (entry.waiting_for or ("", ""))[0] == "gpu_other"
    start_anyway = "" if busy_gpu else not_waiting_for_a_busy_gpu(label)
    cancel = _cancel_reason(run, entry)
    if entry is None:
        return RowButtons(NOT_MOVABLE, NOT_MOVABLE, NOT_PAUSABLE, start_anyway, cancel)
    return RowButtons(
        move_up=ALREADY_FIRST if entry.position <= 1 else "",
        move_down=ALREADY_LAST if entry.position >= queued else "",
        pause="",
        start_anyway=start_anyway,
        cancel=cancel,
        resumes=entry.paused,
        removes=entry.why_not_removed is None,
    )


def _signature(state: QueueState) -> tuple:
    """What of a reading of the queue decides which records are listed: its entries, in
    order, each with its state."""
    return tuple((entry.id, entry.state) for entry in state.entries)


def _read_the_queue() -> tuple[QueueState, str | None]:
    """One reading of the queue for the page, off the UI thread: its state, and the
    *Queue put back* text while it applies."""
    queue = Queue.local()  # off-thread
    return queue.state(), queue.rebuilt_notice()  # off-thread


def _scan() -> tuple[object, list[active.ActiveRun]]:
    """The record scan, off the UI thread: what the queue held just before it, and every
    run listed. A queue that cannot be read costs the first, never the listing."""
    try:
        seen: object = _signature(Queue.local().state())  # off-thread
    except (OSError, ValueError, experiment_lock.ComputerIdError):
        seen = None
    return seen, [run for run in active.list_active() if _belongs_here(run)]


def _belongs_here(run: active.ActiveRun) -> bool:
    """Whether a run is listed on this page, or only on its experiment's own. Off the UI
    thread: it looks at the folder of a failed run.

    ``list_active`` keeps every run that failed or was cancelled until it is deleted, so
    the queue's table filled up with them. A run the user cancelled is not news to them.
    One that failed is, for :data:`FAILED_SHOWN_DAYS`: counted from the last change in its
    folder, since a record does not say when it ended and an old run that was tried again
    may have failed last night.
    """
    if run.kind in (_EXPORT_KIND, _IMPORT_KIND) or run.entry_id is not None:
        return True
    if run.status == JobStatus.CANCELLED.value:
        return False
    if not run.is_failed:
        return True
    folder = api_queue.run_folder(run.experiment_dir, run.kind, run.run_id)
    try:
        changed = folder.stat().st_mtime if folder is not None else time.time()
    except OSError:
        return True  # it cannot be told how old it is, and it did fail
    return time.time() - changed < FAILED_SHOWN_DAYS * 24 * 3600


def _resume_cut_off_runs() -> None:
    """Resume each run a restart cut off, in queue order, off the UI thread. A pause the
    user made is left as it is: no ``resume_queue`` is sent."""
    queue = Queue.local()  # off-thread
    for entry in queue.state().entries:  # off-thread
        if entry.paused and entry.paused_reason == "restart":
            queue.resume_entry(entry.id)  # off-thread


def _cancel_outside_the_queue(run: active.ActiveRun) -> None:
    """Cancel a run the queue does not list, off the UI thread: the cancel its kind
    names in ``api.active.RUN_KINDS``, in the run's experiment.

    The experiment is opened for it and let go of afterwards when this process did not
    have it before, as ``Queue.cancel`` does for an entry's: the app goes on holding only
    the experiment it has open. An experiment the user opened while the cancel ran is
    theirs by then, and is kept (``experiment_lock.release_unless_asked_again``).
    """
    cancels = {spec.kind: spec.cancel for spec in active.RUN_KINDS}
    had_it = experiment_lock.held_here(run.experiment_dir)
    experiment = Experiment.open(run.experiment_dir)
    try:
        getattr(experiment, cancels[run.kind])(run.run_id)
    finally:
        if not had_it:
            experiment_lock.release_unless_asked_again(experiment.dir)


#: Not yet read: no reading of the queue has landed, or no scan has.
_UNREAD = object()


class ActiveProcessesPage(QWidget):
    """The listing. ``on_open(run)`` receives the :class:`~detail.api.active.ActiveRun` picked.

    ``preview_counts`` is the shell's: called with nothing, it returns the open
    experiment's name with the recordings its preview builds have built and their total
    (``PreviewQueue.counts``), or ``None`` while nothing builds. The page reads no file
    for that row.
    """

    def __init__(
        self,
        on_open=None,
        preview_counts: Callable[[], tuple[str, int, int] | None] | None = None,
    ) -> None:
        super().__init__()
        #: The empty-state guard settles on this rather than asserting mid-flight
        #: (`docs/gui_design.md`): until the scan lands, a table with no rows is not a claim
        #: that there is nothing to show.
        self._reading = True
        self._preview_counts = preview_counts
        #: The last reading of the queue; ``None`` before the first and when the queue
        #: file could not be read.
        self._state: QueueState | None = None
        self._entries: dict[str, QueueEntry] = {}
        #: What the last reading of the queue held (:func:`_signature`), and what the
        #: queue held when the rows on screen were scanned: they differ when a run has
        #: joined or left the list, and the scan runs again.
        self._signature: object = _UNREAD
        self._scanned: object = _UNREAD
        self._scanning = False
        self._scan_again = False
        self._reading_queue = False
        self._read_again = False
        #: A request waits for the queue's answer: every button of the queue is greyed.
        self._busy = False
        #: Parked here by `pages._confirm_and_cancel` once its question is answered Yes.
        self._cancel_worker = None
        #: The import rows of the last scan, and the preview builds last shown with them.
        self._imports_listed: list[active.ActiveRun] = []
        self._previews_shown: tuple[str, int, int] | None = None

        layout = QVBoxLayout(self)
        self._bar = QueueBar()
        self._bar.pause.clicked.connect(lambda: self._pause_or_resume_queue())
        self._bar.resume_cut_off.clicked.connect(
            lambda: self._ask(_resume_cut_off_runs)
        )
        self._bar.settings.clicked.connect(lambda: self._open_settings())
        self._runs = _Section(
            "Runs",
            _COLUMNS,
            "(nothing is running — a run you start from any experiment appears here, "
            "and so does one that failed while you were away)",
            on_open,
            cells=_run_cells,
            # The experiment's name takes the slack: the cell whose length varies most.
            stretch=_COLUMNS.index("experiment"),
            above=self._bar,
            below=self._button_row(),
        )
        # The buttons act on one row.
        self._runs.view.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self._runs.selection_changed.connect(self._sync_buttons)
        layout.addWidget(self._runs)
        self._exports = _Section(
            "Exports",
            _EXPORT_COLUMNS,
            "(no exports yet — one you start with Export… on any screen appears here)",
            on_open,
            cells=_export_cells,
            # The destination takes the slack: it is the longest cell and the one being read.
            stretch=_EXPORT_COLUMNS.index("to"),
        )
        layout.addWidget(self._exports)
        self._imports = _Section(
            "Imports",
            _IMPORT_COLUMNS,
            "(no imports yet — video you add to an experiment with Add recordings appears "
            "here, and your recent imports stay listed once they finish)",
            on_open,
            cells=_import_cells,
            # The recording's name takes the slack: it is what the row is *about*, and the one
            # cell whose length genuinely varies once every row names the same verb.
            stretch=_IMPORT_COLUMNS.index("recording"),
        )
        layout.addWidget(self._imports)
        layout.addStretch()
        self._timer = QTimer(self)
        self._timer.setInterval(QUEUE_POLL_S * 1000)
        self._timer.timeout.connect(self._tick)
        self._sync_buttons()
        self.refresh()

    def _button_row(self) -> QWidget:
        """The buttons under the Runs table. They act on the selected row."""
        row = QWidget()
        line = QHBoxLayout(row)
        line.setContentsMargins(0, 0, 0, 0)
        self._move_up = QPushButton("Move up")
        self._move_down = QPushButton("Move down")
        self._pause = QPushButton("Pause")
        self._start_anyway = QPushButton("Start anyway")
        self._cancel = QPushButton("Cancel run")
        self._move_up.clicked.connect(lambda: self._move(-1))
        self._move_down.clicked.connect(lambda: self._move(1))
        self._pause.clicked.connect(lambda: self._pause_or_resume_run())
        self._start_anyway.clicked.connect(lambda: self._read_start_anyway_offer())
        self._cancel.clicked.connect(lambda: self._cancel_or_remove())
        for button in self._row_buttons():
            line.addWidget(button)
        line.addStretch(1)
        return row

    def _row_buttons(self) -> tuple[QPushButton, ...]:
        return (
            self._move_up,
            self._move_down,
            self._pause,
            self._start_anyway,
            self._cancel,
        )

    # -- reading ----------------------------------------------------------------------- #
    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802 — Qt's name
        """Read the queue now and every :data:`QUEUE_POLL_S` seconds while shown."""
        super().showEvent(event)
        self._timer.start()
        self._tick()

    def hideEvent(self, event: QHideEvent) -> None:  # noqa: N802 — Qt's name
        """Hidden: nothing is read for a screen nobody sees."""
        super().hideEvent(event)
        self._timer.stop()

    def _tick(self) -> None:
        self._read_queue(after_this_one=False)
        self._sync_previews()

    def _read_queue(self, *, after_this_one: bool = True) -> None:
        """Read the queue's state, off the UI thread, unless the last read still runs.

        ``after_this_one`` is what happens then: a read asked for because something was
        just changed runs once the one in flight lands, since that one may have read the
        queue before the change; the timer's read is skipped, and the next tick reads.
        """
        if self._reading_queue:
            self._read_again = self._read_again or after_this_one
            return
        self._reading_queue = True
        self._read_again = False
        call = BackgroundCall(_read_the_queue, receiver=self)
        call.done.connect(self._queue_read)
        call.failed.connect(self._queue_unreadable)
        call.start()

    def _queue_read(self, read: tuple[QueueState, str | None]) -> None:
        """A reading landed: the line, the queue's cells of the rows it lists, the
        buttons; and the record scan again when the list itself has changed."""
        state, rebuilt_notice = read
        self._state = state
        self._entries = {entry.id: entry for entry in state.entries}
        self._signature = _signature(state)
        self._bar.set_state(state, rebuilt_notice)
        self._runs.update_runs(self._changed_by_the_queue(self._runs.runs()))
        self._sync_buttons()
        self._after_a_read()

    def _queue_unreadable(self, exc: BaseException) -> None:
        """The queue file could not be read: the line says so and its buttons are
        greyed. The rows stay, without the queue's say on them."""
        self._state = None
        self._entries = {}
        self._signature = None
        self._bar.set_unreadable(exc)
        self._sync_buttons()
        self._after_a_read()

    def _after_a_read(self) -> None:
        self._reading_queue = False
        if not self._scanning and self._scanned not in (_UNREAD, self._signature):
            self.refresh()
        if self._read_again:
            self._read_queue()

    def _changed_by_the_queue(self, runs) -> list[active.ActiveRun]:
        """Those of ``runs`` whose entry, in the last reading, says something else of
        them than their row does: each with its place, GPUs, status text and
        start as read."""
        changed = []
        for run in runs:
            entry = self._entries.get(run.entry_id)
            if entry is None:
                continue
            started = entry.started_at or ""
            now = (entry.position, entry.gpus, entry.status_text, started)
            if now != (run.position, run.gpus, run.status_text, run.started_at):
                changed.append(
                    dataclasses.replace(
                        run,
                        position=entry.position,
                        gpus=entry.gpus,
                        status_text=entry.status_text,
                        started_at=started,
                    )
                )
        return changed

    def refresh(self) -> None:
        """Re-scan, off the UI thread.

        The caption says *reading* until the scan lands rather than showing an empty table: a
        table with no rows is a claim about the workspace, and making it before the data is read
        tells someone with four running jobs that they have none — the recorded empty-state class,
        which is invisible on a local disk and the first thing you see on a share.

        One scan at a time: asked for while one runs, it runs once more when that one lands.
        """
        if self._scanning:
            self._scan_again = True
            return
        self._scanning = True
        self._scan_again = False
        call = BackgroundCall(_scan, receiver=self)
        call.done.connect(self._scan_landed)
        call.failed.connect(self._failed)
        call.start()

    def _scan_landed(self, found: tuple[object, list[active.ActiveRun]]) -> None:
        self._scanning = False
        self._scanned, runs = found
        self._show(runs)
        if self._scan_again:
            self.refresh()

    def _failed(self, exc: BaseException) -> None:
        """Every section says the scan failed, and why (#157).

        `list_active` already reads each experiment on its own (`api.active._safe`), so what
        reaches here is the listing itself failing; with no handler it said *Reading every
        experiment…* for good, and logged nothing.
        """
        self._scanning = False
        self._reading = False
        self._imports_listed = []
        entry = dirscan.unreadable_entry("runs", "", "", exc)
        for section in (self._runs, self._exports, self._imports):
            section.set_failed(entry)

    def _show(self, runs) -> None:
        rows = list(runs)
        self._reading = False
        exports = [r for r in rows if r.kind == _EXPORT_KIND]
        self._exports.set_runs(exports, _summary(exports))
        self._imports_listed = [r for r in rows if r.kind == _IMPORT_KIND]
        self._show_imports()
        # Runs take the **remainder**, not a list of kinds. A family added to `RUN_KINDS` and
        # forgotten here then lands in Runs under the generic columns — visible and imprecise,
        # which someone will report — rather than in no section at all, which is a row that
        # exists in the API and appears on no screen and which nothing would fail over.
        others = [r for r in rows if r.kind not in (_EXPORT_KIND, _IMPORT_KIND)]
        # No caption: the queue's line is above, and the rest is what the table shows.
        self._runs.set_runs(others, "")

    # -- the preview builds' row ------------------------------------------------------- #
    def _previews(self) -> tuple[str, int, int] | None:
        return None if self._preview_counts is None else self._preview_counts()

    def _sync_previews(self) -> None:
        """Show the preview builds as they stand now, once the imports have been read."""
        if not self._reading and self._previews() != self._previews_shown:
            self._show_imports()

    def _show_imports(self) -> None:
        """The imports, and after them one row for the open experiment's preview builds
        while it builds any. That row opens nothing and is counted in no bucket of the
        caption: it is no import."""
        found = self._previews_shown = self._previews()
        extra = None
        if found is not None:
            name, built, total = found
            extra = (_PREVIEW_ROW, (name, "", "", preview_text(built, total), ""))
        self._imports.set_runs(
            self._imports_listed, _summary(self._imports_listed), extra=extra
        )

    # -- the buttons under the Runs table ---------------------------------------------- #
    def _selected(self) -> tuple[active.ActiveRun | None, QueueEntry | None]:
        """The selected run, and its entry in the last reading of the queue."""
        run = self._runs.selected()
        return run, (None if run is None else self._entries.get(run.entry_id))

    def _sync_buttons(self) -> None:
        run, entry = self._selected()
        state = row_buttons(run, entry, len(self._entries))
        self._pause.setText("Resume" if state.resumes else "Pause")
        self._cancel.setText("Remove from queue" if state.removes else "Cancel run")
        reasons = (
            state.move_up,
            state.move_down,
            state.pause,
            state.start_anyway,
            state.cancel,
        )
        for button, reason in zip(self._row_buttons(), reasons):
            if self._busy:
                reason = WAITING_FOR_QUEUE
            set_available(button, not reason, reason)

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self._bar.set_busy(busy)
        self._sync_buttons()

    def _ask(self, request: Callable[[], object]) -> None:
        """Send one request to the queue off the UI thread, every button of the queue
        greyed until its answer. Then the queue is read again, or the refusal shown."""
        self._set_busy(True)
        run_busy(
            self._runs,
            request,
            lambda _answer: self._answered(),
            label=WAITING_FOR_QUEUE,
            on_error=self._refused,
        )

    def _answered(self) -> None:
        self._set_busy(False)
        self._read_queue()

    def _refused(self, exc: BaseException) -> None:
        """What the queue refused, in a box titled *Queue*, with its message alone."""
        self._set_busy(False)
        show_refusal(self, QUEUE_TITLE, exc)
        self._read_queue()

    def _pause_or_resume_queue(self) -> None:
        state = self._state
        if state is None:
            return
        if state.paused_reason is not None:
            self._ask(lambda: Queue.local().resume())
        else:
            self._ask(lambda: Queue.local().pause())

    def _open_settings(self) -> None:
        state = self._state
        if state is None:
            return
        if QueueSettingsDialog(state.cpu_slots, self).exec():
            self._read_queue()

    def _move(self, by: int) -> None:
        _run, entry = self._selected()
        if entry is not None:
            self._ask(lambda: Queue.local().move(entry.id, by=by))

    def _pause_or_resume_run(self) -> None:
        _run, entry = self._selected()
        if entry is None:
            return
        if entry.paused:
            self._ask(lambda: Queue.local().resume_entry(entry.id))
        else:
            self._ask(lambda: Queue.local().pause_entry(entry.id))

    def _read_start_anyway_offer(self) -> None:
        """Start anyway asks first, and the queue has the question: it is read off the UI
        thread before it is shown. When the run no longer waits for a GPU that another
        program is using, the queue's refusal is shown in its place."""
        _run, entry = self._selected()
        if entry is None:
            return
        self._set_busy(True)
        run_busy(
            self._runs,
            lambda: api_queue.start_anyway_offer(entry.id),
            self._confirm_start_anyway,
            label=WAITING_FOR_QUEUE,
            on_error=self._refused,
        )

    def _confirm_start_anyway(self, offer: api_queue.StartAnywayOffer) -> None:
        self._set_busy(False)
        answer = QMessageBox.question(self, "Start anyway", offer.question)
        if answer == QMessageBox.StandardButton.Yes:
            # On the GPU the question named, whatever the queue would pick by now.
            self._ask(
                lambda: Queue.local().start_anyway(offer.entry_id, offer.gpu_index)
            )

    def _cancel_or_remove(self) -> None:
        run, entry = self._selected()
        if row_buttons(run, entry, len(self._entries)).removes:
            self._read_remove_question(entry)
        else:
            self._cancel_run()

    def _read_remove_question(self, entry: QueueEntry) -> None:
        """Remove from queue asks first. What it would undo is in the queue's file, so the
        question is read off the UI thread before it is shown."""
        self._set_busy(True)
        run_busy(
            self._runs,
            lambda: api_queue.remove_question(entry.id),
            lambda question: self._confirm_remove(entry.id, str(question)),
            label=WAITING_FOR_QUEUE,
            on_error=self._refused,
        )

    def _confirm_remove(self, entry_id: str, question: str) -> None:
        self._set_busy(False)
        answer = QMessageBox.question(self, "Remove from queue", question)
        if answer == QMessageBox.StandardButton.Yes:
            self._ask(lambda: Queue.local().remove(entry_id))

    def _cancel_run(self) -> None:
        """Cancel the selected run, after the question its own page asks: through the
        queue for a run it lists, else by the cancel its kind names."""
        run, entry = self._selected()
        if run is None or _cancel_reason(run, entry):
            return
        refused: list[BaseException] = []

        def cancel() -> None:
            try:
                if entry is not None:
                    Queue.local().cancel(entry.id)  # off-thread
                else:
                    _cancel_outside_the_queue(run)
            except (*LAUNCH_REFUSALS, OSError) as exc:
                refused.append(exc)

        def done() -> None:
            self._set_busy(False)
            if refused:
                show_refusal(self, QUEUE_TITLE, refused[0])
            self.refresh()
            self._read_queue()

        self._cancel_worker = None
        _confirm_and_cancel(self, *cancel_question(run.kind, run.run_id), cancel, done)
        if self._cancel_worker is not None:  # the question was answered Yes
            self._set_busy(True)


#: Every run status -> the caption bucket it is counted in, in the order the caption names
#: them. One table, data-driven over `JobStatus` by `tests/gui/test_active_processes.py`, so a
#: new status fails there until it is given a bucket rather than landing in whichever one the
#: arithmetic leaves over.
#:
#: That is how ``cancelled`` was counted: the caption took ``running`` and ``failed`` and called
#: the remainder *finished*, so a run the user stopped read as "1 finished" beside a listing that
#: keeps it precisely because it did not finish. ``cancelled`` and ``partial`` are their own
#: buckets — neither is a failure, and neither is done.
#:
#: ``pending`` is ``waiting``: a run that waits in the job queue was counted as running until
#: the queue had a screen. A video import that waits in the app's own import queue also reads
#: ``pending`` and is not the job queue's; `_summary` counts it as it always was.
SUMMARY_BUCKET = {
    "pending": "waiting",
    "running": "running",
    "failed": "failed",
    "cancelled": "cancelled",
    "partial": "partial",
    "complete": "finished",
}
_BUCKET_ORDER = ("running", "waiting", "failed", "cancelled", "partial", "finished")


def _bucket(run) -> str:
    """The caption bucket one row is counted in.

    A family whose work does not outlive the app (`RunKind.survives_quit`: an import) is
    not in the job queue, so its ``pending`` is the app's own queue and is counted as
    running, as it was before the job queue. Read off the table, as
    `api.active.waiting_ids` reads it, never off the import kind.
    """
    bucket = SUMMARY_BUCKET.get(run.status, run.status or "unknown")
    if bucket == "waiting":
        in_the_app = {s.kind for s in active.RUN_KINDS if not s.survives_quit}
        if run.kind in in_the_app:
            return "running"
    return bucket


def _summary(runs) -> str:
    """``N running`` plus whatever else is on screen, and nothing that is not.

    It used to read `not is_failed` as "running", which was true while the listing held only
    active and failed rows and became a wrong number the moment finished exports joined them —
    ten complete exports reported as ten running. Then it counted *finished* as whatever was
    neither running nor failed, which called a cancelled run finished. Each row is now counted
    by its own status through `SUMMARY_BUCKET`; a status the table does not know is named as
    itself rather than folded into a bucket that says something it did not do. A bucket with
    nothing in it is not mentioned — a standing "0 failed" is noise on every screen where
    nothing has gone wrong — except ``running``, which is the screen's headline.
    """
    counts: dict[str, int] = {"running": 0}
    for run in runs:
        bucket = _bucket(run)
        counts[bucket] = counts.get(bucket, 0) + 1
    order = list(_BUCKET_ORDER) + sorted(set(counts) - set(_BUCKET_ORDER))
    return " · ".join(
        f"{counts[b]} {b}" for b in order if counts.get(b) or b == "running"
    )
