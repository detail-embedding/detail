"""The launch windows (docs/gui_design.md §4.13).

One class for every launch, :class:`LaunchWindow`: pick a module, check the recordings to
run over (the module's upstream must be satisfied), fill the module's own form, and
**Run**. Two families use it, and each is a subclass that states only what differs:
:class:`LaunchRunDialog` launches a processing run through ``Experiment.run_processing``,
:class:`LaunchAnalysisDialog` an analysis run through ``Experiment.run_analysis``. The
window holds the returned handle in ``run_handle`` for the shell to show live progress.

Start from and the module's form are the window's :class:`~detail.gui.launch_body.LaunchBody`
(``gui/launch_body.py``); the window owns the module combo, the recordings list, the status
line and the buttons. The two windows were two copies of all of it before, and had drifted:
only the processing window greyed the recordings its chosen upstream run does not cover.

**Run is greyed, with its reason, while the form cannot be launched**: no available
recording is checked, or the form says what is wrong with it. The reason is the button's
tooltip and the status line. It used to be a message box after the click.

:func:`launch_in_background` is how every window that closes on its run starts that run:
these two and the fit windows (``gui/fit.py``).
"""

from collections.abc import Callable
from functools import partial
from typing import ClassVar
from typing import Literal

from PyQt6.QtCore import QEvent
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QWidget,
)

from detail.api._runner_modules import PIPELINE_RUNNERS
from detail.core.errors import QueueNotAnsweringError
from detail.executor.runners import (
    ANALYSIS_MODULES,
    PROCESSING_MODULES,
    import_runner_modules,
)
from detail.gui import modules as _gui_modules  # noqa: F401 — registers UIs
from detail.gui.dialog import Dialog
from detail.gui.launch_body import START_FROM_LABEL
from detail.gui.launch_body import LaunchBody
from detail.gui.lifetime import alive
from detail.gui.modules import registry
from detail.gui.recording_items import add_unreadable_rows
from detail.gui.refusals import show_refusal
from detail.gui.start_from import StartFromRow
from detail.gui.status_color import WARN, set_label_color
from detail.gui import unreadable as unreadable_ui
from detail.gui.modules.registry import (
    ANALYSIS_GUI_MODULES,
    GUI_MODULES,
    ConfigWidget,
)
from detail.gui.sizing import fit_list_height
from detail.gui.sizing import set_available
from detail.gui.workers import StageProgressWorker
from detail.storage import read_cache

#: What a close request during a launch says, once it has asked the launch to stop.
STOPPING_LAUNCH = (
    "Stopping — if the run has already been started, it opens instead of this window."
)

#: Why a window's OK button is greyed while its run is being started (its tooltip).
STARTING_REASON = "The run is being started."

#: Why Cancel is greyed too, in a window whose launch cannot be stopped (its tooltip).
CANNOT_STOP_REASON = "The run is being started. It cannot be stopped part-way."

#: What a close request says in a window whose launch cannot be stopped.
STILL_STARTING = (
    "Still starting the run. It cannot be stopped part-way; it opens on its own page in a "
    "moment."
)


def _validating(recordings: list[str]) -> str:
    """The launch dialogs' status line from the click until the launch's first report."""
    return f"Validating {len(recordings)} recording(s)…"


def set_form_busy(dialog, busy: bool, *, status: str, stoppable: bool) -> None:
    """Grey a window's form while its run is started off the UI thread, and give it back
    when the launch is refused.

    The one way a window that closes on its run greys its form: the launch dialogs here and
    the fit windows (``gui/fit.py``), through :func:`launch_in_background`. It names no
    field. Every row above the status line is greyed (the direct children of the status
    line's parent, which is the body of the window in all of them), and each gets back the
    state it had: a row that was already off (N beside *All frames*, the size of a model
    with one size) must not come back live (the export window's tick boxes did, #35). The
    status line stays readable and says ``status``, so a launch that takes seconds reads as
    work. OK is greyed with its reason.

    ``stoppable`` says what Cancel may promise. A launch that can be stopped (it reports
    progress, and a stop lands on a report) keeps Cancel live, reading **Stop**: greying it
    left Esc as the only way out (#35). A launch that cannot be stopped greys Cancel with
    the reason, as the export window does: a live **Stop** there would promise what cannot
    happen.
    """
    if busy:
        rows = dialog._status.parentWidget().findChildren(
            QWidget, options=Qt.FindChildOption.FindDirectChildrenOnly
        )
        dialog._enabled_before_launch = {
            row: row.isEnabled() for row in rows if row is not dialog._status
        }
    for row, was_enabled in dialog._enabled_before_launch.items():
        if alive(row):
            row.setEnabled(was_enabled and not busy)
    set_available(dialog._ok_button, not busy, STARTING_REASON)
    if stoppable:
        set_available(dialog._cancel_button, True, "")
        dialog._cancel_button.setText("Stop" if busy else "Cancel")
    else:
        set_available(dialog._cancel_button, not busy, CANNOT_STOP_REASON)
    dialog._status.setText(status if busy else "")


def _stop_launch(dialog, call: StageProgressWorker) -> None:
    """A close request while a launch that can be stopped runs: stop it at its next
    progress report.

    Every report ``run_processing`` makes comes before it reserves a run, so a stop that lands
    on one leaves no run behind; a launch that reports nothing more (``run_analysis`` reports
    nothing) starts its run, and the dialog then accepts and the run's own page opens. Either
    way the dialog closes on what actually happened, never on what was asked for.
    """
    call.request_cancel()
    dialog._cancel_button.setEnabled(False)
    dialog._status.setText(STOPPING_LAUNCH)


def _still_starting(dialog) -> None:
    """A close request while a launch that cannot be stopped runs: say so, and wait.

    Nothing is asked of the launch. The window stays open and closes on what the launch
    answers, as the export window does while it submits.
    """
    dialog._status.setText(STILL_STARTING)


def launch_in_background(
    dialog,
    work,
    error_title: str,
    *,
    status: str,
    stoppable: bool,
    busy_changed: Callable[[bool], None] | None = None,
) -> None:
    """Run ``work(progress)`` (validates every recording + spawns the run) off the UI
    thread so the dialog never freezes — per-recording validation is O(recordings) disk
    I/O (§4.13, CLAUDE.md). Each ``(stage, fraction, detail)`` report replaces the status
    line, so a validation that takes minutes names the recording it is on. On success
    store the returned handle on ``dialog.run_handle`` and ``accept()``; on failure
    surface it and re-enable. Keeps the QThread referenced on the dialog so it isn't
    garbage-collected mid-run.

    The one way a window that closes on its run starts that run: the launch dialogs here
    and the fit windows (``gui/fit.py``). Whatever its form, the dialog has a ``_status``
    label as the last row of its body, an ``_ok_button``, a ``_cancel_button`` and a
    ``run_handle``. The form is greyed by :func:`set_form_busy`, which shows ``status``
    until the first report.

    ``stoppable`` is whether a close request can stop the launch, and it decides two things
    together so they cannot disagree. With ``True`` Cancel reads **Stop**, and a close
    request (Cancel, Esc, the window's close button) stops the launch at its next report
    (:func:`_stop_launch`). With ``False``, for a launch that reports nothing and so offers
    a stop nowhere to land, Cancel is greyed with its reason and a close request is
    answered on the status line (:func:`_still_starting`). Either way the window stays open
    until the launch answers.

    ``busy_changed`` is called after the form is greyed (``True``) and after it is given
    back (``False``), for a window with a step of its own (Distill sets its button again
    from what its form says).

    **A queue that does not answer** (``QueueNotAnsweringError``) is the one refusal that
    closes the window: the run was added and starts once the queue answers, so leaving
    the window open with its button live would invite adding it twice. The message is
    shown, then the window is accepted with ``run_handle`` left ``None``. Every other
    refusal leaves the window open with its form given back.
    """
    from detail.core.progress import OperationCancelled

    def set_busy(busy: bool) -> None:
        set_form_busy(dialog, busy, status=status, stoppable=stoppable)
        if busy_changed is not None:
            busy_changed(busy)

    set_busy(True)
    call = StageProgressWorker(work, receiver=dialog)

    def _tick(_permille: int, status: str) -> None:
        if (
            not call.cancel_requested()
        ):  # a report queued before the stop says nothing now
            dialog._status.setText(status)

    call.tick.connect(_tick)
    dialog._launch_call = call  # keep alive until it finishes
    on_close_request = (
        partial(_stop_launch, dialog, call)
        if stoppable
        else partial(_still_starting, dialog)
    )
    dialog.hold_open_while(call, on_close_request)

    def _done(handle) -> None:
        dialog.let_go()
        dialog.run_handle = handle
        dialog.accept()

    def _failed(exc) -> None:
        dialog.let_go()
        if isinstance(exc, OperationCancelled):
            dialog.reject()  # stopped before any run was reserved: nothing started
            return
        if isinstance(exc, QueueNotAnsweringError):
            # The run was added: its record exists as pending and the next scheduler
            # starts it. A second click on the button would add a second run, so the
            # window says what happened and closes with no handle; what opened it
            # refreshes its list and opens no run page.
            show_refusal(dialog, error_title, exc)
            dialog.run_handle = None
            dialog.accept()
            return
        set_busy(False)
        show_refusal(dialog, error_title, exc)

    call.done.connect(_done)
    call.failed.connect(_failed)
    call.start()


def _unreadable_note() -> QLabel:
    """The line under a launch window's recordings list that says how many recordings
    cannot be read; hidden while every one reads."""
    note = QLabel("")
    set_label_color(note, WARN)
    note.setVisible(False)
    return note


def _say_unreadable(note: QLabel, unreadable) -> None:
    """Fill the note from the listing the rows were built from: the recordings whose
    ``recording.yaml`` cannot be read are greyed in the list, and counted here."""
    note.setText(unreadable_ui.recordings_note(len(unreadable)) if unreadable else "")
    note.setToolTip("\n".join(unreadable_ui.tooltip(entry) for entry in unreadable))
    note.setVisible(bool(unreadable))


# Per-row flag: does this recording have *any* complete run of the upstream stage?
_ELIGIBLE_ROLE = Qt.ItemDataRole.UserRole


def _eligible(recording, upstream: str) -> bool:
    """Whether a recording satisfies a module's ``requires`` entry.

    Most entries are **run kinds** (``detection`` / ``tracking`` / ``embedding``) —
    satisfied by a complete ``{kind}_runs`` record. One is not a run: ``video`` (has a
    video part), so it resolves against recording state directly."""
    if upstream == "video":
        return bool(recording.video_parts)
    runs = getattr(recording, f"{upstream}_runs", [])
    return any(r.get("status") == "complete" for r in runs)


def _covered_subset(
    config_widget,
    recordings: list[str],
    parent,
    title: str,
    *,
    names: dict[str, str],
):
    """Narrow a launch to the recordings covered by the config's chosen upstream spec
    (§6.5), confirming the reduced set. Returns the covered ids, or None if the user
    cancels / none remain. ``covered_recording_ids() is None`` means all are covered.

    ``names`` maps each id to the recording's name, which is what the confirmation lists
    (§11): it said `recording_004, recording_007` where the list above it said their names.
    Required, so a caller cannot fall back to ids by leaving it out."""
    covered = config_widget.covered_recording_ids()
    if covered is None:
        return recordings
    remaining = [sid for sid in recordings if sid in covered]
    dropped = [sid for sid in recordings if sid not in covered]
    if not remaining:
        QMessageBox.warning(
            parent,
            title,
            "None of the selected recordings has the chosen upstream run.",
        )
        return None
    if dropped:
        answer = QMessageBox.question(
            parent,
            title,
            f"{len(dropped)} selected recording(s) lack the chosen upstream run and "
            "will be skipped:\n"
            + ", ".join(names.get(sid, sid) for sid in dropped)
            + f"\n\nRun on the remaining {len(remaining)}?",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return None
    return remaining


def _check_all_eligible(recording_list: QListWidget) -> None:
    """Check every *eligible* (enabled) recording in the list, leaving ineligible ones
    unchecked. Signals are blocked so the caller can emit a single config update after.
    """
    recording_list.blockSignals(True)
    for i in range(recording_list.count()):
        item = recording_list.item(i)
        if item.flags() & Qt.ItemFlag.ItemIsEnabled:
            item.setCheckState(Qt.CheckState.Checked)
    recording_list.blockSignals(False)


def _uncheck_all(recording_list: QListWidget) -> None:
    """Uncheck every recording in the list. Signals are blocked so the caller can emit a
    single config update after (mirror of ``_check_all_eligible``)."""
    recording_list.blockSignals(True)
    for i in range(recording_list.count()):
        recording_list.item(i).setCheckState(Qt.CheckState.Unchecked)
    recording_list.blockSignals(False)


# Launch-dropdown order: the pipeline itself, with the three core stages numbered.
# The keypoint stages (optional, after tracking and ahead of embedding, which may align on
# them — §26) stay in order but unnumbered; any future module falls
# back to alphabetical after these. An id here that is not registered is skipped, so the two
# keypoint ids take their place the day their modules land.
_PIPELINE_ORDER = [
    "detection",
    "tracking",
    "keypoint_detect",
    "keypoint_track",
    "embedding",
]
_STAGE_NUMBER = {"detection": 1, "tracking": 2, "embedding": 3}


def _ordered_module_ids(module_ids) -> list[str]:
    listed = [m for m in _PIPELINE_ORDER if m in module_ids]
    rest = sorted(m for m in module_ids if m not in _PIPELINE_ORDER)
    return listed + rest


# The analysis picker's running order: the ones people reach for, first, in the order a study
# actually goes. Everything else follows alphabetically. An id here that is not registered is
# simply skipped, so a module still on its own branch takes its place the day it lands rather
# than needing this list edited then. Ids are read off the modules
# (`gui/modules/analysis_*.py::module_id`), not guessed: a name that matches nothing would sort
# alphabetically forever and look like the ordering had simply been ignored.
#
# The two §22 discovery modules sit together and pose comes first, which is the order §22 gives
# them and the order they are useful in: what shapes does this animal make, then what does it do.
# Pose clustering is removed (`docs/removed_capabilities.md`) and expected back, so its id stays
# and is skipped until it registers again.
_ANALYSIS_ORDER = (
    "location_export",
    "pose_clustering",
    "temporal_clustering",
    "query",
)


def _ordered_analysis_ids(module_ids) -> list[str]:
    listed = [m for m in _ANALYSIS_ORDER if m in module_ids]
    return listed + sorted(m for m in module_ids if m not in _ANALYSIS_ORDER)


def _module_label(module_id: str, label: str) -> str:
    number = _STAGE_NUMBER.get(module_id)
    return f"{number}. {label}" if number else label


#: Record bookkeeping — not configuration, and a form must never see it as such.
_RECORD_KEYS = frozenset(
    {
        "params",
        "id",
        "module_id",
        "status",
        "created_at",
        "finished_at",
        "recording_ids",
    }
)


def seed_config(seed: dict) -> dict:
    """A run record flattened into the config dict shape ``ConfigWidget.config`` returns.

    A runner nests a run's knobs under ``params`` and *also* promotes a few keys to the
    record's top level, so a form reading one of the two levels sees a config with holes. Every
    ``load_config`` used to carry its own ``params.get(k) or record.get(k)`` fallback, which is
    why no two of them agreed on which keys survived a Refine — and why ``config()`` and
    ``load_config()`` could not be stated as inverses, let alone guarded as a round trip
    (``tests/gui/test_config_round_trip.py``).

    Flattened here, once, with ``params`` winning: ``params`` is the run's own config and a
    promoted key is a copy of it. A key promoted but *not* in ``params`` (``queries``) is kept.
    """
    params = seed.get("params") or {}
    promoted = {k: v for k, v in seed.items() if k not in _RECORD_KEYS}
    return {**promoted, **params}


#: Why Run is greyed while no available recording is checked: its tooltip and the status
#: line, and what the check at the click says if a selection changed under it.
SELECT_A_RECORDING = "Select at least one recording."

#: The keys of a next-step seed ("Run tracking →" off a detection run's page). A seed that
#: holds anything else is a run's record: its settings are loaded, its recordings are not
#: pre-checked.
_NEXT_STEP_KEYS = frozenset({"module_id", "recording_ids", "upstream_specs"})


class LaunchWindow(Dialog):
    """Pick a module and recordings, set the settings, Run. One class for every launch.

    A family's subclass states what differs and nothing else: which modules are listed
    and in what order, what makes a recording eligible, the call that launches, and
    whether a launch can be stopped part-way. Everything a user sees is built here once.

    **Seeds.** A next-step seed (``{"module_id", "recording_ids", "upstream_specs"}``)
    selects the module, pre-checks the recordings and hands the upstream specs to the
    form. A run seed (a run's record) selects the module and loads the run's settings; it
    does not pre-check recordings. Recordings are a **selection**, chosen for the run
    about to be made, and a window that ticks boxes nobody asked it to tick is one people
    stop trusting.
    """

    fits_content = True  # a settings form: show it all (Dialog.fits_content)

    family: ClassVar[Literal["processing", "analysis"]]
    #: The window's title bar.
    window_title: ClassVar[str]
    #: The title of the window's message boxes.
    message_title: ClassVar[str]
    #: Whether a close request can stop the launch at its next progress report
    #: (:func:`launch_in_background`).
    stoppable: ClassVar[bool]

    def __init__(self, experiment, parent=None, seed=None):
        super().__init__(parent)
        self._experiment = experiment
        self.run_handle = None
        self._launching = False
        self.setWindowTitle(self.window_title)
        self.resize(560, 520)
        import_runner_modules(PIPELINE_RUNNERS)

        layout = self.body()
        form = QFormLayout()
        self._module_combo = QComboBox()
        for module_id in self._listed_modules():
            self._module_combo.addItem(self._module_text(module_id), module_id)
        # The Module row and the body's Start from row are two forms: the same label
        # width keeps their fields on one left edge. The width is a label's own, which
        # rounds its text's up: some fonts put the two a pixel apart otherwise.
        module_label = QLabel("Module:")
        module_label.setMinimumWidth(QLabel(START_FROM_LABEL).sizeHint().width())
        form.addRow(module_label, self._module_combo)
        layout.addLayout(form)
        self._body = LaunchBody(experiment, self.family, self._module_id(), parent=self)
        layout.addWidget(self._body.head)

        layout.addWidget(QLabel("Recordings (check the ones to run over):"))
        self._recordings = QListWidget()
        self._recordings.itemChanged.connect(self._on_selection_changed)
        # Sized to its rows by `fit_list_height`, once they are known.
        layout.addWidget(self._recordings)
        self._unreadable_note = _unreadable_note()
        layout.addWidget(self._unreadable_note)
        buttons = QHBoxLayout()
        self._select_all = QPushButton("Select all")
        self._select_all.clicked.connect(self._select_all_recordings)
        buttons.addWidget(self._select_all)
        self._clear = QPushButton("Clear")
        self._clear.clicked.connect(self._clear_all_recordings)
        buttons.addWidget(self._clear)
        buttons.addStretch()
        layout.addLayout(buttons)

        layout.addWidget(self._body.config_area)

        box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self._ok_button = box.button(QDialogButtonBox.StandardButton.Ok)
        self._ok_button.setText("Run")
        self._cancel_button = box.button(QDialogButtonBox.StandardButton.Cancel)
        box.accepted.connect(self._run)
        box.rejected.connect(self.reject)
        self._status = QLabel("")
        # It says why Run is greyed, and a form's reason can be a sentence or two.
        self._status.setWordWrap(True)
        layout.addWidget(self._status)
        self.set_buttons(box)

        self._fill_recordings()
        self._module_combo.currentIndexChanged.connect(self._on_module_changed)
        self._body.coverage_changed.connect(self._on_coverage_changed)
        self._body.changed.connect(self._sync_run)
        if seed:
            self._apply_seed(seed)
        self._mark_uncovered()
        self._sync_run()

    # -- what a family states ------------------------------------------------ #
    def _listed_modules(self) -> list[str]:
        """The module ids the combo lists, in order."""
        raise NotImplementedError

    def _module_text(self, module_id: str) -> str:
        """A module's text in the combo."""
        raise NotImplementedError

    def _requires(self, module_id: str) -> list[str]:
        """What a recording must have to be eligible for ``module_id``."""
        raise NotImplementedError

    def _work(self, module_id: str, recordings: list[str], config: dict) -> Callable:
        """The launch, as the work :func:`launch_in_background` runs off the UI thread:
        a callable that takes the progress callback and returns the run's handle."""
        raise NotImplementedError

    # -- the body, by the names the window has always had -------------------- #
    @property
    def _config(self) -> ConfigWidget:
        """The module's form: the body's."""
        return self._body.form

    @property
    def _start_from(self) -> StartFromRow:
        return self._body._start_from

    @property
    def _start_from_note(self) -> QLabel:
        return self._body._start_from_note

    # -- seeds --------------------------------------------------------------- #
    def _apply_seed(self, seed: dict) -> None:
        """Open on a module, and on a next step's recordings or a run's settings."""
        index = self._module_combo.findData(seed.get("module_id"))
        if index >= 0:
            # Rebuilds the recording list and the form.
            self._module_combo.setCurrentIndex(index)
        if set(seed) - _NEXT_STEP_KEYS:
            # A run's record. Its recordings are not pre-checked: the item in Start from
            # says how many the source run used.
            self._body.load(seed_config(seed))
            return
        wanted = set(seed.get("recording_ids") or [])
        self._recordings.blockSignals(True)
        for row in range(self._recordings.count()):
            item = self._recordings.item(row)
            if self._recording_ids[row] in wanted and (
                item.flags() & Qt.ItemFlag.ItemIsEnabled
            ):
                item.setCheckState(Qt.CheckState.Checked)
        self._recordings.blockSignals(False)
        # A next-step seed may name the settings of the run it came from for a form's
        # *second* upstream picker (embedding's keypoint track run, §14). Handed over
        # before the recordings resolve, so the picker can pick it when its groups arrive.
        prefer = getattr(self._config, "prefer_upstream_spec", None)
        for upstream, spec in (seed.get("upstream_specs") or {}).items():
            if prefer is not None:
                prefer(upstream, spec)
        self._update_config_recordings()

    # -- the module and its recordings --------------------------------------- #
    def _module_id(self) -> str:
        return self._module_combo.currentData()

    def _on_module_changed(self) -> None:
        self._fill_recordings()
        self._body.set_recordings([])  # the new list has nothing checked
        self._body.set_module(self._module_id())
        self._mark_uncovered()
        self._sync_run()

    def _fill_recordings(self) -> None:
        """List the experiment's recordings for the chosen module, none checked: the ones
        the module cannot run over greyed with what they need."""
        requires = self._requires(self._module_id())
        need = " + ".join(requires)
        self._recordings.blockSignals(True)  # avoid per-item signals while rebuilding
        self._recordings.clear()
        # Pinned: the row wants a recording's name *and* its run lists, and each is its own
        # read of one `recording.yaml` (`read_cache.pinned`). Eligibility read one moment at
        # a time also made the list self-inconsistent: half of it could predate a run
        # finishing.
        with read_cache.pinned():
            listing = self._experiment.recording_listing()
            self._all_recordings = list(listing.items)
            self._recording_ids = [s.id for s in self._all_recordings]
            self._recording_names = {s.id: s.name for s in self._all_recordings}
            for recording in self._all_recordings:
                eligible = all(_eligible(recording, r) for r in requires)
                # The name is the handle (§11): you pick recordings by what you called them.
                label = (
                    recording.name if eligible else f"{recording.name}   (needs {need})"
                )
                item = QListWidgetItem(label)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Unchecked)
                # Eligibility is fixed for this module; coverage (below) varies with the
                # chosen upstream run. Kept apart so one never re-enables the other's rows.
                item.setData(_ELIGIBLE_ROLE, eligible)
                if not eligible:
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
                self._recordings.addItem(item)
            # After the readable rows, so a row's position still indexes `_recording_ids`;
            # never eligible, so `_mark_uncovered` leaves them greyed (#152).
            for item in add_unreadable_rows(self._recordings, listing.unreadable):
                item.setData(_ELIGIBLE_ROLE, False)
            self._recording_ids += [e.id for e in listing.unreadable]
            _say_unreadable(self._unreadable_note, listing.unreadable)
        self._recordings.blockSignals(False)
        # Measured on the reported dialog: a `QListWidget` reports a constant 192px hint
        # whatever its row count, so one recording held 192px of a 520px dialog and left
        # the form a 117px viewport. Capping the list gives that back.
        fit_list_height(self._recordings)

    def _on_selection_changed(self, _item) -> None:
        self._update_config_recordings()

    def _select_all_recordings(self) -> None:
        _check_all_eligible(self._recordings)
        self._update_config_recordings()

    def _clear_all_recordings(self) -> None:
        _uncheck_all(self._recordings)
        self._update_config_recordings()

    def _checked_recordings(self) -> list:
        """The checked rows' recordings, whether or not their row is greyed: what the
        form's upstream groups are computed from."""
        return [
            self._all_recordings[i]
            for i in range(self._recordings.count())
            if self._recordings.item(i).checkState() == Qt.CheckState.Checked
        ]

    def _update_config_recordings(self) -> None:
        self._body.set_recordings(self._checked_recordings())
        self._mark_uncovered()
        self._sync_run()

    def _on_coverage_changed(self) -> None:
        self._mark_uncovered()
        self._sync_run()

    def _mark_uncovered(self) -> None:
        """Disable the checked recordings the chosen upstream run doesn't cover.

        Eligibility (``_eligible``) only asks whether a recording has *any* complete run
        of the upstream stage. Which run you picked narrows that further, and the
        difference used to surface at submit, as a prompt or as a ValueError from the
        launch for anyone launching another way. Marking it here makes the selection
        state honest while you are still choosing. Both families do it: only the
        processing window did, before the two became one class.

        Greys the row but leaves its check state alone, deliberately: the spec groups are
        computed from the *checked* recordings, so unchecking here would shrink the very
        set that decides coverage and the row could never come back (it ratcheted every
        recording out on the first pass). ``_selected_recordings`` skips disabled rows
        instead, so a greyed row cannot reach the run either way.

        Only a checked row is judged. The body's coverage answers for the recordings it
        was handed, which are the checked ones, and counts one that is still being
        resolved as covered. Reading "no answer yet" as "not covered" greyed every other
        recording the moment one was checked, and kept a row greyed for good once it was
        unchecked.
        """
        covered = self._body.covered_recording_ids()
        self._recordings.blockSignals(True)
        for row in range(self._recordings.count()):
            item = self._recordings.item(row)
            if not item.data(_ELIGIBLE_ROLE):
                continue  # ineligible for the module: not ours to re-enable
            recording_id = self._recording_ids[row]
            name = self._all_recordings[row].name
            if (
                covered is None
                or recording_id in covered
                or item.checkState() != Qt.CheckState.Checked
            ):
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEnabled)
                item.setText(name)
            else:
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
                item.setText(f"{name}   (not in the selected run)")
        self._recordings.blockSignals(False)

    def _selected_recordings(self) -> list[str]:
        """Checked **and** available. A row greyed by ``_mark_uncovered`` keeps its tick
        (see there), so the check state alone would still submit a recording the chosen
        upstream run doesn't cover."""
        return [
            self._recording_ids[i]
            for i in range(self._recordings.count())
            if self._recordings.item(i).checkState() == Qt.CheckState.Checked
            and self._recordings.item(i).flags() & Qt.ItemFlag.ItemIsEnabled
        ]

    # -- Run, greyed with its reason ----------------------------------------- #
    def _refusal(self) -> str | None:
        """Why the window cannot launch as it stands, or ``None``: the first reason."""
        if not self._selected_recordings():
            return SELECT_A_RECORDING
        return self._body.validation_error()

    def _sync_run(self) -> None:
        """Enable Run, or grey it with the first reason as its tooltip and on the status
        line. Read again whenever the selection or the form changes, and when a
        resolution of the recordings lands. Left alone while a launch runs: the status
        line then says what the launch is doing, and Run is greyed for that."""
        if self._launching:
            return
        reason = self._refusal()
        set_available(self._ok_button, reason is None, reason or "")
        self._status.setText(reason or "")

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802 — Qt's name
        """The window is the active one again, as after a dialog a form opened has closed
        (the querying form's Mark examples…): what the form says of itself may have
        changed with no input of the form changing."""
        super().changeEvent(event)
        if event.type() == QEvent.Type.ActivationChange and self.isActiveWindow():
            self._sync_run()

    def _launching_changed(self, busy: bool) -> None:
        """The window's own step when its form is greyed for a launch or given back."""
        self._launching = busy
        self._body.set_busy(busy)
        if not busy:
            self._sync_run()

    def _run(self) -> None:
        # The check at the click stays, though Run is greyed while either holds: a
        # resolution of the recordings may land between the last evaluation and the click.
        recordings = self._selected_recordings()
        if not recordings:
            QMessageBox.warning(self, self.message_title, SELECT_A_RECORDING)
            return
        error = self._body.validation_error()
        if error:
            QMessageBox.warning(self, self.message_title, error)
            return
        recordings = self._narrow_to_covered(recordings)
        if recordings is None:
            return
        module_id = self._module_id()
        config = self._body.launch_config()  # read widget state on the UI thread
        launch_in_background(
            self,
            self._work(module_id, recordings, config),
            self.message_title,
            status=_validating(recordings),
            stoppable=self.stoppable,
            busy_changed=self._launching_changed,
        )

    def _narrow_to_covered(self, recordings: list[str]) -> list[str] | None:
        return _covered_subset(
            self._config,
            recordings,
            self,
            self.message_title,
            names=self._recording_names,
        )


class LaunchRunDialog(LaunchWindow):
    """Launch a processing run (§6.5) through ``Experiment.run_processing``. The name is
    kept for its callers."""

    family = "processing"
    window_title = "Launch a processing run"
    message_title = "Launch run"
    # A processing launch reports each recording it checks, before it reserves a run: a
    # stop lands on the next report and leaves nothing behind.
    stoppable = True

    def _listed_modules(self) -> list[str]:
        return _ordered_module_ids(registry.surfaced(GUI_MODULES))

    def _module_text(self, module_id: str) -> str:
        return _module_label(module_id, GUI_MODULES[module_id].label)

    def _requires(self, module_id: str) -> list[str]:
        return [PROCESSING_MODULES[module_id].upstream]

    def _work(self, module_id: str, recordings: list[str], config: dict) -> Callable:
        experiment = self._experiment
        return lambda progress: experiment.run_processing(
            module_id, recordings, config, progress=progress
        )


class LaunchAnalysisDialog(LaunchWindow):
    """Launch an experiment-level analysis run (§16) through ``Experiment.run_analysis``.
    The name is kept for its callers."""

    family = "analysis"
    window_title = "Launch an analysis run"
    message_title = "Launch analysis"
    # `run_analysis` reports no progress, so a stop would have nowhere to land: this
    # window promises none.
    stoppable = False

    def _listed_modules(self) -> list[str]:
        return _ordered_analysis_ids(registry.surfaced(ANALYSIS_GUI_MODULES))

    def _module_text(self, module_id: str) -> str:
        return ANALYSIS_GUI_MODULES[module_id].label

    def _requires(self, module_id: str) -> list[str]:
        return list(getattr(ANALYSIS_MODULES[module_id], "requires", []))

    def _work(self, module_id: str, recordings: list[str], config: dict) -> Callable:
        experiment = self._experiment
        settings = {"source_recording_ids": recordings, **config}
        return lambda _progress: experiment.run_analysis(module_id, settings)
