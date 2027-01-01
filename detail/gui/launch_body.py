"""The launch body: **Start from** and one module's form, shared by every launch window.

The two launch windows (``gui/launch.py``) each built their own copy of the Start from row
and its note, the config form and the push of the checked recordings into it, and the two
copies had drifted: only the processing window greyed the recordings its chosen upstream
run does not cover. This is the one copy. A window hosts a body and owns what the body
does not: the module combo, the recordings list and its buttons, the status line and
**Run**.

A :class:`LaunchBody` is a ``QObject``, not a widget. It gives its host two widgets to
place, :attr:`LaunchBody.head` (Start from and its note) and
:attr:`LaunchBody.config_area` ("Configuration:" and the form), so a window keeps its own
order: Module, the head, the recordings list, the config area.

**What it is told, and what it tells.** The host hands it the checked recordings
(:meth:`LaunchBody.set_recordings`) and a module (:meth:`LaunchBody.set_module`). It says
when the form's chosen upstream run changed (``coverage_changed``: the host marks the
recordings that run does not cover) and when any setting changed (``changed``: the host
reads :meth:`LaunchBody.validation_error` again, to grey Run with the reason or give it
back).

**The recordings are resolved off the UI thread** for a form that reads disk for each one
(``ConfigWidget.resolve_recordings``), as before: a generation guard drops an answer whose
selection has since changed, and the in-flight calls are parked on the body so none is
collected while it runs.
"""

from __future__ import annotations

from typing import Literal

from PyQt6.QtCore import QObject
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QFormLayout
from PyQt6.QtWidgets import QLabel
from PyQt6.QtWidgets import QVBoxLayout
from PyQt6.QtWidgets import QWidget

from detail.gui.forms import AdvancedSection
from detail.gui.modules.registry import ANALYSIS_GUI_MODULES
from detail.gui.modules.registry import GUI_MODULES
from detail.gui.modules.registry import ConfigWidget
from detail.gui.selectable import make_text_selectable
from detail.gui.start_from import StartFromRow
from detail.gui.start_from import analysis_runs_for
from detail.gui.start_from import processing_runs_for
from detail.gui.start_from import unrestored_settings
from detail.gui.status_color import WARN, set_label_color
from detail.gui.workers import BackgroundCall

Family = Literal["processing", "analysis"]

#: The label of the head's one row. A window that puts a row of its own above the head
#: (Module) gives its label this text's width, so the two rows share a label column.
START_FROM_LABEL = "Start from:"


def _start_from_note() -> QLabel:
    """The line under **Start from** that names what a pick could not restore; hidden until then."""
    note = QLabel("")
    note.setWordWrap(True)
    set_label_color(note, WARN)
    note.hide()
    return note


def _discard_config(holder: QVBoxLayout, config: ConfigWidget | None) -> None:
    """Take the outgoing module's config form out of the holder, now.

    ``deleteLater`` alone only *schedules* the delete: until the event loop gets round to
    it the widget is still in the layout and still painted, so switching module stacked
    the new form under the old one (tracking's launcher showed detection's arguments).
    Unparenting is synchronous, so the swap is visible immediately; ``deleteLater`` then
    frees it safely even if we were called from one of its own signals."""
    if config is None:
        return
    holder.removeWidget(config)
    config.setParent(None)
    config.deleteLater()


def _mark_config_baseline(config: ConfigWidget | None) -> None:
    """Take the form's opening state as the baseline its advanced sections call "changed".

    Called once the experiment and the recording selection have been pushed in — those fill
    combos, and a value the *form* chose is not a value the user changed. A seed applied
    after this does read as changed, which is the point: Refine opens with the section that
    holds it already showing.
    """
    if config is None:
        return
    for section in config.findChildren(AdvancedSection):
        section.snapshot()


class LaunchBody(QObject):
    """Start from and the module's form, for one module. Holds no recording list and no
    buttons: the window that hosts it owns those."""

    #: The form's chosen upstream run changed: the host re-marks its recordings.
    coverage_changed = pyqtSignal()
    #: Any setting changed, a Start from pick was made, or a resolution of the recordings
    #: landed: the host reads :meth:`validation_error` again.
    changed = pyqtSignal()

    def __init__(
        self,
        experiment,
        family: Family,
        module_id: str,
        *,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._experiment = experiment
        self._family = family
        self._module_id = module_id
        self._registry = GUI_MODULES if family == "processing" else ANALYSIS_GUI_MODULES

        self._head = QWidget(parent)
        head_box = QVBoxLayout(self._head)
        head_box.setContentsMargins(0, 0, 0, 0)
        head_form = QFormLayout()
        self._start_from = StartFromRow()
        self._start_from.picked.connect(self._on_start_from_picked)
        head_form.addRow(START_FROM_LABEL, self._start_from)
        head_box.addLayout(head_form)
        self._start_from_note = _start_from_note()
        head_box.addWidget(self._start_from_note)

        self._config_area = QWidget(parent)
        area_box = QVBoxLayout(self._config_area)
        area_box.setContentsMargins(0, 0, 0, 0)
        area_box.addWidget(QLabel("Configuration:"))
        # No scroll of its own: the window's body scrolls the whole window, and a scroll
        # here would be a same-axis scroller nested in another (`gui/scroll.py`).
        self._holder = QVBoxLayout()
        self._holder.setContentsMargins(0, 0, 0, 0)
        area_box.addLayout(self._holder)

        self._form: ConfigWidget | None = None
        self._recordings: list = []  # what the host last handed over
        self._resolve_gen = 0
        self._resolve_calls: set = set()
        self._resolved_ids: set[str] = set()  # what the form's coverage is about
        self._resolve_error: str | None = None
        self._quiet = (
            0  # above 0 while the form is rebuilt or loaded: one `changed` after
        )
        self.set_module(module_id)

    # -- what the host places ------------------------------------------------ #
    @property
    def head(self) -> QWidget:
        """Start from and its note."""
        return self._head

    @property
    def config_area(self) -> QWidget:
        """ "Configuration:" and the form."""
        return self._config_area

    @property
    def form(self) -> ConfigWidget:
        """The module's form, rebuilt by :meth:`set_module` and :meth:`load`."""
        return self._form

    # -- the module ---------------------------------------------------------- #
    def set_module(self, module_id: str) -> None:
        """Rebuild the form at ``module_id``'s defaults, and list that module's starting
        points under Start from."""
        self._module_id = module_id
        self._rebuild()
        self._start_from_note.hide()  # it was about the last module's pick
        runs_for = (
            processing_runs_for if self._family == "processing" else analysis_runs_for
        )
        self._start_from.set_module(
            self._experiment, module_id, runs_for(self._experiment, module_id)
        )
        self.changed.emit()

    def load(self, config: dict) -> None:
        """Set the form **to** a starting point: its defaults, then ``config``'s settings.

        What a Start from pick does, and what a window does with a run it was seeded with.
        A rebuild rather than an overlay, and the difference is the whole behaviour. A
        baseline names a handful of knobs; a run names another handful. Loading one over
        the other leaves a form that is part run, part baseline and wholly unchosen, and
        "Defaults" would leave everything exactly as it was. Rebuilding first makes every
        pick mean the same thing, *the form is now this*, with one notion of "reset" rather
        than two, and it reuses the path a module switch already takes.

        Applied after the baseline is marked (inside the rebuild), so a value the pick
        brought in reads as changed and the advanced section holding it opens itself.
        """
        self._quiet += 1
        try:
            self._rebuild()
            if config:
                self._form.load_config(config)
        finally:
            self._quiet -= 1
        # The settings loaded may have moved the form's choice of upstream run after the
        # recordings were installed, with no signal from the form (:meth:`_apply`).
        self.coverage_changed.emit()
        self._show_unrestored(config)
        # A pick that lands inside Advanced settings must not be buried by it. `showEvent`
        # applies the same rule when a form is seeded before the window is shown; this is
        # the other moment it can become true.
        for section in self._form.findChildren(AdvancedSection):
            section.reveal_if_changed()
        self.changed.emit()

    def _on_start_from_picked(self, config: dict) -> None:
        self.load(config)

    def _rebuild(self) -> None:
        """Replace the form with a fresh one at the module's own defaults."""
        self._quiet += 1
        try:
            _discard_config(self._holder, self._form)
            self._resolve_error = None
            self._form = self._registry[self._module_id].config_widget()
            self._form.coverage_changed.connect(self.coverage_changed)
            self._form.changed.connect(self._on_form_changed)
            self._form.on_experiment_set(self._experiment)
            self._holder.addWidget(self._form)
            self._push(sync=False)
            _mark_config_baseline(self._form)
        finally:
            self._quiet -= 1
        # A window's `showEvent` makes its labels selectable once, on show; this form is
        # rebuilt *while* the window is open (pick a different module and its rows are
        # replaced) and a show event does not fire again for that.
        make_text_selectable(self._config_area)

    def _on_form_changed(self) -> None:
        if not self._quiet:
            self.changed.emit()

    def _show_unrestored(self, picked: dict) -> None:
        """Name every setting of ``picked`` the freshly loaded form did not take (#35
        finding 4). One note for every module, from here, rather than one per form: a
        per-form note had reached two of the nine module forms."""
        lines = (
            unrestored_settings(
                self._module_id,
                picked,
                self._form.config(),
                noted_by_form=self._form.noted_by_form,
            )
            if picked
            else []
        )
        self._start_from_note.setText(
            "Not as in that run:\n" + "\n".join(lines) if lines else ""
        )
        self._start_from_note.setVisible(bool(lines))

    # -- the recordings ------------------------------------------------------ #
    def set_recordings(self, recordings: list) -> None:
        """Hand the form the checked recordings (``Recording`` objects). A form that reads
        disk for each recording is given them off the UI thread; ``changed`` fires when
        they are in."""
        self._recordings = list(recordings)
        self._push(sync=False)

    def covered_recording_ids(self) -> set[str] | None:
        """The recordings handed over that the form's chosen upstream run covers; ``None``
        when it covers them all.

        The form answers for the recordings it was last *given*, so a recording that was
        handed over and is still being resolved has no answer yet. It is counted as
        covered until it has one: reading "no answer" as "not covered" greyed a recording
        the moment it was checked.
        """
        covered = self._form.covered_recording_ids()
        if covered is None:
            return None
        handed_over = {recording.id for recording in self._recordings}
        return set(covered) | (handed_over - self._resolved_ids)

    def _push(self, *, sync: bool) -> None:
        """Push the recordings into the form. A form that declares heavy per-recording
        resolution (overrides ``resolve_recordings``) is resolved off the UI thread; a
        cheap form (or an empty selection, or ``sync``) applies inline. Every call bumps
        the resolution generation so a stale off-thread result is dropped."""
        selected = list(self._recordings)
        self._resolve_gen += 1
        self._resolve_error = None
        heavy = (
            type(self._form).resolve_recordings is not ConfigWidget.resolve_recordings
        )
        if sync or not selected or not heavy:
            self._apply(selected, self._form.resolve_recordings(selected))
            return
        self._resolve_in_background(selected, self._resolve_gen)

    def _resolve_in_background(self, selected: list, gen: int) -> None:
        """Resolve the form's recording selection off the UI thread (a heavy form reads
        disk per recording, the select-all lag), then apply on the UI thread."""
        form = self._form
        call = BackgroundCall(lambda: form.resolve_recordings(selected), receiver=self)
        self._resolve_calls.add(call)

        def _finish() -> None:
            self._resolve_calls.discard(call)

        def _done(resolved) -> None:
            if gen == self._resolve_gen and self._form is form:
                self._apply(selected, resolved)
            _finish()

        def _failed(exc) -> None:
            # The form is left as it is (no crash), but not silently: an empty form with
            # no reason is what a user cannot act on. The host shows it as the reason Run
            # is greyed.
            if gen == self._resolve_gen and self._form is form:
                self._resolve_error = f"Could not read the selected recordings: {exc}"
                self.changed.emit()
            _finish()

        call.done.connect(_done)
        call.failed.connect(_failed)
        call.start()

    def _apply(self, selected: list, resolved) -> None:
        """Install a resolved selection in the form, noting which recordings it was.

        The form's coverage answers for these recordings and no others. Noted first:
        applying may emit ``coverage_changed``, and the host re-marks its rows from
        inside it.

        **The body says ``coverage_changed`` itself once the selection is installed.** A
        form says it when its user changes the upstream run; not every form says it when
        its picker is filled (the analysis forms' pickers do not). After a Start from
        pick the form is a new one, whose chosen upstream run need not be the old
        form's: left to the form, the analysis window kept the old form's rows greyed
        and sent the launch a recording the new run does not cover.
        """
        self._resolved_ids = {recording.id for recording in selected}
        self._quiet += 1
        try:
            self._form.apply_recordings(selected, resolved)
        finally:
            self._quiet -= 1
        self.coverage_changed.emit()
        if not self._quiet:
            self.changed.emit()

    # -- launching ----------------------------------------------------------- #
    def validation_error(self) -> str | None:
        """Why the form cannot be launched as it stands, or ``None``: the recordings
        could not be read, or the form's own error."""
        if self._resolve_error:
            return self._resolve_error
        return self._form.validation_error()

    def launch_config(self) -> dict:
        """The form's ``config()``, as launched. A form with a compute row puts its
        ``ComputeTarget`` there itself; a form without one sends no ``compute`` key."""
        return self._form.config()

    def set_busy(self, busy: bool) -> None:
        """Grey Start from and the form while a launch runs, and give them back."""
        self._head.setEnabled(not busy)
        self._config_area.setEnabled(not busy)
