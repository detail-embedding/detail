"""Every module form announces a change of any of its inputs (``ConfigWidget.changed``).

**The class: a control that shows what a form said once, and is never told it changed.** A
launch window greys **Run** with the form's own reason (``validation_error``) and gives
it back when the reason clears (#287). It can only do that if it hears every change. A
form whose input changes without the window hearing leaves Run greyed with a reason that
no longer holds, and a greyed button cannot be clicked to find out: the user is stuck
in a form that is right.

Nothing is wrong at the line where such a bug is written. A new row is added to a form
and works; only the window's Run stops following it.

**How it is held.** No form connects its inputs. ``ConfigForm.finish`` does it for every
form hosted by a ``ConfigWidget`` (``forms.watch_inputs``): each widget below the form
that announces an edit by a signal of ``forms._CHANGE_SIGNALS`` is connected to the
form's ``changed``, once. So the two ways a form can fall out are a form that never calls
``finish``, and a form that builds rows after its last ``finish``. This guard builds
every registered form, changes each input in turn and requires ``changed`` each time,
and requires that every input is connected after each change (which is when a form
rebuilds its rows). Both ways out have a negative case below.

What it does not see: a form whose validity changes with no input changing (the querying
form's behaviors, set in a dialog). Such a form emits ``changed`` itself, and the window
reads the form again when it becomes the active window.
"""

from __future__ import annotations

import pytest

pytest.importorskip("PyQt6")

from PyQt6 import sip  # noqa: E402
from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtWidgets import QAbstractButton  # noqa: E402
from PyQt6.QtWidgets import QAbstractSpinBox  # noqa: E402
from PyQt6.QtWidgets import QCheckBox  # noqa: E402
from PyQt6.QtWidgets import QComboBox  # noqa: E402
from PyQt6.QtWidgets import QDoubleSpinBox  # noqa: E402
from PyQt6.QtWidgets import QLineEdit  # noqa: E402
from PyQt6.QtWidgets import QListWidget  # noqa: E402
from PyQt6.QtWidgets import QListWidgetItem  # noqa: E402
from PyQt6.QtWidgets import QPlainTextEdit  # noqa: E402
from PyQt6.QtWidgets import QScrollBar  # noqa: E402
from PyQt6.QtWidgets import QSpinBox  # noqa: E402
from PyQt6.QtWidgets import QTextEdit  # noqa: E402
from PyQt6.QtWidgets import QWidget  # noqa: E402

from detail.api._runner_modules import PIPELINE_RUNNERS  # noqa: E402
from detail.api.experiment import Experiment  # noqa: E402
from detail.executor.runners import import_runner_modules  # noqa: E402
from detail.gui import forms  # noqa: E402
from detail.gui import modules as _gui_modules  # noqa: E402,F401 (registers UIs)
from detail.gui.forms import ConfigForm  # noqa: E402
from detail.gui.modules.registry import ANALYSIS_GUI_MODULES  # noqa: E402
from detail.gui.modules.registry import GUI_MODULES  # noqa: E402
from detail.gui.modules.registry import ConfigWidget  # noqa: E402

#: The dynamic property this guard sets on an input it has already changed.
_TRIED = "detail_test_input_tried"

#: An input is changed at most this many times over: a form that rebuilds its rows on
#: every change must still come to an end.
_MAX_CHANGES = 400


def _all_forms() -> dict[str, object]:
    import_runner_modules(PIPELINE_RUNNERS)  # populate TRACKERS (tracking's knob rows)
    return {**GUI_MODULES, **ANALYSIS_GUI_MODULES}


def _announces(widget: QWidget) -> bool:
    """Whether ``widget`` is an input the change-signal table knows: it has one of the
    table's signals, and is not a scroll bar (a list being scrolled is not an edit)."""
    if isinstance(widget, QScrollBar):
        return False
    return any(
        hasattr(getattr(widget, name, None), "connect")
        for name in forms._CHANGE_SIGNALS
    )


def _inside_another_input(widget: QWidget) -> bool:
    """A spin box's or an editable combo's own line edit: part of that input, changed
    through it."""
    parent = widget.parentWidget()
    return isinstance(widget, QLineEdit) and isinstance(
        parent, (QAbstractSpinBox, QComboBox)
    )


def _other_index(combo: QComboBox) -> int | None:
    """An item of ``combo`` that can be chosen and is not the current one."""
    model = combo.model()
    for index in range(combo.count()):
        if index == combo.currentIndex():
            continue
        if model.flags(model.index(index, 0)) & Qt.ItemFlag.ItemIsEnabled:
            return index
    return None


def _change(widget: QWidget) -> bool:
    """Change ``widget``'s value as a user's edit would, if this guard knows how.

    Returns whether it changed. A widget it cannot change (a push button, a one-item
    combo, a composite row, which is changed through the inputs inside it) is left alone:
    that it is *connected* is still checked, by :func:`_unwatched`.
    """
    if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
        if widget.minimum() == widget.maximum():
            return False
        low = widget.value() == widget.minimum()
        widget.setValue(widget.maximum() if low else widget.minimum())
        return True
    if isinstance(widget, QAbstractButton):
        if not widget.isCheckable() or widget.autoExclusive():
            return False
        widget.toggle()
        return True
    if isinstance(widget, QComboBox):
        other = _other_index(widget)
        if other is None:
            return False
        widget.setCurrentIndex(other)
        return True
    if isinstance(widget, QLineEdit):
        if _inside_another_input(widget):
            return False
        widget.setText(widget.text() + "1")
        return True
    if isinstance(widget, (QTextEdit, QPlainTextEdit)):
        widget.setPlainText(widget.toPlainText() + "1")
        return True
    if isinstance(widget, QListWidget):
        for row in range(widget.count()):
            item = widget.item(row)
            if item.flags() & Qt.ItemFlag.ItemIsUserCheckable:
                ticked = item.checkState() == Qt.CheckState.Checked
                item.setCheckState(
                    Qt.CheckState.Unchecked if ticked else Qt.CheckState.Checked
                )
                return True
        return False
    return False


def _inputs(form: QWidget) -> list[QWidget]:
    return [
        widget
        for widget in form.findChildren(QWidget)
        if not sip.isdeleted(widget) and _announces(widget)
    ]


def _name(widget: QWidget) -> str:
    text = getattr(widget, "text", None)
    said = text() if callable(text) and not isinstance(widget, QLineEdit) else ""
    return f"{type(widget).__name__}({said!r})" if said else type(widget).__name__


def _unwatched(form: QWidget) -> list[str]:
    """The inputs below ``form`` that are not connected to its ``changed``."""
    return [
        _name(widget) for widget in _inputs(form) if not widget.property(forms._WATCHED)
    ]


def unannounced_changes(
    form: ConfigWidget, changed_kinds: set[type] | None = None
) -> list[str]:
    """What is wrong with ``form``, as one line for each input: an input that is not
    connected to ``changed``, when the form is built and after each change (a form may
    rebuild its rows on one); and an input whose change did not fire ``changed``.

    Each input the change-signal table knows is changed once, in turn. A form that
    replaces its rows gets its new inputs changed too. ``changed_kinds`` collects the
    class of every input that was changed.
    """
    fired: list[bool] = []
    form.changed.connect(lambda: fired.append(True))
    problems = [f"not connected when built: {name}" for name in _unwatched(form)]
    for _ in range(_MAX_CHANGES):
        untried = [w for w in _inputs(form) if not w.property(_TRIED)]
        if not untried:
            break
        widget = untried[0]
        widget.setProperty(_TRIED, True)
        name = _name(widget)
        fired.clear()
        if not _change(widget):
            continue
        if changed_kinds is not None:
            changed_kinds.add(type(widget))
        if not fired:
            problems.append(f"changed without the form saying so: {name}")
        problems += [
            f"not connected after {name} changed: {other}" for other in _unwatched(form)
        ]
    else:
        problems.append(f"still building new inputs after {_MAX_CHANGES} changes")
    return sorted(set(problems))


# --------------------------------------------------------------------------- #
# every registered form
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("form_id", sorted(_all_forms()))
def test_every_input_of_a_module_form_announces_its_change(qapp, tmp_path, form_id):
    form = _all_forms()[form_id].config_widget()
    form.on_experiment_set(Experiment.create("p", tmp_path))
    assert isinstance(form, ConfigWidget)
    assert _inputs(form), f"{form_id}: the guard found no input to change"
    assert unannounced_changes(form) == []


def test_the_guard_changes_inputs_of_every_kind_it_knows(qapp, tmp_path):
    """Not vacuous: across the registered forms it changes spin boxes, tick boxes,
    combos and line edits. A guard that could change none of them would pass over
    every form."""
    changed: set[type] = set()
    for form_id, ui in _all_forms().items():
        form = ui.config_widget()
        form.on_experiment_set(Experiment.create("p", tmp_path / form_id))
        unannounced_changes(form, changed)
    known = (QSpinBox, QDoubleSpinBox, QCheckBox, QComboBox, QLineEdit)
    kinds = {base for cls in changed for base in known if issubclass(cls, base)}
    assert kinds == set(known)


def test_the_temporal_clustering_form_announces_its_changes(qapp):
    """The one form that never called ``finish``: it does now, so its inputs are
    connected like every other form's."""
    form = ANALYSIS_GUI_MODULES["temporal_clustering"].config_widget()
    fired = []
    form.changed.connect(lambda: fired.append(True))
    assert _unwatched(form) == []
    track = form._fields["track_id"]
    assert _change(track) and fired


def test_a_tick_list_announces_its_ticks(qapp):
    """An analysis form's upstream picker is a list of tick boxes, whose signal is
    ``itemChanged``: in the change-signal table, so its ticks are heard."""
    assert "itemChanged" in forms._CHANGE_SIGNALS
    form = _Finished()
    picker = QListWidget()
    item = QListWidgetItem("settings 1")
    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
    item.setCheckState(Qt.CheckState.Unchecked)
    picker.addItem(item)
    form.rows.addRow("Upstream:", picker)
    form.rows.finish()
    fired = []
    form.changed.connect(lambda: fired.append(True))
    item.setCheckState(Qt.CheckState.Checked)
    assert fired


# --------------------------------------------------------------------------- #
# the negative cases: the two ways a form falls out
# --------------------------------------------------------------------------- #
class _Finished(ConfigWidget):
    """A stand-in form built the way every module form is."""

    def __init__(self) -> None:
        super().__init__()
        self.rows = ConfigForm(self)
        self.count = QSpinBox()
        self.rows.addRow("Count:", self.count)
        self.rows.finish()

    def config(self) -> dict:
        return {"count": self.count.value()}


class _NeverFinished(ConfigWidget):
    """A stand-in form that never calls ``finish``: nothing connects its inputs."""

    def __init__(self) -> None:
        super().__init__()
        self.rows = ConfigForm(self)
        self.count = QSpinBox()
        self.rows.addRow("Count:", self.count)

    def config(self) -> dict:
        return {"count": self.count.value()}


class _GrowsAfterFinish(_Finished):
    """A stand-in form that adds a row when its tick box is ticked, and does not call
    ``finish`` again."""

    def __init__(self) -> None:
        super().__init__()
        self.more = QCheckBox("More")
        self.rows.addRow("", self.more)
        self.rows.finish()
        self.more.toggled.connect(self._add_row)

    def _add_row(self) -> None:
        self.rows.addRow("Extra:", QDoubleSpinBox())


def test_a_form_built_like_every_other_passes(qapp):
    assert unannounced_changes(_Finished()) == []


def test_the_guard_would_catch_a_form_that_never_calls_finish(qapp):
    """Registered as a module's form would be, and swept the way the forms above are."""
    problems = unannounced_changes(_NeverFinished())
    assert "not connected when built: QSpinBox" in problems
    assert "changed without the form saying so: QSpinBox" in problems


def test_the_guard_would_catch_a_row_added_after_the_last_finish(qapp):
    problems = unannounced_changes(_GrowsAfterFinish())
    assert "not connected after QCheckBox('More') changed: QDoubleSpinBox" in problems
    assert "changed without the form saying so: QDoubleSpinBox" in problems


def test_finishing_again_connects_only_the_new_rows(qapp):
    """Once for each widget: a form that calls ``finish`` after every rebuild (tracking,
    on a change of tracker) does not make one edit fire once more for each rebuild."""
    form = _Finished()
    form.rows.finish()
    form.rows.finish()
    fired = []
    form.changed.connect(lambda: fired.append(True))
    form.count.setValue(3)
    assert len(fired) == 1
    late = QSpinBox()
    form.rows.addRow("Late:", late)
    form.rows.finish()
    fired.clear()
    late.setValue(2)
    assert len(fired) == 1


def test_a_form_that_is_not_a_modules_is_left_alone(qapp):
    """``finish`` connects the inputs of a ``ConfigWidget`` only: a dialog's form (the
    fit windows) has no ``changed`` to fire."""
    host = QWidget()
    rows = ConfigForm(host)
    box = QSpinBox()
    rows.addRow("Count:", box)
    rows.finish()
    assert not box.property(forms._WATCHED)
