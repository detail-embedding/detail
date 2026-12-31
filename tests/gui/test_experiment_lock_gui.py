"""The experiment lock in the app: refusal, left-open confirmation, lost hold, quit (#192).

The app takes the experiment it opens in one place, ``MainWindow._activate_experiment``. A
refusal there must leave everything on screen as it was, through every door: the rail, Home,
an Active processes row and a Distill launch. A second computer is ``tests/lock_stand_in.py``.

**The class: work that must stop when something happens, stopped only after a modal box
about it is answered.** The box waits for a person, and the case it reports (another computer
took the experiment by force) is the one where nobody is at this computer. The app said
*Experiment taken over* first and cancelled its import queue afterwards, so an import went on
copying video into the other computer's experiment until someone came back (found reviewing
#267). What writes is stopped first; the box comes after.

Message boxes are answered by patching ``QMessageBox.exec`` and clicking a button of the box
the patch captures; each captured box is also rendered to a picture for the change's author
to read (``gui-surface-change``).
"""

import logging
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QMessageBox  # noqa: E402
from PyQt6.QtWidgets import QTreeWidgetItem  # noqa: E402

from detail.api.experiment import Experiment  # noqa: E402
from detail.gui import app as gui_app  # noqa: E402
from detail.gui import pages as gui_pages  # noqa: E402
from detail.gui.app import MainWindow  # noqa: E402
from detail.storage import experiment_lock as el  # noqa: E402
from detail.storage import locations  # noqa: E402
from tests import lock_stand_in as other  # noqa: E402
from tests.gui.conftest import pump_for  # noqa: E402
from tests.gui.conftest import drain_busy_calls  # noqa: E402

#: Where the rendered boxes go, when the author asks for them.
_RENDER_DIR = os.environ.get("DETAIL_LOCK_RENDER_DIR")
#: A status check's answer that this computer no longer holds the experiment. The code fact
#: is not this file's subject (``test_status_notices.py``): ``None`` is "not read".
_HOLD_LOST = gui_app.StatusFacts(held=False, code_changed=None)


@pytest.fixture(autouse=True)
def _no_holds_left_behind():
    yield
    other.forget_holds()


@pytest.fixture
def boxes(monkeypatch, qapp):
    """Capture every ``QMessageBox`` the app builds or calls, and answer it.

    ``boxes.answer`` maps a window title to the text of the button to click; a box whose
    title has no answer gets its default (escape) button, as closing it would.
    """
    seen = SimpleNamespace(built=[], static=[], answer={})

    def fake_exec(box):
        title = box.windowTitle()
        seen.built.append((title, box.text(), [b.text() for b in box.buttons()]))
        if _RENDER_DIR:
            box.show()
            qapp.processEvents()
            name = "".join(c if c.isalnum() else "_" for c in title)[:40]
            box.grab().save(str(Path(_RENDER_DIR) / f"{len(seen.built)}_{name}.png"))
            box.hide()
        wanted = seen.answer.get(title)
        for button in box.buttons():
            if wanted is not None and button.text().replace("&", "") == wanted:
                button.click()
                return 0
        box.escapeButton().click()
        return 0

    monkeypatch.setattr(QMessageBox, "exec", fake_exec)
    for kind in ("warning", "critical"):
        monkeypatch.setattr(
            QMessageBox,
            kind,
            lambda parent, title, text, *a, _k=kind, **k: seen.static.append(
                (_k, title, text)
            ),
        )
    return seen


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(locations, "experiments_root", lambda: tmp_path)
    made = MainWindow()
    made._status_timer.stop()  # each test starts its own check
    yield made
    made._status_timer.stop()


@pytest.fixture
def mine(window, tmp_path):
    """An experiment this app has open."""
    experiment = Experiment.create("mine", tmp_path)
    assert window._open_experiment(Experiment(experiment.dir)) is True
    return experiment


@pytest.fixture
def theirs(tmp_path):
    """An experiment another computer has in use."""
    experiment = Experiment.create("theirs", tmp_path)
    experiment.add_recording("rec")
    experiment.close()  # this process lets go; its other holds (the app's) stay
    other.other_takes_over(experiment.dir, age=5)
    return Experiment(experiment.dir)


def _on_screen(window):
    return (
        window._experiment.dir if window._experiment is not None else None,
        window._content.widget(0),
        window._rail,
        window._tree.topLevelItemCount(),
    )


def _held_by(experiment) -> str:
    return el._read_lock_file(el._lock_path(Path(experiment.dir)))["computer_id"]


# --- in use elsewhere ----------------------------------------------------------- #
def test_an_experiment_in_use_elsewhere_is_refused_and_nothing_changes(
    window, mine, theirs, boxes
):
    before = _on_screen(window)
    assert window._activate_experiment(theirs) is False
    assert _on_screen(window) == before
    [(title, text, buttons)] = boxes.built
    assert title == "Experiment in use"
    assert text.startswith("This experiment is in use on other-pc since")
    assert "Take over anyway…" in buttons
    assert _held_by(theirs) == other.OTHER_ID
    assert el.held_here(mine.dir), "the open experiment was let go of"


def _item(kind, payload) -> QTreeWidgetItem:
    item = QTreeWidgetItem([kind])
    item.setData(0, gui_app._ROLE, (kind, payload))
    return item


def _doors(window, theirs):
    """Every way into an experiment that is not the active one."""
    for kind in sorted(gui_app._EXPERIMENT_NODE_KINDS):
        yield f"rail:{kind}", lambda k=kind: window._navigate(_item(k, theirs))
    item_kinds = gui_app._EXPERIMENT_ITEM_KINDS | gui_app._EXPERIMENT_UNREADABLE_KINDS
    for kind in sorted(item_kinds):
        yield f"rail:{kind}", lambda k=kind: window._navigate(
            _item(k, (theirs, "some_id"))
        )
    yield "home", lambda: window._open_experiment(theirs)
    row = SimpleNamespace(experiment_dir=theirs.dir, kind="run", run_id="run_001")
    yield "active processes row", lambda: window._open_active_run(row)
    handle = SimpleNamespace(experiment=theirs, id="distill_001")
    yield "distill launch", lambda: window._on_distill_launched(handle)


def test_every_door_into_a_refused_experiment_leaves_the_screen_as_it_was(
    window, mine, theirs, boxes
):
    doors = list(_doors(window, theirs))
    assert len(doors) == 18, [name for name, _go in doors]
    for name, go in doors:
        before = _on_screen(window)
        shown = len(boxes.built)
        go()
        assert _on_screen(window) == before, f"{name}: the screen changed"
        assert len(boxes.built) == shown + 1, f"{name}: no refusal was shown"
        assert boxes.built[-1][0] == "Experiment in use", name
    assert _held_by(theirs) == other.OTHER_ID


def test_the_navigation_kinds_are_the_ones_whose_branch_shows_an_experiment():
    """Guard the sweep above: `_navigate` takes the experiment for exactly the kinds that
    show one. A kind added to the dispatcher but not to the three sets would show its page
    without taking the experiment."""
    import inspect

    source = inspect.getsource(MainWindow._navigate)
    kinds = set()
    for line in source.splitlines():
        line = line.strip()
        if line.startswith(("if kind ==", "elif kind ==")):
            compared = line.split("==", 1)[1].strip().rstrip(":")
            if compared.startswith("gui_sections."):
                kinds.add(getattr(gui_app.gui_sections, compared.split(".", 1)[1]))
            else:
                kinds.add(compared.strip('"'))
    experiment_kinds = (
        gui_app._EXPERIMENT_NODE_KINDS
        | gui_app._EXPERIMENT_ITEM_KINDS
        | gui_app._EXPERIMENT_UNREADABLE_KINDS
    )
    assert kinds - experiment_kinds == {"tool", "tool_run"}, kinds - experiment_kinds
    assert experiment_kinds <= kinds


# --- left open ------------------------------------------------------------------ #
def test_a_left_open_experiment_asks_first_and_cancel_changes_nothing(
    window, mine, theirs, boxes
):
    other.other_takes_over(theirs.dir, age=3600)
    before = _on_screen(window)
    assert window._activate_experiment(theirs) is False  # closing the box means Cancel
    [(title, text, buttons)] = boxes.built
    assert title == "Experiment left open on other-pc"
    assert text.startswith("Detail on other-pc opened this experiment at")
    assert sorted(buttons) == ["Cancel", "Open here"]
    assert _on_screen(window) == before
    assert _held_by(theirs) == other.OTHER_ID


def test_open_here_takes_a_left_open_experiment(window, mine, theirs, boxes):
    other.other_takes_over(theirs.dir, age=3600)
    boxes.answer["Experiment left open on other-pc"] = "Open here"
    assert window._open_experiment(theirs) is True
    assert window._experiment.dir == theirs.dir
    assert _held_by(theirs) == el.computer_id()
    assert isinstance(window._content.widget(0), gui_pages.ExperimentOverviewPage)


# --- taking over an experiment still in use -------------------------------------- #
def test_take_over_anyway_asks_again_with_the_runs_then_waits_and_opens(
    window, mine, theirs, boxes, monkeypatch
):
    from detail.storage import distill_runs as distill_store

    other.other_takes_over(theirs.dir, age=5, kind="coordinator")
    distill_store.write_run(
        theirs.dir,
        "distill_001",
        {
            "id": "distill_001",
            "status": "running",
            "created_at": "2026-01-01T09:14:00Z",
        },
    )
    monkeypatch.setattr(el, "LOCK_FORCE_WAIT_S", 0.3)
    boxes.answer["Experiment in use"] = "Take over anyway…"

    # Asked again, and the default is Cancel: nothing is taken.
    assert window._activate_experiment(theirs) is False
    assert [title for title, _t, _b in boxes.built] == [
        "Experiment in use",
        "Take over from other-pc?",
    ]
    question = boxes.built[-1][1]
    assert "These runs are in progress there and will be stopped:" in question
    assert ", started " in question
    assert _held_by(theirs) == other.OTHER_ID

    boxes.answer["Take over from other-pc?"] = "Take over"
    assert window._open_experiment(theirs) is True
    assert window._experiment.dir == theirs.dir
    assert _held_by(theirs) == el.computer_id()


# --- a hold that is lost ---------------------------------------------------------- #
def test_a_lost_hold_is_said_and_returns_to_the_experiments_list(
    qapp, window, mine, boxes, monkeypatch
):
    asked = []
    monkeypatch.setattr(MainWindow, "_may_leave", lambda self: asked.append(1) or True)
    other.other_takes_over(mine.dir)
    lock_before = other.tree_bytes(el.lock_dir(mine.dir))

    window._check_status()  # one check
    for _ in range(300):
        if window._experiment is None:
            break
        pump_for(qapp, 10)
    assert window._experiment is None, "the app never noticed the take-over"
    [(kind, title, text)] = boxes.static
    assert (kind, title) == ("warning", "Experiment taken over")
    assert "taken over by other-pc" in text
    assert isinstance(window._content.widget(0), gui_pages.HomePage)
    assert window._rail is None
    assert asked == [], "it asked about unsaved edits, whose save would be refused"
    assert (
        other.tree_bytes(el.lock_dir(mine.dir)) == lock_before
    ), "it wrote after losing"


def test_a_lost_hold_stops_this_computers_writers_before_it_says_so(
    window, mine, monkeypatch
):
    """The box is modal, and nobody may be at this computer to answer it: that is when
    another computer takes an experiment by force. Stopping the import only after the box
    was answered left it copying video into the other computer's experiment until someone
    came back, long past the wait a forced take-over gives it."""
    from PyQt6.QtCore import QObject
    from PyQt6.QtCore import pyqtSignal

    class Importing(QObject):
        idle = pyqtSignal()
        active = True
        cancelled = False

        def cancel(self):
            self.cancelled = True

    importing = Importing()
    window._import_queue = importing
    previews = []
    monkeypatch.setattr(MainWindow, "_stop_previews", lambda self: previews.append(1))
    when_told = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda *a, **k: when_told.append((importing.cancelled, bool(previews))),
    )
    other.other_takes_over(mine.dir)

    window._on_status_facts(mine.dir, _HOLD_LOST)

    assert when_told == [(True, True)], "it said so before it stopped writing"


def test_a_check_that_could_not_see_the_lock_is_not_a_take_over(window, mine, boxes):
    window._on_status_facts(mine.dir, _HOLD_LOST)
    assert window._experiment is not None and boxes.static == []


def test_a_lock_that_could_not_be_read_is_not_a_take_over(window, mine, boxes):
    """A read that failed is no evidence of another computer: `lock_holder` says
    ``unreadable``, and the app does not close the experiment and drop its edits on it. The
    lock module itself waits `UNREADABLE_WAIT_S` before it calls such a hold lost."""
    el._lock_path(mine.dir).write_text("half: written\n", encoding="utf-8")
    assert Experiment.lock_holder(mine.dir).state == "unreadable"
    window._on_status_facts(mine.dir, _HOLD_LOST)
    assert window._experiment is not None and boxes.static == []


def test_an_answer_about_an_experiment_since_left_is_ignored(window, mine, boxes):
    window._on_status_facts(Path("/somewhere/else"), _HOLD_LOST)
    assert window._experiment is not None and boxes.static == []


def test_status_facts_reads_the_hold(tmp_path, monkeypatch, caplog):
    experiment = Experiment.create("study", tmp_path)
    assert gui_app._status_facts(experiment.dir).held is True
    other.other_takes_over(experiment.dir)
    assert gui_app._status_facts(experiment.dir).held is False
    assert gui_app._status_facts(None).held is None

    def boom(_dir):
        raise OSError("the drive went away")

    monkeypatch.setattr(el, "held_here", boom)
    with caplog.at_level(logging.ERROR):
        assert gui_app._status_facts(experiment.dir).held is None
    assert "could not read the hold" in caplog.text


# --- no machine id, switching and quitting ---------------------------------------- #
def test_no_machine_id_is_said_and_nothing_opens(window, tmp_path, boxes, monkeypatch):
    experiment = Experiment.create("study", tmp_path)
    experiment.close()
    other.forget_holds()
    monkeypatch.delenv(el.COMPUTER_ID_ENV)
    monkeypatch.setattr(el, "MACHINE_ID_SOURCES", (str(tmp_path / "missing"),))
    monkeypatch.setattr(el, "_machine_computer_id", None)
    assert window._activate_experiment(Experiment(experiment.dir)) is False
    [(kind, title, text)] = boxes.static
    assert (kind, title) == ("critical", "Cannot open the experiment")
    assert "cannot tell which computer this is" in text
    assert window._experiment is None


def test_switching_experiments_lets_go_of_the_one_it_leaves(window, mine, tmp_path):
    second = Experiment.create("second", tmp_path)
    second.close()
    assert window._open_experiment(Experiment(second.dir)) is True
    assert not el.held_here(mine.dir)
    assert el._read_lock_file(el._lock_path(mine.dir))["released"] is True
    assert el.held_here(second.dir)


def _importing():
    """A stand-in import queue with an import running, whose end the test decides."""
    from PyQt6.QtCore import QObject
    from PyQt6.QtCore import pyqtSignal

    class Importing(QObject):
        idle = pyqtSignal()
        active = True

    return Importing()


def test_an_experiment_left_mid_import_is_let_go_of_when_the_import_ends(
    window, mine, tmp_path
):
    """The import keeps writing, so the experiment stays held until it ends; then nothing
    here is using it, and another computer must be able to open it."""
    importing = _importing()
    window._import_queue = importing
    second = Experiment.create("second", tmp_path)
    second.close()
    assert window._open_experiment(Experiment(second.dir)) is True
    assert el.held_here(mine.dir), "let go of while its import was still writing"
    importing.idle.emit()
    assert not el.held_here(mine.dir), "still held after its import ended"
    assert el._read_lock_file(el._lock_path(mine.dir))["released"] is True


def test_coming_back_before_the_import_ends_keeps_the_experiment(
    window, mine, tmp_path
):
    importing = _importing()
    window._import_queue = importing
    second = Experiment.create("second", tmp_path)
    second.close()
    assert window._open_experiment(Experiment(second.dir)) is True
    assert window._open_experiment(Experiment(mine.dir)) is True
    importing.idle.emit()
    assert el.held_here(mine.dir), "the open experiment was let go of"


def test_no_machine_id_on_new_experiment_is_said_not_raised(
    window, tmp_path, boxes, monkeypatch
):
    """`Experiment.create` takes the new experiment, which needs the machine id; its refusal
    escaped Home's slot as a traceback."""
    from PyQt6.QtWidgets import QDialog

    monkeypatch.delenv(el.COMPUTER_ID_ENV)
    monkeypatch.setattr(el, "MACHINE_ID_SOURCES", (str(tmp_path / "missing"),))
    monkeypatch.setattr(el, "_machine_computer_id", None)
    monkeypatch.setattr(
        gui_pages.NewExperimentDialog,
        "exec",
        lambda self: QDialog.DialogCode.Accepted,
    )
    monkeypatch.setattr(gui_pages.NewExperimentDialog, "values", lambda self: ("s", ""))
    home = window._content.widget(0)
    assert isinstance(home, gui_pages.HomePage)
    home._new_experiment()
    [(kind, title, text)] = boxes.static
    assert (kind, title) == ("critical", "New experiment")
    assert "cannot tell which computer this is" in text
    assert window._experiment is None


def test_quitting_releases_the_open_experiment(window, mine, boxes):
    assert el._read_lock_file(el._lock_path(mine.dir))["released"] is False
    window.close()
    assert el._read_lock_file(el._lock_path(mine.dir))["released"] is True
    assert not el.held_here(mine.dir)


def test_delete_experiment_says_who_has_it_and_deletes_nothing(
    qapp, window, mine, boxes, monkeypatch
):
    """The overview is still on screen for the seconds before the app notices a take-over.
    Delete experiment there is refused in words, not as a traceback out of the slot."""
    page = window._content.widget(0)
    assert isinstance(page, gui_pages.ExperimentOverviewPage)
    other.other_takes_over(mine.dir)
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes
    )
    deleted = []
    page._on_deleted = lambda: deleted.append(1)

    page._delete_experiment()
    drain_busy_calls(qapp)

    # The app's own check may answer meanwhile, with its box about the take-over.
    [(kind, text)] = [(k, x) for k, t, x in boxes.static if t == "Delete experiment"]
    assert kind == "critical"
    assert "in use on other-pc" in text
    assert mine.dir.is_dir() and deleted == []


def test_home_and_active_processes_take_nothing(window, theirs, tmp_path):
    before = other.tree_bytes(theirs.dir)
    window._switch_mode("home")
    window._switch_mode("runs")
    assert other.tree_bytes(theirs.dir) == before
    assert not el.held_here(theirs.dir)


def test_the_app_names_its_process_before_the_window_is_built():
    import inspect

    from detail.gui import __main__ as entry

    source = inspect.getsource(entry.main)
    assert 'experiment_lock.set_process_kind("app")' in source
    assert source.index("set_process_kind") < source.index("MainWindow()")
