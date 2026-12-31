"""A run's page while the run waits in the job queue (``DESIGN_PLAN.md`` §15 *The job
queue in the API, the CLI and the app*, the table **In the app**; ``gui/run_queue.py``).

Every run page carries the queue's line for its run, :class:`QueueRunRow`: why the run
waits and where it is in the queue, **Remove from queue** and **Pause** or **Resume**.
The page's own cancel button is greyed while nothing of the run has started.

**The classes these hold.**

- *A capability that reached one page of six.* The row is built by two scaffolds for six
  pages, each of which names its run's kind itself. Every test that can be is run over
  all six kinds, and the six are checked against the kinds the queue lists and against
  the pages built on the fit scaffold, so a seventh run page is met here the day it is
  written.
- *A request sent inside a click.* Each button's request may wait ten seconds for the
  scheduler. Each is spied at its point of use and must run on another thread.
- *A remove that leaves a page on a run that is gone.* A run whose record the launch
  created is deleted with its entry, and the page is left; a retry's entry is dropped,
  its record put back, and the page stays and reads it again. Both are followed to what
  the page then shows.
- *A stream of a run whose record was deleted under it.* A page streams its run while
  the run waits. The record of a removed run is gone at the stream's next read, and
  that must end the stream, not raise on its thread (``gui/workers.py::_RECORD_GONE``).

No test here starts a scheduler: the queue file is written as a scheduler would have
left it (``tests/queue_files.py``), with entries the one builder of an entry made
(``tests/queue_stand_in.py``). ``tests/gui/test_run_queue_scheduler.py`` is the same page
against a real scheduler.

The pictures are written to ``DETAIL_QUEUE_RENDER_DIR`` when it is set, for the change's
author to read (``gui-surface-change``).
"""

from __future__ import annotations

import logging
import os
import shutil
import threading
from pathlib import Path

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QLabel  # noqa: E402
from PyQt6.QtWidgets import QMessageBox  # noqa: E402
from PyQt6.QtWidgets import QPushButton  # noqa: E402

from detail.api import queue as api_queue  # noqa: E402
from detail.api.experiment import Experiment  # noqa: E402
from detail.core.errors import QueueNotAnsweringError  # noqa: E402
from detail.core.errors import QueueRefusedError  # noqa: E402
from detail.gui import app as gui_app  # noqa: E402
from detail.gui import pages as gui_pages  # noqa: E402
from detail.gui import requirements  # noqa: E402
from detail.gui import run_queue  # noqa: E402
from detail.gui import workers  # noqa: E402
from detail.gui.app import MainWindow  # noqa: E402
from detail.gui.run_queue import QueueRunRow  # noqa: E402
from detail.storage import experiment_lock  # noqa: E402
from detail.storage import locations  # noqa: E402
from detail.storage import queue_store  # noqa: E402
from detail.storage import runs as runs_store  # noqa: E402
from tests import lock_stand_in  # noqa: E402
from tests import queue_files  # noqa: E402
from tests import queue_stand_in  # noqa: E402
from tests import waits  # noqa: E402
from tests.gui.conftest import drain_busy_calls  # noqa: E402
from tests.gui.conftest import drain_until  # noqa: E402

#: The sentences, typed here so a change of wording fails a test.
WAITING_LINE = "waiting for a GPU · number 1 in the queue"
NOTHING_STARTED = "Nothing has started yet; Remove from queue takes it out."
NOT_IN_QUEUE = "This run is not in the queue."
NOT_PAUSABLE = "Only work in the queue can be paused."
CUT_OFF_TEXT = "cut off by a restart; resume it to run it again"

#: Where the rendered pages go, when the author asks for them.
_RENDER_DIR = os.environ.get("DETAIL_QUEUE_RENDER_DIR")

#: A run's kind in ``api/active.py::RUN_KINDS`` → its page, that page's own cancel
#: button, and the opener of the shell that shows it.
_PAGES = {
    "run": (gui_pages.RunDetailPage, "Cancel run", "_open_run"),
    "analysis_run": (
        gui_pages.AnalysisRunDetailPage,
        "Cancel analysis",
        "_open_analysis_run",
    ),
    "dataset": (gui_pages.DatasetDetailPage, "Cancel dataset", "_open_dataset"),
    "export": (gui_pages.ExportRunDetailPage, "Cancel export", "_open_export_run"),
    "model": (gui_pages.ModelDetailPage, "Cancel model", "_open_model"),
    "distill": (gui_pages.DistillRunDetail, "Cancel distill", "_open_distill_run"),
}
KINDS = sorted(_PAGES)

#: A run's kind → the page the shell shows once a run of that kind is deleted.
_INDEX = {
    "run": "ExperimentRunsPage",
    "analysis_run": "ExperimentAnalysisPage",
    "dataset": "DatasetsPage",
    "model": "ModelsPage",
    "distill": "ModelsPage",
}


@pytest.fixture(autouse=True)
def _no_holds_left_behind():
    yield
    lock_stand_in.forget_holds()


@pytest.fixture
def experiment(tmp_path) -> Experiment:
    """An experiment this process holds, with two recordings."""
    made = Experiment.create("open_field", tmp_path)
    for recording_id in ("recording_001", "recording_002"):
        made.create_recording(recording_id)
    return made


# --- a run of each kind, as its launch left it, and its entry ----------------------- #
def _a_run(experiment, kind: str, status: str = "pending") -> tuple[str, dict]:
    """A run of that kind whose record says ``status``, and the entry its launch added
    for it. Returns the run's id and the entry."""
    recordings = ("recording_001", "recording_002")
    if kind == "run":
        queue_files.processing_run(
            experiment, "run_014", recordings, status=status, module_id="detection"
        )
        return "run_014", queue_stand_in.run_entry(
            experiment.dir, recordings, run_id="run_014"
        )
    if kind == "distill":
        queue_files.distill_run(
            experiment,
            "distill_002",
            status=status,
            stages={"label": {"status": "pending"}, "train": {"status": "pending"}},
        )
        return "distill_002", queue_stand_in.run_entry(
            experiment.dir,
            run_id="distill_002",
            module_id="distill",
            entry_kind="distill",
            pieces=(("label", None, 1), ("train", None, 1)),
        )
    job_kind = next(
        name for name, row in queue_files.JOB_KINDS.items() if row[4] == kind
    )
    run_id = f"{job_kind}_003"
    more = {"name": run_id, "created_at": "2026-01-01T00:00:00Z"}
    if job_kind == "analysis":
        more.update(module_id="location_export", recording_ids=list(recordings))
    queue_files.job_run(experiment, job_kind, run_id, status, **more)
    return run_id, queue_files.job_entry(experiment, job_kind, run_id)


def _set_status(experiment, kind: str, run_id: str, status: str) -> None:
    """Write ``status`` into the run's record, and its ``job.json`` when it has one."""
    if kind == "run":
        record = runs_store.read_run(experiment.dir, run_id)
        runs_store.write_run(experiment.dir, run_id, {**record, "status": status})
        return
    if kind == "distill":
        queue_files.distill_run(experiment, run_id, status=status)
        return
    job_kind = next(
        name for name, row in queue_files.JOB_KINDS.items() if row[4] == kind
    )
    record = queue_files.job_record(experiment, job_kind, run_id)
    kept = {
        key: value
        for key, value in record.items()
        if key not in ("id", "status", "schema_version")
    }
    queue_files.job_run(experiment, job_kind, run_id, status, **kept)


def _every_piece(entry: dict, **members) -> dict:
    """``pieces=`` for ``queue_files.listed``: ``members`` on every piece of the entry."""
    return {
        piece["key"]: dict(members)
        for step in entry["steps"]
        for piece in step["pieces"]
    }


def _first_piece(entry: dict, **members) -> dict:
    return {entry["steps"][0]["pieces"][0]["key"]: dict(members)}


def _running(entry: dict) -> dict:
    """The entry with its first piece running, as the scheduler lists it: its other
    pieces still wait, and the entry says for what."""
    return queue_files.listed(
        entry,
        state="running",
        pieces=_first_piece(entry, state="running", gpus=[0]),
        waiting_for={"code": "gpu", "text": "waiting for a GPU"},
        status_text="detection · 0 of 2",
    )


def _cut_off(entry: dict) -> dict:
    """The entry as a restart left it: its first piece cut off, the entry paused."""
    reason = {"code": "cut_off", "text": CUT_OFF_TEXT}
    return queue_files.listed(
        entry,
        state="cut_off",
        pieces=_first_piece(entry, state="cut_off"),
        paused=True,
        paused_reason="restart",
        waiting_for=reason,
        status_text=CUT_OFF_TEXT,
    )


# --- the page, shown, with its row read --------------------------------------------- #
def _show(qapp, page, size=(1100, 700)):
    """Show the page as the shell would, and wait for the row's first read."""
    page.resize(*size)
    page.show()
    qapp.processEvents()
    row = page.findChild(QueueRunRow)
    assert row is not None, f"{type(page).__name__} has no line of the job queue"
    drain_until(qapp, lambda: row._read_once)
    row._timer.stop()  # each test starts its own reads (`_read_again`)
    return row


def _page(qapp, experiment, kind: str, run_id: str, *, size=(1100, 700), **more):
    """The run's page, built with no stream of its run unless ``more`` gives one,
    shown, its row read once."""
    page = _PAGES[kind][0](experiment, run_id, **more)
    return page, _show(qapp, page, size)


def _read_again(qapp, row) -> None:
    """One more read of the queue, as the row's timer starts it, landed."""
    drain_until(qapp, lambda: not row._awaited)
    row._read()
    drain_until(qapp, lambda: not row._awaited)
    # What a rebuild of the page added is shown at the event loop's next turn.
    qapp.processEvents()


def _button(widget, text: str) -> QPushButton:
    """The one button under ``widget`` that reads ``text`` and is on the page now."""
    found = [
        button
        for button in widget.findChildren(QPushButton)
        if button.text() == text and button.isVisibleTo(widget)
    ]
    assert len(found) == 1, (text, [b.text() for b in widget.findChildren(QPushButton)])
    return found[0]


def _line(row) -> str:
    """The row's line as it is on screen. It is the whole line wherever it fits."""
    return row._line.text()


def _save(widget, name: str) -> None:
    if _RENDER_DIR:
        Path(_RENDER_DIR).mkdir(parents=True, exist_ok=True)
        assert widget.grab().save(str(Path(_RENDER_DIR) / f"{name}.png"))


# --------------------------------------------------------------------------- #
# the six pages are the six kinds the queue lists
# --------------------------------------------------------------------------- #
def test_every_kind_of_run_the_queue_lists_has_its_page_here():
    assert set(_PAGES) == set(api_queue.STEP_KINDS)
    assert set(gui_pages._ATTACH_ACTIVE) == set(api_queue.STEP_KINDS)
    for name in gui_pages._ATTACH_ACTIVE.values():
        assert callable(getattr(Experiment, name)), name


def test_every_page_built_on_the_fit_scaffold_names_its_run():
    """A page that did not say which run it shows would get no line, and nothing would
    fail. So the scaffold's hook has no default, and each page built on it is here."""
    built_on_it = set(gui_pages._FitDetailPage.__subclasses__())
    here = {page for page, *_ in _PAGES.values()} - {gui_pages.RunDetailPage}
    assert {page for page in built_on_it if page.__module__ == gui_pages.__name__} == (
        here
    )
    for page in here:
        assert "_queue_run" in vars(page), page.__name__
    with pytest.raises(NotImplementedError):
        gui_pages._FitDetailPage._queue_run(object())


# --------------------------------------------------------------------------- #
# the line, and the two buttons, on each of the six pages
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kind", KINDS)
def test_a_waiting_runs_page_says_why_it_waits_and_where(qapp, experiment, kind):
    run_id, entry = _a_run(experiment, kind)
    queue_files.write_queue([queue_files.listed(entry)])

    page, row = _page(qapp, experiment, kind, run_id)

    assert row.isVisibleTo(page)
    assert _line(row) == WAITING_LINE
    remove, pause = _button(row, "Remove from queue"), _button(row, "Pause")
    assert remove.isEnabled() and remove.toolTip() == ""
    assert pause.isEnabled() and pause.toolTip() == ""
    # The page's own cancel button: Remove from queue is the way out of this run.
    cancel = _button(page, _PAGES[kind][1])
    assert not cancel.isEnabled()
    assert cancel.toolTip() == NOTHING_STARTED
    # The row sits under the heading and above the page's own bar.
    assert row.geometry().bottom() < page._panel.geometry().bottom()
    for button in (remove, pause, cancel):
        for rule in requirements.for_kind("button"):
            rule.check(button)
    for rule in requirements.for_kind("label"):
        rule.check(row._line)
    _save(page, f"waiting_{kind}")
    page.close()


def _an_export(experiment, status: str) -> tuple[str, dict]:
    """An export of two targets, its record saying ``status``, and its entry."""
    queue_files.job_run(
        experiment,
        "export",
        "export_003",
        status,
        subject_kind="run",
        subject_id="run_004",
        target_ids=["clips", "instances"],
        folder="open_field_run_004",
        created_at="2026-01-01T00:00:00Z",
    )
    return "export_003", queue_files.job_entry(experiment, "export", "export_003")


def _says(page) -> list[str]:
    """Every text on the page now."""
    return [w.text() for w in page.findChildren(QLabel) if w.isVisibleTo(page)]


def test_a_waiting_export_says_it_waits_and_writes_nothing_yet(qapp, experiment):
    """Its first target read "writing" under the queue's own line saying it waits. Once
    it starts, the page reads its record again; the record says ``running`` a moment
    after the queue does, so the export's first progress reads it once more."""
    run_id, entry = _an_export(experiment, "pending")
    queue_files.write_queue([queue_files.listed(entry)])
    page, row = _page(qapp, experiment, "export", run_id)
    assert _line(row) == WAITING_LINE
    said = _says(page)
    assert "writing" not in said and "Writing to" not in said
    assert said.count("queued") == 2
    assert "Will write to" in said
    _save(page, "waiting_export_targets")

    # The queue has started its worker, which has not written the record yet.
    at_work = {"job": {"state": "running"}}
    queue_files.write_queue(
        [queue_files.listed(entry, state="running", pieces=at_work)]
    )
    _read_again(qapp, row)
    assert "writing" not in _says(page)
    queue_files.job_run(
        experiment,
        "export",
        run_id,
        "running",
        subject_kind="run",
        subject_id="run_004",
        target_ids=["clips", "instances"],
        folder="open_field_run_004",
        created_at="2026-01-01T00:00:00Z",
    )
    page._on_progress(object())
    qapp.processEvents()
    said = _says(page)
    assert "writing" in said and "Writing to" in said
    _save(page, "running_export_targets")
    page.close()


@pytest.mark.parametrize("kind", KINDS)
def test_the_row_is_hidden_for_a_run_the_queue_does_not_list(qapp, experiment, kind):
    """The page of a run that is not in the queue is the page it was."""
    run_id, _entry = _a_run(experiment, kind, status="running")
    other_id, other = _a_run(Experiment.create("other", experiment.dir.parent), kind)
    queue_files.write_queue([queue_files.listed(other)])  # the same id, elsewhere
    assert other_id == run_id

    page, row = _page(qapp, experiment, kind, run_id)

    assert row.isHidden()
    cancel = _button(page, _PAGES[kind][1])
    assert cancel.isEnabled()
    assert cancel.toolTip() != NOTHING_STARTED
    # Hidden, both buttons still say why they do not apply.
    assert row._remove.toolTip() == NOT_IN_QUEUE and not row._remove.isEnabled()
    assert row._pause.toolTip() == NOT_PAUSABLE and not row._pause.isEnabled()
    page.close()


def test_a_cancel_button_keeps_its_own_tooltip_when_the_run_has_started(
    qapp, experiment
):
    """Cancel model has a tooltip of its own. The row takes it while nothing has
    started and gives it back, with the button, once something has."""
    run_id, entry = _a_run(experiment, "model")
    queue_files.write_queue([queue_files.listed(entry)])
    page, row = _page(qapp, experiment, "model", run_id)
    assert _button(page, "Cancel model").toolTip() == NOTHING_STARTED

    _set_status(experiment, "model", run_id, "running")
    queue_files.write_queue([_running(entry)])
    _read_again(qapp, row)

    cancel = _button(page, "Cancel model")
    assert cancel.isEnabled()
    assert cancel.toolTip() == "Stop now and discard this training run."
    page.close()


# --------------------------------------------------------------------------- #
# what the line says, and what each state greys
# --------------------------------------------------------------------------- #
def _entry_as(experiment, how: str) -> dict:
    """The entry of a two-recording run, in the state ``how`` names."""
    entry = queue_stand_in.run_entry(
        experiment.dir, ("recording_001", "recording_002"), run_id="run_014"
    )
    if how == "waiting":
        return queue_files.listed(entry)
    if how == "paused":
        return queue_files.listed(
            entry,
            state="paused",
            paused=True,
            paused_reason="user",
            waiting_for={"code": "paused", "text": "paused"},
            status_text="paused",
        )
    if how == "running":
        return _running(entry)
    if how == "running, nothing waiting":
        return queue_files.listed(
            entry, state="running", pieces=_every_piece(entry, state="running")
        )
    if how == "paused, nothing waiting":
        return queue_files.listed(
            entry,
            state="paused",
            paused=True,
            paused_reason="user",
            pieces=_every_piece(entry, state="running"),
        )
    if how == "cut off":
        return _cut_off(entry)
    if how == "being removed":
        return queue_files.listed(
            entry,
            removing=True,
            waiting_for={"code": "removing", "text": "being removed"},
            status_text="being removed",
        )
    if how == "a recording cancelled":
        return queue_files.listed(entry, pieces=_first_piece(entry, state="cancelled"))
    raise AssertionError(how)


HAS_STARTED = "detection has started, so it cannot be removed. Cancel it instead."
HAS_CANCELLED = (
    "detection has a cancelled recording, so it cannot be removed. Cancel the run "
    "instead."
)

#: The state of the entry → the line, the pause button's text, why Remove from queue is
#: greyed (``None``: it is enabled), and whether the page's own cancel is greyed.
_STATES = {
    "waiting": ("waiting for a GPU · number 3 in the queue", "Pause", None, True),
    "paused": ("paused · number 3 in the queue", "Resume", None, True),
    # Its other recording still waits, and the queue says for what.
    "running": (
        "waiting for a GPU · number 3 in the queue",
        "Pause",
        HAS_STARTED,
        False,
    ),
    "running, nothing waiting": ("number 3 in the queue", "Pause", HAS_STARTED, False),
    "paused, nothing waiting": (
        "paused · number 3 in the queue",
        "Resume",
        HAS_STARTED,
        False,
    ),
    # Cancel run is the other way out of a run a restart cut off, beside Resume.
    "cut off": (
        f"{CUT_OFF_TEXT} · number 3 in the queue",
        "Resume",
        HAS_STARTED,
        False,
    ),
    # Nothing of it started, yet Remove is refused for it: Cancel run is its way out.
    "a recording cancelled": (
        "waiting for a GPU · number 3 in the queue",
        "Pause",
        HAS_CANCELLED,
        False,
    ),
    # A removal that stopped half way: Remove is what is left, and finishes it.
    "being removed": ("being removed · number 3 in the queue", "Pause", None, True),
}


@pytest.mark.parametrize("how", sorted(_STATES))
def test_each_state_of_an_entry_has_its_line_and_its_greyed_buttons(
    qapp, experiment, how
):
    line, pause_text, remove_greyed, cancel_greyed = _STATES[how]
    nothing_started = how in (
        "waiting",
        "paused",
        "a recording cancelled",
        "being removed",
    )
    status = "pending" if nothing_started else "running"
    queue_files.processing_run(
        experiment, "run_014", ("recording_001", "recording_002"), status=status
    )
    others = [
        queue_files.listed(
            queue_stand_in.job_entry(experiment.dir, run_id=f"an_{n:02d}")
        )
        for n in (1, 2)
    ]
    queue_files.write_queue([*others, _entry_as(experiment, how)])

    page, row = _page(qapp, experiment, "run", "run_014")

    assert row.isVisibleTo(page)
    assert _line(row) == line
    assert row._line.toolTip() == "", "a line shown whole needs no tooltip"
    pause = _button(row, pause_text)
    pause_greyed = queue_store.BEING_REMOVED_TEXT if how == "being removed" else ""
    assert (pause.isEnabled(), pause.toolTip()) == (not pause_greyed, pause_greyed)
    remove = _button(row, "Remove from queue")
    assert remove.isEnabled() is (remove_greyed is None)
    assert remove.toolTip() == (remove_greyed or "")
    cancel = _button(page, "Cancel run")
    assert cancel.isEnabled() is (not cancel_greyed)
    assert cancel.toolTip() == (NOTHING_STARTED if cancel_greyed else "")
    _save(page, f"state_{how.replace(' ', '_').replace(',', '')}")
    page.close()


def test_a_long_waiting_text_does_not_widen_the_page(qapp, experiment):
    """A waiting text can quote an error. The line takes the width it is given."""
    long_text = "waiting: Detail cannot read this computer's GPUs (" + "x" * 400 + ")"
    run_id, entry = _a_run(experiment, "run")
    queue_files.write_queue(
        [
            queue_files.listed(
                entry,
                waiting_for={"code": "gpu_unreadable", "text": long_text},
                status_text=long_text,
            )
        ]
    )
    page, row = _page(qapp, experiment, "run", run_id, size=(900, 600))

    # Cut where it does not fit, saying so, with the whole line one hover away.
    whole = f"{long_text} · number 1 in the queue"
    assert row._line.line() == row._line.toolTip() == whole
    assert _line(row).endswith("…") and whole.startswith(_line(row)[:-1])
    assert row._line.fontMetrics().horizontalAdvance(_line(row)) <= row._line.width()
    assert page.minimumSizeHint().width() < 900
    assert row.width() <= page.width()
    assert _button(row, "Pause").geometry().right() <= row.width()
    _save(page, "long_waiting_text")
    page.close()


def test_a_run_whose_add_no_scheduler_has_answered_shows_no_row(
    qapp, experiment, monkeypatch
):
    """It has no place in the queue and no waiting text yet (the module docstring of
    ``gui/run_queue.py``): the row waits for the scheduler to list the run."""
    run_id, entry = _a_run(experiment, "analysis_run")
    with queue_files.no_scheduler_answers(monkeypatch):
        queue_store.send_request("add", entry)
    found = api_queue.Queue.local().find(experiment.dir, "analysis_run", run_id)
    assert found is not None and found.position == 0

    page, row = _page(qapp, experiment, "analysis_run", run_id)
    assert row.isHidden()
    assert _button(page, "Cancel analysis").isEnabled()

    queue_files.write_queue([queue_files.listed(entry)])
    _read_again(qapp, row)
    assert row.isVisibleTo(page) and _line(row) == WAITING_LINE
    page.close()


# --------------------------------------------------------------------------- #
# reading: off the UI thread, while the page is shown
# --------------------------------------------------------------------------- #
def _count_finds(monkeypatch) -> list[int]:
    """Spy ``Queue.find`` where the row calls it: the thread of each call."""
    threads: list[int] = []
    find = run_queue.Queue.find

    def spied(self, experiment_dir, kind, run_id):
        threads.append(threading.get_ident())
        return find(self, experiment_dir, kind, run_id)

    monkeypatch.setattr(run_queue.Queue, "find", spied)
    return threads


def test_the_row_reads_nothing_when_it_is_built_and_reads_off_the_ui_thread(
    qapp, experiment, monkeypatch
):
    run_id, entry = _a_run(experiment, "run")
    queue_files.write_queue([queue_files.listed(entry)])
    finds = _count_finds(monkeypatch)

    page = gui_pages.RunDetailPage(experiment, run_id)
    qapp.processEvents()
    assert finds == [], "the row read the queue before its page was shown"

    row = _show(qapp, page)
    assert len(finds) == 1
    assert finds[0] != threading.get_ident(), "the queue was read on the UI thread"
    assert _line(row) == WAITING_LINE
    page.close()


def test_the_read_stops_while_the_page_is_hidden(qapp, experiment, monkeypatch):
    run_id, entry = _a_run(experiment, "run")
    queue_files.write_queue([queue_files.listed(entry)])
    page = gui_pages.RunDetailPage(experiment, run_id)
    page.resize(1100, 700)
    page.show()
    qapp.processEvents()
    row = page.findChild(QueueRunRow)
    drain_until(qapp, lambda: row._read_once)
    assert row._timer.isActive()
    assert row._timer.interval() == run_queue.QUEUE_POLL_S * 1000 == 2000

    page.hide()
    qapp.processEvents()
    assert not row._timer.isActive()
    drain_until(qapp, lambda: not row._awaited)
    finds = _count_finds(monkeypatch)

    page.show()
    qapp.processEvents()
    assert row._timer.isActive(), "the read did not start again with the page"
    drain_until(qapp, lambda: len(finds) == 1)
    drain_until(qapp, lambda: not row._awaited)
    page.close()


def test_the_analysis_pages_row_follows_its_landing_page(qapp, experiment):
    """An analysis run's page is a landing page inside a stack. The row is on the
    landing page, so that is the widget whose show and hide it follows."""
    run_id, entry = _a_run(experiment, "analysis_run")
    queue_files.write_queue([queue_files.listed(entry)])
    page = gui_pages.AnalysisRunDetailPage(experiment, run_id)
    page.resize(1100, 700)
    page.show()
    qapp.processEvents()
    row = page.findChild(QueueRunRow)
    assert row.parentWidget() is page._landing
    drain_until(qapp, lambda: row._read_once)
    assert row._timer.isActive() and row.isVisibleTo(page)
    page.close()
    qapp.processEvents()
    assert not row._timer.isActive()


def test_a_queue_file_that_cannot_be_read_leaves_the_row_as_it_was(
    qapp, experiment, caplog
):
    run_id, entry = _a_run(experiment, "run")
    queue_files.write_queue([queue_files.listed(entry)])
    page, row = _page(qapp, experiment, "run", run_id)
    assert _line(row) == WAITING_LINE

    queue_files.spoil_queue()
    with caplog.at_level(logging.WARNING, logger=run_queue.__name__):
        _read_again(qapp, row)
        _read_again(qapp, row)

    assert row.isVisibleTo(page) and _line(row) == WAITING_LINE
    # The page's own cancel is given back: "nothing has started yet" was the last good
    # reading's, and the run may have started since. The cancel does not need the queue.
    cancel = _button(page, "Cancel run")
    assert cancel.isEnabled() and cancel.toolTip() != NOTHING_STARTED
    said = [r for r in caplog.records if "could not read the job queue" in r.message]
    assert len(said) == 1, "one reason, logged once and not at every read"
    assert "run run_014" in said[0].getMessage()

    # A reading that lands again and still says nothing has started greys it again.
    queue_files.write_queue([queue_files.listed(entry)])
    _read_again(qapp, row)
    cancel = _button(page, "Cancel run")
    assert not cancel.isEnabled() and cancel.toolTip() == NOTHING_STARTED
    page.close()


# --------------------------------------------------------------------------- #
# when the entry starts, changes or leaves, the page reads its record again
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kind", KINDS)
def test_when_the_entry_starts_the_page_reads_its_record_again(qapp, experiment, kind):
    run_id, entry = _a_run(experiment, kind)
    queue_files.write_queue([queue_files.listed(entry)])
    page, row = _page(qapp, experiment, kind, run_id)
    changes = []
    row.changed.connect(lambda: changes.append(True))
    assert not _button(page, _PAGES[kind][1]).isEnabled()

    _read_again(qapp, row)
    assert changes == [], "a read that found nothing new rebuilt the page"

    _set_status(experiment, kind, run_id, "running")
    queue_files.write_queue([_running(entry)])
    _read_again(qapp, row)

    assert changes == [True]
    # A new cancel button, of the page's new build, enabled: the run has started.
    cancel = _button(page, _PAGES[kind][1])
    assert cancel.isEnabled() and cancel.toolTip() != NOTHING_STARTED
    remove = _button(row, "Remove from queue")
    assert not remove.isEnabled() and "has started" in remove.toolTip()
    page.close()


def test_a_run_queued_again_from_elsewhere_is_streamed_by_its_open_page(
    qapp, experiment
):
    """The page was opened on a failed run, with nothing to stream. The run is then
    retried from a terminal: the row finds its entry, and the page reads its record
    again and streams the run, as it does for a retry of its own."""
    run_id, entry = _a_run(experiment, "run", status="failed")
    page, row = _page(qapp, experiment, "run", run_id)
    assert row.isHidden() and getattr(page, "_worker", None) is None
    assert "Delete run" in [b.text() for b in page.findChildren(QPushButton)]

    _set_status(experiment, "run", run_id, "pending")
    queue_files.write_queue([queue_files.listed(entry)])
    _read_again(qapp, row)

    assert row.isVisibleTo(page) and _line(row) == WAITING_LINE
    assert page._progress.isVisibleTo(page), "the page shows no bar for the run"
    assert page._worker is not None and page._worker.isRunning()
    assert not _button(page, "Cancel run").isEnabled()

    # A second change while that stream runs starts no second one.
    streaming = page._worker
    queue_files.write_queue([_running(entry)])
    _set_status(experiment, "run", run_id, "running")
    _read_again(qapp, row)
    assert page._worker is streaming

    # The run ends: the stream ends by itself, and nothing is left polling.
    _set_status(experiment, "run", run_id, "cancelled")
    queue_files.write_queue([])
    waits.finished(streaming, "the stream of the run that ended")
    _read_again(qapp, row)
    assert row.isHidden()
    page.close()


# --------------------------------------------------------------------------- #
# Pause and Resume: one request each, off the UI thread
# --------------------------------------------------------------------------- #
def _spy(monkeypatch, name: str, does=None) -> list[tuple]:
    """Replace a ``Queue`` method where the row calls it. Returns each call as
    ``(thread, entry_id)``; ``does(entry_id)`` is what the call then does."""
    calls: list[tuple] = []

    def spied(self, entry_id):
        calls.append((threading.get_ident(), entry_id))
        if does is not None:
            does(entry_id)

    monkeypatch.setattr(run_queue.Queue, name, spied)
    return calls


def _boxes(monkeypatch, answer=QMessageBox.StandardButton.Yes) -> dict[str, list]:
    """Record every question and every critical box; answer each question ``answer``."""
    shown: dict[str, list] = {"question": [], "critical": []}

    def question(_parent, title, text, *_more, **_kw):
        shown["question"].append((title, text))
        return answer

    def critical(_parent, title, text, *_more, **_kw):
        shown["critical"].append((title, text))
        return QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QMessageBox, "question", staticmethod(question))
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(critical))
    return shown


@pytest.mark.parametrize(
    "how,button,method,then",
    [
        ("waiting", "Pause", "pause_entry", "paused"),
        ("paused", "Resume", "resume_entry", "waiting"),
        ("cut off", "Resume", "resume_entry", "running"),
    ],
)
def test_pause_and_resume_send_one_request_off_the_ui_thread(
    qapp, experiment, monkeypatch, how, button, method, then
):
    queue_files.processing_run(
        experiment, "run_014", ("recording_001", "recording_002"), status="pending"
    )
    listed = _entry_as(experiment, how)
    queue_files.write_queue([listed])
    page, row = _page(qapp, experiment, "run", "run_014")

    def answered(_entry_id) -> None:
        queue_files.write_queue([_entry_as(experiment, then)])  # the scheduler's write

    sent = _spy(monkeypatch, method, does=answered)
    other = _spy(
        monkeypatch, "pause_entry" if method == "resume_entry" else "resume_entry"
    )

    _button(row, button).click()
    # Both buttons are greyed, saying why, until the queue has answered.
    assert not row._pause.isEnabled() and not row._remove.isEnabled()
    assert row._pause.toolTip() == row._remove.toolTip() == run_queue.ASKING
    drain_busy_calls(qapp)
    drain_until(qapp, lambda: not row._awaited)
    _read_again(qapp, row)

    assert [entry_id for _thread, entry_id in sent] == [listed["id"]]
    assert sent[0][0] != threading.get_ident(), f"{method} ran on the UI thread"
    assert other == []
    # The answer gave the button back, with the text of what it does now.
    after = "Resume" if then == "paused" else "Pause"
    assert _button(row, after).isEnabled()
    page.close()


@pytest.mark.parametrize(
    "error,text",
    [
        (
            QueueNotAnsweringError(
                "The queue on this computer did not answer. See scheduler.log for why."
            ),
            "The queue on this computer did not answer. See scheduler.log for why.",
        ),
        (
            QueueRefusedError("q3f9a1c is not in the queue."),
            "q3f9a1c is not in the queue.",
        ),
        (
            experiment_lock.ExperimentInUseError("This experiment is open on lab-2."),
            "This experiment is open on lab-2.",
        ),
    ],
    ids=["not answering", "refused", "another computer's"],
)
def test_a_refusal_is_shown_in_a_box_titled_queue_with_its_message_alone(
    qapp, experiment, monkeypatch, error, text
):
    run_id, entry = _a_run(experiment, "run")
    queue_files.write_queue([queue_files.listed(entry)])
    page, row = _page(qapp, experiment, "run", run_id)
    shown = _boxes(monkeypatch)

    def refuse(_entry_id) -> None:
        raise error

    _spy(monkeypatch, "pause_entry", does=refuse)
    _button(row, "Pause").click()
    drain_busy_calls(qapp)
    drain_until(qapp, lambda: not row._awaited)

    assert shown["critical"] == [("Queue", text)]
    # Refused, the row is as it was, with its buttons back.
    assert _button(row, "Pause").isEnabled()
    assert _button(row, "Remove from queue").isEnabled()
    assert _line(row) == WAITING_LINE
    page.close()


# --------------------------------------------------------------------------- #
# Remove from queue: asks first, then leaves the page, or stays on it
# --------------------------------------------------------------------------- #
CREATED_QUESTION = (
    "Remove detection from the queue? Nothing has run; its settings are not kept."
)
RETRY_QUESTION = (
    "Remove detection from the queue? Nothing of this retry has run; the run stays "
    "as it was."
)


def _spy_question(monkeypatch) -> list[int]:
    """Spy ``remove_question`` where the row calls it: the thread of each call."""
    threads: list[int] = []
    ask = run_queue.api_queue.remove_question

    def spied(entry_id):
        threads.append(threading.get_ident())
        return ask(entry_id)

    monkeypatch.setattr(run_queue.api_queue, "remove_question", spied)
    return threads


def test_remove_of_a_new_run_asks_removes_and_leaves_the_page(
    qapp, experiment, monkeypatch
):
    """The launch created the run's record, so the record goes with the entry and the
    page is left for the run's index, as after Delete run."""
    run_id, entry = _a_run(experiment, "run")
    queue_files.write_queue([queue_files.listed(entry)])
    left, changes = [], []
    page, row = _page(
        qapp, experiment, "run", run_id, on_deleted=lambda: left.append(True)
    )
    row.changed.connect(lambda: changes.append(True))
    shown = _boxes(monkeypatch)
    asked = _spy_question(monkeypatch)

    def removed(entry_id) -> None:
        # What `Queue.remove` does for an entry whose launch created the record.
        runs_store.delete_run(experiment.dir, run_id)
        queue_files.write_queue([])

    sent = _spy(monkeypatch, "remove", does=removed)

    _button(row, "Remove from queue").click()
    assert not row._remove.isEnabled() and row._remove.toolTip() == run_queue.ASKING
    drain_until(qapp, lambda: left == [True])

    assert shown["question"] == [("Remove from queue", CREATED_QUESTION)]
    assert len(asked) == 1 and asked[0] != threading.get_ident()
    assert [entry_id for _thread, entry_id in sent] == [entry["id"]]
    assert sent[0][0] != threading.get_ident(), "the remove ran on the UI thread"
    assert shown["critical"] == []
    # The page is left: it is not told to read a record that is gone, and reads no more.
    assert changes == []
    assert row.isHidden() and not row._timer.isActive()
    row._read()
    assert not row._awaited, "the row read again for a run that was removed"
    page.close()


def test_remove_of_a_retry_puts_the_run_back_and_stays_on_its_page(
    qapp, experiment, monkeypatch
):
    """The entry was made by a retry of a run that holds results. Nothing is deleted:
    the record is put back as it was, and the page reads it again and stays."""
    per_recording = {
        "recording_001": {"run_id": "det_01", "status": "cancelled"},
        "recording_002": {"run_id": None, "status": "failed", "error": "it failed"},
    }
    queue_files.processing_run(
        experiment,
        "run_014",
        ("recording_001", "recording_002"),
        status="pending",
        module_id="detection",
        per_recording=per_recording,
    )
    entry = queue_stand_in.run_entry(
        experiment.dir, ("recording_002",), run_id="run_014"
    )
    before = {"status": "failed", "per_recording": per_recording}
    queue_files.write_queue([queue_files.listed(entry, record_before=before)])
    left = []
    page, row = _page(
        qapp, experiment, "run", "run_014", on_deleted=lambda: left.append(True)
    )
    shown = _boxes(monkeypatch)

    def removed(_entry_id) -> None:
        # What `Queue.remove` does for a retry's entry: the record as it was before.
        _set_status(experiment, "run", "run_014", "failed")
        queue_files.write_queue([])

    sent = _spy(monkeypatch, "remove", does=removed)

    _button(row, "Remove from queue").click()
    drain_until(qapp, lambda: len(sent) == 1)
    drain_busy_calls(qapp)
    drain_until(qapp, lambda: row.isHidden())

    assert shown["question"] == [("Remove from queue", RETRY_QUESTION)]
    assert shown["critical"] == []
    assert left == [], "the page of a run that still holds results was left"
    # The same page, on the record as it is again: failed, to retry or to delete.
    texts = [b.text() for b in page._body_widgets if isinstance(b, QPushButton)]
    assert "Retry 2 incomplete recordings" in texts and "Delete run" in texts
    assert "Cancel run" not in texts
    assert runs_store.read_run(experiment.dir, "run_014")["status"] == "failed"
    page.close()


def test_declining_the_question_removes_nothing(qapp, experiment, monkeypatch):
    run_id, entry = _a_run(experiment, "run")
    queue_files.write_queue([queue_files.listed(entry)])
    page, row = _page(qapp, experiment, "run", run_id)
    shown = _boxes(monkeypatch, answer=QMessageBox.StandardButton.No)
    sent = _spy(monkeypatch, "remove")

    _button(row, "Remove from queue").click()
    drain_until(qapp, lambda: len(shown["question"]) == 1)
    drain_busy_calls(qapp)
    drain_until(qapp, lambda: not row._awaited)

    assert sent == []
    assert _button(row, "Remove from queue").isEnabled()
    assert _button(row, "Pause").isEnabled()
    assert runs_store.read_run(experiment.dir, run_id)["status"] == "pending"
    page.close()


def test_a_remove_that_is_refused_says_so_and_removes_nothing(
    qapp, experiment, monkeypatch
):
    """The run started between the row's last read and the click."""
    run_id, entry = _a_run(experiment, "run")
    queue_files.write_queue([queue_files.listed(entry)])
    left = []
    page, row = _page(
        qapp, experiment, "run", run_id, on_deleted=lambda: left.append(True)
    )
    shown = _boxes(monkeypatch)

    def refuse(_entry_id) -> None:
        queue_files.write_queue([_running(entry)])
        _set_status(experiment, "run", run_id, "running")
        raise QueueRefusedError(HAS_STARTED)

    _spy(monkeypatch, "remove", does=refuse)
    _button(row, "Remove from queue").click()
    drain_until(qapp, lambda: len(shown["critical"]) == 1)
    drain_busy_calls(qapp)
    drain_until(qapp, lambda: not row._awaited)
    _read_again(qapp, row)

    assert shown["critical"] == [("Queue", HAS_STARTED)]
    assert left == []
    remove = _button(row, "Remove from queue")
    assert not remove.isEnabled() and remove.toolTip() == HAS_STARTED
    assert _button(page, "Cancel run").isEnabled()
    page.close()


@pytest.mark.parametrize("kind", KINDS)
def test_remove_leaves_each_kind_of_page_through_its_own_way_out(
    qapp, experiment, monkeypatch, kind
):
    """Each page's ``on_deleted`` is what its own delete calls. A removed run of each
    kind is found gone by the folder of its record, whatever the kind."""
    run_id, entry = _a_run(experiment, kind)
    queue_files.write_queue([queue_files.listed(entry)])
    left = []
    more = {"on_deleted": lambda: left.append(True)}
    page, row = _page(qapp, experiment, kind, run_id, **more)
    _boxes(monkeypatch)
    folder = api_queue.run_folder(experiment.dir, kind, run_id)
    assert folder.is_dir()

    def removed(entry_id) -> None:
        shutil.rmtree(api_queue.run_folder(experiment.dir, kind, run_id))
        queue_files.write_queue([])

    _spy(monkeypatch, "remove", does=removed)
    _button(row, "Remove from queue").click()
    drain_until(qapp, lambda: left == [True])
    assert not folder.exists()
    page.close()


@pytest.mark.parametrize("kind", KINDS)
def test_a_page_with_no_way_out_shows_that_its_run_is_gone(
    qapp, experiment, monkeypatch, kind
):
    """A page opened with no ``on_deleted`` (the shell opens an export run's so) is
    not left. It reads its record again, and says the record is not there."""
    run_id, entry = _a_run(experiment, kind)
    queue_files.write_queue([queue_files.listed(entry)])
    page, row = _page(qapp, experiment, kind, run_id)
    _boxes(monkeypatch)
    gone = []
    row.removed.connect(lambda: gone.append(True))

    def removed(entry_id) -> None:
        shutil.rmtree(api_queue.run_folder(experiment.dir, kind, run_id))
        queue_files.write_queue([])

    _spy(monkeypatch, "remove", does=removed)
    _button(row, "Remove from queue").click()
    drain_until(qapp, lambda: gone == [True])

    said = [label.text() for label in page.findChildren(QLabel)]
    assert any("record not found" in text for text in said), said
    assert row.isHidden()
    page.close()


# --------------------------------------------------------------------------- #
# a stream of a run whose record is deleted under it
# --------------------------------------------------------------------------- #
class _GoneHandle:
    """A run handle whose record is deleted under its stream."""

    id = "run_014"

    def __init__(self, events=()) -> None:
        self._events = list(events)

    def progress(self):
        yield from self._events
        raise FileNotFoundError("no run.yaml for run 'run_014'")

    @property
    def status(self) -> str:
        raise FileNotFoundError("no job.json")

    error = None


_WORKERS = [workers.RunProgressWorker, workers.FitProgressWorker]


@pytest.mark.parametrize("worker", _WORKERS)
def test_a_stream_ends_when_its_runs_record_is_gone(qapp, tmp_path, worker):
    """The record of a removed run is deleted while a page streams the run: the run's
    folder is gone. That ends the stream as a run that ended does. Raised on the
    worker's thread, it reached the app's "Something went wrong" box from a thread that
    may open no box."""
    receiver = QLabel()
    stream = worker(_GoneHandle(), receiver=receiver, record_dir=tmp_path / "removed")
    finished = []
    stream.finished_run.connect(lambda *error: finished.append(error))
    stream.start()
    waits.finished(stream, "the stream of a run whose record is gone")
    drain_until(qapp, lambda: len(finished) == 1)
    # No error text for the page to show: the run did not fail, it is gone.
    assert finished[0] in ((), ("",))


@pytest.mark.parametrize("worker", _WORKERS)
@pytest.mark.parametrize("known", [True, False])
def test_a_missing_file_of_a_run_that_is_still_there_does_not_end_its_stream(
    tmp_path, worker, known
):
    """A handle reads several files (the record, the progress file, a pid file), and a
    ``FileNotFoundError`` from any of them was taken for "the run was removed": the
    stream ended as finished and the page read "finished" from disk while the run went
    on, with nothing left streaming it. It ends the stream only when the run's own
    folder is gone. With the folder there, or when the worker was not told the folder,
    the error leaves ``run`` as any other error does."""
    there = tmp_path / "run_014"
    there.mkdir()
    stream = worker(_GoneHandle(), receiver=None, record_dir=there if known else None)
    with pytest.raises(FileNotFoundError):
        stream.run()


def test_the_streams_only_end_on_a_record_that_is_gone(tmp_path):
    """The negative case: any other error of a handle is not taken for a record that
    is gone, even when the run's folder is. It still leaves the worker's ``run``."""

    class _Broken(_GoneHandle):
        def progress(self):
            raise PermissionError("the share refused the read")
            yield  # pragma: no cover

    stream = workers.RunProgressWorker(
        _Broken(), receiver=None, record_dir=tmp_path / "removed"
    )
    with pytest.raises(PermissionError):
        stream.run()


@pytest.mark.parametrize("kind", KINDS)
def test_a_page_streaming_a_removed_run_ends_its_stream(
    qapp, experiment, monkeypatch, kind
):
    """Through the pages: each opened as the shell opens it, with the handle of the
    waiting run, whose stream polls the record that Remove from queue then deletes."""
    run_id, entry = _a_run(experiment, kind)
    queue_files.write_queue([queue_files.listed(entry)])
    live = getattr(experiment, gui_pages._ATTACH_ACTIVE[kind])(run_id)
    assert live is not None, "a waiting run has a handle to stream"
    left = []
    page, row = _page(
        qapp, experiment, kind, run_id, live=live, on_deleted=lambda: left.append(True)
    )
    stream = page._worker
    assert stream.isRunning()
    _boxes(monkeypatch)

    def removed(entry_id) -> None:
        shutil.rmtree(api_queue.run_folder(experiment.dir, kind, run_id))
        queue_files.write_queue([])

    _spy(monkeypatch, "remove", does=removed)
    _button(row, "Remove from queue").click()
    drain_until(qapp, lambda: left == [True])

    waits.finished(stream, f"the stream of the removed {kind}")
    qapp.processEvents()  # an exception of the stream's thread fails the test here
    page.close()


# --------------------------------------------------------------------------- #
# through the shell, the way a user reaches a waiting run's page
# --------------------------------------------------------------------------- #
@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    """The main window. Its two calls that set waiting work going are stood in for:
    this file's queue files are hand-written, and no scheduler may be started on them.
    """
    monkeypatch.setattr(locations, "experiments_root", lambda: tmp_path)
    monkeypatch.setattr(gui_app.queue_store, "pick_up_requests", lambda: None)
    monkeypatch.setattr(gui_app.queue_store, "wake", lambda: None)
    made = MainWindow()
    made._status_timer.stop()
    yield made
    made._status_timer.stop()


@pytest.mark.parametrize("kind", KINDS)
def test_the_shell_opens_a_waiting_runs_page_with_its_row(
    qapp, window, experiment, monkeypatch, kind
):
    """Double-click the run in Active processes, or open it from its index: the page
    the shell builds has the row, and Remove from queue leaves it for the index."""
    run_id, entry = _a_run(experiment, kind)
    queue_files.write_queue([queue_files.listed(entry)])
    assert window._open_experiment(Experiment(experiment.dir)) is True
    window.resize(1440, 810)
    window.show()

    opener = window._active_run_openers()[kind]
    assert opener.__name__ == _PAGES[kind][2]
    opener(run_id)
    page = window._content.currentWidget()
    assert isinstance(page, _PAGES[kind][0])
    row = _show(qapp, page, size=(page.width(), page.height()))

    assert row.isVisibleTo(window) and _line(row) == WAITING_LINE
    assert not _button(page, _PAGES[kind][1]).isEnabled()
    for rule in requirements.for_kind("label"):
        rule.check(row._line)  # the shell made the page's text selectable
    _save(window, f"shell_waiting_{kind}")

    _boxes(monkeypatch)

    def removed(entry_id) -> None:
        shutil.rmtree(api_queue.run_folder(experiment.dir, kind, run_id))
        queue_files.write_queue([])

    _spy(monkeypatch, "remove", does=removed)
    stream = page._worker
    _button(row, "Remove from queue").click()
    if kind == "export":
        # The shell gives an export run's page no way out, for its delete either.
        drain_until(qapp, lambda: row._gone)
        assert window._content.currentWidget() is page
    else:
        drain_until(qapp, lambda: window._content.currentWidget() is not page)
        # The run's index: the page its own delete leaves for.
        assert type(window._content.currentWidget()).__name__ == _INDEX[kind]
    waits.finished(stream, f"the stream of the removed {kind}")
    drain_busy_calls(qapp)
    window.close()
