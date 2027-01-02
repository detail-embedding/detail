"""The Active-processes page, and the sentence the quit prompt tells about what is in flight.

**The class this closes.** *A prompt that describes an outcome the code no longer produces.* The
quit dialog said one thing — "They keep running in the background if you quit without cancelling
them" — which was true of every family on the day it was written, because every family was a
detached worker process. An **import** is not: it is a thread in this process driven by a queue
that cannot resume (§3), so quitting ends it and the next open marks the recording `failed`.

Nothing could fail over that. The dialog still appeared, still had three buttons, still returned a
choice; only the sentence the user reads it by was wrong, and it was wrong in the direction that
costs them the import. So the sentence is what is asserted here, not that a dialog was built —
and it is read off `RunKind.survives_quit` rather than a check for the import kind, so the next
in-process family is described correctly the day it is added rather than the day someone notices.

**The second class.** *News delivered where nobody is looking.* An import finishing was announced
as "Imported recording_001" for eight seconds and then "Imports complete" for five, along the bottom
edge of the window — and on a local disk that was the only sign one had happened. Both imports in the
report finished inside the second they started, one of them 533 MB, before the user could get
anywhere else; the message said `recording_001` where they had typed `trial_001_escape_vis` (§11);
and the Imports section, which dropped finished rows, could never be looked at in time. Nothing
failed: the message appeared, on schedule, where nobody reads. A finished batch is now announced on
the strip under Export…, where an export's equivalent news already went, by name and with any
failures, and the section keeps recent finished imports. The notice tests below assert the whole
sentence, and the shell test drives the queue's real handlers with a recording named apart from its
id, so printing the id cannot pass.

**The third class (issue #28, finding 8).** *A count built from the remainder of the buckets it
did name.* The caption counted ``running`` and ``failed`` and called everything else *finished*,
so a cancelled run — listed precisely because it did not finish — read as "1 finished". Each
status is now given a bucket in `active_processes.SUMMARY_BUCKET`, and the guard below is
data-driven over `JobStatus`, so a new status fails here until it is counted on purpose. What
stays listed is a documented decision rather than a seen-state: a failed or cancelled run stays
until it is deleted (`api/active.py::list_active`, `docs/gui.md` *Active processes*).

**The queue's screen** (#287 step 5; `DESIGN_PLAN.md` §6 *Managing the queue*, §15 *In the
app*). The Runs section is where the job queue is seen and managed, and three classes come
with that:

- *A button that is offered for a row it cannot act on, or greyed with nothing said.* Each of
  the five buttons under the table is held, for each kind of row, to its enabled state **and**
  its reason, in one table (`_BUTTON_CASES`), the greyed side as well as the enabled one.
- *A request sent on the UI thread.* Every change of the queue may wait ten seconds for
  another process. Each button's request is spied at its point of use, and the spy records
  the thread it ran on.
- *A page that reads on a timer and loses what the user was doing.* The rows are refilled
  while someone has one selected: a row is its queue entry, never its place in the list, and
  the selection is asserted across a refill, a move and a run joining the list.

No test here starts a scheduler: the queue file is hand-written with the helper the queue's
own readers are tested against (`tests/gui/queue_rows.py`). `tests/gui/test_queue_screen.py`
is the same screen beside a real one.
"""

import ast
import os
import pathlib
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtWidgets import QDialog  # noqa: E402
from PyQt6.QtWidgets import QLabel  # noqa: E402
from PyQt6.QtWidgets import QMessageBox  # noqa: E402
from PyQt6.QtWidgets import QPushButton  # noqa: E402

import detail  # noqa: E402
from detail.api import active  # noqa: E402
from detail.api import queue as api_queue  # noqa: E402
from detail.api.experiment import Experiment  # noqa: E402
from detail.api.queue import Queue  # noqa: E402
from detail.configs.queue import QueueSettings  # noqa: E402
from detail.core.errors import QueueNotAnsweringError  # noqa: E402
from detail.core.errors import QueueRefusedError  # noqa: E402
from detail.gui import active_processes  # noqa: E402
from detail.gui import pages  # noqa: E402
from detail.gui.active_processes import (  # noqa: E402
    _COLUMNS,
    _IMPORT_COLUMNS,
    ActiveProcessesPage,
    QueueSettingsDialog,
)
from detail.gui.app import _quit_message  # noqa: E402
from detail.storage import experiment_lock  # noqa: E402
from detail.storage import queue_store  # noqa: E402
from detail.storage import recording as recording_store  # noqa: E402
from detail.storage import runs as runs_store  # noqa: E402
from tests import queue_files  # noqa: E402
from tests.gui import queue_reads  # noqa: E402
from tests.gui import queue_rows  # noqa: E402
from tests.gui.conftest import drain_until  # noqa: E402

#: Set to a folder to save the pictures the render tests take, for the author to read.
_RENDER_DIR = os.environ.get("DETAIL_QUEUE_SCREEN_RENDER_DIR")


def _row(kind, run_id, status="running", label="thing", experiment_dir=None, name="p"):
    return active.ActiveRun(
        kind=kind,
        experiment_dir=experiment_dir or Path("/tmp/exp"),
        experiment_name=name,
        run_id=run_id,
        label=label,
        status=status,
        created_at="2026-09-13T12:00:00Z",
    )


# --------------------------------------------------------------------------- #
# What the quit prompt says
# --------------------------------------------------------------------------- #


def test_runs_alone_are_described_as_surviving_the_quit():
    """The original sentence, kept: a detached worker really does carry on."""
    message = _quit_message({"run": ["run_01", "run_02"]})

    assert "2 run(s)" in message
    assert "keep running in the background" in message


def test_imports_alone_are_described_as_stopping():
    """The sentence that was wrong. Asserted on the *claim* — that they stop and cannot be
    resumed — rather than on any wording, because what makes this a fix is that the user is told
    the outcome they are about to get."""
    message = _quit_message({"import": ["rec_01"]})

    assert "stop when you quit" in message
    assert "cannot be resumed" in message
    assert "keep running in the background" not in message


def test_a_mixed_quit_says_which_ones_stop():
    """The case a single sentence cannot cover, and the reason this is a function rather than an
    f-string at the call site: with both kinds in flight, either blanket sentence is false for
    half of what is running, and the half it is false about is the half that gets lost.
    """
    message = _quit_message({"run": ["run_01"], "import": ["rec_01", "rec_02"]})

    assert "1 run(s) keep going in the background" in message
    assert "2 import(s) stop and cannot be resumed" in message


def test_the_wording_follows_the_table_not_the_import_kind(monkeypatch):
    """Drop `survives_quit` from the import spec and the prompt goes back to promising that an
    import survives. This is what says the sentence is derived rather than special-cased — a
    hardcoded `kind == "import"` would pass every test above and fail this one.
    """
    from dataclasses import replace

    monkeypatch.setattr(
        active,
        "RUN_KINDS",
        tuple(
            replace(spec, survives_quit=True) if spec.kind == "import" else spec
            for spec in active.RUN_KINDS
        ),
    )

    assert "keep running in the background" in _quit_message({"import": ["rec_01"]})


def test_the_leave_running_button_is_not_offered_when_nothing_would_keep_running():
    """A button is the thing a user acts on, so it carries the same promise the body text does.

    With only imports in flight there is nothing to leave running, and a button offering to do
    it is the same false statement as the sentence above it — which is why the dialog's title
    and its destructive button moved off "runs" too, not just its body.
    """
    from detail.gui.app import _anything_survives_quit

    assert _anything_survives_quit({"run": ["run_01"]})
    assert _anything_survives_quit({"run": ["run_01"], "import": ["rec_01"]})
    assert not _anything_survives_quit({"import": ["rec_01"]})
    assert not _anything_survives_quit({})


def _quit_dialog_buttons(monkeypatch, active) -> tuple[str, list[str]]:
    """The title and button labels the quit dialog actually shows, with ``exec`` stubbed out."""
    from PyQt6.QtWidgets import QMessageBox, QWidget

    from detail.gui.app import MainWindow

    shown = {}

    def _capture(box):
        shown["title"] = box.windowTitle()
        shown["buttons"] = [b.text() for b in box.buttons()]
        return 0

    monkeypatch.setattr(QMessageBox, "exec", _capture)
    MainWindow._confirm_quit(QWidget(), active)
    return shown["title"], shown["buttons"]


def test_the_quit_dialog_offers_to_leave_running_only_what_survives(qapp, monkeypatch):
    """The test above pins the predicate; this one pins the dialog that is meant to use it.

    The row this guards says the button carried the same false claim as the sentence and was
    missed twice — and a hardcoded "Leave running" stayed green here, because nothing opened the
    dialog. So read the labels a user acts on, for each shape of what is in flight.
    """
    _, runs = _quit_dialog_buttons(monkeypatch, {"run": ["run_01"]})
    assert any("Leave running" in b for b in runs), runs

    title, imports = _quit_dialog_buttons(monkeypatch, {"import": ["rec_01"]})
    assert not any(
        "Leave running" in b for b in imports
    ), f"with only imports in flight the dialog offers {imports} — nothing will keep running"
    assert "run" not in title.lower(), f"the title {title!r} calls imports runs"


# --------------------------------------------------------------------------- #
# The quit prompt and the job queue (DESIGN_PLAN.md §6 *Restarts*)
# --------------------------------------------------------------------------- #
#
# **The same class, a second time.** A run that waits in the queue is not "still in progress":
# nothing of it runs, and it starts by itself with Detail closed. Counted among the runs that
# "keep running in the background", it is a sentence about an outcome the code does not produce.
# So the waiting runs have a line of their own, and are counted in no other sentence.

ONE_WAITING = "1 run is waiting in the queue. It starts by itself with Detail closed, unless it or the queue is paused."
THREE_WAITING = "3 runs are waiting in the queue. They start by themselves with Detail closed, unless they or the queue are paused."
TWO_RUNNING = (
    "2 run(s) are still in progress. They keep running in the background if you quit "
    "without cancelling them."
)
ONE_IMPORTING = (
    "1 import(s) are still in progress. Imports stop when you quit and cannot be "
    "resumed — the recordings will be marked failed."
)
MIXED = (
    "3 process(es) are still in progress. 1 run(s) keep going in the background if you "
    "quit; 2 import(s) stop and cannot be resumed."
)

#: What is in flight, which of it waits in the queue, and the whole message.
_QUIT_MIXES = {
    "one waiting": ({"run": ["run_03"]}, {"run": ["run_03"]}, ONE_WAITING),
    "three waiting, of two kinds": (
        {"run": ["run_03", "run_04"], "model": ["model_002"]},
        {"run": ["run_03", "run_04"], "model": ["model_002"]},
        THREE_WAITING,
    ),
    "running and one waiting": (
        {"run": ["run_01", "run_02", "run_03"]},
        {"run": ["run_03"]},
        f"{TWO_RUNNING}\n\n{ONE_WAITING}",
    ),
    "running and three waiting": (
        {"run": ["run_01", "run_03", "run_04"], "analysis_run": ["an_01", "an_02"]},
        {"run": ["run_03", "run_04"], "analysis_run": ["an_02"]},
        f"{TWO_RUNNING}\n\n{THREE_WAITING}",
    ),
    "importing and one waiting": (
        {"import": ["rec_01"], "run": ["run_03"]},
        {"run": ["run_03"]},
        f"{ONE_IMPORTING}\n\n{ONE_WAITING}",
    ),
    "running, importing and one waiting": (
        {"run": ["run_01", "run_03"], "import": ["rec_01", "rec_02"]},
        {"run": ["run_03"]},
        f"{MIXED}\n\n{ONE_WAITING}",
    ),
    # None waiting: the sentences are what they were before the queue.
    "running, none waiting": ({"run": ["run_01", "run_02"]}, {}, TWO_RUNNING),
    "importing, none waiting": ({"import": ["rec_01"]}, {}, ONE_IMPORTING),
    "running and importing, none waiting": (
        {"run": ["run_01"], "import": ["rec_01", "rec_02"]},
        {},
        MIXED,
    ),
}


@pytest.mark.parametrize("mix", sorted(_QUIT_MIXES))
def test_the_quit_prompt_counts_waiting_runs_in_a_line_of_their_own(mix):
    in_flight, waiting, said = _QUIT_MIXES[mix]
    assert _quit_message(in_flight, waiting) == said
    if not waiting:
        assert _quit_message(in_flight) == said, "one argument says what it always did"


def _a_record(experiment, run_id: str, status: str) -> None:
    from detail.storage import runs as runs_store

    runs_store.write_run(
        experiment.dir,
        run_id,
        {
            "id": run_id,
            "module_id": "detection",
            "recording_ids": [],
            "per_recording": {},
            "config": {},
            "status": status,
            "created_at": "2026-01-01T00:00:00Z",
        },
    )


def test_quitting_asks_with_the_waiting_runs_told_apart(qapp, tmp_path, monkeypatch):
    """Through the close of the window: the prompt's own text, from the records of the open
    experiment. An import that waits in the app's own import queue also reads ``pending``;
    it is not in the job queue, and is not said to start with Detail closed."""
    from PyQt6.QtGui import QCloseEvent
    from PyQt6.QtWidgets import QMessageBox

    from detail.gui.app import MainWindow
    from detail.storage import locations

    monkeypatch.setattr(locations, "experiments_root", lambda: tmp_path)
    experiment = Experiment.create("p", tmp_path)
    _a_record(experiment, "run_001", "running")
    _a_record(experiment, "run_002", "pending")
    recording = experiment.create_recording("recording_001")
    recording_store.set_import_status(recording.dir, "queued")  # it reads `pending`
    assert active.active_ids(experiment)["import"] == ["recording_001"]
    assert active.waiting_ids(experiment) == {"run": ["run_002"]}
    window = MainWindow()
    window._status_timer.stop()
    window._experiment = experiment
    shown = {}

    def capture(box):
        shown["text"] = box.text()
        shown["buttons"] = [button.text() for button in box.buttons()]
        return 0  # dismissed: "Don't quit"

    monkeypatch.setattr(QMessageBox, "exec", capture)
    event = QCloseEvent()
    window.closeEvent(event)

    assert not event.isAccepted()
    assert shown["text"] == (
        "2 process(es) are still in progress. 1 run(s) keep going in the background if "
        f"you quit; 1 import(s) stop and cannot be resumed.\n\n{ONE_WAITING}"
    )
    assert any("Leave running" in text for text in shown["buttons"])
    window._experiment = None  # nothing left to ask about when the test closes it
    window.close()


@pytest.mark.parametrize(
    "choice, cancelled", [("leave", []), ("cancel_quit", ["run_001", "run_002"])]
)
def test_leaving_keeps_the_waiting_runs_queued_and_cancelling_cancels_them_too(
    qapp, tmp_path, monkeypatch, choice, cancelled
):
    from PyQt6.QtGui import QCloseEvent

    from detail.gui.app import MainWindow
    from detail.storage import locations

    monkeypatch.setattr(locations, "experiments_root", lambda: tmp_path)
    experiment = Experiment.create("p", tmp_path)
    _a_record(experiment, "run_001", "running")
    _a_record(experiment, "run_002", "pending")
    window = MainWindow()
    window._status_timer.stop()
    window._experiment = experiment
    asked, called = [], []
    monkeypatch.setattr(experiment, "cancel_run", called.append)
    monkeypatch.setattr(
        MainWindow,
        "_confirm_quit",
        lambda self, in_flight, waiting: asked.append((in_flight, waiting)) or choice,
    )
    event = QCloseEvent()
    window.closeEvent(event)

    assert event.isAccepted()
    assert asked == [({"run": ["run_001", "run_002"]}, {"run": ["run_002"]})]
    assert called == cancelled


# --------------------------------------------------------------------------- #
# The page
# --------------------------------------------------------------------------- #


def test_imports_get_their_own_section_rather_than_a_run_row(qapp):
    """An import is not a run, and its row says different things: there is no run id, and the
    two identifying cells are the recording's name and its id. Sections are how this page
    already handles a family whose columns differ (exports), so the check is that an import row
    lands in that section and not in the generic one."""
    page = ActiveProcessesPage(on_open=lambda _r: None)
    page._show(
        [_row("import", "rec_01", label="Habituation day 1"), _row("run", "run_01")]
    )

    imports = page._imports._table.view.model()
    runs = page._runs._table.view.model()
    assert imports.rowCount() == 1, "the import did not reach the Imports section"
    assert runs.rowCount() == 1, "the run did not stay in Runs"
    assert (
        imports.index(0, _IMPORT_COLUMNS.index("recording")).data()
        == "Habituation day 1"
    )
    assert imports.index(0, _IMPORT_COLUMNS.index("id")).data() == "rec_01"


def test_a_family_with_no_section_of_its_own_lands_in_runs(qapp):
    """The remainder rule. A kind added to `RUN_KINDS` and forgotten here shows up under the
    generic columns — imprecise, visible, and reportable — rather than in no section at all,
    which is a row that exists in the API, appears on no screen, and fails nothing."""
    page = ActiveProcessesPage(on_open=lambda _r: None)
    page._show([_row("some_future_kind", "x_01")])

    assert page._runs._table.view.model().rowCount() == 1


def test_the_imports_section_says_what_fills_it_when_empty(qapp):
    """A zero-row table still draws its headers, so an empty section without a notice tells
    someone to read rows that are not there. This page's other two sections name where their
    work comes from; so does this one, because nothing is started from this screen."""
    page = ActiveProcessesPage(on_open=lambda _r: None)
    page._show([])

    notice = page._imports._table._notice
    assert notice.isVisible() or not page._imports._table.view.isVisible()
    assert "Add recordings" in notice.text()


def test_double_clicking_an_import_hands_back_that_recording(qapp):
    """The page routes rather than reports: what it owes the shell is the row, carrying the
    recording id the opener needs."""
    opened = []
    page = ActiveProcessesPage(on_open=opened.append)
    page._show([_row("import", "rec_01", label="Habituation day 1")])

    row = page._imports.view.model().index(0, 0)
    page._imports.view.doubleClicked.emit(row)

    assert [run.run_id for run in opened] == ["rec_01"]


def test_opening_a_live_import_row_does_not_kill_the_import(
    qapp, tmp_path, monkeypatch
):
    """Routing to a row's own page must not change the thing the row is about.

    The hazard is one layer down and easy to miss: `_open_active_run` switches experiment
    before it opens anything, and `_activate_experiment` runs `reconcile_imports()`, which
    flips every `queued` / `importing` record to `failed` with no liveness check. So a row
    saying *running*, clicked, could mark the import failed — the listing killing the thing it
    exists to show.

    It does not, because `_ensure_active` returns early when the experiment is already the open
    one, which is the case for any import this app is actually driving. That early return is
    load-bearing rather than incidental, so it is pinned here.

    An import in a *different* experiment is a separate matter and is **not** asserted: by the
    current architecture nothing could be driving it, so the reconcile is right — except in the
    orphaned-queue case, which is #447 and is deliberately out of scope here.
    """
    from detail.gui.app import MainWindow
    from detail.storage import locations

    monkeypatch.setattr(locations, "experiments_root", lambda: tmp_path)
    window = MainWindow()
    experiment = Experiment.create("alpha", tmp_path)
    recording = experiment.create_recording("rec_01")
    monkeypatch.setattr(MainWindow, "_open_recording", lambda self, rid: None)
    window._activate_experiment(experiment)

    recording_store.set_import_status(recording.dir, "importing")
    window._open_active_run(
        _row("import", "rec_01", label="rec_01", experiment_dir=experiment.dir)
    )

    assert experiment.get_recording("rec_01").import_status == "importing", (
        "double-clicking a running import marked it failed — the listing changed the state it "
        "was reporting on"
    )


def test_a_finished_import_reads_as_finished_on_the_page(qapp):
    """The row says `complete` and the caption counts it as finished, not running — `_summary`
    counts from what a row is, so a finished import must arrive as `complete`."""
    page = ActiveProcessesPage(on_open=lambda _r: None)
    page._show(
        [_row("import", "rec_01", status="complete", label="trial_001_escape_vis")]
    )

    model = page._imports._table.view.model()
    assert model.rowCount() == 1
    assert model.index(0, _IMPORT_COLUMNS.index("status")).data() == "complete"
    assert (
        page._imports._caption.text()
        == "0 running · 1 finished — double-click a row to open it"
    )


# --------------------------------------------------------------------------- #
# Column widths: the bug this page was reported for
# --------------------------------------------------------------------------- #


def test_every_section_stays_column_resizable_after_a_refresh(qapp):
    """`_Section._size_columns` re-applies its column modes after every fill (`set_runs`),
    to re-hand the stretch column its slack once `IndexTable.set_rows` has resized
    everything to content (see its docstring). It used to do that by looping
    `ResizeToContents` over every *other* column, which silently relocks them: a user
    could drag a border right after the page was built and not at all once a single run
    landed. Driven through `_show`, the real refresh path, on all three sections — the
    stretch column differs per section (`experiment` for Runs, `to` for Exports,
    `recording` for Imports), so a fix that only widened one section's loop would still
    leave the others locked.
    """
    from tests.gui.layout_checks import locked_columns

    page = ActiveProcessesPage(on_open=lambda _r: None)
    page._show(
        [
            _row("run", "run_01"),
            _row("export", "run_02"),
            _row("import", "rec_01", label="Habituation day 1"),
        ]
    )

    for name, section in (
        ("runs", page._runs),
        ("exports", page._exports),
        ("imports", page._imports),
    ):
        locked = locked_columns(section._table.view)
        assert (
            not locked
        ), f"{name} section: column(s) {locked} cannot be dragged after a refresh"


# --------------------------------------------------------------------------- #
# When an import finishes
# --------------------------------------------------------------------------- #
# The second class in the module docstring: news delivered where nobody is looking.


def test_one_finished_import_is_announced_by_name():
    from detail.gui.app import _import_notice_text

    assert _import_notice_text([("trial_001_escape_vis", True, "")]) == (
        "Imported trial_001_escape_vis. See it under Active processes."
    )


def test_a_batch_is_announced_by_count_and_names():
    from detail.gui.app import _import_notice_text

    assert _import_notice_text([("cam_a", True, ""), ("cam_b", True, "")]) == (
        "Imported 2 recordings: cam_a, cam_b. See them under Active processes."
    )


def test_a_long_batch_names_three_and_counts_the_rest():
    """A sixty-recording import is not one sentence of sixty names."""
    from detail.gui.app import _import_notice_text

    results = [(f"cam_{i}", True, "") for i in range(60)]
    assert _import_notice_text(results) == (
        "Imported 60 recordings: cam_0, cam_1, cam_2 and 57 more. "
        "See them under Active processes."
    )


def test_a_failure_is_named_with_its_reason():
    """The status bar used to carry the error for eight seconds and then lose it; the strip
    keeps it until the user navigates."""
    from detail.gui.app import _import_notice_text

    assert _import_notice_text(
        [("cam_a", True, ""), ("cam_b", False, "OSError: disk full")]
    ) == (
        "Imported cam_a. 1 failed: cam_b — OSError: disk full. "
        "See them under Active processes."
    )


def test_recordings_that_failed_for_one_reason_say_it_once():
    """A batch refused after an update fails as one: forty names, one sentence. Another
    recording's own reason still stands beside its own name."""
    from detail.gui.app import _import_notice_text

    refused = "Detail was updated. Restart Detail to start new runs."
    results = [(f"cam_{i}", False, refused) for i in range(40)]
    results.insert(1, ("cam_x", False, "OSError: disk full"))
    assert _import_notice_text(results) == (
        "41 failed: cam_0, cam_1, cam_2 and 37 more — Detail was updated. Restart Detail "
        "to start new runs; cam_x — OSError: disk full. "
        "See them under Active processes."
    )


def test_an_empty_batch_says_nothing():
    from detail.gui.app import _import_notice_text

    assert _import_notice_text([]) == ""


def test_finishing_an_import_raises_the_notice_by_name_and_clears_the_status_bar(
    qapp, tmp_path, monkeypatch
):
    """Through the shell's real handlers, in the order the queue emits them.

    The recording is named apart from its id so the name/id rule can fail: a fixture whose id and
    name were both `rec_01` would pass with the id printed.
    """
    from pathlib import Path

    from detail.api.imports import ImportProgressFold, RecordingImportSpec
    from detail.gui.app import MainWindow
    from detail.storage import locations

    monkeypatch.setattr(locations, "experiments_root", lambda: tmp_path)
    window = MainWindow()
    experiment = Experiment.create("alpha", tmp_path)
    recording = experiment.add_recording("trial_001_escape_vis")
    assert recording.id != recording.name
    window._experiment = experiment
    fold = ImportProgressFold()
    fold.add(
        [
            RecordingImportSpec(
                id=recording.id, name=recording.name, video_parts=[Path("v.mp4")]
            )
        ]
    )

    window._on_import_started(recording.id)
    window._on_import_progress(fold.progress(recording.id, 0.5, "Copying"))
    assert (
        window.statusBar()
        .currentMessage()
        .startswith("Importing trial_001_escape_vis (1/1) — Copying")
    )
    assert not window._import_bar.isHidden(), "no bar while the import ran"
    assert window._import_bar.value() == 500, "the bar dropped the fraction"

    window._on_import_item_done(recording.id, True, "")
    window._on_import_progress(fold.finished(recording.id, True))
    window._on_import_idle()

    assert not window._export_notice.isHidden(), "the finished import was not announced"
    assert window._export_notice._label.text() == (
        "Imported trial_001_escape_vis. See it under Active processes."
    )
    assert (
        window.statusBar().currentMessage() == ""
    ), "the status bar still says the import is in progress after it finished"
    assert window._import_bar.isHidden(), "the bar outlived the import"


# --------------------------------------------------------------------------- #
# Cost
# --------------------------------------------------------------------------- #


def test_listing_imports_costs_one_read_per_recording(tmp_path, monkeypatch):
    """**Assert the slope, not the total.**

    `active_ids` is called inline on the UI thread in `closeEvent` — a declared exemption in
    `test_ui_thread_blocking.py`, granted when it read one record per *run*. Reading imports
    makes it O(recordings), which is the recorded class: nothing on a local disk, seconds over a
    share. Every `Recording` property is its own `recording.yaml` read and this wants three of
    them, so without the pin the slope is the number of fields, not the number of recordings.

    A wall clock measures nothing here — on this box a stat is tens of microseconds. Count the
    syscalls, and take the slope between two sizes so a per-recording cost cannot hide in the
    constant.

    Measured: **3.0** per recording pinned — one listing probe, one cache-validating stat, one
    parse — against **5.0** with the pin removed, where the two extra fields each cost their own
    round trip. The threshold sits between them rather than on either: at 3.0 it would go red on
    an incidental stat, and at 5.0 it would not notice a field being re-read.
    """
    from detail.storage import locations
    from tests.round_trips import counting

    def round_trips(count):
        root = tmp_path / f"ws{count}"
        root.mkdir()
        monkeypatch.setattr(locations, "experiments_root", lambda: root)
        experiment = Experiment.create("alpha", root)
        for index in range(count):
            recording = experiment.create_recording(f"rec_{index:03d}")
            recording_store.set_import_status(recording.dir, "queued")

        with counting(root) as seen:
            assert len(experiment.import_runs) == count
        return sum(seen.values())

    small, large = 4, 24
    slope = (round_trips(large) - round_trips(small)) / (large - small)

    assert slope <= 3.5, (
        f"{slope:.1f} round trips per recording. The quit guard reads this on the UI thread, "
        f"so a slope that tracks the field count rather than the recording count is a freeze "
        f"on a network workspace — check that the read is still inside `read_cache.pinned()`."
    )


# --------------------------------------------------------------------------- #
# Every status is counted as what it is (issue #28, finding 8)
# --------------------------------------------------------------------------- #
from detail.core.dataclasses import JobStatus  # noqa: E402

_EXPECTED_BUCKET = {
    JobStatus.PENDING: "waiting",
    JobStatus.RUNNING: "running",
    JobStatus.COMPLETE: "finished",
    JobStatus.FAILED: "failed",
    JobStatus.CANCELLED: "cancelled",
    JobStatus.PARTIAL: "partial",
}


def test_every_job_status_has_a_deliberate_summary_bucket():
    from detail.gui.active_processes import SUMMARY_BUCKET

    assert set(SUMMARY_BUCKET) == {s.value for s in JobStatus}
    assert set(_EXPECTED_BUCKET) == set(JobStatus)


@pytest.mark.parametrize("status", list(JobStatus), ids=lambda s: s.value)
def test_the_caption_counts_each_status_in_its_own_bucket(status):
    from detail.gui.active_processes import _summary

    bucket = _EXPECTED_BUCKET[status]
    expected = "1 running" if bucket == "running" else f"0 running · 1 {bucket}"
    assert _summary([_row("run", "run_001", status=status.value)]) == expected


def test_a_status_outside_the_table_is_named_not_called_finished():
    from detail.gui.active_processes import _summary

    assert (
        _summary([_row("run", "run_001", status="stalled")]) == "0 running · 1 stalled"
    )


def test_a_waiting_run_is_counted_as_waiting_and_named_after_running():
    """`1 running · 4 waiting · 1 failed`: until the queue had a screen a waiting run was
    counted as running. ``running`` is named first, as the screen's headline."""
    from detail.gui.active_processes import _summary

    rows = [_row("run", "run_001", status="failed")]
    rows += [_row("run", f"run_01{n}", status="pending") for n in range(4)]
    rows += [_row("analysis_run", "an_01", status="running")]
    assert _summary(rows) == "1 running · 4 waiting · 1 failed"


def test_a_waiting_import_is_not_counted_as_the_queues(monkeypatch):
    """A video import that waits in the app's own import queue also reads ``pending``. It is
    not in the job queue, so it is counted as it always was. Read off the table
    (`RunKind.survives_quit`), not off the import kind: a family that stops surviving a quit
    stops being counted as the queue's."""
    from dataclasses import replace

    from detail.gui.active_processes import _summary

    assert _summary([_row("import", "rec_01", status="pending")]) == "1 running"
    assert _summary([_row("export", "ex_01", status="pending")]) == (
        "0 running · 1 waiting"
    )
    monkeypatch.setattr(
        active,
        "RUN_KINDS",
        tuple(
            replace(spec, survives_quit=False) if spec.kind == "export" else spec
            for spec in active.RUN_KINDS
        ),
    )
    assert _summary([_row("export", "ex_01", status="pending")]) == "1 running"


# --------------------------------------------------------------------------- #
# The queue's screen (#287 step 5)
# --------------------------------------------------------------------------- #
@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """Experiments are listed from here, and from nowhere else."""
    from detail.storage import locations

    monkeypatch.setattr(locations, "experiments_root", lambda: tmp_path)
    return tmp_path


@pytest.fixture
def queue(workspace, monkeypatch) -> queue_rows.FullQueue:
    """Five runs in the queue, one of each thing a row can be, and one failed run the
    queue does not list (`tests/gui/queue_rows.py::full_queue`).

    **No scheduler is started on it.** The app wakes the queue once when it starts
    (`MainWindow.__init__`), and a queue file that holds work with no scheduler running
    is exactly what a wake starts one for: a real scheduler would then act on these
    hand-written entries under the test. That wake is not these tests' subject
    (`tests/gui/test_queue_on_open.py` has it), so it is stood in for."""
    queue_rows.no_wake(monkeypatch)
    return queue_rows.full_queue(workspace)


def _settled(page) -> bool:
    """Both reads have landed, and the rows on screen were scanned beside the queue as
    it was last read."""
    unread = active_processes._UNREAD
    return (
        not (page._scanning or queue_reads.reading(page) or page._busy)
        and page._signature is not unread
        and page._scanned is not unread
        and page._scanned == page._signature
    )


def _settle(qapp, page) -> None:
    drain_until(qapp, lambda: _settled(page))


def _read_again(qapp, page) -> None:
    """One more read of the queue, with the scan it may start."""
    queue_reads.read_again(qapp, page)
    _settle(qapp, page)


def _shown(qapp, **kwargs) -> ActiveProcessesPage:
    """The page as the shell shows it, read once, without ticks: a test asks
    for the next reading itself (`_read_again`), so none lands in the middle of one."""
    page = ActiveProcessesPage(on_open=lambda _run: None, **kwargs)
    page.resize(1400, 760)
    page.show()
    _settle(qapp, page)
    queue_reads.stop_ticks(page)
    return page


def _cells(page, section=None) -> list[list[str]]:
    """The rows of a section's table as shown, top to bottom, without the cue column."""
    section = section or page._runs
    model = section.view.model()
    width = len(section._columns)
    return [
        [model.index(r, c).data() or "" for c in range(width)]
        for r in range(model.rowCount())
    ]


def _run_ids(page) -> list[str]:
    return [row[_COLUMNS.index("run")] for row in _cells(page)]


def _select(qapp, page, run_id: str) -> None:
    page._runs.view.selectRow(_run_ids(page).index(run_id))
    qapp.processEvents()


def _buttons(page) -> dict[str, QPushButton]:
    return {
        "move_up": page._move_up,
        "move_down": page._move_down,
        "pause": page._pause,
        "start_anyway": page._start_anyway,
        "cancel": page._cancel,
    }


class _Spied:
    """Methods of ``Queue`` stood in for at their point of use: each call is written
    down with whether it ran on the UI thread, and raises ``refusal`` when one is set.
    """

    def __init__(self, monkeypatch, *names: str) -> None:
        self.calls: list[tuple] = []
        self.on_ui_thread: list[bool] = []
        self.refusal: BaseException | None = None
        for name in names:
            monkeypatch.setattr(Queue, name, self._stand_in(name))

    def _stand_in(self, name: str):
        def called(_queue, *args, **kwargs) -> None:
            self.calls.append((name, args, kwargs))
            self.on_ui_thread.append(
                threading.current_thread() is threading.main_thread()
            )
            if self.refusal is not None:
                raise self.refusal

        return called


@pytest.fixture
def boxes(monkeypatch) -> dict[str, list]:
    """Every message box the page opens, by kind, as ``(title, text)``. A question is
    answered Yes."""
    shown: dict[str, list] = {"question": [], "critical": []}

    def question(_parent, title, text, *_more):
        shown["question"].append((title, text))
        return QMessageBox.StandardButton.Yes

    def critical(_parent, title, text, *_more):
        shown["critical"].append((title, text))
        return QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QMessageBox, "question", staticmethod(question))
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(critical))
    return shown


def _click(qapp, page, button: QPushButton) -> None:
    """Click, and wait for the queue's answer to have been shown."""
    assert button.isEnabled(), f"{button.text()!r} is greyed: {button.toolTip()}"
    button.click()
    drain_until(qapp, lambda: not page._busy)
    _settle(qapp, page)


def test_the_runs_section_is_the_queue_line_columns_and_order(qapp, queue):
    """From a queue of five and one failed run that is not in it: the line above the
    table, the seven columns, the rows in queue order with the run that is not in the
    queue last and without a place. The line says only whether the queue runs: the counts
    are the table's. A run that waits has no start."""
    page = _shown(qapp)

    assert page._bar.isVisibleTo(page)
    assert page._bar.headline() == "Queue running"
    model = page._runs.view.model()
    across = Qt.Orientation.Horizontal
    assert [model.headerData(c, across) for c in range(len(_COLUMNS))] == [
        "order",
        "experiment",
        "what",
        "run",
        "status",
        "GPU",
        "started",
    ]
    assert _cells(page) == [
        ["1", "open_field", "detection", "run_021", "detection · 14 of 50", "0", "2026-12-28 09:12"],
        ["2", "open_field", "tracking", "run_022", "waiting for a GPU", "", ""],
        ["3", "home_cage", "detection", "run_004", queue_rows.BUSY_GPU["text"], "", ""],
        ["4", "home_cage", "embedding", "run_005", "paused", "", ""],
        ["5", "open_field", "detection", "run_019", queue_rows.CUT_OFF["text"], "", "2026-12-27 22:01"],
        ["", "open_field", "detection", "run_017", "failed", "", "2026-12-27 18:00"],
    ]  # fmt: skip
    assert page._runs._caption.isHidden() and page._runs._caption.text() == ""


def test_the_order_column_sorts_by_place_with_the_unlisted_last(qapp, queue):
    """Order is a number, so ten comes after nine, and a row that is not in the queue
    sorts after every place in it rather than before the first."""
    page = _shown(qapp)
    page._runs.view.sortByColumn(0, Qt.SortOrder.DescendingOrder)
    assert [row[0] for row in _cells(page)] == ["", "5", "4", "3", "2", "1"]
    page._runs.view.sortByColumn(0, Qt.SortOrder.AscendingOrder)
    assert [row[0] for row in _cells(page)] == ["1", "2", "3", "4", "5", ""]


_SELECT = active_processes.SELECT_A_RUN
_NOT_BUSY = "{label} is not waiting for a GPU that another program is using."

#: Step 5's table of the buttons under the Runs table, a row for each kind of row: the run
#: selected (``None``: no row), then each button as ``""`` when it applies, else the reason
#: it is greyed with, and what the one Pause / Resume button reads.
_BUTTON_CASES = [
    pytest.param(
        None, _SELECT, _SELECT, _SELECT, _SELECT, _SELECT, "Pause", id="no-row-selected"
    ),
    # Running on a GPU, first in the queue: it has started, so Cancel run is the way out.
    pytest.param(
        "run_021",
        "Already first in the queue.",
        "",
        "",
        _NOT_BUSY.format(label="detection"),
        "",
        "Pause",
        id="running",
    ),
    pytest.param(
        "run_022",
        "",
        "",
        "",
        _NOT_BUSY.format(label="tracking"),
        "",
        "Pause",
        id="waiting-for-a-gpu",
    ),
    # The one waiting reason Start anyway is offered for.
    pytest.param(
        "run_004",
        "",
        "",
        "",
        "",
        "",
        "Pause",
        id="waiting-for-a-busy-gpu",
    ),
    pytest.param(
        "run_005",
        "",
        "",
        "",
        _NOT_BUSY.format(label="embedding"),
        "",
        "Resume",
        id="paused-by-the-user",
    ),
    # Cut off by a restart, last in the queue: Resume or Cancel run, never Remove.
    pytest.param(
        "run_019",
        "",
        "Already last in the queue.",
        "",
        _NOT_BUSY.format(label="detection"),
        "",
        "Resume",
        id="cut-off-by-a-restart",
    ),
    pytest.param(
        "run_017",
        "Only work in the queue can be moved.",
        "Only work in the queue can be moved.",
        "Only work in the queue can be paused.",
        _NOT_BUSY.format(label="detection"),
        "This run has ended.",
        "Pause",
        id="failed-not-in-the-queue",
    ),
    # A run that is going and that the queue does not list: its kind's own cancel.
    pytest.param(
        "run_030",
        "Only work in the queue can be moved.",
        "Only work in the queue can be moved.",
        "Only work in the queue can be paused.",
        _NOT_BUSY.format(label="detection"),
        "",
        "Pause",
        id="running-not-in-the-queue",
    ),
]


@pytest.mark.parametrize(
    "run_id, move_up, move_down, pause, start_anyway, cancel, pause_reads",
    _BUTTON_CASES,
)
def test_each_button_is_offered_or_greyed_with_its_reason_for_each_kind_of_row(
    qapp, queue, run_id, move_up, move_down, pause, start_anyway, cancel, pause_reads
):
    """A button that does not apply is greyed, with the reason as its tooltip; one that
    applies carries no tooltip from an earlier row."""
    queue_rows.write_run(queue.open_field, "run_030", "running")
    page = _shown(qapp)
    if run_id is not None:
        _select(qapp, page, run_id)

    reasons = dict(
        move_up=move_up,
        move_down=move_down,
        pause=pause,
        start_anyway=start_anyway,
        cancel=cancel,
    )
    for name, button in _buttons(page).items():
        assert (button.isEnabled(), button.toolTip()) == (
            not reasons[name],
            reasons[name],
        ), name
    assert page._pause.text() == pause_reads
    not_started = run_id in ("run_022", "run_004", "run_005")
    assert page._cancel.text() == ("Remove from queue" if not_started else "Cancel run")


def test_a_run_with_a_recording_done_or_cancelled_is_cancelled_not_removed(queue):
    """One button: Remove from queue takes out only an entry none of whose pieces ever
    left waiting. A recording that is done, or was cancelled while it waited, or waits
    again after a resume with its reason kept, has left it: the button is Cancel run."""
    run = active.list_active()[1]
    assert run.run_id == "run_022"
    for piece in (
        {"state": "done"},
        {"state": "cancelled"},
        {"state": "starting"},
        {"state": "waiting", "reason": "cut off by a restart", "was_cut_off": True},
    ):
        listed = queue_rows.entry(
            queue.open_field, "run_022", "tracking", pieces={"recording_001": piece}
        )
        queue_files.write_queue([listed])
        entry = Queue.local().state().entries[0]
        buttons = active_processes.row_buttons(run, entry, 1)
        assert (buttons.cancel, buttons.removes) == ("", False), piece
    queue_files.write_queue([queue.waiting])
    entry = Queue.local().state().entries[0]
    buttons = active_processes.row_buttons(run, entry, 1)
    assert (buttons.cancel, buttons.removes) == ("", True)


def test_remove_from_queue_asks_first_then_removes_off_the_ui_thread(
    qapp, queue, monkeypatch, boxes
):
    """The question is the queue's, which says what is not kept."""
    spied = _Spied(monkeypatch, "remove", "cancel")
    page = _shown(qapp)
    _select(qapp, page, "run_022")
    assert page._cancel.text() == "Remove from queue"
    _click(qapp, page, page._cancel)
    assert boxes["question"] == [
        (
            "Remove from queue",
            "Remove tracking from the queue? Nothing has run; its settings are not kept.",
        )
    ]
    assert spied.calls == [("remove", (queue.waiting["id"],), {})]
    assert spied.on_ui_thread == [False]


def test_remove_declined_sends_nothing(qapp, queue, monkeypatch):
    spied = _Spied(monkeypatch, "remove", "cancel")
    page = _shown(qapp)
    _select(qapp, page, "run_022")
    _click(qapp, page, page._cancel)
    assert spied.calls == []
    assert page._cancel.isEnabled() and page._cancel.text() == "Remove from queue"


def test_a_run_that_started_before_the_remove_is_neither_removed_nor_cancelled(
    qapp, queue, monkeypatch, boxes
):
    """It started between the page's reading and the click: the queue's refusal is
    shown, and the button then reads what applies."""
    started = "tracking has started, so it cannot be removed. Cancel it instead."
    cancels = _Spied(monkeypatch, "cancel")

    def refuse(_self, _entry_id):
        running = queue_rows.entry(
            queue.open_field,
            "run_022",
            "tracking",
            state="running",
            pieces={"recording_001": {"state": "running"}},
        )
        queue_files.write_queue([{**running, "id": queue.waiting["id"]}])
        raise QueueRefusedError(started)

    monkeypatch.setattr(Queue, "remove", refuse)
    page = _shown(qapp)
    _select(qapp, page, "run_022")
    _click(qapp, page, page._cancel)
    assert boxes["critical"] == [("Queue", started)]
    assert cancels.calls == []
    drain_until(qapp, lambda: page._cancel.text() == "Cancel run")


def test_ended_runs_do_not_fill_the_table(qapp, queue):
    """A cancelled run is not listed, and a failed one for a week after the last change
    in its folder: a record does not say when it ended, and an old run that was tried
    again may have failed last night. What is in the queue is always listed."""
    week = active_processes.FAILED_SHOWN_DAYS * 24 * 3600
    for run_id, status, age in (
        ("run_040", "cancelled", 0),
        ("run_041", "failed", week - 3600),
        ("run_042", "failed", week + 3600),
    ):
        queue_rows.write_run(
            queue.open_field, run_id, status, created_at="2020-01-01T00:00:00Z"
        )
        folder = runs_store.run_dir(queue.open_field.dir, run_id)
        os.utime(folder, (time.time() - age,) * 2)
    page = _shown(qapp)
    assert sorted(_run_ids(page)) == [
        "run_004",
        "run_005",
        "run_017",
        "run_019",
        "run_021",
        "run_022",
        "run_041",
    ]
    # The listing itself keeps them all, for `detail queue list --all`.
    assert {"run_040", "run_042"} <= {run.run_id for run in active.list_active()}


def test_a_double_click_on_a_queued_row_opens_that_run(qapp, queue):
    opened = []
    page = ActiveProcessesPage(on_open=opened.append)
    page.show()
    _settle(qapp, page)
    row = _run_ids(page).index("run_004")
    page._runs.view.doubleClicked.emit(page._runs.view.model().index(row, 3))
    assert [(run.experiment_name, run.run_id) for run in opened] == [
        ("home_cage", "run_004")
    ]


@pytest.mark.parametrize(
    "run_id, button, method, sent",
    [
        ("run_022", "move_up", "move", {"by": -1}),
        ("run_022", "move_down", "move", {"by": 1}),
        ("run_022", "pause", "pause_entry", {}),
        ("run_005", "pause", "resume_entry", {}),
    ],
)
def test_move_and_pause_send_their_request_off_the_ui_thread(
    qapp, queue, monkeypatch, run_id, button, method, sent
):
    spied = _Spied(monkeypatch, "move", "pause_entry", "resume_entry")
    page = _shown(qapp)
    _select(qapp, page, run_id)
    entry = page._selected()[1]

    _click(qapp, page, _buttons(page)[button])

    assert spied.calls == [(method, (entry.id,), sent)]
    assert spied.on_ui_thread == [False]


def test_start_anyway_asks_first_with_the_queues_own_figures(
    qapp, queue, monkeypatch, boxes
):
    """The question is the one `detail queue start-anyway` asks, its three figures read
    from the queue file: GPU 1, 11.2 of 48.0 GB. Only a Yes sends the request."""
    spied = _Spied(monkeypatch, "start_anyway")
    page = _shown(qapp)
    _select(qapp, page, "run_004")

    _click(qapp, page, page._start_anyway)

    assert boxes["question"] == [
        (
            "Start anyway",
            "GPU 1 is being used by another program (11.2 of 48.0 GB in use). "
            "Starting detection there may make it, or the other program, run out of "
            "memory. Start anyway?",
        )
    ]
    assert spied.calls == [("start_anyway", (queue.busy_gpu["id"], 1), {})]
    assert spied.on_ui_thread == [False]


def test_start_anyway_declined_sends_nothing(qapp, queue, monkeypatch):
    """The suite answers every question No unless a test says otherwise."""
    spied = _Spied(monkeypatch, "start_anyway")
    page = _shown(qapp)
    _select(qapp, page, "run_004")
    _click(qapp, page, page._start_anyway)
    assert spied.calls == []
    assert page._start_anyway.isEnabled()


def test_the_start_anyway_question_is_read_off_the_ui_thread(
    qapp, queue, monkeypatch, boxes
):
    threads = []
    offer = api_queue.start_anyway_offer

    def read(entry_id):
        threads.append(threading.current_thread() is threading.main_thread())
        return offer(entry_id)

    monkeypatch.setattr(api_queue, "start_anyway_offer", read)
    _Spied(monkeypatch, "start_anyway")
    page = _shown(qapp)
    _select(qapp, page, "run_004")
    _click(qapp, page, page._start_anyway)
    assert threads == [False]


def test_start_anyway_of_a_run_that_no_longer_waits_shows_the_queues_refusal(
    qapp, queue, monkeypatch, boxes
):
    """The queue changed between the page's reading and the click."""
    spied = _Spied(monkeypatch, "start_anyway")
    page = _shown(qapp)
    _select(qapp, page, "run_004")
    entries = [
        {**raw, "start_anyway_gpu": None} for raw in queue_store.read_queue()["entries"]
    ]
    queue_files.write_queue(entries)
    _click(qapp, page, page._start_anyway)
    assert boxes["critical"] == [("Queue", _NOT_BUSY.format(label="detection"))]
    assert boxes["question"] == []
    assert spied.calls == []


def test_a_removal_that_stopped_half_way_can_be_finished(
    qapp, queue, monkeypatch, boxes
):
    """Nothing of it will start, and its Remove is all that is left to do."""
    entries = queue_store.read_queue()["entries"]
    for raw in entries:
        if raw["id"] == queue.waiting["id"]:
            raw.update(removing=True, status_text="being removed")
    queue_files.write_queue(entries)
    page = _shown(qapp)
    _select(qapp, page, "run_022")
    buttons = _buttons(page)
    remove = buttons.pop("cancel")
    assert {(button.isEnabled(), button.toolTip()) for button in buttons.values()} == {
        (False, queue_store.BEING_REMOVED_TEXT)
    }
    assert remove.isEnabled() and remove.text() == "Remove from queue"
    row = _run_ids(page).index("run_022")
    texts = {
        page._runs.view.model().index(row, column).data()
        for column in range(page._runs.view.model().columnCount())
    }
    assert "being removed" in texts
    spied = _Spied(monkeypatch, "remove")
    _click(qapp, page, remove)
    assert len(boxes["question"]) == 1
    assert spied.calls == [("remove", (queue.waiting["id"],), {})]


def test_cancel_run_asks_the_run_pages_question_then_tells_the_queue(
    qapp, queue, monkeypatch, boxes
):
    spied = _Spied(monkeypatch, "cancel")
    page = _shown(qapp)
    _select(qapp, page, "run_019")  # cut off by a restart: Cancel run is its way out

    _click(qapp, page, page._cancel)

    assert boxes["question"] == [
        ("Cancel run", "Cancel run run_019? Its in-flight workers will be stopped.")
    ]
    assert spied.calls == [("cancel", (queue.cut_off["id"],), {})]
    assert spied.on_ui_thread == [False]


def test_cancel_run_declined_cancels_nothing_and_leaves_the_buttons(
    qapp, queue, monkeypatch
):
    spied = _Spied(monkeypatch, "cancel")
    page = _shown(qapp)
    _select(qapp, page, "run_021")
    page._cancel.click()
    qapp.processEvents()
    assert spied.calls == [] and not page._busy
    assert page._cancel.isEnabled()


@pytest.mark.parametrize("held_before", [False, True], ids=["not-open", "open"])
def test_cancel_run_of_a_run_the_queue_does_not_list_is_its_kinds_own_cancel(
    qapp, queue, monkeypatch, boxes, held_before
):
    """A run that is going and has no entry (another account's queue, a run added before
    the queue): the cancel its kind names in `RUN_KINDS`, in the run's own experiment.
    This process lets go of that experiment again when it did not have it before, and
    keeps it when it did: the app goes on holding only the experiment it has open."""
    queue_rows.write_run(queue.home_cage, "run_030", "running")
    if not held_before:
        queue.home_cage.close()
    assert experiment_lock.held_here(queue.home_cage.dir) is held_before
    cancelled = []
    threads = []

    def cancel_run(experiment, run_id):
        cancelled.append((Path(experiment.dir).name, run_id))
        threads.append(threading.current_thread() is threading.main_thread())
        assert experiment_lock.held_here(experiment.dir)

    monkeypatch.setattr(Experiment, "cancel_run", cancel_run)
    spied = _Spied(monkeypatch, "cancel")
    page = _shown(qapp)
    _select(qapp, page, "run_030")

    _click(qapp, page, page._cancel)

    assert boxes["question"] == [
        ("Cancel run", "Cancel run run_030? Its in-flight workers will be stopped.")
    ]
    assert cancelled == [("home_cage", "run_030")] and threads == [False]
    assert spied.calls == [], "a run the queue does not list has no entry to cancel"
    assert experiment_lock.held_here(queue.home_cage.dir) is held_before


def test_a_cancel_outside_the_queue_keeps_an_experiment_opened_while_it_ran(
    qapp, queue, monkeypatch, boxes
):
    """The page cancels a run of an experiment the app does not have open, and the user
    opens that experiment before the cancel has ended (it can take seconds). The cancel
    let go of the experiment at its end, since this process had not held it before: the
    app then showed it open and held nothing. It is kept now."""
    queue_rows.write_run(queue.home_cage, "run_030", "running")
    queue.home_cage.close()
    assert not experiment_lock.held_here(queue.home_cage.dir)
    opened = []

    def cancel_run(experiment, run_id):
        opened.append(Experiment.open(experiment.dir))  # what the app's open does

    monkeypatch.setattr(Experiment, "cancel_run", cancel_run)
    page = _shown(qapp)
    _select(qapp, page, "run_030")

    _click(qapp, page, page._cancel)

    assert opened  # the stand-in ran: with none, the line below proves nothing
    assert experiment_lock.held_here(queue.home_cage.dir)


@pytest.mark.parametrize(
    "refusal",
    [
        QueueRefusedError("tracking is not waiting for a GPU that another program is using."),
        QueueNotAnsweringError("The queue on this computer did not answer. See /x/scheduler.log for why."),
    ],
    ids=["refused", "not-answering"],
)  # fmt: skip
@pytest.mark.parametrize("button", ["move_down", "pause", "start_anyway", "cancel"])
def test_a_refusal_is_shown_in_a_box_titled_queue_with_its_message_alone(
    qapp, queue, monkeypatch, boxes, button, refusal
):
    spied = _Spied(monkeypatch, "move", "pause_entry", "start_anyway", "cancel")
    spied.refusal = refusal
    page = _shown(qapp)
    _select(qapp, page, "run_004" if button != "cancel" else "run_021")

    _click(qapp, page, _buttons(page)[button])

    assert len(spied.calls) == 1
    assert boxes["critical"] == [("Queue", str(refusal))]
    assert not page._busy, "the buttons stayed greyed after the refusal"


def test_every_button_of_the_queue_is_greyed_until_the_answer(qapp, queue, monkeypatch):
    """A request may wait ten seconds for the scheduler. Until its answer no second one
    can be sent, and each greyed button says what it is waiting for."""
    entered, gate = threading.Event(), threading.Event()

    def pause(_queue) -> None:
        entered.set()
        assert gate.wait(30)

    monkeypatch.setattr(Queue, "pause", pause)
    page = _shown(qapp)
    _select(qapp, page, "run_022")
    page._bar.pause.click()
    drain_until(qapp, entered.is_set)
    waiting = [*_buttons(page).values(), page._bar.pause, page._bar.settings]
    try:
        for button in waiting:
            assert not button.isEnabled(), button.text()
            assert button.toolTip() == "Waiting for the queue…", button.text()
    finally:
        gate.set()
    drain_until(qapp, lambda: not page._busy)
    assert page._bar.pause.isEnabled() and page._move_up.isEnabled()


def test_pause_queue_and_resume_queue_are_one_button_by_the_users_pause(
    qapp, queue, monkeypatch
):
    spied = _Spied(monkeypatch, "pause", "resume")
    page = _shown(qapp)
    assert page._bar.pause.text() == "Pause queue"
    _click(qapp, page, page._bar.pause)

    queue.write(paused=True, paused_reason="user")
    _read_again(qapp, page)
    assert page._bar.pause.text() == "Resume queue"
    assert page._bar.headline() == "Queue paused"
    _click(qapp, page, page._bar.pause)

    assert spied.calls == [("pause", (), {}), ("resume", (), {})]
    assert spied.on_ui_thread == [False, False]


def test_the_page_shows_its_own_change_without_waiting_for_a_tick(
    qapp, queue, monkeypatch
):
    monkeypatch.setattr(
        Queue, "pause", lambda _queue: queue.write(paused=True, paused_reason="user")
    )
    page = _shown(qapp)  # it ticks no more
    page._bar.pause.click()
    drain_until(qapp, lambda: page._bar.headline() == "Queue paused")
    _settle(qapp, page)


def test_resume_cut_off_runs_is_shown_only_while_a_run_is_cut_off(qapp, queue):
    page = _shown(qapp)
    assert page._bar.resume_cut_off.isVisibleTo(page)

    queue.write(queue.entries[:4])
    _read_again(qapp, page)
    assert not page._bar.resume_cut_off.isVisibleTo(page)
    assert page._bar.headline() == "Queue running"


def test_resume_cut_off_runs_resumes_each_such_run_and_ends_no_pause(
    qapp, queue, monkeypatch
):
    """`resume_entry` for each entry a restart paused, in queue order, in one busy call;
    never `resume_queue`, and never the run the user paused themself."""
    also_cut_off = queue_rows.entry(
        queue.home_cage,
        "run_006",
        state="cut_off",
        paused=True,
        paused_reason="restart",
        pieces={"recording_001": {"state": "cut_off"}},
    )
    queue_rows.write_run(queue.home_cage, "run_006", "running")
    queue.write([also_cut_off, *queue.entries], paused=True, paused_reason="user")
    spied = _Spied(monkeypatch, "resume_entry", "resume")
    page = _shown(qapp)

    _click(qapp, page, page._bar.resume_cut_off)

    assert spied.calls == [
        ("resume_entry", (also_cut_off["id"],), {}),
        ("resume_entry", (queue.cut_off["id"],), {}),
    ]
    assert spied.on_ui_thread == [False, False]


def test_the_queue_put_back_text_is_shown_under_the_line_while_it_applies(qapp, queue):
    page = _shown(qapp)
    assert page._bar.notice() == ""

    scheduler = {"pid": 1, "create_time": 1.0, "started_at": "2026-12-15T09:40:00Z"}
    queue.write(scheduler=scheduler, rebuilt_at="2026-12-15T09:39:10Z")
    _read_again(qapp, page)

    said = Queue.local().rebuilt_notice()
    assert said.startswith(
        "The queue's file could not be read and was put back as it was at "
    )
    assert page._bar.notice() == said
    assert page._bar._notice.isVisibleTo(page)
    assert page._bar.headline() == "Queue running"


def test_a_queue_file_that_cannot_be_read_says_so_and_greys_the_lines_buttons(
    qapp, queue
):
    """The rows stay: a queue that cannot be read costs the queue's columns, never the
    listing. The line's buttons carry the sentence as their reason."""
    queue_files.spoil_queue()
    page = _shown(qapp)

    said = page._bar.headline()
    assert said.startswith("The queue file could not be read (") and said.endswith(").")
    assert page._bar.isVisibleTo(page)
    for button in (page._bar.pause, page._bar.settings):
        assert not button.isEnabled() and button.toolTip() == said
    assert not page._bar.resume_cut_off.isVisibleTo(page)
    assert len(_cells(page)) == 6 and {row[0] for row in _cells(page)} == {""}

    # Readable again: the line is the headline, in its own colour, and the buttons work.
    queue.write()
    _read_again(qapp, page)
    assert page._bar.headline() == "Queue running"
    assert page._bar.pause.isEnabled() and page._bar.pause.toolTip() == ""
    assert page._bar._headline.palette() == page._bar._plain
    assert [row[0] for row in _cells(page)] == ["1", "2", "3", "4", "5", ""]


def test_the_queue_is_read_every_two_seconds_only_while_the_page_is_shown(
    qapp, queue, monkeypatch
):
    reads = []
    read = active_processes._read_the_queue
    monkeypatch.setattr(
        active_processes, "_read_the_queue", lambda: reads.append(1) or read()
    )
    page = ActiveProcessesPage(on_open=None)
    timer = page._listener.timer
    assert not timer.isActive(), "a page nobody has shown reads no queue"
    assert reads == []

    page.show()
    assert timer.isActive() and timer.interval() == 2000
    _settle(qapp, page)
    assert reads, "shown: read at once, not two seconds later"

    # The timer's own tick is what reads, each time it fires.
    before = len(reads)
    timer.timeout.emit()
    _settle(qapp, page)
    assert len(reads) == before + 1

    page.hide()
    assert not timer.isActive()
    timer.timeout.emit()
    _settle(qapp, page)
    assert len(reads) == before + 1, "a hidden page reads no queue"
    page.show()
    assert timer.isActive()
    _settle(qapp, page)


def test_a_tick_starts_no_read_while_the_last_one_still_runs(qapp, queue, monkeypatch):
    entered, gate, reads = threading.Event(), threading.Event(), []
    read = active_processes._read_the_queue

    def slow():
        reads.append(1)
        entered.set()
        assert gate.wait(30)
        return read()

    monkeypatch.setattr(active_processes, "_read_the_queue", slow)
    gate.set()
    page = _shown(qapp)
    gate.clear()
    entered.clear()
    reads.clear()
    try:
        page._listener._tick()
        drain_until(qapp, entered.is_set)
        page._listener._tick()
        page._listener._tick()
    finally:
        gate.set()
    _settle(qapp, page)
    assert len(reads) == 1


def test_a_refill_keeps_the_selected_row_selected(qapp, queue):
    """A row is its queue entry, not its place: the rows are filled again, and then
    again in another order, and the run someone selected is still the one selected."""
    page = _shown(qapp)
    _select(qapp, page, "run_004")

    page.refresh()
    drain_until(qapp, lambda: not page._scanning)
    assert page._runs.selected().run_id == "run_004"

    # Moved to the front of the queue by someone else.
    queue.write(
        [queue.busy_gpu, queue.running, queue.waiting, queue.paused, queue.cut_off]
    )
    _read_again(qapp, page)
    assert _run_ids(page)[:2] == ["run_004", "run_021"]
    assert page._runs.selected().run_id == "run_004"
    assert not page._move_up.isEnabled()
    assert page._move_up.toolTip() == "Already first in the queue."


def test_a_selected_run_stays_selected_when_it_leaves_the_queue(qapp, queue):
    """Its identity changes with it (its entry is gone), and it is still the same run."""
    page = _shown(qapp)
    _select(qapp, page, "run_021")

    queue_rows.write_run(queue.open_field, "run_021", "failed")
    queue.write(queue.entries[1:])
    _read_again(qapp, page)

    assert page._runs.selected().run_id == "run_021"
    assert _cells(page)[-2][:5] == ["", "open_field", "detection", "run_021", "failed"]
    assert page._cancel.toolTip() == "This run has ended."


def test_a_reading_writes_the_queues_cells_into_the_rows_where_they_are(
    qapp, queue, monkeypatch
):
    """The same entries in the same states: the Status and GPU cells change in place,
    no row is taken out and put back, and the records are not scanned again."""
    page = _shown(qapp)
    scans = []
    monkeypatch.setattr(active, "list_active", lambda **_kw: scans.append(1) or [])
    _select(qapp, page, "run_021")
    removed = []
    page._runs.view.model().rowsRemoved.connect(lambda *_a: removed.append(1))

    running = queue_rows.entry(
        queue.open_field,
        "run_021",
        state="running",
        status_text="detection · 15 of 50",
        pieces={"recording_001": {"state": "running", "gpus": [0, 1]}},
    )
    running["id"] = queue.running["id"]
    queue.write([running, *queue.entries[1:]])
    _read_again(qapp, page)

    assert _cells(page)[0][4:6] == ["detection · 15 of 50", "0, 1"]
    assert scans == [] and removed == []
    assert page._runs.selected().run_id == "run_021"


def test_a_change_in_the_entries_runs_the_record_scan_again(qapp, queue, monkeypatch):
    """A finished run leaves the list and a failed one appears: the record scan runs
    again when the set of entries, or an entry's state, differs from the last read, and
    only then."""
    page = _shown(qapp)
    scans = []
    listing = active.list_active
    monkeypatch.setattr(
        active, "list_active", lambda **kw: scans.append(1) or listing(**kw)
    )

    _read_again(qapp, page)
    assert scans == [], "nothing changed: the records were scanned again anyway"

    # The running run finished, and the first waiting one started.
    queue_rows.write_run(queue.open_field, "run_021", "complete")
    queue_rows.write_run(queue.open_field, "run_022", "running", module_id="tracking")
    started = queue_rows.entry(
        queue.open_field,
        "run_022",
        "tracking",
        state="running",
        status_text="tracking · 0 of 1",
        pieces={"recording_001": {"state": "running", "gpus": [0]}},
    )
    queue.write([started, *queue.entries[2:]])
    _read_again(qapp, page)

    assert scans == [1]
    assert _run_ids(page) == ["run_022", "run_004", "run_005", "run_019", "run_017"]
    assert _cells(page)[0][:1] + _cells(page)[0][4:6] == ["1", "tracking · 0 of 1", "0"]


# --------------------------------------------------------------------------- #
# Queue settings…
# --------------------------------------------------------------------------- #


def test_queue_settings_is_the_models_one_field(qapp):
    """Its label, bounds and help are `QueueSettings.cpu_slots`'s, and none is written in
    the dialog: read here from the model, so a change there changes the dialog."""
    field = QueueSettings.model_fields["cpu_slots"]
    dialog = QueueSettingsDialog(6)
    dialog.show()
    qapp.processEvents()

    labels = [label.text() for label in dialog.findChildren(QLabel) if label.text()]
    assert labels == [f"{field.json_schema_extra['label']}:"]
    assert labels == ["Runs without a GPU at once:"]
    box = dialog._slots
    assert (box.minimum(), box.maximum()) == (1, 64)
    assert box.toolTip() == field.description
    assert dialog.cpu_slots() == 6, "it opens on the queue's current number"
    assert dialog.windowTitle() == "Queue settings"


def test_queue_settings_ok_sends_the_number_off_the_ui_thread_and_closes(
    qapp, monkeypatch
):
    spied = _Spied(monkeypatch, "set_cpu_slots")
    dialog = QueueSettingsDialog(6)
    dialog.show()
    dialog._slots.setValue(3)

    dialog._ok.click()
    drain_until(qapp, lambda: dialog.result() == QDialog.DialogCode.Accepted)

    assert spied.calls == [("set_cpu_slots", (3,), {})]
    assert spied.on_ui_thread == [False]


def test_queue_settings_shows_a_refusal_and_stays_open(qapp, monkeypatch, boxes):
    spied = _Spied(monkeypatch, "set_cpu_slots")
    spied.refusal = QueueNotAnsweringError(
        "The queue on this computer did not answer. See /x/scheduler.log for why."
    )
    dialog = QueueSettingsDialog(6)
    dialog.show()

    dialog._ok.click()
    drain_until(qapp, lambda: boxes["critical"])

    assert boxes["critical"] == [("Queue", str(spied.refusal))]
    assert dialog.isVisible() and dialog.result() != QDialog.DialogCode.Accepted
    assert dialog._ok.isEnabled() and dialog._ok.toolTip() == ""


def test_queue_settings_closed_while_its_request_waits_says_so_and_waits(
    qapp, monkeypatch
):
    """The request cannot be taken back once sent, so a close waits for the answer: the
    window never closes as cancelled on a setting that was changed."""
    entered, gate = threading.Event(), threading.Event()

    def set_cpu_slots(_queue, _n) -> None:
        entered.set()
        assert gate.wait(30)

    monkeypatch.setattr(Queue, "set_cpu_slots", set_cpu_slots)
    dialog = QueueSettingsDialog(6)
    dialog.show()
    dialog._ok.click()
    drain_until(qapp, entered.is_set)
    try:
        dialog.reject()
        assert dialog.isVisible()
        assert dialog._status.text() == (
            "Still waiting for the queue to answer. This window closes when it does."
        )
        assert not dialog._ok.isEnabled()
        assert dialog._ok.toolTip() == "Waiting for the queue…"
    finally:
        gate.set()
    drain_until(qapp, lambda: dialog.result() == QDialog.DialogCode.Accepted)


def test_queue_settings_opens_from_the_line_on_the_queues_current_number(
    qapp, queue, monkeypatch
):
    """Reached the way a user reaches it. The queue file's setting is 2, which is not
    this computer's default."""
    opened = []
    monkeypatch.setattr(
        QueueSettingsDialog,
        "exec",
        lambda dialog: opened.append((dialog.cpu_slots(), dialog.parent())) or 0,
    )
    page = _shown(qapp)
    page._bar.settings.click()
    assert opened == [(2, page)]


# --------------------------------------------------------------------------- #
# The preview builds' row
# --------------------------------------------------------------------------- #


def test_the_preview_builds_are_one_row_of_imports_that_opens_nothing(qapp):
    """While the open experiment's preview queue builds: the experiment in its
    Experiment cell, `building previews · k of n` in its Status cell, and no cue that it
    opens anything. It is no import, so the caption does not count it."""
    counts = {"now": ("open_field", 2, 5)}
    opened = []
    page = ActiveProcessesPage(
        on_open=opened.append, preview_counts=lambda: counts["now"]
    )
    page._show([_row("import", "rec_01", label="Habituation day 1")])

    assert _cells(page, page._imports) == [
        ["p", "Habituation day 1", "rec_01", "running", "2026-09-13 12:00"],
        ["open_field", "", "", "building previews · 2 of 5", ""],
    ]
    model = page._imports.view.model()
    cue = len(_IMPORT_COLUMNS)
    assert [model.index(r, cue).data() or "" for r in range(2)] == ["›", ""]
    assert page._imports._caption.text() == (
        "1 running — double-click a row to open it"
    )
    page._imports.view.doubleClicked.emit(model.index(1, 0))
    assert opened == []

    # The count moves with the builds, at the page's own tick; the row goes when they end.
    counts["now"] = ("open_field", 3, 5)
    page._listener.timer.timeout.emit()
    assert _cells(page, page._imports)[1][3] == "building previews · 3 of 5"
    counts["now"] = None
    page._listener.timer.timeout.emit()
    assert len(_cells(page, page._imports)) == 1


def test_the_preview_count_moves_on_while_a_read_of_the_queue_hangs(
    qapp, queue, monkeypatch
):
    counts = {"now": ("open_field", 2, 5)}
    gate = threading.Event()
    gate.set()
    read = active_processes._read_the_queue
    monkeypatch.setattr(
        active_processes, "_read_the_queue", lambda: gate.wait(30) and read()
    )
    page = _shown(qapp, preview_counts=lambda: counts["now"])
    assert _cells(page, page._imports)[-1][3] == "building previews · 2 of 5"
    gate.clear()
    try:
        page._listener._tick()
        counts["now"] = ("open_field", 3, 5)
        page._listener.timer.blockSignals(False)
        page._listener.timer.timeout.emit()
        assert queue_reads.reading(page)
        assert _cells(page, page._imports)[-1][3] == "building previews · 3 of 5"
    finally:
        gate.set()
    _settle(qapp, page)


def test_the_preview_row_alone_invites_no_double_click(qapp):
    page = ActiveProcessesPage(
        on_open=None, preview_counts=lambda: ("open_field", 0, 3)
    )
    page._show([])
    assert _cells(page, page._imports) == [
        ["open_field", "", "", "building previews · 0 of 3", ""]
    ]
    assert not page._imports._table.view.isHidden()
    assert page._imports._caption.text() == "0 running"


def test_no_preview_row_before_the_imports_have_been_read(qapp):
    """The section still says it is reading: a row in it would be a claim about a
    listing nobody has read."""
    page = ActiveProcessesPage(
        on_open=None, preview_counts=lambda: ("open_field", 0, 3)
    )
    assert page._reading
    page._sync_previews()
    assert page._imports._table.isHidden()


def test_the_shell_hands_the_page_the_open_experiments_preview_counts(qapp, workspace):
    """The page reads no file for the row: the shell tells it, from the preview queue it
    already holds. Nothing building is ``None``."""
    from types import SimpleNamespace

    from detail.gui.app import MainWindow

    window = MainWindow()
    window._switch_mode("runs")
    page = window.findChild(ActiveProcessesPage)
    assert page._preview_counts == window._preview_counts

    assert window._preview_counts() is None  # no experiment open
    building = SimpleNamespace(
        busy=True, experiment=SimpleNamespace(name="open_field"), counts=lambda: (1, 4)
    )
    window._preview_queue = building
    assert window._preview_counts() == ("open_field", 1, 4)
    building.busy = False
    assert window._preview_counts() is None

    # The experiment was deleted while its previews built: no name, so no row, and
    # nothing raised into the page's timer every two seconds.
    class _Gone:
        @property
        def name(self):
            raise FileNotFoundError("no config.yaml in /gone")

    window._preview_queue = SimpleNamespace(
        busy=True, experiment=_Gone(), counts=lambda: (1, 4)
    )
    assert window._preview_counts() is None
    window._preview_queue = None


# --------------------------------------------------------------------------- #
# One question for a cancel, wherever it is asked
# --------------------------------------------------------------------------- #


def test_every_kind_of_run_the_runs_table_lists_has_a_cancel_question():
    """Cancel run asks the question that run's own page asks, from one table. A family
    added to `RUN_KINDS` without one would list rows whose Cancel run can never be
    offered, so it fails here first. An import is cancelled from its own page only."""
    listed = {spec.kind for spec in active.RUN_KINDS if spec.survives_quit}
    assert set(pages.CANCEL_QUESTIONS) == listed
    assert pages.cancel_question("model", "model_03") == (
        "Cancel model",
        "Cancel model model_03? Its training worker will be stopped and this run "
        "discarded. To keep the weights it has reached, use Stop and keep.",
    )


def _cancels_asked_in_their_own_words(source: str) -> list[int]:
    """The line of each `_confirm_and_cancel(...)` in ``source`` that does not take its
    title and text from `cancel_question`."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if not (
            isinstance(node, ast.Call)
            and getattr(node.func, "id", None) == "_confirm_and_cancel"
        ):
            continue
        starred = [arg.value for arg in node.args if isinstance(arg, ast.Starred)]
        if not any(
            isinstance(value, ast.Call)
            and getattr(value.func, "id", None) == "cancel_question"
            for value in starred
        ):
            found.append(node.lineno)
    return found


def test_every_cancel_in_the_app_asks_the_tables_question():
    """A run is cancelled from its own page and from Active processes. Each site that
    wrote its own sentence would be a second answer to "what does cancelling do"."""
    gui = pathlib.Path(detail.__file__).parent / "gui"
    asked = 0
    for source in sorted(gui.rglob("*.py")):
        text = source.read_text(encoding="utf-8-sig")
        asked += text.count("_confirm_and_cancel(") - text.count(
            "def _confirm_and_cancel("
        )
        assert _cancels_asked_in_their_own_words(text) == [], source.name
    assert asked >= 7, "the scan found fewer cancels than the app has"


def test_the_cancel_scan_would_catch_a_page_with_its_own_sentence():
    own = (
        "def _cancel(self):\n"
        "    _confirm_and_cancel(\n"
        '        self, "Cancel run", f"Cancel {self._run_id}?", self._work, self._build\n'
        "    )\n"
    )
    assert _cancels_asked_in_their_own_words(own) == [2]
    asked = own.replace(
        '"Cancel run", f"Cancel {self._run_id}?"',
        '*cancel_question("run", self._run_id)',
    )
    assert _cancels_asked_in_their_own_words(asked) == []


# --------------------------------------------------------------------------- #
# Rendered, and read
# --------------------------------------------------------------------------- #


def test_the_queues_screen_fits_a_laptop_window_with_a_full_queue(
    qapp, queue, monkeypatch
):
    """Through the shell, at 1440×810, with a full queue, an import and the preview
    builds' row: every button is whole, the status text that is longest is not cut, and
    the Runs table does not scroll sideways (`tests/gui/test_laptop_layout.py` holds that
    nothing runs past what holds it). With ``DETAIL_QUEUE_SCREEN_RENDER_DIR`` set the
    pictures are saved there, for the author to read: a screen is not done until its
    picture has been looked at."""
    from detail.gui.app import MainWindow

    recording = queue.open_field.add_recording("Habituation day 1")
    recording_store.set_import_status(recording.dir, "importing")
    scheduler = {"pid": 1, "create_time": 1.0, "started_at": "2026-12-15T09:40:00Z"}
    queue.write(scheduler=scheduler, rebuilt_at="2026-12-15T09:39:10Z")
    monkeypatch.setattr(
        MainWindow, "_preview_counts", lambda _window: ("open_field", 2, 5)
    )
    window = MainWindow()
    window.resize(1440, 810)
    window.show()
    window._switch_mode("runs")
    page = window.findChild(ActiveProcessesPage)
    _settle(qapp, page)
    queue_reads.stop_ticks(page)
    _select(qapp, page, "run_004")
    qapp.processEvents()

    for button in page.findChildren(QPushButton):
        assert button.width() >= button.sizeHint().width(), button.text()
    view = page._runs.view
    status = _COLUMNS.index("status")
    assert queue_rows.CUT_OFF["text"] in [row[status] for row in _cells(page)]
    assert view.columnWidth(status) >= view.sizeHintForColumn(
        status
    ), "the longest waiting text is cut"
    assert view.horizontalScrollBar().maximum() == 0, "the Runs table scrolls sideways"
    assert _cells(page, page._imports)[-1][3] == "building previews · 2 of 5"
    assert (
        not queue_store.scheduler_alive()
    ), "the app started a scheduler on this queue"
    if _RENDER_DIR:
        window.grab().save(str(pathlib.Path(_RENDER_DIR) / "active_processes_full.png"))
        queue_files.spoil_queue()
        queue_reads.read_again(qapp, page)
        drain_until(qapp, lambda: page._state is None)
        qapp.processEvents()
        window.grab().save(
            str(pathlib.Path(_RENDER_DIR) / "active_processes_unreadable.png")
        )


def test_queue_settings_is_whole_at_the_size_it_opens(qapp):
    """Its one row and its buttons, none cut, also once it says it is still waiting.
    Saved beside the screen's pictures when ``DETAIL_QUEUE_SCREEN_RENDER_DIR`` is set.
    """
    dialog = QueueSettingsDialog(6)
    dialog.show()
    qapp.processEvents()

    def whole() -> None:
        """Each thing with words on it is as large as it asks to be. The line that
        wraps asks for a height at its width, which is checked beside it."""
        for widget in (*dialog.findChildren(QLabel), dialog._slots, dialog._ok):
            if not (widget.isVisibleTo(dialog) and widget.text()):
                continue
            if isinstance(widget, QLabel) and widget.wordWrap():
                continue
            hint = widget.sizeHint()
            assert widget.width() >= hint.width(), widget.text()
            assert widget.height() >= hint.height(), widget.text()

    whole()
    if _RENDER_DIR:
        dialog.grab().save(str(pathlib.Path(_RENDER_DIR) / "queue_settings.png"))
    dialog._still_waiting()
    drain_until(qapp, lambda: dialog._status.isVisibleTo(dialog))
    qapp.processEvents()
    status = dialog._status
    assert status.height() >= status.heightForWidth(status.width())
    whole()
    if _RENDER_DIR:
        dialog.grab().save(
            str(pathlib.Path(_RENDER_DIR) / "queue_settings_waiting.png")
        )
