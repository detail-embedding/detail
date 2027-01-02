"""A waiting run's page in the app against a real scheduler (``DESIGN_PLAN.md`` §15 *The
job queue in the API, the CLI and the app*, the table **In the app**).

``tests/gui/test_run_queue.py`` holds a waiting run's page against hand-written queue
files, with the ``Queue`` methods spied. **Here a scheduler answers.** Each test lets
``Queue`` start a real one, and the page's own buttons send its requests: what each
then reads back is what the scheduler wrote.

**The class this holds: a screen that passes against its stand-in and not against the
queue.** A spied ``remove`` deletes the record the test tells it to. The real one opens
the run's experiment, asks the scheduler, and undoes what the launch wrote, on another
thread of the app, which holds that experiment and may be streaming that run. So the
page is followed here through the real call: the request, the record on disk, the
stream of the run that is removed, and what the page then shows.

The queue is paused first, so that nothing is given a GPU or a slot: no worker is
started, and no test here starts an executor run.

**What a change selects this file through** (``tests/impact.py`` reads a test file for
the modules it names): ``detail.gui.run_queue``, ``detail.gui.pages``,
``detail.api.queue``, ``detail.executor.scheduler`` and ``detail.storage.queue_store``.
"""

from __future__ import annotations

import threading

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QMessageBox  # noqa: E402
from PyQt6.QtWidgets import QPushButton  # noqa: E402

from detail.api.experiment import Experiment  # noqa: E402
from detail.api.queue import Queue  # noqa: E402
from detail.gui import pages as gui_pages  # noqa: E402
from detail.gui.run_queue import QueueRunRow  # noqa: E402
from detail.storage import queue_store  # noqa: E402
from detail.storage import run_facts  # noqa: E402
from detail.storage import runs as runs_store  # noqa: E402
from tests import code_stand_in  # noqa: E402
from tests import lock_stand_in  # noqa: E402
from tests import queue_files  # noqa: E402
from tests import queue_stand_in  # noqa: E402
from tests import waits  # noqa: E402
from tests.gui import queue_reads  # noqa: E402
from tests.gui.conftest import drain_busy_calls  # noqa: E402
from tests.gui.conftest import drain_until  # noqa: E402

#: What a waiting run's line says while the queue is paused.
QUEUE_PAUSED = "waiting: the queue is paused"

RECORDINGS = ("recording_001", "recording_002", "recording_003")


@pytest.fixture(autouse=True)
def _nothing_is_left_running():
    """At a test's end the scheduler of its queue folder is stopped and reaped, and
    this process's holds are forgotten."""
    yield
    queue_stand_in.stop_left_running(queue_store.queue_dir(create=False))
    lock_stand_in.forget_holds()


@pytest.fixture
def experiment(tmp_path) -> Experiment:
    """An experiment this process holds, as the app holds the one it has open."""
    made = Experiment.create("open_field", tmp_path)
    for recording_id in RECORDINGS:
        made.create_recording(recording_id)
    return made


def _add(entry: dict) -> None:
    answer = queue_store.ask("add", entry, code=code_stand_in.session_copy())
    assert answer["ok"], answer


def _page(qapp, experiment, run_id: str, left: list):
    """The run's page as the shell opens it: streaming the waiting run, shown, with
    its row read once."""
    page = gui_pages.RunDetailPage(
        experiment,
        run_id,
        live=experiment.attach_active_run(run_id),
        on_deleted=lambda: left.append(True),
    )
    page.resize(1100, 700)
    page.show()
    qapp.processEvents()
    row = page.findChild(QueueRunRow)
    drain_until(qapp, lambda: row._read_once)
    queue_reads.stop_ticks(row)  # each step below starts its own read
    return page, row


def _click(qapp, row, text: str) -> None:
    """Click a button of the row, and wait for the queue's answer and the read after it."""
    [button] = [
        b
        for b in row.findChildren(QPushButton)
        if b.text() == text and b.isVisibleTo(row)
    ]
    assert button.isEnabled(), (text, button.toolTip())
    button.click()
    drain_until(qapp, lambda: not row._asking, timeout_ms=60_000)
    drain_busy_calls(qapp)
    queue_reads.wait(qapp, row)


def _answer_yes(monkeypatch) -> list[str]:
    asked: list[str] = []

    def question(_parent, _title, text, *_more, **_kw):
        asked.append(text)
        return QMessageBox.StandardButton.Yes

    def critical(_parent, title, text, *_more, **_kw):
        raise AssertionError(f"a refusal was shown: {title}: {text}")

    monkeypatch.setattr(QMessageBox, "question", staticmethod(question))
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(critical))
    return asked


def test_pause_resume_and_remove_on_a_waiting_runs_page_change_the_queue(
    qapp, experiment, monkeypatch
):
    queue = Queue.local()
    queue.pause()
    ahead = queue_stand_in.job_entry(experiment.dir, run_id="an_01")
    queue_stand_in.prepare_job(ahead)
    _add(ahead)
    record = queue_files.processing_run(experiment, "run_001", RECORDINGS[:2])
    entry = queue_stand_in.run_entry(experiment.dir, RECORDINGS[:2], run_id="run_001")
    queue_files.added_as(record.parent, entry)
    _add(entry)
    asked = _answer_yes(monkeypatch)
    left: list = []
    page, row = _page(qapp, experiment, "run_001", left)
    stream = page._worker
    ui_thread = threading.get_ident()

    assert row.isVisibleTo(page)
    assert row._line.text() == f"{QUEUE_PAUSED} · number 2 in the queue"

    # Pause: the scheduler pauses this one entry, and the row reads it back.
    _click(qapp, row, "Pause")
    listed = queue.entry(entry["id"])
    assert (listed.paused, listed.paused_reason) == (True, "user")
    assert row._line.text() == "paused · number 2 in the queue"
    assert queue.entry(ahead["id"]).paused is False

    # Resume: it takes its place again.
    _click(qapp, row, "Resume")
    assert queue.entry(entry["id"]).paused is False
    assert row._line.text() == f"{QUEUE_PAUSED} · number 2 in the queue"
    assert stream.isRunning(), "the page stopped streaming its waiting run"

    # Remove from queue: the entry and the launch's record go, and the page is left.
    folder = runs_store.run_dir(experiment.dir, "run_001")
    assert folder.is_dir()
    _click(qapp, row, "Remove from queue")
    drain_until(qapp, lambda: left == [True])

    assert asked == [
        "Remove detection from the queue? Nothing has run; its settings are not kept."
    ]
    assert [each.id for each in queue.state().entries] == [ahead["id"]]
    assert not folder.exists(), "the launch's record is still there"
    assert experiment.processing_runs == []
    # The stream of the removed run ended by itself, and raised nothing on its thread.
    waits.finished(stream, "the stream of the removed run")
    qapp.processEvents()
    assert threading.get_ident() == ui_thread
    page.close()


def test_removing_a_retrys_entry_on_its_page_puts_the_run_back_and_stays(
    qapp, experiment, monkeypatch
):
    """The run holds results. Its page asks the retry's question, the real remove puts
    the record and its libraries reference back, and the page stays, on a run that is
    failed again and can be retried or deleted."""
    Queue.local().pause()
    failed = {
        "run_id": "track_01",
        "status": "failed",
        "error": "ValueError: no frames",
    }
    per_recording = {"recording_001": dict(failed)}
    queue_files.processing_run(
        experiment, "run_001", RECORDINGS, status="failed", per_recording=per_recording
    )
    run_dir = runs_store.run_dir(experiment.dir, "run_001")
    reference = queue_files.added_as(run_dir, "q0ld000")
    was = runs_store.read_run(experiment.dir, "run_001"), reference.read_bytes()
    before = {
        "status": "failed",
        "per_recording": {"recording_001": dict(failed)},
        "libraries": run_facts.read_libraries(reference),
    }
    # What ``retry_run`` then writes: every incomplete recording is pending again.
    record = runs_store.read_run(experiment.dir, "run_001")
    for recording_id in RECORDINGS:
        record["per_recording"][recording_id] = {"run_id": None, "status": "pending"}
    record["status"] = "pending"
    runs_store.write_run(experiment.dir, "run_001", record)
    entry = queue_stand_in.run_entry(
        experiment.dir, RECORDINGS, run_id="run_001", module_id="tracking"
    )
    queue_files.added_as(run_dir, entry)
    _add({**entry, "record_before": before})
    asked = _answer_yes(monkeypatch)
    left: list = []
    page, row = _page(qapp, experiment, "run_001", left)
    stream = page._worker
    assert row._line.text() == f"{QUEUE_PAUSED} · number 1 in the queue"

    _click(qapp, row, "Remove from queue")
    drain_until(qapp, lambda: row.isHidden())

    assert asked == [
        "Remove tracking from the queue? Nothing of this retry has run; the run stays "
        "as it was."
    ]
    assert Queue.local().state().entries == ()
    assert left == [], "the page of a run that still holds results was left"
    assert runs_store.read_run(experiment.dir, "run_001") == was[0]
    assert reference.read_bytes() == was[1]
    waits.finished(stream, "the stream of the run that is failed again")
    drain_until(
        qapp,
        lambda: "Delete run"
        in [b.text() for b in page._body_widgets if isinstance(b, QPushButton)],
    )
    texts = [b.text() for b in page._body_widgets if isinstance(b, QPushButton)]
    assert "Retry 3 incomplete recordings" in texts
    assert "Cancel run" not in texts
    page.close()
