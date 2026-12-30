"""The queue's screen beside a real scheduler (#287; ``DESIGN_PLAN.md`` §15 *In the app*).

``tests/gui/test_active_processes.py`` holds what Active processes shows and which request
each button sends, over a hand-written queue file with the ``Queue`` methods spied. **Here
a scheduler answers.** The page's own buttons are clicked; each sends its request from the
page's own thread to a real scheduler, which the request itself starts, and which runs
stand-in jobs as real worker processes (``tests/queue_stand_in.py``) on a stand-in
computer's one GPU (``tests/gpu_readings.py``). No test calls ``run_processing`` or
``run_analysis``.

**The class this holds.** *A screen that is right about a queue file and wrong about the
queue.* A spied method cannot tell that a request sent from a ``QThread`` reaches the
scheduler, that the scheduler's answer comes back to the click that asked, or that the
page's next read shows what ``queue.json`` then holds. Each step here ends on both: the
file as the scheduler wrote it, and the screen as the page read it.

The steps of this file that are the run page's (**Remove from queue**, #287 step 6) are
added with that page.

**What a change selects this file through** (``tests/impact.py`` reads a test file for the
modules it names): ``detail.gui.active_processes``, ``detail.api.queue``,
``detail.executor.scheduler`` and ``detail.storage.queue_store``.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

pytest.importorskip("PyQt6")

from detail.api.experiment import Experiment  # noqa: E402
from detail.gui import active_processes  # noqa: E402
from detail.gui.active_processes import ActiveProcessesPage  # noqa: E402
from detail.storage import queue_store  # noqa: E402
from tests import code_stand_in  # noqa: E402
from tests import gpu_readings  # noqa: E402
from tests import lock_stand_in  # noqa: E402
from tests import queue_files  # noqa: E402
from tests import queue_stand_in  # noqa: E402
from tests.gui.conftest import drain_until  # noqa: E402


@pytest.fixture(autouse=True)
def _nothing_is_left_running():
    """At a test's end the scheduler of its queue folder, and everything it started, is
    stopped and reaped, and this process's holds are forgotten."""
    yield
    queue_stand_in.stop_left_running(queue_store.queue_dir(create=False))
    lock_stand_in.forget_holds()


@pytest.fixture
def experiment(tmp_path, monkeypatch) -> Experiment:
    """An experiment this process holds, in the one folder experiments are listed from."""
    from detail.storage import locations

    monkeypatch.setattr(locations, "experiments_root", lambda: tmp_path)
    return Experiment.create("open_field", tmp_path)


@pytest.fixture
def stand_in(tmp_path, monkeypatch) -> dict:
    """The stand-in runner, on the import path of every process this test's queue
    starts. Returns the ``launch`` of an entry whose worker imports it."""
    folder = queue_stand_in.write_job_runner(tmp_path / "stand_ins")
    monkeypatch.setenv(
        "PYTHONPATH", code_stand_in.path_with(folder, os.environ.get("PYTHONPATH"))
    )
    return queue_stand_in.launch((queue_stand_in.JOB_RUNNER,))


def _add(experiment, launch: dict, run_id: str) -> tuple[dict, Path]:
    """Add a stand-in job that wants the one GPU and runs until its ``hold`` file is
    removed, with the record its launch would have written, so the listing has its row.
    Returns its entry and its run directory."""
    entry = queue_stand_in.job_entry(
        experiment.dir, run_id=run_id, gpus_wanted=1, launch_=launch
    )
    run_dir = queue_stand_in.prepare_job(entry, hold=True)
    queue_files.JOB_KINDS["analysis"][1](
        run_dir,
        {
            "id": run_id,
            "module_id": "location",
            "status": "pending",
            "created_at": "2026-12-28T09:00:00Z",
        },
    )
    answer = queue_store.ask("add", entry, code=code_stand_in.session_copy())
    assert answer["ok"], answer
    return entry, run_dir


def _order() -> list[str]:
    queue = queue_store.read_queue() or {}
    return [entry["id"] for entry in queue.get("entries", [])]


def _rows(page) -> list[tuple[str, str, str]]:
    """Each row of the Runs table as shown: its place, its run and its status."""
    model = page._runs.view.model()
    return [
        tuple(model.index(r, c).data() or "" for c in (0, 3, 4))
        for r in range(model.rowCount())
    ]


def _read_again(qapp, page) -> None:
    """The page's next read, as its timer asks for it, landed with any scan it started."""
    page._tick()
    drain_until(
        qapp,
        lambda: not (page._reading_queue or page._scanning)
        and page._scanned == page._signature,
    )


def test_pause_queue_then_move_down_change_the_queue_and_the_page_shows_it(
    qapp, experiment, stand_in, monkeypatch, tmp_path
):
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0))
    running, running_dir = _add(experiment, stand_in, "an_01")
    queue_stand_in.wait_queue(
        lambda q: queue_stand_in.piece_of(q, running["id"])["state"] == "running",
        "an_01 to run",
    )
    second, _second_dir = _add(experiment, stand_in, "an_02")
    third, _third_dir = _add(experiment, stand_in, "an_03")

    page = ActiveProcessesPage(on_open=lambda _run: None)
    page.resize(1400, 760)
    page.show()
    drain_until(qapp, lambda: page._state is not None and not page._reading)
    page._timer.stop()
    _read_again(qapp, page)
    assert page._bar.headline() == "Queue: running. 1 running, 2 waiting."
    assert [(place, run) for place, run, _status in _rows(page)] == [
        ("1", "an_01"),
        ("2", "an_02"),
        ("3", "an_03"),
    ]

    # Pause queue: the real request, answered by the scheduler it reaches.
    page._bar.pause.click()
    drain_until(qapp, lambda: not page._busy, timeout_ms=60_000)
    assert queue_store.read_queue()["paused"] is True
    _read_again(qapp, page)
    assert page._bar.headline() == "Queue is paused. 2 waiting."
    assert page._bar.pause.text() == "Resume queue"
    assert _rows(page)[1] == ("2", "an_02", "waiting: the queue is paused")

    # Move down on a waiting run: the queue's order changes, and the rows follow it
    # with the run still selected.
    page._runs.view.selectRow(1)
    qapp.processEvents()
    assert page._runs.selected().run_id == "an_02"
    page._move_down.click()
    drain_until(qapp, lambda: not page._busy, timeout_ms=60_000)
    assert _order() == [running["id"], third["id"], second["id"]]
    _read_again(qapp, page)
    assert [(place, run) for place, run, _status in _rows(page)] == [
        ("1", "an_01"),
        ("2", "an_03"),
        ("3", "an_02"),
    ]
    assert page._runs.selected().run_id == "an_02"
    assert not page._move_down.isEnabled()
    assert page._move_down.toolTip() == active_processes.ALREADY_LAST
    # Nothing was stopped by any of it: what ran goes on running.
    assert queue_stand_in.piece_of(queue_store.read_queue(), running["id"])[
        "state"
    ] == ("running")
    assert (running_dir / "hold").exists()
