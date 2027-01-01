"""App-level import queue: shells up front, source overlay, worker, cancel.

**An armed state set without asking whether it applies** (#35). ``cancel()`` set the queue's stop
event whether or not anything was running. **Cancel imports** is enabled from the table's last
read, and the quit path decides from run records rather than from the queue, so both reach it
with nothing running; nothing cleared the event while idle, and the next ``submit`` handed it to
a new worker, which marked that batch ``cancelled`` at once — a video never copied, and no
message. A stop left set when a batch ended also stranded what was submitted after it as
"queued". The stop now applies only to a running batch and is cleared when that batch ends.

**A per-call choice kept as shared state that outlives the call** (#217). ``submit`` took the
copy-or-reference choice beside the specs and kept it on the queue, replacing it only when a
batch passed one. Add recordings with "Reference the video in place" off passed none, so every
later import in that session referenced its video: the user believed the footage was copied and
lost it with the original. Batches queued while one runs are drained together, so even a value
replaced on every call reached the wrong batch. How a recording is imported is a fact of that
recording and travels on its spec (``RecordingImportSpec.storage``). The source scan at the end
finds the shape anywhere in ``detail/``: a method parameter stored on ``self`` only when given.
"""

import ast
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("PyQt6")

from detail.api.imports import (  # noqa: E402
    RecordingImportSpec,
    create_shells,
)
from detail.api.experiment import Experiment  # noqa: E402


def _video(path, n=4, w=32, h=24):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
    for i in range(n):
        vw.write(np.full((h, w, 3), (i * 9) % 250 + 1, np.uint8))
    vw.release()
    return path


def test_submit_creates_shells_immediately(qapp, tmp_path):
    from detail.gui.import_queue import ImportQueue

    experiment = Experiment.create("p", tmp_path)
    queue = ImportQueue(experiment)
    queue.submit(
        [
            RecordingImportSpec(id="vid", video_parts=[_video(tmp_path / "v.mp4")]),
            RecordingImportSpec(id="empty", metadata={"animal_id": "M001"}),
        ]
    )
    # both recordings exist synchronously, before the worker imports the video
    assert {s.id for s in experiment.recordings} == {"vid", "empty"}
    assert experiment.get_recording("empty").import_status == "ready"


def test_source_for_shows_pending_video(qapp, tmp_path):
    from detail.gui.import_queue import ImportQueue

    queue = ImportQueue(Experiment.create("p", tmp_path))
    spec = RecordingImportSpec(
        id="s1", video_parts=[tmp_path / "clip.mp4", tmp_path / "clip2.mp4"]
    )
    queue._items["s1"] = spec  # white-box: a queued item
    assert queue.source_for("s1") == "clip.mp4  (+1)"
    assert queue.source_for("absent") is None


def test_worker_imports_created_shells(qapp, tmp_path):
    from detail.gui.import_queue import _ImportWorker

    experiment = Experiment.create("p", tmp_path)
    specs = [RecordingImportSpec(id="s1", video_parts=[_video(tmp_path / "a.mp4")])]
    create_shells(experiment, specs)
    assert experiment.get_recording("s1").import_status == "queued"
    worker = _ImportWorker(experiment, specs, threading.Event(), receiver=None)
    done = []
    worker.item_done.connect(lambda sid, ok, err: done.append((sid, ok)))
    worker.run()  # synchronous (not start())
    assert done == [("s1", True)]
    assert experiment.get_recording("s1").import_status == "ready"


def test_queue_folds_every_batch_into_one_count(qapp, tmp_path, monkeypatch):
    """Through the real worker thread: the bar appears at submit, moves inside a recording,
    and a bout queued while another imports grows the same "N of M" rather than restarting it.
    """
    from PyQt6.QtCore import QEventLoop, QTimer

    from detail.core import progress as progress_mod
    from detail.gui.import_queue import ImportQueue

    monkeypatch.setattr(progress_mod, "PROGRESS_INTERVAL_S", 0.0)
    monkeypatch.setenv("DETAIL_MAX_TRANSCODE_PARALLELISM", "1")
    queue = ImportQueue(Experiment.create("p", tmp_path))
    events = []
    queue.progress.connect(events.append)
    loop = QEventLoop()
    queue.idle.connect(loop.quit)

    queue.submit(
        [RecordingImportSpec(id="a", video_parts=[_video(tmp_path / "a.mp4")])]
    )
    assert (events[0].recordings_done, events[0].recordings_total) == (0, 1)
    queue.submit(
        [RecordingImportSpec(id="b", video_parts=[_video(tmp_path / "b.mp4")])]
    )
    QTimer.singleShot(60_000, loop.quit)  # a hang fails the asserts below, not the run
    loop.exec()

    assert all(
        e.recordings_total == 2 for e in events[1:]
    ), "a batch restarted the count"
    assert any(0 < e.fraction < 0.5 for e in events), "no movement inside the first"
    assert events[-1].recordings_done == 2 and events[-1].fraction == 1.0
    assert queue._fold is None, "the next submit would inherit this batch's clock"


def test_idle_when_empty(qapp, tmp_path):
    from detail.gui.import_queue import ImportQueue

    queue = ImportQueue(Experiment.create("p", tmp_path))
    assert queue.active is False
    queue.submit([])
    assert queue.active is False


def test_cancel_with_nothing_running_does_not_cancel_the_next_import(qapp, tmp_path):
    """#35 finding 7. **Cancel imports** is enabled from the table's last read, so a click can
    land after the queue went idle — and so can the quit path, which decides from run records
    rather than from the queue. `cancel()` set its event regardless; nothing cleared it while
    idle, and the next `submit` handed it to a new worker, which marked the batch `cancelled`
    at once: the video never copied, and nothing said so."""
    from PyQt6.QtCore import QEventLoop, QTimer

    from detail.gui.import_queue import ImportQueue

    experiment = Experiment.create("p", tmp_path)
    queue = ImportQueue(experiment)
    queue.cancel()  # nothing is running

    loop = QEventLoop()
    queue.idle.connect(loop.quit)
    queue.submit(
        [RecordingImportSpec(id="a", video_parts=[_video(tmp_path / "a.mp4")])]
    )
    QTimer.singleShot(60_000, loop.quit)  # a hang fails the assert below, not the run
    loop.exec()

    assert not queue.active, "the import never finished"
    assert experiment.get_recording("a").import_status == "ready"


def test_a_recording_added_after_a_cancel_still_imports(qapp, tmp_path, monkeypatch):
    """The sibling the same event left behind: a Cancel while a batch runs, then a submit
    before that batch ends. The batch ended with the event still set, so the new specs were
    neither drained nor marked — stuck "queued" for good. The stop is for what was queued
    when it was asked; what comes after it imports."""
    import threading

    from PyQt6.QtCore import QEventLoop, QTimer

    from detail.gui import import_queue as module
    from detail.gui.import_queue import ImportQueue

    gate, first_running = threading.Event(), threading.Event()
    real = module.import_pending

    def gated(experiment, specs, **kwargs):
        if specs[0].id == "a":
            first_running.set()
            assert gate.wait(30), "the test never released the first batch"
        return real(experiment, specs, **kwargs)

    monkeypatch.setattr(module, "import_pending", gated)
    experiment = Experiment.create("p", tmp_path)
    queue = ImportQueue(experiment)
    queue.submit(
        [RecordingImportSpec(id="a", video_parts=[_video(tmp_path / "a.mp4")])]
    )
    assert first_running.wait(30), "the first batch never started"
    queue.cancel()
    queue.submit(
        [RecordingImportSpec(id="b", video_parts=[_video(tmp_path / "b.mp4")])]
    )

    loop = QEventLoop()
    queue.idle.connect(loop.quit)
    gate.set()
    QTimer.singleShot(60_000, loop.quit)
    loop.exec()

    assert experiment.get_recording("a").import_status == "cancelled"
    assert experiment.get_recording("b").import_status == "ready"


def _storage(experiment, recording_id: str) -> str:
    from detail.storage import recording as recording_store

    data = recording_store.read_recording(experiment.get_recording(recording_id).dir)
    return data["video"]["storage"]


def _run_until_idle(queue) -> None:
    from PyQt6.QtCore import QEventLoop, QTimer

    loop = QEventLoop()
    queue.idle.connect(loop.quit)
    QTimer.singleShot(
        60_000, loop.quit
    )  # a hang fails the caller's assert, not the run
    loop.exec()
    assert not queue.active, "the import never finished"


def test_a_later_batch_is_copied_after_one_that_referenced_its_video(qapp, tmp_path):
    """**A per-call choice kept as shared state that outlives the call** (#217). The queue
    held one ``part_kwargs`` and replaced it only when a batch passed one; Add recordings with
    "Reference the video in place" off passes none, so every later import in the session
    referenced its video too. The user believes the footage was copied, and loses it when the
    original is moved. A batch's storage choice is its own."""
    from detail.gui.import_queue import ImportQueue

    experiment = Experiment.create("p", tmp_path)
    queue = ImportQueue(experiment)
    queue.submit(
        [
            RecordingImportSpec(
                id="a", video_parts=[_video(tmp_path / "a.mp4")], storage="reference"
            )
        ]
    )
    _run_until_idle(queue)
    queue.submit(
        [RecordingImportSpec(id="b", video_parts=[_video(tmp_path / "b.mp4")])]
    )
    _run_until_idle(queue)

    assert _storage(experiment, "a") == "reference"
    assert _storage(experiment, "b") == "default", "b was referenced, never copied"


def test_batches_queued_behind_a_running_one_keep_their_own_storage(
    qapp, tmp_path, monkeypatch
):
    """The other half of #217: batches submitted while one imports are drained together, so
    one setting for the queue gave all of them the newest batch's choice."""
    from detail.gui import import_queue as module
    from detail.gui.import_queue import ImportQueue

    gate, first_running = threading.Event(), threading.Event()
    real = module.import_pending

    def gated(experiment, specs, **kwargs):
        if specs[0].id == "first":
            first_running.set()
            assert gate.wait(30), "the test never released the first batch"
        return real(experiment, specs, **kwargs)

    monkeypatch.setattr(module, "import_pending", gated)
    experiment = Experiment.create("p", tmp_path)
    queue = ImportQueue(experiment)
    queue.submit(
        [RecordingImportSpec(id="first", video_parts=[_video(tmp_path / "f.mp4")])]
    )
    assert first_running.wait(30), "the first batch never started"
    queue.submit(
        [RecordingImportSpec(id="copied", video_parts=[_video(tmp_path / "c.mp4")])]
    )
    queue.submit(
        [
            RecordingImportSpec(
                id="referenced",
                video_parts=[_video(tmp_path / "r.mp4")],
                storage="reference",
            )
        ]
    )
    gate.set()
    _run_until_idle(queue)

    assert _storage(experiment, "copied") == "default"
    assert _storage(experiment, "referenced") == "reference"


#: Where keeping the last value given is the meaning, not a leak: ``path::function`` → why.
KEEPS_THE_LAST_VALUE = {
    "detail/api/imports.py::__call__": (
        "a progress fraction of None means 'hold the bar where it is', as documented"
    ),
    "detail/gui/density_map.py::set_grid": (
        "the caption is the widget's own text; a redraw with none keeps it"
    ),
    "detail/gui/keypoints_manager.py::refresh": (
        "a one-shot selection, consumed and cleared in _loaded"
    ),
}


def _kept_only_when_given(tree: ast.AST) -> list[tuple[str, int]]:
    """``if <param>: self._x = <param>`` in any method but ``__init__``: (function, line)."""
    found = []
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef) or fn.name == "__init__":
            continue
        params = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
        for node in ast.walk(fn):
            if not (
                isinstance(node, ast.If) and not node.orelse and len(node.body) == 1
            ):
                continue
            stmt = node.body[0]
            if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1):
                continue
            target, value = stmt.targets[0], stmt.value
            if (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "self"
                and isinstance(value, ast.Name)
                and value.id in params
                and value.id
                in {n.id for n in ast.walk(node.test) if isinstance(n, ast.Name)}
            ):
                found.append((fn.name, node.lineno))
    return found


def test_no_method_keeps_a_parameter_on_self_only_when_it_is_given():
    root = Path(__file__).resolve().parents[2]
    seen, offenders = set(), []
    for path in sorted((root / "detail").rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        for function, line in _kept_only_when_given(tree):
            key = f"{rel}::{function}"
            seen.add(key)
            if key not in KEEPS_THE_LAST_VALUE:
                offenders.append(f"{rel}:{line} ({function})")
    assert not offenders, (
        "a value passed to one call is kept for the next call that passes none (#217); "
        "carry it on what it describes, or list it in KEEPS_THE_LAST_VALUE with why: "
        + ", ".join(offenders)
    )
    stale = sorted(set(KEEPS_THE_LAST_VALUE) - seen)
    assert (
        not stale
    ), f"KEEPS_THE_LAST_VALUE names a site that no longer has it: {stale}"


def test_the_scan_catches_a_planted_keep():
    planted = ast.parse(
        "class Queue:\n"
        "    def submit(self, specs, options=None):\n"
        "        if options:\n"
        "            self._options = options\n"
    )
    assert _kept_only_when_given(planted) == [("submit", 3)]
