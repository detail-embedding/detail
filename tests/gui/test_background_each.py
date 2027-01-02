"""One thing a screen cannot read costs that thing, and says so where it would have been (#157).

**The classes.** Two, which met on Home:

- *A view of independent things computed in one call.* Home read every experiment's counts in
  one ``BackgroundCall(lambda: [_card_facts(e) for e in experiments])``, and its stills the same
  way, so the first experiment that raised — a run record this user may not open, a recording
  folder on a share that went away — lost every other card's counts, or every card's still.
  The rule was already paid for one level down (a record listing reads through
  ``storage.dirscan.read_each``, `docs/recorded_classes.md`) and for the active-runs list
  (``api.active._safe``); Home never got it.
- *A failed background read whose failure is dropped.* ``failed.connect(lambda _exc: None)``
  left the placeholder up for as long as the screen was open: Home's cards said "…", the
  Analysis table "(reading analysis runs…)" and the Recordings table "(reading recordings…)"
  with nothing ever saying the read had failed, and a sidebar folder sat open and empty as if
  the experiment had none.

**How it hid.** Every fixture is readable. A placeholder that never goes away looks, in a test
that does not wait for it, like one that has not gone away *yet*.

**The rule.**

- A view of independent things reads them through ``workers.BackgroundEach``, which reports each
  item on its own (``item_done`` / ``item_failed``); the scan below fails on a ``BackgroundCall``
  whose callable builds a collection over items, unless :data:`ONE_ANSWER` says why it is one
  answer rather than a view of many.
- A failure handler shows the failure. The scan below fails on a ``failed`` / ``item_failed``
  handler that discards its exception, unless :data:`DROPS_ITS_FAILURE` records why the screen
  is complete without that read. The wording is ``gui/unreadable.py``'s, shared with the rows
  for unreadable records (#152).
- Two quieter shapes of the same drop count too: a handler that only logs (a log line is not
  on the screen), and a worker whose failure signal no handler is connected to at all, in the
  function that makes it — ``BackgroundCall`` logs nothing, so that failure left no trace
  anywhere. Active processes said *Reading every experiment…* for good that way, and the
  Export dialog said nothing about packing video, which reads as "it will be packed".
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import os
import pathlib
import sys

import pytest

import detail
from detail.api.experiment import Experiment
from detail.gui import pages as gui_pages
from detail.gui import sections as gui_sections
from detail.gui import unreadable as unreadable_ui
from detail.gui.workers import BackgroundEach
from detail.storage import analysis_runs
from detail.storage import locations
from tests.gui.conftest import drain_until

GUI = pathlib.Path(detail.__file__).parent / "gui"

#: ``file::Class.function`` → why its ``BackgroundCall`` over items is one answer.
ONE_ANSWER = {
    "tools/quick_segment.py::_QuickSegmentConfig._probe_videos": (
        "a sum of the clips' frame counts: one number for an estimate, not a view of the "
        "clips, and it falls back to the estimate without a count"
    ),
}

#: ``file::Class.function`` → why the screen is complete when that read fails.
DROPS_ITS_FAILURE = {
    "app.py::MainWindow._check_status": (
        "the 10-second status check; `_status_facts` catches each fact's own failure and "
        "leaves it None, no part of the screen waits on the answer, and it is asked again "
        "ten seconds later"
    ),
    "queue_reader.py::QueueReader._read_now": (
        "the read of the job queue: `_read_each` catches each place's own failure and hands "
        "it over with the answers, and the reader tells that place"
    ),
    "arena.py::SceneGeometryDialog.__init__": (
        "the time beside the frame number; the row shows no time rather than a guessed one, "
        "and nothing in the dialog waits on it"
    ),
    "streams.py::SyncStreamDialog.__init__": (
        "the time beside the frame number; the row shows no time rather than a guessed one, "
        "and nothing in the dialog waits on it"
    ),
    "behavior_query.py::ClipExampleDialog._verify_initial": (
        "an advisory re-check of examples already in the query; no placeholder waits on it, "
        "and each example is checked again when the query runs"
    ),
    "pages.py::RecordingDetailPage._scan_video": (
        "a best-effort check that the video files are unchanged; it only adds a warning "
        "and a Locate button, and the page is complete without them"
    ),
    "tools/quick_segment.py::_QuickSegmentConfig._probe_videos": (
        "the frame count behind the run-time estimate; on failure the estimate is redrawn "
        "without it (`_sync_estimate`)"
    ),
    "app.py::MainWindow.__init__": (
        "the build beside Version History; `build_info` already falls back to the bare "
        "version when git fails, and the window is complete without the label"
    ),
    "app.py::MainWindow._refresh_readiness": (
        "the shell's copy of the setup checks, for its banners; the Get started panel runs "
        "the same checks and shows their failure (`_ReadinessPanel._on_error`)"
    ),
    "label_browse.py::LabelBrowseTab._read_lane": (
        "INTERPRET's selected cluster drawn again as a lane under BROWSE's strips; INTERPRET "
        "shows that cluster itself, and the strips are complete without the lane"
    ),
}

# --------------------------------------------------------------------------- #
# The scans
# --------------------------------------------------------------------------- #

_COLLECTIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_LOGGING = frozenset({"debug", "info", "warning", "error", "exception"})


@functools.cache
def _failure_signals() -> dict[str, str]:
    """Each GUI class that reports a failure → the signal it reports it on, from the source.

    ``item_failed`` before ``failed`` (``BackgroundEach`` has both and reports on the first);
    a subclass declaring neither reports through its base's. Read, not listed, so a worker
    written tomorrow is scanned the day it lands.
    """
    declared: dict[str, str] = {}
    bases: dict[str, list[str]] = {}
    for path in GUI.rglob("*.py"):
        for cls in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if not isinstance(cls, ast.ClassDef):
                continue
            bases[cls.name] = [ast.unparse(b).rsplit(".", 1)[-1] for b in cls.bases]
            signals = {
                target.id
                for stmt in cls.body
                if isinstance(stmt, ast.Assign)
                and "pyqtSignal" in ast.unparse(stmt.value)
                for target in stmt.targets
                if isinstance(target, ast.Name)
            }
            found = [name for name in ("item_failed", "failed") if name in signals]
            if found:
                declared[cls.name] = found[0]
    while inherited := {
        cls: next(declared[b] for b in parents if b in declared)
        for cls, parents in bases.items()
        if cls not in declared and any(b in declared for b in parents)
    }:
        declared.update(inherited)
    return declared


@dataclasses.dataclass
class _Frame:
    """One function's workers: which it made, which it listens to fail, which it hands on."""

    made: dict[str, str] = dataclasses.field(default_factory=dict)  # expr → its signal
    alias: dict[str, str] = dataclasses.field(default_factory=dict)  # expr → the worker
    heard: set[tuple[str, str]] = dataclasses.field(default_factory=set)
    returned: set[str] = dataclasses.field(default_factory=set)

    def worker(self, expr: str) -> str:
        return self.alias.get(expr, expr)

    def unheard(self) -> bool:
        return any(
            (worker, signal) not in self.heard and worker not in self.returned
            for worker, signal in self.made.items()
        )


class _Sites(ast.NodeVisitor):
    """``file::Class.function`` for each match, from the parse tree."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.stack: list[str] = []
        self.frames: list[_Frame] = []
        self.batch_calls: list[str] = []
        self.dropped: list[str] = []

    def _where(self) -> str:
        return f"{self.name}::{'.'.join(self.stack)}"

    def _scoped(self, node) -> None:
        self.stack.append(node.name)
        function = not isinstance(node, ast.ClassDef)
        if function:
            self.frames.append(_Frame())
        self.generic_visit(node)
        if function and self.frames.pop().unheard():
            self.dropped.append(self._where())  # a worker whose failure nothing hears
        self.stack.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _scoped

    def visit_Assign(self, node: ast.Assign) -> None:
        if self.frames:
            frame = self.frames[-1]
            value = node.value
            signal = None
            if isinstance(value, ast.Call):
                callee = ast.unparse(value.func).rsplit(".", 1)[-1]
                signal = _failure_signals().get(callee)
            for target in map(ast.unparse, node.targets):
                if signal:
                    frame.made[target] = signal
                elif frame.worker(ast.unparse(value)) in frame.made:
                    frame.alias[target] = frame.worker(ast.unparse(value))
        self.generic_visit(node)

    def visit_Return(self, node: ast.Return) -> None:
        if self.frames and node.value is not None:
            frame = self.frames[-1]
            frame.returned.add(frame.worker(ast.unparse(node.value)))
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        callee = getattr(func, "id", getattr(func, "attr", None))
        if callee == "BackgroundCall" and node.args:
            body = node.args[0].body if isinstance(node.args[0], ast.Lambda) else None
            if body is not None and any(
                isinstance(n, _COLLECTIONS) for n in ast.walk(body)
            ):
                self.batch_calls.append(self._where())
        signal = getattr(getattr(func, "value", None), "attr", None)
        if callee == "connect" and signal in ("failed", "item_failed") and node.args:
            if self.frames:
                frame = self.frames[-1]
                frame.heard.add((frame.worker(ast.unparse(func.value.value)), signal))
            handler = node.args[0]
            if isinstance(handler, ast.Lambda):
                params = [a.arg for a in handler.args.args]
                position = 0 if signal == "failed" else 1
                exc = params[position] if len(params) > position else None
                used = any(
                    isinstance(n, ast.Name) and n.id == exc
                    for n in ast.walk(handler.body)
                )
                logged_only = (
                    isinstance(handler.body, ast.Call)
                    and getattr(handler.body.func, "attr", None) in _LOGGING
                )
                if not used or logged_only:
                    self.dropped.append(self._where())
        self.generic_visit(node)


def _scan(source: str, name: str = "planted.py") -> _Sites:
    sites = _Sites(name)
    sites.visit(ast.parse(source))
    return sites


def _scan_gui() -> _Sites:
    found = _Sites("")
    for path in sorted(GUI.rglob("*.py")):
        sites = _scan(
            path.read_text(encoding="utf-8-sig"), path.relative_to(GUI).as_posix()
        )
        found.batch_calls += sites.batch_calls
        found.dropped += sites.dropped
    return found


def test_no_view_of_many_things_is_read_in_one_call():
    unexplained = sorted(set(_scan_gui().batch_calls) - set(ONE_ANSWER))
    assert unexplained == [], (
        "read a view of independent things with workers.BackgroundEach, so one that "
        f"cannot be read costs only itself — or say why in ONE_ANSWER: {unexplained}"
    )


def test_no_failure_is_dropped_without_a_reason():
    unexplained = sorted(set(_scan_gui().dropped) - set(DROPS_ITS_FAILURE))
    assert unexplained == [], (
        "show the failure where the read's result would have gone (gui/unreadable.py), "
        f"or say in DROPS_ITS_FAILURE why the screen is complete without it: {unexplained}"
    )


def test_every_allowlist_entry_still_names_a_site():
    sites = _scan_gui()
    assert set(ONE_ANSWER) <= set(sites.batch_calls), set(ONE_ANSWER) - set(
        sites.batch_calls
    )
    assert set(DROPS_ITS_FAILURE) <= set(sites.dropped), set(DROPS_ITS_FAILURE) - set(
        sites.dropped
    )


def test_the_scan_catches_a_planted_batch_and_a_dropped_failure():
    planted = (
        "class Page:\n"
        "    def load(self):\n"
        "        w = BackgroundCall(lambda: [f(e) for e in items], receiver=self)\n"
        "        w.failed.connect(lambda _exc: None)\n"
        "        e = BackgroundEach(items, f, receiver=self)\n"
        "        e.item_failed.connect(lambda i, _exc: None)\n"
    )
    sites = _scan(planted)
    assert sites.batch_calls == ["planted.py::Page.load"]
    assert sites.dropped == ["planted.py::Page.load", "planted.py::Page.load"]
    handled = (
        "class Page:\n"
        "    def load(self):\n"
        "        w = BackgroundCall(lambda: f(items), receiver=self)\n"
        "        w.failed.connect(lambda exc: self.say(exc))\n"
        "        e = BackgroundEach(items, f, receiver=self)\n"
        "        e.item_failed.connect(lambda i, exc, g=1: self.say(i, exc))\n"
    )
    assert (_scan(handled).batch_calls, _scan(handled).dropped) == ([], [])


def test_the_scan_catches_a_failure_nothing_hears_or_that_is_only_logged():
    planted = (
        "class Page:\n"
        "    def unheard(self):\n"
        "        w = BackgroundCall(f, receiver=self)\n"
        "        w.done.connect(self.show)\n"
        "    def only_logged(self):\n"
        "        w = BackgroundCall(f, receiver=self)\n"
        "        w.failed.connect(lambda exc: log.warning('not read: %s', exc))\n"
        "    def wrong_signal(self):\n"
        "        e = BackgroundEach(items, f, receiver=self)\n"
        "        e.failed.connect(self.say)\n"  # BackgroundEach reports on item_failed
        "    def readiness(self):\n"
        "        self._signals = _CallSignals()\n"
        "        self._signals.done.connect(self.show)\n"
    )
    assert sorted(_scan(planted).dropped) == [
        "planted.py::Page.only_logged",
        "planted.py::Page.readiness",
        "planted.py::Page.unheard",
        "planted.py::Page.wrong_signal",
    ]
    handled = (
        "class Page:\n"
        "    def aliased(self):\n"
        "        w = StageProgressWorker(f, receiver=self)\n"
        "        self._worker = w\n"
        "        self._worker.failed.connect(self.say)\n"
        "    def handed_on(self):\n"
        "        self._queue = PreviewQueue(self._experiment)\n"
        "        return self._queue\n"
        "    def shown(self):\n"
        "        w = BackgroundCall(f, receiver=self)\n"
        "        w.failed.connect(lambda exc: log.warning('%s', exc) or self.say(exc))\n"
    )
    assert _scan(handled).dropped == []


# --------------------------------------------------------------------------- #
# The mechanism
# --------------------------------------------------------------------------- #


def _settle(qapp, worker) -> None:
    assert drain_until(qapp, worker.isFinished, 10_000), "the worker never finished"
    for _ in range(20):
        qapp.processEvents()  # the queued per-item deliveries


def test_one_item_that_raises_costs_only_itself(qapp):
    got, lost = {}, {}

    def read(item):
        if item == "b":
            raise OSError("b is on a share that went away")
        return item.upper()

    worker = BackgroundEach(["a", "b", "c"], read, receiver=None)
    worker.item_done.connect(lambda i, value: got.__setitem__(i, value))
    worker.item_failed.connect(lambda i, exc: lost.__setitem__(i, exc))
    worker.start()
    _settle(qapp, worker)
    assert got == {0: "A", 2: "C"}
    assert list(lost) == [1] and "went away" in str(lost[1])


# --------------------------------------------------------------------------- #
# The screens
# --------------------------------------------------------------------------- #


def _two_experiments(tmp_path, monkeypatch):
    monkeypatch.setattr(locations, "experiments_root", lambda: tmp_path)
    good = Experiment.create("good", tmp_path)
    good.create_recording("recording_001")
    bad = Experiment.create("bad", tmp_path)
    bad.create_recording("recording_001")
    return good, bad


def _cards(qapp, page) -> dict:
    for worker in (page._facts_worker, page._preview_worker):
        _settle(qapp, worker)
    return {card._experiment.name: card for card in page._cards}


def test_home_keeps_every_other_cards_counts_and_still(qapp, tmp_path, monkeypatch):
    """The issue's case on every platform: one experiment's counts and still raise."""
    _good, bad = _two_experiments(tmp_path, monkeypatch)
    real_facts, real_preview = gui_pages._card_facts, Experiment.preview_image

    def facts(experiment):
        if experiment.dir == bad.dir:
            raise PermissionError(13, "Permission denied", str(bad.dir / "runs"))
        return real_facts(experiment)

    def preview(experiment, *args, **kwargs):
        if experiment.dir == bad.dir:
            raise OSError("the share holding this experiment's video went away")
        return real_preview(experiment, *args, **kwargs)

    monkeypatch.setattr(gui_pages, "_card_facts", facts)
    monkeypatch.setattr(Experiment, "preview_image", preview)
    cards = _cards(qapp, gui_pages.HomePage(lambda _e: None))

    assert cards["good"]._summary.text().startswith("1 recording ·")
    assert cards["good"]._thumb.text() == "no video"
    assert cards["bad"]._summary.text() == "runs cannot be read: Permission denied"
    assert cards["bad"]._thumb.text() == unreadable_ui.CANNOT_BE_READ
    assert "went away" in cards["bad"]._thumb.toolTip()


_POSIX_USER = sys.platform != "win32" and os.geteuid() != 0


@pytest.mark.skipif(not _POSIX_USER, reason="chmod 0 stops only a non-root POSIX user")
def test_home_with_a_run_record_this_user_may_not_open(qapp, tmp_path, monkeypatch):
    """The same through the real files: a run record with no read permission."""
    _good, bad = _two_experiments(tmp_path, monkeypatch)
    record = bad.dir / "runs" / "run_001" / "run.yaml"
    record.parent.mkdir(parents=True)
    record.write_text("schema_version: 1\nid: run_001\n", encoding="utf-8")
    record.chmod(0)
    try:
        cards = _cards(qapp, gui_pages.HomePage(lambda _e: None))
    finally:
        record.chmod(0o644)
    assert cards["good"]._summary.text().startswith("1 recording ·")
    assert cards["bad"]._summary.text() == (
        "runs/run_001/run.yaml cannot be read: Permission denied"
    )


def test_the_analysis_table_says_its_runs_could_not_be_read(
    qapp, tmp_path, monkeypatch
):
    experiment = Experiment.create("e", tmp_path)
    record = analysis_runs.analysis_dir(experiment.dir, "analysis_001")

    def unreadable(_experiment):
        raise PermissionError(13, "Permission denied", str(record / "analysis.yaml"))

    monkeypatch.setattr(gui_pages, "_analysis_rows", unreadable)
    page = gui_pages.ExperimentAnalysisPage(experiment, lambda *_: None)
    _settle(qapp, page._rows_worker)
    assert not page._reading
    assert page._table._notice.text() == (
        "(The analysis runs could not be read: analysis/analysis_001/analysis.yaml "
        "cannot be read: Permission denied)"
    )


def test_the_recordings_table_says_its_rows_could_not_be_read(
    qapp, tmp_path, monkeypatch
):
    experiment = Experiment.create("e", tmp_path)

    def unreadable(_experiment):
        raise OSError("the share holding this experiment went away")

    monkeypatch.setattr(gui_pages, "_recording_rows", unreadable)
    page = gui_pages.ExperimentRecordingsPage(experiment, on_open=lambda *_: None)
    _settle(qapp, page._rows_worker)
    assert not page._reading
    assert page._table._notice.text() == (
        "(The recordings could not be read: the share holding this experiment went away)"
    )


def test_active_processes_says_its_scan_failed_rather_than_reading_for_good(
    qapp, monkeypatch
):
    from detail.api import active
    from detail.gui.active_processes import ActiveProcessesPage

    def broken(**_kwargs):
        raise OSError("the share holding the workspace went away")

    monkeypatch.setattr(active, "list_active", broken)
    page = ActiveProcessesPage(on_open=None)
    assert drain_until(qapp, lambda: not page._reading), "still reading"
    for section, what in (
        (page._runs, "runs"),
        (page._exports, "exports"),
        (page._imports, "imports"),
    ):
        assert section._caption.text() == (
            f"(The {what} could not be read: the share holding the workspace went away)"
        )
        assert section._table.isHidden(), "an empty table would say nothing is running"


def test_a_sidebar_folder_says_its_contents_could_not_be_read(
    qapp, tmp_path, monkeypatch
):
    from detail.gui.app import _ROLE, MainWindow

    monkeypatch.setattr(locations, "experiments_root", lambda: tmp_path)
    experiment = Experiment.create("e", tmp_path)
    experiment.create_recording("recording_001")

    def unreadable(_experiment):
        raise OSError("the share holding this experiment went away")

    patched = tuple(
        dataclasses.replace(s, children=unreadable) if s.kind == "recordings" else s
        for s in gui_sections.sections()
    )
    monkeypatch.setattr(gui_sections, "sections", lambda: patched)
    window = MainWindow()
    window._open_experiment(experiment)
    node = window._top_node("recordings")
    window._on_tree_click(node, 0)  # the real door: a click opens the folder

    assert drain_until(qapp, lambda: node.childCount() == 1), "the folder stayed empty"
    message = node.child(0)
    assert message.text(0) == (
        f"{unreadable_ui.CANNOT_BE_READ}: the share holding this experiment went away"
    )
    assert message.data(0, _ROLE) is None
    window._on_tree_click(message, 0)  # a message, not a page: clicking it does nothing
    assert "recordings" not in window._rail_filled  # opening it again reads again
