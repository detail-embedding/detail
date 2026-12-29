"""The cyclic collector runs on the UI thread only — in the app and in every GUI test process.

**The class: Qt objects torn down by whichever thread happened to allocate.** The write-up is
``detail/gui/ui_thread_gc.py``'s docstring: a worker thread crossing the allocation threshold ran
the collection, cleared the closures connected to a widget's ``destroyed`` while the C++ widget
waited in the UI thread's queue, and the UI thread then called a function with no globals —
``Fatal Python error: Segmentation fault`` in ``busy.py``'s ``cancel`` at ``line ???``, four crash
reports, and the three suite hangs that followed them.

What would bring it back, each pinned here:

- **The app not installing it.** ``test_the_app_collects_on_the_ui_thread_only``.
- **A test process not installing it** (the ``qapp`` fixture). ``test_a_gui_test_process_collects_on_the_ui_thread_only``.
- **A schedule that never collects**, so turning the automatic collector off leaks every cycle.
  ``test_a_due_collection_runs_and_frees_a_cycle``.
- **A dropped model left to the schedule.** A preview's model is let go of on a worker thread,
  which may not collect, so it stays on the GPU until this module collects, and nothing about
  dropping it makes a collection due (#139; ``tests/models/test_session.py`` has the class).
  ``test_a_dropped_model_is_collected_at_the_next_tick_and_the_gpu_cache_emptied``.

The probe is a background thread that allocates far past the threshold; the negative case shows
the same thread *does* collect when the automatic collector is on, so the check can fail.
"""

from __future__ import annotations

import gc
import threading

import pytest

from detail.gui import ui_thread_gc


def _collections_on_a_worker_thread() -> int:
    """How many collections a thread that allocates past every threshold runs itself."""
    ran: list[int] = []

    def on_gc(phase, info):
        if (
            phase == "start"
            and threading.current_thread() is not threading.main_thread()
        ):
            ran.append(info["generation"])

    def allocate():
        # The collector counts containers made minus containers freed, so ``keep`` has to
        # grow past the threshold before it is emptied. A fixed 1000 did until Python 3.14
        # raised the threshold from 700 to 2000; then no thread ever collected, and the test
        # that says none may passed without checking anything.
        threshold = gc.get_threshold()[0]
        keep = []
        for _ in range(50 * threshold):
            keep.append([])  # a container, so it counts toward the threshold
            if len(keep) > 2 * threshold:
                keep.clear()

    gc.callbacks.append(on_gc)
    try:
        thread = threading.Thread(target=allocate)
        thread.start()
        thread.join()
    finally:
        gc.callbacks.remove(on_gc)
    return len(ran)


def test_a_gui_test_process_collects_on_the_ui_thread_only(qapp):
    assert not gc.isenabled(), "the qapp fixture must install ui_thread_gc"
    assert _collections_on_a_worker_thread() == 0


def test_the_probe_sees_a_worker_thread_collect_when_the_collector_is_automatic(qapp):
    gc.enable()
    try:
        assert _collections_on_a_worker_thread() > 0
    finally:
        gc.disable()


def test_a_due_collection_runs_and_frees_a_cycle(qapp):
    import weakref

    class Node:
        pass

    gc.collect()
    node = Node()
    node.me = node
    dead = weakref.ref(node)
    del node
    assert ui_thread_gc.collect_due() == 0 and dead() is not None, "nothing was due yet"
    keep = [[] for _ in range(gc.get_threshold()[0] + 10)]  # gen 0 over its threshold
    assert dead() is not None, "the automatic collector is off; nothing collected it"
    ui_thread_gc.collect_due()
    assert dead() is None
    del keep


def test_collect_now_frees_a_cycle_the_schedule_would_leave(qapp):
    import weakref

    class Node:
        pass

    gc.collect()
    node = Node()
    node.me = node
    dead = weakref.ref(node)
    del node
    assert ui_thread_gc.collect_due() == 0 and dead() is not None, "nothing was due"
    assert ui_thread_gc.collect_now() >= 1
    assert dead() is None


def test_a_dropped_model_is_collected_at_the_next_tick_and_the_gpu_cache_emptied(
    qapp, monkeypatch
):
    """The session lets go on a worker thread and may not collect there; this module does,
    on the UI thread, and empties torch's cache *after* the collection has freed the
    weights (emptied first, it hands back nothing). The heap glibc keeps goes back to the
    system in the same tick, and for the same reason after the collection."""
    import weakref

    from detail.models import session as model_session

    class Model:
        pass

    alive_when_emptied = []
    gc.collect()
    model_session.take_dropped()
    model = Model()
    model.me = model
    dead = weakref.ref(model)
    monkeypatch.setattr(
        model_session,
        "empty_device_cache",
        lambda: alive_when_emptied.append(dead() is not None),
    )
    alive_when_heap_returned = []
    monkeypatch.setattr(
        model_session,
        "return_freed_heap",
        lambda: alive_when_heap_returned.append(dead() is not None),
    )
    del model

    dropper = threading.Thread(target=model_session.release_dropped_model)
    dropper.start()
    dropper.join()
    assert (
        dead() is not None
    ), "the worker thread collected: the class this module exists for"

    assert ui_thread_gc.collect_due() >= 1
    assert dead() is None
    assert alive_when_emptied == [False]
    assert alive_when_heap_returned == [False]
    assert (
        ui_thread_gc.collect_due() == 0
    )  # taken once: the next tick is the schedule's
    assert alive_when_emptied == [False]


def test_no_dropped_model_means_no_extra_collection(qapp, monkeypatch):
    """The negative case: a tick with nothing dropped stays on the schedule."""
    from detail.models import session as model_session

    gc.collect()
    model_session.take_dropped()
    ran = []
    monkeypatch.setattr(ui_thread_gc, "collect_now", lambda: ran.append(True) or 0)
    ui_thread_gc.collect_due()
    assert ran == []


def test_collect_now_counts_as_the_full_collection_it_is(qapp, monkeypatch):
    """The schedule spaces full collections out; one just run by hand is the last one."""
    monkeypatch.setattr(ui_thread_gc, "_last_full", float("-inf"))
    ui_thread_gc.collect_now()
    ran = []
    monkeypatch.setattr(gc, "get_count", lambda: (0, 0, 10**6))  # gen 2 far over
    monkeypatch.setattr(gc, "collect", lambda generation=2: ran.append(generation) or 0)
    ui_thread_gc.collect_due()
    assert ran == [], "a full collection ran again inside the spacing window"


@pytest.mark.parametrize("restart", [False, True], ids=["quit", "restart"])
def test_the_app_collects_on_the_ui_thread_only(qapp, monkeypatch, restart):
    """And the app's entry point starts Detail again only when its window closed for that."""
    from detail.gui import __main__ as entry

    installed = []
    started_again = []

    class _Window:
        restart_wanted = restart

        def show(self):
            pass

    class _App:
        def __init__(self, _argv):
            pass

        def exec(self):
            return 0

    monkeypatch.setattr(entry, "QApplication", _App)
    monkeypatch.setattr(entry, "MainWindow", _Window)
    monkeypatch.setattr(entry, "configure_application", lambda app: None)
    monkeypatch.setattr(entry, "install_excepthook", lambda: None)
    monkeypatch.setattr(entry, "_set_macos_menu_name", lambda name: None)
    monkeypatch.setattr(ui_thread_gc, "install", lambda app: installed.append(app))
    monkeypatch.setattr(entry, "_start_again", lambda: started_again.append(True))
    assert entry.main() == 0
    assert started_again == ([True] if restart else [])
    assert len(installed) == 1 and isinstance(installed[0], _App)


@pytest.fixture(autouse=True)
def _restore_collector_state():
    yield
    gc.disable()  # the qapp fixture's state, whatever a test did
