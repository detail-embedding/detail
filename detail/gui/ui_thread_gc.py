"""The cyclic garbage collector runs on the UI thread, and only there.

**The class: Qt objects torn down by whichever thread happened to allocate.** Python's automatic
collector runs on the thread that crosses its allocation threshold — in this app, as often as not
a ``BackgroundCall``, a montage's picture worker or a run-progress poller. A collection *clears*
every object in a garbage cycle before freeing any: a widget's ``__dict__``, and the closures
connected to its signals (``func_clear`` drops their globals). When the C++ widget outlives that —
destroyed in the same pass, or later from the UI thread's queue — Qt still delivers its events and
emits ``destroyed`` into those cleared objects, and from another thread it does so concurrently
with the collection.

Measured on the test suite, 2026-11-10: ``Fatal Python error: Segmentation fault`` with the main
thread in ``busy.py``'s ``cancel`` at ``line ???`` (the closure ``run_progress`` connects to a
window's ``destroyed``), ``EXC_BAD_ACCESS at 0x18`` inside ``_PyEval_EvalFrameDefault`` called from
``PyQtSlotProxy::unislot`` ← ``QObject::destroyed`` ← ``QWidget::~QWidget`` ← ``DeferredDelete`` in
four macOS crash reports, and ``'LiveMontage' object has no attribute 'canvas'`` from an event
filter whose ``__dict__`` had been cleared. On a subset of the suite that crashed a worker
in half its runs, collecting on the UI thread only gave no crashes, at no measurable cost.

:func:`install` turns the automatic collector off and runs the same generational schedule from a
timer on the UI thread instead, so a collection never runs beside the UI thread's own Qt work. The
test suite does the same between tests (``tests/conftest.py``), and destroys each test's windows
before the collector can find them (``tests/gui/conftest.py``).
"""

from __future__ import annotations

import gc
import time

from PyQt6.QtCore import QObject, QTimer

from detail.models import session as model_session

#: How often the UI thread checks whether a collection is due. The automatic collector checks on
#: every allocation; half a second is far below any interval at which garbage costs memory.
_INTERVAL_MS = 500
#: The least time between two full collections.
_FULL_EVERY_S = 10.0
_last_full = float("-inf")


def collect_due() -> int:
    """Run the collection the automatic collector would have run by now, on this thread.

    The oldest generation whose count is over its threshold, as CPython schedules them; nothing
    when none is due. A full (generation 2) collection waits at least :data:`_FULL_EVERY_S`
    after the last one — the job CPython's own long-lived-objects ratio does, which is not
    readable from Python; without it a heap the size of this app's pays a full collection
    every tenth young one. Returns the number of objects collected.

    **A dropped model does not wait for the schedule.** A preview that ran a model in this
    process lets go of it on its own thread, where it may not collect (``models/session.py``),
    and nothing about that makes a collection due. Measured on SAM 3: with no collection since
    the load, 3.36 GB stayed on the GPU after the last reference went; and in every case the
    5.12 GB torch had reserved was never handed back, so the worker of the run launched next
    had that much less. So when a model was dropped since the last call, collect in full now
    and then hand the freed memory back: torch's cache, and on Linux the heap glibc keeps
    (about 0.1 s for SAM 3's 6 GB).
    """
    global _last_full
    if model_session.take_dropped():
        collected = collect_now()
        model_session.hand_back_freed_memory()
        return collected
    counts = gc.get_count()
    thresholds = gc.get_threshold()
    for generation in (2, 1, 0):
        if not thresholds[generation] or counts[generation] <= thresholds[generation]:
            continue
        if generation == 2:
            now = time.monotonic()
            if now - _last_full < _FULL_EVERY_S:
                continue
            _last_full = now
        return gc.collect(generation)
    return 0


def collect_now() -> int:
    """A full collection now. **Call on the UI thread** — that is the whole point of this module.

    For garbage that cannot wait for the schedule: what loading a model leaves behind can
    keep gigabytes of its weights on the GPU after the model is dropped. Returns the number of
    objects collected.
    """
    global _last_full
    _last_full = time.monotonic()
    return gc.collect()


def install(parent: QObject) -> QTimer:
    """Collect on the UI thread only: automatic collection off, :func:`collect_due` on a timer.

    ``parent`` (the application) owns the timer, so it runs for the life of the app.
    """
    gc.disable()
    timer = QTimer(parent)
    timer.setInterval(_INTERVAL_MS)
    timer.timeout.connect(collect_due)
    timer.start()
    return timer
