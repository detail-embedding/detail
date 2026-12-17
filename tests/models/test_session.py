"""``ModelSession``: one loaded model kept between the runs of a preview, and really freed.

**The class: a preview a user repeats pays for its model again on every repeat.** A prompt
test runs in the caller's process: load the model, run six frames, return. Each test loaded
the model again, and for SAM 3 the load is the whole cost: a 3.45 GB checkpoint, 7.4 to 8.8 GB
of process memory at the peak, 5 to 18 s, against 0.04 GB and half a second per frame for the
frames. The second test in one window took a 16 GB Linux VM down (#139).

**How it hid.** Nothing is wrong at any line: ``model.load(device)`` then ``predict`` is what a
one-shot preview should do. The cost is in the *second* call, and every test called once. The
tests here and at the three entry points count loads across two calls instead
(``tests/pipeline/test_prompt_test.py``, ``tests/api/test_recording.py``,
``tests/gui/test_preview.py``).

**The second half: letting go of a model does not reliably free it.** Loading a model leaves
garbage that still references its weights, and only the cyclic collector clears it. Measured on
SAM 3: with no collection since the load, 3.36 GB was still allocated after ``del model`` and
0.03 GB after ``gc.collect()``; with a collection at any point after the load, ``del`` freed it
at once. So it is a matter of when the collector last ran, which in the GUI is a schedule on
another thread. And in every case torch keeps the freed memory in its own cache, where a worker
process cannot use it: 5.12 GB still reserved until ``empty_cache()``, which nothing called.

**The third: on Linux the process keeps the memory after the model is freed.** glibc holds
freed heap for its own next allocation, and a load frees gigabytes (the checkpoint is read to
CPU memory, then copied to the GPU). Measured in an Ubuntu 24.04 container on ``main``, in the
real window, whose loads run on worker threads and so in separate glibc arenas: 7.5 GB
resident after the first test, 13.5 GB after the second, with no model alive and for as long
as the app stayed open. That, not a leak, is what filled the 16 GB VM. ``malloc_trim`` hands it
back in about 0.1 s, so ``return_freed_heap`` follows every load (3.0 GB resident with the
model loaded instead of 7.5) and every release (2.7 GB after closing).

So ``_Model`` below is unreachable-but-uncollected the moment it is let go of (it references
itself, standing for the load's leftovers), and "freed" is asserted through a weak reference,
never through the session's own bookkeeping: a session that only forgot its model would pass
any test that asked the session.

**The rule.** A preview that loads a model in the caller's process takes a ``ModelSession``
and loads through ``session.run``; whoever owns the session closes it. Code that lets go of
a model any other way calls ``release_dropped_model``. An application that turned the
collector off (the GUI: collections run on the UI thread only) is left to collect: the
session must not do it from whatever thread a run ended on, so it records the drop and
``gui/ui_thread_gc.collect_due`` takes it (``tests/gui/test_ui_thread_gc.py``).
"""

import gc
import platform
import sys
import threading
import types
import weakref

import pytest

from detail.models import session as session_module
from detail.models.session import ModelSession
from detail.models.session import empty_device_cache
from detail.models.session import release_dropped_model
from detail.models.session import return_freed_heap
from detail.models.session import take_dropped
from tests.waits import WORKER_TIMEOUT_MS

_TIMEOUT_S = WORKER_TIMEOUT_MS / 1000


class _Model:
    """A stand-in that only a collection frees, as a real model can be: it references
    itself, the way the garbage a real load leaves behind references the weights."""

    def __init__(self) -> None:
        self.me = self


class _Loader:
    """Counts loads and keeps a weak reference to every model it built."""

    def __init__(self) -> None:
        self.refs: list[weakref.ref] = []

    def __call__(self) -> _Model:
        model = _Model()
        self.refs.append(weakref.ref(model))
        return model

    @property
    def loads(self) -> int:
        return len(self.refs)

    def alive(self) -> list[bool]:
        return [ref() is not None for ref in self.refs]


@pytest.fixture
def collector_on():
    """The automatic collector on, as in a script; restored after (a GUI test turns it off
    for the rest of its worker's session)."""
    was = gc.isenabled()
    gc.enable()
    yield
    if not was:
        gc.disable()


@pytest.fixture
def collector_off():
    """The automatic collector off, as the GUI runs, and no drop left over to take."""
    was = gc.isenabled()
    gc.disable()
    take_dropped()
    yield
    take_dropped()
    if was:
        gc.enable()


def _noop(model) -> None:
    return None


def test_equal_keys_share_one_load(collector_on):
    load = _Loader()
    seen = []
    with ModelSession() as session:
        for _ in range(3):
            session.run(("sam3", "0"), load, lambda model: seen.append(id(model)))
        assert session.loaded
    assert load.loads == 1
    assert len(set(seen)) == 1  # every run got the same loaded model


def test_run_returns_what_the_function_returned(collector_on):
    with ModelSession() as session:
        assert session.run("k", _Loader(), lambda model: "answer") == "answer"


def test_a_different_key_frees_the_held_model_before_the_next_loads(collector_on):
    """Two models are never in memory together: 3.4 GB twice is what filled the GPU."""
    first = _Loader()
    alive_at_second_load = []

    def second() -> _Model:
        alive_at_second_load.extend(first.alive())
        return _Model()

    with ModelSession() as session:
        session.run(("sam3", "0"), first, _noop)
        session.run(("sam3", "1"), second, _noop)
    assert alive_at_second_load == [False]


def test_close_frees_a_model_only_a_collection_can_free(collector_on):
    load = _Loader()
    session = ModelSession()
    session.run("k", load, _noop)
    assert load.alive() == [True]
    session.close()
    assert not session.loaded
    assert load.alive() == [False]


def test_close_would_fail_this_file_if_it_only_forgot_the_model(collector_off):
    """The negative case: forgetting without collecting leaves the model alive, which is
    what every "freed" assertion in this file reads."""
    load = _Loader()
    model = load()
    del model
    assert load.alive() == [True]  # no reference left, and still not freed
    gc.collect()
    assert load.alive() == [False]


def test_close_leaves_the_collection_to_whoever_turned_the_collector_off(
    collector_off,
):
    """The GUI's contract: a collection off the UI thread tears Qt objects down under it
    (``gui/ui_thread_gc.py``), and a run can end on any thread. So with the collector off
    the session lets go and stops; the application collects."""
    load = _Loader()
    session = ModelSession()
    session.run("k", load, _noop)
    assert not take_dropped()  # still held: nothing to collect yet
    session.close()
    assert not session.loaded
    assert load.alive() == [True]  # dropped, not collected: that is the owner's to do
    assert take_dropped()  # ...and the owner is told, once
    assert not take_dropped()
    gc.collect()
    assert load.alive() == [False]


def test_with_the_collector_on_nothing_is_left_for_an_application_to_take(
    collector_on,
):
    take_dropped()
    with ModelSession() as session:
        session.run("k", _Loader(), _noop)
    assert not take_dropped()


def test_release_dropped_model_frees_a_model_no_session_held(collector_on):
    """For code that manages its own model: let go, then say so."""
    load = _Loader()
    model = load()
    del model
    release_dropped_model()
    assert load.alive() == [False]


def test_the_device_cache_is_emptied_after_the_model_is_collected(
    collector_on, monkeypatch
):
    """Emptying torch's cache before the collection hands back nothing: the weights are
    still allocated."""
    load = _Loader()
    alive_when_emptied = []
    monkeypatch.setattr(
        session_module,
        "empty_device_cache",
        lambda: alive_when_emptied.extend(load.alive()),
    )
    session = ModelSession()
    session.run("k", load, _noop)
    session.close()
    assert alive_when_emptied == [False]


def test_the_heap_is_handed_back_after_a_load_and_before_the_run(
    collector_on, monkeypatch
):
    """The load's CPU copy of the weights is free once the model is on its device, and on
    Linux still resident: handed back then, it is not held for as long as the model is.
    """
    order = []
    monkeypatch.setattr(
        session_module, "return_freed_heap", lambda: order.append("heap")
    )

    def load() -> _Model:
        order.append("load")
        return _Model()

    session = ModelSession()
    session.run("k", load, lambda model: order.append("run"))
    session.run("k", load, lambda model: order.append("run"))
    assert order == ["load", "heap", "run", "run"]
    session.close()


def test_the_heap_is_handed_back_after_the_model_is_collected(
    collector_on, monkeypatch
):
    """Trimmed before the collection, the heap still holds what the model's garbage holds."""
    load = _Loader()
    session = ModelSession()
    session.run("k", load, _noop)
    alive_when_returned = []
    monkeypatch.setattr(
        session_module,
        "return_freed_heap",
        lambda: alive_when_returned.extend(load.alive()),
    )
    session.close()
    assert alive_when_returned == [False]


def test_closing_an_empty_session_collects_nothing(collector_on, monkeypatch):
    emptied = []
    monkeypatch.setattr(
        session_module, "empty_device_cache", lambda: emptied.append(True)
    )
    session = ModelSession()
    session.close()
    session.close()
    assert emptied == []


def test_a_run_that_raises_leaves_nothing_loaded(collector_on):
    load = _Loader()
    session = ModelSession()

    def fails(model):
        raise RuntimeError("CUDA out of memory")

    with pytest.raises(RuntimeError, match="out of memory") as raised:
        session.run("k", load, fails)
    assert not session.loaded
    # Freed while the exception is still in hand: its traceback reaches the frame that
    # was using the model, and a model has to go before an out-of-memory retry can fit.
    assert raised.value is not None
    assert load.alive() == [False]
    session.run("k", load, _noop)
    assert load.loads == 2  # the next run starts from a fresh model
    session.close()


def test_a_failed_runs_traceback_still_names_where_it_failed(collector_on):
    """Clearing the finished frames' locals keeps the lines: the message a user reports."""
    session = ModelSession()

    def fails(model):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError) as raised:
        session.run("k", _Loader(), fails)
    names = [entry.name for entry in raised.traceback]
    assert names[-1] == "fails" and "run" in names


def test_a_load_that_raises_leaves_nothing_loaded(collector_on):
    session = ModelSession()
    half_built = _Loader()

    def fails() -> _Model:
        model = half_built()  # built, then the move to the device runs out of memory
        raise MemoryError(f"no room for {type(model).__name__}")

    with pytest.raises(MemoryError) as raised:
        session.run("k", fails, _noop)
    assert not session.loaded
    assert raised.value is not None
    assert half_built.alive() == [False]  # nobody held it, and it is still freed
    load = _Loader()
    session.run("k", load, _noop)
    assert load.loads == 1
    session.close()


def test_a_closed_session_loads_again(collector_on):
    load = _Loader()
    session = ModelSession()
    session.run("k", load, _noop)
    session.close()
    session.run("k", load, _noop)
    assert load.loads == 2
    assert load.alive() == [False, True]
    session.close()


def test_close_during_a_run_does_not_wait_and_frees_when_the_run_ends(collector_on):
    """A window closed mid-test: ``close`` is called on the UI thread, which must not sit
    behind a model load."""
    load = _Loader()
    session = ModelSession()
    inside, release = threading.Event(), threading.Event()

    def blocks(model) -> None:
        inside.set()
        assert release.wait(_TIMEOUT_S)

    thread = threading.Thread(target=session.run, args=("k", load, blocks))
    thread.start()
    assert inside.wait(_TIMEOUT_S)
    session.close()  # returns while the run is still inside ``blocks``
    assert session.loaded  # the run in flight keeps its model
    release.set()
    thread.join(_TIMEOUT_S)
    assert not thread.is_alive()
    assert not session.loaded
    assert load.alive() == [False]


def test_one_run_at_a_time(collector_on):
    """A loaded model is not re-entrant: a second run waits for the first."""
    load = _Loader()
    session = ModelSession()
    inside, release = threading.Event(), threading.Event()
    order = []

    def first(model) -> None:
        inside.set()
        assert release.wait(_TIMEOUT_S)
        order.append("first ends")

    def second(model) -> None:
        order.append("second starts")

    one = threading.Thread(target=session.run, args=("k", load, first))
    one.start()
    assert inside.wait(_TIMEOUT_S)
    two = threading.Thread(target=session.run, args=("k", load, second))
    two.start()
    two.join(0.2)
    assert two.is_alive()  # waiting on the first, not running beside it
    release.set()
    one.join(_TIMEOUT_S)
    two.join(_TIMEOUT_S)
    assert order == ["first ends", "second starts"]
    assert load.loads == 1
    session.close()


def test_empty_device_cache_empties_cuda_when_torch_has_used_it(monkeypatch):
    emptied = []
    fake = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_initialized=lambda: True, empty_cache=lambda: emptied.append(True)
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake)
    empty_device_cache()
    assert emptied == [True]


def test_empty_device_cache_skips_a_process_that_never_used_cuda(monkeypatch):
    emptied = []
    fake = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_initialized=lambda: False, empty_cache=lambda: emptied.append(True)
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake)
    empty_device_cache()
    assert emptied == []


def test_empty_device_cache_never_imports_torch(monkeypatch):
    """Tenet 13: a session around a model that is not torch's must not pull torch in."""
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    empty_device_cache()
    assert "torch" not in sys.modules


def test_return_freed_heap_trims_through_glibc(monkeypatch):
    trimmed = []
    monkeypatch.setattr(session_module, "_glibc_malloc_trim", lambda: trimmed.append)
    return_freed_heap()
    assert trimmed == [0]


def test_return_freed_heap_does_nothing_where_the_c_library_cannot_trim(monkeypatch):
    monkeypatch.setattr(session_module, "_glibc_malloc_trim", lambda: None)
    return_freed_heap()


def test_there_is_no_malloc_trim_off_linux(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    assert session_module._glibc_malloc_trim() is None


def test_there_is_no_malloc_trim_in_a_linux_c_library_without_one(monkeypatch):
    """musl: the process loads, and the symbol is not there."""

    class _Musl:
        def __getattr__(self, name: str):
            raise AttributeError(name)

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(session_module.ctypes, "CDLL", lambda name: _Musl())
    assert session_module._glibc_malloc_trim() is None


@pytest.mark.skipif(
    platform.libc_ver()[0] != "glibc", reason="malloc_trim is glibc's (Linux CI has it)"
)
def test_on_glibc_the_real_malloc_trim_is_found_and_runs():
    assert session_module._glibc_malloc_trim() is not None
    return_freed_heap()
