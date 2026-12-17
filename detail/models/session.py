"""One loaded model, kept between the runs of a preview a user repeats (Section 8).

A preview that runs in the caller's process (a prompt test) loads its model, runs a few
frames and returns. Run again, it used to load again: SAM 3 is a 3.45 GB checkpoint that
peaks near 8 GB of process memory while it loads, and the second test of a session paid
that a second time for six frames that cost 0.04 GB.

A ``ModelSession`` holds **one** loaded model. Its owner decides how long: a script wraps
its tests in ``with ModelSession() as session``, and the prompt-test window owns one from
its first test until it closes. A call given no session makes its own and closes it before
returning, so nothing stays loaded behind a caller who did not ask for it.

**Letting go of a model does not reliably free it.** Loading one leaves garbage that still
references its weights, and only the cyclic collector clears that: measured on SAM 3, with
no collection since the load the weights (3.36 GB) stayed on the device after the last
reference went; with one, they were freed at once. Either way torch then keeps the freed
memory in its own cache (5.12 GB after one SAM 3 test), where a worker process started
next cannot use it, and nothing ever emptied it. So letting go is always followed by
``release_dropped_model``: collect, then empty the cache, in that order.

**One exception, and it is the GUI.** An application that has turned the collector off owns
where collections happen: the GUI runs them on the UI thread only (``gui/ui_thread_gc.py``),
and a run ends on whatever thread ran it. There ``release_dropped_model`` collects nothing;
it records that a model was dropped, and the application's own collector asks
``take_dropped`` and does the rest.

No backend import (Tenet 13): torch is used only if the model already imported it.
"""

import gc
import sys
import threading
import traceback
from collections.abc import Callable
from collections.abc import Hashable
from typing import TypeVar

T = TypeVar("T")

#: Set when a model was let go of with the collector off, until its owner takes it.
_DROPPED = threading.Event()


def empty_device_cache() -> None:
    """Hand the memory of freed models back to the GPU driver.

    torch keeps a freed tensor's memory for its own next allocation; another process (an
    executor worker) cannot use it until the cache is emptied. A no-op where torch was never
    imported, or never put anything on a CUDA device in this process.
    """
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def release_dropped_model() -> None:
    """Free a model the caller has just let go of. Call it with no reference left.

    Collects, then empties the device cache: emptying first hands back nothing, because
    the weights are still allocated. With the collector off, records the drop for the
    application that turned it off (``take_dropped``) and collects nothing here.
    """
    if gc.isenabled():
        gc.collect()
        empty_device_cache()
    else:
        _DROPPED.set()


def take_dropped() -> bool:
    """Whether a model was dropped, with the collector off, since the last call.

    For the application that owns collection: on ``True`` it collects on its own thread
    and then calls ``empty_device_cache``.
    """
    if not _DROPPED.is_set():
        return False
    _DROPPED.clear()
    return True


class ModelSession:
    """Holds one loaded model between runs; ``close`` (or leaving the ``with``) frees it.

    One run at a time: a loaded model is not re-entrant (a confidence threshold, a current
    device), so a second ``run`` waits for the first to end.
    """

    def __init__(self) -> None:
        self._run = threading.Lock()
        self._state = threading.Lock()  # guards the four fields below
        self._key: Hashable | None = None
        self._model: object | None = None
        self._busy = False
        self._close_when_idle = False

    def __enter__(self) -> "ModelSession":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    @property
    def loaded(self) -> bool:
        """Whether a model is held right now."""
        return self._model is not None

    def run(
        self,
        key: Hashable,
        load: Callable[[], object],
        fn: Callable[[object], T],
    ) -> T:
        """``fn(model)`` on the loaded model for ``key``: the held one if its key is equal,
        else ``load()``.

        ``key`` is everything the loaded model depends on (which weights, which device). A
        different key frees the held model before the new one loads, so two are never in
        memory together.

        A run that raises leaves nothing loaded: whatever state the failure left the model
        in is not handed to the next run, and the commonest failure is the GPU running out
        of memory, where the model has to go before a retry can fit. The exception's
        traceback would keep the model alive through the frames that used it, so the
        locals of those finished frames are cleared before it propagates: the traceback
        still names every line, and a debugger opened on it finds those frames empty.

        The model is passed to ``fn`` rather than returned, so no caller's local outlives
        the run: a reference held by a frame still on the stack is one the collector
        cannot free, and ``close`` would then free nothing.

        Args:
            key: What the loaded model depends on; equal keys share one load.
            load: Builds and loads the model. Called only when the held one cannot serve.
            fn: The run. Must not keep the model.

        Returns:
            What ``fn`` returned.
        """
        with self._run:
            with self._state:
                self._busy = True
            try:
                if self._model is None or self._key != key:
                    self._drop()
                    self._model = load()
                    self._key = key
                return fn(self._model)
            except BaseException as exc:
                _clear_finished_frames(exc)
                # Unconditional: a load that failed part-way left a model nobody holds.
                self._model = None
                self._key = None
                release_dropped_model()
                raise
            finally:
                with self._state:
                    self._busy = False
                    if self._close_when_idle:
                        self._close_when_idle = False
                        self._drop()

    def close(self) -> None:
        """Free the held model. The session can be used again; its next run loads.

        Never waits: called while a run is in flight (a window closed mid-test), the model
        is freed when that run ends, on the run's thread.
        """
        with self._state:
            if self._busy:
                self._close_when_idle = True
            else:
                self._drop()

    def _drop(self) -> None:
        held = self._model is not None
        self._model = None
        self._key = None
        if held:
            release_dropped_model()


def _clear_finished_frames(exc: BaseException) -> None:
    """Drop the locals of every finished frame in ``exc``'s tracebacks, causes included."""
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if exc.__traceback__ is not None:
            traceback.clear_frames(exc.__traceback__)
        exc = exc.__cause__ or exc.__context__
