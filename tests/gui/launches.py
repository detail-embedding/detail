"""Standing in for a launch in a GUI test, and waiting on the window that made it.

A window that starts a run calls a launch method of ``Experiment`` off the UI thread
(``gui/launch.py::_launch_in_background`` for a dialog, ``gui/busy.py::run_busy`` for a page
button). A test of such a window stubs the launch method itself, as the launch dialogs' tests
do: what the method does is the API's own tests' subject. :class:`Launch` is that stub. It can
be held at a gate, so a test can look at the window while its launch is still running, which a
stub that returns at once never allows.
"""

import threading

from tests import waits


class Finished:
    """A run handle whose run has already ended: a page streaming it has nothing to wait for."""

    status = "complete"
    error = None

    def progress(self):
        return iter(())


class Launch:
    """A stand-in for one launch method of ``Experiment``, installed on the class.

    Records the thread and the arguments of every call, waits at ``gate`` (open unless
    :meth:`hold` was called), then runs ``before_return(experiment)`` and returns ``handle``,
    or raises ``refusal`` when one is set.
    """

    def __init__(self, monkeypatch, experiment_class, method: str) -> None:
        self.method = method
        self.handle = Finished()
        self.refusal: BaseException | None = None
        self.before_return = None
        self.entered = threading.Event()
        self.gate = threading.Event()
        self.gate.set()
        self.threads: list[int] = []
        self.calls: list[tuple[tuple, dict]] = []
        stub = self

        def launch(experiment, *args, **kwargs):
            stub.threads.append(threading.get_ident())
            stub.calls.append((args, kwargs))
            stub.entered.set()
            stub.gate.wait(waits.WORKER_TIMEOUT_MS / 1000)
            if stub.refusal is not None:
                raise stub.refusal
            if stub.before_return is not None:
                stub.before_return(experiment)
            return stub.handle

        monkeypatch.setattr(experiment_class, method, launch)

    def hold(self) -> None:
        """Keep the next call waiting until :meth:`release`."""
        self.gate.clear()
        self.entered.clear()

    def release(self) -> None:
        self.gate.set()

    def wait_until_running(self) -> None:
        assert self.entered.wait(
            waits.WORKER_TIMEOUT_MS / 1000
        ), f"{self.method} was never called: the window started no launch"


def answered(qapp, dialog) -> None:
    """Wait until ``dialog``'s launch has ended and its answer has reached the dialog.

    The launch runs on ``dialog._launch_call``; the answer is delivered on the UI thread, where
    its handler lets go of the dialog (``Dialog.let_go``) before it accepts or shows a refusal.
    """
    waits.finished(dialog._launch_call, "the launch worker")
    waits.until(
        qapp, lambda: dialog._held_by is None, "the launch's answer reaching its window"
    )
