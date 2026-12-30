"""``--no-wait``: return once a run is in the job queue (``DESIGN_PLAN.md`` §15 *The job
queue in the API, the CLI and the app*).

Every launch adds its run to the queue and returns; a command then follows the run: it
prints why the run waits, then its bar. ``--no-wait`` is for the commands a script calls
one after another: the five ``process <module>`` commands and the three one-recording
commands (``detection run``, ``tracking run``, ``embedding run``), and no other. The run
waits and runs without the command.

The option is made here, once, because the eight commands are in two modules
(``cli.py`` and ``cli_keypoints.py``), and ``cli_keypoints.py`` cannot import ``cli.py``.
``tests/test_cli_progress.py`` walks the command tree and fails when a command has the
flag that is not one of the eight, or words its help another way.

**A command that runs a model in its own process says so to the queue**
(:func:`interactive_tool`; §6 *Interactive tools*). It is here for the same reason: the
three commands are in the same two modules.
"""

import contextlib
from collections.abc import Callable
from collections.abc import Iterator

import click

from detail.api.queue import Queue
from detail.storage.experiment_lock import ComputerIdError

#: The help of every ``--no-wait``.
NO_WAIT_HELP = (
    "Return once the run is queued; it waits and runs without this command. Follow it "
    'with "detail process attach" or "detail queue show".'
)


def no_wait_option(command: Callable) -> Callable:
    """``--no-wait``, a flag that is off by default; the parameter is ``no_wait``."""
    return click.option(
        "--no-wait", "no_wait", is_flag=True, default=False, help=NO_WAIT_HELP
    )(command)


@contextlib.contextmanager
def interactive_tool() -> Iterator[None]:
    """Tell the queue that this command runs a model in its own process, for as long as
    the block runs (``DESIGN_PLAN.md`` §6 *Interactive tools*).

    An interactive tool is not queued: it runs at once, beside queued work. So that the
    GPU memory of the model it loads is not counted as another program's, the command
    sends ``hello`` before the model loads and ``bye`` when it stops, also after an
    error and after Ctrl-C. Neither starts a scheduler or waits for an answer.

    **The one place the three commands share** (``detection prompt-test``, ``keypoints
    test``, ``tools quick-segment``), so what a command does when the queue cannot be
    told is decided here and nowhere else. Today the error is let through, with one
    exception: **a ``bye`` that fails never takes the place of the command's own
    error.** When the block is already ending with an error (the tool failed, or
    Ctrl-C), that error is the one the user needs, and the failed ``bye`` is dropped.

    Raises:
        ComputerIdError, OSError: the queue folder cannot be named or written
            (``Queue.hello``; ``Queue.bye`` when the block itself ended without an
            error).
    """
    queue = Queue.local()
    queue.hello("command")
    try:
        yield
    except BaseException:
        with contextlib.suppress(OSError, ComputerIdError):
            queue.bye()
        raise
    queue.bye()
