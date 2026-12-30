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
three commands are in the same two modules. **What such a command prints when its model
runs out of GPU memory is made here too** (:func:`gpu_memory_line`), once for the three.
"""

import contextlib
from collections.abc import Callable
from collections.abc import Iterator

import click

from detail.api.queue import Queue
from detail.api.queue import gpu_memory_holder
from detail.api.queue import gpu_memory_text
from detail.core.errors import GpuMemoryError
from detail.storage.experiment_lock import ComputerIdError

#: The help of every ``--no-wait``.
NO_WAIT_HELP = (
    "Return once the run is queued; it waits and runs without this command. Follow it "
    'with "detail process attach" or "detail queue show".'
)


#: What a command adds to the out-of-memory text: the command that pauses the queue.
#: The design text says the command line "prints the text with ``detail queue pause``"
#: and gives no sentence, so this wording is this module's, kept in this one place.
PAUSE_QUEUE_SENTENCE = 'Run "detail queue pause" to pause the queue.'


def gpu_memory_line(error: GpuMemoryError) -> str:
    """What a command says, after ``Error:``, when its model ran out of memory on a GPU
    (§6 *Interactive tools, and running out of GPU memory*): the one text both surfaces
    say (``api.queue.gpu_memory_text``), which names the run of the queue that is using
    that GPU when one is, then :data:`PAUSE_QUEUE_SENTENCE`."""
    text = gpu_memory_text(error.gpu_index, gpu_memory_holder(error.gpu_index))
    return f"{text} {PAUSE_QUEUE_SENTENCE}"


def no_wait_option(command: Callable) -> Callable:
    """``--no-wait``, a flag that is off by default; the parameter is ``no_wait``."""
    return click.option(
        "--no-wait", "no_wait", is_flag=True, default=False, help=NO_WAIT_HELP
    )(command)


#: What an interactive command prints, on standard error, when the queue could not be
#: told that it started, and that it stopped. A warning, not an ``Error:`` line: the
#: command runs all the same (:func:`interactive_tool`).
COULD_NOT_SAY_STARTED = (
    "Could not tell the queue that this command is running ({reason}). Queued runs "
    "may wait for the GPU it uses."
)
COULD_NOT_SAY_STOPPED = (
    "Could not tell the queue that this command has stopped ({reason}). The queue "
    "notices by itself."
)

#: The errors that mean a message to the queue could not be sent: its folder cannot be
#: written, or this computer's id cannot be read. Only these are passed over. Any
#: other error is a fault in Detail and still stops the command.
_COULD_NOT_SEND = (OSError, ComputerIdError)


def _said(send: Callable[[], None], could_not: str) -> bool:
    """Send one message to the queue. When it could not be sent, say so in one line on
    standard error and carry on. Returns whether it was sent."""
    try:
        send()
    except _COULD_NOT_SEND as error:
        click.echo(could_not.format(reason=error), err=True)
        return False
    return True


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
    told is decided here and nowhere else.

    **Telling the queue is a hint, not a gate, so it never stops the tool.** Without
    it the queue takes the tool's GPU memory for another program's and queued runs
    wait: the safe side. So a message that could not be sent is one warning line on
    standard error, and the tool runs; the exit status and standard output are the
    tool's own. A ``hello`` that was not sent is followed by no ``bye``. A ``bye``
    that could not be sent after the tool ended is a warning too, never an error after
    a success, and never in place of the tool's own error: the queue drops a process
    that is gone by itself. Nothing is tried twice and nothing waits. Any error other
    than "could not be sent" is a fault in Detail and is raised.

    **A model that ran out of GPU memory ends the command with one ``Error:`` line**
    (:func:`gpu_memory_line`), also decided here for the three. The model's call raises
    ``GpuMemoryError``, which carries the GPU's number; a command's own handler lets it
    through to here.

    Raises:
        click.ClickException: the block's model ran out of memory on a GPU.
    """
    queue = Queue.local()
    told = _said(lambda: queue.hello("command"), COULD_NOT_SAY_STARTED)
    try:
        yield
    except GpuMemoryError as exc:
        raise click.ClickException(gpu_memory_line(exc)) from exc
    finally:
        if told:
            _said(queue.bye, COULD_NOT_SAY_STOPPED)
