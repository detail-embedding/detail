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
"""

from collections.abc import Callable

import click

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
