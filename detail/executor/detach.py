"""The launcher that starts a process as its own root on Windows (``DESIGN_PLAN.md`` §6
*The job queue*, *The scheduler process*).

``python -P -m detail.executor.detach <module> [args...]`` starts ``python -P -m <module>
[args...]``, prints the pid of what it started, and ends at once.

**Why there is a launcher.** The job queue's scheduler outlives the run whose launch
started it and starts the processes of every later run, so no cancel of a run may reach
it. On POSIX its own session is enough. On Windows a cancel is ``taskkill /T``, which ends
a process and every process it started, whatever their process groups: a scheduler that a
run's coordinator had started would end with that coordinator, and take with it every
process it had started since. So there ``local.start_detached`` starts this launcher, and
the launcher starts the scheduler. The scheduler's recorded parent is then a process that
has ended, and no ``taskkill /T`` on a run's process, or on the app, reaches it.

**What the started process gets.** This process's environment, as it is:
``start_detached`` built it for the scheduler (the copy first on ``PYTHONPATH``,
``DETAIL_CODE_COPY``). This process's error output as its output: ``start_detached`` gave
the launcher the scheduler's log there, and reads the pid from the launcher's standard
output. A console with no window, and its own process group. And, when the job this process runs in lets
a process leave it, no job: a terminal or a tool that ends its job when it closes then
does not end the scheduler. Where leaving is refused the scheduler stays in the job, and
ends with it.

**Why a hidden console, and not none.** The Python of a virtual environment can be a
small launcher itself (uv's is), which starts the real Python as its child. A console
program started by a process that has no console gets a new one, with a window: a terminal
then stood on the user's screen for as long as the scheduler ran. A console with no window
is passed on to every child instead.

The launcher runs from the same copy of the code as what it starts, and checks that
first, like every process started from a copy (§6 *The copy guard*).
"""

import os
import subprocess
import sys

from detail.core import child_python
from detail.core import codefiles
from detail.core.errors import CodeCopyMissingError

#: Windows' process creation flags, by value: ``subprocess`` has these names on Windows
#: only, and the flags of a start are checked by tests on every system.
_CREATE_NEW_PROCESS_GROUP = 0x00000200
_CREATE_NO_WINDOW = 0x08000000
_CREATE_BREAKAWAY_FROM_JOB = 0x01000000

#: This process's error output, which the started process writes to.
_ERROR_OUTPUT = 2


def _own_root_kwargs(*, windows: bool, breakaway: bool) -> dict:
    """``subprocess.Popen`` kwargs that start a process as its own root.

    Args:
        windows: Whether the kwargs are Windows' (``creationflags``) or POSIX's, where
            a session of its own does it.
        breakaway: On Windows, also leave the job this process runs in.
    """
    if not windows:
        return {"start_new_session": True}
    flags = _CREATE_NO_WINDOW | _CREATE_NEW_PROCESS_GROUP
    if breakaway:
        flags |= _CREATE_BREAKAWAY_FROM_JOB
    return {"creationflags": flags}


def _start(command: list[str], *, breakaway: bool) -> subprocess.Popen:
    """Start ``command`` as its own root, its output going where this process's error
    output goes. The launcher's one start; a name of this module's own, so a test can
    make the first try fail."""
    return subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=_ERROR_OUTPUT,
        stderr=subprocess.STDOUT,
        **_own_root_kwargs(windows=os.name == "nt", breakaway=breakaway),
    )


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        raise SystemExit("usage: python -m detail.executor.detach <module> [args...]")
    try:
        codefiles.require_copy()
    except CodeCopyMissingError as refused:
        print(refused, file=sys.stderr, flush=True)  # the log of what was to start
        return 1
    command = child_python.module_command(*argv)
    try:
        proc = _start(command, breakaway=True)
    except OSError:
        # The job this process runs in does not let a process leave it. Started inside
        # it, the process still has no living parent, which is what keeps a run's
        # cancel away from it.
        proc = _start(command, breakaway=False)
    print(proc.pid, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
