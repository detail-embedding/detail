"""Subprocess-based local executor (Section 6).

One worker subprocess per job; multi-GPU part-parallelism lives inside the
detection runner, not here. Communication is filesystem-only: ``stream_progress`` polls
the run directory's job.json.

**A launch starts nothing** (``DESIGN_PLAN.md`` §6 *Adding work*). ``LocalExecutor.submit``
writes a single job's job.json (pending) and adds the job to this computer's job queue;
:func:`add_run` adds a run that a coordinator runs. The queue's scheduler starts the
job's worker, or the run's coordinator, when it gives the work its GPUs or its slot.
``LocalExecutor.start`` starts a worker now: only a coordinator that was given a piece
calls it.
"""

import contextlib
import functools
import os
import signal
import subprocess
import threading
import time
import weakref
from collections.abc import Callable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from detail.core import atomic
from detail.core import child_python
from detail.core import codefiles
from detail.core import gpus
from detail.core import processes
from detail.core.dataclasses import Job, JobStatus, ProgressEvent, job_type_tag
from detail.core.errors import QueueNotAnsweringError
from detail.core.errors import QueueRefusedError
from detail.core.errors import RunAlreadyQueuedError
from detail.core.errors import StillRunningError
from detail.core.errors import StoredFormatError
from detail.core.errors import UnreadableFileError
from detail.core.gpus import GrantedGpu
from detail.executor import rundir
from detail.executor.base import Executor
from detail.executor.runners import (
    EXPERIMENT_DIR_ENV,
    JOB_RUNNERS,
    RUNNER_MODULES_ENV,
    import_runner_modules,
)
from detail.storage import code_copies
from detail.storage import experiment as experiment_store
from detail.storage import experiment_lock
from detail.storage import queue_store
from detail.storage import run_facts
from detail.storage.code_copies import CodeCopy

_TERMINAL = {
    JobStatus.COMPLETE,
    JobStatus.FAILED,
    JobStatus.PARTIAL,
    JobStatus.CANCELLED,
}

#: How long :meth:`LocalExecutor._reap` waits for a worker that has already written a
#: terminal status to actually exit. Generous for an interpreter shutdown, short enough
#: that a wedged worker cannot hold the caller open on a run the record calls finished.
_REAP_TIMEOUT_S = 10.0


def _alive(pid: int) -> bool:
    """True if ``pid`` is a running process, queried without side effects.

    On Windows this is deliberately **not** ``os.kill(pid, 0)``, because there it is
    not a query at all: ``signal.CTRL_C_EVENT == 0``, so the call is
    ``GenerateConsoleCtrlEvent(CTRL_C_EVENT, pid)`` — a Ctrl-C sent to process group
    ``pid``. It succeeds whether or not the process has exited, so every worker read
    as alive forever (a reattached run never noticed its worker die, a cancel always
    waited out its hard timeout); and aimed at a pid that is not a live group leader
    it is broadcast to every process on the console, the test runner included.
    ``GetExitCodeProcess`` is the real question — what ``Popen.poll()`` asks.
    ``tests/executor/test_process_liveness.py`` carries the measurements.

    **A child this process spawned is asked through its ``Popen`` first.** A dead child stays
    a zombie until its parent waits on it, and ``os.kill(pid, 0)`` succeeds on a zombie — so
    the launcher's own poll of its own coordinator never saw it die and
    ``AttachedRun.wait()`` spun forever (issue #28, finding 9). ``poll()`` reaps it and
    answers. A pid this process did not spawn is not its zombie and goes to the probe.
    """
    exited = _own_child_exited(pid)
    if exited is not None:
        return not exited
    if os.name == "nt":
        return processes.windows_process_running(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return (
            True  # exists, just not signalable by us (shouldn't happen for our worker)
        )
    return True


#: Every worker and coordinator ``Popen`` this process started, so :func:`_alive` can ask
#: the handle rather than probe a pid that may be our own unreaped zombie. Weak: a handle the
#: executor dropped is reaped by ``subprocess``'s own cleanup, and is then no zombie of ours.
_OWN_CHILDREN: "weakref.WeakSet[subprocess.Popen]" = weakref.WeakSet()
_OWN_CHILDREN_LOCK = threading.Lock()


def _own_child(proc: subprocess.Popen) -> subprocess.Popen:
    """Remember ``proc`` as a child this process started; returns it."""
    with _OWN_CHILDREN_LOCK:
        _OWN_CHILDREN.add(proc)
    return proc


def _own_child_exited(pid: int) -> bool | None:
    """For a child this process spawned: whether it has exited (reaping it). Else ``None``."""
    with _OWN_CHILDREN_LOCK:
        procs = [p for p in _OWN_CHILDREN if p.pid == pid]
    if not procs:
        return None
    return all(p.poll() is not None for p in procs)


def _kill_tree(pid: int, *, force: bool) -> None:
    """Kill the worker's whole process tree (worker + its multiprocessing
    children). Windows uses taskkill /T; POSIX signals the recording group.
    ``force`` escalates to an unconditional kill (taskkill /F, SIGKILL) — note
    ``signal.SIGKILL`` does not exist on Windows, so it is referenced only on the
    POSIX branch."""
    if os.name == "nt":
        flag = ["/F"] if force else []
        subprocess.run(
            ["taskkill", *flag, "/T", "/PID", str(pid)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
        )
        return
    stop = signal.SIGKILL if force else signal.SIGTERM
    try:
        if os.getpgid(pid) == pid:
            os.killpg(pid, stop)
        else:
            # Every process Detail starts leads its own group. One that does not is in
            # somebody else's (a shell's, say), which is not ours to stop.
            os.kill(pid, stop)
    except (ProcessLookupError, PermissionError):
        pass  # gone, or (recycled pid) not ours to signal — don't crash the caller


#: Letter case (and the slash) folded where the system does not tell two spellings of a
#: path apart: on Windows. A name of this module's own, so a test can fold on any system.
_fold_path = os.path.normcase


def on_command_line(mark: str, command_line: str) -> bool:
    """Whether ``mark``, a path or a name, is in ``command_line``.

    A path is looked for as it is given, and with its links, mapped drives and relative
    parts resolved. The job queue starts a process with the resolved path
    (``queue_store.experiment_key``), and whoever asks may have opened the experiment
    through a link, a mapped drive or a relative path. On Windows letter case does not
    count either: the queue spells an experiment in lower case, and a process that
    resolved the same folder has it as the disk spells it.

    Only ``mark`` is resolved. A process that was itself started with an unresolved path
    is found by that spelling alone.
    """
    line = _fold_path(command_line)
    return _fold_path(mark) in line or _fold_path(os.path.realpath(mark)) in line


def is_argument(mark: str, arguments: list[str]) -> bool:
    """Whether ``mark`` is one of ``arguments``, a process's command line in pieces.

    Letter case is folded by the rule of :func:`on_command_line`, so a search for a
    process and the check that follows it agree. ``mark`` is not resolved here: the one
    caller, the scheduler, builds it from the queue's resolved path, and asks for every
    process of the computer.
    """
    wanted = _fold_path(mark)
    return any(_fold_path(argument) == wanted for argument in arguments)


def _arguments(pid: int) -> list[str] | None:
    """The command line of process ``pid`` in pieces; empty for a process that is not
    this user's or has ended, and ``None`` when it could not be read.

    Read in this process (``psutil``), in about a millisecond, on every system. No
    program is started for it: a PowerShell took 0.6 s at the least, which stopped the
    queue's scheduler from answering, and a ``ps`` that was missing, failed or hung made
    every process on the computer pass for a worker.

    **A process this user may not look at is not Detail's.** Every system shows a user
    the command lines of their own processes, so a refusal is an answer. It was read as
    "cannot tell, so ours" once: on Windows about one process in five is refused, and a
    cancel of a job whose number had gone to one of them would have stopped that process
    and everything below it.
    """
    import psutil

    try:
        process = psutil.Process(pid)
        try:
            return process.cmdline()
        except psutil.AccessDenied:
            if os.name != "nt" and process.uids().real == os.getuid():
                return None  # this user's own, and refused all the same (macOS)
            return []
    except psutil.Error:  # it ended, or is a zombie
        return []
    except OSError:
        return None


def process_is_ours(pid: int, mark: str) -> bool:
    """Whether ``mark`` is on the command line of process ``pid``: for a caller that asks
    whether its process still **lives**.

    A pid alone does not say which process it names: the system gives a stopped
    process's id to a later one. A process Detail starts has something of its own on its
    command line (a worker and a coordinator, their run directory), so a pid whose
    command line does not hold it now belongs to another process. It is how the job
    queue's scheduler believes a pid it stored (``DESIGN_PLAN.md`` §6 *The scheduler
    process*).

    **Never the question to ask before stopping a process**: see :func:`_may_stop`.

    Returns:
        ``True`` also when the command line could not be read: the caller has already
        found the pid alive, and taking a live process for a finished one starts a
        second one on the same files and the same GPU.
    """
    arguments = _arguments(pid)
    return arguments is None or on_command_line(mark, " ".join(arguments))


def _runs_in(pid: int, run_dir: Path) -> bool | None:
    """Whether process ``pid`` is a worker or a coordinator of ``run_dir``: it has that
    folder, whole, as one of its arguments (``… detail.executor.worker <run_dir>``).
    ``None`` when that could not be told: its command line could not be read, or it
    may be a worker run again and the run cannot say (:func:`_run_again_in`).

    The whole argument, so a program that has a file of the folder open (``tail -f
    <run_dir>/worker.log``), and the run whose folder's name only starts the same, are
    not taken for it.

    **A job run again after a restart is its new run's process too.** Its worker was
    started on the cut-off run's folder and carries on in the new run's, where it
    writes its pid (``executor/worker.py::_run_again``). Its command line cannot
    change. Asked of the new folder alone, it passed for another program's: a cancel
    recorded ``cancelled`` and stopped nothing."""
    arguments = _arguments(pid)
    if arguments is None:
        return None
    mark = str(run_dir)
    if is_argument(mark, arguments) or is_argument(os.path.realpath(mark), arguments):
        return True
    return _run_again_in(arguments, Path(run_dir))


def _run_again_in(arguments: list[str], run_dir: Path) -> bool | None:
    """Whether a worker with these arguments, started on another run's folder, went
    on as the worker of ``run_dir``: it was started with ``--restarted`` and has, as
    one whole argument, the folder that **this run's own** ``job.json`` names in
    ``started_on`` (``rundir.set_started_on``, which the worker writes before it
    writes its pid here).

    ``started_on`` is a path from the experiment's folder (no experiment file holds
    an absolute path), so it is put under the experiment's folder
    (:func:`_experiment_of`) and compared as a run's own folder is: links resolved,
    letter case folded where the system folds it.

    **Nothing here reads another run's folder, and no error text is matched.** The
    worker was known by what the cut-off run's ``job.json`` said (``run again as
    {this run}``) once. The cut-off run is ``failed``, so a user deletes it: with it
    gone nothing could say whose the process was, and every cancel of the new run
    raised and stopped nothing until the run ended by itself.

    Returns:
        ``False`` for a run that names no folder (it is not the new run of a job run
        again) and for a folder with no ``job.json`` (a run's coordinator's, a
        tool's): a process started on another folder is not theirs. ``None`` when
        this run cannot say: its ``job.json`` cannot be read, what it names is not a
        path from the experiment's folder, or no experiment's folder is above it. A
        caller that asks whether the process lives takes that as yes, and one that
        asks whether it may stop it as no.
    """
    if rundir.RESTARTED_FLAG not in arguments:
        return False
    try:
        named = rundir.read_started_on(run_dir)
    except FileNotFoundError:
        return False
    except (OSError, StoredFormatError):
        return None
    if named is None:
        return False
    if not isinstance(named, str) or not named or os.path.isabs(named):
        return None
    experiment = _experiment_of(run_dir)
    if experiment is None:
        return None
    started_on = _fold_path(os.path.realpath(os.path.join(experiment, named)))
    return any(
        # The scheduler names a worker's folder in full.
        os.path.isabs(argument) and _fold_path(os.path.realpath(argument)) == started_on
        for argument in arguments
    )


def _experiment_of(run_dir: Path) -> str | None:
    """The folder of the experiment ``run_dir`` is in: the nearest folder above the
    run's that holds an experiment's ``config.yaml`` (``core/records.py::display_path``
    finds a file's experiment the same way). ``None`` when no folder above it does.

    Looked for above the folder as it was given, and then above it with its links
    resolved: a folder of an experiment may itself be a link to another disk
    (``analysis`` kept on a larger one), and what is above the resolved folder is then
    that disk, and no experiment."""
    given = os.path.abspath(run_dir)
    for start in dict.fromkeys((given, os.path.realpath(given))):
        folder = os.path.dirname(start)
        while True:
            if os.path.isfile(os.path.join(folder, experiment_store.CONFIG_FILENAME)):
                return folder
            above = os.path.dirname(folder)
            if above == folder:
                break
            folder = above
    return None


def _is_our_worker(pid: int, run_dir: Path) -> bool:
    """Whether ``pid`` is still this run's process, for a caller that asks whether the
    run's process **lives**. One that cannot be read counts as living, as in
    :func:`process_is_ours`."""
    return _runs_in(pid, run_dir) is not False


def _may_stop(pid: int, run_dir: Path) -> bool:
    """Whether ``pid`` may be stopped as this run's process: only when it was just read,
    and is. **Not knowing is a no here.** The two mistakes are not alike: a process left
    alone is reported, and can be stopped again; another program's that was stopped
    cannot be put back."""
    return _runs_in(pid, run_dir) is True


def worker_alive(run_dir: Path | str) -> bool:
    """True if the run dir's recorded worker pid is a live process that is still
    ours (PID-reuse guarded). Lets reconcile tell a detached survivor (the worker
    outlived the GUI) from a dead orphan, without a live handle."""
    run_dir = Path(run_dir)
    pid = rundir.read_pid(run_dir)
    return pid is not None and _alive(pid) and _is_our_worker(pid, run_dir)


def new_process_group_kwargs() -> dict:
    """``subprocess.Popen`` kwargs that isolate the child in its own process group.

    On Windows this is ``CREATE_NEW_PROCESS_GROUP`` so that force-killing the worker
    (taskkill) cannot deliver a console Ctrl-C/Ctrl-Break to *this* process — a
    child spawned without it shares the parent's console group and a kill takes the
    parent down too. ``start_new_session`` is a POSIX-only no-op on Windows. On
    POSIX it starts a new recording so cancel can signal the whole group. Tests that
    spawn stand-in workers must use this too, or killing them interrupts the runner.
    """
    return _group_kwargs(windows=os.name == "nt")


#: Two of Windows' process creation flags, by value. ``subprocess`` has these names on
#: Windows only, and what a start passes there is checked by tests on every system.
_CREATE_NEW_PROCESS_GROUP = 0x00000200
_CREATE_NO_WINDOW = 0x08000000


def _group_kwargs(*, windows: bool, no_window: bool = False) -> dict:
    """:func:`new_process_group_kwargs` for a system named by the caller.

    Args:
        windows: Whether the kwargs are Windows' (``creationflags``) or POSIX's.
        no_window: On Windows, also ``CREATE_NO_WINDOW``. A process that has no console
            (the job queue's scheduler) and starts a console program gets a console
            window for it, on the user's screen, unless the start says otherwise.
    """
    if not windows:
        return {"start_new_session": True}
    flags = _CREATE_NEW_PROCESS_GROUP
    if no_window:
        flags |= _CREATE_NO_WINDOW
    return {"creationflags": flags}


#: Every mutation of the lists of processes this module keeps (``_SPAWNED_SCHEDULERS``,
#: ``_STARTED_WORKERS``) happens under this lock: more than one thread of a process starts
#: them.
_SPAWNED_LOCK = threading.Lock()


#: The two variables of a grant of GPUs, which ``core/gpus.py`` builds and reads
#: (``DESIGN_PLAN.md`` §6 *How a piece gets its GPUs*). The first marks a process the job
#: queue gave GPUs to. With it set, the second is that process's grant; without it, a
#: choice the user made for their own reasons.
_GIVEN_GPUS_ENV = "DETAIL_GPUS"
_VISIBLE_GPUS_ENV = "CUDA_VISIBLE_DEVICES"

#: What a process of a run is told through its environment. None of them is ever
#: inherited: :func:`start_detached` sets each again from its own arguments, or the caller
#: names it in ``env``, so nothing stale reaches the process it starts (one run's copy,
#: libraries record, GPUs or place in the job queue handed to another run). The last five
#: are the job queue's: the GPUs a process was given, and where it reports what it did.
RUN_ENV_VARIABLES = (
    codefiles.COPY_ENV,
    EXPERIMENT_DIR_ENV,
    rundir.LIBRARIES_FILE_ENV,
    RUNNER_MODULES_ENV,
    _GIVEN_GPUS_ENV,
    queue_store.QUEUE_DIR_ENV,
    queue_store.QUEUE_ENTRY_ENV,
    queue_store.QUEUE_STEP_ENV,
    queue_store.QUEUE_PIECE_ENV,
)

#: The ``kind`` of the one process that belongs to no run: the job queue's scheduler.
SCHEDULER_KIND = "scheduler"
#: The module a scheduler runs, and the name of its log in its queue folder.
SCHEDULER_MODULE = "detail.executor.scheduler"
SCHEDULER_LOG_FILENAME = queue_store.SCHEDULER_LOG_FILENAME

#: The launcher that starts a scheduler as its own root where a process group is not
#: enough for that (:func:`_needs_launcher`).
_LAUNCHER_MODULE = "detail.executor.detach"
#: How long the launcher may take to start the scheduler and print its pid. It imports
#: two small modules and starts one process, so this is a hang detector, not a budget.
_LAUNCHER_WAIT_S = 30.0


def inheritable_env(env: Mapping[str, str]) -> dict[str, str]:
    """What a process started from ``env`` may inherit of it: every variable but those
    of :data:`RUN_ENV_VARIABLES`, and but a grant of GPUs.

    ``CUDA_VISIBLE_DEVICES`` is removed when ``DETAIL_GPUS`` is set in ``env``: it is
    then the grant of the process ``env`` belongs to, and a process that needs no GPU,
    started by one that was given some, must not see them. Without ``DETAIL_GPUS`` it
    is the user's own choice, and is passed on.
    """
    removed = set(RUN_ENV_VARIABLES)
    if env.get(_GIVEN_GPUS_ENV):
        removed.add(_VISIBLE_GPUS_ENV)
    return {name: value for name, value in env.items() if name not in removed}


#: What says a variable holds a secret, wherever it stands in the upper-cased name:
#: ``PGPASSWORD``, ``MYAPIKEY``, ``GPG_PASSPHRASE``, ``GOOGLE_APPLICATION_CREDENTIALS``.
SECRET_NAME_SUBSTRINGS = (
    "PASSWORD",
    "PASSWD",
    "PASSPHRASE",
    "SECRET",
    "CREDENTIAL",
    "APIKEY",
    "API_KEY",
)
#: What says so only as a whole part of the upper-cased name, split on ``_``:
#: ``HF_TOKEN``, ``SSH_PRIVATE_KEY`` and ``MYSQL_PWD``, and neither
#: ``TOKENIZERS_PARALLELISM`` nor ``MONKEY_PATH`` nor ``KEYBOARD_LAYOUT``.
SECRET_NAME_PARTS = frozenset({"TOKEN", "KEY", "PWD", "PAT"})
#: The names that hold no secret though the rule above would say so: the shell's
#: working folder, and the one before it.
SHELL_FOLDER_NAMES = frozenset({"PWD", "OLDPWD"})


def _names_a_secret(name: str) -> bool:
    upper = name.upper()
    if upper in SHELL_FOLDER_NAMES:
        return False
    if any(word in upper for word in SECRET_NAME_SUBSTRINGS):
        return True
    return not SECRET_NAME_PARTS.isdisjoint(upper.split("_"))


def without_secrets(env: Mapping[str, str]) -> dict[str, str]:
    """``env`` less every variable whose name says it holds a secret: the upper-cased
    name contains one of :data:`SECRET_NAME_SUBSTRINGS`, or one of its parts, split on
    ``_``, is one of :data:`SECRET_NAME_PARTS`. ``PWD`` and ``OLDPWD`` themselves are
    kept (:data:`SHELL_FOLDER_NAMES`).

    What the job queue keeps of a launch's environment (§6 *The environment of a run's
    processes*), so that a token is never written to disk. A run needs none: only the
    install of a model and its readiness check read one, and a run never uses the
    network. The rule goes by the name alone. A secret under an ordinary name is kept,
    a variable that only names a file of secrets is dropped
    (``GOOGLE_APPLICATION_CREDENTIALS``), and a custom runner that reads an API key
    from its environment does not get it.
    """
    return {name: value for name, value in env.items() if not _names_a_secret(name)}


def _check_kind(
    kind: str | None,
    experiment_dir: Path | str | None,
    runner_modules: Sequence[str],
    env: Mapping[str, str] | None,
) -> None:
    """Refuse arguments that do not fit the kind of process they start.

    Raises:
        ValueError: an unknown ``kind``; a run's process with no experiment; a scheduler
            given an experiment, runner modules, or a run's variable in ``env``.
    """
    if kind is None:
        if experiment_dir is None:
            raise ValueError(
                "a run's process works in an experiment: experiment_dir is None"
            )
        return
    if kind != SCHEDULER_KIND:
        raise ValueError(
            f"unknown kind {kind!r}: it is None for a run's process, or "
            f"{SCHEDULER_KIND!r}"
        )
    if experiment_dir is not None:
        raise ValueError("a scheduler belongs to no run: experiment_dir must be None")
    if list(runner_modules):
        raise ValueError("a scheduler belongs to no run: runner_modules must be empty")
    of_a_run = sorted(
        name
        for name in env or {}
        if name in RUN_ENV_VARIABLES or name == _VISIBLE_GPUS_ENV
    )
    if of_a_run:
        raise ValueError(
            f"a scheduler belongs to no run: env may not name {', '.join(of_a_run)}"
        )


#: How every process of a run writes its stdout and stderr, which are its log. Without it
#: Python takes the encoding from the locale: cp1252 on Windows, where one character it
#: lacks, printed by a backend or by Detail, ended the job with a ``UnicodeEncodeError``
#: (the class of ``detail/console.py``). In the environment, not in each ``main``, so the
#: processes a worker starts itself write the same log the same way.
_LOG_ENCODING = "utf-8:backslashreplace"


def copy_process_env(
    code: CodeCopy,
    *,
    experiment_dir: Path | str | None,
    runner_modules: Sequence[str],
    env: Mapping[str, str] | None = None,
    kind: str | None = None,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """The environment of a Detail process started from ``code``.

    Built in this order, a later step winning: a copy of ``os.environ``, or of
    ``base_env`` when one is given; every variable of :data:`RUN_ENV_VARIABLES` removed,
    and a grant of GPUs with them (:func:`inheritable_env`); ``env``, the caller's own
    variables for this process; then the copy first on ``PYTHONPATH``
    (``child_python.module_env``), ``DETAIL_CODE_COPY``, ``DETAIL_EXPERIMENT_DIR``,
    ``DETAIL_RUNNER_MODULES`` and ``PYTHONIOENCODING``. The experiment and the modules
    are always set for a run's process, an empty ``runner_modules`` to the empty string,
    and never for a scheduler; the last makes every log UTF-8, a scheduler's too.

    Args:
        kind: ``None`` for a run's process; :data:`SCHEDULER_KIND` for the job queue's
            scheduler, which belongs to no run.
        base_env: The environment to start from in place of this process's own. The
            scheduler passes the one the run's launcher had (§6 *The environment of a
            run's processes*).

    Raises:
        ValueError: the arguments do not fit ``kind`` (:func:`_check_kind`).
    """
    _check_kind(kind, experiment_dir, runner_modules, env)
    inherited = inheritable_env(os.environ if base_env is None else base_env)
    child_env = child_python.module_env({**inherited, **(env or {})}, root=code.root)
    child_env[codefiles.COPY_ENV] = str(code.root)
    if kind is None:
        child_env[EXPERIMENT_DIR_ENV] = str(experiment_dir)
        child_env[RUNNER_MODULES_ENV] = ",".join(runner_modules)
    child_env["PYTHONIOENCODING"] = _LOG_ENCODING
    return child_env


def _needs_launcher() -> bool:
    """Whether a process is its own root here only when a launcher that has ended
    started it. True on Windows, where ``taskkill /T`` ends every process a killed one
    started, whatever its process group. Read through a name of this module's own, so a
    test can take the launcher's path on any system."""
    return os.name == "nt"


#: The pid of what a launcher started, by the launcher's ``Popen``
#: (:func:`start_detached` for a scheduler, where :func:`_needs_launcher`). Weak: it is
#: read once, by :func:`start_scheduler`, while it still has the ``Popen``.
_LAUNCHED: "weakref.WeakKeyDictionary[subprocess.Popen, int]" = (
    weakref.WeakKeyDictionary()
)


def start_detached(
    module: str,
    args: Sequence[str],
    *,
    code: CodeCopy,
    experiment_dir: Path | str | None,
    runner_modules: Sequence[str],
    log_path: Path | str,
    env: Mapping[str, str] | None = None,
    kind: str | None = None,
    base_env: Mapping[str, str] | None = None,
) -> subprocess.Popen:
    """Start a detached Detail process, one that outlives its launcher, and return it.

    The one way a coordinator, a worker or the job queue's scheduler starts (§6), so
    every one of them starts from a copy of the code, and a run's process is told its
    experiment and keeps the experiment lock fresh by itself. It is not told whether a
    run's process is a worker or a coordinator: each names its own kind to the lock.

    Args:
        module: The module to run, e.g. ``detail.executor.worker``.
        args: Its arguments.
        code: The run's copy of Detail's code (``code_copies.for_launch``). The process
            runs the copy's interpreter with the copy first on its import path. It has no
            default: a launch path that takes no copy cannot start anything.
        experiment_dir: The experiment the process works in; passed as
            ``DETAIL_EXPERIMENT_DIR``. ``None`` for a scheduler, and only for one.
        runner_modules: What it must import to find its runner; passed as
            ``DETAIL_RUNNER_MODULES``, empty for none, so a value the launcher inherited
            never reaches the child.
        log_path: Where its stdout and stderr are appended.
        env: The caller's own variables for this process.
        kind: ``None`` for a run's process. :data:`SCHEDULER_KIND` for the scheduler, a
            process of no run: it gets no experiment and no runner modules, and it is
            started as its own root, so that no cancel of a run reaches it.
        base_env: The environment the process's own is built from, in place of this
            process's.

    The environment is :func:`copy_process_env`'s. Right after the process starts, the
    in-use file that keeps the copy while it runs is written
    (``code_copies.record_in_use``; nothing for a process that has already exited). If
    that write fails, the process is stopped and reaped before the error leaves this
    call: it raises only with nothing left running. The
    ``Popen`` is registered with ``_own_child``; the caller keeps it, so a running child is
    never garbage-collected with a warning. No working folder is set: no process of a run
    is started inside a copy, which Windows could then not remove.

    **A scheduler on Windows is started by a launcher** (``detail.executor.detach``),
    which starts it, prints its pid and ends. The ``Popen`` returned is then the
    launcher's, already ended, and the in-use file is the scheduler's:
    :func:`start_scheduler` is the call that returns a scheduler's pid on every system.

    **A process the scheduler starts gets no console window on Windows.** This function
    knows it is the scheduler asking from this process's own kind
    (``experiment_lock.set_process_kind``), so no caller passes a flag.

    Raises:
        ValueError: the arguments do not fit ``kind``; nothing is started.
        OSError: the process could not be started; or the launcher ended without
            naming the process it started.
    """
    log_path = Path(log_path)
    child_env = copy_process_env(
        code,
        experiment_dir=experiment_dir,
        runner_modules=runner_modules,
        env=env,
        kind=kind,
        base_env=base_env,
    )
    through_launcher = kind == SCHEDULER_KIND and _needs_launcher()
    # What the Python is told to run: the module, or the launcher told to start it.
    run = (_LAUNCHER_MODULE, module) if through_launcher else (module,)
    command = child_python.module_command(*run, *args, python=code.python)
    # Own process group so cancel can reap the child and its multiprocessing children;
    # stdout+stderr to the log so the backend's own output survives the launching console.
    # A launcher's stdout is the one exception: it is how it names what it started.
    with rundir.open_log(log_path.parent, log_path.name) as log:
        proc = subprocess.Popen(
            command,
            env=child_env,
            # Never this process's own input: on Windows a child that inherits a pipe
            # this process is waiting to read does not start until that read returns.
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE if through_launcher else log,
            stderr=log if through_launcher else subprocess.STDOUT,
            **_group_kwargs(
                windows=os.name == "nt",
                # The launcher too: an app started without a console would show one.
                no_window=through_launcher
                or experiment_lock.process_kind() == SCHEDULER_KIND,
            ),
        )
    _own_child(proc)
    started = proc.pid
    try:
        if through_launcher:
            started = _launched_pid(proc, module, log_path)
        code_copies.record_in_use(code, started)
    except BaseException:
        # The process is running and no handle to it has left this call, so nothing
        # else could ever stop it: a launch would record "failed to launch" over a
        # live coordinator, and a worker would run with no pid recorded (#260).
        _stop_unreturned(proc)
        if started != proc.pid:
            # What a launcher started is no part of the launcher's tree, by design.
            _stop_launched(started, log_path.parent)
        raise
    if through_launcher:
        _LAUNCHED[proc] = started
    return proc


def _stop_launched(pid: int, folder: Path) -> None:
    """Stop the scheduler of ``folder`` that a launcher started as ``pid``, for a start
    that failed after it.

    Asked first whose process it is (:func:`_may_stop`), as everywhere a process is
    stopped by its number: the scheduler is no child of this process, so nothing here
    keeps its number, and one that ended by itself may have given it to another program.
    One that is left running so is no harm: a scheduler with nothing to do ends."""
    with processes.held(pid):
        if _alive(pid) and _may_stop(pid, folder):
            _kill_tree(pid, force=True)


def _launched_pid(launcher: subprocess.Popen, module: str, log_path: Path) -> int:
    """The pid of the process ``launcher`` started to run ``module``: the one line it
    prints before it ends. Waits for the launcher to end.

    Raises:
        OSError: the launcher did not end in time, or printed no pid. ``log_path``
            holds what it said: its error output goes there.
    """
    try:
        printed, _ = launcher.communicate(timeout=_LAUNCHER_WAIT_S)
    except subprocess.TimeoutExpired:
        raise OSError(
            f"Detail's launcher did not start {module} within {_LAUNCHER_WAIT_S:g} "
            f"seconds. See {log_path} for why."
        ) from None
    named = printed.decode("ascii", errors="replace").strip()
    # A pid it printed is a process it started, whatever happened to it afterwards.
    if not named.isdigit():
        raise OSError(
            f"Detail's launcher could not start {module}: it ended with status "
            f"{launcher.returncode} and named no process. See {log_path} for why."
        )
    return int(named)


#: Every scheduler this process started as its own child that may still run, kept so a
#: running one is never garbage-collected with a warning. Pruned at the next start,
#: under ``_SPAWNED_LOCK``.
_SPAWNED_SCHEDULERS: list[subprocess.Popen] = []


def start_scheduler(queue_dir: Path | str, *, code: CodeCopy) -> int:
    """Start the scheduler of the queue folder ``queue_dir`` from ``code``, and return
    its pid (``DESIGN_PLAN.md`` §6 *The scheduler process*).

    The one call that starts a scheduler. Its command is ``[code.python, "-P", "-m",
    "detail.executor.scheduler", <queue_dir>]``, its output goes to ``scheduler.log`` in
    the folder, and it is a process of no run (:data:`SCHEDULER_KIND`): its own root on
    every system, with no experiment, no runner modules and nothing of the run whose
    process starts it.

    Returns:
        The scheduler's pid. Where a launcher started it (Windows), that is the pid the
        launcher printed: the scheduler is then no child of this process.

    Raises:
        OSError: the scheduler could not be started.
    """
    queue_dir = Path(queue_dir)
    proc = start_detached(
        SCHEDULER_MODULE,
        [str(queue_dir)],
        code=code,
        experiment_dir=None,
        runner_modules=(),
        log_path=queue_dir / SCHEDULER_LOG_FILENAME,
        kind=SCHEDULER_KIND,
    )
    launched = _LAUNCHED.pop(proc, None)
    if launched is not None:
        return launched  # the launcher has ended and was reaped; nothing to keep
    with _SPAWNED_LOCK:
        _SPAWNED_SCHEDULERS[:] = [p for p in _SPAWNED_SCHEDULERS if p.poll() is None]
        _SPAWNED_SCHEDULERS.append(proc)
    return proc.pid


def _stop_unreturned(proc: subprocess.Popen) -> None:
    """Stop a process this module started and has not yet handed to its caller, with
    everything it started, and reap it. For the step that fails after the start: the
    caller's error is the one to report, and the process must not outlive it."""
    _kill_tree(proc.pid, force=True)
    try:
        proc.wait(timeout=_REAP_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        pass  # unreapable; the caller's error is the one to report
    if proc.stdout is not None:
        proc.stdout.close()  # a launcher's pipe, when its wait was cut short


def coordinator_alive(run_dir: Path | str, pid: int | None) -> bool:
    """True if the run's recorded coordinator pid is a live process still running
    our coordinator (PID-reuse guarded via the run-dir path in its command line) —
    the **authoritative** liveness check for reconcile. It shells out to ``ps`` on
    POSIX, so hot poll loops should trigger on the cheap :func:`pid_alive` and
    only fall back to this to confirm a *dead*-looking coordinator."""
    return pid is not None and _alive(pid) and _is_our_worker(pid, Path(run_dir))


def live_process_pid(run_dir: Path | str) -> int | None:
    """The pid of a worker still *working* in this run dir, or ``None``.

    **A re-submit path must ask the process, not just the record.** A worker force-killed
    mid-flight never writes a terminal status, so the *owning* record (``model.yaml``) can
    say ``failed`` while that worker is alive and still holding the GPU. Re-submitting then
    stacks a second process on the same weights and the same device behind the first —
    #280's resume hung with the killed run's worker still resident, because `taskkill /T`
    on the *trainer* kills the subtree below it and leaves the worker above.

    The **envelope's own status**, not the bare pid, is what separates "still working" from
    "on its way out": a process that has recorded its outcome is finished even if its
    interpreter has not exited yet. Checking liveness alone races every normal shutdown —
    a run's pid is routinely still alive for a moment after it reports done — which turns a
    legitimate retry into a spurious refusal under load.

    Only meaningful for a **worker** run dir, the one shape that keeps its own job.json.
    A coordinator-backed run has none: there, an active record plus ``_reconcile_run``
    (which consults ``coordinator_alive``) already refuses a re-submit over a live
    coordinator, and that is the asymmetry this closes — ``resume_training`` is the
    re-submit path with no reconcile behind it.
    """
    run_dir = Path(run_dir)
    # A read, not an `is_file()` check: on a WSL drvfs mount job.json is missing for a
    # moment each time the worker replaces it (#257), and only the read retries that.
    try:
        status = rundir.read_status(run_dir)
    except FileNotFoundError:
        return None
    if status in _TERMINAL:
        return None  # it reported its outcome; a lingering interpreter is not work
    return rundir.read_pid(run_dir) if worker_alive(run_dir) else None


def pid_alive(pid: int | None) -> bool:
    """Cheap ``_alive`` liveness — no PID-reuse guard, no subprocess. For
    the reattach poll's hot path (a live coordinator writes a terminal status on
    normal completion, so the reuse guard only matters once it looks gone)."""
    return pid is not None and _alive(pid)


def kill_coordinator(run_dir: Path | str, pid: int | None) -> None:
    """Forcefully kill a run's coordinator process group (so it can't launch the next
    recording after a cancel). Force so ``taskkill`` gets ``/F`` on Windows — a graceful
    close a detached console process ignores; the coordinator has no cleanup that must
    run (``cancel_run`` writes the terminal status). No-op if gone or not ours.

    Returns once it is gone, so what the caller reads next is written by nobody.

    Raises:
        StillRunningError: it could not be stopped, or not told from another program's.
    """
    if pid is not None:
        run_dir = Path(run_dir)
        _stop_and_wait(pid, lambda: _may_stop(pid, run_dir), run_dir, forces=(True,))


#: How long a process is given to go after each way of stopping it: asked, then forced.
_STOP_WAIT_S = {False: 2.0, True: 10.0}
#: How long a worker that has written how it ended is given to leave by itself. From when
#: that is seen, not what is left of the cancel's own wait: a worker that stopped at the
#: end of that wait had a tenth of a second left, and was killed on its way out.
_LEAVE_WAIT_S = 5.0


def _still_there(pid: int) -> bool:
    """Whether a process with that number is running. One that has ended and was not
    collected by its parent yet is not, though its number still answers: a worker's parent
    is the queue's scheduler, which collects it at its next tick."""
    return _alive(pid) and processes.process_start(pid) is not None


def _wait_until_gone(pid: int, started: float | None, timeout_s: float) -> None:
    """Wait for the process that has ``pid`` and started at ``started`` to be gone, at
    most ``timeout_s``.

    By its start, not by its command line: a process that is going has none any more, and
    still reads as alive to everyone who asks, the experiment's lock included."""
    deadline = time.monotonic() + timeout_s
    while _still_there(pid) and time.monotonic() < deadline:
        now = processes.process_start(pid)
        told = not (processes.start_unknown(now) or processes.start_unknown(started))
        if told and now != started:
            return  # another process has the number now
        time.sleep(0.05)


#: Whether a process of Detail's can be asked to end. Not on Windows: ``taskkill``
#: without ``/F`` asks a program's window, a worker has none, and the answer is always
#: "can only be terminated forcefully". A name of this module's own, so a test can take
#: either system's way.
_CAN_ASK_TO_END = os.name != "nt"


def _ways_to_stop(run_dir: Path) -> tuple[bool, ...]:
    """How a cancel stops the worker of ``run_dir``, for :func:`_stop_and_wait`: asked
    and then forced, or forced at once where asking does nothing and the job still runs.

    A worker that has written its outcome is on its way out, with its activity log and
    its report to the queue still to write, so it keeps the first wait on every system.
    """
    if _CAN_ASK_TO_END or _status_or_none(run_dir) in _TERMINAL:
        return (False, True)
    return (True,)


def _stop_and_wait(
    pid: int, ours: Callable[[], bool], run_dir: Path, *, forces: Sequence[bool]
) -> None:
    """Stop process ``pid`` of ``run_dir`` with everything it started, and wait until it
    is gone.

    **``ours`` is asked again right before each stop**, with the pid kept from being
    given to another process meanwhile (``processes.held``). Asked once at the start of
    a cancel, the answer was up to five seconds old when it was acted on.

    Raises:
        StillRunningError: the process is still there, or it is there and could not be
            told from another program's, and was left alone.
    """
    for force in forces:
        with processes.held(pid):
            if not (_still_there(pid) and ours()):
                break
            started = processes.process_start(pid)
            if force or _CAN_ASK_TO_END:
                _kill_tree(pid, force=force)
        _wait_until_gone(pid, started, _STOP_WAIT_S[force])
    if not _still_there(pid):
        return
    if ours():
        raise StillRunningError(
            f"Process {pid} of {run_dir.name} could not be stopped and still runs. "
            "Nothing was recorded as cancelled. Try again, or end the process yourself."
        )
    if _runs_in(pid, run_dir) is None:
        raise StillRunningError(
            f"Detail could not tell whether process {pid} is the one of {run_dir.name}, "
            "so it was left running. Nothing was recorded as cancelled. Try again."
        )


def request_stop(run_dir: Path | str) -> None:
    """Ask a run to stop at its next safe point, and **never kill it**.

    The difference from :func:`cancel_run_dir` is the whole point, and it is not a tuning
    parameter. Cancel is graceful-then-force: it gives a loop-based runner three seconds and then
    SIGTERMs the process group, because a blocking backend ignores the flag and a user pressing
    Cancel wants it to stop.

    **That kill is what makes "stop and keep" impossible.** Training only sees the flag at an
    epoch boundary (`trainers/ultralytics_yolo.py` sets `trainer.stop`), and an epoch on real data
    is minutes, not three seconds — so the worker is killed mid-epoch and
    `pipeline/training.py`'s post-loop block never runs. That block is what writes
    ``weights.best``, ``metrics``, ``model_family`` and ``classes`` into the record. Ultralytics
    has usually written ``best.pt`` to disk by then, and **nothing points at it**, so the model is
    not usable in the app. The weights survive; the model does not.

    So this sets the flag and returns. The run stops when it reaches a point where stopping is
    safe, runs its own completion path, and records what it produced. A caller that wants it gone
    *now* — and accepts losing the record — still has `cancel_run_dir`.

    A trainer that never reaches a safe point never stops, which is the honest cost: Cancel is
    the escape hatch, and it is the one that says it will stop the worker.

    **Its own marker, not Cancel's.** Both stop the runner, and the worker has to know which was
    asked: a stop is a finish the user chose, so the run ends ``complete``; only a cancel ends it
    ``partial``. It shared Cancel's flag until #486 — every stopped model then read as
    interrupted, and was offered Resume on a checkpoint Ultralytics had already finalized.
    """
    rundir.request_stop(Path(run_dir))


def cancel_run_dir(
    run_dir: Path | str, grace_s: float = 3.0, *, pid: int | None = None
) -> None:
    """Cancel a run by its directory alone — no live handle needed, so it works
    from a fresh process after the GUI restarted (the orphan case).

    Graceful-then-force: request the cooperative cancel flag and give a
    loop-based runner ``grace_s`` to stop and write its own terminal status;
    if it's still alive (a blocking training call ignores the flag), kill the
    worker's process group (SIGTERM, then SIGKILL; on Windows ``taskkill /F`` at once,
    :func:`_ways_to_stop`). Writes ``cancelled`` only if
    the worker didn't already land a terminal status (preserves a clean partial).

    **A final status does not end the wait; only the worker's exit does.** A worker that
    has written how it ended still has things to write, and lets go of the experiment
    last. It has :data:`_LEAVE_WAIT_S` for that, and is stopped after it.

    ``pid`` is for the process that spawned the worker (:meth:`LocalExecutor.cancel`), which
    knows it without reading the envelope. Then a worker whose ``job.json`` cannot be read is
    still stopped, where the envelope's pid would raise before killing anything (#260), and
    there is no reuse to guard against: the pid of a child this process has not reaped cannot
    be recycled, and once it is reaped :func:`_alive` says so. The envelope still gets
    ``cancelled`` if it can be read.

    **The queue is told first**, right after the cancel marker is written
    (``DESIGN_PLAN.md`` §6 *Every cancel tells the queue first*): when ``run_dir`` is the run directory of a single job the queue lists, a
    ``cancel`` is sent for its entry before anything else, so a job cancelled while it
    waits is never started afterwards. A waiting job has no worker, so it is marked
    ``cancelled`` at once. A scheduler that does not answer does not stop the cancel:
    the marker is written all the same, and a worker started later finds it and runs
    nothing. The folder of one recording's job is no entry's run directory, so nothing
    is sent for it: the cancel of its run tells the queue.

    A job a restart cut off, and that still says ``running``, ends ``cancelled`` with
    :data:`CUT_OFF_THEN_CANCELLED`.

    **Nothing on the way to the worker may stop the cancel from reaching it**: not a
    queue that cannot be read or written, nor a marker that cannot be written (a full
    disk, which the job may be what is filling), nor a ``job.json`` that cannot be read.
    And ``cancelled`` is written only once the worker is gone.

    Raises:
        StillRunningError: the worker could not be stopped, or not told from another
            program's. Nothing is recorded as cancelled.
        OSError, StoredFormatError: the worker is stopped, and ``job.json`` could not be
            read or written to say so.
    """
    run_dir = Path(run_dir)
    entry = _entry_of(run_dir)
    said = CANCELLED_BY_USER
    with contextlib.suppress(OSError):
        # Before the queue drops the job: one that no queue lists and that has no marker
        # reads as never started, and whoever follows it fails it. The status written
        # below says the same to a worker that starts later.
        rundir.request_cancel(run_dir)
    if entry is not None:
        if queue_store.cut_off_pieces(entry):
            said = CUT_OFF_THEN_CANCELLED
        # Refused or not, the job is stopped: the marker above is what keeps a worker
        # the queue starts later from running it.
        with contextlib.suppress(QueueRefusedError):
            queue_store.tell_cancel(entry["id"])
    unreadable = None
    if pid is not None:
        pids, ours = [pid], lambda _pid: True
    else:
        # A recorded pid may be another program's by now (:func:`_may_stop`).
        ours = functools.partial(_may_stop, run_dir=run_dir)
        try:
            recorded = rundir.read_pid(run_dir)
            pids = [] if recorded is None else [recorded]
        except FileNotFoundError:
            raise
        except (OSError, StoredFormatError) as error:
            unreadable = error
            pids = _processes_of(run_dir)
    deadline = time.monotonic() + max(grace_s, 0.0)
    for each in pids:
        started = processes.process_start(each) if ours(each) else None
        while (
            time.monotonic() < deadline
            and _alive(each)
            and _status_or_none(run_dir) not in _TERMINAL
            and ours(each)
        ):
            time.sleep(0.1)
        if started is not None and _status_or_none(run_dir) in _TERMINAL:
            _wait_until_gone(each, started, _LEAVE_WAIT_S)
        _stop_and_wait(
            each,
            functools.partial(ours, each),
            run_dir,
            forces=_ways_to_stop(run_dir),
        )
    if unreadable is not None:
        raise unreadable
    status = _status_or_none(run_dir)
    if status is not None and status not in _TERMINAL:
        rundir.set_status(run_dir, JobStatus.CANCELLED, error=said)


def _processes_of(run_dir: Path) -> list[int]:
    """Every live process of ``run_dir``, looked for among all of this computer's: for a
    run whose recorded pid cannot be read."""
    import psutil

    return [
        pid for pid in psutil.pids() if pid != os.getpid() and _may_stop(pid, run_dir)
    ]


def _status_or_none(run_dir: Path) -> JobStatus | None:
    """The envelope's status, or ``None`` when it cannot be read: a cancel stops the worker
    whatever its envelope says, so an unreadable one must not stop the cancel first."""
    try:
        return rundir.read_status(run_dir)
    except (OSError, ValueError, KeyError):
        return None


#: What a cancel writes for a job.
CANCELLED_BY_USER = "cancelled by user"
#: What a cancel writes for a job that a restart cut off and that still said ``running``
#: (``DESIGN_PLAN.md`` §6 *Managing the queue*, Cancel run).
CUT_OFF_THEN_CANCELLED = "cut off by a restart, then cancelled"


def _entry_of(run_dir: Path) -> dict | None:
    """The queue's unfinished entry of the single job in ``run_dir``
    (``queue_store.entry_of_run_dir``), or ``None``: also when the queue cannot be read
    or its folder cannot be named, since neither may stop a cancel."""
    try:
        return queue_store.entry_of_run_dir(run_dir)
    except (OSError, StoredFormatError, experiment_lock.ComputerIdError):
        return None


def _queue_lists(run_dir: Path) -> bool:
    """Whether the queue lists the single job in ``run_dir`` as unfinished: it is then
    the queue's to settle, and no backstop fails it. A queue file that cannot be read
    counts as listing it, since it cannot be told. So does a job that waits in another
    account's queue on this computer (:func:`another_accounts`): it is that account's
    to settle."""
    try:
        listed = queue_store.entry_of_run_dir(run_dir) is not None
    except queue_store.CANNOT_READ:
        return True
    except experiment_lock.ComputerIdError:
        return False  # no queue folder can be named, so no queue lists it
    return listed or waits_by_its_reference(run_dir) or another_accounts(run_dir)


def waits_by_its_reference(run_dir: Path | str) -> bool:
    """Whether this queue lists the entry the run in ``run_dir`` says it was added as
    (:func:`added_as`), whatever folder the entry names.

    An entry is looked for by its experiment's folder, and one folder can have two names
    that resolving links does not join: another letter case on macOS, a share mounted at
    two places. Looked for by the folder alone, a healthy waiting run was failed as ``not
    in the queue`` when its experiment was opened by the other name.

    Raises:
        StoredFormatError, OSError: ``queue.json`` cannot be read.
    """
    entry_id = added_as(run_dir)
    if entry_id is None:
        return False
    queued, waiting = queue_store.listed_entries()
    return any(entry.get("id") == entry_id for entry in queued + waiting)


def _another_accounts_reference(run_dir: Path | str) -> dict | None:
    """The libraries reference of the run in ``run_dir`` when the run is another
    account's (:func:`another_accounts`), else ``None``. The one copy of the rule."""
    try:
        reference = run_facts.read_libraries(
            Path(run_dir) / run_facts.LIBRARIES_FILENAME
        )
    except (OSError, StoredFormatError):
        return None
    if reference is None:
        return None
    computer, queue = reference.get("computer_id"), reference.get("queue")
    if not isinstance(computer, str) or not isinstance(queue, str) or not queue:
        return None  # written before a reference said where its run waits
    try:
        if computer != experiment_lock.computer_id():
            return None  # another computer's queue: nothing here waits for it
        own = queue_store.queue_id(create=False)
    except experiment_lock.ComputerIdError:
        return None  # no queue can be named here, so none can be told from another
    except (OSError, StoredFormatError):
        # This account's own id cannot be read, so the two cannot be compared. A run
        # that may be another account's is left to that account.
        return dict(reference)
    return None if queue == own else dict(reference)


def another_accounts(run_dir: Path | str) -> bool:
    """Whether the run in ``run_dir`` waits in another account's queue on this
    computer (``DESIGN_PLAN.md`` §6 *Two accounts on one computer*).

    There is one queue per user account, and an account can ask only its own. A launch
    writes which queue its run waits in into the run's libraries reference
    (``queue_store.where_it_waits``). **True when that reference names this computer
    and a queue that is not this process's.** Such a run is the other account's to
    settle: no reconciler and no handle fails it, however long ago it was written, and
    what it reads is not deleted (:func:`another_accounts_reads`).

    False for a run folder with no reference, for a reference that cannot be read, for
    one with none of the members (written before a reference said where its run waits:
    this account's own, as before), and for one that names another computer: after a
    take-over the old computer's waiting runs are failed here as ``not in the queue``,
    as before.

    It asks nothing about the run's status. A caller asks it of a run that has not
    ended; the reference of a run that ended still names the queue it ran in.

    Args:
        run_dir: The folder of the run's record: ``runs/<id>``, ``distill/<id>``, or a
            single job's run directory.
    """
    return _another_accounts_reference(run_dir) is not None


def another_accounts_reads(run_dir: Path | str) -> dict | None:
    """What the run in ``run_dir`` will read, when it waits in another account's queue
    on this computer: the ``reads`` of its libraries reference. ``None`` when the run
    is not another account's (:func:`another_accounts`).

    A delete counts it as it counts an entry of its own queue (``DESIGN_PLAN.md`` §6
    *What waits is protected from deletion*).

    Returns:
        ``{"inputs": [...], "recordings": [...]}``: the step's ``inputs`` as the run's
        entry holds them, and the recordings its pieces are on. Either is empty when
        the reference does not hold it as a list.
    """
    reference = _another_accounts_reference(run_dir)
    if reference is None:
        return None
    reads = reference.get("reads")
    reads = reads if isinstance(reads, Mapping) else {}
    inputs, recordings = reads.get("inputs"), reads.get("recordings")
    return {
        "inputs": [
            dict(read)
            for read in (inputs if isinstance(inputs, list) else [])
            if isinstance(read, Mapping)
        ],
        "recordings": [
            each
            for each in (recordings if isinstance(recordings, list) else [])
            if isinstance(each, str)
        ],
    }


#: What a ``pending`` run is failed with when no queue lists it, its process never ran,
#: and the queue kept no reason for it (``DESIGN_PLAN.md`` §6 *Reconcile on open and
#: the attach backstops*).
NOT_IN_THE_QUEUE = "not in the queue"


def added_as(run_dir: Path | str) -> str | None:
    """The id of the queue entry the run in ``run_dir`` was last added as: the
    ``entry`` of its libraries reference, which every launch writes just before its
    ``add``. ``None`` when the folder has no reference, or one that cannot be read or
    names no entry."""
    try:
        reference = run_facts.read_libraries(
            Path(run_dir) / run_facts.LIBRARIES_FILENAME
        )
    except (OSError, StoredFormatError):
        return None
    entry_id = None if reference is None else reference.get("entry")
    return entry_id if isinstance(entry_id, str) and entry_id else None


def launched_as(run_dir: Path | str, entry_id: str) -> bool | None:
    """Whether the run in ``run_dir`` is still the one that was added as ``entry_id``:
    what tells the launch of an entry from a newer one of the same run, or of a new run
    that was given the same id.

    Returns:
        ``False`` when the folder is gone, or its libraries reference is missing or names
        another entry. ``None`` when the reference is there and cannot be read.
    """
    path = Path(run_dir) / run_facts.LIBRARIES_FILENAME
    try:
        reference = run_facts.read_libraries(path)
    except FileNotFoundError:
        return False
    except (OSError, StoredFormatError):
        return None
    return reference is not None and reference.get("entry") == entry_id


def not_started_reason(
    experiment_dir: Path | str, step_kind: str, run_id: str, entry_id: str | None
) -> str | None:
    """Why the queue could not start the process of a run, as the scheduler kept it
    (``queue_store.not_started``; ``DESIGN_PLAN.md`` §6 *What it starts*).

    **The row counts only when it is the row of ``entry_id``**, the entry the run was
    last added as (:func:`added_as`), or, for a coordinator, its own. A run that was
    queued again has a new entry, and the row of an earlier attempt says nothing
    about it.

    Args:
        experiment_dir: The run's experiment.
        step_kind: The kind of the run's step in ``queue.json``: ``processing``,
            ``analysis``, ``dataset``, ``model``, ``export`` or ``distill``.
        run_id: The run record's id.
        entry_id: The entry whose row counts. ``None`` gives ``None``.

    Returns:
        The reason, or ``None``: the queue kept none for that entry, or it cannot be
        told (the queue file cannot be read, or its folder cannot be named).
    """
    if entry_id is None:
        return None
    try:
        row = queue_store.not_started(experiment_dir, step_kind, run_id)
    except (OSError, StoredFormatError, experiment_lock.ComputerIdError):
        return None
    if row is None or row.get("entry_id") != entry_id:
        return None
    reason = row.get("reason")
    return reason if isinstance(reason, str) and reason else None


def _written_ns(path: Path) -> int | None:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


def unstarted_reason(
    experiment_dir: Path | str,
    step_kind: str,
    run_id: str,
    run_dir: Path | str,
    written: Path | str,
) -> str | None:
    """What a ``pending`` run that no queue lists, and whose process never ran, is
    failed with now; ``None`` while it is left alone. The caller has asked the queue.

    - **The reason the queue kept, at once** (:func:`not_started_reason`): the queue
      has said what happened, so there is nothing to wait for.
    - **Otherwise** :data:`NOT_IN_THE_QUEUE`, **and only once** ``written`` **was last
      written more than** ``queue_store.NOT_LISTED_AFTER_S`` **ago**, so that a launch
      between writing its record and sending its ``add`` is never caught.

    A kept reason is used at once only when the run's libraries reference is not older
    than ``written``. A retry or a resume writes the record ``pending`` first and the
    reference, with its new entry, a moment later; in between, the reference still
    names the entry of the earlier attempt, whose row may still be kept. Such a record
    waits out the minute like any other.

    Args:
        experiment_dir, step_kind, run_id: As :func:`not_started_reason`.
        run_dir: The run's directory, where its libraries reference is.
        written: The file whose age says how long ago the run was last written: the
            last one its launch writes before its ``add`` (``run.yaml``,
            ``distill.yaml``, a single job's ``job.json``).
    """
    run_dir = Path(run_dir)
    record_ns = _written_ns(Path(written))
    if record_ns is None:
        return None
    kept = not_started_reason(experiment_dir, step_kind, run_id, added_as(run_dir))
    reference_ns = _written_ns(run_dir / run_facts.LIBRARIES_FILENAME)
    if kept is not None and reference_ns is not None and reference_ns >= record_ns:
        return kept
    if time.time() - record_ns / 1e9 > queue_store.NOT_LISTED_AFTER_S:
        return kept or NOT_IN_THE_QUEUE
    return None


def end_unstarted_job(
    run_dir: Path | str, *, experiment_dir: Path | str, step_kind: str, run_id: str
) -> tuple[JobStatus, str] | None:
    """End the ``pending`` single job in ``run_dir`` that no queue lists and that no
    worker ever started for, by :func:`unstarted_reason`. Writes ``job.json`` only: the
    job's record is the caller's.

    **One whose cancel has written its marker ends ``cancelled``**, as its cancel ends it:
    a cancel tells the queue before it ends the job, and it may itself be stopped in
    between, so nothing else is sure to.

    The caller has asked the queue, and holds the experiment.

    Returns:
        How the job ended and why, or ``None`` when it was left alone: it is too early
        to tell, or a worker has started since the caller looked.
    """
    run_dir = Path(run_dir)
    reason = unstarted_reason(
        experiment_dir, step_kind, run_id, run_dir, run_dir / rundir.JOB_FILENAME
    )
    if reason is None:
        return None
    # Read again: a worker that started since the caller looked has written its pid.
    # An envelope that cannot be read now is asked about again at the next look.
    try:
        started = (
            rundir.read_pid(run_dir) is not None
            or rundir.read_status(run_dir) is not JobStatus.PENDING
        )
    except (OSError, KeyError, ValueError):
        return None
    if started:
        return None
    ended = JobStatus.FAILED
    if rundir.cancel_requested(run_dir):
        ended, reason = JobStatus.CANCELLED, CANCELLED_BY_USER
    rundir.set_status(run_dir, ended, error=reason)
    return ended, reason


def mark_cut_off_cancelled(run_dir: Path | str) -> None:
    """End the job in ``run_dir`` ``cancelled`` with :data:`CUT_OFF_THEN_CANCELLED`:
    for the job of a piece a restart cut off, when its run is cancelled.

    Its worker went with the restart and wrote no terminal status, so its ``job.json``
    still says ``running``. A job that holds a terminal status keeps it, and one whose
    worker is in fact alive is left to the cancel that follows.
    """
    run_dir = Path(run_dir)
    status = _status_or_none(run_dir)
    if status is None or status in _TERMINAL or worker_alive(run_dir):
        return
    rundir.set_status(run_dir, JobStatus.CANCELLED, error=CUT_OFF_THEN_CANCELLED)


def _run_libraries_file() -> str | None:
    """The libraries record of the run this process belongs to, or ``None`` when this
    process is not a run's own (an app, a command, a script: it runs from a checkout or
    an install, whatever its environment holds).

    Raises:
        RuntimeError: this process runs from a run's copy and names no record. A
            coordinator names its run's record before it starts a worker; starting one
            without it would leave the worker nothing to check against.
    """
    if codefiles.running_copy() is None:
        return None
    named = os.environ.get(rundir.LIBRARIES_FILE_ENV)
    if not named:
        raise RuntimeError(
            "this process runs from a run's copy of Detail's code and names no record "
            f"of the run's libraries ({rundir.LIBRARIES_FILE_ENV} is not set)"
        )
    return named


@dataclass(frozen=True)
class Grant:
    """What the queue gave one piece: which piece it is, and its GPUs.

    ``entry_id`` is ``None`` only for a worker started on a hand-built run folder with
    no scheduler (a test): it then gets the GPUs and none of the queue's variables, so
    it sends the queue nothing. Nothing in ``detail/`` passes ``None``.
    """

    entry_id: str | None
    step: int
    key: str  # the piece
    gpus: tuple[GrantedGpu, ...]  # () for a piece that needs no GPU


@dataclass(frozen=True)
class QueueEntrySpec:
    """What the queue needs of a single job beyond the job and its copy of the code."""

    experiment_dir: Path
    record_kind: str  # "analysis" | "dataset" | "model" | "export"
    run_id: str
    label: str  # what the queue's What column says
    gpus_wanted: int
    # "any", GPU numbers, [] or ["mps"], read off the job's compute (gpus.allowed_gpus)
    allowed_gpus: str | list[int] | list[str]
    inputs: list[dict]  # the existing runs it reads: {recording_id, module_id, run_id}
    # resume_training: the job runs again in its own, existing run directory
    resume: bool = False
    # What a resume replaced in the run's record, so that it can be put back; None for a
    # new run.
    record_before: Mapping | None = None


#: The process kinds (``experiment_lock.set_process_kind``) of the app and of a command,
#: as an entry's ``added_from`` names them. A script, or anything else, is ``api``.
_ADDED_FROM = {"app": "gui", "command": "cli"}


def added_from() -> str:
    """Which surface a launch in this process comes from, for an entry's
    ``added_from``: ``gui`` in the app, ``cli`` in a command, ``api`` in anything else.
    Read off the process kind every surface already sets."""
    return _ADDED_FROM.get(experiment_lock.process_kind(), "api")


def _added_not_answered(label: str) -> str:
    """What a launch is told when the scheduler has not answered its ``add``: the run
    was added, and must not be added a second time."""
    return (
        f"{label} was added, but the queue on this computer has not answered yet. It "
        "starts once the queue answers: do not add it again. See "
        f"{queue_store.scheduler_log_path()} for why."
    )


def _stays_the_other_launchs(
    entry: Mapping, reference: Path, before: Mapping | None
) -> bool:
    """Whether the run of ``entry``, which was not added, is in the queue already by
    another launch (``queue_store.listed_already``). Its record is then that launch's,
    and so is its libraries reference, which this launch may have written over: it is
    made to name the entry that is listed, with what it held (``before``) when that was
    the other launch's own."""
    try:
        listed, waiting = queue_store.listed_entries()
    except queue_store.CANNOT_READ:
        return False
    other = queue_store.listed_already(entry, listed + waiting)
    if other is None:
        return False
    # Whose the record is does not hang on this file.
    with contextlib.suppress(OSError, StoredFormatError):
        ours = run_facts.read_libraries(reference)
        if ours is not None and ours.get("entry") == entry["id"]:
            theirs = before if before and before.get("entry") == other["id"] else ours
            run_facts.copy_libraries(reference, theirs, entry=other["id"])
    return True


def add_run(run_dir: Path, entry: Mapping, *, code: CodeCopy) -> str:
    """Add a run that a coordinator runs (a processing run, a distill) to the queue,
    and return the entry's id. Starts nothing.

    In this order: the run's libraries reference in ``run_dir``, naming the entry, this
    computer, this queue's id and what the run will read
    (``queue_store.where_it_waits``); the entry's environment file
    (``queue_store.write_launch_env``, so the run's processes get this process's
    environment); the ``add`` request, which also makes sure a scheduler runs, started
    from ``code`` when none does; then the wait for the scheduler's answer. Every launch
    adds its run here or through ``LocalExecutor.submit``, so none can leave the
    reference out.

    **The environment file is the last thing written before the request.** A scheduler
    that starts deletes an environment file that neither an entry nor a waiting ``add``
    names once it is older than ``REQUEST_PICKUP_S``, as one a killed launch left. The
    reference lists every installed package and can take that long; written between
    the two, it let a scheduler that started meanwhile delete the file under a launch
    that was alive, whose run then ended ``failed`` for a missing environment.

    Args:
        run_dir: The run's directory, where its record is.
        entry: The entry, as ``queue_store.entry_for_run`` built it.
        code: The run's copy of Detail's code (``code_copies.for_launch``). It has no
            default: a launch path that takes no copy can add nothing.

    **Whatever it raises says whether the run was added**, so that a caller can undo
    its record for every error but one. When nothing was added, the entry's
    environment file is deleted first, and the caller undoes its record.

    Raises:
        QueueNotAnsweringError: **the run was added**, and has no answer yet, with the
            text of an ``add``: it starts once a scheduler answers, and must not be
            added again. The record stays ``pending`` and the request stays in the
            folder. That is no answer in ``ANSWER_WAIT_S``, and also any error raised
            once the request file was written (the scheduler could not be started, the
            queue's file could not be read for the answer, the user pressed Ctrl-C):
            the error is this one's cause.
        QueueRefusedError: the scheduler refused the ``add`` (an older Detail's
            scheduler is still finishing its work); the message is the scheduler's.
            Nothing was added.
        RunAlreadyQueuedError: the run was not added, and the queue lists it already:
            another process queued it again a moment before. **Its record is that
            launch's**, so the caller must not undo it.
        Exception, KeyboardInterrupt: anything else was raised before the request file
            was written (the libraries reference, the request itself, a Ctrl-C), and is
            raised as it is. Nothing was added.
    """
    run_dir = Path(run_dir)
    entry_id = entry["id"]
    env_file: Path | None = None
    reference, before = run_dir / run_facts.LIBRARIES_FILENAME, None
    try:
        before = run_facts.read_libraries(reference)
        run_facts.record_libraries(
            reference,
            entry=entry_id,
            copy_root=code.root,
            # Which queue the run waits in and what it will read, for another account
            # of this computer, which cannot read this queue.
            waits=queue_store.where_it_waits(entry),
        )
        env_file = queue_store.write_launch_env(entry_id)
        # The wait is read here, not bound as a default: a test shortens it.
        queue_store.ask("add", entry, code=code, timeout_s=queue_store.ANSWER_WAIT_S)
    except QueueNotAnsweringError:
        raise QueueNotAnsweringError(
            _added_not_answered(str(entry.get("label")))
        ) from None
    except (Exception, KeyboardInterrupt) as error:
        # Raised again, as it is or as "added, not answered". A Ctrl-C too: the command
        # that launched is stopped, and the run is queued or it is not.
        refused = isinstance(error, QueueRefusedError)
        if not refused and queue_store.add_is_queued(entry_id):
            # The request was written before this was raised: the run is queued, and
            # the raw error would invite a second launch of it.
            label = str(entry.get("label"))
            if isinstance(error, KeyboardInterrupt):
                # The user ended the wait: the queue's log has no reason to look for.
                said = f"{label} was added to the queue. Do not add it again."
            else:
                said = _added_not_answered(label)
            raise QueueNotAnsweringError(said) from error
        if env_file is not None:
            atomic.unlink(env_file)  # nothing was added, so nothing will ever read it
        if _stays_the_other_launchs(entry, reference, before):
            raise RunAlreadyQueuedError(
                queue_store.already_queued_text(entry.get("label"))
            ) from error
        raise
    return entry_id


#: The pid of each worker this process started through ``LocalExecutor.start``, by its
#: run directory. Written under ``_SPAWNED_LOCK``.
_STARTED_WORKERS: dict[str, int] = {}


def started_worker_pid(run_dir: Path | str) -> int | None:
    """The pid of the worker this process started in ``run_dir`` through
    ``LocalExecutor.start``, or ``None`` when it started none there.

    A coordinator sends it in the ``started`` request of the piece it has just started
    (``DESIGN_PLAN.md`` §6 *Request files*): the worker writes its own pid into its
    ``job.json`` only once it runs, and the queue is told before that.
    """
    with _SPAWNED_LOCK:
        return _STARTED_WORKERS.get(str(Path(run_dir)))


class LocalExecutor(Executor):
    """Runs jobs as local subprocesses (zero Qt dependency)."""

    def __init__(
        self,
        experiment_root: Path | str,
        runner_modules: tuple[str, ...] = (),
        poll_interval: float = 0.25,
    ) -> None:
        self._experiment_root = Path(experiment_root)
        self._runner_modules = tuple(runner_modules)
        self._poll_interval = poll_interval
        self._runs: dict[str, Path] = {}
        self._procs: dict[str, subprocess.Popen] = {}
        #: The step's kind and the run's id of each job :meth:`submit` added to the
        #: queue: what the queue's kept reason for a job is found by.
        self._queued: dict[str, tuple[str, str]] = {}
        import_runner_modules(self._runner_modules)

    def _run_dir(self, job: Job) -> Path:
        tag = job_type_tag(job)
        spec = JOB_RUNNERS.get(tag)
        if spec is None:
            raise ValueError(f"no runner registered for job type {tag!r}")
        return Path(spec.run_dir_for(self._experiment_root, job))

    def submit(self, job: Job, *, code: CodeCopy, entry: QueueEntrySpec) -> str:
        """Write the run directory's job.json (pending) and the job's libraries
        reference, and add the job to the queue; wait for the scheduler's answer.
        Starts nothing: the scheduler starts the job's worker.

        The entry is of kind ``job``: one step of the record's kind, one piece
        (``queue_store.JOB_PIECE``), its ``launch`` from
        ``code.to_launch(runner_modules=...)`` with this executor's runner modules.
        :func:`add_run` then writes the libraries reference and the entry's
        environment file, sends the ``add`` and waits.

        Args:
            job: The job. Its run directory is its runner's.
            code: The job's copy of Detail's code. It has no default.
            entry: What the queue needs beyond the job and its copy. With
                ``entry.resume`` the job.json already in the run directory is kept: its
                status goes back to pending and its pid is removed.

        Raises:
            ValueError: no runner is registered for the job's type.
            QueueNotAnsweringError: the job was added, and has no answer yet, as
                :func:`add_run` raises it.
            QueueRefusedError, Exception: nothing was added, as :func:`add_run`
                raises them; and whatever writing ``job.json`` or building the entry
                raises. The caller undoes its record.
        """
        run_dir = self._run_dir(job)
        run_dir.mkdir(parents=True, exist_ok=True)
        if entry.resume:
            rundir.set_status(run_dir, JobStatus.PENDING)
            # It waits with no process: not with the pid of its earlier attempt.
            rundir.clear_pid(run_dir)
        else:
            rundir.init_run_dir(run_dir, job)
        step = queue_store.StepSpec(
            kind=entry.record_kind,
            module_id=job_type_tag(job),
            run_id=entry.run_id,
            run_dir=run_dir.relative_to(self._experiment_root).as_posix(),
            allowed_gpus=entry.allowed_gpus,
            pieces=((queue_store.JOB_PIECE, None, entry.gpus_wanted),),
            inputs=tuple(entry.inputs),
        )
        queued = queue_store.entry_for_run(
            entry.experiment_dir,
            "job",
            [step],
            label=entry.label,
            launch=code.to_launch(runner_modules=self._runner_modules),
            added_from=added_from(),
            record_before=entry.record_before,
        )
        add_run(run_dir, queued, code=code)
        self._runs[job.job_id] = run_dir
        self._queued[job.job_id] = (entry.record_kind, entry.run_id)
        return job.job_id

    def start(self, job: Job, grant: Grant, *, code: CodeCopy) -> str:
        """Write job.json and start the worker now, through
        ``start_detached(code=code, ...)``, with the grant's GPUs and the queue's
        variables in its environment.

        Only a coordinator that was given a piece calls this; ``code`` is the copy the
        coordinator runs from. It writes no libraries reference: the worker checks
        against the one its run's launch wrote, which the coordinator names in its
        environment and which is passed on by name. It writes no pid either: the worker
        writes its own when it starts.

        Args:
            job: The piece's job.
            grant: What the queue gave the piece. Its GPUs reach the worker as
                ``gpus.grant_env`` builds them, and its entry, step and piece as the
                queue's variables, so that what the worker's process is found by, and
                what it may use, are the queue's.
            code: The copy the worker runs from. It has no default.

        Raises:
            ValueError: no runner is registered for the job's type.
            RuntimeError: this process runs from a run's copy and names no libraries
                reference for its workers. Nothing is written.
        """
        run_dir = self._run_dir(job)
        # A job started by a run's own process (a coordinator starting a recording, a
        # distill coordinator its labeling and training) is a piece of that run: its
        # worker checks its libraries against the run's record, which that process
        # names in its environment and which is the one thing passed on by name.
        # Whether this is such a process is read from the code it runs, never from the
        # variable: a run's process runs from a copy.
        libraries = _run_libraries_file()
        run_dir.mkdir(parents=True, exist_ok=True)
        rundir.init_run_dir(run_dir, job)
        env = dict(gpus.grant_env(grant.gpus))
        if grant.entry_id is not None:
            env[queue_store.QUEUE_DIR_ENV] = str(queue_store.queue_dir(create=False))
            env[queue_store.QUEUE_ENTRY_ENV] = grant.entry_id
            env[queue_store.QUEUE_STEP_ENV] = str(grant.step)
            env[queue_store.QUEUE_PIECE_ENV] = grant.key
        if libraries:
            env[rundir.LIBRARIES_FILE_ENV] = libraries
        try:
            proc = start_detached(
                "detail.executor.worker",
                [str(run_dir)],
                code=code,
                experiment_dir=self._experiment_root,
                runner_modules=self._runner_modules,
                log_path=rundir.log_path(run_dir),
                env=env or None,
            )
        except BaseException as exc:
            # No worker will ever write how this job ended, and one with no pid reads as
            # not started yet, so its piece would wait for it for good. The envelope says
            # it failed, and the reconcile every kind of job has carries that to the run.
            # Suppressed: the error on its way out is the one to report.
            with contextlib.suppress(OSError, ValueError):
                rundir.set_status(
                    run_dir,
                    JobStatus.FAILED,
                    error=f"worker failed to launch: {exc or type(exc).__name__}",
                )
            raise
        self._runs[job.job_id] = run_dir
        self._procs[job.job_id] = proc
        with _SPAWNED_LOCK:
            _STARTED_WORKERS[str(run_dir)] = proc.pid
        return job.job_id

    def status(self, job_id: str) -> JobStatus:
        status = rundir.read_status(self._runs[job_id])
        if status in _TERMINAL:
            self._reap(job_id)
        return status

    def error(self, job_id: str) -> str | None:
        return rundir.read_envelope(self._runs[job_id]).get("error")

    def cancel(self, job_id: str) -> None:
        proc = self._procs.get(job_id)
        cancel_run_dir(self._runs[job_id], pid=None if proc is None else proc.pid)

    def stream_progress(self, job_id: str) -> Iterator[ProgressEvent]:
        run_dir = self._runs[job_id]
        proc = self._procs.get(job_id)
        last = None
        unstarted = 0
        while True:
            # A poll that cannot read the envelope learns nothing this tick and re-reads on the
            # next. `read_envelope` already retries the Windows sharing violation; when that
            # bounded retry is exhausted the honest answer is "ask again in a moment", not to
            # raise into the caller's isolation boundary, where it is recorded as the *work*
            # failing (#289).
            #
            # `status = None` rather than a `continue`: it must never *invent* a status, and it
            # must not skip the liveness checks below either — an envelope that is permanently
            # unreadable would otherwise poll a dead worker forever, trading one bad failure for
            # a hang.
            try:
                status = rundir.read_status(run_dir)
                progress = rundir.read_progress(run_dir)
            except (PermissionError, OSError, UnreadableFileError):
                status, progress = None, None
            if progress is not None and progress != last:
                yield progress
                last = progress
            if status in _TERMINAL:
                self._reap(job_id)
                return
            if proc is not None and proc.poll() is not None:
                # the worker exited without ever writing a terminal status
                if self._settle_exited_worker(run_dir):
                    return
            # A run this executor did not spawn — a reattach (§15), or any handle built in
            # a process that is not the launcher — has no Popen to poll, so the branch above
            # can never fire and a terminal status becomes this loop's *only* exit. A worker
            # killed before it wrote one then leaves the caller polling forever. The recorded
            # pid is the liveness signal in that case; `pid_alive` is the cheap trigger the
            # identity guard asks for, and `worker_alive` pays for `ps` only once it looks
            # dead, so a recycled pid is never mistaken for our live worker.
            #
            # Guarded on `pid is not None`: a job that waits in the queue has no worker
            # yet, and a worker writes its pid only once it has started, so an absent pid
            # means "nothing to conclude from", not "dead".
            #
            # Read only without a Popen, the one case that uses it. Read on every poll, it
            # was the read outside the guard above, so one failed read of a healthy worker's
            # envelope ended the wait, and a driver that cannot wait stops its job (#260).
            # Here it may still raise: with no Popen, a pid this loop cannot read leaves it
            # nothing that could ever end it.
            #
            # The queue is asked before the process list: a job it lists (cut off by a
            # restart, say) is the queue's to settle and keeps being polled, and that
            # read costs less than asking for a command line at every poll.
            #
            # **Nothing waits for ever.** A job that is still ``pending`` with no pid
            # usually waits in the queue. One that no queue lists will never be
            # started: its worker could not be started, or the queue's file was put
            # back from before it was added. After two such reads in a row it is
            # settled (:meth:`_settle_unstarted`).
            pid = None if proc is not None else rundir.read_pid(run_dir)
            if pid is not None and not pid_alive(pid):
                unstarted = 0
                if not _queue_lists(run_dir) and not worker_alive(run_dir):
                    if self._settle_exited_worker(run_dir):
                        return
            elif pid is None and proc is None and status is JobStatus.PENDING:
                unstarted += 1
                if unstarted >= 2:
                    unstarted = 0
                    if self._settle_unstarted(job_id, run_dir):
                        return
            else:
                unstarted = 0
            time.sleep(self._poll_interval)

    def _settle_unstarted(self, job_id: str, run_dir: Path) -> bool:
        """Fail a job this executor added to the queue that is still ``pending``, that
        no queue lists, and that no worker ever started for (§6, rule 7: nothing waits
        for ever): with the reason the queue kept when its worker could not be
        started, at once, or as ``not in the queue`` once its ``job.json`` is older
        than ``NOT_LISTED_AFTER_S`` (:func:`end_unstarted_job`).

        Only where this process holds the experiment, as every backstop. It writes
        ``job.json``; the handle that waits through this copies the status into the
        job's record.

        Returns:
            Whether the wait for the job is over.
        """
        queued = self._queued.get(job_id)
        if queued is None or _queue_lists(run_dir):
            return False
        if not experiment_lock.held_here(self._experiment_root):
            return False
        step_kind, run_id = queued
        ended = end_unstarted_job(
            run_dir,
            experiment_dir=self._experiment_root,
            step_kind=step_kind,
            run_id=run_id,
        )
        return ended is not None

    def _settle_exited_worker(self, run_dir: Path) -> bool:
        """Fail a run whose worker exited without writing a terminal status, only where this
        process holds the experiment (§6, *Reconcile writes only where the experiment is
        held*). Elsewhere the record is the holding computer's to settle: a worker refused at
        start, or one that gave up after its hold was lost, exits without writing, and this
        process lost the experiment with it.

        **The queue is asked first** (§6 *Reconcile on open and the attach backstops*): a
        job this computer's queue lists as unfinished is the queue's to settle, so it is
        left as it is.

        Returns:
            Whether the wait for the job is over. ``False`` for a job the queue lists:
            the caller keeps polling it.
        """
        if rundir.read_status(run_dir) in _TERMINAL:
            return True
        if _queue_lists(run_dir):
            return False
        if not experiment_lock.held_here(self._experiment_root):
            return True
        rundir.set_status(
            run_dir, JobStatus.FAILED, error="worker exited without completing"
        )
        return True

    def _reap(self, job_id: str) -> None:
        """Wait on the worker process so it is not left unreaped (avoids a
        ResourceWarning when the Popen is garbage-collected). Idempotent.

        Bounded, because reaping only happens once the status is already terminal: the
        worker has reported its outcome and is on its way out, so a wait that never returns
        is a worker wedged *after* its own last write — and blocking here would hold the
        caller open on a run that every reader of the record calls finished.
        """
        proc = self._procs.get(job_id)
        if proc is None:
            return
        try:
            proc.wait(timeout=_REAP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            _kill_tree(proc.pid, force=True)
            try:
                proc.wait(timeout=_REAP_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                pass  # unreapable; a ResourceWarning beats hanging the caller
