"""Subprocess-based local executor (Section 6).

One worker subprocess per job; multi-GPU part-parallelism lives inside the
detection runner, not here. Communication is filesystem-only: ``submit`` writes
the run directory's job.json and spawns the worker; ``stream_progress`` polls it.
"""

import base64
import binascii
import contextlib
import os
import signal
import subprocess
import threading
import time
import weakref
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from pathlib import Path

from detail.core import child_python
from detail.core import codefiles
from detail.core.dataclasses import Job, JobStatus, ProgressEvent, job_type_tag
from detail.core.errors import UnreadableFileError
from detail.executor import rundir
from detail.executor.base import Executor
from detail.executor.runners import (
    EXPERIMENT_DIR_ENV,
    JOB_RUNNERS,
    RUNNER_MODULES_ENV,
    import_runner_modules,
)
from detail.storage import code_copies
from detail.storage import experiment_lock
from detail.storage import run_facts
from detail.storage import runs as runs_store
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


#: PROCESS_QUERY_LIMITED_INFORMATION — enough access to read exit status, nothing more.
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
#: The sentinel GetExitCodeProcess returns for a process that has not yet terminated.
_STILL_ACTIVE = 259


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
        import _winapi

        try:
            handle = _winapi.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        except PermissionError:
            return True  # exists, just not queryable by us
        except OSError:
            return False  # no such process
        try:
            return _winapi.GetExitCodeProcess(handle) == _STILL_ACTIVE
        finally:
            _winapi.CloseHandle(handle)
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
        subprocess.run(["taskkill", *flag, "/T", "/PID", str(pid)], capture_output=True)
        return
    try:
        os.killpg(os.getpgid(pid), signal.SIGKILL if force else signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass  # gone, or (recycled pid) not ours to signal — don't crash the caller


#: How long to wait for ``ps`` before treating it as unanswerable. Generous: it is a cheap
#: command, and the cost of being wrong is refusing a legitimate retry, not corrupting anything.
_PS_TIMEOUT_S = 10


def _is_our_worker(pid: int, run_dir: Path) -> bool:
    """Best-effort identity guard against PID reuse: the worker is launched as
    ``… detail.executor.worker <run_dir>``, so its unique run-dir path must
    appear in the process command line. A recycled pid won't match → we don't kill
    it (and so never force-kill an unrelated process tree). If the command line
    can't be read, fall back to the active-status guard."""
    if os.name == "nt":
        # Windows has no ``ps``; read the command line via CIM. PowerShell 5.1
        # (powershell.exe) ships with every Windows install. Base64 of the UTF-8 bytes,
        # because PowerShell writes a pipe in the console codepage — neither UTF-8 nor
        # knowable from here — so a run dir under `C:\Users\José` never matched (a live
        # worker read as "not ours") and a `”` in it left `stdout` None.
        cmd = [
            "powershell",
            "-NoProfile",
            "-Command",
            f"$c = [string](Get-CimInstance Win32_Process -Filter 'ProcessId={pid}')"
            ".CommandLine; [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($c))",
        ]
    else:
        # -ww: unlimited width. Without it, ps truncates the command column at
        # the (tty-less) default ~80 cols, dropping the run-dir path at the end
        # of a long command line so the guard never matches (Linux CI).
        cmd = ["ps", "-ww", "-p", str(pid), "-o", "command="]
    # Every way of *failing to get an answer* has to give the same answer, and it has to be
    # the conservative one. This used to treat "ps could not be launched" as "assume it is ours"
    # and "ps ran and failed" as "not ours" — the same situation, opposite conclusions, and the
    # second is the dangerous direction: callers ask this to decide whether a worker is still
    # working (`live_process_pid`), so a False there says a live process is finished and lets a
    # re-submit stack a second one on the same weights and the same device. That is #280's
    # incident, reachable from a transient `ps` failure on a loaded box.
    #
    # The timeout is the same rule for the same reason: unbounded, a wedged `ps` hangs whoever
    # asked, and the callers are reconcile and re-submit paths.
    try:
        out = subprocess.run(
            cmd,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=_PS_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired):
        return True  # can't check → defer to the active-status guard
    if out.returncode != 0:
        # `ps -p` also exits non-zero for "no such process", which sounds like it would now
        # call a dead pid alive. It cannot: both callers are `_alive(pid) and
        # _is_our_worker(...)`, so a pid that is already gone never reaches here. What is
        # left is the gap between those two calls, where "assume still ours" is the
        # conservative answer and the next poll corrects it.
        return True  # ps ran and refused to answer — "can't check", not "not ours"
    command_line = out.stdout
    if os.name == "nt":
        try:
            command_line = base64.b64decode(command_line.strip(), validate=True).decode(
                "utf-8", errors="replace"
            )
        except binascii.Error:
            return True  # an unreadable answer is "can't check", not "not ours"
    return str(run_dir) in command_line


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
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


_SPAWNED_COORDINATORS: list[subprocess.Popen] = []
#: Every mutation of the list above happens under this lock. Its readers are the progress
#: pollers of every surface that follows a run, and the GUI runs one per *opening* of a run
#: page on its own thread — so two of them routinely finish the same run in the same poll.
_SPAWNED_LOCK = threading.Lock()


def _drop_exited_coordinators() -> None:
    """Forget every retained coordinator that has exited. Call with ``_SPAWNED_LOCK`` held.

    This is a *state* ("keep only the live ones"), not an *action* ("remove this one"), so any
    number of callers can apply it in any order and each leaves the list correct. The action
    form — ``list.remove(proc)`` after a snapshot — asserts that the caller is the only one
    cleaning up, and the second of two readers reaping the same finished run raised
    ``ValueError: list.remove(x): x not in list`` out of ``AttachedRun.progress`` on the GUI's
    worker thread, which PyQt turns into a process abort.
    """
    _SPAWNED_COORDINATORS[:] = [p for p in _SPAWNED_COORDINATORS if p.poll() is None]


#: What a process of a run is told through its environment. None of them is ever
#: inherited: :func:`start_detached` sets each again from its own arguments, or the caller
#: names it in ``env``, so nothing stale reaches the process it starts (one run's copy or
#: libraries record handed to another run).
RUN_ENV_VARIABLES = (
    codefiles.COPY_ENV,
    EXPERIMENT_DIR_ENV,
    rundir.LIBRARIES_FILE_ENV,
    RUNNER_MODULES_ENV,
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
    experiment_dir: Path | str,
    runner_modules: Sequence[str],
    env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """The environment of a Detail process started from ``code``.

    Built in this order, a later step winning: a copy of ``os.environ``; every variable of
    :data:`RUN_ENV_VARIABLES` removed; ``env``, the caller's own variables for this
    process; then the copy first on ``PYTHONPATH`` (``child_python.module_env``),
    ``DETAIL_CODE_COPY``, ``DETAIL_EXPERIMENT_DIR``, ``DETAIL_RUNNER_MODULES`` and
    ``PYTHONIOENCODING``. The experiment and the modules are always set, an empty
    ``runner_modules`` to the empty string; the last makes every log UTF-8.
    """
    inherited = {
        name: value
        for name, value in os.environ.items()
        if name not in RUN_ENV_VARIABLES
    }
    child_env = child_python.module_env({**inherited, **(env or {})}, root=code.root)
    child_env[codefiles.COPY_ENV] = str(code.root)
    child_env[EXPERIMENT_DIR_ENV] = str(experiment_dir)
    child_env[RUNNER_MODULES_ENV] = ",".join(runner_modules)
    child_env["PYTHONIOENCODING"] = _LOG_ENCODING
    return child_env


def start_detached(
    module: str,
    args: Sequence[str],
    *,
    code: CodeCopy,
    experiment_dir: Path | str,
    runner_modules: Sequence[str],
    log_path: Path | str,
    env: Mapping[str, str] | None = None,
) -> subprocess.Popen:
    """Start a detached Detail process, one that outlives its launcher, and return it.

    The one way a coordinator or a worker starts (§6), so every one of them starts from
    its run's copy of the code, is told its experiment, and keeps the experiment lock
    fresh by itself. It is not told what kind of process it is: a worker and a coordinator
    each name their own kind to the lock.

    Args:
        module: The module to run, e.g. ``detail.executor.worker``.
        args: Its arguments.
        code: The run's copy of Detail's code (``code_copies.for_launch``). The process
            runs the copy's interpreter with the copy first on its import path. It has no
            default: a launch path that takes no copy cannot start anything.
        experiment_dir: The experiment the process works in; passed as
            ``DETAIL_EXPERIMENT_DIR``.
        runner_modules: What it must import to find its runner; passed as
            ``DETAIL_RUNNER_MODULES``, empty for none, so a value the launcher inherited
            never reaches the child.
        log_path: Where its stdout and stderr are appended.
        env: The caller's own variables for this process.

    The environment is :func:`copy_process_env`'s. Right after the process starts, the
    in-use file that keeps the copy while it runs is written
    (``code_copies.record_in_use``; nothing for a process that has already exited). If
    that write fails, the process is stopped and reaped before the error leaves this
    call: it raises only with nothing left running. The
    ``Popen`` is registered with ``_own_child``; the caller keeps it, so a running child is
    never garbage-collected with a warning. No working folder is set: no process of a run
    is started inside a copy, which Windows could then not remove.
    """
    log_path = Path(log_path)
    child_env = copy_process_env(
        code, experiment_dir=experiment_dir, runner_modules=runner_modules, env=env
    )
    # Own process group so cancel can reap the child and its multiprocessing children;
    # stdout+stderr to the log so the backend's own output survives the launching console.
    with rundir.open_log(log_path.parent, log_path.name) as log:
        proc = subprocess.Popen(
            child_python.module_command(module, *args, python=code.python),
            env=child_env,
            stdout=log,
            stderr=subprocess.STDOUT,
            **new_process_group_kwargs(),
        )
    _own_child(proc)
    try:
        code_copies.record_in_use(code, proc.pid)
    except BaseException:
        # The process is running and no handle to it has left this call, so nothing
        # else could ever stop it: a launch would record "failed to launch" over a
        # live coordinator, and a worker would run with no pid recorded (#260).
        _stop_unreturned(proc)
        raise
    return proc


def _stop_unreturned(proc: subprocess.Popen) -> None:
    """Stop a process this module started and has not yet handed to its caller, with
    everything it started, and reap it. For the step that fails after the start: the
    caller's error is the one to report, and the process must not outlive it."""
    _kill_tree(proc.pid, force=True)
    try:
        proc.wait(timeout=_REAP_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        pass  # unreapable; the caller's error is the one to report


def spawn_coordinator(
    run_dir: Path | str,
    runner_modules: tuple[str, ...],
    entrypoint: str = "detail.executor.coordinator",
    *,
    code: CodeCopy,
) -> int:
    """Spawn a detached **coordinator** for a durable run and return its pid. Started
    through :func:`start_detached`, in its own process group, so it survives the launching
    app exiting; it orchestrates the run's workers and publishes
    ``<run_dir>/progress.json``. ``entrypoint`` picks which coordinator module runs —
    the per-recording processing coordinator (default) or the stage-sequencing distill
    coordinator (``detail.executor.distill_coordinator``); both take the run dir as argv
    and carry it in their command line so the liveness helpers below can PID-reuse-guard.
    Its experiment is the run's (``<experiment>/<runs|distill>/<run_id>``), and ``code`` is
    the launch's copy of Detail's code, which the coordinator and every worker it starts
    run from. No ``env`` is passed, so one run's libraries record never reaches another.
    Its pid is recorded in the run folder before this returns. When that fails the
    coordinator is stopped and the error raised, so a launch never says "failed" over a
    coordinator nothing can find.
    Fire-and-forget by design — the handle is retained module-side only so a still
    running coordinator isn't GC-warned; exited ones are reaped/dropped."""
    run_dir = Path(run_dir)
    # The run's record of the libraries it starts with, which each of its workers
    # compares its own with before it works (§6 *What each run records*). Written by the
    # launch, here, so no coordinator records the libraries of its own, later start.
    run_facts.record_libraries(
        run_dir / run_facts.LIBRARIES_FILENAME, entry=None, copy_root=code.root
    )
    proc = start_detached(
        entrypoint,
        [str(run_dir)],
        code=code,
        experiment_dir=run_dir.parents[1],
        runner_modules=runner_modules,
        log_path=rundir.log_path(run_dir, rundir.COORDINATOR_LOG_FILENAME),
    )
    try:
        runs_store.set_coordinator_pid(run_dir, proc.pid)
    except BaseException:
        _stop_unreturned(proc)  # no handle has left this call (#260)
        raise
    with _SPAWNED_LOCK:
        _drop_exited_coordinators()
        _SPAWNED_COORDINATORS.append(proc)
    return proc.pid


def reap_coordinator(pid: int | None) -> None:
    """Wait on a coordinator this process spawned, once its run is terminal, and drop it.

    A coordinator writes the run's terminal status and *then* exits, so the moment a reader
    sees ``complete`` the process is usually still on its way out. Its handle was only pruned
    at the *next* spawn, so the last run of a session left a running coordinator behind — a
    ``ResourceWarning: subprocess … is still running`` at interpreter exit, five per parallel
    slow-tier run (#543). This is :meth:`LocalExecutor._reap` for coordinators: bounded for
    the same reason, since a coordinator wedged after its own last write must not hold the
    reader open, and a no-op for a pid this process did not spawn (a reattached run).

    **Idempotent under concurrency, like `_reap`.** Every reader of a run's progress reaches
    this line when the run turns terminal, and a process can hold several readers of one run
    at once — the GUI starts a poller thread each time a run page is opened and stops none
    of them. The wait is taken outside the lock (two readers may wait on one process at the
    same time; `Popen.wait` allows it) and the drop is a prune of everything exited rather
    than a `remove` of this one handle, so the second reader to arrive finds nothing to do
    instead of an element that is no longer there.
    """
    if pid is None:
        return
    with _SPAWNED_LOCK:
        procs = [p for p in _SPAWNED_COORDINATORS if p.pid == pid]
    for proc in procs:
        try:
            proc.wait(timeout=_REAP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            pass  # still retained; a warning at exit beats hanging the caller
    with _SPAWNED_LOCK:
        _drop_exited_coordinators()


def coordinator_alive(run_dir: Path | str, pid: int | None) -> bool:
    """True if the run's recorded coordinator pid is a live process still running
    our coordinator (PID-reuse guarded via the run-dir path in its command line) —
    the **authoritative** liveness check for reconcile. It shells out to ``ps`` /
    PowerShell, so hot poll loops should trigger on the cheap :func:`pid_alive` and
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
    run (``cancel_run`` writes the terminal status). No-op if gone or not ours."""
    if pid is None or not _is_our_worker(pid, Path(run_dir)):
        return
    if _alive(pid):
        _kill_tree(pid, force=True)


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


#: How long a cancel gives a worker to leave once its status is final. It still describes its
#: computer and lets go of the experiment, and is done in well under a second as a rule.
_LEAVE_S = 5.0


def cancel_run_dir(
    run_dir: Path | str, grace_s: float = 3.0, *, pid: int | None = None
) -> None:
    """Cancel a run by its directory alone — no live handle needed, so it works
    from a fresh process after the GUI restarted (the orphan case).

    Graceful-then-force: request the cooperative cancel flag and give a
    loop-based runner ``grace_s`` to stop and write its own terminal status;
    if it's still alive (a blocking training call ignores the flag), kill the
    worker's process group (SIGTERM, then SIGKILL). Writes ``cancelled`` only if
    the worker didn't already land a terminal status (preserves a clean partial).

    **A final status does not end the wait; only the worker's exit does.** The worker writes
    its status first and then describes the computer it ran on (``run_facts.record``), so a
    kill at the status would cost a cancelled job those files, and would leave the experiment
    held by a process that is gone. It has ``_LEAVE_S`` from the final status for that, not
    what happens to be left of ``grace_s``: a job that stops late in the grace needs as long
    to leave as one that stops at once.

    ``pid`` is for the process that spawned the worker (:meth:`LocalExecutor.cancel`), which
    knows it without reading the envelope. Then a worker whose ``job.json`` cannot be read is
    still stopped, where the envelope's pid would raise before killing anything (#260), and
    there is no reuse to guard against: the pid of a child this process has not reaped cannot
    be recycled, and once it is reaped :func:`_alive` says so. The envelope still gets
    ``cancelled`` if it can be read.
    """
    run_dir = Path(run_dir)
    rundir.request_cancel(run_dir)
    if pid is None:
        pid = rundir.read_pid(run_dir)
        # Don't signal a recycled pid that is no longer our worker (PID reuse guard).
        killable = pid is not None and _is_our_worker(pid, run_dir)
    else:
        killable = True
    deadline = time.monotonic() + max(grace_s, 0.0)
    leaving = False
    while killable and _alive(pid):
        if not leaving and _status_or_none(run_dir) in _TERMINAL:
            leaving = True
            deadline = time.monotonic() + _LEAVE_S
        if time.monotonic() >= deadline:
            break
        time.sleep(0.1)
    if killable and _alive(pid):
        _kill_tree(pid, force=False)
        hard = time.monotonic() + 2.0
        while time.monotonic() < hard and _alive(pid):
            time.sleep(0.1)
        if _alive(pid):
            _kill_tree(pid, force=True)
    if _status_or_none(run_dir) is not None:
        rundir.settle(run_dir, JobStatus.CANCELLED, error="cancelled by user")


def _status_or_none(run_dir: Path) -> JobStatus | None:
    """The envelope's status, or ``None`` when it cannot be read: a cancel stops the worker
    whatever its envelope says, so an unreadable one must not stop the cancel first."""
    try:
        return rundir.read_status(run_dir)
    except (OSError, ValueError, KeyError):
        return None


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
        import_runner_modules(self._runner_modules)

    def submit(self, job: Job, *, code: CodeCopy) -> str:
        tag = job_type_tag(job)
        spec = JOB_RUNNERS.get(tag)
        if spec is None:
            raise ValueError(f"no runner registered for job type {tag!r}")
        run_dir = Path(spec.run_dir_for(self._experiment_root, job))
        # A job started by a run's own process (a coordinator starting a recording, a
        # distill coordinator its labeling and training) is a piece of that run: its
        # worker checks its libraries against the run's record, which that process
        # names in its environment and which is the one thing passed on by name.
        # Whether this is such a process is read from the code it runs, never from the
        # variable: a run's process runs from a copy. A shell, a script or a notebook
        # that happens to hold the variable starts a run of its own, with its own record.
        libraries = _run_libraries_file()
        run_dir.mkdir(parents=True, exist_ok=True)
        rundir.init_run_dir(run_dir, job)
        try:
            proc = self._start_worker(run_dir, code, libraries)
        except BaseException as exc:
            # No worker will ever write how this job ended, and one with no pid reads as
            # just launched, so its run would stay "running" for good. The envelope says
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
        return job.job_id

    def _start_worker(
        self, run_dir: Path, code: CodeCopy, libraries: str | None
    ) -> subprocess.Popen:
        """Start the worker of the job in ``run_dir`` and record its pid there.
        ``libraries`` is the record of the run this job is a piece of; ``None``: the job is
        a run of its own, and its record is written first. Raises only with no worker left
        running."""
        if libraries is None:
            run_facts.record_libraries(
                run_dir / run_facts.LIBRARIES_FILENAME, entry=None, copy_root=code.root
            )
        proc = start_detached(
            "detail.executor.worker",
            [str(run_dir)],
            code=code,
            experiment_dir=self._experiment_root,
            runner_modules=self._runner_modules,
            log_path=rundir.log_path(run_dir),
            env={rundir.LIBRARIES_FILE_ENV: libraries} if libraries else None,
        )
        try:
            rundir.set_pid(run_dir, proc.pid)  # so a later/restarted cancel can find it
        except BaseException:
            # No handle leaves this call, so nothing else could ever stop this worker (#260).
            _stop_unreturned(proc)
            raise
        return proc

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
                self._settle_exited_worker(run_dir)
                return
            # A run this executor did not spawn — a reattach (§15), or any handle built in
            # a process that is not the launcher — has no Popen to poll, so the branch above
            # can never fire and a terminal status becomes this loop's *only* exit. A worker
            # killed before it wrote one then leaves the caller polling forever. The recorded
            # pid is the liveness signal in that case; `pid_alive` is the cheap trigger the
            # identity guard asks for, and `worker_alive` pays for `ps` only once it looks
            # dead, so a recycled pid is never mistaken for our live worker.
            #
            # Guarded on `pid is not None`: a coordinator-backed durable run records no
            # worker pid at all (only `submit` calls `set_pid`), so an absent pid means
            # "nothing to conclude from", not "dead".
            #
            # Read only without a Popen, the one case that uses it. Read on every poll, it
            # was the read outside the guard above, so one failed read of a healthy worker's
            # envelope ended the wait, and a driver that cannot wait stops its job (#260).
            # Here it may still raise: with no Popen, a pid this loop cannot read leaves it
            # nothing that could ever end it.
            pid = None if proc is not None else rundir.read_pid(run_dir)
            if pid is not None and not pid_alive(pid):
                if not worker_alive(run_dir):
                    self._settle_exited_worker(run_dir)
                    return
            time.sleep(self._poll_interval)

    def _settle_exited_worker(self, run_dir: Path) -> None:
        """Fail a run whose worker exited without writing a terminal status, only where this
        process holds the experiment (§6, *Reconcile writes only where the experiment is
        held*). Elsewhere the record is the holding computer's to settle: a worker refused at
        start, or one that gave up after its hold was lost, exits without writing, and this
        process lost the experiment with it."""
        if rundir.read_status(run_dir) in _TERMINAL:
            return
        if not experiment_lock.held_here(self._experiment_root):
            return
        rundir.settle(
            run_dir, JobStatus.FAILED, error="worker exited without completing"
        )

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
