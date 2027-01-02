"""The ``detail queue`` commands, and the lines every command prints about the queue
(``DESIGN_PLAN.md`` §15 *The job queue in the API, the CLI and the app*; §6 *Managing
the queue*, *Restarts*).

``tests/api/test_queue.py`` and ``tests/api/test_queue_actions.py`` hold what each
change of the queue does, through ``Queue``. **Here each is reached through the command
line**, and what is asserted is what the command adds: how ``ENTRY`` is read, what is
printed, what is asked first, and that the command leaves the queue as the method does.

Two halves. The first reads **hand-written queue files** and starts no scheduler: the
listing, one entry, the errors, the line after a restart. The second lets **a real
scheduler** answer, with stand-in jobs as real worker processes
(``tests/queue_stand_in.py``) on a stand-in computer's GPUs (``tests/gpu_readings.py``),
as ``tests/api/test_queue_actions.py`` does. No test calls ``run_processing`` or
``run_analysis``.

**The classes these hold.**

- *A command that changes another run than the one named.* ``ENTRY`` is a queue entry
  id, or a run id with ``--experiment``; one helper reads it for every command, and
  each command is followed to the entry it changed.
- *A change that is sent without its question.* Start anyway asks first; an answer of
  no sends nothing.
- *A notice that costs a command its output.* The line after a restart and the *Queue
  put back* line go to standard error; standard output and the exit status are as
  without them, and no state of the queue's folder makes a command fail for them.
- *A queue command that leaves waiting runs asleep.* After a restart nothing else sets
  them going, so every ``detail queue`` command wakes the queue first: swept over the
  group, so a command added later is covered.

**What a change selects this file through** (``tests/impact.py`` reads a test file for
the modules it names): ``detail.cli``, ``detail.cli_queue``, ``detail.api.queue``,
``detail.api.active``, ``detail.executor.scheduler`` and ``detail.storage.queue_store``.

Its tests take about 12 s together, alone on the computer it was written on (32
cores), measured with ``--durations``: no test takes 4 s. Six of them let a real
scheduler answer, and three of those start a stand-in job.
"""

from __future__ import annotations

import errno
import inspect
import os
import re
from pathlib import Path

import click
import pytest
from click.testing import CliRunner

from detail import cli
from detail.api import active
from detail.api.experiment import Experiment
from detail.api.queue import Queue
from detail.configs.queue import QueueSettings
from detail.core import codefiles
from detail.core.errors import CodeChangedError
from detail.core.errors import CodeCopyError
from detail.core.errors import QueueRefusedError
from detail.executor import rundir
from detail.storage import experiment_lock
from detail.storage import locations
from detail.storage import queue_store
from detail.storage import runs as runs_store
from tests import code_stand_in
from tests import gpu_readings
from tests import lock_stand_in
from tests import queue_files
from tests import queue_stand_in

GIB = gpu_readings.GIB


@pytest.fixture(autouse=True)
def _nothing_is_left_running():
    """At a test's end the scheduler of its queue folder, and everything it started,
    is stopped and reaped, and this process's holds are forgotten."""
    yield
    queue_stand_in.stop_left_running(queue_store.queue_dir(create=False))
    lock_stand_in.forget_holds()


@pytest.fixture
def experiment(tmp_path, monkeypatch) -> Experiment:
    """An experiment this process holds, in the workspace the listing across
    experiments reads, with two recordings a user named."""
    monkeypatch.setattr(locations, "experiments_root", lambda: tmp_path)
    made = Experiment.create("open_field", tmp_path)
    made.create_recording("recording_001").set_name("cage_a")
    made.create_recording("recording_002").set_name("cage_b")
    return made


@pytest.fixture
def no_scheduler(monkeypatch) -> list:
    """No scheduler is started for a hand-written queue file that holds work: each
    time one would have been, the call is kept here."""
    started: list = []
    monkeypatch.setattr(
        queue_store, "ensure_scheduler", lambda code=None: started.append(code)
    )
    return started


def _detail(*args, answer: str | None = None):
    """Run ``detail`` with these arguments, as the console script does."""
    return CliRunner().invoke(cli.main, [str(arg) for arg in args], input=answer)


def _ok(*args) -> str:
    """Run a command that must succeed; return its standard output."""
    result = _detail(*args)
    assert result.exit_code == 0, result.output
    return result.stdout


def _run_entry(experiment, run_id: str, module_id: str, recordings=None) -> dict:
    """A processing run as its launch leaves it, ``pending``: its record, and its
    entry."""
    recordings = recordings or ("recording_001", "recording_002")
    queue_files.processing_run(experiment, run_id, recordings, module_id=module_id)
    return queue_stand_in.run_entry(
        experiment.dir, recordings, run_id=run_id, module_id=module_id
    )


def _cut_off(entry: dict) -> dict:
    """The entry as a scheduler lists it after a restart cut its first recording off."""
    first = entry["steps"][0]["pieces"][0]["key"]
    return queue_files.listed(
        entry,
        state="cut_off",
        paused=True,
        paused_reason="restart",
        waiting_for={
            "code": "cut_off",
            "text": "cut off by a restart; resume it to run it again",
        },
        status_text="cut off by a restart; resume it to run it again",
        pieces={
            first: {
                "state": "cut_off",
                "reason": "cut off by a restart",
                "was_cut_off": True,
            }
        },
    )


# --------------------------------------------------------------------------- #
# queue list
# --------------------------------------------------------------------------- #
@pytest.fixture
def a_queue_of_two(experiment, no_scheduler) -> tuple[dict, dict]:
    """A hand-written queue: a detection run on GPU 0, then a tracking run that waits."""
    running = queue_files.listed(
        _run_entry(experiment, "run_001", "detection"),
        state="running",
        status_text="detection · 0 of 2",
        pieces={
            "recording_001": {
                "state": "running",
                "gpus": [0],
                "stage_run_id": "det_04",
                "started_at": "2026-01-02T10:00:00Z",
            }
        },
    )
    waiting = queue_files.listed(_run_entry(experiment, "run_002", "tracking"))
    queue_files.write_queue([running, waiting])
    return running, waiting


def test_list_prints_the_headline_then_a_row_for_each_entry_in_order(a_queue_of_two):
    running, waiting = a_queue_of_two
    lines = _ok("queue", "list").splitlines()
    assert lines[0] == Queue.local().state().headline
    assert lines[0] == "Queue: running. 1 running, 1 waiting."
    rows = [line.split("  ") for line in lines[1:]]
    # Each row starts with the entry's id, which ENTRY takes, then §15's columns.
    assert [[cell.strip() for cell in row if cell.strip()] for row in rows] == [
        [
            running["id"],
            "order=1",
            "experiment=open_field",
            "what=detection",
            "run=run_001",
            "status=detection · 0 of 2",
            "gpu=0",
            "started=2026-01-02T10:00:00Z",
        ],
        [
            waiting["id"],
            "order=2",
            "experiment=open_field",
            "what=tracking",
            "run=run_002",
            "status=waiting for a GPU",
            "gpu=-",
            "started=-",
        ],
    ]
    # The cells of a column start together.
    assert lines[1].index("status=") == lines[2].index("status=")


def test_list_of_an_empty_queue_is_its_headline_alone():
    assert _ok("queue", "list") == "Queue: running. 0 running, 0 waiting.\n"


def test_list_all_adds_the_failed_and_cancelled_runs_that_are_not_queued(
    a_queue_of_two, experiment
):
    """After the queue's rows, newest first. A finished export, which Active processes
    keeps listed, is not one of them."""
    queue_files.processing_run(
        experiment, "run_003", ("recording_001",), status="failed"
    )
    record = runs_store.read_run(experiment.dir, "run_003")
    runs_store.write_run(
        experiment.dir, "run_003", {**record, "created_at": "2026-01-03T00:00:00Z"}
    )
    queue_files.processing_run(
        experiment, "run_004", ("recording_001",), status="cancelled"
    )
    queue_files.job_run(
        experiment,
        "export",
        "export_001",
        status="complete",
        created_at="2026-01-04T00:00:00Z",
    )
    kept = [run.run_id for run in active.list_active()]
    assert "export_001" in kept, "the listing no longer keeps a finished export"

    plain = _ok("queue", "list").splitlines()
    everything = _ok("queue", "list", "--all").splitlines()
    assert len(plain) == 3 and everything[0] == plain[0]
    assert [line.split()[0] for line in everything[1:3]] == [
        line.split()[0] for line in plain[1:]
    ]
    rest = [[cell for cell in line.split("  ") if cell] for line in everything[3:]]
    assert [[cell.strip() for cell in row] for row in rest] == [
        [
            "-",
            "order=-",
            "experiment=open_field",
            "what=tracking",
            "run=run_003",
            "status=failed",
            "gpu=-",
            "started=2026-01-03T00:00:00Z",
        ],
        [
            "-",
            "order=-",
            "experiment=open_field",
            "what=tracking",
            "run=run_004",
            "status=cancelled",
            "gpu=-",
            "started=2026-01-01T00:00:00Z",
        ],
    ]


def test_list_all_leaves_out_the_kinds_that_are_not_queued(monkeypatch, tmp_path):
    """An import is in Active processes' list and is not the queue's: a failed one is
    not a row of ``--all``. Neither is a row the queue's own rows already hold."""

    def row(kind: str, run_id: str, status: str, **more) -> active.ActiveRun:
        return active.ActiveRun(
            kind=kind,
            experiment_dir=tmp_path,
            experiment_name="open_field",
            run_id=run_id,
            label=kind,
            status=status,
            created_at="2026-01-01T00:00:00Z",
            **more,
        )

    listed = [
        row("run", "run_001", "pending", position=1, entry_id="q000001"),
        row("import", "recording_001", "failed"),
        row("import", "recording_002", "complete"),
        row("export", "export_001", "complete"),
        row("export", "export_002", "failed"),
        row("run", "run_002", "running"),
    ]
    monkeypatch.setattr(active, "list_active", lambda: listed)
    lines = _ok("queue", "list", "--all").splitlines()
    assert [line.split("run=")[1].split()[0] for line in lines[1:]] == ["export_002"]


# --------------------------------------------------------------------------- #
# queue show, and how ENTRY is read
# --------------------------------------------------------------------------- #
def test_show_prints_one_entry_with_each_recording_by_its_name(
    a_queue_of_two, experiment
):
    running, waiting = a_queue_of_two
    by_id = _ok("queue", "show", running["id"])
    by_run = _ok("queue", "show", "run_001", "--experiment", experiment.dir)
    assert by_id == by_run
    assert by_id.splitlines() == [
        f"entry: {running['id']}",
        f"  experiment: open_field ({queue_store.experiment_key(experiment.dir)})",
        "  what: detection",
        "  run: run_001",
        "  status: detection · 0 of 2",
        "  gpus: 0",
        f"  added: {running['added_at']}",
        "  started: 2026-01-02T10:00:00Z",
        "  paused: no",
        "  start anyway: no",
        "  cage_a: state=running gpus=0 run=det_04",
        "  cage_b: state=waiting gpus=- run=-",
    ]
    # A run that waits says why, on each recording that waits.
    assert _ok("queue", "show", waiting["id"]).splitlines()[-2:] == [
        "  cage_a: state=waiting gpus=- run=- (waiting for a GPU)",
        "  cage_b: state=waiting gpus=- run=- (waiting for a GPU)",
    ]


def test_show_says_whether_the_entry_is_paused_and_why_and_start_anyway(
    experiment, no_scheduler
):
    cut = _cut_off(_run_entry(experiment, "run_001", "detection"))
    paused = queue_files.listed(
        _run_entry(experiment, "run_002", "tracking"),
        paused=True,
        paused_reason="user",
        use_busy_gpus=True,
        pieces={
            "recording_001": {
                "state": "done",
                "status": "failed",
                "reason": "ValueError: no frames",
                "stage_run_id": "track_02",
            }
        },
    )
    queue_files.write_queue([cut, paused])
    shown = _ok("queue", "show", cut["id"]).splitlines()
    assert "  paused: yes, cut off by a restart" in shown
    assert shown[-2] == ("  cage_a: state=cut_off gpus=- run=- (cut off by a restart)")
    shown = _ok("queue", "show", paused["id"]).splitlines()
    assert "  paused: yes, by the user" in shown
    assert "  start anyway: yes" in shown
    # How a recording ended.
    assert shown[-2] == (
        "  cage_a: state=done gpus=- run=track_02 status=failed (ValueError: no frames)"
    )


def test_show_reads_an_experiment_another_computer_has_and_touches_nothing(
    experiment, no_scheduler
):
    entry = queue_files.listed(_run_entry(experiment, "run_001", "detection"))
    queue_files.write_queue([entry])
    queue_files.processing_run(
        experiment, "run_002", ("recording_001",), status="failed"
    )
    experiment.close()
    lock_stand_in.forget_holds()
    lock_stand_in.other_takes_over(experiment.dir, age=5)
    before = lock_stand_in.tree_bytes(experiment.dir)
    # A lock's age is read from its files' times, so a touch makes it look fresh.
    lock_files = sorted(experiment_lock.lock_dir(experiment.dir).iterdir())
    stamps = [path.stat().st_mtime_ns for path in lock_files]

    by_run = _ok("queue", "show", "run_001", "--experiment", experiment.dir)
    assert "  cage_a: state=waiting" in by_run
    assert _ok("queue", "show", entry["id"]) == by_run
    # The listing reads that experiment's run records, and opens nothing.
    listed = _ok("queue", "list", "--all")
    assert entry["id"] in listed and "run=run_002" in listed
    assert lock_stand_in.tree_bytes(experiment.dir) == before
    assert [path.stat().st_mtime_ns for path in lock_files] == stamps
    assert not experiment_lock.held_here(experiment.dir)
    assert queue_files.requests() == []


#: Every ``detail queue`` command that takes ``ENTRY``, with what it needs beside it.
_OF_AN_ENTRY = {
    "show": [],
    "pause": [],
    "resume": [],
    "start-anyway": ["--yes"],
    "move": ["--up"],
    "remove": [],
    "cancel": [],
}


def _queue_commands() -> dict[str, click.Command]:
    return dict(cli.main.commands["queue"].commands)


def test_the_table_of_entry_commands_is_every_command_that_takes_an_entry():
    takes_entry = {
        name
        for name, command in _queue_commands().items()
        if any(param.name == "entry" for param in command.params)
    }
    assert takes_entry == set(_OF_AN_ENTRY)
    assert len(_queue_commands()) == 9


@pytest.mark.parametrize("command", sorted(_OF_AN_ENTRY))
def test_an_entry_or_a_run_the_queue_does_not_list_is_one_error_line(
    command, a_queue_of_two, experiment
):
    """Whichever command: one ``Error:`` line, exit 1, nothing sent, and for a run id
    nothing opened either."""
    more = _OF_AN_ENTRY[command]
    unknown = _detail("queue", command, "qnope00", *more)
    assert unknown.exit_code == 1
    assert unknown.output == "Error: qnope00 is not in the queue.\n"
    # A run of another kind's id, a run that ended: the queue lists neither.
    missing = _detail(
        "queue", command, "run_099", "--experiment", experiment.dir, *more
    )
    assert missing.exit_code == 1
    assert missing.output == "Error: run_099 is not in the queue.\n"
    # A run's id without its experiment: the run is in the queue, and would run.
    running, _waiting = a_queue_of_two
    run_id = running["steps"][0]["run_id"]
    alone = _detail("queue", command, run_id, *more)
    assert alone.exit_code == 1
    assert alone.output == (
        f"Error: {run_id} is a run's id, and each experiment has its own. Add "
        f"--experiment <folder>, or use the queue's id: {running['id']}.\n"
    )
    # An entry's id is not a run id: with --experiment, ENTRY is read as a run's.
    as_run = _detail(
        "queue", command, running["id"], "--experiment", experiment.dir, *more
    )
    assert as_run.output == f"Error: {running['id']} is not in the queue.\n"
    assert queue_files.requests() == []


def test_a_run_id_finds_its_entry_under_any_spelling_of_the_experiments_folder(
    a_queue_of_two, experiment, tmp_path, monkeypatch
):
    running, _waiting = a_queue_of_two
    monkeypatch.chdir(tmp_path)
    spellings = [Path(experiment.dir.name)]
    link = tmp_path / "linked"
    try:
        link.symlink_to(experiment.dir, target_is_directory=True)
    except OSError:
        # Windows lets only some users make one: the relative spelling is still asked.
        assert os.name == "nt"
    else:
        spellings.append(link)
    for spelling in spellings:
        shown = _ok("queue", "show", "run_001", "--experiment", spelling)
        assert shown.splitlines()[0] == f"entry: {running['id']}"


@pytest.mark.parametrize("command", ["pause", "resume"])
def test_an_experiment_without_an_entry_is_a_usage_error(
    command, experiment, no_scheduler
):
    """``--experiment`` says which experiment a run id is of. Alone it names nothing,
    and it must not pause or resume the whole queue."""
    result = _detail("queue", command, "--experiment", experiment.dir)
    assert result.exit_code == 2
    assert "--experiment goes with ENTRY" in result.output
    assert queue_files.requests() == []


# --------------------------------------------------------------------------- #
# every queue command wakes the queue; who opens what
# --------------------------------------------------------------------------- #
#: Each ``detail queue`` command with arguments that end it at once.
_ENDS_AT_ONCE = {
    "list": [],
    "set": ["--cpu-slots", "0"],
    **{name: ["qnope00", *more] for name, more in _OF_AN_ENTRY.items()},
}


def test_every_queue_command_wakes_the_queue_first(monkeypatch):
    """After a restart nothing else sets waiting runs going (§6 *Reconcile on
    open*). Swept over the group, so a command added to it is covered."""
    assert set(_ENDS_AT_ONCE) == set(_queue_commands())
    woken: list[str] = []
    monkeypatch.setattr(queue_store, "wake", lambda: woken.append("wake"))
    for name, args in _ENDS_AT_ONCE.items():
        woken.clear()
        _detail("queue", name, *args)
        assert woken == ["wake"], f"detail queue {name} did not wake the queue"
    # A command of another group does not.
    woken.clear()
    _detail("version")
    assert woken == []


#: What ``queue_store.ensure_scheduler`` raises when the queue's scheduler cannot be
#: started: each is "the wake could not be done", and none stops a command.
_CANNOT_WAKE = [
    CodeCopyError("the copy of Detail's code could not be made"),
    CodeChangedError("Detail was updated. Restart Detail to start new runs."),
    OSError(errno.ENOSPC, "No space left on device"),
    experiment_lock.ComputerIdError("this computer's id cannot be read"),
]


def _raises_it(error: BaseException):
    def fail(*_args, **_kwargs):
        raise error

    return fail


@pytest.mark.parametrize("error", _CANNOT_WAKE)
def test_a_queue_command_runs_when_the_queue_cannot_be_woken(monkeypatch, error):
    """Waking the queue at the start of a ``detail queue`` command is a hint to it,
    not what the command is for. When the scheduler cannot be started (the disk is
    full, Detail's code cannot be copied) the command printed that error and stopped:
    ``detail queue list`` could not be read for a reason that has nothing to do with
    reading. It runs now, with one warning line on standard error."""
    monkeypatch.setattr(queue_store, "wake", _raises_it(error))

    result = _detail("queue", "list")

    assert result.exit_code == 0, result.output
    assert result.stdout.startswith("Queue: ")
    assert result.stderr.splitlines() == [cli.COULD_NOT_WAKE_QUEUE.format(reason=error)]


@pytest.mark.parametrize("error", _CANNOT_WAKE)
@pytest.mark.parametrize("call", ["pick_up_requests", "wake"])
def test_a_command_opens_its_experiment_when_the_queue_cannot_be_woken(
    experiment, monkeypatch, capsys, error, call
):
    """Every command that changes an experiment sets waiting work going when it opens
    it (a request left by a killed sender, work that waits after a restart). That is
    a hint to the queue too: when it cannot be done, the experiment is opened all the
    same and the command goes on, with the one warning line. A command that starts a
    run still fails where it adds the run, with that step's own error."""
    experiment.close()
    monkeypatch.setattr(queue_store, call, _raises_it(error))

    opened = cli._open_experiment(experiment.dir)

    assert experiment_lock.held_here(opened.dir)
    out = capsys.readouterr()
    assert out.out == ""
    assert out.err.splitlines() == [cli.COULD_NOT_WAKE_QUEUE.format(reason=error)]
    opened.close()


def test_the_queue_that_cannot_be_woken_is_said_once_for_a_command(
    experiment, monkeypatch
):
    """``detail queue cancel`` wakes the queue at its start, and again when it opens the
    run's experiment. The warning was printed for each."""
    entry = queue_files.listed(_run_entry(experiment, "run_001", "detection"))
    queue_files.write_queue([entry])
    error = OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(queue_store, "wake", _raises_it(error))

    with queue_files.no_scheduler_answers(monkeypatch):
        result = _detail("queue", "cancel", entry["id"])

    line = cli.COULD_NOT_WAKE_QUEUE.format(reason=error)
    assert result.stderr.splitlines().count(line) == 1, result.stderr


def test_any_other_error_of_waking_the_queue_still_stops_the_command(monkeypatch):
    """The negative case: only "the scheduler could not be started" is passed over.
    A fault in Detail is not."""
    monkeypatch.setattr(queue_store, "wake", _raises_it(RuntimeError("a bug")))

    result = _detail("queue", "list")

    assert result.exit_code != 0
    assert isinstance(result.exception, RuntimeError)


def test_a_queue_that_holds_work_and_has_no_scheduler_is_given_one(
    a_queue_of_two, no_scheduler
):
    assert no_scheduler == []
    _ok("queue", "list")
    assert no_scheduler == [None]


@pytest.mark.parametrize(
    "command", ["pause", "resume", "start-anyway", "move", "remove", "cancel"]
)
def test_a_change_by_run_id_is_refused_while_another_computer_has_the_experiment(
    command, experiment, no_scheduler
):
    """Each opens the experiment it was given as every command that changes something
    does, so it is refused with the lock's one line, and nothing is sent."""
    entry = queue_files.listed(_run_entry(experiment, "run_001", "detection"))
    queue_files.write_queue([entry])
    experiment.close()
    lock_stand_in.forget_holds()
    lock_stand_in.other_takes_over(experiment.dir, age=5)
    before = lock_stand_in.tree_bytes(experiment.dir)

    result = _detail(
        "queue",
        command,
        "run_001",
        "--experiment",
        experiment.dir,
        *_OF_AN_ENTRY[command],
    )
    assert result.exit_code == 1
    assert result.output.startswith(
        "Error: This experiment is in use on other-pc since"
    )
    assert len(result.output.strip().splitlines()) == 1
    # Nothing is written in the experiment by any of them. A cancel still tells the
    # queue (below); the others send nothing.
    assert queue_files.requests() == (
        [{"kind": "cancel", "body": {"entry_id": entry["id"]}}]
        if command == "cancel"
        else []
    )
    assert lock_stand_in.tree_bytes(experiment.dir) == before


@pytest.mark.parametrize("command", ["remove", "cancel"])
def test_remove_and_cancel_open_the_entrys_experiment_by_entry_id_too(
    command, experiment, no_scheduler
):
    """Both change the run's records, so both are refused by entry id as well."""
    entry = queue_files.listed(_run_entry(experiment, "run_001", "detection"))
    queue_files.write_queue([entry])
    experiment.close()
    lock_stand_in.forget_holds()
    lock_stand_in.other_takes_over(experiment.dir, age=5)

    result = _detail("queue", command, entry["id"])
    assert result.exit_code == 1
    assert result.output.startswith(
        "Error: This experiment is in use on other-pc since"
    )
    assert queue_files.requests() == (
        [{"kind": "cancel", "body": {"entry_id": entry["id"]}}]
        if command == "cancel"
        else []
    )


def test_a_cancel_of_a_run_whose_experiment_folder_is_gone_takes_it_out(
    experiment, tmp_path
):
    """No record is left to end, so telling the queue is the whole cancel."""
    queue = Queue.local()
    queue.pause()
    entry = _run_entry(experiment, "run_001", "detection")
    queue_files.added_as(runs_store.run_dir(experiment.dir, "run_001"), entry)
    assert queue_store.ask("add", entry, code=code_stand_in.session_copy())["ok"]
    experiment.close()
    lock_stand_in.forget_holds()
    experiment.dir.rename(tmp_path / "unplugged")

    assert _ok("queue", "cancel", entry["id"]) == "cancelled: detection run_001\n"
    assert queue.state().entries == ()


def test_a_cancel_whose_experiment_cannot_be_opened_still_tells_the_queue(
    experiment, no_scheduler
):
    """Every cancel tells the queue first (``DESIGN_PLAN.md`` §6). The run's records
    cannot be written from here, so the command stops with the one line that says why,
    and prints no ``cancelled`` line. But the queue is told, as ``Queue.cancel`` tells
    it in Python, so that nothing more of the run starts on this computer. The command
    used to open the experiment itself first, and stop before the queue heard of it:
    a run cancelled from a terminal could still start."""
    entry = queue_files.listed(_run_entry(experiment, "run_001", "detection"))
    queue_files.write_queue([entry])
    experiment.close()
    lock_stand_in.forget_holds()
    lock_stand_in.other_takes_over(experiment.dir, age=5)

    result = _detail("queue", "cancel", entry["id"])

    assert result.exit_code == 1
    assert result.output.startswith("Error: ")
    assert "cancelled:" not in result.output
    assert queue_files.requests("cancel") == [
        {"kind": "cancel", "body": {"entry_id": entry["id"]}}
    ]


def test_a_one_recording_cancel_whose_experiment_cannot_be_opened_sends_nothing(
    experiment, no_scheduler
):
    """A recording is named by what the experiment calls it, so with the experiment
    closed to this computer there is no recording to name to the queue: the command
    stops with the lock's line and sends nothing. The run goes on on the computer that
    has it."""
    entry = queue_files.listed(_run_entry(experiment, "run_001", "detection"))
    queue_files.write_queue([entry])
    experiment.close()
    lock_stand_in.forget_holds()
    lock_stand_in.other_takes_over(experiment.dir, age=5)

    result = _detail("queue", "cancel", entry["id"], "--recording", "cage_a")

    assert result.exit_code == 1
    assert result.output.startswith(
        "Error: This experiment is in use on other-pc since"
    )
    assert queue_files.requests() == []


def test_a_scheduler_that_does_not_answer_is_one_error_line(
    a_queue_of_two, monkeypatch
):
    """``QueueNotAnsweringError``, raised inside ``Queue.pause_entry``: by entry id
    the request is sent with no experiment opened, and the wait ends in one line."""
    _running, waiting = a_queue_of_two
    with queue_files.no_scheduler_answers(monkeypatch):
        result = _detail("queue", "pause", waiting["id"])
    assert result.exit_code == 1
    log = queue_store.queue_dir() / "scheduler.log"
    assert result.output == (
        "Error: The queue on this computer did not answer. It does what you asked as "
        f"soon as it answers: do not ask again. See {log} for why.\n"
    )
    assert [request["body"] for request in queue_files.requests("pause_entry")] == [
        {"entry_id": waiting["id"]}
    ]


_NOT_SENT = {
    "code_changed": (
        CodeChangedError(codefiles.UPDATED_TEXT),
        f"Error: {codefiles.UPDATED_TEXT}\n",
    ),
    "code_copy": (
        CodeCopyError("Detail's code could not be copied: the disk is full."),
        "Error: Detail's code could not be copied: the disk is full.\n",
    ),
    # A number the root group has a sentence for.
    "no_space": (
        OSError(errno.ENOSPC, "No space left on device", "/queue/requests/r.tmp"),
        f"Error: no space left on the disk while writing {Path('/queue/requests')}. "
        "Free some "
        "space, then try again\n",
    ),
    # One it has none for: the error's own text, not a traceback.
    "io_error": (
        OSError(errno.EIO, "Input/output error", "/queue/requests"),
        "Error: [Errno 5] Input/output error: '/queue/requests'\n",
    ),
}


@pytest.mark.parametrize("case", sorted(_NOT_SENT))
def test_a_one_recording_cancel_that_could_not_be_sent_says_so_and_no_more(
    a_queue_of_two, monkeypatch, case
):
    """``Queue.cancel(..., recording_id=)`` raises when the queue could not be told:
    nothing but the queue keeps one recording of a run from starting, so the
    recording was not cancelled and will still run. One ``Error:`` line and exit 1,
    never a traceback, and never the line that says it was cancelled."""
    error, said = _NOT_SENT[case]
    _running, waiting = a_queue_of_two

    def not_told(entry_id, *, recording_id=None):
        raise error

    monkeypatch.setattr(queue_store, "tell_cancel", not_told)
    result = _detail("queue", "cancel", waiting["id"], "--recording", "cage_b")
    assert result.exit_code == 1
    assert result.output == said
    assert "cancelled" not in result.output and "Traceback" not in result.output


def test_a_queue_error_raised_by_move_is_one_error_line_and_no_traceback(
    a_queue_of_two, monkeypatch
):
    """The idiom of ``tests/test_cli_user_errors.py``: raised from inside the command,
    it reaches the user through the root group, whatever raised it."""
    running, _waiting = a_queue_of_two

    def refuse(self, entry_id, *, by=None, to=None):
        raise QueueRefusedError("The queue is being run by an older Detail.")

    monkeypatch.setattr(Queue, "move", refuse)
    result = _detail("queue", "move", running["id"], "--top")
    assert result.exit_code == 1
    assert result.output == "Error: The queue is being run by an older Detail.\n"
    assert "Traceback" not in result.output


# --------------------------------------------------------------------------- #
# move's four options; set's one
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "options, sent",
    [
        (["--up"], {"by": -1}),
        (["--down"], {"by": 1}),
        (["--top"], {"to": 1}),
        (["--to", "2"], {"to": 2}),
    ],
)
def test_each_move_option_is_one_move(a_queue_of_two, monkeypatch, options, sent):
    running, _waiting = a_queue_of_two
    moves: list = []
    monkeypatch.setattr(
        Queue, "move", lambda self, entry_id, **place: moves.append((entry_id, place))
    )
    assert _ok("queue", "move", running["id"], *options) == (
        "moved: detection run_001\n"
    )
    assert moves == [(running["id"], sent)]


@pytest.mark.parametrize(
    "options",
    [[], ["--up", "--down"], ["--top", "--to", "2"], ["--up", "--top", "--to", "1"]],
    ids=["none", "up_and_down", "top_and_to", "three"],
)
def test_no_move_option_and_two_of_them_are_usage_errors(
    a_queue_of_two, monkeypatch, options
):
    running, _waiting = a_queue_of_two
    moves: list = []
    monkeypatch.setattr(
        Queue, "move", lambda self, entry_id, **place: moves.append(place)
    )
    result = _detail("queue", "move", running["id"], *options)
    assert result.exit_code == 2
    assert "Give exactly one of --up, --down, --top and --to N." in result.output
    assert moves == []


def test_set_takes_its_help_and_its_range_from_the_settings_model():
    field = QueueSettings.model_fields["cpu_slots"]
    shown = " ".join(_ok("queue", "set", "--help").split())
    assert field.description in shown
    assert "1<=x<=64" in shown
    for outside in ("0", "65"):
        result = _detail("queue", "set", "--cpu-slots", outside)
        assert result.exit_code == 2
        assert "is not in the range 1<=x<=64" in result.output
    assert queue_files.requests() == []
    option = next(
        param for param in _queue_commands()["set"].params if param.name == "cpu_slots"
    )
    assert option.help == field.description


# --------------------------------------------------------------------------- #
# the lines every command prints
# --------------------------------------------------------------------------- #
_ONE_CUT_OFF = (
    '1 run was cut off by a restart. Run "detail queue resume" to run it again.\n'
)
_TWO_CUT_OFF = (
    '2 runs were cut off by a restart. Run "detail queue resume" to run them again.\n'
)


def _version() -> tuple[int, str, str]:
    """A command that has nothing to do with the queue: its exit status, its standard
    output and its standard error."""
    result = _detail("version")
    return result.exit_code, result.stdout, result.stderr


def test_every_command_says_on_standard_error_that_a_restart_cut_runs_off(
    experiment, no_scheduler
):
    without = _version()
    assert without[0] == 0 and without[1] and without[2] == ""

    first = _cut_off(_run_entry(experiment, "run_001", "detection"))
    waiting = queue_files.listed(_run_entry(experiment, "run_002", "tracking"))
    queue_files.write_queue([first, waiting])
    # Once, on standard error; standard output and the exit status are as without it.
    assert _version() == (without[0], without[1], _ONE_CUT_OFF)

    second = _cut_off(_run_entry(experiment, "run_003", "embedding"))
    queue_files.write_queue([first, waiting, second])
    assert _version() == (without[0], without[1], _TWO_CUT_OFF)
    # A queue command says it too, before its own output.
    listed = _detail("queue", "list")
    assert listed.stderr == _TWO_CUT_OFF
    assert listed.stdout.startswith(
        "Queue: running. 0 running, 1 waiting. 2 runs were cut off by a restart.\n"
    )
    assert no_scheduler, "reading the notice started nothing; the queue command did"


def test_no_line_when_no_run_was_cut_off_or_the_queue_cannot_be_read(
    experiment, no_scheduler, monkeypatch
):
    without = _version()
    assert without[2] == ""
    # No queue folder.
    assert not (queue_store.queue_dir(create=False)).exists()
    # An empty queue.
    queue_files.write_queue([])
    assert _version() == without
    # A queue the user paused, and a run the user paused: neither is announced.
    waiting = queue_files.listed(
        _run_entry(experiment, "run_001", "detection"),
        paused=True,
        paused_reason="user",
    )
    queue_files.write_queue(
        [waiting],
        paused=True,
        paused_reason="user",
        paused_at="2026-01-01T00:00:00Z",
    )
    assert _version() == without
    # A queue file that cannot be read.
    queue_files.spoil_queue()
    assert _version() == without

    # A computer whose id cannot be read.
    def no_id():
        raise experiment_lock.ComputerIdError("this computer's id cannot be read")

    with monkeypatch.context() as patch:
        patch.setattr(experiment_lock, "computer_id", no_id)
        assert _version() == without
    assert no_scheduler == []


def test_the_queue_put_back_line_is_printed_while_rebuilt_at_is_set(no_scheduler):
    without = _version()
    queue_files.write_queue([], rebuilt_at="2026-01-01T09:30:00Z")
    code, out, err = _version()
    assert (code, out) == without[:2]
    assert err == Queue.local().rebuilt_notice() + "\n"
    assert err.startswith(
        "The queue's file could not be read and was put back as it was at "
    )
    assert err.endswith("A run added after that is not in the queue: add it again.\n")
    # No earlier copy: the scheduler started from nothing, and said so.
    queue_files.write_queue(
        [], rebuilt_at="2026-01-01T09:30:00Z", rebuilt_from_nothing=True
    )
    assert _version()[2] == (
        "The queue's file could not be read, and no earlier copy of it was found. "
        "Runs that were waiting are not in the queue: add them again.\n"
    )
    # And not after.
    queue_files.write_queue([])
    assert _version() == without


def test_both_lines_are_printed_when_both_apply(experiment, no_scheduler):
    cut = _cut_off(_run_entry(experiment, "run_001", "detection"))
    queue_files.write_queue([cut], rebuilt_at="2026-01-01T09:30:00Z")
    lines = _version()[2].splitlines()
    assert len(lines) == 2
    assert lines[0] + "\n" == _ONE_CUT_OFF
    assert lines[1] == Queue.local().rebuilt_notice()


# --------------------------------------------------------------------------- #
# the commands that run a model in their own process
# --------------------------------------------------------------------------- #
def _all_commands(group: click.Group = cli.main, prefix: str = ""):
    for name, command in group.commands.items():
        path = f"{prefix} {name}".strip()
        if isinstance(command, click.Group):
            yield from _all_commands(command, path)
        else:
            yield path, command


def _queue_that_cannot_be_told(monkeypatch, *, hello=None, bye=None) -> list[str]:
    """Stand in for ``Queue.hello`` and ``Queue.bye``: each raises what it is given,
    or is sent. Returns the list each call is noted in."""
    said: list[str] = []

    def said_hello(self, kind: str) -> None:
        said.append("hello")
        if hello is not None:
            raise hello

    def said_bye(self) -> None:
        said.append("bye")
        if bye is not None:
            raise bye

    monkeypatch.setattr(Queue, "hello", said_hello)
    monkeypatch.setattr(Queue, "bye", said_bye)
    return said


_CANNOT_SEND = [
    OSError(errno.ENOSPC, "No space left on device"),
    experiment_lock.ComputerIdError("this computer's id cannot be read"),
]


@pytest.mark.parametrize("error", _CANNOT_SEND)
def test_a_tool_runs_when_the_queue_cannot_be_told_it_started(
    monkeypatch, capsys, error
):
    """Telling the queue is a hint, not a gate: without it the queue takes the tool's GPU
    memory for another program's and queued runs wait, which errs on the safe side. So
    the tool runs, with one warning line on standard error and nothing on standard
    output. It used to stop with an error and not run. The closing message is not sent:
    there is nothing to take back."""
    from detail import cli_queue

    said = _queue_that_cannot_be_told(monkeypatch, hello=error)
    ran = []
    with cli_queue.interactive_tool():
        ran.append(True)

    assert ran == [True]
    assert said == ["hello"]
    out = capsys.readouterr()
    assert out.out == ""
    assert out.err.splitlines() == [
        cli_queue.COULD_NOT_SAY_STARTED.format(reason=error)
    ]
    assert not out.err.startswith("Error:")


@pytest.mark.parametrize("error", _CANNOT_SEND)
def test_a_tool_that_finished_is_not_failed_by_the_closing_message(
    monkeypatch, capsys, error
):
    """The tool ran and ended well, and then the queue could not be told it stopped.
    That is one warning line, not an error after a success: the queue drops a process
    that is gone by itself."""
    from detail import cli_queue

    said = _queue_that_cannot_be_told(monkeypatch, bye=error)
    with cli_queue.interactive_tool():
        pass

    assert said == ["hello", "bye"]
    out = capsys.readouterr()
    assert out.out == ""
    assert out.err.splitlines() == [
        cli_queue.COULD_NOT_SAY_STOPPED.format(reason=error)
    ]


@pytest.mark.parametrize(
    "ending", [RuntimeError("the tool's own"), KeyboardInterrupt()]
)
def test_a_bye_that_fails_does_not_take_the_place_of_the_tools_own_error(
    monkeypatch, capsys, ending
):
    """The tool failed (or Ctrl-C), and then the queue could not be told it stopped. The
    error the user needs is the tool's: a ``bye`` that raised inside ``finally`` used to
    replace it, so a prompt test that failed said "No space left on device" and not
    why."""
    from detail import cli_queue

    said = _queue_that_cannot_be_told(
        monkeypatch, bye=OSError(errno.ENOSPC, "No space left on device")
    )
    with pytest.raises(type(ending)) as raised:
        with cli_queue.interactive_tool():
            raise ending
    assert raised.value is ending
    assert said == ["hello", "bye"]  # the bye was still tried
    assert len(capsys.readouterr().err.splitlines()) == 1  # and said, once


@pytest.mark.parametrize("when", ["hello", "bye"])
def test_any_other_error_of_telling_the_queue_still_stops_the_command(
    monkeypatch, when
):
    """The negative case. Only an error that means "the message could not be sent" is
    passed over. Anything else is a fault in Detail, and a fault that is passed over is
    a fault nobody hears of."""
    from detail import cli_queue

    _queue_that_cannot_be_told(monkeypatch, **{when: RuntimeError("a bug")})
    with pytest.raises(RuntimeError, match="a bug"):
        with cli_queue.interactive_tool():
            pass


def test_the_three_interactive_commands_say_hello_through_the_one_context_manager():
    """§6 *Interactive tools* names the commands that run a model in their own
    process. Each tells the queue through ``cli_queue.interactive_tool``, and no command
    calls ``Queue.hello`` or ``bye`` itself: what a command does when the queue cannot
    be told is decided in that one place. What each sends, and when, is in the test
    file of each command (``queue_files.assert_hello_then_bye``)."""
    sources = {
        path: inspect.getsource(command.callback) for path, command in _all_commands()
    }
    assert len(sources) > 100, "the click tree was not walked"
    through = {
        path for path, source in sources.items() if "interactive_tool(" in source
    }
    assert through == {
        "detection prompt-test",
        "keypoints test",
        "tools quick-segment",
    }
    by_hand = {
        path
        for path, source in sources.items()
        if re.search(r"\.(hello|bye)\(", source)
    }
    assert by_hand == set()


# --------------------------------------------------------------------------- #
# through a real scheduler
# --------------------------------------------------------------------------- #
@pytest.fixture
def stand_in(tmp_path, monkeypatch) -> dict:
    """The stand-in runner, on the import path of every process this test's queue
    starts. Returns the ``launch`` of an entry whose worker imports it."""
    folder = queue_stand_in.write_job_runner(tmp_path / "stand_ins")
    monkeypatch.setenv(
        "PYTHONPATH", code_stand_in.path_with(folder, os.environ.get("PYTHONPATH"))
    )
    return queue_stand_in.launch((queue_stand_in.JOB_RUNNER,))


def _add(experiment, launch: dict, run_id: str, *, gpus: int = 0) -> tuple[dict, Path]:
    """Add a stand-in job that runs until its ``hold`` file is removed. Returns its
    entry and its run directory."""
    entry = queue_stand_in.job_entry(
        experiment.dir, run_id=run_id, gpus_wanted=gpus, launch_=launch
    )
    run_dir = queue_stand_in.prepare_job(entry, hold=True)
    answer = queue_store.ask("add", entry, code=code_stand_in.session_copy())
    assert answer["ok"], answer
    return entry, run_dir


def _piece(entry: dict) -> dict | None:
    """The one piece of a job's entry as the queue has it now; ``None`` once the entry
    has left."""
    queue = queue_store.read_queue()
    if queue_stand_in.entry_of(queue, entry["id"]) is None:
        return None
    return queue_stand_in.piece_of(queue, entry["id"])


def _wait_running(entry: dict, run_dir: Path) -> None:
    queue_stand_in.wait_queue(
        lambda q: queue_stand_in.entry_of(q, entry["id"]) is not None
        and queue_stand_in.piece_of(q, entry["id"])["state"] == "running",
        f"{entry['steps'][0]['run_id']} to run",
    )
    code_stand_in.until((run_dir / "told.json").exists, "its runner to start")


def _let_finish(entry: dict, run_dir: Path) -> None:
    (run_dir / "hold").unlink()
    queue_stand_in.wait_queue(
        lambda q: queue_stand_in.entry_of(q, entry["id"]) is None,
        f"{run_dir.name} to finish",
    )
    assert rundir.read_status(run_dir) == rundir.JobStatus.COMPLETE


def _order(names: dict[str, str]) -> str:
    return "".join(names[entry.id] for entry in Queue.local().state().entries)


def test_pause_and_resume_of_the_queue_and_of_one_run(
    experiment, stand_in, monkeypatch, tmp_path
):
    """As ``Queue.pause``, ``resume``, ``pause_entry`` and ``resume_entry`` leave the
    queue: the one run by its entry id, then by its run id with ``--experiment``."""
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0))
    running, running_dir = _add(experiment, stand_in, "an_01", gpus=1)
    _wait_running(running, running_dir)
    waiting, waiting_dir = _add(experiment, stand_in, "an_02", gpus=1)
    queue = Queue.local()

    assert _ok("queue", "pause") == "paused the queue\n"
    state = queue.state()
    assert state.paused_reason == "user"
    assert state.headline == "Queue is paused. 1 waiting."
    assert queue.entry(waiting["id"]).waiting_for == (
        "queue_paused",
        "waiting: the queue is paused",
    )
    assert _piece(running)["state"] == "running"  # nothing is stopped midway
    assert _ok("queue", "resume") == "resumed the queue\n"
    assert queue.state().paused_reason is None

    for named in ([waiting["id"]], ["an_02", "--experiment", experiment.dir]):
        assert _ok("queue", "pause", *named) == "paused: analysis an_02\n"
        listed = queue.entry(waiting["id"])
        assert (listed.paused, listed.paused_reason, listed.state) == (
            True,
            "user",
            "paused",
        )
        assert queue.state().paused_reason is None  # the queue itself is not
        assert _ok("queue", "resume", *named) == "resumed: analysis an_02\n"
        listed = queue.entry(waiting["id"])
        assert (listed.paused, listed.paused_reason) == (False, None)
        assert listed.waiting_for == ("gpu", "waiting for a GPU")

    _let_finish(running, running_dir)
    _wait_running(waiting, waiting_dir)
    _let_finish(waiting, waiting_dir)


def test_move_gives_the_order_the_queue_then_lists(
    experiment, stand_in, monkeypatch, tmp_path
):
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0))
    Queue.local().pause()
    added = [_add(experiment, stand_in, f"an_0{n}", gpus=1)[0] for n in (1, 2, 3)]
    a, b, c = added
    names = {a["id"]: "a", b["id"]: "b", c["id"]: "c"}
    assert _order(names) == "abc"

    assert _ok("queue", "move", c["id"], "--up") == "moved: analysis an_03\n"
    assert _order(names) == "acb"
    _ok("queue", "move", a["id"], "--down")
    assert _order(names) == "cab"
    _ok("queue", "move", b["id"], "--top")
    assert _order(names) == "bca"
    _ok("queue", "move", b["id"], "--to", "2")
    assert _order(names) == "cba"
    # By run id, and a position past the end is the end.
    _ok("queue", "move", "an_03", "--experiment", experiment.dir, "--to", "99")
    assert _order(names) == "bac"


def test_remove_leaves_nothing_and_cancel_ends_a_recording_then_the_run(
    experiment,
):
    """``remove`` of a new run's entry: the entry and the run's record are gone.
    ``cancel --recording <name>``: that recording's piece is cancelled, and the entry
    stays for the other. ``cancel``: the entry leaves, and the run's record stays,
    cancelled."""
    queue = Queue.local()
    queue.pause()
    analysis_dir = queue_files.job_run(experiment, "analysis", "analysis_001")
    new = queue_files.job_entry(experiment, "analysis", "analysis_001")
    queue_files.added_as(analysis_dir, new)
    run = _run_entry(experiment, "run_001", "tracking")
    queue_files.added_as(runs_store.run_dir(experiment.dir, "run_001"), run)
    for entry in (new, run):
        assert queue_store.ask("add", entry, code=code_stand_in.session_copy())["ok"]

    removed = _ok("queue", "remove", "analysis_001", "--experiment", experiment.dir)
    assert removed == "removed from the queue: analysis analysis_001\n"
    assert queue.find(experiment.dir, "analysis_run", "analysis_001") is None
    assert not analysis_dir.exists()

    one = _ok("queue", "cancel", run["id"], "--recording", "cage_b")
    assert one == "cancelled: tracking run_001, recording cage_b\n"
    pieces = {
        piece.recording_id: piece.state
        for piece in queue.entry(run["id"]).steps[0].pieces
    }
    assert pieces == {"recording_001": "waiting", "recording_002": "cancelled"}

    whole = _ok("queue", "cancel", "run_001", "--experiment", experiment.dir)
    assert whole == "cancelled: tracking run_001\n"
    assert queue.find(experiment.dir, "run", "run_001") is None
    assert runs_store.read_run(experiment.dir, "run_001")["status"] == "cancelled"


def test_start_anyway_asks_first_and_no_sends_nothing(
    experiment, stand_in, monkeypatch, tmp_path
):
    another_program = queue_files.dead_pid()
    busy = gpu_readings.gpu(0, used=20 * GIB, processes=((another_program, 20 * GIB),))
    gpu_readings.use(monkeypatch, tmp_path, busy)
    queue = Queue.local()
    wanted, wanted_dir = _add(experiment, stand_in, "an_01", gpus=1)
    queue_stand_in.wait_queue(
        lambda q: (
            queue_stand_in.entry_of(q, wanted["id"]).get("waiting_for") or {}
        ).get("code")
        == "gpu_other",
        "an_01 to wait for the GPU another program uses",
    )
    sent: list[str] = []
    ask = queue_store.ask

    def keep(kind, *args, **kwargs):
        sent.append(kind)
        return ask(kind, *args, **kwargs)

    monkeypatch.setattr(queue_store, "ask", keep)

    # It asks, with the GPU's number and its two figures. No: nothing is sent.
    no = _detail("queue", "start-anyway", wanted["id"], answer="n\n")
    assert no.exit_code == 1
    assert no.output.startswith(
        "GPU 0 is being used by another program (20.0 of 48.0 GB in use). Starting "
        "analysis there may make it, or the other program, run out of memory. Start "
        "anyway? [y/N]: "
    )
    assert sent == [] and queue.entry(wanted["id"]).use_busy_gpus is False
    assert _piece(wanted)["state"] == "waiting"

    # --yes asks nothing.
    yes = _detail(
        "queue", "start-anyway", "an_01", "--experiment", experiment.dir, "--yes"
    )
    assert yes.exit_code == 0, yes.output
    assert yes.output == "start anyway: analysis an_01\n"
    assert sent == ["start_anyway"]
    _wait_running(wanted, wanted_dir)
    assert _piece(wanted)["gpus"] == [0]
    assert queue.entry(wanted["id"]).use_busy_gpus is True
    _let_finish(wanted, wanted_dir)

    # A run in a paused queue, on that same GPU: a pause is the user's own word, so
    # there is no question, and nothing is sent without one.
    queue.pause()
    other, _other_dir = _add(experiment, stand_in, "an_02", gpus=1)
    assert queue.entry(other["id"]).waiting_for[0] == "queue_paused"
    del sent[:]
    paused = "Error: The queue is paused. Resume it first.\n"
    refused = _detail("queue", "start-anyway", other["id"])
    assert (refused.exit_code, refused.output) == (1, paused)
    assert sent == [] and queue.entry(other["id"]).use_busy_gpus is False
    # With --yes the scheduler refuses it in the same words.
    refused = _detail("queue", "start-anyway", other["id"], "--yes")
    assert (refused.exit_code, refused.output) == (1, paused)
    assert sent == ["start_anyway"]
    assert queue.entry(other["id"]).use_busy_gpus is False
    # A run that needs no GPU.
    no_gpu, _no_gpu_dir = _add(experiment, stand_in, "an_03")
    queue.pause_entry(other["id"])  # it would take the GPU at the resume, or not
    queue.pause_entry(no_gpu["id"])
    queue.resume()
    del sent[:]
    refused = _detail("queue", "start-anyway", no_gpu["id"], "--yes")
    assert (refused.exit_code, refused.output) == (
        1,
        "Error: analysis is paused. Resume it first.\n",
    )
    assert queue.entry(no_gpu["id"]).use_busy_gpus is False


def test_start_anyway_of_a_run_that_waits_for_no_gpu_says_so(no_scheduler, experiment):
    entry = queue_files.listed(_run_entry(experiment, "run_001", "detection"))
    queue_files.write_queue([entry])
    refused = _detail("queue", "start-anyway", entry["id"])
    assert (refused.exit_code, refused.output) == (
        1,
        f"Error: {entry['label']} is not waiting for a GPU that another program is "
        "using.\n",
    )
    assert queue_files.requests() == []


def test_the_answer_goes_with_the_gpu_the_question_named(
    no_scheduler, experiment, monkeypatch
):
    """The queue may name another GPU by the time the user answers: a yes is for the one
    they read about."""
    entry = queue_files.listed(_run_entry(experiment, "run_001", "detection"))
    queue_files.write_queue([{**entry, "start_anyway_gpu": 2}])
    sent = []
    monkeypatch.setattr(
        Queue, "start_anyway", lambda self, entry_id, gpu: sent.append((entry_id, gpu))
    )
    yes = _detail("queue", "start-anyway", entry["id"], answer="y\n")
    assert yes.exit_code == 0, yes.output
    assert "GPU 2 is being used by another program." in yes.output
    assert sent == [(entry["id"], 2)]


def test_remove_finishes_what_was_left_half_done_and_show_says_it(experiment):
    """A removal that stopped after the queue had marked the run."""
    queue = Queue.local()
    queue.pause()
    analysis_dir = queue_files.job_run(experiment, "analysis", "analysis_001")
    entry = queue_files.job_entry(experiment, "analysis", "analysis_001")
    queue_files.added_as(analysis_dir, entry)
    assert queue_store.ask("add", entry, code=code_stand_in.session_copy())["ok"]
    assert queue_store.ask("remove", {"entry_id": entry["id"]})["ok"]

    shown = _ok("queue", "show", entry["id"])
    assert "  status: being removed\n" in shown
    assert " 1 being removed." in _ok("queue", "list")
    assert analysis_dir.exists()
    removed = _ok("queue", "remove", entry["id"])
    assert removed == "removed from the queue: analysis analysis_001\n"
    assert not analysis_dir.exists() and queue.state().entries == ()


def test_remove_of_a_run_whose_experiment_folder_is_gone_takes_it_out(
    experiment, tmp_path
):
    """There is nothing to undo then, and nothing else takes the run out of the list."""
    queue = Queue.local()
    queue.pause()
    entry = queue_files.job_entry(experiment, "analysis", "analysis_001")
    queue_files.added_as(
        queue_files.job_run(experiment, "analysis", "analysis_001"), entry
    )
    assert queue_store.ask("add", entry, code=code_stand_in.session_copy())["ok"]
    experiment.close()
    lock_stand_in.forget_holds()
    experiment.dir.rename(tmp_path / "unplugged")

    removed = _ok("queue", "remove", entry["id"])
    assert removed == "removed from the queue: analysis analysis_001\n"
    assert queue.state().entries == ()


def test_start_anyway_answered_yes_sends_it(
    experiment, stand_in, monkeypatch, tmp_path
):
    another_program = queue_files.dead_pid()
    busy = gpu_readings.gpu(0, used=20 * GIB, processes=((another_program, 20 * GIB),))
    gpu_readings.use(monkeypatch, tmp_path, busy)
    wanted, wanted_dir = _add(experiment, stand_in, "an_01", gpus=1)
    queue_stand_in.wait_queue(
        lambda q: (
            queue_stand_in.entry_of(q, wanted["id"]).get("waiting_for") or {}
        ).get("code")
        == "gpu_other",
        "an_01 to wait for the GPU another program uses",
    )
    yes = _detail("queue", "start-anyway", wanted["id"], answer="y\n")
    assert yes.exit_code == 0, yes.output
    assert yes.output.endswith("start anyway: analysis an_01\n")
    _wait_running(wanted, wanted_dir)
    _let_finish(wanted, wanted_dir)


def test_set_changes_the_setting():
    """The suite's computer has four cores, so two slots."""
    queue = Queue.local()
    assert queue.state().cpu_slots == 2
    assert _ok("queue", "set", "--cpu-slots", "3") == "cpu slots: 3\n"
    assert queue.state().cpu_slots == 3
