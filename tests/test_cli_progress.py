"""The CLI's progress bars must not invent a number, and say why a queued run waits.

Split out of test_cli.py so it appends at the end of its own file: several branches add
CLI tests at once, and two appends to one file conflict for no reason.

**A run that waits in the job queue (#285).** Every launch adds its run to the queue and
returns, and the run starts when the scheduler gives it a GPU or a slot. A command that
went straight to its bar would then sit on an empty line for as long as the run waits,
which looks exactly like a hang. So each progress driver first prints the queue's waiting
text whenever it changes (``cli._wait_in_queue``), and ``process list`` and ``process
status`` show it beside a ``pending`` run. The second half of this file holds that, and
``--no-wait``: the flag on the eight commands that queue a processing run, which returns
once the run is queued. The same through a real scheduler is
``tests/test_cli_one_recording.py``.
"""

import click
import pytest
from click.testing import CliRunner

import detail.cli as cli_mod
from detail.api._runner_modules import PIPELINE_RUNNERS
from detail.api.experiment import Experiment
from detail.api.recording import Recording
from detail.api.recording import RecordingRun
from detail.cli_queue import NO_WAIT_HELP
from detail.core.dataclasses import DetectionProgressEvent
from detail.core.dataclasses import DistillProgress
from detail.core.dataclasses import LabelingProgressEvent
from detail.core.dataclasses import ProcessingProgress
from detail.core.dataclasses import TrainingProgressEvent
from detail.executor.runners import import_runner_modules
from detail.storage import queue_store
from detail.storage import runs as runs_store
from tests import queue_files
from tests import queue_stand_in


# --- progress truth in the CLI bars ----------------------------------------- #
class _FakeBar:
    """Records what the driver does to its bar. tqdm is a rendering library, not storage —
    stubbing it here is how we observe the driver's decisions."""

    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.total = kwargs.get("total")
        self.n = 0
        self.resets = []
        self.postfix = ""
        _FakeBar.instances.append(self)

    def reset(self, total=None):
        self.resets.append(total)
        self.total = total
        self.n = 0

    def write(self, *a, **k):
        pass

    def set_postfix_str(self, s, refresh=False):
        self.postfix = s

    def refresh(self):
        pass

    def close(self):
        pass


class _FakeRun:
    id = "run_001"
    status = "complete"
    error = None
    waiting = None  # it has started: every handle says so, or says why it waits

    def __init__(self, events):
        self._events = events

    def progress(self):
        return iter(self._events)

    def wait(self):
        return self

    def cancel(self):
        pass


@pytest.fixture
def fake_bars(monkeypatch):
    _FakeBar.instances = []
    import detail.cli as cli_mod

    monkeypatch.setattr(cli_mod.tqdm, "tqdm", _FakeBar)
    return _FakeBar.instances


def test_the_bar_resets_when_the_unit_changes(fake_bars):
    """A multi-recording analysis run restarts its frame counter per recording. Only moving
    `total` left tqdm dividing recording 2's count by the whole run's clock, which printed
    remaining times like 266:07:21."""
    from detail.cli import _stream_progress
    from detail.core.dataclasses import LabelingProgressEvent

    events = [
        LabelingProgressEvent(50, 100, 0, 1, 5.0, None, "recording 1"),
        LabelingProgressEvent(10, 40, 0, 1, 9.0, None, "recording 2"),  # a new unit
    ]
    _stream_progress(_FakeRun(events), "analysis")

    assert fake_bars[0].resets == [40], "the bar must restart its clock on a new unit"


def test_the_distill_bar_does_not_print_its_own_remaining(fake_bars):
    """`n` is the stage-weighted fraction, not a count of work, so tqdm's rate estimate over
    it re-derives the ~5x under-report PR #171 removed — printed next to the correct eta=.
    """
    from detail.cli import _stream_distill_progress
    from detail.core.dataclasses import DistillProgress

    events = [
        DistillProgress(
            phase="training",
            stage_index=1,
            stage_count=2,
            inner_fraction=0.14,
            overall_fraction=0.527,
            elapsed_s=1238.0,
            eta_s=5332.0,
            message="epoch 14/100",
        )
    ]
    _stream_distill_progress(_FakeRun(events), "distill")

    fmt = fake_bars[0].kwargs.get("bar_format") or ""
    assert "{remaining}" not in fmt and "remaining" not in fmt
    assert "eta=5332s" in fake_bars[0].postfix  # the runner's number is still shown


# --------------------------------------------------------------------------- #
# A queued run: the waiting text, then the bar (#285)
# --------------------------------------------------------------------------- #
_GPU = "waiting for a GPU"
_SAME_RECORDING = "waiting for run_003, which runs detection on the same recording"


class _QueuedRun(_FakeRun):
    """A run that waits in the queue. ``waiting`` gives each of ``texts`` in turn, one
    each time it is asked, then ``None``: the run has started. ``seen`` is what the
    driver did, in order."""

    def __init__(self, texts, events, seen):
        super().__init__(events)
        self._texts = list(texts)
        self._seen = seen

    @property
    def waiting(self):
        text = self._texts.pop(0) if self._texts else None
        self._seen.append(("asked", text))
        return text

    def progress(self):
        self._seen.append(("streamed", None))
        return iter(self._events)


class _Clock:
    """Stands in for the ``time`` module where the drivers read it: a sleep returns at
    once and is written down."""

    def __init__(self, seen):
        self._seen = seen

    def sleep(self, seconds):
        self._seen.append(("slept", seconds))


_ONE_EVENT = {
    "_stream_progress": LabelingProgressEvent(50, 100, 0, 1, 5.0, None, "labeling"),
    "_stream_processing_progress": ProcessingProgress(
        0, 1, "s1", DetectionProgressEvent(0, 1, 5, 10, 1.0, None), elapsed_s=1.0
    ),
    "_stream_training_progress": TrainingProgressEvent(1, 10, {}, 1.0, None),
    "_stream_distill_progress": DistillProgress(
        phase="training",
        stage_index=1,
        stage_count=2,
        inner_fraction=0.1,
        overall_fraction=0.5,
        elapsed_s=1.0,
        eta_s=None,
        message="epoch 1/10",
    ),
}


@pytest.mark.parametrize("driver", sorted(_ONE_EVENT))
def test_a_driver_prints_a_queued_runs_waiting_text_when_it_changes_then_the_bar(
    driver, fake_bars, monkeypatch, capsys
):
    """Asked five times, half a second apart; printed twice, once for each text; and
    nothing is streamed and no bar is drawn until the queue says the run has started."""
    seen = []
    monkeypatch.setattr(cli_mod, "time", _Clock(seen))
    run = _QueuedRun(
        [_GPU, _GPU, _SAME_RECORDING, _SAME_RECORDING], [_ONE_EVENT[driver]], seen
    )

    getattr(cli_mod, driver)(run, "detection")

    assert seen == [
        ("asked", _GPU),
        ("slept", 0.5),
        ("asked", _GPU),
        ("slept", 0.5),
        ("asked", _SAME_RECORDING),
        ("slept", 0.5),
        ("asked", _SAME_RECORDING),
        ("slept", 0.5),
        ("asked", None),
        ("streamed", None),
    ]
    printed = capsys.readouterr()
    assert printed.err.splitlines() == [
        f"  detection: {_GPU}",
        f"  detection: {_SAME_RECORDING}",
    ]
    assert printed.out == ""  # standard output stays for the command's own lines
    assert len(fake_bars) == 1  # then the bar, as for any run


@pytest.mark.parametrize("driver", sorted(_ONE_EVENT))
def test_a_run_that_does_not_wait_prints_nothing_before_its_bar(
    driver, fake_bars, monkeypatch, capsys
):
    seen = []
    monkeypatch.setattr(cli_mod, "time", _Clock(seen))
    getattr(cli_mod, driver)(_QueuedRun([], [_ONE_EVENT[driver]], seen), "detection")
    assert seen == [("asked", None), ("streamed", None)]
    assert capsys.readouterr().err == ""


class _InterruptedWhileItWaits(_FakeRun):
    """A queued run whose user presses Ctrl-C while the driver waits for it to start."""

    cancelled = False
    streamed = False

    def __init__(self, owns_worker):
        super().__init__([])
        self.owns_worker = owns_worker

    @property
    def waiting(self):
        raise KeyboardInterrupt

    def progress(self):
        self.streamed = True
        return iter(())

    def cancel(self):
        self.cancelled = True


@pytest.mark.parametrize("driver", sorted(_ONE_EVENT))
def test_ctrl_c_while_a_run_waits_is_ctrl_c_during_the_bar(driver, capsys):
    """The wait is inside the driver's own ``try``: a run this process launched is
    cancelled while it waits, as it is during its bar, and is never streamed."""
    run = _InterruptedWhileItWaits(owns_worker=True)
    with pytest.raises(click.Abort):
        getattr(cli_mod, driver)(run, "detection")
    assert run.cancelled and not run.streamed
    assert (
        "detection: interrupted — cancelling run 'run_001'" in capsys.readouterr().err
    )


@pytest.mark.parametrize(
    "driver",
    sorted(set(_ONE_EVENT) - {"_stream_training_progress"}),  # it always cancels
)
def test_ctrl_c_while_an_attached_run_waits_lets_go_of_it(driver, capsys):
    run = _InterruptedWhileItWaits(owns_worker=False)
    getattr(cli_mod, driver)(run, "detection")  # returns: detaching is a normal exit
    assert not run.cancelled and not run.streamed
    assert "detached — run 'run_001' continues" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# --no-wait: on the eight commands that queue a processing run, and no other
# --------------------------------------------------------------------------- #
def _commands(group: click.Group, path: tuple[str, ...] = ()):
    for name, command in group.commands.items():
        here = (*path, name)
        if isinstance(command, click.Group):
            yield from _commands(command, here)
        else:
            yield " ".join(here), command


#: Every route to a command with ``--no-wait``. Eight commands: ``keypoints detect`` and
#: ``keypoints track`` are ``process keypoint_detect`` and ``process keypoint_track``,
#: one definition registered twice.
NO_WAIT_COMMANDS = {
    "detection run",
    "tracking run",
    "embedding run",
    "process detection",
    "process tracking",
    "process embedding",
    "process keypoint_detect",
    "process keypoint_track",
    "keypoints detect",
    "keypoints track",
}


def _no_wait_options(root: click.Group) -> dict:
    return {
        path: param
        for path, command in _commands(root)
        for param in command.params
        if "--no-wait" in getattr(param, "opts", ())
    }


def test_no_wait_is_on_the_eight_commands_and_no_other_with_one_help_text():
    found = _no_wait_options(cli_mod.main)
    assert set(found) == NO_WAIT_COMMANDS
    commands = dict(_commands(cli_mod.main))
    assert len({id(commands[path]) for path in found}) == 8
    assert NO_WAIT_HELP == (
        "Return once the run is queued; it waits and runs without this command. Follow "
        'it with "detail process attach" or "detail queue show".'
    )
    for path, option in found.items():
        assert (option.is_flag, option.default, option.name) == (
            True,
            False,
            "no_wait",
        ), path
        assert option.help == NO_WAIT_HELP, path


def test_the_walk_finds_a_no_wait_planted_on_another_command():
    @click.group()
    def planted():
        pass

    @planted.command("run")
    @click.option("--no-wait", "no_wait", is_flag=True, help="Do not wait.")
    def run(no_wait):
        pass

    found = _no_wait_options(planted)
    assert set(found) == {"run"} and found["run"].help != NO_WAIT_HELP


class _Launched:
    """What a stood-in launch returns: a run still ``pending`` in the queue (``queued``),
    or one that ran in no time. ``followed`` says whether the command went on to follow
    it.

    A driver asks ``waiting`` first, and is told the run has started. So a command that
    follows a queued run it was told not to wait for comes to its end and fails its test
    on the ``pending`` status, where a run that went on waiting would hang the test."""

    id = "run_014"
    processing_run_id = "run_014"
    error = None
    owns_worker = True

    def __init__(self, queued: bool) -> None:
        self.followed = False
        self.status = "pending" if queued else "complete"

    @property
    def waiting(self):
        self.followed = True
        return None

    def progress(self):
        self.followed = True
        return iter(())

    def wait(self):
        self.followed = True
        return self

    def cancel(self):
        raise AssertionError("the command cancelled the run")


_RECORDING = ("--recording", "recording_001")

#: command -> (the launch method it calls, its arguments, the line it prints once the
#: run is queued).
_NO_WAIT_CASES = {
    "detection run": (
        (Recording, "run_detection"),
        (*_RECORDING, "--model", "m"),
        "queued detection for recording_001: run_014",
    ),
    "tracking run": (
        (Recording, "run_tracking"),
        (*_RECORDING, "--detection", "det_01"),
        "queued tracking for recording_001: run_014",
    ),
    "embedding run": (
        (Recording, "run_embedding"),
        (*_RECORDING, "--tracking", "track_01", "--tracks", "0", "--model", "m"),
        "queued embedding for recording_001: run_014",
    ),
    "process detection": (
        (Experiment, "run_processing"),
        (*_RECORDING, "--model", "m"),
        "queued processing run: run_014",
    ),
    "process tracking": (
        (Experiment, "run_processing"),
        (*_RECORDING, "--detection", "det_01"),
        "queued processing run: run_014",
    ),
    "process embedding": (
        (Experiment, "run_processing"),
        (*_RECORDING, "--tracking", "track_01", "--tracks", "0", "--model", "m"),
        "queued processing run: run_014",
    ),
    "process keypoint_detect": (
        (Experiment, "run_processing"),
        (*_RECORDING, "--model", "m", "--detection", "det_01"),
        "queued processing run: run_014",
    ),
    "process keypoint_track": (
        (Experiment, "run_processing"),
        (*_RECORDING, "--detect", "kd_01"),
        "queued processing run: run_014",
    ),
}


def _invoke_with_a_stood_in_launch(command, queued, extra, experiment_dir, monkeypatch):
    """Run ``command`` with its launch stood in at the API method the command calls, so
    nothing is checked or queued: what is under test is what the command does with the
    handle it gets back."""
    (owner, method), arguments, line = _NO_WAIT_CASES[command]
    launched = _Launched(queued)
    monkeypatch.setattr(owner, method, lambda *args, **kwargs: launched)
    # `embedding run` sizes its canvas from the tracking run before it launches.
    monkeypatch.setattr(Recording, "resolve_constructor", lambda *a, **k: None)
    result = CliRunner().invoke(
        cli_mod.main,
        [*command.split(), "--experiment", str(experiment_dir), *arguments, *extra],
    )
    return result, launched, line


def test_the_cases_are_the_eight_commands():
    assert set(_NO_WAIT_CASES) | {"keypoints detect", "keypoints track"} == (
        NO_WAIT_COMMANDS
    )


@pytest.mark.parametrize("command", sorted(_NO_WAIT_CASES))
def test_no_wait_returns_0_with_the_run_still_queued(
    command, experiment_dir, recording_dir, monkeypatch
):
    """The run is still pending when the command returns. The command prints the queued
    line and returns 0 without asking the handle anything more: no waiting text, no bar,
    no last status line, and no cancel."""
    result, launched, line = _invoke_with_a_stood_in_launch(
        command, True, ["--no-wait"], experiment_dir, monkeypatch
    )
    assert result.exit_code == 0, result.output
    assert result.output.splitlines() == [line]
    assert not launched.followed
    assert launched.status == "pending"


@pytest.mark.parametrize("command", sorted(_NO_WAIT_CASES))
def test_without_no_wait_the_same_command_follows_its_run(
    command, experiment_dir, recording_dir, monkeypatch
):
    """The other half: the stand-in is the handle the command follows. Without the flag
    it prints the same queued line, then follows the run to its last status line."""
    result, launched, line = _invoke_with_a_stood_in_launch(
        command, False, [], experiment_dir, monkeypatch
    )
    assert result.exit_code == 0, result.output
    assert launched.followed
    lines = result.output.splitlines()
    assert lines[0] == line
    assert lines[-1].endswith("run_014 (status=complete)")


# --------------------------------------------------------------------------- #
# process list / process status: a pending run with the queue's waiting text
# --------------------------------------------------------------------------- #
@pytest.fixture
def a_waiting_and_a_finished_run(experiment_dir, recording_dir):
    """Two processing runs as their launches left them: ``run_001`` complete and gone
    from the queue, ``run_002`` pending and listed by the queue as waiting for a GPU.
    The queue file is hand-written and no scheduler runs."""
    experiment = Experiment(experiment_dir)
    queue_files.processing_run(
        experiment, "run_001", ["recording_001"], status="complete"
    )
    queue_files.processing_run(experiment, "run_002", ["recording_001"])
    entry = queue_stand_in.run_entry(
        experiment_dir, run_id="run_002", module_id="tracking"
    )
    queue_files.write_queue([queue_files.listed(entry)])
    return experiment_dir


def _process(*args) -> str:
    result = CliRunner().invoke(cli_mod.main, ["process", *(str(a) for a in args)])
    assert result.exit_code == 0, result.output
    return result.output


def test_process_list_shows_a_pending_run_with_the_queues_waiting_text(
    a_waiting_and_a_finished_run,
):
    listed = _process("list", "--experiment", a_waiting_and_a_finished_run)
    by_run = {line.split()[0]: line for line in listed.splitlines()}
    assert by_run["run_002"].endswith("recordings=1 (waiting for a GPU)")
    assert "status=pending" in by_run["run_002"]
    assert by_run["run_001"].endswith("recordings=1")  # nothing after a finished run


def test_process_status_shows_a_pending_run_with_the_queues_waiting_text(
    a_waiting_and_a_finished_run,
):
    experiment_dir = a_waiting_and_a_finished_run
    waiting = _process("status", "run_002", "--experiment", experiment_dir)
    assert "  status: pending (waiting for a GPU)\n" in waiting
    finished = _process("status", "run_001", "--experiment", experiment_dir)
    assert "  status: complete\n" in finished


def test_process_status_says_why_a_recording_failed(a_waiting_and_a_finished_run):
    """After ``--no-wait`` no command that is still there says it."""
    experiment_dir = a_waiting_and_a_finished_run
    record = runs_store.read_run(experiment_dir, "run_001")
    record["per_recording"] = {
        "recording_001": {"run_id": "det_01", "status": "failed", "error": "no video"}
    }
    runs_store.write_run(experiment_dir, "run_001", record)
    shown = _process("status", "run_001", "--experiment", experiment_dir)
    assert "  recording_001: run=det_01 status=failed (no video)\n" in shown


def test_a_pending_run_the_queue_does_not_list_is_shown_as_it_was(
    a_waiting_and_a_finished_run,
):
    """With no entry for it (removed, or a queue file put back) there is no text to
    show, and the two commands print what they printed before the queue."""
    experiment_dir = a_waiting_and_a_finished_run
    queue_files.write_queue([])
    listed = _process("list", "--experiment", experiment_dir)
    assert "waiting" not in listed
    status = _process("status", "run_002", "--experiment", experiment_dir)
    assert "  status: pending\n" in status


def test_list_and_status_only_read_the_queue(a_waiting_and_a_finished_run):
    """Both stay read-only: the queue file is as it was, and nothing was sent to a
    scheduler or started."""
    experiment_dir = a_waiting_and_a_finished_run
    queue_file = queue_store.queue_dir() / queue_store.QUEUE_FILENAME
    before = queue_file.read_bytes()
    _process("list", "--experiment", experiment_dir)
    _process("status", "run_002", "--experiment", experiment_dir)
    assert queue_file.read_bytes() == before
    assert queue_files.requests() == []


# --------------------------------------------------------------------------- #
# a one-recording run that will never start ends the command's wait
# --------------------------------------------------------------------------- #
# The class: a wait that only reads. Once the queue no longer says why a run waits, a
# one-recording command waits for the recording's own run id, to print `started: det_04`.
# A run whose entry left the queue with nothing started (its coordinator could not be
# started, the queue's file was put back from before the run, the coordinator died
# before it started the recording) keeps `pending` or `running` in its record until
# something settles it. Reading the record alone, the command waited for ever.
_COULD_NOT_START = "the process could not be started: [Errno 12] Cannot allocate memory"


class _GivesUp:
    """Stands in for the ``time`` module where the drivers read it: a sleep returns at
    once, and the wait is over after a few. A command that still waits then has waited
    for ever, and the test fails in place of hanging."""

    def __init__(self, limit: int = 20) -> None:
        self.sleeps = 0
        self._limit = limit

    def sleep(self, seconds: float) -> None:
        self.sleeps += 1
        assert self.sleeps <= self._limit, "the command still waits for the run"


def _left_with_a_reason(experiment: Experiment) -> None:
    """The scheduler could not start the run's coordinator: the entry left the queue,
    and the queue kept why."""
    queue_files.processing_run(experiment, "run_001", ["recording_001"])
    entry = queue_stand_in.run_entry(
        experiment.dir, run_id="run_001", module_id="tracking"
    )
    queue_files.added_as(experiment.dir / "runs" / "run_001", entry)
    row = queue_files.not_started_row(entry, _COULD_NOT_START)
    queue_files.write_queue([], not_started=[row])


def _no_queue_lists_it(experiment: Experiment) -> None:
    """The queue's file was put back from before the run was added, more than a minute
    ago."""
    record = queue_files.processing_run(experiment, "run_001", ["recording_001"])
    queue_files.age(record)
    queue_files.write_queue([])


def _its_coordinator_died_before_the_recording_started(experiment: Experiment) -> None:
    queue_files.processing_run(
        experiment,
        "run_001",
        ["recording_001"],
        status="running",
        coordinator_pid=queue_files.dead_pid(),
    )
    queue_files.write_queue([])


@pytest.mark.parametrize(
    "left, reason",
    [
        (_left_with_a_reason, _COULD_NOT_START),
        (_no_queue_lists_it, "not in the queue"),
        (
            _its_coordinator_died_before_the_recording_started,
            "interrupted: coordinator gone before launch",
        ),
    ],
)
def test_a_one_recording_run_that_will_never_start_ends_the_wait_and_says_why(
    left, reason, tmp_path, monkeypatch, capsys
):
    """``detection run`` after its queued line: the driver, then the status line. The
    run is settled by its handle's own look, as ``wait()`` settles it, and the command
    prints the failure as it prints any failed run's."""
    experiment = Experiment.create("open_field", tmp_path)  # held by this process
    experiment.create_recording("recording_001")
    # As in the command, whose launch imported them: reconcile reads a run's module.
    import_runner_modules(PIPELINE_RUNNERS)
    left(experiment)
    run = RecordingRun(experiment.dir, "recording_001", "run_001")
    clock = _GivesUp()
    monkeypatch.setattr(cli_mod, "time", clock)

    cli_mod._stream_progress(run, "detection")
    with pytest.raises(click.ClickException) as failed:
        cli_mod._check_status(run, "detection")

    assert failed.value.message == (
        f"detection run 'run_001' did not complete (status='failed'): {reason}"
    )
    assert 1 <= clock.sleeps <= 2  # two looks, half a second apart
    printed = capsys.readouterr()
    assert printed.out == ""  # no `started:` line: the recording never started
    assert run.id is None


def test_a_one_recording_run_the_queue_still_lists_keeps_being_waited_for(
    tmp_path, monkeypatch
):
    """The other side: a run the queue lists is the queue's to settle. Its record is
    not failed by the command's looks, however many, and the wait goes on."""
    experiment = Experiment.create("open_field", tmp_path)
    experiment.create_recording("recording_001")
    import_runner_modules(PIPELINE_RUNNERS)
    record = queue_files.processing_run(experiment, "run_001", ["recording_001"])
    queue_files.age(record)
    entry = queue_stand_in.run_entry(
        experiment.dir, run_id="run_001", module_id="tracking"
    )
    # Listed, and given its GPU: the queue no longer says that it waits.
    queue_files.write_queue([queue_files.listed(entry, state="running")])
    run = RecordingRun(experiment.dir, "recording_001", "run_001")
    assert run.waiting is None
    monkeypatch.setattr(cli_mod, "time", _GivesUp(limit=5))

    with pytest.raises(AssertionError, match="the command still waits for the run"):
        cli_mod._wait_in_queue(run, "detection")

    assert run.status == "pending" and run.id is None
