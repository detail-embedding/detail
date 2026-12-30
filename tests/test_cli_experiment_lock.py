"""The experiment lock in the CLI: who holds, who only reads, and what a refusal prints (#191).

**The class this guards.** A command that opens an experiment some third way neither holds it
nor is known to be read-only, so it writes to an experiment another computer has. Every
command that takes ``--experiment`` opens through ``_open_experiment`` (holds) or
``_read_experiment`` (takes nothing), and the commands that use the second are exactly
``READ_ONLY_COMMANDS``. The sweep walks the click tree, so a new command is covered the day it
is added; ``test_the_sweep_catches_a_command_that_opens_another_way`` plants one that is not.

**How a read-only command was left holding.** The sweep checks the code against itself: a
command that only reads but opens through ``_open_experiment`` passes it, and is merely refused
while another computer has the experiment. Five of §15's 22 (``recording verify``, ``analysis
audit``, ``analysis snapshots``, ``keypoints examples list`` and ``show``) shipped that way
under a test that pinned the tuple's length at 17. So the tuple is checked against the list
DESIGN_PLAN §15 gives "exactly", both ways: a command joins or leaves it in the spec first.

**A second class: a surface that judges a lock's age itself.** The lock has two judges (§6): a
reader, on its own clock with ``LOCK_CLOCK_MARGIN_S`` added, and a take-over, on the file
system's clock with no margin. ``experiment take-over`` compared ``age_s`` with
``LOCK_STALE_AFTER_S`` on its own clock, which is neither: a lock 2 to 7 minutes old, refused
as "in use" by every writing command, was offered as left open and taken. A surface reads
``LockHolder.state`` or the refusal ``hold`` raises; only ``storage/experiment_lock.py`` names
the limits, which ``test_only_the_lock_module_judges_a_locks_age`` scans for over ``detail/``.
"""

import ast
import inspect
import re
import textwrap
from pathlib import Path

import click
import pytest
from click.testing import CliRunner

import detail
from detail import cli
from detail import cli_keypoints
from detail.api.experiment import Experiment
from detail.cli import main
from detail.storage import experiment_lock as el
from tests import lock_stand_in as other

#: How a command's own source opens its experiment, as whole names: ``cli_keypoints._open``
#: and ``_read`` are ``_open_experiment`` and ``_read_experiment`` under other names, and a
#: name that only ends in ``_open`` (``_try_open``) is neither.
_HOLDS = re.compile(r"(?<!\w)_open(?:_experiment)?\(")
_READS = re.compile(r"(?<!\w)_read(?:_experiment)?\(")


def _commands(group=main, prefix=""):
    for name, command in group.commands.items():
        path = f"{prefix} {name}".strip()
        if isinstance(command, click.Group):
            yield from _commands(command, path)
        else:
            yield path, command


def _takes_experiment(command) -> bool:
    return any(param.name == "experiment_dir" for param in command.params)


def _opens(command) -> set[str]:
    """``{"hold"}``, ``{"read"}``, both, or neither, from the command's own source."""
    source = inspect.getsource(command.callback)
    found = set()
    if _HOLDS.search(source):
        found.add("hold")
    if _READS.search(source):
        found.add("read")
    return found


#: Read-only commands that read the experiment's folder without opening it, and why. They
#: are in ``READ_ONLY_COMMANDS`` and open through neither.
READ_WITHOUT_OPENING = {
    "experiment check": (
        "reads every file through the file check, so it also works on an experiment this "
        "Detail refuses to open (DESIGN_PLAN.md §15, The file check)"
    ),
    "queue list": (
        "reads the queue's file, and with --all the run records as api/active.list_active "
        "reads them; it takes no --experiment and opens none (DESIGN_PLAN.md §15, The job "
        "queue in the API, the CLI and the app)"
    ),
}


def _problems(commands) -> list[str]:
    out = []
    for path, command in commands:
        opens = _opens(command)
        if path in READ_WITHOUT_OPENING:
            if opens or path not in cli.READ_ONLY_COMMANDS:
                out.append(
                    f"{path}: reads without opening, so it opens nothing and is in "
                    "READ_ONLY_COMMANDS"
                )
            continue
        if path in cli.OPENS_NOTHING:
            if opens:
                out.append(
                    f"{path}: listed as opening nothing, but opens an experiment"
                )
            continue
        if _takes_experiment(command) and len(opens) != 1:
            out.append(
                f"{path}: takes --experiment and opens through {sorted(opens) or 'neither'}; "
                "use _open_experiment (holds) or _read_experiment (read-only), one of them"
            )
        if ("read" in opens) != (path in cli.READ_ONLY_COMMANDS):
            out.append(
                f"{path}: uses _read_experiment only if it is in READ_ONLY_COMMANDS, and "
                "every command listed there must use it"
            )
    return out


def test_every_command_holds_its_experiment_or_is_listed_as_read_only():
    commands = list(_commands())
    paths = {path for path, _command in commands}
    assert len(commands) > 100, "the click tree was not walked"
    assert (
        set(cli.READ_ONLY_COMMANDS) <= paths
    ), "READ_ONLY_COMMANDS names a missing command"
    assert set(cli.OPENS_NOTHING) <= paths
    assert len(set(cli.READ_ONLY_COMMANDS)) == len(cli.READ_ONLY_COMMANDS)
    assert _problems(commands) == []


#: The sentence in DESIGN_PLAN §15 that the list of read-only commands follows.
_SPEC_LIST_INTRO = "These are listed in `READ_ONLY_COMMANDS`, exactly:"


def _listed_after(text: str, intro: str) -> set[str]:
    """The backticked names in the first paragraph after ``intro``."""
    paragraph = text.split(intro, 1)[1].strip().split("\n\n", 1)[0]
    return set(re.findall(r"`([^`]+)`", paragraph))


def test_read_only_commands_are_the_ones_design_plan_lists():
    plan = (Path(__file__).resolve().parents[1] / "DESIGN_PLAN.md").read_text(
        encoding="utf-8-sig"
    )
    assert plan.count(_SPEC_LIST_INTRO) == 1, "§15's list of read-only commands moved"
    listed = _listed_after(plan, _SPEC_LIST_INTRO)
    assert len(listed) > 10, f"the list was not read: {sorted(listed)}"
    assert set(cli.READ_ONLY_COMMANDS) == listed, (
        f"only in the code: {sorted(set(cli.READ_ONLY_COMMANDS) - listed)}; "
        f"only in §15: {sorted(listed - set(cli.READ_ONLY_COMMANDS))}"
    )


def test_the_spec_list_is_read_up_to_its_paragraph_end():
    text = f"x\n{_SPEC_LIST_INTRO}\n\n  `a b`, `c`.\n\n  Every other `d` holds."
    assert _listed_after(text, _SPEC_LIST_INTRO) == {"a b", "c"}


#: The limits a lock's age is judged by (§6). ``LOCK_FORCE_WAIT_S`` is a wait, not a limit.
_AGE_LIMITS = frozenset(
    {"LOCK_STALE_AFTER_S", "LOCK_RELEASE_GRACE_S", "LOCK_CLOCK_MARGIN_S"}
)


def _age_limit_lines(source: str) -> list[int]:
    """Lines that name one of the limits: as an attribute, a bare name or an import."""
    lines = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Attribute) and node.attr in _AGE_LIMITS:
            lines.add(node.lineno)
        elif isinstance(node, ast.Name) and node.id in _AGE_LIMITS:
            lines.add(node.lineno)
        elif isinstance(node, ast.ImportFrom) and any(
            alias.name in _AGE_LIMITS for alias in node.names
        ):
            lines.add(node.lineno)
    return sorted(lines)


def test_only_the_lock_module_judges_a_locks_age():
    package = Path(detail.__file__).parent
    lock_module = package / "storage" / "experiment_lock.py"
    found = [
        f"{py.relative_to(package).as_posix()}:{line}"
        for py in sorted(package.rglob("*.py"))
        if py != lock_module
        for line in _age_limit_lines(py.read_text(encoding="utf-8-sig"))
    ]
    assert found == [], (
        f"{found}: judge a lock by LockHolder.state or the refusal hold raises, never by "
        "comparing an age with the lock's limits (module docstring)"
    )


def test_the_age_scan_sees_each_spelling():
    source = textwrap.dedent("""
        fresh = holder.age_s <= experiment_lock.LOCK_STALE_AFTER_S
        from detail.storage.experiment_lock import LOCK_CLOCK_MARGIN_S
        grace = LOCK_RELEASE_GRACE_S
        wait = experiment_lock.LOCK_FORCE_WAIT_S
        """)
    assert _age_limit_lines(source) == [2, 3, 4]


def test_the_sweep_catches_a_command_that_opens_another_way():
    """Guard the guard: each way of getting it wrong is reported."""

    @click.command()
    @click.option("--experiment", "experiment_dir")
    def bare(experiment_dir):
        Experiment(experiment_dir).set_metadata(name="x")

    @click.command()
    @click.option("--experiment", "experiment_dir")
    def unlisted_reader(experiment_dir):
        cli._read_experiment(experiment_dir)

    @click.command()
    @click.option("--experiment", "experiment_dir")
    def listed_but_holds(experiment_dir):
        cli._open_experiment(experiment_dir)

    @click.command()
    @click.argument("experiment_dir")
    def check_that_holds(experiment_dir):
        cli._open_experiment(experiment_dir)

    def _try_open(experiment_dir):
        return experiment_dir

    @click.command()
    @click.option("--experiment", "experiment_dir")
    def lookalike(experiment_dir):
        _try_open(experiment_dir)

    problems = _problems(
        [
            ("probe bare", bare),
            ("probe reader", unlisted_reader),
            ("experiment status", listed_but_holds),
            ("probe lookalike", lookalike),
            ("experiment check", check_that_holds),
        ]
    )
    assert len(problems) == 5
    assert "probe bare: takes --experiment and opens through neither" in problems[0]
    assert problems[1].startswith("probe reader: uses _read_experiment only if")
    assert problems[2].startswith("experiment status: uses _read_experiment only if")
    assert (
        "probe lookalike: takes --experiment and opens through neither" in problems[3]
    )
    assert problems[4].startswith("experiment check: reads without opening")


def test_the_keypoint_commands_open_through_the_cli_opens():
    assert "_open_experiment(experiment_dir)" in inspect.getsource(cli_keypoints._open)
    assert "_read_experiment(experiment_dir)" in inspect.getsource(cli_keypoints._read)


# --- behaviour ------------------------------------------------------------------ #
@pytest.fixture(autouse=True)
def _no_holds_left_behind():
    yield
    other.forget_holds()


@pytest.fixture
def held_elsewhere(tmp_path):
    """An experiment with one recording, in use on another computer."""
    experiment = Experiment.create("study", tmp_path)
    experiment.add_recording("rec")
    experiment.close()
    other.forget_holds()
    other.other_takes_over(experiment.dir, age=5)
    return experiment.dir


#: Each read-only command with the arguments it needs beyond ``--experiment``. An id that
#: does not exist is fine: the command must fail, if it fails, without writing.
_READ_ARGS = {
    "notes show": ["experiment"],
    "recording status": ["--recording", "rec"],
    "recording verify": ["--recording", "rec"],
    "process status": ["run_001"],
    "dataset status": ["dataset_001"],
    "train status": ["model_001"],
    "distill status": ["distill_001"],
    "analysis status": ["an_01"],
    "analysis audit": ["--run", "an_01"],
    "analysis snapshots": ["an_01"],
    "keypoints examples show": ["ex_01"],
    # The whole queue, and the failed and cancelled runs of every experiment listed.
    "queue list": ["--all"],
    # ENTRY, as a run id of the experiment given.
    "queue show": ["run_001"],
}


#: The ones above whose id names nothing in the fixture: they read, then report it missing.
_NAMES_A_MISSING_RUN = {
    "process status",
    "dataset status",
    "train status",
    "distill status",
    "analysis status",
    "analysis audit",
    "analysis snapshots",
    "keypoints examples show",
    # The queue lists no run of the fixture: it says so, and opens nothing. That it reads
    # an experiment another computer has, for a run the queue does list, is in
    # tests/test_cli_queue.py, which writes the queue's file.
    "queue show",
}


def _lock_stamps(experiment_dir: Path) -> dict[str, int]:
    """Each file in the lock folder and its modification time. A lock's age is read from
    these times (§6), so a touch that leaves the bytes alone still makes it look fresh.
    """
    return {
        path.name: path.stat().st_mtime_ns
        for path in el.lock_dir(experiment_dir).iterdir()
    }


def _where(path: str, experiment_dir: Path) -> list[str]:
    """How a command is given its experiment, read from the command itself: as
    ``--experiment``, as an argument (``experiment check``), or not at all (``queue
    list``, which reads the queue of every experiment)."""
    command = dict(_commands())[path]
    for param in command.params:
        if param.name == "experiment_dir":
            if isinstance(param, click.Argument):
                return [str(experiment_dir)]
            return ["--experiment", str(experiment_dir)]
    return []


def _invoke(path: str, experiment_dir: Path, *extra: str):
    where = _where(path, experiment_dir)
    return CliRunner().invoke(main, [*path.split(), *where, *extra])


@pytest.mark.parametrize("path", cli.READ_ONLY_COMMANDS)
def test_a_read_only_command_works_and_writes_nothing_while_another_computer_holds(
    held_elsewhere, path
):
    before = other.tree_bytes(held_elsewhere)
    stamps = _lock_stamps(held_elsewhere)
    result = _invoke(path, held_elsewhere, *_READ_ARGS.get(path, []))
    assert result.exit_code != 2, f"the test's own arguments are wrong: {result.output}"
    assert "in use on" not in result.output, result.output
    assert not isinstance(result.exception, el.ExperimentInUseError)
    assert other.tree_bytes(held_elsewhere) == before
    assert _lock_stamps(held_elsewhere) == stamps
    assert not el.held_here(held_elsewhere)


def test_read_only_commands_that_need_no_id_succeed(held_elsewhere):
    for path in cli.READ_ONLY_COMMANDS:
        if path in _NAMES_A_MISSING_RUN:
            continue
        result = _invoke(path, held_elsewhere, *_READ_ARGS.get(path, []))
        assert result.exit_code == 0, f"{path}: {result.output}"


def test_a_writing_command_is_refused_with_one_error_line(held_elsewhere):
    before = other.tree_bytes(held_elsewhere)
    result = _invoke("recording create", held_elsewhere, "--name", "another")
    assert result.exit_code == 1
    assert result.output.startswith(
        "Error: This experiment is in use on other-pc since"
    )
    assert "Traceback" not in result.output
    assert len(result.output.strip().splitlines()) == 1
    assert other.tree_bytes(held_elsewhere) == before


@pytest.mark.parametrize(
    "error",
    [
        el.ExperimentInUseError(el.taken_over_text("other-pc"), None),
        el.ComputerIdError(el.no_machine_id_text()),
    ],
    ids=["in_use", "no_machine_id"],
)
def test_a_refusal_raised_after_the_open_prints_one_error_line(
    tmp_path, monkeypatch, error
):
    experiment = Experiment.create("study", tmp_path)

    def refuse(self, *args, **kwargs):
        raise error

    monkeypatch.setattr(Experiment, "add_recording", refuse)
    result = _invoke("recording create", experiment.dir, "--name", "another")
    assert result.exit_code == 1
    assert result.output.strip() == f"Error: {error}"


def test_the_root_group_names_the_process_a_command(tmp_path):
    experiment = Experiment.create("study", tmp_path)
    experiment.close()
    other.forget_holds()
    result = _invoke("recording create", experiment.dir, "--name", "rec")
    assert result.exit_code == 0, result.output
    assert Experiment.lock_holder(experiment.dir).kinds == ("command",)


# --- experiment take-over ------------------------------------------------------- #
def _left_open(tmp_path) -> Path:
    experiment = Experiment.create("study", tmp_path)
    experiment.close()
    other.forget_holds()
    other.other_takes_over(experiment.dir, age=3600)
    return experiment.dir


def _holder_id(experiment_dir) -> str:
    return el._read_lock_file(el._lock_path(Path(experiment_dir)))["computer_id"]


def test_take_over_asks_first_and_no_leaves_it_alone(tmp_path):
    experiment_dir = _left_open(tmp_path)
    result = CliRunner().invoke(
        main,
        ["experiment", "take-over", "--experiment", str(experiment_dir)],
        input="n\n",
    )
    assert result.exit_code == 1
    assert "Detail on other-pc opened this experiment at" in result.output
    assert "Take the experiment over?" in result.output
    assert _holder_id(experiment_dir) == other.OTHER_ID


def test_take_over_takes_a_left_open_experiment_when_answered_yes(tmp_path):
    experiment_dir = _left_open(tmp_path)
    result = CliRunner().invoke(
        main,
        ["experiment", "take-over", "--experiment", str(experiment_dir)],
        input="y\n",
    )
    assert result.exit_code == 0, result.output
    assert "Taken over" in result.output
    assert _holder_id(experiment_dir) == el.computer_id()


def test_take_over_yes_skips_the_question(tmp_path):
    experiment_dir = _left_open(tmp_path)
    result = _invoke("experiment take-over", experiment_dir, "--yes")
    assert result.exit_code == 0, result.output
    assert "Take the experiment over?" not in result.output
    assert _holder_id(experiment_dir) == el.computer_id()


def test_take_over_refuses_a_fresh_lock_and_names_force(held_elsewhere):
    result = _invoke("experiment take-over", held_elsewhere, "--yes")
    assert result.exit_code == 1
    assert "Error: This experiment is in use on other-pc since" in result.output
    assert "detail experiment take-over --force" in result.output
    assert _holder_id(held_elsewhere) == other.OTHER_ID


def test_take_over_calls_in_use_what_every_other_command_calls_in_use(tmp_path):
    """Within the clock margin a lock is in use to a reader (§6). take-over judges it as the
    refusal a writing command just printed does, rather than with a limit of its own: it
    does not tell the user an experiment refused as in use was left open, and take it.
    """
    experiment = Experiment.create("study", tmp_path)
    experiment.close()
    other.forget_holds()
    age = el.LOCK_STALE_AFTER_S + el.LOCK_CLOCK_MARGIN_S / 2
    other.other_takes_over(experiment.dir, age=age)
    refused = _invoke("recording create", experiment.dir, "--name", "another")
    assert "Error: This experiment is in use on other-pc since" in refused.output

    result = _invoke("experiment take-over", experiment.dir, "--yes")
    assert result.exit_code == 1
    assert "Error: This experiment is in use on other-pc since" in result.output
    assert "has not been heard from" not in result.output
    assert "detail experiment take-over --force" in result.output
    assert _holder_id(experiment.dir) == other.OTHER_ID


def test_take_over_force_lists_the_runs_asks_takes_and_shows_the_wait(
    held_elsewhere, monkeypatch
):
    from detail.storage import distill_runs as distill_store

    other.other_takes_over(held_elsewhere, age=5, kind="coordinator")
    distill_store.write_run(
        held_elsewhere,
        "distill_001",
        {
            "id": "distill_001",
            "status": "running",
            "created_at": "2026-01-01T09:14:00Z",
        },
    )
    monkeypatch.setattr(el, "LOCK_FORCE_WAIT_S", 0.2)

    declined = CliRunner().invoke(
        main,
        ["experiment", "take-over", "--force", "--experiment", str(held_elsewhere)],
        input="n\n",
    )
    assert declined.exit_code == 1
    assert "Detail on other-pc is using this experiment" in declined.output
    assert "These runs are in progress there and will be stopped:" in declined.output
    assert ", started " in declined.output
    assert _holder_id(held_elsewhere) == other.OTHER_ID

    result = _invoke("experiment take-over", held_elsewhere, "--force", "--yes")
    assert result.exit_code == 0, result.output
    assert "Waiting for other-pc to stop" in result.output
    assert "Taken over" in result.output
    assert _holder_id(held_elsewhere) == el.computer_id()


def test_take_over_of_a_free_experiment_just_says_so(tmp_path):
    experiment = Experiment.create("study", tmp_path)
    experiment.close()
    other.forget_holds()
    result = _invoke("experiment take-over", experiment.dir)
    assert result.exit_code == 0, result.output
    assert "Nothing to take over" in result.output


def test_a_command_whose_hold_is_lost_says_so_and_exits_1(
    tmp_path, monkeypatch, capsys
):
    experiment = Experiment.create("study", tmp_path)
    result = _invoke("experiment status", experiment.dir)
    assert result.exit_code == 0, result.output
    assert (
        el._lost_handler is cli._exit_taken_over
    ), "the root group registered no handler"

    exits = []

    def stop(code):
        exits.append(code)
        raise SystemExit(code)

    monkeypatch.setattr(cli.os, "_exit", stop)
    other.other_takes_over(experiment.dir)
    with pytest.raises(SystemExit):
        el.LockKeeper.refresh_all()  # the keeper sees the take-over and calls the handler
    assert exits == [1]
    error = capsys.readouterr().err
    assert error.startswith("Error: This experiment was taken over by other-pc.")
    assert "stopped writing to it" in error
