"""A launch from a process whose code changed since it started is refused, on every launch
path (``DESIGN_PLAN.md`` §6 *A run keeps its code*).

``git pull`` rewrites the files a running Detail was started from. A run launched after
that would start from files this process never loaded, so every launch refuses once the
package's files differ from the start's. The check is ``codefiles.require_unchanged``.
Each launch makes it first, before its own checks, and ``code_copies.for_launch`` makes
it again when the launch takes its copy, after those checks and before its first write.

**The table is the lock's.** The launch methods are the ones ``require_experiment_lock``
guards (``LAUNCHES`` in ``test_experiment_open_lock.py``), less ``run_comparison``, which
runs in the caller's process and starts no process of a run. A launch added there is
tested here the day it is added.

**The change is a real change.** The package is the stand-in of ``tests/code_package.py``
(the package folder is a seam, as the config folder is), and one of its files is rewritten
on disk. No function is replaced.
"""

from __future__ import annotations

import ast
import textwrap
from pathlib import Path

import pytest
from click.testing import CliRunner

from detail import cli as cli_module
from detail.api.experiment import Experiment
from detail.core import codefiles
from detail.core.errors import CodeChangedError
from detail.core.errors import CodeCopyError
from detail.core.errors import UserInputError
from detail.storage import code_copies
from tests import code_package
from tests import lock_stand_in as other
from tests.api.test_experiment_open_lock import LAUNCHES
from tests.api.test_experiment_open_lock import _launch

UPDATED = "Detail was updated. Restart Detail to start new runs."
#: Every launch that starts a process of a run.
STARTS_A_PROCESS = [launch for launch in LAUNCHES if launch[1] != "run_comparison"]


@pytest.fixture
def package(tmp_path, monkeypatch):
    """The stand-in package as the code this process runs, in a copies folder of the
    test's own."""
    package = code_package.make_package(tmp_path / "source")
    code_package.use_package(monkeypatch, package)
    monkeypatch.setenv(code_copies.COPIES_DIR_ENV, str(tmp_path / "copies"))
    return package


@pytest.fixture
def experiment(tmp_path, package):
    made = Experiment.create("study", tmp_path / "experiments")
    made.create_recording("recording_000")
    yield made
    other.forget_holds()


def _update(package) -> None:
    (package / "cli.py").write_text("# an update\n", encoding="utf-8")


def _files(experiment) -> dict[str, bytes]:
    """Every file of the experiment but the lock folder, which a launch may refresh."""
    return {
        path: data
        for path, data in other.tree_bytes(experiment.dir).items()
        if not path.startswith(".detail_lock/")
    }


def test_making_an_experiment_records_the_code_the_process_started_with(package):
    """A script has no entry point of Detail's: its first experiment records the start."""
    assert codefiles.started_code() is None
    Experiment(package.parent / "anywhere")
    assert codefiles.started_code().stats == codefiles.read_state(package).stats


@pytest.mark.parametrize(
    "owner,name", STARTS_A_PROCESS, ids=[f"{o}.{n}" for o, n in STARTS_A_PROCESS]
)
def test_every_launch_is_refused_after_an_update_and_writes_nothing(
    experiment, package, tmp_path, owner, name
):
    before = _files(experiment)
    _update(package)
    with pytest.raises(CodeChangedError) as refused:
        _launch(experiment, owner, name)
    assert str(refused.value) == UPDATED
    assert isinstance(refused.value, UserInputError)  # one line on every surface
    assert _files(experiment) == before, "a refused launch wrote in the experiment"
    assert not (tmp_path / "copies").exists(), "a refused launch made a copy"


def test_a_comparison_starts_no_process_and_takes_no_copy(experiment, package):
    _update(package)
    with pytest.raises(Exception) as stopped:
        _launch(experiment, "Experiment", "run_comparison")
    assert not isinstance(stopped.value, (CodeChangedError, CodeCopyError))


@pytest.mark.parametrize(
    "owner,name", STARTS_A_PROCESS, ids=[f"{o}.{n}" for o, n in STARTS_A_PROCESS]
)
def test_a_launch_refused_by_its_own_check_takes_no_copy(
    experiment, package, tmp_path, owner, name
):
    """With the code unchanged the launch goes on to its own check, which refuses the
    ``None`` it was handed. No copy was made for it: the copy is taken once the checks
    have passed, right before the launch's first write, so a mistyped setting never
    waits for one. (A launch that passes its checks is followed through a real run in
    ``tests/executor/test_run_code_copy.py``.)"""
    before = _files(experiment)
    with pytest.raises(Exception) as stopped:
        _launch(experiment, owner, name)
    assert not isinstance(stopped.value, (CodeChangedError, CodeCopyError))
    assert not (tmp_path / "copies").exists(), "a refused launch made a copy"
    assert _files(experiment) == before
    assert codefiles.started_code().fingerprint is None  # nor read the code


def test_the_command_line_says_it_in_one_line(experiment, package):
    """A command is one process, so this happens only when the code changed while the
    command ran. The root group's ``main`` finds the start already recorded."""
    _update(package)
    result = CliRunner().invoke(
        cli_module.main,
        [
            "analysis",
            "run",
            "--experiment",
            str(experiment.dir),
            "--recording",
            "recording_000",
            "--tracking",
            "track_01",
        ],
    )
    assert result.exit_code == 1
    assert result.output.strip().splitlines()[-1] == f"Error: {UPDATED}"


# --- a video import is a launch after an update (§15) -------------------------------- #
def _video_spec(tmp_path, recording_id: str):
    """A spec with a video to import. The file's content is never read here: both
    refusals come before any import work."""
    from detail.api.imports import RecordingImportSpec

    video = tmp_path / f"{recording_id}.mp4"
    video.write_bytes(b"not read")
    return RecordingImportSpec(id=recording_id, video_parts=[video])


def test_an_import_with_video_is_refused_after_an_update_and_creates_nothing(
    experiment, package, tmp_path
):
    """An import's helper processes start from the checkout, so after an update they
    would run new code under this process's old code, as a run would."""
    from detail.api import imports

    before = _files(experiment)
    _update(package)
    with pytest.raises(CodeChangedError) as refused:
        imports.create_shells(experiment, [_video_spec(tmp_path, "recording_101")])
    assert str(refused.value) == UPDATED
    assert _files(experiment) == before
    assert "recording_101" not in experiment.recording_ids


def test_an_import_of_metadata_alone_starts_no_process_and_is_not_refused(
    experiment, package
):
    from detail.api import imports

    _update(package)
    imports.create_shells(
        experiment, [imports.RecordingImportSpec(id="recording_102", metadata={})]
    )
    assert experiment.get_recording("recording_102").import_status == "ready"


def test_recordings_waiting_to_import_are_marked_cancelled_when_refused(
    experiment, package, tmp_path
):
    """Created before the update, imported after it: the batch is refused once, and its
    recordings read as a Cancel leaves them, so they can be imported again after the
    restart."""
    from detail.api import imports

    specs = [_video_spec(tmp_path, name) for name in ("recording_103", "recording_104")]
    imports.create_shells(experiment, specs)
    assert experiment.get_recording("recording_103").import_status == "queued"
    _update(package)
    with pytest.raises(CodeChangedError) as refused:
        imports.import_pending(experiment, specs)
    assert str(refused.value) == UPDATED
    for spec in specs:
        assert experiment.get_recording(spec.id).import_status == "cancelled"


# --- the boundary each launch places by hand ------------------------------------------- #
_SOURCES = (
    "detail/api/experiment.py",
    "detail/api/keypoint_distill.py",
    "detail/api/recording.py",
)
#: A call whose name has one of these words between underscores writes something: a
#: record, a reserved id, a folder, a status, a cleared flag, the experiment's number
#: (``require_features`` and ``require_number`` write ``config.yaml``).
_WRITE_WORDS = frozenset(
    "write reserve mkdir clear init create save register unlink remove rename touch "
    "set next reconcile require".split()
)
_BUILTINS = frozenset({"set", "next"})
#: Calls with a write word in their name that every launch makes before its copy, on
#: purpose, and that write nothing in the experiment's own files.
_CHECKS_BEFORE_THE_COPY = frozenset(
    {
        # Asks for the experiment's lock: the first line of every launch (§15).
        "require_experiment_lock",
        # Compares the code's files with the start's, and only reads.
        "require_unchanged",
    }
)
#: Writes a launch makes before it takes its copy, each with why that is right.
_WRITES_BEFORE_THE_COPY = {
    ("run_export", "mkdir"): "the user's own export folder, outside the experiment; a "
    "refused export leaves an empty folder the user chose",
    ("run_export", "resolve_or_register"): "this computer's list of export folders, in "
    "its settings: not the experiment",
    ("retry_run", "_reconcile_run"): "marks a run whose process died as failed, which "
    "is true whether or not the retry goes on; the retry's own writes come after",
    ("resume_distill", "_reconcile_distill_run"): "the same, for a distill run",
}


def _called(call: ast.Call) -> str:
    target = call.func
    return (
        target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", "")
    )


def _is_for_launch(statement: ast.stmt) -> bool:
    return isinstance(statement, ast.With) and any(
        isinstance(item.context_expr, ast.Call)
        and _called(item.context_expr) == "for_launch"
        for item in statement.items
    )


def writes_before_the_copy(source: str) -> dict[tuple[str, str], int]:
    """``{(launch, call): line}`` for every write-like call a launch makes after it has
    asked for the experiment's lock and before it takes its copy. A launch is a function
    that asks for the lock and has a ``with code_copies.for_launch(...)`` in its body.
    """
    found = {}
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.FunctionDef):
            continue
        block = next((i for i, s in enumerate(node.body) if _is_for_launch(s)), None)
        if block is None:
            continue
        for statement in node.body[:block]:
            for call in ast.walk(statement):
                if not isinstance(call, ast.Call):
                    continue
                name = _called(call)
                if name in _BUILTINS or name in _CHECKS_BEFORE_THE_COPY:
                    continue
                if _WRITE_WORDS & set(name.strip("_").split("_")):
                    found[(node.name, name)] = call.lineno
    return found


def test_no_launch_writes_in_the_experiment_before_it_takes_its_copy():
    """A launch refused at the copy (an update during its checks, a full disk) must have
    written nothing: a record written or an id reserved before the copy would be left
    behind, a run stuck "running" with no process. The boundary is placed by hand in
    each launch, so it is read from the source.

    The scan goes by the name of what is called. A write through a helper whose name
    has none of ``_WRITE_WORDS`` is not seen here; the two real launches in
    ``tests/executor/test_run_code_copy.py`` are what would catch one."""
    repo = Path(__file__).resolve().parents[2]
    found: dict[tuple[str, str], str] = {}
    launches = set()
    for relative in _SOURCES:
        source = (repo / relative).read_text(encoding="utf-8-sig")
        launches |= {
            node.name
            for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.FunctionDef)
            and any(_is_for_launch(s) for s in node.body)
        }
        for key, line in writes_before_the_copy(source).items():
            found[key] = f"{relative}:{line}"
    # `Recording.run` takes no copy of its own: it is `Experiment.run_processing` over
    # one recording (§6 *One-recording runs*), which takes the copy.
    assert launches == {name for _, name in STARTS_A_PROCESS} - {
        "run"
    }, "the scan and the table of launches name different methods"
    unexplained = {k: v for k, v in found.items() if k not in _WRITES_BEFORE_THE_COPY}
    assert unexplained == {}, (
        "these calls write before the launch takes its copy; move them inside the "
        "`with code_copies.for_launch(...)` block, or say in _WRITES_BEFORE_THE_COPY "
        f"why not: {unexplained}"
    )
    stale = sorted(set(_WRITES_BEFORE_THE_COPY) - set(found))
    assert stale == [], f"listed as written before the copy, and no longer are: {stale}"


def test_the_scan_would_catch_a_write_moved_above_the_copy():
    planted = textwrap.dedent("""
        class Experiment:
            def run_new(self, config):
                experiment_lock.require_experiment_lock(self.dir)
                codefiles.require_unchanged()
                config = module.validate(self._dir, dict(config))
                run_id = analysis_store.reserve_analysis_id(self._dir)
                runs_store.set_coordinator_pid(runs_store.run_dir(self._dir, run_id), 1)
                chosen = set(config)
                experiment_store.require_features(self._dir, config)
                experiment_store.require_number(self._dir, 2)
                with code_copies.for_launch() as code:
                    analysis_store.write_analysis_yaml(adir, {})
                    executor.submit(job, code=code)

            def not_a_launch(self):
                runs_store.write_run(self._dir, "run_001", {})
        """)
    assert writes_before_the_copy(planted) == {
        ("run_new", "reserve_analysis_id"): 7,
        ("run_new", "set_coordinator_pid"): 8,
        # Raising the experiment's number writes config.yaml (#283): through the call
        # every launch makes, and through the one that call makes for each feature.
        ("run_new", "require_features"): 10,
        ("run_new", "require_number"): 11,
    }


# --- the experiment's number is raised first, inside the copy -------------------------- #
def launches_that_do_not_raise_the_number_first(source: str) -> list[str]:
    """The launches in ``source`` whose ``with code_copies.for_launch(...)`` block does
    not start with a call to ``require_features``."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.FunctionDef):
            continue
        block = next((s for s in node.body if _is_for_launch(s)), None)
        if block is None:
            continue
        first = block.body[0]
        raises_first = (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Call)
            and _called(first.value) == "require_features"
        )
        if not raises_first:
            found.append(node.name)
    return sorted(found)


def test_every_launch_raises_the_experiments_number_first_inside_its_copy():
    """A launch that writes a feature of ``formats.EXPERIMENT_FEATURES`` raises the
    experiment's number before the first file that holds it (``DESIGN_PLAN.md`` §3 *The
    experiment's number*), through ``storage/experiment.require_features``. The call is
    placed by hand in each launch, as the first statement of its copy block: after the
    checks and the copy, so a refused launch raises nothing, and before any record, job
    or reserved id. A launch without it writes files that a copy of Detail older than
    ``v1.1.0`` misreads, in an experiment that copy still opens.

    ``tests/api/test_experiment_number.py`` follows real launches through it; this reads
    the source for the launches those do not reach. The scan above is what fails when
    the call is moved above the block."""
    repo = Path(__file__).resolve().parents[2]
    missing = {}
    for relative in _SOURCES:
        source = (repo / relative).read_text(encoding="utf-8-sig")
        for name in launches_that_do_not_raise_the_number_first(source):
            missing[name] = relative
    assert missing == {}, (
        "these launches do not call experiment_store.require_features as the first "
        f"statement of their `with code_copies.for_launch(...)` block: {missing}"
    )


def test_the_scan_would_catch_a_launch_that_does_not_raise_the_number_first():
    planted = textwrap.dedent("""
        class Experiment:
            def raises_first(self, config):
                with code_copies.for_launch() as code:
                    experiment_store.require_features(self._dir, config)
                    executor.submit(job, code=code)

            def never_raises(self, config):
                with code_copies.for_launch() as code:
                    executor.submit(job, code=code)

            def raises_after_its_first_write(self, config):
                with code_copies.for_launch(progress) as code:
                    run_id = analysis_store.reserve_analysis_id(self._dir)
                    experiment_store.require_features(self._dir, config)
                    executor.submit(job, code=code)

            def raises_above_the_copy(self, config):
                experiment_store.require_features(self._dir, config)
                with code_copies.for_launch() as code:
                    executor.submit(job, code=code)

            def not_a_launch(self):
                runs_store.write_run(self._dir, "run_001", {})
        """)
    assert launches_that_do_not_raise_the_number_first(planted) == [
        "never_raises",
        "raises_above_the_copy",
        "raises_after_its_first_write",
    ]
