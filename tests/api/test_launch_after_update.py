"""A launch from a process whose code changed since it started is refused, on every launch
path (``DESIGN_PLAN.md`` §6 *A run keeps its code*).

``git pull`` rewrites the files a running Detail was started from. A run launched after
that would start from files this process never loaded, so every launch refuses once the
package's files differ from the start's: one check, ``codefiles.require_unchanged``, in the
one place every launch passes, ``code_copies.for_launch``.

**The table is the lock's.** The launch methods are the ones ``require_experiment_lock``
guards (``LAUNCHES`` in ``test_experiment_open_lock.py``), less ``run_comparison``, which
runs in the caller's process and starts no process of a run. A launch added there is
tested here the day it is added.

**The change is a real change.** The package is the stand-in of ``tests/code_package.py``
(the package folder is a seam, as the config folder is), and one of its files is rewritten
on disk. No function is replaced.
"""

from __future__ import annotations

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
