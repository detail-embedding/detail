"""Real children, started from folders that hold another ``detail``.

The behaviour half of ``tests/core/test_child_python.py``, whose docstring has the class.
Kept apart because each test here starts an interpreter, which the guard tier may not.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import detail
from detail.core import child_python
from tests import code_stand_in

_PACKAGE = Path(__file__).resolve().parents[2] / "detail"


def _start_folder(tmp_path: Path, kind: str) -> Path:
    """A folder to start from that holds its own ``detail``."""
    start = tmp_path / "start"
    (start / "detail").mkdir(parents=True)
    if kind == "another package":
        (start / "detail" / "__init__.py").write_text("", encoding="utf-8")
    return start


def _child_package_file(command: list[str], env: dict[str, str], cwd: Path):
    # The child prints a path. Both ends are told UTF-8, so a folder name outside the
    # locale's codec reads back as written.
    return subprocess.run(
        command,
        env={**env, "PYTHONIOENCODING": "utf-8"},
        cwd=cwd,
        capture_output=True,
        encoding="utf-8",
        timeout=60,
    )


@pytest.mark.parametrize("kind", ["a plain folder", "another package"])
def test_a_child_imports_this_package_from_a_folder_holding_another_detail(
    tmp_path, kind
):
    start = _start_folder(tmp_path, kind)
    done = _child_package_file(
        child_python.module_command("detail.core.child_python"),
        child_python.module_env(),
        start,
    )
    assert done.returncode == 0, done.stderr
    assert Path(done.stdout.strip()) == Path(detail.__file__)


@pytest.mark.parametrize("kind", ["a plain folder", "another package"])
def test_the_start_folders_would_mislead_a_child_started_with_plain_dash_m(
    tmp_path, kind
):
    # The fixture reaches the bug: the same child, started the old way from the same
    # folder, does not report this package. Without this the test above could pass on a
    # start folder that misleads nobody.
    start = _start_folder(tmp_path, kind)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    done = _child_package_file(
        [sys.executable, "-m", "detail.core.child_python"], env, start
    )
    assert done.stdout.strip() != str(Path(detail.__file__))


def test_a_child_imports_the_parents_package_where_a_fresh_interpreter_finds_another(
    tmp_path, monkeypatch
):
    # A test run inside a second checkout: the parent runs that checkout's package while
    # the environment's install points at the first. Stood in for by a copy of just the
    # modules the child needs, named as the parent's package root.
    other_root = tmp_path / "second-checkout"
    (other_root / "detail" / "core").mkdir(parents=True)
    for name in ("__init__.py", "core/__init__.py", "core/child_python.py"):
        shutil.copy(_PACKAGE / name, other_root / "detail" / name)
    monkeypatch.setattr(child_python, "package_root", lambda: other_root)
    done = _child_package_file(
        child_python.module_command("detail.core.child_python"),
        child_python.module_env(),
        tmp_path,
    )
    assert done.returncode == 0, done.stderr
    assert Path(done.stdout.strip()) == other_root / "detail" / "__init__.py"


# --- a run's copy of the code (DESIGN_PLAN.md §6, A run keeps its code) ------------- #

#: A stand-in for a process of a run that starts processes of its own. It prints the
#: `detail` it imported, and the one each of two children imported. The first is started
#: the way every child is, with the default `module_env()`. The second is started from
#: an environment with no `PYTHONPATH` at all, so nothing it inherits names the copy.
_PARENT_OF_A_CHILD = """
import json
import os
import subprocess

import detail
from detail.core import child_python


def child(env):
    done = subprocess.run(
        child_python.module_command("detail.core.child_python"),
        env=env,
        capture_output=True,
        encoding="utf-8",
        timeout=60,
    )
    return done.stdout.strip() if done.returncode == 0 else "failed: " + done.stderr


bare = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
print(
    json.dumps(
        {
            "own": detail.__file__,
            "child": child(child_python.module_env()),
            "child_from_a_bare_environment": child(child_python.module_env(bare)),
        }
    )
)
"""


def _same_file(a: str | Path, b: str | Path) -> bool:
    return os.path.normcase(os.path.realpath(a)) == os.path.normcase(
        os.path.realpath(b)
    )


def _copy_package_file() -> Path:
    """``detail/__init__.py`` of this test process's copy, which the copy store made."""
    code = code_stand_in.session_copy()
    package_file = code.root / "detail" / "__init__.py"
    assert package_file.is_file()
    # The copy is another folder than the package this process runs, or a child that
    # imported the wrong one could not be told from one that imported the right one.
    assert not _same_file(package_file, detail.__file__)
    return package_file


@pytest.mark.parametrize("kind", ["a plain folder", "another package"])
def test_a_child_started_from_a_copy_imports_the_copy(tmp_path, kind):
    code = code_stand_in.session_copy()
    start = _start_folder(tmp_path, kind)
    done = _child_package_file(
        child_python.module_command("detail.core.child_python", python=code.python),
        child_python.module_env(root=code.root),
        start,
    )
    assert done.returncode == 0, done.stderr
    assert _same_file(done.stdout.strip(), _copy_package_file())


def test_a_child_of_a_child_started_from_a_copy_imports_the_copy_too(tmp_path):
    # The second start names no copy. It lands on the copy because a process running
    # from a copy has the copy as its own package folder, which is what the default
    # `module_env()` puts first: also for a child whose environment was cleared of the
    # path the first start set.
    code = code_stand_in.session_copy()
    start = _start_folder(tmp_path, "another package")
    stand_in = tmp_path / "stand_in"
    stand_in.mkdir()
    (stand_in / "parent_of_a_child.py").write_text(_PARENT_OF_A_CHILD, encoding="utf-8")
    done = _child_package_file(
        child_python.module_command("parent_of_a_child", python=code.python),
        child_python.module_env(
            {**os.environ, "PYTHONPATH": str(stand_in)}, root=code.root
        ),
        start,
    )
    assert done.returncode == 0, done.stderr
    told = json.loads(done.stdout)
    assert _same_file(told["own"], _copy_package_file()), told
    assert _same_file(told["child"], _copy_package_file()), told
    assert _same_file(told["child_from_a_bare_environment"], _copy_package_file()), told


def test_the_same_child_started_without_the_copy_would_import_this_package(tmp_path):
    # The two tests above can fail: the same child from the same folder, started the way
    # every child was before a run had a copy, reports the package this process runs.
    start = _start_folder(tmp_path, "another package")
    done = _child_package_file(
        child_python.module_command("detail.core.child_python"),
        child_python.module_env(),
        start,
    )
    assert done.returncode == 0, done.stderr
    assert _same_file(done.stdout.strip(), detail.__file__)
    assert not _same_file(done.stdout.strip(), _copy_package_file())
