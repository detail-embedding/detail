"""Real children, started from folders that hold another ``detail``.

The behaviour half of ``tests/core/test_child_python.py``, whose docstring has the class.
Kept apart because each test here starts an interpreter, which the guard tier may not.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import detail
from detail.core import child_python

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
