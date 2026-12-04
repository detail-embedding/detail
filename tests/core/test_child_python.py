"""A child Python imports this install's ``detail``, wherever Detail was started from.

The class: **a child interpreter resolves the package from the folder it was started in,
not from the install that started it.** ``python -m some.module`` puts the current folder
first on the child's import path. A folder there named ``detail`` then stands in for the
package:

- With no ``__init__.py`` (a home folder holding the clone at ``~/detail``) it becomes the
  top-level package, an empty one. Under an editable install the submodules still load, so
  nothing fails at import. What breaks is whatever reads the package itself: the setup
  probe died on ``Path(detail.__file__)``, so ``detail doctor`` said "readiness probe
  unavailable" on every row and the Configuration checklist said "no NVIDIA GPU detected"
  on a computer whose GPU worked; a worker could not read ``detail.__version__``, so every
  run started there logged "could not publish run facts".
- With an ``__init__.py`` (a second checkout) the child runs the other checkout's package
  under this install's interpreter.

How it hid: the documented launch begins with ``cd ~/detail``, and the test suite runs from
the repository root. In both, the folder named ``detail`` in the current folder *is* the
package, so the wrong lookup gives the right answer. It showed the first time Detail was
launched from a home folder, by a launcher and by a command on ``PATH``.

The rule: a child Python that imports ``detail`` is started with
``detail.core.child_python`` (``module_command`` + ``module_env``), which keeps the start
folder off the child's path and puts this process's own package first. Nothing else in
``detail/`` names ``sys.executable``. The two documentation builds do, deliberately: they
set the child's folder themselves, to the checkout whose docs they build, and must import
that checkout's package.
"""

import ast
import functools
import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

import detail
from detail.core import child_python

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PACKAGE = _REPO_ROOT / "detail"
_HELPER = "detail/core/child_python.py"

# Files allowed to name `sys.executable`, with how many times and why. A count, so one
# more use in the same file is still caught.
_ALLOWED = {
    # `mkdocs build`, with cwd set to the docs' own checkout: the page generators must
    # import that checkout's package, which is what the current folder gives them.
    "detail/docs_access.py": 1,
    # `mkdocs serve`, the same.
    "detail/cli.py": 1,
}


def interpreter_references(source: str) -> list[int]:
    """Line numbers where ``source`` names the running interpreter's path.

    Any ``<name>.executable`` attribute and any ``from sys import executable``: wider than
    ``sys.executable`` on purpose, so ``import sys as system`` does not slip past.
    """
    lines = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Attribute) and node.attr == "executable":
            lines.append(node.lineno)
        elif isinstance(node, ast.ImportFrom) and node.module == "sys":
            if any(alias.name == "executable" for alias in node.names):
                lines.append(node.lineno)
    return sorted(lines)


def unexpected_references(counts: dict[str, int]) -> dict[str, int]:
    """Files whose count of interpreter references is not the allowed one."""
    return {
        path: count
        for path, count in counts.items()
        if path != _HELPER and count != _ALLOWED.get(path, 0)
    }


@functools.cache
def _counts() -> dict[str, int]:
    found = {}
    for path in sorted(_PACKAGE.rglob("*.py")):
        count = len(interpreter_references(path.read_text(encoding="utf-8-sig")))
        if count:
            found[path.relative_to(_REPO_ROOT).as_posix()] = count
    return found


# --- every child goes through the helper ---------------------------------------------- #


def test_only_the_helper_and_the_docs_builds_name_the_interpreter():
    counts = _counts()
    assert _HELPER in counts  # the scan reads the package: it sees the helper's own use
    assert unexpected_references(counts) == {}


def test_every_allowed_file_still_needs_its_allowance():
    counts = _counts()
    assert {path: counts.get(path, 0) for path in _ALLOWED} == _ALLOWED


@pytest.mark.parametrize(
    "source",
    [
        'subprocess.run([sys.executable, "-m", "detail.executor.worker"])',
        "python = sys.executable",
        "import sys as system\ncmd = (system.executable, '-m', 'detail.x')",
        "from sys import executable",
        'cmd = [\n    sys.executable,\n    "-m",\n    "detail.x",\n]',
    ],
)
def test_the_scan_would_catch_each_way_to_name_the_interpreter(source):
    assert interpreter_references(source) != []


def test_the_scan_passes_a_child_started_through_the_helper():
    source = 'subprocess.run(child_python.module_command("detail.x"))'
    assert interpreter_references(source) == []


def test_the_allowance_would_catch_a_new_file_and_a_second_use():
    assert unexpected_references({"detail/gui/app.py": 1}) == {"detail/gui/app.py": 1}
    assert unexpected_references({"detail/cli.py": 2}) == {"detail/cli.py": 2}
    assert unexpected_references({"detail/cli.py": 1, _HELPER: 1}) == {}


# --- the child imports this package from any start folder ----------------------------- #


def _start_folder(tmp_path: Path, kind: str) -> Path:
    """A folder to start from that holds its own ``detail``."""
    start = tmp_path / "start"
    (start / "detail").mkdir(parents=True)
    if kind == "another package":
        (start / "detail" / "__init__.py").write_text("", encoding="utf-8")
    return start


def _child_package_file(command: list[str], env: dict[str, str], cwd: Path):
    return subprocess.run(
        command, env=env, cwd=cwd, capture_output=True, text=True, timeout=60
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


def test_the_child_environment_puts_this_package_first_and_keeps_the_rest(monkeypatch):
    monkeypatch.setattr(child_python, "_is_site_packages", lambda folder: False)
    given = {"PYTHONPATH": "elsewhere", "OTHER": "kept"}
    env = child_python.module_env(given)
    root = str(child_python.package_root())
    assert env["PYTHONPATH"] == root + os.pathsep + "elsewhere"
    assert env["OTHER"] == "kept"
    assert given == {"PYTHONPATH": "elsewhere", "OTHER": "kept"}  # copied, not changed
    assert child_python.module_env({})["PYTHONPATH"] == root


def test_a_regular_install_adds_nothing_to_the_path(monkeypatch):
    monkeypatch.setattr(child_python, "_is_site_packages", lambda folder: True)
    assert "PYTHONPATH" not in child_python.module_env({})


def test_site_packages_is_told_from_a_checkout():
    site_packages = Path(sysconfig.get_paths()["purelib"]).resolve()
    assert child_python._is_site_packages(site_packages)
    assert not child_python._is_site_packages(_REPO_ROOT)


def test_the_package_root_is_the_folder_holding_this_package():
    assert child_python.package_root() == Path(detail.__file__).resolve().parents[1]


def test_the_command_keeps_the_start_folder_off_the_path_and_passes_arguments():
    command = child_python.module_command("detail.executor.worker", "/runs/one")
    assert command == [
        sys.executable,
        "-P",
        "-m",
        "detail.executor.worker",
        "/runs/one",
    ]
