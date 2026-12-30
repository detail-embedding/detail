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

A process of a run starts from the run's copy of the code, not from this process's
package (``DESIGN_PLAN.md`` §6 *A run keeps its code*): the same two functions are given
the copy's interpreter (``python=``) and its folder (``root=``). The copy then goes first
on the path, and an inherited entry that is the same folder is dropped, so a chain of
starts does not grow the path.

This file is the scan and the helper's own arithmetic: no child is started here, so it can
run in the guard tier. ``tests/core/test_child_python_children.py`` starts real children
from folders that hold another ``detail``.
"""

import ast
import functools
import os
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


def test_two_spellings_of_one_folder_are_the_same_folder(tmp_path):
    folder = tmp_path / "Copies" / "abc"
    folder.mkdir(parents=True)
    assert child_python.same_folder(folder, f"{folder}{os.sep}.")
    assert child_python.same_folder(folder, folder / ".." / "abc")
    assert not child_python.same_folder(folder, folder.parent)
    if os.name != "nt":
        link = tmp_path / "link"
        link.symlink_to(folder, target_is_directory=True)
        assert child_python.same_folder(link, folder)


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


# --- what the helper builds --------------------------------------------------------- #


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


def test_the_command_runs_the_interpreter_it_is_given():
    command = child_python.module_command(
        "detail.executor.worker", "/runs/one", python="/copies/python"
    )
    assert command == [
        "/copies/python",
        "-P",
        "-m",
        "detail.executor.worker",
        "/runs/one",
    ]


def test_the_command_runs_this_interpreter_when_it_is_given_none():
    own = child_python.interpreter()
    assert own == sys.executable
    assert child_python.module_command("detail.x")[0] == own
    assert child_python.module_command("detail.x", python=None)[0] == own


# --- a run's copy of the code as the root (DESIGN_PLAN.md §6) ---------------------- #


@pytest.fixture
def copy_root(tmp_path):
    """A folder standing in for a run's copy. Real, because the same folder under two
    spellings is told by asking the file system."""
    root = tmp_path / "copies" / "9f2c41d07a6be315"
    root.mkdir(parents=True)
    return root


def _path_entries(env: dict[str, str]) -> list[str]:
    return env["PYTHONPATH"].split(os.pathsep)


def test_a_copy_goes_first_and_the_inherited_entries_keep_their_order(copy_root):
    given = {"PYTHONPATH": os.pathsep.join(["first", "second", "third"]), "OTHER": "x"}
    env = child_python.module_env(given, root=copy_root)
    assert _path_entries(env) == [str(copy_root), "first", "second", "third"]
    assert env["OTHER"] == "x"
    assert given["PYTHONPATH"] == os.pathsep.join(["first", "second", "third"])
    assert child_python.module_env({}, root=copy_root)["PYTHONPATH"] == str(copy_root)


#: The copy's folder, written the ways a path list comes to hold it a second time.
_SPELLINGS = {
    "as it is": lambda root: str(root),
    "with a trailing dot": lambda root: os.path.join(root, "."),
    "with a trailing separator": lambda root: str(root) + os.sep,
    "through a neighbour and back": lambda root: os.path.join(
        root.parent, "neighbour", "..", root.name
    ),
}
if os.name == "nt":
    _SPELLINGS["in capitals"] = lambda root: str(root).upper()


@pytest.mark.parametrize("spelling", sorted(_SPELLINGS))
def test_an_inherited_entry_that_is_the_copy_is_removed_however_it_is_spelled(
    copy_root, spelling
):
    again = _SPELLINGS[spelling](copy_root)
    given = {"PYTHONPATH": os.pathsep.join(["first", again, "second", again])}
    env = child_python.module_env(given, root=copy_root)
    assert _path_entries(env) == [str(copy_root), "first", "second"]


@pytest.mark.skipif(os.name == "nt", reason="needs a POSIX link")
def test_an_inherited_link_to_the_copy_is_removed(copy_root, tmp_path):
    link = tmp_path / "link"
    link.symlink_to(copy_root, target_is_directory=True)
    given = {"PYTHONPATH": os.pathsep.join([str(link), "first"])}
    env = child_python.module_env(given, root=copy_root)
    assert _path_entries(env) == [str(copy_root), "first"]


def test_a_chain_of_starts_from_one_copy_does_not_grow_the_path(copy_root):
    once = child_python.module_env({"PYTHONPATH": "first"}, root=copy_root)
    twice = child_python.module_env(once, root=copy_root)
    assert twice == once
    assert _path_entries(twice) == [str(copy_root), "first"]


def test_another_copy_on_the_inherited_path_is_kept_behind_this_one(copy_root):
    # Only the entry that is this copy is dropped: a neighbour with a different key is
    # some other folder, and what else the path holds is not this function's to judge.
    other = copy_root.parent / "0123456789abcdef"
    other.mkdir()
    env = child_python.module_env({"PYTHONPATH": str(other)}, root=copy_root)
    assert _path_entries(env) == [str(copy_root), str(other)]


def test_a_copy_is_put_on_the_path_even_where_the_site_packages_shortcut_applies(
    monkeypatch,
):
    # The shortcut is for the default root only: a regular install is found without
    # help, a copy never is. Asked two ways: every folder taken for site-packages, and
    # the real site-packages folder given as the root.
    site_packages = Path(sysconfig.get_paths()["purelib"]).resolve()
    assert child_python._is_site_packages(site_packages)
    env = child_python.module_env({"PYTHONPATH": "first"}, root=site_packages)
    assert _path_entries(env) == [str(site_packages), "first"]

    monkeypatch.setattr(child_python, "_is_site_packages", lambda folder: True)
    assert "PYTHONPATH" not in child_python.module_env({})  # the default still takes it
    env = child_python.module_env({}, root=site_packages)
    assert env["PYTHONPATH"] == str(site_packages)


def test_the_default_root_leaves_the_inherited_path_as_it_was(monkeypatch):
    # Without `root` nothing changed: this process's package first, then the inherited
    # list exactly as it came, an entry that names the package again included.
    monkeypatch.setattr(child_python, "_is_site_packages", lambda folder: False)
    root = str(child_python.package_root())
    inherited = os.pathsep.join(["first", os.path.join(root, "."), "second"])
    for env in (
        child_python.module_env({"PYTHONPATH": inherited}),
        child_python.module_env({"PYTHONPATH": inherited}, root=None),
    ):
        assert env["PYTHONPATH"] == root + os.pathsep + inherited


def test_the_default_environment_is_this_processs_own(monkeypatch, copy_root):
    monkeypatch.setattr(child_python, "_is_site_packages", lambda folder: False)
    monkeypatch.setenv("PYTHONPATH", "from-the-process")
    monkeypatch.setenv("CHILD_PYTHON_PROBE", "kept")
    own = child_python.module_env()
    assert own["PYTHONPATH"] == (
        str(child_python.package_root()) + os.pathsep + "from-the-process"
    )
    assert own["CHILD_PYTHON_PROBE"] == "kept"
    copied = child_python.module_env(root=copy_root)
    assert _path_entries(copied) == [str(copy_root), "from-the-process"]
    assert copied["CHILD_PYTHON_PROBE"] == "kept"
    assert os.environ["PYTHONPATH"] == "from-the-process"  # copied, never changed
