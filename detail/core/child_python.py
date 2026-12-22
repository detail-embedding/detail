"""Start a child Python that imports the same ``detail`` this process imported.

``python -m some.module`` puts the folder the child was started in first on its import
path. So a child started from a folder that holds a folder named ``detail`` imports that
folder, not this install's package. With the clone at ``~/detail``, the home folder is
such a folder: the setup probe, started there, found a ``detail`` with no ``__version__``
and no file, and every check came back "readiness probe unavailable".

Two things make the child's answer independent of where it was started:

- ``-P`` keeps the start folder off the child's import path.
- This process's own package folder goes first on ``PYTHONPATH``, so the child imports
  the package this process is running, even where a fresh interpreter would find another
  one (a test run inside a second checkout of the repository).

Every child Python that imports ``detail`` is started through :func:`module_command` and
:func:`module_env`. Guard: ``tests/core/test_child_python.py``.

**A process of a run** starts from the run's copy of the code, not from this process's
package (``DESIGN_PLAN.md`` §6 *A run keeps its code*): ``local.start_detached`` names the
copy's interpreter (``python=``) and its folder (``root=``).
"""

import os
import sys
import sysconfig
from collections.abc import Mapping
from pathlib import Path


def package_root() -> Path:
    """The folder that holds the ``detail`` package this process is running."""
    # From this file, not `detail.__file__`: that is None in a process that was itself
    # started from the wrong folder.
    return Path(__file__).resolve().parents[2]


def same_folder(a: Path | str, b: Path | str) -> bool:
    """Whether two paths name one folder, whatever their spelling, links or letter case."""
    return os.path.normcase(os.path.realpath(a)) == os.path.normcase(
        os.path.realpath(b)
    )


def interpreter() -> str:
    """The running interpreter's path: the one name for it outside the allowed docs
    builds."""
    return sys.executable


def module_command(module: str, *args: str, python: str | None = None) -> list[str]:
    """The command line that runs ``module`` in a child Python.

    Args:
        python: The interpreter to run it with. Default: this process's own.
    """
    return [python or interpreter(), "-P", "-m", module, *args]


def module_env(
    env: Mapping[str, str] | None = None, *, root: Path | None = None
) -> dict[str, str]:
    """``env`` (default: this process's environment) with a package folder first on the
    path.

    Args:
        env: The environment to start from. It is copied, never changed.
        root: The folder holding the ``detail`` package the child must import: a run's
            copy of the code. Default: the one this process is running, which is what
            makes a child of a child right, since a process running from a copy has the
            copy as its own package folder.

    Returns:
        A new environment for the child started with :func:`module_command`.
    """
    child_env = dict(os.environ if env is None else env)
    inherited = child_env.get("PYTHONPATH")
    if root is None:
        root = package_root()
        if _is_site_packages(root):
            # A regular install: every child finds it there, and site-packages put ahead
            # of the standard library could shadow a standard module.
            return child_env
    elif inherited:
        # A copy is never in site-packages, so there is no shortcut for it. An entry
        # that is the copy already is dropped, so a chain of starts does not grow the
        # path.
        inherited = os.pathsep.join(
            entry
            for entry in inherited.split(os.pathsep)
            if not entry or not same_folder(entry, root)
        )
    child_env["PYTHONPATH"] = (
        f"{root}{os.pathsep}{inherited}" if inherited else str(root)
    )
    return child_env


def _is_site_packages(folder: Path) -> bool:
    paths = sysconfig.get_paths()
    return folder in {Path(paths[key]).resolve() for key in ("purelib", "platlib")}


if __name__ == "__main__":
    # `python -m detail.core.child_python`: which `detail` a child started this way
    # imports. The guard runs it from folders that hold another `detail`.
    import detail

    print(detail.__file__)
