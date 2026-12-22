"""A small stand-in ``detail`` package in a temporary folder (``DESIGN_PLAN.md`` §6 *A run
keeps its code*).

The tests of the file list, the fingerprint, the start record and the copy store need a
package they can change: a file edited, added or removed. Changing the real package would
change the code the suite is running. So they build this one and point the two seams at
it: ``buildinfo.source_root`` (the folder holding the package) and
``codefiles.package_dir`` (the package folder), as ``locations.CONFIG_DIR`` is pointed at
a folder of the test's own.
"""

from __future__ import annotations

from pathlib import Path

from detail import __version__
from detail.core import buildinfo
from detail.core import codefiles

#: The files of the stand-in package, as ``package_files`` lists them.
FILES = (
    "__init__.py",
    "cli.py",
    "configs/baselines/README.md",
    "core/__init__.py",
    "core/late.py",
    "gui/resources/app_icon.png",
)

PYPROJECT = """\
[project]
name = "detail"
requires-python = ">=3.12"
dependencies = ["numpy>=2", "zarr>=3.2"]

[project.optional-dependencies]
torch = ["torch<2.16", "torchvision"]
dev = ["pytest"]
docs = ["mkdocs"]
"""


def make_package(root: Path) -> Path:
    """Write the stand-in package under ``root`` and return its folder, ``root/detail``.

    Its version is the running Detail's, so a build named from it reads as the real one
    would.
    """
    package = Path(root) / "detail"
    for rel in FILES:
        path = package / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if rel.endswith(".png"):
            path.write_bytes(b"\x89PNG stand-in")
        elif rel == "__init__.py":
            path.write_text(f'__version__ = "{__version__}"\n', encoding="utf-8")
        else:
            path.write_text(f"# {rel}\n", encoding="utf-8")
    (Path(root) / "pyproject.toml").write_text(PYPROJECT, encoding="utf-8")
    return package


def use_package(monkeypatch, package: Path) -> None:
    """Make ``package`` the package this process runs, with no start recorded yet: what a
    freshly started process sees."""
    package = Path(package)
    monkeypatch.setattr(buildinfo, "source_root", lambda: package.parent)
    monkeypatch.setattr(codefiles, "package_dir", lambda: package)
    forget_start(monkeypatch)
    buildinfo.build_info.cache_clear()
    buildinfo._is_own_checkout.cache_clear()


def forget_start(monkeypatch) -> None:
    """Drop the recorded start, as a newly started process has none. The suite's own is
    back when the test ends."""
    monkeypatch.setattr(codefiles, "_started", None)
    monkeypatch.setattr(codefiles, "_noted", False)
