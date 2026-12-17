"""CI installs the versions uv.lock names, and only a pull request moves them.

**The class: a test run whose result depends on the day it ran.** With no lock, every CI job
installed the newest release of every library. On 2026-12-15 two releases (PyAV 19.1, which
deprecated the stream attributes the video code set, and pytest-xdist 3.9.0, which fixed the
hang a watchdog test reproduces) turned `main` red with no commit in this repository, and every
open pull request inherited the failure as if it were its own.

The mechanism is `.github/actions/constraints`: it exports uv.lock as a pip constraints file,
refusing a lock that no longer matches pyproject.toml, and every install passes it with `-c`.
Versions move through the weekly Dependabot pull request (`.github/dependabot.yml`), which
changes uv.lock alone, so the tier filter must treat uv.lock as touching every tier.

The class re-opens when a job grows a `pip install` that floats: these tests read every
workflow and action for one.
"""

from __future__ import annotations

import pathlib
import re

import yaml

REPO = pathlib.Path(__file__).resolve().parent.parent
GITHUB = REPO / ".github"

_PIP_INSTALL = re.compile(r"\bpip install\b(?P<args>.*)")
_EXACT_PIN = re.compile(r"^[A-Za-z0-9_.\-\[\]]+==[A-Za-z0-9_.+\-]+$")


def floating_install(line: str) -> str | None:
    """The `pip install` in a shell line that can pick up a new release, or None.

    An install floats unless it passes a constraints file (`-c`) or names only exact
    `name==version` pins.
    """
    match = _PIP_INSTALL.search(line)
    if match is None:
        return None
    args = match.group("args").split()
    if "-c" in args or any(arg.startswith("--constraint") for arg in args):
        return None
    packages = [arg.strip("\"'") for arg in args if not arg.startswith("-")]
    if packages and all(_EXACT_PIN.match(package) for package in packages):
        return None
    return match.group(0).strip()


def _run_lines(path: pathlib.Path) -> list[str]:
    lines = []

    def walk(node: object) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "run" and isinstance(value, str):
                    lines.extend(value.splitlines())
                else:
                    walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(yaml.safe_load(path.read_text(encoding="utf-8-sig")))
    return lines


def _ci_files() -> list[pathlib.Path]:
    return sorted(GITHUB.glob("workflows/*.yml")) + sorted(
        GITHUB.glob("actions/*/action.yml")
    )


def test_the_floating_install_check_tells_the_cases_apart():
    assert floating_install('pip install -e ".[docs]"') == 'pip install -e ".[docs]"'
    assert (
        floating_install("pip install torch torchvision --extra-index-url x")
        is not None
    )
    assert floating_install("pip install black>=26") is not None
    assert floating_install('pip install -c "$CONSTRAINTS" -e ".[docs]"') is None
    assert floating_install("pip install --constraint=c.txt numba") is None
    assert floating_install("pip install black==26.10.1") is None
    assert floating_install('python -m pip install "uv==0.11.21"') is None
    assert floating_install("echo nothing to install") is None


def test_every_install_in_ci_is_pinned():
    files = _ci_files()
    assert len(files) >= 4, files  # ci, docs, cla, and the setup action at least
    floating = [
        f"{path.relative_to(REPO)}: {found}"
        for path in files
        for line in _run_lines(path)
        if (found := floating_install(line))
    ]
    assert not floating, (
        "These installs take whatever was released today; pass the constraints from "
        ".github/actions/constraints with -c, or pin with ==:\n" + "\n".join(floating)
    )


def test_the_lock_is_committed_and_exported_strictly():
    assert (REPO / "uv.lock").is_file()
    action = (GITHUB / "actions/constraints/action.yml").read_text(encoding="utf-8-sig")
    # --locked is the check that pyproject.toml and uv.lock still agree.
    assert "uv export --locked" in action


def test_a_lock_only_change_runs_every_tier():
    """Dependabot's pull request changes uv.lock alone; it must not skip the gui or slow tier."""
    ci = yaml.safe_load((GITHUB / "workflows/ci.yml").read_text(encoding="utf-8-sig"))
    filters = yaml.safe_load(ci["jobs"]["changes"]["steps"][-1]["with"]["filters"])
    assert filters, "the tier filter moved; point this test at it"
    for tier, patterns in filters.items():
        assert "uv.lock" in patterns, f"the {tier} filter misses a lock-only change"


def test_upgrades_move_only_the_lock():
    config = yaml.safe_load((GITHUB / "dependabot.yml").read_text(encoding="utf-8-sig"))
    (update,) = [u for u in config["updates"] if u["package-ecosystem"] == "uv"]
    # Users install against pyproject.toml's ranges; a bot must not raise them.
    assert update["versioning-strategy"] == "lockfile-only"
