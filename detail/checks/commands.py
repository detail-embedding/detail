"""Machine-tailored, copy-paste install sequences — the actionable side of a failing check.

A failing check (``api/checks``) says *what* is missing; this module says *how to fix it*
with the complete command sequence to run, from opening a terminal to verifying. It uses the
paths the running tool actually knows — the detail source tree and the active environment — so
the commands are ready to paste, not templates to fill in. Two sequences are produced, one per
OS (macOS/Linux and Windows PowerShell): the sequence for the OS the tool is running on carries
real absolute paths; the other OS's carries the relative forms (it can't know that machine's
folders), clearly the docs form.

Pure and Qt-free (``os`` / ``sys`` / ``pathlib``, no backend imports), so both the CLI
(``detail doctor``) and the GUI (``Sam3BackendPage``) reach it through ``api/checks``. The
invariant parts of the commands (repo URL, extras, the setuptools cap, the Windows Triton line)
are written in the install pages only where a reader types them (the extras); the rest
reach the reader through this module, in ``detail doctor`` and the SAM 3 backend screen.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

SAM3_REPO_URL = "https://github.com/facebookresearch/sam3"
# Kept in sync with the install pages' install line. The full set the tool needs to run.
DETAIL_EXTRAS = "yolo,torch,gui,analysis,sam3"
# The extra holding the libraries SAM 3 imports but its own package does not declare.
SAM3_EXTRA = "sam3"

_REPO_PLACEHOLDER = "<your detail folder>"


@dataclass(frozen=True)
class SetupStep:
    """One command plus a concise description of what it does."""

    command: str
    note: str


@dataclass(frozen=True)
class SetupScript:
    """A full, ordered install sequence for one OS — from opening a terminal to verifying."""

    os_label: str
    is_current: bool  # the OS the tool is running on (real paths + the terminal button)
    steps: tuple[SetupStep, ...]

    @property
    def commands(self) -> tuple[str, ...]:
        return tuple(step.command for step in self.steps)

    def as_script(self) -> str:
        """The sequence as a copy-paste block, each command under a ``#`` description.

        ``#`` is a comment in both bash and PowerShell, so the block pastes and runs as-is.
        """
        lines: list[str] = []
        for step in self.steps:
            lines.append(f"# {step.note}")
            lines.append(step.command)
        return "\n".join(lines)


def detail_repo_root() -> Path | None:
    """The detail source tree (an editable install), or None if installed non-editably.

    ``detail/checks/commands.py`` sits two levels under the repo root; the ``pyproject.toml``
    check rejects a site-packages location (a non-editable install has no repo to point at).
    """
    root = Path(__file__).resolve().parents[2]
    return root if (root / "pyproject.toml").exists() else None


def active_env_dir() -> Path | None:
    """The active environment's directory when it is a virtualenv / uv venv, else None."""
    prefix = Path(sys.prefix)
    return prefix if (prefix / "pyvenv.cfg").exists() else None


def _ps_quote(path: str) -> str:
    """A PowerShell argument for ``path``: quoted when it holds a space (C:\\Users\\Jo Smith)."""
    return f'"{path}"' if " " in path else path


def _ps_run(exe: str) -> str:
    """A PowerShell line start that runs ``exe``: a quoted path needs the call operator."""
    quoted = _ps_quote(exe)
    return f"& {quoted}" if quoted != exe else exe


def _windows_steps(
    *, real: bool, repo: Path | None, env: Path | None
) -> list[SetupStep]:
    """The Windows sequence. It never activates the environment, and never reinstalls detail.

    Activation runs a PowerShell script, which the default execution policy and security
    software both block, so every line names the environment instead: ``uv`` finds
    ``.venv`` in the folder it runs from, and the check calls ``detail.exe`` by its path.
    When the running environment is anywhere else, each ``uv`` line names its Python with
    ``--python``, so the packages can only land in the environment this app runs from.

    The block is run while Detail is open (the page that shows it says so), and Windows locks
    a running program's files. Reinstalling detail (``uv pip install -e .``) rewrites
    ``detail-gui.exe``, so it fails there with "being used by another process". The libraries
    SAM 3 needs come from detail's ``sam3`` extra with ``-r pyproject.toml --extra sam3``,
    which installs dependencies only, never detail itself.
    """
    if real:
        cd_target = _ps_quote(str(repo))
        sam3 = _ps_quote(str(repo.parent / "sam3"))
    else:
        cd_target = _REPO_PLACEHOLDER
        sam3 = "..\\sam3"
    uv_target = ""
    detail_exe = ".venv\\Scripts\\detail.exe"
    if real and env is not None and env.resolve() != (repo / ".venv").resolve():
        uv_target = f" --python {_ps_quote(str(env / 'Scripts' / 'python.exe'))}"
        detail_exe = _ps_run(str(env / "Scripts" / "detail.exe"))
    uv = f"uv pip install{uv_target}"
    return [
        SetupStep(f"cd {cd_target}", "Go to your detail folder"),
        SetupStep(
            f"{uv} -r pyproject.toml --extra {SAM3_EXTRA}",
            "Install the libraries SAM 3 needs",
        ),
        SetupStep(
            f"git clone {SAM3_REPO_URL} {sam3}",
            "Download the SAM 3 source (Meta ships it off PyPI)",
        ),
        SetupStep(f"{uv} -e {sam3} --no-deps", "Install the SAM 3 package"),
        SetupStep(f'{uv} "setuptools<81"', "Pin a setuptools the SAM 3 build needs"),
        SetupStep(f"{uv} triton-windows", "Install Triton (Windows only)"),
        SetupStep(f"{detail_exe} model check sam3", "Check that SAM 3 is installed"),
    ]


def _posix_steps(*, real: bool, repo: Path | None, env: Path | None) -> list[SetupStep]:
    """The macOS / Linux sequence: activate the environment, then install into it."""
    if real:
        cd_target = str(repo)
        sam3 = str(repo.parent / "sam3")
        env_dir = str(env) if env is not None else f"{cd_target}/.venv"
    else:
        cd_target = _REPO_PLACEHOLDER
        sam3 = "../sam3"
        env_dir = ".venv"
    return [
        SetupStep(f"cd {cd_target}", "Go to your detail folder"),
        SetupStep(f"source {env_dir}/bin/activate", "Activate the detail environment"),
        SetupStep(
            f'uv pip install -e ".[{DETAIL_EXTRAS}]"',
            "Install detail and the models it needs",
        ),
        SetupStep(
            f"git clone {SAM3_REPO_URL} {sam3}",
            "Download the SAM 3 source (Meta ships it off PyPI)",
        ),
        SetupStep(f"uv pip install -e {sam3} --no-deps", "Install the SAM 3 package"),
        SetupStep(
            'uv pip install "setuptools<81"', "Pin a setuptools the SAM 3 build needs"
        ),
        SetupStep("detail model check sam3", "Check that SAM 3 is installed"),
    ]


def _script(
    *, windows: bool, is_current: bool, repo: Path | None, env: Path | None
) -> SetupScript:
    # The non-running OS (or a non-editable install) cannot know its absolute paths, so it
    # gets the relative docs forms and a placeholder folder to cd into.
    real = is_current and repo is not None
    if windows:
        steps = _windows_steps(real=real, repo=repo, env=env)
    else:
        steps = _posix_steps(real=real, repo=repo, env=env)
    os_label = "Windows" if windows else "macOS / Linux"
    return SetupScript(os_label, is_current, tuple(steps))


def setup_scripts() -> list[SetupScript]:
    """The full install sequence for each OS, the running OS first (with real paths)."""
    repo = detail_repo_root()
    env = active_env_dir()
    current_windows = os.name == "nt"
    scripts = [
        _script(windows=False, is_current=not current_windows, repo=repo, env=env),
        _script(windows=True, is_current=current_windows, repo=repo, env=env),
    ]
    scripts.sort(key=lambda s: not s.is_current)
    return scripts


def current_script() -> SetupScript:
    """The install sequence for the OS the tool is running on."""
    return next(s for s in setup_scripts() if s.is_current)


def terminal_name(platform: str | None = None) -> str:
    """The terminal app's name on this platform, for the Open-terminal button label."""
    name = platform if platform is not None else sys.platform
    if name == "darwin":
        return "Terminal"
    if name.startswith("win"):
        return "PowerShell"
    return "terminal"


def terminal_launch_argv(
    repo_dir: str, *, platform: str | None = None
) -> list[str] | None:
    """The argv to open a native terminal already in ``repo_dir``, or None if unsupported.

    macOS opens Terminal.app there; Windows opens a PowerShell window there. Linux has no
    single reliable command across desktops, so the caller should offer a note instead.
    """
    name = platform if platform is not None else sys.platform
    if name == "darwin":
        return ["open", "-a", "Terminal", repo_dir]
    if name.startswith("win"):
        return [
            "cmd",
            "/c",
            "start",
            "",
            "powershell",
            "-NoExit",
            "-Command",
            f"Set-Location -LiteralPath '{repo_dir}'",
        ]
    return None
