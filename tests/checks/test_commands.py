"""Machine-tailored install sequences (§1): the per-OS scripts, real-path detection, the
terminal-launch argv, and that the invariant command parts stay in step with the written
install pages (the drift guard): the extras in docs/getting-started.md (macOS).

The SAM 3 clone line, the setuptools cap and the Windows Triton line were once written out on
the macOS page too, in a from-source section that repeated Configure Detail. That section is
gone: a reader gets those commands from this module (`detail doctor`, the SAM 3 backend
screen), so there is no written copy left for them to drift from.

The class guarded here: **a Windows command that only works in an activated environment.**
Activating runs `.venv\\Scripts\\Activate.ps1`, a PowerShell script. Windows' default
execution policy blocks it, and on a university laptop CylancePROTECT blocked it again
("powershell.exe performed a suspicious action") with no setting a user can change. After
that, every instruction that assumed activation failed: the SAM 3 screen's script began with
the activate line and ended with a bare `detail model check sam3` ("not recognized"), and a
bare `python` reached the system Python ("No module named torch"). Everything works without
activation: `uv` finds `.venv` in the folder it runs from, and the programs are called by
their path, `.venv\\Scripts\\detail.exe`. So no Windows command the app gives may depend
on activation, which ``_needs_activation`` defines, and it is applied to every form of the
generated Windows script.

An earlier guard here held the Windows activate line to its extensionless spelling (one
shipped `Activate.ps1`). Windows no longer activates, so that class cannot recur and the
guard was retired with it. macOS / Linux keep activation.

A second class: **a command the app gives for running while Detail is open that replaces one
of Detail's own files.** Windows locks a running program's files. The SAM 3 screen's block is
run with Detail open, and on Windows its first install line was
`uv pip install -e ".[yolo,torch,gui,analysis,sam3]"`, which rebuilds detail and replaces
`.venv\\Scripts\\detail-gui.exe`. It printed, in red, `error: failed to remove file ...
detail-gui.exe: The process cannot access the file because it is being used by another
process. (os error 32)`, though every line after it worked. The block now installs the `sam3`
extra's libraries with `-r pyproject.toml --extra sam3`, dependencies only, and
``_reinstalls_detail`` is applied to every form of the Windows script.
"""

import re
import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from detail.checks import commands
from detail.checks.commands import (
    DETAIL_EXTRAS,
    SAM3_EXTRA,
    SAM3_REPO_URL,
    current_script,
    detail_repo_root,
    setup_scripts,
    terminal_launch_argv,
    terminal_name,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_GETTING_STARTED = _REPO_ROOT / "docs" / "getting-started.md"
_README = _REPO_ROOT / "README.md"
_PYPROJECT = _REPO_ROOT / "pyproject.toml"

# Packages that publish no macOS wheel. The install command every page and `detail doctor`
# print names every extra in DETAIL_EXTRAS, so one of these in an extra without a marker that
# skips it on a Mac makes that one command unresolvable there. A package added to an extra
# with no macOS arm64 wheel goes here, with `; sys_platform != 'darwin'` in pyproject.toml.
_NO_MACOS_WHEEL = frozenset({"decord"})

#: Programs that exist only on an activated environment's PATH: typed bare, they are
#: "not recognized", or (python, pip) reach a different Python.
_ENV_PROGRAMS = ("detail", "detail-gui", "python", "python3", "pip")


def _needs_activation(command: str) -> bool:
    """Whether a Windows command line works only inside an activated environment."""
    line = command.strip()
    if not line or line.startswith("#"):
        return False
    if re.search(r"\bactivate\b", line, re.IGNORECASE) or "(detail)" in line:
        return True
    first = line.split()[0].lower()
    return first in _ENV_PROGRAMS or first in {f"{p}.exe" for p in _ENV_PROGRAMS}


def _windows_scripts() -> list:
    """Every form the Windows script takes: real paths, docs form, an env elsewhere."""
    repo = Path("C:/Users/Jo Smith/detail")
    return [
        commands._script(windows=True, is_current=True, repo=repo, env=None),
        commands._script(windows=True, is_current=True, repo=repo, env=repo / ".venv"),
        commands._script(
            windows=True, is_current=True, repo=repo, env=Path("C:/envs/detail")
        ),
        commands._script(windows=True, is_current=False, repo=None, env=None),
    ]


def _by_label(label):
    return next(s for s in setup_scripts() if s.os_label == label)


# --- the guard: no Windows command depends on activation --------------------- #
def test_no_windows_script_command_needs_activation():
    for script in _windows_scripts():
        for command in script.commands:
            assert not _needs_activation(command), command


def test_the_activation_scan_would_catch_the_old_windows_lines():
    """The lines the Windows script used to give, each of which failed."""
    for old in (
        ".venv\\Scripts\\Activate",
        "C:\\Users\\jo\\detail\\.venv\\Scripts\\Activate",
        ".venv\\Scripts\\Activate.ps1",
        "detail model check sam3",
        "detail --help",
        "detail-gui",
        "python -m detail.gui",
        "detail.exe doctor",
        "pip install triton-windows",
    ):
        assert _needs_activation(old), old


def test_the_activation_scan_passes_commands_that_name_the_environment():
    for fine in (
        ".venv\\Scripts\\detail.exe model check sam3",
        ".venv\\Scripts\\detail-gui.exe",
        "uv pip install triton-windows",
        "cd $HOME\\detail",
        "# Check that SAM 3 is installed",
        "git clone https://github.com/detail-embedding/detail.git detail",
    ):
        assert not _needs_activation(fine), fine


# --- the guard: no Windows command reinstalls detail while it runs ------------ #
#: An install line whose target is detail's own folder (``.``), with or without extras.
_DETAIL_ITSELF = re.compile(r"""(?:^|\s)["']?\.(?:\[[^\]]*\])?["']?(?:\s|$)""")


def _reinstalls_detail(command: str) -> bool:
    """Whether an install line reinstalls the detail package itself.

    Reinstalling detail rewrites its programs in ``.venv\\Scripts``, and Windows refuses to
    replace ``detail-gui.exe`` while Detail is open.
    """
    line = command.strip()
    return "pip install" in line and bool(_DETAIL_ITSELF.search(line))


def test_no_windows_script_command_reinstalls_detail():
    """The SAM 3 block is run with Detail open (configure.md says so), and its first install
    line used to be `uv pip install -e ".[yolo,torch,gui,analysis,sam3]"`. That rebuilds
    detail and replaces `.venv\\Scripts\\detail-gui.exe`, which Windows has locked, so it
    printed `error: failed to remove file ... detail-gui.exe: The process cannot access the
    file because it is being used by another process. (os error 32)` in red, on a page whose
    readers are told red text means stop. Everything after it still worked. The libraries
    SAM 3 needs now come from `-r pyproject.toml --extra sam3`, which installs dependencies
    only."""
    for script in _windows_scripts():
        for command in script.commands:
            assert not _reinstalls_detail(command), command


def test_the_reinstall_scan_would_catch_the_old_line():
    for old in (
        f'uv pip install -e ".[{DETAIL_EXTRAS}]"',
        "uv pip install --python C:\\envs\\detail\\Scripts\\python.exe "
        f'-e ".[{DETAIL_EXTRAS}]"',
        "uv pip install -e .",
        "uv pip install --editable .",
        "uv pip install .",
        'uv pip install ".[sam3]"',
    ):
        assert _reinstalls_detail(old), old
    for fine in (
        f"uv pip install -r pyproject.toml --extra {SAM3_EXTRA}",
        "uv pip install -e C:\\Users\\jo\\sam3 --no-deps",
        "uv pip install -e ..\\sam3 --no-deps",
        'uv pip install "setuptools<81"',
        "uv pip install triton-windows",
        ".venv\\Scripts\\detail.exe model check sam3",
    ):
        assert not _reinstalls_detail(fine), fine


def test_the_sam3_extra_is_a_real_extra_of_detail():
    extras = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8-sig"))["project"][
        "optional-dependencies"
    ]
    assert SAM3_EXTRA in extras
    assert SAM3_EXTRA in DETAIL_EXTRAS.split(",")


# --- the sequences ------------------------------------------------------------ #
def test_setup_scripts_are_both_oses_current_first():
    scripts = setup_scripts()
    assert {s.os_label for s in scripts} == {"macOS / Linux", "Windows"}
    assert scripts[0].is_current  # the running OS is listed first
    assert sum(s.is_current for s in scripts) == 1


def test_current_script_is_a_full_sequence():
    script = current_script()
    commands_ = script.commands
    assert commands_[0].startswith("cd ")
    if script.os_label == "Windows":
        # SAM 3's libraries, without reinstalling detail (see the file-lock guard below).
        assert any(
            c.startswith("uv pip install")
            and c.endswith(f"-r pyproject.toml --extra {SAM3_EXTRA}")
            for c in commands_
        )
    else:
        assert any(
            c.startswith("uv pip install") and f'-e ".[{DETAIL_EXTRAS}]"' in c
            for c in commands_
        )
    assert any(c.startswith(f"git clone {SAM3_REPO_URL} ") for c in commands_)
    assert any(c.startswith("uv pip install") and "--no-deps" in c for c in commands_)
    assert any(c.endswith('"setuptools<81"') for c in commands_)
    assert commands_[-1].endswith("model check sam3")  # ends by verifying


def test_windows_script_names_the_environment_and_posix_activates():
    win = _by_label("Windows").commands
    mac = _by_label("macOS / Linux").commands
    assert not any("activate" in c.lower() for c in win)
    assert any(c.endswith("triton-windows") for c in win)
    assert not any("triton-windows" in c for c in mac)
    assert any(c.startswith("source ") and "activate" in c for c in mac)
    assert mac[-1] == "detail model check sam3"


def test_windows_script_in_the_detail_folder_uses_its_venv():
    repo = Path("C:/Users/jo/detail")
    script = commands._script(
        windows=True, is_current=True, repo=repo, env=repo / ".venv"
    )
    assert script.commands[0] == f"cd {repo}"
    assert all("--python" not in c for c in script.commands)  # uv finds .venv itself
    assert script.commands[-1] == ".venv\\Scripts\\detail.exe model check sam3"


def test_windows_script_targets_an_environment_elsewhere_explicitly():
    """Run from an environment that is not <repo>\\.venv, a bare `uv pip install` in the
    detail folder would install into .venv, not into the environment the app runs from.
    """
    repo = Path("C:/Users/jo/detail")
    env = Path("C:/envs/detail")
    script = commands._script(windows=True, is_current=True, repo=repo, env=env)
    python = str(env / "Scripts" / "python.exe")
    uv_lines = [c for c in script.commands if c.startswith("uv ")]
    assert len(uv_lines) == 4
    assert all(c.startswith(f"uv pip install --python {python} ") for c in uv_lines)
    assert script.commands[-1] == f"{env / 'Scripts' / 'detail.exe'} model check sam3"


def test_windows_script_quotes_paths_with_spaces():
    repo = Path("C:/Users/Jo Smith/detail")
    env = Path("C:/Users/Jo Smith/envs/detail")
    script = commands._script(windows=True, is_current=True, repo=repo, env=env)
    assert script.commands[0] == f'cd "{repo}"'
    assert f'--python "{env / "Scripts" / "python.exe"}"' in script.commands[1]
    assert script.commands[-1] == (
        f'& "{env / "Scripts" / "detail.exe"}" model check sam3'
    )


def test_current_os_uses_the_real_repo_path():
    # Running from a source checkout: the running OS's sequence carries absolute real paths.
    repo = detail_repo_root()
    assert repo is not None  # this test suite runs from an editable install
    commands_ = current_script().commands
    assert commands_[0] in (f"cd {repo}", f'cd "{repo}"')
    clone = next(c for c in commands_ if c.startswith(f"git clone {SAM3_REPO_URL} "))
    assert str(repo.parent / "sam3") in clone  # sibling of the repo, absolute


def test_other_os_uses_relative_placeholder_forms():
    # The non-running OS can't know its absolute paths, so it shows the relative docs forms.
    other = next(s for s in setup_scripts() if not s.is_current)
    assert other.commands[0] == "cd <your detail folder>"
    assert any("sam3" in c and ".." in c for c in other.commands)  # ../sam3 or ..\sam3


def test_terminal_launch_argv_per_platform():
    assert terminal_launch_argv("/x", platform="darwin") == [
        "open",
        "-a",
        "Terminal",
        "/x",
    ]
    win = terminal_launch_argv("C:/x", platform="win32")
    assert win is not None and win[:3] == ["cmd", "/c", "start"]
    assert "C:/x" in " ".join(win)
    assert terminal_launch_argv("/x", platform="linux") is None  # no reliable command


def test_terminal_name_per_platform():
    assert terminal_name("darwin") == "Terminal"
    assert terminal_name("win32") == "PowerShell"
    assert terminal_name("linux") == "terminal"


def test_detail_repo_root_is_the_source_checkout():
    repo = detail_repo_root()
    assert repo is not None and (repo / "pyproject.toml").exists()


def test_invariant_command_parts_match_the_docs():
    """The extras the generated commands install must be the ones the macOS install page
    writes, and the Windows script must run Detail's own executable rather than activate the
    environment, so the generated commands and the written install pages can't drift apart.
    """
    docs = _GETTING_STARTED.read_text(encoding="utf-8-sig")
    assert f".[{DETAIL_EXTRAS}]" in docs
    windows_docs_form = _windows_scripts()[-1].commands
    assert windows_docs_form[-1].startswith(".venv\\Scripts\\detail.exe ")


def test_readme_gives_no_activation_line():
    """The README links the install guides; it must not grow its own activate line."""
    assert "Activate" not in _README.read_text(encoding="utf-8-sig")


def _unresolvable_on_macos(requirements: list[str]) -> list[str]:
    """The requirements a Mac would have to install that publish no macOS wheel."""
    darwin = {"sys_platform": "darwin", "platform_system": "Darwin"}
    found = []
    for spec in requirements:
        req = Requirement(spec)
        if canonicalize_name(req.name) not in _NO_MACOS_WHEEL:
            continue
        if req.marker is None or req.marker.evaluate(darwin):
            found.append(req.name)
    return found


def test_the_printed_install_command_resolves_on_macos():
    """`uv pip install -e ".[yolo,torch,gui,analysis,sam3]"` failed on every Mac with "No
    solution found": the `sam3` extra named `decord`, which has no macOS wheel. The same line
    is in the macOS install page's install and update steps and in `detail doctor`'s printed
    commands, so all three failed together. SAM 3 cannot run on a Mac, so the extra skips
    `decord` there and the one command works everywhere."""
    extras = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8-sig"))["project"][
        "optional-dependencies"
    ]
    named = [spec for extra in DETAIL_EXTRAS.split(",") for spec in extras[extra]]
    assert _unresolvable_on_macos(named) == []


def test_the_macos_wheel_check_would_catch_an_unguarded_decord():
    assert _unresolvable_on_macos(["decord"]) == ["decord"]
    assert _unresolvable_on_macos(["decord>=0.6"]) == ["decord"]
    assert _unresolvable_on_macos(["decord; sys_platform != 'darwin'"]) == []
    assert _unresolvable_on_macos(["decord; sys_platform == 'linux'"]) == []
    assert _unresolvable_on_macos(["timm"]) == []
