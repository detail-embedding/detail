"""An install command the app hands the user keeps the bounds the project declares.

**The class.** An install command the app gives the user that names a package bare, so the
resolver is free to pick a version the project's own requirements rule out. The GPU / CUDA
page swapped a CPU-only torch for a CUDA build with ``uv pip install ... torch torchvision
--index-url .../cu132``. That resolved the newest torch, 2.16, which removed
``torch.jit.script``. SAM 3 decorates with it on its import path, so the "fix" left SAM 3
unable to import (#211).

**How it hid.** The command is a string, and every test pinned its wheel tag
(``...whl/cu132``), which was right. The package list was never compared with anything.

**The rule.** The cap is written once, on ``pyproject.toml``'s ``torch`` extra, and nowhere
in Python. ``core.installed.torch_reinstall_command`` builds the one PyTorch reinstall from
every bound the project puts on torch; the doctor's two commands and the SAM 3 check's
message use it. Any other install hint names a project extra (``uv pip install -e
'.[torch]'``), so the resolver reads the bound itself.

**Three ways the first fix still handed out a bare torch**, each found by running it:
- The bound was read from the *installed metadata*, a copy made by the last ``pip install
  -e``. Detail updates with ``git pull``, so on every machine that pulled the fix the
  metadata still said ``torch`` and the command came out bare, exactly as before. The
  checkout's ``pyproject.toml`` is read instead, and the metadata only where there is no
  checkout.
- The cap sat on the ``sam3`` extra, so ``uv pip install -e '.[torch]'`` (the page's own
  no-torch fix, and three error messages) still resolved torch 2.16. It is on the ``torch``
  extra now.
- With torch on the ``sam3`` extra, the Windows SAM 3 setup step (``uv pip install -r
  pyproject.toml --extra sam3``, run while Detail is open) replaced an installed
  ``2.16.0+cu132`` with PyPI's ``2.15.0``, a CPU build. The ``sam3`` extra names no torch.

**Where it stops.** Swept with ``grep -rn "pip install" detail docs README.md``:
- Fixed: ``cuda_doctor._reinstall_command`` and ``_auto_reinstall_command``; the bare hints
  ``pip install torch`` (``patch_match/engine.py``), ``pip install torch transformers``
  (``dinov3.py``) and ``pip install ultralytics`` (``trained_yolo.py``, ``yolo_pose.py``:
  the project holds ultralytics to one minor series), which now name the extra;
  ``docs/cli.md``'s copy of the doctor's command.
- Deliberately not:
  - ``uv pip install triton-windows`` and ``"setuptools<81"`` in the SAM 3 setup steps.
    The project declares no bound on either, so there is none to drop.
  - ``uv pip install -r pyproject.toml --extra sam3`` in an environment with no torch:
    timm pulls in an unbounded torch there. Every install guide installs the ``torch``
    extra first, and the SAM 3 check reports the result with the bounded command.
  - The install guides. Each installs the ``torch`` extra, so the resolver keeps the cap.

Guard: the scan below reads every ``pip install`` in ``detail/``, ``docs/`` and the README
for a bounded package named bare, so a new hint is covered the day it is written.
"""

import importlib.metadata
import re
import tomllib
from pathlib import Path

import pytest

from detail.core import installed
from detail.core.hostinfo import DriverState, NvidiaDriver
from detail.core.installed import torch_reinstall_command
from detail.core.installed import torch_requirement
from detail.gui import cuda_doctor
from detail.gui.cuda_doctor import ProbeResult, diagnose

REPO = Path(__file__).resolve().parents[2]


def _pyproject() -> dict:
    return tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8-sig"))[
        "project"
    ]


def _requirement_lines() -> list[str]:
    """Every requirement line ``pyproject.toml`` declares, in any extra."""
    project = _pyproject()
    return [
        *project.get("dependencies", []),
        *(
            line
            for extra in project["optional-dependencies"].values()
            for line in extra
        ),
    ]


def _declared_in_pyproject() -> str:
    """torch's combined requirement, read from ``pyproject.toml`` itself."""
    return torch_requirement(_requirement_lines())


def _torch_argument(command: str) -> str:
    """The torch requirement a ``uv pip install`` command asks for, unquoted."""
    words = command.replace('"', "").split()
    # `--reinstall-package torch` names the package to replace, not the version wanted.
    requested = [
        w for i, w in enumerate(words) if words[i - 1] != "--reinstall-package"
    ]
    named = [
        w
        for w in requested
        if w == "torch" or w.startswith(tuple("torch" + c for c in "<>=!~"))
    ]
    assert len(named) == 1, f"expected one torch requirement in {command!r}"
    return named[0]


def _cpu_only(driver: NvidiaDriver) -> ProbeResult:
    return ProbeResult(
        cuda=False,
        mps=False,
        cuda_devices=[],
        gpu_reason=None,
        torch_installed=True,
        torch_cuda_build=None,
        driver=driver,
    )


#: Each driver state that makes the page offer a PyTorch reinstall.
_REINSTALL_CASES = {
    "read driver": NvidiaDriver(DriverState.READ, version="616.92", cuda="13.4"),
    "unreadable driver": NvidiaDriver(DriverState.UNREADABLE, error="Not Loaded"),
}


@pytest.mark.parametrize("case", sorted(_REINSTALL_CASES))
def test_every_reinstall_the_page_offers_keeps_the_declared_torch_bound(case):
    command = diagnose(_cpu_only(_REINSTALL_CASES[case])).fix_command
    assert command is not None and "--reinstall-package torch" in command
    assert _torch_argument(command) == _declared_in_pyproject()


def test_the_project_bounds_torch_at_all():
    # Without this the test above would compare `torch` with `torch` and pass vacuously.
    assert _declared_in_pyproject() != "torch"


def test_the_bound_check_would_catch_the_old_bare_command():
    old = (
        "uv pip install --reinstall-package torch --reinstall-package torchvision "
        "torch torchvision --index-url https://download.pytorch.org/whl/cu132"
    )
    assert _torch_argument(old) != _declared_in_pyproject()


def test_a_bounded_torch_is_quoted_so_no_shell_reads_the_angle_bracket():
    command = cuda_doctor._reinstall_command("cu132")
    assert f'"{_declared_in_pyproject()}"' in command


@pytest.mark.parametrize(
    ("requires", "expected"),
    [
        ([], "torch"),
        (['torch; extra == "torch"'], "torch"),
        (['torch; extra == "torch"', 'torch<2.16; extra == "sam3"'], "torch<2.16"),
        (["torch (<2.16,>=2.7)"], "torch<2.16,>=2.7"),
        (["torch >= 2.7", "torch<2.16"], "torch>=2.7,<2.16"),
        # A neighbour's bound is not torch's: the parser must not read these as torch.
        (["torchvision<0.30", "torchaudio>=2"], "torch"),
    ],
)
def test_torch_requirement_combines_only_torchs_own_bounds(requires, expected):
    assert torch_requirement(requires) == expected


# --- where the bound is read from, and where it is written ------------------------ #

#: What ``importlib.metadata.requires("detail")`` answered on a machine that pulled the cap
#: without reinstalling: the lines the last ``pip install -e`` wrote, before the cap existed.
_METADATA_BEFORE_THE_CAP = [
    'torch; extra == "torch"',
    'torchvision; extra == "torch"',
    'timm; extra == "sam3"',
]


def test_a_pull_without_a_reinstall_still_gets_the_bounded_command(monkeypatch):
    monkeypatch.setattr(
        importlib.metadata, "requires", lambda name: _METADATA_BEFORE_THE_CAP
    )
    command = torch_reinstall_command("--torch-backend=auto")
    assert _torch_argument(command) == _declared_in_pyproject()


def test_an_install_with_no_checkout_reads_its_own_metadata(monkeypatch):
    monkeypatch.setattr(installed, "checkout_pyproject", lambda: None)
    monkeypatch.setattr(
        importlib.metadata, "requires", lambda name: ['torch<2.16; extra == "torch"']
    )
    assert installed.declared_torch_requirement() == "torch<2.16"

    def missing(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "requires", missing)
    assert installed.declared_torch_requirement() == "torch"


def test_the_cap_is_on_the_torch_extra_and_the_sam3_extra_names_no_torch():
    extras = _pyproject()["optional-dependencies"]
    # `.[torch]` alone must be capped: it is the GPU page's fix for a missing torch.
    assert [line for line in extras["torch"] if torch_requirement([line]) != "torch"]
    # `-r pyproject.toml --extra sam3` runs while Detail is open and must not replace torch.
    assert not [line for line in extras["sam3"] if re.match(r"torch\b(?!vision)", line)]


def test_the_cli_page_shows_the_command_the_app_prints():
    # The page's manual example is the doctor's command for one wheel tag, bound and all.
    shown = torch_reinstall_command(
        "--index-url https://download.pytorch.org/whl/cu126"
    )
    assert shown in (REPO / "docs" / "cli.md").read_text(encoding="utf-8-sig")


# --- every other install hint ------------------------------------------------------ #

_PIP_INSTALL = re.compile(r"pip install\b(?P<args>[^`\n]*)")
#: Options whose next word is their value, not a package to install.
_TAKES_A_VALUE = {
    "-e",
    "--editable",
    "-r",
    "--requirement",
    "-c",
    "--constraint",
    "--extra",
    "--python",
    "--index-url",
    "--extra-index-url",
    "--reinstall-package",
}
_BARE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def _normalized(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _bounded_packages() -> set[str]:
    """Each package ``pyproject.toml`` holds to a version range, by normalized name."""
    bounded = set()
    for line in _requirement_lines():
        requirement = line.split(";", 1)[0].strip()
        match = re.fullmatch(r"([A-Za-z0-9._-]+)\s*(\[[^\]]*\])?\s*(.*)", requirement)
        if match and match.group(3):
            bounded.add(_normalized(match.group(1)))
    return bounded


def _bare_bounded(text: str, bounded: set[str]) -> list[str]:
    """Each bounded package a ``pip install`` in ``text`` names with no version range."""
    found = []
    for match in _PIP_INSTALL.finditer(text):
        words = match.group("args").split()
        for index, word in enumerate(words):
            if index and words[index - 1] in _TAKES_A_VALUE:
                continue
            name = word.strip("\"'.,;:)")
            if _BARE_NAME.fullmatch(name) and _normalized(name) in bounded:
                found.append(name)
    return found


def _hint_sources() -> list[Path]:
    docs = [
        path
        for path in sorted((REPO / "docs").rglob("*.md"))
        # The index of past bugs quotes the commands that caused them.
        if path.name != "recorded_classes.md"
    ]
    return [*sorted((REPO / "detail").rglob("*.py")), *docs, REPO / "README.md"]


def test_no_install_hint_names_a_bounded_package_bare():
    bounded = _bounded_packages()
    assert {"torch", "ultralytics", "transformers"} <= bounded, bounded
    sources = _hint_sources()
    assert len(sources) > 100, len(sources)
    bare = [
        f"{path.relative_to(REPO).as_posix()}:{number}: {name}"
        for path in sources
        for number, line in enumerate(
            path.read_text(encoding="utf-8-sig").splitlines(), start=1
        )
        for name in _bare_bounded(line, bounded)
    ]
    assert not bare, (
        "These install hints name a package pyproject.toml holds to a version range, with "
        "no range, so following one can install a version the project rules out. Name the "
        "extra instead (uv pip install -e '.[torch]'), or carry the bound:\n"
        + "\n".join(bare)
    )


def test_the_hint_scan_would_catch_a_bare_bounded_package():
    bounded = {"torch", "ultralytics", "transformers"}
    # The four hints this scan was written against, as they were.
    assert _bare_bounded("needs PyTorch: pip install torch", bounded) == ["torch"]
    assert _bare_bounded(
        "install them with `pip install torch transformers`.", bounded
    ) == ["torch", "transformers"]
    assert _bare_bounded("it with `pip install ultralytics`.", bounded) == [
        "ultralytics"
    ]
    assert _bare_bounded(
        "uv pip install --reinstall-package torch --reinstall-package torchvision "
        "torch torchvision --index-url https://download.pytorch.org/whl/cu132",
        bounded,
    ) == ["torch"]
    # The forms that carry the bound, or leave it to the resolver.
    for fine in (
        "uv pip install -e '.[torch]'",
        'uv pip install -e ".[yolo,torch,gui,analysis,sam3]" --torch-backend=auto',
        "uv pip install --reinstall-package torch --reinstall-package torchvision "
        '"torch<2.16" torchvision --torch-backend=auto',
        "uv pip install -r pyproject.toml --extra sam3",
        "uv pip install --python C:\\envs\\torch\\python.exe triton-windows",
        "a mid-session ``pip install`` is reflected without restarting torch",
        "pip install -e ../sam3",
    ):
        assert _bare_bounded(fine, bounded) == [], fine
