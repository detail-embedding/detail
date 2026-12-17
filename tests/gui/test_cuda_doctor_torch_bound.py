"""A PyTorch reinstall the app hands the user keeps the bounds the project declares on torch.

**The class.** An install command the app gives the user that names a package bare, so the
resolver is free to pick a version the project's own requirements rule out. The GPU / CUDA
page swapped a CPU-only torch for a CUDA build with ``uv pip install ... torch torchvision
--index-url .../cu132``. That resolved the newest torch, 2.16, which removed
``torch.jit.script``. SAM 3 decorates with it on its import path, so the "fix" left SAM 3
unable to import (#211). The ``sam3`` extra now caps torch below 2.16, but a command that
names ``torch`` bare ignores that cap.

**How it hid.** The command is a string, and every test pinned its wheel tag
(``...whl/cu132``), which was right. The package list was never compared with anything.

**The rule.** The doctor's reinstall commands take torch's requirement from this install's
own metadata (``core.installed.torch_reinstall_command``), combining every bound any extra
puts on torch. The SAM 3 check's message gives the same command. The cap is written once, in ``pyproject.toml``, and nowhere in Python.

**Where it stops.** These sites were swept (``grep -rn -E "install[^\\n]*\\btorch\\b"`` over
``detail/`` and ``docs/``):
- Fixed: ``_reinstall_command`` and ``_auto_reinstall_command``.
- Deliberately not:
  - The no-torch fix, ``uv pip install -e '.[torch]'``. It installs from ``pyproject.toml``,
    so the resolver sees the project's bounds.
  - Error messages that say ``pip install -e '.[torch]'``. These also install from the project.
  - ``engine.py``'s ``pip install torch`` hint. That is for a missing torch, and SAM 3 isn't
    involved there.
  - The install guides. Each one installs the ``sam3`` extra, so the resolver keeps the cap.
  - ``docs/cli.md``'s example of the doctor's command. It now shows the bounded form.
"""

import tomllib
from pathlib import Path

import pytest

from detail.core.hostinfo import DriverState, NvidiaDriver
from detail.gui import cuda_doctor
from detail.core.installed import torch_requirement
from detail.gui.cuda_doctor import ProbeResult, diagnose

REPO = Path(__file__).resolve().parents[2]


def _declared_in_pyproject() -> str:
    """torch's combined requirement, read from ``pyproject.toml`` itself."""
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8-sig"))[
        "project"
    ]
    lines = [
        *project.get("dependencies", []),
        *(
            line
            for extra in project["optional-dependencies"].values()
            for line in extra
        ),
    ]
    return torch_requirement(lines)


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
