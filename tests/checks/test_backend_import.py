"""A backend that is installed but fails to import must not read as ready.

**The class.** A readiness answer that asks whether a backend package is *installed*, read by
the user as "it runs". ``SAM3.readiness()`` and ``detail doctor``'s ``sam3_backend`` check asked
``importlib.util.find_spec("sam3")``, which finds the package without importing it. Torch 2.16
removed ``torch.jit.script``, and SAM 3 decorates with it on its import path
(``sam3/model/box_ops.py``), so ``import sam3`` raised ``AttributeError``. Yet ``model check
sam3`` printed ``ready=True reason=ok`` and the doctor printed ``✓ SAM 3 backend package:
importable``. The failure would only have shown in the pool worker at ``load()`` (#211).

**How it hid.** Nothing is wrong at the ``find_spec`` line. It is cheap and Tenet-13-clean, and
every test that planted a missing package passed. Only a package that is present *and* raises
tells the two answers apart, and no fixture had one. It also raises ``AttributeError``, not
``ImportError``, so a probe that caught only ``ImportError`` would have crashed instead.

**The rule.** The doctor's ``sam3_backend`` check imports sam3 for real. It is a
``subprocess`` check, so the import happens in the probe's fresh interpreter, never in the
app. ``model check`` runs a model's ``backend_check`` the same way after ``readiness()``, and
reports a failure as ``backend_import_failed``. ``readiness()`` itself stays a ``find_spec``:
it runs on every pre-flight, and a real import costs seconds.

**Where it stops.** These sites were swept (``grep -rn "is_importable(" detail``):
- Fixed: ``checks/environment.py`` ``Sam3Backend``, and ``api.models.model_check`` for
  SAM 3 through ``SAM3.backend_check``. Both surfaces that answer "check this model" ask
  it: ``detail model check`` and the Model manager's **Check access**, which stayed on
  ``model_readiness`` in the first fix and still said "Ready to use."
  (``tests/gui/test_pages.py`` drives the button).
- Deliberately not:
  - ``Dinov3Backend`` and DINOv3's readiness. ``transformers`` imports lazily, so a top-level
    import proves nothing about ``AutoModel``.
  - ``torch`` and ``psutil``. The CUDA check already imports torch for real.
  - ``triton``. SAM 3's own import pulls it in where it needs it.
  - The trained-YOLO and YOLO-pose readiness checks. Those are imported models, which
    ``model check`` answers from disk.
  - The export-target, temporal-clustering and subject-frames probes. Those gate a feature
    on a package being installed, and the feature's run reports its own import error.

Guard: the tests below plant a ``sam3`` package that is installed and raises on import. They
drive it through the check in-process, through the fresh-interpreter probe, and through
``detail model check sam3`` end to end.
"""

import os
import sys
import tomllib
from pathlib import Path

import pytest
from click.testing import CliRunner

from detail.api import checks as api_checks
from detail.cli import main
from detail.core.dataclasses import CheckStatus
from detail.core.installed import torch_reinstall_command

REPO = Path(__file__).resolve().parents[2]

#: The error torch 2.16 made SAM 3's import raise, word for word.
_JIT_ERROR = "module 'torch.jit' has no attribute 'script'"
_BROKEN_SAM3 = f'raise AttributeError("{_JIT_ERROR}")\n'


def _plant(root: Path, name: str, body: str = "") -> None:
    """A real package ``name`` under ``root`` whose ``__init__`` runs ``body``."""
    package = root / name
    package.mkdir(parents=True, exist_ok=True)
    (package / "__init__.py").write_text(body, encoding="utf-8")


@pytest.fixture
def planted(tmp_path, monkeypatch):
    """A folder first on this process's and every child's import path.

    A child sees it through ``PYTHONPATH``, which ``child_python.module_env`` keeps behind
    the package root. A ``sam3`` imported from it is dropped afterwards, so no later test
    sees the stand-in.
    """
    root = tmp_path / "site"
    root.mkdir()
    monkeypatch.syspath_prepend(str(root))
    inherited = os.environ.get("PYTHONPATH")
    monkeypatch.setenv(
        "PYTHONPATH", f"{root}{os.pathsep}{inherited}" if inherited else str(root)
    )
    yield root
    for name in ("sam3", "triton"):
        sys.modules.pop(name, None)


def test_the_sam3_check_fails_when_sam3_is_installed_but_its_import_raises(planted):
    _plant(planted, "sam3", _BROKEN_SAM3)
    result = api_checks.run_check("sam3_backend")
    assert result.status == CheckStatus.FAIL
    assert f"AttributeError: {_JIT_ERROR}" in result.detail
    # It names the cause and the bounded reinstall, since the GPU page offers none while
    # CUDA works (a torch 2.16 CUDA build is "working").
    assert torch_reinstall_command("--torch-backend=auto") in result.detail
    assert '"torch<2.16"' in result.detail


def test_the_sam3_check_passes_when_sam3_imports(planted):
    _plant(planted, "sam3")
    result = api_checks.run_check("sam3_backend")
    assert result.status == CheckStatus.OK, result.detail


def test_the_fresh_interpreter_probe_reports_the_import_error(planted):
    # The doctor and `model check` run this check in the probe's child, not in-process.
    _plant(planted, "sam3", _BROKEN_SAM3)
    result = api_checks.run_check("sam3_backend", isolated=True)
    assert result.status == CheckStatus.FAIL, result.detail
    assert _JIT_ERROR in result.detail


def test_model_check_reports_a_sam3_that_is_installed_but_fails_to_import(
    planted, fake_hf_snapshot
):
    # Everything readiness() reads says ready: the weights are cached, sam3 is installed
    # (and triton, where SAM 3 needs it). Only the import fails.
    from detail.models.sam3 import SAM3

    fake_hf_snapshot(SAM3.hf_repo, SAM3.hf_files)
    _plant(planted, "sam3", _BROKEN_SAM3)
    if os.name == "nt":
        _plant(planted, "triton")
    assert SAM3().readiness().ready  # the answer this guard exists to overrule

    result = CliRunner().invoke(main, ["model", "check", "sam3"])
    assert result.exit_code == 0, result.output
    assert "sam3: ready=False reason=backend_import_failed" in result.output
    assert _JIT_ERROR in result.output


def test_model_check_keeps_ready_when_sam3_imports(planted, fake_hf_snapshot):
    from detail.models.sam3 import SAM3

    fake_hf_snapshot(SAM3.hf_repo, SAM3.hf_files)
    _plant(planted, "sam3")
    if os.name == "nt":
        _plant(planted, "triton")
    result = CliRunner().invoke(main, ["model", "check", "sam3"])
    assert result.exit_code == 0, result.output
    assert "sam3: ready=True reason=ok" in result.output


def test_a_documented_install_cannot_resolve_torch_2_16():
    # Every documented install includes the `torch` extra, and SAM 3 is installed
    # `--no-deps`, so this bound is the only thing keeping torch 2.16 out. Where the bound
    # is written, and why not on the `sam3` extra: tests/gui/test_cuda_doctor_torch_bound.py.
    extras = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8-sig"))[
        "project"
    ]["optional-dependencies"]
    torch_lines = [
        line for line in extras["torch"] if line.split("<")[0].strip() == "torch"
    ]
    assert torch_lines == ["torch<2.16"], torch_lines
