"""Import-sensitive environment checks (§1).

These probe the Python environment (is torch installed? does it see a GPU? does the
``sam3`` package import?), so their truth depends on what's importable *right now*. They
are marked ``isolation="subprocess"``: the runner executes them in a fresh interpreter, so
a mid-session ``pip install`` is reflected on the next re-check **without restarting the
app** — a C-extension like torch can't be swapped in a running process.

Backend imports stay inside ``run`` (Tenet 13): importing this module registers the checks
but pulls in no torch/sam3. ``find_spec`` locates a package without importing it, which is
how most of these answer "installed". The SAM 3 check imports the package for real:
installed is not the same as importable, since a torch that SAM 3's own import path cannot
run on leaves it installed and broken (#211). ``model check sam3`` reads the same check.
"""

import os

from detail.core.dataclasses import CheckResult, CheckStatus
from detail.core.installed import is_importable
from detail.core.installed import torch_reinstall_command
from detail.core.protocols import Check
from detail.core.registries import register_check
from detail.help import HelpTopic


def _has(module: str) -> bool:
    """Whether ``module`` is importable, without importing it (Tenet 13)."""
    return is_importable(module)


@register_check("torch")
class TorchInstalled(Check):
    check_id = "torch"
    label = "PyTorch"
    group = "Environment"
    isolation = "subprocess"
    fix = HelpTopic("user-guides/configure", "1-set-up-pytorch-for-your-gpu")

    def run(self, target=None) -> CheckResult:
        if _has("torch"):
            return CheckResult(self.check_id, CheckStatus.OK, "installed")
        return CheckResult(self.check_id, CheckStatus.FAIL, "torch is not installed")


@register_check("psutil")
class PsutilInstalled(Check):
    """`psutil` is a core dependency (#394): a missing one is a broken install, not a plain
    one, since it ships with every install path — worth a doctor complaint rather than a
    performance report that silently reads "unknown" for RAM."""

    check_id = "psutil"
    label = "psutil (RAM reporting)"
    group = "Environment"
    isolation = "subprocess"
    fix = HelpTopic("user-guides/launch-and-update", "update-detail")

    def run(self, target=None) -> CheckResult:
        if _has("psutil"):
            return CheckResult(self.check_id, CheckStatus.OK, "installed")
        return CheckResult(
            self.check_id,
            CheckStatus.FAIL,
            "psutil is not installed — the performance report's RAM field will read unknown",
        )


@register_check("library_versions")
class LibraryVersions(Check):
    """The installed Python and libraries are inside the ranges Detail's code declares
    (§15). A run checks that its libraries did not change under it; this checks that they
    are ones Detail was written for in the first place, which a reinstall from another
    project, or an update that was not followed by a reinstall, can leave untrue."""

    check_id = "library_versions"
    label = "Library versions"
    group = "Environment"
    isolation = "subprocess"
    fix = HelpTopic("user-guides/launch-and-update", "update-detail")

    def run(self, target=None) -> CheckResult:
        from detail.core import hostinfo

        problems = hostinfo.dependency_problems()
        if not problems:
            return CheckResult(self.check_id, CheckStatus.OK, "within Detail's ranges")
        return CheckResult(self.check_id, CheckStatus.FAIL, "; ".join(problems))


@register_check("cuda")
class CudaAvailable(Check):
    check_id = "cuda"
    label = "CUDA (GPU)"
    group = "Environment"
    isolation = "subprocess"
    fix = HelpTopic("user-guides/configure", "1-set-up-pytorch-for-your-gpu")

    def run(self, target=None) -> CheckResult:
        try:
            import torch  # a real import: only a CUDA-enabled build reports a device
        except ImportError:
            return CheckResult(self.check_id, CheckStatus.WARN, "torch not installed")
        if torch.cuda.is_available():
            return CheckResult(
                self.check_id, CheckStatus.OK, "a CUDA device is available"
            )
        return CheckResult(
            self.check_id,
            CheckStatus.WARN,
            "no CUDA device (SAM 3 needs one; CPU/MPS models still run)",
        )


@register_check("sam3_backend")
class Sam3Backend(Check):
    check_id = "sam3_backend"
    label = "SAM 3 backend package"
    group = "Environment"
    isolation = "subprocess"
    fix = HelpTopic("user-guides/configure", "5-install-the-sam-3-backend")

    def run(self, target=None) -> CheckResult:
        if not _has("sam3"):
            return CheckResult(
                self.check_id,
                CheckStatus.FAIL,
                "the sam3 package isn't installed (git clone + pip install)",
            )
        error = _sam3_import_error()
        if error is not None:
            return CheckResult(
                self.check_id,
                CheckStatus.FAIL,
                f"the sam3 package is installed but fails to import ({error}). The "
                "usual cause is a PyTorch version SAM 3 can't run on. Close Detail and "
                "reinstall PyTorch within detail's bounds: "
                + torch_reinstall_command("--torch-backend=auto"),
            )
        return CheckResult(self.check_id, CheckStatus.OK, "importable")


def _sam3_import_error() -> str | None:
    """Why ``import sam3`` fails, as ``Type: message``, or None when it imports.

    A real import, so call it only inside a check's ``run`` (Tenet 13). Any exception is the
    answer: torch 2.16 made SAM 3's import raise ``AttributeError``, not ``ImportError``.
    """
    try:
        import sam3  # noqa: F401
    except Exception as exc:  # isolation boundary: any import error is the answer
        return f"{type(exc).__name__}: {exc}"
    return None


@register_check("triton")
class TritonInstalled(Check):
    check_id = "triton"
    label = "Triton (Windows)"
    group = "Environment"
    isolation = "subprocess"
    fix = HelpTopic("user-guides/configure", "5-install-the-sam-3-backend")

    def run(self, target=None) -> CheckResult:
        if os.name != "nt":
            return CheckResult(
                self.check_id, CheckStatus.SKIPPED, "not needed off Windows"
            )
        if _has("triton"):
            return CheckResult(self.check_id, CheckStatus.OK, "installed")
        return CheckResult(
            self.check_id, CheckStatus.FAIL, "Triton is required for SAM 3 on Windows"
        )


@register_check("dinov3_backend")
class Dinov3Backend(Check):
    check_id = "dinov3_backend"
    label = "DINOv3 backend (transformers)"
    group = "Environment"
    isolation = "subprocess"
    fix = HelpTopic("user-guides/launch-and-update", "update-detail")

    def run(self, target=None) -> CheckResult:
        missing = [m for m in ("torch", "transformers") if not _has(m)]
        if missing:
            return CheckResult(
                self.check_id, CheckStatus.WARN, f"missing: {', '.join(missing)}"
            )
        return CheckResult(
            self.check_id, CheckStatus.OK, "torch + transformers installed"
        )
