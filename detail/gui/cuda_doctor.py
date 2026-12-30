"""CUDA setup diagnostics for the GPU / CUDA page (§1) — the "CUDA doctor".

Qt-free so the probe/diagnosis are unit-testable. ``probe`` runs off the UI thread (it
imports torch lazily, Tenet 13, and asks NVML for the driver); ``diagnose`` is pure. The page
renders the ``Diagnosis``. The driver is read through ``core/hostinfo``, which ``detail
doctor`` reads too, in one of three states. A driver that would not answer is never shown as
"No NVIDIA GPU": the GPU is very likely there, so the page still offers the CUDA build.
"""

from dataclasses import dataclass

from detail.core import gpu_state
from detail.core import hostinfo
from detail.core.installed import torch_reinstall_command
from detail.core.utils import cuda_available, mps_available

# PyTorch's CUDA wheel tags, newest first. The suggestion is the newest tag at or below the
# CUDA version the driver reports, which is a maximum, not the version to match. Read off
# https://download.pytorch.org/whl/torch/ on 2026-09-30; cu117 and older stop at torch 2.0.
# A tag missing here is never suggested, so re-read the index when PyTorch adds one.
_CUDA_WHEELS = ("132", "130", "129", "128", "126", "124", "121", "118")
NVIDIA_DRIVER_URL = "https://www.nvidia.com/download/index.aspx"
PYTORCH_SELECTOR_URL = "https://pytorch.org/get-started/locally/"
# Shown under every fix command: the app imported torch to diagnose it, and a running
# process keeps the compiled extension it loaded whatever is reinstalled underneath it.
RESTART_AFTER_FIX = (
    "Restart DETAIL after the install finishes. A running app keeps the PyTorch it "
    "started with, so this page shows the old build until then."
)


@dataclass(frozen=True)
class ProbeResult:
    """Raw machine facts for the CUDA doctor (gathered off the UI thread)."""

    cuda: bool  # torch.cuda.is_available()
    mps: bool
    # "GPU 0: NVIDIA RTX A6000 (48 GB)", by the numbers nvidia-smi shows and in the words
    # of `detail doctor`'s GPU row; empty when no GPU is listed by number.
    cuda_devices: list[str]
    # Why no GPU is listed by number: the reading's reason (no driver library, or the
    # driver's own error), or that the driver listed none. None while GPUs are listed, and
    # on a Mac, where nothing is asked of a driver.
    gpu_reason: str | None
    torch_installed: bool
    torch_cuda_build: str | None  # torch.version.cuda; None = a build with no CUDA
    driver: hostinfo.NvidiaDriver  # none, unreadable (with the error), or read


@dataclass(frozen=True)
class Diagnosis:
    """What the GPU / CUDA page shows: a headline + diagnostics + an optional fix."""

    headline: str
    level: str  # "ready" | "warn" | "error"
    compatible: (
        bool  # an NVIDIA GPU is present → the doctor panel is enabled (not grey)
    )
    checks: list[tuple[str, bool, str]]  # (label, ok, detail)
    problem: str | None
    fix_command: str | None
    links: list[tuple[str, str]]  # (label, url)
    fix_reason: str | None  # why this wheel: the driver's CUDA → the tag it can run


def probe() -> ProbeResult:
    """Gather the machine's CUDA facts. Off the UI thread — imports torch lazily and
    asks NVML for the driver and for the GPUs, which are listed from the one reading of
    them (``gpu_state.read_gpus``) and never from PyTorch."""
    driver = hostinfo.nvidia_driver()
    reading = gpu_state.read_gpus()  # off-thread: the page runs this probe in a worker
    devices, gpu_reason = _listed(reading)
    try:
        import torch

        torch_installed = True
        torch_cuda_build = torch.version.cuda  # None on a build with no CUDA
    except ImportError:
        torch_installed = False
        torch_cuda_build = None
    return ProbeResult(
        cuda=cuda_available(),
        mps=mps_available(),
        cuda_devices=devices,
        gpu_reason=gpu_reason,
        torch_installed=torch_installed,
        torch_cuda_build=torch_cuda_build,
        driver=driver,
    )


def _listed(reading: gpu_state.GpuReading) -> tuple[list[str], str | None]:
    """``(the GPUs listed by number, why none is)`` for a reading of the computer's GPUs.

    Only a ``READ`` reading lists a GPU by number, each as ``detail doctor`` words it
    (``hostinfo.gpu_lines``). A driver that is missing or would not answer gives its
    reason. A Mac's GPU is not a CUDA device and has no number to tick, so nothing is
    listed and nothing is said.
    """
    if reading.state is gpu_state.GpuReadingState.SKIPPED:
        return [], None
    if reading.state is not gpu_state.GpuReadingState.READ:
        return [], reading.error or gpu_state.NO_DRIVER_LIBRARY
    devices = hostinfo.gpu_lines(reading)
    return devices, None if devices else hostinfo.NO_GPU_FOUND


def gpu_list(p: ProbeResult) -> list[str]:
    """The page's list of GPUs: one line for each GPU, by the numbers the GPUs control of
    a launch window ticks and ``nvidia-smi`` shows, or the reason none is listed; then
    whether PyTorch can use CUDA. Empty on a Mac, where there is no GPU to number."""
    found = p.cuda_devices or ([p.gpu_reason] if p.gpu_reason else [])
    return [*found, hostinfo.cuda_use_line(p.cuda)] if found else []


def _version_tuple(value: str) -> tuple[int, ...]:
    return tuple(int(part) for part in value.split("."))


def _cuda_wheel_for(driver_cuda: str | None) -> str | None:
    """The newest torch wheel tag (``cuXXX``) the driver's CUDA supports, or None."""
    if driver_cuda is None:
        return None
    try:
        major, minor = _version_tuple(driver_cuda)[:2]
    except ValueError:
        return None
    driver_tag = major * 10 + minor  # 12.8 -> 128
    for wheel in _CUDA_WHEELS:  # newest first
        if int(wheel) <= driver_tag:
            return f"cu{wheel}"
    return None


def _wheel_reason(driver_cuda: str | None, wheel: str | None) -> str | None:
    """The reasoning behind the suggested wheel, in the user's own numbers."""
    if driver_cuda is None:
        return None
    if wheel is None:
        return (
            f"Your driver supports up to CUDA {driver_cuda}, older than the oldest "
            f"PyTorch build listed here (cu{_CUDA_WHEELS[-1]}). Update your NVIDIA "
            "driver first."
        )
    return (
        f"Your driver supports up to CUDA {driver_cuda}, so the newest PyTorch build "
        f"it can run is {wheel}."
    )


def _reinstall_command(wheel: str) -> str:
    return torch_reinstall_command(
        f"--index-url https://download.pytorch.org/whl/{wheel}"
    )


def _auto_reinstall_command() -> str:
    """The CUDA build for a driver Detail could not read: uv reads the driver itself."""
    return torch_reinstall_command("--torch-backend=auto")


#: Why the auto command, when the driver's CUDA could not be read to pick a build.
AUTO_REASON = (
    "Detail couldn't read which CUDA your driver supports, so this command lets uv read "
    "the driver and pick the PyTorch build that matches it."
)


def _is_newer(a: str | None, b: str | None) -> bool:
    """Whether CUDA version ``a`` is newer than ``b`` (e.g. '12.8' > '12.1')."""
    if a is None or b is None:
        return False
    try:
        return _version_tuple(a) > _version_tuple(b)
    except ValueError:
        return False


def _checks(p: ProbeResult) -> list[tuple[str, bool, str]]:
    driver = p.driver
    if driver.state is hostinfo.DriverState.READ:
        driver_detail = f"{driver.version} (max CUDA {driver.cuda})"
    elif driver.state is hostinfo.DriverState.UNREADABLE:
        driver_detail = f"found, but its version couldn't be read: {driver.error}"
    else:
        driver_detail = "not found"
    if p.torch_cuda_build is not None:
        build_detail = f"CUDA {p.torch_cuda_build}"
    else:
        build_detail = "not installed" if not p.torch_installed else "no CUDA build"
    return [
        ("NVIDIA driver", driver.state is hostinfo.DriverState.READ, driver_detail),
        ("PyTorch CUDA build", p.torch_cuda_build is not None, build_detail),
        ("PyTorch sees the GPU", p.cuda, "yes" if p.cuda else "no"),
    ]


def diagnose(p: ProbeResult) -> Diagnosis:
    """Map the machine facts to a headline, diagnostics, and (when fixable) a command."""
    driver = p.driver
    compatible = driver.state is not hostinfo.DriverState.NONE or p.cuda
    checks = _checks(p)
    links = [
        ("NVIDIA driver download ↗", NVIDIA_DRIVER_URL),
        ("PyTorch install selector ↗", PYTORCH_SELECTOR_URL),
    ]

    if p.cuda:
        devices = ", ".join(p.cuda_devices) or "CUDA device"
        return Diagnosis(
            f"✓ CUDA working: {devices}. Runs default to CUDA.",
            "ready",
            True,
            checks,
            None,
            None,
            [],
            None,
        )
    if not p.torch_installed:
        return Diagnosis(
            "PyTorch isn't installed.",
            "error",
            compatible,
            checks,
            "DETAIL needs PyTorch to use a GPU. Install the torch extra.",
            "uv pip install -e '.[torch]'",
            links,
            None,
        )
    if driver.state is hostinfo.DriverState.UNREADABLE:
        # A driver answered NVML's library load but not its questions. The GPU is very likely
        # there, so this is never "No NVIDIA GPU", and the CUDA build is still offered.
        if p.torch_cuda_build is None:
            problem = (
                "PyTorch is a CPU-only build. Reinstall a CUDA build to use the GPU."
            )
        else:
            problem = (
                "PyTorch can't use the GPU. If reinstalling doesn't help, update your "
                "NVIDIA driver."
            )
        return Diagnosis(
            "⚠ NVIDIA driver found, but its version couldn't be read.",
            "warn",
            True,
            checks,
            problem,
            _auto_reinstall_command(),
            links,
            AUTO_REASON,
        )
    if driver.state is hostinfo.DriverState.READ:  # a GPU torch can't use
        wheel = _cuda_wheel_for(driver.cuda)
        if p.torch_cuda_build is None:
            problem = (
                "PyTorch is a CPU-only build — reinstall a CUDA build to use the GPU."
            )
        elif _is_newer(p.torch_cuda_build, driver.cuda):
            problem = (
                f"PyTorch's CUDA ({p.torch_cuda_build}) is newer than your driver "
                f"supports (CUDA {driver.cuda}) — update your driver, or install a "
                "torch build for your driver's CUDA."
            )
        else:
            problem = "CUDA is present but PyTorch can't initialize it — update your NVIDIA driver."
        return Diagnosis(
            "⚠ NVIDIA GPU found, but PyTorch can't use it.",
            "warn",
            True,
            checks,
            problem,
            _reinstall_command(wheel) if wheel else None,
            links,
            _wheel_reason(driver.cuda, wheel),
        )
    # no NVIDIA GPU on this machine — the CUDA panel is shown greyed, not hidden
    headline = (
        "Apple GPU (MPS) detected" if p.mps else "No NVIDIA GPU detected — CPU only"
    )
    return Diagnosis(headline, "warn", False, checks, None, None, [], None)
