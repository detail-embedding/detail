"""What machine this is — the half of a run's performance report that is not about the run.

**Why a run's timings are worth little on their own.** Three hours of detection is fast or slow
depending on what it ran on, and the people who need that comparison are not in one lab. A
million frames might take ten hours on an older consumer GPU, two on a current one, and something
else again on a laptop; what is missing is a shared, community-sourced reference for how long
detection, tracking and embedding actually take on each kind of machine.

So a report carries the box beside the numbers, and a person can paste both.

**Local only. Nothing is sent anywhere.** That is a deliberate design line, and this module has
no network call in it — the report is a file, and sharing it is somebody deciding to.

**RAM needs `psutil`, and `psutil` is a core dependency (#394, OQ-RUN-9).** `platform` and
`torch` give the OS, the core count, the torch build, and on an NVIDIA box the GPU's name and
memory; `psutil` gives RAM. It used to live only in the `sam3` extra, which meant a plain
install always reported RAM as "unknown" — blank exactly when the report is most needed, to
compare machines. Now a missing `psutil` means something actually went wrong with the install
(`detail doctor` flags it), not that this machine was never asked — the report still says
"unknown" rather than guessing, but that word now means "this machine would not tell us."

Every probe is individually guarded. A report is a diagnostic, and one that raises because a
driver is unusual has failed at the only job it had.

**The same machine, for a bug report.** :func:`system_report` is the first section of
``detail doctor``: these facts plus what a fixer on another machine needs and cannot look up —
the exact build, the Python environment, which CUDA the PyTorch build targets beside the
newest one the driver supports, and every package detail runs with. Its rows are pasted into
public issues, so none of them carries a folder path or a user name. It adds no key to
:func:`collect`, whose dict is the ``machine.yaml`` a run writes (``DESIGN_PLAN.md`` §6).

**One NVIDIA driver reader, through NVML.** :func:`nvidia_driver` serves this module and the
GUI's CUDA doctor (``gui/cuda_doctor.py``). It asks NVML, NVIDIA's management library and the
interface ``nvidia-smi`` is itself built on, through NVIDIA's Python bindings (``nvidia-ml-py``,
imported as ``pynvml``). It used to read the banner ``nvidia-smi`` prints for people, and the 610
drivers renamed its labels ("Driver Version" became "KMD Version", "CUDA Version" became "CUDA
UMD Version"). Banner text is not an interface, and NVML's calls are. The old reader also gave
one answer, ``(None, None)``, for three different cases (no ``nvidia-smi``, one that failed, and
one whose output could not be read), so a working GPU whose banner had changed was reported as
no GPU at all. :class:`NvidiaDriver` keeps them apart: no driver, a driver that would not
answer (with the error), and a driver that was read.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
import enum
from importlib import metadata
import os
from pathlib import Path
import platform
import re
import sys

from detail.core import buildinfo
from detail.core import gpu_state
from detail.core import records

#: What a field says when the machine would not tell us. Not `""` and not `0`: a blank reads as
#: "nobody filled this in" and a zero reads as a measurement, and a reader comparing two reports
#: needs to know which of those it is looking at.
UNKNOWN = "unknown"


#: What the torch-derived fields say for a job that never loaded torch. Not `UNKNOWN`: the
#: machine was not asked, because asking means importing torch, which a CPU-only job must not do.
NOT_LOADED = "not loaded by this run"


def _torch_facts(load_torch: bool = True) -> dict:
    """GPU name, memory, and the torch build — or what we could get.

    Imported here rather than at module scope: importing torch costs seconds, and this module is
    read by a report, not by the pipeline. With ``load_torch=False`` it reads only a torch that is
    already imported — the form a job's own snapshot uses, so a CPU-only job stays torch-free.
    """
    facts = {
        "torch": UNKNOWN,
        "accelerator": "cpu",
        "gpu": UNKNOWN,
        "gpu_memory_gb": UNKNOWN,
    }
    if not load_torch and "torch" not in sys.modules:
        return {key: NOT_LOADED for key in facts}
    try:
        import torch
    except Exception:  # noqa: BLE001 — a report must survive a broken install
        return facts
    # `str()`: torch's version is a `TorchVersion`, a str subclass that YAML writes as a Python
    # object tag, which the safe loader then refuses — so the machine file read back as missing.
    facts["torch"] = str(getattr(torch, "__version__", UNKNOWN))
    try:
        if torch.cuda.is_available():
            facts["accelerator"] = "cuda"
            facts["gpu"] = torch.cuda.get_device_name(0)
            total = torch.cuda.get_device_properties(0).total_memory
            facts["gpu_memory_gb"] = round(total / 2**30, 1)
        elif torch.backends.mps.is_available():
            # An Apple GPU has no separate memory to report — it shares the machine's, which the
            # RAM row already gives. Saying "unknown" there would read as a failed probe.
            facts["accelerator"] = "mps"
            facts["gpu"] = f"Apple {platform.machine()} (unified memory)"
            facts["gpu_memory_gb"] = "shared"
    except Exception:  # noqa: BLE001
        pass
    return facts


class DriverState(enum.Enum):
    """Which of the three answers NVML gave about the NVIDIA driver."""

    NONE = "none"  # NVML's library is not on this machine: no NVIDIA driver
    UNREADABLE = "unreadable"  # the library loaded, but starting it or a query failed
    READ = "read"


@dataclass(frozen=True)
class NvidiaDriver:
    """The NVIDIA driver, as NVML reports it.

    ``NONE`` is every Mac and every AMD or Intel machine, and is not a failure. ``UNREADABLE``
    means a driver is very likely there but would not say which: ``error`` is NVML's reason,
    and nothing may present this as "no GPU". ``READ`` has ``version`` and ``cuda``, the newest
    CUDA the driver supports: a ceiling, not the version in use, since a PyTorch build for any
    CUDA at or below it runs.
    """

    state: DriverState
    version: str | None = None
    cuda: str | None = None
    error: str | None = None


#: What the ``driver`` fact says on a machine with no NVIDIA driver. Not `UNKNOWN`: the machine
#: did answer, and a driver that would not answer is the one that reads as unknown.
NO_DRIVER = "none"


def cuda_version(value: int) -> str:
    """NVML's CUDA version integer as people write it: ``13030`` -> ``"13.3"``."""
    return f"{value // 1000}.{(value % 1000) // 10}"


def nvidia_driver() -> NvidiaDriver:
    """The NVIDIA driver's version and the newest CUDA it supports, read through NVML.

    Read here because torch exposes neither. ``pynvml`` is imported inside: it is a core
    dependency, but a report must survive a broken install, and a missing one is reported as
    unreadable rather than as no driver, because it says nothing about the machine.
    """
    try:
        import pynvml
    except ImportError as exc:
        return NvidiaDriver(
            DriverState.UNREADABLE,
            error=f"nvidia-ml-py is not installed ({exc}); reinstall Detail",
        )
    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError as exc:
        if exc.value == pynvml.NVML_ERROR_LIBRARY_NOT_FOUND:
            return NvidiaDriver(DriverState.NONE)
        return NvidiaDriver(DriverState.UNREADABLE, error=str(exc))
    try:
        version = pynvml.nvmlSystemGetDriverVersion()
        cuda = pynvml.nvmlSystemGetCudaDriverVersion()
    except pynvml.NVMLError as exc:
        return NvidiaDriver(DriverState.UNREADABLE, error=str(exc))
    finally:
        with suppress(pynvml.NVMLError):
            pynvml.nvmlShutdown()
    return NvidiaDriver(DriverState.READ, version=str(version), cuda=cuda_version(cuda))


def _driver() -> str:
    """The NVIDIA driver version, which is the field a timing difference most often turns on."""
    driver = nvidia_driver()
    if driver.state is DriverState.READ:
        return driver.version
    return NO_DRIVER if driver.state is DriverState.NONE else UNKNOWN


def _ram_gb():
    """Total RAM, via `psutil` (a core dependency, #394).

    Guarded the same as every other probe here: a broken or half-finished install is not this
    module's problem to raise about, so a missing `psutil` still degrades to `UNKNOWN` rather
    than crashing the report — `detail doctor` is where that install gets flagged. Reported as
    unknown rather than guessed either way — a report whose numbers are sometimes invented is
    worse than one with a gap.
    """
    try:
        import psutil
    except Exception:  # noqa: BLE001
        return UNKNOWN
    try:
        return round(psutil.virtual_memory().total / 2**30, 1)
    except Exception:  # noqa: BLE001
        return UNKNOWN


def collect(load_torch: bool = True) -> dict:
    """This machine, as a flat dict of strings and numbers ready to write.

    Flat because it is written to YAML, shown in a table, and pasted into an issue; a nested
    shape would have to be flattened at each of those. ``load_torch=False`` never imports torch
    (see :func:`_torch_facts`).
    """
    facts = {
        # The build's name, not the bare version: two runs of one version can be two
        # builds, and a report compares them (§6 *How a build names itself*).
        "detail": buildinfo.build_info().described(),
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu": platform.processor() or UNKNOWN,
        "cpu_cores": os.cpu_count() or UNKNOWN,
        "ram_gb": _ram_gb(),
        "driver": _driver(),
    }
    facts.update(_torch_facts(load_torch))
    return facts


def as_lines(facts: dict) -> list[str]:
    """The machine block of the report, in the order a reader scans it.

    GPU first, because it is what a timing comparison turns on, and the reason someone is reading
    this at all.
    """
    order = [
        ("GPU", "gpu"),
        ("GPU memory (GB)", "gpu_memory_gb"),
        ("Driver", "driver"),
        ("Accelerator", "accelerator"),
        ("CPU", "cpu"),
        ("CPU cores", "cpu_cores"),
        ("RAM (GB)", "ram_gb"),
        ("OS", "os"),
        ("Machine", "machine"),
        ("detail", "detail"),
        ("torch", "torch"),
    ]
    return [f"| {label} | {facts.get(key, UNKNOWN)} |" for label, key in order]


#: Extras that install tools for working on detail, not anything detail runs with.
_TOOLING_EXTRAS = frozenset({"dev", "docs"})
#: Installed outside detail's own metadata: SAM 3 is a git clone, because Meta ships it off PyPI.
_UNDECLARED_PACKAGES = ("sam3",)
_REQUIREMENT_NAME = re.compile(r"[A-Za-z0-9._-]+")
_MARKER_EXTRA = re.compile(r"""extra\s*==\s*["']([^"']+)["']""")


def _copy_dependencies(copy_root: Path | None) -> dict | None:
    """What the copy of Detail's code at ``copy_root`` says it needs, or, with no root
    given, what the copy this process runs from says. ``None`` outside a copy."""
    if copy_root is None:
        if buildinfo.copy_facts() is None:
            return None
        copy_root = buildinfo.source_root()
    path = (
        Path(copy_root)
        / "detail"
        / buildinfo.COPY_FACTS_DIRNAME
        / buildinfo.COPY_DEPENDENCIES_FILENAME
    )
    return records.read_record(path, "copy_dependencies")


def _names(requirements: list[str], into: list[str]) -> None:
    for requirement in requirements:
        match = _REQUIREMENT_NAME.match(requirement)
        if match is not None and match.group(0) not in into:
            into.append(match.group(0))


def package_versions(names_from: Path | None = None) -> list[tuple[str, str]]:
    """``(name, version)`` for each installed package detail runs with, in declaration order.

    The names come from a copy of Detail's code when there is one: the copy at
    ``names_from``, or the copy this process runs from. Every process of one run runs
    from one copy, and the launch that records the run's libraries names that copy, so
    all of them list the same packages (§6 *The libraries a copy names*). Elsewhere they
    come from detail's own package metadata, so a dependency added to ``pyproject.toml``
    is reported the day it is added; a list kept here would drift from it. The ``dev``
    and ``docs`` extras are left out, and so is anything not installed: an extra nobody
    installed is not news, and its absence is what ``detail doctor``'s checks are for.

    Args:
        names_from: The root of a copy of Detail's code to take the names from.
    """
    names: list[str] = []
    copied = _copy_dependencies(names_from)
    if copied is not None:
        _names(list(copied.get("dependencies") or []), names)
        for requirements in (copied.get("optional") or {}).values():
            _names(list(requirements or []), names)
    else:
        try:
            declared = metadata.requires("detail") or []
        except metadata.PackageNotFoundError:
            declared = []  # running from a source tree that was never installed
        for requirement in declared:
            _, _, marker = requirement.partition(";")
            extras = set(_MARKER_EXTRA.findall(marker))
            if extras and extras <= _TOOLING_EXTRAS:
                continue
            _names([requirement], names)
    names.extend(name for name in _UNDECLARED_PACKAGES if name not in names)
    versions = []
    for name in names:
        try:
            versions.append((name, metadata.version(name)))
        except metadata.PackageNotFoundError:
            continue
    return versions


NOT_INSTALLED = "not installed"


def libraries_changed(recorded: Mapping) -> list[str]:
    """One line per difference between the python and libraries a run recorded when it
    started and this process's, python first, then by package name:
    ``python 3.12.7 → 3.12.8``, ``torch 2.7.1 → 2.8.0``, ``numpy 2.1.3 → not installed``,
    ``timm not installed → 1.0.3``. Empty when they are the same."""
    lines = []
    python = platform.python_version()
    if str(recorded.get("python")) != python:
        lines.append(f"python {recorded.get('python')} → {python}")
    before = {str(k): str(v) for k, v in (recorded.get("libraries") or {}).items()}
    now = dict(package_versions())
    for name in sorted(set(before) | set(now), key=str.lower):
        was = before.get(name, NOT_INSTALLED)
        # A recorded library is looked up by its own name: whether it is installed now
        # does not depend on which names this process happens to list.
        is_now = now.get(name) or _installed_version(name)
        if was != is_now:
            lines.append(f"{name} {was} → {is_now}")
    return lines


def _installed_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return NOT_INSTALLED


def _range_problem(requirement: str, *, needed: bool) -> str | None:
    """What is wrong with one declared requirement here, or ``None``.

    A requirement whose environment marker does not hold on this computer says nothing
    about it. ``needed`` is false for a requirement of an extra: not installed is then
    not a problem, only an installed version outside its range is.
    """
    from packaging.requirements import Requirement

    parsed = Requirement(requirement)
    if parsed.marker is not None and not parsed.marker.evaluate({"extra": ""}):
        return None
    try:
        installed = metadata.version(parsed.name)
    except metadata.PackageNotFoundError:
        return f"{parsed.name} is not installed" if needed else None
    if not parsed.specifier.contains(installed, prereleases=True):
        return f"{parsed.name} {installed} is outside {parsed.specifier}"
    return None


def dependency_problems() -> list[str]:
    """One line per way this environment is outside the ranges Detail's code declares.

    The ranges are the running copy's when the process runs from a copy, else
    ``pyproject.toml``'s at the checkout, else the installed metadata's. A line each for:
    the Python version outside ``requires_python``; a core dependency that is not
    installed or is outside its range; an installed package of an extra outside its
    range. An extra nobody installed is not a problem.
    """
    from packaging.specifiers import SpecifierSet

    declared = _copy_dependencies(None)
    if declared is None:
        declared = buildinfo.declared_dependencies(buildinfo.source_root())
    problems = []
    requires_python = declared.get("requires_python")
    python = platform.python_version()
    if requires_python and not SpecifierSet(requires_python).contains(
        python, prereleases=True
    ):
        problems.append(f"Python {python} is outside {requires_python}")
    for requirement in declared.get("dependencies") or []:
        problem = _range_problem(requirement, needed=True)
        if problem:
            problems.append(problem)
    for requirements in (declared.get("optional") or {}).values():
        for requirement in requirements or []:
            problem = _range_problem(requirement, needed=False)
            if problem and problem not in problems:
                problems.append(problem)
    return problems


def _os_name() -> str:
    """The OS and its version; on Linux the distribution too, since `platform` names only the
    kernel and C library."""
    name = platform.platform()
    if sys.platform.startswith("linux"):
        try:
            pretty = platform.freedesktop_os_release().get("PRETTY_NAME")
        except OSError:
            pretty = None
        if pretty:
            name = f"{pretty} ({name})"
    return name


def _environment_kind() -> str:
    """Which kind of Python environment this is. Never its path."""
    if (Path(sys.prefix) / "conda-meta").is_dir():
        return "conda environment"
    if sys.prefix != sys.base_prefix:
        return "virtual environment"
    return "system Python, no environment"


def _gb(value) -> str:
    """A memory size for a row: ``64.0 GB``, or the word the probe gave back."""
    return f"{value} GB" if isinstance(value, (int, float)) else str(value)


#: What stands in for the list when the driver answered and listed no GPU.
NO_GPU_FOUND = "none found by the NVIDIA driver"


def gpu_lines(reading: gpu_state.GpuReading) -> list[str]:
    """One line for each GPU of a reading, by the numbers ``nvidia-smi`` shows, each with
    its memory: ``GPU 0: NVIDIA RTX A6000 (48 GB)``.

    The words of ``detail doctor``'s GPU row, which the app's GPU / CUDA page lists one to
    a line (``gui/cuda_doctor.py``), so the two cannot name a GPU differently.
    """
    return [
        f"GPU {gpu.index}: {gpu.name} ({_gb(round(gpu.memory_total_bytes / 2**30))})"
        for gpu in reading.gpus
    ]


def cuda_use_line(can_use: bool) -> str:
    """Whether PyTorch can use CUDA, as ``detail doctor``'s GPU row and the app's GPU /
    CUDA page both say it."""
    return f"PyTorch {'can use' if can_use else 'cannot use'} CUDA"


def _gpu_line(facts: dict) -> str:
    """This computer's GPUs by the numbers ``nvidia-smi`` shows, each with its memory, then
    whether PyTorch can use CUDA.

    The list is the one reading of the computer's GPUs (``gpu_state.read_gpus``), so the
    numbers are the ones a person types in ``--device``. A driver that is missing or would
    not answer gives its reason in place of the list: no GPU is given a number Detail
    could not read. A Mac's row comes from :func:`collect`, as before.
    """
    if facts["accelerator"] == "mps":
        return f"{facts['gpu']}, through MPS"
    reading = gpu_state.read_gpus()
    if reading.state is gpu_state.GpuReadingState.SKIPPED:
        return "none that PyTorch can use"
    if reading.state is gpu_state.GpuReadingState.READ:
        found = ", ".join(gpu_lines(reading)) or NO_GPU_FOUND
    else:
        found = str(reading.error)
    return f"{found}; {cuda_use_line(facts['accelerator'] == 'cuda')}"


def _driver_line(driver: NvidiaDriver) -> str:
    if driver.state is DriverState.NONE:
        return "none found (no NVIDIA driver library on this machine)"
    if driver.state is DriverState.UNREADABLE:
        return f"found, but its version couldn't be read: {driver.error}"
    return f"{driver.version}, supports CUDA up to {driver.cuda}"


def _torch_line(version: str) -> str:
    """The PyTorch version and what it was built for: CUDA, ROCm, or neither.

    The build is the half that decides whether a GPU is usable: a CPU-only wheel on an NVIDIA
    machine reports no GPU at all, and only this line beside the driver's says why.
    """
    if version == UNKNOWN:
        return "not installed, or fails to import"
    try:
        import torch
    except Exception:  # noqa: BLE001 — a report must survive a broken install
        return version
    cuda = getattr(torch.version, "cuda", None)
    hip = getattr(torch.version, "hip", None)
    if cuda:
        return f"{version}, built for CUDA {cuda}"
    if hip:
        return f"{version}, built for ROCm {hip}"
    return f"{version}, built without CUDA"


def system_report() -> list[tuple[str, str]]:
    """This machine and install as ``(label, value)`` rows: ``detail doctor``'s first section.

    What a bug report needs and a fixer on another machine cannot look up. No value carries a
    folder path or a user name, because the rows are made to be pasted into a public issue.
    Imports torch, which a ``detail doctor`` process can afford and a pipeline job must not.
    """
    from detail.core import buildinfo

    facts = collect()
    driver = nvidia_driver()
    packages = ", ".join(f"{name}=={version}" for name, version in package_versions())
    return [
        ("Build", buildinfo.build_info().describe()),
        ("OS", _os_name()),
        ("Python", f"{platform.python_version()}, {_environment_kind()}"),
        ("CPU", f"{facts['cpu']}, {facts['cpu_cores']} cores"),
        ("RAM", _gb(facts["ram_gb"])),
        ("GPU", _gpu_line(facts)),
        ("NVIDIA driver", _driver_line(driver)),
        ("PyTorch", _torch_line(facts["torch"])),
        ("Packages", packages or "none found in detail's install metadata"),
    ]
