"""``hostinfo`` — the machine block of the performance report (#394, OQ-RUN-9), and the System
section of ``detail doctor`` (the tests after ``collect``'s).

``psutil`` is a core dependency now, so RAM is a real measurement on a normal install; these
tests pin the three things that made it worth a guard: ``psutil`` is *declared* core, a present
``psutil`` yields a number, and an absent one (a broken install, since it should never be
missing) still degrades to ``UNKNOWN`` rather than raising — the report's job is to survive a
broken machine, not describe one perfectly.

The declaration is its own test because the value tests cannot see it. ``ultralytics`` (the
``yolo`` extra) requires ``psutil``, so on any box with that extra installed — every dev box and
the gate — deleting ``psutil`` from ``[project].dependencies`` leaves it importable and the value
tests green. They catch the regression only in a genuinely plain install, which nothing here
builds.

**The NVIDIA driver is read through NVML, never from the text ``nvidia-smi`` prints.** The class:
a version read by regex from a program's banner, with one empty answer for several cases. The
610 drivers renamed the banner's labels, the parse came back empty, and "no nvidia-smi", "it
failed" and "its output couldn't be read" were all ``(None, None)``, so a working GPU read as no
GPU. The tests under *the NVIDIA driver, through NVML* pin the three states and the CUDA
integer's conversion; NVML is faked per test, since CI has no GPU.
"""

from __future__ import annotations

import builtins
import pathlib
import re
import sys
import tomllib
import types

from detail.core import buildinfo
from detail.core import hostinfo
from tests import gpu_readings

REPO = pathlib.Path(__file__).resolve().parents[2]


def _core_dependency_names(pyproject_text: str) -> set[str]:
    """The distribution names in ``[project].dependencies``, with pins, extras and markers cut."""
    dependencies = tomllib.loads(pyproject_text)["project"]["dependencies"]
    return {re.match(r"[A-Za-z0-9._-]+", dep).group(0).lower() for dep in dependencies}


def test_psutil_is_declared_a_core_dependency():
    pyproject = (REPO / "pyproject.toml").read_text(encoding="utf-8-sig")
    assert "psutil" in _core_dependency_names(pyproject)


def test_the_declaration_check_would_catch_psutil_only_in_an_extra():
    # The shape before #394: present on a box with the sam3 extra, absent on a plain install.
    before = """
[project]
dependencies = ["numpy>=2", "pyyaml"]
[project.optional-dependencies]
sam3 = ["einops", "decord", "psutil", "iopath", "timm", "ftfy"]
"""
    assert "psutil" not in _core_dependency_names(before)


def test_the_declaration_check_reads_a_pinned_or_marked_psutil():
    for spelling in (
        "psutil",
        "psutil>=5.9",
        "PSUtil",
        "psutil ; sys_platform != 'emscripten'",
    ):
        text = f'[project]\ndependencies = ["numpy", "{spelling}"]\n'
        assert "psutil" in _core_dependency_names(text), spelling


def test_ram_gb_reads_a_real_number_when_psutil_is_present():
    # No mocking here on purpose: psutil is a core dependency, so this is what every plain
    # install actually sees — the exact gap the "unknown"-forever version of this test hid.
    ram = hostinfo._ram_gb()
    assert ram != hostinfo.UNKNOWN
    assert isinstance(ram, (int, float))
    assert ram > 0


def test_ram_gb_degrades_to_unknown_when_psutil_cannot_be_imported(monkeypatch):
    real_import = builtins.__import__

    def _no_psutil(name, *args, **kwargs):
        if name == "psutil":
            raise ImportError("no psutil")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_psutil)
    assert hostinfo._ram_gb() == hostinfo.UNKNOWN


def test_collect_reports_ram_alongside_the_rest_of_the_machine():
    facts = hostinfo.collect()
    assert facts["ram_gb"] != hostinfo.UNKNOWN
    assert facts["ram_gb"] > 0


def test_the_facts_round_trip_through_safe_yaml():
    """The facts are written to YAML and read back with the safe loader — by the report, and by
    anyone comparing machines. torch's `TorchVersion` is a str subclass that YAML wrote as a
    Python object tag, which the safe loader refuses, so a run's recorded machine read back as
    missing and the report fell back to the exporting computer."""
    import yaml

    facts = hostinfo.collect()
    assert yaml.safe_load(yaml.dump(facts, sort_keys=False)) == facts


# --- `detail doctor`'s System section ----------------------------------------------------
#
# The bug-report form asks for `detail doctor` pasted whole, so these rows are what a fixer on
# another machine gets instead of asking. Before them, doctor printed install checks only: no
# build, OS, Python, GPU name, driver or CUDA, so every report needed a second round trip.

SYSTEM_ROWS = [
    "Build",
    "OS",
    "Python",
    "CPU",
    "RAM",
    "GPU",
    "NVIDIA driver",
    "PyTorch",
    "Packages",
]


# --- the NVIDIA driver, through NVML -------------------------------------------------------
#
# The class: a version read by regex from the banner a program prints for people. The 610
# drivers renamed nvidia-smi's labels ("Driver Version" became "KMD Version", "CUDA Version"
# became "CUDA UMD Version"), the parse came back empty, and one empty answer stood for three
# cases: no nvidia-smi, one that failed, and one that answered in words the parser didn't know.
# So the GPU page told a user with a working RTX 5070 Ti and a CPU-only PyTorch that there was
# no NVIDIA GPU, and offered no fix. The driver is now read through NVML's calls, and the three
# cases are three states. CI has no GPU, so NVML is faked here, one test at a time.


class _NVMLError(Exception):
    """pynvml's error: carries NVML's return code as ``value``."""

    def __init__(self, value: int, text: str = "NVML error"):
        super().__init__(text)
        self.value = value


def _fake_pynvml(
    *,
    init_error: int | None = None,
    query_error: int | None = None,
    version: str = "610.88",
    cuda: int = 13030,
):
    """A stand-in for ``pynvml`` that answers like NVML on the machine described."""
    calls = []

    def nvmlInit():
        calls.append("init")
        if init_error is not None:
            raise _NVMLError(init_error, "Driver Not Loaded")

    def nvmlSystemGetDriverVersion():
        return version

    def nvmlSystemGetCudaDriverVersion():
        if query_error is not None:
            raise _NVMLError(query_error, "Unknown Error")
        return cuda

    def nvmlShutdown():
        calls.append("shutdown")

    module = types.ModuleType("pynvml")
    module.NVMLError = _NVMLError
    module.NVML_ERROR_LIBRARY_NOT_FOUND = 12
    module.nvmlInit = nvmlInit
    module.nvmlSystemGetDriverVersion = nvmlSystemGetDriverVersion
    module.nvmlSystemGetCudaDriverVersion = nvmlSystemGetCudaDriverVersion
    module.nvmlShutdown = nvmlShutdown
    module.calls = calls
    return module


def _use(monkeypatch, fake) -> None:
    """``hostinfo`` imports ``pynvml`` where it reads the driver, so swap it there."""
    monkeypatch.setitem(sys.modules, "pynvml", fake)


def test_nvml_is_declared_a_core_dependency():
    pyproject = (REPO / "pyproject.toml").read_text(encoding="utf-8-sig")
    assert "nvidia-ml-py" in _core_dependency_names(pyproject)


def test_nvml_cuda_integer_becomes_the_version_people_write():
    assert hostinfo.cuda_version(13030) == "13.3"
    assert hostinfo.cuda_version(13020) == "13.2"
    assert hostinfo.cuda_version(13000) == "13.0"
    assert hostinfo.cuda_version(12080) == "12.8"
    assert hostinfo.cuda_version(11080) == "11.8"


def test_a_610_driver_is_read_with_its_cuda_ceiling(monkeypatch):
    fake = _fake_pynvml(version="610.88", cuda=13030)
    _use(monkeypatch, fake)
    assert hostinfo.nvidia_driver() == hostinfo.NvidiaDriver(
        hostinfo.DriverState.READ, version="610.88", cuda="13.3"
    )
    assert fake.calls == ["init", "shutdown"]


def test_no_nvml_library_means_no_nvidia_driver(monkeypatch):
    _use(monkeypatch, _fake_pynvml(init_error=12))  # NVML_ERROR_LIBRARY_NOT_FOUND
    assert hostinfo.nvidia_driver() == hostinfo.NvidiaDriver(hostinfo.DriverState.NONE)


def test_a_driver_that_will_not_start_is_unreadable_with_its_error(monkeypatch):
    _use(monkeypatch, _fake_pynvml(init_error=9))  # NVML_ERROR_DRIVER_NOT_LOADED
    driver = hostinfo.nvidia_driver()
    assert driver.state is hostinfo.DriverState.UNREADABLE
    assert driver.error == "Driver Not Loaded"
    assert driver.version is None and driver.cuda is None


def test_a_failed_query_is_unreadable_and_still_shuts_nvml_down(monkeypatch):
    fake = _fake_pynvml(query_error=999)
    _use(monkeypatch, fake)
    driver = hostinfo.nvidia_driver()
    assert driver.state is hostinfo.DriverState.UNREADABLE
    assert driver.error == "Unknown Error"
    assert fake.calls == ["init", "shutdown"]


def test_a_missing_pynvml_is_unreadable_not_no_driver(monkeypatch):
    """A broken install says nothing about the machine, so it must not read as "no GPU"."""
    monkeypatch.setitem(sys.modules, "pynvml", None)  # makes `import pynvml` raise
    driver = hostinfo.nvidia_driver()
    assert driver.state is hostinfo.DriverState.UNREADABLE
    assert "nvidia-ml-py" in driver.error


def test_each_driver_state_has_its_own_line_and_fact(monkeypatch):
    cases = [
        (_fake_pynvml(), "610.88, supports CUDA up to 13.3", "610.88"),
        (
            _fake_pynvml(init_error=12),
            "none found (no NVIDIA driver library on this machine)",
            hostinfo.NO_DRIVER,
        ),
        (
            _fake_pynvml(init_error=9),
            "found, but its version couldn't be read: Driver Not Loaded",
            hostinfo.UNKNOWN,
        ),
    ]
    for fake, line, fact in cases:
        _use(monkeypatch, fake)
        assert dict(hostinfo.system_report())["NVIDIA driver"] == line
        assert hostinfo.collect(load_torch=False)["driver"] == fact


def test_the_real_driver_read_gives_one_of_the_three_states():
    # Whatever this host is: a CI box has no NVIDIA library, a GPU box reads its driver.
    driver = hostinfo.nvidia_driver()
    assert isinstance(driver.state, hostinfo.DriverState)
    if driver.state is hostinfo.DriverState.READ:
        assert driver.version and re.fullmatch(r"\d+\.\d+", driver.cuda)


def test_the_system_report_has_every_row_a_bug_report_needs_in_order():
    assert [label for label, _ in hostinfo.system_report()] == SYSTEM_ROWS


def test_no_system_row_carries_a_path_or_the_home_folder():
    """The rows are pasted into public issues. A row naming the environment's folder would
    publish the reporter's user name; the Python row says which *kind* of environment instead.
    """
    text = "\n".join(value for _, value in hostinfo.system_report())
    for leak in (str(pathlib.Path.home()), sys.prefix, "/Users/", "/home/", ":\\"):
        assert leak not in text, leak


def test_package_versions_are_read_from_detail_metadata_without_tooling_extras(
    monkeypatch,
):
    declared = [
        "numpy>=2",
        'pytest>=8; extra == "dev"',
        'ultralytics<8.5,>=8.4; extra == "yolo"',
        'pyobjc-framework-Cocoa; sys_platform == "darwin" and extra == "gui"',
        "mike; extra == 'docs'",
        'numpy<3; extra == "analysis"',  # declared twice: reported once
    ]
    monkeypatch.setattr(hostinfo.metadata, "requires", lambda name: declared)
    monkeypatch.setattr(hostinfo.metadata, "version", lambda name: "1.0")
    names = [name for name, _ in hostinfo.package_versions()]
    assert names == ["numpy", "ultralytics", "pyobjc-framework-Cocoa", "sam3"]


def test_a_declared_package_that_is_not_installed_is_left_out(monkeypatch):
    def _version(name):
        if name == "ultralytics":
            raise hostinfo.metadata.PackageNotFoundError(name)
        return "1.0"

    monkeypatch.setattr(
        hostinfo.metadata, "requires", lambda name: ["numpy", "ultralytics"]
    )
    monkeypatch.setattr(hostinfo.metadata, "version", _version)
    assert hostinfo.package_versions() == [("numpy", "1.0"), ("sam3", "1.0")]


def test_the_real_install_reports_its_core_packages_and_not_its_test_runner():
    names = {name for name, _ in hostinfo.package_versions()}
    assert {"numpy", "zarr", "click"} <= names
    assert "pytest" not in names  # installed here, but only by the dev extra


def test_the_system_report_survives_a_torch_that_will_not_import(monkeypatch):
    real_import = builtins.__import__

    def _no_torch(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            raise ImportError("no torch")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_torch)
    rows = dict(hostinfo.system_report())
    assert rows["PyTorch"] == "not installed, or fails to import"
    assert rows["GPU"] == (
        "no NVIDIA driver library (NVML) was found; PyTorch cannot use CUDA"
    )


# --------------------------------------------------------------------------- #
# the GPU row: the GPUs of the one reading, by the numbers nvidia-smi shows (#283)
# --------------------------------------------------------------------------- #
# The row used to list PyTorch's devices in PyTorch's order, so the number a person read
# off `detail doctor` was not always the GPU `--device` took that number for. It is now
# the reading's list, and PyTorch is asked only whether it can use CUDA.
def _facts(accelerator: str, gpu: str = hostinfo.UNKNOWN) -> dict:
    return {"accelerator": accelerator, "gpu": gpu, "gpu_memory_gb": hostinfo.UNKNOWN}


def _a_48_and_an_11(monkeypatch, tmp_path) -> None:
    gpu_readings.use(
        monkeypatch,
        tmp_path,
        gpu_readings.gpu(0, name="NVIDIA RTX A6000", total=51527024640),
        gpu_readings.gpu(1, name="NVIDIA GeForce RTX 2080 Ti", total=11811160064),
    )


def test_the_gpu_row_lists_the_readings_gpus_by_number_with_their_memory(
    monkeypatch, tmp_path
):
    _a_48_and_an_11(monkeypatch, tmp_path)
    assert hostinfo._gpu_line(_facts("cuda", gpu="PyTorch's own device 0")) == (
        "GPU 0: NVIDIA RTX A6000 (48 GB), GPU 1: NVIDIA GeForce RTX 2080 Ti (11 GB); "
        "PyTorch can use CUDA"
    )


def test_the_gpu_row_says_when_pytorch_cannot_use_the_gpus_it_lists(
    monkeypatch, tmp_path
):
    """A CPU-only PyTorch on an NVIDIA computer: the GPUs are there and are listed."""
    _a_48_and_an_11(monkeypatch, tmp_path)
    assert hostinfo._gpu_line(_facts("cpu")) == (
        "GPU 0: NVIDIA RTX A6000 (48 GB), GPU 1: NVIDIA GeForce RTX 2080 Ti (11 GB); "
        "PyTorch cannot use CUDA"
    )


def test_the_gpu_row_gives_the_drivers_reason_when_the_gpus_cannot_be_read(
    monkeypatch, tmp_path
):
    """No GPU is listed by a number Detail could not read, even where PyTorch has one."""
    gpu_readings.use(monkeypatch, tmp_path, state="unreadable", error="GPU is lost")
    assert hostinfo._gpu_line(_facts("cuda", gpu="NVIDIA RTX A6000")) == (
        "GPU is lost; PyTorch can use CUDA"
    )
    gpu_readings.use(
        monkeypatch,
        tmp_path,
        state="none",
        error="no NVIDIA driver library (NVML) was found",
    )
    assert hostinfo._gpu_line(_facts("cpu")) == (
        "no NVIDIA driver library (NVML) was found; PyTorch cannot use CUDA"
    )


def test_the_gpu_row_of_a_driver_that_lists_no_gpu(monkeypatch, tmp_path):
    gpu_readings.use(monkeypatch, tmp_path)
    assert hostinfo._gpu_line(_facts("cpu")) == (
        "none found by the NVIDIA driver; PyTorch cannot use CUDA"
    )


def test_the_gpu_row_of_a_mac_is_unchanged(monkeypatch, tmp_path):
    apple = {**gpu_readings.gpu(0, name="Apple GPU", total=0), "uuid": "mps"}
    gpu_readings.use(monkeypatch, tmp_path, apple, state="skipped")
    assert hostinfo._gpu_line(_facts("mps", gpu="Apple arm64 (unified memory)")) == (
        "Apple arm64 (unified memory), through MPS"
    )
    gpu_readings.use(monkeypatch, tmp_path, state="skipped")  # an Intel Mac
    assert hostinfo._gpu_line(_facts("cpu")) == "none that PyTorch can use"


def test_the_system_reports_gpu_row_is_the_readings(monkeypatch, tmp_path):
    """Through the report itself: the row a person pastes into a bug report."""
    _a_48_and_an_11(monkeypatch, tmp_path)
    row = dict(hostinfo.system_report())["GPU"]
    listed, _, pytorch = row.partition("; ")
    assert listed == (
        "GPU 0: NVIDIA RTX A6000 (48 GB), GPU 1: NVIDIA GeForce RTX 2080 Ti (11 GB)"
    )
    assert pytorch in ("PyTorch can use CUDA", "PyTorch cannot use CUDA")


# --------------------------------------------------------------------------- #
# the libraries a copy of Detail's code names, and the ranges it declares (§6)
# --------------------------------------------------------------------------- #
def _copy_with(tmp_path, dependencies: str) -> pathlib.Path:
    """A copy of the stand-in package whose ``pyproject.toml`` declared ``dependencies``
    (the text of ``[project]``'s ``dependencies`` and ``[project.optional-dependencies]``).
    """
    from tests import code_package

    source = tmp_path / "source"
    package = code_package.make_package(source)
    (source / "pyproject.toml").write_text(
        f'[project]\nname = "detail"\nrequires-python = ">=3.12"\n{dependencies}\n',
        encoding="utf-8",
    )
    copy_root = tmp_path / "copies" / "abc"
    written = buildinfo.copy_package(package, copy_root / "detail")
    buildinfo.write_copy_facts(copy_root, source, fingerprint=written)
    return copy_root


_DECLARED = (
    'dependencies = ["numpy>=2", "onlyinthecopy>=1"]\n'
    "[project.optional-dependencies]\n"
    'torch = ["torch<2.16"]\n'
    'dev = ["pytest"]\n'
)


def test_a_copy_names_the_packages_whatever_the_install_lists(tmp_path, monkeypatch):
    """Every process of a run lists the same names: the copy's, not those of whatever
    the environment was installed from. This copy names one package the installed
    metadata does not."""
    copy_root = _copy_with(tmp_path, _DECLARED)
    monkeypatch.setattr(hostinfo.metadata, "requires", lambda name: ["numpy>=2"])
    monkeypatch.setattr(hostinfo.metadata, "version", lambda name: "1.0")
    assert hostinfo.package_versions() == [("numpy", "1.0"), ("sam3", "1.0")]
    assert hostinfo.package_versions(names_from=copy_root) == [
        ("numpy", "1.0"),
        ("onlyinthecopy", "1.0"),
        ("torch", "1.0"),
        ("sam3", "1.0"),
    ]


def test_a_process_running_from_a_copy_lists_its_copys_packages(tmp_path, monkeypatch):
    from tests import code_package

    copy_root = _copy_with(tmp_path, _DECLARED)
    code_package.use_package(monkeypatch, copy_root / "detail")
    monkeypatch.setattr(hostinfo.metadata, "requires", lambda name: ["numpy>=2"])
    monkeypatch.setattr(hostinfo.metadata, "version", lambda name: "1.0")
    names = [name for name, _ in hostinfo.package_versions()]
    assert names == ["numpy", "onlyinthecopy", "torch", "sam3"]


def test_the_libraries_that_changed_are_named_python_first(monkeypatch):
    monkeypatch.setattr(hostinfo.platform, "python_version", lambda: "3.12.8")
    monkeypatch.setattr(
        hostinfo,
        "package_versions",
        lambda names_from=None: [
            ("torch", "2.8.0"),
            ("timm", "1.0.3"),
            ("zarr", "3.2"),
        ],
    )
    # Nothing but those three is installed in this stand-in environment.
    monkeypatch.setattr(
        hostinfo, "_installed_version", lambda name: hostinfo.NOT_INSTALLED
    )
    recorded = {
        "python": "3.12.7",
        "libraries": {"zarr": "3.2", "torch": "2.7.1", "numpy": "2.1.3"},
    }
    assert hostinfo.libraries_changed(recorded) == [
        "python 3.12.7 → 3.12.8",
        "numpy 2.1.3 → not installed",
        "timm not installed → 1.0.3",
        "torch 2.7.1 → 2.8.0",
    ]
    same = {"python": "3.12.8", "libraries": dict(hostinfo.package_versions())}
    assert hostinfo.libraries_changed(same) == []


def test_this_environment_is_inside_the_ranges_its_own_code_declares():
    assert hostinfo.dependency_problems() == []


def test_the_ranges_checked_are_the_running_copys_first(tmp_path, monkeypatch):
    """The copy declares a range this environment does not meet, though what the
    environment was installed from would pass: the copy's is the one checked."""
    from tests import code_package

    installed = hostinfo.metadata.version("numpy")
    copy_root = _copy_with(
        tmp_path,
        'dependencies = ["numpy>=999", "notinstalledanywhere>=1",'
        " \"skipped>=5; sys_platform == 'another-platform'\"]\n"
        "[project.optional-dependencies]\n"
        'torch = ["notinstalledextra>=3", "psutil<0.0.1"]\n',
    )
    assert hostinfo.dependency_problems() == []  # the checkout: not the copy yet
    code_package.use_package(monkeypatch, copy_root / "detail")
    assert hostinfo.dependency_problems() == [
        f"numpy {installed} is outside >=999",
        "notinstalledanywhere is not installed",
        f"psutil {hostinfo.metadata.version('psutil')} is outside <0.0.1",
    ]


def test_a_python_outside_the_declared_range_is_a_problem(tmp_path, monkeypatch):
    from tests import code_package

    copy_root = _copy_with(tmp_path, "dependencies = []\n")
    code_package.use_package(monkeypatch, copy_root / "detail")
    assert hostinfo.dependency_problems() == []
    monkeypatch.setattr(hostinfo.platform, "python_version", lambda: "3.11.9")
    assert hostinfo.dependency_problems() == ["Python 3.11.9 is outside >=3.12"]


def test_the_machine_block_names_the_build_not_the_bare_version():
    assert hostinfo.collect(load_torch=False)["detail"] == (
        buildinfo.build_info().described()
    )


def test_packaging_is_declared_a_core_dependency():
    """``dependency_problems`` reads requirement lines with it."""
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8-sig"))[
        "project"
    ]
    assert any(
        re.match(r"packaging\b", line) for line in project["dependencies"]
    ), "packaging must be a core dependency: Detail imports it at run time"
