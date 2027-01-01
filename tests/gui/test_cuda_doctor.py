"""CUDA doctor: probe + pure diagnosis (§1).

The class guarded here: **an NVIDIA driver Detail could not read, shown as no NVIDIA GPU.**
The driver used to be read from the banner ``nvidia-smi`` prints, and one empty answer stood
for "no nvidia-smi", "nvidia-smi failed" and "its output couldn't be parsed". When the 610
drivers renamed the banner's labels, a machine with a working RTX 5070 Ti and a CPU-only
PyTorch was told "No NVIDIA GPU detected" and offered no fix. The driver is now read through
NVML (``core/hostinfo.py``) in three states, and an unreadable driver must never say there is
no GPU and must still offer the command that installs the CUDA build. ``_says_no_gpu`` is that
rule, applied to every text the page shows.
"""

import sys

from detail.core import gpu_state
from detail.core import hostinfo
from detail.core.hostinfo import DriverState, NvidiaDriver
from detail.core.installed import torch_reinstall_command
from detail.gui import cuda_doctor
from detail.gui.cuda_doctor import Diagnosis, ProbeResult, diagnose, probe
from tests import gpu_readings

NO_DRIVER = NvidiaDriver(DriverState.NONE)
UNREADABLE = NvidiaDriver(DriverState.UNREADABLE, error="Driver Not Loaded")


def _read(version: str, cuda: str | None) -> NvidiaDriver:
    return NvidiaDriver(DriverState.READ, version=version, cuda=cuda)


def _says_no_gpu(d: Diagnosis) -> bool:
    """Whether any text the GPU page shows tells the user there is no NVIDIA GPU."""
    texts = [d.headline, d.problem or "", *(detail for _, _, detail in d.checks)]
    return any("no nvidia gpu" in text.lower() for text in texts)


def _p(**kw):
    base = dict(
        cuda=False,
        mps=False,
        cuda_devices=[],
        gpu_reason=None,
        torch_installed=True,
        torch_cuda_build=None,
        driver=NO_DRIVER,
    )
    base.update(kw)
    return ProbeResult(**base)


def test_cuda_working_is_ready_with_no_fix():
    d = diagnose(
        _p(
            cuda=True,
            cuda_devices=["RTX 4070"],
            torch_cuda_build="12.8",
            driver=_read("570.0", "12.8"),
        )
    )
    assert d.level == "ready" and d.compatible
    assert "RTX 4070" in d.headline
    assert d.fix_command is None and d.problem is None


def test_cpu_only_wheel_on_nvidia_box_suggests_reinstall():
    d = diagnose(_p(driver=_read("560.0", "12.6"), torch_cuda_build=None))
    assert d.compatible  # an NVIDIA GPU is present → panel active
    assert "CPU-only build" in d.problem
    assert d.fix_command and "cu126" in d.fix_command  # matched to the driver's CUDA


def test_a_610_driver_with_cpu_only_torch_is_offered_the_cuda_build(monkeypatch):
    """The case that shipped broken: a 610 driver read as no driver, so a CPU-only PyTorch on
    an RTX 5070 Ti got "No NVIDIA GPU detected" and no command. NVML answers as it does on
    that machine; the page's read goes through hostinfo, as the real probe's does."""
    from tests.core.test_hostinfo import _fake_pynvml

    monkeypatch.setitem(
        sys.modules, "pynvml", _fake_pynvml(version="610.88", cuda=13030)
    )
    d = diagnose(_p(driver=hostinfo.nvidia_driver()))
    assert d.compatible and "CPU-only build" in d.problem
    assert d.fix_command and "cu132" in d.fix_command
    assert not _says_no_gpu(d)


# --- the guard: an unreadable driver is never "no NVIDIA GPU" ---------------------------- #
def test_an_unreadable_driver_never_says_no_gpu_and_offers_the_cuda_build():
    for torch_cuda_build in (None, "12.8"):
        for mps in (False, True):
            d = diagnose(
                _p(driver=UNREADABLE, torch_cuda_build=torch_cuda_build, mps=mps)
            )
            assert not _says_no_gpu(d), d
            assert d.headline == (
                "⚠ NVIDIA driver found, but its version couldn't be read."
            )
            assert d.compatible  # the panel stays active
            # The packages carry pyproject's torch bound (test_cuda_doctor_torch_bound.py).
            assert d.fix_command == torch_reinstall_command("--torch-backend=auto")
            assert d.fix_reason == cuda_doctor.AUTO_REASON
            driver_row = next(row for row in d.checks if row[0] == "NVIDIA driver")
            assert driver_row == (
                "NVIDIA driver",
                False,
                "found, but its version couldn't be read: Driver Not Loaded",
            )


def test_the_no_gpu_check_would_catch_the_old_unreadable_page():
    """What the page showed for an unreadable driver before: the no-GPU headline, no fix."""
    old = Diagnosis(
        "No NVIDIA GPU detected — CPU only", "warn", False, [], None, None, [], None
    )
    assert _says_no_gpu(old)
    in_a_row = Diagnosis(
        "x",
        "warn",
        False,
        [("NVIDIA driver", False, "No NVIDIA GPU")],
        None,
        None,
        [],
        None,
    )
    assert _says_no_gpu(in_a_row)


def test_no_driver_still_says_no_nvidia_gpu():
    # The other side of the guard: a machine with no NVIDIA driver is told so, greyed.
    d = diagnose(_p(driver=NO_DRIVER))
    assert d.headline == "No NVIDIA GPU detected — CPU only"
    assert not d.compatible and d.fix_command is None


def test_torch_cuda_newer_than_driver_says_update_driver():
    d = diagnose(_p(driver=_read("520.0", "11.8"), torch_cuda_build="12.8"))
    assert "newer than your driver" in d.problem
    assert (
        d.fix_command and "cu118" in d.fix_command
    )  # the older wheel the driver supports


def test_no_nvidia_mps_is_not_compatible():
    d = diagnose(_p(mps=True))
    assert d.headline == "Apple GPU (MPS) detected"
    assert not d.compatible  # greyed on a no-NVIDIA machine
    assert d.fix_command is None


def test_no_torch_says_install():
    d = diagnose(_p(torch_installed=False))
    assert "isn't installed" in d.headline
    assert d.fix_command == "uv pip install -e '.[torch]'"


def test_wheel_selection_picks_the_newest_published_tag_at_or_below_the_driver():
    # The driver's CUDA is a maximum, and PyTorch publishes only some versions, so the
    # suggestion is not the driver's version with the dot dropped (#506).
    assert cuda_doctor._cuda_wheel_for("13.2") == "cu132"
    assert cuda_doctor._cuda_wheel_for("13.1") == "cu130"  # no cu131
    assert cuda_doctor._cuda_wheel_for("12.9") == "cu129"
    assert cuda_doctor._cuda_wheel_for("12.8") == "cu128"
    assert cuda_doctor._cuda_wheel_for("12.7") == "cu126"  # no cu127
    assert cuda_doctor._cuda_wheel_for("12.5") == "cu124"  # highest <= 12.5
    assert cuda_doctor._cuda_wheel_for("11.0") is None  # below the oldest we ship
    assert cuda_doctor._cuda_wheel_for(None) is None


def test_a_cuda_13_driver_is_not_offered_a_cuda_12_build():
    # The tester's report: a driver reporting CUDA 13.x was told to install cu128,
    # because the list stopped there.
    d = diagnose(_p(driver=_read("595.95", "13.2"), torch_cuda_build=None))
    assert d.fix_command.endswith("--index-url https://download.pytorch.org/whl/cu132")


def test_the_suggestion_shows_its_reasoning_in_the_users_numbers():
    d = diagnose(_p(driver=_read("560.0", "12.7"), torch_cuda_build=None))
    assert d.fix_reason == (
        "Your driver supports up to CUDA 12.7, so the newest PyTorch build it can run "
        "is cu126."
    )


def test_a_driver_older_than_every_build_is_told_to_update():
    d = diagnose(_p(driver=_read("450.0", "11.0"), torch_cuda_build=None))
    assert d.fix_command is None
    assert d.fix_reason == (
        "Your driver supports up to CUDA 11.0, older than the oldest PyTorch build "
        "listed here (cu118). Update your NVIDIA driver first."
    )


def test_no_reasoning_where_there_is_no_driver_to_reason_from():
    assert diagnose(_p(mps=True)).fix_reason is None
    assert diagnose(_p(torch_installed=False)).fix_reason is None
    assert diagnose(_p(driver=_read("560.0", None))).fix_reason is None


def test_probe_lists_the_readings_gpus_by_the_numbers_nvidia_smi_shows(
    monkeypatch, tmp_path
):
    """The page's list is the one reading of the computer's GPUs, never PyTorch's devices
    in PyTorch's order (#283): the number beside a GPU is the one `--device` takes and the
    one a launch window's GPUs control ticks. Each line is worded as `detail doctor`'s GPU
    row words it, memory included (#287)."""
    gpu_readings.use(
        monkeypatch,
        tmp_path,
        gpu_readings.gpu(0, name="NVIDIA RTX A6000"),
        gpu_readings.gpu(
            1, name="NVIDIA GeForce RTX 2080 Ti", total=11 * gpu_readings.GIB
        ),
    )
    found = probe()
    assert found.cuda_devices == [
        "GPU 0: NVIDIA RTX A6000 (48 GB)",
        "GPU 1: NVIDIA GeForce RTX 2080 Ti (11 GB)",
    ]
    assert found.cuda_devices == hostinfo.gpu_lines(gpu_state.read_gpus())
    assert found.gpu_reason is None
    working = diagnose(
        _p(cuda=True, cuda_devices=found.cuda_devices, driver=_read("570.0", "12.8"))
    )
    assert working.headline == (
        "✓ CUDA working: GPU 0: NVIDIA RTX A6000 (48 GB), "
        "GPU 1: NVIDIA GeForce RTX 2080 Ti (11 GB). Runs default to CUDA."
    )


def test_probe_lists_no_gpu_it_could_not_read(monkeypatch, tmp_path):
    """A reading that is not ``READ`` lists no GPU by number and gives its reason."""
    gpu_readings.use(monkeypatch, tmp_path, state="unreadable", error="GPU is lost")
    found = probe()
    assert found.cuda_devices == [] and found.gpu_reason == "GPU is lost"
    gpu_readings.use(monkeypatch, tmp_path, state="none")  # a file that gives no reason
    found = probe()
    assert found.cuda_devices == []
    assert found.gpu_reason == "no NVIDIA driver library (NVML) was found"
    gpu_readings.use(monkeypatch, tmp_path)  # the driver answered and listed none
    found = probe()
    assert found.cuda_devices == []
    assert found.gpu_reason == "none found by the NVIDIA driver"
    apple = {**gpu_readings.gpu(0, name="Apple GPU", total=0), "uuid": "mps"}
    gpu_readings.use(monkeypatch, tmp_path, apple, state="skipped")
    found = probe()
    assert found.cuda_devices == []  # a Mac's GPU is not a CUDA device
    assert found.gpu_reason is None  # and nothing was asked, so there is no reason


def test_the_pages_list_is_one_line_a_gpu_then_whether_pytorch_can_use_cuda():
    """The list the page shows (#287): a line for each GPU, then PyTorch's line, both in
    the words of `detail doctor`'s GPU row."""
    devices = ["GPU 0: NVIDIA RTX A6000 (48 GB)", "GPU 1: NVIDIA RTX A6000 (48 GB)"]
    assert cuda_doctor.gpu_list(_p(cuda=True, cuda_devices=devices)) == [
        *devices,
        "PyTorch can use CUDA",
    ]
    assert cuda_doctor.gpu_list(_p(cuda_devices=devices)) == [
        *devices,
        "PyTorch cannot use CUDA",
    ]


def test_the_pages_list_gives_the_reason_where_no_gpu_is_listed_by_number():
    lines = cuda_doctor.gpu_list(_p(gpu_reason="GPU is lost", cuda=True))
    assert lines == ["GPU is lost", "PyTorch can use CUDA"]
    assert not any(line.startswith("GPU 0") for line in lines)
    assert cuda_doctor.gpu_list(_p()) == []  # a Mac: no GPU to number, nothing to say


def test_with_no_reading_of_its_own_probe_lists_no_gpu():
    """The suite's computer has no NVIDIA driver, on a computer with GPUs too."""
    assert probe().cuda_devices == []
    assert probe().gpu_reason == gpu_state.NO_DRIVER_LIBRARY


def test_probe_returns_typed_result():
    # real call on whatever the host is — assert shape/types, not host values
    r = probe()
    assert isinstance(r, ProbeResult)
    assert isinstance(r.cuda, bool) and isinstance(r.cuda_devices, list)
    assert r.torch_cuda_build is None or isinstance(r.torch_cuda_build, str)
    assert isinstance(r.driver, NvidiaDriver)
