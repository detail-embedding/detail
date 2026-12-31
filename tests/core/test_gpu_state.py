"""``gpu_state``: the one reader of the computer's GPUs, and the "in use by others" rule.

**No test here reaches this computer's GPUs.** NVML is a stand-in ``pynvml`` put in
``sys.modules`` for one test, or the reading comes from a file through
``DETAIL_GPU_STATE_FILE``. Every test starts as a Linux computer with that variable unset (a
Mac asks no driver), so this file gives the same result on a computer with GPUs, on a Mac and
on CI, which has none.

**The class the reader's states guard against** is the one ``core/hostinfo.py``'s driver
reader paid for: one empty answer for several cases. "No NVIDIA driver", "the driver would
not answer" and "a Mac, where nothing is asked" are three states here, and a broken test
input raises. Any of them read as "no GPU" would send a run to the wrong place, or let a
check pass, with nothing wrong at the line that did it.

**The memory rule** is tested on readings given through the seam, at each case its design
names and at its boundary: exactly ``GPU_BUSY_FRACTION`` of the memory is free, one byte more
is in use.

**The reader that keeps NVML open** (``GpuReader``, the job queue's scheduler's) is tested
on the same stand-in: it opens NVML once over several reads and shuts it down once, and a
read that does not return holds up neither ``close()`` nor the thread that asked for it.
No test waits for a hang: the stand-in's call blocks on an event the test sets.
"""

from __future__ import annotations

import ast
import dataclasses
import errno
import json
import os
import pathlib
import sys
import threading
import types

import pytest

from detail.core import gpu_state
from detail.core.gpu_state import GpuProcess
from detail.core.gpu_state import GpuReading
from detail.core.gpu_state import GpuReadingState
from detail.core.gpu_state import GpuState

_GIB = 2**30


@pytest.fixture(autouse=True)
def _a_linux_computer_with_no_state_file(monkeypatch):
    """What every test starts from, whatever computer runs it."""
    monkeypatch.delenv(gpu_state.STATE_FILE_ENV, raising=False)
    monkeypatch.setattr(gpu_state, "_platform", lambda: "linux")
    monkeypatch.setattr(gpu_state, "_machine", lambda: "x86_64")


# --- a stand-in NVML ---------------------------------------------------------------------- #


class _NVMLError(Exception):
    """pynvml's error: carries NVML's return code as ``value``."""

    def __init__(self, value: int, text: str):
        super().__init__(text)
        self.value = value


@dataclasses.dataclass
class _Card:
    """One GPU as the stand-in driver describes it; a process is ``(pid, memory)``.

    ``used`` is what programs use, the figure ``nvidia-smi`` shows. ``reserved`` is what the
    driver keeps for itself: version 2 of NVML's memory figures leaves it out of ``used``,
    and the plain call counts it in.
    """

    uuid: str
    name: str
    total: int
    used: int
    reserved: int = 0
    compute: list[tuple[int, int | None]] = dataclasses.field(default_factory=list)
    graphics: list[tuple[int, int | None]] = dataclasses.field(default_factory=list)


def _processes(listed: list[tuple[int, int | None]]) -> list[types.SimpleNamespace]:
    return [
        types.SimpleNamespace(pid=pid, usedGpuMemory=memory) for pid, memory in listed
    ]


#: What the stand-in notes for a call that asks for version 2 of the memory figures.
_MEMORY_V2 = "nvmlDeviceGetMemoryInfo, version 2"
_MEMORY_PLAIN = "nvmlDeviceGetMemoryInfo"

_NOT_SUPPORTED = 3
_NO_PERMISSION = 4
_FUNCTION_NOT_FOUND = 13
_GPU_IS_LOST = 15


def _fake_pynvml(
    cards: list[_Card],
    errors: dict[str, tuple[int, str]] | None = None,
    *,
    memory_v2: str = "there",
) -> types.ModuleType:
    """A stand-in for ``pynvml`` that answers like NVML on a computer with ``cards``.

    ``errors`` maps a call's name to the ``(code, message)`` it fails with; a call for
    version 2 of the memory figures goes by ``_MEMORY_V2``. Every call is noted in
    ``module.calls``, in order. ``memory_v2`` says what this ``nvidia-ml-py`` has of
    version 2: ``"there"``, ``"no constant"`` (no ``nvmlMemory_v2``) or ``"no argument"``
    (the call takes no ``version``).
    """
    assert memory_v2 in ("there", "no constant", "no argument"), memory_v2
    errors = errors or {}
    module = types.ModuleType("pynvml")
    module.NVMLError = _NVMLError
    module.NVML_ERROR_NOT_SUPPORTED = _NOT_SUPPORTED
    module.NVML_ERROR_NO_PERMISSION = _NO_PERMISSION
    module.NVML_ERROR_LIBRARY_NOT_FOUND = 12
    module.NVML_ERROR_FUNCTION_NOT_FOUND = _FUNCTION_NOT_FOUND
    module.calls = []
    answers = {
        "nvmlInit": lambda: None,
        "nvmlDeviceGetCount": lambda: len(cards),
        "nvmlDeviceGetHandleByIndex": lambda index: cards[index],
        "nvmlDeviceGetUUID": lambda card: card.uuid,
        "nvmlDeviceGetName": lambda card: card.name,
        _MEMORY_PLAIN: lambda card: types.SimpleNamespace(
            total=card.total,
            used=card.used + card.reserved,
            free=card.total - card.used - card.reserved,
        ),
        _MEMORY_V2: lambda card: types.SimpleNamespace(
            version=module.nvmlMemory_v2,
            total=card.total,
            reserved=card.reserved,
            used=card.used,
            free=card.total - card.used - card.reserved,
        ),
        "nvmlDeviceGetComputeRunningProcesses": lambda card: _processes(card.compute),
        "nvmlDeviceGetGraphicsRunningProcesses": lambda card: _processes(card.graphics),
        "nvmlShutdown": lambda: None,
    }

    def answer(name: str, *args):
        module.calls.append(name)
        if name in errors:
            raise _NVMLError(*errors[name])
        return answers[name](*args)

    def bind(name: str) -> None:
        setattr(module, name, lambda *args: answer(name, *args))

    for name in answers:
        if name not in (_MEMORY_PLAIN, _MEMORY_V2):
            bind(name)

    def memory_info_with_a_version(card, version=None):
        if version is None:
            return answer(_MEMORY_PLAIN, card)
        assert version == module.nvmlMemory_v2, version
        return answer(_MEMORY_V2, card)

    def memory_info_without_one(card):
        return answer(_MEMORY_PLAIN, card)

    if memory_v2 != "no constant":
        module.nvmlMemory_v2 = 0x02000028
    module.nvmlDeviceGetMemoryInfo = (
        memory_info_without_one
        if memory_v2 == "no argument"
        else memory_info_with_a_version
    )
    return module


def _pynvml_that_must_not_be_asked() -> types.ModuleType:
    """A stand-in ``pynvml`` on which any NVML call fails the test."""
    module = types.ModuleType("pynvml")
    module.NVMLError = _NVMLError
    module.NVML_ERROR_LIBRARY_NOT_FOUND = 12

    def refuse(name: str):
        if name.startswith("nvml"):
            raise AssertionError(f"NVML was asked: pynvml.{name}")
        raise AttributeError(name)

    module.__getattr__ = refuse
    return module


def _use(monkeypatch, fake) -> None:
    """``gpu_state`` imports ``pynvml`` where it reads, so swap it there, for this test."""
    monkeypatch.setitem(sys.modules, "pynvml", fake)


_A6000 = "NVIDIA RTX A6000"
_UUID_0 = "GPU-8932f937-d72c-4106-c12f-20bd9faed9f6"
_UUID_1 = "GPU-0a1b2c3d-1111-2222-3333-444455556666"


def _one_card(**members) -> list[_Card]:
    return [_Card(**{"uuid": _UUID_0, "name": _A6000, "total": 48 * _GIB, **members})]


# --- the reading, through NVML ------------------------------------------------------------ #


def test_two_gpus_are_read_with_their_numbers_uuids_names_memory_and_processes(
    monkeypatch,
):
    fake = _fake_pynvml(
        [
            _Card(_UUID_0, _A6000, total=48 * _GIB, used=3 * _GIB),
            _Card(
                _UUID_1,
                "NVIDIA GeForce RTX 2080 Ti",
                total=11 * _GIB,
                used=5 * _GIB,
                compute=[(41237, 4 * _GIB), (41300, None)],
            ),
        ]
    )
    _use(monkeypatch, fake)

    assert gpu_state.read_gpus() == GpuReading(
        GpuReadingState.READ,
        gpus=(
            GpuState(
                index=0,
                uuid=_UUID_0,
                name=_A6000,
                memory_total_bytes=48 * _GIB,
                memory_used_bytes=3 * _GIB,
                display_memory_bytes=0,
                compute_processes=(),
            ),
            GpuState(
                index=1,
                uuid=_UUID_1,
                name="NVIDIA GeForce RTX 2080 Ti",
                memory_total_bytes=11 * _GIB,
                memory_used_bytes=5 * _GIB,
                display_memory_bytes=0,
                compute_processes=(
                    GpuProcess(41237, 4 * _GIB),
                    GpuProcess(41300, None),
                ),
            ),
        ),
        error=None,
    )
    per_gpu = [
        "nvmlDeviceGetHandleByIndex",
        "nvmlDeviceGetUUID",
        "nvmlDeviceGetName",
        _MEMORY_V2,
        "nvmlDeviceGetComputeRunningProcesses",
        "nvmlDeviceGetGraphicsRunningProcesses",
    ]
    assert fake.calls == [
        "nvmlInit",
        "nvmlDeviceGetCount",
        *per_gpu,
        *per_gpu,
        "nvmlShutdown",
    ]


@pytest.mark.parametrize(
    ("compute", "graphics", "display_memory"),
    [
        pytest.param([], [], 0, id="no graphics process: 0"),
        pytest.param(
            [(700, 8 * _GIB)],
            [(100, 200_000_000), (101, 68_435_456)],
            268_435_456,
            id="the sum over the graphics processes",
        ),
        pytest.param(
            [(700, 8 * _GIB)],
            [(100, 200_000_000), (700, 8 * _GIB)],
            200_000_000,
            id="a process also listed as compute is not the display's",
        ),
        pytest.param(
            [(700, 8 * _GIB)],
            [(700, None)],
            0,
            id="only a compute process in the graphics list: 0",
        ),
        pytest.param(
            [],
            [(100, 200_000_000), (101, None)],
            None,
            id="no figure for a graphics process: None",
        ),
    ],
)
def test_display_memory_is_the_graphics_processes_that_are_not_compute(
    monkeypatch, compute, graphics, display_memory
):
    cards = _one_card(used=9 * _GIB, compute=compute, graphics=graphics)
    _use(monkeypatch, _fake_pynvml(cards))
    (gpu,) = gpu_state.read_gpus().gpus
    assert gpu.display_memory_bytes == display_memory
    assert [process.pid for process in gpu.compute_processes] == [
        pid for pid, _ in compute
    ]


def test_no_nvml_library_is_none_with_its_sentence(monkeypatch):
    fake = _fake_pynvml([], {"nvmlInit": (12, "NVML Shared Library Not Found")})
    _use(monkeypatch, fake)
    assert gpu_state.read_gpus() == GpuReading(
        GpuReadingState.NONE, error="no NVIDIA driver library (NVML) was found"
    )


def test_nvml_that_will_not_start_is_unreadable_with_the_drivers_message(monkeypatch):
    fake = _fake_pynvml(_one_card(used=0), {"nvmlInit": (9, "Driver Not Loaded")})
    _use(monkeypatch, fake)
    assert gpu_state.read_gpus() == GpuReading(
        GpuReadingState.UNREADABLE, error="Driver Not Loaded"
    )
    # A shutdown is owed only for an init that worked: NVML counts them, and one too many
    # would end a reading another part of the process is in the middle of.
    assert fake.calls == ["nvmlInit"]


@pytest.mark.parametrize(
    "failing",
    [
        "nvmlDeviceGetCount",
        "nvmlDeviceGetHandleByIndex",
        "nvmlDeviceGetUUID",
        "nvmlDeviceGetName",
        _MEMORY_V2,
        "nvmlDeviceGetComputeRunningProcesses",
        "nvmlDeviceGetGraphicsRunningProcesses",
    ],
)
def test_a_failure_of_a_later_call_is_unreadable_and_nvml_is_still_shut_down(
    monkeypatch, failing
):
    """For the version 2 memory call this is a failure that does not mean "no version 2":
    the plain call is not tried in its place (the failing call is the last before the
    shutdown)."""
    fake = _fake_pynvml(
        _one_card(used=0), {failing: (_GPU_IS_LOST, f"{failing}: GPU is lost")}
    )
    _use(monkeypatch, fake)
    assert gpu_state.read_gpus() == GpuReading(
        GpuReadingState.UNREADABLE, error=f"{failing}: GPU is lost"
    )
    assert fake.calls[-2:] == [failing, "nvmlShutdown"]


# One process list the driver does not give must not make the whole reading unreadable:
# every `--device N` would be refused and `detail doctor` would list no GPU, on a computer
# whose GPUs were read. The lists feed only the subtraction of the "in use" rule.

_COMPUTE_LIST = "nvmlDeviceGetComputeRunningProcesses"
_GRAPHICS_LIST = "nvmlDeviceGetGraphicsRunningProcesses"
_NO_LIST = [
    pytest.param(_FUNCTION_NOT_FOUND, "Function Not Found", id="function not found"),
    pytest.param(_NOT_SUPPORTED, "Not Supported", id="not supported"),
    pytest.param(_NO_PERMISSION, "Insufficient Permissions", id="no permission"),
]


def _a_card_with_both_lists() -> list[_Card]:
    return _one_card(
        used=9 * _GIB,
        compute=[(700, 8 * _GIB)],
        graphics=[(100, 200_000_000), (700, 8 * _GIB)],
    )


@pytest.mark.parametrize(("code", "text"), _NO_LIST)
def test_a_compute_list_the_driver_does_not_give_reads_as_no_compute_process(
    monkeypatch, code, text
):
    """The reading goes on: the GPU with its memory, and no compute process listed. The
    graphics list is still read, and with no compute list every process in it counts as
    the display's."""
    fake = _fake_pynvml(_a_card_with_both_lists(), {_COMPUTE_LIST: (code, text)})
    _use(monkeypatch, fake)
    reading = gpu_state.read_gpus()
    assert reading.state is GpuReadingState.READ and reading.error is None
    (gpu,) = reading.gpus
    assert gpu.compute_processes == ()
    assert gpu.display_memory_bytes == 200_000_000 + 8 * _GIB
    assert (gpu.memory_total_bytes, gpu.memory_used_bytes) == (48 * _GIB, 9 * _GIB)
    assert fake.calls[-3:] == [_COMPUTE_LIST, _GRAPHICS_LIST, "nvmlShutdown"]


@pytest.mark.parametrize(("code", "text"), _NO_LIST)
def test_a_graphics_list_the_driver_does_not_give_reads_as_no_display_figure(
    monkeypatch, code, text
):
    """``display_memory_bytes`` is ``None``, "no figure", never 0, which would say the
    desktop uses nothing. The compute processes are read as always."""
    fake = _fake_pynvml(_a_card_with_both_lists(), {_GRAPHICS_LIST: (code, text)})
    _use(monkeypatch, fake)
    reading = gpu_state.read_gpus()
    assert reading.state is GpuReadingState.READ and reading.error is None
    (gpu,) = reading.gpus
    assert gpu.display_memory_bytes is None
    assert gpu.compute_processes == (GpuProcess(700, 8 * _GIB),)
    assert fake.calls[-2:] == [_GRAPHICS_LIST, "nvmlShutdown"]


def test_neither_list_given_still_reads_every_gpu_and_subtracts_nothing(monkeypatch):
    """A computer whose driver gives neither list (a Windows GPU in TCC mode): both GPUs
    are read, and the rule works from the memory in use alone, as in WDDM mode."""
    cards = [
        _Card(_UUID_0, _A6000, total=48 * _GIB, used=2 * _GIB, compute=[(700, _GIB)]),
        _Card(_UUID_1, _A6000, total=48 * _GIB, used=20 * _GIB, compute=[(701, _GIB)]),
    ]
    errors = {
        _COMPUTE_LIST: (_NOT_SUPPORTED, "Not Supported"),
        _GRAPHICS_LIST: (_NOT_SUPPORTED, "Not Supported"),
    }
    _use(monkeypatch, _fake_pynvml(cards, errors))
    reading = gpu_state.read_gpus()
    assert reading.state is GpuReadingState.READ
    assert [gpu.index for gpu in reading.gpus] == [0, 1]
    assert [gpu.compute_processes for gpu in reading.gpus] == [(), ()]
    assert [gpu.display_memory_bytes for gpu in reading.gpus] == [None, None]
    own = frozenset({700, 701})
    assert [gpu_state.in_use_by_others(gpu, own) for gpu in reading.gpus] == [
        False,
        True,
    ]


@pytest.mark.parametrize("failing", [_COMPUTE_LIST, _GRAPHICS_LIST])
def test_another_failure_of_a_process_list_is_still_unreadable(monkeypatch, failing):
    """Only the three answers that mean "this list is not given" are read past. A GPU
    that fell off the bus while its list was read is a reading that failed."""
    fake = _fake_pynvml(
        _a_card_with_both_lists(), {failing: (_GPU_IS_LOST, "GPU is lost")}
    )
    _use(monkeypatch, fake)
    assert gpu_state.read_gpus() == GpuReading(
        GpuReadingState.UNREADABLE, error="GPU is lost"
    )
    assert fake.calls[-2:] == [failing, "nvmlShutdown"]


# The memory in use is the figure nvidia-smi shows: what programs use. NVML's plain call
# also counts what the driver keeps for itself (measured: about 444 MiB on an idle 11 GB
# card that nvidia-smi shows at 1 MiB), which would put an idle GPU a good part of the way
# to "in use". Version 2 of the call leaves it out, so it is asked first.

_RESERVED = 444 * 2**20


def test_memory_used_leaves_out_what_the_driver_keeps_for_itself(monkeypatch):
    fake = _fake_pynvml(_one_card(used=3 * _GIB, reserved=_RESERVED))
    _use(monkeypatch, fake)
    (gpu,) = gpu_state.read_gpus().gpus
    assert gpu.memory_used_bytes == 3 * _GIB
    assert gpu.memory_total_bytes == 48 * _GIB
    assert _MEMORY_V2 in fake.calls and _MEMORY_PLAIN not in fake.calls


@pytest.mark.parametrize(
    ("memory_v2", "errors", "memory_calls"),
    [
        pytest.param(
            "no constant", {}, [_MEMORY_PLAIN], id="nvidia-ml-py has no nvmlMemory_v2"
        ),
        pytest.param(
            "no argument", {}, [_MEMORY_PLAIN], id="the call takes no version"
        ),
        pytest.param(
            "there",
            {_MEMORY_V2: (_FUNCTION_NOT_FOUND, "Function Not Found")},
            [_MEMORY_V2, _MEMORY_PLAIN],
            id="the driver has no such function",
        ),
        pytest.param(
            "there",
            {_MEMORY_V2: (_NOT_SUPPORTED, "Not Supported")},
            [_MEMORY_V2, _MEMORY_PLAIN],
            id="the driver does not support it",
        ),
    ],
)
def test_without_version_2_the_plain_memory_figure_is_read(
    monkeypatch, memory_v2, errors, memory_calls
):
    fake = _fake_pynvml(
        _one_card(used=3 * _GIB, reserved=_RESERVED), errors, memory_v2=memory_v2
    )
    _use(monkeypatch, fake)
    reading = gpu_state.read_gpus()
    assert reading.state is GpuReadingState.READ and reading.error is None
    (gpu,) = reading.gpus
    assert gpu.memory_used_bytes == 3 * _GIB + _RESERVED
    assert gpu.memory_total_bytes == 48 * _GIB
    assert [call for call in fake.calls if "MemoryInfo" in call] == memory_calls


def test_another_failure_of_the_version_2_memory_call_is_unreadable(monkeypatch):
    fake = _fake_pynvml(
        _one_card(used=3 * _GIB, reserved=_RESERVED),
        {_MEMORY_V2: (_GPU_IS_LOST, "GPU is lost")},
    )
    _use(monkeypatch, fake)
    assert gpu_state.read_gpus() == GpuReading(
        GpuReadingState.UNREADABLE, error="GPU is lost"
    )
    assert _MEMORY_PLAIN not in fake.calls
    assert fake.calls[-1] == "nvmlShutdown"


def test_a_failure_of_the_plain_memory_call_after_falling_back_is_unreadable(
    monkeypatch,
):
    fake = _fake_pynvml(
        _one_card(used=3 * _GIB, reserved=_RESERVED),
        {
            _MEMORY_V2: (_FUNCTION_NOT_FOUND, "Function Not Found"),
            _MEMORY_PLAIN: (_GPU_IS_LOST, "GPU is lost"),
        },
    )
    _use(monkeypatch, fake)
    assert gpu_state.read_gpus() == GpuReading(
        GpuReadingState.UNREADABLE, error="GPU is lost"
    )
    assert fake.calls[-2:] == [_MEMORY_PLAIN, "nvmlShutdown"]


def test_a_shutdown_that_fails_does_not_lose_the_reading(monkeypatch):
    fake = _fake_pynvml(_one_card(used=0), {"nvmlShutdown": (999, "Unknown Error")})
    _use(monkeypatch, fake)
    reading = gpu_state.read_gpus()
    assert reading.state is GpuReadingState.READ
    assert [gpu.uuid for gpu in reading.gpus] == [_UUID_0]
    assert fake.calls[-1] == "nvmlShutdown"


def test_a_missing_package_is_unreadable_with_its_sentence(monkeypatch):
    """A broken install says nothing about the computer, so it must not read as no GPU."""
    monkeypatch.setitem(sys.modules, "pynvml", None)  # makes `import pynvml` raise
    with pytest.raises(ImportError) as missing:
        import pynvml  # noqa: F401
    assert gpu_state.read_gpus() == GpuReading(
        GpuReadingState.UNREADABLE,
        error=f"nvidia-ml-py is not installed ({missing.value}); reinstall Detail",
    )


# --- the reader that keeps NVML open --------------------------------------------------------- #

#: Hang detector for a thread that should end at once.
_THREAD_S = 60.0

_PER_GPU = [
    "nvmlDeviceGetHandleByIndex",
    "nvmlDeviceGetUUID",
    "nvmlDeviceGetName",
    _MEMORY_V2,
    "nvmlDeviceGetComputeRunningProcesses",
    "nvmlDeviceGetGraphicsRunningProcesses",
]
_ONE_READ = ["nvmlDeviceGetCount", *_PER_GPU]


@pytest.fixture
def reader():
    """A ``GpuReader``, closed when the test is over whatever the test did with it."""
    made = gpu_state.GpuReader()
    yield made
    made.close()


def test_a_reader_opens_nvml_once_over_several_reads_and_closes_it(monkeypatch, reader):
    cards = _one_card(used=3 * _GIB)
    fake = _fake_pynvml(cards)
    _use(monkeypatch, fake)

    first = reader.read()
    cards[0].used = 7 * _GIB  # what the driver says changes between two reads
    second = reader.read()
    third = reader.read()

    assert first.state is GpuReadingState.READ and first.error is None
    assert [gpu.memory_used_bytes for gpu in first.gpus] == [3 * _GIB]
    assert [gpu.memory_used_bytes for gpu in second.gpus] == [7 * _GIB]
    assert third == second
    # Opened by the first read, and still open: no shutdown yet.
    assert fake.calls == ["nvmlInit", *_ONE_READ, *_ONE_READ, *_ONE_READ]

    reader.close()
    assert fake.calls == ["nvmlInit", *_ONE_READ * 3, "nvmlShutdown"]
    reader.close()  # closing twice shuts nothing down twice
    assert fake.calls.count("nvmlShutdown") == 1


def test_a_reader_reads_what_read_gpus_reads(monkeypatch, reader):
    cards = [
        _Card(_UUID_0, _A6000, total=48 * _GIB, used=3 * _GIB),
        _Card(
            _UUID_1,
            _A6000,
            total=48 * _GIB,
            used=9 * _GIB,
            compute=[(700, 8 * _GIB)],
            graphics=[(100, 200_000_000)],
        ),
    ]
    _use(monkeypatch, _fake_pynvml(cards))
    assert reader.read() == gpu_state.read_gpus()
    assert reader.read().state is GpuReadingState.READ


def test_a_reader_that_was_never_read_shuts_nothing_down(monkeypatch):
    _use(monkeypatch, _pynvml_that_must_not_be_asked())
    gpu_state.GpuReader().close()


def test_a_reader_with_no_nvml_library_reads_none_and_owes_no_shutdown(
    monkeypatch, reader
):
    fake = _fake_pynvml([], {"nvmlInit": (12, "NVML Shared Library Not Found")})
    _use(monkeypatch, fake)
    none = GpuReading(
        GpuReadingState.NONE, error="no NVIDIA driver library (NVML) was found"
    )
    assert reader.read() == none
    assert reader.read() == none
    reader.close()
    # Asked again at each read, since a driver can be installed while the reader lives,
    # and never shut down: a shutdown is owed only for an open that worked.
    assert fake.calls == ["nvmlInit", "nvmlInit"]


def test_a_reader_finds_a_driver_that_starts_to_answer(monkeypatch, reader):
    errors = {"nvmlInit": (9, "Driver Not Loaded")}
    fake = _fake_pynvml(_one_card(used=0), errors)
    _use(monkeypatch, fake)
    assert reader.read() == GpuReading(
        GpuReadingState.UNREADABLE, error="Driver Not Loaded"
    )
    assert fake.calls == ["nvmlInit"]

    errors.clear()
    assert reader.read().state is GpuReadingState.READ
    assert reader.read().state is GpuReadingState.READ
    assert fake.calls == ["nvmlInit", "nvmlInit", *_ONE_READ, *_ONE_READ]


@pytest.mark.parametrize("failing", _ONE_READ)
def test_a_read_that_fails_shuts_nvml_down_and_the_next_read_opens_it_again(
    monkeypatch, reader, failing
):
    errors = {failing: (_GPU_IS_LOST, f"{failing}: GPU is lost")}
    fake = _fake_pynvml(_one_card(used=0), errors)
    _use(monkeypatch, fake)
    assert reader.read() == GpuReading(
        GpuReadingState.UNREADABLE, error=f"{failing}: GPU is lost"
    )
    assert fake.calls[0] == "nvmlInit"
    assert fake.calls[-2:] == [failing, "nvmlShutdown"]

    errors.clear()
    fake.calls.clear()
    assert reader.read().state is GpuReadingState.READ
    assert fake.calls == ["nvmlInit", *_ONE_READ]
    reader.close()
    assert fake.calls == ["nvmlInit", *_ONE_READ, "nvmlShutdown"]


def test_a_reader_without_the_package_is_unreadable_with_its_sentence(
    monkeypatch, reader
):
    monkeypatch.setitem(sys.modules, "pynvml", None)  # makes `import pynvml` raise
    with pytest.raises(ImportError) as missing:
        import pynvml  # noqa: F401
    assert reader.read() == GpuReading(
        GpuReadingState.UNREADABLE,
        error=f"nvidia-ml-py is not installed ({missing.value}); reinstall Detail",
    )


def test_a_reader_gives_the_state_files_reading_and_asks_nvml_nothing(
    tmp_path, monkeypatch, reader
):
    _use(monkeypatch, _pynvml_that_must_not_be_asked())
    path = tmp_path / "gpus.json"
    path.write_text(json.dumps({"state": "none", "error": "said so"}), encoding="utf-8")
    monkeypatch.setenv(gpu_state.STATE_FILE_ENV, str(path))
    assert reader.read() == GpuReading(GpuReadingState.NONE, error="said so")
    # Read again on each call, as `read_gpus` reads it.
    path.write_text(json.dumps({"state": "unreadable"}), encoding="utf-8")
    assert reader.read() == GpuReading(GpuReadingState.UNREADABLE)


def test_a_reader_on_a_mac_is_skipped_and_asks_nvml_nothing(monkeypatch, reader):
    monkeypatch.setattr(gpu_state, "_platform", lambda: "darwin")
    monkeypatch.setattr(gpu_state, "_machine", lambda: "arm64")
    _use(monkeypatch, _pynvml_that_must_not_be_asked())
    reading = reader.read()
    assert reading.state is GpuReadingState.SKIPPED
    assert [gpu.uuid for gpu in reading.gpus] == ["mps"]


def test_a_closed_reader_still_reads_and_keeps_nothing_open(monkeypatch, reader):
    fake = _fake_pynvml(_one_card(used=0))
    _use(monkeypatch, fake)
    reader.read()
    reader.close()
    fake.calls.clear()
    assert reader.read().state is GpuReadingState.READ
    assert reader.read().state is GpuReadingState.READ
    # Each as `read_gpus` reads: opened and shut down again.
    assert fake.calls == ["nvmlInit", *_ONE_READ, "nvmlShutdown"] * 2


class _HungRead:
    """A stand-in driver whose device count does not answer until the test lets it, and
    one read of ``reader`` started against it on a thread of its own."""

    def __init__(self, monkeypatch, reader) -> None:
        self.fake = _fake_pynvml(_one_card(used=3 * _GIB))
        self.asked = threading.Event()
        self.times_asked = 0  # reads that are inside the driver, or were
        self._answer = threading.Event()
        count = self.fake.nvmlDeviceGetCount

        def count_when_let():
            self.times_asked += 1
            self.asked.set()
            assert self._answer.wait(_THREAD_S), "the test never let the driver answer"
            return count()

        self.fake.nvmlDeviceGetCount = count_when_let
        _use(monkeypatch, self.fake)
        self.readings: list[GpuReading] = []
        self.thread = threading.Thread(
            target=lambda: self.readings.append(reader.read()), daemon=True
        )
        self.thread.start()
        assert self.asked.wait(_THREAD_S), "the read never reached the driver"

    def let_it_answer(self) -> GpuReading:
        self._answer.set()
        self.thread.join(_THREAD_S)
        assert not self.thread.is_alive(), "the read never returned"
        (reading,) = self.readings
        return reading


def _finishes(call) -> bool:
    """Whether ``call`` returns, asked on a thread of its own so a test of something
    that must not wait fails in place of hanging."""
    thread = threading.Thread(target=call, daemon=True)
    thread.start()
    thread.join(5.0)
    return not thread.is_alive()


def test_a_read_that_does_not_return_does_not_keep_close_waiting(monkeypatch, reader):
    """The scheduler reads on a thread of its own and goes on with its loop. When a read
    hangs in the driver the loop must still be able to end: ``close`` returns at once,
    and NVML is shut down by the read itself, when it returns."""
    hung = _HungRead(monkeypatch, reader)
    try:
        assert hung.thread.is_alive()  # the caller's own thread was never held
        assert _finishes(reader.close), "close waited for the read that hangs"
        # Not shut down under a call that is still inside the driver.
        assert "nvmlShutdown" not in hung.fake.calls
    finally:
        reading = hung.let_it_answer()
    assert reading.state is GpuReadingState.READ
    assert [gpu.memory_used_bytes for gpu in reading.gpus] == [3 * _GIB]
    assert hung.fake.calls == ["nvmlInit", *_ONE_READ, "nvmlShutdown"]


def test_reads_are_one_at_a_time(monkeypatch, reader):
    """NVML is asked by one read at a time: a second read waits its turn behind one that
    has not returned, and reads once that one has."""
    hung = _HungRead(monkeypatch, reader)
    second: list[GpuReading] = []
    waiting = threading.Thread(target=lambda: second.append(reader.read()), daemon=True)
    try:
        waiting.start()
        waiting.join(0.2)
        assert waiting.is_alive() and second == []
        assert hung.times_asked == 1, "a second read asked the driver beside the first"
    finally:
        hung.let_it_answer()
    waiting.join(_THREAD_S)
    assert not waiting.is_alive()
    assert second[0].state is GpuReadingState.READ
    # One open for both, and the second read whole after the first.
    assert hung.fake.calls == ["nvmlInit", *_ONE_READ, *_ONE_READ]


def test_what_a_read_that_takes_too_long_reads_as():
    """What the scheduler shows once a read has not returned for ``GPU_READ_TIMEOUT_S``:
    the GPUs could not be read, which is never "no GPU"."""
    assert gpu_state.GPU_READ_TIMEOUT_S == 10
    assert gpu_state.READ_TOO_LONG == GpuReading(
        GpuReadingState.UNREADABLE, error="reading the GPUs is taking too long"
    )


# --- macOS -------------------------------------------------------------------------------- #


def _a_mac(monkeypatch, machine: str) -> None:
    monkeypatch.setattr(gpu_state, "_platform", lambda: "darwin")
    monkeypatch.setattr(gpu_state, "_machine", lambda: machine)
    _use(monkeypatch, _pynvml_that_must_not_be_asked())


def test_apple_silicon_is_skipped_with_the_one_mps_gpu_and_no_nvml_call(monkeypatch):
    _a_mac(monkeypatch, "arm64")
    assert gpu_state.read_gpus() == GpuReading(
        GpuReadingState.SKIPPED,
        gpus=(
            GpuState(
                index=0,
                uuid="mps",
                name="Apple GPU",
                memory_total_bytes=0,
                memory_used_bytes=0,
                display_memory_bytes=None,
                compute_processes=(),
            ),
        ),
        error=None,
    )


def test_an_intel_mac_is_skipped_with_no_gpu_and_no_nvml_call(monkeypatch):
    _a_mac(monkeypatch, "x86_64")
    assert gpu_state.read_gpus() == GpuReading(GpuReadingState.SKIPPED)


def test_the_stand_in_that_must_not_be_asked_fails_a_reading_that_asks(monkeypatch):
    """The negative case of the two tests above and of the seam's: on a computer that is
    not a Mac and has no state file, the same stand-in stops the reading."""
    _use(monkeypatch, _pynvml_that_must_not_be_asked())
    with pytest.raises(AssertionError, match="NVML was asked: pynvml.nvmlInit"):
        gpu_state.read_gpus()


def test_the_macs_gpu_is_never_in_use_by_others(monkeypatch):
    _a_mac(monkeypatch, "arm64")
    (gpu,) = gpu_state.read_gpus().gpus
    assert not gpu_state.in_use_by_others(gpu, frozenset())
    # It has no total to take a share of, so no used figure makes it in use either.
    busy = dataclasses.replace(gpu, memory_used_bytes=4 * _GIB)
    assert not gpu_state.in_use_by_others(busy, frozenset())


# --- the test seam ------------------------------------------------------------------------ #

_STATE_FILE_OF_THE_DESIGN = """
{"state": "read", "error": null, "gpus": [
  {"index": 0, "uuid": "GPU-8932f937-d72c-4106-c12f-20bd9faed9f6", "name": "NVIDIA RTX A6000",
   "memory_total_bytes": 51527024640, "memory_used_bytes": 1073741824,
   "display_memory_bytes": 268435456,
   "compute_processes": [{"pid": 41237, "used_memory_bytes": 805306368}]}]}
"""


def _state_file(tmp_path, monkeypatch, text: str) -> pathlib.Path:
    """Write ``text`` as the state file and point the variable at it."""
    path = tmp_path / "gpus.json"
    path.write_text(text, encoding="utf-8")
    monkeypatch.setenv(gpu_state.STATE_FILE_ENV, str(path))
    return path


def _refusal(path: pathlib.Path, problem: str) -> str:
    return (
        f"DETAIL_GPU_STATE_FILE names {path}, which {problem}. Fix the file, or unset "
        "DETAIL_GPU_STATE_FILE."
    )


def test_the_variable_is_named_detail_gpu_state_file():
    assert gpu_state.STATE_FILE_ENV == "DETAIL_GPU_STATE_FILE"


def test_the_state_files_reading_is_returned_and_nvml_is_not_asked(
    tmp_path, monkeypatch
):
    _use(monkeypatch, _pynvml_that_must_not_be_asked())
    _state_file(tmp_path, monkeypatch, _STATE_FILE_OF_THE_DESIGN)
    assert gpu_state.read_gpus() == GpuReading(
        GpuReadingState.READ,
        gpus=(
            GpuState(
                index=0,
                uuid="GPU-8932f937-d72c-4106-c12f-20bd9faed9f6",
                name="NVIDIA RTX A6000",
                memory_total_bytes=51527024640,
                memory_used_bytes=1073741824,
                display_memory_bytes=268435456,
                compute_processes=(GpuProcess(41237, 805306368),),
            ),
        ),
        error=None,
    )


def test_the_state_file_is_read_again_on_each_call(tmp_path, monkeypatch):
    _use(monkeypatch, _pynvml_that_must_not_be_asked())
    path = _state_file(tmp_path, monkeypatch, _STATE_FILE_OF_THE_DESIGN)
    assert gpu_state.read_gpus().state is GpuReadingState.READ

    path.write_text(
        json.dumps({"state": "unreadable", "error": "GPU is lost", "gpus": []}),
        encoding="utf-8",
    )
    assert gpu_state.read_gpus() == GpuReading(
        GpuReadingState.UNREADABLE, error="GPU is lost"
    )

    monkeypatch.delenv(gpu_state.STATE_FILE_ENV)
    _use(monkeypatch, _fake_pynvml(_one_card(used=0)))
    assert gpu_state.read_gpus().state is GpuReadingState.READ
    assert [gpu.uuid for gpu in gpu_state.read_gpus().gpus] == [_UUID_0]


def test_a_state_file_may_leave_out_error_and_gpus_as_a_reading_may(
    tmp_path, monkeypatch
):
    _state_file(tmp_path, monkeypatch, json.dumps({"state": "none"}))
    assert gpu_state.read_gpus() == GpuReading(GpuReadingState.NONE)


def test_the_state_file_is_the_reading_on_a_mac_too(tmp_path, monkeypatch):
    _a_mac(monkeypatch, "arm64")
    _state_file(tmp_path, monkeypatch, _STATE_FILE_OF_THE_DESIGN)
    reading = gpu_state.read_gpus()
    assert reading.state is GpuReadingState.READ
    assert [gpu.name for gpu in reading.gpus] == ["NVIDIA RTX A6000"]


def test_an_empty_variable_is_a_variable_that_is_not_set(monkeypatch):
    """Windows cannot hold an empty variable at all, so an empty one names no file on any
    computer: NVML is asked."""
    monkeypatch.setenv(gpu_state.STATE_FILE_ENV, "")
    fake = _fake_pynvml(_one_card(used=0))
    _use(monkeypatch, fake)
    assert gpu_state.read_gpus().state is GpuReadingState.READ
    assert fake.calls[0] == "nvmlInit"


def test_a_missing_state_file_raises_naming_the_variable(tmp_path, monkeypatch):
    _use(monkeypatch, _fake_pynvml(_one_card(used=0)))
    path = tmp_path / "no_such.json"
    monkeypatch.setenv(gpu_state.STATE_FILE_ENV, str(path))
    with pytest.raises(ValueError) as refused:
        gpu_state.read_gpus()
    assert str(refused.value) == _refusal(
        path, f"cannot be read ({os.strerror(errno.ENOENT)})"
    )


def test_a_state_file_that_is_not_json_raises_naming_the_variable(
    tmp_path, monkeypatch
):
    path = _state_file(tmp_path, monkeypatch, "state: read")
    with pytest.raises(json.JSONDecodeError) as not_json:
        json.loads("state: read")
    with pytest.raises(ValueError) as refused:
        gpu_state.read_gpus()
    assert str(refused.value) == _refusal(path, f"is not JSON ({not_json.value})")


def test_a_state_file_that_is_not_utf8_raises_naming_the_variable(
    tmp_path, monkeypatch
):
    path = tmp_path / "gpus.json"
    path.write_bytes(b'{"state": "read", "error": "\xff\xfe"}')
    monkeypatch.setenv(gpu_state.STATE_FILE_ENV, str(path))
    with pytest.raises(ValueError) as refused:
        gpu_state.read_gpus()
    assert str(refused.value) == _refusal(path, "is not UTF-8 text")


def _gpu_entry(**members) -> dict:
    """One GPU of a state file: 10 GiB, nothing used, unless ``members`` says otherwise."""
    return {
        "index": 0,
        "uuid": _UUID_0,
        "name": _A6000,
        "memory_total_bytes": 10 * _GIB,
        "memory_used_bytes": 0,
        "display_memory_bytes": 0,
        "compute_processes": [],
        **members,
    }


def _without(entry: dict, *names: str) -> dict:
    return {name: value for name, value in entry.items() if name not in names}


@pytest.mark.parametrize(
    ("body", "problem"),
    [
        pytest.param([], "the reading is not a mapping", id="a list"),
        pytest.param(
            {"error": None, "gpus": []}, "the reading lacks state", id="no state"
        ),
        pytest.param(
            {"state": "free"},
            "state is 'free', not one of none, unreadable, read, skipped",
            id="a state that is not one",
        ),
        pytest.param(
            {"state": 5}, "state is 5, not text", id="a state that is a number"
        ),
        pytest.param(
            {"state": "none", "error": 3},
            "error is 3, not text or null",
            id="an error that is a number",
        ),
        pytest.param(
            {"state": "read", "gpu": [], "devices": []},
            "the reading has members a GPU reading does not have: devices, gpu",
            id="members a reading does not have",
        ),
        pytest.param(
            {"state": "read", "gpus": {}},
            "gpus is {}, not a list",
            id="gpus not a list",
        ),
        pytest.param(
            {"state": "read", "gpus": [_UUID_0]},
            "gpus[0] is not a mapping",
            id="a GPU that is not a mapping",
        ),
        pytest.param(
            {
                "state": "read",
                "gpus": [_gpu_entry(), _without(_gpu_entry(), "uuid", "name")],
            },
            "gpus[1] lacks uuid, name",
            id="a GPU without its members",
        ),
        pytest.param(
            {"state": "read", "gpus": [_gpu_entry(memory_free_bytes=1)]},
            "gpus[0] has members a GPU reading does not have: memory_free_bytes",
            id="a GPU with another member",
        ),
        pytest.param(
            {"state": "read", "gpus": [_gpu_entry(index="0")]},
            "gpus[0].index is '0', not a whole number",
            id="an index that is text",
        ),
        pytest.param(
            {"state": "read", "gpus": [_gpu_entry(memory_total_bytes=True)]},
            "gpus[0].memory_total_bytes is True, not a whole number",
            id="a total that is true",
        ),
        pytest.param(
            {"state": "read", "gpus": [_gpu_entry(memory_used_bytes=None)]},
            "gpus[0].memory_used_bytes is None, not a whole number",
            id="a used figure that is null",
        ),
        pytest.param(
            {"state": "read", "gpus": [_gpu_entry(display_memory_bytes=1.5)]},
            "gpus[0].display_memory_bytes is 1.5, not a whole number or null",
            id="a display figure that is a fraction",
        ),
        pytest.param(
            {"state": "read", "gpus": [_gpu_entry(uuid=7)]},
            "gpus[0].uuid is 7, not text",
            id="a UUID that is a number",
        ),
        pytest.param(
            {"state": "read", "gpus": [_gpu_entry(compute_processes=None)]},
            "gpus[0].compute_processes is None, not a list",
            id="processes that are null",
        ),
        pytest.param(
            {"state": "read", "gpus": [_gpu_entry(compute_processes=[41237])]},
            "gpus[0].compute_processes[0] is not a mapping",
            id="a process that is a number",
        ),
        pytest.param(
            {
                "state": "read",
                "gpus": [_gpu_entry(compute_processes=[{"pid": 41237}])],
            },
            "gpus[0].compute_processes[0] lacks used_memory_bytes",
            id="a process without its memory member",
        ),
        pytest.param(
            {
                "state": "read",
                "gpus": [
                    _gpu_entry(
                        compute_processes=[
                            {"pid": 1, "used_memory_bytes": None},
                            {"pid": None, "used_memory_bytes": 5},
                        ]
                    )
                ],
            },
            "gpus[0].compute_processes[1].pid is None, not a whole number",
            id="a process without a pid",
        ),
        pytest.param(
            {
                "state": "read",
                "gpus": [
                    _gpu_entry(
                        compute_processes=[
                            {"pid": 1, "used_memory_bytes": 5, "name": "python"}
                        ]
                    )
                ],
            },
            "gpus[0].compute_processes[0] has members a GPU reading does not have: name",
            id="a process with another member",
        ),
    ],
)
def test_a_state_file_of_another_shape_raises_naming_the_variable(
    tmp_path, monkeypatch, body, problem
):
    """A broken test input must not read as a computer with no GPU."""
    _use(monkeypatch, _fake_pynvml(_one_card(used=0)))
    path = _state_file(tmp_path, monkeypatch, json.dumps(body))
    with pytest.raises(ValueError) as refused:
        gpu_state.read_gpus()
    assert str(refused.value) == _refusal(
        path, f"does not hold a GPU reading: {problem}"
    )


# --- the memory rule ---------------------------------------------------------------------- #

_TOTAL = 10 * _GIB
_OWN = 41237
_FOREIGN = 500


def _share(percent: int) -> int:
    return _TOTAL * percent // 100


def _read_one(tmp_path, monkeypatch, **members) -> GpuState:
    """The GPU ``read_gpus`` returns for a one-GPU reading given through the seam."""
    body = {"state": "read", "error": None, "gpus": [_gpu_entry(**members)]}
    _state_file(tmp_path, monkeypatch, json.dumps(body))
    (gpu,) = gpu_state.read_gpus().gpus
    return gpu


def _listed(*processes: tuple[int, int | None]) -> list[dict]:
    return [{"pid": pid, "used_memory_bytes": memory} for pid, memory in processes]


@pytest.mark.parametrize(
    ("members", "own_pids", "in_use"),
    [
        pytest.param(
            {
                "memory_used_bytes": _share(5),
                "compute_processes": _listed((_FOREIGN, _share(5))),
            },
            frozenset({_OWN}),
            False,
            id="a listed foreign process and 5% used: free",
        ),
        pytest.param(
            {"memory_used_bytes": _share(40)},
            frozenset({_OWN}),
            True,
            id="no listed process and 40% used: in use",
        ),
        pytest.param(
            {
                "memory_used_bytes": _share(40),
                "compute_processes": _listed((_OWN, _share(40))),
            },
            frozenset({_OWN}),
            False,
            id="its own process using 40%: free",
        ),
        pytest.param(
            {
                "memory_used_bytes": _share(40),
                "compute_processes": _listed((_OWN, _share(40))),
            },
            frozenset(),
            True,
            id="the same process when it is not the caller's: in use",
        ),
        pytest.param(
            {
                "memory_used_bytes": _share(60),
                "compute_processes": _listed(
                    (_OWN, _share(40)), (_FOREIGN, _share(20))
                ),
            },
            frozenset({_OWN}),
            True,
            id="its own 40% beside a foreign 20%: in use",
        ),
        pytest.param(
            {"memory_used_bytes": _share(30), "display_memory_bytes": _share(30)},
            frozenset(),
            False,
            id="a desktop using 30% for its display alone: free",
        ),
        pytest.param(
            {
                "memory_used_bytes": _share(40),
                "display_memory_bytes": None,
                "compute_processes": _listed((_OWN, None)),
            },
            frozenset({_OWN}),
            True,
            id="Windows, no figure for its own process: in use",
        ),
        pytest.param(
            {"memory_used_bytes": _share(30), "display_memory_bytes": None},
            frozenset(),
            True,
            id="Windows, no figure for the display: in use",
        ),
    ],
)
def test_a_gpu_is_in_use_when_others_hold_more_than_the_fraction(
    tmp_path, monkeypatch, members, own_pids, in_use
):
    gpu = _read_one(tmp_path, monkeypatch, **members)
    assert gpu_state.in_use_by_others(gpu, own_pids) is in_use


_MIB = 1024**2


@pytest.mark.parametrize(
    "total_mib, used_mib, figure, in_use",
    [
        pytest.param(8192, 1004, None, False, id="idle Windows desktop, 8 GB: free"),
        pytest.param(6144, 1004, None, False, id="idle Windows desktop, 6 GB: free"),
        pytest.param(8192, 2048, None, False, id="Windows, exactly 2 GiB of 8: free"),
        pytest.param(8192, 2049, None, True, id="Windows, over 2 GiB of 8: in use"),
        pytest.param(8192, 3072, None, True, id="Windows, 3 GiB of 8: in use"),
        # A tenth is the larger from 20 GB up, and stays the limit there.
        pytest.param(49152, 4096, None, False, id="Windows, 4 GiB of 48: free"),
        pytest.param(49152, 5120, None, True, id="Windows, 5 GiB of 48: in use"),
        pytest.param(8192, 1004, 1004, True, id="a figure for the program: in use"),
    ],
)
def test_a_desktop_with_no_figures_does_not_keep_a_small_gpu_in_use(
    tmp_path, monkeypatch, total_mib, used_mib, figure, in_use
):
    """As read on a Windows computer: every desktop program is in the compute list, none
    with a figure, and the display's own share reads 0. The idle desktop used 1004 MiB,
    more than a tenth of a GPU of 8 GB, and no queued run would ever have started there.
    """
    gpu = _read_one(
        tmp_path,
        monkeypatch,
        memory_total_bytes=total_mib * _MIB,
        memory_used_bytes=used_mib * _MIB,
        display_memory_bytes=0,
        compute_processes=_listed(
            *(
                (_FOREIGN + n, figure and figure * _MIB)
                for n in range(1 if figure else 29)
            )
        ),
    )
    assert gpu_state.in_use_by_others(gpu, frozenset()) is in_use


def test_exactly_the_busy_fraction_is_free_and_one_byte_more_is_in_use(
    tmp_path, monkeypatch
):
    assert gpu_state.GPU_BUSY_FRACTION == 0.10
    boundary = _TOTAL // 10
    assert gpu_state.GPU_BUSY_FRACTION * _TOTAL == boundary  # exact for this total

    at = _read_one(tmp_path, monkeypatch, memory_used_bytes=boundary)
    assert gpu_state.in_use_by_others(at, frozenset()) is False
    above = _read_one(tmp_path, monkeypatch, memory_used_bytes=boundary + 1)
    assert gpu_state.in_use_by_others(above, frozenset()) is True

    # The boundary is on what is left after Detail's own and the desktop's are taken off.
    shared = {
        "display_memory_bytes": _share(30),
        "compute_processes": _listed((_OWN, _share(40))),
    }
    at = _read_one(
        tmp_path, monkeypatch, memory_used_bytes=_share(70) + boundary, **shared
    )
    assert gpu_state.in_use_by_others(at, frozenset({_OWN})) is False
    above = _read_one(
        tmp_path, monkeypatch, memory_used_bytes=_share(70) + boundary + 1, **shared
    )
    assert gpu_state.in_use_by_others(above, frozenset({_OWN})) is True


# --- what the module may import ----------------------------------------------------------- #


def _imports_it_may_not_have(source: str) -> set[str]:
    """The imports in ``source`` that ``gpu_state`` may not have: torch anywhere, anything
    of ``detail`` but ``core/atomic`` anywhere, and ``pynvml`` at module level (an optional
    backend is imported where it is used)."""
    tree = ast.parse(source)

    def named(nodes) -> set[str]:
        names: set[str] = set()
        for node in nodes:
            if isinstance(node, ast.Import):
                names |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                names |= {f"{node.module}.{alias.name}" for alias in node.names}
        return names

    anywhere = named(ast.walk(tree))
    refused = {name for name in anywhere if name.split(".")[0] == "torch"}
    refused |= {
        name
        for name in anywhere
        if name.split(".")[0] == "detail" and name != "detail.core.atomic"
    }
    refused |= {name for name in named(tree.body) if name.split(".")[0] == "pynvml"}
    return refused


def test_the_import_scan_would_catch_torch_another_detail_module_and_an_early_pynvml():
    source = (
        "import pynvml\n"
        "from detail.core import atomic\n"
        "from detail.core import hostinfo\n"
        "import detail.storage.records\n"
        "def read():\n"
        "    import torch\n"
        "    from torch import cuda\n"
        "    import pynvml\n"
    )
    assert _imports_it_may_not_have(source) == {
        "pynvml",
        "detail.core.hostinfo",
        "detail.storage.records",
        "torch",
        "torch.cuda",
    }


def test_gpu_state_imports_atomic_alone_from_detail_and_never_torch():
    source = pathlib.Path(gpu_state.__file__).read_text(encoding="utf-8-sig")
    assert "import pynvml" in source  # the scan is reading the module that asks NVML
    assert _imports_it_may_not_have(source) == set()
