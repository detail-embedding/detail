"""The computer's GPUs: the one reader, and the one rule for "in use by something else".

**One reader** (``DESIGN_PLAN.md`` §6 *The job queue*). :func:`read_gpus` is the only place
Detail asks which GPUs this computer has, what each is called and how much of its memory is
used. Every GPU number Detail shows, stores or checks is :attr:`GpuState.index` of its
reading: the number ``nvidia-smi`` shows. PyTorch numbers the same GPUs its own way (the
fastest first, unless ``CUDA_DEVICE_ORDER`` says otherwise) and only for the GPUs
``CUDA_VISIBLE_DEVICES`` lets a process see, so a number taken from PyTorch means different
GPUs in different processes. The reading means the same GPU in every process on the
computer.

It asks NVML, NVIDIA's management library and the interface ``nvidia-smi`` is built on,
through NVIDIA's Python bindings (``nvidia-ml-py``, imported as ``pynvml``), the way
``core/hostinfo.py::nvidia_driver`` reads the driver. This module never imports torch, and
imports nothing from ``detail`` but ``core/atomic``.

**Four states, kept apart.** A computer with no NVIDIA driver (``NONE``), a driver that would
not answer (``UNREADABLE``, with NVML's own message) and a Mac, where nothing is asked
(``SKIPPED``), are three different answers. A reader that gives one empty answer for all of
them reports a working GPU that could not be read as no GPU at all.

**One rule.** :func:`in_use_by_others` says whether something that is not Detail and not the
desktop uses more than :data:`GPU_BUSY_FRACTION` of a GPU's memory. It works from memory
alone: which programs the driver lists is not part of the rule. Two limits it does not try
to close:

- On Windows, in the driver mode a desktop uses (WDDM), NVML gives no memory figure per
  process, so nothing can be subtracted: the desktop's own use, and a Detail process that
  holds a model, count like any other program. So that an idle desktop does not keep a
  small GPU in use for ever, less than :data:`UNTOLD_MEMORY_BYTES` never counts there.
- A program that has just started and has not filled its memory yet reads as free for a
  moment.

A driver that does not give one of its two process lists (it has no such function, does not
support it for that GPU, or does not allow it) still gives a reading: there are then no
figures from that list, and nothing is subtracted for it.

A partitioned GPU (MIG) is read as one GPU. Partitions are not handled.

**Reading often.** :func:`read_gpus` opens NVML, reads and closes it, which is right for
a process that asks now and then. The job queue's scheduler asks every few seconds for as
long as it lives, so it keeps one :class:`GpuReader`, which keeps NVML open between reads.
A read can hang (a driver that is being replaced, a GPU that fell off the bus), so the
scheduler reads on a thread of its own and never inside its loop; the reader is built for
that: its reads are one at a time, and :meth:`GpuReader.close` never waits for one.

**The test seam.** When the variable ``DETAIL_GPU_STATE_FILE`` is set, :func:`read_gpus`
and :meth:`GpuReader.read` return the reading in the JSON file it names and ask NVML
nothing, so a test gives the same result on a computer with GPUs and on one with none. The file has :class:`GpuReading`'s
shape. It is a test's input, never a stored record and never written by Detail, so it has no
format number. A file that is missing or of another shape raises: a broken test input must
not read as a computer with no GPU.
"""

from __future__ import annotations

import enum
import inspect
import json
import os
import platform
import sys
import threading
from contextlib import suppress
from dataclasses import dataclass

from detail.core import atomic

#: A GPU is in use by something else when more than this share of its memory is used by
#: something that is not Detail's and not the desktop's.
GPU_BUSY_FRACTION = 0.10

#: What the others may use at the least where the driver lists programs and gives no figure
#: for them (Windows), so that the desktop's memory cannot be told apart and taken off: an
#: idle desktop used 1004 MiB, more than a tenth of a GPU of 8 GB.
UNTOLD_MEMORY_BYTES = 2 * 1024**3

#: The variable that names a JSON file to read in place of asking NVML (the test seam).
STATE_FILE_ENV = "DETAIL_GPU_STATE_FILE"

#: How long a process that reads the GPUs off its main loop (the job queue's scheduler)
#: waits for one read before it takes the GPUs as unreadable: :data:`READ_TOO_LONG`.
GPU_READ_TIMEOUT_S = 10

#: Why a reading is ``NONE``: what a surface says where it lists no GPU for that reason.
NO_DRIVER_LIBRARY = "no NVIDIA driver library (NVML) was found"


class GpuReadingState(enum.Enum):
    """What a reading of the computer's GPUs came to."""

    NONE = "none"  # no NVIDIA driver library: every Mac and AMD/Intel machine
    UNREADABLE = "unreadable"  # the library loaded but a call failed (error says which)
    READ = "read"
    SKIPPED = "skipped"  # macOS: nothing is asked of the driver


@dataclass(frozen=True)
class GpuProcess:
    """One program the driver lists as computing on a GPU."""

    pid: int
    used_memory_bytes: int | None  # None where the driver gives no figure


@dataclass(frozen=True)
class GpuState:
    """One GPU, as the driver describes it at the moment of the reading."""

    index: int  # the number nvidia-smi shows
    uuid: str  # "GPU-…", as nvidia-smi -L prints it
    name: str
    memory_total_bytes: int
    # The memory programs use, as nvidia-smi shows it. With a driver or an nvidia-ml-py
    # that has no version 2 of NVML's memory figures, it also counts the memory the driver
    # keeps for itself: a few hundred MiB on an idle GPU.
    memory_used_bytes: int
    # Memory of the processes the driver lists as graphics and not as compute (the
    # desktop); None where it gives no figure.
    display_memory_bytes: int | None
    compute_processes: tuple[GpuProcess, ...]


@dataclass(frozen=True)
class GpuReading:
    """One reading of the computer's GPUs: ``gpus`` is filled only for ``READ`` and, on
    Apple silicon, ``SKIPPED``; ``error`` says why a reading is ``NONE`` or ``UNREADABLE``.
    """

    state: GpuReadingState
    gpus: tuple[GpuState, ...] = ()
    error: str | None = None


#: The reading of a process whose read has not returned after :data:`GPU_READ_TIMEOUT_S`,
#: until one returns. The GPUs are there and could not be read: never "no GPU".
READ_TOO_LONG = GpuReading(
    GpuReadingState.UNREADABLE, error="reading the GPUs is taking too long"
)


def _platform() -> str:
    """``sys.platform``, read through a name of this module's own so a test can set it."""
    return sys.platform


def _machine() -> str:
    """``platform.machine()``, read through a name of this module's own so a test can set
    it. Asked only on macOS."""
    return platform.machine()


def read_gpus() -> GpuReading:
    """This computer's GPUs, numbered as ``nvidia-smi`` numbers them.

    With ``DETAIL_GPU_STATE_FILE`` set, the reading in the file it names; the variable is
    read on every call. On macOS nothing is asked of a driver: the reading is ``SKIPPED``,
    with the one ``mps`` GPU on Apple silicon and none on an Intel Mac. Everywhere else NVML
    is asked.

    Returns:
        The reading. A computer whose GPUs could not be read gives ``UNREADABLE`` with the
        driver's message in ``error``, never ``NONE``.

    Raises:
        ValueError: ``DETAIL_GPU_STATE_FILE`` names a file that is missing or does not hold
            a reading.
    """
    state_file = os.environ.get(STATE_FILE_ENV)
    if state_file:
        return _read_state_file(state_file)
    if _platform() == "darwin":
        return _mac_reading()
    return _read_nvml()


def reading_without_asking() -> GpuReading | None:
    """The reading where taking it asks no driver and reads no file, else ``None``.

    That is a Mac's (``SKIPPED``) while ``DETAIL_GPU_STATE_FILE`` is not set. It lets a
    surface that must not wait on its own thread (a widget being built) know at once that
    nothing here has a GPU number, where everywhere else it takes :func:`read_gpus` off
    that thread.
    """
    if os.environ.get(STATE_FILE_ENV) or _platform() != "darwin":
        return None
    return _mac_reading()


def in_use_by_others(gpu: GpuState, own_pids: frozenset[int]) -> bool:
    """Whether something that is not Detail's and not the desktop's uses more than
    :data:`GPU_BUSY_FRACTION` of ``gpu``'s memory.

    From the memory in use, the figure of every compute process whose pid is in ``own_pids``
    is subtracted, and the desktop's memory, each only where the driver gave a figure. Where
    it lists a program without one, the desktop's memory is somewhere in what is left, and
    a small GPU is in use only above :data:`UNTOLD_MEMORY_BYTES`. A GPU with no memory total
    (the Mac's) is never in use by others.

    Args:
        gpu: One GPU of a reading.
        own_pids: The processes whose memory is the caller's own. The caller says which: an
            interactive tool passes its own pid and its children's.
    """
    if gpu.memory_total_bytes == 0:
        return False
    others = gpu.memory_used_bytes
    for process in gpu.compute_processes:
        if process.pid in own_pids and process.used_memory_bytes is not None:
            others -= process.used_memory_bytes
    if gpu.display_memory_bytes is not None:
        others -= gpu.display_memory_bytes
    allowed = GPU_BUSY_FRACTION * gpu.memory_total_bytes
    if any(process.used_memory_bytes is None for process in gpu.compute_processes):
        allowed = max(allowed, UNTOLD_MEMORY_BYTES)
    return others > allowed


def _mac_reading() -> GpuReading:
    """A Mac's reading: the one ``mps`` GPU on Apple silicon, none on an Intel Mac."""
    if _machine() != "arm64":
        return GpuReading(GpuReadingState.SKIPPED)
    apple_gpu = GpuState(
        index=0,
        uuid="mps",
        name="Apple GPU",
        memory_total_bytes=0,
        memory_used_bytes=0,
        display_memory_bytes=None,
        compute_processes=(),
    )
    return GpuReading(GpuReadingState.SKIPPED, gpus=(apple_gpu,))


class GpuReader:
    """A reader that keeps NVML open between reads, for a process that reads often.

    :meth:`read` gives what :func:`read_gpus` gives. The difference is NVML: opened by
    the first read that needs it, kept open, and shut down by :meth:`close`. A read that
    fails after NVML was opened shuts it down, and the next read opens it again, so a
    driver that was replaced is found again.

    **Made to be read from a thread of its own.** A read can hang inside the driver, and
    the process that keeps a reader must go on meanwhile:

    - reads are one at a time: a second caller waits for the first;
    - :meth:`close` never waits for a read. When one is running, NVML is shut down by
      that read as it returns, if it ever does;
    - nothing here is held while NVML is asked but the reads' own turn.

    What the process shows while a read has not returned is its own to decide: the
    scheduler shows :data:`READ_TOO_LONG` after :data:`GPU_READ_TIMEOUT_S`.
    """

    def __init__(self) -> None:
        self._turn = threading.Lock()  # one read at a time; held while NVML is asked
        self._state = threading.Lock()  # the three members below; never held for long
        self._pynvml = None  # the module, while NVML is open
        self._reading = False
        self._closed = False

    def read(self) -> GpuReading:
        """This computer's GPUs, as :func:`read_gpus` reads them, NVML staying open.

        After :meth:`close` it still reads, each time as :func:`read_gpus` does: NVML is
        opened and shut down again, and nothing is kept.

        Raises:
            ValueError: ``DETAIL_GPU_STATE_FILE`` names a file that is missing or does
                not hold a reading.
        """
        state_file = os.environ.get(STATE_FILE_ENV)
        if state_file:
            return _read_state_file(state_file)
        if _platform() == "darwin":
            return _mac_reading()
        with self._turn:
            with self._state:
                closed = self._closed
                self._reading = not closed
            if closed:
                return _read_nvml()
            try:
                return self._read_open()
            finally:
                with self._state:
                    self._reading = False
                    closed = self._closed
                if closed:
                    self._shut()

    def close(self) -> None:
        """Shut NVML down, if this reader has it open. It returns at once: while a read
        is running, that read shuts NVML down as it returns. Closing twice is fine."""
        with self._state:
            self._closed = True
            if self._reading:
                return
        self._shut()

    def _read_open(self) -> GpuReading:
        """One read with NVML kept open; opens it first when it is not."""
        with self._state:
            pynvml = self._pynvml
        if pynvml is None:
            pynvml, refused = _open_nvml()
            if pynvml is None:
                return refused
            with self._state:
                self._pynvml = pynvml
        reading = None
        try:
            reading = _read_devices(pynvml)
        finally:
            if reading is None or reading.state is not GpuReadingState.READ:
                self._shut()  # open again at the next read
        return reading

    def _shut(self) -> None:
        with self._state:
            pynvml, self._pynvml = self._pynvml, None
        if pynvml is not None:
            _shut_nvml(pynvml)


def _read_nvml() -> GpuReading:
    """The reading NVML gives: opened, read and shut down."""
    pynvml, refused = _open_nvml()
    if pynvml is None:
        return refused
    try:
        return _read_devices(pynvml)
    finally:
        _shut_nvml(pynvml)


def _open_nvml() -> tuple:
    """Open NVML: ``(pynvml, None)``, or ``(None, reading)`` with the reading that says
    why it could not be opened. ``pynvml`` is imported inside: it is a core dependency,
    but a missing one says nothing about the computer, so it reads as unreadable, never as
    no driver. A shutdown is owed only for an open that worked."""
    try:
        import pynvml
    except ImportError as exc:
        return None, GpuReading(
            GpuReadingState.UNREADABLE,
            error=f"nvidia-ml-py is not installed ({exc}); reinstall Detail",
        )
    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError as exc:
        if exc.value == pynvml.NVML_ERROR_LIBRARY_NOT_FOUND:
            return None, GpuReading(GpuReadingState.NONE, error=NO_DRIVER_LIBRARY)
        return None, GpuReading(GpuReadingState.UNREADABLE, error=str(exc))
    return pynvml, None


def _read_devices(pynvml) -> GpuReading:
    """Every GPU of an open NVML; a call that fails gives ``UNREADABLE`` with NVML's
    message."""
    try:
        gpus = tuple(
            _read_gpu(pynvml, index) for index in range(pynvml.nvmlDeviceGetCount())
        )
    except pynvml.NVMLError as exc:
        return GpuReading(GpuReadingState.UNREADABLE, error=str(exc))
    return GpuReading(GpuReadingState.READ, gpus=gpus)


def _shut_nvml(pynvml) -> None:
    """Shut an open NVML down. A shutdown that fails loses nothing that was read."""
    with suppress(pynvml.NVMLError):
        pynvml.nvmlShutdown()


def _read_gpu(pynvml, index: int) -> GpuState:
    """GPU ``index`` as NVML describes it; an ``NVMLError`` of any call is the caller's,
    but for a process list the driver does not give (:func:`_process_list`)."""
    handle = pynvml.nvmlDeviceGetHandleByIndex(index)
    uuid = pynvml.nvmlDeviceGetUUID(handle)
    name = pynvml.nvmlDeviceGetName(handle)
    memory = _read_memory(pynvml, handle)
    compute = _process_list(pynvml, pynvml.nvmlDeviceGetComputeRunningProcesses, handle)
    graphics = _process_list(
        pynvml, pynvml.nvmlDeviceGetGraphicsRunningProcesses, handle
    )
    compute_pids = {process.pid for process in compute or ()}
    return GpuState(
        index=index,
        uuid=str(uuid),
        name=str(name),
        memory_total_bytes=int(memory.total),
        memory_used_bytes=int(memory.used),
        # No graphics list: no figure for the display, so nothing is subtracted for it.
        display_memory_bytes=(
            None
            if graphics is None
            else _display_memory(
                [process for process in graphics if process.pid not in compute_pids]
            )
        ),
        # No compute list: no process is listed, so nothing is subtracted for one.
        compute_processes=tuple(
            GpuProcess(int(process.pid), _figure(process.usedGpuMemory))
            for process in compute or ()
        ),
    )


def _process_list(pynvml, call, handle) -> list | None:
    """One of NVML's two process lists for a GPU, each read in its own guarded call;
    ``None`` when the driver does not give that list.

    The lists feed only the subtraction of :func:`in_use_by_others`, so a list the driver
    does not give must not make the whole reading unreadable: every ``--device N`` would
    be refused and ``detail doctor`` would list no GPU, for a computer whose GPUs were
    read. The reading goes on with no figures from that list, as on Windows in WDDM mode.
    Any other failure is the caller's, as for every call.
    """
    try:
        return list(call(handle))
    except pynvml.NVMLError as exc:
        # What a driver answers for a list it does not give: its library lacks the
        # function this nvidia-ml-py calls, the GPU's mode does not support it (a Windows
        # GPU in TCC mode, the parent of a partitioned GPU), or this user may not ask.
        if exc.value not in (
            pynvml.NVML_ERROR_FUNCTION_NOT_FOUND,
            pynvml.NVML_ERROR_NOT_SUPPORTED,
            pynvml.NVML_ERROR_NO_PERMISSION,
        ):
            raise
        return None


def _read_memory(pynvml, handle):
    """NVML's memory figures for a GPU: version 2 of them wherever there is one.

    Version 2 gives ``used`` without the memory the driver keeps for itself, which is the
    figure ``nvidia-smi`` shows and the one the "in use" rule is about. The plain call
    counts that memory as used (about 444 MiB on an idle 11 GB card, where ``nvidia-smi``
    shows 1 MiB). It is asked only when version 2 is not there: this ``nvidia-ml-py`` has
    none, or the driver answers that it has no such function or does not support it. Any
    other failure of the version 2 call is the caller's, as for every call.
    """
    if _has_memory_v2(pynvml):
        try:
            return pynvml.nvmlDeviceGetMemoryInfo(handle, version=pynvml.nvmlMemory_v2)
        except pynvml.NVMLError as exc:
            if exc.value not in (
                pynvml.NVML_ERROR_FUNCTION_NOT_FOUND,
                pynvml.NVML_ERROR_NOT_SUPPORTED,
            ):
                raise
    return pynvml.nvmlDeviceGetMemoryInfo(handle)


def _has_memory_v2(pynvml) -> bool:
    """Whether this ``nvidia-ml-py`` can ask for version 2 of the memory figures: it has
    the version's constant, and its call takes a ``version`` (both from 11.510 on)."""
    if not hasattr(pynvml, "nvmlMemory_v2"):
        return False
    return "version" in inspect.signature(pynvml.nvmlDeviceGetMemoryInfo).parameters


def _figure(used_gpu_memory) -> int | None:
    """NVML's memory figure for a process; ``pynvml`` gives ``None`` where there is none."""
    return None if used_gpu_memory is None else int(used_gpu_memory)


def _display_memory(display_processes: list) -> int | None:
    """The memory of the processes listed as graphics and not as compute: their sum, 0 when
    there is no such process, ``None`` when the driver gives no figure for one of them.
    """
    figures = [_figure(process.usedGpuMemory) for process in display_processes]
    if None in figures:
        return None
    return sum(figures)


# --- the test seam ---------------------------------------------------------------------- #

_WHOLE_NUMBER = (int,)
_WHOLE_NUMBER_OR_NULL = (int, type(None))
_TEXT = (str,)
_TEXT_OR_NULL = (str, type(None))
_LIST = (list,)

_TYPE_WORDS = {
    _WHOLE_NUMBER: "a whole number",
    _WHOLE_NUMBER_OR_NULL: "a whole number or null",
    _TEXT: "text",
    _TEXT_OR_NULL: "text or null",
    _LIST: "a list",
}

#: What a message calls the file's top level; a member of it is named without a prefix.
_READING = "the reading"

_READING_MEMBERS = {"state": _TEXT, "error": _TEXT_OR_NULL, "gpus": _LIST}
_GPU_MEMBERS = {
    "index": _WHOLE_NUMBER,
    "uuid": _TEXT,
    "name": _TEXT,
    "memory_total_bytes": _WHOLE_NUMBER,
    "memory_used_bytes": _WHOLE_NUMBER,
    "display_memory_bytes": _WHOLE_NUMBER_OR_NULL,
    "compute_processes": _LIST,
}
_PROCESS_MEMBERS = {"pid": _WHOLE_NUMBER, "used_memory_bytes": _WHOLE_NUMBER_OR_NULL}


def _read_state_file(path: str) -> GpuReading:
    """The reading in the JSON file ``path`` names.

    Raises:
        ValueError: the file is missing, is not JSON, or is not of GpuReading's shape. The
            message names the variable and the file, and says what is wrong.
    """
    try:
        return _reading(json.loads(atomic.read_text(path)))
    except OSError as exc:
        raise _refusal(path, f"cannot be read ({exc.strerror or exc})") from exc
    except UnicodeDecodeError as exc:
        raise _refusal(path, "is not UTF-8 text") from exc
    except json.JSONDecodeError as exc:
        raise _refusal(path, f"is not JSON ({exc})") from exc
    except ValueError as exc:
        raise _refusal(path, f"does not hold a GPU reading: {exc}") from exc


def _refusal(path: str, problem: str) -> ValueError:
    return ValueError(
        f"{STATE_FILE_ENV} names {path}, which {problem}. Fix the file, or unset "
        f"{STATE_FILE_ENV}."
    )


def _reading(body: object) -> GpuReading:
    """The reading a state file's parsed ``body`` holds. ``error`` and ``gpus`` may be left
    out, as in :class:`GpuReading` itself.

    Raises:
        ValueError: ``body`` is not of GpuReading's shape; the message says where.
    """
    members = _members(body, _READING, _READING_MEMBERS, optional=("error", "gpus"))
    states = [state.value for state in GpuReadingState]
    if members["state"] not in states:
        raise ValueError(
            f"state is {members['state']!r}, not one of {', '.join(states)}"
        )
    return GpuReading(
        state=GpuReadingState(members["state"]),
        gpus=tuple(
            _gpu(gpu, f"gpus[{position}]")
            for position, gpu in enumerate(members.get("gpus", []))
        ),
        error=members.get("error"),
    )


def _gpu(body: object, where: str) -> GpuState:
    members = _members(body, where, _GPU_MEMBERS)
    processes = tuple(
        GpuProcess(
            **_members(
                process, f"{where}.compute_processes[{position}]", _PROCESS_MEMBERS
            )
        )
        for position, process in enumerate(members["compute_processes"])
    )
    return GpuState(**{**members, "compute_processes": processes})


def _members(
    body: object,
    where: str,
    shape: dict[str, tuple[type, ...]],
    optional: tuple[str, ...] = (),
) -> dict:
    """``body``, checked to be a mapping with ``shape``'s members and their types.

    Raises:
        ValueError: it is not a mapping, lacks a member, has one the shape does not have, or
            holds a value of another type.
    """
    if not isinstance(body, dict):
        raise ValueError(f"{where} is not a mapping")
    missing = [name for name in shape if name not in body and name not in optional]
    if missing:
        raise ValueError(f"{where} lacks {', '.join(missing)}")
    unknown = sorted(name for name in body if name not in shape)
    if unknown:
        raise ValueError(
            f"{where} has members a GPU reading does not have: {', '.join(unknown)}"
        )
    prefix = "" if where == _READING else f"{where}."
    for name, value in body.items():
        # A bool is an int to Python, and a reading has no true or false in it.
        if isinstance(value, bool) or not isinstance(value, shape[name]):
            raise ValueError(
                f"{prefix}{name} is {value!r}, not {_TYPE_WORDS[shape[name]]}"
            )
    return body
