"""The GPUs a process was given, and the devices it uses for them.

**How a process gets its GPUs** (``DESIGN_PLAN.md`` §6 *The job queue*). A process the queue
starts gets its GPUs in its environment, the way a cluster's scheduler gives them, in two
variables:

- ``CUDA_VISIBLE_DEVICES``: the given GPUs' UUIDs, comma-separated, in the order given. CUDA
  takes UUIDs as ``nvidia-smi -L`` prints them, and a UUID cannot be misread under
  ``CUDA_DEVICE_ORDER``.
- ``DETAIL_GPUS``: the same GPUs as ``nvidia-smi``'s numbers, comma-separated. It marks a
  process that was given GPUs, so a ``CUDA_VISIBLE_DEVICES`` a user set for their own reasons
  is never taken for one.

**This module is the one place that builds those two variables and the one place that reads
them.** Nothing else in ``detail/`` assigns ``CUDA_VISIBLE_DEVICES``
(``tests/core/test_gpu_numbering.py``).

**Two numberings, kept apart.** A GPU number a person sees, types or finds in a record is the
one ``nvidia-smi`` shows (``core/gpu_state.py``). The numbers here that are called *devices*
are a process's own CUDA device numbers (PyTorch's): used only inside the process, never
shown and never stored. :func:`devices_for` turns a job's compute target into them, and
``utils.resolve_device`` joins them into the string a model loads on. Only a number a
person named is converted (by UUID, ``utils.cuda_ordinals``). A run that names no GPU uses
the process's own device 0, the first GPU it can see, so a ``CUDA_VISIBLE_DEVICES`` the
user set keeps working.

**Who gives a process its GPUs.** The queue's scheduler calls :func:`grant_env` for a
single job's worker, and a run's coordinator (``LocalExecutor.start``) for each recording's
worker; both set ``DETAIL_QUEUE_ENTRY`` in what they start. Both build the grant from
what the piece holds in the queue's file since it was given (``queue_store.granted_gpus``),
never from a reading taken when the worker is started: that reading may have failed, and
a grant with no GPU is no "no GPU" to the worker. It takes the nothing-given branches
below: every GPU its run names, though it was given one of them, or a refusal for any
free GPU. A process the queue did not start (the app running a tool, a
script that calls a runner) takes the nothing-given branch of each function here.

**Which GPUs a step may be given** is worked out when its run is added to the queue, by
:func:`allowed_gpus`, from the run's compute choice. A ``CUDA_VISIBLE_DEVICES`` the user
set limits it (:func:`user_visible_gpus`): a user who hides a GPU from programs means
Detail's runs too, and the scheduler reads every GPU the driver lists.

**A process the queue did not start picks among the GPUs it can use.** Asked for any free
GPU, it picks one itself (:func:`devices_for`), and the computer's reading lists every
GPU, also one the user hid from this process. So the pick is made among the GPUs
:func:`user_visible_gpus` gives. Where those cannot be worked out, or the variable names
none, the process uses its own device 0, the first GPU it can see: a launch is refused
there, since it can say what to set, and an interactive tool keeps working as it did
before any free GPU was the default.

**An interactive tool that runs out of GPU memory says so by the number a person
reads.** Such a tool runs beside queued work, so the GPU it ran out on may be one a
queued run is using, and the message has to name that run (§6 *Interactive tools, and
running out of GPU memory*). :class:`GpuMemoryGuard` is the one place the GPU library's
out-of-memory error is told, by its type, and turned into ``GpuMemoryError`` with the
number ``nvidia-smi`` shows for the device the tool's model was on.
:func:`pick_free_gpu_among` is the free GPU among some, for the tool to run on in its
place.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import os
import sys
from types import TracebackType

from detail.core import gpu_state
from detail.core import utils
from detail.core.dataclasses import ComputeTarget
from detail.core.errors import GpuMemoryError

#: The variable a process the queue started has set. Such a process is given its GPUs and
#: never picks one for itself.
QUEUE_ENTRY_ENV = "DETAIL_QUEUE_ENTRY"

_VISIBLE_ENV = "CUDA_VISIBLE_DEVICES"
_GIVEN_ENV = "DETAIL_GPUS"

#: The UUID ``gpu_state`` gives a Mac's one GPU. It is not a CUDA device, so it is never
#: put in either variable.
_MPS_UUID = "mps"

#: This process's own CUDA device 0: the first GPU it can see. What a run that names no GPU
#: uses, with no conversion from ``nvidia-smi``'s numbers.
_OWN_FIRST_DEVICE = 0

_GIVEN_NONE = (
    "this job asks for any free GPU but was given none; it must be started through the "
    "queue"
)

#: What a step's ``allowed_gpus`` says for any free GPU, and for work on a Mac's GPU.
ANY_GPU = "any"
_MPS_ALLOWED = [_MPS_UUID]
#: The GPU a run that names none is given under the queue: the meaning of every record
#: written before the queue.
_UNNAMED_GPU = 0
#: A Mac's one GPU, as a worker records it.
_MPS_GPU = {"index": 0, "uuid": _MPS_UUID, "name": "Apple GPU"}

#: CUDA numbers its devices as ``nvidia-smi`` does only under this order.
_DEVICE_ORDER_ENV = "CUDA_DEVICE_ORDER"
_BUS_ORDER = "PCI_BUS_ID"
_UUID_PREFIX = "gpu-"
#: How an entry that names a MIG device starts: a slice of a GPU, which CUDA takes and
#: the queue, which hands out whole GPUs, cannot give.
_MIG_PREFIX = "mig-"

_HIDDEN = (
    "GPU {number} is hidden from Detail by " + _VISIBLE_ENV + " ({value}). Choose one "
    "of GPU {visible}, or start Detail without that variable."
)
_ALL_HIDDEN = (
    _VISIBLE_ENV + " ({value}) hides every GPU of this computer from Detail. Start "
    "Detail without that variable, or choose the CPU."
)
_MIG_DEVICE = (
    _VISIBLE_ENV + " ({value}) names a MIG device, which Detail's queue cannot hand "
    "out. Start Detail without that variable, or choose the CPU."
)
_DIFFERENT_MODELS = (
    _VISIBLE_ENV + " is {value} and this computer's GPUs are of different models, so "
    "Detail cannot tell which GPUs those numbers mean. Set "
    + _DEVICE_ORDER_ENV
    + "="
    + _BUS_ORDER
    + " as well, or name the GPUs by UUID (nvidia-smi -L)."
)


@dataclass(frozen=True)
class GrantedGpu:
    """One GPU given to a process."""

    index: int  # the number nvidia-smi shows
    uuid: str  # "GPU-…", or "mps"
    name: str


def grant_env(gpus: Sequence[GrantedGpu]) -> dict[str, str]:
    """``CUDA_VISIBLE_DEVICES`` and ``DETAIL_GPUS`` for the GPUs given; ``{}`` on macOS or
    for no GPU. The one place that builds them.

    A Mac's GPU (the ``mps`` one) is not a CUDA device and gets neither variable, so a Mac
    always gets ``{}``.
    """
    cuda = [gpu for gpu in gpus if gpu.uuid != _MPS_UUID]
    if not cuda:
        return {}
    return {
        _VISIBLE_ENV: ",".join(gpu.uuid for gpu in cuda),
        _GIVEN_ENV: ",".join(str(gpu.index) for gpu in cuda),
    }


def given_gpus() -> list[str] | None:
    """The GPUs this process was given, as UUIDs in the order given: the entries of
    ``CUDA_VISIBLE_DEVICES`` when ``DETAIL_GPUS`` is set; ``None`` otherwise (a process the
    queue did not start, such as the app running a tool)."""
    if not os.environ.get(_GIVEN_ENV):
        return None
    return _entries(os.environ.get(_VISIBLE_ENV))


def given_devices() -> list[int] | None:
    """PyTorch's device numbers for the given GPUs, ``0..n-1``; ``None`` when nothing was
    given. A process sees only the GPUs it was given, in the order given, so its device
    numbers are their positions."""
    given = given_gpus()
    if given is None:
        return None
    return list(range(len(given)))


def devices_for(compute: ComputeTarget) -> list[int]:
    """The CUDA device numbers a job on several GPUs spreads over; ``[]`` for a backend
    other than cuda.

    The rules of ``utils.resolve_device``, which calls this for cuda:

    - Given GPUs: :func:`given_devices`.
    - Nothing given, GPU numbers listed: ``utils.cuda_ordinals(compute.device_indices)``.
      A number a person named is found by UUID, and refused when this process cannot see
      that GPU.
    - Nothing given, no number listed (``device_indices`` ``None`` or empty) and
      ``any_free_gpu`` false: ``[0]``, this process's own device 0, with no conversion.
      It is the first GPU the process can see, which is GPU 0 unless the user hid it. The
      computer's GPUs are not read and PyTorch is not asked. This is the one place a
      process's own numbering decides: a run that names no GPU must keep working under
      a ``CUDA_VISIBLE_DEVICES`` the user, or a cluster's scheduler, set to hide GPU 0.
    - Nothing given, ``any_free_gpu``, in a process the queue did not start: the one GPU
      ``utils.pick_free_gpu`` names, taking this process and its children as its own. It
      picks among the GPUs a ``CUDA_VISIBLE_DEVICES`` the user set lets this process use
      (:func:`user_visible_gpus`), and among every GPU with none set. Device 0 when the
      computer's GPUs cannot be read, when the GPUs that variable names cannot be worked
      out (numbers on GPUs of different models, a MIG device), and when it names none.
      Such a process is never refused for the variable: a launch is, which can say what
      to set.

    **"Device 0" has one meaning here**: this process's own device 0, for a run that names
    no GPU and for a run asked for any free GPU where no GPU can be picked by number.

    Raises:
        ValueError: ``any_free_gpu``, nothing given, in a process the queue started; and
            what ``cuda_ordinals`` raises for a listed GPU this process cannot see.
    """
    if compute.backend != "cuda":
        return []
    given = given_devices()
    if given is not None:
        return given
    if compute.device_indices:
        return utils.cuda_ordinals(list(compute.device_indices))
    if not compute.any_free_gpu:
        return [_OWN_FIRST_DEVICE]
    if os.environ.get(QUEUE_ENTRY_ENV):
        raise ValueError(_GIVEN_NONE)
    try:
        usable = user_visible_gpus()
    except ValueError:
        # Which GPUs the user's variable names cannot be told here. That refuses a
        # launch, not a tool: it runs on the first GPU it can see.
        return [_OWN_FIRST_DEVICE]
    if usable is not None and not usable:
        return [_OWN_FIRST_DEVICE]  # the variable names no GPU to pick among
    picked = utils.pick_free_gpu(_own_pids(), among=usable)
    if picked is None:
        return [_OWN_FIRST_DEVICE]
    return utils.cuda_ordinals([picked])


def pick_free_gpu_among(numbers: Sequence[int]) -> int | None:
    """The GPU a tool of this process picks among ``numbers`` alone: the answer of
    ``utils.pick_free_gpu``, taking this process and its children as its own.

    What the window an interactive tool opens when it runs out of GPU memory ticks
    under *Choose another GPU* (``gui/gpu_memory.py``), ``numbers`` being the other
    GPUs. Like the pick of :func:`devices_for`, it is made among the GPUs a
    ``CUDA_VISIBLE_DEVICES`` the user set lets this process use; where those cannot be
    worked out (numbers on GPUs of different models, a MIG device), among every GPU of
    ``numbers``.

    Args:
        numbers: The GPUs to pick among, by the numbers ``nvidia-smi`` shows.

    Returns:
        The number, or ``None`` when the computer's GPUs cannot be read, or none of
        ``numbers`` is a GPU this process can use.
    """
    try:
        usable = user_visible_gpus()
    except ValueError:
        usable = None
    among = [number for number in numbers if usable is None or number in usable]
    if not among:
        return None
    return utils.pick_free_gpu(_own_pids(), among=among)


def pin_child(device: int) -> None:
    """In a pool child, before torch is imported: pin the child to the GPU its parent
    numbers ``device`` (one of :func:`devices_for`'s numbers).

    ``CUDA_VISIBLE_DEVICES`` becomes the entry at position ``device`` of the inherited
    ``CUDA_VISIBLE_DEVICES`` when one is set: one of the UUIDs the process was given, or an
    entry of a list the user set. With none set it becomes ``str(device)``: the child
    inherits ``CUDA_DEVICE_ORDER``, so the number means the same device as in its parent.

    Raises:
        ValueError: ``CUDA_VISIBLE_DEVICES`` is set and has no entry at that position.
    """
    inherited = os.environ.get(_VISIBLE_ENV)
    entries = _entries(inherited)
    if not entries:
        os.environ[_VISIBLE_ENV] = str(device)
        return
    if not 0 <= device < len(entries):
        raise ValueError(
            f"{_VISIBLE_ENV} is {inherited!r}, which lets this process see "
            f"{len(entries)} GPU(s); it has no device {device}"
        )
    os.environ[_VISIBLE_ENV] = entries[device]


def user_visible_gpus() -> list[int] | None:
    """The GPUs a ``CUDA_VISIBLE_DEVICES`` the user set lets Detail use: the numbers
    ``nvidia-smi`` shows for the GPUs the variable names, in its order.

    The limit is read by the process the user started: when a run is added to the queue
    (:func:`allowed_gpus`), and when a tool the queue did not start picks a free GPU
    (:func:`devices_for`). An empty list means the variable names no GPU of this
    computer (an empty variable, too).

    **How an entry is read.** A UUID as ``nvidia-smi -L`` prints it, or the start of one
    that fits a single GPU, with or without ``GPU-`` in front, names that GPU. A number
    names the GPU ``nvidia-smi`` gives that number when ``CUDA_DEVICE_ORDER`` is
    ``PCI_BUS_ID``, or when every GPU of this computer is one model: CUDA's own
    numbering, which puts the fastest GPU first, agrees with ``nvidia-smi``'s then.
    Entries are read up to the first that names no GPU, as CUDA reads them. **A
    variable that names one GPU twice names none**: CUDA refuses it, and a process under
    it sees no GPU at all (``0,0`` and ``0,1,0`` both give a device count of 0).

    Returns:
        The numbers, or ``None`` when there is no limit to apply: the variable is not
        set; it is this process's grant from the queue (``DETAIL_GPUS`` is set); or the
        computer's GPUs cannot be read, which is every Mac (no GPU work is given a
        numbered GPU then anyway).

    Raises:
        ValueError: the variable holds a number, the computer's GPUs are of different
            models and ``CUDA_DEVICE_ORDER`` is not ``PCI_BUS_ID``. Only a process that
            starts CUDA can say which GPUs such numbers mean, so none is guessed. Or
            its first entry names a MIG device (``MIG-…``), a slice of a GPU: a process
            under it can use that slice, and the queue has no whole GPU to hand out.
            A MIG device after a GPU ends the reading, like any entry that names no GPU.
    """
    value = os.environ.get(_VISIBLE_ENV)
    if value is None or os.environ.get(_GIVEN_ENV):
        return None
    reading = gpu_state.read_gpus()
    if reading.state is not gpu_state.GpuReadingState.READ:
        return None
    by_number = {gpu.index: gpu for gpu in reading.gpus}
    one_numbering = (
        os.environ.get(_DEVICE_ORDER_ENV) == _BUS_ORDER
        or len({gpu.name for gpu in reading.gpus}) <= 1
    )
    named: list[int] = []
    for entry in value.split(","):
        entry = entry.strip()
        if entry.isascii() and entry.isdigit():
            if not one_numbering:
                raise ValueError(_DIFFERENT_MODELS.format(value=value))
            gpu = by_number.get(int(entry))
        else:
            gpu = _gpu_with_uuid(entry, reading.gpus)
        if gpu is None:
            if not named and entry.lower().startswith(_MIG_PREFIX):
                raise ValueError(_MIG_DEVICE.format(value=value))
            break
        if gpu.index in named:
            return []
        named.append(gpu.index)
    return named


def _uuid_key(uuid: str) -> str:
    """A GPU's UUID as two spellings of it compare: lower case, no ``GPU-`` in front."""
    return uuid.strip().lower().removeprefix(_UUID_PREFIX)


def _gpu_with_uuid(
    entry: str, gpus: Sequence[gpu_state.GpuState]
) -> gpu_state.GpuState | None:
    """The one GPU whose UUID starts with ``entry``; ``None`` when none does, when
    several do, and for an entry that holds nothing."""
    wanted = _uuid_key(entry)
    if not wanted:
        return None
    found = [gpu for gpu in gpus if _uuid_key(gpu.uuid).startswith(wanted)]
    return found[0] if len(found) == 1 else None


def allowed_gpus(compute: ComputeTarget | None) -> str | list[int] | list[str]:
    """Which GPUs a step may use: what a launch writes as the step's ``allowed_gpus``
    when it adds its run to the queue.

    ``"any"`` for any free GPU; the listed GPU numbers; ``[0]`` for a cuda target with
    ``device_indices`` ``None`` and no "any free GPU" (every record made before the
    queue: such a run names no GPU, which the queue reads as GPU 0); ``["mps"]`` for
    work on a Mac's GPU; ``[]`` for the CPU or no compute.

    **A ``CUDA_VISIBLE_DEVICES`` the user set limits it** (:func:`user_visible_gpus`).
    Any free GPU becomes the GPUs the variable names, in its order. A run that names no
    GPU gets the first GPU the variable names, in place of GPU 0. A GPU number the
    variable leaves out is refused. A launch calls this with its full check, before it
    takes its copy of the code, so a refusal here writes nothing.

    Raises:
        ValueError: a cuda target names a GPU the variable hides; the variable names no
            GPU of this computer; or what :func:`user_visible_gpus` raises (numbers on
            GPUs of different models, a MIG device).
    """
    if compute is None:
        return []
    if compute.backend == "mps":
        return list(_MPS_ALLOWED)
    if compute.backend != "cuda":
        return []
    listed = list(compute.device_indices or [])
    visible = user_visible_gpus()
    if visible is None:
        if compute.any_free_gpu:
            return ANY_GPU
        return listed or [_UNNAMED_GPU]
    value = os.environ.get(_VISIBLE_ENV, "")
    if not visible:
        raise ValueError(_ALL_HIDDEN.format(value=value))
    if compute.any_free_gpu:
        return visible
    for number in listed:
        if number not in visible:
            raise ValueError(
                _HIDDEN.format(
                    number=number,
                    value=value,
                    visible=", ".join(str(shown) for shown in sorted(visible)),
                )
            )
    return listed or [visible[0]]


def job_gpus(backend: str | None) -> list[dict]:
    """The GPUs this process has for its job, as a worker records them in its
    ``job.json`` (the envelope key ``gpus``) before its runner starts.

    The GPUs it was given, each ``{index, uuid, name}``: the number ``nvidia-smi``
    shows (``DETAIL_GPUS``), the UUID (``CUDA_VISIBLE_DEVICES``) and the name the
    computer's reading has for that number, empty when the GPUs cannot be read. For
    work on a Mac's GPU, which is given through no variable, the one ``mps`` entry.
    ``[]`` for work that was given no GPU: work on the CPU.

    Args:
        backend: The backend of the job's compute (``cuda``, ``mps``, ``cpu``), or
            ``None`` for a job with no compute.
    """
    uuids = given_gpus()
    if uuids is not None:
        numbers = _given_numbers() or []
        reading = gpu_state.read_gpus()
        names = {gpu.index: gpu.name for gpu in reading.gpus}
        return [
            {"index": number, "uuid": uuid, "name": names.get(number, "")}
            for number, uuid in zip(numbers, uuids)
        ]
    if backend == "mps":
        return [dict(_MPS_GPU)]
    return []


def recorded_number(device: int, unread: int | None = None) -> int:
    """The GPU number Detail stores or shows for this process's CUDA device ``device``: the
    one ``nvidia-smi`` shows (``utils.shown_gpu_number``).

    **Where the computer's GPUs cannot be read, a process the queue gave GPUs to still
    knows their numbers**: ``DETAIL_GPUS`` lists them in the order given, and its own
    devices are those GPUs in that order (:func:`given_devices`). So the number is the
    one the queue gave at that place, not the place itself: given GPU 3 alone, a part
    is recorded on GPU 3 and not on GPU 0 when the driver does not answer.

    Args:
        device: One of this process's own CUDA device numbers.
        unread: The device to go by where the computer's GPUs cannot be read; ``device``
            when left out. A pool worker, which is pinned to one GPU and numbers it 0,
            passes the number its parent has for that GPU. In a process the queue gave
            nothing it is returned as it is, and is then the number the run named.
    """
    shown = utils.shown_gpu_number(device)
    if shown is not None:
        return shown
    place = device if unread is None else unread
    given = _given_numbers()
    if given is not None and 0 <= place < len(given):
        return given[place]
    return place


def shown_device(device: str) -> str:
    """A device string of ``utils.resolve_device`` as a person reads it: ``"GPU 1"`` by the
    number ``nvidia-smi`` shows, where the string holds this process's own CUDA numbers;
    ``"mps"`` and ``"cpu"`` as they are."""
    numbers = device.split(",")
    if not all(number.isdigit() for number in numbers):
        return device
    return ", ".join(f"GPU {recorded_number(int(number))}" for number in numbers)


def _given_numbers() -> list[int] | None:
    """The GPUs this process was given, as the numbers ``nvidia-smi`` shows, in the order
    given (``DETAIL_GPUS``); ``None`` when nothing was given."""
    if not os.environ.get(_GIVEN_ENV):
        return None
    return [int(n) for n in _entries(os.environ.get(_GIVEN_ENV)) if n.isdigit()]


class GpuMemoryGuard:
    """Around an interactive tool's model calls: the GPU library's own out-of-memory
    error leaves the block as one :class:`~detail.core.errors.GpuMemoryError` that
    carries the GPU's number (``DESIGN_PLAN.md`` §6 *Interactive tools, and running out
    of GPU memory*).

    **The failure is told by its type, the GPU by where the tool put its model.** The
    library's error is caught as the class the library raises
    (:func:`_out_of_memory_types`), never by words in a message. Its text names the
    process's own CUDA device, which is not the number ``nvidia-smi`` shows, so the GPU
    is not read from it either: the tool says which device it loaded its model on
    (``device``, what ``utils.resolve_device`` returned), and the number is the one
    Detail shows for that device (:func:`recorded_number`).

    A tool sets ``device`` as soon as it has resolved it, before the model loads, since
    a load is the likeliest call to run out. The block can be entered more than once.
    Any other failure, and a failure on a device that is not a numbered GPU (``mps``,
    ``cpu``, or none resolved yet), leaves the block as it was raised.

    This is for the tools that run a model in the caller's process (the prompt test,
    Quick segment, the keypoint test). A queued run's worker does not use it: what a run
    records when it fails is unchanged.

    Attributes:
        device: The device string the tool's model is on, or ``None`` until the tool has
            resolved one.
    """

    def __init__(self, device: str | None = None) -> None:
        self.device = device

    def __enter__(self) -> GpuMemoryGuard:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        if exc is None or not isinstance(exc, _out_of_memory_types()):
            return False
        number = _first_gpu(self.device)
        if number is None:
            return False
        raise GpuMemoryError(number, str(exc)) from exc


def _out_of_memory_types() -> tuple[type[BaseException], ...]:
    """The classes PyTorch raises when a CUDA device is out of memory.

    ``torch.OutOfMemoryError`` since PyTorch 2.5, with ``torch.cuda.OutOfMemoryError``
    kept as another name of the same class; before 2.5 only the second exists. Both
    names are looked up, so either PyTorch is covered.

    Nothing is imported: where this process never imported torch, no model of it ran
    and there is no such class to have been raised (the idiom of
    ``models/session.py::empty_device_cache``).
    """
    torch = sys.modules.get("torch")
    if torch is None:
        return ()
    found: list[type[BaseException]] = []
    for owner in (torch, getattr(torch, "cuda", None)):
        kind = getattr(owner, "OutOfMemoryError", None)
        if isinstance(kind, type) and kind not in found:
            found.append(kind)
    return tuple(found)


def _first_gpu(device: str | None) -> int | None:
    """The number ``nvidia-smi`` shows for the GPU a model loaded on ``device`` is on:
    the first device of a ``utils.resolve_device`` string, which is the one a model in
    one process uses (``utils.torch_device``). ``None`` for ``mps``, ``cpu`` and no
    device."""
    first = (device or "").split(",")[0]
    if not (first.isascii() and first.isdigit()):
        return None
    return recorded_number(int(first))


def _entries(value: str | None) -> list[str]:
    """The entries of a comma-separated variable; none for one that is unset or empty."""
    return [entry.strip() for entry in (value or "").split(",") if entry.strip()]


def _own_pids() -> frozenset[int]:
    """This process and every process it started: the ones whose GPU memory is its own
    when it picks a free GPU. A child that cannot be listed is left out."""
    import psutil

    try:
        children = psutil.Process().children(recursive=True)
    except psutil.Error:
        children = []
    return frozenset({os.getpid(), *(child.pid for child in children)})
