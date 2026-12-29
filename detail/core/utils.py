"""Shared, dependency-free helpers for the core layer.

Device resolution (Section 12), track-id resolution (Section 13), and canonical
``t_ns`` <-> seconds conversions for the universal int64-nanosecond time
reference (Tenet 8).
"""

from collections.abc import Callable, Sequence
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import re

import numpy as np

from detail.core import gpu_state
from detail.core.dataclasses import ComputeTarget, PolygonKeyframes
from detail.core.errors import UserInputError

NS_PER_SECOND = 1_000_000_000


def safe_path_part(name: str, *, allow_dot: bool = False) -> str:
    """A user's free text, made safe to use as one path component.

    Behavior names, cluster names and group labels are typed by the person running the tool and
    end up in filenames. ``rear/sit`` is not a stem, it is a directory that does not exist, and
    the export aborts on it; ``rear.sit`` is worse, because ``Path.with_suffix`` treats everything
    from the dot as an extension and silently truncates two different measurements to one file.

    ``allow_dot`` keeps ``.`` for a **directory** name, where it is harmless. Leave it off for a
    stem that will have a suffix appended, which is the case that collides.
    """
    allowed = "0-9A-Za-z_.-" if allow_dot else "0-9A-Za-z_-"
    return re.sub(f"[^{allowed}]+", "_", str(name))


def safe_stem(name: str) -> str:
    """A user's free text, made safe to use as a filename stem **without merging two of them**.

    Sanitizing alone is not enough. Collapsing every awkward character to ``_`` maps ``rear/sit``
    and ``rear.sit`` onto one stem, so two behaviors write to one file and one of them is gone
    with nothing raised — the same silent merge as not sanitizing at all, one step further along.
    A name whose *path-meaningful* characters had to be replaced therefore carries a short digest
    of what it originally was.

    Whitespace is the exception, and deliberately so: ``climb wall`` → ``climb_wall`` is what
    every slug in the world does and what a reader expects to see, so it does not earn a digest.
    The characters that do are the ones that change what a path *means* — ``/`` makes a stem into
    a directory that does not exist, ``.`` is eaten by ``Path.with_suffix``.
    """
    import hashlib

    spaced = re.sub(r"\s+", "_", str(name))
    safe = safe_path_part(spaced)
    if safe == spaced:
        return safe
    digest = hashlib.sha256(str(name).encode("utf-8")).hexdigest()[:6]
    return f"{safe}-{digest}"


def unique_stems(
    names: Sequence[str], keys: Sequence[str], *, clean: bool = True
) -> list[str]:
    """One file stem per name, **unique inside one output folder**, ignoring case.

    A name that cleans to a stem nothing else in this output shares keeps that plain stem, so
    the usual export reads as it always did. Names that clean to one stem — ``Mouse 1 (pre)``
    and ``Mouse 1 [pre]``, ``a/b`` and ``a_b``, or ``Mouse`` and ``mouse``, which are one file
    on macOS and Windows — *each* carry ``_<key>`` instead, so neither looks like the original
    and the other the copy. ``keys`` (a recording id, a subject) say which is which; a
    numbered suffix backs them up if a keyed stem still lands on another one.

    ``clean=False`` takes ``names`` as stems already made path-safe by the caller.
    """
    stems = [safe_path_part(n) if clean else str(n) for n in names]
    counts: dict[str, int] = {}
    for stem in stems:
        counts[stem.casefold()] = counts.get(stem.casefold(), 0) + 1
    wanted = [
        stem if counts[stem.casefold()] == 1 else f"{stem}_{safe_path_part(key)}"
        for stem, key in zip(stems, keys, strict=True)
    ]
    # A plain stem is claimed first, so a name that never collided keeps its name even when a
    # keyed stem lands on it.
    taken = {stem.casefold() for stem, plain in zip(wanted, stems) if stem == plain}
    out = []
    for stem, plain in zip(wanted, stems):
        if stem == plain:
            out.append(stem)
            continue
        candidate, n = stem, 2
        while candidate.casefold() in taken:
            candidate, n = f"{stem}_{n}", n + 1
        taken.add(candidate.casefold())
        out.append(candidate)
    return out


def new_dir(parent: Path | str, name: str) -> Path:
    """Create and return ``parent/name``, or ``parent/name_2``… — never a folder that exists.

    The folder is claimed by ``mkdir`` itself rather than checked and then made, so two exports
    started in the same second cannot both decide the same name is free.
    """
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    candidate, index = parent / name, 2
    while True:
        try:
            candidate.mkdir()
        except FileExistsError:
            candidate, index = parent / f"{name}_{index}", index + 1
            continue
        return candidate


def utc_timestamp() -> str:
    """Current UTC time as the canonical ISO-8601 'Z' string for run/job metadata."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_downstream_every_n(requested: int | None, upstream: int) -> int:
    """The stride a downstream stage runs at, given the stride its input already used.

    Every stage counts **source** frames (§4), so a stage can only thin further by a whole
    multiple of what it received: after detection at 2, the reachable strides are 2, 4, 6, …
    Asking for 3 is not a rounding problem — those frames were never processed — so it raises
    rather than snapping to a neighbour (Tenet 17). ``None`` inherits the upstream cadence.

    Raises:
        ValueError: If ``requested`` is below the upstream stride or not a multiple of it.
    """
    upstream = max(1, int(upstream))
    if requested is None:
        return upstream
    requested = int(requested)
    reachable = ", ".join(str(upstream * n) for n in (1, 2, 3, 4))
    if requested < upstream:
        raise ValueError(
            f"frame stride {requested} is finer than the {upstream} its input ran at — "
            f"those frames were never processed. Reachable strides: {reachable}, …"
        )
    if requested % upstream:
        raise ValueError(
            f"frame stride {requested} is not a multiple of the {upstream} its input ran "
            f"at, so it would ask for frames that were never processed. Reachable "
            f"strides: {reachable}, …"
        )
    return requested


def transcode_parallelism() -> int:
    """Concurrent CPU transcodes (video import) to run at once.

    Decoders already self-thread, so this is a conservative floor that won't
    oversubscribe cores; override with ``DETAIL_MAX_TRANSCODE_PARALLELISM``.
    A GPU-box benchmark refines the default (planned)."""
    raw = os.environ.get("DETAIL_MAX_TRANSCODE_PARALLELISM")
    if raw is not None:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return max(1, min(4, os.cpu_count() or 1))


def resolve_device(compute: ComputeTarget, supported_backends: list[str]) -> str:
    """Map a ComputeTarget to the device string this process loads a model on.

    cuda -> this process's CUDA device numbers, "0" or "0,1" (Ultralytics-compatible format)
    mps  -> "mps"
    cpu  -> "cpu"

    A target's GPU numbers are the ones ``nvidia-smi`` shows. The numbers returned for cuda
    are this process's own (PyTorch's), which are used only inside the process and are never
    shown or stored. They are found by ``core.gpus.devices_for``, in this order:

    1. The process was given GPUs (``gpus.given_devices()``): those devices. They are read
       here, so no caller passes them and none can forget to.
    2. Nothing given, GPU numbers listed: ``cuda_ordinals`` of them.
    3. Nothing given, no numbers, ``any_free_gpu`` false: this process's own CUDA device
       0, with no conversion. It is the first GPU the process can see, which is GPU 0
       unless the user hid it (``CUDA_VISIBLE_DEVICES``), and what every target made
       before ``any_free_gpu`` existed ran on. Only a number a person named is converted.
    4. Nothing given, ``any_free_gpu``, in a process the queue did not start (an interactive
       tool, a script that calls a runner): the GPU ``pick_free_gpu`` names among the GPUs
       this process can use (a ``CUDA_VISIBLE_DEVICES`` the user set hides the others), or
       this process's own device 0 when the computer's GPUs cannot be read or the GPUs that
       variable names cannot be worked out.
    5. Nothing given, ``any_free_gpu``, in a process the queue started: an error.

    The "0,1" multi-GPU string is Ultralytics-compatible. PyTorch-native trainers
    that need a list of ints should parse this.

    Args:
        compute: The requested compute target.
        supported_backends: Backends this component accepts (e.g. ["cpu", "cuda"]).

    Returns:
        The resolved device string.

    Raises:
        ValueError: If the backend is not supported, or cannot be mapped to a
            local device string; a listed GPU is not on this computer or not visible to
            this process; or the job asks for any free GPU in a process the queue started
            and was given none.
    """
    if compute.backend not in supported_backends:
        raise ValueError(
            f"backend {compute.backend!r} not supported; this component supports "
            f"{supported_backends}"
        )
    if compute.backend == "cuda":
        # Imported here: core/gpus.py imports this module for cuda_ordinals and
        # pick_free_gpu, so a top-level import would be a cycle.
        from detail.core import gpus

        return ",".join(str(device) for device in gpus.devices_for(compute))
    if compute.backend == "mps":
        return "mps"
    if compute.backend == "cpu":
        return "cpu"
    raise ValueError(
        f"resolve_device cannot map backend {compute.backend!r} to a local device "
        "string (expected one of: cuda, mps, cpu)"
    )


def torch_device(device: str) -> str:
    """Translate ``resolve_device`` output to a torch device string.

    ``resolve_device`` returns Ultralytics-style indices for cuda ("0", "0,1"); a
    single-process torch model uses the first index as ``cuda:N``. One copy, shared by
    every torch-backed model's ``load`` (it was three private copies).
    """
    if device in ("cpu", "mps"):
        return device
    return f"cuda:{device.split(',')[0]}"


def check_cuda_indices(device_indices: list[int]) -> None:
    """Check that each listed GPU is one this computer has.

    The numbers are the ones ``nvidia-smi`` shows, and they are checked against the one
    reading of the computer's GPUs (``gpu_state.read_gpus``), never against PyTorch. So no
    torch is imported, and because NVML does not follow ``CUDA_VISIBLE_DEVICES`` the check
    gives the same answer in the launching process, a coordinator and a worker.

    Raises:
        ValueError: A listed GPU is not on this computer, or the computer's GPUs cannot be
            read (no NVIDIA driver, a driver that would not answer, or a Mac). The message
            names the first listed number that fails.
    """
    reading = gpu_state.read_gpus()
    if reading.state is gpu_state.GpuReadingState.READ:
        known = {gpu.index for gpu in reading.gpus}
        for number in device_indices:
            if number not in known:
                raise ValueError(_not_on_this_computer(number, reading))
        return
    if not device_indices:
        return
    number = device_indices[0]
    if reading.state is gpu_state.GpuReadingState.UNREADABLE:
        raise ValueError(
            f"Detail cannot read this computer's GPUs ({reading.error}), so it cannot "
            f"check GPU {number}. See `detail doctor`."
        )
    # No NVIDIA driver, or a Mac, where no driver is asked: either way no GPU has a number.
    raise ValueError(
        f"this run names GPU {number}, but this computer has no NVIDIA driver. Choose "
        "another backend, or see `detail doctor`."
    )


def _not_on_this_computer(number: int, reading: gpu_state.GpuReading) -> str:
    """What is said of a GPU number a reading does not have, with the GPUs it does have."""
    listed = ", ".join(f"{gpu.index} ({gpu.name})" for gpu in reading.gpus) or "none"
    return (
        f"GPU {number} is not on this computer; its GPUs are {listed} (the numbers "
        "`nvidia-smi` and `detail doctor` show)"
    )


def cuda_ordinals(nvml_indices: list[int]) -> list[int]:
    """The CUDA device numbers this process uses for the GPUs ``nvidia-smi`` numbers
    ``nvml_indices``.

    **The one conversion** from ``nvidia-smi``'s numbers to a process's device numbers.
    PyTorch numbers GPUs its own way (the fastest first, unless ``CUDA_DEVICE_ORDER`` says
    otherwise) and only the GPUs ``CUDA_VISIBLE_DEVICES`` lets the process see, so the two
    numberings are matched by UUID: for each number, the device whose UUID
    (``torch.cuda.get_device_properties(i).uuid``) equals the reading's UUID for it
    (:func:`match_uuids`). Lazy torch import (Tenet 13).

    When the computer's GPUs cannot be read (the reading is not ``READ``), the numbers are
    returned as they are, which is what every process did before the two numberings were
    told apart.

    Raises:
        ValueError: A listed GPU is not on this computer, or is not visible to this process.
        RuntimeError: torch is not installed.
    """
    reading = gpu_state.read_gpus()
    if reading.state is not gpu_state.GpuReadingState.READ:
        return list(nvml_indices)
    uuids = {gpu.index: gpu.uuid for gpu in reading.gpus}
    for number in nvml_indices:
        if number not in uuids:
            raise ValueError(_not_on_this_computer(number, reading))
    visible = _visible_cuda_uuids()
    seen = {_uuid_key(uuid) for uuid in visible}
    for number in nvml_indices:
        if _uuid_key(uuids[number]) not in seen:
            raise ValueError(
                f"GPU {number} is not visible to this process: PyTorch sees "
                f"{len(visible)} of this computer's {len(reading.gpus)} GPUs. Check "
                "CUDA_VISIBLE_DEVICES, or see `detail doctor`."
            )
    return match_uuids([uuids[number] for number in nvml_indices], visible)


def match_uuids(wanted: list[str], visible: list[str]) -> list[int]:
    """The positions in ``visible`` of each UUID in ``wanted``: the pure core of
    :func:`cuda_ordinals`, tested without a GPU.

    UUIDs are compared without NVML's ``GPU-`` prefix and ignoring case: NVML writes
    ``GPU-8932f937-…`` and PyTorch ``8932f937-…``.

    Raises:
        ValueError: A wanted UUID is not in ``visible``.
    """
    positions = {_uuid_key(uuid): position for position, uuid in enumerate(visible)}
    for uuid in wanted:
        if _uuid_key(uuid) not in positions:
            raise ValueError(f"GPU {uuid} is not visible to this process")
    return [positions[_uuid_key(uuid)] for uuid in wanted]


def _uuid_key(uuid: str) -> str:
    """A GPU's UUID as it is compared: lower case, without NVML's ``GPU-`` prefix."""
    return uuid.strip().lower().removeprefix("gpu-")


def _visible_cuda_uuids() -> list[str]:
    """The UUID of each CUDA device this process can use, in PyTorch's own order: position
    ``i`` is device ``cuda:i``. Empty when PyTorch can use none. Lazy torch import
    (Tenet 13).

    Raises:
        RuntimeError: torch is not installed.
    """
    try:
        import torch
    except ImportError as e:
        raise RuntimeError(
            "torch is required for cuda backend; install with `pip install -e '.[torch]'`"
        ) from e
    return [
        str(torch.cuda.get_device_properties(device).uuid)
        for device in range(torch.cuda.device_count())
    ]


def shown_gpu_number(device: int) -> int | None:
    """The number ``nvidia-smi`` shows for this process's CUDA device ``device``: the
    inverse of :func:`cuda_ordinals`, for a record of the GPU a piece of work ran on. A
    record never holds PyTorch's own number.

    Returns:
        The number, or ``None`` when the computer's GPUs cannot be read or ``device`` is not
        one of them (then PyTorch's numbers are the only ones there are).
    """
    reading = gpu_state.read_gpus()
    if reading.state is not gpu_state.GpuReadingState.READ:
        return None
    visible = _visible_cuda_uuids()
    if not 0 <= device < len(visible):
        return None
    shown = {_uuid_key(gpu.uuid): gpu.index for gpu in reading.gpus}
    return shown.get(_uuid_key(visible[device]))


def pick_free_gpu(
    own_pids: frozenset[int], *, among: Sequence[int] | None = None
) -> int | None:
    """The ``nvidia-smi`` number of the GPU a process picks when it is asked for any free
    GPU and the queue did not start it (:func:`resolve_device`, rule 4).

    The GPU with the most free memory (``memory_total_bytes - memory_used_bytes``) among the
    GPUs ``read_gpus()`` reads that are not in use by another program
    (``gpu_state.in_use_by_others``). When every GPU is in use by another program, the one
    with the most free memory. The lowest number on a tie.

    **The pick is one of the GPUs the caller's process can use.** NVML lists every GPU of
    the computer, also one a ``CUDA_VISIBLE_DEVICES`` the user set hides from this
    process, and a hidden GPU that is picked is refused when the model loads ("GPU 0 is
    not visible to this process"). The caller says which GPUs it can use (``among``); this
    module cannot work that out itself, since ``core/gpus.py``, which reads the variable,
    imports it.

    Args:
        own_pids: The processes whose GPU memory is the caller's own: this process and its
            children.
        among: The numbers of the GPUs the pick is made among
            (``gpus.user_visible_gpus()``); ``None`` for every GPU of the reading. Their
            order is no rank.

    Returns:
        The number, or ``None`` when the reading is not ``READ`` or has none of those GPUs.
    """
    reading = gpu_state.read_gpus()
    if reading.state is not gpu_state.GpuReadingState.READ:
        return None
    usable = [gpu for gpu in reading.gpus if among is None or gpu.index in among]
    if not usable:
        return None
    free = [gpu for gpu in usable if not gpu_state.in_use_by_others(gpu, own_pids)]
    best = max(
        free or usable,
        key=lambda gpu: (gpu.memory_total_bytes - gpu.memory_used_bytes, -gpu.index),
    )
    return best.index


def cuda_available() -> bool:
    """Whether this machine has a usable CUDA device. Lazy torch import (Tenet 13);
    returns False when torch is absent or no device is present — used to pick a sensible
    default compute so a long job doesn't land on the CPU by accident."""
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


def mps_available() -> bool:
    """Whether this machine has a usable Apple MPS (Metal) device. Lazy torch import
    (Tenet 13); returns False when torch is absent or MPS is unavailable."""
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.backends.mps.is_available())


def available_backends() -> list[str]:
    """The backends this machine can actually run, fastest first.

    What a compute picker may offer, and what decides whether a model can run here at all.
    ``best_supported_backend`` answers "which *one*", which is not the same question: asked
    for a cuda-only component on a Mac it still returns ``cpu``, a backend that component
    does not accept — so a picker built on it offered a device the machine did not have.
    """
    return (
        (["cuda"] if cuda_available() else [])
        + (["mps"] if mps_available() else [])
        + ["cpu"]  # always present
    )


def best_supported_backend(supported_backends: list[str]) -> str:
    """The fastest available backend a component also supports (cuda > mps > cpu).

    Intersects what this machine has with what the component accepts, so a default
    never lands on a backend the model/trainer can't run — e.g. a Mac (mps) picking a
    trainer that only supports cpu/cuda falls back to cpu. Falls back to cpu when no
    accelerator is available or supported. Over the full list it answers "the best device
    on this machine", which is why there is no separate function for that. Lazy torch
    import (Tenet 13) via the probes above.
    """
    for backend in ("cuda", "mps", "cpu"):
        if backend not in supported_backends:
            continue
        if backend == "cuda" and not cuda_available():
            continue
        if backend == "mps" and not mps_available():
            continue
        return backend
    return "cpu"


def default_compute(supported_backends: list[str] | None = None) -> ComputeTarget:
    """Build a ComputeTarget on the fastest supported+available backend.

    The default for every API entry point, so a long job lands on the fastest device
    present instead of the CPU (or a nonexistent NVIDIA GPU). Pass a component's
    ``supported_backends`` to keep the choice within what it can run; omit for the
    generic cuda > mps > cpu order.

    **For cuda the default is any free GPU** (``DESIGN_PLAN.md`` §6 *The compute
    choice*): ``any_free_gpu=True`` and ``device_indices=None``, so the job queue gives
    the run a GPU that is free when it starts, and keeps the next run off it. It is what
    ``ComputeChoice().to_target(supported_backends)`` returns: the one model of the
    choice holds the default, and the command line and the app's compute row read the
    same one. On mps and the CPU the default names no GPU.

    It never names GPU 0. A default stored as ``[0]`` could not be told from a typed
    ``--device 0``, and a record with ``device_indices: null`` and no ``any_free_gpu``
    keeps its own meaning: a run made before the job queue, which named no GPU.
    """
    # Imported here: ``configs.compute`` imports this module for the backend pick.
    from detail.configs.compute import ComputeChoice

    return ComputeChoice().to_target(supported_backends or ["cuda", "mps", "cpu"])


def resolve_compute(
    compute: ComputeTarget | None,
    supported_backends: Sequence[str],
    *,
    what: str,
    check_backend: Callable[[str], None] | None = None,
) -> ComputeTarget:
    """The compute target a run uses: the one asked for, checked, or the fastest default.

    ``None`` means nobody chose one. Every surface passes ``None`` for that — the CLI when
    ``--backend`` is left out, an API caller who omits ``compute`` — and a stage resolves it
    here, in its ``validate()``, writing the result back into the config, so the run record
    says which backend ran (Tenet 9) and every surface means the same thing by "not chosen".
    Before this, the CLI spelled it ``cpu``, three API methods each resolved it themselves, and
    a processing config without one passed ``validate()`` and failed in ``build_job`` (#156).

    Then the checks every caller made by hand: the component supports the backend, this
    *install* can run it (``check_backend``, a model's; a trainer has none), and the choice
    of GPUs holds together: "any free GPU" and GPU numbers are for cuda only and not both
    at once, no number is listed twice, each number somebody asked for is a GPU this
    computer has (``check_cuda_indices``), and a run asked for any free GPU is refused where
    PyTorch sees none. An empty list of numbers reads as none listed.

    Args:
        compute: The requested target, or ``None`` for the default.
        supported_backends: What the component accepts.
        what: The component, for the messages (``"model 'yolo11n'"``).
        check_backend: The component's install check, when it has one.

    Returns:
        The target to run on.

    Raises:
        ValueError: The component cannot run on the requested backend, or on any backend
            this machine has; or the choice of GPUs is one of the cases above.
    """
    supported = list(supported_backends)
    asked = compute is not None
    if compute is None:
        compute = default_compute(supported)
        if compute.backend not in supported:
            raise ValueError(
                f"{what} runs only on {supported}, and this machine has none of them"
                + (" (CUDA needs an NVIDIA GPU)" if supported == ["cuda"] else "")
            )
    if compute.backend not in supported:
        raise ValueError(
            f"{what} does not support the {compute.backend!r} backend; it runs on "
            f"{supported}"
            + (" (CUDA needs an NVIDIA GPU)" if supported == ["cuda"] else "")
        )
    if check_backend is not None:
        check_backend(compute.backend)  # this *install* on this backend (§5)
    numbers = list(compute.device_indices or [])
    if compute.any_free_gpu and compute.backend != "cuda":
        raise ValueError("any free GPU applies only to the cuda backend")
    if compute.any_free_gpu and numbers:
        raise ValueError("choose any free GPU or GPU numbers, not both")
    if numbers and compute.backend != "cuda":
        raise ValueError("GPU numbers apply only to the cuda backend")
    for position, number in enumerate(numbers):
        if number in numbers[:position]:
            raise ValueError(f"GPU {number} is listed twice")
    # Only GPUs somebody named: the default names none (`default_compute`).
    if asked and numbers:
        check_cuda_indices(numbers)
    if compute.any_free_gpu and not cuda_available():
        raise ValueError(
            "this run asks for an NVIDIA GPU (cuda), but PyTorch on this computer sees "
            "none. Choose another backend, or see `detail doctor`."
        )
    return compute


def resolve_track_id(track_id: int | str, subject_labels: dict | None) -> int:
    """Resolve a track selector to a concrete integer track id.

    An ``int`` is returned unchanged. A ``str`` is treated as an animal id and
    resolved through ``subject_labels`` (track id -> animal id) from the tracking
    run (Section 13).

    Raises:
        ValueError: If a string id is given without ``subject_labels``, or the
            animal id is not present.
    """
    if isinstance(track_id, int):
        return track_id
    if not subject_labels:
        raise ValueError(
            f"Cannot resolve '{track_id}': no subject_labels on this tracking run"
        )
    matches = [tid for tid, aid in subject_labels.items() if aid == track_id]
    if not matches:
        raise ValueError(f"animal_id '{track_id}' not found in subject_labels")
    return matches[0]


def t_ns_to_seconds(t_ns: int) -> float:
    """Convert int64 nanoseconds (Tenet 8) to float seconds."""
    return t_ns / NS_PER_SECOND


#: The int64 range every ``t_ns`` must fit (Tenet 8): about ±292 years of nanoseconds.
T_NS_MIN = -(2**63)
T_NS_MAX = 2**63 - 1


def seconds_to_t_ns(seconds: float, *, what: str = "time") -> int:
    """Convert float seconds to int64 nanoseconds (Tenet 8), rounding to nearest ns.

    **The one checked seconds → ``t_ns`` conversion.** Every importer and every offset a user
    types goes through here, so a value that cannot be a time is refused where it enters,
    naming where it came from (``what``: ``"row 7, column 'seconds'"``), rather than stored and
    failing later. Unchecked, ``round(x * 1e9)`` happily returns a Python int far past int64:
    epoch *milliseconds* in a seconds column (a common logger mistake) stored as
    ``1788000000000000000000``, and the stream's preview then died with ``OverflowError``.

    Raises:
        UserInputError: If ``seconds`` is not finite (``nan``/``inf``), or its nanoseconds do not
            fit in int64.
    """
    value = float(seconds)
    if math.isnan(value) or math.isinf(value):
        raise UserInputError(f"{what}: {seconds!r} is not a finite number of seconds")
    t_ns = round(value * NS_PER_SECOND)
    if not T_NS_MIN <= t_ns <= T_NS_MAX:
        raise UserInputError(
            f"{what}: {seconds!r} seconds is too large to be a time — it is beyond the "
            "int64 nanosecond range (about ±292 years). Does it hold milliseconds or an "
            "epoch timestamp rather than seconds?"
        )
    return t_ns


def check_t_ns(t_ns: int, *, what: str = "time") -> int:
    """``t_ns`` itself, refused if it does not fit in int64 (Tenet 8).

    For a value that arrives already in nanoseconds (a ``t_ns`` column), which has no
    multiplication to overflow in but can still be too large to store.

    Raises:
        UserInputError: If ``t_ns`` is outside the int64 range.
    """
    if not T_NS_MIN <= int(t_ns) <= T_NS_MAX:
        raise UserInputError(
            f"{what}: {t_ns} ns is beyond the int64 range (about ±292 years), so it cannot "
            "be a time"
        )
    return int(t_ns)


def polygon_at_frame(pk: PolygonKeyframes, frame_idx: int) -> np.ndarray:
    """Interpolate a polygon's vertices at a recording-global ``frame_idx`` (Section 10).

    Linearly interpolates each vertex between the bracketing keyframes; clamps
    to the first/last keyframe outside the keyframe range (no extrapolation).

    Returns:
        Array of shape ``(n_vertices, 2)`` with normalized ``(x, y)`` coords.

    Raises:
        ValueError: If ``pk`` has no keyframes.
    """
    if not pk.keyframes:
        raise ValueError("PolygonKeyframes is empty")
    first_frame, first_verts = pk.keyframes[0]
    if frame_idx <= first_frame:
        return np.asarray(first_verts, dtype=np.float64)
    last_frame, last_verts = pk.keyframes[-1]
    if frame_idx >= last_frame:
        return np.asarray(last_verts, dtype=np.float64)
    for i in range(len(pk.keyframes) - 1):
        f0, v0 = pk.keyframes[i]
        f1, v1 = pk.keyframes[i + 1]
        if f0 <= frame_idx <= f1:
            t = (frame_idx - f0) / (f1 - f0)
            a = np.asarray(v0, dtype=np.float64)
            b = np.asarray(v1, dtype=np.float64)
            return a + t * (b - a)
    raise AssertionError("unreachable: frame_idx fell outside all keyframe brackets")


def active_polygon_at_frame(
    pk: PolygonKeyframes,
    active: tuple[int, int] | None,
    frame_idx: int,
) -> np.ndarray | None:
    """The polygon/point at ``frame_idx`` if the definition is present there, else
    ``None`` (Section 10).

    ``active`` is an inclusive ``(start, end)`` recording-global frame interval, or
    ``None`` for whole-video presence (arenas, and ROIs/POIs without an interval).
    Outside the interval the definition is not present (returns ``None``); inside
    it (or when ``active`` is ``None``) the shape is ``polygon_at_frame`` — clamped
    at the keyframe ends. Works for a 1-vertex point (returns shape ``(1, 2)``).
    """
    if active is not None and not (active[0] <= frame_idx <= active[1]):
        return None
    return polygon_at_frame(pk, frame_idx)


def bbox_iou(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    """Intersection-over-union of two ``(x1, y1, x2, y2)`` boxes.

    Scale-invariant, so it works directly on the normalized detection bboxes
    (§9). Returns ``0.0`` for disjoint or degenerate boxes.
    """
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _require_rle_size(counts: str, size: tuple[int, int]) -> None:
    """Raise unless ``counts`` is a mask of ``size``: its runs cover exactly ``h * w``
    pixels. Read from the run lengths (``core.rle``), a few percent of a decode at 720p.
    """
    from detail.core import rle

    height, width = (int(v) for v in size)
    covered = int(rle.rle_counts(counts).sum())
    if covered != height * width:
        raise ValueError(
            f"a mask of {covered:,} pixels cannot be read at {width}×{height} "
            f"({height * width:,}): masks are read at the size their detection run saw the "
            "video at (its mask_resolution, then resized with out=). If this recording's "
            "video parts are not all one size, add the odd part as a recording of its own "
            "and run detection again."
        )


#: How far a mask's aspect ratio and a frame's may differ, as a fraction, for the mask to be
#: resized onto the frame (``decode_mask``'s ``out``). A decoder's padding (1920×1088 against
#: 1920×1080) is 0.7%; a frame of another shape is not a resize of the mask's.
MASK_ASPECT_TOLERANCE = 0.02


def _require_same_shape(size: tuple[int, int], out: tuple[int, int]) -> None:
    """Raise unless ``out`` is ``size`` scaled: a resize to another shape squashes the mask,
    and it is drawn somewhere the animal is not, with nothing to show it is wrong."""
    (h, w), (oh, ow) = size, out
    if abs((w / h) / (ow / oh) - 1.0) > MASK_ASPECT_TOLERANCE:
        raise ValueError(
            f"a mask found on a {w}×{h} frame cannot be placed on a {ow}×{oh} one: the "
            "picture is another shape than the one its detection run saw (a rotated video "
            "decodes one way in one reader and another way in the next). Run detection on "
            "the video as it is shown here."
        )


def decode_mask(
    counts: str, size: tuple[int, int], *, out: tuple[int, int] | None = None
) -> np.ndarray:
    """Decode an ASCII COCO-RLE mask (§9) to a bool array.

    ``counts`` is the RLE string stored in the detection zarr's ``mask_rle`` column. ``size``
    is the ``(height, width)`` it was **encoded** at — its detection run's mask resolution
    (``rundir.mask_resolution``) — never the size of whatever it is about to be drawn on.
    ``out`` is that other size when there is one: the mask is decoded at its own size, then
    resized to ``out``, nearest-neighbour. Empty ``counts`` → an all-False mask.

    Raises:
        ValueError: ``counts`` is not a mask of ``size`` (its runs cover another number of
            pixels). Decoded anyway, it would come out as stripes. Or ``out`` is another
            shape than ``size`` (``MASK_ASPECT_TOLERANCE``): resized, it would be squashed.
    """
    shape = tuple(int(v) for v in (out if out is not None else size))
    if out is not None:
        _require_same_shape(tuple(int(v) for v in size), shape)
    if not counts:
        return np.zeros(shape, dtype=bool)
    from pycocotools import mask as mask_utils

    _require_rle_size(counts, size)
    mask = mask_utils.decode(
        {"counts": counts.encode("ascii"), "size": [int(v) for v in size]}
    ).astype(bool)
    if mask.shape == shape:
        return mask
    import cv2

    return cv2.resize(
        mask.view(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST
    ).astype(bool)


def mask_boxes(counts, size: tuple[int, int]) -> np.ndarray:
    """``(n, 4)`` float ``[x, y, w, h]`` pixel boxes tight to each ASCII COCO-RLE mask.

    Read from the runs without decoding a mask, so it is cheap over a whole part. An empty
    ``counts`` (no mask) is the all-zero box. ``size`` is the masks' encoded size, as for
    :func:`decode_mask`; every mask of one call shares it, so the first is checked.

    Raises:
        ValueError: The first mask is not a mask of ``size``.
    """
    from pycocotools import mask as mask_utils

    rles = [{"counts": str(c).encode("ascii"), "size": list(size)} for c in counts]
    if not rles:
        return np.zeros((0, 4), dtype=np.float64)
    first = next((str(c) for c in counts if str(c)), "")
    if first:
        _require_rle_size(first, size)
    return np.asarray(mask_utils.toBbox(rles), dtype=np.float64).reshape(-1, 4)


def _splice_pieces(pieces: list[np.ndarray]) -> np.ndarray:
    """One closed ring through every piece, joined by zero-width corridors.

    Each piece is spliced into the growing ring at the closest pair of points, so the
    path runs out to the piece, around it, and back along the same line. The corridor
    encloses no area, so the ring rasterizes to the union of the pieces rather than to
    anything between them. This is the shape Ultralytics' own COCO converter writes
    (``data/converter.py::merge_multi_segment``); it is reimplemented here because
    ``detail.core`` may not import a backend (Tenet 13).
    """
    merged = pieces[0]
    for piece in pieces[1:]:
        gaps = np.linalg.norm(merged[:, None, :] - piece[None, :, :], axis=2)
        i, j = np.unravel_index(np.argmin(gaps), gaps.shape)
        merged = np.concatenate(
            [merged[: i + 1], piece[j:], piece[: j + 1], merged[i:]]
        )
    return merged


def mask_to_polygon(mask: np.ndarray, min_area: int = 0) -> list[float] | None:
    """Every external contour of a binary mask as one normalized YOLO polygon.

    Returns a flat ``[x0, y0, x1, y1, ...]`` list in ``[0, 1]`` — one polygon per
    instance — or None when no contour has at least 3 points and area >= ``min_area``
    (px). Converts a detection mask into a training label (§12).

    A label line is one polygon and an instance is routinely more than one piece: an
    animal's mask splits at a thin dark neck, a tail, a limb crossing the body. Keeping
    only the largest piece drops whichever extremity detached — and Ultralytics derives
    the label's *box* from the polygon it is handed (``ops.segments2boxes``), so the box
    shrinks with it. Pieces are therefore spliced into one ring rather than discarded.
    """
    import cv2

    h, w = mask.shape[:2]
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    scored = [(cv2.contourArea(c), c) for c in contours if len(c) >= 3]
    pieces = [
        c.reshape(-1, 2).astype(np.float64)
        for area, c in sorted(scored, key=lambda s: -s[0])
        if area >= min_area and area > 0
    ]
    if not pieces:
        return None
    return (_splice_pieces(pieces) / [w, h]).flatten().tolist()
