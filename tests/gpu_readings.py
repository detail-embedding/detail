"""A computer's GPUs for a test, given through ``gpu_state``'s test seam (#283).

**No test reads this computer's GPUs.** ``tests/conftest.py`` points
``DETAIL_GPU_STATE_FILE`` at :data:`NO_NVIDIA_DRIVER` for the whole session, so the suite
gives the same result on a computer with GPUs and on one with none. A test that needs GPUs
writes its own reading with :func:`use`, and a test that needs PyTorch's side of the one
numbering (``utils.cuda_ordinals``) names the devices its process would see with
:func:`visible_to_pytorch`. No test imports torch or asks NVML for either.
"""

from __future__ import annotations

import json
import pathlib

from detail.core import gpu_state

GIB = 2**30

#: What every test reads unless it sets its own file: a computer with no NVIDIA driver
#: library, which is what CI is.
NO_NVIDIA_DRIVER = {
    "state": "none",
    "error": "no NVIDIA driver library (NVML) was found",
    "gpus": [],
}


def uuid(index: int) -> str:
    """The UUID of stand-in GPU ``index``, as ``nvidia-smi -L`` would print it."""
    return f"GPU-{index:08x}-d72c-4106-c12f-20bd9faed9f6"


def torch_uuid(index: int) -> str:
    """The same GPU's UUID as PyTorch writes it: no ``GPU-`` prefix."""
    return uuid(index).removeprefix("GPU-")


def gpu(
    index: int,
    *,
    name: str = "NVIDIA RTX A6000",
    total: int = 48 * GIB,
    used: int = 0,
    display: int | None = 0,
    processes: tuple[tuple[int, int | None], ...] = (),
) -> dict:
    """One GPU of a state file; ``processes`` are ``(pid, used_memory_bytes)``."""
    return {
        "index": index,
        "uuid": uuid(index),
        "name": name,
        "memory_total_bytes": total,
        "memory_used_bytes": used,
        "display_memory_bytes": display,
        "compute_processes": [
            {"pid": pid, "used_memory_bytes": memory} for pid, memory in processes
        ],
    }


def write(
    path: pathlib.Path, *gpus: dict, state: str = "read", error: str | None = None
) -> pathlib.Path:
    """Write a reading of ``gpus`` (``READ`` unless ``state`` says otherwise) to ``path``."""
    path.write_text(
        json.dumps({"state": state, "error": error, "gpus": list(gpus)}),
        encoding="utf-8",
    )
    return path


def use(
    monkeypatch,
    tmp_path: pathlib.Path,
    *gpus: dict,
    state: str = "read",
    error: str | None = None,
) -> pathlib.Path:
    """Make ``gpus`` this test's computer: write the reading and point the seam at it."""
    path = write(tmp_path / "gpus.json", *gpus, state=state, error=error)
    monkeypatch.setenv(gpu_state.STATE_FILE_ENV, str(path))
    return path


def visible_to_pytorch(monkeypatch, *indices: int) -> None:
    """Stand in for the CUDA devices this process sees: PyTorch's device ``i`` is the
    stand-in GPU ``nvidia-smi`` numbers ``indices[i]``. Patched at the point of use, the
    one function that asks torch."""
    uuids = [torch_uuid(index) for index in indices]
    monkeypatch.setattr("detail.core.utils._visible_cuda_uuids", lambda: list(uuids))


def pytorch_must_not_be_asked(monkeypatch) -> None:
    """Fail the test if anything asks PyTorch which devices this process sees."""

    def _asked():
        raise AssertionError("PyTorch was asked for its devices")

    monkeypatch.setattr("detail.core.utils._visible_cuda_uuids", _asked)
