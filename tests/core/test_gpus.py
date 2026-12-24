"""``core/gpus.py``: the GPUs a process was given, and the devices it uses for them (#283).

**The class: two numberings read as one.** A GPU number a person types is the one
``nvidia-smi`` shows. PyTorch numbers the same GPUs its own way, and only the ones
``CUDA_VISIBLE_DEVICES`` lets a process see. Code that passed one kind of number where the
other was meant ran on the wrong card with nothing wrong at the line that did it, and only on
a computer whose two numberings differ. So every test of the conversion here gives a reading
whose ``nvidia-smi`` order is not the order PyTorch sees.

**Only a number a person named is converted.** A run that names no GPU uses its process's own
device 0, the first GPU the process can see. Converted too (found by UUID as ``nvidia-smi``'s
GPU 0), every default cuda run was refused at load time wherever a user, or a cluster's job
scheduler, had hidden GPU 0 with ``CUDA_VISIBLE_DEVICES``, where before the two numberings
were told apart it ran. So the tests of a run that names no GPU hide GPU 0, or put it second
in PyTorch's order, and a typed GPU 0 in the same setting is still refused.

**No test here reaches this computer's GPUs or imports torch.** The reading comes through
``DETAIL_GPU_STATE_FILE`` and PyTorch's device list is a stand-in
(``tests/gpu_readings.py``); the two variables a process is given its GPUs in are set and
removed per test.
"""

from __future__ import annotations

import os
import types

import psutil
import pytest

from detail.core import gpu_state
from detail.core import gpus
from detail.core.dataclasses import ComputeTarget
from detail.core.gpus import GrantedGpu
from tests import gpu_readings

_RULE_5 = (
    "this job asks for any free GPU but was given none; it must be started through the "
    "queue"
)


@pytest.fixture(autouse=True)
def _a_process_given_nothing(monkeypatch):
    """What every test starts from: no GPUs given, none hidden, not started by the queue."""
    for name in ("CUDA_VISIBLE_DEVICES", "DETAIL_GPUS", gpus.QUEUE_ENTRY_ENV):
        monkeypatch.delenv(name, raising=False)


def _given(monkeypatch, visible: str, numbers: str) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    monkeypatch.setenv("DETAIL_GPUS", numbers)


def _cuda(indices=None, *, any_free_gpu=False) -> ComputeTarget:
    return ComputeTarget("cuda", indices, None, None, any_free_gpu=any_free_gpu)


# --- the two variables ---------------------------------------------------------------- #


def test_the_queues_variable_is_named_detail_queue_entry():
    assert gpus.QUEUE_ENTRY_ENV == "DETAIL_QUEUE_ENTRY"


def test_grant_env_gives_uuids_and_numbers_in_the_order_given():
    granted = [
        GrantedGpu(2, "GPU-bbbb", "NVIDIA RTX A6000"),
        GrantedGpu(0, "GPU-aaaa", "NVIDIA RTX A4000"),
    ]
    assert gpus.grant_env(granted) == {
        "CUDA_VISIBLE_DEVICES": "GPU-bbbb,GPU-aaaa",
        "DETAIL_GPUS": "2,0",
    }


def test_grant_env_is_empty_for_no_gpu_and_for_the_mps_gpu():
    assert gpus.grant_env([]) == {}
    assert gpus.grant_env([GrantedGpu(0, "mps", "Apple GPU")]) == {}


def test_a_process_given_gpus_reads_them_back(monkeypatch):
    _given(monkeypatch, "GPU-a,GPU-b", "2,0")
    assert gpus.given_gpus() == ["GPU-a", "GPU-b"]
    assert gpus.given_devices() == [0, 1]


def test_what_grant_env_builds_is_what_given_gpus_reads(monkeypatch):
    granted = [GrantedGpu(2, "GPU-bbbb", "b"), GrantedGpu(0, "GPU-aaaa", "a")]
    for name, value in gpus.grant_env(granted).items():
        monkeypatch.setenv(name, value)
    assert gpus.given_gpus() == ["GPU-bbbb", "GPU-aaaa"]
    assert gpus.given_devices() == [0, 1]


def test_a_users_own_cuda_visible_devices_is_not_a_grant(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-a,GPU-b")
    assert gpus.given_gpus() is None
    assert gpus.given_devices() is None


def test_nothing_set_is_nothing_given():
    assert gpus.given_gpus() is None
    assert gpus.given_devices() is None


# --- pinning a pool child ------------------------------------------------------------- #


def test_pin_child_takes_the_given_uuid_at_that_position(monkeypatch):
    _given(monkeypatch, "GPU-a,GPU-b", "2,0")
    gpus.pin_child(1)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-b"


def test_pin_child_with_nothing_set_names_the_device_by_its_number():
    gpus.pin_child(3)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "3"


def test_pin_child_takes_the_entry_of_a_list_the_user_set(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    gpus.pin_child(1)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "5"


def test_pin_child_refuses_a_position_the_list_does_not_have(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    with pytest.raises(ValueError) as refused:
        gpus.pin_child(2)
    assert str(refused.value) == (
        "CUDA_VISIBLE_DEVICES is '3,5', which lets this process see 2 GPU(s); it has no "
        "device 2"
    )
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "3,5"


# --- the devices a job spreads over --------------------------------------------------- #


def test_devices_for_given_gpus_are_their_positions(monkeypatch, tmp_path):
    """Whatever the job lists: the process sees only what it was given. Neither the
    reading nor PyTorch is asked."""
    gpu_readings.use(monkeypatch, tmp_path, state="unreadable", error="GPU is lost")
    gpu_readings.pytorch_must_not_be_asked(monkeypatch)
    _given(monkeypatch, "GPU-a,GPU-b", "2,0")
    assert gpus.devices_for(_cuda([2, 0])) == [0, 1]
    assert gpus.devices_for(_cuda()) == [0, 1]
    assert gpus.devices_for(_cuda(any_free_gpu=True)) == [0, 1]


def test_devices_for_listed_gpus_are_their_cuda_ordinals(monkeypatch, tmp_path):
    """``nvidia-smi`` numbers three GPUs 0, 1, 2 and PyTorch sees them as 2, 0, 1 (the
    fastest first): GPU 1 is this process's device 2, and GPU 2 its device 0."""
    gpu_readings.use(
        monkeypatch,
        tmp_path,
        gpu_readings.gpu(0),
        gpu_readings.gpu(1),
        gpu_readings.gpu(2),
    )
    gpu_readings.visible_to_pytorch(monkeypatch, 2, 0, 1)
    assert gpus.devices_for(_cuda([1, 2])) == [2, 0]
    assert gpus.devices_for(_cuda([0])) == [1]


_GPU_0_HIDDEN = (
    "GPU 0 is not visible to this process: PyTorch sees 1 of this computer's 2 GPUs. "
    "Check CUDA_VISIBLE_DEVICES, or see `detail doctor`."
)


def test_devices_for_no_gpu_named_is_the_process_own_device_0(monkeypatch, tmp_path):
    """**The one place a process's own numbering decides.** A run that names no GPU (the
    default, an old ``null``, an empty list) uses the first GPU its process can see. Here
    PyTorch sees ``nvidia-smi``'s GPU 1 first: found by UUID, GPU 0 would be device 1.
    """
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0), gpu_readings.gpu(1))
    gpu_readings.visible_to_pytorch(monkeypatch, 1, 0)
    assert gpus.devices_for(_cuda(None)) == [0]
    assert gpus.devices_for(_cuda([])) == [0]
    assert gpus.devices_for(_cuda([0])) == [1]  # a number a person named: by UUID


def test_devices_for_no_gpu_named_works_when_gpu_0_is_hidden(monkeypatch, tmp_path):
    """``CUDA_VISIBLE_DEVICES`` set by the user, or by a cluster's scheduler, so that
    programs see GPU 1 alone. A run that names no GPU runs on it. A typed GPU 0 is refused
    with the message that says where to look, and a typed GPU 1 is the one device."""
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0), gpu_readings.gpu(1))
    gpu_readings.visible_to_pytorch(monkeypatch, 1)
    assert gpus.devices_for(_cuda(None)) == [0]
    assert gpus.devices_for(_cuda([])) == [0]
    with pytest.raises(ValueError) as refused:
        gpus.devices_for(_cuda([0]))
    assert str(refused.value) == _GPU_0_HIDDEN
    assert gpus.devices_for(_cuda([1])) == [0]


def test_devices_for_no_gpu_named_asks_neither_pytorch_nor_the_reading(
    monkeypatch, tmp_path
):
    """No conversion: the computer's GPUs are not read (the seam names a file that is not
    there, which any read refuses) and PyTorch is not asked for its devices."""
    gpu_readings.pytorch_must_not_be_asked(monkeypatch)
    monkeypatch.setenv(gpu_state.STATE_FILE_ENV, str(tmp_path / "not_there.json"))
    with pytest.raises(ValueError, match="DETAIL_GPU_STATE_FILE"):
        gpu_state.read_gpus()
    assert gpus.devices_for(_cuda(None)) == [0]
    assert gpus.devices_for(_cuda([])) == [0]


def test_no_gpu_named_and_any_free_gpu_unread_are_the_same_device_0(
    monkeypatch, tmp_path
):
    """ "Device 0" has one meaning: a run that names no GPU, and a run asked for any free
    GPU on a computer whose GPUs cannot be read, both get the process's own device 0.
    Before, the first was ``nvidia-smi``'s GPU 0 by UUID and the second the process's own,
    and the two differed wherever the numberings do."""
    gpu_readings.use(monkeypatch, tmp_path, state="unreadable", error="GPU is lost")
    gpu_readings.pytorch_must_not_be_asked(monkeypatch)
    assert gpus.devices_for(_cuda(None)) == gpus.devices_for(_cuda(any_free_gpu=True))
    assert gpus.devices_for(_cuda(None)) == [0]


def test_devices_for_a_gpu_the_process_cannot_see_is_refused(monkeypatch, tmp_path):
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0), gpu_readings.gpu(1))
    gpu_readings.visible_to_pytorch(monkeypatch, 0)
    with pytest.raises(ValueError) as refused:
        gpus.devices_for(_cuda([0, 1]))
    assert str(refused.value) == (
        "GPU 1 is not visible to this process: PyTorch sees 1 of this computer's 2 GPUs. "
        "Check CUDA_VISIBLE_DEVICES, or see `detail doctor`."
    )


@pytest.mark.parametrize("backend", ["cpu", "mps"])
def test_devices_for_another_backend_is_empty(backend, monkeypatch):
    gpu_readings.pytorch_must_not_be_asked(monkeypatch)
    assert gpus.devices_for(ComputeTarget(backend, None, None, None)) == []


def test_devices_for_any_free_gpu_is_the_one_gpu_the_process_picks(
    monkeypatch, tmp_path
):
    """Rule 4: GPU 0 is in use by another program and GPU 2 has the most free memory, so
    GPU 2 is picked. PyTorch sees the GPUs as 1, 2, 0, so GPU 2 is its device 1: not
    device 0 (nothing picked) and not device 2 (the number passed on as it is)."""
    gpu_readings.use(
        monkeypatch,
        tmp_path,
        gpu_readings.gpu(0, used=40 * gpu_readings.GIB),
        gpu_readings.gpu(1, used=2 * gpu_readings.GIB),
        gpu_readings.gpu(2),
    )
    gpu_readings.visible_to_pytorch(monkeypatch, 1, 2, 0)
    assert gpus.devices_for(_cuda(any_free_gpu=True)) == [1]


def test_devices_for_any_free_gpu_counts_this_process_memory_as_its_own(
    monkeypatch, tmp_path
):
    """The GPU this process already holds a model on is still free to it: its own memory
    is subtracted. Counted as another program's, both GPUs would be in use and GPU 0, with
    more memory left, would be picked."""
    mine = (os.getpid(), 20 * gpu_readings.GIB)
    gpu_readings.use(
        monkeypatch,
        tmp_path,
        gpu_readings.gpu(0, used=6 * gpu_readings.GIB),
        gpu_readings.gpu(1, used=20 * gpu_readings.GIB, processes=(mine,)),
    )
    gpu_readings.visible_to_pytorch(monkeypatch, 0, 1)
    assert gpus.devices_for(_cuda(any_free_gpu=True)) == [1]


def test_devices_for_any_free_gpu_is_device_0_when_the_gpus_cannot_be_read(
    monkeypatch, tmp_path
):
    gpu_readings.use(monkeypatch, tmp_path, state="unreadable", error="GPU is lost")
    gpu_readings.pytorch_must_not_be_asked(monkeypatch)
    assert gpus.devices_for(_cuda(any_free_gpu=True)) == [0]


def test_devices_for_any_free_gpu_in_a_process_the_queue_started_is_refused(
    monkeypatch, tmp_path
):
    """Rule 5: the queue gives such a process its GPUs. One that has none was started
    wrongly, and it must not pick for itself."""
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0), gpu_readings.gpu(1))
    gpu_readings.pytorch_must_not_be_asked(monkeypatch)
    monkeypatch.setenv(gpus.QUEUE_ENTRY_ENV, "entry_0007")
    with pytest.raises(ValueError) as refused:
        gpus.devices_for(_cuda(any_free_gpu=True))
    assert str(refused.value) == _RULE_5


def test_a_process_the_queue_started_still_uses_the_gpus_it_names(
    monkeypatch, tmp_path
):
    """Rule 5 is about "any free GPU" alone: listed GPUs, and a run that names none,
    need no grant."""
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0), gpu_readings.gpu(1))
    gpu_readings.visible_to_pytorch(monkeypatch, 1, 0)
    monkeypatch.setenv(gpus.QUEUE_ENTRY_ENV, "entry_0007")
    assert gpus.devices_for(_cuda([1])) == [0]
    assert gpus.devices_for(_cuda([0])) == [1]
    assert gpus.devices_for(_cuda()) == [0]


def test_own_pids_are_this_process_and_every_process_it_started(monkeypatch):
    class _ThisProcess:
        def children(self, recursive=False):
            assert recursive, "a pool child's own children hold GPU memory too"
            return [types.SimpleNamespace(pid=501), types.SimpleNamespace(pid=502)]

    monkeypatch.setattr(psutil, "Process", _ThisProcess)
    assert gpus._own_pids() == frozenset({os.getpid(), 501, 502})


def test_own_pids_are_this_process_alone_when_its_children_cannot_be_listed(
    monkeypatch,
):
    class _ThisProcess:
        def children(self, recursive=False):
            raise psutil.AccessDenied(os.getpid())

    monkeypatch.setattr(psutil, "Process", _ThisProcess)
    assert gpus._own_pids() == frozenset({os.getpid()})


def test_own_pids_of_the_real_process_hold_its_own_pid():
    assert os.getpid() in gpus._own_pids()


# --- and back: the number a record holds and a person reads ---------------------------- #


def test_recorded_number_is_nvidia_smis_for_a_device_of_this_process(
    monkeypatch, tmp_path
):
    gpu_readings.use(monkeypatch, tmp_path, *(gpu_readings.gpu(n) for n in range(3)))
    gpu_readings.visible_to_pytorch(monkeypatch, 2, 0)
    assert [gpus.recorded_number(device) for device in (0, 1)] == [2, 0]


def test_recorded_number_where_the_gpus_cannot_be_read(monkeypatch, tmp_path):
    gpu_readings.use(monkeypatch, tmp_path, state="unreadable", error="Unknown Error")
    gpu_readings.pytorch_must_not_be_asked(monkeypatch)
    assert gpus.recorded_number(1) == 1
    assert gpus.recorded_number(0, unread=3) == 3  # a pool worker: its parent's number


@pytest.mark.parametrize(
    ("device", "shown"),
    [("0", "GPU 2"), ("0,1", "GPU 2, GPU 0"), ("mps", "mps"), ("cpu", "cpu")],
)
def test_shown_device_is_what_a_person_reads(monkeypatch, tmp_path, device, shown):
    gpu_readings.use(monkeypatch, tmp_path, *(gpu_readings.gpu(n) for n in range(3)))
    gpu_readings.visible_to_pytorch(monkeypatch, 2, 0)
    assert gpus.shown_device(device) == shown
