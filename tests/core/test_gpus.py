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

**A GPU the user hid is still handed out.** The queue's scheduler reads every GPU the
driver lists, so a ``CUDA_VISIBLE_DEVICES`` the user set would not limit a queued run
unless the process the user started puts it into what its runs may be given
(``allowed_gpus``, #285). Each rule of how the variable is read has its case below, and
each refusal its exact sentence: a guess here runs a job on a GPU the user kept free.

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
from detail.core import utils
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
    for name in (
        "CUDA_VISIBLE_DEVICES",
        "CUDA_DEVICE_ORDER",
        "DETAIL_GPUS",
        gpus.QUEUE_ENTRY_ENV,
    ):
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


# --- a process the queue did not start picks among the GPUs it can use (#285) -------- #
def _picks_noted(monkeypatch) -> list:
    """Note what the pick is asked to choose among, and let it choose."""
    asked: list = []
    pick = utils.pick_free_gpu

    def noting(own_pids, *, among=None):
        asked.append(among)
        return pick(own_pids, among=among)

    monkeypatch.setattr("detail.core.utils.pick_free_gpu", noting)
    return asked


def test_devices_for_any_free_gpu_never_picks_a_gpu_the_user_hid(monkeypatch, tmp_path):
    """``CUDA_VISIBLE_DEVICES=1`` on a computer with two idle GPUs. Of every GPU the
    driver lists, GPU 0 is the pick (the lowest number on a tie), and this process
    cannot use it: a tool the queue did not start failed with "GPU 0 is not visible to
    this process", where before "any free GPU" was the default it ran on the one GPU
    it could see. The pick is among the GPUs the variable names."""
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0), gpu_readings.gpu(1))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    gpu_readings.visible_to_pytorch(monkeypatch, 1)
    assert gpus.devices_for(_cuda(any_free_gpu=True)) == [0]  # GPU 1, its device 0


def test_devices_for_any_free_gpu_picks_the_emptiest_gpu_the_user_left_visible(
    monkeypatch, tmp_path
):
    """Two of three GPUs are visible, and the hidden one is the emptiest. Of GPU 2 and
    GPU 1, GPU 1 has more memory free. PyTorch sees them in the variable's order, so
    GPU 1 is this process's device 1."""
    gib = gpu_readings.GIB
    gpu_readings.use(
        monkeypatch,
        tmp_path,
        gpu_readings.gpu(0),
        gpu_readings.gpu(1, used=1 * gib),
        gpu_readings.gpu(2, used=4 * gib),
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,1")
    gpu_readings.visible_to_pytorch(monkeypatch, 2, 1)
    asked = _picks_noted(monkeypatch)
    assert gpus.devices_for(_cuda(any_free_gpu=True)) == [1]
    assert asked == [[2, 1]]


def test_devices_for_any_free_gpu_with_no_variable_picks_among_every_gpu(
    monkeypatch, tmp_path
):
    gib = gpu_readings.GIB
    gpu_readings.use(
        monkeypatch,
        tmp_path,
        gpu_readings.gpu(0, used=4 * gib),
        gpu_readings.gpu(1, used=1 * gib),
        gpu_readings.gpu(2),
    )
    gpu_readings.visible_to_pytorch(monkeypatch, 0, 1, 2)
    asked = _picks_noted(monkeypatch)
    assert gpus.devices_for(_cuda(any_free_gpu=True)) == [2]
    assert asked == [None]  # no limit


def test_a_process_given_gpus_uses_them_and_picks_nothing(monkeypatch, tmp_path):
    """A grant is untouched: with ``DETAIL_GPUS`` set the variable is what the queue
    gave, and the process uses all of it, whichever GPU is the emptiest."""
    gib = gpu_readings.GIB
    gpu_readings.use(
        monkeypatch,
        tmp_path,
        gpu_readings.gpu(0),
        gpu_readings.gpu(1, used=30 * gib),
        gpu_readings.gpu(2, used=30 * gib),
    )
    gpu_readings.pytorch_must_not_be_asked(monkeypatch)
    _given(monkeypatch, f"{gpu_readings.uuid(2)},{gpu_readings.uuid(1)}", "2,1")
    asked = _picks_noted(monkeypatch)
    assert gpus.devices_for(_cuda(any_free_gpu=True)) == [0, 1]
    assert asked == []


def test_a_tool_uses_its_own_first_device_where_the_limit_cannot_be_worked_out(
    monkeypatch, tmp_path
):
    """Numbers on GPUs of different models, without ``CUDA_DEVICE_ORDER=PCI_BUS_ID``:
    only CUDA can say which GPUs they mean. A launch is refused, since it can say what
    to set. A process the queue did not start is not: it uses the first GPU it can
    see, as before "any free GPU" was the default, and asks neither the pick nor
    PyTorch."""
    _two_models(monkeypatch, tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    gpu_readings.pytorch_must_not_be_asked(monkeypatch)
    asked = _picks_noted(monkeypatch)
    assert gpus.devices_for(_cuda(any_free_gpu=True)) == [0]
    assert asked == []
    with pytest.raises(ValueError, match="GPUs are of different models"):
        gpus.allowed_gpus(_cuda(any_free_gpu=True))  # the launch is still refused


@pytest.mark.parametrize(
    "value",
    ["", "7", "none", "1,1", "MIG-GPU-00000001-d72c-4106-c12f-20bd9faed9f6/1/0"],
)
def test_a_tool_uses_its_own_first_device_where_the_variable_names_no_gpu(
    value, monkeypatch, tmp_path
):
    """The variable names no GPU the queue could hand out. The tool is given its own
    device 0, and CUDA says what it says for that variable: the pick never names a
    GPU the variable does not."""
    _three_of_one_model(monkeypatch, tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", value)
    gpu_readings.pytorch_must_not_be_asked(monkeypatch)
    asked = _picks_noted(monkeypatch)
    assert gpus.devices_for(_cuda(any_free_gpu=True)) == [0]
    assert asked == []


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


# --- the free GPU among some: what Choose another GPU ticks (#287) --------------------- #
def test_the_pick_among_some_gpus_is_the_free_one_of_those_alone(monkeypatch, tmp_path):
    """The window an interactive tool opens when it runs out of memory on GPU 1 asks
    for the free GPU among the others. GPU 1 is the emptiest of the three and is not
    among them; of GPU 0 and GPU 2, GPU 2 has more memory free."""
    gib = gpu_readings.GIB
    gpu_readings.use(
        monkeypatch,
        tmp_path,
        gpu_readings.gpu(0, used=40 * gib),
        gpu_readings.gpu(1),
        gpu_readings.gpu(2, used=4 * gib),
    )
    asked = _picks_noted(monkeypatch)
    assert gpus.pick_free_gpu_among([0, 2]) == 2
    assert asked == [[0, 2]]
    assert gpus.pick_free_gpu_among([0]) == 0
    assert gpus.pick_free_gpu_among([]) is None


def test_the_pick_among_some_gpus_counts_this_process_memory_as_its_own(
    monkeypatch, tmp_path
):
    """The tool that just ran out is this process. Its own memory on a GPU does not
    make that GPU another program's, as for the pick a tool makes when it starts."""
    gib = gpu_readings.GIB
    gpu_readings.use(
        monkeypatch,
        tmp_path,
        gpu_readings.gpu(0, used=30 * gib, processes=((os.getpid(), 30 * gib),)),
        gpu_readings.gpu(1),
        gpu_readings.gpu(2, used=20 * gib, processes=((4242, 20 * gib),)),
    )
    assert gpus.pick_free_gpu_among([0, 2]) == 0


def test_the_pick_among_some_gpus_never_names_one_the_user_hid(monkeypatch, tmp_path):
    """``CUDA_VISIBLE_DEVICES=1,0`` hides GPU 2, the emptiest of the others: a tool run
    again there would be refused when its model loads. The pick is GPU 0."""
    gib = gpu_readings.GIB
    gpu_readings.use(
        monkeypatch,
        tmp_path,
        gpu_readings.gpu(0, used=40 * gib),
        gpu_readings.gpu(1),
        gpu_readings.gpu(2),
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")
    assert gpus.pick_free_gpu_among([0, 2]) == 0
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert gpus.pick_free_gpu_among([0, 2]) is None  # no other GPU it can use


def test_the_pick_among_some_gpus_is_among_all_of_them_where_the_limit_cannot_be_told(
    monkeypatch, tmp_path
):
    """Numbers on GPUs of different models: which GPUs the variable names cannot be
    worked out here (a launch is refused for it). A tool is not: the pick is made among
    every GPU it was asked about, and the model's load refuses a hidden one itself."""
    _two_models(monkeypatch, tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    with pytest.raises(ValueError):
        gpus.user_visible_gpus()
    assert gpus.pick_free_gpu_among([1, 2]) == 1


def test_the_pick_among_some_gpus_is_none_where_the_gpus_cannot_be_read():
    """The suite's default reading: no NVIDIA driver library."""
    assert gpus.pick_free_gpu_among([0, 2]) is None


# --- which GPUs a step may be given (#285) -------------------------------------------- #
def _three_of_one_model(monkeypatch, tmp_path) -> None:
    gpu_readings.use(monkeypatch, tmp_path, *(gpu_readings.gpu(n) for n in (0, 1, 2)))


def _two_models(monkeypatch, tmp_path) -> None:
    gpu_readings.use(
        monkeypatch,
        tmp_path,
        gpu_readings.gpu(0, name="NVIDIA RTX A6000"),
        gpu_readings.gpu(1, name="NVIDIA GeForce RTX 2080 Ti"),
        gpu_readings.gpu(2, name="NVIDIA GeForce RTX 2080 Ti"),
    )


@pytest.mark.parametrize(
    "compute, allowed",
    [
        (_cuda(any_free_gpu=True), "any"),
        (_cuda([2, 0]), [2, 0]),
        # A record made before the queue names no GPU, which the queue reads as GPU 0.
        (_cuda(None), [0]),
        (_cuda([]), [0]),
        (ComputeTarget("mps", None, None, None), ["mps"]),
        (ComputeTarget("cpu", None, None, None), []),
        (None, []),
    ],
    ids=[
        "any free GPU",
        "numbers",
        "no GPU named",
        "none listed",
        "mps",
        "cpu",
        "none",
    ],
)
def test_allowed_gpus_has_five_answers(compute, allowed, monkeypatch, tmp_path):
    _three_of_one_model(monkeypatch, tmp_path)
    assert gpus.allowed_gpus(compute) == allowed


def test_allowed_gpus_of_a_step_that_needs_no_gpu_never_reads_the_variable(
    monkeypatch, tmp_path
):
    """A refusal is for a step that needs a GPU. Work on the CPU, and on a Mac's GPU,
    is added whatever the variable holds."""
    _two_models(monkeypatch, tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")  # a number: refused for cuda here
    assert gpus.allowed_gpus(ComputeTarget("cpu", None, None, None)) == []
    assert gpus.allowed_gpus(ComputeTarget("mps", None, None, None)) == ["mps"]
    assert gpus.allowed_gpus(None) == []


def test_with_no_variable_set_nothing_is_hidden(monkeypatch, tmp_path):
    _three_of_one_model(monkeypatch, tmp_path)
    assert gpus.user_visible_gpus() is None


def test_a_grant_is_no_limit(monkeypatch, tmp_path):
    """With ``DETAIL_GPUS`` set the variable is the GPUs the queue gave this process (a
    coordinator that adds a run), not something the user hid."""
    _three_of_one_model(monkeypatch, tmp_path)
    _given(monkeypatch, gpu_readings.uuid(1), "1")
    assert gpus.user_visible_gpus() is None
    assert gpus.allowed_gpus(_cuda(any_free_gpu=True)) == "any"
    assert gpus.allowed_gpus(_cuda([0])) == [0]


@pytest.mark.parametrize(
    "state, error",
    [
        ("skipped", None),  # every Mac
        ("none", "no NVIDIA driver library (NVML) was found"),
        ("unreadable", "the driver did not answer"),
    ],
)
def test_no_limit_is_read_where_the_gpus_cannot_be_read(
    state, error, monkeypatch, tmp_path
):
    gpu_readings.use(monkeypatch, tmp_path, state=state, error=error)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert gpus.user_visible_gpus() is None
    assert gpus.allowed_gpus(_cuda(any_free_gpu=True)) == "any"


def test_numbers_name_nvidia_smis_gpus_when_every_gpu_is_one_model(
    monkeypatch, tmp_path
):
    _three_of_one_model(monkeypatch, tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", " 2, 0 ")
    assert gpus.user_visible_gpus() == [2, 0]


def test_numbers_name_nvidia_smis_gpus_under_pci_bus_order(monkeypatch, tmp_path):
    _two_models(monkeypatch, tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,1")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    assert gpus.user_visible_gpus() == [2, 1]


@pytest.mark.parametrize("order", [None, "FASTEST_FIRST"])
def test_numbers_on_gpus_of_different_models_are_refused_not_guessed(
    order, monkeypatch, tmp_path
):
    """CUDA's own numbers put the fastest GPU first, and only a process that starts
    CUDA can say which GPUs they mean."""
    _two_models(monkeypatch, tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    if order is not None:
        monkeypatch.setenv("CUDA_DEVICE_ORDER", order)
    for compute in (_cuda(any_free_gpu=True), _cuda([1]), _cuda(None)):
        with pytest.raises(ValueError) as refused:
            gpus.allowed_gpus(compute)
        assert str(refused.value) == (
            "CUDA_VISIBLE_DEVICES is 0,1 and this computer's GPUs are of different "
            "models, so Detail cannot tell which GPUs those numbers mean. Set "
            "CUDA_DEVICE_ORDER=PCI_BUS_ID as well, or name the GPUs by UUID "
            "(nvidia-smi -L)."
        )


def test_uuids_name_their_gpus_whatever_the_models_and_the_order(monkeypatch, tmp_path):
    """As ``nvidia-smi -L`` prints one, without ``GPU-`` in front, in another letter
    case, or only its start, where that fits a single GPU."""
    _two_models(monkeypatch, tmp_path)
    whole = gpu_readings.uuid(2)
    bare = gpu_readings.uuid(0).removeprefix("GPU-").upper()
    start = gpu_readings.uuid(1)[: len("GPU-00000001")]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", f"{whole},{bare},{start}")
    assert gpus.user_visible_gpus() == [2, 0, 1]


@pytest.mark.parametrize(
    "value, named",
    [
        ("1,7,0", [1]),  # 7 is no GPU of this computer
        ("1,-1,0", [1]),
        ("1,,0", [1]),
        ("1,GPU-0000000,0", [1]),  # the start of all three: it fits no single GPU
        ("1,GPU-,0", [1]),
        ("1,MIG-GPU-00000000/1/0,0", [1]),  # a MIG device after a GPU ends the reading
        ("", []),
        ("none", []),
        ("7", []),
    ],
)
def test_entries_are_read_up_to_the_first_that_names_no_gpu(
    value, named, monkeypatch, tmp_path
):
    _three_of_one_model(monkeypatch, tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", value)
    assert gpus.user_visible_gpus() == named


@pytest.mark.parametrize(
    "value",
    ["2,2,0", "2,0,2", f"1,{gpu_readings.uuid(1)}", "0,GPU-00000000"],
)
def test_a_gpu_named_twice_shows_no_gpu_as_under_cuda(value, monkeypatch, tmp_path):
    """CUDA refuses a variable that names one GPU twice, wherever the second naming
    is, and a process under it sees no GPU (measured: ``0,0``, ``1,1,0`` and ``0,1,0``
    each give a device count of 0). So the variable names none here either: read up to
    the repeat, a run would be queued for a GPU that its own process cannot see."""
    _three_of_one_model(monkeypatch, tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", value)
    assert gpus.user_visible_gpus() == []
    with pytest.raises(ValueError) as refused:
        gpus.allowed_gpus(_cuda(any_free_gpu=True))
    assert str(refused.value) == (
        f"CUDA_VISIBLE_DEVICES ({value}) hides every GPU of this computer from "
        "Detail. Start Detail without that variable, or choose the CPU."
    )


@pytest.mark.parametrize(
    "value",
    [
        "MIG-GPU-00000001-d72c-4106-c12f-20bd9faed9f6/1/0",  # the older form
        "MIG-41b44c58-d72c-4106-c12f-20bd9faed9f6",  # a MIG device's own UUID
        " mig-41b44c58-d72c-4106-c12f-20bd9faed9f6 ,0",
    ],
)
def test_a_mig_device_first_is_refused_in_its_own_words(value, monkeypatch, tmp_path):
    """A MIG device is a slice of a GPU. The queue hands out whole GPUs, so it cannot
    give that slice to a run, and "hides every GPU" would be the wrong sentence: the
    user hid nothing."""
    _three_of_one_model(monkeypatch, tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", value)
    for compute in (_cuda(any_free_gpu=True), _cuda([0]), _cuda(None)):
        with pytest.raises(ValueError) as refused:
            gpus.allowed_gpus(compute)
        assert str(refused.value) == (
            f"CUDA_VISIBLE_DEVICES ({value}) names a MIG device, which Detail's queue "
            "cannot hand out. Start Detail without that variable, or choose the CPU."
        )
    with pytest.raises(ValueError, match="names a MIG device"):
        gpus.user_visible_gpus()
    # Work that needs no GPU is added all the same.
    assert gpus.allowed_gpus(ComputeTarget("cpu", None, None, None)) == []


def test_any_free_gpu_becomes_the_gpus_the_variable_names_in_its_order(
    monkeypatch, tmp_path
):
    _three_of_one_model(monkeypatch, tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,1")
    assert gpus.allowed_gpus(_cuda(any_free_gpu=True)) == [2, 1]


def test_a_run_that_names_no_gpu_gets_the_first_the_variable_names(
    monkeypatch, tmp_path
):
    """In place of GPU 0: the first GPU a process under that variable could see."""
    _three_of_one_model(monkeypatch, tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,1")
    assert gpus.allowed_gpus(_cuda(None)) == [2]


def test_named_gpus_the_variable_lets_through_are_kept_as_named(monkeypatch, tmp_path):
    _three_of_one_model(monkeypatch, tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,1")
    assert gpus.allowed_gpus(_cuda([1, 2])) == [1, 2]


def test_a_named_gpu_the_variable_leaves_out_is_refused(monkeypatch, tmp_path):
    _three_of_one_model(monkeypatch, tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,1")
    with pytest.raises(ValueError) as refused:
        gpus.allowed_gpus(_cuda([1, 0]))
    assert str(refused.value) == (
        "GPU 0 is hidden from Detail by CUDA_VISIBLE_DEVICES (2,1). Choose one of GPU "
        "1, 2, or start Detail without that variable."
    )


@pytest.mark.parametrize("value", ["", "7", "none"])
def test_a_variable_that_names_no_gpu_of_this_computer_refuses_every_gpu_launch(
    value, monkeypatch, tmp_path
):
    _three_of_one_model(monkeypatch, tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", value)
    for compute in (_cuda(any_free_gpu=True), _cuda([0]), _cuda(None)):
        with pytest.raises(ValueError) as refused:
            gpus.allowed_gpus(compute)
        assert str(refused.value) == (
            f"CUDA_VISIBLE_DEVICES ({value}) hides every GPU of this computer from "
            "Detail. Start Detail without that variable, or choose the CPU."
        )
    # Work that needs no GPU is added all the same.
    assert gpus.allowed_gpus(ComputeTarget("cpu", None, None, None)) == []


# --- the GPUs a worker records in its job.json (#285) --------------------------------- #
def test_a_worker_records_the_gpus_it_was_given_with_their_names(monkeypatch, tmp_path):
    _two_models(monkeypatch, tmp_path)
    _given(monkeypatch, f"{gpu_readings.uuid(2)},{gpu_readings.uuid(0)}", "2,0")
    assert gpus.job_gpus("cuda") == [
        {
            "index": 2,
            "uuid": gpu_readings.uuid(2),
            "name": "NVIDIA GeForce RTX 2080 Ti",
        },
        {"index": 0, "uuid": gpu_readings.uuid(0), "name": "NVIDIA RTX A6000"},
    ]


def test_a_worker_given_gpus_it_cannot_read_records_them_without_a_name(monkeypatch):
    _given(monkeypatch, gpu_readings.uuid(1), "1")  # the session's reading: no driver
    assert gpus.job_gpus("cuda") == [
        {"index": 1, "uuid": gpu_readings.uuid(1), "name": ""}
    ]


@pytest.mark.parametrize("backend", ["cpu", "cuda", None])
def test_a_worker_given_no_gpu_records_none(backend, monkeypatch):
    """Also under a ``CUDA_VISIBLE_DEVICES`` the user set: it is no grant."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", gpu_readings.uuid(0))
    assert gpus.job_gpus(backend) == []


def test_a_worker_on_a_macs_gpu_records_the_one_mps_entry():
    assert gpus.job_gpus("mps") == [{"index": 0, "uuid": "mps", "name": "Apple GPU"}]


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


def test_recorded_number_of_a_process_given_gpus_is_the_one_it_was_given(
    monkeypatch, tmp_path
):
    """The queue gave this process GPU 3 and GPU 1, in that order, and by the time a
    part is recorded the GPUs cannot be read. The numbers are still known: they came
    with the grant. Read off the process's own count, a part on GPU 3 was recorded on
    GPU 0."""
    gpu_readings.use(monkeypatch, tmp_path, state="unreadable", error="Unknown Error")
    gpu_readings.pytorch_must_not_be_asked(monkeypatch)
    _given(monkeypatch, f"{gpu_readings.uuid(3)},{gpu_readings.uuid(1)}", "3,1")
    assert [gpus.recorded_number(device) for device in (0, 1)] == [3, 1]
    # A pool worker, pinned to its parent's second GPU, which it numbers 0 itself.
    assert gpus.recorded_number(0, unread=1) == 1
    monkeypatch.setenv("DETAIL_GPUS", "3,2")
    assert gpus.recorded_number(0, unread=1) == 2
    # A place the grant does not have is given back as it is.
    assert gpus.recorded_number(0, unread=5) == 5


@pytest.mark.parametrize(
    ("device", "shown"),
    [("0", "GPU 2"), ("0,1", "GPU 2, GPU 0"), ("mps", "mps"), ("cpu", "cpu")],
)
def test_shown_device_is_what_a_person_reads(monkeypatch, tmp_path, device, shown):
    gpu_readings.use(monkeypatch, tmp_path, *(gpu_readings.gpu(n) for n in range(3)))
    gpu_readings.visible_to_pytorch(monkeypatch, 2, 0)
    assert gpus.shown_device(device) == shown
