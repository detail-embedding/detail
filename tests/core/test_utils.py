import os
import pathlib
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from detail.core import gpu_state
from detail.core import gpus
from detail.core import utils

from detail.configs.compute import ComputeChoice
from detail.core.dataclasses import ComputeTarget, PolygonKeyframes
from detail.core.utils import (
    NS_PER_SECOND,
    active_polygon_at_frame,
    best_supported_backend,
    default_compute,
    polygon_at_frame,
    resolve_device,
    resolve_track_id,
    seconds_to_t_ns,
    t_ns_to_seconds,
    transcode_parallelism,
)
from tests import gpu_readings


def _compute(backend, indices=None):
    return ComputeTarget(
        backend=backend,
        device_indices=indices,
        cloud_provider=None,
        cloud_instance=None,
    )


@pytest.mark.parametrize(
    "backend,indices,expected",
    [
        ("cuda", [0, 1], "0,1"),
        ("cuda", [0], "0"),
        ("cuda", None, "0"),
        ("cuda", [], "0"),
        ("mps", None, "mps"),
        ("cpu", None, "cpu"),
    ],
)
def test_resolve_device_mappings(backend, indices, expected):
    supported = ["cpu", "cuda", "mps"]
    assert resolve_device(_compute(backend, indices), supported) == expected


def test_resolve_device_unsupported_backend_raises():
    with pytest.raises(ValueError, match="not supported"):
        resolve_device(_compute("cuda"), ["cpu", "mps"])


def test_resolve_device_unmappable_backend_raises():
    # "cloud" passes the support check but has no local device mapping.
    with pytest.raises(ValueError, match="cannot map backend"):
        resolve_device(_compute("cloud"), ["cloud"])


# --- auto-detect backend (cuda > mps > cpu) ---------------------------------- #
# Over every backend, "the best a component supports" is "the best this machine has" —
# the property the deleted best_available_backend used to hold on its own.
_ALL = ["cuda", "mps", "cpu"]


def test_best_backend_prefers_cuda(monkeypatch):
    monkeypatch.setattr("detail.core.utils.cuda_available", lambda: True)
    monkeypatch.setattr("detail.core.utils.mps_available", lambda: True)
    assert best_supported_backend(_ALL) == "cuda"


def test_best_backend_falls_back_to_mps(monkeypatch):
    monkeypatch.setattr("detail.core.utils.cuda_available", lambda: False)
    monkeypatch.setattr("detail.core.utils.mps_available", lambda: True)
    assert best_supported_backend(_ALL) == "mps"


def test_best_backend_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr("detail.core.utils.cuda_available", lambda: False)
    monkeypatch.setattr("detail.core.utils.mps_available", lambda: False)
    assert best_supported_backend(_ALL) == "cpu"


def test_best_supported_backend_skips_unavailable_and_unsupported(monkeypatch):
    monkeypatch.setattr("detail.core.utils.cuda_available", lambda: True)
    monkeypatch.setattr("detail.core.utils.mps_available", lambda: False)
    # cuda is present but this component doesn't accept it -> falls back to cpu
    assert best_supported_backend(["cpu"]) == "cpu"


def test_best_supported_backend_picks_available_supported_accelerator(monkeypatch):
    monkeypatch.setattr("detail.core.utils.cuda_available", lambda: True)
    monkeypatch.setattr("detail.core.utils.mps_available", lambda: True)
    # cuda available but not accepted; mps accepted and available -> mps
    assert best_supported_backend(["cpu", "mps"]) == "mps"


def test_default_compute_gives_any_free_gpu_for_cuda(monkeypatch):
    """**The default for cuda is any free GPU** (#285): the job queue starts every run,
    so it can give a run a GPU that is free when it starts and keep the next run off it.
    Before the queue the default named no GPU, which ran on GPU 0 whatever else was on it.

    It is never ``[0]``. A default stored as ``[0]`` could not be told from a typed
    ``--device 0``, which is found by UUID and refused when ``CUDA_VISIBLE_DEVICES`` hides
    GPU 0. And it is ``ComputeChoice``'s default, not a second one written here: the
    command line and the app read the same model."""
    monkeypatch.setattr("detail.core.utils.cuda_available", lambda: True)
    cuda = default_compute()
    assert cuda == ComputeTarget("cuda", None, None, None, any_free_gpu=True)
    assert cuda.to_dict() == {
        "backend": "cuda",
        "device_indices": None,
        "cloud_provider": None,
        "cloud_instance": None,
        "any_free_gpu": True,
    }
    assert default_compute(["cuda", "cpu"]) == cuda
    assert cuda == ComputeChoice().to_target(["cuda", "mps", "cpu"])


def test_default_compute_names_no_gpu_on_mps_and_the_cpu(monkeypatch):
    """Any free GPU is for cuda only: on a Mac's GPU and on the CPU the default names no
    GPU and asks for none, so it holds no feature an older Detail would misread."""
    monkeypatch.setattr("detail.core.utils.cuda_available", lambda: False)
    monkeypatch.setattr("detail.core.utils.mps_available", lambda: True)
    mps = default_compute()
    assert mps == ComputeTarget("mps", None, None, None)
    assert mps.any_free_gpu is False and "any_free_gpu" not in mps.to_dict()
    assert mps == ComputeChoice().to_target(["cuda", "mps", "cpu"])
    monkeypatch.setattr("detail.core.utils.mps_available", lambda: False)
    assert default_compute() == ComputeTarget.cpu()
    # A component that cannot use the GPU this computer has gets the CPU, and no GPU.
    monkeypatch.setattr("detail.core.utils.cuda_available", lambda: True)
    assert default_compute(["cpu"]) == ComputeTarget.cpu()


def test_default_compute_respects_supported_backends(monkeypatch):
    monkeypatch.setattr("detail.core.utils.cuda_available", lambda: True)
    monkeypatch.setattr("detail.core.utils.mps_available", lambda: False)
    # a cpu-only component never gets cuda even when it is present
    assert default_compute(["cpu"]).backend == "cpu"


def test_resolve_track_id_int_passthrough():
    assert resolve_track_id(3, None) == 3
    assert resolve_track_id(0, {0: "M001"}) == 0


def test_resolve_track_id_resolves_animal_id():
    assert resolve_track_id("M002", {0: "M001", 1: "M002"}) == 1


def test_resolve_track_id_no_subject_labels_raises():
    with pytest.raises(ValueError, match="no subject_labels"):
        resolve_track_id("M001", None)


def test_resolve_track_id_unknown_animal_raises():
    with pytest.raises(ValueError, match="not found in subject_labels"):
        resolve_track_id("M999", {0: "M001"})


def test_t_ns_seconds_conversions():
    assert t_ns_to_seconds(NS_PER_SECOND) == 1.0
    assert seconds_to_t_ns(1.0) == NS_PER_SECOND
    assert seconds_to_t_ns(0.0) == 0


def test_t_ns_seconds_round_trip():
    # 30 fps -> frame 1 at ~33.333 ms
    t_ns = 33_333_333
    assert seconds_to_t_ns(t_ns_to_seconds(t_ns)) == t_ns


# --- polygon_at_frame (Section 10) ------------------------------------------ #
def _square(d):
    return [(d, d), (1 - d, d), (1 - d, 1 - d), (d, 1 - d)]


def test_polygon_at_frame_single_keyframe_always_returns_that():
    pk = PolygonKeyframes(n_vertices=4, keyframes=[(50, _square(0.1))])
    np.testing.assert_array_equal(polygon_at_frame(pk, 0), _square(0.1))
    np.testing.assert_array_equal(polygon_at_frame(pk, 50), _square(0.1))
    np.testing.assert_array_equal(polygon_at_frame(pk, 9999), _square(0.1))


def test_polygon_at_frame_exact_keyframe_returns_it():
    pk = PolygonKeyframes(
        n_vertices=4, keyframes=[(0, _square(0.0)), (10, _square(0.2))]
    )
    np.testing.assert_array_equal(polygon_at_frame(pk, 0), _square(0.0))
    np.testing.assert_array_equal(polygon_at_frame(pk, 10), _square(0.2))


def test_polygon_at_frame_linear_interp_between():
    pk = PolygonKeyframes(
        n_vertices=4, keyframes=[(0, _square(0.0)), (10, _square(0.2))]
    )
    # at frame 5, expect halfway -> inset 0.1
    np.testing.assert_allclose(polygon_at_frame(pk, 5), _square(0.1))


def test_polygon_at_frame_clamps_before_first():
    pk = PolygonKeyframes(
        n_vertices=4, keyframes=[(10, _square(0.1)), (20, _square(0.2))]
    )
    np.testing.assert_array_equal(polygon_at_frame(pk, 0), _square(0.1))


def test_polygon_at_frame_clamps_after_last():
    pk = PolygonKeyframes(
        n_vertices=4, keyframes=[(10, _square(0.1)), (20, _square(0.2))]
    )
    np.testing.assert_array_equal(polygon_at_frame(pk, 9999), _square(0.2))


def test_polygon_at_frame_empty_keyframes_raises():
    pk = PolygonKeyframes(n_vertices=4, keyframes=[])
    with pytest.raises(ValueError, match="empty"):
        polygon_at_frame(pk, 0)


# --- active_polygon_at_frame (Section 10 active interval) ------------------- #


def test_active_polygon_none_interval_is_whole_video():
    pk = PolygonKeyframes(n_vertices=4, keyframes=[(50, _square(0.1))])
    # active=None -> present everywhere, clamped like polygon_at_frame
    np.testing.assert_array_equal(active_polygon_at_frame(pk, None, 0), _square(0.1))
    np.testing.assert_array_equal(active_polygon_at_frame(pk, None, 9999), _square(0.1))


def test_active_polygon_inside_interval_returns_shape():
    pk = PolygonKeyframes(n_vertices=4, keyframes=[(0, _square(0.1))])
    np.testing.assert_array_equal(
        active_polygon_at_frame(pk, (100, 200), 150), _square(0.1)
    )


def test_active_polygon_outside_interval_is_none():
    pk = PolygonKeyframes(n_vertices=4, keyframes=[(0, _square(0.1))])
    assert active_polygon_at_frame(pk, (100, 200), 50) is None
    assert active_polygon_at_frame(pk, (100, 200), 250) is None


def test_active_polygon_interval_boundaries_inclusive():
    pk = PolygonKeyframes(n_vertices=4, keyframes=[(0, _square(0.1))])
    assert active_polygon_at_frame(pk, (100, 200), 100) is not None
    assert active_polygon_at_frame(pk, (100, 200), 200) is not None


def test_active_polygon_works_for_point():
    pk = PolygonKeyframes(n_vertices=1, keyframes=[(0, [(0.5, 0.5)])])
    got = active_polygon_at_frame(pk, None, 10)
    assert got.shape == (1, 2)
    np.testing.assert_array_equal(got, [[0.5, 0.5]])


def test_transcode_parallelism_default_and_env(monkeypatch):
    monkeypatch.delenv("DETAIL_MAX_TRANSCODE_PARALLELISM", raising=False)
    assert 1 <= transcode_parallelism() <= 4  # conservative floor: min(4, cpu_count)
    monkeypatch.setenv("DETAIL_MAX_TRANSCODE_PARALLELISM", "7")
    assert transcode_parallelism() == 7  # env overrides, no upper clamp to cpu count
    monkeypatch.setenv("DETAIL_MAX_TRANSCODE_PARALLELISM", "0")
    assert transcode_parallelism() == 1  # clamped to >= 1
    monkeypatch.setenv("DETAIL_MAX_TRANSCODE_PARALLELISM", "nonsense")
    assert 1 <= transcode_parallelism() <= 4  # bad value -> fall back to the default


# --------------------------------------------------------------------------- #
# a user's free text used as a path component
# --------------------------------------------------------------------------- #
def test_a_name_that_is_already_safe_is_left_alone():
    """The common case has to keep reading the way the user wrote it, or every exported file
    grows noise for the sake of the rare one."""
    for name in ("rearing", "Supported-Rearing", "grooming_2", "climb wall"):
        assert utils.safe_stem(name) == name.replace(" ", "_")


def test_two_names_that_sanitize_alike_still_get_two_files():
    """The failure that made this shared: collapsing everything awkward to `_` maps `rear/sit`
    and `rear.sit` onto one stem, so two behaviors write to one file and one is gone with nothing
    raised. Sanitizing without disambiguating is the same silent merge as not sanitizing.
    """
    stems = {
        utils.safe_stem(n) for n in ("rear/sit", "rear.sit", "rear:sit", "rear sit")
    }

    assert len(stems) == 4, stems


def test_a_stem_never_carries_a_path_separator_or_a_suffix_dot():
    """`/` made a stem into a directory that does not exist and aborted the export; `.` was
    eaten by the `Path.with_suffix` that follows it."""
    for name in ("rear/sit", "../escape", "rear.sit", "a\\b"):
        stem = utils.safe_stem(name)
        assert "/" not in stem and "\\" not in stem and "." not in stem, stem


def test_a_directory_name_may_keep_its_dot():
    """`safe_path_part(allow_dot=True)` is for a directory, where a dot means nothing; a stem
    about to have a suffix appended is the case that collides."""
    assert utils.safe_path_part("v1.2 run", allow_dot=True) == "v1.2_run"
    assert "." not in utils.safe_path_part("v1.2 run")


@pytest.mark.parametrize(
    "resolved,expected",
    [("cpu", "cpu"), ("mps", "mps"), ("0", "cuda:0"), ("0,1", "cuda:0")],
)
def test_torch_device_translation(resolved, expected):
    """The one translation every torch-backed model's ``load`` uses (was three private
    copies in sam3, dinov3 and pecore; §26 *Sequencing*, PR 0.5)."""
    assert utils.torch_device(resolved) == expected


# --------------------------------------------------------------------------- #
# one GPU numbering: the number nvidia-smi shows (#283)
# --------------------------------------------------------------------------- #
# **The class: two numberings read as one.** A GPU number a person types, and every number
# in a record, is the one ``nvidia-smi`` shows. PyTorch numbers the same GPUs its own way
# (the fastest first) and only the ones ``CUDA_VISIBLE_DEVICES`` lets a process see.
# Passing one kind where the other was meant ran on the wrong card, with nothing wrong at
# the line that did it and only on a computer whose two numberings differ. So each test of
# the conversion gives a reading whose order is not the order PyTorch sees. The reading
# comes through ``DETAIL_GPU_STATE_FILE`` and PyTorch's device list is a stand-in
# (``tests/gpu_readings.py``): no test here asks a driver or imports torch.

_REPO = str(pathlib.Path(__file__).resolve().parents[2])

_NO_DRIVER = (
    "this run names GPU {n}, but this computer has no NVIDIA driver. Choose another "
    "backend, or see `detail doctor`."
)
_RULE_5 = (
    "this job asks for any free GPU but was given none; it must be started through the "
    "queue"
)


@pytest.fixture
def no_gpus_given(monkeypatch):
    """A process the queue did not start, with no GPUs given and none hidden."""
    for name in ("CUDA_VISIBLE_DEVICES", "DETAIL_GPUS", gpus.QUEUE_ENTRY_ENV):
        monkeypatch.delenv(name, raising=False)


def _two_a6000s(monkeypatch, tmp_path) -> None:
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0), gpu_readings.gpu(1))


def test_match_uuids_gives_each_wanted_uuid_its_position():
    visible = ["cccc-03", "aaaa-01", "bbbb-02"]
    assert utils.match_uuids(["aaaa-01", "bbbb-02", "cccc-03"], visible) == [1, 2, 0]
    assert utils.match_uuids(["bbbb-02"], visible) == [2]
    assert utils.match_uuids([], visible) == []


def test_match_uuids_ignores_nvmls_prefix_and_case():
    visible = ["8932F937-D72C-4106-C12F-20BD9FAED9F6", "gpu-0000aaaa-bbbb"]
    wanted = ["GPU-0000AAAA-BBBB", "GPU-8932f937-d72c-4106-c12f-20bd9faed9f6"]
    assert utils.match_uuids(wanted, visible) == [1, 0]
    assert utils.match_uuids(["0000aaaa-bbbb"], visible) == [1]


def test_match_uuids_refuses_a_uuid_that_is_not_visible():
    with pytest.raises(ValueError) as refused:
        utils.match_uuids(["GPU-aaaa", "GPU-zzzz"], ["aaaa", "bbbb"])
    assert str(refused.value) == "GPU GPU-zzzz is not visible to this process"


def test_cuda_ordinals_match_by_uuid_not_by_number(monkeypatch, tmp_path):
    """``nvidia-smi`` numbers three GPUs 0, 1, 2; PyTorch sees them as 2, 0, 1."""
    gpu_readings.use(
        monkeypatch,
        tmp_path,
        gpu_readings.gpu(0),
        gpu_readings.gpu(1),
        gpu_readings.gpu(2),
    )
    gpu_readings.visible_to_pytorch(monkeypatch, 2, 0, 1)
    assert utils.cuda_ordinals([0, 1, 2]) == [1, 2, 0]
    assert utils.cuda_ordinals([2]) == [0]


def test_the_number_a_record_holds_is_the_one_nvidia_smi_shows(monkeypatch, tmp_path):
    """A pool worker pinned to one GPU records which GPU it ran on. Its own device 0 is
    whatever GPU it was pinned to, so the number is found by the GPU's id, as
    ``cuda_ordinals`` finds a device the other way round."""
    gpu_readings.use(
        monkeypatch,
        tmp_path,
        gpu_readings.gpu(0),
        gpu_readings.gpu(1),
        gpu_readings.gpu(2),
    )
    gpu_readings.visible_to_pytorch(monkeypatch, 2, 0, 1)
    assert [utils.shown_gpu_number(device) for device in (0, 1, 2)] == [2, 0, 1]
    assert utils.shown_gpu_number(3) is None  # not a device of this process
    for device in (0, 1, 2):
        assert utils.cuda_ordinals([utils.shown_gpu_number(device)]) == [device]


def test_with_no_reading_there_is_no_number_to_show(monkeypatch):
    """The suite's computer has no NVIDIA library: PyTorch is not asked, and the caller
    keeps the number it has."""
    gpu_readings.pytorch_must_not_be_asked(monkeypatch)
    assert utils.shown_gpu_number(0) is None


def test_cuda_ordinals_count_only_the_gpus_the_process_sees(monkeypatch, tmp_path):
    """With ``CUDA_VISIBLE_DEVICES`` naming GPU 2 alone, GPU 2 is device 0 and the others
    are not this process's to use."""
    gpu_readings.use(
        monkeypatch,
        tmp_path,
        gpu_readings.gpu(0),
        gpu_readings.gpu(1),
        gpu_readings.gpu(2),
    )
    gpu_readings.visible_to_pytorch(monkeypatch, 2)
    assert utils.cuda_ordinals([2]) == [0]
    with pytest.raises(ValueError) as refused:
        utils.cuda_ordinals([2, 0])
    assert str(refused.value) == (
        "GPU 0 is not visible to this process: PyTorch sees 1 of this computer's 3 GPUs. "
        "Check CUDA_VISIBLE_DEVICES, or see `detail doctor`."
    )


def test_cuda_ordinals_refuse_a_gpu_that_is_not_on_this_computer(monkeypatch, tmp_path):
    _two_a6000s(monkeypatch, tmp_path)
    gpu_readings.pytorch_must_not_be_asked(monkeypatch)
    with pytest.raises(ValueError) as refused:
        utils.cuda_ordinals([0, 4])
    assert str(refused.value) == (
        "GPU 4 is not on this computer; its GPUs are 0 (NVIDIA RTX A6000), 1 (NVIDIA RTX "
        "A6000) (the numbers `nvidia-smi` and `detail doctor` show)"
    )


@pytest.mark.parametrize(
    "state,error",
    [
        ("none", "no NVIDIA driver library (NVML) was found"),
        ("unreadable", "GPU is lost"),
        ("skipped", None),
    ],
)
def test_cuda_ordinals_are_the_numbers_as_they_are_when_the_reading_is_not_read(
    state, error, monkeypatch, tmp_path
):
    gpu_readings.use(monkeypatch, tmp_path, state=state, error=error)
    gpu_readings.pytorch_must_not_be_asked(monkeypatch)
    assert utils.cuda_ordinals([2, 0]) == [2, 0]


def test_check_cuda_indices_passes_numbers_the_reading_has(monkeypatch, tmp_path):
    _two_a6000s(monkeypatch, tmp_path)
    assert utils.check_cuda_indices([0]) is None
    assert utils.check_cuda_indices([1, 0]) is None


def test_check_cuda_indices_refuses_a_number_the_reading_lacks(monkeypatch, tmp_path):
    _two_a6000s(monkeypatch, tmp_path)
    with pytest.raises(ValueError) as refused:
        utils.check_cuda_indices([1, 2, 5])
    assert str(refused.value) == (
        "GPU 2 is not on this computer; its GPUs are 0 (NVIDIA RTX A6000), 1 (NVIDIA RTX "
        "A6000) (the numbers `nvidia-smi` and `detail doctor` show)"
    )


def test_check_cuda_indices_refuses_a_computer_with_no_nvidia_driver(
    monkeypatch, tmp_path
):
    gpu_readings.use(
        monkeypatch, tmp_path, state="none", error="no NVIDIA driver library"
    )
    with pytest.raises(ValueError) as refused:
        utils.check_cuda_indices([3, 0])
    assert str(refused.value) == _NO_DRIVER.format(n=3)


def test_check_cuda_indices_refuses_gpus_it_cannot_read_with_the_drivers_reason(
    monkeypatch, tmp_path
):
    gpu_readings.use(monkeypatch, tmp_path, state="unreadable", error="GPU is lost")
    with pytest.raises(ValueError) as refused:
        utils.check_cuda_indices([1])
    assert str(refused.value) == (
        "Detail cannot read this computer's GPUs (GPU is lost), so it cannot check GPU "
        "1. See `detail doctor`."
    )


def test_check_cuda_indices_refuses_a_mac_as_a_computer_with_no_nvidia_driver(
    monkeypatch, tmp_path
):
    """A Mac's reading is ``SKIPPED``, with its one ``mps`` GPU numbered 0: that is not a
    GPU a cuda run can name."""
    apple = {**gpu_readings.gpu(0, name="Apple GPU", total=0), "uuid": "mps"}
    gpu_readings.use(monkeypatch, tmp_path, apple, state="skipped")
    with pytest.raises(ValueError) as refused:
        utils.check_cuda_indices([0])
    assert str(refused.value) == _NO_DRIVER.format(n=0)


def test_check_cuda_indices_imports_no_torch(tmp_path):
    """In a fresh interpreter, so a torch another test imported cannot hide an import here.
    The check runs in every launching process, and one that only checks must stay light.
    """
    reading = gpu_readings.write(
        tmp_path / "gpus.json", gpu_readings.gpu(0), gpu_readings.gpu(1)
    )
    code = textwrap.dedent("""
        import sys
        from detail.core import utils
        utils.check_cuda_indices([0, 1])
        try:
            utils.check_cuda_indices([2])
        except ValueError as refused:
            assert "GPU 2 is not on this computer" in str(refused), refused
        else:
            raise AssertionError("GPU 2 passed")
        assert "torch" not in sys.modules, "torch was imported"
        print("ok")
    """)
    env = {
        **os.environ,
        "PYTHONPATH": _REPO + os.pathsep + os.environ.get("PYTHONPATH", ""),
        "DETAIL_GPU_STATE_FILE": str(reading),
    }
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr


# --- resolve_device's five rules for cuda ------------------------------------------- #
def _cuda(indices=None, *, any_free_gpu=False) -> ComputeTarget:
    return ComputeTarget("cuda", indices, None, None, any_free_gpu=any_free_gpu)


def test_resolve_device_rule_1_given_gpus_are_their_positions(
    monkeypatch, tmp_path, no_gpus_given
):
    _two_a6000s(monkeypatch, tmp_path)
    gpu_readings.pytorch_must_not_be_asked(monkeypatch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-a,GPU-b")
    monkeypatch.setenv("DETAIL_GPUS", "1,0")
    assert resolve_device(_cuda([1, 0]), ["cuda"]) == "0,1"
    assert resolve_device(_cuda(any_free_gpu=True), ["cuda"]) == "0,1"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-b")
    monkeypatch.setenv("DETAIL_GPUS", "0")
    assert resolve_device(_cuda([0]), ["cuda"]) == "0"


def test_resolve_device_rule_2_listed_gpus_are_their_cuda_ordinals(
    monkeypatch, tmp_path, no_gpus_given
):
    _two_a6000s(monkeypatch, tmp_path)
    gpu_readings.visible_to_pytorch(monkeypatch, 1, 0)
    assert resolve_device(_cuda([1]), ["cuda"]) == "0"
    assert resolve_device(_cuda([0]), ["cuda"]) == "1"
    assert resolve_device(_cuda([0, 1]), ["cuda"]) == "1,0"


_GPU_0_HIDDEN = (
    "GPU 0 is not visible to this process: PyTorch sees 1 of this computer's 2 GPUs. "
    "Check CUDA_VISIBLE_DEVICES, or see `detail doctor`."
)


def _no_gpu_named(monkeypatch) -> list[ComputeTarget]:
    """The targets that name no GPU: the ``null`` of every record made before the job
    queue, and an empty list. The default is not one of them any more: it asks for any
    free GPU (rule 4)."""
    monkeypatch.setattr("detail.core.utils.cuda_available", lambda: True)
    assert default_compute(["cuda"]).any_free_gpu is True
    return [_cuda(None), _cuda([])]


def test_resolve_device_rule_3_no_gpu_named_is_this_process_own_device_0(
    monkeypatch, tmp_path, no_gpus_given
):
    """**A run that names no GPU keeps working when GPU 0 is hidden.** A user, or a
    cluster's job scheduler, sets ``CUDA_VISIBLE_DEVICES`` so that programs see GPU 1
    alone. A run that names no GPU then runs on the first GPU its process can see, its own
    device 0, as it did before the two numberings were told apart. Found by UUID as
    ``nvidia-smi``'s GPU 0, every default cuda run was refused at load time.

    A number a person typed is still found by UUID: ``--device 0`` there is refused, with
    the message that says where to look."""
    _two_a6000s(monkeypatch, tmp_path)
    gpu_readings.visible_to_pytorch(monkeypatch, 1)  # GPU 0 is hidden
    for compute in _no_gpu_named(monkeypatch):
        assert resolve_device(compute, ["cuda"]) == "0"
        assert gpus.devices_for(compute) == [0]
    with pytest.raises(ValueError) as refused:
        resolve_device(_cuda([0]), ["cuda"])
    assert str(refused.value) == _GPU_0_HIDDEN
    with pytest.raises(ValueError) as refused:
        gpus.devices_for(_cuda([0]))
    assert str(refused.value) == _GPU_0_HIDDEN
    assert resolve_device(_cuda([1]), ["cuda"]) == "0"  # the one GPU it sees


def test_resolve_device_rule_3_is_not_nvidia_smis_gpu_0_where_the_orders_differ(
    monkeypatch, tmp_path, no_gpus_given
):
    """Two models of card: PyTorch puts the faster first, so its device 0 is
    ``nvidia-smi``'s GPU 1. A run that names no GPU takes device 0, as before; a typed
    ``--device 0`` takes ``nvidia-smi``'s GPU 0, this process's device 1."""
    _two_a6000s(monkeypatch, tmp_path)
    gpu_readings.visible_to_pytorch(monkeypatch, 1, 0)
    for compute in _no_gpu_named(monkeypatch):
        assert resolve_device(compute, ["cuda"]) == "0"
    assert resolve_device(_cuda([0]), ["cuda"]) == "1"


def test_resolve_device_rule_3_asks_neither_pytorch_nor_the_reading(
    monkeypatch, tmp_path, no_gpus_given
):
    """No conversion means nothing is looked up: PyTorch is not asked for its devices, and
    the computer's GPUs are not read (the seam names a file that is not there, which any
    read refuses)."""
    gpu_readings.pytorch_must_not_be_asked(monkeypatch)
    monkeypatch.setenv(gpu_state.STATE_FILE_ENV, str(tmp_path / "not_there.json"))
    with pytest.raises(ValueError, match="DETAIL_GPU_STATE_FILE"):
        gpu_state.read_gpus()  # what any read of the GPUs would do here
    for compute in _no_gpu_named(monkeypatch):
        assert resolve_device(compute, ["cuda"]) == "0"
        assert gpus.devices_for(compute) == [0]


def test_resolve_device_rule_4_any_free_gpu_is_the_gpu_pick_free_gpu_names(
    monkeypatch, tmp_path, no_gpus_given
):
    gpu_readings.use(
        monkeypatch,
        tmp_path,
        gpu_readings.gpu(0, used=40 * gpu_readings.GIB),
        gpu_readings.gpu(1),
        gpu_readings.gpu(2, used=2 * gpu_readings.GIB),
    )
    gpu_readings.visible_to_pytorch(monkeypatch, 2, 1, 0)
    assert utils.pick_free_gpu(frozenset()) == 1
    assert resolve_device(_cuda(any_free_gpu=True), ["cuda"]) == "1"
    gpu_readings.visible_to_pytorch(monkeypatch, 1, 2, 0)
    assert resolve_device(_cuda(any_free_gpu=True), ["cuda"]) == "0"


def test_resolve_device_rule_4_passes_this_process_and_its_children_as_its_own(
    monkeypatch, tmp_path, no_gpus_given
):
    _two_a6000s(monkeypatch, tmp_path)
    gpu_readings.visible_to_pytorch(monkeypatch, 0, 1)
    asked = []

    def _pick(own_pids, *, among=None):
        asked.append(own_pids)
        return 1

    monkeypatch.setattr("detail.core.utils.pick_free_gpu", _pick)
    assert resolve_device(_cuda(any_free_gpu=True), ["cuda"]) == "1"
    (own_pids,) = asked
    assert isinstance(own_pids, frozenset) and os.getpid() in own_pids


def test_resolve_device_rule_4_picks_among_the_gpus_the_user_left_visible(
    monkeypatch, tmp_path, no_gpus_given
):
    """**A tool the queue did not start keeps working under a ``CUDA_VISIBLE_DEVICES``
    the user set.** Two idle GPUs and ``CUDA_VISIBLE_DEVICES=1``: picked among every
    GPU the driver lists, GPU 0 was the pick, and the prompt test, the keypoint
    preview, Quick segment and the command line's tools failed with "GPU 0 is not
    visible to this process" from the day "any free GPU" became the default. The pick
    is among the GPUs this process can use."""
    _two_a6000s(monkeypatch, tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    gpu_readings.visible_to_pytorch(monkeypatch, 1)  # GPU 0 is hidden
    assert resolve_device(_cuda(any_free_gpu=True), ["cuda"]) == "0"
    assert gpus.shown_device("0") == "GPU 1"


def test_resolve_device_rule_4_with_two_gpus_visible_picks_the_emptier_of_them(
    monkeypatch, tmp_path, no_gpus_given
):
    gib = gpu_readings.GIB
    gpu_readings.use(
        monkeypatch,
        tmp_path,
        gpu_readings.gpu(0),
        gpu_readings.gpu(1, used=6 * gib),
        gpu_readings.gpu(2, used=2 * gib),
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", f"1,{gpu_readings.uuid(2)}")
    gpu_readings.visible_to_pytorch(monkeypatch, 1, 2)
    assert resolve_device(_cuda(any_free_gpu=True), ["cuda"]) == "1"  # GPU 2


@pytest.mark.parametrize(
    "state,error",
    [("none", "no NVIDIA driver library (NVML) was found"), ("unreadable", "lost")],
)
def test_resolve_device_rule_4_is_device_0_when_the_reading_is_not_read(
    state, error, monkeypatch, tmp_path, no_gpus_given
):
    gpu_readings.use(monkeypatch, tmp_path, state=state, error=error)
    gpu_readings.pytorch_must_not_be_asked(monkeypatch)
    assert resolve_device(_cuda(any_free_gpu=True), ["cuda"]) == "0"


def test_resolve_device_rule_5_a_process_the_queue_started_never_picks(
    monkeypatch, tmp_path, no_gpus_given
):
    _two_a6000s(monkeypatch, tmp_path)
    gpu_readings.pytorch_must_not_be_asked(monkeypatch)
    monkeypatch.setenv("DETAIL_QUEUE_ENTRY", "entry_0007")
    with pytest.raises(ValueError) as refused:
        resolve_device(_cuda(any_free_gpu=True), ["cuda"])
    assert str(refused.value) == _RULE_5


def test_resolve_device_for_mps_and_cpu_asks_nothing_about_gpus(
    monkeypatch, tmp_path, no_gpus_given
):
    _two_a6000s(monkeypatch, tmp_path)
    gpu_readings.pytorch_must_not_be_asked(monkeypatch)
    monkeypatch.setenv("DETAIL_QUEUE_ENTRY", "entry_0007")
    assert resolve_device(ComputeTarget("mps", None, None, None), ["mps"]) == "mps"
    assert resolve_device(ComputeTarget.cpu(), ["cpu"]) == "cpu"


# --- pick_free_gpu ------------------------------------------------------------------ #
def test_pick_free_gpu_takes_the_most_free_memory_among_the_gpus_nobody_else_uses(
    monkeypatch, tmp_path
):
    """GPU 0 has the most free memory but another program uses 25% of it; of the two
    nobody else uses, GPU 2 has more free memory than GPU 1."""
    gib = gpu_readings.GIB
    gpu_readings.use(
        monkeypatch,
        tmp_path,
        gpu_readings.gpu(0, total=80 * gib, used=20 * gib),
        gpu_readings.gpu(1, total=24 * gib, used=1 * gib),
        gpu_readings.gpu(2, total=48 * gib, used=2 * gib),
    )
    assert utils.pick_free_gpu(frozenset()) == 2


def test_pick_free_gpu_does_not_count_the_callers_own_memory_or_the_desktops(
    monkeypatch, tmp_path
):
    gib = gpu_readings.GIB
    gpu_readings.use(
        monkeypatch,
        tmp_path,
        gpu_readings.gpu(0, used=30 * gib, processes=((4242, 30 * gib),)),
        gpu_readings.gpu(1, used=40 * gib, display=40 * gib),
        gpu_readings.gpu(2, used=10 * gib),
    )
    # Its own 30 GiB on GPU 0 and the desktop's 40 GiB on GPU 1 are not another
    # program's, so both are free, and GPU 0 has more memory left.
    assert utils.pick_free_gpu(frozenset({4242})) == 0
    # Without that pid, GPU 0 is in use by another program: GPU 1 is the free one.
    assert utils.pick_free_gpu(frozenset()) == 1


def test_pick_free_gpu_takes_the_most_free_memory_when_every_gpu_is_in_use(
    monkeypatch, tmp_path
):
    gib = gpu_readings.GIB
    gpu_readings.use(
        monkeypatch,
        tmp_path,
        gpu_readings.gpu(0, used=40 * gib),
        gpu_readings.gpu(1, used=10 * gib),
        gpu_readings.gpu(2, used=30 * gib),
    )
    assert utils.pick_free_gpu(frozenset()) == 1


def test_pick_free_gpu_takes_the_lowest_number_on_a_tie(monkeypatch, tmp_path):
    gpu_readings.use(
        monkeypatch,
        tmp_path,
        gpu_readings.gpu(2),
        gpu_readings.gpu(1),
        gpu_readings.gpu(3),
    )
    assert utils.pick_free_gpu(frozenset()) == 1


def test_pick_free_gpu_picks_only_among_the_gpus_it_is_given(monkeypatch, tmp_path):
    """``among`` is the GPUs the caller's process can use. The emptiest GPU of the
    computer is not one of them, and is not picked."""
    gib = gpu_readings.GIB
    gpu_readings.use(
        monkeypatch,
        tmp_path,
        gpu_readings.gpu(0),
        gpu_readings.gpu(1, used=3 * gib),
        gpu_readings.gpu(2, used=1 * gib),
        gpu_readings.gpu(3, used=40 * gib),
    )
    assert utils.pick_free_gpu(frozenset()) == 0
    assert utils.pick_free_gpu(frozenset(), among=None) == 0  # no limit
    assert utils.pick_free_gpu(frozenset(), among=[1]) == 1
    assert utils.pick_free_gpu(frozenset(), among=[1, 2]) == 2
    assert (
        utils.pick_free_gpu(frozenset(), among=[2, 1]) == 2
    )  # its order is not a rank
    # Every GPU it may use is in use by another program: the emptiest of those.
    assert utils.pick_free_gpu(frozenset(), among=[3]) == 3
    # A GPU in use by another program is passed over for a free one, as without a limit.
    assert utils.pick_free_gpu(frozenset(), among=[3, 1]) == 1


def test_pick_free_gpu_is_none_when_it_may_use_no_gpu_of_the_reading(
    monkeypatch, tmp_path
):
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0), gpu_readings.gpu(1))
    assert utils.pick_free_gpu(frozenset(), among=[]) is None
    assert utils.pick_free_gpu(frozenset(), among=[7]) is None


@pytest.mark.parametrize("state", ["none", "unreadable", "skipped"])
def test_pick_free_gpu_is_none_when_the_reading_is_not_read(
    state, monkeypatch, tmp_path
):
    gpu_readings.use(monkeypatch, tmp_path, state=state, error="why")
    assert utils.pick_free_gpu(frozenset()) is None


def test_pick_free_gpu_is_none_on_a_computer_whose_driver_lists_no_gpu(
    monkeypatch, tmp_path
):
    gpu_readings.use(monkeypatch, tmp_path)
    assert utils.pick_free_gpu(frozenset()) is None


# --- the checks of a compute choice (resolve_compute) ------------------------------- #
def _checked(compute, backends=("cpu", "cuda", "mps")):
    return utils.resolve_compute(compute, list(backends), what="model 'm'")


def test_any_free_gpu_with_another_backend_is_refused():
    with pytest.raises(ValueError) as refused:
        _checked(ComputeTarget("cpu", None, None, None, any_free_gpu=True))
    assert str(refused.value) == "any free GPU applies only to the cuda backend"
    with pytest.raises(ValueError) as refused:
        _checked(ComputeTarget("mps", [0], None, None, any_free_gpu=True))
    assert str(refused.value) == "any free GPU applies only to the cuda backend"


def test_any_free_gpu_together_with_gpu_numbers_is_refused(monkeypatch, tmp_path):
    _two_a6000s(monkeypatch, tmp_path)
    monkeypatch.setattr("detail.core.utils.cuda_available", lambda: True)
    with pytest.raises(ValueError) as refused:
        _checked(_cuda([0], any_free_gpu=True))
    assert str(refused.value) == "choose any free GPU or GPU numbers, not both"


@pytest.mark.parametrize("backend", ["cpu", "mps"])
def test_gpu_numbers_with_another_backend_are_refused(backend):
    with pytest.raises(ValueError) as refused:
        _checked(ComputeTarget(backend, [0], None, None))
    assert str(refused.value) == "GPU numbers apply only to the cuda backend"


def test_a_gpu_number_listed_twice_is_refused(monkeypatch, tmp_path):
    _two_a6000s(monkeypatch, tmp_path)
    with pytest.raises(ValueError) as refused:
        _checked(_cuda([1, 0, 1, 0]))
    assert str(refused.value) == "GPU 1 is listed twice"


def test_a_gpu_number_somebody_asked_for_is_checked_against_the_reading(
    monkeypatch, tmp_path
):
    _two_a6000s(monkeypatch, tmp_path)
    assert _checked(_cuda([1, 0])) == _cuda([1, 0])
    with pytest.raises(ValueError) as refused:
        _checked(_cuda([0, 2]))
    assert str(refused.value) == (
        "GPU 2 is not on this computer; its GPUs are 0 (NVIDIA RTX A6000), 1 (NVIDIA RTX "
        "A6000) (the numbers `nvidia-smi` and `detail doctor` show)"
    )


def test_a_gpu_number_is_refused_where_the_suite_has_no_nvidia_driver():
    """With no reading of its own a test is a computer with no NVIDIA driver, which is
    what CI is: a run that names a GPU is refused, and says why."""
    with pytest.raises(ValueError) as refused:
        _checked(_cuda([0]))
    assert str(refused.value) == _NO_DRIVER.format(n=0)


def test_any_free_gpu_is_refused_where_pytorch_sees_no_gpu(monkeypatch, tmp_path):
    _two_a6000s(monkeypatch, tmp_path)
    monkeypatch.setattr("detail.core.utils.cuda_available", lambda: False)
    with pytest.raises(ValueError) as refused:
        _checked(_cuda(any_free_gpu=True))
    assert str(refused.value) == (
        "this run asks for an NVIDIA GPU (cuda), but PyTorch on this computer sees none. "
        "Choose another backend, or see `detail doctor`."
    )
    monkeypatch.setattr("detail.core.utils.cuda_available", lambda: True)
    assert _checked(_cuda(any_free_gpu=True)) == _cuda(any_free_gpu=True)


def test_the_backend_messages_come_before_the_checks_of_the_gpus():
    """A GPU asked for work that runs only on the CPU is told that first, whatever else
    is wrong with the choice."""
    with pytest.raises(ValueError) as refused:
        _checked(_cuda([0, 0], any_free_gpu=True), backends=("cpu",))
    assert str(refused.value) == (
        "model 'm' does not support the 'cuda' backend; it runs on ['cpu']"
    )


def test_targets_that_passed_before_still_pass(monkeypatch):
    """A cuda target with no numbers and no "any free GPU" names no GPU: nobody asked for
    a number, so it is checked against neither the reading nor PyTorch. Nor is the default,
    which asks for any free GPU and names none either, and an empty list reads as no
    numbers."""
    monkeypatch.setattr("detail.core.utils.cuda_available", lambda: False)

    def _no_check(numbers):
        raise AssertionError(f"checked {numbers}")

    monkeypatch.setattr("detail.core.utils.check_cuda_indices", _no_check)
    gpu_readings.pytorch_must_not_be_asked(monkeypatch)
    assert _checked(_cuda(None)) == _cuda(None)
    assert _checked(_cuda([])) == _cuda([])
    assert _checked(ComputeTarget.cpu()) == ComputeTarget.cpu()
    mps = ComputeTarget("mps", None, None, None)
    assert _checked(mps) == mps
    assert _checked(ComputeTarget("cpu", [], None, None)).backend == "cpu"
    monkeypatch.setattr("detail.core.utils.cuda_available", lambda: True)
    # The default: any free GPU, which names no number to check.
    assert _checked(None) == _cuda(None, any_free_gpu=True)
