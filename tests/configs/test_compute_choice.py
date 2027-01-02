"""``ComputeChoice`` (#283): the one model of the compute choice, and the target it names.

Nothing on a surface builds one yet, so these tests are what holds its defaults, its help and
its mapping onto a ``ComputeTarget`` until #285 gives it its first caller.
"""

import pydantic
import pytest

from detail.configs.compute import ComputeChoice
from detail.core.dataclasses import ComputeTarget


def _this_computer_has(monkeypatch, backend: str) -> list:
    """Stand in for the backend probe ``to_target`` asks, at its point of use; returns the
    list that records what it was asked."""
    asked = []

    def best(supported_backends):
        asked.append(list(supported_backends))
        return backend

    monkeypatch.setattr("detail.configs.compute.best_supported_backend", best)
    return asked


def test_the_defaults_are_no_backend_chosen_and_any_free_gpu():
    choice = ComputeChoice()
    assert choice.backend is None
    assert choice.gpus == "any"


def test_a_backend_left_empty_becomes_the_fastest_the_component_supports(monkeypatch):
    asked = _this_computer_has(monkeypatch, "cuda")
    target = ComputeChoice().to_target(["cuda", "cpu"])
    assert asked == [["cuda", "cpu"]]
    assert target == ComputeTarget("cuda", None, None, None, any_free_gpu=True)


def test_a_backend_left_empty_on_a_computer_with_no_gpu_is_the_cpu(monkeypatch):
    _this_computer_has(monkeypatch, "cpu")
    target = ComputeChoice().to_target(["cuda", "mps", "cpu"])
    assert target == ComputeTarget.cpu()
    assert target.any_free_gpu is False


def test_a_chosen_backend_is_not_looked_up(monkeypatch):
    asked = _this_computer_has(monkeypatch, "cpu")
    assert ComputeChoice(backend="cuda").to_target(["cuda", "cpu"]).backend == "cuda"
    assert asked == []


def test_cuda_with_any_asks_for_any_free_gpu():
    target = ComputeChoice(backend="cuda", gpus="any").to_target(["cuda", "cpu"])
    assert target == ComputeTarget("cuda", None, None, None, any_free_gpu=True)
    assert target.to_dict()["any_free_gpu"] is True


def test_cuda_with_numbers_names_those_gpus_and_not_any_free_one():
    target = ComputeChoice(backend="cuda", gpus=[2, 0]).to_target(["cuda", "cpu"])
    assert target == ComputeTarget("cuda", [2, 0], None, None)
    assert target.any_free_gpu is False
    assert "any_free_gpu" not in target.to_dict()


@pytest.mark.parametrize("backend", ["mps", "cpu"])
def test_mps_and_cpu_name_no_gpu_at_the_default(backend):
    target = ComputeChoice(backend=backend).to_target(["cuda", "mps", "cpu"])
    assert target == ComputeTarget(backend, None, None, None)
    assert target.device_indices is None
    assert target.any_free_gpu is False


@pytest.mark.parametrize("backend", ["mps", "cpu"])
def test_gpu_numbers_on_another_backend_are_carried_for_the_check_to_refuse(backend):
    """``to_target`` does not drop them: a choice that names GPUs for a backend with none
    is refused where the target is checked (``utils.resolve_compute``), not lost here.
    """
    target = ComputeChoice(backend=backend, gpus=[1]).to_target(["mps", "cpu"])
    assert target == ComputeTarget(backend, [1], None, None)


def test_a_negative_gpu_number_is_refused():
    with pytest.raises(pydantic.ValidationError, match="greater than or equal to 0"):
        ComputeChoice(gpus=[0, -1])


def test_a_gpu_number_listed_twice_is_refused():
    with pytest.raises(pydantic.ValidationError, match="GPU 1 is listed twice"):
        ComputeChoice(gpus=[1, 0, 1])


def test_a_word_other_than_any_and_an_unknown_backend_are_refused():
    with pytest.raises(pydantic.ValidationError):
        ComputeChoice(gpus="all")
    with pytest.raises(pydantic.ValidationError):
        ComputeChoice(backend="cloud")


@pytest.mark.parametrize(
    "name,label", [("backend", "Backend"), ("gpus", "GPUs")], ids=["backend", "gpus"]
)
def test_each_field_has_its_label_its_help_and_is_advanced(name, label):
    field = ComputeChoice.model_fields[name]
    assert field.json_schema_extra == {"label": label, "advanced": True}
    assert field.description and field.description.endswith(".")


def test_the_help_texts_are_the_ones_the_surfaces_will_show():
    fields = ComputeChoice.model_fields
    assert fields["backend"].description == (
        "What runs the model: an NVIDIA GPU (cuda), an Apple GPU (mps) or the CPU. "
        "Left empty: the fastest one this computer has that the model can run on."
    )
    assert fields["gpus"].description == (
        "Which GPUs this run may use: any free GPU, or the GPU numbers listed, as "
        "`nvidia-smi` and `detail doctor` show them. A queued run waits until one is free. "
        "Only for cuda."
    )
    assert set(fields) == {"backend", "gpus"}
