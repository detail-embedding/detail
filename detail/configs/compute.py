"""The compute choice (§5 *Compute targeting*): which backend runs a model and which GPUs
the run may use. The one model of that choice, and the single source for its two parameters'
type, default, label and help.

It is not a module's run config: a surface assembles the choice, turns it into a
``ComputeTarget`` with ``to_target`` and hands that to the run as ``config["compute"]``. No
surface builds one yet (#285 gives the CLI and the API's default their first, #287 the app's
control), so a ``ComputeChoice`` is made only by hand, in Python.
"""

from typing import Annotated
from typing import Literal

from pydantic import BaseModel
from pydantic import Field
from pydantic import field_validator

from detail.core.dataclasses import ComputeTarget
from detail.core.utils import best_supported_backend


class ComputeChoice(BaseModel):
    backend: Literal["cuda", "mps", "cpu"] | None = Field(
        None,
        description="What runs the model: an NVIDIA GPU (cuda), an Apple GPU (mps) or the "
        "CPU. Left empty: the fastest one this computer has that the model can run on.",
        json_schema_extra={"label": "Backend", "advanced": True},
    )
    gpus: Literal["any"] | list[Annotated[int, Field(ge=0)]] = Field(
        "any",
        description="Which GPUs this run may use: any free GPU, or the GPU numbers listed, "
        "as `nvidia-smi` and `detail doctor` show them. The run waits until one is free. "
        "Only for cuda.",
        json_schema_extra={"label": "GPUs", "advanced": True},
    )

    @field_validator("gpus")
    @classmethod
    def _no_gpu_listed_twice(cls, gpus: str | list[int]) -> str | list[int]:
        if isinstance(gpus, list):
            seen: set[int] = set()
            for number in gpus:
                if number in seen:
                    raise ValueError(f"GPU {number} is listed twice")
                seen.add(number)
        return gpus

    def to_target(self, supported_backends: list[str]) -> ComputeTarget:
        """The ``ComputeTarget`` this choice names for a component.

        A backend left empty becomes the fastest one this computer has that the component
        supports. On cuda, ``gpus="any"`` asks for any free GPU and a list names the GPUs.
        On mps and the CPU, ``"any"`` names no GPU; a list of numbers is carried as it is,
        so the check of the target (``utils.resolve_compute``) refuses it.

        Args:
            supported_backends: The backends the component accepts.

        Returns:
            The target, not yet checked against this computer.
        """
        backend = self.backend or best_supported_backend(supported_backends)
        if self.gpus == "any":
            return ComputeTarget(
                backend, None, None, None, any_free_gpu=backend == "cuda"
            )
        return ComputeTarget(backend, list(self.gpus), None, None)
