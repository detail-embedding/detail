"""Where a command runs: one ``--backend`` / ``--device`` pair for every command (#156).

**Left out means the same as everywhere else.** A command passes ``None`` when ``--backend`` is
left out, and the stage resolves it (``core.utils.resolve_compute``): the fastest backend this
machine has that the model or trainer runs on, written into the run record. The Python API and
the app mean the same by "not chosen". Before this, six commands and ``keypoints detect``
defaulted to ``cpu`` while the API and the app took the fastest, so the same run was many times
slower from a terminal, and three other commands each spelled "best available" in their own
words — two of them wrongly ("CUDA if available, else CPU" on a Mac that has MPS).

**The help and the defaults are ``ComputeChoice``'s** (``configs/compute.py``, the one model
of the compute choice; ``DESIGN_PLAN.md`` §6 *The compute choice*). ``--backend`` is its
``backend`` and ``--device`` its ``gpus``: each option's help is the field's, and a target is
built by the model's own ``to_target``. So ``--backend cuda`` with no ``--device`` means any
free GPU, the model's default, where it meant GPU 0 before the job queue: the queue gives the
run a GPU that is free when it starts.

**A device number needs CUDA.** ``--device`` names a CUDA device, so with no ``--backend`` it
is refused rather than read as ``--backend cuda``: a refusal saying what to add is clearer than
guessing, and before this ``--device`` alone was dropped without a word on three commands.

**Every backend option in ``detail/cli*.py`` is made here.** ``tests/test_cli_compute.py`` walks
the command tree and fails on a backend or device option that is not.
"""

from collections.abc import Callable

import click
import pydantic

from detail.configs.compute import ComputeChoice
from detail.core.dataclasses import ComputeTarget

_FIELDS = ComputeChoice.model_fields

#: The backends ``--backend`` takes: the ones ``ComputeChoice.backend`` does.
BACKENDS = ("cpu", "cuda", "mps")


def backend_help(subject: str = "") -> str:
    """``--backend``'s help: ``ComputeChoice.backend``'s, after ``subject`` when a command
    has a second step that runs somewhere of its own (``"Training backend"``)."""
    said = _FIELDS["backend"].description
    return f"{subject}. {said}" if subject else said


def device_help(prefix: str = "") -> str:
    """``--device``'s help: ``ComputeChoice.gpus``'s, then how the option spells a list
    and what it needs."""
    return (
        f"{_FIELDS['gpus'].description} One GPU number each time the option is given "
        f"(repeatable; needs --{prefix}backend cuda). Left out: any free GPU."
    )


def backend_options(prefix: str = "", subject: str = "") -> Callable:
    """``--<prefix>backend`` and ``--<prefix>device``, as one decorator.

    ``prefix`` names a second step that runs somewhere of its own (``"label-"``,
    ``"train-"``); the parameters are ``<prefix>backend`` and ``<prefix>devices`` with ``-``
    as ``_``. Pass both to :func:`compute_target` with the same ``prefix``.
    """
    name = prefix.replace("-", "_")

    def decorate(command: Callable) -> Callable:
        command = click.option(
            f"--{prefix}device",
            f"{name}devices",
            multiple=True,
            type=int,
            help=device_help(prefix),
        )(command)
        return click.option(
            f"--{prefix}backend",
            f"{name}backend",
            type=click.Choice(BACKENDS),
            default=_FIELDS["backend"].default,
            help=backend_help(subject),
        )(command)

    return decorate


def compute_target(
    backend: str | None, devices: tuple[int, ...] | None, *, prefix: str = ""
) -> ComputeTarget | None:
    """The target the options name, or ``None`` for the stage to choose.

    A backend with no device is ``ComputeChoice``'s default for its GPUs: on cuda, any
    free GPU. Device numbers are the GPUs the run may use.

    Raises:
        click.UsageError: A device number without ``--<prefix>backend cuda``, or device
            numbers ``ComputeChoice`` refuses (a negative one, one given twice).
    """
    if devices and backend != "cuda":
        given = f"--{prefix}backend {backend}" if backend else f"no --{prefix}backend"
        raise click.UsageError(
            f"--{prefix}device picks a CUDA device, and this has {given}; "
            f"add --{prefix}backend cuda"
        )
    if backend is None:
        return None
    chosen = {"gpus": list(devices)} if devices else {}
    try:
        choice = ComputeChoice(backend=backend, **chosen)
    except pydantic.ValidationError as refused:
        # The model's own sentence about the numbers. Its other answer, that the value
        # is not the word "any", is about a form the option cannot spell.
        errors = refused.errors()
        about = next((e for e in errors if e["type"] != "literal_error"), errors[0])
        said = about["msg"].removeprefix("Value error, ")
        raise click.UsageError(f"--{prefix}device: {said}") from refused
    return choice.to_target([backend])
