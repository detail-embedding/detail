"""Where a command runs: one ``--backend`` / ``--device`` pair for every command (#156).

**Left out means the same as everywhere else.** A command passes ``None`` when ``--backend`` is
left out, and the stage resolves it (``core.utils.resolve_compute``): the fastest backend this
machine has that the model or trainer runs on, written into the run record. The Python API and
the app mean the same by "not chosen". Before this, six commands and ``keypoints detect``
defaulted to ``cpu`` while the API and the app took the fastest, so the same run was many times
slower from a terminal, and three other commands each spelled "best available" in their own
words — two of them wrongly ("CUDA if available, else CPU" on a Mac that has MPS).

**A device number needs CUDA.** ``--device`` names a CUDA device, so with no ``--backend`` it
is refused rather than read as ``--backend cuda``: a refusal saying what to add is clearer than
guessing, and before this ``--device`` alone was dropped without a word on three commands.

**Every backend option in ``detail/cli*.py`` is made here.** ``tests/test_cli_compute.py`` walks
the command tree and fails on a backend or device option that is not.
"""

from collections.abc import Callable

import click

from detail.core.dataclasses import ComputeTarget

BACKENDS = ("cpu", "cuda", "mps")

#: What every ``--backend`` says about leaving it out.
LEFT_OUT = (
    "Left out: the fastest this machine has that the model runs on (CUDA, then MPS, then "
    "CPU)."
)


def backend_options(prefix: str = "", subject: str = "Compute backend") -> Callable:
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
            help=f"GPU number, as `nvidia-smi` shows it (repeatable; needs "
            f"--{prefix}backend cuda). Left out: the first GPU the program can see.",
        )(command)
        return click.option(
            f"--{prefix}backend",
            f"{name}backend",
            type=click.Choice(BACKENDS),
            default=None,
            help=f"{subject}. {LEFT_OUT}",
        )(command)

    return decorate


def compute_target(
    backend: str | None, devices: tuple[int, ...] | None, *, prefix: str = ""
) -> ComputeTarget | None:
    """The target the options name, or ``None`` for the stage to choose.

    Raises:
        click.UsageError: A device number without ``--<prefix>backend cuda``.
    """
    if devices and backend != "cuda":
        given = f"--{prefix}backend {backend}" if backend else f"no --{prefix}backend"
        raise click.UsageError(
            f"--{prefix}device picks a CUDA device, and this has {given}; "
            f"add --{prefix}backend cuda"
        )
    if backend is None:
        return None
    return ComputeTarget(
        backend=backend,
        device_indices=list(devices) if devices else None,
        cloud_provider=None,
        cloud_instance=None,
    )
