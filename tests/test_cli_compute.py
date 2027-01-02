"""Leaving out ``--backend`` means the same on every surface: the fastest the model runs on (#156).

**The class.** *A surface that spells its own default for a value the API resolves.* The CLI's
shared ``--backend`` said ``default="cpu"``, and ``keypoints detect`` copied it, while the Python
API and the app took the fastest backend present, so the same run was many times slower from a
terminal with nothing saying why but ``[default: cpu]``. Three other commands spelled "best
available" each in their own words, two wrongly for a Mac ("CUDA if available, else CPU" where
the trainer also runs on MPS). It had been fixed once before at one command (``tools
quick-segment``, `docs/recorded_classes.md`), at that command, and the other seven kept it.

Two more of the same family came with it:

- **A processing config with no backend passed ``validate()`` and failed later.** Detection
  skipped its backend checks when ``compute`` was absent and ``build_job`` raised
  ``KeyError('compute')``; embedding and keypoint detect raised it in ``validate()``. Only the
  API wrappers that happened to fill one in (``run_embedding``, ``run_keypoints``) avoided it;
  ``run_detection`` and ``run_prompt_test`` required one.
- **``--device`` without ``--backend`` was dropped.** Three commands built no target at all
  when ``--backend`` was left out, so ``--device 1`` ran on GPU 0 without a word, and the
  ``--teacher detect`` branch of ``keypoints test`` / ``keypoints distill`` / ``dataset
  keypoints`` refused ``--label-backend`` but never looked at ``--label-device``.
- **An API path picked its own default.** ``compute or default_compute(...)`` stood in the
  API's training, labeling, distill and recording methods and in the keypoint teacher test,
  each skipping some of the checks a typed target gets.

**How it hid.** Every test passed a backend. A default is wrong only where nobody chose one.

**The rule.**

- A surface passes ``None`` for "not chosen". A stage resolves it in ``validate()`` through
  ``core.utils.resolve_compute`` — the fastest backend this machine has that the component runs
  on — and writes it back, so the run record says what ran. The API methods that launch a
  run without a stage (training, labeling, the prompt test) call the same function. The
  supported-backend, install and CUDA-device checks live there too, once; the scans below fail
  on a copy of them anywhere else, and on a call to ``default_compute`` or
  ``best_supported_backend`` outside the files ``MAY_PICK_A_DEFAULT`` names with a reason.
- Every CLI backend option comes from ``cli_compute.backend_options``: ``--<prefix>backend``
  defaulting to ``None`` with one help text, and ``--<prefix>device``, which needs ``cuda``.
  The walk below fails on a backend or device option made any other way.

**The same class, one level down (#285): the default for the GPUs.** With the job queue the
default on cuda is any free GPU. It is written once, in ``configs/compute.py::ComputeChoice``
(``DESIGN_PLAN.md`` §6 *The compute choice*): ``default_compute`` returns that model's
target, ``--backend`` and ``--device`` take their help and their defaults from its two
fields, and ``compute_target`` builds its target with the model's ``to_target``. A surface
that spelled the default itself would go on naming GPU 0, or no GPU, for a run the queue
could have put on a free one, and nothing would fail: the run still runs. So the walk also
fails on an option whose help or default is not the model's.
"""

from __future__ import annotations

import ast
import pathlib
import typing

import click
import pytest
from click.testing import CliRunner

import detail
from detail.cli import main
from detail.cli_compute import BACKENDS, backend_options, compute_target
from detail.configs.compute import ComputeChoice
from detail.core.dataclasses import ComputeTarget, Prompt, PromptTarget, TextCue
from detail.core.utils import default_compute, resolve_compute

PACKAGE = pathlib.Path(detail.__file__).parent

#: The two fields of the one model of the compute choice: where every option's help and
#: default come from.
_CHOICE = ComputeChoice.model_fields

#: ``"command path --option"`` → why it is not a ``backend_options`` pair.
NOT_A_BACKEND_PAIR = {
    "keypoints examples sample --device": (
        "names a torch device (cpu, cuda, mps) for one DINOv3 pass, not a CUDA index, and "
        "already defaults to the best one present"
    ),
}


def _commands(group: click.Group, path: tuple[str, ...] = ()):
    for name, command in group.commands.items():
        here = (*path, name)
        if isinstance(command, click.Group):
            yield from _commands(command, here)
        else:
            yield " ".join(here), command


def _left_out(param: click.Option) -> object:
    """What a command is handed for ``param`` when the option is left out, found by
    parsing no arguments: how click spells "no default" differs between its versions."""
    probe = click.Command("probe", params=[param], callback=lambda **given: given)
    return probe.main([], standalone_mode=False)[param.name]


def _backend_problems(root: click.Group) -> list[str]:
    problems = []
    for path, command in _commands(root):
        options = {
            opt: param
            for param in command.params
            if isinstance(param, click.Option)
            for opt in param.opts
        }
        for opt, param in options.items():
            where = f"{path} {opt}"
            if where in NOT_A_BACKEND_PAIR:
                continue
            if opt.endswith("backend"):
                prefix = opt[2 : -len("backend")]
                if _left_out(param) != _CHOICE["backend"].default:
                    problems.append(f"{where} defaults to {param.default!r}, not None")
                if not (param.help or "").endswith(_CHOICE["backend"].description):
                    problems.append(f"{where} does not say what leaving it out means")
                if f"--{prefix}device" not in options:
                    problems.append(f"{where} has no --{prefix}device beside it")
            elif opt.endswith("device"):
                prefix = opt[2 : -len("device")]
                if f"--{prefix}backend" not in options:
                    problems.append(f"{where} has no --{prefix}backend beside it")
                said = param.help or ""
                if not said.startswith(_CHOICE["gpus"].description):
                    problems.append(f"{where} does not say which GPUs a run may use")
                if f"needs --{prefix}backend cuda" not in said:
                    problems.append(f"{where} does not say it needs CUDA")
                if not said.endswith("Left out: any free GPU."):
                    problems.append(f"{where} does not say what leaving it out means")
                # Left out is no number at all, which `compute_target` reads as the
                # model's default: a default written on the option would be a number.
                if not param.multiple or _left_out(param) != ():
                    problems.append(f"{where} has a default of its own")
    return problems


def test_every_backend_option_means_the_stage_picks():
    assert _backend_problems(main) == [], (
        "make every backend/device option with cli_compute.backend_options, or record why "
        "not in NOT_A_BACKEND_PAIR"
    )


def test_every_not_a_backend_pair_entry_still_names_an_option():
    found = {
        f"{path} {opt}"
        for path, command in _commands(main)
        for param in command.params
        for opt in getattr(param, "opts", ())
    }
    assert set(NOT_A_BACKEND_PAIR) <= found, set(NOT_A_BACKEND_PAIR) - found


def test_the_walk_catches_a_planted_cpu_default_and_a_lone_device():
    @click.group()
    def planted():
        pass

    @planted.command("run")
    @click.option("--backend", type=click.Choice(["cpu", "cuda"]), default="cpu")
    @click.option("--label-device", "label_devices", multiple=True, type=int)
    def run(backend, label_devices):
        pass

    problems = _backend_problems(planted)
    assert any("defaults to 'cpu'" in p for p in problems), problems
    assert any("--label-device has no --label-backend" in p for p in problems), problems


def test_the_walk_catches_help_and_a_default_that_are_not_the_models():
    """A pair written by hand, as every pair was before #285: its own words for leaving
    the backend out, and GPU 0 as the device's default."""

    @click.group()
    def planted():
        pass

    @planted.command("run")
    @click.option(
        "--backend",
        type=click.Choice(["cpu", "cuda"]),
        default=None,
        help="Compute backend. Left out: CUDA if available, else CPU.",
    )
    @click.option(
        "--device",
        "devices",
        multiple=True,
        type=int,
        default=(0,),
        help="GPU number (needs --backend cuda). Left out: the first GPU.",
    )
    def run(backend, devices):
        pass

    assert _backend_problems(planted) == [
        "run --backend does not say what leaving it out means",
        "run --device does not say which GPUs a run may use",
        "run --device does not say what leaving it out means",
        "run --device has a default of its own",
    ]


def test_a_pair_made_by_backend_options_passes_the_walk_with_any_prefix():
    @click.group()
    def made():
        pass

    @made.command("run")
    @backend_options()
    @backend_options("train-", "Training backend")
    def run(backend, devices, train_backend, train_devices):
        pass

    assert _backend_problems(made) == []
    options = {
        opt: param for param in made.commands["run"].params for opt in param.opts
    }
    assert options["--backend"].help == _CHOICE["backend"].description
    assert options["--train-backend"].help == (
        "Training backend. " + _CHOICE["backend"].description
    )
    assert "needs --train-backend cuda" in options["--train-device"].help


def test_the_backends_offered_are_the_models():
    """``--backend``'s choices are the values ``ComputeChoice.backend`` takes."""
    for backend in BACKENDS:
        assert ComputeChoice(backend=backend).backend == backend
    literal = next(
        arg
        for arg in typing.get_args(_CHOICE["backend"].annotation)
        if arg is not type(None)
    )
    assert sorted(typing.get_args(literal)) == sorted(BACKENDS)


# --------------------------------------------------------------------------- #
# The CLI hands "not chosen" through, and refuses a device without CUDA
# --------------------------------------------------------------------------- #


def test_left_out_is_none_and_chosen_is_a_target():
    assert compute_target(None, ()) is None
    target = compute_target("cuda", (1, 2))
    assert (target.backend, target.device_indices) == ("cuda", [1, 2])
    assert compute_target("mps", ()).device_indices is None


def test_cuda_with_no_device_is_the_models_default_any_free_gpu():
    """``--backend cuda`` alone meant GPU 0. It now means what ``ComputeChoice`` means
    by GPUs left at their default, which the queue reads as any free GPU."""
    assert ComputeChoice().gpus == "any"
    target = compute_target("cuda", ())
    assert target == ComputeChoice(backend="cuda").to_target(["cuda"])
    assert target == ComputeTarget("cuda", None, None, None, any_free_gpu=True)
    assert compute_target("cuda", None) == target  # a caller with no device option


def test_named_devices_are_those_gpus_and_not_any_free_one():
    for prefix in ("", "label-"):
        target = compute_target("cuda", (2, 0), prefix=prefix)
        assert target == ComputeChoice(backend="cuda", gpus=[2, 0]).to_target(["cuda"])
        assert target == ComputeTarget("cuda", [2, 0], None, None)
        assert target.any_free_gpu is False


@pytest.mark.parametrize("backend", ["cpu", "mps"])
def test_a_backend_with_no_gpus_names_none_and_asks_for_none(backend):
    assert compute_target(backend, ()) == ComputeTarget(backend, None, None, None)


@pytest.mark.parametrize(
    "devices,said",
    [
        ((1, 0, 1), "--train-device: GPU 1 is listed twice"),
        ((0, -2), "--train-device: Input should be greater than or equal to 0"),
    ],
    ids=["twice", "negative"],
)
def test_device_numbers_the_model_refuses_are_a_usage_error(devices, said):
    """The model's own check and its own sentence, as one usage error: a
    ``pydantic.ValidationError`` would reach the user as a traceback."""
    with pytest.raises(click.UsageError) as refused:
        compute_target("cuda", devices, prefix="train-")
    assert refused.value.message == said


@pytest.mark.parametrize("backend", [None, "cpu", "mps"])
def test_a_device_without_cuda_is_refused_saying_what_to_add(backend):
    with pytest.raises(click.UsageError, match="add --train-backend cuda"):
        compute_target(backend, (1,), prefix="train-")


def test_a_command_refuses_a_lone_device(tmp_path):
    from detail.api.experiment import Experiment

    experiment = Experiment.create("e", tmp_path)
    result = CliRunner().invoke(
        main,
        [
            "train",
            "run",
            "--experiment",
            str(experiment.dir),
            "--dataset",
            "ds_01",
            "--name",
            "m",
            "--device",
            "1",
        ],
    )
    assert result.exit_code == 2, result.output
    assert "add --backend cuda" in result.output


@pytest.mark.parametrize(
    "command",
    [["keypoints", "test"], ["keypoints", "distill"], ["dataset", "keypoints"]],
)
def test_a_detect_teacher_refuses_a_label_device_it_would_drop(tmp_path, command):
    """``--teacher detect`` reads finished runs and refuses ``--label-backend``; a lone
    ``--label-device`` used to fall through that check and vanish."""
    from detail.api.experiment import Experiment

    experiment = Experiment.create("e", tmp_path)
    result = CliRunner().invoke(
        main,
        [
            *command,
            "--experiment",
            str(experiment.dir),
            "--teacher",
            "detect",
            "--detect-run",
            "recording_001:kd_01",
            *(["--name", "m", "--n-frames", "10"] if command[-1] != "test" else []),
            "--label-device",
            "1",
        ],
    )
    assert result.exit_code != 0, result.output
    assert "--label-device are for --teacher patch" in result.output, result.output


# --------------------------------------------------------------------------- #
# The stage resolves it, once, and writes it back
# --------------------------------------------------------------------------- #


def test_a_detection_config_with_no_backend_runs_on_the_fastest_it_supports(
    tmp_path, monkeypatch
):
    from detail.core.registries import MODELS
    from detail.pipeline import detection
    from detail.storage import recording as recording_store
    from tests.pipeline.test_detection import _FakeDetector, _setup

    monkeypatch.setitem(MODELS, "fake_detector", _FakeDetector)
    recording_dir, _ = _setup(tmp_path)
    data = recording_store.read_recording(recording_dir)
    config = {
        "model_id": "fake_detector",
        "prompt": Prompt(targets=[PromptTarget("mouse", TextCue("mouse"))]),
    }
    module = detection.DetectionModule()
    validated = module.validate(recording_dir, data, config)
    expected = default_compute(_FakeDetector.supported_backends)
    assert validated["compute"] == expected  # written back, so the record says what ran
    assert module.build_job("recording_001", "det_01", validated).compute == expected


class _Component:
    def __init__(self, backends):
        self.backends = backends
        self.checked = []

    def check_backend(self, backend):
        self.checked.append(backend)


def test_resolve_compute_checks_what_was_asked_and_names_the_component():
    cuda_only = _Component(["cuda"])
    with pytest.raises(
        ValueError, match="model 'm' does not support the 'cpu' backend"
    ):
        resolve_compute(
            ComputeTarget("cpu", None, None, None),
            cuda_only.backends,
            what="model 'm'",
            check_backend=cuda_only.check_backend,
        )
    cpu = _Component(["cpu"])
    resolved = resolve_compute(
        None, cpu.backends, what="trainer 't'", check_backend=cpu.check_backend
    )
    assert resolved.backend == "cpu"
    assert cpu.checked == ["cpu"]  # the install check ran on the chosen backend


def test_resolve_compute_says_when_nothing_here_can_run_it(monkeypatch):
    from detail.core import utils

    monkeypatch.setattr(utils, "cuda_available", lambda: False)
    with pytest.raises(ValueError, match="runs only on \\['cuda'\\], and this machine"):
        resolve_compute(None, ["cuda"], what="model 'sam3'")


# --------------------------------------------------------------------------- #
# The checks live in one place
# --------------------------------------------------------------------------- #

#: Files that may compare a backend against a component's ``supported_backends``, and why.
CHECKS_MAY_LIVE_IN = {
    "core/utils.py": "resolve_compute and resolve_device, the shared checks themselves",
}


def _backend_membership_checks(source: str) -> int:
    """``<x>.backend not in <y>.supported_backends`` comparisons in ``source``."""
    count = 0
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Compare):
            continue
        for op, right in zip(node.ops, node.comparators):
            names = {n.attr for n in ast.walk(right) if isinstance(n, ast.Attribute)}
            if isinstance(op, (ast.In, ast.NotIn)) and "supported_backends" in names:
                count += 1
    return count


def test_no_stage_or_api_method_copies_the_backend_checks():
    copies = [
        path.relative_to(PACKAGE).as_posix()
        for path in sorted(PACKAGE.rglob("*.py"))
        if path.relative_to(PACKAGE).as_posix() not in CHECKS_MAY_LIVE_IN
        and _backend_membership_checks(path.read_text(encoding="utf-8-sig"))
    ]
    assert copies == [], (
        "check a backend through core.utils.resolve_compute, which also resolves a missing "
        f"one and runs the install and CUDA-device checks: {copies}"
    )


def test_the_scan_catches_a_planted_copy():
    planted = (
        "if compute.backend not in model.supported_backends:\n"
        "    raise ValueError('no')\n"
    )
    assert _backend_membership_checks(planted) == 1
    assert (
        _backend_membership_checks(
            "x = resolve_compute(c, m.supported_backends, what='m')"
        )
        == 0
    )


#: Files that may pick a default backend themselves rather than through ``resolve_compute``,
#: and why. An entry that no longer picks one fails (``test_every_pick_entry_still_picks``).
MAY_PICK_A_DEFAULT = {
    "core/utils.py": "default_compute and resolve_compute themselves",
    "configs/compute.py": (
        "ComputeChoice.to_target is the pick itself, for a choice whose backend was left "
        "empty: default_compute returns ComputeChoice().to_target(...), and its target is "
        "checked by resolve_compute like any other"
    ),
    "gui/compute_target.py": (
        "the app's compute row shows its pick before the run, where the user can change it, "
        "and hands the run an explicit target"
    ),
    "api/keypoint_distill.py": (
        "a detect-run teacher resumes the compute its run recorded; the pick is only for a run "
        "recorded without one"
    ),
    "pipeline/subject_frames.py": (
        "embed_subjects takes a torch device name (`keypoints examples sample --device`), "
        "not a ComputeTarget"
    ),
}

_PICKERS = {"default_compute", "best_supported_backend"}


def _default_picks(source: str) -> int:
    """Calls to ``default_compute`` / ``best_supported_backend`` in ``source``."""
    return sum(
        isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Name) and node.func.id in _PICKERS)
            or (isinstance(node.func, ast.Attribute) and node.func.attr in _PICKERS)
        )
        for node in ast.walk(ast.parse(source))
    )


def _picks_by_file() -> dict[str, int]:
    return {
        path.relative_to(PACKAGE).as_posix(): _default_picks(
            path.read_text(encoding="utf-8-sig")
        )
        for path in sorted(PACKAGE.rglob("*.py"))
    }


def test_no_surface_or_api_method_picks_its_own_default():
    """``compute or default_compute(...)`` is the copy the class started from: it skips the
    checks ``resolve_compute`` makes on a target somebody typed."""
    copies = [
        rel
        for rel, picks in _picks_by_file().items()
        if picks and rel not in MAY_PICK_A_DEFAULT
    ]
    assert copies == [], (
        "pass None on to the stage, or call core.utils.resolve_compute, rather than picking "
        f"a default here (or record why in MAY_PICK_A_DEFAULT): {copies}"
    )


def test_every_pick_entry_still_picks():
    picks = _picks_by_file()
    assert [rel for rel in MAY_PICK_A_DEFAULT if not picks.get(rel)] == []


def test_the_pick_scan_catches_a_planted_default():
    assert _default_picks("c = compute or default_compute(m.supported_backends)") == 1
    assert _default_picks("b = utils.best_supported_backend(['cuda', 'cpu'])") == 1
    assert _default_picks("from detail.core.utils import default_compute") == 0
