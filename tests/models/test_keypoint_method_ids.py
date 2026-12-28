"""No code decides what a keypoint method is by comparing its id (§26 *Keypoint heads*).

**The class.** While ``dinov3_match`` was the only method that learned from examples, its id
stood in for three different facts: which method new work starts with, which methods need an
example set, and whose scores a cut-off applies to. A second method made each of them wrong in
its own place, silently: a form opening on the old one, a cut-off left unset for a method whose
scores are probabilities. So the default is named once (``DEFAULT_KEYPOINT_METHOD``) and the
rest is read from the class (``needs_examples``, ``score_spec``, ``default_track_method``).

**Scope.** String constants equal to a registered example-set method's id anywhere in
``detail/``, docstrings and comments aside. It cannot see an id built from pieces.
"""

import ast
import inspect
import pathlib

from detail.api import keypoint_distill
from detail.api.experiment import Experiment
from detail.core.keypoints import DEFAULT_KEYPOINT_METHOD
from detail.core.registries import KEYPOINT_MODELS
from detail.models import resolve

REPO = pathlib.Path(__file__).resolve().parents[2]

#: Where an id may be written, and why it is that method and no other that is meant.
ALLOWED = {
    ("detail/models/patch_match/dinov3_match.py", "dinov3_match"): "registers it",
    ("detail/models/keypoint_heads/dinov3_conv_head.py", "dinov3_conv_head"): (
        "registers it"
    ),
    ("detail/core/keypoints.py", "dinov3_conv_head"): "DEFAULT_KEYPOINT_METHOD itself",
    ("detail/models/resolve.py", "dinov3_match"): (
        "few_examples_note names the method that may do better with one or two examples"
    ),
    ("detail/cli_keypoints.py", "dinov3_match"): (
        "--teacher patch has always meant patch matching, and scripts say it"
    ),
}


def _ids() -> set[str]:
    resolve.ensure_keypoint_methods()
    return {m for m, c in KEYPOINT_MODELS.items() if c.needs_examples}


def _uses(source: str, ids: set[str]) -> set[str]:
    return {
        node.value
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Constant) and node.value in ids
    }


def test_the_scan_catches_a_planted_id_and_not_a_docstring():
    source = '"""dinov3_match does this."""\nif model_id == "dinov3_match":\n    pass\n'
    assert _uses(source, {"dinov3_match"}) == {"dinov3_match"}
    assert _uses('"""dinov3_match does this."""\n', {"dinov3_match"}) == set()


def test_a_methods_id_is_written_only_where_that_method_is_meant():
    ids = _ids()
    assert {"dinov3_match", "dinov3_conv_head"} <= ids
    found = {
        (path.relative_to(REPO).as_posix(), used)
        for path in sorted((REPO / "detail").rglob("*.py"))
        for used in _uses(path.read_text(encoding="utf-8-sig"), ids)
    }
    assert found - set(ALLOWED) == set(), (
        "a keypoint method's id is compared or defaulted here; read the default from "
        "core.keypoints.DEFAULT_KEYPOINT_METHOD, or the fact from the method's class"
    )
    assert set(ALLOWED) - found == set(), "stale entries: delete them"


def test_every_way_to_start_new_work_defaults_to_the_same_method():
    """Each API function that names a method, found by its parameter, not from a list."""
    defaults = {
        (name, p.name): p.default
        for owner in (Experiment, keypoint_distill)
        for name, fn in inspect.getmembers(owner, inspect.isfunction)
        for p in inspect.signature(fn).parameters.values()
        if "keypoint" in name
        and p.name == "model_id"
        and p.default not in (None, inspect.Parameter.empty)
    }
    assert {name for name, _p in defaults} >= {
        "distill_keypoints",
        "keypoint_dataset",
        "keypoint_test",
    }, defaults
    assert set(defaults.values()) == {DEFAULT_KEYPOINT_METHOD}
    assert KEYPOINT_MODELS[DEFAULT_KEYPOINT_METHOD].needs_examples


def test_few_examples_are_said_and_only_for_a_method_that_minds():
    note = resolve.few_examples_note
    assert note("dinov3_conv_head", 2).startswith("2 example frames: ")
    assert "dinov3_match" in note("dinov3_conv_head", 1)
    assert note("dinov3_conv_head", 3) is None and note("dinov3_match", 1) is None
    assert note("a_student", 1) is None and note(None, 1) is None


def test_a_methods_name_is_read_from_its_class():
    label = resolve.keypoint_method_label
    assert label("dinov3_conv_head") == "DINOv3 convolutional head"
    assert label("dinov3_match") == "DINOv3 patch matching"
    assert label("my_student") == "my_student"
    named = [KEYPOINT_MODELS[m].display_name for m in _ids()]
    assert all(named) and len(set(named)) == len(named)
