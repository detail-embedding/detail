"""The keypoint lookups know the built-in methods in a process that has imported none (§26).

**The class: a lookup by id that depends on an import something else happened to make.** Built-in
keypoint methods register themselves when their modules are imported. The app's form and every
launcher import them first; ``Experiment.test_keypoints`` does not. While ``dinov3_match`` was the
only one it was found by luck, because the assignment code imports a helper from its package. A
second method, in a package nothing on that path imports, was not: ``detail keypoints test`` with
the default method would have answered that it does not learn from an example set. The import is
made in the lookups (``models.resolve.ensure_keypoint_methods``), which also covers a bare process
asking a run's method for its score cut-off.

**Why this is a fresh interpreter.** The suite's own process has long since imported every method,
and the registry fixtures add their own, so an in-process test passes with the fix removed. The
registry is a fact about a process, so the process has to be a new one.
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import detail

ROOT = Path(detail.__file__).resolve().parents[1]

SNIPPET = textwrap.dedent("""
    import sys

    from detail.api.experiment import Experiment

    experiment = Experiment.create("e", sys.argv[1])
    experiment.create_recording("recording_001")
    try:
        experiment.test_keypoints(
            example_set="ex_01",
            tracking={"recording_001": "track_01"},
            model_id="no_such_method",
        )
    except ValueError as error:
        print(error)
    """)

LOOKUP = textwrap.dedent("""
    from detail.models.resolve import keypoint_method_class

    print(keypoint_method_class(None, "dinov3_conv_head").__name__)
    """)


def _bare(code, *args) -> str:
    done = subprocess.run(
        [sys.executable, "-c", code, *args],
        capture_output=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        cwd=ROOT,
    )
    assert done.returncode == 0, done.stderr[-800:]
    return done.stdout.strip().splitlines()[-1]


def test_a_bare_process_finds_every_built_in_teacher(tmp_path):
    refusal = _bare(SNIPPET, str(tmp_path))
    assert "'no_such_method' is not one" in refusal
    assert "['dinov3_conv_head', 'dinov3_match']" in refusal


def test_a_bare_process_finds_a_methods_class():
    assert _bare(LOOKUP) == "DINOv3ConvHead"
