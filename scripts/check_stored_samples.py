"""Check that today's code still writes the shapes the table of formats records.

    python scripts/check_stored_samples.py

It builds a fresh sample of every kind of file Detail writes
(``scripts/build_stored_samples.py --models stand-in``) into a temporary folder, then
checks that every file of the build matches exactly one line of ``core/formats.py`` and
that the shape of every file matches the saved shape of its format's current number and
newest revision (``DESIGN_PLAN.md`` sections 2 and 28). It exits 0, or 1 after printing
each difference, and removes the temporary folder.

A line whose saved shape is still to be written from the first set that holds its file
(named, with its reason, in ``tests/stored_samples/shapes.py::NO_SAMPLE_YET``) has
nothing to be compared with: its files are placed, and not compared. They are the job
queue's own files, which a build leaves in its config folder.

It runs on its own and as the CI job ``stored-samples``, never inside the test run: a
build runs every module, which would count against the per-test hang watchdog and
``tests/test_real_run_budget.py``. ``--built DIR`` checks a build that already exists and
leaves it in place.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

ADVICE = (
    "If that is intended, add a ShapeChange to core/formats.py (raise the number if an "
    "older Detail would misread the file), run python scripts/build_stored_samples.py "
    "--out <dir> --set <next label> --save-shapes, and say in the pull request what "
    "changed."
)


def messages(differences: dict[str, list[str]]) -> list[str]:
    """One message per format whose fresh files differ from its saved shape."""
    out = []
    for name, lines in sorted(differences.items()):
        if not name:
            out.append(
                "these files match no line of core/formats.py, or more than one "
                f"({'; '.join(lines)}). Every kind of file Detail writes has exactly one "
                "line: add or correct it."
            )
            continue
        out.append(
            f"{name}: this Detail now writes a different shape ({'; '.join(lines)}). "
            + ADVICE
        )
    return out


def compare(built: Path) -> int:
    """Compare the build under ``built`` with the table and print what differs.

    Returns:
        0 when every file is placed once and matches its saved shape, else 1.
    """
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from tests.stored_samples import shapes

    found = messages(shapes.differences(built))
    for message in found:
        print(message)
    if not found:
        print("stored samples: every file matches the table of formats")
    return 1 if found else 0


def build(out: Path) -> int:
    """Build a fresh stand-in sample under ``out``; returns the build's exit status."""
    command = [
        sys.executable,
        str(REPO / "scripts" / "build_stored_samples.py"),
        "--out",
        str(out),
        "--models",
        "stand-in",
    ]
    return subprocess.run(command, cwd=REPO, check=False).returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--built",
        type=Path,
        default=None,
        help="check this finished build instead of building one",
    )
    args = parser.parse_args(argv)
    if args.built is not None:
        return compare(args.built.expanduser().resolve())
    with tempfile.TemporaryDirectory(prefix="detail-samples-") as folder:
        out = Path(folder) / "build"
        out.mkdir()
        status = build(out)
        if status != 0:
            print(f"error: the sample build failed (exit {status})", file=sys.stderr)
            return 2
        return compare(out)


if __name__ == "__main__":
    sys.exit(main())
