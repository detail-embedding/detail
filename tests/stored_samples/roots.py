"""Which of Detail's roots each file of a placed sample set is under.

A sample set holds an experiment, a workspace, the machine folders and what exports wrote,
side by side (``DESIGN_PLAN.md`` section 28). The table of formats places a file by a
root and a path from that root (``core/formats.py``), so the tests that match a set's
files against the table first say which root a file is under.
"""

from __future__ import annotations

from detail.core import formats

EXPERIMENT = "workspace/samples/"
#: The copies of Detail's code, in their default place: one folder per computer id under
#: the config folder, each of which is a ``code_copies`` root (``storage/code_copies.py``).
CODE_COPIES = "machine/config/code/"

#: Where each root is in a placed set, most specific first.
_PREFIXES: tuple[tuple[str, str], ...] = (
    (EXPERIMENT, "experiment"),
    ("workspace/", "workspace"),
    ("machine/config/", "config_dir"),
    ("machine/models/", "model_cache"),
    ("machine/previews/", "preview_cache"),
)


def root_of(rel_path: str) -> tuple[str, str]:
    """``(root, path from that root)`` for a file of a placed set.

    Each folder under ``exports/`` is one export folder. ``videos/`` holds the videos a
    recording uses in place: files a person handed in.
    """
    if rel_path.startswith(CODE_COPIES):
        # More specific than the config folder it is in, so it is asked first.
        _, _, inside = rel_path[len(CODE_COPIES) :].partition("/")
        return "code_copies", inside
    for prefix, root in _PREFIXES:
        if rel_path.startswith(prefix):
            return root, rel_path[len(prefix) :]
    if rel_path.startswith("exports/"):
        _, _, inside = rel_path[len("exports/") :].partition("/")
        return "export_folder", inside
    return "user_file", rel_path


def matches(rel_path: str) -> list[formats.Match]:
    """Every line of the table that places a file of a placed set."""
    root, inside = root_of(rel_path)
    if root == "user_file":
        return [formats.Match(formats.get("video_part"), "", inside)]
    return formats.matches(inside, root)


def unit_path(rel_path: str, match: formats.Match) -> str:
    """The path, from the set's root, of the unit a file belongs to: the file itself, or
    the zarr store or folder kind it is in."""
    _, inside = root_of(rel_path)
    return rel_path[: len(rel_path) - len(inside)] + match.unit
