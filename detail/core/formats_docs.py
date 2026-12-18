"""The *Stored files* reference page, written from the table of formats.

``scripts/gen_docs_formats.py`` calls :func:`page` at docs-build time, so the page lists
every line of ``core/formats.py`` with no second list to keep in step: a format added to
the table is on the page the next time the docs are built.

**The first release of a shape is worked out, never typed.** A shape's saved file
(``tests/stored_samples/shapes/<format>/<number>.<revision>.json``) is added in the change
that adds the shape, so the earliest release label holding that commit is the first
release that wrote it. :func:`first_release` asks ``core/buildinfo.py``, the one module
that runs ``git``. A shape taken from a release's stored samples names that release
(:func:`shape_release`).
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Mapping
from pathlib import Path

from detail.core import buildinfo
from detail.core import formats

UNKNOWN = "unknown"
NOT_RELEASED = "not in a release yet"
NONE_YET = "none yet"

#: What a place's root is called on the page.
_ROOTS = {
    "experiment": "the experiment folder",
    "config_dir": "Detail's settings folder",
    "model_cache": "the model folder",
    "preview_cache": "the video preview cache",
    "workspace": "the workspace folder",
    "export_folder": "a folder you export to",
    "user_file": "a file you save or open",
}

#: What a kind of file is called on the page.
_KINDS = {
    "yaml": "YAML record",
    "json": "JSON record",
    "jsonl": "JSON lines log",
    "csv": "CSV table",
    "zarr": "zarr store",
    "npz": "NumPy archive",
    "folder": "folder",
    "media": "video or image",
    "text": "text",
    "marker": "empty marker file",
    "external": "made for another program",
}


def first_release(
    shape_file: Path | str,
    *,
    commit_adding: Callable[[Path | str], str | None] = buildinfo.commit_adding,
    first_label: Callable[[str], str | None] = buildinfo.first_label_containing,
    latest_label: Callable[[], str | None] = buildinfo.latest_label,
    in_checkout: Callable[[], bool] = buildinfo.in_checkout,
) -> str:
    """The first release that wrote the shape saved in ``shape_file``.

    Returns:
        The earliest ``v*`` label holding the commit that added the file; ``after
        <latest label>`` for a shape in no label yet; ``not in a release yet`` when there
        is no label at all; ``unknown`` outside a git checkout.
    """
    if not in_checkout():
        return UNKNOWN
    commit = commit_adding(shape_file)
    label = first_label(commit) if commit else None
    if label:
        return label
    latest = latest_label()
    return f"after {latest}" if latest else NOT_RELEASED


#: Where the saved shapes are, from the source tree.
SHAPES = "tests/stored_samples/shapes"


def shape_release(
    row: formats.Format,
    shape: formats.ShapeChange,
    lookup: Callable[[str], str] = first_release,
) -> str:
    """The first release that wrote ``shape`` of ``row``.

    A shape taken from a release's stored samples (``sample_set``) was written by that
    release, whenever its saved file was committed: the first shapes were saved after
    ``v1.0.0`` was labelled, from files ``v1.0.0`` wrote. Any other shape is worked out
    from the commit that added its saved file.
    """
    if shape.sample_set:
        return shape.sample_set
    return lookup(f"{SHAPES}/{row.name}/{shape.number}.{shape.revision}.json")


def _cell(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _number(row: formats.Format, table: Mapping[str, formats.Format]) -> str:
    if row.numbered:
        if row.current > 1:
            return f"{row.current} (this Detail reads 1 to {row.current})"
        return str(row.current)
    if row.numbered_by and row.numbered_by in table:
        return f"that of {table[row.numbered_by].title}"
    return NONE_YET


def _section(
    row: formats.Format,
    table: Mapping[str, formats.Format],
    release_of: Callable[[formats.Format, formats.ShapeChange], str],
) -> list[str]:
    title = row.title[:1].upper() + row.title[1:]
    lines = [f"### {title} {{#{row.name.replace('_', '-')}}}", ""]
    lines.append(f"- **Kind:** {_KINDS.get(row.kind, row.kind)}")
    for root, pattern in row.places:
        lines.append(f"- **Where:** `{pattern}` in {_ROOTS.get(root, root)}")
    lines.append(f"- **Number:** {_number(row, table)}")
    if row.cache:
        lines.append("- **A cache:** Detail rebuilds it when it is missing.")
    if row.open:
        lines.append("- **Open parts** (they may hold names Detail did not choose):")
        lines += [
            f"    - `{part}`: {_cell(why)}" for part, why in sorted(row.open.items())
        ]
    lines.append("")
    if row.shapes:
        lines += [
            "| Number | What changed | First written by | Before it |",
            "| --- | --- | --- | --- |",
        ]
        lines += [
            f"| {shape.number}.{shape.revision} | {_cell(shape.change)} | "
            f"{release_of(row, shape)} | {_cell(shape.old_meaning) or 'none'} |"
            for shape in row.shapes
        ]
        lines.append("")
    return lines


def page(
    intro: str,
    release_of: Callable[[formats.Format, formats.ShapeChange], str],
    *,
    table: Mapping[str, formats.Format] | None = None,
    features: Mapping[str, formats.ExperimentFeature] | None = None,
    may_write: tuple[formats.MayWrite, ...] | None = None,
) -> str:
    """The page's markdown.

    Args:
        intro: The hand-written opening (``docs/stored-files-intro.md``).
        release_of: The first release that wrote a format's shape (:func:`first_release`
            on the shape's saved file).
        table: The formats; ``formats.FORMATS`` when left out.
        features: ``formats.EXPERIMENT_FEATURES`` when left out.
        may_write: ``formats.MAY_WRITE_IN_RUN`` when left out.
    """
    table = formats.FORMATS if table is None else table
    features = formats.EXPERIMENT_FEATURES if features is None else features
    may_write = formats.MAY_WRITE_IN_RUN if may_write is None else may_write
    lines = [intro.rstrip(), "", "## Every kind of file", ""]
    lines += [
        f"Detail stores {len(table)} kinds of file. Each is listed with where it lives, "
        "the number it carries, and every shape it has had.",
        "",
    ]
    for row in table.values():
        lines += _section(row, table, release_of)
    lines += ["## Features that raise an experiment's number", ""]
    if features:
        lines += [
            "An experiment that uses one of these is marked as number 2 in its "
            "`config.yaml`, and a Detail older than v1.1.0 refuses to open it.",
            "",
            "| Feature | Where it is stored |",
            "| --- | --- |",
        ]
        lines += [
            f"| {_cell(feature.label)} | {_cell(feature.stored)} |"
            for feature in features.values()
        ]
    else:
        lines.append(
            "None yet. Every experiment is at number 1, and every release from v1.0.0 "
            "opens it. A later feature that stores something an older Detail would "
            "misread is listed here, and the experiment is then marked as number 2."
        )
    lines += [
        "",
        "## What Detail may change in a finished run's folder",
        "",
        "A run's outputs are never rewritten. These are the only files Detail writes in "
        "a run's folder after the run has finished.",
        "",
        "| File | What may change | Why |",
        "| --- | --- | --- |",
    ]
    for entry in may_write:
        what = (
            ", ".join(f"`{key}`" for key in entry.keys)
            if entry.keys
            else _cell(entry.how)
        )
        lines.append(f"| `{entry.pattern}` | {what} | {_cell(entry.why)} |")
    return "\n".join(lines) + "\n"
