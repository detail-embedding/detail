"""Fail-closed guard: every zarr store and every path rename in ``detail/`` goes through
the retry seam.

**The class:** *a hazard diagnosed at one call site and mitigated there, rather than at
the seam every call site passes through.* zarr commits each chunk file and each metadata
rewrite with its own ``tmp.replace(dst)``; on a network share that rename-over-existing
intermittently returns a transient ``PermissionError`` (WinError 5/32). ``core.atomic``
has ridden that out for our own writers since the first Windows report, and
``storage/zarr_io.py`` applied it **per call** — one ``retry_on_lock`` around each
``create_array``, each resize, each ``open_group``.

A per-call mitigation is complete on the day it is written and incomplete the moment a
second module writes a zarr. ``storage/frame_view.py`` is that second module: it wrapped
its ``open_group`` — which writes one small ``zarr.json`` — and left the four
``create_array`` calls that write every chunk file bare. A long run on an SMB share died
part-way, after many successful internal renames,
having made **zero** retry attempts on the one that failed. The wrapping was inverted
relative to the risk, and nothing about the code said so.

**The rule:** a zarr group is opened through ``storage/zarr_store.py``, whose store
retries every write zarr makes underneath it, and a rename of a path is
``core.atomic.replace``. Neither is a call an author has to remember to wrap.

Two scans, both on the AST rather than the text so a name in a docstring or a monkeypatch
target written as a string is not a hit:

- any attribute call on the ``zarr`` module (``zarr.open_group``, ``zarr.open``,
  ``zarr.create_array``, …) outside the seam module;
- ``os.replace(...)``, and any single-argument ``.replace(x)`` — which is
  ``Path.replace``, since ``str.replace`` takes two — outside ``core/atomic.py``.

``tests/storage/test_frame_view_transient.py`` is the behavioural half: it injects the
transient and shows a frame-view write rides it out.
"""

import ast
import dataclasses
import json
import sys
from pathlib import Path

import pytest

import detail
from detail.core import formats
from detail.core.errors import NewerFormatError
from detail.core.errors import OlderFormatAppendError
from detail.core.errors import UnreadableFileError
from detail.storage import zarr_store
from detail.storage.zarr_io import PartZarrReader
from detail.storage.zarr_io import TracksSummaryWriter

_PKG = Path(detail.__file__).parent

#: The one module allowed to call zarr's own openers — it is the seam.
_ZARR_SEAM = "storage/zarr_store.py"

#: The one module allowed to rename a path — it is the seam.
_REPLACE_SEAM = "core/atomic.py"


def _calls(source: str):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            yield node


def _is_zarr_call(node: ast.Call) -> bool:
    func = node.func
    return (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id == "zarr"
    )


def _is_path_replace(node: ast.Call) -> bool:
    """``os.replace(a, b)`` or ``<something>.replace(x)``.

    The single-argument form is the discriminator that makes this scannable at all:
    ``str.replace`` requires two arguments, so a one-argument ``.replace`` is
    ``Path.replace`` and nothing else. ``dataclasses.replace`` is named out because it is
    a different function that happens to share the word.
    """
    func = node.func
    if not isinstance(func, ast.Attribute) or func.attr != "replace":
        return False
    if isinstance(func.value, ast.Name):
        if func.value.id == "os":
            return True
        if func.value.id == "dataclasses":
            return False
    return len(node.args) == 1 and not node.keywords


def _offenders(predicate, seam: str) -> list[str]:
    found = []
    for py in sorted(_PKG.rglob("*.py")):
        rel = py.relative_to(_PKG).as_posix()
        if rel == seam:
            continue
        source = py.read_text(encoding="utf-8-sig")
        for node in _calls(source):
            if predicate(node):
                found.append(f"detail/{rel}:{node.lineno}: {ast.unparse(node.func)}")
    return found


def test_every_zarr_group_is_opened_through_the_store_seam():
    offenders = _offenders(_is_zarr_call, _ZARR_SEAM)
    assert not offenders, (
        "open zarr groups through detail/storage/zarr_store.py::open_group — its store "
        "retries the transient network-share replace zarr makes internally, which a "
        "retry wrapped around this call site does not reach:\n" + "\n".join(offenders)
    )


def test_every_path_rename_goes_through_atomic_replace():
    offenders = _offenders(_is_path_replace, _REPLACE_SEAM)
    assert not offenders, (
        "rename through detail/core/atomic.py::replace, which rides out the sharing "
        "violation a concurrent reader provokes on Windows:\n" + "\n".join(offenders)
    )


def test_the_scans_would_catch_one():
    """Guard the guards: a source scan that matches nothing passes vacuously forever."""
    zarr_call = next(_calls('root = zarr.open_group(str(p), mode="w")'))
    assert _is_zarr_call(zarr_call)
    assert not _is_zarr_call(next(_calls("root.create_array(name, data=x)")))

    assert _is_path_replace(next(_calls("os.replace(tmp, path)")))
    assert _is_path_replace(next(_calls("tmp.replace(path)")))
    # ...and not on the two-argument string method, nor on the seam's own callers.
    assert not _is_path_replace(next(_calls('name.replace("-", "_")')))
    assert not _is_path_replace(next(_calls("atomic.replace(tmp, path)")))
    assert not _is_path_replace(next(_calls("dataclasses.replace(row, id=1)")))


# --------------------------------------------------------------------------- #
# The zarr doorway: every group is opened as a format (DESIGN_PLAN.md §2)
# --------------------------------------------------------------------------- #
# The class: **a zarr group opened, or numbered, beside the doorway**. `open_group` checks a
# group's number against the table of formats and writes it on a new one; a caller that
# does not say which format it opens gets neither, and a caller that writes the number
# itself can write one the table does not hold. Three scans, each with a planted case.


def _opens_without_a_format(node: ast.Call) -> bool:
    """``<x>.open_group(...)`` or ``open_group(...)`` with no ``format=``."""
    func = node.func
    name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
    return name == "open_group" and not any(k.arg == "format" for k in node.keywords)


def _part_class_without_a_format(node: ast.Call) -> bool:
    """A bare ``PartZarrReader(path)`` or ``PartZarrWriter(path, columns)``: the base
    classes read and write any part store, so they are told which one."""
    func = node.func
    name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
    needed = {"PartZarrReader": 2, "PartZarrWriter": 3}.get(name)
    if needed is None:
        return False
    return len(node.args) < needed and not any(k.arg == "format" for k in node.keywords)


def _writes_the_number(source: str) -> list[int]:
    """Lines that assign ``<x>.attrs["schema_version"]``."""
    lines = []
    for node in ast.walk(ast.parse(source)):
        targets = node.targets if isinstance(node, ast.Assign) else []
        for target in targets:
            if (
                isinstance(target, ast.Subscript)
                and isinstance(target.value, ast.Attribute)
                and target.value.attr == "attrs"
                and isinstance(target.slice, ast.Constant)
                and target.slice.value == "schema_version"
            ):
                lines.append(node.lineno)
    return lines


def test_every_group_is_opened_as_a_format():
    offenders = _offenders(_opens_without_a_format, _ZARR_SEAM)
    assert not offenders, (
        "name the format: zarr_store.open_group(path, mode=..., format=...) checks the "
        "group's number against core/formats.py and writes it on a new one:\n"
        + "\n".join(offenders)
    )


def test_every_part_reader_and_writer_names_its_format():
    offenders = _offenders(_part_class_without_a_format, "storage/zarr_io.py")
    assert not offenders, (
        "PartZarrReader(path, format) / PartZarrWriter(path, columns, format): the base "
        "classes are told which store they open, or use a typed subclass:\n"
        + "\n".join(offenders)
    )


def test_only_the_doorway_writes_a_groups_number():
    offenders = []
    for py in sorted(_PKG.rglob("*.py")):
        rel = py.relative_to(_PKG).as_posix()
        if rel == _ZARR_SEAM:
            continue
        for line in _writes_the_number(py.read_text(encoding="utf-8-sig")):
            offenders.append(f"detail/{rel}:{line}")
    assert not offenders, (
        'zarr_store.open_group writes attrs["schema_version"], the table\'s number, '
        "first; a caller never does:\n" + "\n".join(offenders)
    )


def test_the_format_scans_would_catch_one():
    assert _opens_without_a_format(next(_calls('zarr_store.open_group(p, mode="r")')))
    assert not _opens_without_a_format(
        next(_calls('zarr_store.open_group(p, mode="r", format="node_cache")'))
    )
    assert _part_class_without_a_format(next(_calls("PartZarrReader(path)")))
    assert _part_class_without_a_format(next(_calls("zarr_io.PartZarrReader(path)")))
    assert not _part_class_without_a_format(
        next(_calls('PartZarrReader(path, "track_summary")'))
    )
    assert _part_class_without_a_format(next(_calls("PartZarrWriter(path, columns)")))
    assert not _part_class_without_a_format(
        next(_calls('PartZarrWriter(path, columns, "track_summary", 5)'))
    )
    assert not _part_class_without_a_format(next(_calls("DetectionPartReader(path)")))
    assert _writes_the_number('root.attrs["schema_version"] = 1\n') == [1]
    assert _writes_the_number('self._root.attrs["schema_version"] = N\n') == [1]
    assert _writes_the_number('root.attrs["built_from"] = digest\n') == []


def _raise_the_number(store: Path, to: int) -> None:
    """Make the group at ``store`` carry number ``to``, as a newer Detail would write it."""
    meta = store / "zarr.json"
    document = json.loads(meta.read_text(encoding="utf-8-sig"))
    document["attributes"]["schema_version"] = to
    meta.write_text(json.dumps(document), encoding="utf-8")


def _a_store(tmp_path: Path) -> Path:
    path = tmp_path / "tracks.zarr"
    with TracksSummaryWriter(path) as writer:
        writer.add_track(0, "mouse", 0, 9, 10, 0, 0.9)
    return path


def test_a_new_group_gets_its_formats_number_first(tmp_path):
    root = zarr_store.open_group(tmp_path / "g.zarr", mode="w", format="node_cache")
    assert list(dict(root.attrs)) == ["schema_version"]
    assert root.attrs["schema_version"] == formats.get("node_cache").current


def test_a_group_one_number_above_current_is_refused(tmp_path):
    path = _a_store(tmp_path)
    current = formats.get("track_summary").current
    _raise_the_number(path, current + 1)
    for mode in ("r", "a"):
        with pytest.raises(NewerFormatError) as refused:
            zarr_store.open_group(path, mode=mode, format="track_summary")
        assert str(refused.value) == (
            "This run was made by a newer Detail. Update Detail to open it."
        )
        assert refused.value.detail == (
            f"tracks.zarr: number {current + 1}; this Detail reads up to {current}"
        )
        assert (refused.value.found, refused.value.supported) == (current + 1, current)


def test_a_group_without_the_number_reads_as_1(tmp_path):
    path = _a_store(tmp_path)
    meta = path / "zarr.json"
    document = json.loads(meta.read_text(encoding="utf-8-sig"))
    del document["attributes"]["schema_version"]
    meta.write_text(json.dumps(document), encoding="utf-8")
    assert PartZarrReader(path, "track_summary").schema_version == 1
    assert PartZarrReader(path, "track_summary").n_rows == 1


@pytest.mark.parametrize("damage", ["empty folder", "torn metadata", "an array"])
def test_a_folder_with_no_group_is_refused_in_words(tmp_path, damage):
    path = tmp_path / "part_001.zarr"
    path.mkdir()
    if damage == "torn metadata":
        (path / "zarr.json").write_text('{"zarr_format": 3, "node_ty', encoding="utf-8")
    elif damage == "an array":
        path.rmdir()
        path = _a_store(tmp_path) / "track_id"
    with pytest.raises(UnreadableFileError) as refused:
        zarr_store.open_group(path, mode="r", format="detection_part")
    assert str(refused.value) == (
        f"{path.name} cannot be read: it is not a zarr group Detail wrote."
    )
    assert refused.value.format == "detection_part"
    # A folder with no group is also missing to a cache reader, which rebuilds on
    # FileNotFoundError; damaged metadata or an array is not something to rebuild over.
    assert isinstance(refused.value, FileNotFoundError) == (damage == "empty folder")


def test_a_missing_store_is_still_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        zarr_store.open_group(tmp_path / "none.zarr", mode="r", format="node_cache")


def test_a_store_an_older_detail_started_is_not_grown(tmp_path, monkeypatch):
    """A table whose current number is 2 stands in for the next Detail: the store on disk
    carries 1, and appending to it would mix two numbers' rows in one array."""
    path = _a_store(tmp_path)
    newer = dataclasses.replace(formats.get("track_summary"), current=2)
    monkeypatch.setitem(formats.FORMATS, "track_summary", newer)

    assert PartZarrReader(path, "track_summary").n_rows == 1  # still read
    with pytest.raises(OlderFormatAppendError) as refused:
        TracksSummaryWriter(path)
    assert str(refused.value) == zarr_store.OLDER_APPEND
    assert refused.value.detail == "tracks.zarr: number 1; this Detail writes 2"
    assert (refused.value.found, refused.value.supported) == (1, 2)
    # an empty group at the path is a new store: it gets the current number
    fresh = zarr_store.open_group(tmp_path / "b.zarr", mode="a", format="track_summary")
    assert fresh.attrs["schema_version"] == 2


# --------------------------------------------------------------------------- #
# every zarr format: an array, a subgroup or an attribute this Detail does not know
# --------------------------------------------------------------------------- #
# Read past, in every format (``DESIGN_PLAN.md`` §2 *Members this Detail does not know*):
# the number is what refuses a store. The open once refused each of these by name, from a
# hand-kept list of what a group may hold, and listed the group's folder to do it.
ZARR_FORMATS = sorted(
    name for name, row in formats.FORMATS.items() if row.kind == "zarr"
)


#: The attributes a store of these formats must hold so that none of the line's
#: pre-release markers does (``core/formats.py``, #185): without them the store is the form
#: only a pre-release Detail wrote, and is refused for that.
TODAYS = {"node_cache": {"clips": {"kind": "medoid"}, "built_from": {"rules": 2}}}


@pytest.mark.parametrize("format", ZARR_FORMATS)
def test_a_store_with_members_this_detail_does_not_know_opens(tmp_path, format):
    path = tmp_path / "store.zarr"
    root = zarr_store.open_group(path, mode="w", format=format)
    root.attrs.update(TODAYS.get(format, {}))
    root.create_array("zz_later", shape=(0,), chunks=(10,), dtype="int32")
    root.create_group("zz_group").create_array(
        "inside", shape=(0,), chunks=(10,), dtype="int32"
    )
    root.attrs["zz_setting"] = 1
    opened = zarr_store.open_group(path, mode="r", format=format)
    assert "zz_later" in opened and "zz_group" in opened
    assert opened.attrs["zz_setting"] == 1


_LISTED: list[str] = []
_COUNTING = [False]


def _count_listings(event: str, args: tuple) -> None:
    if _COUNTING[0] and event in ("os.listdir", "os.scandir"):
        _LISTED.append(str(args[0]))


sys.addaudithook(_count_listings)


def test_opening_a_store_lists_no_folder(tmp_path):
    """The check reads the number from the ``zarr.json`` the open already loaded. A check
    that walks the group's members costs a folder listing per store on every open, which
    on a network share is the cost of the page that opens them."""
    path = tmp_path / "store.zarr"
    root = zarr_store.open_group(path, mode="w", format="detection_part")
    root.create_array("frame_idx", shape=(0,), chunks=(10,), dtype="int32")
    del _LISTED[:]
    _COUNTING[0] = True
    try:
        zarr_store.open_group(path, mode="r", format="detection_part")
        opened = list(_LISTED)
        list(path.iterdir())  # the counter works: this is a listing
    finally:
        _COUNTING[0] = False
    assert opened == []
    assert _LISTED == [str(path)]
