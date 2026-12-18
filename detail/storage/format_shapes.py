"""The shape of a stored file: what it holds apart from its values (``DESIGN_PLAN.md`` §2).

A shape is every name, type and layout a reader depends on, and nothing that differs from
one experiment to the next. :func:`derive_shape` reads one file (or one zarr store, or one
folder kind) and returns its shape; :func:`merge_shapes` combines the shapes of several
files of one format, marking what only some of them hold as optional; and
:func:`shape_matches` says, in words, how a derived shape differs from a saved one.

A shape is plain JSON:

- a value is ``"null"``, ``"bool"``, ``"int"``, ``"float"``, ``"str"``, ``{"list": T}``
  (``T`` is ``"empty"`` for a list never seen with an element), ``{"map": T}`` (an open part:
  its keys are someone else's), ``{"members": {name: T}, "optional": [names]}``, or
  ``{"any_of": [T, ...]}`` for a value seen with more than one type;
- a record's shape is a value;
- a CSV's is ``{"columns": <members>, "order": [names] | null, "open_columns": T | null}``,
  where a cell is ``int``, ``float``, ``str`` or ``empty``;
- an npz's is ``{"arrays": {name: {"dtype", "shape"}}}``;
- a zarr group's is ``{"attrs": <members>, "arrays": {name: {"dtype", "shape", "chunks"}},
  "open_arrays": <array> | null, "groups": {name: <group> | "open"}}``. Axis 0 is ``"N"``; an
  axis named in the line's ``dims`` is its name.

Until the record doorway exists (#178) this module parses records itself; it then reads
through the doorways, so a shape is what a reader sees.
"""

from __future__ import annotations

import csv
import json
import zipfile
from collections.abc import Iterable
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import yaml

from detail.core import atomic
from detail.core.formats import Format
from detail.storage import zarr_store

Shape = Any

#: The suffixes of the files of each kind; a file of a line with another suffix has no shape.
_SUFFIXES = {
    "yaml": (".yaml", ".yml"),
    "json": (".json",),
    "jsonl": (".jsonl",),
    "csv": (".csv",),
    "npz": (".npz",),
}
_ENCODING = "utf-8-sig"


# ---------------------------------------------------------------------------------------
# values
# ---------------------------------------------------------------------------------------


def _scalar(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    return "str"


def _stated(kinds: str) -> Shape:
    """A type as a line's ``column_types`` states it: ``"str"``, or ``"null|str"``."""
    names = sorted(kinds.split("|"))
    return names[0] if len(names) == 1 else {"any_of": names}


def _value(
    value: object,
    path: str,
    open_parts: Mapping[str, str],
    stated: Mapping[str, str] = MappingProxyType({}),
) -> Shape:
    """The shape of one parsed value at ``path`` (``""`` is the top level).

    A path in ``stated`` has the type the line gives it, whatever this file holds: a
    value that depends on the computer (an installed package's version, or none) would
    otherwise make the same writer's shape differ from one machine to the next.
    """
    if path in stated:
        return _stated(stated[path])
    if isinstance(value, Mapping):
        if path in open_parts:
            inner = [_value(v, path + ".*", open_parts, stated) for v in value.values()]
            return {"map": _merge_all(inner) if inner else "empty"}
        members = {
            str(key): _value(
                item, f"{path}.{key}" if path else str(key), open_parts, stated
            )
            for key, item in value.items()
        }
        return {"members": members, "optional": []}
    if isinstance(value, (list, tuple)):
        inner = [_value(item, path + "[]", open_parts, stated) for item in value]
        return {"list": _merge_all(inner) if inner else "empty"}
    return _scalar(value)


def _category(shape: Shape) -> str:
    if isinstance(shape, str):
        return shape
    return next(iter(shape)) if "members" not in shape else "members"


def _alternatives(shape: Shape) -> list[Shape]:
    if isinstance(shape, dict) and "any_of" in shape:
        return list(shape["any_of"])
    return [shape]


def _merge_same(a: Shape, b: Shape) -> Shape:
    """Two shapes of one category, as one."""
    if isinstance(a, str):
        return a
    if "members" in a:
        names = sorted(set(a["members"]) | set(b["members"]))
        optional = set(a["optional"]) | set(b["optional"])
        members = {}
        for name in names:
            if name in a["members"] and name in b["members"]:
                members[name] = merge_two(a["members"][name], b["members"][name])
            else:
                optional.add(name)
                members[name] = a["members"].get(name, b["members"].get(name))
        return {"members": members, "optional": sorted(optional)}
    key = "list" if "list" in a else "map"
    if a[key] == "empty":
        return b
    if b[key] == "empty":
        return a
    return {key: merge_two(a[key], b[key])}


def merge_two(a: Shape, b: Shape) -> Shape:
    """The shape of a value seen once as ``a`` and once as ``b``."""
    if a == b:
        return a
    by_category: dict[str, Shape] = {}
    for shape in _alternatives(a) + _alternatives(b):
        category = _category(shape)
        if category in by_category:
            by_category[category] = _merge_same(by_category[category], shape)
        else:
            by_category[category] = shape
    if len(by_category) == 1:
        return next(iter(by_category.values()))
    return {"any_of": [by_category[name] for name in sorted(by_category)]}


def _merge_all(shapes: Iterable[Shape]) -> Shape:
    merged = None
    for shape in shapes:
        merged = shape if merged is None else merge_two(merged, shape)
    return merged


# ---------------------------------------------------------------------------------------
# one file of each kind
# ---------------------------------------------------------------------------------------


def _record(path: Path, format: Format) -> Shape:
    text = atomic.read_text(path)
    body = (
        yaml.safe_load(text) if path.suffix in _SUFFIXES["yaml"] else json.loads(text)
    )
    return _value(body, "", format.open, format.column_types)


def _jsonl(path: Path, format: Format) -> Shape:
    lines = [line for line in atomic.read_text(path).splitlines() if line]
    shapes = [
        _value(json.loads(line), "", format.open, format.column_types) for line in lines
    ]
    return {"line": _merge_all(shapes) if shapes else "empty"}


def _cell(text: str) -> str:
    if text == "":
        return "empty"
    for kind, parse in (("int", int), ("float", float)):
        try:
            parse(text)
        except ValueError:
            continue
        return kind
    return "str"


def _csv(path: Path, format: Format) -> Shape:
    with open(path, newline="", encoding=_ENCODING) as handle:
        rows = list(csv.reader(handle))
    header = rows[0] if rows else []
    seen: dict[str, Shape] = {}
    for row in rows[1:]:
        for name, text in zip(header, row):
            kind = _cell(text)
            seen[name] = kind if name not in seen else merge_two(seen[name], kind)
    types = {name: seen.get(name, "empty") for name in header}
    types.update(
        {name: kind for name, kind in format.column_types.items() if name in types}
    )
    if "columns" not in format.open:
        return {
            "columns": {"members": types, "optional": []},
            "order": list(header),
            "open_columns": None,
        }
    known = format.closed.get("columns", frozenset())
    kept = {name: kind for name, kind in types.items() if name in known}
    rest = [kind for name, kind in types.items() if name not in known]
    return {
        "columns": {"members": kept, "optional": []},
        "order": [name for name in header if name in known],
        "open_columns": _merge_all(rest) if rest else None,
    }


def _axes(sizes: tuple[int, ...], names: tuple[str, ...]) -> list[int | str]:
    """Axis 0 as ``"N"``, then each later axis by its name in ``dims`` or its size."""
    out: list[int | str] = ["N"]
    for index, size in enumerate(sizes[1:]):
        name = names[index] if index < len(names) else ""
        out.append(size if not name or name.isdigit() else name)
    return out


def _npz(path: Path, format: Format) -> Shape:
    """Each array's name, dtype and shape, read from its header: no array is loaded, so
    one that holds Python objects is described like any other."""
    arrays = {}
    with zipfile.ZipFile(path) as archive:
        for member in sorted(archive.namelist()):
            name = member.removesuffix(".npy")
            with archive.open(member) as handle:
                version = np.lib.format.read_magic(handle)
                read = (
                    np.lib.format.read_array_header_1_0
                    if version == (1, 0)
                    else np.lib.format.read_array_header_2_0
                )
                sizes, _, dtype = read(handle)
            dims = format.dims.get(name, ())
            arrays[name] = {
                "dtype": str(dtype),
                "shape": _axes(tuple(sizes), dims) if sizes else [],
            }
    return {"arrays": arrays}


def _array(array: Any, dims: tuple[str, ...]) -> Shape:
    data_type = array.metadata.to_dict()["data_type"]
    chunks = list(_axes(tuple(array.chunks), dims))
    # A chunk as long as the array is "all of it"; one of a fixed length is that length.
    chunks[0] = "N" if array.chunks[0] == array.shape[0] else array.chunks[0]
    return {
        "dtype": data_type if isinstance(data_type, str) else json.dumps(data_type),
        "shape": _axes(tuple(array.shape), dims),
        "chunks": chunks,
    }


def _group(group: Any, format: Format, prefix: str) -> Shape:
    part = f"{prefix}arrays"
    known = format.closed.get(part, frozenset())
    arrays: dict[str, Shape] = {}
    rest: list[Shape] = []
    for name, array in sorted(group.arrays()):
        shape = _array(array, format.dims.get(name, ()))
        if part in format.open and name not in known:
            rest.append(shape)
        else:
            arrays[name] = shape
    groups: dict[str, Shape] = {}
    for name, child in sorted(group.groups()):
        inside = f"{prefix}groups/{name}"
        if inside in format.open:
            groups[name] = "open"
        else:
            groups[name] = _group(child, format, inside + "/")
    attrs = _value(
        dict(group.attrs), f"{prefix}attrs", format.open, format.column_types
    )
    return {
        "attrs": attrs,
        "arrays": arrays,
        "open_arrays": _merge_arrays(rest) if rest else None,
        "groups": groups,
    }


def _merge_arrays(arrays: list[Shape]) -> Shape:
    merged = arrays[0]
    for other in arrays[1:]:
        merged = _merge_array(merged, other)
    return merged


def _merge_axes(a: list, b: list) -> list | str:
    """Two axis lists as one: an axis whose length differs between files is ``"*"``
    (``"N"`` on axis 0), and lists of different rank are ``"any"``."""
    if a == b:
        return a
    if "any" in (a, b) or len(a) != len(b):
        return "any"
    return [
        one if one == other else ("N" if index == 0 else "*")
        for index, (one, other) in enumerate(zip(a, b))
    ]


def _merge_array(a: Shape, b: Shape) -> Shape:
    """Two arrays of one name as one."""
    if a == b:
        return a
    merged = dict(a)
    for key in ("shape", "chunks"):
        if key in a and key in b:
            merged[key] = _merge_axes(a[key], b[key])
    if a["dtype"] != b["dtype"]:
        kinds = set(a["dtype"].split("|")) | set(b["dtype"].split("|"))
        merged["dtype"] = "|".join(sorted(kinds))
    return merged


def _folder(path: Path, format: Format) -> Shape:
    """A folder kind's shape is its records': the YAML and JSON files at its top."""
    files = {}
    for child in sorted(path.iterdir()):
        if child.is_file() and child.suffix in (".json", ".yaml", ".yml"):
            files[child.name] = _record(child, format)
    return {"files": files}


def has_shape(path: Path, format: Format) -> bool:
    """Whether ``path``, a unit of ``format``, is one of its files that has a shape.

    A line can place a file of another kind beside its shaped ones (a comparison's
    ``methods.txt`` beside its tables); that file has none.
    """
    if format.kind in ("zarr", "folder"):
        return True
    return path.suffix in _SUFFIXES.get(format.kind, ())


def derive_shape(path: Path | str, format: Format) -> dict:
    """The shape of one unit of ``format``: a file, a zarr store or a folder kind.

    Raises:
        ValueError: ``format`` is a kind with no shape, or the file is not of its kind.
    """
    path = Path(path)
    if not has_shape(path, format):
        raise ValueError(f"{path.name} has no shape as a {format.name} ({format.kind})")
    if format.kind == "zarr":
        return _group(zarr_store.open_group(path, mode="r"), format, "")
    if format.kind == "folder":
        return _folder(path, format)
    if format.kind == "csv":
        return _csv(path, format)
    if format.kind == "jsonl":
        return _jsonl(path, format)
    if format.kind == "npz":
        return _npz(path, format)
    return _record(path, format)


# ---------------------------------------------------------------------------------------
# merging and comparing whole shapes
# ---------------------------------------------------------------------------------------


def _merge_shape(a: Shape, b: Shape) -> Shape:
    """Two shapes of one kind of unit, as one."""
    if a == b:
        return a
    if isinstance(a, dict) and "order" in a:
        rest = [s for s in (a["open_columns"], b["open_columns"]) if s is not None]
        return {
            "columns": merge_two(a["columns"], b["columns"]),
            "order": a["order"] if a["order"] == b["order"] else None,
            "open_columns": _merge_all(rest) if rest else None,
        }
    if isinstance(a, dict) and "groups" in a:
        return _merge_groups(a, b)
    if isinstance(a, dict) and "files" in a:
        return {"files": _merge_named(a["files"], b["files"], merge_two)}
    if isinstance(a, dict) and "line" in a:
        if "empty" in (a["line"], b["line"]):
            return b if a["line"] == "empty" else a
        return {"line": merge_two(a["line"], b["line"])}
    if isinstance(a, dict) and set(a) == {"arrays"}:
        return {"arrays": _merge_named(a["arrays"], b["arrays"], _merge_array)}
    return merge_two(a, b)


def _merge_named(a: Mapping, b: Mapping, merge: Any) -> dict:
    """Two name-keyed mappings as one; a name only one holds is marked optional.

    The mark is kept through every later merge, whatever ``merge`` returns, so the result
    does not depend on the order the files were seen in.
    """
    out = {}
    for name in sorted(set(a) | set(b)):
        if name in a and name in b:
            out[name] = merge(a[name], b[name])
            if a[name].get("sometimes") or b[name].get("sometimes"):
                out[name] = {**out[name], "sometimes": True}
        else:
            out[name] = {**a.get(name, b.get(name)), "sometimes": True}
    return out


def _merge_groups(a: Shape, b: Shape) -> Shape:
    rest = [s for s in (a["open_arrays"], b["open_arrays"]) if s is not None]
    groups = {}
    for name in sorted(set(a["groups"]) | set(b["groups"])):
        one, other = a["groups"].get(name), b["groups"].get(name)
        if one is None or other is None:
            present = one if one is not None else other
            groups[name] = (
                present if present == "open" else {**present, "sometimes": True}
            )
        elif "open" in (one, other):
            groups[name] = "open"
        else:
            groups[name] = _merge_groups(one, other)
    merged = {
        "attrs": merge_two(a["attrs"], b["attrs"]),
        "arrays": _merge_named(a["arrays"], b["arrays"], _merge_array),
        "open_arrays": _merge_arrays(rest) if rest else None,
        "groups": groups,
    }
    if a.get("sometimes") or b.get("sometimes"):
        merged["sometimes"] = True
    return merged


def merge_shapes(shapes: Iterable[dict]) -> dict:
    """The one shape of several files of a format.

    A member, column, array or attribute present in some files and not in others is
    marked optional; a value seen with two types holds both.

    Raises:
        ValueError: ``shapes`` is empty.
    """
    merged = None
    for shape in shapes:
        merged = shape if merged is None else _merge_shape(merged, shape)
    if merged is None:
        raise ValueError("no shapes to merge")
    return merged


def _words(shape: Shape) -> str:
    """A value's type the way a person would say it."""
    if isinstance(shape, str):
        return shape
    if "any_of" in shape:
        return " or ".join(_words(part) for part in shape["any_of"])
    if "list" in shape:
        return f"a list of {_words(shape['list'])}"
    if "map" in shape:
        return f"a mapping of {_words(shape['map'])}"
    return "a mapping"


def _covers(saved: Shape, derived: Shape) -> bool:
    """Whether every type ``derived`` was seen with is one ``saved`` allows."""
    allowed = {_category(part) for part in _alternatives(saved)}
    return all(_category(part) in allowed for part in _alternatives(derived))


def _value_differences(derived: Shape, saved: Shape, where: str) -> list[str]:
    if derived == saved or "empty" in (derived, saved):
        return []
    if not _covers(saved, derived):
        return [f"{where}: {_words(derived)} where the saved shape has {_words(saved)}"]
    out: list[str] = []
    saved_by = {_category(part): part for part in _alternatives(saved)}
    for part in _alternatives(derived):
        match = saved_by[_category(part)]
        if isinstance(part, str):
            continue
        if "members" in part:
            out += _member_differences(part, match, where)
        else:
            key = "list" if "list" in part else "map"
            out += _value_differences(part[key], match[key], f"{where}[]")
    return out


def _member_differences(derived: Shape, saved: Shape, where: str) -> list[str]:
    out: list[str] = []
    label = f"{where}." if where else ""
    for name in sorted(derived["members"]):
        if name not in saved["members"]:
            out.append(f"member '{label}{name}' is not in the saved shape")
        else:
            out += _value_differences(
                derived["members"][name], saved["members"][name], f"{label}{name}"
            )
    for name in sorted(saved["members"]):
        if name not in derived["members"] and name not in saved["optional"]:
            out.append(f"member '{label}{name}' of the saved shape is missing")
    return out


def _array_differences(derived: Shape, saved: Shape, name: str) -> list[str]:
    out = []
    if derived["dtype"] not in saved["dtype"].split("|"):
        out.append(
            f"array '{name}': dtype {derived['dtype']} where the saved shape has"
            f" {saved['dtype']}"
        )
    for key in ("shape", "chunks"):
        if key not in saved or key not in derived or saved[key] == "any":
            continue
        same = len(derived[key]) == len(saved[key]) and all(
            a == b or b == "*" or (index == 0 and b == "N")
            for index, (a, b) in enumerate(zip(derived[key], saved[key]))
        )
        if not same:
            out.append(
                f"array '{name}': {key} {derived[key]} where the saved shape has"
                f" {saved[key]}"
            )
    return out


def _named_differences(
    derived: Mapping, saved: Mapping, noun: str, compare: Any
) -> list[str]:
    out: list[str] = []
    for name in sorted(derived):
        if name not in saved:
            out.append(f"{noun} '{name}' is not in the saved shape")
        else:
            out += compare(derived[name], saved[name], name)
    for name in sorted(saved):
        if name not in derived and not saved[name].get("sometimes"):
            out.append(f"{noun} '{name}' of the saved shape is missing")
    return out


def _group_differences(derived: Shape, saved: Shape, where: str) -> list[str]:
    out = _value_differences(derived["attrs"], saved["attrs"], f"{where}attrs")
    out += _named_differences(
        derived["arrays"],
        saved["arrays"],
        "array",
        lambda a, b, name: _array_differences(a, b, where + name),
    )
    if derived["open_arrays"] is not None and saved["open_arrays"] is not None:
        out += _array_differences(
            derived["open_arrays"], saved["open_arrays"], f"{where}(any other)"
        )
    for name in sorted(set(derived["groups"]) | set(saved["groups"])):
        one, other = derived["groups"].get(name), saved["groups"].get(name)
        if one is None:
            if other != "open" and not other.get("sometimes"):
                out.append(f"group '{where}{name}' of the saved shape is missing")
        elif other is None:
            out.append(f"group '{where}{name}' is not in the saved shape")
        elif "open" not in (one, other):
            out += _group_differences(one, other, f"{where}{name}/")
    return out


def shape_matches(derived: dict, saved: dict) -> list[str]:
    """Every way ``derived`` differs from ``saved``, worded for a person; empty for a match.

    The saved shape is the merged shape of a whole sample set, so a derived shape matches
    when it holds nothing the saved one lacks and lacks nothing the saved one requires:
    an optional member may be absent, and a value may have any one of its saved types.
    """
    if "order" in saved:
        out = _member_differences(derived["columns"], saved["columns"], "")
        out = [line.replace("member '", "column '") for line in out]
        if saved["order"] is not None and derived["order"] != saved["order"]:
            out.append(
                f"columns in the order {derived['order']} where the saved shape has"
                f" {saved['order']}"
            )
        if derived["open_columns"] is not None and saved["open_columns"] is not None:
            out += _value_differences(
                derived["open_columns"], saved["open_columns"], "(any other column)"
            )
        return out
    if "groups" in saved:
        return _group_differences(derived, saved, "")
    if "files" in saved:
        return _named_differences(
            derived["files"],
            saved["files"],
            "file",
            lambda a, b, name: _value_differences(a, b, name),
        )
    if "line" in saved:
        return _value_differences(derived["line"], saved["line"], "line")
    if set(saved) == {"arrays"}:
        return _named_differences(
            derived["arrays"], saved["arrays"], "array", _array_differences
        )
    return _value_differences(derived, saved, "")
