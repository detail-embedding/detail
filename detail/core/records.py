"""The record doorway: every YAML and JSON file Detail owns is read and written here.

The table of formats (``core/formats.py``) says which number each kind of record carries.
This module is the one place that acts on it (``DESIGN_PLAN.md`` §2 *Stored formats*, §3
*Old data*):

- a write puts ``schema_version``, the format's current number, first, atomically;
- a read takes a missing number as 1 and refuses a higher one with the newer-Detail
  sentence, and refuses a damaged file in words instead of with a parser's traceback;
- a read-modify-write keeps every entry and key the file held, including those this
  Detail does not know, so an older copy never removes what a newer one added.

Storage, pipeline and API code reach it as ``storage/records.py``, which adds the cached
read. It lives in ``core/`` because typed readers in ``core/`` raise its errors, and no
module under ``detail/core/`` imports ``detail.storage``. It imports only
``core/errors.py``, ``core/atomic.py``, ``core/formats.py``, PyYAML and the standard
library.
"""

from __future__ import annotations

import dataclasses
import json
import os
import secrets
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from detail.core import atomic
from detail.core import formats
from detail.core.errors import NewerFormatError
from detail.core.errors import PreReleaseFormatError
from detail.core.errors import UnreadableFileError

NUMBER_KEY = "schema_version"

#: The one format whose writer may be told which number to write (``DESIGN_PLAN.md`` §3
#: *The experiment's number*).
_NUMBER_MAY_BE_GIVEN = "experiment_config"

PRE_RELEASE = "Made by a pre-release Detail; not supported."


class UniqueKeyLoader(yaml.SafeLoader):
    """``yaml.SafeLoader`` that refuses a key repeated in one mapping.

    ``yaml.safe_load`` keeps the last of two equal keys, so a file listing one key twice
    read as its second value and said nothing (#31). Keys a ``<<`` merge brings in may be
    overridden, as YAML intends; only the keys written in the mapping itself are compared.
    """

    def construct_mapping(self, node, deep=False):
        if isinstance(node, yaml.MappingNode):
            first_line: dict = {}
            for key_node, _value in node.value:
                if key_node.tag == "tag:yaml.org,2002:merge":
                    continue
                key = self.construct_object(key_node, deep=True)
                try:
                    seen = first_line.get(key)
                except TypeError:  # an unhashable key: the base class names it
                    continue
                if seen is not None:
                    raise yaml.constructor.ConstructorError(
                        None,
                        None,
                        f"key {key!r} appears twice in one mapping (first on line "
                        f"{seen}); keep one",
                        key_node.start_mark,
                    )
                first_line[key] = key_node.start_mark.line + 1
        return super().construct_mapping(node, deep=deep)


def syntax_problem(exc: yaml.YAMLError) -> str:
    """Where and what a YAML syntax error is: ``line 3, column 7: <problem>``."""
    mark = getattr(exc, "problem_mark", None)
    problem = getattr(exc, "problem", None) or str(exc)
    if mark is None:
        return problem
    return f"line {mark.line + 1}, column {mark.column + 1}: {problem}"


def newer_sentence(noun: str) -> str:
    """The one sentence for a file a newer Detail made."""
    return f"This {noun} was made by a newer Detail. Update Detail to open it."


def display_path(path: Path | str) -> str:
    """``path`` the way a message names it: relative POSIX from the experiment it is in,
    or its file name where it is in none."""
    path = Path(path)
    for depth, parent in enumerate(path.parents):
        if depth >= 8:
            break
        if parent != path.parent or path.name != "config.yaml":
            if (parent / "config.yaml").is_file():
                return path.relative_to(parent).as_posix()
    return path.name


def _unreadable(
    path: Path | str, row: formats.Format, what: str
) -> UnreadableFileError:
    shown = display_path(path)
    return UnreadableFileError(
        f"{shown} cannot be read: {what}.", path=shown, format=row.name
    )


def _newer(
    path: Path | str,
    row: formats.Format,
    *,
    found: int | None = None,
    member: str = "",
    noun: str = "",
) -> NewerFormatError:
    shown = display_path(path)
    if member:
        detail = f"{shown}: unknown setting '{member}'"
    else:
        detail = f"{shown}: number {found}; this Detail reads up to {row.current}"
    return NewerFormatError(
        newer_sentence(noun or row.noun),
        path=shown,
        format=row.name,
        found=found,
        supported=row.current if found is not None else None,
        detail=detail,
    )


def _parse(path: Path, row: formats.Format, *, empty_ok: bool = False) -> dict:
    """The mapping the file at ``path`` holds.

    Raises:
        FileNotFoundError: no file at ``path``.
        UnreadableFileError: the file is empty, not UTF-8 text, not parseable, or not a
            mapping.
    """
    try:
        text = atomic.read_text(path)
    except UnicodeDecodeError:
        raise _unreadable(path, row, "the file is not UTF-8 text") from None
    if not text.strip("\x00 \t\r\n"):
        if empty_ok and "\x00" not in text:
            return {}
        raise _unreadable(path, row, "the file is empty")
    try:
        if path.suffix == ".json":
            body = json.loads(text)
        else:
            body = yaml.load(text, Loader=UniqueKeyLoader)  # noqa: S506, a SafeLoader
    except json.JSONDecodeError as exc:
        problem = f"line {exc.lineno}, column {exc.colno}: {exc.msg}"
        raise _unreadable(path, row, problem) from None
    except yaml.YAMLError as exc:
        raise _unreadable(path, row, syntax_problem(exc)) from None
    except ValueError:
        raise _unreadable(path, row, "the file is not text Detail wrote") from None
    if body is None and empty_ok:
        return {}  # only comments, `---` or `null`: nothing filled in yet
    if not isinstance(body, dict):
        raise _unreadable(path, row, "the top level is not a mapping")
    return body


def _number(body: Mapping, row: formats.Format, path: Path | str) -> int:
    """The number ``body`` carries (1 when it carries none), checked against the table."""
    found = body.get(NUMBER_KEY, 1)
    if isinstance(found, bool) or not isinstance(found, int) or found < 1:
        raise _unreadable(path, row, f"{NUMBER_KEY} is {found!r}, not a whole number")
    if found > row.current:
        raise _newer(path, row, found=found)
    return found


def _at(body: Any, part: str) -> Iterator[Any]:
    """Every value of ``body`` that the part path ``part`` names.

    ``""`` is ``body`` itself; ``a.b`` a block; ``a[]`` each entry of a list; ``a.*`` each
    value of a mapping. A path the body does not hold names nothing.
    """
    if not part:
        yield body
        return
    head, _, rest = part.partition(".")
    each = head.endswith("[]")
    key = head[:-2] if each else head
    if key == "*":
        children = list(body.values()) if isinstance(body, Mapping) else []
    elif isinstance(body, Mapping) and key in body:
        children = [body[key]]
    else:
        return
    for child in children:
        if each:
            for entry in child if isinstance(child, list) else []:
                yield from _at(entry, rest)
        else:
            yield from _at(child, rest)


def _unknown_members(body: Mapping, row: formats.Format) -> Iterator[str]:
    """Members of ``body``'s file-scope closed parts that their lists do not name.

    For a zarr group ``body`` is its attributes, and ``attrs`` is the one part checked
    here (the zarr doorway lists the arrays). A CSV's columns and an npz's arrays are
    named in the table for the file check, and no record holds them.
    """
    if row.kind == "zarr":
        allowed = row.closed.get("attrs")
        if allowed is not None and "attrs" not in row.open:
            for name in body:
                if name not in allowed and name != NUMBER_KEY:
                    yield f"attrs.{name}"
        return
    if row.kind not in ("yaml", "json", "jsonl"):
        return
    for part, members in row.closed.items():
        if part in row.entry_scope or part in row.config_parts:
            continue
        allowed = members | {NUMBER_KEY} if not part else members
        for block in _at(body, part):
            if isinstance(block, Mapping):
                for name in block:
                    if name not in allowed:
                        yield f"{part}.{name}" if part else str(name)


def _holds(condition: formats.Condition, body: Mapping) -> bool:
    for block in _at(body, condition.part):
        if not isinstance(block, Mapping):
            continue
        if condition.test == "has" and condition.member in block:
            return True
        if condition.test == "lacks" and condition.member not in block:
            return True
        if (
            condition.test == "equals"
            and block.get(condition.member) == condition.value
        ):
            return True
    return False


def _refuse_pre_release(
    body: Mapping, row: formats.Format, number: int, scope: str, path: Path | str
) -> None:
    for marker in row.pre_release:
        if marker.number != number or marker.scope != scope:
            continue
        if all(_holds(condition, body) for condition in marker.when):
            shown = display_path(path)
            raise PreReleaseFormatError(
                PRE_RELEASE,
                path=shown,
                format=row.name,
                detail=f"{shown}: {marker.what}",
            )


def check_body(body: Mapping, format: str, path: Path | str) -> int:
    """Check a mapping already parsed against its format, and return its number.

    For a file read by another reader (one a person handed in, an archive's ``config.yaml``
    before anything is extracted). A missing number is 1.

    Raises:
        UnreadableFileError: the number is not a whole number.
        NewerFormatError: the number is above the one this Detail reads, or a closed part
            holds a member this Detail does not know.
        PreReleaseFormatError: the file has a pre-release form.
    """
    row = formats.get(format)
    number = _number(body, row, path)
    _refuse_pre_release(body, row, number, "file", path)
    for member in _unknown_members(body, row):
        raise _newer(path, row, member=member)
    return number


def read_record(path: Path | str, format: str, *, empty_ok: bool = False) -> dict:
    """Read the record at ``path`` as ``format`` and return its mapping.

    Args:
        empty_ok: Read an empty file, or one holding only comments, as an empty mapping.
            For the machine's own settings files, which a person may create empty and
            fill in later.

    Raises:
        FileNotFoundError: no file at ``path``.
        UnreadableFileError: the file is empty, not text, not parseable or not a mapping.
        NewerFormatError: a newer Detail made it.
        PreReleaseFormatError: it has a pre-release form.
    """
    path = Path(path)
    body = _parse(path, formats.get(format), empty_ok=empty_ok)
    check_body(body, format, path)
    return body


def parse_record(path: Path | str, format: str) -> dict:
    """The mapping the record at ``path`` holds, parsed and not checked.

    For code that describes a file instead of using it: the shape a file has
    (``storage/format_shapes.py``) and the file check. Everything else reads with
    :func:`read_record`.

    Raises:
        FileNotFoundError, UnreadableFileError: as :func:`read_record`.
    """
    path = Path(path)
    return _parse(path, formats.get(format))


def record_number(path: Path | str, format: str) -> int:
    """The number the record at ``path`` carries (1 when it carries none).

    Raises:
        FileNotFoundError, UnreadableFileError, NewerFormatError: as :func:`read_record`.
    """
    path = Path(path)
    row = formats.get(format)
    return _number(_parse(path, row), row, path)


def _dump(
    path: Path, row: formats.Format, body: Mapping, permissions: int | None = None
) -> None:
    """Write ``body`` to ``path`` atomically, as it is.

    The temp file's name is this writer's own: a shared ``<name>.tmp`` lets one writer's
    replace take another's file. ``permissions`` are set on the temp file, so the file is
    never in place with wider ones.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            if path.suffix == ".json":
                json.dump(body, handle)
            else:
                yaml.dump(dict(body), handle, sort_keys=False)
        if permissions is not None:
            os.chmod(tmp, permissions)
        atomic.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _new_number(row: formats.Format) -> int:
    """The number a new file of ``row`` is written at: the format's current one, except an
    experiment's ``config.yaml``, which starts at 1 whatever this Detail reads and is raised
    only by ``storage/experiment.require_number`` (``DESIGN_PLAN.md`` §3)."""
    return 1 if row.name == _NUMBER_MAY_BE_GIVEN else row.current


def _numbered(body: Mapping, format: str, number: int | None = None) -> dict:
    """``body`` as a new file of ``format`` holds it: the format's number first."""
    row = formats.get(format)
    if number is not None:
        if format != _NUMBER_MAY_BE_GIVEN:
            raise ValueError(f"{format} is always written with its current number")
        if not 1 <= number <= row.current:
            raise ValueError(f"{format} has no number {number}")
    for member in _unknown_members(body, row):
        raise ValueError(
            f"{format} has no member {member!r}; a new member is recorded in "
            "core/formats.py (skill change-a-stored-format)"
        )
    ordered: dict = {}
    if row.numbered:
        ordered[NUMBER_KEY] = _new_number(row) if number is None else number
    ordered.update((key, value) for key, value in body.items() if key != NUMBER_KEY)
    return ordered


def write_record(
    path: Path | str,
    format: str,
    body: Mapping,
    *,
    number: int | None = None,
    permissions: int | None = None,
) -> None:
    """Write ``body`` to ``path`` as ``format``, the format's number first.

    Any ``schema_version`` in ``body`` is replaced. A format with no number yet is written
    with none, and an experiment's ``config.yaml`` at 1 unless ``number`` says otherwise.

    Args:
        number: The number to write, for ``experiment_config`` only (an experiment is
            created at 1 and raised by ``require_number``).
        permissions: The file's mode bits (``0o600`` for the credentials file), set before
            the file is moved into place.

    Raises:
        ValueError: ``number`` given for another format or above the current one, or
            ``body`` holds a member a closed part does not list (a writer bug).
    """
    path = Path(path)
    _dump(path, formats.get(format), _numbered(body, format, number), permissions)


def record_text(format: str, body: Mapping) -> str:
    """The YAML text :func:`write_record` writes for ``body``, for a record that is not a
    file of its own: the manifest written into an experiment archive."""
    return yaml.dump(_numbered(body, format), sort_keys=False)


def update_record(
    path: Path | str,
    format: str,
    change: Callable[[dict], Any],
    *,
    empty_ok: bool = False,
    number: int | None = None,
) -> dict:
    """Read the record at ``path``, let ``change`` edit its mapping, and write it back.

    The one read-modify-write. Every entry and key the file held that this Detail does
    not know, and every entry it would refuse for use, is written back unchanged, and
    none makes the write fail. The file's number is changed only by ``number``: otherwise a
    missing one stays missing. A file that held nothing at all (``empty_ok``) is no record
    any copy of Detail started, so it is written as a new one, with a new file's number.
    The caller holds the file's lock.

    Args:
        change: Called with the mapping; it edits it in place, or returns a new one.
        number: The number to write, for ``experiment_config`` only and only upward:
            ``storage/experiment.require_number`` is its one caller.

    Returns:
        The mapping written.

    Raises:
        FileNotFoundError, UnreadableFileError: as :func:`read_record`.
        NewerFormatError: the file's number is above the one this Detail reads.
        ValueError: ``change`` added a member a closed part does not list (a writer bug);
            or ``number`` given for another format, below the file's, or above current.
    """
    path = Path(path)
    row = formats.get(format)
    if number is not None and format != _NUMBER_MAY_BE_GIVEN:
        raise ValueError(f"{format}'s number is never changed by a rewrite")
    body = _parse(path, row, empty_ok=empty_ok)
    found = _number(body, row, path)
    held = set(_unknown_members(body, row))
    carried = body.get(
        NUMBER_KEY, _new_number(row) if not body and row.numbered else None
    )
    if number is not None:
        if not found <= number <= row.current:
            raise ValueError(
                f"{format} at number {found} cannot be rewritten at {number}: a number "
                f"only goes up, and to {row.current} at most"
            )
        carried = number
    returned = change(body)
    if isinstance(returned, dict):
        body = returned
    for member in _unknown_members(body, row):
        if member not in held:
            raise ValueError(
                f"{format} has no member {member!r}; a new member is recorded in "
                "core/formats.py (skill change-a-stored-format)"
            )
    ordered: dict = {}
    if carried is not None:
        ordered[NUMBER_KEY] = carried
    ordered.update((key, value) for key, value in body.items() if key != NUMBER_KEY)
    _dump(path, row, ordered)
    return ordered


def check_config(
    config: Mapping,
    members: frozenset[str],
    format: str,
    path: Path | str,
    *,
    part: str = "config",
) -> None:
    """Check a part that holds a module's settings, when the settings are used.

    Raises:
        NewerFormatError: ``config`` holds a setting ``members`` does not name.
    """
    row = formats.get(format)
    for name in config:
        if name not in members:
            raise _newer(path, row, member=f"{part}.{name}" if part else str(name))


def check_keys(
    data: Mapping,
    owner: type,
    *,
    known: Iterable[str] | None = None,
    noun: str = "run",
) -> dict:
    """Refuse a key of a stored mapping that its typed reader does not know, and return
    the mapping without the keys only older shapes had.

    A typed reader that picks fields by name drops a key it does not know, and one that
    builds its class with ``cls(**data)`` stops on it with a ``TypeError``. Both mean a
    newer Detail wrote the mapping, and this says so, naming the key. A reader that builds
    with ``cls(**data)`` builds from the mapping returned, so a retired key it accepts never
    reaches the constructor.

    Args:
        data: The stored mapping, as parsed.
        owner: The class that reads it. Its dataclass fields are the keys it knows,
            unless ``known`` names them; ``owner.RETIRED_KEYS`` names keys only older
            shapes had, which are accepted.
        known: The keys, where they are not the class's fields (a prompt's targets).
        noun: What the mapping belongs to, for the sentence.

    Returns:
        A copy of ``data`` without the keys ``owner.RETIRED_KEYS`` names.

    Raises:
        NewerFormatError: ``data`` holds a key the reader does not know.
    """
    names = (
        frozenset(known)
        if known is not None
        else frozenset(field.name for field in dataclasses.fields(owner))
    )
    retired = getattr(owner, "RETIRED_KEYS", frozenset())
    for key in data:
        if key not in names and key not in retired:
            raise NewerFormatError(
                newer_sentence(noun),
                detail=f"{owner.__name__}: unknown setting '{key}'",
            )
    return {key: value for key, value in data.items() if key not in retired}


def check_entry(
    entry: Mapping, format: str, list_path: str, path: Path | str, *, noun: str = ""
) -> None:
    """Check one entry of a list the format checks per entry (``entry_scope``).

    A list the format does not name is not checked. ``noun`` is what the entry is to a
    person ("run", "stream"), for the sentence; the format's own noun when not given.

    Raises:
        NewerFormatError: the entry holds a member this Detail does not know.
        PreReleaseFormatError: the entry has a pre-release form.
    """
    row = formats.get(format)
    for marker in row.pre_release:
        if marker.scope == "entry" and all(_holds(c, entry) for c in marker.when):
            shown = display_path(path)
            raise PreReleaseFormatError(
                PRE_RELEASE,
                path=shown,
                format=row.name,
                detail=f"{shown}: {marker.what}",
            )
    members = row.entry_scope.get(list_path)
    if members is None:
        return
    for name in entry:
        if name not in members:
            raise _newer(path, row, member=f"{list_path}.{name}", noun=noun)
