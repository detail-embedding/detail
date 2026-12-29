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

import contextlib
import dataclasses
import errno
import json
import os
import re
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


#: How the sentence for a file a newer Detail made ends, whatever the item. A surface that
#: holds only the message tells that refusal apart by it (``gui/unreadable.py``).
NEWER_ENDING = "was made by a newer Detail. Update Detail to open it."


def newer_sentence(noun: str) -> str:
    """The one sentence for a file a newer Detail made."""
    return f"This {noun} {NEWER_ENDING}"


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


def _newer(path: Path | str, row: formats.Format, found: int) -> NewerFormatError:
    shown = display_path(path)
    return NewerFormatError(
        newer_sentence(row.noun),
        path=shown,
        format=row.name,
        found=found,
        supported=row.current,
        detail=f"{shown}: number {found}; this Detail reads up to {row.current}",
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
        raise _newer(path, row, found)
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


def _holds(condition: formats.Condition, body: Mapping, path: Path | str) -> bool:
    if condition.part == formats.FOLDER_PART:
        found = any(
            entry.is_dir() for entry in Path(path).parent.glob(condition.member)
        )
        return found if condition.test == "has" else not found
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
        if condition.test == "set" and _says_something(block.get(condition.member)):
            return True
    return False


def _says_something(value: object) -> bool:
    """Not null, and not an empty list, mapping or text."""
    if isinstance(value, (Mapping, list, str)):
        return bool(value)
    return value is not None


def _refuse_pre_release(
    body: Mapping, row: formats.Format, number: int, scope: str, path: Path | str
) -> None:
    for marker in row.pre_release:
        if marker.number != number or marker.scope != scope:
            continue
        if all(_holds(condition, body, path) for condition in marker.when):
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
        NewerFormatError: the number is above the one this Detail reads. A member this
            Detail does not know is not a reason: it is read past and kept
            (``DESIGN_PLAN.md`` §2 *Members this Detail does not know*).
        PreReleaseFormatError: the file has a pre-release form.
    """
    row = formats.get(format)
    number = _number(body, row, path)
    _refuse_pre_release(body, row, number, "file", path)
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
    (``storage/format_shapes.py``). Everything else reads with :func:`read_record`.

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


_TEMPORARY_NAME = re.compile(r".+\.(?P<pid>\d+)\.[0-9a-f]{8}\.tmp")


def temporary_path(path: Path) -> Path:
    """The file a write of the record at ``path`` goes to first: beside it, and this
    writer's own, ``<name>.<pid>.<8 hex>.tmp``. A writer killed before it moved the file
    into place leaves it there."""
    return path.with_name(f"{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")


def temporary_writer(name: str) -> int | None:
    """The pid of the process that was writing the temporary file named ``name``, or
    ``None`` when the name is not one of :func:`temporary_path`'s. For a folder's own
    clean-up: such a file is nobody's once that process is gone."""
    match = _TEMPORARY_NAME.fullmatch(name)
    return None if match is None else int(match["pid"])


def _dump(
    path: Path, row: formats.Format, body: Mapping, permissions: int | None = None
) -> None:
    """Write ``body`` to ``path`` atomically, as it is.

    The temp file's name is this writer's own: a shared ``<name>.tmp`` lets one writer's
    replace take another's file. ``permissions`` are set on the temp file, so the file is
    never in place with wider ones.

    YAML is dumped as the doorway reads it: plain data only (``safe_dump``). A value the
    reader would refuse (a tuple, a numpy number, an enum) stops the write here, with
    the file left as it was, instead of writing a file that no later read can open.

    Raises:
        yaml.representer.RepresenterError: ``body`` holds a value that is not plain data.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = temporary_path(path)
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            if path.suffix == ".json":
                json.dump(body, handle)
            else:
                yaml.safe_dump(dict(body), handle, sort_keys=False)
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
        ValueError: ``number`` given for another format or above the current one.
    """
    path = Path(path)
    _dump(path, formats.get(format), _numbered(body, format, number), permissions)


def create_record_exclusive(path: Path | str, format: str, body: Mapping) -> None:
    """Create the record at ``path`` as ``format``, only if no file is there.

    An exclusive create, which the file system grants to exactly one process: for a record
    two computers may race to create (the experiment lock's ``lock.yaml``,
    ``DESIGN_PLAN.md`` §6). The text is dumped before the file is created, so a value that
    is not plain data leaves no file; it is flushed to disk before this returns.

    Raises:
        FileExistsError: a file is already at ``path``.
        ValueError: ``format`` is not a YAML record.
        yaml.representer.RepresenterError: ``body`` holds a value that is not plain data.
    """
    path = Path(path)
    if formats.get(format).kind != "yaml":
        raise ValueError(f"{format} is not a YAML record")
    data = yaml.safe_dump(_numbered(body, format), sort_keys=False).encode("utf-8")
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def create_record_whole(path: Path | str, format: str, body: Mapping) -> None:
    """Create the record at ``path`` as ``format``, only if no file is there, and never
    part-written: no reader finds the file before its text is in it.

    :func:`create_record_exclusive` makes the file and then writes it, so a process
    that stops between the two (a crash, a full disk, the power) leaves an empty file
    that no later create replaces. This one writes a sibling file, flushes it, and
    gives it the name with a hard link, which the file system grants to exactly one
    process and only when the name is free. For a record nothing ever rewrites and
    every later launch needs (the job queue's ``queue_id.yaml``).

    On a file system with no hard links it is :func:`create_record_exclusive`.

    Raises:
        FileExistsError: a file is already at ``path``.
        ValueError: ``format`` is not a YAML record.
        yaml.representer.RepresenterError: ``body`` holds a value that is not plain data.
    """
    path = Path(path)
    if formats.get(format).kind != "yaml":
        raise ValueError(f"{format} is not a YAML record")
    data = yaml.safe_dump(_numbered(body, format), sort_keys=False).encode("utf-8")
    staged = temporary_path(path)
    try:
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
        with os.fdopen(os.open(staged, flags), "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(staged, path)
        except FileExistsError:
            raise
        except (OSError, NotImplementedError):  # no hard links on this file system
            if path.exists():
                raise FileExistsError(
                    errno.EEXIST, os.strerror(errno.EEXIST), str(path)
                ) from None
            create_record_exclusive(path, format, body)
    finally:
        with contextlib.suppress(OSError):
            os.unlink(staged)


def record_text(format: str, body: Mapping) -> str:
    """The YAML text :func:`write_record` writes for ``body``, for a record that is not a
    file of its own: the manifest written into an experiment archive."""
    return yaml.safe_dump(_numbered(body, format), sort_keys=False)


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
        ValueError: ``number`` given for another format, below the file's, or above
            current.
    """
    path = Path(path)
    row = formats.get(format)
    if number is not None and format != _NUMBER_MAY_BE_GIVEN:
        raise ValueError(f"{format}'s number is never changed by a rewrite")
    body = _parse(path, row, empty_ok=empty_ok)
    found = _number(body, row, path)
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
    ordered: dict = {}
    if carried is not None:
        ordered[NUMBER_KEY] = carried
    ordered.update((key, value) for key, value in body.items() if key != NUMBER_KEY)
    _dump(path, row, ordered)
    return ordered


def known_keys(
    data: Mapping, owner: type, *, known: Iterable[str] | None = None
) -> dict:
    """``data`` without the keys its typed reader does not know.

    A typed reader builds its class from named fields, and ``cls(**data)`` stops with a
    ``TypeError`` on a key the class has no field for: one a newer Detail added, or one
    only an older Detail wrote. Neither is a reason to refuse the mapping
    (``DESIGN_PLAN.md`` §2 *Members this Detail does not know*), so every such reader
    builds from what this returns. A change an older reader would misread raises the
    format's number instead, and the number is what refuses the file.

    Args:
        data: The stored mapping, as parsed.
        owner: The class that reads it. Its dataclass fields are the keys it knows,
            unless ``known`` names them.
        known: The keys, where they are not the class's fields (a prompt's targets).

    Returns:
        A copy of ``data`` holding only the keys the reader knows.
    """
    names = (
        frozenset(known)
        if known is not None
        else frozenset(field.name for field in dataclasses.fields(owner))
    )
    return {key: value for key, value in data.items() if key in names}


def check_entry(entry: Mapping, format: str, path: Path | str, list_name: str) -> None:
    """Refuse one entry of the list ``list_name`` that has a pre-release form (a marker
    of scope ``"entry"`` on the format's line). A member this Detail does not know is
    read past.

    A marker's parts are paths from the top of the file, as a file marker's are, so a
    condition names the list it is about (``streams[]``) and holds for no other list's
    entries.

    Raises:
        PreReleaseFormatError: the entry has a pre-release form.
    """
    row = formats.get(format)
    alone = {list_name: [entry]}
    for marker in row.pre_release:
        if marker.scope == "entry" and all(_holds(c, alone, path) for c in marker.when):
            shown = display_path(path)
            raise PreReleaseFormatError(
                PRE_RELEASE,
                path=shown,
                format=row.name,
                detail=f"{shown}: {marker.what}",
            )
