"""The one seam every zarr store in this package is opened through.

zarr commits each metadata rewrite and each chunk file with its own
``tmp.replace(dst)`` inside :class:`zarr.storage.LocalStore`. On a network share that
rename-over-existing intermittently returns a transient ``PermissionError``
(WinError 5/32) — the same lock ``core.atomic`` already rides out for our own writers,
and which zarr's internal replace bypasses because it is not our call.

**The hazard was diagnosed once and mitigated per call site**, which is the bug this
module exists to end. ``storage/zarr_io.py`` wrapped each of its own ``create_array`` and
resize calls in ``atomic.retry_on_lock``; ``storage/frame_view.py``, written later,
inherited the diagnosis on its ``open_group`` and left its four ``create_array`` calls
bare — and those are the calls that write chunk data. A long run on an SMB share died
part-way, after hundreds of successful internal renames, having
made **zero** retry attempts on the one that failed. A per-call mitigation is complete on
the day it is written and incomplete the moment a second module writes a zarr.

So the retry lives on the store, which is the seam every write passes through — chunk
data, ``zarr.json``, an attrs rewrite, the metadata write behind a resize. Open a group
through :func:`open_group` and a module inherits the mitigation instead of re-deriving
it, whichever calls it goes on to make.

The one write a store cannot cover is a rename of the store *directory* — swapping a
staged copy into place, which is our own ``os.replace`` and belongs to
``core.atomic.replace``. ``tests/storage/test_zarr_seam.py`` scans for both.
"""

import asyncio
from pathlib import Path

import zarr
import zarr.storage

from detail.core import atomic
from detail.core import formats
from detail.core import records
from detail.core.errors import NewerFormatError
from detail.core.errors import OlderFormatAppendError
from detail.core.errors import UnreadableFileError


class RetryingLocalStore(zarr.storage.LocalStore):
    """A ``LocalStore`` whose writes ride out the transient network-share replace.

    Both write entry points are covered: ``_set`` (behind ``set`` and
    ``set_if_not_exists``, which is where the codec pipeline writes every chunk) and
    ``set_sync``. Reads are left alone — a read never enters the rename window.
    """

    async def _set(self, key: str, value, exclusive: bool = False) -> None:
        for attempt in range(atomic.RETRY_ATTEMPTS):
            try:
                return await super()._set(key, value, exclusive=exclusive)
            except PermissionError:
                if attempt == atomic.RETRY_ATTEMPTS - 1:
                    raise
                # `asyncio.sleep`, not `time.sleep`: this runs on zarr's event loop, and
                # blocking it would stall every other chunk write queued behind us.
                await asyncio.sleep(atomic.RETRY_DELAY_S)

    def set_sync(self, key: str, value) -> None:
        # Explicit two-argument `super()`: the zero-argument form does not resolve inside
        # a nested function.
        parent = super(RetryingLocalStore, self)
        atomic.retry_on_lock(lambda: parent.set_sync(key, value))


class NoGroupError(UnreadableFileError, FileNotFoundError):
    """A folder that holds no zarr group: damaged to a reader that needs the group, and
    missing to one that builds what is missing.

    Every cache reader rebuilds on ``FileNotFoundError``, and a folder whose
    ``zarr.json`` is not there yet (a rebuild between emptying and writing it, a clear
    cut short) reached them as one: zarr's own ``GroupNotFoundError`` is both a
    ``ValueError`` and a ``FileNotFoundError``. This keeps it both.
    """


OLDER_APPEND = (
    "This run was started by an earlier Detail and cannot be continued by this one; "
    "start it again."
)


def _members(folder: Path) -> list[str]:
    """Names of the group's members, from one listing of its folder: no member's
    ``zarr.json`` is opened, and a name starting with ``.`` is not a member."""
    return sorted(
        entry.name
        for entry in folder.iterdir()
        if entry.name != "zarr.json" and not entry.name.startswith(".")
    )


def _check(root, row: formats.Format, path: Path) -> int:
    """Check an existing group against its format and return its number.

    The number and the attributes come from the group's ``zarr.json``, which the open
    already loaded. Member names come from one listing of the group's folder, and one
    more for each closed subgroup the line names; a part the line names open is not
    listed.
    """
    number = records.check_body(dict(root.attrs), row.name, path)
    _check_members(path, "", row)
    return number


def _check_members(folder: Path, prefix: str, row: formats.Format) -> None:
    """Refuse an array or subgroup of ``folder`` that the format's closed lists do not
    name. ``prefix`` is ``""`` for the group itself and ``groups/<name>/`` for a subgroup.
    """
    arrays = row.closed.get(prefix + "arrays")
    if arrays is None or prefix + "arrays" in row.open:
        return
    groups = row.closed.get(prefix + "groups", frozenset())
    for name in _members(folder):
        if name in groups:
            inner = f"{prefix}groups/{name}"
            if inner not in row.open:
                _check_members(folder / name, inner + "/", row)
        elif name not in arrays:
            shown = records.display_path(folder)
            raise NewerFormatError(
                records.newer_sentence(row.noun),
                path=shown,
                format=row.name,
                detail=f"{shown}: unknown array '{name}'",
            )


def open_unchecked(path: Path | str):
    """The zarr group at ``path``, read-only and not checked against any format.

    For code that describes a store instead of using it (``storage/format_shapes.py``, the
    file check): a store with an array its format does not name is what such code is
    there to report. Everything else opens through :func:`open_group`.
    """
    store = RetryingLocalStore(Path(path), read_only=True)
    return atomic.retry_on_lock(lambda: zarr.open_group(store=store, mode="r"))


def open_group(path: Path | str, *, mode: str, format: str):
    """Open the zarr group at ``path`` as ``format``, on a retrying store: the zarr doorway.

    ``format`` names the group's line in the table of formats (``core/formats.py``), which
    says which number it carries (``DESIGN_PLAN.md`` §2 *Stored formats*):

    - ``"w"`` empties and opens, then writes ``schema_version``, the format's current
      number, as the first attribute, before the caller creates anything;
    - ``"r"`` opens read-only and checks the group: a missing number reads as 1, a higher
      one is refused;
    - ``"a"`` checks a group that holds arrays as ``"r"`` does and refuses one whose number
      is below the current one (a store is only grown by the Detail that started it); a
      new or empty group gets the current number first.

    The outer retry covers the open itself: ``mode="w"`` empties an existing store first,
    and that delete is exposed to the same sharing violation as the writes that follow it.

    Raises:
        FileNotFoundError: mode ``"r"`` and nothing at ``path``.
        NoGroupError: a folder at ``path`` holds no zarr group. It is an
            ``UnreadableFileError`` and a ``FileNotFoundError``.
        UnreadableFileError: an array is at ``path``, or the group's metadata is damaged.
        NewerFormatError: a newer Detail made it.
        PreReleaseFormatError: it has a pre-release form.
        OlderFormatAppendError: mode ``"a"`` on a store an older Detail started.
    """
    if mode not in ("r", "a", "w"):
        raise ValueError(f"mode must be 'r', 'a' or 'w', not {mode!r}")
    row = formats.get(format)
    path = Path(path)
    read_only = mode == "r"

    def _open():
        store = RetryingLocalStore(path, read_only=read_only)
        return zarr.open_group(store=store, mode=mode)

    try:
        root = atomic.retry_on_lock(_open)
    except ValueError as exc:
        # zarr's "no group here", "an array is here" and a damaged `zarr.json` are all
        # ValueErrors; none of them is a message for a person. Nothing at `path` at all
        # is a plain FileNotFoundError, and stays one; "no group here" stays one too.
        shown = records.display_path(path)
        refusal = (
            NoGroupError if isinstance(exc, FileNotFoundError) else UnreadableFileError
        )
        raise refusal(
            f"{shown} cannot be read: it is not a zarr group Detail wrote.",
            path=shown,
            format=row.name,
        ) from exc
    if mode == "r":
        _check(root, row, path)
        return root
    if mode == "a" and any(True for _ in root.array_keys()):
        number = _check(root, row, path)
        if number < row.current:
            shown = records.display_path(path)
            raise OlderFormatAppendError(
                OLDER_APPEND,
                path=shown,
                format=row.name,
                found=number,
                supported=row.current,
                detail=f"{shown}: number {number}; this Detail writes {row.current}",
            )
        return root
    if row.numbered and "schema_version" not in root.attrs:
        root.attrs["schema_version"] = row.current
    return root
