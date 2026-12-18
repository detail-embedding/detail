"""Place a stored sample set where a test can read it (``DESIGN_PLAN.md`` section 28).

A set is committed as ``tests/stored_samples/<set>.zip``. The files in it that held a path
on the computer that built them, and the text members of the archives it holds, hold the
text ``<samples>`` instead. :func:`place_set`
unzips a set into a folder and puts that folder's path where the placeholder stands, so
the placed copy reads like an experiment on this computer. A test reads the placed copy,
never the zip in place, and never changes the zip.
"""

from __future__ import annotations

import gzip
import io
import tarfile
import zipfile
from collections.abc import Callable
from collections.abc import Iterator
from pathlib import Path

SETS_DIR = Path(__file__).resolve().parent
PLACEHOLDER = "<samples>"

#: The archives a set holds: an experiment exported as an archive, with or without video,
#: and as a bundle. Each is a file of files whose text members hold paths like any text
#: file of the set (an export's ``export.yaml`` records the exporting machine's video
#: roots), so the build, placing and both scans read them member by member. Read as bytes,
#: an archive is binary, and a path in one escaped all four.
ARCHIVE_SUFFIXES = (".tar", ".tar.gz")


def is_text(data: bytes) -> bool:
    """Whether a file's bytes are text: UTF-8 with no NUL byte."""
    if b"\x00" in data:
        return False
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def texts(name: str, data: bytes) -> Iterator[tuple[str, bytes]]:
    """Every text a file of a set holds, as ``(where, bytes)``: the file itself when it is
    text, each text member (``<file>!<member>``) when it is an archive, else nothing."""
    if not name.endswith(ARCHIVE_SUFFIXES):
        if is_text(data):
            yield name, data
        return
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as archive:
        for member in archive.getmembers():
            if member.isfile():
                content = archive.extractfile(member).read()
                if is_text(content):
                    yield f"{name}!{member.name}", content


def rewrite_texts(name: str, data: bytes, transform: Callable[[bytes], bytes]) -> bytes:
    """``data`` with every text it holds (:func:`texts`) put through ``transform``.

    An archive is written again member by member, in its order (an export's manifest comes
    first), each member keeping its name, mode and time; a gzipped one stays gzipped. A file
    whose texts ``transform`` leaves alone comes back as it was, byte for byte.
    """
    if not name.endswith(ARCHIVE_SUFFIXES):
        return transform(data) if is_text(data) else data
    members = []
    changed = False
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as archive:
        for member in archive.getmembers():
            content = archive.extractfile(member).read() if member.isfile() else None
            if content is not None and is_text(content):
                new = transform(content)
                changed = changed or new != content
                content = new
            members.append((member, content))
    if not changed:
        return data
    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode="w") as archive:
        for member, content in members:
            if content is None:
                archive.addfile(member)
            else:
                member.size = len(content)
                archive.addfile(member, io.BytesIO(content))
    if name.endswith(".gz"):
        return gzip.compress(packed.getvalue(), mtime=0)
    return packed.getvalue()


def set_names() -> list[str]:
    """Every committed set, oldest first (a set's name is the release label it carries)."""

    def order(name: str) -> tuple:
        digits = name.lstrip("v").split(".")
        return tuple(int(part) if part.isdigit() else part for part in digits)

    return sorted((path.stem for path in SETS_DIR.glob("*.zip")), key=order)


def place_text(data: bytes, folder: Path) -> bytes:
    """``data`` with ``folder`` where the placeholder stands, in the spelling each use held.

    A placeholder followed by a backslash was a native Windows path, and by two a native
    path in JSON or quoted YAML; anything else was a POSIX path.
    """
    mark = PLACEHOLDER.encode("utf-8")
    native = str(folder).encode("utf-8")
    escaped = str(folder).replace("\\", "\\\\").encode("utf-8")
    posix = folder.as_posix().encode("utf-8")
    data = data.replace(mark + b"\\\\", escaped + b"\\\\")
    data = data.replace(mark + b"\\", native + b"\\")
    return data.replace(mark, posix)


def place_set(set_name: str, folder: Path, *, sets_dir: Path | None = None) -> Path:
    """Unzip ``<set_name>.zip`` into ``folder`` and return the placed root.

    Every text file, and every text member of an archive, gets ``folder`` where
    ``<samples>`` stands. ``sets_dir`` is where the zip is read from, the committed sets by
    default.

    Raises:
        FileNotFoundError: There is no such set.
        FileExistsError: ``folder`` exists and is not empty.
    """
    zip_path = (sets_dir or SETS_DIR) / f"{set_name}.zip"
    if not zip_path.is_file():
        raise FileNotFoundError(f"no stored sample set {set_name!r} at {zip_path}")
    folder = Path(folder).resolve()
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"{folder} is not empty")
    folder.mkdir(parents=True, exist_ok=True)
    mark = PLACEHOLDER.encode("utf-8")
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            target = folder / info.filename
            if folder not in target.resolve().parents:
                raise ValueError(
                    f"{zip_path} holds a path outside the set: {info.filename}"
                )
            target.parent.mkdir(parents=True, exist_ok=True)
            data = archive.read(info)
            if mark in data or info.filename.endswith(ARCHIVE_SUFFIXES):
                data = rewrite_texts(
                    info.filename, data, lambda text: place_text(text, folder)
                )
            target.write_bytes(data)
    return folder
