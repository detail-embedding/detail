"""Place a stored sample set where a test can read it (``DESIGN_PLAN.md`` section 28).

A set is committed as ``tests/stored_samples/<set>.zip``. The files in it that held a path
on the computer that built them hold the text ``<samples>`` instead. :func:`place_set`
unzips a set into a folder and puts that folder's path where the placeholder stands, so
the placed copy reads like an experiment on this computer. A test reads the placed copy,
never the zip in place, and never changes the zip.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

SETS_DIR = Path(__file__).resolve().parent
PLACEHOLDER = "<samples>"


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

    Every text file gets ``folder`` where ``<samples>`` stands. ``sets_dir`` is where the
    zip is read from, the committed sets by default.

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
            if mark in data and b"\x00" not in data:
                data = place_text(data, folder)
            target.write_bytes(data)
    return folder
