"""A disk with no room, for the tests: files can be made, renamed and deleted, and writing
bytes into one fails, as it does on a real one."""

import errno
import io
import os
from collections.abc import Callable


class _NoRoom:
    def __init__(self, file, refused: Callable[[], bool]):
        self._file, self._refused, self._asked = file, refused, None

    def write(self, data):
        if self._asked is None:
            self._asked = self._refused()
        if self._asked:
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        return self._file.write(data)

    def writelines(self, lines):
        for line in lines:
            self.write(line)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self._file.close()

    def __getattr__(self, name):
        return getattr(self._file, name)


def fill(monkeypatch, refuse: Callable[[int], bool] = lambda n: True) -> list[int]:
    """Refuse the n-th file (from 0) that bytes are written to, for each ``refuse(n)``.
    Returns the numbers asked about, so a test can see that the disk was written to."""
    asked: list[int] = []
    real = io.open

    def refused() -> bool:
        asked.append(len(asked))
        return refuse(asked[-1])

    def opened(file, mode="r", *args, **kwargs):
        made = real(file, mode, *args, **kwargs)
        return _NoRoom(made, refused) if set(mode) & set("wax+") else made

    monkeypatch.setattr("builtins.open", opened)
    monkeypatch.setattr(io, "open", opened)
    return asked
