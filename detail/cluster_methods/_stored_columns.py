"""A stored fit's per-row columns, read from its shard when something asks for one (§22).

A frame-labelling fit keeps a label, a distance, a place and a time for **every frame of the
study**: gigabytes once read, on a study of hundreds of hour-long videos. A page that draws the
clusters needs the tree and what the fit reports about itself, a megabyte or so. So a loaded fit
holds the small parts and leaves the columns in the shard; labelling a cluster, which cuts the
runs again, reads the ones it uses then.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from pathlib import Path

import numpy as np

#: One column is read at a time: whoever asks for one being read waits for it.
_READING = threading.Lock()


class StoredColumns:
    """The per-row columns of one shard, and the shard as it was when the fit was loaded."""

    def __init__(self, path: Path | str, dtypes: Mapping[str, type | None]) -> None:
        """``dtypes`` is ``{column: dtype}``, ``None`` to keep the stored one."""
        self.path = Path(path)
        self.dtypes = dict(dtypes)
        self._stamp = self._stamp_now()

    def _stamp_now(self) -> tuple[int, int]:
        stat = self.path.stat()
        return stat.st_mtime_ns, stat.st_size

    def read(self, name: str) -> np.ndarray:
        """Column ``name``. The shard is opened for this read alone, so nothing holds it open.

        Raises:
            RuntimeError: If the shard was replaced since the fit was loaded: its columns would
                belong to another fit's tree.
        """
        if self._stamp_now() != self._stamp:
            raise RuntimeError(
                f"the fit {self.path.name} was replaced on disk while this run was open; "
                "open the run again to read the new one"
            )
        with np.load(self.path) as data:
            return np.asarray(data[name], dtype=self.dtypes[name])


class RowsOnDemand:
    """A fit whose per-row columns may still be in its shard (``_stored``).

    A fresh fit sets the columns as attributes and never comes here. One read from a shard sets
    ``_stored`` instead, and each column becomes an attribute the first time it is asked for.
    """

    _stored: StoredColumns | None = None

    def __getattr__(self, name: str):
        """Only reached for an attribute that is not set: a column still in the shard."""
        stored = self.__dict__.get("_stored")
        if stored is None or name not in stored.dtypes:
            raise AttributeError(f"{type(self).__name__!r} has no attribute {name!r}")
        with _READING:
            if name not in self.__dict__:
                self.__dict__[name] = stored.read(name)
        return self.__dict__[name]
