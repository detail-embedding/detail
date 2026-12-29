"""What a run's coordinator reads of the job queue, and what it tells it
(``DESIGN_PLAN.md`` §6 *Coordinators under the queue*).

A coordinator no longer decides when a recording, or a distill's stage, starts. The
queue's scheduler gives each **piece** of the run its GPUs or its slot, and writes that
into ``queue.json``. The coordinator reads the pieces of its own step there, starts
the ones that were given something, and tells the scheduler what became of each, by
request files it never waits on an answer to: ``started``, ``finished``, and
``step_done`` when the run has ended.

The scheduler names the entry and the step in the environment of the coordinator it
starts (``DETAIL_QUEUE_ENTRY``, ``DETAIL_QUEUE_STEP``). :class:`QueueLink` is that pair,
with the two things a coordinator does with it.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Mapping

from detail.core.errors import StoredFormatError
from detail.core.gpus import GrantedGpu
from detail.executor.local import Grant
from detail.storage import queue_store

_log = logging.getLogger(__name__)

#: The states of a piece that has ended: nothing more is started for it.
ENDED_STATES = ("done", "cancelled")


class NotInQueueError(LookupError):
    """``queue.json`` was read, and it does not list the coordinator's entry: the entry
    was cancelled as a whole, or the file was put back as it was before the run was
    added. Nothing more will be given to the run."""


class QueueLink:
    """A coordinator's entry and step in the job queue.

    Args:
        entry_id: The entry's id, or ``None`` for a coordinator the queue did not
            start: it tells the queue nothing, and nothing is ever given to it.
        step: The step's number in the entry, as the environment gives it.
    """

    def __init__(self, entry_id: str | None, step: str | int | None = 1) -> None:
        self.entry_id = entry_id or None
        self._step = step
        self._lock = threading.Lock()
        self._unsent: list[tuple[str, dict]] = []
        self._gpu_rows: dict[int, Mapping] = {}
        self._said_unsent = False
        # Where ``queue.json`` is, as text and asked for once (at the first read), and
        # what one look said of the file right before the last read.
        self._queue_file: str | None = None
        self._read_stamp: tuple[int, int, int] | None = None
        # When the coordinator's next read by the clock is due (monotonic).
        self._read_due = 0.0

    @classmethod
    def from_environment(cls) -> QueueLink:
        """The link of this process: what the scheduler named when it started it."""
        return cls(
            os.environ.get(queue_store.QUEUE_ENTRY_ENV),
            os.environ.get(queue_store.QUEUE_STEP_ENV) or 1,
        )

    # ------------------------------------------------------------- telling
    def tell(self, kind: str, **body) -> None:
        """Send one request about this coordinator's step, and never wait for its
        answer. With no entry, nothing is sent.

        A request that cannot be written now is kept and sent again at the next
        :meth:`flush`, in the order it was told: a ``finished`` that was lost would
        leave its piece running in the queue for as long as this coordinator lives.
        """
        if self.entry_id is None:
            return
        told = {"entry_id": self.entry_id, "step": self._step, **body}
        with self._lock:
            self._unsent.append((kind, told))
        self.flush()

    def flush(self) -> bool:
        """Send every request that is still waiting to be sent, in order. Returns
        whether nothing is left."""
        with self._lock:
            while self._unsent:
                kind, told = self._unsent[0]
                try:
                    queue_store.send_request(kind, told)
                except OSError as failed:
                    if not self._said_unsent:
                        self._said_unsent = True
                        _log.warning(
                            "could not tell the queue %s (%s: %s); it is sent again",
                            kind,
                            type(failed).__name__,
                            failed,
                        )
                    return False
                self._unsent.pop(0)
            self._said_unsent = False
        return True

    def drain(self, timeout_s: float = 5.0) -> bool:
        """:meth:`flush`, tried again for up to ``timeout_s``: for a coordinator that is
        about to exit, whose last request would otherwise be lost with it. Returns
        whether nothing is left."""
        deadline = time.monotonic() + timeout_s
        while not self.flush():
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.25)
        return True

    # ------------------------------------------------------------- reading
    def pieces(self) -> list[dict] | None:
        """The pieces of this coordinator's step, as ``queue.json`` holds them now.

        Returns:
            The pieces, or ``None`` when that cannot be told this time: there is no
            file, or it cannot be read (a scheduler that starts sets such a file aside
            and writes the queue again). The caller asks again at its next look.

        Raises:
            RuntimeError: this coordinator has no entry: the queue did not start it,
                so nothing can give its work a GPU or a slot.
            NotInQueueError: the file was read and does not list the entry.
        """
        if self.entry_id is None:
            raise RuntimeError(
                "this coordinator was not started by the job queue "
                f"({queue_store.QUEUE_ENTRY_ENV} is not set), so nothing can give its "
                "work a GPU or a slot"
            )
        if self._queue_file is None:
            self._queue_file = os.fspath(queue_store.queue_file_path())
        # Taken before the read: a write that lands between the two is found by the
        # next look, and read then. Taken after, it would be missed until a full tick.
        self._read_stamp = queue_store.queue_file_stamp(self._queue_file)
        try:
            queue = queue_store.read_queue()
        except (OSError, StoredFormatError):
            return None
        if queue is None:
            return None
        rows = queue.get("gpus")
        self._gpu_rows = {
            row["index"]: row
            for row in (rows if isinstance(rows, list) else [])
            if isinstance(row, Mapping) and "index" in row
        }
        entries = queue.get("entries")
        for entry in entries if isinstance(entries, list) else []:
            if not isinstance(entry, Mapping) or entry.get("id") != self.entry_id:
                continue
            steps = entry.get("steps")
            for step in steps if isinstance(steps, list) else []:
                if isinstance(step, Mapping) and str(step.get("index")) == str(
                    self._step
                ):
                    pieces = step.get("pieces")
                    return [
                        dict(piece)
                        for piece in (pieces if isinstance(pieces, list) else [])
                        if isinstance(piece, Mapping)
                    ]
            return []
        raise NotInQueueError(f"{self.entry_id} is not in the queue")

    def wait_for_change(self, tick_s: float) -> None:
        """Sleep until ``queue.json`` was written again since the last :meth:`pieces`,
        and for ``tick_s`` at the most: the wait between two reads of a coordinator's
        loop (``DESIGN_PLAN.md`` §6 *The scheduler process*, a request is applied when
        it arrives).

        Every ``queue_store.REQUEST_LOOK_S`` the file is looked at, and not opened
        (``queue_store.queue_file_stamp``). So a piece the scheduler has just given
        something is started within a few looks, not at the coordinator's next tick.
        Where a write cannot be seen this way, the wait is ``tick_s``, as it was.

        A wait that a write ended does not put the next read by the clock off: the
        wait that follows ends when that read was due, so what the loop does by the
        clock (a look at the run's cancel, a request sent again) keeps its pace.
        """
        now = time.monotonic()
        due = now + tick_s
        if now < self._read_due < due:
            due = self._read_due  # the last wait was ended by a write
        self._read_due = due
        while True:
            left = due - time.monotonic()
            if left <= 0:
                return
            time.sleep(min(queue_store.REQUEST_LOOK_S, left))
            if self._queue_file is None:
                continue  # nothing was read yet, so nothing can have changed since
            if queue_store.queue_file_stamp(self._queue_file) != self._read_stamp:
                return

    def grant(self, piece: Mapping) -> Grant:
        """What the queue gave ``piece``, one of the last :meth:`pieces`: its GPUs by
        number, with the uuid and the name the queue's reading has for each."""
        given = [
            GrantedGpu(
                index=number,
                uuid=self._gpu_rows[number]["uuid"],
                name=self._gpu_rows[number]["name"],
            )
            for number in piece.get("gpus") or []
            if number in self._gpu_rows
        ]
        return Grant(
            entry_id=self.entry_id,
            step=int(self._step),
            key=str(piece.get("key")),
            gpus=tuple(given),
        )
