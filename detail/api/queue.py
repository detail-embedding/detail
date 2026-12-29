"""The job queue from Python: what waits and runs on this computer, and its cancel
(``DESIGN_PLAN.md`` §15 *The job queue in the API, the CLI and the app*; the mechanism
is §6 *The job queue*).

Every run a user starts joins one queue per user account on each computer, and a small
background process, the scheduler, starts it when a GPU or a slot is free. :class:`Queue`
is the read side of that queue: every method reads ``queue.json``, and none writes it.
A change is a request the scheduler applies and answers (``storage/queue_store.py``).

**"The queue lists this run"** is :meth:`Queue.find`, everywhere: reconcile, the attach
backstops, a handle's ``waiting``. It also finds a run whose ``add`` no scheduler has
answered yet, and it compares experiments by ``queue_store.experiment_key``, so any
spelling of an experiment's folder finds it.

**A run has three names for its kind**, one table in §6 *queue.json*: the kind in
``api/active.py::RUN_KINDS``, which :meth:`Queue.find` takes; the kind of the entry's
step; and the kind of the entry. :data:`STEP_KINDS` maps the first to the second.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from detail.api import active
from detail.configs.queue import default_cpu_slots
from detail.core.dataclasses import ACTIVE_STATUSES
from detail.core.errors import QueueError
from detail.core.errors import StoredFormatError
from detail.executor import local
from detail.storage import analysis_runs as analysis_store
from detail.storage import datasets as datasets_store
from detail.storage import dirscan
from detail.storage import distill_runs as distill_store
from detail.storage import experiment_lock
from detail.storage import export_runs as export_runs_store
from detail.storage import models as models_store
from detail.storage import queue_store
from detail.storage import runs as runs_store

if TYPE_CHECKING:
    from detail.api.experiment import Experiment

#: The kind of a run in ``api/active.py::RUN_KINDS`` (what :meth:`Queue.find` takes) →
#: the kind of its entry's step in ``queue.json``.
STEP_KINDS = {
    "run": "processing",
    "analysis_run": "analysis",
    "dataset": "dataset",
    "model": "model",
    "export": "export",
    "distill": "distill",
}

#: What a step's ``inputs`` name beside runs, each written like a run, as
#: ``{recording_id, module_id, run_id}`` with one of these for its ``module_id``. A
#: recording itself, for work that reads its video (labeling, a distill, an export of
#: it): ``{recording_id: <id>, module_id: "recording", run_id: <id>}``. An example set,
#: whose frames a keypoint run reads when it starts:
#: ``{recording_id: null, module_id: "example_set", run_id: <set id>}``.
RECORDING_INPUT = "recording"
EXAMPLE_SET_INPUT = "example_set"

#: A piece in one of these states has ended: nothing of it will run.
_ENDED = ("done", "cancelled")

#: A run whose record has one of these statuses has ended: the four a job ends with,
#: as the scheduler knows them.
_ENDED_STATUSES = ("complete", "failed", "cancelled", "partial")

#: The kind of an entry's step → where a single job of that kind keeps its record, and
#: the reader of that record.
_JOB_RECORDS = {
    "analysis": (analysis_store.analysis_dir, analysis_store.read_analysis_yaml),
    "dataset": (datasets_store.dataset_dir, datasets_store.read_dataset_yaml),
    "model": (models_store.model_dir, models_store.read_model_yaml),
    "export": (export_runs_store.export_dir, export_runs_store.read_export_yaml),
}

#: What a handle's ``waiting`` says of a run that waits in another account's queue on
#: this computer, and how a delete's refusal names where such a run waits.
ANOTHER_ACCOUNTS_QUEUE = "waiting in another account's queue on this computer"


@dataclass(frozen=True)
class QueuePiece:
    """One piece of a step: one recording of a processing run, a single job, or one
    stage of a distill."""

    key: str
    recording_id: str | None
    state: str  # waiting | starting | running | done | cut_off | cancelled
    gpus: tuple[int, ...]
    stage_run_id: str | None
    status: str | None
    reason: str | None


@dataclass(frozen=True)
class QueueStep:
    """One step of an entry. Every entry has exactly one."""

    index: int
    module_id: str
    run_id: str | None
    state: str
    done: int  # pieces done
    total: int
    pieces: tuple[QueuePiece, ...]


@dataclass(frozen=True)
class QueueEntry:
    """One run in the queue."""

    id: str
    position: int  # 1-based; 0 for a run whose add no scheduler has answered yet
    kind: str  # run | job | distill
    experiment_dir: Path
    experiment_name: str
    label: str  # "detection"
    run_id: str | None  # the step's run
    state: str  # waiting | running | paused | cut_off
    status_text: str
    # why it waits: the code and the text; None when it does not wait
    waiting_for: tuple[str, str] | None
    gpus: tuple[int, ...]
    paused: bool
    paused_reason: str | None  # "user" | "restart" | None
    use_busy_gpus: bool  # Start anyway was said for this entry
    added_at: str
    started_at: str | None  # the earliest start among its pieces
    steps: tuple[QueueStep, ...]


@dataclass(frozen=True)
class QueueState:
    """The queue as ``queue.json`` last said it."""

    paused_reason: str | None  # "user" | None: a restart pauses no queue
    cut_off: int  # the entries a restart paused
    scheduler_alive: bool
    headline: str  # "Queue: running. 1 running, 4 waiting."
    entries: tuple[QueueEntry, ...]
    gpus: tuple[dict, ...]  # queue.json's "gpus"
    cpu_slots: int  # the current setting
    rebuilt_at: str | None  # queue.json's "rebuilt_at"


# --------------------------------------------------------------------------- #
# reading queue.json's members: a key this Detail knows, by name, and nothing else
# --------------------------------------------------------------------------- #
def _text(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _whole(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _numbers(value: object) -> tuple[int, ...]:
    if not isinstance(value, list):
        return ()
    return tuple(each for each in value if _whole(each))


def _mappings(value: object) -> list[Mapping]:
    if not isinstance(value, list):
        return []
    return [each for each in value if isinstance(each, Mapping)]


def _piece(raw: Mapping) -> QueuePiece:
    return QueuePiece(
        key=str(raw.get("key")),
        recording_id=_text(raw.get("recording_id")),
        state=_text(raw.get("state")) or "waiting",
        gpus=_numbers(raw.get("gpus")),
        stage_run_id=_text(raw.get("stage_run_id")),
        status=_text(raw.get("status")),
        reason=_text(raw.get("reason")),
    )


def _step(raw: Mapping) -> QueueStep:
    pieces = tuple(_piece(piece) for piece in _mappings(raw.get("pieces")))
    index = raw.get("index")
    return QueueStep(
        index=index if _whole(index) else 0,
        module_id=str(raw.get("module_id")),
        run_id=_text(raw.get("run_id")),
        state=_text(raw.get("state")) or "ready",
        done=sum(1 for piece in pieces if piece.state == "done"),
        total=len(pieces),
        pieces=pieces,
    )


def _entry(raw: Mapping, position: int) -> QueueEntry:
    """One entry of ``queue.json``, or of a waiting ``add`` request, as a
    :class:`QueueEntry`. What the scheduler has not written yet (a request it has not
    applied) reads as waiting, with nothing given."""
    steps = tuple(_step(step) for step in _mappings(raw.get("steps")))
    pieces = [piece for step in steps for piece in step.pieces]
    waiting_for = raw.get("waiting_for")
    reason = None
    if isinstance(waiting_for, Mapping):
        reason = (str(waiting_for.get("code")), str(waiting_for.get("text")))
    starts = [
        started
        for step in _mappings(raw.get("steps"))
        for piece in _mappings(step.get("pieces"))
        if (started := _text(piece.get("started_at")))
    ]
    return QueueEntry(
        id=str(raw.get("id")),
        position=position,
        kind=str(raw.get("kind")),
        experiment_dir=Path(str(raw.get("experiment_dir"))),
        experiment_name=_text(raw.get("experiment_name")) or "",
        label=_text(raw.get("label")) or "",
        run_id=steps[0].run_id if steps else None,
        state=_text(raw.get("state")) or "waiting",
        status_text=_text(raw.get("status_text")) or "",
        waiting_for=reason,
        gpus=tuple(
            sorted(
                {
                    gpu
                    for piece in pieces
                    if piece.state not in _ENDED
                    for gpu in piece.gpus
                }
            )
        ),
        paused=bool(raw.get("paused")),
        paused_reason=_text(raw.get("paused_reason")),
        use_busy_gpus=bool(raw.get("use_busy_gpus")),
        added_at=_text(raw.get("added_at")) or "",
        # Every start is a UTC time in one form, so the earliest is the least.
        started_at=min(starts) if starts else None,
        steps=steps,
    )


def _headline(*, paused: bool, running: int, waiting: int, cut_off: int) -> str:
    """The queue in one line: ``Queue: running. 1 running, 4 waiting.``, or
    ``Queue is paused. 4 waiting.`` while the user's pause holds. While a restart has
    paused entries it ends by saying how many runs were cut off."""
    if paused:
        text = f"Queue is paused. {waiting} waiting."
    else:
        text = f"Queue: running. {running} running, {waiting} waiting."
    if cut_off == 1:
        text += " 1 run was cut off by a restart."
    elif cut_off > 1:
        text += f" {cut_off} runs were cut off by a restart."
    return text


def _reads(raw: Mapping, recording_id: str | None, run: tuple[str, str] | None) -> bool:
    """Whether an unfinished entry reads the target: every entry for no target; for a
    run, a step whose ``inputs`` name it (on that recording, when one is given); for a
    recording alone, a piece on it that has not ended, or a step whose ``inputs`` name
    the recording itself (:data:`RECORDING_INPUT`). A step that reads one run on a
    recording does not read the recording for this question: that run's own delete
    asks about it."""
    if run is None and recording_id is None:
        return True
    for step in _mappings(raw.get("steps")):
        reads = _mappings(step.get("inputs"))
        if run is not None:
            for read in reads:
                if (read.get("module_id"), read.get("run_id")) != tuple(run):
                    continue
                if recording_id is None or read.get("recording_id") in (
                    None,
                    recording_id,
                ):
                    return True
            continue
        if any(
            read.get("module_id") == RECORDING_INPUT
            and read.get("recording_id") == recording_id
            for read in reads
        ):
            return True
        for piece in _mappings(step.get("pieces")):
            if piece.get("recording_id") != recording_id:
                continue
            if piece.get("state") not in _ENDED:
                return True
    return False


def _record_status(experiment_dir: Path, step_kind: object, run_id: str) -> object:
    """The status in the record of the run a step names, or ``None`` when that cannot
    be told: no record, one that cannot be read, or a kind this Detail does not know."""
    try:
        if step_kind == "processing":
            return runs_store.read_run(experiment_dir, run_id).get("status")
        if step_kind == "distill":
            return distill_store.read_run(experiment_dir, run_id).get("status")
        if step_kind in _JOB_RECORDS:
            run_dir, read = _JOB_RECORDS[step_kind]
            return read(run_dir(experiment_dir, run_id)).get("status")
    except dirscan.REPORTED_RECORD_ERRORS:
        return None
    return None


def _run_has_ended(experiment_dir: Path | str, raw: Mapping) -> bool:
    """Whether the record of an entry's run says the run has ended.

    A worker or a coordinator writes how its run ended and then tells the scheduler,
    which takes the entry out at its next tick. For that moment the queue still lists
    an entry whose run reads nothing more. A record that is not there or cannot be
    read has not ended: what cannot be told still protects what the entry reads.
    """
    named = [
        (step.get("kind"), run_id)
        for step in _mappings(raw.get("steps"))
        if (run_id := _text(step.get("run_id")))
    ]
    return bool(named) and all(
        _record_status(Path(experiment_dir), kind, run_id) in _ENDED_STATUSES
        for kind, run_id in named
    )


def run_folder(experiment_dir: Path | str, kind: str, run_id: str) -> Path | None:
    """The folder of a run's record, where its launch also wrote its libraries
    reference: ``runs/<id>``, ``distill/<id>``, or a single job's run directory.

    Args:
        experiment_dir: The run's experiment.
        kind: The run's kind in ``api/active.py::RUN_KINDS`` (:data:`STEP_KINDS`).
        run_id: The run record's id.

    Returns:
        The folder, or ``None`` for a kind the queue does not list.
    """
    return _step_folder(Path(experiment_dir), STEP_KINDS.get(kind), run_id)


def _step_folder(experiment_dir: Path, step_kind: object, run_id: str) -> Path | None:
    """:func:`run_folder`, by the kind of the run's step in ``queue.json``."""
    if step_kind == "processing":
        return runs_store.run_dir(experiment_dir, run_id)
    if step_kind == "distill":
        return distill_store.run_dir(experiment_dir, run_id)
    if step_kind in _JOB_RECORDS:
        return _JOB_RECORDS[step_kind][0](experiment_dir, run_id)
    return None


class Queue:
    """This computer's job queue, for this user: what waits and what runs, across
    experiments.

    Every method reads ``queue.json``; none writes it. :meth:`cancel` asks the
    scheduler, through a request, and then ends the run's record.
    """

    @classmethod
    def local(cls) -> "Queue":
        """This computer's queue, this user's."""
        return cls()

    def _listed(self) -> list[tuple[dict, int]]:
        """Every unfinished entry the queue lists, each with its place: from 1 in
        ``queue.json``'s order, and 0 for one found only in a waiting ``add``."""
        queued, waiting = queue_store.listed_entries()
        return [(entry, place) for place, entry in enumerate(queued, 1)] + [
            (entry, 0) for entry in waiting
        ]

    def _raw(self, entry_id: str) -> dict | None:
        for raw, _place in self._listed():
            if raw.get("id") == entry_id:
                return raw
        return None

    def state(self) -> QueueState:
        """The queue as ``queue.json`` last said it; an empty queue when there is no
        file yet.

        Raises:
            StoredFormatError: ``queue.json`` cannot be read.
        """
        queue = queue_store.read_queue() or {}
        entries = tuple(
            _entry(raw, place)
            for place, raw in enumerate(_mappings(queue.get("entries")), 1)
        )
        paused = bool(queue.get("paused"))
        cut_off = [
            entry
            for entry in entries
            if entry.paused and entry.paused_reason == "restart"
        ]
        running = [
            entry
            for entry in entries
            if entry.state == "running" and entry not in cut_off
        ]
        settings = queue.get("settings")
        cpu_slots = settings.get("cpu_slots") if isinstance(settings, Mapping) else None
        return QueueState(
            paused_reason=(_text(queue.get("paused_reason")) if paused else None),
            cut_off=len(cut_off),
            scheduler_alive=queue_store.scheduler_alive(),
            headline=_headline(
                paused=paused,
                running=len(running),
                waiting=len(entries) - len(running) - len(cut_off),
                cut_off=len(cut_off),
            ),
            entries=entries,
            gpus=tuple(dict(gpu) for gpu in _mappings(queue.get("gpus"))),
            # No file yet: the number a scheduler would write into a new one.
            cpu_slots=cpu_slots if _whole(cpu_slots) else default_cpu_slots(),
            rebuilt_at=_text(queue.get("rebuilt_at")),
        )

    def entry(self, entry_id: str) -> QueueEntry:
        """One unfinished entry, by its id.

        Raises:
            QueueError: the queue does not have it.
            StoredFormatError: ``queue.json`` cannot be read.
        """
        for raw, place in self._listed():
            if raw.get("id") == entry_id:
                return _entry(raw, place)
        raise QueueError(f"{entry_id} is not in the queue.")

    def find(
        self, experiment_dir: Path | str, kind: str, run_id: str
    ) -> QueueEntry | None:
        """The unfinished entry of a run, or ``None`` when the queue lists none for it:
        what "the queue lists this run" means everywhere.

        Args:
            experiment_dir: The run's experiment, in any spelling of its folder.
            kind: The run's kind in ``api/active.py::RUN_KINDS``: ``run``,
                ``analysis_run``, ``dataset``, ``model``, ``export`` or ``distill``.
            run_id: The run record's id (``run_014``, ``an_03``, ``model_002``).

        Raises:
            ValueError: ``kind`` is none of those.
            StoredFormatError: ``queue.json`` cannot be read.
        """
        if kind not in STEP_KINDS:
            raise ValueError(
                f"{kind!r} is not a kind of run the queue lists; give one of "
                f"{', '.join(STEP_KINDS)}"
            )
        found = queue_store.find_listed(experiment_dir, STEP_KINDS[kind], run_id)
        return None if found is None else _entry(*found)

    def readers_of(
        self,
        experiment_dir: Path | str,
        *,
        recording_id: str | None = None,
        run: tuple[str, str] | None = None,
    ) -> list[QueueEntry]:
        """The unfinished entries of an experiment that read a target: what a delete
        asks before it removes anything.

        **An entry whose run's record has already ended reads nothing more**, so it is
        left out: a run writes how it ended a moment before the scheduler takes its
        entry out of the queue, and a delete in that moment is not refused. The
        record's status is read once for each entry that would otherwise be given;
        nothing is waited for. An entry whose record is not there or cannot be read
        is given.

        Args:
            experiment_dir: The experiment, in any spelling of its folder.
            recording_id: A recording. Alone, every entry with a piece on it that has
                not ended, and every entry with a step that reads the recording itself
                (labeling, a distill, a keypoint dataset, an export of it). With
                ``run``, the recording the run is on.
            run: A run a step may read, ``(module_id, run_id)`` as a step's ``inputs``
                name it: ``("detection", "det_04")`` with its ``recording_id``, or
                ``("model", "model_002")``, ``("dataset", "dataset_004")``,
                ``("processing", "run_014")``, ``("analysis", "an_03")``; and an
                example set, ``("example_set", "ex_01")``.

        Returns:
            Those entries, in queue order. With neither ``recording_id`` nor ``run``,
            every unfinished entry of the experiment.

        Raises:
            StoredFormatError: ``queue.json`` cannot be read.
        """
        key = queue_store.experiment_key(experiment_dir)
        return [
            _entry(raw, place)
            for raw, place in self._listed()
            if raw.get("experiment_dir") == key
            and _reads(raw, recording_id, run)
            and not _run_has_ended(experiment_dir, raw)
        ]

    def cancel(self, entry_id: str, *, recording_id: str | None = None) -> None:
        """Cancel an entry, or one recording of a processing run's entry.

        The queue is told first, so nothing more of it is started; then the run's
        record is ended in the entry's experiment. For the whole entry that is the
        cancel of its kind (``Experiment.cancel_run``, ``cancel_analysis``,
        ``cancel_model``, ``cancel_dataset``, ``cancel_export``, ``cancel_distill``),
        which is also the way out of an entry a restart cut off. For one recording: a
        waiting one is cancelled in the queue, and one that runs is stopped
        (``Recording.cancel_run``); the entry stays for its other recordings. One
        that the queue has given its GPUs or its slot, and whose worker its run's
        coordinator has not started yet, is neither: the queue writes the cancel on
        its piece, and the coordinator starts no worker for it, or stops the one it
        has just started, and records the recording ``cancelled``. That happens
        within a moment of this call, not before it returns.

        The entry's experiment is opened for this (``Experiment.open``) and let go of
        afterwards when this process did not have it before. An entry the queue does
        not have is not an error: there is nothing left to cancel.

        Raises:
            QueueRefusedError: the scheduler refused the request.
            ExperimentInUseError: another computer has the entry's experiment. The
                queue was told all the same, so nothing more of the entry starts here.
            StoredFormatError: ``queue.json`` cannot be read.
        """
        raw = self._raw(entry_id)
        if raw is None:
            return
        steps = _mappings(raw.get("steps"))
        step = steps[0] if steps else {}
        with self._experiment_of(raw, entry_id, recording_id) as experiment:
            if recording_id is None:
                self._cancel_whole(experiment, entry_id, step)
            else:
                self._cancel_recording(experiment, entry_id, raw, step, recording_id)

    @contextlib.contextmanager
    def _experiment_of(
        self, raw: Mapping, entry_id: str, recording_id: str | None
    ) -> Iterator["Experiment"]:
        """The entry's experiment, opened, and let go of afterwards when this process
        did not have it before."""
        # The API's top module imports this one.
        from detail.api.experiment import Experiment

        experiment_dir = Path(str(raw.get("experiment_dir")))
        had_it = experiment_lock.held_here(experiment_dir)
        try:
            experiment = Experiment.open(experiment_dir)
        except (OSError, ValueError, experiment_lock.ExperimentInUseError):
            # Its records cannot be written from here. The queue is still told, so
            # nothing more of the entry is started on this computer.
            queue_store.tell_cancel(entry_id, recording_id=recording_id)
            raise
        try:
            yield experiment
        finally:
            if not had_it:
                experiment.close()

    def _cancel_whole(
        self, experiment: "Experiment", entry_id: str, step: Mapping
    ) -> None:
        run_id = _text(step.get("run_id"))
        cancels = {
            STEP_KINDS[kind.kind]: kind.cancel
            for kind in active.RUN_KINDS
            if kind.kind in STEP_KINDS
        }
        cancel = cancels.get(step.get("kind"))
        if cancel is not None and run_id is not None:
            # It tells the queue first, then ends the record.
            with contextlib.suppress(FileNotFoundError):
                getattr(experiment, cancel)(run_id)
        # A run whose record had ended already, or is gone, told the queue nothing.
        if self._raw(entry_id) is not None and not _cancel_waits(entry_id):
            queue_store.tell_cancel(entry_id)

    def _cancel_recording(
        self,
        experiment: "Experiment",
        entry_id: str,
        raw: Mapping,
        step: Mapping,
        recording_id: str,
    ) -> None:
        queue_store.tell_cancel(entry_id, recording_id=recording_id)
        run_id = _text(step.get("run_id"))
        if step.get("kind") != "processing" or run_id is None:
            return
        try:
            record = runs_store.read_run(experiment.dir, run_id)
        except FileNotFoundError:
            return
        if record.get("status") not in ACTIVE_STATUSES:
            return
        told = (record.get("per_recording") or {}).get(recording_id) or {}
        if told.get("status") in ACTIVE_STATUSES and told.get("run_id"):
            # It runs: today's cancel of one recording's run. The run's coordinator
            # copies how it ended into the run's record.
            experiment.get_recording(recording_id).cancel_run(
                record["module_id"], told["run_id"]
            )
        if self._raw(entry_id) is None:
            # That was the entry's last piece, and no coordinator is there to end the
            # run: its record is rolled up here.
            waiting = (
                recording_id
                for piece in _mappings(step.get("pieces"))
                if piece.get("recording_id") == recording_id
                and piece.get("state") == "waiting"
            )
            experiment._end_run_cancelled(
                run_id,
                cut_off=queue_store.cut_off_pieces(raw),
                not_started=queue_store.cancelled_pieces(raw) | frozenset(waiting),
            )


def queued_readers(
    experiment_dir: Path | str,
    *,
    recording_id: str | None = None,
    run: tuple[str, str] | None = None,
    but: str | None = None,
) -> list[QueueEntry]:
    """:meth:`Queue.readers_of` on this computer's queue, as a delete asks it.

    Args:
        experiment_dir, recording_id, run: :meth:`Queue.readers_of`'s.
        but: A run id whose own entry is left out: a run that itself still waits is
            refused by its delete's own check, in that check's words.

    Returns:
        The entries. None on a computer whose queue folder cannot be named (it has no
        readable id): every launch needs that id, so nothing is queued there.

    Raises:
        StoredFormatError: ``queue.json`` cannot be read.
    """
    try:
        readers = Queue.local().readers_of(
            experiment_dir, recording_id=recording_id, run=run
        )
    except experiment_lock.ComputerIdError:
        return []
    return [entry for entry in readers if but is None or entry.run_id != but]


def refuse_if_read(target: str, readers: Sequence[QueueEntry]) -> None:
    """Refuse a delete of something queued work reads (``DESIGN_PLAN.md`` §6 *What
    waits is protected from deletion*).

    Args:
        target: What would be deleted, as the message names it: ``detection run
            det_04``, ``model model_002``.
        readers: The unfinished entries that read it. With none, nothing is raised.

    Raises:
        ValueError: ``readers`` is not empty. The message names the first.
    """
    if not readers:
        return
    entry = readers[0]
    what = f"{entry.label} {entry.run_id}" if entry.run_id else entry.label
    raise ValueError(
        f"{target} is used by {what} waiting in the queue ({entry.label}). Remove "
        "that work from the queue, or let it finish, first."
    )


def _cancel_waits(entry_id: str) -> bool:
    """Whether a ``cancel`` of the whole entry waits in the requests folder: it was
    sent, and no scheduler has applied it yet."""
    for path in queue_store.request_paths():
        try:
            request = queue_store.read_request(path)
        except (FileNotFoundError, StoredFormatError):
            continue
        body = request.get("body")
        if request.get("kind") != "cancel" or not isinstance(body, Mapping):
            continue
        if body.get("entry_id") == entry_id and body.get("recording_id") is None:
            return True
    return False


def waiting_text(experiment_dir: Path | str, kind: str, run_id: str) -> str | None:
    """What a run handle's ``waiting`` says: the queue's waiting text for the run, and
    ``None`` once the run has started, when the queue does not list it, and when the
    queue cannot be read.

    An entry whose state is ``running`` has started, also while others of its pieces
    still wait. Arguments are :meth:`Queue.find`'s.

    **A run that waits in another account's queue on this computer** has a text of its
    own, :data:`ANOTHER_ACCOUNTS_QUEUE`: this account cannot read why it waits there,
    nor whether it is still wanted. It is said while the run's record says
    ``pending``, which is what waiting is; once the record says ``running`` the run
    has started.
    """
    try:
        entry = Queue.local().find(experiment_dir, kind, run_id)
    except (StoredFormatError, experiment_lock.ComputerIdError):
        return None
    if entry is None:
        return _waits_in_another_accounts_queue(experiment_dir, kind, run_id)
    if entry.waiting_for is None or entry.state == "running":
        return None
    return entry.waiting_for[1]


def _waits_in_another_accounts_queue(
    experiment_dir: Path | str, kind: str, run_id: str
) -> str | None:
    """:data:`ANOTHER_ACCOUNTS_QUEUE` for a run this account's queue does not list,
    whose record says ``pending`` and whose reference names another account's queue."""
    folder = run_folder(experiment_dir, kind, run_id)
    status = _record_status(Path(experiment_dir), STEP_KINDS[kind], run_id)
    if folder is None or status != "pending" or not local.another_accounts(folder):
        return None
    return ANOTHER_ACCOUNTS_QUEUE
