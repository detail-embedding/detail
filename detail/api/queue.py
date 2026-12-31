"""The job queue from Python: what waits and runs on this computer, and its cancel
(``DESIGN_PLAN.md`` §15 *The job queue in the API, the CLI and the app*; the mechanism
is §6 *The job queue*).

Every run a user starts joins one queue per user account on each computer, and a small
background process, the scheduler, starts it when a GPU or a slot is free. :class:`Queue`
is that queue from Python: every method reads ``queue.json``, and none writes it.
**A change is one request the scheduler applies and answers**
(``storage/queue_store.py``), sent through the one path every change takes
(:meth:`Queue._ask`): pause and resume, of the queue or of one run, Start anyway, a
move, a remove, the one setting, and a cancel.

**Three sentences are made here and nowhere else**, so that the command line and the
app say the same words: what an interactive tool says when it runs out of GPU memory
(:func:`gpu_memory_text`, with the run it names from :func:`gpu_memory_holder`), the
question before Start anyway (:func:`start_anyway_question`, with its figures from
:func:`start_anyway_figures`), and the question before Remove from queue
(:func:`remove_question`).

**"The queue lists this run"** is :meth:`Queue.find`, everywhere: reconcile, the attach
backstops, a handle's ``waiting``. It also finds a run whose ``add`` no scheduler has
answered yet, and it compares experiments by ``queue_store.experiment_key``, so any
spelling of an experiment's folder finds it.

**A run can also wait in another account's queue on this computer.** This account
cannot read that queue. It reads, in the experiment, the libraries reference of each
run that has not ended, which says which queue the run waits in and what it will read
(``executor/local.py::another_accounts``; §6 *Two accounts on one computer*). Such a
run is left to its own account, its handle's ``waiting`` says so
(:data:`WAITS_IN_ANOTHER_QUEUE`), and a delete counts what it reads beside this
queue's entries (:func:`queued_readers`).

**A queue that was removed reads the same.** A queue's id is a random token and names
no account, so a run whose reference names this account's own earlier queue (its
folder was deleted, or Detail's settings folder was moved) cannot be told from another
account's. Both texts therefore name both causes, and the way out of either is to
cancel the run.

**A run has three names for its kind**, one table in §6 *queue.json*: the kind in
``api/active.py::RUN_KINDS``, which :meth:`Queue.find` takes; the kind of the entry's
step; and the kind of the entry. :data:`STEP_KINDS` maps the first to the second.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from datetime import timezone
from pathlib import Path
from typing import TYPE_CHECKING

from detail.api import active
from detail.configs.queue import QueueSettings
from detail.configs.queue import default_cpu_slots
from detail.core import processes
from detail.core.dataclasses import ACTIVE_STATUSES
from detail.core.errors import CodeChangedError
from detail.core.errors import CodeCopyError
from detail.core.errors import QueueError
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
#: ``{recording_id: null, module_id: "example_set", run_id: <set id>}``. An arena of a
#: recording, whose region a tracking run reads when it starts:
#: ``{recording_id: <id>, module_id: "arena", run_id: <arena id>}``.
RECORDING_INPUT = "recording"
EXAMPLE_SET_INPUT = "example_set"
ARENA_INPUT = "arena"

#: A piece in one of these states has ended: nothing of it will run.
_ENDED = queue_store.ENDED_STATES

#: A run whose record has one of these statuses has ended: the four a job ends with,
#: as the scheduler knows them.
_ENDED_STATUSES = ("complete", "failed", "cancelled", "partial")

#: The kind of an entry's step → where a single job of that kind keeps its record, the
#: reader of that record, and the lister of the experiment's ids of that kind.
_JOB_RECORDS = {
    "analysis": (
        analysis_store.analysis_dir,
        analysis_store.read_analysis_yaml,
        analysis_store.discover_analyses,
    ),
    "dataset": (
        datasets_store.dataset_dir,
        datasets_store.read_dataset_yaml,
        datasets_store.discover_datasets,
    ),
    "model": (
        models_store.model_dir,
        models_store.read_model_yaml,
        models_store.discover_models,
    ),
    "export": (
        export_runs_store.export_dir,
        export_runs_store.read_export_yaml,
        export_runs_store.discover_exports,
    ),
}

#: How a delete's refusal names where a run waits when its reference names this
#: computer and a queue that is not this account's. Detail cannot tell another
#: account's queue from one of this account's that was removed, so it names both.
IN_ANOTHER_QUEUE = (
    "waiting in another queue on this computer, another account's or one that was "
    "removed"
)
#: What a handle's ``waiting`` says of such a run: where it waits, and the way out.
WAITS_IN_ANOTHER_QUEUE = f"{IN_ANOTHER_QUEUE}. Cancel it if it is not wanted."

#: The kind of an entry's step → what a run of that kind is called where its record
#: names no module: as the launch of that kind labels its entry.
_KIND_LABELS = {
    "processing": "run",
    "analysis": "analysis",
    "distill": "distill",
    "dataset": "dataset",
    "model": "training",
    "export": "export",
}

#: A piece in one of these states has a GPU it was given: its process is starting or
#: running on it.
_AT_WORK = ("starting", "running")

#: The kind of an entry's step → the storage delete of a record of that kind: what
#: Remove from queue does to a record the removed launch itself created
#: (``DESIGN_PLAN.md`` §6 *Managing the queue*, what Remove from queue undoes). These
#: are the storage functions: ``Experiment.delete_run`` and its siblings refuse a
#: ``pending`` record.
_RECORD_DELETES = {
    "processing": runs_store.delete_run,
    "analysis": analysis_store.delete_analysis,
    "dataset": datasets_store.delete_dataset,
    "model": models_store.delete_model,
    "export": export_runs_store.delete_export,
    "distill": distill_store.delete_run,
}

#: The kind of an entry's step → the ``Experiment`` method that puts a record of that
#: kind back as it was before a launch queued its run again, from the entry's
#: ``record_before``: a retry of a processing run, a resumed training, a resumed
#: distill. The same three a launch whose ``add`` was refused undoes itself with.
_RECORD_PUT_BACKS = {
    "processing": "_put_run_back",
    "model": "_put_model_back",
    "distill": "_put_distill_back",
}

#: The two kinds of process that say ``hello`` (``DESIGN_PLAN.md`` §6 *Interactive
#: tools*).
HELLO_KINDS = ("app", "command")

#: What :meth:`Queue.hello` last said this process is, for its :meth:`Queue.bye`.
_said_hello_as: str | None = None

#: *Queue put back*, when there was no earlier file to start from.
_NO_EARLIER_COPY_TEXT = (
    "The queue's file could not be read, and no earlier copy of it was found. Runs "
    "that were waiting are not in the queue: add them again."
)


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
class OtherAccountsRun(QueueEntry):
    """A run of an experiment that waits in another account's queue on this computer,
    as a delete meets it (:func:`queued_readers`): its ``label``, its ``run_id`` and
    what it reads, taken from the run's record and its libraries reference. It is no
    entry of this account's queue: its ``id`` is the id it has in the other one, its
    ``position`` is 0, and nothing of it can be changed through :class:`Queue`."""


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
    if cut_off:
        text += f" {_cut_off_text(cut_off)}"
    return text


def _cut_off_text(count: int) -> str:
    """How many runs a restart cut off, as the headline and both notices say it."""
    if count == 1:
        return "1 run was cut off by a restart."
    return f"{count} runs were cut off by a restart."


def _entries_of(queue: Mapping) -> tuple[QueueEntry, ...]:
    """The entries of ``queue.json``, in queue order, each with its place from 1."""
    return tuple(
        _entry(raw, place)
        for place, raw in enumerate(_mappings(queue.get("entries")), 1)
    )


def _cut_off(entries: Sequence[QueueEntry]) -> list[QueueEntry]:
    """Those of the entries that a restart paused. A user's own pause is not one."""
    return [
        entry for entry in entries if entry.paused and entry.paused_reason == "restart"
    ]


def _queue_for_a_notice() -> Mapping | None:
    """``queue.json`` for a notice: one read, and ``None`` when there is no file or
    nothing can be told from it (it cannot be read, or the queue folder cannot be
    named). A notice is said on every screen and by every command, so it never raises
    and never creates the folder."""
    try:
        return queue_store.read_queue()
    except (*queue_store.CANNOT_READ, experiment_lock.ComputerIdError):
        return None


def _since(at: str) -> str:
    """A UTC time of ``queue.json``, worded as the experiment lock's ``{since}`` is
    (``experiment_lock.format_since``); the text as stored when it is no such time."""
    try:
        when = datetime.strptime(at, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return at
    return experiment_lock.format_since(when.replace(tzinfo=timezone.utc))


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


def _read_record(
    experiment_dir: Path, step_kind: object, run_id: str
) -> Mapping | None:
    """The record of the run a step names, or ``None`` when there is none to go by: no
    record, one that cannot be read, or a kind this Detail does not know."""
    try:
        if step_kind == "processing":
            return runs_store.read_run(experiment_dir, run_id)
        if step_kind == "distill":
            return distill_store.read_run(experiment_dir, run_id)
        if step_kind in _JOB_RECORDS:
            run_dir, read, _discover = _JOB_RECORDS[step_kind]
            return read(run_dir(experiment_dir, run_id))
    except dirscan.REPORTED_RECORD_ERRORS:
        return None
    return None


def _record_status(experiment_dir: Path, step_kind: object, run_id: str) -> object:
    """The status in the record of the run a step names, or ``None`` when that cannot
    be told: no record, one that cannot be read, or a kind this Detail does not know."""
    record = _read_record(experiment_dir, step_kind, run_id)
    return None if record is None else record.get("status")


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


def _unfinished_records(experiment_dir: Path) -> Iterator[tuple[str, dict]]:
    """Every run record of the experiment that says ``pending`` or ``running``, with
    the kind of its step in ``queue.json``. A record that cannot be read is left out:
    nothing can be told from it."""
    listed = [
        ("processing", runs_store.list_runs(experiment_dir, skipped=[])),
        ("distill", distill_store.list_runs(experiment_dir, skipped=[])),
    ]
    for step_kind, (run_dir, read, discover) in _JOB_RECORDS.items():
        records = dirscan.read_each(
            discover(experiment_dir),
            lambda run_id, d=run_dir, r=read: r(d(experiment_dir, run_id)),
            skipped=[],
            kind=step_kind,
        )
        listed.append((step_kind, records))
    for step_kind, records in listed:
        for record in records:
            if record.get("status") in ACTIVE_STATUSES and _text(record.get("id")):
                yield step_kind, record


def _other_accounts_raw(
    experiment_dir: Path, step_kind: str, record: Mapping
) -> dict | None:
    """A run that waits in another account's queue on this computer, written as an
    entry of ``queue.json`` is, so that what it reads is counted by the one rule that
    counts an entry's (:func:`_reads`): a step whose ``inputs`` are the run's, and one
    waiting piece for each recording it is on. ``None`` when the run is not another
    account's (``local.another_accounts``). Reads one small file: the run's libraries
    reference."""
    run_id = _text(record.get("id"))
    folder = None if run_id is None else _step_folder(experiment_dir, step_kind, run_id)
    reads = None if folder is None else local.another_accounts_reads(folder)
    if reads is None:
        return None
    return {
        "id": local.added_as(folder),
        "kind": {"processing": "run", "distill": "distill"}.get(step_kind, "job"),
        "experiment_dir": queue_store.experiment_key(experiment_dir),
        "label": _text(record.get("module_id")) or _KIND_LABELS[step_kind],
        "steps": [
            {
                "index": 1,
                "kind": step_kind,
                "module_id": record.get("module_id") or step_kind,
                "run_id": run_id,
                "inputs": reads["inputs"],
                "pieces": [
                    {"key": on, "recording_id": on, "state": "waiting"}
                    for on in reads["recordings"]
                ],
            }
        ],
    }


def _other_accounts_runs(experiment_dir: Path) -> list[dict]:
    """The experiment's unfinished runs that wait in another account's queue on this
    computer, each as :func:`_other_accounts_raw` writes it.

    **The cost:** the experiment's run records are listed once, and one small file is
    read for each that says ``pending`` or ``running``: its libraries reference.
    """
    found = []
    for step_kind, record in _unfinished_records(experiment_dir):
        raw = _other_accounts_raw(experiment_dir, step_kind, record)
        if raw is not None:
            found.append(raw)
    return found


class OtherAccountsRuns:
    """One look at the unfinished runs of an experiment that wait in another account's
    queue on this computer, for a delete that asks about several targets
    (:func:`queued_readers`): the experiment's records are read at most once, and not
    at all while this account's queue answers every question."""

    def __init__(self, experiment_dir: Path | str) -> None:
        self._experiment_dir = Path(experiment_dir)
        self._found: list[dict] | None = None

    def readers_of(
        self,
        *,
        recording_id: str | None = None,
        run: tuple[str, str] | None = None,
    ) -> list[QueueEntry]:
        """Those of the runs that read a target, as :meth:`Queue.readers_of` counts an
        entry's ``inputs`` and pieces; every one of them with no target."""
        if self._found is None:
            self._found = _other_accounts_runs(self._experiment_dir)
        return [
            _other_accounts_run(raw)
            for raw in self._found
            if _reads(raw, recording_id, run)
        ]


def _other_accounts_run(raw: Mapping) -> OtherAccountsRun:
    entry = _entry(raw, 0)
    return OtherAccountsRun(
        **{
            field.name: getattr(entry, field.name)
            for field in dataclasses.fields(entry)
        }
    )


class Queue:
    """This computer's job queue, for this user: what waits and what runs, across
    experiments, and every change a person makes to it.

    Every method reads ``queue.json``; none writes it. **Every change is one request
    the scheduler answers**: the method writes the request, makes sure a scheduler
    runs, and waits up to ``queue_store.ANSWER_WAIT_S`` for the answer. So each of
    them can raise:

    - ``QueueRefusedError``, with the scheduler's own message, when it answered no;
    - ``QueueNotAnsweringError`` when it did not answer:
      ``The queue on this computer did not answer. See {log} for why.``;
    - ``CodeChangedError`` or ``CodeCopyError`` when no scheduler runs and none can be
      started from this process's code (``Detail was updated. Restart Detail to start
      new runs.``).

    :meth:`hello` and :meth:`bye` are the two that start no scheduler and wait for no
    answer.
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
            StoredFormatError, OSError: ``queue.json`` cannot be read
                (``queue_store.CANNOT_READ``).
        """
        queue = queue_store.read_queue() or {}
        entries = _entries_of(queue)
        paused = bool(queue.get("paused"))
        cut_off = _cut_off(entries)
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
            StoredFormatError, OSError: ``queue.json`` cannot be read
                (``queue_store.CANNOT_READ``).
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
            StoredFormatError, OSError: ``queue.json`` cannot be read
                (``queue_store.CANNOT_READ``).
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
        experiment_dir: Path | str | None,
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
            experiment_dir: The experiment, in any spelling of its folder. ``None`` for
                every experiment: the target is this computer's (a model of its
                catalog).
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
            StoredFormatError, OSError: ``queue.json`` cannot be read
                (``queue_store.CANNOT_READ``).
        """
        key = None
        if experiment_dir is not None:
            key = queue_store.experiment_key(experiment_dir)
        return [
            _entry(raw, place)
            for raw, place in self._listed()
            if key in (None, raw.get("experiment_dir"))
            and _reads(raw, recording_id, run)
            and not _run_has_ended(
                experiment_dir or str(raw.get("experiment_dir")), raw
            )
        ]

    # ---- changes: each is one request the scheduler answers ------------------
    def _ask(self, kind: str, body: Mapping | None = None) -> None:
        """Send one request and wait for the scheduler's answer: the one path every
        change of the queue takes (``queue_store.ask``, which also makes sure a
        scheduler runs, and which :meth:`cancel` reaches through
        ``queue_store.tell_cancel``).

        Raises:
            QueueRefusedError: the scheduler answered ``ok: false``; the message is
                its own, unchanged.
            QueueNotAnsweringError: no answer within ``queue_store.ANSWER_WAIT_S``.
            CodeChangedError, CodeCopyError: no scheduler runs, and none can be
                started from this process's code.
        """
        # The wait is read here, not bound as a default: a test shortens it.
        queue_store.ask(kind, body, timeout_s=queue_store.ANSWER_WAIT_S)

    def _ask_of_entry(self, kind: str, entry_id: str, **more: object) -> None:
        """:meth:`_ask`, for a request that names an entry. An entry the queue does
        not have is refused here, before any request."""
        self.entry(entry_id)
        self._ask(kind, {"entry_id": entry_id, **more})

    def pause(self) -> None:
        """Pause the queue: no new piece is given a GPU or a slot.

        Running pieces finish; nothing is stopped midway. A piece that was already
        given its GPU (``starting``) keeps it.

        Raises:
            QueueRefusedError: the scheduler refused the request.
            QueueNotAnsweringError: the scheduler did not answer.
            CodeChangedError, CodeCopyError: no scheduler runs, and none can be
                started from this process's code.
        """
        self._ask("pause_queue")

    def resume(self) -> None:
        """Resume the queue: the user's pause ends, and giving goes on, in order.

        Every run a restart cut off is released too, and those go to the front, in
        the order they had.

        Raises:
            QueueRefusedError: the scheduler refused the request.
            QueueNotAnsweringError: the scheduler did not answer.
            CodeChangedError, CodeCopyError: no scheduler runs, and none can be
                started from this process's code.
        """
        self._ask("resume_queue")

    def pause_entry(self, entry_id: str) -> None:
        """Pause one run: its waiting pieces are given nothing; its running pieces
        finish.

        Args:
            entry_id: The entry's id (``q3f9a1c``).

        Raises:
            QueueError: the queue does not have the entry: ``{entry} is not in the
                queue.`` No request is sent.
            QueueRefusedError: the scheduler refused the request.
            QueueNotAnsweringError: the scheduler did not answer.
            CodeChangedError, CodeCopyError: no scheduler runs, and none can be
                started from this process's code.
        """
        self._ask_of_entry("pause_entry", entry_id)

    def resume_entry(self, entry_id: str) -> None:
        """Resume one run: it takes its place again. One that a restart cut off goes
        to the front, and runs again.

        Args:
            entry_id: The entry's id.

        Raises:
            QueueError: the queue does not have the entry. No request is sent.
            QueueRefusedError: the scheduler refused the request.
            QueueNotAnsweringError: the scheduler did not answer.
            CodeChangedError, CodeCopyError: no scheduler runs, and none can be
                started from this process's code.
        """
        self._ask_of_entry("resume_entry", entry_id)

    def start_anyway(self, entry_id: str) -> None:
        """Let a run that waits for a GPU another program is using start on it.

        The entry's pieces may then take such a GPU, for the rest of this run. It is
        still one Detail piece per GPU, and a retry of the run does not keep it.
        **This method does not ask.** The caller shows the question first
        (:func:`start_anyway_question`, with :func:`start_anyway_figures`).

        Args:
            entry_id: The entry's id.

        Raises:
            QueueError: the queue does not have the entry. No request is sent.
            QueueRefusedError: no piece of the entry waits for a GPU that another
                program is using: ``{label} is not waiting for a GPU that another
                program is using.``
            QueueNotAnsweringError: the scheduler did not answer.
            CodeChangedError, CodeCopyError: no scheduler runs, and none can be
                started from this process's code.
        """
        self._ask_of_entry("start_anyway", entry_id)

    def move(
        self, entry_id: str, *, by: int | None = None, to: int | None = None
    ) -> None:
        """Move a run in the queue: change which entry gets the next free GPU.
        Running pieces are untouched.

        Args:
            entry_id: The entry's id.
            by: A number of places, negative towards the front. One past either end
                of the queue means first or last.
            to: A position, 1-based. One past the end of the queue means last.

        Raises:
            QueueError: both of ``by`` and ``to`` were given, or neither: ``Give a
                move either by or to, and only one of them.``; or the queue does not
                have the entry. No request is sent.
            QueueRefusedError: the scheduler refused the request.
            QueueNotAnsweringError: the scheduler did not answer.
            CodeChangedError, CodeCopyError: no scheduler runs, and none can be
                started from this process's code.
        """
        if (by is None) == (to is None):
            raise QueueError("Give a move either by or to, and only one of them.")
        place = {"by": by} if to is None else {"to": to}
        self._ask_of_entry("move", entry_id, **place)

    def remove(self, entry_id: str) -> None:
        """Take a run that has not started out of the queue, and undo what its launch
        wrote.

        **The scheduler first, the disk second**, so that nothing can start between
        the two. The scheduler drops the entry only when none of its pieces ever left
        ``waiting``; a refusal changes nothing on disk. Then, by what the entry's
        launch kept (``record_before`` in ``queue.json``):

        - *the launch created the run's record*: the record is deleted. Nothing else
          of the run is on disk.
        - *the entry was made by a retry or a resume* of a run that already holds
          results: nothing is deleted. The record is put back as it was before that
          retry or resume (its status; for a retry, each reset recording's entry; for
          a resumed training, the status of its ``job.json``), and so is the run's
          libraries reference, or the reference is deleted when the run had none. The
          run's outputs are never touched.

        The entry's experiment is opened for this (``Experiment.open``), before the
        request is sent, and let go of afterwards when this process did not have it
        before. A process that stops between the scheduler's answer and the record
        work leaves a ``pending`` record with no entry, which the next reconcile of
        its experiment fails as ``not in the queue``.

        **It can take longer than** ``queue_store.ANSWER_WAIT_S``: a scheduler that
        stands still while it writes is waited for, so that what this says of the
        entry is true. Not for the app's own thread.

        Args:
            entry_id: The entry's id.

        Raises:
            QueueError: the queue does not have the entry. No request is sent.
            QueueRefusedError: the entry has started, a run a restart cut off
                included: ``{label} has started, so it cannot be removed. Cancel it
                instead.``; or a recording of it was cancelled while it waited:
                ``{label} has a cancelled recording, so it cannot be removed. Cancel
                the run instead.`` Nothing is changed.
            QueueNotAnsweringError: the scheduler did not answer. Nothing is changed,
                in the queue or on disk, and the request is taken back.
            ExperimentInUseError: another computer has the entry's experiment. No
                request is sent.
            CodeChangedError, CodeCopyError: no scheduler runs, and none can be
                started from this process's code.
            StoredFormatError, OSError: ``queue.json`` cannot be read
                (``queue_store.CANNOT_READ``).
        """
        raw = self._raw(entry_id)
        if raw is None:
            raise QueueError(f"{entry_id} is not in the queue.")
        steps = _mappings(raw.get("steps"))
        with self._experiment_of(raw) as experiment:
            # Taken back when it is not answered: applied later, the entry would go
            # with nobody left to undo what its launch wrote.
            queue_store.ask_or_take_back(
                "remove", {"entry_id": entry_id}, timeout_s=queue_store.ANSWER_WAIT_S
            )
            for step in steps:
                _undo_launch(experiment, step, raw.get("record_before"))

    def set_cpu_slots(self, n: int) -> None:
        """Change the queue's one setting: how many runs that need no GPU may run at
        once. It holds from the next hand-out on.

        Args:
            n: The number of slots, 1 to 64 (``configs.queue.QueueSettings``).

        Raises:
            ValueError: ``n`` is outside the setting's range (pydantic's
                ``ValidationError``, from the settings model). No request is sent.
            QueueRefusedError: the scheduler refused the request.
            QueueNotAnsweringError: the scheduler did not answer.
            CodeChangedError, CodeCopyError: no scheduler runs, and none can be
                started from this process's code.
        """
        settings = QueueSettings(cpu_slots=n)
        self._ask("set", {"cpu_slots": settings.cpu_slots})

    # ---- what a surface asks of the queue beside its entries ----------------
    def gpu_holder(self, gpu_index: int) -> QueueEntry | None:
        """Which run of the queue is on a GPU.

        Args:
            gpu_index: The GPU's number, as ``nvidia-smi`` shows it.

        Returns:
            The entry that has a ``starting`` or ``running`` piece on that GPU, or
            ``None`` when no run of the queue is on it.

        Raises:
            StoredFormatError, OSError: ``queue.json`` cannot be read
                (``queue_store.CANNOT_READ``).
        """
        for entry in self.state().entries:
            for step in entry.steps:
                for piece in step.pieces:
                    if piece.state in _AT_WORK and gpu_index in piece.gpus:
                        return entry
        return None

    def restart_notice(self, *, for_command: bool = False) -> str | None:
        """The sentence about runs a restart cut off, while one waits to be resumed.

        It reads ``queue.json`` alone, once, and sends nothing. A user's own pause is
        not announced.

        Args:
            for_command: The command line's sentence, which names ``detail queue
                resume``, in place of the app's.

        Returns:
            ``1 run was cut off by a restart. Resume it to run it again.``, or
            ``{c} runs were cut off by a restart. Resume them to run them again.``;
            with ``for_command``, ``1 run was cut off by a restart. Run "detail queue
            resume" to run it again.``, or ``{c} runs were cut off by a restart. Run
            "detail queue resume" to run them again.`` ``None`` when no entry is
            paused by a restart, and when that cannot be told: there is no queue
            file, it cannot be read, or the queue folder cannot be named.
        """
        queue = _queue_for_a_notice()
        count = 0 if queue is None else len(_cut_off(_entries_of(queue)))
        if count == 0:
            return None
        them = "it" if count == 1 else "them"
        if for_command:
            way = f'Run "detail queue resume" to run {them} again.'
        else:
            way = f"Resume {them} to run {them} again."
        return f"{_cut_off_text(count)} {way}"

    def rebuilt_notice(self) -> str | None:
        """The *Queue put back* sentence, while ``queue.json``'s ``rebuilt_at`` is
        set: a scheduler could not read the queue's file and started from its earlier
        copy, or from nothing. It reads ``queue.json`` alone, once.

        Returns:
            ``The queue's file could not be read and was put back as it was at
            {time}. A run added after that is not in the queue: add it again.``,
            ``{time}`` being ``rebuilt_at`` worded as the experiment lock's ``{since}``
            is. When there was no earlier file to start from
            (``rebuilt_from_nothing``): ``The queue's file could not be
            read, and no earlier copy of it was found. Runs that were waiting are not
            in the queue: add them again.`` ``None`` while ``rebuilt_at`` is not set,
            and when that cannot be told (as for :meth:`restart_notice`).
        """
        queue = _queue_for_a_notice()
        rebuilt_at = None if queue is None else _text(queue.get("rebuilt_at"))
        if rebuilt_at is None:
            return None
        if queue.get("rebuilt_from_nothing"):
            return _NO_EARLIER_COPY_TEXT
        return (
            "The queue's file could not be read and was put back as it was at "
            f"{_since(rebuilt_at)}. A run added after that is not in the queue: add "
            "it again."
        )

    def hello(self, kind: str) -> None:
        """Tell the queue that this process runs interactive tools, so that the GPU
        memory of a model it loads is not counted as another program's.

        Writes the ``hello`` request for this process (its pid, when it started, and
        ``kind``). It never starts a scheduler and never waits for an answer: with no
        scheduler running, the request waits in the folder for the next one.

        Args:
            kind: ``"app"`` or ``"command"``.

        Raises:
            ValueError: ``kind`` is neither.
            ComputerIdError, OSError: the queue folder cannot be named or written.
        """
        global _said_hello_as
        if kind not in HELLO_KINDS:
            raise ValueError(
                f"{kind!r} is not a kind of process that says hello; give one of "
                f"{', '.join(HELLO_KINDS)}"
            )
        queue_store.send_request("hello", _this_process(kind))
        _said_hello_as = kind

    def bye(self) -> None:
        """Tell the queue that this process has stopped running interactive tools:
        the ``bye`` request for this process. Like :meth:`hello`, it starts no
        scheduler and waits for no answer.

        Raises:
            ComputerIdError, OSError: the queue folder cannot be named or written.
        """
        global _said_hello_as
        queue_store.send_request("bye", _this_process(_said_hello_as))
        _said_hello_as = None

    def cancel(self, entry_id: str, *, recording_id: str | None = None) -> None:
        """Cancel an entry, or one recording of a processing run's entry.

        The queue is told first, so nothing more of it is started; then the run's
        record is ended in the entry's experiment. For the whole entry that is the
        cancel of its kind (``Experiment.cancel_run``, ``cancel_analysis``,
        ``cancel_model``, ``cancel_dataset``, ``cancel_export``, ``cancel_distill``),
        which is also the way out of an entry a restart cut off. For one recording: a
        waiting one is cancelled in the queue, and one that runs is stopped
        (``Recording.cancel_run``); the entry stays for its other recordings. One
        that a restart cut off is ended in the queue too, so that no resume runs it,
        and its records end ``cancelled`` with ``cut off by a restart, then
        cancelled``. One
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
            CodeChangedError, CodeCopyError, OSError: for one recording, the queue
                could not be told: no scheduler runs and none can be started from
                this process's code, or the queue's folder cannot be written. Nothing
                but the queue keeps one recording of a run that goes on from
                starting, so nothing was cancelled. A cancel of the whole entry is
                not stopped by this.
            StoredFormatError, OSError: ``queue.json`` cannot be read
                (``queue_store.CANNOT_READ``).
        """
        raw = self._raw(entry_id)
        if raw is None:
            return
        steps = _mappings(raw.get("steps"))
        step = steps[0] if steps else {}
        with contextlib.ExitStack() as held:
            try:
                experiment = held.enter_context(self._experiment_of(raw))
            except (OSError, ValueError, experiment_lock.ExperimentInUseError):
                # Its records cannot be written from here. The queue is still told,
                # so nothing more of the entry is started on this computer. An error
                # of the telling (for one recording it can raise) must not take the
                # place of the first: the caller is told why nothing was cancelled.
                with contextlib.suppress(
                    OSError,
                    QueueError,
                    CodeChangedError,
                    CodeCopyError,
                    experiment_lock.ComputerIdError,
                ):
                    queue_store.tell_cancel(entry_id, recording_id=recording_id)
                raise
            if recording_id is None:
                self._cancel_whole(experiment, entry_id, step)
            else:
                self._cancel_recording(experiment, entry_id, raw, step, recording_id)

    @contextlib.contextmanager
    def _experiment_of(self, raw: Mapping) -> Iterator["Experiment"]:
        """The entry's experiment, opened for the work on its records, and let go of
        afterwards when this process did not have it before: a process that acts on
        another experiment's entry goes on holding only what it held.

        Not when something else in this process asked for that experiment while the
        work ran (the app's user opened it): it is theirs then, and is kept
        (``experiment_lock.release_unless_asked_again``)."""
        # The API's top module imports this one.
        from detail.api.experiment import Experiment

        experiment_dir = Path(str(raw.get("experiment_dir")))
        had_it = experiment_lock.held_here(experiment_dir)
        experiment = Experiment.open(experiment_dir)
        try:
            yield experiment
        finally:
            if not had_it:
                experiment_lock.release_unless_asked_again(experiment_dir)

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
        if recording_id in queue_store.cut_off_pieces(raw):
            # A restart cut it off: its worker is gone, and so is the coordinator
            # that would have copied how it ended into the run's record.
            experiment._end_cut_off_recording_cancelled(run_id, recording_id)
        elif told.get("status") in ACTIVE_STATUSES and told.get("run_id"):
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


def _undo_launch(experiment: "Experiment", step: Mapping, before: object) -> None:
    """Undo what the launch of a removed entry wrote in its experiment
    (``DESIGN_PLAN.md`` §6 *Managing the queue*, what Remove from queue undoes).

    ``before`` is the entry's ``record_before``. Null: the launch created the record
    of the step's run, and the record is deleted (:data:`_RECORD_DELETES`). An
    object: the launch queued an existing run again, and the record and its libraries
    reference are put back from it (:data:`_RECORD_PUT_BACKS`); nothing is deleted.
    Anything else cannot be read as either, so nothing is done: the record stays
    ``pending``, and reconcile fails it as ``not in the queue``.
    """
    step_kind, run_id = step.get("kind"), _text(step.get("run_id"))
    if run_id is None:
        return
    if before is None:
        delete = _RECORD_DELETES.get(step_kind)
        if delete is not None:
            delete(experiment.dir, run_id)
    elif isinstance(before, Mapping):
        put_back = _RECORD_PUT_BACKS.get(step_kind)
        if put_back is not None:
            getattr(experiment, put_back)(run_id, before)


def _this_process(kind: str | None) -> dict:
    """What a ``hello`` and a ``bye`` say of this process: its pid, when it started,
    and its kind."""
    pid = os.getpid()
    return {"pid": pid, "create_time": processes.process_start(pid), "kind": kind}


# --------------------------------------------------------------------------- #
# three sentences, each made here and nowhere else
# --------------------------------------------------------------------------- #
def gpu_memory_text(gpu_index: int, holder: QueueEntry | None) -> str:
    """What an interactive tool says when it runs out of memory on a GPU
    (``DESIGN_PLAN.md`` §6 *Interactive tools, and running out of GPU memory*).

    Args:
        gpu_index: The GPU's number, as ``nvidia-smi`` shows it.
        holder: The run of the queue that is on that GPU (:meth:`Queue.gpu_holder`),
            or ``None`` when none is: the memory is another program's.

    Returns:
        ``GPU {n} ran out of memory. It is also being used by {module} {run_id} in
        {experiment}. Pause the queue, or choose another GPU. The GPU is free once the
        running work finishes.``, ``{module}`` being the module of the entry's active
        step, ``{run_id}`` its run and ``{experiment}`` its experiment's name. The last
        sentence is there because a pause stops nothing midway. With no ``holder`` the
        second and the last sentence are left out.
    """
    text = f"GPU {gpu_index} ran out of memory."
    after = ""
    if holder is not None:
        steps = [step for step in holder.steps if step.state != "done"]
        step = steps[0] if steps else (holder.steps[0] if holder.steps else None)
        module = holder.label if step is None else step.module_id
        text += (
            f" It is also being used by {module} {holder.run_id} in "
            f"{holder.experiment_name}."
        )
        after = " The GPU is free once the running work finishes."
    return f"{text} Pause the queue, or choose another GPU.{after}"


def gpu_memory_holder(gpu_index: int) -> QueueEntry | None:
    """The run of the queue that is on the GPU an interactive tool ran out of memory
    on: what both surfaces hand :func:`gpu_memory_text` for a
    :class:`~detail.core.errors.GpuMemoryError` (its ``gpu_index``).

    **A queue that cannot be read costs the message its second sentence, never the
    message.** The tool has already failed, and that is what its user has to be told:
    a queue file that cannot be read, or a queue folder that cannot be named, is
    answered like a GPU no run of the queue is on.

    Args:
        gpu_index: The GPU's number, as ``nvidia-smi`` shows it.

    Returns:
        :meth:`Queue.gpu_holder` of this computer's queue, or ``None`` when the queue
        cannot be read.
    """
    try:
        return Queue.local().gpu_holder(gpu_index)
    except (OSError, StoredFormatError, experiment_lock.ComputerIdError):
        return None


def start_anyway_question(
    label: str, gpu_index: int, used_gb: float, total_gb: float
) -> str:
    """The question a surface asks before Start anyway (``DESIGN_PLAN.md`` §6
    *Managing the queue*). :func:`start_anyway_figures` gives the three figures.

    Args:
        label: The entry's label (``QueueEntry.label``).
        gpu_index: The GPU of the entry's waiting text.
        used_gb: That GPU's memory in use, in GB (``memory_used_gb``).
        total_gb: That GPU's memory, in GB (``memory_gb``).

    Returns:
        ``GPU {n} is being used by another program ({used} of {total} GB in use).
        Starting {label} there may make it, or the other program, run out of memory.
        Start anyway?``, the two figures with one decimal (``11.2 of 48.0 GB``).
    """
    return (
        f"GPU {gpu_index} is being used by another program ({used_gb:.1f} of "
        f"{total_gb:.1f} GB in use). Starting {label} there may make it, or the "
        "other program, run out of memory. Start anyway?"
    )


def _may_use(step: Mapping, gpu: Mapping) -> bool:
    """Whether a step may use a GPU of ``queue.json``'s ``gpus``, by the step's
    ``allowed_gpus``: ``"any"``, ``["mps"]`` or GPU numbers, as the scheduler reads
    them."""
    allowed = step.get("allowed_gpus")
    if allowed == "any":
        return True
    if allowed == ["mps"]:
        return gpu.get("uuid") == "mps"
    return isinstance(allowed, list) and gpu.get("index") in allowed


def start_anyway_figures(entry_id: str) -> tuple[int, float, float] | None:
    """The three figures of the Start anyway question for an entry, so that no
    surface works them out, or reads the GPU's number out of the waiting text.

    Read from ``queue.json`` by the rule the scheduler made the entry's waiting text
    with: the lowest-numbered GPU the entry's step may use whose ``use`` is
    ``other``, and that GPU's ``memory_used_gb`` and ``memory_gb``.

    Args:
        entry_id: The entry's id.

    Returns:
        ``(gpu_index, used_gb, total_gb)``, for :func:`start_anyway_question`.
        ``None`` when Start anyway does not apply: the entry does not wait for a GPU
        that another program is using (its ``waiting_for`` code is not
        ``gpu_other``), or ``queue.json`` lists no such GPU with both figures.

    Raises:
        QueueError: the queue does not have the entry.
        StoredFormatError, OSError: ``queue.json`` cannot be read
            (``queue_store.CANNOT_READ``).
    """
    queue = queue_store.read_queue() or {}
    for raw in _mappings(queue.get("entries")):
        if raw.get("id") == entry_id:
            break
    else:
        Queue.local().entry(entry_id)  # QueueError, unless it waits in an add
        return None
    waiting_for = raw.get("waiting_for")
    if not isinstance(waiting_for, Mapping) or waiting_for.get("code") != "gpu_other":
        return None
    found = sorted(
        (gpu["index"], gpu.get("memory_used_gb"), gpu.get("memory_gb"))
        for gpu in _mappings(queue.get("gpus"))
        if _whole(gpu.get("index"))
        and gpu.get("use") == "other"
        and any(_may_use(step, gpu) for step in _mappings(raw.get("steps")))
    )
    if not found:
        return None
    index, used, total = found[0]
    if not all(isinstance(each, (int, float)) for each in (used, total)):
        return None
    return index, float(used), float(total)


def remove_question(entry_id: str) -> str:
    """The question the app asks before Remove from queue (``DESIGN_PLAN.md`` §15).

    It has two texts, by what the entry's launch kept in ``queue.json``
    (``record_before``), as :meth:`Queue.remove` reads it.

    Args:
        entry_id: The entry's id.

    Returns:
        For a run whose record the launch created: ``Remove {label} from the queue?
        Nothing has run; its settings are not kept.`` For a retry or a resume:
        ``Remove {label} from the queue? Nothing of this retry has run; the run stays
        as it was.``

    Raises:
        QueueError: the queue does not have the entry.
        StoredFormatError, OSError: ``queue.json`` cannot be read
            (``queue_store.CANNOT_READ``).
    """
    raw = Queue.local()._raw(entry_id)
    if raw is None:
        raise QueueError(f"{entry_id} is not in the queue.")
    label = _text(raw.get("label")) or ""
    if raw.get("record_before") is None:
        return (
            f"Remove {label} from the queue? Nothing has run; its settings are not "
            "kept."
        )
    return (
        f"Remove {label} from the queue? Nothing of this retry has run; the run "
        "stays as it was."
    )


def listed_runs() -> dict[tuple[str, str, str], QueueEntry]:
    """Every run ``queue.json`` lists, for a listing that asks about many runs at
    once (``api/active.py::list_active``): **one read of the file**, whatever the
    number of runs.

    Returns:
        Each entry by ``(experiment, kind, run_id)`` of each of its steps, as
        :meth:`Queue.find` matches a run: the experiment as
        ``queue_store.experiment_key`` spells it, and the run's kind in
        ``api/active.py::RUN_KINDS`` (:data:`STEP_KINDS`). A run whose ``add`` no
        scheduler has answered yet has no place in the queue and is not in it.

    Raises:
        StoredFormatError, OSError: ``queue.json`` cannot be read
            (``queue_store.CANNOT_READ``).
        ComputerIdError: the queue folder cannot be named.
    """
    kinds = {step_kind: kind for kind, step_kind in STEP_KINDS.items()}
    queue = queue_store.read_queue() or {}
    found: dict[tuple[str, str, str], QueueEntry] = {}
    for place, raw in enumerate(_mappings(queue.get("entries")), 1):
        entry = None
        for step in _mappings(raw.get("steps")):
            kind, run_id = kinds.get(step.get("kind")), _text(step.get("run_id"))
            if kind is None or run_id is None:
                continue
            entry = entry or _entry(raw, place)
            found.setdefault((str(raw.get("experiment_dir")), kind, run_id), entry)
    return found


def queued_readers(
    experiment_dir: Path | str,
    *,
    recording_id: str | None = None,
    run: tuple[str, str] | None = None,
    but: str | None = None,
    others: OtherAccountsRuns | None = None,
) -> list[QueueEntry]:
    """What waits and reads a target, as a delete asks it: :meth:`Queue.readers_of` on
    this computer's queue, and, when that gives none, the experiment's unfinished runs
    that wait in another account's queue on this computer (``DESIGN_PLAN.md`` §6 *Two
    accounts on one computer*).

    **The other accounts' runs are looked at only when this account's queue would let
    the delete go ahead.** That look reads the experiment's run records, and one small
    file for each that has not ended. A delete that asks about several targets passes
    one ``others`` to every call, so that it looks once.

    Args:
        experiment_dir, recording_id, run: :meth:`Queue.readers_of`'s.
        but: A run id whose own entry is left out: a run that itself still waits is
            refused by its delete's own check, in that check's words.
        others: The look at the other accounts' runs to use, and to share with the
            delete's other calls. ``None`` makes one for this call.

    Returns:
        The entries; those of another account's queue are :class:`OtherAccountsRun`.
        None on a computer whose queue folder cannot be named (it has no readable
        id): every launch needs that id, so nothing is queued there.

    Raises:
        StoredFormatError, OSError: ``queue.json`` cannot be read
            (``queue_store.CANNOT_READ``).
    """
    try:
        readers = Queue.local().readers_of(
            experiment_dir, recording_id=recording_id, run=run
        )
    except experiment_lock.ComputerIdError:
        return []
    if not _but(readers, but):
        if others is None:
            others = OtherAccountsRuns(experiment_dir)
        readers = others.readers_of(recording_id=recording_id, run=run)
    return _but(readers, but)


def readers_of_a_catalog_model(model_id: str) -> list[QueueEntry]:
    """What this account's queue holds that will use a model of this computer's catalog,
    in any experiment: what the catalog's delete asks (``DESIGN_PLAN.md`` §6 *What
    waits is protected from deletion*). Another account's runs are not looked for:
    they are found through their experiment, and the catalog knows of none.

    Raises:
        StoredFormatError: ``queue.json`` cannot be read.
    """
    try:
        return Queue.local().readers_of(None, run=("model", model_id))
    except experiment_lock.ComputerIdError:
        return []  # no queue folder can be named here, so nothing is queued


def _but(readers: Sequence[QueueEntry], run_id: str | None) -> list[QueueEntry]:
    return [entry for entry in readers if run_id is None or entry.run_id != run_id]


def own_readers(experiment_dir: Path | str, kind: str, run_id: str) -> list[QueueEntry]:
    """What a delete of a run that has not ended is refused by, for the run itself:
    its own entry in this computer's queue, or the run when it waits in another
    account's queue on this computer (an :class:`OtherAccountsRun`). Empty when
    neither lists it.

    Asked only of a run whose record still says ``pending`` or ``running``: a run
    that has ended reads nothing more, and its reference still names the queue it
    ran in.

    Args:
        experiment_dir, kind, run_id: :meth:`Queue.find`'s.

    Raises:
        ValueError: ``kind`` is no kind of run the queue lists.
        StoredFormatError, OSError: ``queue.json`` cannot be read
            (``queue_store.CANNOT_READ``).
    """
    try:
        entry = Queue.local().find(experiment_dir, kind, run_id)
    except experiment_lock.ComputerIdError:
        return []  # no queue folder can be named here, so nothing is queued
    if entry is not None:
        return [entry]
    step_kind = STEP_KINDS[kind]
    record = _read_record(Path(experiment_dir), step_kind, run_id)
    if record is None:
        return []
    raw = _other_accounts_raw(Path(experiment_dir), step_kind, record)
    return [] if raw is None else [_other_accounts_run(raw)]


def refuse_if_read(target: str, readers: Sequence[QueueEntry]) -> None:
    """Refuse a delete of something queued work reads (``DESIGN_PLAN.md`` §6 *What
    waits is protected from deletion*).

    Args:
        target: What would be deleted, as the message names it: ``detection run
            det_04``, ``model model_002``.
        readers: The unfinished entries that read it. With none, nothing is raised.

    Raises:
        ValueError: ``readers`` is not empty. The message names the first, and says
            which queue it waits in: this account's, or another account's on this
            computer (:class:`OtherAccountsRun`), which only a cancel of the run ends.
    """
    if not readers:
        return
    entry = readers[0]
    what = f"{entry.label} {entry.run_id}" if entry.run_id else entry.label
    if isinstance(entry, OtherAccountsRun):
        raise ValueError(
            f"{target} is used by {what} {IN_ANOTHER_QUEUE} ({entry.label}). "
            "Cancel that run, or let it finish, first."
        )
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
        except queue_store.CANNOT_READ:
            continue  # gone, damaged or refused: a second cancel changes nothing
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
    own, :data:`WAITS_IN_ANOTHER_QUEUE`: this account cannot read why it waits there,
    nor whether it is still wanted, nor whether that queue is still there. It is said
    while the run's record says
    ``pending``, which is what waiting is; once the record says ``running`` the run
    has started.
    """
    try:
        entry = Queue.local().find(experiment_dir, kind, run_id)
    except (*queue_store.CANNOT_READ, experiment_lock.ComputerIdError):
        return None
    if entry is None:
        return _waits_in_another_accounts_queue(experiment_dir, kind, run_id)
    if entry.waiting_for is None or entry.state == "running":
        return None
    return entry.waiting_for[1]


def _waits_in_another_accounts_queue(
    experiment_dir: Path | str, kind: str, run_id: str
) -> str | None:
    """:data:`WAITS_IN_ANOTHER_QUEUE` for a run this account's queue does not list,
    whose record says ``pending`` and whose reference names another account's queue."""
    folder = run_folder(experiment_dir, kind, run_id)
    status = _record_status(Path(experiment_dir), STEP_KINDS[kind], run_id)
    if folder is None or status != "pending" or not local.another_accounts(folder):
        return None
    return WAITS_IN_ANOTHER_QUEUE
