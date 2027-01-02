"""The job queue's scheduler (``DESIGN_PLAN.md`` §6 *The job queue*): what it does with
requests, GPUs, processes, a restart, a damaged file and a second scheduler.

**Two kinds of test.** The rules are driven in this process: a ``Scheduler`` object, its
``start``, ``tick`` and ``stop`` called here, requests sent through the store as any
process sends them, the computer's GPUs given through ``DETAIL_GPU_STATE_FILE``, and a
stand-in for the one call that starts a process (``tests/queue_stand_in.py::Starts``: a
sleeping Python with the run directory on its command line). No test sleeps for a rule.
The tests at the end start real scheduler processes, through the store, and a real
worker.

**The classes these keep out**, each invisible at the line that causes it:

- *A request lost or applied twice.* A request file is deleted only after the write of
  ``queue.json`` that records it, and one whose id already has an answer is skipped.
- *A process nothing knows about.* A piece is ``starting`` in the file before its
  process exists, and a ``starting`` piece with no pid is looked for, not started again.
- *A scheduler that does a newer Detail's work wrongly.* An entry that holds a value it
  does not know is kept as it is and never acted on; a rewrite keeps every key.
- *Two writers of one queue.* Before every write the file must still name this
  scheduler.
- *Work interrupted twice.* After a restart what was cut off waits for a person, and
  what had not started goes on.
- *A GPU or a recording counted free from a list that names only part of what has
  it.* The scheduler counted the GPUs of the starting and running pieces of the
  entries it acts on, and nothing else. A worker whose entry was cancelled, or that
  had just reported ``finished``, was still on its GPU, and its memory was Detail's
  own in the reading, so the next piece got that GPU at once. A newer Detail's entry,
  which an older scheduler does not act on, was not counted at all. A GPU stays taken
  until the process that was on it is gone, and every entry's pieces count, whatever
  they hold. A piece of an entry the scheduler does not act on counts only while its
  process can still be there: nothing ever ends such a piece in the file, so counted
  for good it would keep the scheduler's own work waiting without end.
- *A rule skipped for an entry the scheduler does not act on, where what the rule
  reads can be read all the same.* Remove was allowed for such an entry whatever had
  started, and an exit that left one made the next scheduler judge its lost
  processes as ones it had seen die.
- *A thread that ends on an error and leaves its flag set.* The GPU reader caught
  one kind of error. Any other ended it with "a read is running" still set, and the
  scheduler had no reading of its GPUs for the rest of its life. The line it writes
  to the log is inside the same boundary: a log that cannot be written ended it too.
- *A file judged by a read the system refused.* An ``OSError`` says that the file could
  not be read this time, not that anything is wrong with it: on Windows a program that
  has it open refuses a read for as long as it does. A request met that way was deleted,
  so an ``add`` or a ``finished`` was lost; an environment file was deleted as one no
  ``add`` names; and a starting scheduler set a whole queue aside for a copy up to a
  minute old. Such a read is tried again, for a bounded time, and nothing that rests on
  what the file says is decided meanwhile: a later request of the same sender waits
  behind it, no answer is dropped, and no environment file is deleted.
- *A pid's start taken from whatever process has the pid now.* What keeps a GPU for
  a process is the pid with its start. Noted afresh at every tick, with no question
  of whose the pid is, a worker that ended and whose pid the system gave to another
  program was noted under that program's start, and its GPU stayed taken for as
  long as that program ran. Only a process the scheduler believes is the piece's
  own is noted, and a start that was noted is never replaced by another.

- *A reason that leaves with the only thing that held it.* An entry whose first
  process could not be started leaves the queue in the tick that tried, and the
  reason was on its pieces: it went with them, and the run's record waited with
  nothing to say why. The reason is kept in ``not_started``, a row for each run.
- *A run that ended, told from one that never was by a file its process had not
  written yet.* A worker or a coordinator writes its pid once it holds its
  experiment. One that ended before that left a record that says ``pending`` with
  no pid, which is what a run that was never added looks like, and it was failed
  as ``not in the queue``. The scheduler started the process and saw it end: it
  keeps the reason in ``not_started``, as for a process it could not start.
- *A run started with another launch's environment.* With no saved environment for
  its entry, a process was started with the scheduler's own, which is that of
  whatever launch started the scheduler. It is not started at all now.

- *A request answered ``ok`` for a state its handler has no branch for.* A cancel of
  one recording ended a piece that waited and marked one that was starting. A piece a
  restart had cut off was neither: the answer was ``ok``, the piece stayed ``cut_off``,
  and the next resume ran the recording that had been cancelled. Its process is gone,
  so it ends like one that waits.

- *A request that waits for the clock.* With a tick every half second alone, every
  launch waited up to that long for the scheduler to look, and nothing was wrong at
  any line. Between two ticks the scheduler lists its requests folder, and a request
  that arrived starts a tick at once. The tests of that run the whole loop with a tick
  of thirty seconds, so an answer that comes in time cannot have come from a tick. The
  other half is a look that says "arrived" when nothing did: the loop would tick at
  every look. So a request the last tick left in the folder does not count.

- *A process that nothing starts again, ended by an error that passes.* Nothing that
  waits in the queue starts a scheduler: a request does, and Detail being opened. A
  write of ``queue.json`` the system refused once (a full disk) left ``tick`` as an
  ``OSError`` and ended the process, and every run that waited said ``waiting for a
  GPU`` until Detail was next opened. The tick stops at such a write and the next one
  writes again; no request is deleted and nothing is started meanwhile, an exit whose
  write fails is no exit, and the tick's listing of the requests folder is held to
  the same rule.
- *A wait made for a caller that asks once, inside a loop that asks again by itself.*
  ``experiment_lock.hold`` reads a lock file that is empty, or renamed for a
  take-over, again for five seconds before it refuses the experiment. The scheduler
  asked at every tick: five seconds a tick for each such experiment, and no request
  of anyone was answered meanwhile. The tick's hold does not wait
  (``hold(wait=False)``); the next tick is the second look.
- *A file put back from an earlier copy, believed over what has happened since.* A
  queue file that cannot be read is put back from a copy up to a minute old, which
  says ``waiting`` of a job that was started since. The scheduler started it a second
  time, in the run folder its first worker was still writing. After a rebuild, and
  only then, a waiting piece is looked for as a ``starting`` piece with no pid is: a
  live worker or coordinator is taken, and a job that has ended since ends with what
  its ``job.json`` says.
- *A file taken for abandoned by its age alone, while its writer is alive and slow.*
  A starting scheduler deletes an environment file that no entry and no waiting
  ``add`` names once it is five seconds old: a killed launch left it. A launch wrote
  its libraries reference between that file and its ``add``, which can take longer,
  and a scheduler that started meanwhile deleted the file under it. The environment
  file is the last thing a launch writes before its request.

Every wait on another process has a hang detector, and every process started here is
stopped and reaped by the test that started it.
"""

from __future__ import annotations

import calendar
import io
import errno
import itertools
import json
import ntpath
import os
import posixpath
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil
import pytest
import yaml

from detail.core import atomic
from detail.core import child_python
from detail.core import gpu_state
from detail.core import gpus as core_gpus
from detail.core import processes
from detail.core.errors import GrantIdentityError
from detail.core.errors import QueueNotAnsweringError
from detail.core.errors import QueueRefusedError
from detail.core.dataclasses import ComputeTarget
from detail.core.gpus import GrantedGpu
from detail.executor import local
from detail.executor import rundir
from detail.executor import scheduler
from detail.executor.queue_link import QueueLink
from detail.storage import code_copies
from detail.storage import experiment_lock
from detail.storage import queue_store
from detail.storage import runs as runs_store
from detail.storage.code_copies import CodeCopy
from tests import code_stand_in
from tests import gpu_readings
from tests import lock_stand_in
from tests import queue_files
from tests import queue_stand_in
from tests.file_handles import link_folder
from tests.file_handles import read_refused
from tests.module_clock import patch_module_time

GIB = gpu_readings.GIB
_OLDER = (
    "The queue on this computer is run by an older Detail that is still finishing its "
    "work, and it cannot do this. Try again when that work is done."
)
_STOPPED = "the process stopped without reporting (it may have been killed)"
_COPY_MISSING = "This run's copy of Detail's code is missing ({key}), so it was not started. Start the run again."
_ENV_MISSING = "this run's saved environment is missing. Start the run again."
_NOT_STARTED = "the process could not be started: [Errno 2] No such file or directory"
_NO_RUN_DIR = "the entry names no run directory"


# --------------------------------------------------------------------------- #
# what the tests are built from
# --------------------------------------------------------------------------- #
def _free_pid() -> int:
    """A pid no process has."""
    pid = 4_000_000
    while psutil.pid_exists(pid):
        pid -= 7
    return pid


def _queue_path() -> Path:
    return queue_store.queue_dir() / "queue.json"


def _read() -> dict:
    return queue_store.read_queue()


def _request_files() -> list[Path]:
    return queue_store.request_paths()


def _write_queue(entries=(), *, clean_exit: bool = True, **top) -> None:
    """A ``queue.json`` as an earlier scheduler left it: one that exited cleanly, or
    one that was killed (no ``exited_at``)."""
    last = {
        "pid": _free_pid(),
        "create_time": 1.0,
        "started_at": "2026-12-15T09:42:03Z",
        "code": "v1.3.0",
        "code_key": "0" * 16,
    }
    if clean_exit:
        last["exited_at"] = "2026-12-15T10:00:00Z"
    for entry in entries:
        entry.setdefault("paused", False)
        entry.setdefault("paused_reason", None)
        for piece in _pieces(entry):
            piece.setdefault("gpus", [])
            for name in _PIECE_MEMBERS:
                piece.setdefault(name, None)
    body = {"schema_version": 1, "scheduler": last, "entries": list(entries), **top}
    _queue_path().write_text(json.dumps(body), encoding="utf-8")


def _pieces(entry: dict) -> list[dict]:
    return entry["steps"][0]["pieces"]


#: What the scheduler writes on a piece beside what the sender wrote, null until set.
_PIECE_MEMBERS = (
    "pid",
    "coordinator_pid",
    "stage_run_id",
    "run_dir",
    "status",
    "reason",
    "granted_at",
    "started_at",
    "ended_at",
)


def _set_piece(entry: dict, key: str | None = None, **members) -> dict:
    """Set members of one piece (the first when ``key`` is not given) and return the
    entry: for an entry written into ``queue.json`` by hand."""
    piece = next(p for p in _pieces(entry) if key is None or p["key"] == key)
    piece.update(members)
    return entry


class _Ended(list):
    """Each piece the scheduler ended: ``(key, status, reason)``. An ended job leaves
    the queue in the same tick, so its piece is never in the file."""


@pytest.fixture
def ended(monkeypatch) -> _Ended:
    seen = _Ended()
    real = scheduler.Scheduler._end_piece

    def end_piece(piece, status, reason):
        seen.append((piece.get("key"), status, reason))
        real(piece, status, reason)

    monkeypatch.setattr(scheduler.Scheduler, "_end_piece", staticmethod(end_piece))
    return seen


@pytest.fixture
def make(monkeypatch, tmp_path):
    """Start a ``Scheduler`` in this process for the test's queue folder. Its starts
    are stand-ins (``.starts``), its log lines are kept (``.lines``), and it never
    exits for being idle unless the test says so."""
    monkeypatch.setenv(scheduler.IDLE_EXIT_ENV, "3600")
    starts = queue_stand_in.Starts(tmp_path)
    monkeypatch.setattr(scheduler, "_start_process", starts)
    made = []

    def _make(*, expect: int | None = None, start: bool = True) -> scheduler.Scheduler:
        lines: list[str] = []
        new = scheduler.Scheduler(queue_store.queue_dir(), log=lines.append)
        new.starts, new.lines = starts, lines
        made.append(new)
        if start:  # not for a test of the whole loop: ``run`` starts it itself
            assert new.start() == expect
        return new

    yield _make
    for each in made:
        each.stop()
    starts.stop_all()
    lock_stand_in.forget_holds()


@pytest.fixture
def exp(tmp_path) -> Path:
    return queue_stand_in.experiment(tmp_path / "study")


def _send(sched, kind: str, body=None) -> dict:
    """Send one request as any process does, let the scheduler make one tick, and
    return the answer as ``queue.json`` holds it."""
    request_id = queue_store.send_request(kind, body)
    assert sched.tick()
    return _read()["answers"][request_id]


def _add(sched, entry: dict, **more) -> dict:
    """Add ``entry`` and return it as the queue lists it after that tick (``None``
    once it has left)."""
    answer = _send(sched, "add", {**entry, **more})
    assert answer["ok"], answer
    return queue_stand_in.entry_of(_read(), entry["id"])


def _entry(entry: dict) -> dict | None:
    return queue_stand_in.entry_of(_read(), entry["id"])


def _reread_gpus(sched) -> None:
    sched._watch.read_now(queue_stand_in.WAIT_S)


def _waiting_for(entry: dict) -> tuple[str, str] | None:
    held = _entry(entry)["waiting_for"]
    return None if held is None else (held["code"], held["text"])


def _leaving(gpu: int, pid: int) -> tuple[str, str]:
    """The waiting reason for a GPU that the process of a piece that ended or left
    the queue is still on."""
    text = f"waiting for GPU {gpu}: a process of a run that ended is still on it"
    return "gpu_leaving", f"{text} (pid {pid})"


def _process_ends(sched, pid: int) -> None:
    """The stand-in process ``pid`` that the scheduler started ends, as a real worker
    does once its ``finished`` was sent, and a real coordinator once it was killed."""
    queue_stand_in.stop(
        next(call.proc for call in sched.starts.calls if call.proc.pid == pid)
    )


def _write_entries(entries: list) -> None:
    """A ``queue.json`` whose entries are written as they are given: for what no
    Detail of this version writes, and an older scheduler may still meet."""
    body = {"schema_version": 1, "scheduler": None, "entries": entries}
    _queue_path().write_text(json.dumps(body), encoding="utf-8")


# --------------------------------------------------------------------------- #
# queue.json and a request file
# --------------------------------------------------------------------------- #
def test_a_new_queue_holds_every_key_of_the_tables(make, exp, monkeypatch, tmp_path):
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0, used=2 * GIB))
    sched = make()
    queue = _read()
    assert list(queue)[0] == "schema_version" and queue["schema_version"] == 1
    assert set(queue) == {
        "schema_version",
        "computer",
        "scheduler",
        "paused",
        "paused_reason",
        "paused_at",
        "rebuilt_at",
        "rebuilt_from_nothing",
        "settings",
        "gpus",
        "gpu_reading",
        "interactive",
        "entries",
        "answers",
        "not_started",
    }
    assert queue["computer"] == "test-computer"
    assert queue["scheduler"]["pid"] == os.getpid()
    assert queue["scheduler"]["create_time"] == processes.process_start(os.getpid())
    assert set(queue["scheduler"]) == {
        "pid",
        "create_time",
        "started_at",
        "code",
        "code_key",
    }
    assert (queue["paused"], queue["paused_reason"], queue["paused_at"]) == (
        False,
        None,
        None,
    )
    assert queue["rebuilt_at"] is None and queue["settings"] == {"cpu_slots": 2}
    assert queue["gpus"] == [
        {
            "index": 0,
            "uuid": gpu_readings.uuid(0),
            "name": "NVIDIA RTX A6000",
            "memory_gb": 48.0,
            "memory_used_gb": 2.0,
            "use": "free",
            "other_pids": [],
        }
    ]
    assert queue["gpu_reading"] == {"state": "read", "error": None}
    assert (queue["interactive"], queue["entries"], queue["answers"]) == ([], [], {})
    assert queue["not_started"] == []

    sent = queue_stand_in.run_entry(exp, ("recording_001", "recording_002"))
    listed = _add(sched, sent)
    assert set(listed) == {
        "id",
        "kind",
        "experiment_dir",
        "experiment_name",
        "label",
        "added_at",
        "added_from",
        "place",
        "paused",
        "paused_reason",
        "record_before",
        "launch",
        "state",
        "waiting_for",
        "status_text",
        "start_anyway_gpu",
        "steps",
        "chain",
    }
    assert listed["launch"] == sent["launch"]
    assert (listed["paused"], listed["paused_reason"]) == (False, None)
    first, second = _pieces(listed)
    assert (
        set(first)
        == set(second)
        == {
            "key",
            "recording_id",
            "gpus_wanted",
            "state",
            "gpus",
            "granted_gpus",
            "pid",
            "coordinator_pid",
            "stage_run_id",
            "run_dir",
            "status",
            "reason",
            "granted_at",
            "started_at",
            "ended_at",
        }
    )
    # One GPU: the first recording has it, and the run's coordinator was started.
    (start,) = sched.starts.calls
    assert (first["state"], first["gpus"]) == ("starting", [0])
    assert isinstance(first["granted_at"], str) and first["pid"] is None
    assert first["coordinator_pid"] == second["coordinator_pid"] == start.proc.pid
    assert (second["state"], second["gpus"], second["granted_at"]) == (
        "waiting",
        [],
        None,
    )
    assert listed["state"] == "running"
    assert listed["waiting_for"] == {"code": "gpu", "text": "waiting for a GPU"}
    assert listed["status_text"] == "detection · 0 of 2"
    assert _read()["gpus"][0]["use"] == "detail"


def test_keys_this_scheduler_does_not_know_are_kept_through_its_rewrites(make, exp):
    """The file passes between schedulers of different copies of Detail: a rewrite that
    rebuilt the file, an entry, a step or a piece from the keys it knows would drop what
    a newer one wrote."""
    entry = queue_stand_in.job_entry(exp, gpus_wanted=1)
    entry.update(paused=True, paused_reason="user", later={"a": [1]})
    entry["launch"]["later"] = 1
    entry["steps"][0]["later"] = [2]
    _set_piece(entry, later="kept")
    _write_queue(
        [entry],
        later={"anything": [1, 2]},
        settings={"cpu_slots": 3, "later": True},
        answers={
            "r-0000000000": {
                "ok": True,
                "message": None,
                "at": "2999-01-01T00:00:00Z",
                "later": 0,
            }
        },
    )
    sched = make()
    assert _send(sched, "pause_queue")["ok"]
    assert _send(sched, "move", {"entry_id": entry["id"], "to": 1})["ok"]
    queue = _read()
    assert queue["later"] == {"anything": [1, 2]}
    assert queue["settings"] == {"cpu_slots": 3, "later": True}
    assert queue["answers"]["r-0000000000"]["later"] == 0
    (kept,) = queue["entries"]
    assert kept["later"] == {"a": [1]} and kept["launch"]["later"] == 1
    assert kept["steps"][0]["later"] == [2]
    assert _pieces(kept)[0]["later"] == "kept"
    assert kept["waiting_for"] == {"code": "paused", "text": "paused"}


def _write_request(name: str, body: object) -> Path:
    path = queue_store.queue_dir() / "requests" / name
    text = body if isinstance(body, str) else json.dumps(body)
    path.write_text(text, encoding="utf-8")
    return path


def test_a_request_with_a_higher_number_is_refused_under_its_id(make):
    sched = make()
    path = _write_request(
        f"{time.time_ns():020d}_{os.getpid()}_abcdef.json",
        {
            "schema_version": 2,
            "id": "r-00000000aa",
            "kind": "pause_queue",
            "pid": 1,
            "body": {},
        },
    )
    assert sched.tick()
    queue = _read()
    assert queue["answers"]["r-00000000aa"]["ok"] is False
    assert queue["answers"]["r-00000000aa"]["message"] == _OLDER
    assert queue["paused"] is False and not path.exists()
    assert any("refused request r-00000000aa" in line for line in sched.lines)


def test_a_request_of_a_kind_it_does_not_know_and_the_three_of_chains_are_refused(make):
    sched = make()
    for kind in ("from_a_later_detail", "reserved", "checked", "replace_step"):
        answer = _send(sched, kind, {"entry_id": "q000000"})
        assert (answer["ok"], answer["message"]) == (False, _OLDER), kind


def test_only_request_files_are_read_and_one_that_cannot_be_parsed_is_deleted(make):
    sched = make()
    # The record doorway's temporary file, as a sender killed mid-write leaves it.
    temporary = _write_request(
        "00000000000000000001_1_abcdef.json.77.0a0b0c0d.tmp",
        {"schema_version": 1, "id": "r-00000000bb", "kind": "pause_queue", "body": {}},
    )
    broken = _write_request("00000000000000000002_1_abcdef.json", "{not json")
    no_id = _write_request(
        "00000000000000000003_1_abcdef.json",
        {"schema_version": 1, "kind": "pause_queue"},
    )
    assert sched.tick()
    assert temporary.exists() and not broken.exists() and not no_id.exists()
    assert _read()["answers"] == {} and _read()["paused"] is False
    assert sum("deleted a request" in line for line in sched.lines) == 2


def test_a_request_whose_read_is_refused_waits_and_so_do_its_senders_later_ones(make):
    sched = make()
    queue_store.send_request("pause_queue")
    queue_store.send_request("resume_queue")
    first, second = _request_files()
    anothers = _write_request(
        f"{time.time_ns():020d}_1_abcdef.json",
        {
            "schema_version": 1,
            "id": "r-00000000cc",
            "kind": "set",
            "pid": 1,
            "body": {"cpu_slots": 9},
        },
    )
    with read_refused(first):
        assert sched.tick() and sched.tick()
        assert first.exists() and second.exists() and not anothers.exists()
        assert list(_read()["answers"]) == ["r-00000000cc"]
        assert _read()["settings"] == {"cpu_slots": 9}
    assert sum("could not read a request" in line for line in sched.lines) == 1
    assert sched.tick()
    # In the order they were sent: the queue was paused, then resumed.
    assert _request_files() == [] and _read()["paused"] is False
    assert len(_read()["answers"]) == 3
    assert not any("deleted a request" in line for line in sched.lines)


def test_a_newer_details_request_whose_read_is_refused_waits_as_well(make, monkeypatch):
    """It is read a second time, for its id."""
    sched = make()
    path = _write_request(
        f"{time.time_ns():020d}_1_abcdef.json",
        {"schema_version": 2, "id": "r-00000000aa", "kind": "pause_queue", "body": {}},
    )

    def refused(*_args):
        raise PermissionError(13, "in use by another process")

    with monkeypatch.context() as patched:
        patched.setattr(scheduler.core_records, "parse_record", refused)
        assert sched.tick()
    assert path.exists() and _read()["answers"] == {}
    assert sched.tick()
    assert _read()["answers"]["r-00000000aa"]["message"] == _OLDER
    assert not path.exists()


def test_a_request_whose_read_is_refused_for_too_long_is_deleted(make, monkeypatch):
    assert scheduler.REQUEST_READ_TRY_S == 30
    sched = make()
    queue_store.send_request("pause_queue")
    (path,) = _request_files()
    with read_refused(path):
        assert sched.tick()
        assert path.exists()
        monkeypatch.setattr(scheduler, "REQUEST_READ_TRY_S", 0)
        assert sched.tick()
        assert not path.exists()
    assert sum("deleted a request" in line for line in sched.lines) == 1
    assert _read()["paused"] is False and _read()["answers"] == {}


def test_a_request_that_can_be_neither_read_nor_deleted_is_not_said_to_be_deleted(
    make, monkeypatch
):
    sched = make()
    path = _write_request("00000000000000000002_1_abcdef.json", "{not json")

    def refused(_path):
        raise PermissionError(13, "in use by another process")

    with monkeypatch.context() as patched:
        patched.setattr(atomic, "unlink", refused)
        assert sched.tick() and sched.tick()
    assert path.exists()
    assert sum("could not delete a request" in line for line in sched.lines) == 1
    assert not any("deleted a request" in line for line in sched.lines)
    assert sched.tick()
    assert not path.exists()


# --------------------------------------------------------------------------- #
# every request kind
# --------------------------------------------------------------------------- #
def test_pause_queue_and_resume_queue(make, exp, monkeypatch, tmp_path):
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0))
    sched = make()
    answer = _send(sched, "pause_queue")
    assert (answer["ok"], answer["message"]) == (True, None)
    assert set(answer) == {"ok", "message", "at"} and isinstance(answer["at"], str)
    queue = _read()
    assert (queue["paused"], queue["paused_reason"]) == (True, "user")
    assert isinstance(queue["paused_at"], str)
    entry = queue_stand_in.job_entry(exp, gpus_wanted=1)
    listed = _add(sched, entry)
    assert _pieces(listed)[0]["state"] == "waiting" and sched.starts.calls == []
    assert _waiting_for(entry) == ("queue_paused", "waiting: the queue is paused")
    assert listed["status_text"] == "waiting: the queue is paused"
    assert _send(sched, "resume_queue")["ok"]
    queue = _read()
    assert (queue["paused"], queue["paused_reason"], queue["paused_at"]) == (
        False,
        None,
        None,
    )
    assert _pieces(_entry(entry))[0]["state"] == "running"


def test_pause_entry_and_resume_entry(make, exp, monkeypatch, tmp_path):
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0))
    sched = make()
    assert _send(sched, "pause_queue")["ok"]
    first = queue_stand_in.job_entry(exp, run_id="an_01", gpus_wanted=1)
    second = queue_stand_in.job_entry(exp, run_id="an_02", gpus_wanted=1)
    _add(sched, first)
    _add(sched, second)
    assert _send(sched, "pause_entry", {"entry_id": first["id"]})["ok"]
    assert _send(sched, "resume_queue")["ok"]
    paused = _entry(first)
    assert (paused["paused"], paused["paused_reason"], paused["state"]) == (
        True,
        "user",
        "paused",
    )
    assert _waiting_for(first) == ("paused", "paused")
    # A paused entry is passed over: the next one has the GPU.
    assert _pieces(paused)[0]["state"] == "waiting"
    assert _pieces(_entry(second))[0]["gpus"] == [0]
    assert _send(sched, "resume_entry", {"entry_id": first["id"]})["ok"]
    resumed = _entry(first)
    assert (resumed["paused"], resumed["paused_reason"], resumed["state"]) == (
        False,
        None,
        "waiting",
    )
    assert _waiting_for(first) == ("gpu", "waiting for a GPU")


def test_move_by_and_to(make, exp):
    sched = make()
    assert _send(sched, "pause_queue")["ok"]
    entries = [queue_stand_in.job_entry(exp, run_id=f"an_0{n}") for n in (1, 2, 3)]
    for entry in entries:
        _add(sched, entry)
    a, b, c = (entry["id"] for entry in entries)

    def order() -> list[str]:
        return [entry["id"] for entry in _read()["entries"]]

    assert _send(sched, "move", {"entry_id": c, "by": -1})["ok"] and order() == [
        a,
        c,
        b,
    ]
    assert _send(sched, "move", {"entry_id": a, "to": 3})["ok"] and order() == [c, b, a]
    assert _send(sched, "move", {"entry_id": a, "by": -9})["ok"] and order() == [
        a,
        c,
        b,
    ]
    assert _send(sched, "move", {"entry_id": a, "to": 9})["ok"] and order() == [c, b, a]
    for body in ({"entry_id": a}, {"entry_id": a, "by": 1, "to": 1}):
        answer = _send(sched, "move", body)
        assert (answer["ok"], answer["message"]) == (
            False,
            "This request could not be applied: its body has to hold either by or to.",
        )
    assert order() == [c, b, a]


def test_a_moved_entry_gets_the_next_free_gpu(make, exp, monkeypatch, tmp_path):
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0))
    sched = make()
    assert _send(sched, "pause_queue")["ok"]
    first = queue_stand_in.job_entry(exp, run_id="an_01", gpus_wanted=1)
    second = queue_stand_in.job_entry(exp, run_id="an_02", gpus_wanted=1)
    _add(sched, first)
    _add(sched, second)
    assert _send(sched, "move", {"entry_id": second["id"], "to": 1})["ok"]
    assert _send(sched, "resume_queue")["ok"]
    assert _gpus_of(second) == [[0]] and _gpus_of(first) == [[]]


def test_an_add_may_say_where_the_entry_goes(make, exp):
    sched = make()
    assert _send(sched, "pause_queue")["ok"]
    first, second, third = (
        queue_stand_in.job_entry(exp, run_id=f"an_0{n}") for n in (1, 2, 3)
    )
    _add(sched, first)
    _add(sched, second, position=1)
    _add(sched, third, position=2)
    assert [entry["id"] for entry in _read()["entries"]] == [
        second["id"],
        third["id"],
        first["id"],
    ]
    assert all("position" not in entry for entry in _read()["entries"])


def test_remove_takes_two_steps_and_refuses_one_that_started(
    make, exp, monkeypatch, tmp_path
):
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0))
    sched = make()
    running = queue_stand_in.job_entry(
        exp, run_id="an_01", gpus_wanted=1, label="training"
    )
    waiting = queue_stand_in.job_entry(exp, run_id="an_02", gpus_wanted=1)
    for entry in (running, waiting):
        queue_store.write_launch_env(entry["id"])
        _add(sched, entry)
    answer = _send(sched, "remove", {"entry_id": running["id"]})
    assert (answer["ok"], answer["message"]) == (
        False,
        "training has started, so it cannot be removed. Cancel it instead.",
    )
    assert _entry(running) is not None
    env_file = queue_store.queue_dir() / "env" / f"{waiting['id']}.json"
    assert env_file.exists()
    # The first marks it: it stays listed, with what it would be started from.
    assert _send(sched, "removed", {"entry_id": waiting["id"]})["ok"] is False
    assert _send(sched, "remove", {"entry_id": waiting["id"]})["ok"]
    held = _entry(waiting)
    assert held["removing"] is True and held["state"] == "removing"
    assert _waiting_for(waiting) == ("removing", "being removed")
    assert held["status_text"] == "being removed" and env_file.exists()
    # Asked again, it is answered the same: that is how one is finished.
    assert _send(sched, "remove", {"entry_id": waiting["id"]})["ok"]
    assert _send(sched, "removed", {"entry_id": waiting["id"]})["ok"]
    assert _entry(waiting) is None and not env_file.exists()
    assert _send(sched, "removed", {"entry_id": waiting["id"]})["ok"]


def test_nothing_of_a_run_that_is_being_removed_is_started_or_changed(make, exp):
    """Also not in the tick that reads the removal, when a slot comes free in the same
    one: the mark comes before the hand-out."""
    sched = make()
    assert _send(sched, "pause_queue")["ok"]
    entry = queue_stand_in.job_entry(exp)
    _add(sched, entry)
    queue_store.send_request("remove", {"entry_id": entry["id"]})
    queue_store.send_request("resume_queue")
    assert sched.tick() and sched.tick()
    assert _states_of(entry) == ["waiting"] and sched.starts.calls == []
    text = "This run is being removed from the queue. Remove it again to finish."
    for kind in ("pause_entry", "resume_entry", "start_anyway", "move"):
        answer = _send(sched, kind, {"entry_id": entry["id"], "to": 1})
        assert (answer["ok"], answer["message"]) == (False, text), kind
    # A cancel ends it: its records are the canceller's to end.
    assert _send(sched, "cancel", {"entry_id": entry["id"]})["ok"]
    assert _entry(entry) is None


def test_a_run_that_is_being_removed_holds_nothing_and_keeps_no_scheduler(
    make, exp, monkeypatch
):
    """Its remover may never come back. The experiment is let go of, the scheduler
    exits, opening Detail starts none for it, and the next scheduler finds it as it
    was left."""
    sched = make()
    entry = _waits_paused(sched, exp)
    assert experiment_lock.held_here(exp)
    assert _send(sched, "remove", {"entry_id": entry["id"]})["ok"]
    assert not experiment_lock.held_here(exp)
    sched._idle_exit_s = 0.0
    assert sched.tick() is False
    assert _read()["scheduler"]["exited_at"] and _entry(entry)["removing"] is True
    started = []
    with monkeypatch.context() as opening:
        opening.setattr(queue_store, "ensure_scheduler", lambda *a: started.append(a))
        # The one that exited was this process, which is alive.
        opening.setattr(queue_store, "scheduler_alive", lambda: False)
        queue_store.wake()
    assert started == []
    again = make()
    assert again.tick() and _entry(entry)["state"] == "removing"
    assert again.starts.calls == []


def test_a_queue_file_with_no_word_of_removing_reads_as_before(make, exp):
    entry = queue_files.listed(queue_stand_in.job_entry(exp))
    assert "removing" not in entry
    _write_queue([entry], clean_exit=True)
    sched = make()
    assert sched.tick() and _states_of(entry) == ["running"]


def test_remove_of_an_entry_with_a_cancelled_recording_is_refused_in_its_own_words(
    make, exp
):
    """Nothing of it started, so "has started" would be untrue: a ``cancelled`` piece
    has left ``waiting``, and the sentence says that."""
    sched = make()
    assert _send(sched, "pause_queue")["ok"]
    entry = queue_stand_in.run_entry(exp, ("recording_001", "recording_002"))
    _add(sched, entry)
    body = {"entry_id": entry["id"], "recording_id": "recording_002"}
    assert _send(sched, "cancel", body)["ok"]
    answer = _send(sched, "remove", {"entry_id": entry["id"]})
    assert (answer["ok"], answer["message"]) == (
        False,
        "detection has a cancelled recording, so it cannot be removed. Cancel the "
        "run instead.",
    )
    assert _states_of(entry) == ["waiting", "cancelled"]


def test_cancel_of_one_recording_of_a_whole_entry_and_of_one_that_is_gone(make, exp):
    sched = make()
    assert _send(sched, "pause_queue")["ok"]
    entry = queue_stand_in.run_entry(exp, ("recording_001", "recording_002"))
    _add(sched, entry)
    body = {"entry_id": entry["id"], "recording_id": "recording_002"}
    assert _send(sched, "cancel", body)["ok"]
    first, second = _pieces(_entry(entry))
    assert first["state"] == "waiting"
    assert (second["state"], second["status"]) == ("cancelled", "cancelled")
    assert isinstance(second["ended_at"], str)
    # Without a recording the entry leaves at once; cancelled again, it is still fine.
    assert _send(sched, "cancel", {"entry_id": entry["id"]})["ok"]
    assert _entry(entry) is None
    again = _send(sched, "cancel", {"entry_id": entry["id"]})
    assert (again["ok"], again["message"]) == (True, None)


def test_an_entry_whose_every_recording_was_cancelled_before_it_started_leaves(
    make, exp
):
    sched = make()
    assert _send(sched, "pause_queue")["ok"]
    entry = queue_stand_in.run_entry(exp, ("recording_001",))
    _add(sched, entry)
    body = {"entry_id": entry["id"], "recording_id": "recording_001"}
    assert _send(sched, "cancel", body)["ok"]
    assert _entry(entry) is None


def test_cancel_of_a_recording_that_is_starting_keeps_its_gpu_until_its_coordinator_ends_it(
    make, exp, monkeypatch, tmp_path
):
    """A piece that was given its GPU may have a worker at any moment: its coordinator
    is starting it. Ended at the cancel, its GPU would go to the next piece while that
    worker may still come up on it. So the cancel is written on the piece, which keeps
    its state and its GPU, and the coordinator's ``finished`` is what ends it."""
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0))
    sched = make()
    run = queue_stand_in.run_entry(exp, ("recording_001", "recording_002"))
    job = queue_stand_in.job_entry(exp, gpus_wanted=1)
    first, second = _pieces(_add(sched, run))
    assert (first["state"], first["gpus"], second["state"]) == (
        "starting",
        [0],
        "waiting",
    )
    assert "cancel_requested" not in first
    _add(sched, job)
    body = {"entry_id": run["id"], "recording_id": "recording_001"}
    assert _send(sched, "cancel", body)["ok"]
    first, second = _pieces(_entry(run))
    assert (first["state"], first["gpus"], first["status"], first["ended_at"]) == (
        "starting",
        [0],
        None,
        None,
    )
    assert first["cancel_requested"] is True
    # Only the piece of that recording, and nothing is given meanwhile, tick after
    # tick: not to the run's other recording, not to the job behind it.
    assert second["state"] == "waiting" and "cancel_requested" not in second
    assert sched.tick() and _states_of(run) == ["starting", "waiting"]
    assert _states_of(job) == ["waiting"]
    # The coordinator started no worker for it, and says so: the piece ends, and its
    # GPU goes to the next piece in the queue's order.
    finished = {
        "entry_id": run["id"],
        "step": 1,
        "key": "recording_001",
        "status": "cancelled",
        "error": "not run: cancelled before it started",
    }
    assert _send(sched, "finished", finished)["ok"]
    first, second = _pieces(_entry(run))
    assert (first["state"], first["status"], first["reason"]) == (
        "done",
        "cancelled",
        "not run: cancelled before it started",
    )
    assert (second["state"], second["gpus"]) == ("starting", [0])
    assert _states_of(job) == ["waiting"]


def test_a_cancelled_starting_recording_whose_worker_was_started_keeps_its_gpu_for_it(
    make, exp, monkeypatch, tmp_path
):
    """The coordinator had started the worker before it read the cancel. Its
    ``started`` names the worker, the cancel stays on the piece, and after its
    ``finished`` the GPU still waits for that worker to be gone."""
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0))
    sched = make()
    run = queue_stand_in.run_entry(exp, ("recording_001", "recording_002"))
    _add(sched, run)
    piece = {"entry_id": run["id"], "step": 1, "key": "recording_001"}
    body = {"entry_id": run["id"], "recording_id": "recording_001"}
    assert _send(sched, "cancel", body)["ok"]
    worker = queue_stand_in.sleeper(tmp_path)
    try:
        assert _send(sched, "started", {**piece, "pid": worker.pid})["ok"]
        first, second = _pieces(_entry(run))
        assert (first["state"], first["gpus"], first["pid"]) == (
            "running",
            [0],
            worker.pid,
        )
        assert first["cancel_requested"] is True
        assert second["state"] == "waiting"
        done = {**piece, "status": "cancelled", "error": "cancelled before it started"}
        assert _send(sched, "finished", done)["ok"]
        assert _states_of(run) == ["done", "waiting"]
        assert sched.tick() and _states_of(run) == ["done", "waiting"]
        assert _waiting_for(run) == _leaving(0, worker.pid)
    finally:
        queue_stand_in.stop(worker)
    assert sched.tick() and _gpus_of(run) == [[0], [0]]
    assert _states_of(run) == ["done", "starting"]


def test_set_changes_the_setting_and_refuses_what_the_model_refuses(make):
    sched = make()
    assert _send(sched, "set", {"cpu_slots": 5})["ok"]
    assert _read()["settings"] == {"cpu_slots": 5}
    for value, message in (
        (0, "cpu_slots: Input should be greater than or equal to 1"),
        (65, "cpu_slots: Input should be less than or equal to 64"),
    ):
        answer = _send(sched, "set", {"cpu_slots": value})
        assert (answer["ok"], answer["message"]) == (False, message)
    answer = _send(sched, "set", {})
    assert (
        answer["message"]
        == "This request could not be applied: its body has no cpu_slots."
    )
    assert _read()["settings"] == {"cpu_slots": 5}


def test_hello_adds_a_row_and_bye_or_the_end_of_its_process_drops_it(make, tmp_path):
    sched = make()
    tool = queue_stand_in.sleeper(tmp_path)
    try:
        started = processes.process_start(tool.pid)
        mine = {
            "pid": os.getpid(),
            "create_time": processes.process_start(os.getpid()),
            "kind": "app",
        }
        assert _send(sched, "hello", mine)["ok"]
        assert _send(
            sched, "hello", {"pid": tool.pid, "create_time": started, "kind": "command"}
        )["ok"]
        rows = _read()["interactive"]
        assert [(row["pid"], row["create_time"], row["kind"]) for row in rows] == [
            (os.getpid(), mine["create_time"], "app"),
            (tool.pid, started, "command"),
        ]
        assert all(isinstance(row["since"], str) for row in rows)
        # A pid that now belongs to another process: its start time differs.
        assert _send(
            sched, "hello", {"pid": os.getpid(), "create_time": 12.5, "kind": "app"}
        )["ok"]
        assert [row["pid"] for row in _read()["interactive"]] == [tool.pid]
        assert _send(sched, "hello", mine)["ok"]
    finally:
        queue_stand_in.stop(tool)
    # It ended without its bye: the next tick drops its row.
    assert sched.tick()
    assert [row["pid"] for row in _read()["interactive"]] == [os.getpid()]
    assert _send(sched, "bye", {"pid": os.getpid()})["ok"]
    assert _read()["interactive"] == []
    answer = _send(sched, "hello", {"kind": "app"})
    assert (
        answer["message"] == "This request could not be applied: its body has no pid."
    )


def test_started_finished_and_step_done_as_a_coordinator_sends_them(
    make, exp, monkeypatch, tmp_path
):
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0))
    sched = make()
    entry = queue_stand_in.run_entry(exp, ("recording_001", "recording_002"))
    _add(sched, entry)
    # As a real worker has it: its run directory on its command line.
    its_run_dir = "recordings/recording_001/detections/det_04"
    worker = queue_stand_in.sleeper(
        tmp_path, str(Path(entry["experiment_dir"]) / its_run_dir)
    )
    try:
        piece = {"entry_id": entry["id"], "step": 1, "key": "recording_001"}
        started = {
            **piece,
            "pid": worker.pid,
            "stage_run_id": "det_04",
            "run_dir": "recordings/recording_001/detections/det_04",
        }
        assert _send(sched, "started", started)["ok"]
        first = _pieces(_entry(entry))[0]
        assert (first["state"], first["pid"], first["stage_run_id"]) == (
            "running",
            worker.pid,
            "det_04",
        )
        assert first["run_dir"] == "recordings/recording_001/detections/det_04"
        assert isinstance(first["started_at"], str) and first["gpus"] == [0]
        # Chains' members on a finished are not this scheduler's: a plain finished.
        finished = {
            **piece,
            "status": "failed",
            "error": "out of memory",
            "unfit_gpus": [0],
            "run_again": True,
        }
        assert _send(sched, "finished", finished)["ok"]
        first, second = _pieces(_entry(entry))
        assert (first["state"], first["status"], first["reason"]) == (
            "done",
            "failed",
            "out of memory",
        )
        assert isinstance(first["ended_at"], str)
        # Its GPU is not given while its worker is still there.
        assert (second["state"], second["gpus"]) == ("waiting", [])
        assert _waiting_for(entry) == _leaving(0, worker.pid)
        queue_stand_in.stop(worker)
        # The worker is gone: the next recording has its GPU, from the next hand-out.
        assert sched.tick()
        second = _pieces(_entry(entry))[1]
        assert (second["state"], second["gpus"]) == ("starting", [0])
        assert _entry(entry)["status_text"] == "detection · 1 of 2"
        assert len(sched.starts.calls) == 1  # one coordinator for the entry
        done = {"entry_id": entry["id"], "step": 1, "status": "partial"}
        assert _send(sched, "step_done", done)["ok"]
        assert _entry(entry) is None
    finally:
        queue_stand_in.stop(worker)


def test_moved_names_the_new_run_and_progress_sets_the_text_at_most_every_two_seconds(
    make, exp
):
    sched = make()
    entry = queue_stand_in.job_entry(exp, run_id="an_03")
    _add(sched, entry)
    assert _entry(entry)["status_text"] == "analysis · running"
    body = {
        "entry_id": entry["id"],
        "step": 1,
        "key": "job",
        "run_id": "an_04",
        "run_dir": "analysis/an_04",
    }
    assert _send(sched, "moved", body)["ok"]
    step = _entry(entry)["steps"][0]
    assert (step["run_id"], step["run_dir"]) == ("an_04", "analysis/an_04")
    # The piece keeps the directory its worker has on its command line.
    assert step["pieces"][0]["run_dir"] == "analysis/an_03"

    said = {"entry_id": entry["id"], "step": 1}
    assert _send(sched, "progress", {**said, "text": "half way"})["ok"]
    assert _entry(entry)["status_text"] == "half way"
    assert _send(sched, "progress", {**said, "text": "too soon"})["ok"]
    assert _entry(entry)["status_text"] == "half way"
    # Two seconds on, by the scheduler's own record of when it last took one.
    sched._progress_at[entry["id"]] -= scheduler.PROGRESS_EVERY_S
    assert _send(sched, "progress", {**said, "text": "nearly done"})["ok"]
    assert _entry(entry)["status_text"] == "nearly done"


@pytest.mark.parametrize(
    "kind",
    [
        "pause_entry",
        "resume_entry",
        "start_anyway",
        "move",
        "remove",
        "started",
        "finished",
        "moved",
        "step_done",
        "progress",
    ],
)
def test_a_request_that_names_no_entry_or_one_the_queue_does_not_have_is_refused(
    make, kind
):
    sched = make()
    answer = _send(sched, kind, {"entry_id": "q0a0b0c", "step": 1, "key": "job"})
    assert (answer["ok"], answer["message"]) == (False, "q0a0b0c is not in the queue.")
    answer = _send(sched, kind, {})
    assert (answer["ok"], answer["message"]) == (
        False,
        "This request could not be applied: its body has no entry_id.",
    )
    assert any("refused request" in line for line in sched.lines)


@pytest.mark.parametrize(
    "kind, body, missing",
    [
        ("started", {"step": 1, "key": "job"}, "its body has no pid"),
        ("started", {"key": "job", "pid": 1}, "its body has no step"),
        ("finished", {"step": 1, "key": "job"}, "its body has no status"),
        ("finished", {"step": 1, "status": "complete"}, "its body has no key"),
        (
            "moved",
            {"step": 1, "key": "job", "run_id": "an_02"},
            "its body has no run_dir",
        ),
        ("progress", {"step": 1}, "its body has no text"),
    ],
)
def test_a_member_missing_from_a_request_is_named_in_the_refusal(
    make, exp, kind, body, missing
):
    sched = make()
    assert _send(sched, "pause_queue")["ok"]
    entry = queue_stand_in.job_entry(exp)
    _add(sched, entry)
    answer = _send(sched, kind, {"entry_id": entry["id"], **body})
    assert (answer["ok"], answer["message"]) == (
        False,
        f"This request could not be applied: {missing}.",
    )


def test_an_add_with_no_entry_in_it_is_refused(make, exp):
    sched = make()
    entry = queue_stand_in.job_entry(exp)
    del entry["steps"][0]["pieces"][0]["gpus_wanted"]
    answer = _send(sched, "add", entry)
    assert (answer["ok"], answer["message"]) == (
        False,
        "This request could not be applied: piece job has no gpus_wanted.",
    )
    assert _read()["entries"] == []


# --------------------------------------------------------------------------- #
# values this scheduler does not know
# --------------------------------------------------------------------------- #
def _unknown(entry: dict, what: str) -> dict:
    """``entry`` with one value a scheduler of format 1 does not know."""
    step = entry["steps"][0]
    if what == "kind chain":
        entry["kind"] = "chain"
    elif what == "place":
        entry["place"] = "elsewhere"
    elif what == "step kind":
        step["kind"] = "from_a_later_detail"
    elif what == "allowed_gpus":
        step["allowed_gpus"] = "fastest"
    elif what == "step state":
        step["state"] = "checking"
    elif what == "unfit_gpus":
        step["unfit_gpus"] = [0]
    elif what == "piece state":
        step["pieces"][0]["state"] = "left_out"
    else:
        raise AssertionError(what)
    return entry


_UNKNOWN = [
    "kind chain",
    "place",
    "step kind",
    "allowed_gpus",
    "step state",
    "unfit_gpus",
    "piece state",
]


@pytest.mark.parametrize("what", _UNKNOWN)
def test_an_add_whose_entry_holds_a_value_it_does_not_know_is_refused(make, exp, what):
    sched = make()
    entry = _unknown(queue_stand_in.job_entry(exp, gpus_wanted=1), what)
    answer = _send(sched, "add", entry)
    assert (answer["ok"], answer["message"]) == (False, _OLDER)
    assert _read()["entries"] == []


@pytest.mark.parametrize("what", _UNKNOWN)
def test_an_entry_it_does_not_know_is_kept_and_never_acted_on(
    make, exp, monkeypatch, tmp_path, what
):
    """Written by a newer scheduler that has since stopped: nothing of it is given,
    started, cut off or settled, no experiment is held for it, and it does not keep
    this scheduler from exiting."""
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0))
    entry = _unknown(queue_stand_in.job_entry(exp, gpus_wanted=1), what)
    entry["launch"]["code"] = "v9.0.0"
    # A piece that says it runs, with a pid that is gone: a known entry would be cut
    # off after a restart, and failed in a tick.
    if what != "piece state":
        _set_piece(entry, state="running", pid=_free_pid())
    _write_queue([entry], clean_exit=False)
    before = json.loads(json.dumps(entry))
    monkeypatch.setenv(scheduler.IDLE_EXIT_ENV, "0")
    monkeypatch.setattr(scheduler, "_start_scheduler", lambda folder, code: 1)
    sched = make()
    answer = queue_store.send_request("pause_entry", {"entry_id": entry["id"]})
    assert sched.tick()  # the request keeps it from being idle this once
    assert _read()["answers"][answer]["message"] == _OLDER
    (kept,) = _read()["entries"]
    text = (
        "waiting for a newer Detail: this work was added by v9.0.0, and the queue is "
        "run by an older one"
    )
    assert kept.pop("waiting_for") == {"code": "newer_queue", "text": text}
    assert kept.pop("status_text") == text
    assert kept == before
    assert sched.starts.calls == []
    assert not experiment_lock.lock_dir(exp).exists()
    # Idle, though the entry is there: it exits. It writes no ``exited_at``, so that
    # the scheduler that follows makes the pass after a restart for the entry.
    assert sched.tick() is False
    assert not queue_store._lock_taken(queue_store.queue_dir() / "scheduler.lock")
    assert "exited_at" not in _read()["scheduler"] and len(_read()["entries"]) == 1


def test_an_entry_it_does_not_know_can_still_be_moved_removed_and_cancelled(make, exp):
    """Remove is held to "nothing started" for it as for any entry: the rule reads a
    piece's ``state``, ``reason`` and ``granted_at``, which can be read on any piece,
    and a state this scheduler does not know counts as started."""

    def newer(label: str, what: str = "kind chain", **members) -> dict:
        entry = queue_stand_in.job_entry(exp, run_id=f"an_{label}", label=label)
        return _set_piece(_unknown(entry, what), **members)

    waits = newer("waits")
    runs = newer("runs", state="running", pid=_free_pid())
    later_state = newer("later", what="piece state")
    waits_again = newer("again", reason="cut off by a restart", was_cut_off=True)
    _write_queue([waits, runs, later_state, waits_again])
    sched = make()
    assert _send(sched, "move", {"entry_id": runs["id"], "to": 1})["ok"]
    assert _read()["entries"][0]["id"] == runs["id"]
    assert _send(sched, "remove", {"entry_id": waits["id"]})["ok"]
    assert _send(sched, "removed", {"entry_id": waits["id"]})["ok"]
    assert _entry(waits) is None
    for entry in (runs, later_state, waits_again):
        answer = _send(sched, "remove", {"entry_id": entry["id"]})
        assert (answer["ok"], answer["message"]) == (
            False,
            f"{entry['label']} has started, so it cannot be removed. Cancel it "
            "instead.",
        )
        assert _entry(entry) is not None
        # A cancel of the whole entry is the way out, as the sentence says.
        assert _send(sched, "cancel", {"entry_id": entry["id"]})["ok"]
    assert _read()["entries"] == []


@pytest.mark.parametrize(
    "steps",
    [
        None,
        5,
        ["a step"],
        [{"pieces": 7}],
        [{"pieces": ["a piece"]}],
        [{"pieces": [{}]}],
    ],
)
def test_remove_counts_what_it_cannot_read_of_an_entry_as_started(make, steps):
    """An entry this scheduler does not act on may lack any member, or hold another
    type. Nothing raises on one, and what cannot be read is on the safe side."""
    entry = {"id": "q00000a", "label": "odd"}
    if steps is not None:
        entry["steps"] = steps
    _write_entries([entry])
    sched = make()
    answer = _send(sched, "remove", {"entry_id": "q00000a"})
    assert (answer["ok"], answer["message"]) == (
        False,
        "odd has started, so it cannot be removed. Cancel it instead.",
    )
    assert [each["id"] for each in _read()["entries"]] == ["q00000a"]
    assert _send(sched, "cancel", {"entry_id": "q00000a"})["ok"]
    assert _read()["entries"] == []


def _newer(entry: dict, **members) -> dict:
    """``entry`` as a newer Detail's scheduler left it: of a place this scheduler does
    not know, its first piece holding ``members``."""
    return _set_piece(_unknown(entry, "place"), **members)


@pytest.mark.parametrize(
    "state, process, kept",
    [
        ("running", "none named", True),
        ("starting", "none named", True),
        ("from_a_later_detail", "none named", True),
        ("done", "none named", False),
        ("cancelled", "none named", False),
        ("running", "gone", False),
        ("from_a_later_detail", "gone", False),
    ],
)
def test_the_gpu_of_a_piece_of_an_entry_it_does_not_act_on_is_not_given_again(
    make, exp, monkeypatch, tmp_path, state, process, kept
):
    """Two Detail versions on one computer: a newer one's piece runs on GPU 0 while
    an older scheduler has the queue. A state it does not know counts as not ended,
    and a piece that names no process may be starting. One whose process is gone
    holds nothing: this scheduler refuses its ``finished``, so nothing else would
    ever free the GPU."""
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0))
    theirs = queue_stand_in.job_entry(exp, run_id="an_01", gpus_wanted=1)
    pid = _free_pid() if process == "gone" else None
    _write_queue([_newer(theirs, state=state, gpus=[0], pid=pid)])
    sched = make()
    mine = queue_stand_in.job_entry(exp, run_id="an_02", gpus_wanted=1)
    _add(sched, mine)
    if kept:
        assert _gpus_of(mine) == [[]]
        assert _waiting_for(mine) == ("gpu", "waiting for a GPU")
        assert _read()["gpus"][0]["use"] == "detail"
    else:
        assert _gpus_of(mine) == [[0]]


@pytest.mark.parametrize(
    "state, process, at_work",
    [
        ("running", "none named", True),
        ("from_a_later_detail", "none named", True),
        ("waiting", "none named", False),
        ("done", "none named", False),
        ("running", "gone", False),
    ],
)
def test_a_recording_a_piece_of_an_entry_it_does_not_act_on_works_on_is_left_to_it(
    make, exp, monkeypatch, tmp_path, state, process, at_work
):
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0), gpu_readings.gpu(1))
    theirs = queue_stand_in.run_entry(exp, ("recording_001",), run_id="run_001")
    pid = _free_pid() if process == "gone" else None
    gpus = [] if state in ("waiting", "done") else [0]
    _write_queue([_newer(theirs, state=state, gpus=gpus, pid=pid)])
    sched = make()
    mine = queue_stand_in.run_entry(
        exp, ("recording_001", "recording_002"), run_id="run_002"
    )
    _add(sched, mine)
    if at_work:
        assert _states_of(mine) == ["waiting", "starting"]
        assert _gpus_of(mine) == [[], [1]]
        assert _waiting_for(mine) == (
            "same_recording",
            "waiting for run_001, which runs detection on the same recording",
        )
    else:
        assert _states_of(mine) == ["starting", "starting"]


def test_a_piece_of_an_entry_it_does_not_act_on_holds_while_its_process_lives(
    make, exp, monkeypatch, tmp_path
):
    """Its GPU and its recording, until the tick after its worker is gone."""
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0), gpu_readings.gpu(1))
    theirs = queue_stand_in.run_entry(exp, ("recording_001",), run_id="run_001")
    run_dir = "recordings/recording_001/detections/det_01"
    worker = queue_stand_in.sleeper(
        tmp_path, str(Path(theirs["experiment_dir"]) / run_dir)
    )
    try:
        running = {"state": "running", "gpus": [0], "pid": worker.pid}
        _write_queue([_newer(theirs, run_dir=run_dir, **running)])
        sched = make()
        on_its_gpu = queue_stand_in.job_entry(exp, gpus_wanted=1, allowed_gpus=[0])
        on_its_recording = queue_stand_in.run_entry(
            exp, ("recording_001",), run_id="run_002"
        )
        _add(sched, on_its_gpu)
        _add(sched, on_its_recording)
        assert sched.tick()
        assert _waiting_for(on_its_gpu) == ("gpu", "waiting for a GPU")
        assert _waiting_for(on_its_recording) == (
            "same_recording",
            "waiting for run_001, which runs detection on the same recording",
        )
    finally:
        queue_stand_in.stop(worker)
    assert sched.tick()
    assert _gpus_of(on_its_gpu) == [[0]] and _gpus_of(on_its_recording) == [[1]]
    # The entry itself is as it was written: nothing of it is settled here.
    assert _states_of(theirs) == ["running"]


def test_a_pid_of_an_entry_it_does_not_act_on_that_is_another_programs_now_holds_nothing(
    make, exp, monkeypatch, tmp_path
):
    """A live pid is believed by the run directory on its command line, as for every
    piece, and that is asked once: it starts a program, too slow for every tick."""
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0))
    theirs = queue_stand_in.job_entry(exp, run_id="an_01", gpus_wanted=1)
    # This process: alive, and no run directory of the entry is on its command line.
    _write_queue([_newer(theirs, state="running", gpus=[0], pid=os.getpid())])
    asked = []
    real = local.process_is_ours

    def process_is_ours(pid: int, mark: str) -> bool:
        asked.append((pid, mark))
        return real(pid, mark)

    monkeypatch.setattr(local, "process_is_ours", process_is_ours)
    sched = make()
    mine = queue_stand_in.job_entry(exp, run_id="an_02", gpus_wanted=1)
    _add(sched, mine)
    assert _gpus_of(mine) == [[0]]
    assert sched.tick() and sched.tick()
    mark = str(Path(theirs["experiment_dir"]) / "analysis" / "an_01")
    assert [each for each in asked if each[0] == os.getpid()] == [(os.getpid(), mark)]


def test_whatever_an_entry_it_does_not_act_on_holds_the_tick_goes_on(
    make, exp, monkeypatch, tmp_path
):
    """Members of another type, and members that are missing, in what is only read:
    the GPUs that are taken and the recordings that are worked on. What can be read
    of it still counts: the one whole number among a piece's ``gpus`` (``False`` is
    no GPU 0)."""
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0), gpu_readings.gpu(1))
    odd_piece = {
        "gpus": [False, "0", 1],
        "state": ["running"],
        "pid": "12",
        "recording_id": ["recording_001"],
    }
    # A live pid and a run directory, in an entry whose experiment folder is no text.
    no_folder = {"pid": os.getpid(), "run_dir": "runs/run_009", "state": "running"}
    odd = [
        "not an entry",
        {"id": "q00000a"},
        {"id": "q00000b", "steps": 5},
        {"id": "q00000c", "steps": ["a step", {"pieces": 7}]},
        {
            "id": "q00000d",
            "experiment_dir": 3,
            "steps": [{"module_id": {}, "pieces": ["a piece", {"gpus": 5}, no_folder]}],
        },
        {"id": "q00000e", "steps": [{"pieces": [odd_piece]}]},
    ]
    _write_entries(odd)
    sched = make()
    first = queue_stand_in.run_entry(exp, ("recording_001",), run_id="run_001")
    second = queue_stand_in.job_entry(exp, run_id="an_01", gpus_wanted=1)
    _add(sched, first)
    _add(sched, second)
    # GPU 1 is the odd piece's, GPU 0 the first entry's: the second waits.
    assert _gpus_of(first) == [[0]] and _gpus_of(second) == [[]]
    assert [row["use"] for row in _read()["gpus"]] == ["detail", "detail"]
    assert _read()["entries"][0] == "not an entry"
    assert sched.tick()


def _second_copy(tmp_path: Path, key: str = "b" * 16) -> dict:
    """The ``launch`` of a second stand-in copy of Detail's code: a folder that holds
    the facts file of the session's copy, under another key."""
    session = code_stand_in.session_copy()
    root = tmp_path / "copies" / key
    facts = Path("detail") / "_copy" / "build.yaml"
    (root / facts).parent.mkdir(parents=True)
    (root / facts).write_bytes((session.root / facts).read_bytes())
    return {
        **session.to_launch(runner_modules=()),
        "pythonpath": str(root),
        "code_key": key,
    }


def test_as_it_exits_it_starts_a_scheduler_from_the_copy_of_an_entry_it_does_not_know(
    make, exp, monkeypatch, tmp_path
):
    """Newer code that can run the entry. Never from its own copy: two schedulers
    would hand the entry back and forth for ever."""
    session = code_stand_in.session_copy()
    monkeypatch.setattr(code_copies, "current_copy", lambda: session)
    started = []
    monkeypatch.setattr(
        scheduler,
        "_start_scheduler",
        lambda folder, code: started.append((folder, code)) or 1,
    )
    monkeypatch.setenv(scheduler.IDLE_EXIT_ENV, "0")
    own = _unknown(queue_stand_in.job_entry(exp, run_id="an_01"), "kind chain")
    own["added_at"] = (
        "2026-12-20T00:00:00Z"  # added last, and named by this scheduler's copy
    )
    _write_queue([own])
    first = make()
    assert _read()["scheduler"]["code_key"] == session.key
    assert first.tick() is False and started == []

    older = _unknown(queue_stand_in.job_entry(exp, run_id="an_02"), "kind chain")
    older.update(
        added_at="2026-12-18T00:00:00Z", launch=_second_copy(tmp_path, "a" * 16)
    )
    newer = _unknown(queue_stand_in.job_entry(exp, run_id="an_03"), "kind chain")
    newer.update(
        added_at="2026-12-19T00:00:00Z", launch=_second_copy(tmp_path, "b" * 16)
    )
    _write_queue([older, newer, own])
    second = make()
    assert second.tick() is False
    ((folder, code),) = started
    assert folder == queue_store.queue_dir()
    assert code == CodeCopy.from_launch(newer["launch"]) and code.key == "b" * 16
    # It let go of the folder before it started the next one.
    assert not queue_store._lock_taken(queue_store.queue_dir() / "scheduler.lock")


# --------------------------------------------------------------------------- #
# handing out GPUs and slots
# --------------------------------------------------------------------------- #
def _gpus_of(entry: dict) -> list[list[int]]:
    return [piece["gpus"] for piece in _pieces(_entry(entry))]


def _states_of(entry: dict) -> list[str]:
    return [piece["state"] for piece in _pieces(_entry(entry))]


def test_gpus_go_in_queue_order_and_a_later_entry_gets_one_an_earlier_may_not_use(
    make, exp, monkeypatch, tmp_path
):
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0), gpu_readings.gpu(1))
    sched = make()
    assert _send(sched, "pause_queue")["ok"]
    # An old job that named no GPU is given GPU 0 only.
    first = queue_stand_in.run_entry(
        exp, ("recording_001", "recording_002"), run_id="run_001", allowed_gpus=[0]
    )
    second = queue_stand_in.run_entry(
        exp, ("recording_003",), run_id="run_002", allowed_gpus=[0]
    )
    third = queue_stand_in.run_entry(
        exp, ("recording_004",), run_id="run_003", allowed_gpus=[1]
    )
    for entry in (first, second, third):
        _add(sched, entry)
    assert _send(sched, "resume_queue")["ok"]
    assert _gpus_of(first) == [[0], []] and _states_of(first) == ["starting", "waiting"]
    assert _gpus_of(second) == [[]] and _waiting_for(second) == (
        "gpu",
        "waiting for a GPU",
    )
    assert _entry(second)["state"] == "waiting"
    assert _gpus_of(third) == [[1]]
    assert [row["use"] for row in _read()["gpus"]] == ["detail", "detail"]


def test_a_piece_takes_as_many_free_gpus_as_it_can_use_at_once(
    make, exp, monkeypatch, tmp_path
):
    gpu_readings.use(monkeypatch, tmp_path, *(gpu_readings.gpu(n) for n in range(3)))
    sched = make()
    two = queue_stand_in.job_entry(exp, run_id="an_01", gpus_wanted=2)
    three = queue_stand_in.job_entry(exp, run_id="an_02", gpus_wanted=3)
    _add(sched, two)
    _add(sched, three)
    assert _gpus_of(two) == [[0, 1]]
    assert _gpus_of(three) == [[2]]  # fewer than it could use, and fixed from here on
    # The grant a single job's worker is given: the GPUs by UUID, and by number.
    env = sched.starts.calls[0].kwargs["env"]
    assert (
        env["CUDA_VISIBLE_DEVICES"] == f"{gpu_readings.uuid(0)},{gpu_readings.uuid(1)}"
    )
    assert env["DETAIL_GPUS"] == "0,1"


def test_which_free_gpu_is_given_first(make, exp, monkeypatch, tmp_path):
    """One no interactive tool has memory on, then the one with the most free memory,
    then the lowest number."""
    tool = os.getpid()
    gpu_readings.use(
        monkeypatch,
        tmp_path,
        gpu_readings.gpu(0, used=3 * GIB, processes=((tool, 3 * GIB),)),
        gpu_readings.gpu(1, used=2 * GIB),
        gpu_readings.gpu(2, used=1 * GIB),
        gpu_readings.gpu(3, used=1 * GIB),
    )
    sched = make()
    hello = {"pid": tool, "create_time": processes.process_start(tool), "kind": "app"}
    assert _send(sched, "hello", hello)["ok"]
    given = []
    for n in range(4):
        entry = queue_stand_in.job_entry(exp, run_id=f"an_0{n}", gpus_wanted=1)
        _add(sched, entry)
        given.append(_gpus_of(entry)[0])
    assert given == [[2], [3], [1], [0]]


def test_work_without_a_gpu_runs_in_the_slots_and_goes_on_when_the_gpus_cannot_be_read(
    make, exp, monkeypatch, tmp_path
):
    gpu_readings.use(
        monkeypatch, tmp_path, state="unreadable", error="Driver Not Loaded"
    )
    sched = make()
    assert _read()["gpu_reading"] == {
        "state": "unreadable",
        "error": "Driver Not Loaded",
    }
    jobs = [queue_stand_in.job_entry(exp, run_id=f"an_0{n}") for n in range(3)]
    for job in jobs:
        _add(sched, job)
    assert [_states_of(job) for job in jobs] == [["running"], ["running"], ["waiting"]]
    assert _waiting_for(jobs[2]) == (
        "cpu_slot",
        "waiting for a free slot (2 runs without a GPU are running)",
    )
    on_gpu = queue_stand_in.job_entry(exp, run_id="an_09", gpus_wanted=1)
    _add(sched, on_gpu)
    assert _waiting_for(on_gpu) == (
        "gpus_unreadable",
        "waiting: Detail cannot read this computer's GPUs (Driver Not Loaded)",
    )
    assert _send(sched, "set", {"cpu_slots": 3})["ok"]
    assert _states_of(jobs[2]) == ["running"]


def test_with_no_nvidia_driver_gpu_work_waits_and_says_why(make, exp):
    sched = make()  # the suite's computer: no NVIDIA driver library
    entry = queue_stand_in.job_entry(exp, gpus_wanted=1)
    _add(sched, entry)
    assert _waiting_for(entry) == (
        "gpus_unreadable",
        "waiting: Detail cannot read this computer's GPUs "
        "(no NVIDIA driver library (NVML) was found)",
    )
    assert _entry(entry)["status_text"] == _waiting_for(entry)[1]


def test_one_piece_per_recording_and_module_at_a_time(make, exp, monkeypatch, tmp_path):
    gpu_readings.use(monkeypatch, tmp_path, *(gpu_readings.gpu(n) for n in range(4)))
    sched = make()
    first = queue_stand_in.run_entry(exp, ("recording_001",), run_id="run_001")
    again = queue_stand_in.run_entry(
        exp, ("recording_001", "recording_002"), run_id="run_002"
    )
    other_module = queue_stand_in.run_entry(
        exp, ("recording_001",), run_id="run_003", module_id="tracking", gpus_wanted=0
    )
    same_module = queue_stand_in.run_entry(
        exp, ("recording_001",), run_id="run_004", module_id="tracking", gpus_wanted=0
    )
    for entry in (first, again, other_module, same_module):
        _add(sched, entry)
    assert _states_of(first) == ["starting"]
    # The second detection run waits for the first on that recording, and goes on
    # with its other recording meanwhile.
    assert _states_of(again) == ["waiting", "starting"]
    assert _waiting_for(again) == (
        "same_recording",
        "waiting for run_001, which runs detection on the same recording",
    )
    assert _states_of(other_module) == ["starting"]
    # Two tracking runs on one recording wait on each other, whatever each reads.
    assert _waiting_for(same_module) == (
        "same_recording",
        "waiting for run_003, which runs tracking on the same recording",
    )
    # Pieces with no recording wait on no other piece: two single jobs of one kind,
    # and a stage of one distill beside the same stage of another.
    jobs = [
        queue_stand_in.job_entry(
            exp, run_id=f"model_00{n}", kind="model", module_id="train"
        )
        for n in (1, 2)
    ]
    stages = (("label", None, 0), ("train", None, 0))
    distills = [
        queue_stand_in.run_entry(
            exp,
            run_id=f"distill_00{n}",
            module_id="distill",
            entry_kind="distill",
            pieces=stages,
        )
        for n in (1, 2)
    ]
    assert _send(sched, "set", {"cpu_slots": 16})["ok"]
    for entry in (*jobs, *distills):
        _add(sched, entry)
    assert [_states_of(job) for job in jobs] == [["running"], ["running"]]
    assert [_states_of(each) for each in distills] == [
        ["starting"] * 2,
        ["starting"] * 2,
    ]


def test_the_macs_one_gpu_is_given_to_one_piece_at_a_time(
    make, exp, monkeypatch, tmp_path
):
    mps = {
        "index": 0,
        "uuid": "mps",
        "name": "Apple GPU",
        "memory_total_bytes": 0,
        "memory_used_bytes": 0,
        "display_memory_bytes": None,
        "compute_processes": [],
    }
    gpu_readings.use(monkeypatch, tmp_path, mps, state="skipped")
    sched = make()
    assert _read()["gpus"] == [
        {
            "index": 0,
            "uuid": "mps",
            "name": "Apple GPU",
            "memory_gb": None,
            "memory_used_gb": None,
            "use": "free",
            "other_pids": [],
        }
    ]
    first = queue_stand_in.job_entry(
        exp, run_id="an_01", gpus_wanted=1, allowed_gpus=["mps"]
    )
    second = queue_stand_in.job_entry(
        exp, run_id="an_02", gpus_wanted=1, allowed_gpus=["mps"]
    )
    _add(sched, first)
    _add(sched, second)
    assert _gpus_of(first) == [[0]] and _states_of(first) == ["running"]
    assert _waiting_for(second) == ("gpu", "waiting for a GPU")
    # Nothing about a GPU is set in the worker's environment there.
    env = sched.starts.calls[0].kwargs["env"]
    assert "CUDA_VISIBLE_DEVICES" not in env and "DETAIL_GPUS" not in env


def test_details_own_processes_are_looked_up_only_where_a_listed_one_has_a_figure(
    make, monkeypatch, tmp_path
):
    """Whose memory is whose changes a GPU's use only where the driver gives a listed
    process a memory figure. A Windows desktop lists programs with no figure in every
    reading: the look at every process of the computer is then left out."""
    no_figure = gpu_readings.gpu(0, used=GIB, processes=((_free_pid(), None),))
    reading = gpu_readings.use(monkeypatch, tmp_path, no_figure)
    sched = make()
    looks = []
    own_pids = sched._own_pids
    monkeypatch.setattr(sched, "_own_pids", lambda: looks.append(1) or own_pids())
    assert sched.tick()
    assert looks == [] and _read()["gpus"][0]["use"] == "free"
    # With a figure, it is asked: the figure is taken off only when the process is ours.
    mine, other = os.getpid(), _free_pid()
    gpu_readings.write(
        reading,
        gpu_readings.gpu(0, used=40 * GIB, processes=((mine, 30 * GIB), (other, None))),
    )
    _reread_gpus(sched)
    assert sched.tick()
    assert looks == [1] and _read()["gpus"][0]["use"] == "other"


def test_details_own_processes_are_found_without_asking_each_one_for_its_parent(
    make, monkeypatch
):
    """On Windows the parent of one process is read off the whole list of processes, so
    asking each of 880 took one tick 18 seconds. One look finds every descendant."""
    sched = make()
    child = subprocess.Popen(
        [child_python.interpreter(), "-c", "import time; time.sleep(60)"],
        stdin=subprocess.DEVNULL,
        **local.new_process_group_kwargs(),
    )
    asked = []
    ppid = psutil.Process.ppid
    monkeypatch.setattr(
        psutil.Process, "ppid", lambda self: asked.append(self.pid) or ppid(self)
    )
    try:
        assert {os.getpid(), child.pid} <= sched._own_pids()
    finally:
        local._kill_tree(child.pid, force=True)
        child.wait(timeout=60)
    assert asked == []


def test_start_anyway_starts_on_the_gpu_it_named(make, exp, monkeypatch, tmp_path):
    """Two GPUs are in use by other programs. The one the waiting text and the question
    name is the one the run would be given, and the only one it may take: the user was
    told of that program, and of no other."""
    held = _free_pid()

    def readings(first: int, second: int) -> None:
        gpu_readings.use(
            monkeypatch,
            tmp_path,
            *(
                gpu_readings.gpu(index, used=gib * GIB, processes=((held, gib * GIB),))
                for index, gib in ((0, first), (1, second))
            ),
        )

    readings(40, 10)
    sched = make()
    entry = queue_stand_in.job_entry(exp, gpus_wanted=1)
    _add(sched, entry)
    assert _waiting_for(entry) == (
        "gpu_other",
        "waiting for GPU 1, in use by another program",
    )
    assert _entry(entry)["start_anyway_gpu"] == 1
    assert queue_store.why_not_started_anyway(_read(), _entry(entry)) is None
    # The other program on GPU 1 grew since the question was asked.
    readings(20, 40)
    _reread_gpus(sched)
    assert _send(sched, "start_anyway", {"entry_id": entry["id"], "gpu": 1})["ok"]
    assert _pieces(_entry(entry))[0]["gpus"] == [1]


def test_start_anyway_passes_over_no_pause(make, exp, monkeypatch, tmp_path):
    """One rule says whether it applies, for the scheduler and for whoever asks first."""
    used = ((_free_pid(), 20 * GIB),)
    gpu_readings.use(
        monkeypatch, tmp_path, gpu_readings.gpu(0, used=20 * GIB, processes=used)
    )
    sched = make()
    entry = queue_stand_in.job_entry(exp, gpus_wanted=1, label="training")
    _add(sched, entry)
    for pause, resume, body, text in (
        ("pause_queue", "resume_queue", {}, "The queue is paused. Resume it first."),
        (
            "pause_entry",
            "resume_entry",
            {"entry_id": entry["id"]},
            "training is paused. Resume it first.",
        ),
    ):
        assert _send(sched, pause, body)["ok"]
        answer = _send(sched, "start_anyway", {"entry_id": entry["id"]})
        assert (answer["ok"], answer["message"]) == (False, text)
        assert queue_store.why_not_started_anyway(_read(), _entry(entry)) == text
        assert _send(sched, resume, body)["ok"]
    assert _send(sched, "start_anyway", {"entry_id": entry["id"]})["ok"]


def test_a_paused_run_with_a_recording_at_work_says_running(make, exp):
    """Its waiting recordings are held back; the run is no waiting one."""
    sched = make()
    entry = queue_stand_in.run_entry(
        exp, ("recording_001", "recording_002"), gpus_wanted=0
    )
    assert _send(sched, "set", {"cpu_slots": 1})["ok"]
    _add(sched, entry)
    assert _send(sched, "pause_entry", {"entry_id": entry["id"]})["ok"]
    held = _entry(entry)
    assert (held["state"], held["paused"]) == ("running", True)


def test_a_gpu_another_program_uses_is_not_given_until_the_user_says_start_anyway(
    make, exp, monkeypatch, tmp_path
):
    busy = gpu_readings.gpu(0, used=20 * GIB, processes=((_free_pid(), 20 * GIB),))
    reading = gpu_readings.use(monkeypatch, tmp_path, busy)
    sched = make()
    row = _read()["gpus"][0]
    assert row["use"] == "other" and row["other_pids"] == [
        busy["compute_processes"][0]["pid"]
    ]
    first = queue_stand_in.job_entry(
        exp, run_id="an_01", gpus_wanted=1, label="training"
    )
    second = queue_stand_in.job_entry(exp, run_id="an_02", gpus_wanted=1)
    without_gpu = queue_stand_in.job_entry(exp, run_id="an_03", label="export")
    for entry in (first, second, without_gpu):
        _add(sched, entry)
    text = "waiting for GPU 0, in use by another program"
    assert _waiting_for(first) == _waiting_for(second) == ("gpu_other", text)
    # Only for an entry that waits for such a GPU.
    answer = _send(sched, "start_anyway", {"entry_id": without_gpu["id"]})
    assert (answer["ok"], answer["message"]) == (
        False,
        "export is not waiting for a GPU that another program is using.",
    )
    assert _send(sched, "start_anyway", {"entry_id": first["id"]})["ok"]
    assert _entry(first)["use_busy_gpus"] is True and _gpus_of(first) == [[0]]
    # Still one Detail piece per GPU: the second entry waits for it, as for any GPU.
    assert _waiting_for(second) == ("gpu", "waiting for a GPU")
    assert "use_busy_gpus" not in _entry(second)
    # It is the scheduler's key, never the sender's: a retry is a new entry without it.
    assert "use_busy_gpus" not in queue_stand_in.job_entry(exp)
    # On Windows nothing of Detail's can be told from another program's: the text
    # says so while an interactive tool is listed.
    monkeypatch.setattr(scheduler, "_on_windows", lambda: True)
    mine = {
        "pid": os.getpid(),
        "create_time": processes.process_start(os.getpid()),
        "kind": "app",
    }
    assert _send(sched, "hello", mine)["ok"]
    done = {
        "entry_id": first["id"],
        "step": 1,
        "key": "job",
        "status": "complete",
        "error": None,
    }
    worker = _pieces(_entry(first))[0]["pid"]
    assert _send(sched, "finished", done)["ok"]
    _process_ends(sched, worker)
    assert sched.tick()
    assert _waiting_for(second) == ("gpu_other", text + " or by Detail's own tools")
    # The other program ends: the GPU is free, and given.
    gpu_readings.write(reading, gpu_readings.gpu(0))
    _reread_gpus(sched)
    assert sched.tick() and _gpus_of(second) == [[0]]


# --------------------------------------------------------------------------- #
# a GPU stays taken until the process that was on it is gone
# --------------------------------------------------------------------------- #
def _one_gpu_in_use_by(path: Path, pid: int | None) -> None:
    """The reading of one 11 GB GPU: 9 GB of it used by ``pid``, or none of it."""
    if pid is None:
        gpu_readings.write(path, gpu_readings.gpu(0, total=11 * GIB, used=0))
        return
    held = ((pid, 9 * GIB),)
    gpu_readings.write(
        path, gpu_readings.gpu(0, total=11 * GIB, used=9 * GIB, processes=held)
    )


def test_a_cancelled_runs_gpu_is_not_given_while_its_worker_still_uses_it(
    make, exp, monkeypatch, tmp_path
):
    """A worker the scheduler started is its child, so the memory it holds is
    Detail's own and never reads as another program's. Once its entry has left, only
    the scheduler's own count keeps its GPU from the next piece."""
    path = gpu_readings.use(
        monkeypatch, tmp_path, gpu_readings.gpu(0, total=11 * GIB, used=0)
    )
    sched = make()
    a = queue_stand_in.job_entry(exp, run_id="an_01", gpus_wanted=1, label="A")
    b = queue_stand_in.job_entry(exp, run_id="an_02", gpus_wanted=1, label="B")
    piece_a = _add(sched, a)["steps"][0]["pieces"][0]
    _one_gpu_in_use_by(path, piece_a["pid"])
    _reread_gpus(sched)
    assert _add(sched, b)["steps"][0]["pieces"][0]["state"] == "waiting"
    assert _send(sched, "cancel", {"entry_id": a["id"]})["ok"]
    assert _entry(a) is None
    assert _entry(b)["steps"][0]["pieces"][0]["state"] == "waiting"
    # It waits tick after tick, and says for which process: no entry names it now.
    assert sched.tick() and _states_of(b) == ["waiting"]
    assert _waiting_for(b) == _leaving(0, piece_a["pid"])
    assert _read()["gpus"][0]["use"] == "detail"
    # The caller stopped the worker: the hand-out of the next tick gives its GPU.
    _process_ends(sched, piece_a["pid"])
    _one_gpu_in_use_by(path, None)
    _reread_gpus(sched)
    assert sched.tick() and _gpus_of(b) == [[0]]
    assert _entry(b)["waiting_for"] is None


def test_a_finished_pieces_gpu_is_not_given_until_its_process_is_gone(
    make, exp, monkeypatch, tmp_path
):
    """A worker reports ``finished`` and then exits: between the two it still holds
    the GPU's memory."""
    path = gpu_readings.use(
        monkeypatch, tmp_path, gpu_readings.gpu(0, total=11 * GIB, used=0)
    )
    sched = make()
    a = queue_stand_in.job_entry(exp, run_id="an_01", gpus_wanted=1)
    b = queue_stand_in.job_entry(exp, run_id="an_02", gpus_wanted=1)
    worker = _add(sched, a)["steps"][0]["pieces"][0]["pid"]
    _one_gpu_in_use_by(path, worker)
    _reread_gpus(sched)
    _add(sched, b)
    done = {"entry_id": a["id"], "step": 1, "key": "job", "status": "complete"}
    assert _send(sched, "finished", done)["ok"]
    assert _entry(a) is None  # a single job leaves at its finished
    assert _states_of(b) == ["waiting"]
    assert _waiting_for(b) == _leaving(0, worker)
    _process_ends(sched, worker)
    _one_gpu_in_use_by(path, None)
    _reread_gpus(sched)
    assert sched.tick() and _gpus_of(b) == [[0]]


def test_a_reading_older_than_its_process_end_does_not_make_a_gpu_another_programs(
    make, exp, monkeypatch, tmp_path
):
    """The GPUs are read every two seconds and looked at every half second, so the
    tick that finds a worker gone still has a reading that lists it. In that reading
    its memory is Detail's own: the GPU is free and given at once, and the piece that
    waited is never told that another program uses it."""
    path = gpu_readings.use(
        monkeypatch, tmp_path, gpu_readings.gpu(0, total=11 * GIB, used=0)
    )
    sched = make()
    a = queue_stand_in.job_entry(exp, run_id="an_01", gpus_wanted=1)
    b = queue_stand_in.job_entry(exp, run_id="an_02", gpus_wanted=1)
    worker = _add(sched, a)["steps"][0]["pieces"][0]["pid"]
    _one_gpu_in_use_by(path, worker)
    _reread_gpus(sched)
    _add(sched, b)
    done = {"entry_id": a["id"], "step": 1, "key": "job", "status": "complete"}
    assert _send(sched, "finished", done)["ok"]
    assert _waiting_for(b) == _leaving(0, worker)
    _process_ends(sched, worker)
    assert sched.tick()  # with the reading that was taken while the worker ran
    assert _gpus_of(b) == [[0]]
    assert _read()["gpus"][0]["other_pids"] == []


def test_a_reading_taken_just_after_its_process_end_does_not_either(
    make, exp, monkeypatch, tmp_path
):
    """A process reads as gone from the moment its first thread has ended, and the
    driver lists it, with its memory, until that memory is given back: a quarter of a
    second later for 4.3 GB on a real GPU. A reading taken in between is still read
    with that memory as Detail's own. One taken ``GONE_GPU_PROCESS_S`` later is not:
    a pid it lists is another program's by then."""
    path = gpu_readings.use(
        monkeypatch, tmp_path, gpu_readings.gpu(0, total=11 * GIB, used=0)
    )
    sched = make()
    a = queue_stand_in.job_entry(exp, run_id="an_01", gpus_wanted=1)
    worker = _add(sched, a)["steps"][0]["pieces"][0]["pid"]
    _one_gpu_in_use_by(path, worker)
    _reread_gpus(sched)
    done = {"entry_id": a["id"], "step": 1, "key": "job", "status": "complete"}
    assert _send(sched, "finished", done)["ok"]
    _process_ends(sched, worker)
    assert sched.tick()  # finds the worker gone
    _reread_gpus(sched)  # a reading that began after that, and still lists it
    assert sched.tick()
    gpu = _read()["gpus"][0]
    assert (gpu["use"], gpu["other_pids"]) == ("free", [])
    monkeypatch.setattr(scheduler, "GONE_GPU_PROCESS_S", 0.0)  # as if that long later
    _reread_gpus(sched)
    assert sched.tick()
    gpu = _read()["gpus"][0]
    assert (gpu["use"], gpu["other_pids"]) == ("other", [worker])


def test_a_piece_that_started_and_ended_between_two_ticks_keeps_its_gpu_as_well(
    make, exp, monkeypatch, tmp_path
):
    """Its ``started`` and its run's ``step_done`` are read in one tick: the worker's
    pid is known for the length of one request, and its GPU still waits for it."""
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0))
    sched = make()
    run = queue_stand_in.run_entry(exp, ("recording_001",))
    job = queue_stand_in.job_entry(exp, gpus_wanted=1)
    _add(sched, run)
    _add(sched, job)
    (coordinator,) = sched.starts.calls
    worker = queue_stand_in.sleeper(tmp_path)
    try:
        piece = {"entry_id": run["id"], "step": 1, "key": "recording_001"}
        queue_store.send_request("started", {**piece, "pid": worker.pid})
        _send(sched, "step_done", {"entry_id": run["id"], "step": 1, "status": "x"})
        assert _entry(run) is None and _states_of(job) == ["waiting"]
        _process_ends(sched, coordinator.proc.pid)
        assert sched.tick() and _states_of(job) == ["waiting"]
    finally:
        queue_stand_in.stop(worker)
    assert sched.tick() and _gpus_of(job) == [[0]]


def test_a_cancelled_runs_gpu_waits_for_the_coordinator_of_a_piece_with_no_worker_yet(
    make, exp, monkeypatch, tmp_path
):
    """A piece that was given its GPU and has reported no worker: its coordinator may
    have started one. The GPU waits until that coordinator is gone."""
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0))
    sched = make()
    run = queue_stand_in.run_entry(exp, ("recording_001",))
    job = queue_stand_in.job_entry(exp, gpus_wanted=1)
    (piece,) = _pieces(_add(sched, run))
    assert (piece["state"], piece["gpus"], piece["pid"]) == ("starting", [0], None)
    _add(sched, job)
    assert _send(sched, "cancel", {"entry_id": run["id"]})["ok"]
    assert _entry(run) is None and _states_of(job) == ["waiting"]
    _process_ends(sched, piece["coordinator_pid"])
    assert sched.tick() and _gpus_of(job) == [[0]]


def test_a_remembered_pid_that_now_belongs_to_another_process_keeps_no_gpu(
    make, exp, monkeypatch, tmp_path
):
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0))
    sched = make()
    # This process's pid, remembered as a process that started an hour before it.
    started = processes.process_start(os.getpid()) - 3600
    sched._gpu_processes[os.getpid()] = (started, frozenset({0}))
    job = queue_stand_in.job_entry(exp, gpus_wanted=1)
    _add(sched, job)
    assert _gpus_of(job) == [[0]] and os.getpid() not in sched._gpu_processes


def _pid_is_another_programs_now(patched, pid: int) -> None:
    """Make ``pid`` read as a pid the system gave to a later program: it started an
    hour after the process the scheduler knew, and its command line holds no run
    directory. Windows gives a pid out again quickly."""
    real_start, real_ours = processes.process_start, local.process_is_ours
    patched.setattr(
        processes,
        "process_start",
        lambda each: real_start(each) + 3600 if each == pid else real_start(each),
    )
    patched.setattr(
        local,
        "process_is_ours",
        lambda each, mark: each != pid and real_ours(each, mark),
    )


def test_a_running_pieces_pid_that_is_another_programs_by_the_next_tick_keeps_no_gpu(
    make, exp, monkeypatch, tmp_path
):
    """Between two ticks a worker ends and its pid is another program's. The note at
    the start of the tick must not take that program's start for the worker's: the
    GPU would then stay taken for as long as that program runs."""
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0))
    sched = make()
    a = queue_stand_in.job_entry(exp, run_id="an_01", gpus_wanted=1)
    pid = _pieces(_add(sched, a))[0]["pid"]
    assert sched.tick() and pid in sched._gpu_processes
    with monkeypatch.context() as patched:
        _pid_is_another_programs_now(patched, pid)
        assert sched.tick()
        assert _entry(a) is None and pid not in sched._gpu_processes
        b = queue_stand_in.job_entry(exp, run_id="an_02", gpus_wanted=1)
        _add(sched, b)
        assert _gpus_of(b) == [[0]]


def test_a_noted_start_is_never_replaced_by_the_start_of_another_process(
    make, exp, monkeypatch, tmp_path
):
    """A worker whose piece gives no run directory to ask its command line for: a
    live pid is all the scheduler has, so it believes the later program too. The
    start that was noted for the worker stays the one its GPU is kept for."""
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0))
    sched = make()
    run = queue_stand_in.run_entry(exp, ("recording_001", "recording_002"))
    _add(sched, run)
    worker = queue_stand_in.sleeper(tmp_path)
    try:
        piece = {"entry_id": run["id"], "step": 1, "key": "recording_001"}
        assert _send(sched, "started", {**piece, "pid": worker.pid})["ok"]
        noted = sched._gpu_processes[worker.pid]
        with monkeypatch.context() as patched:
            _pid_is_another_programs_now(patched, worker.pid)
            done = {**piece, "status": "complete"}
            assert _send(sched, "finished", done)["ok"]
            assert worker.pid not in sched._gpu_processes
            assert _gpus_of(run) == [[0], [0]]
        assert noted[1] == frozenset({0})
    finally:
        queue_stand_in.stop(worker)


def test_a_coordinators_pid_that_is_another_programs_keeps_no_gpu_for_a_run_that_left(
    make, exp, monkeypatch, tmp_path
):
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0))
    sched = make()
    run = queue_stand_in.run_entry(exp, ("recording_001",))
    job = queue_stand_in.job_entry(exp, gpus_wanted=1)
    (piece,) = _pieces(_add(sched, run))
    _add(sched, job)
    assert sched.tick() and _states_of(job) == ["waiting"]
    with monkeypatch.context() as patched:
        _pid_is_another_programs_now(patched, piece["coordinator_pid"])
        assert _send(sched, "cancel", {"entry_id": run["id"]})["ok"]
        assert _gpus_of(job) == [[0]] and sched._gpu_processes.keys() <= {
            _pieces(_entry(job))[0]["pid"]
        }


def test_a_gpu_another_piece_has_explains_a_wait_before_one_a_leaving_process_is_on(
    make, exp, monkeypatch, tmp_path
):
    """``gpu_leaving`` is said only when no piece has any GPU the waiting piece could
    be given: while one does, the wait is the ordinary one."""
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0), gpu_readings.gpu(1))
    sched = make()
    first, second, waits = (
        queue_stand_in.job_entry(exp, run_id=f"an_0{n}", gpus_wanted=1)
        for n in (1, 2, 3)
    )
    workers = [_pieces(_add(sched, entry))[0]["pid"] for entry in (first, second)]
    _add(sched, waits)
    assert _gpus_of(first) == [[0]] and _gpus_of(second) == [[1]]
    assert _waiting_for(waits) == ("gpu", "waiting for a GPU")
    done = {"step": 1, "key": "job", "status": "complete"}
    assert _send(sched, "finished", {"entry_id": first["id"], **done})["ok"]
    # GPU 0 is kept for the first job's worker, and the second job still has GPU 1.
    assert _waiting_for(waits) == ("gpu", "waiting for a GPU")
    assert _send(sched, "finished", {"entry_id": second["id"], **done})["ok"]
    # No piece has either now: the lowest-numbered GPU, and the process on it.
    assert _waiting_for(waits) == _leaving(0, workers[0])
    _process_ends(sched, workers[0])
    assert sched.tick() and _gpus_of(waits) == [[0]]
    assert _entry(waits)["waiting_for"] is None


def test_the_log_says_how_each_process_the_scheduler_started_ended(make, exp):
    """On Windows a job's worker once stopped between its result and its last status,
    with no traceback in its log and no crash recorded, and nothing said how: the
    scheduler ended its piece and forgot the process. Whether it returned, was killed
    or crashed is its exit code, which only its starter can read."""
    sched = make()
    entry = queue_stand_in.job_entry(exp, run_id="an_01")
    worker = _pieces(_add(sched, entry))[0]["pid"]
    said = f"{entry['id']}: detail.executor.worker ({worker}) "
    assert sched.tick()
    assert not [line for line in sched.lines if line.startswith(said)]
    _process_ends(sched, worker)  # killed outright
    assert sched.tick() and sched.tick()
    how = "ended with exit code 1" if os.name == "nt" else "was ended by signal 9"
    assert [line for line in sched.lines if line.startswith(said)] == [said + how]


@pytest.mark.parametrize(
    "code, text",
    [
        (0, "ended with exit code 0"),
        (15, "ended with exit code 15"),
        (-9, "was ended by signal 9"),
        (3221225477, "ended with exit code 3221225477 (0xC0000005)"),
    ],
)
def test_how_a_process_ended_reads_as_a_signal_a_code_or_a_windows_status(code, text):
    assert scheduler._exit_text(code) == text


# --------------------------------------------------------------------------- #
# starting a process
# --------------------------------------------------------------------------- #
def test_what_a_single_jobs_worker_is_started_with(make, exp, monkeypatch, tmp_path):
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0), gpu_readings.gpu(1))
    sched = make()
    entry = queue_stand_in.job_entry(
        exp,
        run_id="model_002",
        run_dir="models/model_002",
        gpus_wanted=1,
        allowed_gpus=[1],
        launch_=queue_stand_in.launch(("a.runner", "b.runner")),
    )
    monkeypatch.setenv("ONLY_THE_LAUNCHER_HAS_THIS", "1")
    queue_store.write_launch_env(entry["id"])
    monkeypatch.delenv("ONLY_THE_LAUNCHER_HAS_THIS")
    seen = []
    sched.starts.before = lambda module, args, kwargs: seen.append(
        queue_stand_in.piece_of(_read(), entry["id"])
    )
    listed = _add(sched, entry)
    (start,) = sched.starts.calls
    run_dir = Path(entry["experiment_dir"]) / "models" / "model_002"
    assert (start.module, start.args) == ("detail.executor.worker", [str(run_dir)])
    assert set(start.kwargs) == {
        "code",
        "experiment_dir",
        "runner_modules",
        "log_path",
        "base_env",
        "env",
    }
    assert start.kwargs["code"] == CodeCopy.from_launch(entry["launch"])
    assert (
        start.kwargs["experiment_dir"]
        == entry["experiment_dir"]
        == queue_store.experiment_key(exp)
    )
    assert start.kwargs["runner_modules"] == ["a.runner", "b.runner"]
    assert start.kwargs["log_path"] == run_dir / "worker.log"
    # The environment starts from the launcher's, kept at the add, not from this one.
    assert start.kwargs["base_env"] == queue_store.read_launch_env(entry["id"])
    assert start.kwargs["base_env"]["ONLY_THE_LAUNCHER_HAS_THIS"] == "1"
    assert start.kwargs["env"] == {
        "DETAIL_QUEUE_DIR": str(queue_store.queue_dir()),
        "DETAIL_QUEUE_ENTRY": entry["id"],
        "DETAIL_QUEUE_STEP": "1",
        "DETAIL_QUEUE_PIECE": "job",
        "CUDA_VISIBLE_DEVICES": gpu_readings.uuid(1),
        "DETAIL_GPUS": "1",
    }
    # Written before the start: the piece was `starting`, with its GPU, and no pid.
    (before,) = seen
    assert (before["state"], before["gpus"], before["pid"]) == ("starting", [1], None)
    assert isinstance(before["granted_at"], str)
    piece = _pieces(listed)[0]
    assert (piece["state"], piece["pid"], piece["run_dir"]) == (
        "running",
        start.proc.pid,
        "models/model_002",
    )
    assert isinstance(piece["started_at"], str) and piece["coordinator_pid"] is None
    assert listed["state"] == "running" and listed["waiting_for"] is None
    # The file goes when the entry leaves the queue.
    env_file = queue_store.queue_dir() / "env" / f"{entry['id']}.json"
    assert env_file.exists()
    done = {
        "entry_id": entry["id"],
        "step": 1,
        "key": "job",
        "status": "complete",
        "error": None,
    }
    assert _send(sched, "finished", done)["ok"]
    assert _entry(entry) is None and not env_file.exists()


@pytest.mark.parametrize(
    "entry_kind, module, folder",
    [
        ("run", "detail.executor.coordinator", "runs"),
        ("distill", "detail.executor.distill_coordinator", "distill"),
    ],
)
def test_what_a_coordinator_is_started_with_once_for_its_entry(
    make, exp, monkeypatch, tmp_path, entry_kind, module, folder
):
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0), gpu_readings.gpu(1))
    sched = make()
    pieces = (
        (("label", None, 1), ("train", None, 1)) if entry_kind == "distill" else None
    )
    monkeypatch.setenv("ONLY_THE_LAUNCHER_HAS_THIS", "1")
    entry = queue_stand_in.run_entry(
        exp,
        ("recording_001", "recording_002"),
        run_id="r_007",
        entry_kind=entry_kind,
        pieces=pieces,
    )
    monkeypatch.delenv("ONLY_THE_LAUNCHER_HAS_THIS")
    monkeypatch.setenv("ONLY_THE_SCHEDULER_HAS_THIS", "1")
    listed = _add(sched, entry)
    (start,) = sched.starts.calls  # one, though two pieces were given a GPU
    run_dir = Path(entry["experiment_dir"]) / folder / "r_007"
    assert (start.module, start.args) == (module, [str(run_dir)])
    assert start.kwargs["code"] == CodeCopy.from_launch(entry["launch"])
    assert start.kwargs["log_path"] == run_dir / "coordinator.log"
    assert start.kwargs["experiment_dir"] == entry["experiment_dir"]
    # A coordinator reads what its pieces were given in queue.json: no grant here.
    assert start.kwargs["env"] == {
        "DETAIL_QUEUE_DIR": str(queue_store.queue_dir()),
        "DETAIL_QUEUE_ENTRY": entry["id"],
        "DETAIL_QUEUE_STEP": "1",
    }
    # The environment its launch saved, as the file holds it, and not this process's.
    given = start.kwargs["base_env"]
    assert given == queue_store.read_launch_env(entry["id"])
    assert given["ONLY_THE_LAUNCHER_HAS_THIS"] == "1"
    assert "ONLY_THE_SCHEDULER_HAS_THIS" not in given
    assert not any("saved environment" in line for line in sched.lines)
    assert _read()["not_started"] == []
    assert [(p["state"], p["pid"], p["coordinator_pid"]) for p in _pieces(listed)] == [
        ("starting", None, start.proc.pid)
    ] * 2
    assert sched.tick() and len(sched.starts.calls) == 1


def test_an_entry_whose_copy_is_gone_starts_nothing(make, exp, ended, tmp_path):
    sched = make()
    gone = {
        **queue_stand_in.launch(),
        "pythonpath": str(tmp_path / "gone"),
        "code_key": "c" * 16,
    }
    job = queue_stand_in.job_entry(exp, launch_=gone)
    run = queue_stand_in.run_entry(
        exp, ("recording_001", "recording_002"), gpus_wanted=0
    )
    run["launch"] = dict(gone)
    assert _add(sched, job) is None and _add(sched, run) is None
    text = _COPY_MISSING.format(key="c" * 16)
    # Every piece of the run's step that had not started, with it.
    assert ended == [
        ("job", "failed", text),
        ("recording_001", "failed", text),
        ("recording_002", "failed", text),
    ]
    assert sched.starts.calls == []
    assert any(text in line for line in sched.lines)


def test_a_process_that_cannot_be_started_fails_its_piece(make, exp, ended):
    sched = make()
    sched.starts.refuse = FileNotFoundError(2, "No such file or directory")
    assert _add(sched, queue_stand_in.job_entry(exp)) is None
    assert ended == [
        (
            "job",
            "failed",
            "the process could not be started: [Errno 2] No such file or directory",
        )
    ]


def test_the_reason_a_process_could_not_be_started_holds_no_path(make, exp, ended):
    """It is copied into the run's record, and the system's own text ends with the whole
    path, with the account's name in it. ``scheduler.log`` keeps that."""
    sched = make()
    sched.starts.refuse = FileNotFoundError(
        2, "No such file or directory", "/home/someone/venv/bin/python"
    )
    assert _add(sched, queue_stand_in.job_entry(exp)) is None
    assert ended == [
        (
            "job",
            "failed",
            "the process could not be started: [Errno 2] No such file or directory",
        )
    ]
    assert any("/home/someone/venv" in line for line in sched.lines)


@pytest.mark.parametrize(
    "file", ["missing", "unreadable", "no variables member", "no variable in it"]
)
@pytest.mark.parametrize("entry_kind", ["job", "run"])
def test_an_entry_whose_saved_environment_is_missing_starts_nothing(
    make, exp, ended, monkeypatch, entry_kind, file
):
    """Every launch saves its environment before its ``add``. With no such file the
    scheduler's own is that of whatever launch started it: the run is not started
    with it, less its secrets or not."""
    monkeypatch.setenv("ONLY_THE_SCHEDULER_HAS_THIS", "1")
    sched = make()
    if entry_kind == "job":
        entry = queue_stand_in.job_entry(exp)
    else:
        entry = queue_stand_in.run_entry(exp, ("recording_001",), gpus_wanted=0)
    path = queue_stand_in.env_file(entry)
    assert queue_store.read_launch_env(entry["id"])  # as a launch left it
    if file == "missing":
        path.unlink()
    else:
        body = {
            "unreadable": "{not json",
            "no variables member": '{"schema_version": 1}',
            "no variable in it": '{"schema_version": 1, "variables": {}}',
        }[file]
        path.write_text(body, encoding="utf-8")
    assert _add(sched, entry) is None
    # The reason names no folder (it is copied into the run's record); the log does.
    text = _ENV_MISSING
    assert [(status, reason) for _key, status, reason in ended] == [("failed", text)]
    assert sched.starts.calls == []
    assert sched.lines.count(f"{entry['id']}: {text} ({path})") == 1
    assert [row["reason"] for row in _read()["not_started"]] == [text]
    assert not path.exists()  # it goes with its entry, whatever it held


def _make_unstartable(case: str, sched, entry: dict, tmp_path: Path) -> str:
    """Make the first process of ``entry`` impossible to start, in one of the ways
    *What it starts* names, and return the reason its pieces must end with."""
    if case == "the copy is gone":
        entry["launch"].update(pythonpath=str(tmp_path / "gone"), code_key="c" * 16)
        return _COPY_MISSING.format(key="c" * 16)
    if case == "the start fails":
        sched.starts.refuse = FileNotFoundError(2, "No such file or directory")
        return _NOT_STARTED
    if case == "no run directory":
        entry["steps"][0]["run_dir"] = None
        return _NO_RUN_DIR
    assert case == "no saved environment", case
    path = queue_stand_in.env_file(entry)
    path.unlink()
    return _ENV_MISSING


_UNSTARTABLE = (
    "the copy is gone",
    "the start fails",
    "no run directory",
    "no saved environment",
)
#: entry kind -> (the step's kind, how many pieces end).
_ENTRIES_THAT_START_SOMETHING = {"job": ("analysis", 1), "run": ("processing", 2)}
_ENTRIES_THAT_START_SOMETHING["distill"] = ("distill", 2)


def _entry_of_kind(exp: Path, entry_kind: str) -> dict:
    if entry_kind == "job":
        return queue_stand_in.job_entry(exp, run_id="an_07", label="location")
    pieces = None
    if entry_kind == "distill":
        pieces = (("label", None, 0), ("train", None, 0))
    return queue_stand_in.run_entry(
        exp,
        ("recording_001", "recording_002"),
        run_id="r_007",
        gpus_wanted=0,
        entry_kind=entry_kind,
        pieces=pieces,
    )


@pytest.mark.parametrize("case", _UNSTARTABLE)
@pytest.mark.parametrize("entry_kind", sorted(_ENTRIES_THAT_START_SOMETHING))
def test_why_a_process_could_not_be_started_is_kept_for_the_runs_record(
    make, exp, ended, tmp_path, entry_kind, case
):
    """The entry leaves in the tick that tried, and the scheduler writes no record:
    the row is all that is left of the reason."""
    sched = make()
    step_kind, pieces = _ENTRIES_THAT_START_SOMETHING[entry_kind]
    entry = _entry_of_kind(exp, entry_kind)
    step = entry["steps"][0]
    reason = _make_unstartable(case, sched, entry, tmp_path)
    before = time.time()
    assert _add(sched, entry) is None
    assert sched.starts.calls == []
    assert [(status, text) for _key, status, text in ended] == [
        ("failed", reason)
    ] * pieces
    (row,) = _read()["not_started"]
    at = row.pop("at")
    assert row == {
        "entry_id": entry["id"],
        "experiment_dir": entry["experiment_dir"],
        "step_kind": step_kind,
        "run_id": step["run_id"],
        "label": entry["label"],
        "reason": reason,
    }
    assert list(row) == [
        "entry_id",
        "experiment_dir",
        "step_kind",
        "run_id",
        "label",
        "reason",
    ]
    written = calendar.timegm(time.strptime(at, "%Y-%m-%dT%H:%M:%SZ"))
    assert before - 2 <= written <= time.time() + 2
    # What reconcile asks, with the experiment's folder as a person spells it.
    found = queue_store.not_started(exp, step_kind, step["run_id"])
    assert found == {**row, "at": at}
    assert queue_store.not_started(exp, step_kind, "another_run") is None
    # The row stays through the ticks that follow, with the entry long gone.
    assert sched.tick() and _read()["not_started"] == [{**row, "at": at}]


def _first_process_ends(sched, entry: dict, entry_kind: str, *, wrote_pid: bool):
    """The first process of ``entry`` is started and ends without a word: a single
    job's worker, or a run's coordinator. With ``wrote_pid`` it had got as far as
    writing its pid into the run's files, as each does once it holds its experiment."""
    run_dir = queue_stand_in.make_run_dirs(entry)
    if entry_kind == "job":
        _write_job_json(run_dir, "pending")  # as its launch wrote it, with no pid
    _add(sched, entry)
    (start,) = sched.starts.calls
    if wrote_pid and entry_kind == "job":
        rundir.set_pid(run_dir, start.proc.pid)
    elif wrote_pid:
        runs_store.set_coordinator_pid(run_dir, start.proc.pid)
    queue_stand_in.stop(start.proc)
    assert sched.tick()


@pytest.mark.parametrize("entry_kind", sorted(_ENTRIES_THAT_START_SOMETHING))
def test_a_first_process_that_ends_before_it_writes_its_pid_leaves_its_reason(
    make, exp, ended, entry_kind
):
    """Its entry leaves the queue, and its record still says ``pending`` with no pid:
    exactly what a run that was never added looks like, so reconcile failed it as
    ``not in the queue``. The queue did start it, and saw it end. The reason is kept
    as the reason of a process that could not be started is, and reconcile copies it."""
    sched = make()
    step_kind, _pieces_ended = _ENTRIES_THAT_START_SOMETHING[entry_kind]
    entry = _entry_of_kind(exp, entry_kind)
    run_id = entry["steps"][0]["run_id"]
    _first_process_ends(sched, entry, entry_kind, wrote_pid=False)
    assert _entry(entry) is None and {status for _k, status, _t in ended} == {"failed"}
    rows = _read()["not_started"]
    assert [(row["entry_id"], row["run_id"], row["reason"]) for row in rows] == [
        (entry["id"], run_id, _STOPPED)
    ], "the queue kept no reason for a run whose process it saw end"
    # What reconcile asks for the run's record.
    assert local.not_started_reason(exp, step_kind, run_id, entry["id"]) == _STOPPED


@pytest.mark.parametrize("entry_kind", sorted(_ENTRIES_THAT_START_SOMETHING))
def test_a_first_process_that_wrote_its_pid_and_ended_leaves_no_reason(
    make, exp, entry_kind
):
    """With a pid in the run's files, reconcile sees a process that is gone and says
    so in its own words, as before. Only a run with no pid reads as never added."""
    sched = make()
    entry = _entry_of_kind(exp, entry_kind)
    _first_process_ends(sched, entry, entry_kind, wrote_pid=True)
    assert _entry(entry) is None and _read()["not_started"] == []


def test_an_entry_that_starts_keeps_no_reason(make, exp):
    sched = make()
    job = queue_stand_in.job_entry(exp)
    run = queue_stand_in.run_entry(exp, ("recording_001",), gpus_wanted=0)
    assert _add(sched, job) is not None and _add(sched, run) is not None
    assert len(sched.starts.calls) == 2 and _read()["not_started"] == []
    # What a process that then ends leaves is the two tests above: a reason when it
    # ended before it wrote its pid, none once the run's files hold one.


def test_each_step_that_names_a_run_has_its_row_and_an_entry_has_its_rows_once(
    make, exp
):
    """No entry this Detail adds has more than one step. The scheduler takes the steps
    of any entry: one that names no run has no row, and a second process of the same
    entry that cannot be started adds no second set."""
    sched = make()
    sched.starts.refuse = FileNotFoundError(2, "No such file or directory")
    steps = [
        queue_store.StepSpec(
            kind=kind,
            module_id="location",
            run_id=run_id,
            run_dir=f"{folder}/{run_id}",
            allowed_gpus=[],
            pieces=(("job", None, 0),),
        )
        for kind, folder, run_id in (
            ("analysis", "analysis", "an_01"),
            ("export", "exports", None),
            ("model", "models", "model_002"),
        )
    ]
    entry = queue_store.entry_for_run(
        exp,
        "job",
        steps,
        label="three steps",
        launch=queue_stand_in.launch(),
        added_from="api",
    )
    queue_store.write_launch_env(entry["id"])
    assert _send(sched, "set", {"cpu_slots": 3})["ok"]
    assert _add(sched, entry) is None
    rows = _read()["not_started"]
    assert [(row["step_kind"], row["run_id"]) for row in rows] == [
        ("analysis", "an_01"),
        ("model", "model_002"),
    ]
    assert {row["entry_id"] for row in rows} == {entry["id"]}
    assert {row["reason"] for row in rows} == {_NOT_STARTED}
    assert queue_store.not_started(exp, "model", "model_002") == rows[1]
    assert queue_store.not_started(exp, "export", "model_002") is None


def test_a_run_whose_new_coordinator_cannot_be_started_keeps_the_reason_while_it_is_listed(
    make, exp, ended, tmp_path
):
    """A run whose coordinator was lost to a restart, with one worker still running.
    The coordinator its next piece needs cannot be started: that piece ends, the
    reason is kept at once, and the entry stays for the worker that runs."""
    run = queue_stand_in.run_entry(
        exp, ("recording_001", "recording_002"), gpus_wanted=0
    )
    worker = queue_stand_in.sleeper(tmp_path, str(Path(run["experiment_dir"]) / "d_1"))
    try:
        _set_piece(
            run,
            "recording_001",
            state="running",
            pid=worker.pid,
            run_dir="d_1",
            coordinator_pid=_free_pid(),
            granted_at="2026-12-15T09:43:11Z",
            started_at="2026-12-15T09:43:14Z",
        )
        _set_piece(run, "recording_002", coordinator_pid=_free_pid())
        _write_queue([run], clean_exit=False)
        sched = make()
        sched.starts.refuse = FileNotFoundError(2, "No such file or directory")
        assert sched.tick()
        assert ended == [("recording_002", "failed", _NOT_STARTED)]
        assert _states_of(run) == ["running", "done"]
        (row,) = _read()["not_started"]
        assert (row["entry_id"], row["reason"]) == (run["id"], _NOT_STARTED)
    finally:
        queue_stand_in.stop(worker)
    assert sched.tick() and _entry(run) is None
    assert _read()["not_started"] == [row]


def _row(exp: Path, run_id: str, at: str, **members) -> dict:
    """A row of ``not_started`` as a scheduler wrote it at ``at``."""
    return {
        "entry_id": "q0a0b0c",
        "experiment_dir": queue_store.experiment_key(exp),
        "step_kind": "analysis",
        "run_id": run_id,
        "label": "location",
        "reason": _NOT_STARTED,
        "at": at,
        **members,
    }


def _utc(seconds_ago: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - seconds_ago))


def test_a_kept_reason_goes_after_a_week_at_a_start_and_in_a_tick(
    make, exp, monkeypatch
):
    keep = queue_store.NOT_STARTED_KEEP_S
    assert keep == 7 * 24 * 3600
    old = _row(exp, "an_01", _utc(keep + 60))
    unreadable = _row(exp, "an_02", "last Tuesday")
    young = _row(exp, "an_03", _utc(keep - 3600), from_a_later_detail=[1])
    new = _row(exp, "an_04", _utc(5))
    _write_queue(not_started=[old, "no row", unreadable, young, new])
    # At a start: what is older than a week, and what no time can be read of.
    sched = make()
    assert _read()["not_started"] == [young, new]
    assert sched.tick() and _read()["not_started"] == [young, new]
    assert queue_store.not_started(exp, "analysis", "an_01") is None
    assert queue_store.not_started(exp, "analysis", "an_03") == young
    # In a tick: the scheduler has run on, and the younger of the two is a week old.
    monkeypatch.setattr(queue_store, "NOT_STARTED_KEEP_S", keep - 7200)
    assert sched.tick() and _read()["not_started"] == [new]
    assert _read()["schema_version"] == 1


@pytest.mark.parametrize("left", ["no member", "not a list"])
def test_a_queue_file_an_older_scheduler_left_gets_an_empty_list(make, exp, left):
    waiting = queue_stand_in.job_entry(exp)
    waiting.update(paused=True, paused_reason="user")
    top = {} if left == "no member" else {"not_started": {"an_01": "a reason"}}
    _write_queue([waiting], **top)
    assert queue_store.not_started(exp, "analysis", "an_01") is None
    sched = make()
    assert _read()["not_started"] == [] and _entry(waiting) is not None
    assert sched.tick() and _read()["not_started"] == []


def test_a_run_that_is_added_again_is_no_longer_one_that_could_not_be_started(
    make, exp, tmp_path
):
    """Kept, the row of the first attempt would be read as the reason of the second,
    were the second's process to be lost later."""
    sched = make()
    other = queue_stand_in.experiment(tmp_path / "another")
    first = queue_stand_in.job_entry(exp, run_id="an_01")
    same_id_elsewhere = queue_stand_in.job_entry(other, run_id="an_01")
    another_run = queue_stand_in.job_entry(exp, run_id="an_02")
    sched.starts.refuse = FileNotFoundError(2, "No such file or directory")
    for entry in (first, same_id_elsewhere, another_run):
        assert _add(sched, entry) is None
    assert len(_read()["not_started"]) == 3
    sched.starts.refuse = None
    again = queue_stand_in.job_entry(exp, run_id="an_01")
    assert again["id"] != first["id"] and _add(sched, again) is not None
    assert [row["entry_id"] for row in _read()["not_started"]] == [
        same_id_elsewhere["id"],
        another_run["id"],
    ]
    assert queue_store.not_started(exp, "analysis", "an_01") is None
    assert queue_store.not_started(other, "analysis", "an_01")["entry_id"] == (
        same_id_elsewhere["id"]
    )


# --------------------------------------------------------------------------- #
# a process that is gone while the scheduler is alive
# --------------------------------------------------------------------------- #
def _write_job_json(run_dir: Path, status: str, error: str | None = None) -> None:
    rundir.init_run_dir(run_dir, code_stand_in.detection_job(run_dir.name))
    rundir.set_status(run_dir, rundir.JobStatus(status), error=error)


def test_a_single_job_whose_worker_is_gone_ends_with_what_its_job_json_says(
    make, exp, ended, monkeypatch, tmp_path
):
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0))
    sched = make()
    reported = queue_stand_in.job_entry(exp, run_id="an_01", gpus_wanted=1)
    waiting = queue_stand_in.job_entry(exp, run_id="an_02", gpus_wanted=1)
    _add(sched, reported)
    _add(sched, waiting)
    assert _waiting_for(waiting) == ("gpu", "waiting for a GPU")
    _write_job_json(queue_stand_in.make_run_dirs(reported), "complete")
    queue_stand_in.stop(sched.starts.calls[0].proc)
    assert sched.tick()
    assert ended == [("job", "complete", None)] and _entry(reported) is None
    # Its GPU was free in the same tick, and the job killed next reports nothing.
    assert _gpus_of(waiting) == [[0]] and _states_of(waiting) == ["running"]
    queue_stand_in.stop(sched.starts.calls[1].proc)
    assert sched.tick()
    assert ended[1] == ("job", "failed", _STOPPED) and _read()["entries"] == []
    assert _read()["gpus"][0]["use"] == "free"


def test_a_run_whose_coordinator_died_ends_and_leaves_once_nothing_of_it_runs(
    make, exp, ended, monkeypatch, tmp_path
):
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0), gpu_readings.gpu(1))
    sched = make()
    entry = queue_stand_in.run_entry(
        exp, ("recording_001", "recording_002", "recording_003")
    )
    _add(sched, entry)
    worker = queue_stand_in.sleeper(
        tmp_path, str(Path(entry["experiment_dir"]) / "det_01")
    )
    try:
        started = {
            "entry_id": entry["id"],
            "step": 1,
            "key": "recording_001",
            "pid": worker.pid,
            "stage_run_id": "det_01",
            "run_dir": "det_01",
        }
        assert _send(sched, "started", started)["ok"]
        queue_stand_in.stop(sched.starts.calls[0].proc)
        assert sched.tick()
        # What had not started is not run; what runs is left to end.
        text = "not run: the run's coordinator stopped"
        assert ended == [
            ("recording_002", "failed", text),
            ("recording_003", "failed", text),
        ]
        assert _states_of(entry) == ["running", "done", "done"]
        assert len(sched.starts.calls) == 1  # nothing is started again by itself
    finally:
        queue_stand_in.stop(worker)
    assert sched.tick()
    assert ended[2] == ("recording_001", "failed", _STOPPED) and _entry(entry) is None


# --------------------------------------------------------------------------- #
# after a restart
# --------------------------------------------------------------------------- #
def test_after_a_restart_what_was_cut_off_is_paused_and_what_waited_goes_on(
    make, exp, monkeypatch, tmp_path
):
    """The scheduler and every piece were killed. The next scheduler pauses the
    entries it finds cut off, does not pause the queue, and gives a waiting entry its
    GPU at once."""
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0), gpu_readings.gpu(1))
    gone = _free_pid()
    run = queue_stand_in.run_entry(
        exp, ("recording_001", "recording_002", "recording_003"), run_id="run_001"
    )
    _set_piece(
        run,
        "recording_001",
        state="running",
        pid=gone,
        gpus=[0],
        granted_gpus=[_held(0)],
        coordinator_pid=gone,
        run_dir="det_01",
    )
    _set_piece(
        run,
        "recording_002",
        state="starting",
        gpus=[1],
        granted_gpus=[_held(1)],
        coordinator_pid=gone,
    )
    _set_piece(run, "recording_003", coordinator_pid=gone)
    job = queue_stand_in.job_entry(
        exp, run_id="model_001", gpus_wanted=1, label="training"
    )
    _set_piece(job, state="running", pid=gone, gpus=[1], run_dir="analysis/model_001")
    finished = queue_stand_in.job_entry(exp, run_id="an_07")
    _set_piece(finished, state="running", pid=gone, run_dir="analysis/an_07")
    _write_job_json(
        queue_stand_in.make_run_dirs(finished), "failed", "ValueError: no frames"
    )
    waiting = queue_stand_in.job_entry(exp, run_id="an_08", gpus_wanted=1)
    _write_queue([run, job, finished, waiting], clean_exit=False)
    sched = make()
    assert any("after a restart" in line for line in sched.lines)
    assert sched.tick()
    queue = _read()
    assert queue["paused"] is False and "exited_at" not in queue["scheduler"]
    cut = _entry(run)
    assert (cut["paused"], cut["paused_reason"], cut["state"]) == (
        True,
        "restart",
        "cut_off",
    )
    text = "cut off by a restart; resume it to run it again"
    assert (
        cut["waiting_for"] == {"code": "cut_off", "text": text}
        and cut["status_text"] == text
    )
    assert [
        (p["state"], p["pid"], p["gpus"], p["coordinator_pid"]) for p in _pieces(cut)
    ] == [
        ("cut_off", None, [], None),
        ("cut_off", None, [], None),
        ("waiting", None, [], None),
    ]
    # What is cut off gives its GPUs back whole: the numbers and their identity.
    assert [p.get("granted_gpus") for p in _pieces(cut)] == [[], [], None]
    assert _entry(job)["paused_reason"] == "restart" and _states_of(job) == ["cut_off"]
    # Its terminal status was written before the restart: finished, never cut off.
    assert _entry(finished) is None
    # Never paused: it has its GPU in the same tick.
    listed = _entry(waiting)
    assert (listed["paused"], _states_of(waiting), _gpus_of(waiting)) == (
        False,
        ["running"],
        [[0]],
    )
    assert len(sched.starts.calls) == 1


def test_a_finished_left_in_the_folder_is_applied_before_anything_is_marked_cut_off(
    make, exp, ended
):
    """A coordinator that outlived the scheduler sent it, and it is true whatever the
    processes look like now."""
    gone = _free_pid()
    run = queue_stand_in.run_entry(exp, ("recording_001",), gpus_wanted=0)
    _set_piece(run, state="running", pid=gone, coordinator_pid=gone, run_dir="det_01")
    _write_queue([run], clean_exit=False)
    body = {
        "entry_id": run["id"],
        "step": 1,
        "key": "recording_001",
        "status": "complete",
        "error": None,
    }
    _write_request(
        f"{time.time_ns():020d}_{os.getpid()}_abcdef.json",
        {
            "schema_version": 1,
            "id": "r-00000000cc",
            "kind": "finished",
            "pid": gone,
            "body": body,
        },
    )
    sched = make()
    assert sched.tick()
    assert _read()["answers"]["r-00000000cc"]["ok"] is True
    # Done, with the status it reported, and never cut off; all of the entry ended and
    # no coordinator is left, so it is gone.
    assert ended == [("recording_001", "complete", None)] and _entry(run) is None
    assert not any("was cut off" in line for line in sched.lines)


def test_a_run_whose_coordinator_is_gone_and_that_had_started_nothing_just_goes_on(
    make, exp, ended
):
    run = queue_stand_in.run_entry(
        exp, ("recording_001", "recording_002"), gpus_wanted=0
    )
    for key in ("recording_001", "recording_002"):
        _set_piece(run, key, coordinator_pid=_free_pid())
    _write_queue([run], clean_exit=False, settings={"cpu_slots": 1})
    sched = make()
    assert sched.tick()
    listed = _entry(run)
    # Not failed, not paused: a new coordinator, started when its piece was given.
    (start,) = sched.starts.calls
    assert ended == [] and (listed["paused"], listed["paused_reason"]) == (False, None)
    assert [(p["state"], p["coordinator_pid"]) for p in _pieces(listed)] == [
        ("starting", start.proc.pid),
        ("waiting", start.proc.pid),
    ]


def test_a_starting_piece_is_kept_while_its_coordinator_lives(make, exp, tmp_path):
    run = queue_stand_in.run_entry(exp, ("recording_001",), gpus_wanted=0)
    coordinator = queue_stand_in.sleeper(
        tmp_path, str(queue_stand_in.make_run_dirs(run))
    )
    try:
        _set_piece(
            run,
            state="starting",
            coordinator_pid=coordinator.pid,
            granted_at="2026-12-15T09:43:11Z",
        )
        _write_queue([run], clean_exit=False)
        sched = make()
        assert sched.tick()
        assert _states_of(run) == ["starting"] and _entry(run)["paused"] is False
        assert sched.starts.calls == []
    finally:
        queue_stand_in.stop(coordinator)


def test_a_resume_request_waiting_in_the_folder_releases_what_a_restart_paused(
    make, exp, monkeypatch, tmp_path
):
    """Resumed entries go to the front, in the order they had, their cut-off pieces
    waiting again; a single job given its GPU again is started with ``--restarted``."""
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0))
    untouched = queue_stand_in.job_entry(exp, run_id="an_01", gpus_wanted=1)
    first = queue_stand_in.job_entry(exp, run_id="an_02", gpus_wanted=1)
    second = queue_stand_in.job_entry(exp, run_id="an_03", gpus_wanted=1)
    for cut in (first, second):
        cut.update(paused=True, paused_reason="restart")
        _set_piece(
            cut,
            state="cut_off",
            reason="cut off by a restart",
            was_cut_off=True,
            granted_at="2026-12-15T09:43:11Z",
        )
    by_user = queue_stand_in.job_entry(exp, run_id="an_04", gpus_wanted=1)
    by_user.update(paused=True, paused_reason="user")
    _write_queue(
        [untouched, first, by_user, second],
        clean_exit=False,
        paused=True,
        paused_reason="user",
    )
    queue_store.queue_dir()
    # The later one is resumed first: they still come out in the order they had.
    for n, entry in enumerate((second, first)):
        _write_request(
            f"{time.time_ns() + n:020d}_{os.getpid()}_abcdef.json",
            {
                "schema_version": 1,
                "id": f"r-000000000{n}",
                "kind": "resume_entry",
                "pid": 1,
                "body": {"entry_id": entry["id"]},
            },
        )
    sched = make()
    assert sched.tick()
    queue = _read()
    assert [entry["id"] for entry in queue["entries"]] == [
        first["id"],
        second["id"],
        untouched["id"],
        by_user["id"],
    ]
    assert [
        (_entry(e)["paused"], _entry(e)["paused_reason"], _states_of(e))
        for e in (first, second)
    ] == [(False, None, ["waiting"])] * 2
    assert _entry(by_user)["paused_reason"] == "user"
    # Removing what has started is refused, also now that it waits again.
    answer = _send(sched, "remove", {"entry_id": first["id"]})
    assert (
        answer["message"]
        == "analysis has started, so it cannot be removed. Cancel it instead."
    )
    assert _send(sched, "resume_queue")["ok"]
    (start,) = sched.starts.calls
    run_dir = Path(first["experiment_dir"]) / "analysis" / "an_02"
    assert (start.module, start.args) == (
        "detail.executor.worker",
        [str(run_dir), "--restarted"],
    )
    assert (
        _states_of(first) == ["running"] and _pieces(_entry(first))[0]["reason"] is None
    )


def test_resume_queue_releases_every_entry_a_restart_paused_in_their_order(make, exp):
    entries = [queue_stand_in.job_entry(exp, run_id=f"an_0{n}") for n in range(4)]
    for cut in (entries[1], entries[3]):
        cut.update(paused=True, paused_reason="restart")
        _set_piece(
            cut, state="cut_off", reason="cut off by a restart", was_cut_off=True
        )
    entries[2].update(paused=True, paused_reason="user")
    _write_queue(entries, settings={"cpu_slots": 1})
    sched = make()
    assert _send(sched, "resume_queue")["ok"]
    assert [entry["id"] for entry in _read()["entries"]] == [
        entries[n]["id"] for n in (1, 3, 0, 2)
    ]
    assert _entry(entries[2])["paused_reason"] == "user"
    assert _entry(entries[3])["paused"] is False


def test_cancel_of_one_cut_off_recording_ends_its_piece_so_no_resume_runs_it(
    make, exp, monkeypatch, tmp_path
):
    """A cancel of one recording a restart cut off was answered ``ok`` and changed
    nothing: the piece stayed ``cut_off``, and the next resume set it waiting and ran
    it. Its process is gone, so the scheduler ends the piece itself. The entry stays,
    still paused by the restart, for its other recordings."""
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0), gpu_readings.gpu(1))
    run = queue_stand_in.run_entry(
        exp, ("recording_001", "recording_002", "recording_003"), run_id="run_001"
    )
    run.update(paused=True, paused_reason="restart")
    for key in ("recording_001", "recording_002"):
        _set_piece(
            run, key, state="cut_off", reason="cut off by a restart", was_cut_off=True
        )
    _write_queue([run])
    sched = make()
    cancel = {"entry_id": run["id"], "recording_id": "recording_001"}
    assert _send(sched, "cancel", cancel)["ok"]
    assert _states_of(run) == ["cancelled", "cut_off", "waiting"]
    piece = _pieces(_entry(run))[0]
    assert (piece["status"], piece["ended_at"] is not None) == ("cancelled", True)
    listed = _entry(run)
    assert (listed["paused"], listed["paused_reason"]) == (True, "restart")

    assert _send(sched, "resume_entry", {"entry_id": run["id"]})["ok"]
    assert sched.tick()
    # The other cut-off recording and the one that waited are given their GPUs; the
    # cancelled one is given nothing, by this resume or any later tick.
    assert _states_of(run)[0] == "cancelled" and _gpus_of(run)[0] == []
    assert sorted(_states_of(run)[1:]) == ["starting", "starting"]


def test_cancel_of_the_last_cut_off_recording_lets_an_ended_entry_leave(make, exp):
    """Every other recording had ended: with its one cut-off recording cancelled,
    nothing of the entry is left to run, and no coordinator is there to say so."""
    run = queue_stand_in.run_entry(
        exp, ("recording_001", "recording_002"), run_id="run_001"
    )
    run.update(paused=True, paused_reason="restart")
    _set_piece(
        run,
        "recording_001",
        state="cut_off",
        reason="cut off by a restart",
        was_cut_off=True,
    )
    _set_piece(run, "recording_002", state="done", status="complete")
    _write_queue([run])
    sched = make()
    cancel = {"entry_id": run["id"], "recording_id": "recording_001"}
    assert _send(sched, "cancel", cancel)["ok"]
    assert _entry(run) is None


def test_with_a_clean_exit_in_the_file_nothing_is_cut_off(make, exp, ended):
    """A scheduler that was there to see a process die calls it a failure. Only one
    that was not there calls it cut off."""
    job = queue_stand_in.job_entry(exp)
    _set_piece(job, state="running", pid=_free_pid(), run_dir="analysis/an_01")
    _write_queue([job], clean_exit=True)
    sched = make()
    assert not any("after a restart" in line for line in sched.lines)
    assert sched.tick()
    assert ended == [("job", "failed", _STOPPED)] and _read()["entries"] == []


# --------------------------------------------------------------------------- #
# a tick that stops half way loses nothing
# --------------------------------------------------------------------------- #
def test_a_request_file_is_deleted_only_after_the_write_that_records_it(
    make, exp, monkeypatch
):
    sched = make()
    request_id = queue_store.send_request("pause_queue")
    (path,) = _request_files()
    there = []
    real = scheduler.write_queue_file

    def write(target, queue):
        there.append(path.exists())
        real(target, queue)
        there.append(path.exists())

    monkeypatch.setattr(scheduler, "write_queue_file", write)
    assert sched.tick()
    assert there == [True, True] and not path.exists()
    assert _read()["answers"][request_id]["ok"] is True

    # A write that fails: the tick stops, and the request is still there for the next.
    def fail(target, queue):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(scheduler, "write_queue_file", fail)
    queue_store.send_request("resume_queue")
    (path,) = _request_files()
    assert sched.tick()
    assert path.exists() and _read()["paused"] is True
    monkeypatch.setattr(scheduler, "write_queue_file", real)
    assert sched.tick()
    assert not path.exists() and _read()["paused"] is False


def _no_space(target, queue):
    raise OSError(28, "No space left on device")


_NOT_WRITTEN = (
    "could not write queue.json, trying again at each tick: [Errno 28] No space "
    "left on device"
)


def test_a_write_of_the_queue_file_that_fails_stops_the_tick_and_not_the_scheduler(
    make, exp, monkeypatch
):
    """A full disk for a moment. The tick stops at the write: the request is not
    deleted and nothing is started, since neither is in the file. The next tick
    writes again, and goes on from there. Before, the error left ``tick`` and ended
    the process, and nothing that waits starts another scheduler."""
    sched = make()
    real = scheduler.write_queue_file
    entry = queue_stand_in.job_entry(exp)
    request_id = queue_store.send_request("add", entry)
    (path,) = _request_files()
    monkeypatch.setattr(scheduler, "write_queue_file", _no_space)
    assert sched.tick() is True and sched.tick() is True
    assert path.exists() and sched.starts.calls == []
    assert _read()["entries"] == [] and request_id not in _read()["answers"]
    assert sched.lines.count(_NOT_WRITTEN) == 1  # said once, not at every tick
    monkeypatch.setattr(scheduler, "write_queue_file", real)
    assert sched.tick() is True
    assert not path.exists() and _read()["answers"][request_id]["ok"] is True
    assert _states_of(entry) == ["running"] and len(sched.starts.calls) == 1
    assert sched.lines[-2] == "queue.json was written again"
    # Said again when it fails again.
    monkeypatch.setattr(scheduler, "write_queue_file", _no_space)
    queue_store.send_request("pause_queue")
    assert sched.tick() is True
    assert sched.lines.count(_NOT_WRITTEN) == 2


class _FullDisk(io.StringIO):
    """``scheduler.log`` on a disk with no room: every write of a line is refused."""

    def write(self, text: str) -> int:
        raise OSError(28, "No space left on device")


def test_a_log_on_the_same_full_disk_ends_no_scheduler_and_loses_no_pid(
    make, exp, monkeypatch
):
    """The log is beside ``queue.json``, so the line that says the file could not be
    written is refused by the same disk. Raised, it ended the scheduler all the same;
    and the line that says a process was started lost the pid of one that runs. The
    lines go through the module's own writer here, where every other test keeps them
    in a list."""
    sched = make()
    sched._log = scheduler._say
    monkeypatch.setattr(sys, "stderr", _FullDisk())
    real = scheduler.write_queue_file
    entry = queue_stand_in.job_entry(exp)
    queue_store.send_request("add", entry)
    monkeypatch.setattr(scheduler, "write_queue_file", _no_space)
    assert sched.tick() is True and sched.tick() is True
    assert sched.starts.calls == []
    monkeypatch.setattr(scheduler, "write_queue_file", real)
    assert sched.tick() is True
    (call,) = sched.starts.calls
    (piece,) = _pieces(_entry(entry))
    assert (piece["state"], piece["pid"]) == ("running", call.proc.pid)


def _waits_paused(sched, exp) -> dict:
    """An entry that waits, in a queue that is paused."""
    assert _send(sched, "pause_queue")["ok"]
    entry = queue_stand_in.job_entry(exp)
    _add(sched, entry)
    return entry


def _env_file(entry: dict) -> Path:
    return queue_store.queue_dir() / queue_store.ENV_DIRNAME / f"{entry['id']}.json"


def test_a_removals_step_whose_write_fails_is_written_by_the_next_tick(
    make, exp, monkeypatch
):
    """A full disk at either step. The request stays in the folder and nothing is
    answered; the entry's environment file goes only with the write that drops it."""
    sched = make()
    entry = _waits_paused(sched, exp)
    queue_store.write_launch_env(entry["id"])
    for kind in ("remove", "removed"):
        request_id = queue_store.send_request(kind, {"entry_id": entry["id"]})
        with monkeypatch.context() as full:
            full.setattr(scheduler, "write_queue_file", _no_space)
            assert sched.tick()
        assert request_id not in _read()["answers"] and len(_request_files()) == 1
        assert _env_file(entry).is_file() and _entry(entry) is not None
        assert sched.tick()
        assert _read()["answers"][request_id]["ok"] and _request_files() == []
    assert _entry(entry) is None and not _env_file(entry).exists()


def test_a_copy_of_the_queue_that_cannot_be_kept_is_said_once(make, exp, monkeypatch):
    """The system's words name the staged file, whose name is another each time, so
    the line was a new one at every tick, on a disk that is full already."""
    sched = make()
    _add(sched, queue_stand_in.job_entry(exp))
    prev = queue_store.queue_dir() / queue_store.QUEUE_PREV_FILENAME
    prev.unlink(missing_ok=True)

    def no_room(source, target):
        raise OSError(28, "No space left on device", str(target))

    monkeypatch.setattr(scheduler.shutil, "copyfile", no_room)
    for kind in ("pause_queue", "resume_queue", "pause_queue"):
        assert _send(sched, kind)["ok"]
    said = [line for line in sched.lines if "could not keep queue.prev.json" in line]
    assert len(said) == 1, said


def test_a_write_that_fails_after_a_start_keeps_the_pid_for_the_next_write(
    make, exp, monkeypatch
):
    """The second write of a tick, with the pids of what was started (step 9). The
    process is there, and the file says ``starting`` with no pid, which is what a
    scheduler that died there leaves. The next tick writes the pid and starts
    nothing again."""
    sched = make()
    real = scheduler.write_queue_file
    writes = []

    def second_fails(target, queue):
        writes.append(1)
        if len(writes) == 2:
            _no_space(target, queue)
        real(target, queue)

    entry = queue_stand_in.job_entry(exp)
    queue_store.send_request("add", entry)
    monkeypatch.setattr(scheduler, "write_queue_file", second_fails)
    assert sched.tick() is True
    (call,) = sched.starts.calls
    (piece,) = _pieces(_entry(entry))
    assert (piece["state"], piece["pid"]) == ("starting", None)
    assert sched.tick() is True
    (piece,) = _pieces(_entry(entry))
    assert (piece["state"], piece["pid"]) == ("running", call.proc.pid)
    assert len(sched.starts.calls) == 1


def test_an_exit_whose_write_fails_is_no_exit(make, monkeypatch):
    """The idle exit writes ``exited_at``. When that write fails the scheduler has
    not exited: it keeps the folder, and the next write does not say it is gone."""
    sched = make()
    real = scheduler.write_queue_file
    rebuilt_at = sched.queue["rebuilt_at"] = "2026-12-29T10:00:00Z"
    sched.queue["rebuilt_from_nothing"] = True
    assert sched.tick() is True and _read()["rebuilt_at"] == rebuilt_at
    # Nothing is left to write but the exit.
    sched._idle_exit_s = 0.0
    monkeypatch.setattr(scheduler, "write_queue_file", _no_space)
    assert sched.tick() is True
    assert "exited_at" not in sched.queue["scheduler"]
    # Said until an exit is written.
    assert sched.queue["rebuilt_at"] == rebuilt_at
    assert sched.queue["rebuilt_from_nothing"] is True
    assert queue_store._lock_taken(queue_store.queue_dir() / "scheduler.lock")
    sched._idle_exit_s = 3600.0
    monkeypatch.setattr(scheduler, "write_queue_file", real)
    assert queue_store.send_request("pause_queue") and sched.tick() is True
    assert "exited_at" not in _read()["scheduler"] and queue_store.scheduler_alive()
    sched._idle_exit_s = 0.0
    assert queue_store.send_request("resume_queue") and sched.tick() is True
    assert sched.tick() is False
    assert isinstance(_read()["scheduler"]["exited_at"], str)


def test_an_exit_waits_for_nobody_who_has_start_lock(make):
    """A sender the system has suspended while it starts a scheduler has the lock for as
    long as it is suspended. The idle scheduler stood still for it, and answered nobody.
    """
    sched = make()
    sched._idle_exit_s = 0.0
    with atomic.file_lock(queue_store.queue_dir() / queue_store.START_LOCK_FILENAME):
        began = time.monotonic()
        assert sched.tick() is True and sched.tick() is True
        assert time.monotonic() - began < _AT_ONCE_S
        asked = _left("pause_queue", {"id": "none"})  # its sender needs that lock too
        assert sched.tick() and _read()["answers"][asked]["ok"]
        assert "exited_at" not in _read()["scheduler"]
    assert sched.tick() is False


@pytest.mark.parametrize("refused", ["the listing", "start.lock"])
def test_an_exit_that_cannot_look_is_no_exit(make, monkeypatch, refused):
    """The look an idle scheduler makes before it exits: the requests folder, listed
    under ``start.lock``. Either can be refused by the folder being away for a moment.
    It is not known then whether something waits, so the scheduler stays."""
    monkeypatch.setenv(scheduler.IDLE_EXIT_ENV, "0")
    sched = make()
    listed = []

    def refuse(*args, **kwargs):
        listed.append(1)
        raise OSError(5, "Input/output error")

    def second_listing_refused():
        # The first of a tick is step 1's, which has its own test.
        return refuse() if len(listed) % 2 else (listed.append(1) or [])

    with monkeypatch.context() as away:
        if refused == "start.lock":
            away.setattr(scheduler.atomic, "file_lock", refuse)
        else:
            away.setattr(queue_store, "request_paths", second_listing_refused)
        assert sched.tick() is True and sched.tick() is True
    assert listed, "the exit was not looked at"
    assert queue_store.scheduler_alive()
    assert sum("could not look whether to exit" in line for line in sched.lines) == 1
    assert sched.tick() is False


def test_the_loop_goes_on_through_a_write_that_fails(make, exp, monkeypatch):
    """The whole loop (``run``): a write that fails ends no scheduler, and the
    request that met it is answered once the file can be written."""
    monkeypatch.setattr(scheduler, "SCHEDULER_TICK_S", 0.05)
    loop = _Loop(make(start=False))
    real = scheduler.write_queue_file
    failed = []

    def fail(target, queue):
        failed.append(1)
        _no_space(target, queue)

    try:
        loop.after_ticks(1)
        monkeypatch.setattr(scheduler, "write_queue_file", fail)
        request_id = queue_store.send_request("pause_queue")
        code_stand_in.until(
            lambda: len(failed) >= 3 or loop.ended(0), "three writes that fail"
        )
        assert not loop.ended(0) and loop.returned == []
        monkeypatch.setattr(scheduler, "write_queue_file", real)
        code_stand_in.until(
            lambda: request_id in _read()["answers"], "the answer once it can write"
        )
        assert _read()["paused"] is True and _request_files() == []
    finally:
        monkeypatch.setattr(scheduler, "write_queue_file", real)
        loop.end()


def test_a_cancel_left_with_no_scheduler_is_applied_before_anything_is_started(
    make, exp, monkeypatch
):
    """A run was cancelled while no scheduler ran and none could be started (a full
    disk): its processes were stopped and its record says ``cancelled``, and the
    file still lists its entry, which only a scheduler can take out. The cancel's
    request stayed in the folder. The scheduler that starts next applies it in its
    first tick, before it gives anything: the entry leaves and nothing is started
    for it. That holds when the run was queued again since: the retry's ``add`` is a
    later request, and its entry is the only one of the run that is started."""
    cancelled = queue_stand_in.run_entry(exp, ("recording_001",), gpus_wanted=0)
    _write_queue([cancelled], clean_exit=False, settings={"cpu_slots": 8})

    def no_space(*_args, **_kwargs):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patched:
        patched.setattr(local, "start_scheduler", no_space)
        assert queue_store.tell_cancel(cancelled["id"]) is False
    assert [queue_store.read_request(p)["kind"] for p in _request_files()] == ["cancel"]
    retried = queue_stand_in.run_entry(exp, ("recording_001",), gpus_wanted=0)
    assert retried["id"] != cancelled["id"]
    with monkeypatch.context() as patched:
        patched.setattr(queue_store, "ensure_scheduler", lambda code=None: None)
        queue_store.send_request("add", retried)
    sched = make()
    assert sched.tick()
    assert _entry(cancelled) is None and _request_files() == []
    (start,) = sched.starts.calls
    assert start.kwargs["env"][queue_store.QUEUE_ENTRY_ENV] == retried["id"]
    assert _states_of(retried) == ["starting"]


def test_a_request_whose_answer_is_there_is_skipped_and_never_applied_twice(
    make, exp, monkeypatch
):
    """Its effect was written and its file was not deleted (the scheduler died in
    between): however old its answer, the file is only deleted."""
    sched = make()
    assert _send(sched, "pause_queue")["ok"]
    entries = [queue_stand_in.job_entry(exp, run_id=f"an_0{n}") for n in (1, 2, 3)]
    for entry in entries:
        _add(sched, entry)
    a, b, c = (entry["id"] for entry in entries)
    deleted = []
    with monkeypatch.context() as patched:
        patched.setattr(atomic, "unlink", deleted.append)  # the delete never happens
        request_id = queue_store.send_request("move", {"entry_id": c, "by": -1})
        assert sched.tick()
    (path,) = _request_files()
    assert deleted == [path]
    assert [entry["id"] for entry in _read()["entries"]] == [a, c, b]
    # Overnight: the answer is older than answers are kept, and the file is still there.
    sched.queue["answers"][request_id]["at"] = "2020-01-01T00:00:00Z"
    with monkeypatch.context() as patched:
        patched.setattr(atomic, "unlink", deleted.append)
        assert sched.tick()
    assert request_id in _read()["answers"]
    assert sched.tick()
    assert [entry["id"] for entry in _read()["entries"]] == [a, c, b]  # moved once
    assert _request_files() == []
    # With its file gone the old answer goes too; a fresh one stays.
    assert sched.tick()
    answers = _read()["answers"]
    assert request_id not in answers and len(answers) == 4


def test_no_answer_is_dropped_while_a_requests_read_is_refused(make, monkeypatch):
    """The file may be that of a request already applied, and its answer is what keeps it
    from being applied again."""
    sched = make()
    with monkeypatch.context() as patched:
        patched.setattr(atomic, "unlink", lambda path: None)  # never deleted
        request_id = queue_store.send_request("pause_queue")
        assert sched.tick()
    (path,) = _request_files()
    sched.queue["answers"][request_id]["at"] = "2020-01-01T00:00:00Z"
    sched.queue["paused"] = False  # what a second application would change
    with read_refused(path):
        assert sched.tick()
        assert request_id in sched.queue["answers"]
    assert sched.tick()
    assert _request_files() == [] and _read()["paused"] is False


def test_a_requests_folder_that_cannot_be_listed_stops_no_scheduler_and_drops_no_answer(
    make, monkeypatch
):
    """The other file operation every tick makes in the queue folder. A listing the
    system refuses for a moment reads no request in that tick, and the next tick
    lists again. No answer is dropped meanwhile: the file of a request already
    applied may be in the folder, and its answer is what keeps it from being applied
    again."""
    sched = make()
    with monkeypatch.context() as patched:
        patched.setattr(atomic, "unlink", lambda path: None)  # never deleted
        request_id = queue_store.send_request("pause_queue")
        assert sched.tick()
    assert len(_request_files()) == 1
    sched.queue["answers"][request_id]["at"] = "2020-01-01T00:00:00Z"
    sched.queue["paused"] = False  # what a second application would change

    def refused():
        raise OSError(5, "Input/output error")

    with monkeypatch.context() as patched:
        patched.setattr(queue_store, "request_paths", refused)
        assert sched.tick() is True and sched.tick() is True
        assert request_id in sched.queue["answers"]
    said = (
        "could not list the requests folder, trying again at each tick: [Errno 5] "
        "Input/output error"
    )
    assert sched.lines.count(said) == 1
    assert sched.tick()
    assert _request_files() == [] and _read()["paused"] is False


def test_an_add_whose_entry_is_already_listed_adds_nothing(make, exp):
    sched = make()
    assert _send(sched, "pause_queue")["ok"]
    entry = queue_stand_in.job_entry(exp)
    _add(sched, entry)
    assert _send(sched, "pause_entry", {"entry_id": entry["id"]})["ok"]
    answer = _send(sched, "add", entry)
    assert (answer["ok"], answer["message"]) == (True, None)
    (listed,) = _read()["entries"]
    assert listed["paused"] is True  # the entry as it was, not the one sent again


def _of_a_run(kind: str, exp: Path) -> dict:
    """A new entry of one and the same run of that kind, each with an id of its own."""
    if kind == "job":
        return queue_stand_in.job_entry(exp)
    pieces = (("label", None, 0), ("train", None, 0)) if kind == "distill" else None
    return queue_stand_in.run_entry(
        exp, ("recording_001",), gpus_wanted=0, entry_kind=kind, pieces=pieces
    )


@pytest.mark.parametrize("kind", ["run", "job", "distill"])
def test_an_add_of_a_run_that_is_listed_already_is_refused(make, exp, kind):
    """Two processes of one computer (the app and a command) each queue one run again.
    Both pass the launch's check, since both read the record before either wrote it,
    and both hold the experiment, which is one computer's and not one process's. Both
    were added: two coordinators, or two workers, in one run folder."""
    first, second = _of_a_run(kind, exp), _of_a_run(kind, exp)
    sched = make()
    # Two senders, whose requests arrive before the same tick.
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(queue_store, "ensure_scheduler", lambda code=None: None)
        sent = []
        for pid, entry in ((101, first), (102, second)):
            patched.setattr(queue_store.os, "getpid", lambda pid=pid: pid)
            sent.append(queue_store.send_request("add", entry))
    assert sched.tick()
    answers = [_read()["answers"][request_id] for request_id in sent]
    assert [(a["ok"], a["message"]) for a in answers] == [
        (True, None),
        (False, f"{second['label']} is already in the queue."),
    ]
    assert [entry["id"] for entry in _read()["entries"]] == [first["id"]]
    assert len(sched.starts.calls) == 1
    # And as long as it runs.
    assert _send(sched, "add", _of_a_run(kind, exp))["ok"] is False
    assert len(sched.starts.calls) == 1


def test_an_add_of_a_run_whose_entry_has_ended_is_taken(make, exp):
    """A run that is queued again after it ended: its entry has left the queue. Or
    every piece of it has ended and its coordinator is about to say ``step_done``,
    which writes the run's record before it does: a retry can come between the two."""
    sched = make()
    first = queue_stand_in.run_entry(exp, ("recording_001",), gpus_wanted=0)
    _add(sched, first)
    of_first = {"entry_id": first["id"], "step": 1}
    done = {**of_first, "key": "recording_001", "status": "failed"}
    assert _send(sched, "finished", done)["ok"]
    assert _states_of(first) == ["done"]  # listed: its coordinator still lives
    second = queue_stand_in.run_entry(exp, ("recording_001",), gpus_wanted=0)
    assert _add(sched, second) is not None
    assert _send(sched, "step_done", {**of_first, "status": "failed"})["ok"]
    assert [entry["id"] for entry in _read()["entries"]] == [second["id"]]
    assert _send(sched, "cancel", {"entry_id": second["id"]})["ok"]
    assert _add(sched, queue_stand_in.run_entry(exp, ("recording_001",))) is not None


def test_an_add_of_another_run_that_shares_only_its_id_is_taken(make, exp, tmp_path):
    """``run_001`` of another experiment, and a run of another kind."""
    sched = make()
    _add(sched, queue_stand_in.job_entry(exp, run_id="x_001"))
    other = queue_stand_in.experiment(tmp_path / "other")
    assert _add(sched, queue_stand_in.job_entry(other, run_id="x_001")) is not None
    dataset = queue_stand_in.job_entry(exp, run_id="x_001", kind="dataset")
    assert _add(sched, dataset) is not None


def test_a_starting_piece_with_no_pid_whose_process_lives_is_taken_not_started_again(
    make, exp, tmp_path
):
    """A scheduler died between writing ``starting`` and writing the pid. The process
    it started is found by its run directory, or by the pid in its ``job.json``."""
    found_by_run_dir = queue_stand_in.job_entry(exp, run_id="an_01")
    found_by_job_json = queue_stand_in.job_entry(exp, run_id="an_02")
    not_started = queue_stand_in.job_entry(exp, run_id="an_03")
    run = queue_stand_in.run_entry(exp, ("recording_001",), gpus_wanted=0)
    for entry in (found_by_run_dir, found_by_job_json, not_started, run):
        _set_piece(entry, state="starting", granted_at="2026-12-15T09:43:11Z")
    one = queue_stand_in.sleeper(
        # As the disk spells it, where the entry's spelling is the queue's.
        tmp_path,
        str(queue_stand_in.make_run_dirs(found_by_run_dir).resolve()),
    )
    two_dir = queue_stand_in.make_run_dirs(found_by_job_json)
    two = queue_stand_in.sleeper(tmp_path, "worker", str(two_dir), "--restarted")
    coordinator = queue_stand_in.sleeper(
        tmp_path, str(queue_stand_in.make_run_dirs(run))
    )
    try:
        _write_job_json(two_dir, "running")
        rundir.set_pid(two_dir, two.pid)
        _write_queue(
            [found_by_run_dir, found_by_job_json, not_started, run],
            settings={"cpu_slots": 8},
        )
        sched = make()
        assert sched.tick()
        for entry, proc in ((found_by_run_dir, one), (found_by_job_json, two)):
            assert _states_of(entry) == ["running"]
            taken = _pieces(_entry(entry))[0]["pid"]
            assert code_stand_in.is_process(taken, started=proc.pid)
        piece = _pieces(_entry(run))[0]
        assert piece["state"] == "starting"
        assert code_stand_in.is_process(
            piece["coordinator_pid"], started=coordinator.pid
        )
        # Only the one with no process anywhere was started.
        (start,) = sched.starts.calls
        assert start.args == [
            str(Path(not_started["experiment_dir"]) / "analysis" / "an_03")
        ]
        assert _pieces(_entry(not_started))[0]["pid"] == start.proc.pid
    finally:
        queue_stand_in.stop(one, two, coordinator)


def test_the_search_for_a_process_folds_a_path_by_the_one_rule(
    make, monkeypatch, tmp_path
):
    """Where the system folds letter case the queue spells a run directory in lower
    case, and its process has it as the disk spells it. The search and the check that
    follows it use one rule (``local._fold_path``). It is set here to Windows' rule, so
    a search with a rule of its own fails on every system, not only when run there."""
    run_dir = tmp_path / "Study" / "analysis" / "an_01"
    run_dir.mkdir(parents=True)
    queue_spelling = str(run_dir).lower()
    assert queue_spelling != str(run_dir)
    proc = queue_stand_in.sleeper(tmp_path, str(run_dir))
    try:
        sched = make()
        monkeypatch.setattr(local, "_fold_path", posixpath.normcase)
        assert sched._find_process(queue_spelling) is None
        monkeypatch.setattr(local, "_fold_path", ntpath.normcase)
        found = sched._find_process(queue_spelling)
        assert found is not None
        assert code_stand_in.is_process(found, started=proc.pid)
    finally:
        queue_stand_in.stop(proc)


# --------------------------------------------------------------------------- #
# a piece keeps the identity of each GPU it was given
# --------------------------------------------------------------------------- #
_GPU_NAME = "NVIDIA RTX A6000"
#: Another program has most of this GPU's memory: it is not free, and is given to nothing.
_IN_USE = 40 * GIB
#: The reading at the moment a worker is started, after its piece was given GPU 0: the
#: driver does not answer, the reading lists no GPU, or it no longer lists that one.
_LATER_READINGS = {
    "the driver does not answer": ((), {"state": "unreadable", "error": "Not Loaded"}),
    "the reading lists no GPU": ((), {}),
    "the reading lacks that GPU": ((gpu_readings.gpu(1, used=_IN_USE),), {}),
}
#: What a run asked for: ``(allowed_gpus, gpus_wanted, the compute its job carries)``.
#: Both are given GPU 0 alone, since GPU 1 is in use by another program at the give.
_RUNS = {
    "any free GPU": (
        "any",
        1,
        ComputeTarget("cuda", None, None, None, any_free_gpu=True),
    ),
    "GPUs 0 and 1, of which one is free": (
        [0, 1],
        2,
        ComputeTarget("cuda", [0, 1], None, None),
    ),
}
_BOTH = pytest.mark.parametrize(
    ("later", "run"), list(itertools.product(sorted(_LATER_READINGS), sorted(_RUNS)))
)


def _held(index: int) -> dict:
    """A GPU of ``tests/gpu_readings.py`` as a piece that was given it holds it."""
    return {"index": index, "uuid": gpu_readings.uuid(index), "name": _GPU_NAME}


def _two_gpus_one_free(monkeypatch, tmp_path) -> None:
    gpu_readings.use(
        monkeypatch, tmp_path, gpu_readings.gpu(0), gpu_readings.gpu(1, used=_IN_USE)
    )


def _the_next_reading(sched, monkeypatch, tmp_path, later: str) -> None:
    listed, how = _LATER_READINGS[later]
    gpu_readings.use(monkeypatch, tmp_path, *listed, **how)
    _reread_gpus(sched)


def _gpus_the_worker_uses(monkeypatch, tmp_path, env: dict, run: str) -> list[str]:
    """The GPUs, by uuid, that a worker started by the queue with ``env`` loads its
    job on (``gpus.devices_for``, as every runner asks). The driver answers again by
    then, and a process with no ``CUDA_VISIBLE_DEVICES`` sees both GPUs."""
    for name in ("CUDA_VISIBLE_DEVICES", "DETAIL_GPUS"):
        if name in env:
            monkeypatch.setenv(name, env[name])
        else:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DETAIL_QUEUE_ENTRY", "q-the-entry")
    _two_gpus_one_free(monkeypatch, tmp_path)
    gpu_readings.visible_to_pytorch(monkeypatch, 0, 1)
    devices = core_gpus.devices_for(_RUNS[run][2])
    given = core_gpus.given_gpus()
    seen = [gpu_readings.uuid(0), gpu_readings.uuid(1)] if given is None else given
    return [seen[device] for device in devices]


@_BOTH
def test_a_single_job_started_a_tick_after_it_was_given_its_gpu_still_gets_that_gpu(
    make, exp, monkeypatch, tmp_path, later, run
):
    """The single job's path. The write of the tick that gave the job GPU 0 fails, so
    the tick stops before it starts the worker (*Each tick*, a write that fails). By
    the next tick the reading does not have that GPU. The worker that tick starts is
    on GPU 0 and on no other. Its grant was built from that tick's reading, and was
    empty: a job on any free GPU then failed with "was given none", and a job that
    names GPUs 0 and 1 loaded on both, GPU 1 being another program's."""
    _two_gpus_one_free(monkeypatch, tmp_path)
    sched = make()
    real = scheduler.write_queue_file
    allowed, wanted, _compute = _RUNS[run]
    entry = queue_stand_in.job_entry(exp, gpus_wanted=wanted, allowed_gpus=allowed)
    queue_store.send_request("add", entry)
    monkeypatch.setattr(scheduler, "write_queue_file", _no_space)
    assert sched.tick() is True and sched.starts.calls == []
    _the_next_reading(sched, monkeypatch, tmp_path, later)
    monkeypatch.setattr(scheduler, "write_queue_file", real)
    assert sched.tick() is True
    assert 0 not in [row["index"] for row in _read()["gpus"]]  # this tick's reading
    (start,) = sched.starts.calls
    piece = _pieces(_entry(entry))[0]
    assert (piece["state"], piece["gpus"]) == ("running", [0])
    env = start.kwargs["env"]
    assert _gpus_the_worker_uses(monkeypatch, tmp_path, env, run) == [
        gpu_readings.uuid(0)
    ]
    given = {name: env.get(name) for name in ("CUDA_VISIBLE_DEVICES", "DETAIL_GPUS")}
    assert given == {"CUDA_VISIBLE_DEVICES": gpu_readings.uuid(0), "DETAIL_GPUS": "0"}
    assert piece["granted_gpus"] == [_held(0)]


@_BOTH
def test_a_coordinator_that_reads_its_piece_after_the_gpus_could_not_be_read_still_gets_the_gpu(
    make, exp, monkeypatch, tmp_path, later, run
):
    """The coordinator's path. The scheduler gives a recording GPU 0 and starts the
    run's coordinator, which takes a second or more to come up. Meanwhile a reading
    does not have that GPU, and the file the coordinator first reads says ``starting``
    of its piece beside that reading. The grant it builds for the recording's worker
    is GPU 0 and no other: built from that reading it named none, and the worker did
    what a worker with no grant does (the single job's test says what)."""
    _two_gpus_one_free(monkeypatch, tmp_path)
    sched = make()
    allowed, wanted, _compute = _RUNS[run]
    entry = queue_stand_in.run_entry(
        exp, ("recording_001",), gpus_wanted=wanted, allowed_gpus=allowed
    )
    _add(sched, entry)
    assert [call.module for call in sched.starts.calls] == [
        "detail.executor.coordinator"
    ]
    _the_next_reading(sched, monkeypatch, tmp_path, later)
    assert sched.tick() is True
    assert 0 not in [row["index"] for row in _read()["gpus"]]
    link = QueueLink(entry["id"], 1)
    (piece,) = link.pieces()
    assert (piece["state"], piece["gpus"]) == ("starting", [0])
    grant = link.grant(piece)
    # What ``LocalExecutor.start`` puts in the worker's environment for this grant.
    env = core_gpus.grant_env(grant.gpus)
    assert _gpus_the_worker_uses(monkeypatch, tmp_path, env, run) == [
        gpu_readings.uuid(0)
    ]
    assert grant.gpus == (GrantedGpu(0, gpu_readings.uuid(0), _GPU_NAME),)
    assert env == {"CUDA_VISIBLE_DEVICES": gpu_readings.uuid(0), "DETAIL_GPUS": "0"}
    assert piece["granted_gpus"] == [_held(0)]


def test_a_pieces_gpus_and_their_identity_are_written_together_from_the_add_to_the_end(
    make, exp, monkeypatch, tmp_path
):
    """The two members of a piece that say which GPUs it has, at each point the
    scheduler writes them: empty at the add, the GPUs of the hand-out's reading at
    the give (the one with the most free memory first), and still the piece's once
    it is done."""
    gpu_readings.use(
        monkeypatch,
        tmp_path,
        gpu_readings.gpu(0, used=2 * GIB),
        gpu_readings.gpu(1),
        gpu_readings.gpu(2, name="NVIDIA RTX 2080 Ti"),
    )
    sched = make()
    assert _send(sched, "pause_queue")["ok"]
    two = queue_stand_in.run_entry(
        exp, ("recording_001",), gpus_wanted=2, allowed_gpus=[0, 1]
    )
    waiting = _pieces(_add(sched, two))[0]
    assert (waiting["gpus"], waiting["granted_gpus"]) == ([], [])
    assert _send(sched, "resume_queue")["ok"]
    given = _pieces(_entry(two))[0]
    assert (given["state"], given["gpus"]) == ("starting", [1, 0])
    assert given["granted_gpus"] == [_held(1), _held(0)]
    one = queue_stand_in.run_entry(exp, ("recording_002",), run_id="run_002")
    other = _pieces(_add(sched, one))[0]
    assert other["granted_gpus"] == [
        {"index": 2, "uuid": gpu_readings.uuid(2), "name": "NVIDIA RTX 2080 Ti"}
    ]
    body = {"entry_id": two["id"], "step": 1, "key": "recording_001"}
    assert _send(sched, "finished", {**body, "status": "complete"})["ok"]
    done = _pieces(_entry(two))[0]
    assert (done["state"], done["gpus"]) == ("done", [1, 0])
    assert done["granted_gpus"] == [_held(1), _held(0)]


_NO_IDENTITY = (
    "the queue lists GPU 0 for job and does not hold which GPUs those are, so "
    "nothing was started on them. Start the run again."
)


def test_a_single_job_that_lists_a_gpu_without_its_identity_is_not_started_and_says_why(
    make, exp, ended, monkeypatch, tmp_path
):
    """A ``starting`` piece as a Detail from before the identity was kept left it:
    its GPU by number, and nothing that says which GPU that is. Started with what this
    scheduler can tell of it, its worker would have no GPU assigned. It is not
    started, and the reason is kept for the run's record."""
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0))
    entry = queue_stand_in.job_entry(exp, gpus_wanted=1)
    _set_piece(entry, state="starting", gpus=[0], granted_at="2026-12-15T09:43:11Z")
    _write_queue([entry])
    sched = make()
    assert sched.tick() is True
    assert sched.starts.calls == [] and _entry(entry) is None
    assert ended == [("job", "failed", _NO_IDENTITY)]
    assert [row["reason"] for row in _read()["not_started"]] == [_NO_IDENTITY]


def test_a_coordinators_link_refuses_a_piece_that_lists_a_gpu_without_its_identity(
    exp,
):
    entry = queue_stand_in.run_entry(exp, ("recording_001",))
    _set_piece(entry, state="starting", gpus=[0], granted_at="2026-12-15T09:43:11Z")
    _write_queue([entry], gpus=[{**_held(0), "use": "detail"}])
    link = QueueLink(entry["id"], 1)
    (piece,) = link.pieces()
    with pytest.raises(GrantIdentityError) as refused:
        link.grant(piece)
    assert str(refused.value) == _NO_IDENTITY.replace("for job", "for recording_001")


# --------------------------------------------------------------------------- #
# two schedulers, and one per folder
# --------------------------------------------------------------------------- #
def test_a_queue_file_that_names_another_live_scheduler_stops_this_one(
    make, exp, tmp_path
):
    """The lock can be lost where the folder is on a network drive. Before every write
    the file must still name this scheduler: when it names another that lives, this
    one writes nothing, deletes no request and stops."""
    sched = make()
    other = queue_stand_in.sleeper(tmp_path)
    try:
        taken = _read()
        taken["scheduler"] = {
            "pid": other.pid,
            "create_time": processes.process_start(other.pid),
            "started_at": "2026-12-15T09:42:03Z",
            "code": None,
            "code_key": None,
        }
        taken["settings"]["cpu_slots"] = 7  # what the other one wrote
        _queue_path().write_text(json.dumps(taken), encoding="utf-8")
        queue_store.send_request("pause_queue")
        (path,) = _request_files()
        assert sched.tick() is False
        assert json.loads(_queue_path().read_text(encoding="utf-8-sig")) == taken
        assert path.exists()
        assert (
            sched.lines[-1]
            == f"another scheduler took this queue ({other.pid}); this one is stopping"
        )
    finally:
        queue_stand_in.stop(other)


def test_a_queue_file_that_names_a_scheduler_that_is_gone_or_cannot_be_read_is_written_over(
    make,
):
    sched = make()
    gone = _read()
    gone["scheduler"] = {"pid": _free_pid(), "create_time": 5.0}
    _queue_path().write_text(json.dumps(gone), encoding="utf-8")
    assert _send(sched, "pause_queue")["ok"]
    assert _read()["scheduler"]["pid"] == os.getpid()
    # It is still the only writer: it writes what it holds.
    _queue_path().write_text("{cut sho", encoding="utf-8")
    queue_store.send_request("set", {"cpu_slots": 4})
    assert sched.tick()
    queue = _read()
    assert (queue["paused"], queue["settings"], queue["scheduler"]["pid"]) == (
        True,
        {"cpu_slots": 4},
        os.getpid(),
    )


def test_one_scheduler_per_folder_and_a_short_look_at_the_lock_does_not_stop_a_new_one(
    make, monkeypatch
):
    folder = queue_store.queue_dir()
    # A sender's look at the lock, held a moment while a new scheduler starts.
    looking = threading.Event()
    done = threading.Event()

    def look() -> None:
        with atomic.file_lock(folder / "scheduler.lock"):
            looking.set()
            done.wait(0.4)

    sender = threading.Thread(target=look)
    sender.start()
    assert looking.wait(queue_stand_in.WAIT_S)
    first = make()
    sender.join(queue_stand_in.WAIT_S)
    assert _read()["scheduler"]["pid"] == os.getpid()
    # A second one for the folder gives up, with status 0, and leaves the file alone.
    monkeypatch.setattr(scheduler, "SCHEDULER_LOCK_TRY_S", 0.3)
    before = _queue_path().read_bytes()
    second = make(expect=0)
    assert _queue_path().read_bytes() == before
    assert second.lines == ["another scheduler runs this queue; this one is not needed"]
    assert first.tick()


def test_a_queue_file_a_newer_detail_wrote_is_left_alone(make):
    body = {"schema_version": 2, "scheduler": None, "entries": []}
    _queue_path().write_text(json.dumps(body), encoding="utf-8")
    sched = make(expect=1)
    assert json.loads(_queue_path().read_text(encoding="utf-8-sig")) == body
    assert sched.lines == [_OLDER]
    # It let go of the folder.
    assert not queue_store._lock_taken(queue_store.queue_dir() / "scheduler.lock")


# --------------------------------------------------------------------------- #
# exit
# --------------------------------------------------------------------------- #
def test_it_exits_once_idle_and_a_request_written_while_it_decides_is_not_lost(
    make, exp, monkeypatch
):
    monkeypatch.setenv(scheduler.IDLE_EXIT_ENV, "0")
    sched = make()
    # Paused entries are unfinished: it stays for them.
    entry = queue_stand_in.job_entry(exp)
    assert _send(sched, "pause_queue")["ok"]
    _add(sched, entry)
    assert sched.tick() and sched.tick()
    assert experiment_lock.held_here(exp)
    assert _send(sched, "remove", {"entry_id": entry["id"]})["ok"]
    assert not experiment_lock.held_here(exp)

    # A sender writes its request just as the scheduler has decided to exit: it reads
    # the folder once more under start.lock, sees it, and carries on.
    real = queue_store.request_paths
    looks = []

    def request_paths():
        looks.append(1)
        if len(looks) == 2:
            with monkeypatch.context() as patched:
                patched.setattr(queue_store, "ensure_scheduler", lambda code=None: None)
                queue_store.send_request("resume_queue")
        return real()

    monkeypatch.setattr(queue_store, "request_paths", request_paths)
    assert sched.tick() is True
    assert "exited_at" not in _read()["scheduler"] and _read()["paused"] is True
    monkeypatch.setattr(queue_store, "request_paths", real)
    assert sched.tick() is True and _read()["paused"] is False
    # Idle now: it exits, cleanly, and lets go of the folder.
    assert sched.tick() is False
    assert isinstance(_read()["scheduler"]["exited_at"], str)
    assert not queue_store._lock_taken(queue_store.queue_dir() / "scheduler.lock")
    assert any("exits: the queue is empty" in line for line in sched.lines)


def test_an_exit_that_leaves_an_entry_it_does_not_act_on_is_followed_by_the_restart_pass(
    make, exp, monkeypatch, ended
):
    """A computer restart, then an older Detail's scheduler, then the newer one it
    starts as it exits. No scheduler that acts on the newer entry was there while its
    worker was lost, so the one that follows must treat it as after a restart: cut
    off and paused for a person, not failed as a process it saw die."""
    monkeypatch.setenv(scheduler.IDLE_EXIT_ENV, "0")
    monkeypatch.setattr(scheduler, "_start_scheduler", lambda folder, code: 1)
    theirs = queue_stand_in.job_entry(exp, gpus_wanted=1)
    _write_queue([_newer(theirs, state="running", gpus=[0], pid=_free_pid())])
    older = make()
    assert older.tick() is False
    assert "exited_at" not in _read()["scheduler"]
    assert not queue_store._lock_taken(queue_store.queue_dir() / "scheduler.lock")
    # The newer Detail's scheduler: one that knows the entry's place.
    monkeypatch.setattr(scheduler, "_PLACES", (*scheduler._PLACES, "elsewhere"))
    monkeypatch.setenv(scheduler.IDLE_EXIT_ENV, "3600")
    newer = make()
    assert any("after a restart" in line for line in newer.lines)
    assert newer.tick()
    kept = _entry(theirs)
    assert (kept["paused"], kept["paused_reason"]) == (True, "restart")
    assert _states_of(theirs) == ["cut_off"] and ended == []


# --------------------------------------------------------------------------- #
# between two ticks: a request is applied when it arrives
# --------------------------------------------------------------------------- #
#: A tick so far off that nothing a test waits for can have come from one.
_NO_TICK_S = 30.0
#: How long a test gives what must happen within a few looks. Far below _NO_TICK_S.
_AT_ONCE_S = 5.0


class _Loop:
    """A scheduler's whole loop (``run``) on a thread of the test's: when each tick
    ended, what ``run`` returned, and a way to end it."""

    def __init__(self, sched: scheduler.Scheduler, *, ticks: int | None = None) -> None:
        self.sched = sched
        self.ticked: list[float] = []
        self.returned: list[int] = []
        self._ticks = ticks
        self._over = False
        self._tick = sched.tick
        sched.tick = self._counted
        self._thread = threading.Thread(
            target=lambda: self.returned.append(sched.run()), daemon=True
        )
        self._thread.start()

    def _counted(self) -> bool:
        if self._over:
            return False  # the test is over: nothing more is read or written
        going = self._tick()
        self.ticked.append(time.monotonic())
        return going and len(self.ticked) != self._ticks

    def after_ticks(self, count: int) -> None:
        """Wait until the loop has made ``count`` ticks: it is in its wait by then."""
        code_stand_in.until(
            lambda: len(self.ticked) >= count, f"tick {count} of the loop"
        )

    def ended(self, within: float) -> bool:
        self._thread.join(within)
        return not self._thread.is_alive()

    def end(self) -> None:
        """End the loop in place of its next tick, and wake it for that with a
        request. A loop that no request wakes ends when its wait does, and does
        nothing more."""
        self._over = True
        if self._thread.is_alive():
            queue_store.send_request("hello", {"pid": os.getpid(), "kind": "app"})
            self._thread.join(_AT_ONCE_S)


def test_a_request_that_arrives_between_two_ticks_is_answered_at_once(
    make, monkeypatch
):
    """The next tick is thirty seconds off. The scheduler finds the request in its
    folder at one of its looks and ticks for it. With the tick alone, as before, the
    sender's wait ends with no answer."""
    monkeypatch.setattr(scheduler, "SCHEDULER_TICK_S", _NO_TICK_S)
    loop = _Loop(make(start=False))
    try:
        loop.after_ticks(1)
        sent = time.monotonic()
        answer = queue_store.ask("pause_queue", timeout_s=_AT_ONCE_S)
        assert answer["ok"] is True and time.monotonic() - sent < _AT_ONCE_S
        assert _read()["paused"] is True
        # Each request is its own tick: the second is not kept for the next full one.
        assert queue_store.ask("resume_queue", timeout_s=_AT_ONCE_S)["ok"] is True
        assert _read()["paused"] is False
    finally:
        loop.end()
    assert loop.returned == [0]


def test_with_no_request_a_tick_comes_every_tick_and_none_sooner(make, monkeypatch):
    """The looks between two ticks start none by themselves: three ticks are each a
    whole ``SCHEDULER_TICK_S`` after the one before, and each of them does come."""
    monkeypatch.setattr(scheduler, "SCHEDULER_TICK_S", 0.2)
    sched = make(start=False)
    looks = []
    arrived = sched._a_request_arrived

    def look() -> bool:
        looks.append(arrived())
        return looks[-1]

    sched._a_request_arrived = look
    loop = _Loop(sched, ticks=3)
    assert loop.ended(queue_stand_in.WAIT_S) and loop.returned == [0]
    first, second, third = loop.ticked
    assert second - first >= 0.2 and third - second >= 0.2
    # It looked between the ticks, every REQUEST_LOOK_S, and found nothing.
    assert scheduler.REQUEST_LOOK_S == queue_store.REQUEST_LOOK_S == 0.02
    assert len(looks) >= 4 and not any(looks)


def test_a_tick_that_a_request_started_does_not_put_the_next_full_tick_off(
    make, monkeypatch
):
    """The full ticks keep their pace, and a request's tick is one more. A stand-in
    clock that only the waits move, and a look that finds a request at the times
    given: each wait ends at a request, or when the full tick was already due.

    Counted again from every request's tick, the half second would make whatever a
    tick does by the clock later than it was: the GPU of a job that said ``finished``
    is given on at the first tick that finds its process gone."""
    sched = make()
    now_ms = [100_000]
    arrivals = {100_200, 100_260, 101_340}

    def sleep(seconds: float) -> None:
        now_ms[0] += max(1, round(seconds * 1000))

    patch_module_time(
        monkeypatch, scheduler, monotonic=lambda: now_ms[0] / 1000, sleep=sleep
    )
    sched._a_request_arrived = lambda: now_ms[0] in arrivals
    assert scheduler.SCHEDULER_TICK_S == 0.5
    ended = []
    for _ in range(6):
        sched._wait_for_the_next_tick()
        ended.append(now_ms[0])
    # Two requests, the full tick that was due at 100.5 all the same, the next full
    # tick half a second after it, a request, and the full tick due at 101.5.
    assert ended == [100_200, 100_260, 100_500, 101_000, 101_340, 101_500]


def test_a_request_the_last_tick_left_in_the_folder_starts_no_tick_at_every_look(make):
    """A request whose read the system refuses stays in the folder for up to
    ``REQUEST_READ_TRY_S``, and its sender's later ones behind it. They are read again
    at each full tick, as before. Counted as arrived, they would start a tick every
    ``REQUEST_LOOK_S`` for as long as they stay. A new one does count, once."""
    sched = make()
    assert not sched._a_request_arrived()
    queue_store.send_request("pause_queue")
    queue_store.send_request("resume_queue")
    assert sched._a_request_arrived()  # nothing was opened to say so
    first, second = _request_files()
    with read_refused(first):
        assert sched._a_request_arrived()
        assert sched.tick()
        assert first.exists() and second.exists()
        assert not sched._a_request_arrived()
        queue_store.send_request("set", {"cpu_slots": 3})
        assert sched._a_request_arrived()
        assert sched.tick()
        assert not sched._a_request_arrived()
    assert sched.tick()
    assert _request_files() == [] and not sched._a_request_arrived()


def test_a_look_at_a_requests_folder_that_cannot_be_listed_starts_no_tick(
    make, tmp_path
):
    """The full tick meets the folder next, as before: the look decides nothing. And
    a file in the folder that is no request (the doorway's temporary file, anything
    else) is none to the look either."""
    sched = make()
    folder = Path(sched._requests_dir)
    assert folder == queue_store.queue_dir() / "requests"
    (folder / "notes.txt").write_text("{}", encoding="utf-8")
    (folder / f"{'1' * 20}_12_abcdef.json.tmp").write_text("{}", encoding="utf-8")
    assert not sched._a_request_arrived()
    queue_store.send_request("pause_queue")
    assert sched._a_request_arrived()
    no_folder = tmp_path / "a file, not a folder"
    no_folder.write_text("", encoding="utf-8")
    sched._requests_dir = str(no_folder)
    assert not sched._a_request_arrived()
    sched._requests_dir = str(tmp_path / "nothing here")
    assert not sched._a_request_arrived()


def test_the_loop_exits_once_idle_and_lets_go_of_the_folder(make, monkeypatch):
    """The exit is decided at a tick, by the clock, and the looks between the ticks
    neither start it early nor put it off: the loop ends by itself after the idle
    time, with a clean exit in the file and the lock let go (``stop``)."""
    monkeypatch.setattr(scheduler, "SCHEDULER_TICK_S", 0.05)
    sched = make(start=False)
    monkeypatch.setenv(scheduler.IDLE_EXIT_ENV, "0.3")
    began = time.monotonic()
    loop = _Loop(sched)
    assert loop.ended(queue_stand_in.WAIT_S) and loop.returned == [0]
    assert time.monotonic() - began >= 0.3
    assert isinstance(_read()["scheduler"]["exited_at"], str)
    assert sched.lines[-1] == f"scheduler {os.getpid()} exits: the queue is empty"
    assert not queue_store._lock_taken(queue_store.queue_dir() / "scheduler.lock")


def test_a_request_that_finds_the_queue_taken_by_another_scheduler_ends_the_loop(
    make, monkeypatch, tmp_path
):
    """The tick a request starts makes the same check before it writes as any tick.
    The file names another live scheduler: this one writes nothing, leaves the request
    for the other, and its loop ends and lets go of everything (``stop``), without
    waiting for the next full tick."""
    monkeypatch.setattr(scheduler, "SCHEDULER_TICK_S", _NO_TICK_S)
    sched = make(start=False)
    loop = _Loop(sched)
    other = queue_stand_in.sleeper(tmp_path)
    try:
        loop.after_ticks(1)
        taken = _read()
        taken["scheduler"] = {
            "pid": other.pid,
            "create_time": processes.process_start(other.pid),
            "started_at": "2026-12-15T09:42:03Z",
            "code": None,
            "code_key": None,
        }
        _queue_path().write_text(json.dumps(taken), encoding="utf-8")
        queue_store.send_request("pause_queue")
        (request,) = _request_files()
        assert loop.ended(_AT_ONCE_S) and loop.returned == [0]
        assert json.loads(_queue_path().read_text(encoding="utf-8-sig")) == taken
        assert request.exists()
        assert (
            sched.lines[-1]
            == f"another scheduler took this queue ({other.pid}); this one is stopping"
        )
        assert not queue_store._lock_taken(queue_store.queue_dir() / "scheduler.lock")
    finally:
        loop.end()
        queue_stand_in.stop(other)


# --------------------------------------------------------------------------- #
# a queue file that cannot be read
# --------------------------------------------------------------------------- #
def test_a_queue_file_that_cannot_be_read_is_set_aside_and_the_queue_put_back(
    make, exp, monkeypatch
):
    kept = queue_stand_in.job_entry(exp, run_id="an_01")
    _set_piece(kept, state="running", pid=_free_pid(), run_dir="analysis/an_01")
    _write_queue([kept], clean_exit=True)
    folder = queue_store.queue_dir()
    prev = folder / "queue.prev.json"
    _queue_path().replace(prev)
    then = 1_765_791_723
    os.utime(prev, (then, then))
    _queue_path().write_text(
        '{"schema_version": 1, "entries": [{"id": "q1', encoding="utf-8"
    )
    monkeypatch.setenv(scheduler.IDLE_EXIT_ENV, "0")
    sched = make()
    (aside,) = folder.glob("queue.unreadable-*.json")
    assert aside.read_text(encoding="utf-8-sig").endswith('"q1')
    queue = _read()
    assert queue["rebuilt_at"] == "2025-12-15T09:42:03Z"
    assert any(
        "was put back as it was at 2025-12-15T09:42:03Z" in line for line in sched.lines
    )
    # What it found is treated as after a restart, whatever the earlier file said.
    assert sched.tick()
    assert _entry(kept)["paused_reason"] == "restart" and _read()["rebuilt_at"]
    # The next clean exit clears it.
    assert _send(sched, "cancel", {"entry_id": kept["id"]})["ok"]
    assert sched.tick() is False
    assert _read()["rebuilt_at"] is None and _read()["scheduler"]["exited_at"]
    assert _read()["rebuilt_from_nothing"] is False


@pytest.mark.parametrize("cut_off_by", ["killed", "full disk"])
def test_a_repair_that_was_cut_off_is_done_again_by_the_next_scheduler(
    make, exp, monkeypatch, cut_off_by
):
    """The damaged file is set aside before the repaired one is written. Stopped between
    the two, the next scheduler found no file, started from an empty queue and never
    looked at the earlier copy: the runs that waited were gone without a word."""
    waits = queue_stand_in.job_entry(exp, run_id="an_01")
    queue_files.added_as(queue_stand_in.make_run_dirs(waits), waits)
    _put_back_from([waits])

    class Killed(BaseException):
        pass

    stop = (
        Killed() if cut_off_by == "killed" else OSError(28, "No space left on device")
    )

    def refused(*_args, **_kwargs):
        raise stop

    first = make(start=False)
    with monkeypatch.context() as patched:
        patched.setattr(scheduler, "write_queue_file", refused)
        with pytest.raises(type(stop)):
            first.start()
    first._locks.close()  # its process is gone
    assert not _queue_path().exists()

    sched = make()
    assert [entry["id"] for entry in _read()["entries"]] == [waits["id"]]
    assert _read()["rebuilt_at"] and _read()["rebuilt_from_nothing"] is False
    assert any("The queue's file was missing" in line for line in sched.lines)


def test_after_a_queue_put_back_a_running_job_keeps_its_gpu(
    make, exp, tmp_path, monkeypatch
):
    """The copy is from before the job was given its GPU. Listed with none, its memory
    counted as Detail's own, the GPU read as free and the next job was started on it."""
    runs = queue_stand_in.job_entry(exp, run_id="an_01", gpus_wanted=1)
    waits = queue_stand_in.job_entry(exp, run_id="an_02", gpus_wanted=1)
    folder = queue_stand_in.make_run_dirs(runs)
    queue_files.added_as(folder, runs)
    queue_files.added_as(queue_stand_in.make_run_dirs(waits), waits)
    queue_files.write_job_json(folder, "running")
    worker = queue_stand_in.sleeper(tmp_path, str(folder))
    used = 20 * gpu_readings.GIB
    gpu_readings.use(
        monkeypatch,
        tmp_path,
        gpu_readings.gpu(0, used=used, processes=((worker.pid, used),)),
    )
    given = core_gpus.GrantedGpu(
        index=0, uuid=gpu_readings.uuid(0), name="NVIDIA RTX A6000"
    )
    with monkeypatch.context() as in_the_worker:
        for name, value in core_gpus.grant_env([given]).items():
            in_the_worker.setenv(name, value)
        rundir.update_payload(folder, gpus=core_gpus.job_gpus("cuda"))
    try:
        _put_back_from([runs, waits])
        sched = make()
        sched.tick()
        (found,), (waiting,) = _pieces(_entry(runs)), _pieces(_entry(waits))
        assert (found["state"], found["gpus"]) == ("running", [0])
        assert queue_store.granted_gpus(found) == (given,)
        assert (waiting["state"], waiting["gpus"]) == ("waiting", [])
        assert sched.starts.calls == []
    finally:
        queue_stand_in.stop(worker)


def _put_back_from(entries: list) -> None:
    """The queue's file is damaged, and the copy kept beside it holds ``entries`` as
    they were when it was made, up to a minute before."""
    _write_queue(entries, clean_exit=False, settings={"cpu_slots": 8})
    _queue_path().replace(queue_store.queue_dir() / "queue.prev.json")
    _queue_path().write_text(
        '{"schema_version": 1, "entries": [{"id": "q1', encoding="utf-8"
    )


def test_after_a_queue_put_back_what_started_since_the_copy_is_not_started_again(
    make, exp, tmp_path, ended
):
    """The copy the queue is put back from is up to a minute old, and says ``waiting``
    of a job that was started since. Its worker is at work in its run folder, and
    the scheduler started a second one there. So after a rebuild a waiting piece is
    looked for as a ``starting`` piece with no pid is: a live worker is taken as its
    own, a job that has ended since ends with what its ``job.json`` says, a run's
    live coordinator is taken, and only what has no process anywhere is started."""
    runs = queue_stand_in.job_entry(exp, run_id="an_01")
    ended_since = queue_stand_in.job_entry(exp, run_id="an_02")
    never_started = queue_stand_in.job_entry(exp, run_id="an_03")
    run = queue_stand_in.run_entry(exp, ("recording_001",), gpus_wanted=0)
    worker = queue_stand_in.sleeper(tmp_path, str(queue_stand_in.make_run_dirs(runs)))
    coordinator = queue_stand_in.sleeper(
        tmp_path, str(queue_stand_in.make_run_dirs(run))
    )
    for each in (runs, ended_since, never_started, run):
        queue_files.added_as(queue_stand_in.make_run_dirs(each), each)
    try:
        _write_job_json(queue_stand_in.make_run_dirs(ended_since), "complete")
        _put_back_from([runs, ended_since, never_started, run])
        sched = make()
        assert _read()["rebuilt_at"] is not None
        assert sched.tick()
        started = [call.args for call in sched.starts.calls]
        assert started == [
            [str(Path(never_started["experiment_dir"]) / "analysis" / "an_03")]
        ], f"started again beside what runs: {started}"
        (piece,) = _pieces(_entry(runs))
        assert piece["state"] == "running"
        assert code_stand_in.is_process(piece["pid"], started=worker.pid)
        assert _entry(ended_since) is None and ("job", "complete", None) in ended
        (piece,) = _pieces(_entry(run))
        assert code_stand_in.is_process(
            piece["coordinator_pid"], started=coordinator.pid
        )
        # Nothing was cut off, so nothing waits for a person.
        assert not any(entry["paused"] for entry in _read()["entries"])
    finally:
        queue_stand_in.stop(worker, coordinator)


def test_after_a_queue_put_back_a_run_removed_since_the_copy_is_not_started(
    make, exp, tmp_path, monkeypatch
):
    """The copy says ``waiting`` of a run that was removed after it was made. What says
    so is the run's folder: it is gone, or it names no entry or another one, as after a
    retry was undone or the run was queued again. A folder that cannot be asked, or an
    experiment that is not there, is no such word."""
    runs = {
        name: queue_stand_in.job_entry(exp, run_id=f"an_0{n}")
        for n, name in enumerate(("gone", "undone", "again", "unreadable", "waits"), 1)
    }
    away = queue_stand_in.job_entry(queue_stand_in.experiment(tmp_path / "away"))
    folders = {
        name: queue_stand_in.make_run_dirs(entry)
        for name, entry in runs.items()
        if name != "gone"
    }
    queue_files.added_as(folders["again"], "q0a0b0c")
    queue_files.added_as(folders["waits"], runs["waits"])
    queue_files.added_as(folders["unreadable"], runs["unreadable"]).write_bytes(b"{")
    shutil.rmtree(away["experiment_dir"])
    _put_back_from([*runs.values(), away])
    sched = make()
    assert sched.tick()
    left = [entry["id"] for entry in _read()["entries"]]
    assert left == [runs["unreadable"]["id"], runs["waits"]["id"], away["id"]]
    started = {Path(call.args[0]).name for call in sched.starts.calls}
    assert started == {"an_04", "an_05"}
    assert (
        sum("was removed after the queue's file" in line for line in sched.lines) == 3
    )


@pytest.mark.parametrize("kind", ["resume_queue", "resume_entry"])
def test_a_resume_that_waited_for_the_next_scheduler_resumes_what_was_cut_off(
    make, exp, kind
):
    """The scheduler was killed, and the user's next click is Resume: that request is
    what starts the next scheduler. Applied before the pass that finds out what was cut
    off, it was answered with a yes and resumed nothing."""
    entry = queue_stand_in.job_entry(exp)
    _set_piece(entry, state="running", pid=_free_pid(), granted_at="x")
    _write_queue([entry], clean_exit=False)
    request_id = _left(kind, entry)
    sched = make()
    assert sched.tick()
    assert _read()["answers"][request_id]["ok"] and _entry(entry)["paused"] is False
    assert len(sched.starts.calls) == 1


def test_a_pause_and_a_recordings_cancel_that_waited_act_on_what_was_cut_off(make, exp):
    recordings = ("recording_001", "recording_002")
    entry = queue_stand_in.run_entry(exp, recordings)
    for piece in _pieces(entry):
        piece.update(state="running", pid=_free_pid(), granted_at="x")
    paused = queue_stand_in.job_entry(exp)
    _write_queue([entry, paused], clean_exit=False)
    cancelled = _left("cancel", entry, recording_id="recording_001")
    _left("pause_entry", paused)
    sched = make()
    assert sched.tick() and _read()["answers"][cancelled]["ok"]
    assert _states_of(entry) == ["cancelled", "cut_off"]
    assert _entry(paused)["paused_reason"] == "user" and sched.starts.calls == []


def test_what_a_process_reported_is_applied_before_the_pass(make, exp):
    """A worker that ended while no scheduler ran said so: it was not cut off."""
    entry = queue_stand_in.job_entry(exp)
    _set_piece(entry, state="running", pid=_free_pid(), granted_at="x")
    _write_queue([entry], clean_exit=False)
    _left("finished", entry, step=1, key="job", status="complete", error=None)
    sched = make()
    assert sched.tick() and _entry(entry) is None
    assert not any("was cut off" in line for line in sched.lines)


def _left(kind: str, entry: dict, **more) -> str:
    """A request in the folder with no scheduler to apply it."""
    with pytest.MonkeyPatch.context() as none_starts:
        none_starts.setattr(queue_store, "ensure_scheduler", lambda code=None: None)
        return queue_store.send_request(kind, {"entry_id": entry["id"], **more})


def test_a_queue_that_was_not_put_back_looks_for_no_process_of_a_waiting_piece(
    make, exp, tmp_path
):
    """Only a file put back from an earlier copy can be older than the processes. A
    queue file as its scheduler left it says ``starting`` before a process exists,
    so a waiting piece has none, and a process that merely has the run folder on its
    command line (a viewer, a ``tail``) is not taken for the job's worker."""
    waits = queue_stand_in.job_entry(exp, run_id="an_01")
    other = queue_stand_in.sleeper(tmp_path, str(queue_stand_in.make_run_dirs(waits)))
    try:
        _write_queue([waits], clean_exit=False, settings={"cpu_slots": 8})
        sched = make()
        assert sched.tick()
        (start,) = sched.starts.calls
        assert _pieces(_entry(waits))[0]["pid"] == start.proc.pid != other.pid
    finally:
        queue_stand_in.stop(other)


def test_a_queue_file_whose_read_is_refused_for_a_moment_is_not_set_aside(make, exp):
    kept = queue_stand_in.job_entry(exp, run_id="an_01")
    kept.update(paused=True, paused_reason="user")
    _write_queue([kept])
    with read_refused(_queue_path()) as allow:
        # Longer than the doorway's own retry on Windows (0.2 s).
        timer = threading.Timer(0.6, allow)
        timer.start()
        sched = make()
        timer.join()
    assert _entry(kept) is not None and _read()["rebuilt_at"] is None
    assert not list(queue_store.queue_dir().glob("queue.unreadable-*.json"))
    assert not any("could not be read" in line for line in sched.lines)


def test_a_queue_file_whose_read_stays_refused_is_set_aside(make, exp, monkeypatch):
    assert scheduler.QUEUE_READ_TRY_S == 5
    monkeypatch.setattr(scheduler, "QUEUE_READ_TRY_S", 0)
    _write_queue([queue_stand_in.job_entry(exp, run_id="an_01")])
    with read_refused(_queue_path()):
        make()
    assert _read()["entries"] == [] and _read()["rebuilt_at"]
    assert len(list(queue_store.queue_dir().glob("queue.unreadable-*.json"))) == 1


def test_a_queue_file_that_cannot_be_set_aside_is_not_written_over(monkeypatch):
    _queue_path().write_text("{not json", encoding="utf-8")
    before = _queue_path().read_bytes()

    def refused(src, dst):
        raise PermissionError(13, "in use by another process")

    lines: list[str] = []
    new = scheduler.Scheduler(queue_store.queue_dir(), log=lines.append)
    with monkeypatch.context() as patched:
        patched.setattr(scheduler.os, "rename", refused)
        with pytest.raises(PermissionError):
            new.start()
    new.stop()
    assert _queue_path().read_bytes() == before
    assert len(lines) == 1 and "It was left as it is" in lines[0]


def test_with_no_earlier_copy_either_it_starts_from_an_empty_queue(make):
    folder = queue_store.queue_dir()
    _queue_path().write_text("", encoding="utf-8")
    (folder / "queue.prev.json").write_text("[1, 2", encoding="utf-8")
    sched = make()
    queue = _read()
    assert queue["entries"] == [] and isinstance(queue["rebuilt_at"], str)
    assert len(list(folder.glob("queue.unreadable-*.json"))) == 1
    assert any("no earlier copy of it was found" in line for line in sched.lines)


def test_a_queue_started_from_nothing_says_so_to_the_scheduler_after_it_too(make):
    """Which of the two it was, an earlier copy or nothing, was told by ``rebuilt_at``
    being the scheduler's own start. A scheduler that then ended without a clean exit
    left that time beside the next one's start, and the user was told that the queue
    was put back as it was at that moment, when nothing had been put back."""
    _queue_path().write_text("", encoding="utf-8")
    first = make()
    said = _read()
    assert isinstance(said["rebuilt_at"], str) and said["rebuilt_from_nothing"] is True
    first.stop()  # its lock is let go of, and no exit is written
    second = make()
    queue = _read()
    assert queue["rebuilt_at"] == said["rebuilt_at"]
    assert queue["rebuilt_from_nothing"] is True
    # The next clean exit takes both back.
    second._idle_exit_s = 0.0
    assert second.tick() is False
    assert _read()["rebuilt_at"] is None and _read()["rebuilt_from_nothing"] is False


def test_the_earlier_copy_of_the_queue_is_at_most_a_minute_old(make):
    sched = make()
    prev = queue_store.queue_dir() / "queue.prev.json"
    assert not prev.exists()
    assert _send(sched, "pause_queue")["ok"]
    # The queue as it was before that write.
    assert json.loads(prev.read_text(encoding="utf-8-sig"))["paused"] is False
    assert _send(sched, "set", {"cpu_slots": 9})["ok"]
    assert json.loads(prev.read_text(encoding="utf-8-sig"))["paused"] is False
    old = time.time() - scheduler.QUEUE_PREV_S - 5
    os.utime(prev, (old, old))
    assert _send(sched, "resume_queue")["ok"]
    held = json.loads(prev.read_text(encoding="utf-8-sig"))
    assert (held["paused"], held["settings"]) == (True, {"cpu_slots": 9})
    assert list(queue_store.queue_dir().glob("*.tmp")) == []


def test_a_log_over_five_megabytes_is_renamed_at_the_next_start(tmp_path, monkeypatch):
    assert scheduler.SCHEDULER_LOG_MAX_BYTES == 5 * 1024 * 1024
    monkeypatch.setattr(scheduler, "SCHEDULER_LOG_MAX_BYTES", 100)
    log, before = tmp_path / "scheduler.log", tmp_path / "scheduler.log.1"
    log.write_text("x" * 100, encoding="utf-8")
    assert scheduler.rotate_log(tmp_path) is False and not before.exists()
    before.write_text("the one before", encoding="utf-8")
    log.write_text("y" * 101, encoding="utf-8")
    assert scheduler.rotate_log(tmp_path) is True
    assert before.read_text(encoding="utf-8-sig") == "y" * 101 and not log.exists()
    assert scheduler.rotate_log(tmp_path) is False


def test_a_starting_scheduler_deletes_an_environment_file_a_killed_launch_left(
    make, exp
):
    folder = queue_store.queue_dir() / "env"
    listed = queue_stand_in.job_entry(exp, run_id="an_01")
    listed.update(paused=True, paused_reason="user")
    waiting_add = queue_stand_in.job_entry(exp, run_id="an_02")
    _write_queue([listed])
    _write_request(
        f"{time.time_ns():020d}_{os.getpid()}_abcdef.json",
        {
            "schema_version": 1,
            "id": "r-00000000ff",
            "kind": "add",
            "pid": 1,
            "body": waiting_add,
        },
    )
    old = time.time() - queue_store.REQUEST_PICKUP_S - 60
    for name in (listed["id"], waiting_add["id"], "q0a0b0c", "q1a1b1c"):
        path = folder / f"{name}.json"
        path.write_text("{}", encoding="utf-8")
        if name != "q1a1b1c":  # that launch may still be about to send its add
            os.utime(path, (old, old))
    make()
    assert sorted(path.stem for path in folder.iterdir()) == sorted(
        [listed["id"], waiting_add["id"], "q1a1b1c"]
    )


def test_a_launch_that_is_slow_before_its_add_does_not_lose_its_environment_file(
    make, exp, monkeypatch
):
    """A starting scheduler deletes an environment file that neither an entry nor a
    waiting ``add`` names once it is older than ``REQUEST_PICKUP_S``: a killed
    launch left it. A launch that lives saved its environment, then wrote its
    libraries reference (which lists every installed package), then sent its
    ``add``. When the reference took longer than that and a scheduler started
    meanwhile, the file was deleted under the launch, and its run ended ``failed``
    with *this run's saved environment is missing*. So the environment file is the
    last thing a launch writes before its request, and nothing slow comes between.

    Driven through the launch's own ``add_run`` and a scheduler's whole loop. The
    time that passes is the files' own: every environment file in the folder is made
    older while the reference is written, and a scheduler starts then.
    """
    monkeypatch.setattr(scheduler, "SCHEDULER_TICK_S", 0.05)
    entry = queue_stand_in.job_entry(exp)
    queue_stand_in.env_file(entry).unlink()  # the launch below saves its own
    run_dir = queue_stand_in.make_run_dirs(entry)
    sched = make(start=False)
    loops = []
    record_libraries = local.run_facts.record_libraries

    def slow_reference(path, **kwargs):
        written = record_libraries(path, **kwargs)
        old = time.time() - queue_store.REQUEST_PICKUP_S - 1
        for saved in (queue_store.queue_dir() / "env").glob("*.json"):
            os.utime(saved, (old, old))
        loops.append(_Loop(sched))  # a scheduler starts: another launch's, or a wake
        loops[0].after_ticks(1)
        return written

    monkeypatch.setattr(local.run_facts, "record_libraries", slow_reference)
    try:
        local.add_run(run_dir, entry, code=code_stand_in.session_copy())
        code_stand_in.until(
            lambda: sched.starts.calls or _read()["not_started"],
            "the run to be started, or to be refused a start",
        )
        assert [row["reason"] for row in _read()["not_started"]] == []
        (start,) = sched.starts.calls
        assert start.args == [str(run_dir)] and queue_stand_in.env_file(entry).is_file()
    finally:
        for loop in loops:
            loop.end()


def test_no_environment_file_is_deleted_while_a_waiting_requests_read_is_refused(
    make, exp
):
    """The request may be the ``add`` that names it."""
    waiting_add = queue_stand_in.job_entry(exp, run_id="an_01")
    request = _write_request(
        f"{time.time_ns():020d}_1_abcdef.json",
        {
            "schema_version": 1,
            "id": "r-00000000ff",
            "kind": "add",
            "pid": 1,
            "body": waiting_add,
        },
    )
    environment = queue_store.queue_dir() / "env" / f"{waiting_add['id']}.json"
    environment.write_text("{}", encoding="utf-8")
    old = time.time() - queue_store.REQUEST_PICKUP_S - 60
    os.utime(environment, (old, old))
    with read_refused(request):
        make()
        assert environment.exists()


def test_main_asks_for_its_copy_first_and_takes_one_folder(monkeypatch, capsys):
    """Started by hand, from no copy, it does nothing: not even the folder is made."""
    monkeypatch.delenv("DETAIL_CODE_COPY", raising=False)
    folder = queue_store.queue_dir(create=False)
    assert scheduler.main([str(folder)]) == 1
    assert not folder.exists()
    assert capsys.readouterr().err.strip() == (
        "This process was not started from a run's copy of Detail's code."
    )
    with pytest.raises(SystemExit, match="usage: python -m detail.executor.scheduler"):
        scheduler.main([])


# --------------------------------------------------------------------------- #
# the experiment lock
# --------------------------------------------------------------------------- #
def _holder_kinds(experiment_dir: Path) -> list[str]:
    return [
        yaml.safe_load(path.read_text(encoding="utf-8-sig"))["kind"]
        for path in experiment_lock._holder_files(experiment_dir)
    ]


def test_it_holds_the_experiment_of_every_unfinished_entry_a_paused_one_included(
    make, exp, tmp_path
):
    experiment_lock.set_process_kind("scheduler")
    other_exp = queue_stand_in.experiment(tmp_path / "other")
    sched = make()
    assert _send(sched, "pause_queue")["ok"]
    # Sent under another spelling of the folder: one experiment all the same.
    link_folder(tmp_path / "link", exp)
    entry = queue_stand_in.job_entry(tmp_path / "link")
    second = queue_stand_in.job_entry(other_exp)
    _add(sched, entry)
    _add(sched, second)
    assert entry["experiment_dir"] == queue_store.experiment_key(exp)
    assert _holder_kinds(exp) == ["scheduler"] and _holder_kinds(other_exp) == [
        "scheduler"
    ]
    assert experiment_lock.held_here(exp)
    assert _send(sched, "remove", {"entry_id": entry["id"]})["ok"]
    assert _holder_kinds(exp) == [] and _holder_kinds(other_exp) == ["scheduler"]
    sched.stop()
    assert _holder_kinds(other_exp) == []


def test_an_experiment_another_computer_has_is_given_nothing_until_it_is_free(
    make, exp, tmp_path
):
    lock_stand_in.other_holds(exp)
    free = queue_stand_in.experiment(tmp_path / "free")
    sched = make()
    theirs = queue_stand_in.job_entry(exp, run_id="an_01")
    ours = queue_stand_in.job_entry(free, run_id="an_02")
    _add(sched, theirs)
    _add(sched, ours)
    assert _states_of(theirs) == ["waiting"] and _states_of(ours) == ["running"]
    text = f"paused: this experiment is now open on {lock_stand_in.OTHER_NAME}"
    assert _waiting_for(theirs) == ("other_computer", text)
    assert _entry(theirs)["status_text"] == text
    assert _holder_kinds(exp) == ["app"]  # theirs alone: nothing of this computer's
    # The other computer lets go: the hold is tried again at each tick.
    experiment_lock._lock_path(exp).unlink()
    for holder in experiment_lock._holder_files(exp):
        holder.unlink()
    assert sched.tick()
    assert _states_of(theirs) == ["running"] and experiment_lock.held_here(exp)


def _lock_modules_clock(monkeypatch) -> list[float]:
    """Give the lock module a clock of its own that its sleeps move, and return the
    list every such sleep is added to: none of them is real."""
    now, slept = [1000.0], []

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    patch_module_time(
        monkeypatch, experiment_lock, monotonic=lambda: now[0], sleep=sleep
    )
    return slept


def test_an_experiment_that_cannot_be_taken_at_once_keeps_no_tick_waiting(
    make, exp, tmp_path, monkeypatch
):
    """An experiment whose ``lock.yaml`` is there and empty (a create that never got
    its bytes: a full disk, a killed process). ``hold`` reads such a file again for
    five seconds before it refuses it, and the scheduler asked at every tick: five
    seconds a tick for each such experiment, in which no request of anyone was
    answered. Two of them pass the ten seconds a sender waits. The scheduler's own
    next tick is the second look, so its hold does not wait."""
    stuck = [queue_stand_in.experiment(tmp_path / f"stuck_{n}") for n in (1, 2)]
    for folder in stuck:
        path = experiment_lock._lock_path(folder)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
    sched = make()
    theirs = [queue_stand_in.job_entry(folder) for folder in stuck]
    ours = queue_stand_in.job_entry(exp, run_id="an_02")
    for entry in (*theirs, ours):
        _add(sched, entry)
    slept = _lock_modules_clock(monkeypatch)
    assert sched.tick() and sched.tick()
    assert sum(slept) == 0, f"two ticks waited {sum(slept):.1f} s for their holds"
    text = "paused: this experiment is now open on another computer"
    for entry in theirs:
        assert _states_of(entry) == ["waiting"]
        assert _waiting_for(entry) == ("other_computer", text)
    assert _states_of(ours) == ["running"]
    # The hold is tried again at each tick: once the file is whole, or gone, the
    # experiment is taken and its entry goes on.
    experiment_lock._lock_path(stuck[0]).unlink()
    assert sched.tick()
    assert _states_of(theirs[0]) == ["running"] and experiment_lock.held_here(stuck[0])
    assert _states_of(theirs[1]) == ["waiting"] and sum(slept) == 0


def test_an_experiment_whose_folder_cannot_be_reached_says_so_with_its_path(
    make, exp, tmp_path
):
    """The class: **every reason a thing failed for, told as the one that was thought
    of**. A folder that was moved, or is on a drive that is not connected, was shown as
    open on another computer, which sent its user to look for one."""
    away = queue_stand_in.experiment(tmp_path / "away")
    entry = queue_stand_in.job_entry(away)
    away.rename(tmp_path / "moved")
    sched = make()
    _add(sched, entry)
    # In the system's own words, which are not ``os.strerror``'s on Windows.
    with pytest.raises(FileNotFoundError) as missing:
        os.listdir(away)
    text = (
        f"waiting: Detail cannot reach the experiment's folder {entry['experiment_dir']}"
        f" ({missing.value.strerror})"
    )
    assert _states_of(entry) == ["waiting"] and sched.starts.calls == []
    assert _waiting_for(entry) == ("experiment_unreachable", text)
    assert _entry(entry)["status_text"] == text
    # The look made no folder where the experiment was, and is made again at each tick.
    assert not away.exists()
    (tmp_path / "moved").rename(away)
    assert sched.tick()
    assert _states_of(entry) == ["running"] and experiment_lock.held_here(away)


def test_a_folder_that_goes_away_while_its_run_waits_keeps_the_run_waiting(
    make, exp, tmp_path
):
    """The scheduler holds an experiment from the moment work of it is added, so a drive
    unplugged later left the hold standing: the run was started, its log could not be
    made, and it left the queue as failed. So did every other run that waited there."""
    away = queue_stand_in.experiment(tmp_path / "away")
    sched = make()
    assert _send(sched, "pause_queue")["ok"]
    waits = [queue_stand_in.job_entry(away, run_id=f"an_0{n}") for n in (1, 2)]
    for entry in waits:
        _add(sched, entry)
    assert experiment_lock.held_here(away)
    away.rename(tmp_path / "moved")

    assert _send(sched, "resume_queue")["ok"]
    assert sched.tick()
    assert sched.starts.calls == [] and not away.exists()
    for entry in waits:
        assert _states_of(entry) == ["waiting"]
        assert _waiting_for(entry)[0] == "experiment_unreachable"

    (tmp_path / "moved").rename(away)
    assert sched.tick()
    assert _states_of(waits[0]) == ["running"] and experiment_lock.held_here(away)


def test_a_folder_that_went_away_is_let_go_of_with_its_last_entry(make, tmp_path):
    """A hold kept with no work left there would be refreshed again once the drive is
    back, and tell other computers that the experiment is in use here for as long as
    this scheduler lives. The try that finds the folder gone forgets the hold."""
    away = queue_stand_in.experiment(tmp_path / "away")
    entry = queue_stand_in.job_entry(away)
    sched = make()
    assert _send(sched, "pause_queue")["ok"]
    _add(sched, entry)
    away.rename(tmp_path / "moved")
    assert sched.tick()
    assert _waiting_for(entry)[0] == "experiment_unreachable"

    assert _send(sched, "remove", {"entry_id": entry["id"]})["ok"]
    assert sched.tick()
    (tmp_path / "moved").rename(away)
    assert sched.tick()
    assert not experiment_lock.held_here(away)
    assert queue_store.experiment_key(away) not in {
        str(folder) for folder in experiment_lock._holds
    }


def test_an_experiment_that_is_slow_to_refuse_is_not_tried_at_every_tick(
    make, exp, tmp_path, monkeypatch
):
    """A folder on a network path that is gone answers after 21 s (measured on
    Windows). Tried at every tick, it took the scheduler's whole time, and every
    request of every other experiment waited behind it. It now takes a tenth at most;
    a folder that refuses at once is still tried at each tick."""
    dead = queue_stand_in.experiment(tmp_path / "dead")
    gone = queue_stand_in.experiment(tmp_path / "gone")
    now, tried = [1000.0], []
    hold = experiment_lock.hold
    takes = {
        queue_store.experiment_key(dead): 21.0,
        queue_store.experiment_key(gone): 0.0,
    }

    def held(key, **kwargs):
        if key not in takes:
            return hold(key, **kwargs)
        tried.append(Path(key).name)
        now[0] += takes[key]
        raise OSError(errno.EHOSTDOWN, "Host is down")

    sched = make()
    # Every wait of the scheduler is by this clock, which only the slow folder moves.
    patch_module_time(monkeypatch, scheduler, monotonic=lambda: now[0])
    monkeypatch.setattr(experiment_lock, "hold", held)
    waits = queue_stand_in.job_entry(dead)
    _add(sched, waits)
    _add(sched, queue_stand_in.job_entry(gone))
    ours = queue_stand_in.job_entry(exp, run_id="an_02")
    _add(sched, ours)
    assert tried.count("dead") == 1 and tried.count("gone") == 2
    assert now[0] == 1021.0 and _states_of(ours) == ["running"]
    # It goes on saying why it waits, and is tried again later: 210 s after the try.
    assert _waiting_for(waits)[0] == "experiment_unreachable"
    now[0] = 1021.0 + 209.0
    assert sched.tick() and tried.count("dead") == 1
    now[0] += 2.0
    assert sched.tick() and tried.count("dead") == 2
    # An entry that is added again once the last one left is tried at once.
    for step in ("remove", "removed"):
        assert _send(sched, step, {"entry_id": waits["id"]})["ok"]
    waits = queue_stand_in.job_entry(dead)
    _add(sched, waits)
    assert tried.count("dead") == 3
    # Back, it is taken at the next try.
    del takes[queue_store.experiment_key(dead)]
    now[0] += 211.0
    assert sched.tick()
    assert _states_of(waits) == ["running"]


def test_a_hold_that_is_lost_stops_the_giving(make, exp):
    sched = make()
    assert _send(sched, "pause_queue")["ok"]
    entry = queue_stand_in.job_entry(exp)
    _add(sched, entry)
    lock_stand_in.other_takes_over(exp)
    experiment_lock.LockKeeper.refresh_all()  # the keeper finds it, and tells the scheduler
    assert _send(sched, "resume_queue")["ok"]
    assert _states_of(entry) == ["waiting"] and sched.starts.calls == []
    assert _waiting_for(entry)[0] == "other_computer"
    assert lock_stand_in.OTHER_NAME in _waiting_for(entry)[1]


# --------------------------------------------------------------------------- #
# the GPUs are read off the tick
# --------------------------------------------------------------------------- #
def test_a_read_of_the_gpus_that_does_not_return_makes_them_unreadable_and_the_tick_goes_on(
    make, exp, monkeypatch
):
    release = threading.Event()
    reads = []

    class StuckReader:
        def read(self):
            reads.append(1)
            if len(reads) > 2:
                release.wait(queue_stand_in.WAIT_S)
            return gpu_state.GpuReading(gpu_state.GpuReadingState.READ, gpus=())

        def close(self):
            release.set()

    monkeypatch.setattr(gpu_state, "GpuReader", StuckReader)
    monkeypatch.setattr(scheduler, "GPU_READ_S", 0.01)
    sched = make()
    assert _read()["gpu_reading"] == {"state": "read", "error": None}
    code_stand_in.until(lambda: len(reads) == 3, "the read that hangs")
    monkeypatch.setattr(scheduler, "GPU_READ_TIMEOUT_S", 0.0)
    on_gpu = queue_stand_in.job_entry(exp, run_id="an_01", gpus_wanted=1)
    without = queue_stand_in.job_entry(exp, run_id="an_02")
    _add(sched, on_gpu)
    _add(sched, without)  # each tick returned, with the read still out
    assert _read()["gpu_reading"] == {
        "state": "unreadable",
        "error": "reading the GPUs is taking too long",
    }
    assert _waiting_for(on_gpu) == (
        "gpus_unreadable",
        "waiting: Detail cannot read this computer's GPUs (reading the GPUs is taking too long)",
    )
    assert _states_of(without) == ["running"]
    # Until one returns.
    release.set()
    monkeypatch.setattr(scheduler, "GPU_READ_TIMEOUT_S", 10)
    code_stand_in.until(lambda: len(reads) > 3, "the next read")
    assert sched.tick() and _read()["gpu_reading"]["state"] == "read"


def test_a_read_of_the_gpus_that_raises_makes_them_unreadable_and_the_reader_goes_on(
    make, monkeypatch
):
    """Whatever a read raises, the reader's thread reads again. Ended by an error it
    would leave "a read is running" set, and the scheduler with no reading of its
    GPUs for the rest of its life."""

    class Reader:
        raises: Exception | None = RuntimeError("the driver fell over")

        def read(self):
            if self.raises is not None:
                raise self.raises
            return gpu_state.GpuReading(gpu_state.GpuReadingState.READ, gpus=())

        def close(self):
            pass

    reader = Reader()
    monkeypatch.setattr(gpu_state, "GpuReader", lambda: reader)
    sched = make()
    unreadable = {"state": "unreadable", "error": "the driver fell over"}
    assert _read()["gpu_reading"] == unreadable
    _reread_gpus(sched)
    assert sched.tick() and _read()["gpu_reading"] == unreadable
    reader.raises = None
    _reread_gpus(sched)
    assert sched.tick() and _read()["gpu_reading"] == {"state": "read", "error": None}
    assert sched._watch._thread.is_alive()
    # Said once, however many reads raised it.
    said = [line for line in sched.lines if "the driver fell over" in line]
    assert said == ["the GPUs could not be read: the driver fell over"]


def test_a_log_that_cannot_be_written_does_not_end_the_reader_of_the_gpus():
    """The line that says a read failed is written on the reader's thread. A full
    disk there must not end the thread any more than the read's own error does."""

    class Reader:
        def read(self):
            raise RuntimeError("the driver fell over")

        def close(self):
            pass

    lines, refused = [], []

    def log(line: str) -> None:
        if not refused:
            refused.append(line)
            raise OSError(28, "No space left on device")
        lines.append(line)

    watch = scheduler._GpuWatch(Reader(), log)
    watch.start()
    try:
        code_stand_in.until(lambda: refused, "the write that is refused")

        def said_or_ended() -> bool:
            watch.read_now(0.2)
            return bool(lines) or not watch._thread.is_alive()

        code_stand_in.until(said_or_ended, "the line, at a read after the refusal")
        assert watch._thread.is_alive()
        assert refused == lines == ["the GPUs could not be read: the driver fell over"]
        reading, _began = watch.latest()
        assert reading.state is gpu_state.GpuReadingState.UNREADABLE
        assert reading.error == "the driver fell over"
    finally:
        watch.stop()


# --------------------------------------------------------------------------- #
# real scheduler processes
# --------------------------------------------------------------------------- #
@pytest.fixture
def real():
    """For a test that lets the store start a real scheduler: at its end the
    scheduler of the test's folder, and everything it started, is stopped and reaped."""
    yield
    queue_stand_in.stop_left_running(queue_store.queue_dir(create=False))
    lock_stand_in.forget_holds()


def _log() -> str:
    return (queue_store.queue_dir() / "scheduler.log").read_text(encoding="utf-8-sig")


def test_a_request_starts_a_scheduler_that_answers_and_exits_once_idle(
    real, monkeypatch
):
    folder = queue_store.queue_dir()
    # A log over the limit is renamed by whoever starts the scheduler, before the start.
    monkeypatch.setattr(scheduler, "SCHEDULER_LOG_MAX_BYTES", 100)
    (folder / "scheduler.log").write_text("x" * 200, encoding="utf-8")
    answer = queue_store.ask("pause_queue")
    assert (answer["ok"], answer["message"]) == (True, None)
    assert (folder / "scheduler.log.1").read_text(encoding="utf-8-sig") == "x" * 200
    queue = _read()
    code = code_stand_in.session_copy()
    named = queue["scheduler"]
    assert queue_store.scheduler_alive() and named["pid"] != os.getpid()
    assert (named["code_key"], named["code"]) == (code.key, code.described)
    assert named["create_time"] == processes.process_start(named["pid"])
    assert queue["paused"] is True and f"scheduler {named['pid']} started" in _log()
    # It runs from the sender's copy, is no child of a run, and kept the folder private.
    told = psutil.Process(named["pid"])
    assert told.cmdline()[-4:] == ["-P", "-m", "detail.executor.scheduler", str(folder)]
    assert code_stand_in.same(told.environ()["DETAIL_CODE_COPY"]) == code_stand_in.same(
        code.root
    )
    assert "DETAIL_EXPERIMENT_DIR" not in told.environ()
    # A refusal reaches the sender as the scheduler worded it.
    with pytest.raises(QueueRefusedError) as refused:
        queue_store.ask("remove", {"entry_id": "q0a0b0c"})
    assert str(refused.value) == "q0a0b0c is not in the queue."
    assert "refused request" in _log()
    # One sender's requests are applied in the order it sent them.
    sent = [queue_store.send_request("set", {"cpu_slots": n}) for n in (3, 9, 5)]
    assert all(queue_store.wait_answer(request_id)["ok"] for request_id in sent)
    assert _read()["settings"] == {"cpu_slots": 5}
    # Idle, it exits by itself and says so in the file.
    queue = queue_stand_in.wait_queue(
        lambda q: q["scheduler"].get("exited_at"), "its exit"
    )
    code_stand_in.until(lambda: _gone(named["pid"]), "the scheduler to be gone")
    assert not queue_store.scheduler_alive() and _request_files() == []
    assert "exits: the queue is empty" in _log()


def test_two_senders_at_once_start_one_scheduler(real):
    answers = []
    senders = [
        threading.Thread(
            target=lambda n=n: answers.append(queue_store.ask("set", {"cpu_slots": n}))
        )
        for n in (3, 4)
    ]
    for sender in senders:
        sender.start()
    for sender in senders:
        sender.join(queue_stand_in.WAIT_S)
    assert [answer["ok"] for answer in answers] == [True, True]
    log = _log()
    assert log.count(" started for ") == 1 and "not needed" not in log
    assert log.count("attempt started") == 1  # one process was ever started for it


def test_a_request_left_by_a_sender_that_was_killed_is_picked_up(real):
    """Its sender wrote it and was killed before it could start a scheduler. The next
    Detail that opens picks it up, once it is old enough to have been left."""
    sent_ns = time.time_ns() - (queue_store.REQUEST_PICKUP_S + 1) * 1_000_000_000
    _write_request(
        f"{sent_ns:020d}_1_abcdef.json",
        {
            "schema_version": 1,
            "id": "r-00000000ee",
            "kind": "pause_queue",
            "pid": 1,
            "sent_at": "",
            "body": {},
        },
    )
    assert not queue_store.scheduler_alive()
    queue_store.pick_up_requests()
    assert queue_store.wait_answer("r-00000000ee")["ok"] is True
    assert _read()["paused"] is True and _request_files() == []


def test_a_sender_is_told_when_the_queue_does_not_answer_and_its_request_stays(make):
    # The lock is held here, as by a scheduler that is stuck: none is started.
    with atomic.file_lock(queue_store.queue_dir() / "scheduler.lock"):
        request_id = queue_store.send_request("pause_queue")
        with pytest.raises(QueueNotAnsweringError) as silent:
            queue_store.wait_answer(request_id, 0.2)
    log = queue_store.queue_dir() / "scheduler.log"
    assert (
        str(silent.value)
        == f"The queue on this computer did not answer. See {log} for why."
    )
    (path,) = _request_files()
    # The next scheduler applies it.
    sched = make()
    assert sched.tick() and not path.exists()
    assert queue_store.wait_answer(request_id)["ok"] is True


def test_a_real_job_is_started_from_its_copy_with_its_gpu_and_its_launchers_environment(
    real, exp, monkeypatch, tmp_path
):
    """The worker, started by a real scheduler for a stand-in job. It reports its own
    end (``finished``, ``tests/executor/test_worker_start.py``); a worker that died
    first would be settled from its ``job.json`` once its process was gone."""
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(3))
    stand_ins = queue_stand_in.write_job_runner(tmp_path / "stand_ins")
    monkeypatch.setenv(
        "PYTHONPATH", code_stand_in.path_with(stand_ins, os.environ.get("PYTHONPATH"))
    )
    code = code_stand_in.session_copy()
    launch = queue_stand_in.launch((queue_stand_in.JOB_RUNNER,))
    first = queue_stand_in.job_entry(exp, run_id="an_01", gpus_wanted=1, launch_=launch)
    second = queue_stand_in.job_entry(
        exp, run_id="an_02", gpus_wanted=1, launch_=launch
    )
    first_dir = queue_stand_in.prepare_job(first, hold=True)
    second_dir = queue_stand_in.prepare_job(second)
    # What the launch does right before its add: it writes the environment of the
    # launching process. Not both files before the first add: a scheduler deletes one
    # that nothing names after 5 s, which its own start may take on a busy computer.
    for entry in (first, second):
        with monkeypatch.context() as launcher:
            launcher.delenv("ONLY_THE_SCHEDULER_HAS_THIS", raising=False)
            launcher.setenv("ONLY_THE_LAUNCHER_HAS_THIS", "yes")
            queue_store.write_launch_env(entry["id"])
        monkeypatch.setenv("ONLY_THE_SCHEDULER_HAS_THIS", "yes")
        assert queue_store.ask("add", entry, code=code)["ok"]

    code_stand_in.until((first_dir / "told.json").exists, "the first job to run")
    told = code_stand_in.read_json(first_dir / "told.json")
    env = told["env"]
    assert code_stand_in.same(told["python"]) == code_stand_in.same(code.python)
    assert told["argv"][-1] == str(first_dir)
    assert code_stand_in.same(env["DETAIL_CODE_COPY"]) == code_stand_in.same(code.root)
    assert code_stand_in.same(
        env["PYTHONPATH"].split(os.pathsep)[0]
    ) == code_stand_in.same(code.root)
    assert env["DETAIL_RUNNER_MODULES"] == queue_stand_in.JOB_RUNNER
    assert env["DETAIL_EXPERIMENT_DIR"] == first["experiment_dir"]
    assert "DETAIL_LIBRARIES_FILE" not in env
    # The GPU it was given: by UUID for CUDA, by number for the record.
    assert (
        env["CUDA_VISIBLE_DEVICES"] == gpu_readings.uuid(3)
        and env["DETAIL_GPUS"] == "3"
    )
    assert (env["DETAIL_QUEUE_DIR"], env["DETAIL_QUEUE_ENTRY"]) == (
        str(queue_store.queue_dir()),
        first["id"],
    )
    assert (env["DETAIL_QUEUE_STEP"], env["DETAIL_QUEUE_PIECE"]) == ("1", "job")
    # Its launcher's environment, not the scheduler's.
    assert (
        env["ONLY_THE_LAUNCHER_HAS_THIS"] == "yes"
        and "ONLY_THE_SCHEDULER_HAS_THIS" not in env
    )

    queue = queue_stand_in.wait_queue(
        lambda q: queue_stand_in.piece_of(q, first["id"])["state"] == "running",
        "the first job's pid",
    )
    piece = queue_stand_in.piece_of(queue, first["id"])
    assert code_stand_in.is_process(told["pid"], started=piece["pid"])
    assert (piece["gpus"], piece["run_dir"]) == (
        [3],
        "analysis/an_01",
    )
    assert (
        queue_stand_in.entry_of(queue, first["id"])["status_text"]
        == "analysis · running"
    )
    waiting = queue_stand_in.entry_of(queue, second["id"])
    assert waiting["waiting_for"] == {"code": "gpu", "text": "waiting for a GPU"}
    assert (
        queue["gpus"][0]["use"] == "detail" and not (second_dir / "told.json").exists()
    )
    # The worker's own in-use file keeps the copy, and the scheduler and the worker
    # each hold the experiment.
    in_use = code.root.parent / code_copies.IN_USE_DIRNAME
    assert any(path.name.startswith(f"{piece['pid']}-") for path in in_use.iterdir())
    assert sorted(_holder_kinds(exp)) == ["scheduler", "worker"]

    (first_dir / "hold").unlink()
    code_stand_in.until(
        (second_dir / "told.json").exists, "the second job to be given the GPU"
    )
    assert rundir.read_status(first_dir) == rundir.JobStatus.COMPLETE
    assert (
        code_stand_in.read_json(second_dir / "told.json")["env"]["DETAIL_GPUS"] == "3"
    )
    queue = queue_stand_in.wait_queue(
        lambda q: q["scheduler"].get("exited_at"),
        "both jobs to end and the scheduler to exit",
    )
    assert (
        queue["entries"] == []
        and rundir.read_status(second_dir) == rundir.JobStatus.COMPLETE
    )
    assert list((queue_store.queue_dir() / "env").iterdir()) == []
    code_stand_in.until(lambda: _holder_kinds(exp) == [], "the experiment to be let go")
    assert f"{first['id']}: started detail.executor.worker" in _log()


def _gone(pid: int) -> bool:
    return not psutil.pid_exists(pid) or processes.process_start(pid) is None


def test_with_the_scheduler_and_its_job_killed_the_next_scheduler_pauses_what_was_cut_off(
    real, exp, monkeypatch, tmp_path
):
    """The restart, through real processes: the scheduler and the worker are killed
    outright, the next Detail wakes the queue, and the job that was cut off waits,
    paused, until it is resumed. Then its worker is started again with
    ``--restarted``."""
    gpu_readings.use(monkeypatch, tmp_path, gpu_readings.gpu(0))
    stand_ins = queue_stand_in.write_job_runner(tmp_path / "stand_ins")
    monkeypatch.setenv(
        "PYTHONPATH", code_stand_in.path_with(stand_ins, os.environ.get("PYTHONPATH"))
    )
    launch = queue_stand_in.launch((queue_stand_in.JOB_RUNNER,))
    entry = queue_stand_in.job_entry(exp, gpus_wanted=1, launch_=launch)
    run_dir = queue_stand_in.prepare_job(entry, hold=True)
    queue_store.write_launch_env(entry["id"])
    assert queue_store.ask("add", entry, code=code_stand_in.session_copy())["ok"]
    queue = queue_stand_in.wait_queue(
        lambda q: queue_stand_in.piece_of(q, entry["id"])["state"] == "running",
        "the job to run",
    )
    code_stand_in.until((run_dir / "told.json").exists, "the job's runner to start")
    first_scheduler = queue["scheduler"]["pid"]
    worker = queue_stand_in.piece_of(queue, entry["id"])["pid"]
    for pid in (first_scheduler, worker):
        local._kill_tree(pid, force=True)
    code_stand_in.until(
        lambda: _gone(first_scheduler) and _gone(worker), "both to be gone"
    )
    (run_dir / "told.json").unlink()
    assert not queue_store.scheduler_alive()
    # A killed process lets go of its lock a moment after it reads as gone: its other
    # threads end after its first. A sender in that moment takes it for a live one.
    lock = queue_store.queue_dir() / "scheduler.lock"
    code_stand_in.until(lambda: not queue_store._lock_taken(lock), "its lock")

    queue_store.wake()  # what the next Detail to open does
    queue = queue_stand_in.wait_queue(
        lambda q: queue_stand_in.entry_of(q, entry["id"])["paused"], "the pause"
    )
    cut = queue_stand_in.entry_of(queue, entry["id"])
    assert (cut["paused_reason"], cut["state"]) == ("restart", "cut_off")
    assert queue_stand_in.piece_of(queue, entry["id"])["state"] == "cut_off"
    assert queue["paused"] is False and queue["scheduler"]["pid"] != first_scheduler
    assert queue["gpus"][0]["use"] == "free" and "after a restart" in _log()
    # It waits for a person: nothing was started again by itself.
    assert not (run_dir / "told.json").exists()

    assert queue_store.ask("resume_entry", {"entry_id": entry["id"]})["ok"]
    code_stand_in.until((run_dir / "told.json").exists, "the job to run again")
    told = code_stand_in.read_json(run_dir / "told.json")
    assert told["argv"][-2:] == [str(run_dir), "--restarted"]
    (run_dir / "hold").unlink()
    queue = queue_stand_in.wait_queue(
        lambda q: q["scheduler"].get("exited_at"), "the job to end, and the exit"
    )
    assert queue["entries"] == []
    assert rundir.read_status(run_dir) == rundir.JobStatus.COMPLETE


#: A stand-in coordinator: a run's process, started from the run's copy, that sends a
#: request (so it starts the scheduler), says so, and waits to be killed.
_COORDINATOR = """
import sys
import time
from pathlib import Path

from detail.storage import queue_store

request = queue_store.send_request("pause_queue")
queue_store.wait_answer(request)
Path(sys.argv[1], "asked").write_text(request, encoding="utf-8")
time.sleep(120)
"""


def test_a_scheduler_a_runs_process_started_outlives_the_kill_of_that_run(
    real, exp, monkeypatch, tmp_path
):
    """Its own root: it starts the processes of every later run, so no cancel of the
    run whose process started it may reach it. And it carries nothing of that run."""
    # Its queue is empty: with a test's one second it can exit, cleanly, during the kill
    # (a second or more on Windows), which reads the same as being killed.
    monkeypatch.setenv(scheduler.IDLE_EXIT_ENV, "120")
    stand_ins = tmp_path / "stand_ins"
    stand_ins.mkdir()
    (stand_ins / "queue_coordinator.py").write_text(_COORDINATOR, encoding="utf-8")
    monkeypatch.setenv(
        "PYTHONPATH", code_stand_in.path_with(stand_ins, os.environ.get("PYTHONPATH"))
    )
    run_dir = exp / "runs" / "run_001"
    run_dir.mkdir(parents=True)
    coordinator = local.start_detached(
        "queue_coordinator",
        [str(run_dir)],
        code=code_stand_in.session_copy(),
        experiment_dir=exp,
        runner_modules=("some.runner",),
        log_path=tmp_path / "coordinator.log",
        env={
            "DETAIL_QUEUE_DIR": str(queue_store.queue_dir()),
            "DETAIL_QUEUE_ENTRY": "q0a0b0c",
            "CUDA_VISIBLE_DEVICES": gpu_readings.uuid(0),
            "DETAIL_GPUS": "0",
        },
    )
    try:
        code_stand_in.until(
            (run_dir / "asked").exists,
            "the coordinator's request to be answered",
        )
        named = _read()["scheduler"]
        carried = psutil.Process(named["pid"]).environ()
        for name in (
            "DETAIL_QUEUE_ENTRY",
            "DETAIL_GPUS",
            "CUDA_VISIBLE_DEVICES",
            "DETAIL_EXPERIMENT_DIR",
            "DETAIL_RUNNER_MODULES",
        ):
            assert name not in carried, name
        local.kill_coordinator(run_dir, coordinator.pid)
        coordinator.wait(timeout=queue_stand_in.WAIT_S)
    finally:
        queue_stand_in.stop(coordinator)
    assert queue_store.scheduler_alive()
    assert queue_store.ask("resume_queue")["ok"] is True
    assert _read()["scheduler"]["pid"] == named["pid"] and _read()["paused"] is False
