"""The job queue's folder and its store: what every process but the scheduler does with
the queue (``DESIGN_PLAN.md`` §6 *The job queue*).

**Nothing is started here**, and nothing answers a request: the scheduler is another
module, tested in ``tests/executor/test_scheduler.py``. Where a request would start a
scheduler, the copy it would start from is written down instead (the ``asked``
fixture), and the one call that starts a scheduler is stood in for where the test is of
which copy that is. Where a test needs a
``queue.json`` it writes one by hand, as a scheduler would have left it; where it needs a
request it sends one with the store itself. The queue folder is the test's own: every
test has its own config folder (``conftest._isolate_machine_storage``).

**The classes these hold.**

- *Two processes that disagree about the files.* The queue's two files pass between
  processes that run different copies of Detail, so a request has exactly the keys the
  design text gives it, an entry has one builder, and a reader ignores a key it does not
  know instead of stopping on it.
- *A request that is applied out of order, or twice.* One sender's requests sort in the
  order it sent them, whatever the clock does.
- *A reader that gets in a scheduler's way.* Reading creates nothing and takes no lock.
- *A run nobody knows is waiting.* A run that waits has no process, so "the queue lists
  it" is the only thing that tells it from a run whose process died. The lookups find a
  run in ``queue.json`` and in an ``add`` no scheduler has applied yet, however its
  experiment's folder is spelled, and a cancel that no scheduler answers is not stopped.
- *A read the system refused, met as an error nobody expected.* A question about the
  queue has an answer for a file that cannot be read. It was given for a damaged file
  only, and an ``OSError`` (on Windows, a program that has the file open) went to
  whoever asked: a sender whose request was already in the folder got an error in place
  of its answer.
- *A run failed by an account that cannot see its queue.* There is one queue per user
  account, and two accounts of a computer can open one experiment. A queue has an id,
  made once and never rewritten, so that a waiting run can say which queue it is in.
  Two processes that make the id at once must end with one id, or each account would
  take the other's runs for runs of a queue that is gone.
- *A wait that is the slowest part of a launch.* A running scheduler applies a request
  when it arrives. A sender that looked for its answer only every tenth of a second
  would add up to that much to every launch, so it looks as often as the scheduler does
  for its first second, and no more often than before after that.
- *A secret left readable.* An environment file holds no variable whose name says it
  is a secret, so no token is written to disk. It is still a user's own environment,
  so the folder is the user's alone and the file is written for its owner only. It
  holds no variable that says which run a process belongs to.
"""

from __future__ import annotations

import ast
import collections
import json
import os
import re
import shutil
import stat
import threading
import time
from pathlib import Path

import psutil
import pytest
from pydantic import ValidationError

from detail.configs import queue as queue_config
from detail.configs.queue import QueueSettings
from detail.core import atomic
from detail.core import formats
from detail.core import processes
from detail.core.errors import CodeChangedError
from detail.core.errors import NewerFormatError
from detail.core.errors import QueueError
from detail.core.errors import QueueNotAnsweringError
from detail.core.errors import QueueRefusedError
from detail.core.errors import UnreadableFileError
from detail.executor import local
from detail.storage import code_copies
from detail.storage import experiment_lock
from detail.storage import format_shapes
from detail.storage import locations
from detail.storage import queue_store
from detail.storage import records
from detail.storage.code_copies import CodeCopy
from tests import code_stand_in
from tests import queue_stand_in
from tests.file_handles import read_refused
from tests.module_clock import patch_module_time
from tests.stored_samples import probes
from tests.stored_samples import shapes

_UTC = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")
_POSIX_ONLY = pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")

_LAUNCH = {
    "python": "/env/bin/python",
    "pythonpath": "/config/code/7e577e577e57/9f2c41d07a6be315",
    "code": "v1.3.0 plus 14 changes",
    "code_key": "9f2c41d07a6be315",
    "code_fingerprint": "sha256:" + "9f2c41d07a6be315" * 4,
    "runner_modules": ["detail.pipeline.detection"],
}


def _free_pid() -> int:
    """A pid no process has."""
    pid = 4_000_000
    while psutil.pid_exists(pid):
        pid -= 7
    return pid


def _own_start() -> float:
    return processes.process_start(os.getpid())


def _queue_body(**changes) -> dict:
    """A ``queue.json`` as a scheduler leaves it, with a key this Detail does not know
    at every level."""
    body = {
        "schema_version": 1,
        "computer": "test-computer",
        "scheduler": {
            "pid": os.getpid(),
            "create_time": _own_start(),
            "started_at": "2026-12-15T09:42:03Z",
            "code": "v1.3.0 plus 14 changes",
            "code_key": "9f2c41d07a6be315",
            "from_a_later_detail": True,
        },
        "paused": False,
        "paused_reason": None,
        "paused_at": None,
        "rebuilt_at": None,
        "rebuilt_from_nothing": False,
        "settings": {"cpu_slots": 2},
        "gpus": [],
        "gpu_reading": {"state": "none", "error": None},
        "interactive": [],
        "entries": [
            {
                "id": "q3f9a1c",
                "kind": "run",
                "experiment_dir": "/experiments/open_field",
                "experiment_name": "Open field",
                "label": "detection",
                "added_at": "2026-12-15T09:43:10Z",
                "added_from": "gui",
                "place": "local",
                "paused": False,
                "paused_reason": None,
                "record_before": None,
                "launch": {**_LAUNCH, "from_a_later_detail": 1},
                "state": "waiting",
                "waiting_for": {"code": "gpu", "text": "waiting for a GPU"},
                "status_text": "waiting for a GPU",
                "steps": [
                    {
                        "index": 1,
                        "kind": "processing",
                        "module_id": "detection",
                        "run_id": "run_014",
                        "run_dir": "runs/run_014",
                        "inputs": [],
                        "allowed_gpus": "any",
                        "state": "ready",
                        "check_pid": None,
                        "config": None,
                        "reads": {},
                        "unfit_gpus": [],
                        "from_a_later_detail": [1],
                        "pieces": [
                            {
                                "key": "recording_001",
                                "recording_id": "recording_001",
                                "gpus_wanted": 1,
                                "state": "waiting",
                                "gpus": [],
                                "from_a_later_detail": {},
                            }
                        ],
                    }
                ],
                "chain": None,
                "from_a_later_detail": "kept",
            }
        ],
        "answers": {
            "r-5b2f0c9e1d": {
                "ok": True,
                "message": None,
                "at": "2026-12-15T09:43:10Z",
                "from_a_later_detail": 0,
            }
        },
        "not_started": [
            {
                "entry_id": "q0a0b0c",
                "experiment_dir": "/experiments/open_field",
                "step_kind": "analysis",
                "run_id": "an_02",
                "label": "location",
                "reason": "the entry names no run directory",
                "at": "2026-12-15T09:40:00Z",
                "from_a_later_detail": [],
            }
        ],
        "from_a_later_detail": {"anything": [1, 2]},
    }
    body.update(changes)
    return body


def _write_queue(body: object) -> Path:
    """Put ``body`` where the scheduler writes the queue. Text is written as it is."""
    path = queue_store.queue_dir() / "queue.json"
    text = body if isinstance(body, str) else json.dumps(body)
    path.write_text(text, encoding="utf-8")
    return path


#: The store's own, before the fixture below stands in for it.
_ENSURE_SCHEDULER = queue_store.ensure_scheduler


@pytest.fixture(autouse=True)
def asked(monkeypatch) -> list:
    """Each time the store would have made sure a scheduler runs: the copy it would
    have started one from. Nothing is started in this file."""
    codes: list = []
    monkeypatch.setattr(
        queue_store, "ensure_scheduler", lambda code=None: codes.append(code)
    )
    return codes


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _requests() -> list[Path]:
    return sorted((queue_store.queue_dir(create=False) / "requests").iterdir())


def _tree(folder: Path) -> list[str]:
    return sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*"))


# --------------------------------------------------------------------------- #
# the folder
# --------------------------------------------------------------------------- #
def test_the_queue_folder_is_per_computer_under_the_config_folder(monkeypatch):
    monkeypatch.delenv(queue_store.QUEUE_DIR_ENV, raising=False)
    expected = locations.CONFIG_DIR / "queue" / experiment_lock.computer_id()
    assert queue_store.queue_dir(create=False) == expected
    assert not expected.exists()
    assert queue_store.queue_dir() == expected
    assert _tree(expected) == ["env", "requests"]
    assert queue_store.scheduler_log_path() == expected / "scheduler.log"


@_POSIX_ONLY
def test_the_queue_folder_is_the_users_alone():
    folder = queue_store.queue_dir()
    for each in (folder, folder / "requests", folder / "env"):
        assert stat.S_IMODE(each.stat().st_mode) == 0o700, each


def test_a_process_the_scheduler_started_uses_the_folder_it_was_given(
    tmp_path, monkeypatch
):
    """``DETAIL_QUEUE_DIR`` names the folder, and the computer's id is not asked for."""

    def no_id():
        raise experiment_lock.ComputerIdError("no machine id")

    monkeypatch.setattr(experiment_lock, "computer_id", no_id)
    given = tmp_path / "the-scheduler's" / "queue"
    monkeypatch.setenv(queue_store.QUEUE_DIR_ENV, str(given))
    assert queue_store.queue_dir(create=False) == given and not given.exists()
    assert queue_store.queue_dir() == given
    assert _tree(given) == ["env", "requests"]
    queue_store.send_request("hello")
    assert len(list((given / "requests").iterdir())) == 1


def test_with_no_computer_id_the_folder_cannot_be_named(monkeypatch):
    def no_id():
        raise experiment_lock.ComputerIdError("no machine id")

    monkeypatch.delenv(queue_store.QUEUE_DIR_ENV, raising=False)
    monkeypatch.setattr(experiment_lock, "computer_id", no_id)
    with pytest.raises(experiment_lock.ComputerIdError, match="no machine id"):
        queue_store.queue_dir()
    with pytest.raises(experiment_lock.ComputerIdError):
        queue_store.read_queue()
    assert not (locations.CONFIG_DIR / "queue").exists()


# --------------------------------------------------------------------------- #
# the queue's id
# --------------------------------------------------------------------------- #
def _id_file() -> Path:
    return queue_store.queue_dir(create=False) / "queue_id.yaml"


def test_a_queues_id_is_made_once_and_kept_in_its_folder():
    """A random token, in a file of the queue's folder that is never rewritten."""
    assert queue_store.queue_id(create=False) is None
    assert not queue_store.queue_dir(create=False).exists()  # asking made nothing

    made = queue_store.queue_id()

    assert re.fullmatch(r"[0-9a-f]{16}", made)
    written = _id_file().read_bytes()
    assert written.decode("utf-8").splitlines() == [
        "schema_version: 1",
        f"id: {made}",
    ]
    before = _id_file().stat().st_mtime_ns
    assert queue_store.queue_id() == made
    assert queue_store.queue_id(create=False) == made
    assert (_id_file().read_bytes(), _id_file().stat().st_mtime_ns) == (written, before)


def test_two_queues_have_two_ids(tmp_path, monkeypatch):
    """The id is the folder's: a process the scheduler started reads the id of the
    folder it was given (``DETAIL_QUEUE_DIR``), which is its scheduler's."""
    own = queue_store.queue_id()
    given = tmp_path / "another account's" / "queue"
    monkeypatch.setenv(queue_store.QUEUE_DIR_ENV, str(given))
    assert queue_store.queue_id(create=False) is None
    another = queue_store.queue_id()
    assert another != own
    assert f"id: {another}" in (given / "queue_id.yaml").read_text(encoding="utf-8-sig")
    monkeypatch.delenv(queue_store.QUEUE_DIR_ENV)
    assert queue_store.queue_id() == own


def test_a_process_that_loses_the_race_to_make_the_id_takes_the_winners(monkeypatch):
    """Two processes find no id at the same moment. The file system gives the create
    to one of them; the other must return that one's id, not its own."""
    read = queue_store._read_queue_id
    winner = "00112233445566ff"
    looks = []

    def another_process_wins_after_the_first_look(path):
        found = read(path)
        if not looks:
            assert found is None
            records.create_record_exclusive(path, "queue_id", {"id": winner})
        looks.append(found)
        return found

    monkeypatch.setattr(
        queue_store, "_read_queue_id", another_process_wins_after_the_first_look
    )
    assert queue_store.queue_id() == winner
    assert looks == [None, winner]
    assert f"id: {winner}" in _id_file().read_text(encoding="utf-8-sig")


def test_many_threads_that_make_the_id_at_once_agree_on_one():
    queue_store.queue_dir()
    start = threading.Barrier(8)
    found = []

    def make() -> None:
        start.wait()
        found.append(queue_store.queue_id())

    threads = [threading.Thread(target=make) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(found) == 8 and len(set(found)) == 1
    assert queue_store.queue_id(create=False) == found[0]


def test_an_id_file_made_and_not_yet_written_is_waited_for():
    """The exclusive create makes the file before its text is in it. A process that
    reads it in between waits for the writer, and takes its id."""
    _id_file().parent.mkdir(parents=True)
    _id_file().write_bytes(b"")
    writer = threading.Timer(
        0.2,
        lambda: _id_file().write_text(
            "schema_version: 1\nid: 0123456789abcdef\n", encoding="utf-8"
        ),
    )
    writer.start()
    try:
        assert queue_store.queue_id() == "0123456789abcdef"
    finally:
        writer.join()


@pytest.mark.parametrize(
    "text",
    ["", "schema_version: 1\n", "schema_version: 1\nid: someone\n", "id: [1, 2]\n"],
    ids=["empty", "no id", "not a token", "not text"],
)
def test_an_id_file_that_holds_no_id_is_refused_and_never_replaced(monkeypatch, text):
    """The id is never rewritten: a second id for one queue would make this account's
    own waiting runs another account's. So a file that holds none is said, with what
    to do, and left as it is."""
    monkeypatch.setattr(queue_store, "QUEUE_ID_WAIT_S", 0.05)
    _id_file().parent.mkdir(parents=True)
    _id_file().write_text(text, encoding="utf-8")
    for create in (False, True):
        with pytest.raises(UnreadableFileError) as refused:
            queue_store.queue_id(create=create)
        assert "queue_id.yaml cannot be read" in str(refused.value)
    assert _id_file().read_text(encoding="utf-8-sig") == text
    if "id:" in text or text == "schema_version: 1\n":
        assert str(refused.value) == (
            f"{_id_file()} cannot be read: it holds no queue id. Delete the file: "
            "the queue is given a new id when a run is next added."
        )


def test_a_newer_details_id_file_is_read_by_the_key_this_detail_knows():
    """The file changes only by adding, like the queue's others."""
    _id_file().parent.mkdir(parents=True)
    _id_file().write_text(
        "schema_version: 1\nid: 0123456789abcdef\nfrom_a_later_detail: true\n",
        encoding="utf-8",
    )
    assert queue_store.queue_id() == "0123456789abcdef"


def test_where_a_run_waits_is_this_computer_this_queue_and_what_its_entry_reads(
    tmp_path,
):
    """What a launch writes into its run's libraries reference (``local.add_run``)."""
    experiment_dir = queue_stand_in.experiment(tmp_path / "experiment")
    entry = queue_stand_in.run_entry(
        experiment_dir, ("recording_001", "recording_002"), module_id="tracking"
    )
    reads = [
        {"recording_id": "recording_001", "module_id": "detection", "run_id": "det_01"},
        {"recording_id": None, "module_id": "model", "run_id": "model_002"},
    ]
    entry["steps"][0]["inputs"] = reads
    assert queue_store.queue_id(create=False) is None

    waits = queue_store.where_it_waits(entry)

    assert waits == {
        "computer_id": experiment_lock.computer_id(),
        "queue": queue_store.queue_id(create=False),
        "reads": {
            "inputs": reads,
            "recordings": ["recording_001", "recording_002"],
        },
    }
    assert re.fullmatch(r"[0-9a-f]{16}", waits["queue"])
    # A single job is on no recording, and one that reads nothing says so.
    job = queue_stand_in.job_entry(experiment_dir)
    assert queue_store.where_it_waits(job)["reads"] == {"inputs": [], "recordings": []}


def test_reading_creates_nothing():
    folder = queue_store.queue_dir(create=False)
    assert queue_store.read_queue() is None
    assert queue_store.queue_id(create=False) is None
    assert queue_store.scheduler_alive() is False
    assert queue_store.request_paths() == []
    assert queue_store.read_launch_env("q3f9a1c") is None
    assert queue_store.code_keys_kept() == set()
    assert not folder.exists() and not folder.parent.exists()


def test_the_names_of_the_queues_variables():
    assert queue_store.QUEUE_DIR_ENV == "DETAIL_QUEUE_DIR"
    assert queue_store.QUEUE_ENTRY_ENV == "DETAIL_QUEUE_ENTRY"
    assert queue_store.QUEUE_STEP_ENV == "DETAIL_QUEUE_STEP"
    assert queue_store.QUEUE_PIECE_ENV == "DETAIL_QUEUE_PIECE"
    assert (
        queue_store.ANSWER_WAIT_S,
        queue_store.ANSWER_KEEP_S,
        queue_store.REQUEST_PICKUP_S,
        queue_store.SCHEDULER_START_WAIT_S,
    ) == (10, 600, 5, 10)


# --------------------------------------------------------------------------- #
# one experiment, two spellings
# --------------------------------------------------------------------------- #
def test_two_spellings_of_one_folder_are_one_experiment(tmp_path, monkeypatch):
    real = tmp_path / "experiments" / "open_field"
    real.mkdir(parents=True)
    link = tmp_path / "shortcut"
    try:
        link.symlink_to(real, target_is_directory=True)
    except OSError:
        pytest.skip("this user may not make a symbolic link")
    monkeypatch.chdir(real.parent)
    spellings = [real, str(real), link, "open_field", Path("open_field"), f"{real}/"]
    keys = {queue_store.experiment_key(spelling) for spelling in spellings}
    assert keys == {os.path.normcase(os.path.realpath(real))}
    (key,) = keys
    assert os.path.isabs(key) and isinstance(key, str)


def test_an_experiments_key_folds_letter_case_where_the_system_does(monkeypatch):
    """Windows' ``normcase`` lowers the letters and POSIX's changes nothing, so the fold
    is shown with a stand-in for the one call."""
    assert queue_store.experiment_key("/Some/Experiment") == os.path.normcase(
        os.path.realpath("/Some/Experiment")
    )
    with monkeypatch.context() as patch:
        patch.setattr(queue_store.os.path, "normcase", str.lower)
        folded = queue_store.experiment_key("/Some/Experiment")
    assert folded == os.path.realpath("/Some/Experiment").lower()


# --------------------------------------------------------------------------- #
# queue.json
# --------------------------------------------------------------------------- #
def test_the_queue_reads_back_whole_with_keys_this_detail_does_not_know():
    body = _queue_body()
    _write_queue(body)
    assert queue_store.read_queue() == body
    # Each reader takes what it knows by name and is not stopped by the rest.
    assert queue_store.scheduler_alive() is True
    assert queue_store.code_keys_kept() == {"9f2c41d07a6be315"}
    answer = queue_store.wait_answer("r-5b2f0c9e1d", timeout_s=0)
    assert answer == body["answers"]["r-5b2f0c9e1d"]


@pytest.mark.parametrize(
    "text, what",
    [
        ("{not json", "queue.json cannot be read: line 1, column 2"),
        ("", "queue.json cannot be read: the file is empty."),
        ("[1, 2]", "queue.json cannot be read: the top level is not a mapping."),
        ('{"schema_version": 1, "entr', "queue.json cannot be read: line 1"),
    ],
    ids=["not-json", "empty", "a-list", "cut-short"],
)
def test_a_queue_file_that_cannot_be_read_is_refused_in_words(text, what):
    _write_queue(text)
    with pytest.raises(UnreadableFileError) as refused:
        queue_store.read_queue()
    assert str(refused.value).startswith(what)


def test_a_queue_file_with_a_higher_number_is_a_newer_details():
    _write_queue(_queue_body(schema_version=2))
    with pytest.raises(NewerFormatError) as refused:
        queue_store.read_queue()
    assert str(refused.value) == (
        "This queue was made by a newer Detail. Update Detail to open it."
    )
    assert (refused.value.found, refused.value.supported) == (2, 1)


# --------------------------------------------------------------------------- #
# request files
# --------------------------------------------------------------------------- #
def test_a_request_file_has_exactly_its_keys():
    request_id = queue_store.send_request("pause_entry", {"entry_id": "q3f9a1c"})
    assert re.fullmatch(r"r-[0-9a-f]{10}", request_id)
    (path,) = _requests()
    name = queue_store.REQUEST_NAME.fullmatch(path.name)
    assert name is not None and int(name["pid"]) == os.getpid()
    assert re.fullmatch(rf"\d{{20}}_{os.getpid()}_[0-9a-f]{{6}}\.json", path.name)
    written = _read_json(path)
    assert list(written) == ["schema_version", "id", "kind", "pid", "sent_at", "body"]
    assert written["schema_version"] == 1
    assert written["id"] == request_id
    assert written["kind"] == "pause_entry"
    assert written["pid"] == os.getpid()
    assert _UTC.fullmatch(written["sent_at"])
    assert written["body"] == {"entry_id": "q3f9a1c"}
    assert queue_store.read_request(path) == written


def test_a_request_that_takes_nothing_has_an_empty_body_and_its_own_id():
    first = queue_store.send_request("pause_queue")
    second = queue_store.send_request("pause_queue", {})
    assert first != second
    assert [_read_json(path)["body"] for path in _requests()] == [{}, {}]
    assert [_read_json(path)["id"] for path in _requests()] == [first, second]


def test_one_senders_requests_sort_in_the_order_it_sent_them(monkeypatch):
    """Also when the clock repeats a value or goes back: a stand-in clock."""
    readings = iter([5_000, 5_000, 4_000, 4_001, 9_000, 9_000])
    monkeypatch.setattr(queue_store, "_clock_ns", lambda: next(readings))
    monkeypatch.setattr(queue_store, "_last_sent_ns", 0)
    sent = [queue_store.send_request("move", {"by": step}) for step in range(6)]
    paths = queue_store.request_paths()
    assert [_read_json(path)["id"] for path in paths] == sent
    times = [int(queue_store.REQUEST_NAME.fullmatch(p.name)["sent_ns"]) for p in paths]
    assert times == [5_000, 5_001, 5_002, 5_003, 9_000, 9_001]
    assert all(path.name.startswith(f"{at:020d}_") for path, at in zip(paths, times))


def test_only_a_request_files_own_name_is_read():
    """A file the record doorway was still writing, and anything else in the folder, is
    not a request. The temporary name is the doorway's own, so a change to it changes
    this file's name with it."""
    queue_store.send_request("pause_queue")
    (request,) = _requests()
    folder = request.parent
    half_written = records.temporary_path(request)
    half_written.write_text('{"schema_version": 1, "id": "r-', encoding="utf-8")
    for name in ("notes.txt", "123_45_abcdef.json", f"{'1' * 20}_12_ABCDEF.json"):
        (folder / name).write_text("{}", encoding="utf-8")
    assert len(_requests()) == 5
    assert queue_store.request_paths() == [request]


def test_the_stamp_of_the_queue_file_differs_once_the_file_is_written_again():
    """What a coordinator looks at between two reads. There is none with no file; it
    is the same for a file nobody wrote; and it differs after a write that moves a new
    file into place, as every write of the scheduler does, also when the new file has
    the same length and the same time to the millisecond."""
    path = queue_store.queue_file_path()
    assert path == queue_store.queue_dir(create=False) / "queue.json"
    assert queue_store.queue_file_stamp(path) is None
    assert _write_queue(_queue_body()) == path
    first = queue_store.queue_file_stamp(str(path))
    assert first is not None and queue_store.queue_file_stamp(path) == first
    for _ in range(20):
        before = queue_store.queue_file_stamp(path)
        new = path.with_name("queue.json.new")
        new.write_bytes(path.read_bytes())
        atomic.replace(new, path)
        assert queue_store.queue_file_stamp(path) != before


def test_a_request_with_a_higher_number_is_refused_by_the_read_and_still_names_itself():
    queue_store.send_request("pause_queue")
    (path,) = _requests()
    body = {**_read_json(path), "schema_version": 2, "kind": "a_later_kind"}
    path.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(NewerFormatError) as refused:
        queue_store.read_request(path)
    assert str(refused.value) == (
        "This queue request was made by a newer Detail. Update Detail to open it."
    )
    assert records.parse_record(path, "queue_request")["id"] == body["id"]


def test_every_request_but_hello_and_bye_makes_sure_a_scheduler_runs(asked):
    """``hello`` and ``bye`` never start one: with no scheduler running they wait in
    the folder for the next."""
    assert queue_store.KINDS_THAT_START_NOTHING == {"hello", "bye"}
    code = object()
    queue_store.send_request("hello", {"pid": os.getpid(), "kind": "app"})
    queue_store.send_request("bye", {"pid": os.getpid()})
    assert asked == [] and len(_requests()) == 2
    queue_store.send_request("pause_queue")
    queue_store.send_request("add", {"id": "q3f9a1c"}, code=code)
    assert asked == [None, code]
    assert [_read_json(path)["kind"] for path in _requests()] == [
        "hello",
        "bye",
        "pause_queue",
        "add",
    ]


# --------------------------------------------------------------------------- #
# making sure a scheduler runs
# --------------------------------------------------------------------------- #
@pytest.fixture
def started(monkeypatch) -> list:
    """Stand in for the one call that starts a scheduler: each ``(folder, code)`` it
    was asked to start is written down, and nothing is started."""
    calls: list = []

    def start_scheduler(folder, *, code):
        calls.append((Path(folder), code))
        return os.getpid()

    monkeypatch.setattr(local, "start_scheduler", start_scheduler)
    monkeypatch.setattr(queue_store, "SCHEDULER_START_WAIT_S", 0)
    return calls


def _copy_under_another_key(tmp_path: Path, key: str) -> dict:
    """The ``launch`` of a second stand-in copy of Detail's code: a folder that holds
    the facts file of the session's copy, under another key."""
    session = code_stand_in.session_copy()
    root = tmp_path / "copies" / key
    facts = Path("detail") / "_copy" / "build.yaml"
    (root / facts).parent.mkdir(parents=True)
    (root / facts).write_bytes((session.root / facts).read_bytes())
    launch = session.to_launch(runner_modules=())
    return {**launch, "pythonpath": str(root), "code_key": key}


def test_a_scheduler_for_an_add_starts_from_the_added_entrys_copy(started):
    code = code_stand_in.session_copy()
    _ENSURE_SCHEDULER(code)
    assert started == [(queue_store.queue_dir(), code)]


def test_no_scheduler_is_started_while_one_has_the_folder(started, monkeypatch):
    """A live scheduler that ``queue.json`` names is believed at once: no start, and no
    wait for its lock."""
    folder = queue_store.queue_dir()
    named = {"pid": os.getpid(), "create_time": processes.process_start(os.getpid())}
    (folder / "queue.json").write_text(
        json.dumps({"schema_version": 1, "scheduler": named, "entries": []}),
        encoding="utf-8",
    )
    waits = []
    monkeypatch.setattr(queue_store, "_sleep", waits.append)
    with atomic.file_lock(folder / "scheduler.lock"):
        _ENSURE_SCHEDULER(code_stand_in.session_copy())
        _ENSURE_SCHEDULER()
    assert started == [] and waits == []


def test_a_lock_nobody_lets_go_of_stops_the_start_after_its_wait(started, monkeypatch):
    """A scheduler that is starting has the lock and has not named itself yet: the
    start is given up after the wait, and the sender is told by its answer's wait."""
    monkeypatch.setattr(queue_store, "SCHEDULER_LOCK_WAIT_S", 0.1)
    with atomic.file_lock(queue_store.queue_dir() / "scheduler.lock"):
        _ENSURE_SCHEDULER(code_stand_in.session_copy())
    assert started == []


def test_the_lock_of_a_scheduler_that_was_killed_is_waited_for_and_one_is_started(
    started,
):
    """A killed scheduler's lock is let go of a moment after the process stops being
    listed as running: its last thread has to end first. A start that took "the lock
    is taken" for "a scheduler runs" started none, and nothing else would: the queue
    sat with no scheduler until the next request (8 of 60 runs of the restart test on
    a busy computer). The lock is tried again until it comes free."""
    folder = queue_store.queue_dir()
    gone = {"pid": _free_pid(), "create_time": 1.0}
    (folder / "queue.json").write_text(
        json.dumps({"schema_version": 1, "scheduler": gone, "entries": []}),
        encoding="utf-8",
    )
    taken, let_go = threading.Event(), threading.Event()

    def dying_scheduler() -> None:
        with atomic.file_lock(folder / "scheduler.lock"):
            taken.set()
            let_go.wait(queue_stand_in.WAIT_S)

    holder = threading.Thread(target=dying_scheduler)
    holder.start()
    try:
        assert taken.wait(queue_stand_in.WAIT_S)
        threading.Timer(0.3, let_go.set).start()
        code = code_stand_in.session_copy()
        _ENSURE_SCHEDULER(code)
    finally:
        let_go.set()
        holder.join(queue_stand_in.WAIT_S)
    assert started == [(folder, code)]


def test_for_another_request_it_starts_from_the_copy_of_the_entry_added_last(
    started, tmp_path
):
    """The most recently added entry whose copy is still there: the queue keeps the
    copies its entries name, and one deleted by hand is passed over."""
    entries = [
        _entry_naming("a" * 16, added_at="2026-12-15T09:00:00Z"),
        _entry_naming("b" * 16, added_at="2026-12-17T09:00:00Z"),
        _entry_naming("c" * 16, added_at="2026-12-16T09:00:00Z"),
        _entry_naming("d" * 16, added_at="2026-12-18T09:00:00Z"),
    ]
    for entry in entries[:3]:
        entry["launch"] = _copy_under_another_key(tmp_path, entry["launch"]["code_key"])
    entries[3]["launch"] = dict(_LAUNCH)  # added last, and its copy is gone
    _write_queue(_queue_body(entries=entries, scheduler=None))
    _ENSURE_SCHEDULER()
    ((folder, code),) = started
    assert folder == queue_store.queue_dir()
    assert code == CodeCopy.from_launch(entries[1]["launch"]) and code.key == "b" * 16


def test_with_no_entry_to_start_from_it_starts_from_the_senders_own_code(started):
    _ENSURE_SCHEDULER()
    ((_folder, code),) = started
    assert code == code_stand_in.session_copy()


def test_a_sender_whose_code_changed_starts_nothing_and_leaves_no_request(
    started, monkeypatch
):
    """No entry names a copy to start a scheduler from, and this process's own code
    is no longer what it started with: the request is not sent."""

    def changed():
        raise CodeChangedError("Detail was updated. Restart Detail to start new runs.")

    monkeypatch.setattr(queue_store, "ensure_scheduler", _ENSURE_SCHEDULER)
    monkeypatch.setattr(code_copies.codefiles, "require_unchanged", changed)
    monkeypatch.setattr(code_copies, "current_copy", lambda: None)
    with pytest.raises(CodeChangedError) as refused:
        queue_store.send_request("pause_queue")
    assert str(refused.value) == "Detail was updated. Restart Detail to start new runs."
    assert started == [] and _requests() == []
    # hello and bye start nothing, so they are sent whatever the sender's code is.
    queue_store.send_request("hello", {"pid": os.getpid()})
    assert len(_requests()) == 1


def _write_old_request(kind: str, body: dict, *, age_s: float) -> Path:
    """A request file as a sender killed ``age_s`` seconds ago left it."""
    sent_ns = queue_store._clock_ns() - int(age_s * 1_000_000_000)
    path = queue_store.queue_dir() / "requests" / f"{sent_ns:020d}_1_abcdef.json"
    records.write_record(
        path,
        "queue_request",
        {"id": "r-00000000dd", "kind": kind, "pid": 1, "sent_at": "", "body": body},
    )
    return path


def test_a_request_left_with_no_scheduler_is_picked_up_once_it_is_old_enough(
    asked, tmp_path
):
    queue_store.pick_up_requests()
    assert asked == []  # nothing waits
    path = _write_old_request("pause_queue", {}, age_s=queue_store.REQUEST_PICKUP_S - 2)
    queue_store.pick_up_requests()
    assert asked == []  # its sender may still be about to start one
    path.unlink()
    _write_old_request("hello", {"pid": 1}, age_s=600)
    queue_store.pick_up_requests()
    assert asked == []  # hello and bye alone start nothing
    _write_old_request("pause_queue", {}, age_s=queue_store.REQUEST_PICKUP_S + 1)
    queue_store.pick_up_requests()
    assert asked == [None]


def test_an_add_left_with_no_scheduler_is_picked_up_with_its_own_copy(asked, tmp_path):
    launch = _copy_under_another_key(tmp_path, "e" * 16)
    _write_old_request("add", {"id": "q3f9a1c", "launch": launch}, age_s=60)
    queue_store.pick_up_requests()
    assert asked == [CodeCopy.from_launch(launch)]
    # While a scheduler is alive, what waits is its to apply.
    _write_queue(_queue_body())
    queue_store.pick_up_requests()
    assert len(asked) == 1


@pytest.mark.parametrize(
    "entries, scheduler_runs, wakes",
    [
        ([], False, False),
        ([{"paused": True}, {"paused": True}], False, False),
        ([{"paused": True}, {"paused": False}], False, True),
        ([{}], False, True),
        ([{"paused": False}], True, False),
    ],
)
def test_wake_starts_a_scheduler_only_for_work_that_is_not_paused(
    asked, entries, scheduler_runs, wakes
):
    """After a restart of the computer nothing else starts one. What a restart cut off
    is paused, and waits for a person."""
    gone = {"pid": _free_pid(), "create_time": 1.0}
    listed = [_entry_naming("a" * 16, **entry) for entry in entries]
    body = _queue_body(entries=listed)
    if not scheduler_runs:
        body["scheduler"] = gone
    _write_queue(body)
    queue_store.wake()
    assert asked == ([None] if wakes else [])


def test_wake_does_nothing_with_no_queue_file(asked):
    queue_store.wake()
    assert asked == []


def test_wake_starts_a_scheduler_for_a_damaged_queue_file(asked):
    """Only a scheduler repairs it, and until one has, which runs wait is not known: they
    waited until somebody launched another."""
    _write_queue("{not json")
    queue_store.wake()
    assert asked == [None]


def test_wake_leaves_a_newer_details_queue_file_alone(asked):
    _write_queue({**_queue_body(), "schema_version": 99})
    queue_store.wake()
    assert asked == []


def test_a_queue_file_missing_beside_its_earlier_copy_is_not_an_empty_queue(asked):
    """A scheduler was stopped after it set the damaged file aside. Read as an empty
    queue, every waiting run was failed."""
    _write_queue(_queue_body())
    path = queue_store.queue_file_path()
    path.replace(path.parent / queue_store.QUEUE_PREV_FILENAME)
    with pytest.raises(UnreadableFileError, match="it is missing"):
        queue_store.read_queue()
    queue_store.wake()
    assert asked == [None]


# --------------------------------------------------------------------------- #
# the answer
# --------------------------------------------------------------------------- #
def _answering(monkeypatch, answer: dict | None, *, after: int = 1) -> list[float]:
    """Stand in for the wait between two looks: on look number ``after`` a scheduler's
    ``queue.json`` appears, holding ``answer`` for the one request in the folder. Returns
    the waits that were asked for."""
    waits: list[float] = []

    def wait(seconds: float) -> None:
        waits.append(seconds)
        if len(waits) == after and answer is not None:
            (request,) = queue_store.request_paths()
            _write_queue(_queue_body(answers={_read_json(request)["id"]: answer}))

    monkeypatch.setattr(queue_store, "_sleep", wait)
    return waits


def test_a_sender_waits_until_its_answer_is_in_the_queue(monkeypatch):
    answer = {"ok": True, "message": None, "at": "2026-12-15T09:43:10Z"}
    waits = _answering(monkeypatch, answer, after=3)
    request_id = queue_store.send_request("pause_queue")
    assert queue_store.wait_answer(request_id) == answer
    assert waits == [queue_store.REQUEST_LOOK_S] * 3


def test_a_sender_finds_an_answer_written_right_after_it_asked_within_a_few_looks(
    monkeypatch,
):
    """The answer is written 50 ms after the wait began, as a running scheduler writes
    it. The slower pace is made five seconds here, so a sender that began with it, as
    the code before did, would find the answer only after its first five-second wait:
    the bound holds on a slow computer and cannot be met without the fast looks."""
    monkeypatch.setattr(queue_store, "_ANSWER_POLL_S", 5.0)
    answer = {"ok": True, "message": None, "at": "2026-12-15T09:43:10Z"}
    request_id = queue_store.send_request("pause_queue")
    scheduler = threading.Timer(
        0.05, lambda: _write_queue(_queue_body(answers={request_id: answer}))
    )
    began = time.monotonic()
    scheduler.start()
    try:
        assert queue_store.wait_answer(request_id, timeout_s=20) == answer
    finally:
        scheduler.join(queue_stand_in.WAIT_S)
    assert time.monotonic() - began < 2.0


def test_after_its_first_second_a_sender_looks_for_its_answer_as_often_as_before(
    asked, monkeypatch
):
    """A stand-in clock that only the waits move: fifty looks in the first second, one
    every ``REQUEST_LOOK_S``, then one every ``_ANSWER_POLL_S`` until the wait ends.
    The look for a missing scheduler still comes once a second."""
    now_ms = [100_000]
    waits: list[float] = []

    def wait(seconds: float) -> None:
        waits.append(seconds)
        now_ms[0] += round(seconds * 1000)

    patch_module_time(monkeypatch, queue_store, monotonic=lambda: now_ms[0] / 1000)
    monkeypatch.setattr(queue_store, "_sleep", wait)
    request_id = queue_store.send_request("pause_queue")
    asked.clear()
    with pytest.raises(QueueNotAnsweringError):
        queue_store.wait_answer(request_id, timeout_s=1.5)
    assert (queue_store.REQUEST_LOOK_S, queue_store._ANSWER_POLL_S) == (0.02, 0.1)
    assert waits == [0.02] * 50 + [0.1] * 5
    assert asked == [None]  # no scheduler was named: one was asked for, once


def test_a_request_nothing_answers_raises_and_stays_in_the_folder(monkeypatch):
    waits = _answering(monkeypatch, None)
    request_id = queue_store.send_request("pause_queue")
    log = queue_store.queue_dir(create=False) / "scheduler.log"
    with pytest.raises(QueueNotAnsweringError) as refused:
        # Longer than one look: on Windows a missing queue file is looked for again for
        # about 50 ms.
        queue_store.wait_answer(request_id, timeout_s=0.5)
    assert str(refused.value) == (
        f"The queue on this computer did not answer. See {log} for why."
    )
    assert isinstance(refused.value, QueueError)
    assert isinstance(refused.value, ValueError)
    assert waits  # it looked more than once before it gave up
    assert [_read_json(path)["id"] for path in _requests()] == [request_id]


def test_another_requests_answer_is_not_this_ones():
    _write_queue(_queue_body())
    with pytest.raises(QueueNotAnsweringError, match="did not answer"):
        queue_store.wait_answer("r-0000000000", timeout_s=0)


def test_a_sender_waits_past_a_queue_file_that_cannot_be_read(monkeypatch):
    """A starting scheduler sets such a file aside and writes the queue again."""
    answer = {"ok": True, "message": None, "at": "2026-12-15T09:43:10Z"}
    waits = _answering(monkeypatch, answer, after=2)
    request_id = queue_store.send_request("pause_queue")
    _write_queue("{cut sho")
    assert queue_store.wait_answer(request_id) == answer
    assert len(waits) == 2


def test_a_sender_waits_past_a_queue_file_whose_read_is_refused(monkeypatch):
    answer = {"ok": True, "message": None, "at": "2026-12-15T09:43:10Z"}
    request_id = queue_store.send_request("pause_queue")
    path = _write_queue(_queue_body(answers={request_id: answer}))
    looks = []
    with read_refused(path) as allow:

        def wait(seconds: float) -> None:
            looks.append(seconds)
            allow()

        monkeypatch.setattr(queue_store, "_sleep", wait)
        assert queue_store.wait_answer(request_id) == answer
    assert len(looks) == 1


def test_ask_returns_the_answer_of_a_request_that_was_applied(monkeypatch):
    answer = {"ok": True, "message": None, "at": "2026-12-15T09:43:10Z"}
    _answering(monkeypatch, answer)
    assert queue_store.ask("pause_entry", {"entry_id": "q3f9a1c"}) == answer
    (request,) = _requests()
    assert _read_json(request)["body"] == {"entry_id": "q3f9a1c"}


def test_ask_raises_the_schedulers_own_message_for_a_refusal(monkeypatch):
    message = "detection has started, so it cannot be removed. Cancel it instead."
    _answering(
        monkeypatch, {"ok": False, "message": message, "at": "2026-12-15T09:43:10Z"}
    )
    with pytest.raises(QueueRefusedError) as refused:
        queue_store.ask("remove", {"entry_id": "q3f9a1c"})
    assert str(refused.value) == message
    assert isinstance(refused.value, QueueError)


def test_ask_gives_up_when_nothing_answers(monkeypatch):
    _answering(monkeypatch, None)
    with pytest.raises(QueueNotAnsweringError, match="did not answer"):
        queue_store.ask("pause_queue", timeout_s=0.05)


# --------------------------------------------------------------------------- #
# a sender that waits makes sure a scheduler runs
# --------------------------------------------------------------------------- #
# The class: a start that is skipped once, with nothing to make it again. The start
# that follows a request is given up when the scheduler's lock stays taken for longer
# than its wait (a killed scheduler whose lock the system is slow to let go of). The
# request then sat in the folder with no scheduler until some later request, and its
# sender was told the queue did not answer. The sender is the one process that knows a
# request waits, so it looks again while it waits.
def _a_scheduler_that_answers(monkeypatch) -> list:
    """Stand in for the one call that starts a scheduler: the scheduler it "starts"
    names this process in ``queue.json`` and answers the one request in the folder.
    Each ``(folder, code)`` it was asked to start is written down."""
    calls: list = []

    def start_scheduler(folder, *, code):
        calls.append((Path(folder), code))
        (request,) = queue_store.request_paths()
        answer = {"ok": True, "message": None, "at": "2026-12-15T09:43:10Z"}
        _write_queue(_queue_body(answers={_read_json(request)["id"]: answer}))
        return os.getpid()

    monkeypatch.setattr(local, "start_scheduler", start_scheduler)
    monkeypatch.setattr(queue_store, "ensure_scheduler", _ENSURE_SCHEDULER)
    return calls


def test_a_sender_whose_start_was_skipped_for_a_slow_lock_starts_one_while_it_waits(
    monkeypatch,
):
    """The lock stays taken for the whole of the start that follows the request, so
    that start is given up; then it is let go. The one request is answered all the
    same, by the scheduler its own sender starts while it waits, from the sender's
    copy. No second request is sent."""
    started = _a_scheduler_that_answers(monkeypatch)
    monkeypatch.setattr(queue_store, "SCHEDULER_LOCK_WAIT_S", 0.05)
    monkeypatch.setattr(queue_store, "SCHEDULER_LOOK_S", 0.1)
    folder = queue_store.queue_dir()
    taken, let_go = threading.Event(), threading.Event()
    started_by: list[int] = []  # how many were started, after each look

    def dying_scheduler() -> None:
        with atomic.file_lock(folder / "scheduler.lock"):
            taken.set()
            let_go.wait(queue_stand_in.WAIT_S)

    def ensure_then_let_go(code=None) -> None:
        _ENSURE_SCHEDULER(code)
        started_by.append(len(started))
        let_go.set()  # only once the start after the request has been given up

    monkeypatch.setattr(queue_store, "ensure_scheduler", ensure_then_let_go)
    holder = threading.Thread(target=dying_scheduler)
    holder.start()
    code = code_stand_in.session_copy()
    try:
        assert taken.wait(queue_stand_in.WAIT_S)
        answer = queue_store.ask("add", {"id": "q3f9a1c"}, code=code, timeout_s=5)
    finally:
        let_go.set()
        holder.join(queue_stand_in.WAIT_S)
    assert answer["ok"] is True
    assert started_by[0] == 0  # the start that followed the request started nothing
    # One scheduler, from the sender's copy, and the one request it sent.
    assert started == [(folder, code)]
    assert len(_requests()) == 1


def test_a_start_that_fails_while_a_sender_waits_is_not_raised_from_the_wait(
    monkeypatch,
):
    looked: list = []

    def cannot_start(code=None):
        looked.append(code)
        raise OSError("no more processes")

    request_id = queue_store.send_request("pause_queue")
    monkeypatch.setattr(queue_store, "ensure_scheduler", cannot_start)
    monkeypatch.setattr(queue_store, "SCHEDULER_LOOK_S", 0.05)
    with pytest.raises(QueueNotAnsweringError, match="did not answer"):
        queue_store.wait_answer(request_id, timeout_s=0.3)
    assert looked and set(looked) == {None}  # it tried, with no copy of its own
    assert len(_requests()) == 1


def test_a_sender_that_waits_starts_nothing_while_a_scheduler_runs(asked, monkeypatch):
    """One read of ``queue.json`` each time it looks: the file names a live scheduler
    (this process), so nothing is started, however long the answer takes."""
    request_id = queue_store.send_request("pause_queue")
    _write_queue(_queue_body())
    monkeypatch.setattr(queue_store, "SCHEDULER_LOOK_S", 0.05)
    asked.clear()
    with pytest.raises(QueueNotAnsweringError):
        queue_store.wait_answer(request_id, timeout_s=0.3)
    assert asked == []
    # With no live scheduler named, the same wait asks for one.
    _write_queue(_queue_body(scheduler=None))
    with pytest.raises(QueueNotAnsweringError):
        queue_store.wait_answer(request_id, timeout_s=0.3)
    assert asked and set(asked) == {None}


def test_a_hello_that_waits_for_its_answer_still_starts_no_scheduler(
    asked, monkeypatch
):
    monkeypatch.setattr(queue_store, "SCHEDULER_LOOK_S", 0.05)
    with pytest.raises(QueueNotAnsweringError):
        queue_store.ask("hello", {"pid": os.getpid(), "kind": "app"}, timeout_s=0.3)
    assert asked == []
    with pytest.raises(QueueNotAnsweringError):
        queue_store.ask("pause_queue", timeout_s=0.3)
    assert asked  # the same wait, for a request that does start one


# --------------------------------------------------------------------------- #
# is a scheduler running
# --------------------------------------------------------------------------- #
def test_the_scheduler_is_alive_while_its_process_runs_with_its_start():
    _write_queue(
        _queue_body(scheduler={"pid": os.getpid(), "create_time": _own_start()})
    )
    assert queue_store.scheduler_alive() is True


@pytest.mark.parametrize(
    "scheduler",
    [
        lambda: {"pid": _free_pid(), "create_time": _own_start()},
        # The system gave the pid to a later process: another start.
        lambda: {"pid": os.getpid(), "create_time": _own_start() + 3600},
        lambda: {"pid": os.getpid(), "create_time": _own_start() - 3600},
        lambda: None,
        lambda: {},
        lambda: {"pid": str(os.getpid()), "create_time": _own_start()},
        lambda: {"pid": os.getpid(), "create_time": None},
    ],
    ids=[
        "gone",
        "started-later",
        "started-earlier",
        "none",
        "empty",
        "pid-as-text",
        "no-start",
    ],
)
def test_the_scheduler_is_not_alive(scheduler):
    _write_queue(_queue_body(scheduler=scheduler()))
    assert queue_store.scheduler_alive() is False


def test_no_scheduler_is_alive_in_a_file_that_cannot_be_read():
    _write_queue("{not json")
    assert queue_store.scheduler_alive() is False


def test_a_queue_file_whose_read_is_refused_answers_as_one_that_cannot_be_read(asked):
    own = {"pid": os.getpid(), "create_time": _own_start()}
    listed = [_entry_naming("a" * 16, paused=False)]
    path = _write_queue(_queue_body(scheduler=own, entries=listed))
    assert queue_store._named_itself(os.getpid(), 0.0) is True
    with read_refused(path):
        assert queue_store.scheduler_alive() is False
        assert queue_store._named_itself(os.getpid(), 0.0) is False
        assert queue_store._unfinished_entries() == []
        assert queue_store.code_keys_kept() is None
        queue_store.wake()
    assert asked == []


def test_an_old_request_whose_read_is_refused_is_picked_up_all_the_same(asked):
    path = _write_old_request("pause_queue", {}, age_s=60)
    with read_refused(path):
        queue_store.pick_up_requests()
    assert asked == [None]


def test_asking_whether_a_scheduler_runs_takes_no_lock():
    """Both lock files are held here, as a starting scheduler and its starter hold them.
    A second holder would wait for ever, so the question is asked on a thread; and with
    no lock file there, asking makes none."""
    folder = queue_store.queue_dir()
    _write_queue(_queue_body())
    before = _tree(folder)
    assert queue_store.scheduler_alive() is True
    assert _tree(folder) == before  # no lock file was made
    answers = []
    with atomic.file_lock(folder / "start.lock"):
        with atomic.file_lock(folder / "scheduler.lock"):
            asked = threading.Thread(
                target=lambda: answers.append(queue_store.scheduler_alive()),
                daemon=True,
            )
            asked.start()
            asked.join(timeout=20)
            assert not asked.is_alive(), "scheduler_alive waited for a lock"
    assert answers == [True]


# --------------------------------------------------------------------------- #
# the environment of a run's processes
# --------------------------------------------------------------------------- #
def test_a_launch_keeps_its_environment_for_its_entry(monkeypatch, tmp_path):
    monkeypatch.setenv("DETAIL_TEST_OF_THE_LAUNCHER", "set where the run was launched")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    for name in local.RUN_ENV_VARIABLES:
        # The queue folder's own variable has to name a folder: the file is written there.
        another = (
            str(tmp_path / "another queue")
            if name == queue_store.QUEUE_DIR_ENV
            else "another run's"
        )
        monkeypatch.setenv(name, another)
    path = queue_store.write_launch_env("q3f9a1c")
    assert path == queue_store.queue_dir(create=False) / "env" / "q3f9a1c.json"
    written = _read_json(path)
    assert list(written) == ["schema_version", "entry_id", "written_at", "variables"]
    assert written["schema_version"] == 1
    assert written["entry_id"] == "q3f9a1c"
    assert _UTC.fullmatch(written["written_at"])
    variables = written["variables"]
    assert variables["DETAIL_TEST_OF_THE_LAUNCHER"] == "set where the run was launched"
    assert local.RUN_ENV_VARIABLES
    assert not set(local.RUN_ENV_VARIABLES) & set(variables)
    kept = local.without_secrets(
        {
            name: value
            for name, value in os.environ.items()
            if name not in local.RUN_ENV_VARIABLES
        }
    )
    assert variables == kept
    assert queue_store.read_launch_env("q3f9a1c") == kept
    assert queue_store.read_launch_env("q000000") is None


def test_a_launch_keeps_no_variable_whose_name_says_it_holds_a_secret(monkeypatch):
    """A token is never written to disk: its value is nowhere in the file's bytes,
    whatever the file's shape. A variable whose name only looks like one is kept."""
    monkeypatch.setenv("HF_TOKEN", "hf_a-value-that-must-not-reach-the-disk")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "another-value-kept-off-the-disk")
    monkeypatch.setenv("MONKEY_PATH", "/a/value/that/is/kept")
    path = queue_store.write_launch_env("q3f9a1c")
    written = path.read_bytes().decode("utf-8-sig")
    assert "hf_a-value-that-must-not-reach-the-disk" not in written
    assert "another-value-kept-off-the-disk" not in written
    assert "HF_TOKEN" not in written and "AWS_SECRET_ACCESS_KEY" not in written
    assert "/a/value/that/is/kept" in written
    assert queue_store.read_launch_env("q3f9a1c")["MONKEY_PATH"] == (
        "/a/value/that/is/kept"
    )
    assert _tree(path.parent) == ["q3f9a1c.json"]  # and no temporary file holds it


def test_a_grant_of_gpus_is_not_kept_as_if_the_user_had_set_it(monkeypatch):
    """A launch made by a process that was given GPUs (a coordinator) must not hand that
    grant on to another run as the user's own choice. A ``CUDA_VISIBLE_DEVICES`` the user
    set, with no grant, is theirs and is kept."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaaa")
    monkeypatch.setenv("DETAIL_GPUS", "1")
    queue_store.write_launch_env("q3f9a1c")
    assert "CUDA_VISIBLE_DEVICES" not in queue_store.read_launch_env("q3f9a1c")

    monkeypatch.delenv("DETAIL_GPUS")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    queue_store.write_launch_env("q3f9a1d")
    assert queue_store.read_launch_env("q3f9a1d")["CUDA_VISIBLE_DEVICES"] == "1"


@_POSIX_ONLY
def test_an_environment_file_is_its_owners_alone():
    path = queue_store.write_launch_env("q3f9a1c")
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert _tree(path.parent) == ["q3f9a1c.json"]  # no temporary file is left


def test_an_environment_file_that_names_no_variables_gives_none_back():
    path = queue_store.write_launch_env("q3f9a1c")
    path.write_text(
        json.dumps({"schema_version": 1, "entry_id": "q3f9a1c", "later": {}}),
        encoding="utf-8",
    )
    assert queue_store.read_launch_env("q3f9a1c") is None


def test_an_environment_file_that_cannot_be_read_is_refused_in_words():
    path = queue_store.write_launch_env("q3f9a1c")
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(UnreadableFileError, match="q3f9a1c.json cannot be read"):
        queue_store.read_launch_env("q3f9a1c")


# --------------------------------------------------------------------------- #
# the one builder of an entry
# --------------------------------------------------------------------------- #
_NONE = type(None)
#: What the sender writes of an entry, a step and a piece, with each key's type as the
#: design text's tables give it. The scheduler writes every other key.
_ENTRY = {
    "id": str,
    "kind": str,
    "experiment_dir": str,
    "experiment_name": str,
    "label": str,
    "added_at": str,
    "added_from": str,
    "place": str,
    "record_before": (dict, _NONE),
    "launch": dict,
    "steps": list,
    "chain": _NONE,
}
_STEP = {
    "index": int,
    "kind": str,
    "module_id": str,
    "run_id": (str, _NONE),
    "run_dir": (str, _NONE),
    "inputs": list,
    "allowed_gpus": (str, list),
    "state": str,
    "check_pid": _NONE,
    "config": _NONE,
    "reads": dict,
    "unfit_gpus": list,
    "pieces": list,
}
_PIECE = {
    "key": str,
    "recording_id": (str, _NONE),
    "gpus_wanted": int,
    "state": str,
}

_DETECTION = queue_store.StepSpec(
    kind="processing",
    module_id="detection",
    run_id="run_014",
    run_dir="runs/run_014",
    allowed_gpus="any",
    pieces=(
        ("recording_001", "recording_001", 1),
        ("recording_002", "recording_002", 1),
    ),
)
_TRAINING = queue_store.StepSpec(
    kind="model",
    module_id="yolo_train",
    run_id=None,
    run_dir=None,
    allowed_gpus=[1, 0],
    pieces=(("job", None, 2),),
    inputs=({"recording_id": None, "module_id": "dataset", "run_id": "dataset_004"},),
)


def _has_types(found: dict, expected: dict) -> None:
    assert list(found) == list(expected)
    for key, kinds in expected.items():
        assert isinstance(found[key], kinds), (key, found[key])
        assert not isinstance(found[key], bool) or kinds is bool, key


def test_an_entry_has_every_key_the_sender_writes_with_its_type(experiment_dir):
    entry = queue_store.entry_for_run(
        experiment_dir,
        "run",
        [_DETECTION, _TRAINING],
        label="detection",
        launch=_LAUNCH,
        added_from="cli",
    )
    _has_types(entry, _ENTRY)
    assert re.fullmatch(r"q[0-9a-f]{6}", entry["id"])
    assert entry["kind"] == "run"
    assert entry["experiment_dir"] == queue_store.experiment_key(experiment_dir)
    assert entry["experiment_name"] == "test_experiment"
    assert entry["label"] == "detection"
    assert _UTC.fullmatch(entry["added_at"])
    assert entry["added_from"] == "cli"
    assert entry["place"] == "local"
    assert entry["record_before"] is None
    assert entry["launch"] == _LAUNCH and entry["launch"] is not _LAUNCH
    assert entry["chain"] is None

    first, second = entry["steps"]
    for step in (first, second):
        _has_types(step, _STEP)
        assert step["state"] == "ready"
        assert (step["check_pid"], step["config"]) == (None, None)
        assert (step["reads"], step["unfit_gpus"]) == ({}, [])
        for piece in step["pieces"]:
            _has_types(piece, _PIECE)
            assert piece["state"] == "waiting"
    assert [step["index"] for step in entry["steps"]] == [1, 2]
    assert first == queue_store.step_entry(1, _DETECTION)
    assert (first["kind"], first["module_id"]) == ("processing", "detection")
    assert (first["run_id"], first["run_dir"]) == ("run_014", "runs/run_014")
    assert (first["inputs"], first["allowed_gpus"]) == ([], "any")
    assert [
        (piece["key"], piece["recording_id"], piece["gpus_wanted"])
        for piece in first["pieces"]
    ] == list(_DETECTION.pieces)
    assert (second["run_id"], second["run_dir"]) == (None, None)
    assert second["inputs"] == list(_TRAINING.inputs)
    assert second["allowed_gpus"] == [1, 0]
    assert second["pieces"] == [
        {"key": "job", "recording_id": None, "gpus_wanted": 2, "state": "waiting"}
    ]


def test_every_entry_has_a_new_id(experiment_dir):
    ids = {
        queue_store.entry_for_run(
            experiment_dir,
            "job",
            [_TRAINING],
            label="training",
            launch=_LAUNCH,
            added_from="api",
        )["id"]
        for _ in range(50)
    }
    assert len(ids) == 50


def test_an_entry_names_its_experiment_in_the_one_spelling(experiment_dir, tmp_path):
    link = tmp_path.parent / f"{tmp_path.name}-link"
    try:
        link.symlink_to(experiment_dir, target_is_directory=True)
    except OSError:
        pytest.skip("this user may not make a symbolic link")
    entries = [
        queue_store.entry_for_run(
            spelling,
            "run",
            [_DETECTION],
            label="detection",
            launch=_LAUNCH,
            added_from="gui",
        )
        for spelling in (experiment_dir, str(link), link)
    ]
    assert {entry["experiment_dir"] for entry in entries} == {
        os.path.normcase(os.path.realpath(experiment_dir))
    }


def test_what_a_launch_replaced_is_stored_as_it_is_passed(experiment_dir):
    before = {
        "status": "partial",
        "per_recording": {"recording_002": {"status": "failed", "run_id": "det_04"}},
        "libraries": None,
    }
    entry = queue_store.entry_for_run(
        experiment_dir,
        "run",
        [_DETECTION],
        label="detection",
        launch=_LAUNCH,
        added_from="gui",
        record_before=before,
    )
    assert entry["record_before"] == before


@pytest.mark.parametrize("allowed", ["any", [0, 2], [], ["mps"]])
def test_a_step_carries_the_gpus_it_may_use_as_they_were_given(allowed):
    spec = queue_store.StepSpec("analysis", "locations", "an_03", None, allowed, ())
    step = queue_store.step_entry(4, spec)
    assert step["allowed_gpus"] == allowed
    assert (step["index"], step["pieces"], step["inputs"]) == (4, [], [])


def test_an_entry_goes_into_a_request_and_comes_back_the_same(experiment_dir):
    entry = queue_store.entry_for_run(
        experiment_dir,
        "run",
        [_DETECTION, _TRAINING],
        label="detection",
        launch=_LAUNCH,
        added_from="gui",
        record_before={"status": "failed", "libraries": {"python": "3.12"}},
    )
    queue_store.send_request("add", entry)
    (path,) = queue_store.request_paths()
    assert queue_store.read_request(path)["body"] == entry


# --------------------------------------------------------------------------- #
# which entry a run has, and telling the queue of a cancel
# --------------------------------------------------------------------------- #
def _an_experiment_and_two_other_spellings(tmp_path, monkeypatch) -> tuple:
    """An experiment, with its folder spelled through a symbolic link and as a relative
    path from the working folder."""
    real = queue_stand_in.experiment(tmp_path / "experiments" / "open_field")
    link = tmp_path / "shortcut"
    try:
        link.symlink_to(real, target_is_directory=True)
    except OSError:
        pytest.skip("this user may not make a symbolic link")
    monkeypatch.chdir(real.parent)
    return real, link, Path("open_field")


def test_a_run_is_found_in_the_queue_file_however_its_experiment_is_spelled(
    tmp_path, monkeypatch
):
    real, link, relative = _an_experiment_and_two_other_spellings(tmp_path, monkeypatch)
    run = queue_stand_in.run_entry(link, run_id="run_014")
    job = queue_stand_in.job_entry(relative, run_id="an_03")
    elsewhere = queue_stand_in.run_entry(
        queue_stand_in.experiment(tmp_path / "another"), run_id="run_014"
    )
    # As the scheduler lists them: with what it writes of an entry beside the sender's.
    _write_queue(_queue_body(entries=[elsewhere, {**run, "state": "waiting"}, job]))

    for spelling in (real, str(real), link, relative, "open_field"):
        found = queue_store.find_entry(spelling, "processing", "run_014")
        assert found == {**run, "state": "waiting"}, spelling
        assert queue_store.find_entry(spelling, "analysis", "an_03") == job
    assert queue_store.find_entry(tmp_path / "another", "processing", "run_014") == (
        elsewhere
    )
    # The step's kind and the run's id both have to be the entry's.
    assert queue_store.find_entry(real, "analysis", "run_014") is None
    assert queue_store.find_entry(real, "processing", "run_015") is None
    assert queue_store.find_entry(tmp_path / "third", "processing", "run_014") is None


def test_a_run_is_found_in_an_add_that_no_scheduler_has_applied_yet(
    tmp_path, monkeypatch
):
    """A launch the scheduler has not answered: its record says ``pending`` and only
    its request names it. Found, it is not failed as ``not in the queue``."""
    real, link, relative = _an_experiment_and_two_other_spellings(tmp_path, monkeypatch)
    entry = queue_stand_in.run_entry(real, run_id="run_014")
    assert queue_store.find_entry(real, "processing", "run_014") is None  # no file yet
    queue_store.send_request("pause_entry", {"entry_id": entry["id"]})
    queue_store.send_request("add", {**entry, "position": 1})

    for spelling in (real, link, relative):
        assert queue_store.find_entry(spelling, "processing", "run_014") == entry
    # With a queue file that does not list it yet, too; and once the scheduler has
    # listed it, the file's entry is the one given, whatever the request still says.
    _write_queue(_queue_body(entries=[]))
    assert queue_store.find_entry(real, "processing", "run_014") == entry
    _write_queue(_queue_body(entries=[{**entry, "state": "running"}]))
    assert queue_store.find_entry(real, "processing", "run_014")["state"] == "running"


def test_a_request_that_cannot_be_read_hides_no_other_run(experiment_dir):
    entry = queue_stand_in.run_entry(experiment_dir, run_id="run_014")
    queue_store.send_request("add", entry)
    newer = queue_store.queue_dir() / "requests" / f"{1:020d}_{os.getpid()}_abcdef.json"
    newer.write_text(json.dumps({"schema_version": 99, "id": "r-1"}), encoding="utf-8")
    cut = queue_store.queue_dir() / "requests" / f"{2:020d}_{os.getpid()}_abcdef.json"
    cut.write_text("{cut sho", encoding="utf-8")
    assert queue_store.find_entry(experiment_dir, "processing", "run_014") == entry


@pytest.mark.parametrize(
    "lookup",
    [
        lambda folder: queue_store.find_entry(folder, "processing", "run_014"),
        lambda folder: queue_store.entry_of_run_dir(folder / "analysis" / "an_03"),
        lambda folder: queue_store.not_started(folder, "analysis", "an_03"),
    ],
    ids=["find_entry", "entry_of_run_dir", "not_started"],
)
def test_a_lookup_in_a_queue_file_that_cannot_be_read_raises(lookup, experiment_dir):
    """Never "not listed": the caller cannot tell, and leaves the run alone."""
    _write_queue("{cut sho")
    with pytest.raises(UnreadableFileError, match="queue.json cannot be read"):
        lookup(experiment_dir)
    _write_queue(_queue_body(schema_version=99))
    with pytest.raises(NewerFormatError):
        lookup(experiment_dir)


def test_a_single_jobs_entry_is_found_by_its_run_directory(tmp_path, monkeypatch):
    real, link, relative = _an_experiment_and_two_other_spellings(tmp_path, monkeypatch)
    job = queue_stand_in.job_entry(real, run_id="an_03")
    waiting = queue_stand_in.job_entry(
        real, run_id="model_002", run_dir="models/model_002", kind="model"
    )
    run = queue_stand_in.run_entry(real, run_id="run_014")
    piece = {
        **run["steps"][0]["pieces"][0],
        "state": "running",
        "run_dir": "recordings/recording_001/detections/det_04",
    }
    run["steps"][0]["pieces"] = [piece]
    _write_queue(_queue_body(entries=[run, job]))
    queue_store.send_request("add", waiting)

    for folder in (real, link, relative):
        assert queue_store.entry_of_run_dir(folder / "analysis" / "an_03") == job
        assert queue_store.entry_of_run_dir(folder / "models" / "model_002") == waiting
    assert queue_store.entry_of_run_dir(f"{real}/analysis/an_03/") == job
    # A recording's folder in a processing run is no entry's run directory, and neither
    # is the run's own: a run has a coordinator, and is cancelled as a run.
    recording = real / "recordings" / "recording_001" / "detections" / "det_04"
    assert queue_store.entry_of_run_dir(recording) is None
    assert queue_store.entry_of_run_dir(real / "runs" / "run_014") is None
    assert queue_store.entry_of_run_dir(real / "analysis" / "an_04") is None
    assert queue_store.entry_of_run_dir(real) is None


def test_a_job_that_moved_is_found_by_the_run_directory_its_step_names(experiment_dir):
    """A cut-off job that runs again as a new run: the step names the new run, and the
    piece still names the folder its worker was started with."""
    job = queue_stand_in.job_entry(experiment_dir, run_id="an_04")
    job["steps"][0]["pieces"][0]["run_dir"] = "analysis/an_03"
    _write_queue(_queue_body(entries=[job]))
    assert queue_store.entry_of_run_dir(experiment_dir / "analysis" / "an_04") == job
    assert queue_store.entry_of_run_dir(experiment_dir / "analysis" / "an_03") is None


def _kept_reason(folder: Path | str, run_id: str = "an_03", **members) -> dict:
    """A row of ``not_started`` as the scheduler keeps one: why the process of a run
    could not be started."""
    return {
        "entry_id": "q0a0b0c",
        "experiment_dir": queue_store.experiment_key(folder),
        "step_kind": "analysis",
        "run_id": run_id,
        "label": "location",
        "reason": "the process could not be started: [Errno 2] No such file",
        "at": "2026-12-15T09:43:10Z",
        **members,
    }


def test_why_a_run_was_not_started_is_found_however_its_experiment_is_spelled(
    tmp_path, monkeypatch
):
    real, link, relative = _an_experiment_and_two_other_spellings(tmp_path, monkeypatch)
    assert queue_store.not_started(real, "analysis", "an_03") is None  # no file yet
    row = _kept_reason(real, from_a_later_detail=1)
    elsewhere = _kept_reason(tmp_path / "another", entry_id="q1a1b1c")
    # A row carries the folder as its entry gave it: one no builder of this Detail
    # wrote may spell it another way.
    as_given = {**_kept_reason(real, "an_04"), "experiment_dir": str(link)}
    rows = [elsewhere, "no row", {"run_id": "an_03"}, row, as_given]
    _write_queue(_queue_body(not_started=rows))

    for spelling in (real, str(real), link, relative, "open_field"):
        assert queue_store.not_started(spelling, "analysis", "an_03") == row, spelling
        assert queue_store.not_started(spelling, "analysis", "an_04") == as_given
    assert queue_store.not_started(tmp_path / "another", "analysis", "an_03") == (
        elsewhere
    )
    # The step's kind, the run's id and the experiment all have to be the row's.
    assert queue_store.not_started(real, "analysis", "an_05") is None
    assert queue_store.not_started(real, "model", "an_03") is None
    assert queue_store.not_started(tmp_path / "third", "analysis", "an_03") is None


def test_the_reason_kept_last_for_a_run_is_the_one_given(experiment_dir):
    first = _kept_reason(experiment_dir, reason="the entry names no run directory")
    last = _kept_reason(experiment_dir, entry_id="q1a1b1c", at="2026-12-16T08:00:00Z")
    _write_queue(_queue_body(not_started=[first, last]))
    assert queue_store.not_started(experiment_dir, "analysis", "an_03") == last


@pytest.mark.parametrize("kept", ["no member", None, {}, "text", []])
def test_a_queue_file_that_keeps_no_reasons_gives_none(experiment_dir, kept):
    """An older scheduler's file has no such member: nothing was kept, and the caller
    goes by its other rules."""
    body = _queue_body(not_started=kept)
    if kept == "no member":
        del body["not_started"]
    _write_queue(body)
    assert queue_store.not_started(experiment_dir, "analysis", "an_03") is None


def test_a_cancel_is_told_to_the_queue_and_its_answer_waited_for(monkeypatch, asked):
    answer = {"ok": True, "message": None, "at": "2026-12-15T09:43:10Z"}
    _answering(monkeypatch, answer)
    assert queue_store.tell_cancel("q3f9a1c") is True
    (request,) = _requests()
    sent = _read_json(request)
    assert (sent["kind"], sent["body"]) == ("cancel", {"entry_id": "q3f9a1c"})
    assert asked == [None]  # a scheduler is made sure of, as for every such request


def test_a_cancel_of_one_recording_names_it(monkeypatch):
    _answering(monkeypatch, {"ok": True, "message": None, "at": "now"})
    assert queue_store.tell_cancel("q3f9a1c", recording_id="recording_002") is True
    (request,) = _requests()
    assert _read_json(request)["body"] == {
        "entry_id": "q3f9a1c",
        "recording_id": "recording_002",
    }


def test_a_cancel_that_no_scheduler_answers_returns_false_and_raises_nothing(
    monkeypatch,
):
    """A scheduler that does not answer does not stop a cancel: the caller goes on to
    write the run's cancel marker. The request stays for the next scheduler."""
    waits = _answering(monkeypatch, None)
    monkeypatch.setattr(queue_store, "ANSWER_WAIT_S", 0.5)  # as the test above
    assert queue_store.tell_cancel("q3f9a1c") is False
    assert waits  # it waited for an answer before it gave up
    assert [_read_json(path)["kind"] for path in _requests()] == ["cancel"]


def test_a_cancel_the_scheduler_refuses_raises_its_words(monkeypatch):
    message = (
        "The queue on this computer is run by an older Detail that is still finishing "
        "its work. Add this again when that work is done."
    )
    _answering(monkeypatch, {"ok": False, "message": message, "at": "now"})
    with pytest.raises(QueueRefusedError) as refused:
        queue_store.tell_cancel("q3f9a1c", recording_id="recording_002")
    assert str(refused.value) == message


def test_a_cancel_from_a_process_whose_code_changed_returns_false_and_raises_nothing(
    started, monkeypatch
):
    """No scheduler runs, none can be started from this process's code, and the send
    says so (``CodeChangedError``). That must not stop a cancel of a whole entry: the
    caller goes on to write the run's cancel marker. Nothing was sent, so no request is
    left. (One recording of an entry is the test below.)"""

    def changed():
        raise CodeChangedError("Detail was updated. Restart Detail to start new runs.")

    monkeypatch.setattr(queue_store, "ensure_scheduler", _ENSURE_SCHEDULER)
    monkeypatch.setattr(code_copies.codefiles, "require_unchanged", changed)
    monkeypatch.setattr(code_copies, "current_copy", lambda: None)
    with pytest.raises(CodeChangedError):
        queue_store.ask("cancel", {"entry_id": "q3f9a1c"})  # the send does raise
    assert queue_store.tell_cancel("q3f9a1c") is False
    assert started == [] and _requests() == []


def test_a_one_recording_cancel_from_a_process_whose_code_changed_is_an_error(
    started, monkeypatch
):
    """The same send, for one recording of a run that goes on. Nothing was sent, and
    nothing else keeps that recording from starting once a scheduler runs again: the
    caller is told, where a ``False`` that nothing reads lost the cancel."""

    def changed():
        raise CodeChangedError("Detail was updated. Restart Detail to start new runs.")

    monkeypatch.setattr(queue_store, "ensure_scheduler", _ENSURE_SCHEDULER)
    monkeypatch.setattr(code_copies.codefiles, "require_unchanged", changed)
    monkeypatch.setattr(code_copies, "current_copy", lambda: None)
    with pytest.raises(CodeChangedError) as refused:
        queue_store.tell_cancel("q3f9a1c", recording_id="recording_002")
    assert str(refused.value) == "Detail was updated. Restart Detail to start new runs."
    assert started == [] and _requests() == []


def test_a_listed_run_is_found_with_its_place_in_the_queue(
    experiment_dir, tmp_path_factory
):
    """From 1 in the file's order, whatever other experiments' entries are there; 0
    for a run found only in a waiting ``add``, which has no place yet."""
    another = queue_stand_in.experiment(tmp_path_factory.mktemp("another"))
    elsewhere = queue_stand_in.run_entry(another, run_id="run_001")
    run = queue_stand_in.run_entry(experiment_dir, run_id="run_014")
    job = queue_stand_in.job_entry(experiment_dir, run_id="an_03")
    waiting = queue_stand_in.job_entry(experiment_dir, run_id="an_04")
    _write_queue(_queue_body(entries=[elsewhere, run, job]))
    queue_store.send_request("add", waiting)
    queue_store.send_request("add", job)  # applied already: the file's entry counts

    assert queue_store.find_listed(experiment_dir, "processing", "run_014") == (run, 2)
    assert queue_store.find_listed(experiment_dir, "analysis", "an_03") == (job, 3)
    assert queue_store.find_listed(experiment_dir, "analysis", "an_04") == (waiting, 0)
    assert queue_store.find_listed(experiment_dir, "analysis", "an_05") is None
    assert queue_store.listed_entries() == ([elsewhere, run, job], [waiting])


def _with_pieces(experiment_dir, **pieces) -> dict:
    """A run's entry as the scheduler lists it, each piece with the members given."""
    entry = queue_stand_in.run_entry(experiment_dir, tuple(pieces), run_id="run_014")
    entry["steps"][0]["pieces"] = [
        {**piece, **pieces[piece["key"]]} for piece in entry["steps"][0]["pieces"]
    ]
    return entry


def test_the_pieces_a_restart_cut_off_and_those_cancelled_alone(experiment_dir):
    """What a cancel of the run needs of its entry. A cut-off piece that was resumed
    waits again and keeps the mark until it starts: its job still says ``running``.
    The mark is a member of its own: the reason is a sentence for a person, and a piece
    is not told by its words."""
    cut = {queue_store.WAS_CUT_OFF: True, "reason": "worded another way"}
    entry = _with_pieces(
        experiment_dir,
        recording_001={"state": "cut_off", **cut},
        recording_002={"state": "waiting", **cut},
        recording_003={"state": "waiting", "reason": queue_store.CUT_OFF_REASON},
        recording_004={
            "state": "running",
            **cut,
        },  # it started again: the mark is stale
        recording_005={"state": "cancelled", "status": "cancelled"},
        recording_006={"state": "done", "status": "cancelled"},
    )
    assert queue_store.cut_off_pieces(entry) == {"recording_001", "recording_002"}
    assert queue_store.cancelled_pieces(entry) == {"recording_005"}
    # No entry, and an entry this Detail cannot read the pieces of: none.
    for nothing in (None, {}, {"steps": "none"}, {"steps": [{"pieces": [7, {}]}]}):
        assert queue_store.cut_off_pieces(nothing) == frozenset()
        assert queue_store.cancelled_pieces(nothing) == frozenset()


def test_nothing_is_decided_by_the_words_of_a_cut_off_piece():
    """The class: a sentence written for a person, compared to decide something. The
    scheduler and a cancel told a cut-off piece that waits again by its ``reason``, so
    a changed wording would have run a cut-off job again in its old folder and lost a
    cancel. The sentence is written in one place and compared nowhere."""
    package = Path(queue_store.__file__).resolve().parents[1]
    named = re.compile(
        r"(?:==|!=|\bin\b)\s*"
        r"(?:(?:\w+\.)?CUT_OFF_REASON\b|[\"']cut off by a restart[\"'])"
    )
    compared = [
        f"{path.name}:{number}"
        for path in sorted(package.rglob("*.py"))
        for number, line in enumerate(
            path.read_text(encoding="utf-8-sig").splitlines(), start=1
        )
        if named.search(line)
    ]
    assert compared == []
    # The scan would catch the two that were there.
    assert named.search('if piece.get("reason") == CUT_OFF_REASON:')
    assert named.search('and piece.get("reason") == queue_store.CUT_OFF_REASON),')
    # And one that spells the sentence out.
    assert named.search('if piece.get("reason") == "cut off by a restart":')


def test_a_record_is_not_failed_as_unlisted_in_its_first_minute():
    assert queue_store.NOT_LISTED_AFTER_S == 60


# --------------------------------------------------------------------------- #
# what the copy store's sweep asks
# --------------------------------------------------------------------------- #
def _entry_naming(key: object, **changes) -> dict:
    return {"id": "q3f9a1c", "kind": "run", "launch": {"code_key": key}, **changes}


def test_the_queue_keeps_the_copy_of_every_entry_and_of_every_waiting_add():
    _write_queue(
        _queue_body(
            entries=[
                _entry_naming("a" * 16, state="waiting"),
                _entry_naming("b" * 16, state="paused", paused=True),
                _entry_naming("c" * 16, state="cut_off", paused_reason="restart"),
                # A damaged one: a kind and a place no scheduler of this format knows.
                _entry_naming("d" * 16, kind="chain", place="elsewhere"),
            ],
            # The live scheduler's copy is kept by its own in-use file, not by this.
            scheduler={"pid": os.getpid(), "code_key": "5" * 16},
        )
    )
    queue_store.send_request("add", _entry_naming("e" * 16))
    queue_store.send_request("pause_entry", {"entry_id": "q3f9a1c"})
    queue_store.send_request("hello", {"launch": {"code_key": "6" * 16}})
    assert queue_store.code_keys_kept() == {x * 16 for x in "abcde"}


def test_an_empty_queue_keeps_no_copy():
    _write_queue(_queue_body(entries=[]))
    assert queue_store.code_keys_kept() == set()
    queue_store.send_request("pause_queue")
    assert queue_store.code_keys_kept() == set()


def _unreadable_queue() -> None:
    _write_queue("{not json")


def _newer_queue() -> None:
    _write_queue(_queue_body(schema_version=2))


def _entries_not_a_list() -> None:
    _write_queue(_queue_body(entries={"q3f9a1c": {}}))


def _entry_that_names_no_copy() -> None:
    _write_queue(_queue_body(entries=[{"id": "q3f9a1c", "launch": {"later": 1}}]))


def _unreadable_request() -> None:
    queue_store.send_request("add", _entry_naming("a" * 16))
    queue_store.request_paths()[-1].write_text("{not json", encoding="utf-8")


def _newer_request() -> None:
    queue_store.send_request("add", _entry_naming("a" * 16))
    path = queue_store.request_paths()[-1]
    body = {**_read_json(path), "schema_version": 2}
    path.write_text(json.dumps(body), encoding="utf-8")


def _add_that_names_no_copy() -> None:
    queue_store.send_request("add", {"id": "q3f9a1c", "launch": {"code_key": 7}})


def _no_computer_id(monkeypatch) -> None:
    def no_id():
        raise experiment_lock.ComputerIdError("no machine id")

    monkeypatch.delenv(queue_store.QUEUE_DIR_ENV, raising=False)
    monkeypatch.setattr(experiment_lock, "computer_id", no_id)


@pytest.mark.parametrize(
    "damage",
    [
        _unreadable_queue,
        _newer_queue,
        _entries_not_a_list,
        _entry_that_names_no_copy,
        _unreadable_request,
        _newer_request,
        _add_that_names_no_copy,
    ],
)
def test_when_the_queue_cannot_tell_every_copy_is_kept(damage):
    _write_queue(_queue_body())
    assert queue_store.code_keys_kept() == {"9f2c41d07a6be315"}
    damage()
    assert queue_store.code_keys_kept() is None


def test_with_no_computer_id_the_queue_cannot_tell(monkeypatch):
    _no_computer_id(monkeypatch)
    assert queue_store.code_keys_kept() is None


# --------------------------------------------------------------------------- #
# the table of formats, the probes, and the queue's one setting
# --------------------------------------------------------------------------- #
def _a_queue_folder_in_a_set(root: Path, monkeypatch) -> Path:
    """A queue folder placed as a sample set would hold one: under the config folder,
    by computer id, each file written by its own writer where this part has one."""
    monkeypatch.delenv(queue_store.QUEUE_DIR_ENV, raising=False)
    monkeypatch.setattr(locations, "CONFIG_DIR", root / "machine" / "config")
    folder = queue_store.queue_dir()
    shutil.copyfile(_write_queue(_queue_body()), folder / "queue.prev.json")
    queue_store.send_request("pause_queue")
    queue_store.write_launch_env("q3f9a1c")
    queue_store.queue_id()
    for name in (
        "scheduler.lock",
        "start.lock",
        "scheduler.log",
        "scheduler.log.1",
        "queue.unreadable-20261215T094203Z.json",
    ):
        (folder / name).write_bytes(b"")
    return folder


def test_the_queues_files_are_lines_of_the_table_each_with_its_probe(
    tmp_path, monkeypatch
):
    root = tmp_path / "set"
    _a_queue_folder_in_a_set(root, monkeypatch)
    found, unplaced = shapes.units(root)
    assert unplaced == []
    assert collections.Counter(match.format.name for match in found.values()) == {
        "queue_file": 2,
        "queue_request": 1,
        "queue_env": 1,
        "queue_id": 1,
        "queue_set_aside": 1,
        "markers": 2,
        "run_logs": 2,
    }
    cover = probes.cover(root)
    assert all(len(claims) <= 1 for claims in cover.values())
    assert probes.read_all(root) == {
        "markers": 2,
        "queue_env": 1,
        "queue_file": 2,
        "queue_id": 1,
        "queue_request": 1,
    }


@pytest.mark.parametrize(
    "broken, kind",
    [
        ("queue.json", "queue_file"),
        ("queue.prev.json", "queue_file"),
        ("requests", "queue_request"),
        ("env", "queue_env"),
        ("queue_id.yaml", "queue_id"),
    ],
)
def test_a_probe_fails_on_a_file_its_reader_refuses(
    tmp_path, monkeypatch, broken, kind
):
    root = tmp_path / "set"
    folder = _a_queue_folder_in_a_set(root, monkeypatch)
    path = folder / broken
    if path.is_dir():
        (path,) = path.iterdir()
    path.write_text('{"schema_version": 1}', encoding="utf-8")
    with pytest.raises(ValueError, match=f"{kind}: .* could not be read"):
        probes.read_all(root)


def test_every_part_of_the_queues_files_is_open_in_a_file_its_writer_wrote(
    tmp_path, monkeypatch
):
    """A sample set holds a queue with nothing in it and one request that names nothing,
    so its saved shapes show little of what the ``open`` parts on these lines name. This
    does, on a queue that holds work: an open part is a map, and lists no member by
    name."""
    root = tmp_path / "set"
    _a_queue_folder_in_a_set(root, monkeypatch)
    found, _ = shapes.units(root)
    derived = {
        shapes.unit_key(match): format_shapes.derive_shape(root / unit, match.format)
        for unit, match in found.items()
        if match.format.name.startswith("queue_") and match.format.shapes
    }
    assert sorted(derived) == [
        "queue.json",
        "queue.prev.json",
        "queue_id.yaml",
        "{entry}.json",
        "{name}.json",
    ]
    # The id file is the one that is not open: it holds its number and the id.
    assert derived["queue_id.yaml"] == {
        "members": {"id": "str", "schema_version": "int"},
        "optional": [],
    }
    assert not formats.get("queue_id").open
    assert derived["{name}.json"] == {
        "map": {"any_of": ["int", {"map": "empty"}, "str"]}
    }
    assert derived["{entry}.json"] == {
        "map": {"any_of": ["int", {"map": "str"}, "str"]}
    }
    queue = derived["queue.json"]
    assert derived["queue.prev.json"] == queue and list(queue) == ["map"]
    under_the_top = [part for part in queue["map"]["any_of"] if isinstance(part, dict)]
    assert sorted(next(iter(part)) for part in under_the_top) == ["list", "map"]
    for name in ("queue_file", "queue_request", "queue_env"):
        row = formats.get(name)
        assert set(row.open) == {"", ".*"} and not row.column_types


def test_the_samples_check_passes_over_a_saved_environment_and_no_other_file(
    tmp_path, monkeypatch
):
    """An environment is the user's own, so no set holds one and there is no saved shape
    to compare it with. That holds for a line named as waiting and for no other: one
    that is not named is reported as a change nobody recorded."""
    root = tmp_path / "set"
    folder = _a_queue_folder_in_a_set(root, monkeypatch)
    for name in ("queue.json", "queue.prev.json"):
        (folder / name).unlink()  # they hold work, which a build's queue does not
    assert shapes.waits_for_its_shape(formats.get("queue_env"))
    for name in ("queue_file", "queue_request", "queue_id"):
        assert not shapes.waits_for_its_shape(formats.get(name))
    assert shapes.differences(root) == {}
    monkeypatch.delitem(shapes.NO_SAMPLE_YET, ("queue_env", 1, 1))
    assert shapes.differences(root) == {
        "queue_env": ["'{entry}.json' has no saved shape"]
    }


@pytest.mark.parametrize(
    ("cores", "slots"),
    [(1, 1), (2, 1), (3, 1), (4, 2), (6, 3), (15, 7), (16, 8), (32, 8), (128, 8)],
)
def test_the_default_number_of_runs_without_a_gpu_goes_by_the_cores(
    monkeypatch, cores, slots
):
    """Half the cores, at least one and at most eight."""
    monkeypatch.setenv(queue_config.CORES_ENV, str(cores))
    assert queue_config.default_cpu_slots() == slots == QueueSettings().cpu_slots
    # With nothing set it is the cores this process may run on, by the one rule that
    # counts them; cores that cannot be told count as two.
    monkeypatch.delenv(queue_config.CORES_ENV)
    monkeypatch.setattr(queue_config.cpu, "usable_cores", lambda: cores)
    assert queue_config.default_cpu_slots() == slots
    monkeypatch.setattr(queue_config.cpu, "usable_cores", lambda: None)
    assert queue_config.default_cpu_slots() == 1


def test_the_queues_one_setting_has_its_bounds_and_its_words():
    # Every test's computer has four cores (`tests/conftest.py`).
    assert QueueSettings().cpu_slots == 2
    assert QueueSettings(cpu_slots=1).cpu_slots == 1
    assert QueueSettings(cpu_slots=64).cpu_slots == 64
    with pytest.raises(ValidationError, match="greater than or equal to 1"):
        QueueSettings(cpu_slots=0)
    with pytest.raises(ValidationError, match="less than or equal to 64"):
        QueueSettings(cpu_slots=65)
    field = QueueSettings.model_fields["cpu_slots"]
    assert field.description == (
        "How many runs that need no GPU may run at once, beside GPU work."
    )
    assert field.json_schema_extra == {
        "label": "Runs without a GPU at once",
        "advanced": True,
    }
    assert list(QueueSettings.model_fields) == ["cpu_slots"]


#: The calls that read ``queue.json`` or a request and raise when it cannot be read.
_LOOKUPS = {
    "read_queue",
    "read_request",
    "listed_entries",
    "find_listed",
    "find_entry",
    "entry_of_run_dir",
}
_QUEUE_LOOKUPS = {"find", "readers_of", "entry", "state"}  # of ``Queue.local()``


def _half_caught(source: str) -> list[int]:
    """The line of each ``except`` that names the error of a damaged file, and not the
    system's refusal, around a lookup in the queue's files."""

    def looks_up(node: ast.AST) -> bool:
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            return node.func.id in _LOOKUPS
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            return False
        if node.func.attr in _LOOKUPS:
            return True
        owner = node.func.value
        return node.func.attr in _QUEUE_LOOKUPS and "Queue.local" in ast.unparse(owner)

    lines = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Try):
            continue
        if not any(looks_up(n) for part in node.body for n in ast.walk(part)):
            continue
        caught = [ast.unparse(h.type) if h.type else "OSError" for h in node.handlers]
        whole = any("CANNOT_READ" in c or "Exception" in c for c in caught)
        named = {name.strip("() ") for c in caught for name in c.split(",")}
        if "StoredFormatError" in named and not whole and "OSError" not in named:
            lines.append(node.handlers[0].lineno)
    return lines


def test_no_caller_answers_for_a_damaged_queue_file_only():
    """A damaged file and a refused read are both "it cannot be told"
    (``queue_store.CANNOT_READ``): a caller that answers for one answers for both."""
    root = Path(queue_store.__file__).resolve().parents[1]
    found = {
        path.relative_to(root).as_posix(): len(lines)
        for path in sorted(root.rglob("*.py"))
        if (lines := _half_caught(path.read_text(encoding="utf-8-sig")))
    }
    # `_waiting_adds` lets the refusal through on purpose: the request may be the very
    # one its caller looks for.
    assert found == {"storage/queue_store.py": 1}


@pytest.mark.parametrize(
    "caught, problem",
    [
        ("StoredFormatError", True),
        ("(FileNotFoundError, StoredFormatError)", True),
        ("(OSError, StoredFormatError)", False),
        ("queue_store.CANNOT_READ", False),
        ("(*queue_store.CANNOT_READ, ComputerIdError)", False),
    ],
)
@pytest.mark.parametrize(
    "lookup",
    [
        "Queue.local().find(a, b, c)",
        "queue_store.read_request(path)",
        "read_queue()",
    ],
)
def test_the_scan_would_catch_half_an_answer(lookup, caught, problem):
    source = f"try:\n    x = {lookup}\nexcept {caught}:\n    x = None\n"
    assert bool(_half_caught(source)) is problem
