"""The experiment lock: what a process finds, and what it does (DESIGN_PLAN §6, #189).

A second computer is stood in with ``DETAIL_COMPUTER_ID`` / ``DETAIL_COMPUTER_NAME`` or by
writing its two files through the module's own writers. Ages are set with ``os.utime`` on the
lock's files: the tests move file times, never the clock. The cases that need a real second
process (two computers taking at once, a killed holder, a holder taken by force) are in
``test_experiment_lock_processes.py``, in the slow tier.
"""

import os
import shutil
import tarfile
import threading
import time
import types
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from pathlib import Path

import pytest
import yaml

from detail.api.experiment import Experiment
from detail.storage import experiment_lock as el
from detail.storage import export as export_store
from tests.file_handles import delete_refused_for
from tests.module_clock import patch_module_time

HERE = "aaaaaaaaaaaa"
OTHER = "bbbbbbbbbbbb"
OTHER_PID = 4242


@pytest.fixture(autouse=True)
def _one_computer(monkeypatch):
    """This process is computer ``HERE``, and leaves no hold, kind or handler behind."""
    monkeypatch.setenv(el.COMPUTER_ID_ENV, HERE)
    monkeypatch.setenv(el.COMPUTER_NAME_ENV, "here-pc")
    yield
    with el._state_lock:
        el._holds.clear()
    el._moved_seen.clear()
    el.set_process_kind("script")
    el.on_hold_lost(None)


@pytest.fixture
def exp(tmp_path):
    path = tmp_path / "experiment"
    path.mkdir()
    return path


def _age(path, seconds):
    then = time.time() - seconds
    os.utime(path, (then, then))


def _other_holds(exp, *, age=0.0, released=False, kind="app"):
    """Computer ``OTHER`` holds ``exp``, last refreshed ``age`` seconds ago."""
    token = el._create_lock(exp, OTHER, "other-pc")
    holder = el._holder_path(exp, OTHER, OTHER_PID)
    holder.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "pid": OTHER_PID,
                "kind": kind,
                "started": "2026-01-01T00:00:00Z",
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    if released:
        holder.unlink()
        el._set_released(exp, token, True)
        _age(el._lock_path(exp), age)
    else:
        _age(holder, age)
    return token


def _lock(exp):
    return yaml.safe_load(el._lock_path(exp).read_text(encoding="utf-8-sig"))


def _snapshot(exp):
    folder = el.lock_dir(exp)
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir())}


def _no_leftovers(exp):
    names = [p.name for p in el.lock_dir(exp).iterdir()]
    return not [
        n for n in names if n.startswith("probe_") or ".old-" in n or ".tmp" in n
    ]


# --- what a process finds --------------------------------------------------- #
def test_a_free_experiment_is_taken(exp):
    assert el.read_holder(exp) is None
    el.hold(exp)
    record = _lock(exp)
    assert list(record)[0] == "schema_version"
    assert record["computer_id"] == HERE
    assert record["computer"] == "here-pc"
    assert record["released"] is False
    assert len(record["token"]) == 32
    holder = yaml.safe_load(
        el._holder_path(exp, HERE, os.getpid()).read_text(encoding="utf-8-sig")
    )
    assert list(holder) == ["schema_version", "pid", "kind", "started"]
    assert holder["pid"] == os.getpid() and holder["kind"] == "script"
    assert el.held_here(exp)
    assert el.read_holder(exp).state == "here"
    assert el.read_holder(exp).kinds == ("script",)


def test_the_process_kind_is_written_and_checked(exp):
    el.set_process_kind("worker")
    el.hold(exp)
    assert el.read_holder(exp).kinds == ("worker",)
    with pytest.raises(ValueError, match="unknown process kind"):
        el.set_process_kind("daemon")


def test_this_computers_own_lock_is_adopted_and_its_release_cleared(exp):
    token = el._create_lock(exp, HERE, "here-pc")
    el._set_released(exp, token, True)
    el.hold(exp)
    record = _lock(exp)
    assert record["token"] == token, "adopting must not take a new token"
    assert record["released"] is False
    assert el._holder_path(exp, HERE, os.getpid()).is_file()


def test_in_use_elsewhere_is_refused_and_nothing_is_written(exp):
    _other_holds(exp, age=5)
    before = _snapshot(exp)
    with pytest.raises(el.ExperimentInUseError, match="in use on other-pc since") as e:
        el.hold(exp)
    assert not isinstance(e.value, el.ExperimentLeftOpenError)
    assert "Close Detail there first." in str(e.value)
    assert e.value.holder.state == "in_use" and e.value.holder.kinds == ("app",)
    assert _snapshot(exp) == before
    assert not el.held_here(exp)


def test_take_over_alone_never_takes_a_fresh_lock(exp):
    _other_holds(exp, age=5)
    lock_before = el._lock_path(exp).read_bytes()
    with pytest.raises(el.ExperimentInUseError, match="in use on other-pc"):
        el.hold(exp, take_over=True)
    assert el._lock_path(exp).read_bytes() == lock_before
    assert _no_leftovers(exp), "the probe file must be gone"


def test_closing_is_refused_until_the_grace_has_passed(exp):
    _other_holds(exp, age=10, released=True)
    with pytest.raises(el.ExperimentInUseError, match="just closed on other-pc"):
        el.hold(exp)
    assert el.read_holder(exp).state == "closing"


def test_a_released_lock_past_the_grace_is_free_and_taken(exp):
    old_token = _other_holds(exp, age=el.LOCK_RELEASE_GRACE_S + 30, released=True)
    el.hold(exp)
    record = _lock(exp)
    assert record["computer_id"] == HERE and record["token"] != old_token
    assert _no_leftovers(exp)


def test_left_open_is_refused_then_taken_over_on_request(exp):
    old_token = _other_holds(
        exp, age=el.LOCK_STALE_AFTER_S + el.LOCK_CLOCK_MARGIN_S + 10
    )
    with pytest.raises(el.ExperimentLeftOpenError, match="left open on other-pc") as e:
        el.hold(exp)
    assert f"detail experiment take-over --experiment {exp}" in str(e.value)
    assert isinstance(e.value, el.ExperimentInUseError)
    assert e.value.holder.state == "left_open"

    el.hold(exp, take_over=True)
    record = _lock(exp)
    assert record["computer_id"] == HERE and record["token"] != old_token
    assert not el._holder_path(exp, OTHER, OTHER_PID).exists()
    assert el._holder_path(exp, HERE, os.getpid()).is_file()
    assert _no_leftovers(exp)
    assert el.held_here(exp)


@pytest.mark.parametrize(
    "text",
    [
        "schema_version: 2\ncomputer_id: abc\ntoken: t\n",  # a number this Detail does not read
        "[computer_id, token]\n",  # not a mapping
    ],
)
def test_a_lock_file_the_doorway_refuses_reads_as_unreadable(exp, text):
    el.lock_dir(exp).mkdir()
    el._lock_path(exp).write_text(text, encoding="utf-8")
    assert el.read_holder(exp).state == "unreadable"


def test_the_lock_files_are_read_and_written_through_the_doorway(exp):
    """Both files carry their format's number first, and a rewrite of ``released`` keeps
    a key this copy of Detail does not know."""
    el.hold(exp)
    lock_text = el._lock_path(exp).read_text(encoding="utf-8-sig")
    holder = el._holder_path(exp, HERE, os.getpid())
    assert lock_text.startswith("schema_version: 1\n")
    assert holder.read_text(encoding="utf-8-sig").startswith("schema_version: 1\n")
    record = yaml.safe_load(lock_text)
    el._lock_path(exp).write_text(
        yaml.safe_dump({**record, "added_by_a_newer_copy": {"x": 1}}, sort_keys=False),
        encoding="utf-8",
    )
    el._set_released(exp, record["token"], True)
    after = yaml.safe_load(el._lock_path(exp).read_text(encoding="utf-8-sig"))
    assert after["released"] is True
    assert after["added_by_a_newer_copy"] == {"x": 1}


@pytest.mark.parametrize(
    "token, released",
    [("not-this-files-token", True), (None, False)],
    ids=["another-holds-token", "already-so"],
)
def test_setting_released_writes_nothing_unless_it_changes_this_holds_lock(
    exp, token, released
):
    """A rewrite of ``released`` is for the hold the file still names, and only when it
    changes something: a lock taken over since (another token) is the taker's."""
    held = _other_holds(exp)
    path = el._lock_path(exp)
    _age(path, 60)
    before = (path.read_bytes(), path.stat().st_mtime_ns)
    el._set_released(exp, token or held, released)
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before


def test_an_empty_lock_file_is_being_opened(exp, monkeypatch):
    el.lock_dir(exp).mkdir()
    el._lock_path(exp).write_bytes(b"")
    assert el.read_holder(exp).state == "unreadable"  # one read, no wait
    monkeypatch.setattr(el, "UNREADABLE_WAIT_S", 0.2)
    with pytest.raises(
        el.ExperimentInUseError, match="being opened on another computer"
    ):
        el.hold(exp)
    assert el._lock_path(exp).read_bytes() == b""


def test_a_take_over_in_progress_is_not_a_free_experiment(exp, monkeypatch):
    """Between a take-over's rename and its create there is no ``lock.yaml``. A third
    computer that read that as free took the experiment too, and two held it."""
    el.lock_dir(exp).mkdir()
    moved = el.lock_dir(exp) / "lock.yaml.old-1a2b3c4d"
    moved.write_text("schema_version: 1\ncomputer_id: x\ntoken: t\n", encoding="utf-8")
    monkeypatch.setattr(el, "UNREADABLE_WAIT_S", 0.5)

    def finish_the_take_over():
        time.sleep(0.15)
        el._create_lock(exp, OTHER, "other-pc")
        moved.unlink()

    taker = threading.Thread(target=finish_the_take_over)
    taker.start()
    try:
        with pytest.raises(el.ExperimentInUseError, match="in use on other-pc"):
            el.hold(exp)
    finally:
        taker.join()
    assert _lock(exp)["computer_id"] == OTHER


def test_a_renamed_lock_left_by_a_taker_that_died_is_cleared(exp, monkeypatch):
    el.lock_dir(exp).mkdir()
    moved = el.lock_dir(exp) / "lock.yaml.old-1a2b3c4d"
    moved.write_text("schema_version: 1\ncomputer_id: x\ntoken: t\n", encoding="utf-8")
    monkeypatch.setattr(el, "UNREADABLE_WAIT_S", 0.3)
    start = time.monotonic()
    el.hold(exp)
    assert (
        time.monotonic() - start >= 0.3
    ), "it did not wait for the take-over to finish"
    assert _lock(exp)["computer_id"] == HERE
    assert not moved.exists()


# --- a caller that must not stand still: hold(wait=False) -------------------- #
# The job queue's scheduler asks at every tick, and a tick that waits answers nobody:
# five seconds for each experiment whose lock file was empty, at every tick. For such a
# caller its own next call is the second look, so nothing is read again inside one.
def _own_clock(monkeypatch) -> tuple[list[float], list[float]]:
    """The module's own clock, which only the test moves, and every sleep it asks for."""
    now, slept = [50.0], []
    patch_module_time(monkeypatch, el, monotonic=lambda: now[0], sleep=slept.append)
    return now, slept


def test_a_hold_that_does_not_wait_refuses_an_empty_lock_file_at_once(exp, monkeypatch):
    el.lock_dir(exp).mkdir()
    el._lock_path(exp).write_bytes(b"")
    _now, slept = _own_clock(monkeypatch)
    with pytest.raises(
        el.ExperimentInUseError, match="being opened on another computer"
    ) as refused:
        el.hold(exp, wait=False)
    assert slept == [] and refused.value.holder.state == "unreadable"
    assert el._lock_path(exp).read_bytes() == b""
    # The next call is the second look: the file has its bytes by then, or is gone.
    el._lock_path(exp).unlink()
    el.hold(exp, wait=False)
    assert _lock(exp)["computer_id"] == HERE and el.held_here(exp) and slept == []


def test_a_hold_that_does_not_wait_counts_the_wait_for_a_renamed_lock_over_its_calls(
    exp, monkeypatch
):
    """A renamed lock is a take-over between its steps, and not a free experiment, for
    this caller too. Left by a taker that died, it is cleared once this caller has met
    it for as long as a waiting call waits, and the experiment is taken in that call."""
    el.lock_dir(exp).mkdir()
    moved = el.lock_dir(exp) / "lock.yaml.old-1a2b3c4d"
    moved.write_text("schema_version: 1\ncomputer_id: x\ntoken: t\n", encoding="utf-8")
    now, slept = _own_clock(monkeypatch)
    for later in (0.0, el.UNREADABLE_WAIT_S - 0.1):
        now[0] = 50.0 + later
        with pytest.raises(el.ExperimentInUseError, match="being opened") as refused:
            el.hold(exp, wait=False)
        assert refused.value.holder is None and moved.exists()
        assert not el._lock_path(exp).exists()
    now[0] = 50.0 + el.UNREADABLE_WAIT_S
    el.hold(exp, wait=False)
    assert _lock(exp)["computer_id"] == HERE and not moved.exists()
    assert slept == [] and el._moved_seen == {}


def test_a_renamed_lock_that_cannot_be_deleted_is_refused_and_not_asked_about_for_ever(
    exp, monkeypatch
):
    """The delete of a dead taker's file can fail (a program has it open). A caller
    that does not wait is refused once more, and the count starts again: it never
    stands in the call trying."""
    el.lock_dir(exp).mkdir()
    moved = el.lock_dir(exp) / "lock.yaml.old-1a2b3c4d"
    moved.write_text("schema_version: 1\ncomputer_id: x\ntoken: t\n", encoding="utf-8")
    now, slept = _own_clock(monkeypatch)
    with pytest.raises(el.ExperimentInUseError, match="being opened"):
        el.hold(exp, wait=False)
    now[0] += el.UNREADABLE_WAIT_S

    def refused(path):
        raise PermissionError(13, "in use", str(path))

    with monkeypatch.context() as patched:
        patched.setattr(el.atomic, "unlink", refused)
        with pytest.raises(el.ExperimentInUseError, match="being opened"):
            el.hold(exp, wait=False)
    assert moved.exists() and slept == [] and list(el._moved_seen) == [moved]
    assert el._moved_seen[moved] == now[0]  # counted again from that call
    now[0] += el.UNREADABLE_WAIT_S
    el.hold(exp, wait=False)
    assert _lock(exp)["computer_id"] == HERE and not moved.exists()


def test_a_renamed_lock_whose_take_over_was_finished_is_forgotten(exp, monkeypatch):
    """Else a later take-over's renamed file of the same name would be cleared at
    once, as one met long ago."""
    el.lock_dir(exp).mkdir()
    moved = el.lock_dir(exp) / "lock.yaml.old-1a2b3c4d"
    moved.write_text("schema_version: 1\ncomputer_id: x\ntoken: t\n", encoding="utf-8")
    now, _slept = _own_clock(monkeypatch)
    with pytest.raises(el.ExperimentInUseError, match="being opened"):
        el.hold(exp, wait=False)
    assert list(el._moved_seen) == [moved]
    el._create_lock(exp, OTHER, "other-pc")  # the take-over's last two steps
    moved.unlink()
    now[0] += 3600
    with pytest.raises(el.ExperimentInUseError, match="in use on other-pc"):
        el.hold(exp, wait=False)
    assert el._moved_seen == {}


def test_a_forced_take_over_cannot_be_asked_not_to_wait(exp):
    with pytest.raises(ValueError, match="cannot be asked with wait=False"):
        el.hold(exp, take_over=True, force=True, wait=False)
    assert not el.lock_dir(exp).exists()


# --- the two ways of judging age -------------------------------------------- #
def test_a_reader_judges_by_its_own_clock_with_the_margin(exp):
    limit = el.LOCK_STALE_AFTER_S + el.LOCK_CLOCK_MARGIN_S
    _other_holds(exp, age=limit - 10)
    assert el.read_holder(exp).state == "in_use"
    _age(el._holder_path(exp, OTHER, OTHER_PID), limit + 10)
    assert el.read_holder(exp).state == "left_open"
    assert _no_leftovers(exp), "reading must create nothing"


def test_a_take_over_measures_with_the_probe_and_no_margin(exp):
    # Past the plain limit, inside the reader's margin: a reader still says "in use"...
    _other_holds(exp, age=el.LOCK_STALE_AFTER_S + 30)
    assert el.read_holder(exp).state == "in_use"
    with pytest.raises(el.ExperimentInUseError, match="in use on other-pc"):
        el.hold(exp)
    # ...and a take-over, measuring on the file system's clock, takes it.
    el.hold(exp, take_over=True)
    assert _lock(exp)["computer_id"] == HERE
    assert _no_leftovers(exp)


def test_a_take_over_refuses_when_the_probe_shows_the_holder_fresh(exp):
    _other_holds(exp, age=el.LOCK_STALE_AFTER_S - 30)
    with pytest.raises(el.ExperimentInUseError, match="in use on other-pc"):
        el.hold(exp, take_over=True)
    assert _lock(exp)["computer_id"] == OTHER
    assert _no_leftovers(exp)


# --- a forced take-over ------------------------------------------------------ #
def test_a_forced_take_over_takes_a_fresh_lock_then_waits(exp, monkeypatch):
    _other_holds(exp, age=5)
    monkeypatch.setattr(el, "LOCK_FORCE_WAIT_S", 0.3)
    seen = []
    start = time.monotonic()
    el.hold(exp, take_over=True, force=True, progress=lambda f, m: seen.append((f, m)))
    assert time.monotonic() - start >= 0.3, "returned before the wait was over"
    assert _lock(exp)["computer_id"] == HERE
    assert not el._holder_path(exp, OTHER, OTHER_PID).exists()
    assert seen and seen[-1][0] == 1.0
    assert all("Waiting for other-pc to stop" in message for _f, message in seen)
    assert [f for f, _m in seen] == sorted(f for f, _m in seen)


def test_force_needs_take_over_and_does_not_wait_for_a_left_open_lock(exp, monkeypatch):
    with pytest.raises(ValueError, match="force=True needs take_over=True"):
        el.hold(exp, force=True)
    _other_holds(exp, age=el.LOCK_STALE_AFTER_S + 30)
    monkeypatch.setattr(el, "LOCK_FORCE_WAIT_S", 600)
    seen = []
    el.hold(exp, take_over=True, force=True, progress=lambda f, m: seen.append(f))
    assert seen == [], "a lock that was left open needs no wait"
    assert _lock(exp)["computer_id"] == HERE


# --- the computer id -------------------------------------------------------- #
def test_the_computer_id_is_a_stable_keyed_hash_of_the_machine_id(
    tmp_path, monkeypatch
):
    source = tmp_path / "machine-id"
    source.write_text("0123456789abcdef0123456789abcdef\n", encoding="utf-8")
    monkeypatch.delenv(el.COMPUTER_ID_ENV)
    monkeypatch.setattr(el, "MACHINE_ID_SOURCES", (str(source),))
    monkeypatch.setattr(el, "_machine_computer_id", None)
    first = el.computer_id()
    assert len(first) == 12 and set(first) <= set("0123456789abcdef")
    assert (
        first == "c6b5b0bbb0c6" or first == el.computer_id()
    )  # the same on every call
    assert first not in source.read_text(encoding="utf-8-sig")
    monkeypatch.setenv(el.COMPUTER_NAME_ENV, "renamed-pc")
    assert el.computer_id() == first, "the name must not change the id"
    assert el.computer_name() == "renamed-pc"
    # Another machine id is another computer.
    source.write_text("ffffffffffffffffffffffffffffffff\n", encoding="utf-8")
    monkeypatch.setattr(el, "_machine_computer_id", None)
    assert el.computer_id() != first


def test_no_machine_id_raises_and_no_lock_is_made(exp, tmp_path, monkeypatch):
    monkeypatch.delenv(el.COMPUTER_ID_ENV)
    monkeypatch.setattr(el, "MACHINE_ID_SOURCES", (str(tmp_path / "missing"),))
    monkeypatch.setattr(el, "_machine_computer_id", None)
    with pytest.raises(el.ComputerIdError, match="cannot tell which computer this is"):
        el.computer_id()
    with pytest.raises(el.ComputerIdError, match="no machine id at"):
        el.hold(exp)
    with pytest.raises(el.ComputerIdError):
        el.require_experiment_lock(exp)
    assert not el.lock_dir(exp).exists()


def test_the_environment_seams_replace_the_id_and_the_name(monkeypatch):
    monkeypatch.setenv(el.COMPUTER_ID_ENV, "123456abcdef")
    monkeypatch.setenv(el.COMPUTER_NAME_ENV, "stand-in")
    assert el.computer_id() == "123456abcdef"
    assert el.computer_name() == "stand-in"


# --- keeping it fresh, and stopping ----------------------------------------- #
def _live_sibling(exp):
    """A holder file of this computer for a process that is really alive (our parent)."""
    import psutil

    pid = os.getppid()
    started = datetime.fromtimestamp(psutil.Process(pid).create_time(), timezone.utc)
    path = el._holder_path(exp, HERE, pid)
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "pid": pid,
                "kind": "app",
                "started": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return path


def test_the_clean_stop_of_the_last_holder_releases(exp):
    el.hold(exp)
    el.release(exp)
    assert _lock(exp)["released"] is True
    assert not el._holder_path(exp, HERE, os.getpid()).exists()
    assert not el.held_here(exp)
    el.release(exp)  # releasing what is not held does nothing


def test_a_clean_stop_does_not_release_while_a_sibling_process_lives(exp):
    el.hold(exp)
    sibling = _live_sibling(exp)
    el.release(exp)
    assert _lock(exp)["released"] is False
    assert sibling.is_file()


def test_a_clean_stop_rides_out_a_reader_holding_its_holder_file(exp):
    """Another process reads this process's holder file at any moment: ``read_holder``
    reads every one for its kinds, and a sibling's keeper reads them to prune. Windows
    refuses a delete while it does. A bare delete made ``release`` raise after the hold was
    already dropped, so nothing released the experiment: it read in use, then left open,
    never free."""
    el.hold(exp)
    own = el._holder_path(exp, HERE, os.getpid())
    with delete_refused_for(own):
        el.release(exp)
    assert not own.exists()
    assert _lock(exp)["released"] is True


#: ``threading.TIMEOUT_MAX`` on Windows, the smallest of the platforms the suite runs on.
_WINDOWS_TIMEOUT_MAX = 4294967.0


def test_the_suites_keeper_interval_is_a_wait_every_platform_accepts():
    """The suite keeps the keeper from waking by itself with a long interval (conftest), and
    the keeper waits it out with ``Event.wait``, which refuses a timeout past
    ``threading.TIMEOUT_MAX``. That is about 49.7 days on Windows and 292 years on Linux:
    ``10**9`` killed every keeper thread on Windows with ``OverflowError``, failing each test
    that held an experiment, while Linux CI stayed green. So the interval is held to the
    Windows limit on every platform, where CI can see it."""
    assert 3600 <= el.LOCK_REFRESH_S <= _WINDOWS_TIMEOUT_MAX


def test_the_keeper_refreshes_prunes_and_clears_a_release(exp):
    el.hold(exp)
    own = el._holder_path(exp, HERE, os.getpid())
    _age(own, 500)
    live = _live_sibling(exp)
    dead = el._holder_path(exp, HERE, 99999999)
    dead.write_text("schema_version: 1\npid: 99999999\nkind: app\n", encoding="utf-8")
    # A holder whose pid was given to a later process: alive, but started long after.
    reused = el._holder_path(exp, HERE, os.getpid() + 0)
    record = yaml.safe_load(live.read_text(encoding="utf-8-sig"))
    early = datetime.strptime(record["started"], "%Y-%m-%dT%H:%M:%SZ") - timedelta(
        hours=1
    )
    record["started"] = early.strftime("%Y-%m-%dT%H:%M:%SZ")
    live.write_text(yaml.safe_dump(record, sort_keys=False), encoding="utf-8")
    el._set_released(exp, _lock(exp)["token"], True)

    el.LockKeeper.refresh_all()

    assert (
        time.time() - own.stat().st_mtime < 60
    ), "the own holder file was not refreshed"
    assert not dead.exists(), "a holder whose process is gone was not pruned"
    assert not live.exists(), "a holder whose pid was reused was not pruned"
    assert reused.is_file()
    assert _lock(exp)["released"] is False


def test_a_refresh_of_a_hold_that_was_let_go_of_writes_nothing(exp):
    """The keeper lists the holds, then refreshes each. A hold let go of in between was
    refreshed all the same: its holder file was put back and the lock marked held again,
    so the experiment read as in use for as long as the process lived. The job queue's
    scheduler lets go of an experiment whenever its last run ends, and lives on: under
    load, 11 of 30 runs of a file of the queue's combination test ended with a lock that
    said it was held, by nobody."""
    el.hold(exp)
    with el._state_lock:
        listed = el._holds[el._key(exp)]  # what a pass of the keeper was handed
    el.release(exp)
    own = el._holder_path(exp, HERE, os.getpid())
    assert not own.exists() and _lock(exp)["released"] is True

    el.LockKeeper._refresh(el._key(exp), listed)

    assert not own.exists(), "the holder file of a hold that was let go of came back"
    assert _lock(exp)["released"] is True


def test_a_hold_that_was_let_go_of_is_not_taken_again_when_the_lock_folder_is_gone(exp):
    """The same class: a refresh that finds the lock folder removed takes the
    experiment again. For a hold this process let go of since the pass listed it, that
    took an experiment nobody had asked for, until the process exited."""
    el.hold(exp)
    with el._state_lock:
        listed = el._holds[el._key(exp)]
    el.release(exp)
    shutil.rmtree(el.lock_dir(exp))

    el.LockKeeper._refresh(el._key(exp), listed)

    assert not el.lock_dir(exp).exists(), "the experiment was taken again"
    with el._state_lock:
        assert el._key(exp) not in el._holds


def test_a_hold_whose_lock_folder_is_gone_is_taken_again(exp):
    """The case the branch is for still holds: held, and the lock folder removed."""
    el.hold(exp)
    with el._state_lock:
        listed = el._holds[el._key(exp)]
    shutil.rmtree(el.lock_dir(exp))

    el.LockKeeper._refresh(el._key(exp), listed)

    assert el.held_here(exp)
    with el._state_lock:
        assert el._holds[el._key(exp)] is not listed


def test_the_keeper_lets_go_of_an_experiment_whose_folder_is_gone(exp):
    el.hold(exp)
    shutil.rmtree(exp)
    el.LockKeeper.refresh_all()  # must not raise
    assert not el.held_here(exp)
    with el._state_lock:
        assert el._key(exp) not in el._holds


@pytest.mark.parametrize("drive_answers", [True, False])
def test_no_error_of_a_refresh_ends_the_keeper_or_drops_the_hold(
    exp, tmp_path, monkeypatch, drive_answers
):
    """The keeper is one thread for the whole process. It caught two kinds of error, so any
    other ended it, and so did a drive that did not answer when the handler asked whether the
    experiment is still there. From then on nothing was refreshed, and once the hold was old
    enough another computer could take an experiment that was still in use."""
    other = tmp_path / "other"
    other.mkdir()
    el.hold(exp)
    el.hold(other)
    own = el._holder_path(other, HERE, os.getpid())
    _age(own, 500)
    real_refresh, real_dir = el.LockKeeper._refresh, el.lock_dir

    class _NoAnswer:
        def exists(self):
            raise OSError(59, "An unexpected network error occurred")

    def refresh(experiment_dir, hold_):
        if experiment_dir == el._key(exp):
            raise RuntimeError("something nobody expected")
        real_refresh(experiment_dir, hold_)

    def lock_dir(experiment_dir):
        if experiment_dir == el._key(exp) and not drive_answers:
            return _NoAnswer()
        return real_dir(experiment_dir)

    with monkeypatch.context() as patched:
        patched.setattr(el.LockKeeper, "_refresh", staticmethod(refresh))
        patched.setattr(el, "lock_dir", lock_dir)
        el.LockKeeper.refresh_all()  # must not raise

    assert el.held_here(exp)
    assert time.time() - own.stat().st_mtime < 60, "the other hold was not refreshed"


# --- a hold that is lost ----------------------------------------------------- #
def _other_takes_over(exp):
    el._lock_path(exp).unlink()
    for holder in el._holder_files(exp):
        holder.unlink()
    return _other_holds(exp)


def test_a_lost_hold_calls_the_handler_and_then_writes_nothing(exp):
    lost = []
    el.on_hold_lost(lost.append)
    el.hold(exp)
    _other_takes_over(exp)
    before = _snapshot(exp)

    el.LockKeeper.refresh_all()
    el.LockKeeper.refresh_all()

    assert lost == [el._key(exp)], "the handler is called once per lost hold"
    assert not el.held_here(exp)
    with pytest.raises(el.ExperimentInUseError, match="taken over by other-pc") as e:
        el.require_experiment_lock(exp)
    assert e.value.holder is None
    el.release(exp)
    assert _snapshot(exp) == before, "after a lost hold nothing may be written"


def test_a_take_over_is_seen_by_the_next_launch_before_the_next_refresh(exp):
    el.hold(exp)
    el.require_experiment_lock(exp)  # holds: returns
    _other_takes_over(exp)
    before = _snapshot(exp)
    with pytest.raises(el.ExperimentInUseError, match="stopped writing to it"):
        el.require_experiment_lock(exp)
    assert not el.held_here(exp)
    assert _snapshot(exp) == before


# --- require_experiment_lock -------------------------------------------------- #
def test_require_takes_a_free_experiment_and_returns_for_a_holder(exp):
    el.require_experiment_lock(exp)
    assert el.held_here(exp)
    token = _lock(exp)["token"]
    el.require_experiment_lock(exp)
    assert _lock(exp)["token"] == token


@pytest.mark.parametrize(
    "kwargs,error,fragment",
    [
        ({"age": 5}, el.ExperimentInUseError, "in use on other-pc"),
        ({"age": 5, "released": True}, el.ExperimentInUseError, "just closed"),
        ({"age": 3600}, el.ExperimentLeftOpenError, "left open on other-pc"),
    ],
    ids=["in_use", "closing", "left_open"],
)
def test_require_refuses_another_computers_experiment_and_never_takes_over(
    exp, kwargs, error, fragment
):
    _other_holds(exp, **kwargs)
    before = _snapshot(exp)
    with pytest.raises(error, match=fragment):
        el.require_experiment_lock(exp)
    assert _snapshot(exp) == before
    assert _lock(exp)["computer_id"] == OTHER


# --- open files --------------------------------------------------------------- #
def test_unknown_keys_are_read_and_kept_by_a_rewrite(exp):
    token = el._create_lock(exp, HERE, "here-pc")
    record = _lock(exp)
    record["added_by_a_newer_detail"] = {"nested": [1, 2]}
    el._lock_path(exp).write_text(
        yaml.safe_dump(record, sort_keys=False), encoding="utf-8"
    )
    el.hold(exp)
    holder = el._holder_path(exp, HERE, os.getpid())
    holder.write_text(
        holder.read_text(encoding="utf-8-sig") + "added_later: true\n", encoding="utf-8"
    )
    assert el.read_holder(exp).kinds == ("script",)

    el.release(exp)
    assert _lock(exp)["released"] is True
    assert _lock(exp)["added_by_a_newer_detail"] == {"nested": [1, 2]}
    el.hold(exp)
    assert _lock(exp)["released"] is False
    assert _lock(exp)["added_by_a_newer_detail"] == {"nested": [1, 2]}
    assert _lock(exp)["token"] == token
    assert list(_lock(exp))[0] == "schema_version"


# --- the messages ------------------------------------------------------------- #
def _holder(**changes):
    base = dict(
        computer="lab-ws-3",
        since=datetime(2026, 12, 17, 14, 2, tzinfo=timezone.utc),
        released=False,
        age_s=12 * 60,
        state="in_use",
        kinds=("app",),
    )
    base.update(changes)
    return el.LockHolder(**base)


def test_since_shows_the_day_only_when_it_is_not_today():
    since = datetime(2026, 12, 17, 14, 2, tzinfo=timezone.utc)
    local = since.astimezone()
    clock = local.strftime("%H:%M")
    assert el.format_since(since, now=since + timedelta(minutes=5)) == clock
    later = el.format_since(since, now=since + timedelta(days=2))
    assert later == f"{local.day} {local.strftime('%b')} {clock}"


def test_age_is_minutes_then_hours_then_days():
    assert el.format_age(59) == "0 min"
    assert el.format_age(12 * 60 + 30) == "12 min"
    assert el.format_age(5 * 3600 + 60) == "5 h"
    assert el.format_age(47 * 3600) == "47 h"
    assert el.format_age(3 * 86400 + 5) == "3 days"


def test_every_message_says_who_and_what_to_do():
    holder = _holder()
    assert el.in_use_text(holder).startswith("This experiment is in use on lab-ws-3")
    assert el.in_use_text(holder).endswith("Close Detail there first.")
    assert "just closed on lab-ws-3" in el.closing_text(holder)
    assert "Try again in a few minutes." in el.closing_text(holder)
    left = el.left_open_text(holder, "/data/exp")
    assert "left open on lab-ws-3" in left and "not heard from for 12 min" in left
    assert left.endswith("detail experiment take-over --experiment /data/exp")
    question = el.left_open_question(holder)
    assert question.startswith("Detail on lab-ws-3 opened this experiment at ")
    assert "has not been heard from for 12 min" in question
    assert "two computers writing to one experiment can damage it" in question
    assert "being opened on another computer" in el.being_opened_text()
    taken = el.taken_over_text("lab-ws-3")
    assert "taken over by lab-ws-3" in taken and "stopped writing to it" in taken
    assert "Waiting for lab-ws-3 to stop (7 s left)" == el.force_wait_text(
        "lab-ws-3", 7.2
    )


def test_the_forced_question_lists_the_runs_it_will_stop():
    holder = _holder()
    with_runs = el.force_question(holder, ["Detection on 12 recordings, started 09:14"])
    assert "Detail on lab-ws-3 is using this experiment" in with_runs
    assert "These runs are in progress there and will be stopped:" in with_runs
    assert "Detection on 12 recordings, started 09:14" in with_runs
    assert "only if you cannot close Detail on lab-ws-3" in with_runs
    without = el.force_question(holder, [])
    assert "No run is in progress there." in without
    assert "will be stopped" not in without


# --- the experiment export ---------------------------------------------------- #
def test_the_export_packs_no_lock_folder_and_an_import_places_none(
    tmp_path, monkeypatch
):
    experiment = Experiment.create("study", tmp_path / "a")
    el.hold(experiment.dir)
    assert el.lock_dir(experiment.dir).is_dir()
    archive = experiment.export(tmp_path / "study.tar")
    with tarfile.open(archive) as tar:
        names = tar.getnames()
    assert names and not [n for n in names if el.LOCK_DIRNAME in n]

    # A copy of Detail from before the lock does pack the folder, and its payload digest
    # covers it. Deleting the folder before the integrity check refused that archive as
    # corrupt; the import verifies it as packed, then places no lock.
    with monkeypatch.context() as before_the_lock:
        before_the_lock.setattr(
            export_store,
            "experiment_lock",
            types.SimpleNamespace(lock_dir=lambda root: Path(root) / "skips nothing"),
        )
        older = experiment.export(tmp_path / "older.tar")
    with tarfile.open(older) as tar:
        assert [n for n in tar.getnames() if el.LOCK_DIRNAME in n]
    workspace = tmp_path / "ws"
    workspace.mkdir()
    dest = export_store.import_experiment(older, workspace)
    assert (dest / "config.yaml").is_file()
    assert not el.lock_dir(dest).exists()


# --------------------------------------------------------------------------- #
# a hold taken for one piece of work
# --------------------------------------------------------------------------- #
def test_a_hold_taken_for_one_piece_of_work_is_not_let_go_of_under_a_later_asker(exp):
    """**The class: a resource with one owner slot, lent out by "was it held before I
    came?".** The app cancels a run of an experiment it does not have open: it opens the
    experiment for the cancel, and lets go of it afterwards because it did not have it
    before. A hold is one for each folder for the whole process and is not counted, so
    when the user opens that same experiment in the app while the cancel still runs
    (it can take seconds), the app's ``hold`` finds the cancel's hold and takes none.
    The cancel's plain ``release`` then let go of the experiment the app showed as
    open: another computer could take it over while the app wrote in it.

    ``release_unless_asked_again`` is the borrower's way to let go: it does nothing
    when anything in this process asked for the experiment since it was taken, in one
    step with the check. The later asker's own ``release`` still lets go."""
    el.hold(exp)  # the cancel's
    el.hold(exp)  # the app opens the experiment meanwhile: it finds the hold

    assert el.release_unless_asked_again(exp) is False
    assert el.held_here(exp)

    el.release(exp)  # the app closes it: a hold is not counted, one close lets go
    assert not el.held_here(exp)


def test_a_hold_taken_for_one_piece_of_work_is_let_go_of_when_nobody_else_asked(exp):
    el.hold(exp)
    assert el.release_unless_asked_again(exp) is True
    assert not el.held_here(exp)
    assert el.read_holder(exp).released  # the clean stop was written

    # And of what is not held, nothing: as ``release``.
    assert el.release_unless_asked_again(exp) is True

    # A hold taken again starts with nobody else having asked.
    el.hold(exp)
    assert el.release_unless_asked_again(exp) is True


def test_a_hold_let_go_of_during_a_later_askers_look_is_taken_anew(exp, monkeypatch):
    """The later asker's ``hold`` looks at the hold it found (a read of ``lock.yaml``)
    before it counts itself on it. The borrower can let go in that moment: it still
    sees nobody else. The asker must then take the experiment anew. It used to return
    as if it held it: the app showed an experiment open that nothing held, the very
    thing ``release_unless_asked_again`` is for. No threads here: the borrower's letting
    go is made to happen inside the asker's look."""
    el.hold(exp)  # the borrower's
    look = el._check_hold
    let_go = []

    def look_while_the_borrower_lets_go(experiment_dir, hold_, cid):
        answer = look(experiment_dir, hold_, cid)
        if not let_go:
            let_go.append(el.release_unless_asked_again(experiment_dir))
        return answer

    monkeypatch.setattr(el, "_check_hold", look_while_the_borrower_lets_go)

    el.hold(exp)  # the app opens the experiment

    assert let_go == [True]  # the borrower did let go, in that moment
    assert el.held_here(exp)
    assert not el.read_holder(exp).released
