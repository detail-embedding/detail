"""Two authored edits at once (§21).

§21 calls authored operations "strictly sequential — the user acts between operations, so two at
once is a bug rather than a concurrency problem to solve". That held for the *compute* operations it
was written about and was quietly false for state edits: every one runs off the UI thread through
``gui/busy.py``, so dragging the granularity slider twice, or naming while a granularity change is
still in flight, runs two ``_edit`` calls concurrently.

Two things break when they interleave, and both are silent:

- the state rewrite is read-modify-write, so the second writer overwrites what the first just did;
- ``_project`` rewrites the frame views, and two writers race on one zarr store — seen twice in five
  full-suite runs, once as ``an array exists ... at path 't_ns'`` and once as a vanished
  ``zarr.<uuid>.partial``, both from one call ``rmtree``-ing the staging directory the other was
  writing into.

These tests drive real concurrency rather than asserting a lock exists, because a lock held in the
wrong place would still pass the latter.

**Two processes too** (#306). The lock was first an object of the process, which keeps the app's
two edits apart and does nothing for the app beside a command (``analysis query-calibrate``,
``temporal-interpret``, ``rebuild``) on the same run: each wrote back the state it had read, and
both rewrote the frame views. It is a lock file in the run directory now. An edit holds it
through its reprojection, for minutes, so one that waits says so through ``progress`` and a
cancel ends the wait
(``docs/recorded_classes.md``: a worker parked in a blocking lock neither reports nor stops).
"""

import subprocess
import sys
import threading

import pytest

from detail.api import authored_run
from detail.storage import analysis_runs as analysis_store
from detail.core import atomic
from detail.core.progress import OperationCancelled
from tests.concurrency import WAIT_TIMEOUT_S
from tests.concurrency import join_all


class _Run:
    """The smallest thing ``_edit`` needs: a state on disk, and a projection that touches a file.

    Not a clustering run — the point is the funnel, not the module. A real fit would put a minute
    on each of these and test the same three lines.
    """

    kind = "test run"

    def __init__(self, tmp_path):
        self._dir = tmp_path
        self._path = tmp_path / "state.txt"
        self._path.write_text("", encoding="utf-8")
        self.projections = 0
        self.overlap = False
        self._projecting = False
        self.stale_marks = []

    # -- the four hooks a subclass supplies -------------------------------------------------- #
    def _run_dir(self):
        return self._dir

    def _read_state(self):
        return list(filter(None, self._path.read_text(encoding="utf-8-sig").split(",")))

    def _write_state(self, state):
        # A deliberately slow write, so an unserialized second edit has time to read the old
        # value and clobber this one — the race is real but narrow, and a test that never loses
        # is a test that proves nothing.
        text = ",".join(state)
        import time

        time.sleep(0.02)
        self._path.write_text(text, encoding="utf-8")

    def _log(self, entry):
        pass

    def _set_stale(self, stale):
        # The real one rewrites `analysis.yaml`; this run has none. Recorded rather than
        # ignored so the mark stays visible here too: an edit that ran without one is a
        # different edit from the one under test.
        self.stale_marks.append(stale)

    @property
    def artifact_stale(self):
        # The reader for the marks above, which `_edit` consults to decide what it may keep.
        return bool(self.stale_marks and self.stale_marks[-1])

    def _project(self, *, progress=None, reuse=False):
        if self._projecting:
            self.overlap = True
        self._projecting = True
        import time

        time.sleep(0.02)
        self._projecting = False
        self.projections += 1

    @property
    def status(self):
        return "open"

    # -- borrowed wholesale, which is what is under test ------------------------------------- #
    _edit = authored_run.AuthoredRun._edit
    _projection_block = authored_run.AuthoredRun._projection_block
    one_projection = authored_run.AuthoredRun.one_projection
    _refuse_if_finalized = authored_run.AuthoredRun._refuse_if_finalized
    _refuse_if_read_only = authored_run.AuthoredRun._refuse_if_read_only
    editable = True
    id = "an_01"


def _append(name):
    def mutate(state):
        state.append(name)
        return {}

    return mutate


def test_two_edits_at_once_do_not_lose_one(tmp_path):
    """The lost update. Without the lock the two threads read the same state and the second write
    overwrites the first, so one of the names simply is not there afterwards."""
    run = _Run(tmp_path)
    threads = [
        threading.Thread(target=lambda n=n: run._edit("name", _append(n)))
        for n in ("rearing", "grooming")
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sorted(run._read_state()) == ["grooming", "rearing"]


def test_two_edits_at_once_never_project_concurrently(tmp_path):
    """The frame-view race, at the seam that causes it. Two reprojections writing one zarr store is
    what produced the intermittent `.zarr.tmp` failures; the flag catches an overlap directly
    rather than hoping the filesystem misbehaves during the test."""
    run = _Run(tmp_path)
    threads = [
        threading.Thread(target=lambda n=n: run._edit("name", _append(n)))
        for n in ("a", "b", "c", "d")
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not run.overlap, "two projections ran at once"
    assert run.projections == 4


def test_edits_on_different_runs_do_not_block_each_other(tmp_path):
    """The lock is per run directory, not global: one person naming clusters must not hold up an
    unrelated run. The second run's edit is made while the first run's lock is held, in this
    thread: one lock for both would leave it waiting for itself."""
    (tmp_path / "a").mkdir(exist_ok=True)
    (tmp_path / "b").mkdir(exist_ok=True)
    first, second = _Run(tmp_path / "a"), _Run(tmp_path / "b")
    done = []

    def edit_the_other_run():
        with authored_run._edit_lock(first._run_dir()):
            second._edit("name", _append("rearing"))
            done.append(True)

    thread = threading.Thread(target=edit_the_other_run, daemon=True)
    thread.start()
    join_all([thread])
    assert done and second._read_state() == ["rearing"]


#: A second process that holds a lock file until it is sent a line. It imports the lock
#: primitive only: the whole API would cost a second for a child that does no work.
_HOLD_THE_LOCK = """
import sys
from detail.core import atomic
with atomic.file_lock(sys.argv[1]):
    print("held", flush=True)
    sys.stdin.readline()
"""


def _edit_while_held(run, progress):
    """Start ``run._edit`` in a thread while its lock is held elsewhere; return the thread and
    an event set once the edit has either said it is waiting or ended."""
    settled = threading.Event()
    reports = []

    def report(stage, fraction, detail):
        reports.append((stage, fraction, detail))
        settled.set()
        if progress is not None:
            progress(stage, fraction, detail)

    def edit():
        try:
            run._edit("name", _append("rearing"), progress=report)
        except OperationCancelled:
            reports.append("cancelled")
        finally:
            settled.set()

    thread = threading.Thread(target=edit, daemon=True)
    thread.start()
    assert settled.wait(WAIT_TIMEOUT_S), "the edit neither waited nor ended"
    return thread, reports


def test_an_edit_waits_for_one_in_another_process_and_says_so(tmp_path):
    """The app beside a command. A lock of this process does not see the other one: the edit
    went ahead, read the state the other was about to replace, and rewrote the frame views
    the other was writing."""
    run = _Run(tmp_path)
    other = subprocess.Popen(
        [
            sys.executable,
            "-c",
            _HOLD_THE_LOCK,
            str(tmp_path / authored_run.EDIT_LOCK_FILENAME),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert other.stdout.readline().strip() == "held"
        thread, reports = _edit_while_held(run, None)
        assert thread.is_alive(), "the edit did not wait for the other process"
        assert reports[0][0] == authored_run.STAGE_WAITING
        assert "another change to this run" in reports[0][2]
        assert run._read_state() == [] and run.projections == 0
    finally:
        other.communicate("\n", timeout=WAIT_TIMEOUT_S)
    assert other.returncode == 0
    join_all([thread])
    assert run._read_state() == ["rearing"] and run.projections == 1


def test_a_cancel_while_waiting_ends_the_wait_and_writes_nothing(tmp_path):
    """The wait can be as long as the other edit's reprojection. A cancel is raised from
    ``progress``, the only channel an edit has, so the wait has to call it."""
    run = _Run(tmp_path)

    def cancel(stage, _fraction, _detail):
        if stage == authored_run.STAGE_WAITING:
            raise OperationCancelled()

    # Held through its own handle on the lock file, as another process holds it.
    with atomic.file_lock(tmp_path / authored_run.EDIT_LOCK_FILENAME):
        thread, reports = _edit_while_held(run, cancel)
        join_all([thread])
    assert reports[-1:] == [
        "cancelled"
    ], "the wait never asked progress, so no cancel landed"
    assert run._read_state() == [] and run.projections == 0 and not run.stale_marks


def test_an_edit_that_raises_releases_the_lock(tmp_path):
    """Otherwise the first bad edit wedges the run forever, which is worse than the race."""
    run = _Run(tmp_path)

    def boom(state):
        raise ValueError("no")

    with pytest.raises(ValueError):
        run._edit("name", boom)

    run._edit("name", _append("after"))
    assert run._read_state() == ["after"]


def test_edits_in_one_block_share_one_projection(tmp_path):
    """Each edit is on disk as it is made; the artifact is rebuilt once, after the last."""
    run = _Run(tmp_path)
    with run.one_projection():
        for name in ("a", "b", "c"):
            run._edit("append", _append(name))
        with run.one_projection():  # an inner block adds no rebuild of its own
            run._edit("append", _append("d"))
        assert run._read_state() == ["a", "b", "c", "d"]
        assert run.projections == 0 and run.artifact_stale
    assert run.projections == 1 and not run.artifact_stale
    with run.one_projection():
        pass
    assert run.projections == 1, "a block with no edit has nothing to rebuild"
    run._edit("append", _append("e"))
    assert run.projections == 2, "outside a block an edit rebuilds at once"


def test_an_edit_refused_in_a_block_still_projects_the_ones_before_it(tmp_path):
    run = _Run(tmp_path)

    def refuse(state):
        raise ValueError("no such label")

    with pytest.raises(ValueError, match="no such label"):
        with run.one_projection():
            run._edit("append", _append("a"))
            run._edit("bad", refuse)
    assert run._read_state() == ["a"]
    assert run.projections == 1 and not run.artifact_stale


def test_a_refused_edit_is_the_error_even_when_the_rebuild_fails_too(tmp_path):
    """``RebuildFailedError`` says the change was saved, which of the refused edit is untrue."""
    run = _Run(tmp_path)

    def refuse(state):
        raise ValueError("no such label")

    def explode(*, progress=None, reuse=False):
        raise OSError("disk full")

    run._project = explode
    with pytest.raises(ValueError, match="no such label"):
        with run.one_projection():
            run._edit("append", _append("a"))
            run._edit("bad", refuse)
    assert run._read_state() == ["a"] and run.artifact_stale

    # The negative case: with every edit saved, a failed rebuild says so.
    with pytest.raises(analysis_store.RebuildFailedError, match="disk full"):
        with run.one_projection():
            run._edit("append", _append("b"))
    assert run._read_state() == ["a", "b"] and run.artifact_stale


def test_a_block_defers_only_its_own_threads_edits(tmp_path):
    """Another thread's caller reads the artifact as soon as its edit returns."""
    run = _Run(tmp_path)
    with run.one_projection():
        run._edit("append", _append("a"))
        other = threading.Thread(target=lambda: run._edit("append", _append("b")))
        other.start()
        other.join()
        assert run.projections == 1
    assert run._read_state() == ["a", "b"]
    assert run.projections == 2 and not run.artifact_stale


@pytest.mark.parametrize("stale_before", [False, True])
def test_a_block_reuses_only_what_was_current_when_it_began(tmp_path, stale_before):
    """The mark its own first edit puts down is not a failed edit's; one already there is."""
    run = _Run(tmp_path)
    run.stale_marks.append(stale_before)
    asked = []
    run._project = lambda *, progress=None, reuse=False: asked.append(reuse)
    with run.one_projection():
        run._edit("append", _append("a"))
        run._edit("append", _append("b"))
    assert asked == [not stale_before]
