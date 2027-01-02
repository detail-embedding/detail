"""A replace that a mount refuses as a *missing file* is the transient window, not an error.

**The class.** A retry for a concurrent replace that keys on one platform's errno. The
Windows sharing violation is a ``PermissionError``, so ``core.atomic`` retried exactly that.
A Windows drive mounted in WSL (drvfs, ``/mnt/d``) reports the same conflict as
``FileNotFoundError`` (ENOENT): its server removes the destination first, a reader holding
it open leaves the name delete-pending, and the rename onto it fails. The retry let ENOENT
through on the first attempt, the caller deleted its temp file, and the destination was
already gone, so a distill run's ``job.json`` vanished, every later progress write failed
(each logging "the run is unaffected"), and the coordinator failed the run (#257). A reader
opening during the window gets ENOENT too, for up to 74 ms measured.

**How it hid.** Every existing test injected ``PermissionError``, the errno the retry was
written for. Nothing is wrong at the line where ``except PermissionError`` is written, and
neither CI (Linux, ext4) nor the dev box ever produces the other one.

**The rule.** The writer's retry asks its own source: ENOENT from ``os.replace`` while the
source still exists is the window, on any mount. A reader cannot tell the window from a file
that was never written, so it retries ENOENT only on a mount where a name can vanish during a
replace (``atomic.name_can_vanish_during_replace``), and ``retry_on_lock`` takes the raced
``path`` as a required argument so no caller can leave that question unasked.

**The sweep** (``grep -rn "retry_on_lock\\|except PermissionError\\|JOB_FILENAME).is_file\\|
PROGRESS_FILENAME" detail``, then every ``.stat()`` and ``is_file()`` in front of a read of a
record a background writer replaces: ``grep -rn "cached=True\\|cached_document\\|path.stat()"
detail/storage``; then every retry keyed on the *other* errno, which the first grep cannot see:
``grep -rn "except FileExistsError\\|O_EXCL" detail``):

- ``core/atomic.py`` ``replace`` — fixed (source-exists check); ``read_text``, ``_flush_to_disk``,
  ``staged_dir`` — fixed (``path=``).
- ``storage/zarr_store.py`` ``RetryingLocalStore._set`` / ``set_sync`` / ``open_group`` — fixed:
  zarr 3.4's own ``tmp.replace`` fails the same way and unlinks its temp, so the whole write is
  retried on a drvfs root. Store *reads* deliberately not: zarr returns a missing chunk as its
  fill value, which is also what a never-written chunk is, so a read cannot tell them apart.
- ``importers/_csv_common.py``, ``storage/spatial.py`` — fixed (``path=``).
- ``executor/local.py`` ``live_process_pid`` — fixed: an ``is_file()`` pre-check is a one-shot
  answer to "is a worker still working", so it now reads through the retry.
- ``api/experiment.py`` ``_recording_run_evidence`` — deliberately not: ``None`` there means
  "nothing to adopt yet" and reconcile runs again on the next open.
- ``storage/runs.py`` / ``storage/distill_runs.py`` ``read_progress``, the detection and
  embedding workers' ``read_progress_json`` — deliberately not: ``None`` is "no sample this
  tick" and the poller reads again.
- ``pipeline/subject_frames.py`` ``_mask_size`` — deliberately not: it reads a finished
  detection run's envelope, which no worker is rewriting.
- ``core/progress.py`` ``best_effort`` — its warning no longer claims "the run is unaffected",
  which it cannot know; ``api/experiment.py``'s two "stream stopped early" warnings likewise.
- ``storage/read_cache.py`` ``cached_document`` — fixed: it keys every cached record read
  (``run.yaml``, ``analysis.yaml``, ``distill.yaml``, ``dataset.yaml``, ``model.yaml``,
  ``export_run.yaml``, ``config.yaml``) on a ``stat`` taken before the read, and that ``stat``
  raised in the window the read behind it would have waited out. ``storage/recording.py``
  ``read_recording`` keeps its own stat-keyed cache of ``recording.yaml``: fixed the same way.
- ``storage/distill_runs.py`` ``read_run``, ``storage/datasets.py`` ``read_dataset_yaml``,
  ``storage/models.py`` ``read_model_yaml`` — fixed: each asked ``is_file()`` before reading a
  record its worker rewrites (``DistillRun.progress``, behind ``detail distill run``, polls
  ``distill.yaml``), and now reads and renames the ``FileNotFoundError``, as ``runs.read_run``
  already did.
- ``read_cache.cached_read`` — deliberately not: a missing stamp computes uncached, and the
  compute's own read retries. ``storage/state_yaml.py`` ``read_state_yaml``,
  ``storage/comparisons.py``, ``storage/example_sets.py`` — deliberately not: authored state
  and example sets are written by the process that reads them, and a comparison's record
  once, at the end of its run. ``runs`` / ``distill_runs`` ``read_coordinator_pid`` —
  deliberately not: written once, at spawn. ``Experiment._require_analysis_run`` —
  deliberately not: it answers a person's request for a handle once, not a poll, and reading
  instead would change how a newer run's record is refused. ``Experiment.modified_at`` —
  deliberately not: only a person's edit replaces ``config.yaml``, and a miss there costs a
  thumbnail redraw.
- ``storage/roots.py`` ``_exclusive`` — fixed: the ``O_EXCL`` create of ``storage.yaml.lock``
  retried only ``FileExistsError``, and on Windows a name the last holder unlinked while
  another process had it open is delete-pending, so the create fails with
  ``PermissionError`` (parallel import parts each register their folder here; the
  recurring ``test_video_roots`` "flake"). The create now goes through ``retry_on_lock``,
  and ``_stale``'s ``stat`` of that name takes ``PermissionError`` as "released".
- ``core/utils.py`` ``new_dir``, ``storage/id_allocator.py`` ``allocate`` — deliberately not:
  their ``FileExistsError`` moves on to the next name, which is never one being deleted at
  that moment (the id marks never hand back a deleted id; an export folder is named by time).

**An ordinary Windows disk, rarely.** On NTFS the name can be missing for some milliseconds
of a replace too. The predicate above says no there, so a wait on a run ended with
``FileNotFoundError`` from ``job.json``, and ``queue.json`` read as an empty queue, which
fails a run that waits. ``rundir.read_envelope`` and ``queue_store.read_queue`` now go
through ``atomic.look_again_when_missing``, a shorter wait than the drvfs one. Every other
read is deliberately left: an absent file is an ordinary answer there, each would pay the
wait, and none acts on it against a live run. The backstops that act on ``queue.json`` are
in ``tests/api/test_queue_reconcile.py``.
"""

import errno
import json
import os
from pathlib import Path

import pytest
import zarr.storage._local as zarr_local

from detail.core import atomic
from detail.core import records
from detail.core.dataclasses import DetectionProgressEvent, JobStatus
from detail.executor import handles
from detail.executor import local
from detail.executor import rundir
from detail.storage import analysis_runs
from detail.storage import datasets
from detail.storage import distill_runs
from detail.storage import locations
from detail.storage import models
from detail.storage import recording
from detail.storage import roots
from detail.storage import runs
from detail.storage import zarr_store
from tests.executor.test_rundir import _detection_job
from tests.module_clock import patch_module_time

# Two lines of a real WSL 2 /proc/self/mountinfo (#257), and a 9p mount that is not drvfs.
_MOUNTINFO = (
    "88 72 8:48 / / rw,relatime - ext4 /dev/sdd rw,discard,errors=remount-ro\n"
    "85 88 0:39 / /usr/lib/wsl/drivers ro,nosuid,nodev,noatime - 9p drivers "
    "ro,aname=drivers;fmask=222;dmask=222,cache=0x5,access=client,msize=65536\n"
    "140 88 0:74 / /mnt/d rw,noatime - 9p D:\\134 rw,aname=drvfs;path=D:\\;uid=1000;"
    "gid=1000;metadata;umask=22;fmask=11;symlinkroot=/mnt/,cache=0x5,access=client\n"
    "141 140 0:75 / /mnt/d/linux\\040disk rw,relatime - ext4 /dev/sde rw\n"
)


def _drvfs_refuses_replace(monkeypatch, times: int) -> dict:
    """Make ``os.replace`` behave as drvfs does when a reader holds the destination: remove
    the destination, then fail with ENOENT, for the first ``times`` calls."""
    real_replace = os.replace
    remaining = {"n": times}

    def drvfs_replace(src, dst):
        if remaining["n"] > 0:
            remaining["n"] -= 1
            if os.path.exists(dst):
                os.unlink(dst)
            raise FileNotFoundError(errno.ENOENT, "No such file or directory", src, dst)
        return real_replace(src, dst)

    monkeypatch.setattr(atomic.os, "replace", drvfs_replace)
    patch_module_time(monkeypatch, atomic, sleep=lambda _s: None)
    return remaining


def test_a_replace_drvfs_refuses_is_retried_and_lands(tmp_path, monkeypatch):
    src, dst = tmp_path / "job.json.tmp", tmp_path / "job.json"
    dst.write_text("old", encoding="utf-8")
    src.write_text("new", encoding="utf-8")
    remaining = _drvfs_refuses_replace(monkeypatch, times=2)

    atomic.replace(src, dst)

    assert remaining["n"] == 0
    assert dst.read_text(encoding="utf-8-sig") == "new"
    assert not src.exists()


def test_a_progress_write_drvfs_refuses_keeps_job_json(tmp_path, monkeypatch):
    # The consequence, at the layer it landed on in #257: after a refused write the
    # envelope must still exist and carry the new progress, and the status is intact.
    rundir.init_run_dir(tmp_path, _detection_job())
    remaining = _drvfs_refuses_replace(monkeypatch, times=1)
    event = DetectionProgressEvent(1, 2, 3, 4, 5.0, None)

    rundir.set_progress(tmp_path, event)

    assert remaining["n"] == 0
    assert rundir.read_progress(tmp_path) == event
    assert rundir.read_status(tmp_path) == JobStatus.PENDING


def test_a_replace_whose_source_is_missing_raises_at_once(tmp_path, monkeypatch):
    sleeps = []
    patch_module_time(monkeypatch, atomic, sleep=sleeps.append)

    with pytest.raises(FileNotFoundError):
        atomic.replace(tmp_path / "never-written.tmp", tmp_path / "job.json")
    assert sleeps == [], "a genuinely missing source was retried"


def test_the_window_check_rejects_a_missing_source_or_folder(tmp_path):
    src = tmp_path / "job.json.tmp"
    src.write_text("new", encoding="utf-8")
    enoent = FileNotFoundError(errno.ENOENT, "No such file or directory")

    assert atomic._replace_window(enoent, src, tmp_path / "job.json")
    assert not atomic._replace_window(
        enoent, tmp_path / "gone.tmp", tmp_path / "job.json"
    )
    assert not atomic._replace_window(
        enoent, src, tmp_path / "no-such-dir" / "job.json"
    )
    assert not atomic._replace_window(OSError(errno.EIO, "I/O error"), src, src)


def test_a_replace_drvfs_never_releases_still_raises(tmp_path, monkeypatch):
    src, dst = tmp_path / "a.tmp", tmp_path / "a.json"
    src.write_text("new", encoding="utf-8")
    _drvfs_refuses_replace(monkeypatch, times=10_000)

    with pytest.raises(FileNotFoundError):
        atomic.replace(src, dst)


def test_a_read_during_the_window_on_drvfs_waits_for_the_file(tmp_path, monkeypatch):
    path = tmp_path / "job.json"
    monkeypatch.setattr(atomic, "name_can_vanish_during_replace", lambda _p: True)

    def writer_lands_its_replace(_s):
        path.write_text('{"status": "running"}', encoding="utf-8")

    patch_module_time(monkeypatch, atomic, sleep=writer_lands_its_replace)

    assert json.loads(atomic.read_text(path)) == {"status": "running"}


def test_a_missing_file_off_drvfs_raises_without_waiting(tmp_path, monkeypatch):
    monkeypatch.setattr(atomic, "name_can_vanish_during_replace", lambda _p: False)
    sleeps = []
    patch_module_time(monkeypatch, atomic, sleep=sleeps.append)

    with pytest.raises(FileNotFoundError):
        atomic.read_text(tmp_path / "job.json")
    assert (
        sleeps == []
    ), "a missing file off drvfs waited for a window that cannot occur"


# -- the same window on an ordinary Windows disk, for the two files whose absence is acted on
def _gone_for(monkeypatch, name: str, looks: int) -> list[Path]:
    """The first ``looks`` reads of a file called ``name`` find none, as in the middle of
    a replace on Windows; the reads that did are returned as they happen."""
    real, missed = records.read_record, []

    def read_record(path, *args, **kwargs):
        if Path(path).name == name and len(missed) < looks:
            missed.append(Path(path))
            raise FileNotFoundError(errno.ENOENT, "gone for a moment", str(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(records, "read_record", read_record)
    return missed


def test_a_wait_outlasts_a_job_json_that_is_gone_for_a_moment(tmp_path, monkeypatch):
    rundir.init_run_dir(tmp_path, _detection_job())
    rundir.set_status(tmp_path, JobStatus.COMPLETE)
    executor = local.LocalExecutor(tmp_path)
    executor._runs["job"] = tmp_path
    monkeypatch.setattr(atomic, "_NAME_CAN_BLINK", True)
    missed = _gone_for(monkeypatch, "job.json", 3)

    assert (
        handles.ExecutorRunHandle(executor, "job").wait().status
        == JobStatus.COMPLETE.value
    )
    assert len(missed) == 3


def test_a_file_that_stays_away_on_windows_is_missing_after_a_short_wait(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(atomic, "_NAME_CAN_BLINK", True)
    sleeps = []
    patch_module_time(monkeypatch, atomic, sleep=sleeps.append)

    with pytest.raises(FileNotFoundError):
        rundir.read_envelope(tmp_path)
    assert 0 < sum(sleeps) <= 0.05


def test_a_file_whose_folder_is_missing_is_missing_at_once(tmp_path, monkeypatch):
    monkeypatch.setattr(atomic, "_NAME_CAN_BLINK", True)
    sleeps = []
    patch_module_time(monkeypatch, atomic, sleep=sleeps.append)

    with pytest.raises(FileNotFoundError):
        rundir.read_envelope(tmp_path / "never_made")
    assert sleeps == []


def test_a_missing_file_off_windows_is_looked_for_once(tmp_path, monkeypatch):
    monkeypatch.setattr(atomic, "_NAME_CAN_BLINK", False)
    looks = []

    def read():
        looks.append(True)
        raise FileNotFoundError

    with pytest.raises(FileNotFoundError):
        atomic.look_again_when_missing(read, tmp_path / "job.json")
    assert len(looks) == 1


# Each record a background writer replaces while another process reads it, by the file's
# name: (write it, read it), both given one folder. Every reader here caches on the file's
# stat, and four of them used to ask `is_file()` first; neither went through the retry.
_RACED_RECORDS = {
    "run.yaml": (
        lambda d: runs.write_run(d, "run_001", {"id": "run_001", "status": "running"}),
        lambda d: runs.read_run(d, "run_001"),
    ),
    "analysis.yaml": (
        lambda d: analysis_runs.write_analysis_yaml(d, {"status": "running"}),
        analysis_runs.read_analysis_yaml,
    ),
    "distill.yaml": (
        lambda d: distill_runs.write_run(d, "distill_001", {"status": "running"}),
        lambda d: distill_runs.read_run(d, "distill_001"),
    ),
    "dataset.yaml": (
        lambda d: datasets.write_dataset_yaml(d, {"status": "labeling"}),
        datasets.read_dataset_yaml,
    ),
    "model.yaml": (
        lambda d: models.write_model_yaml(d, {"status": "training"}),
        models.read_model_yaml,
    ),
    "recording.yaml": (
        lambda d: recording.write_recording(d, {"id": "recording_001"}),
        recording.read_recording,
    ),
}


@pytest.mark.parametrize("name", sorted(_RACED_RECORDS))
def test_a_record_read_during_the_window_on_drvfs_waits_for_the_file(
    name, tmp_path, monkeypatch
):
    # The incident's own command polls distill.yaml while the coordinator rewrites it; a
    # stat or an `is_file()` taken in the window must wait as the read itself does.
    write, read = _RACED_RECORDS[name]
    monkeypatch.setattr(atomic, "name_can_vanish_during_replace", lambda _p: True)
    landed = []

    def writer_lands_its_replace(_s):
        if not landed:
            landed.append(True)
            write(tmp_path)

    patch_module_time(monkeypatch, atomic, sleep=writer_lands_its_replace)

    assert read(tmp_path)
    assert landed, f"{name} was read without meeting the window"


@pytest.mark.parametrize("name", sorted(_RACED_RECORDS))
def test_a_missing_record_off_drvfs_raises_without_waiting(name, tmp_path, monkeypatch):
    _write, read = _RACED_RECORDS[name]
    monkeypatch.setattr(atomic, "name_can_vanish_during_replace", lambda _p: False)
    sleeps = []
    patch_module_time(monkeypatch, atomic, sleep=sleeps.append)

    with pytest.raises(FileNotFoundError, match=name.replace(".", r"\.")):
        read(tmp_path)
    assert sleeps == [], f"a missing {name} off drvfs waited"


def _lock_name_refused(tmp_path, monkeypatch, times: int) -> dict:
    """``os.open`` as Windows answers an ``O_EXCL`` create of a lock name the last holder
    unlinked while another process still had it open: ``PermissionError``, for the first
    ``times`` creates of a ``.lock``."""
    monkeypatch.setattr(locations, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(locations, "STORAGE_PATH", tmp_path / "storage.yaml")
    real_open = os.open
    remaining = {"n": times}

    def delete_pending_open(path, flags, *args, **kwargs):
        if remaining["n"] > 0 and str(path).endswith(".lock"):
            remaining["n"] -= 1
            raise PermissionError(errno.EACCES, "Access is denied", str(path))
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", delete_pending_open)
    patch_module_time(monkeypatch, atomic, sleep=lambda _s: None)
    return remaining


def test_a_lock_name_left_delete_pending_is_waited_for(tmp_path, monkeypatch):
    # The same window on the lock's create: parallel import parts each register their
    # folder under storage.yaml.lock, and the one that met the name delete-pending failed.
    remaining = _lock_name_refused(tmp_path, monkeypatch, times=2)

    with roots._exclusive():
        assert (tmp_path / "storage.yaml.lock").is_file()
    assert remaining["n"] == 0


def test_a_held_lock_released_while_its_age_is_read_is_waited_for(
    tmp_path, monkeypatch
):
    # One step later in the same loop: the lock is held, so the create says it exists and
    # the age check stats it, and the holder releases it in between. Windows answers that
    # stat with PermissionError too.
    monkeypatch.setattr(locations, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(locations, "STORAGE_PATH", tmp_path / "storage.yaml")
    lock = tmp_path / "storage.yaml.lock"
    lock.write_text("", encoding="utf-8")
    real_stat = Path.stat
    refused = {"n": 1}

    def delete_pending_stat(self, *args, **kwargs):
        if refused["n"] > 0 and self.name.endswith(".lock"):
            refused["n"] -= 1
            lock.unlink()  # the holder's release, which left the name delete-pending
            raise PermissionError(errno.EACCES, "Access is denied", str(self))
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", delete_pending_stat)
    patch_module_time(monkeypatch, roots, sleep=lambda _s: None)

    with roots._exclusive():
        assert lock.is_file()
    assert refused["n"] == 0


def test_a_lock_folder_that_refuses_raises_its_permission_error(tmp_path, monkeypatch):
    # A folder that really refuses is reported as itself, after the bounded wait, not as a
    # lock another process has held for seconds.
    _lock_name_refused(tmp_path, monkeypatch, times=10_000)

    with pytest.raises(PermissionError, match="Access is denied"):
        with roots._exclusive():
            pass


def test_the_mount_table_recognises_drvfs_and_rejects_other_9p():
    table = dict(atomic.parse_mountinfo(_MOUNTINFO))

    assert table == {
        "/": False,
        "/usr/lib/wsl/drivers": False,
        "/mnt/d": True,
        "/mnt/d/linux disk": False,
    }


def test_a_path_takes_its_nearest_mount():
    table = atomic.parse_mountinfo(_MOUNTINFO)

    assert atomic._on_drvfs("/mnt/d/EMBER/exp/datasets/dataset_001/job.json", table)
    assert atomic._on_drvfs("/mnt/d", table)
    assert not atomic._on_drvfs("/mnt/dd/job.json", table)
    assert not atomic._on_drvfs("/mnt/d/linux disk/job.json", table)
    assert not atomic._on_drvfs("/home/user/EMBER/job.json", table)


def test_a_zarr_write_drvfs_refuses_is_retried_on_a_drvfs_root(tmp_path, monkeypatch):
    # zarr's own tmp.replace fails the same way and unlinks its temp, so the store must
    # retry the whole write or the metadata it was rewriting is simply gone.
    group = zarr_store.open_group(tmp_path / "g.zarr", mode="w", format="frame_view")
    monkeypatch.setattr(atomic, "name_can_vanish_during_replace", lambda _p: True)
    remaining = _refuse_zarr_json_puts(monkeypatch, times=2)

    group.attrs["rewritten"] = True

    assert remaining["n"] == 0
    reopened = zarr_store.open_group(tmp_path / "g.zarr", mode="r", format="frame_view")
    assert reopened.attrs["rewritten"] is True


def test_a_zarr_write_off_drvfs_is_not_retried_on_a_missing_file(tmp_path, monkeypatch):
    group = zarr_store.open_group(tmp_path / "g.zarr", mode="w", format="frame_view")
    monkeypatch.setattr(atomic, "name_can_vanish_during_replace", lambda _p: False)
    remaining = _refuse_zarr_json_puts(monkeypatch, times=1)

    with pytest.raises(FileNotFoundError):
        group.attrs["rewritten"] = True
    assert remaining["n"] == 0


def _refuse_zarr_json_puts(monkeypatch, times: int) -> dict:
    """zarr's ``_put`` as drvfs leaves it: the ``zarr.json`` it was replacing removed, and
    ENOENT raised, for the first ``times`` metadata writes."""
    real_put = zarr_local._put
    remaining = {"n": times}

    def drvfs_put(path, value, exclusive=False):
        if remaining["n"] > 0 and str(path).endswith("zarr.json"):
            remaining["n"] -= 1
            path.unlink(missing_ok=True)
            raise FileNotFoundError(
                errno.ENOENT, "No such file or directory", str(path)
            )
        return real_put(path, value, exclusive=exclusive)

    monkeypatch.setattr(zarr_local, "_put", drvfs_put)
    monkeypatch.setattr(atomic, "RETRY_DELAY_S", 0.0)
    return remaining
