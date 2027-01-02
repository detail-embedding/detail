"""Machine-local video-root registry (Section 2) — storage.yaml's first writer.

**The class** (the second half of this file): *a decision taken from a look at shared state,
acted on later under the lock*. The lock makes each write whole. It does not make the look and
the write one step, so whatever another process wrote between them is not in the decision.

**How it hid.** Every writer of ``storage.yaml`` took the lock and read the file fresh under
it, so no alias was ever lost and nothing raised; ``tests/storage/test_recording_write_lock.py``
scans for a record read and written outside a lock, and cannot see a look in one function and
a locked write in another. The decisions were taken by the callers, before the lock:

- ``resolve_or_register`` looked for the folder in the cached registry, found no alias and
  registered one. Parallel import workers resolve one folder at once, so each registered its
  own: ``videos``, ``videos_2``, ``videos_3``. The alias is what a ``{root, rel}`` reference
  stores and what a remote backend stages under, so one file under two aliases is uploaded
  twice. One machine had 22 aliases for 8 folders.
- Locate (``Recording.relink_video_part``) and an experiment import
  (``export._connect_found_video``) found an alias free and then called ``register_root``,
  which re-points an alias in use. An alias another process registered in between was pointed
  at their folder, and every recording that used it resolved into the wrong place. The
  import's look can be minutes old: it searches first and registers after its last report.

**The rule.** ``roots._editing`` is the one writer: the lock, the fresh read and the write.
What a registration decides from the registry (this folder has no alias, this alias is free)
it decides inside that step. A look taken earlier may save taking the lock; it never decides
what is written. ``register_root`` alone re-points an alias in use, for a user who typed it.

Each guard below lands the other process's write between the look and the registration by
hand: two real threads do not reproduce the window (each one's path is far shorter than the
interpreter's switch interval). The two callers are guarded through their own entry points:
``test_relink_never_repoints_a_root_registered_while_it_looked`` in
``tests/api/test_recording.py``, and
``test_a_root_name_taken_while_the_import_looked_for_video_is_not_repointed`` in
``tests/storage/test_export.py``. That file also holds the same shape on another thing, an
import's target folder: ``test_an_experiment_made_while_the_import_worked_is_not_deleted``.
"""

import pytest
import yaml

from detail.storage import locations, roots, video_roots
from tests.concurrency import join_all, rendezvous


@pytest.fixture
def isolated_storage(tmp_path, monkeypatch):
    """Point storage.yaml at a throwaway location so tests never touch ~/.config."""
    config_dir = tmp_path / "config"
    monkeypatch.setattr(locations, "CONFIG_DIR", config_dir)
    monkeypatch.setattr(locations, "STORAGE_PATH", config_dir / "storage.yaml")
    return config_dir


def test_register_and_resolve(isolated_storage, tmp_path):
    root = tmp_path / "nas" / "videos"
    root.mkdir(parents=True)
    video_roots.register_video_root("lab_nas", root)
    assert video_roots.video_root("lab_nas") == root
    assert video_roots.list_video_roots() == {"lab_nas": root}
    resolved = video_roots.resolve_video_ref({"root": "lab_nas", "rel": "day3/m27.mp4"})
    assert resolved == root / "day3" / "m27.mp4"


def test_resolve_unknown_root_raises_missing(isolated_storage):
    with pytest.raises(video_roots.MissingVideoRootError) as exc:
        video_roots.resolve_video_ref({"root": "nope", "rel": "a.mp4"})
    assert "nope" in str(exc.value)


def test_resolve_rejects_a_malformed_reference(isolated_storage):
    with pytest.raises(ValueError):
        video_roots.resolve_video_ref({"root": "lab_nas"})  # no rel


def test_register_rejects_a_missing_directory(isolated_storage, tmp_path):
    with pytest.raises(NotADirectoryError):
        video_roots.register_video_root("gone", tmp_path / "does-not-exist")


def test_register_rejects_an_empty_alias(isolated_storage, tmp_path):
    with pytest.raises(ValueError):
        video_roots.register_video_root("", tmp_path)


def test_repoint_updates_the_alias(isolated_storage, tmp_path):
    first = tmp_path / "a"
    second = tmp_path / "b"
    first.mkdir()
    second.mkdir()
    video_roots.register_video_root("lab_nas", first)
    video_roots.register_video_root("lab_nas", second)  # re-point (bulk move)
    assert video_roots.video_root("lab_nas") == second


def test_resolve_or_register_auto_registers_the_folder(isolated_storage, tmp_path):
    vids = tmp_path / "data" / "day3"
    vids.mkdir(parents=True)
    video = vids / "m27.mp4"
    video.write_bytes(b"x")
    alias = video_roots.resolve_or_register_root(video)
    # a location for the video's folder now exists and resolves the file back
    assert video_roots.video_root(alias) == vids.resolve()
    assert (
        video_roots.resolve_video_ref({"root": alias, "rel": "m27.mp4"})
        == vids / "m27.mp4"
    )


def test_resolve_or_register_reuses_a_containing_root(isolated_storage, tmp_path):
    lib = tmp_path / "data"
    (lib / "day3").mkdir(parents=True)
    video = lib / "day3" / "m27.mp4"
    video.write_bytes(b"x")
    video_roots.register_video_root("lib", lib)  # a broad root already covers it
    alias = video_roots.resolve_or_register_root(video)
    assert alias == "lib"  # reused, not a second auto root
    assert set(video_roots.list_video_roots()) == {"lib"}


def test_auto_alias_dedupes_same_basename(isolated_storage, tmp_path):
    a = tmp_path / "x" / "day1"
    b = tmp_path / "y" / "day1"
    a.mkdir(parents=True)
    b.mkdir(parents=True)
    (a / "v.mp4").write_bytes(b"1")
    (b / "v.mp4").write_bytes(b"2")
    alias_a = video_roots.resolve_or_register_root(a / "v.mp4")
    alias_b = video_roots.resolve_or_register_root(b / "v.mp4")
    assert alias_a == "day1" and alias_b == "day1_2"  # distinct folders, deduped names


def test_write_preserves_other_storage_keys(isolated_storage, tmp_path):
    # storage.yaml may already hold the managed-workspace root; registering a video root
    # must not clobber it.
    isolated_storage.mkdir(parents=True, exist_ok=True)
    locations.STORAGE_PATH.write_text(
        yaml.safe_dump({"storage": {"default": {"root": "/tmp/exp"}}}), encoding="utf-8"
    )
    root = tmp_path / "vids"
    root.mkdir()
    video_roots.register_video_root("lab_nas", root)
    data = yaml.safe_load(locations.STORAGE_PATH.read_text(encoding="utf-8-sig"))
    assert data["storage"]["default"]["root"] == "/tmp/exp"
    assert data["video_roots"]["lab_nas"] == root.resolve().as_posix()


def test_concurrent_registrations_all_survive(isolated_storage, tmp_path):
    """Importing a batch runs the parts in parallel *processes*, and each registers its
    folder. A plain read-modify-write loses whichever alias landed first — and a lost
    alias means a referenced part's {root, rel} resolves to nothing, so the run gate
    refuses a video sitting right where it always was.

    Threads stand in for the workers here: same interleaving of read/merge/write, no
    subprocess machinery.
    """
    import threading

    folders = []
    for i in range(8):
        folder = tmp_path / f"rig{i}"
        folder.mkdir()
        folders.append(folder)

    barrier = threading.Barrier(len(folders))

    def register(index):
        rendezvous(barrier)  # maximise the overlap
        video_roots.register_video_root(f"rig{index}", folders[index])

    threads = [
        threading.Thread(target=register, args=(i,)) for i in range(len(folders))
    ]
    for t in threads:
        t.start()
    join_all(threads)

    registered = video_roots.list_video_roots()
    assert sorted(registered) == [f"rig{i}" for i in range(len(folders))]


def test_a_failed_write_leaves_no_temp_file(isolated_storage, tmp_path, monkeypatch):
    """The temp name is unique per writer (a shared one raced), so a crash between write
    and replace would otherwise litter the config dir with orphans."""
    from detail.storage import roots

    folder = tmp_path / "rig"
    folder.mkdir()
    # Patched on `roots`, which is where the write now lives — `video_roots` is the video-shaped
    # door onto it. Point of use, as the mocking rule says; the point moved.
    monkeypatch.setattr(
        "detail.core.records.atomic.replace",
        lambda *a: (_ for _ in ()).throw(OSError("boom")),
    )
    with pytest.raises(OSError):
        video_roots.register_video_root("rig", folder)
    assert not list(isolated_storage.glob("*.tmp"))


def test_a_folder_registered_while_it_is_being_resolved_keeps_one_alias(
    isolated_storage, tmp_path, monkeypatch
):
    """Another worker registers the folder between this one's look-up and its registration.

    ``resolve_or_register`` decided from a read outside the lock that the folder had no alias,
    then registered under it. ``_auto_alias`` suffixed the second alias rather than failing, so
    every write survived and one folder ended up as ``day1``, ``day1_2``, ``day1_3`` (the
    module docstring says what that costs).
    """
    folder = tmp_path / "day1"
    folder.mkdir()
    video = folder / "v.mp4"
    video.write_bytes(b"x")
    real = locations.read_storage
    reads = []

    def read_then_another_worker_registers():
        found = real()
        reads.append(found)
        if len(reads) == 1:
            video_roots.register_video_root("day1", folder)
        return found

    monkeypatch.setattr(locations, "read_storage", read_then_another_worker_registers)

    alias = video_roots.resolve_or_register_root(video)

    assert not reads[0].get("video_roots"), "the first read already had the folder"
    assert alias == "day1"
    assert set(video_roots.list_video_roots()) == {"day1"}


def test_the_look_under_the_lock_resolves_only_what_the_first_look_did_not_see(
    isolated_storage, tmp_path, monkeypatch
):
    """Every other registration waits while the lock is held, and gives up after a few seconds.

    Resolving each registered root costs a call to the filesystem, and the first look has
    already done that for every root it was shown. Counted, never timed: with three roots
    registered and one added by another worker in the window, the look under the lock is
    handed that one.
    """
    for name in ("a", "b", "c"):
        (tmp_path / name).mkdir()
        video_roots.register_video_root(name, tmp_path / name)
    folder = tmp_path / "day1"
    folder.mkdir()
    real_read = locations.read_storage
    real_look = roots._deepest_root_holding
    reads, shown = [], []

    def read_then_another_worker_registers():
        found = real_read()
        reads.append(found)
        if len(reads) == 1:
            video_roots.register_video_root("theirs", folder)
        return found

    def look(path, registered):
        shown.append(sorted(registered))
        return real_look(path, registered)

    monkeypatch.setattr(locations, "read_storage", read_then_another_worker_registers)
    monkeypatch.setattr(roots, "_deepest_root_holding", look)

    assert video_roots.resolve_or_register_root(folder / "v.mp4") == "theirs"
    assert shown == [["a", "b", "c"], ["theirs"]]


def test_a_root_re_pointed_since_the_first_look_is_looked_at_again(
    isolated_storage, tmp_path, monkeypatch
):
    """The first look ruled an alias out for the folder it pointed at then. Re-pointed since
    (``video-root set``), it is not the root that look saw, so it is not skipped."""
    old = tmp_path / "old"
    library = tmp_path / "library"
    (library / "day1").mkdir(parents=True)
    old.mkdir()
    video_roots.register_video_root("lab", old)
    real_read = locations.read_storage
    reads = []

    def read_then_the_root_is_re_pointed():
        found = real_read()
        reads.append(found)
        if len(reads) == 1:
            video_roots.register_video_root("lab", library)
        return found

    monkeypatch.setattr(locations, "read_storage", read_then_the_root_is_re_pointed)

    assert video_roots.resolve_or_register_root(library / "day1" / "v.mp4") == "lab"
    assert set(video_roots.list_video_roots()) == {"lab"}


def _count_writes(monkeypatch) -> list:
    """Every write of storage.yaml from here on, as the data it wrote."""
    written = []
    real = roots._write

    def write(data):
        written.append(data)
        real(data)

    monkeypatch.setattr(roots, "_write", write)
    return written


def test_a_name_that_is_free_is_registered_and_one_in_use_is_never_repointed(
    isolated_storage, tmp_path, monkeypatch
):
    """``register_video_root_if_free`` is "this name, if nothing here uses it", in one step.

    The callers that need it looked earlier and found the name free. Here another process's
    registration is already on disk while the cached reader still shows the name free (the
    reader is pinned to its first answer), which is what such a caller is standing on.
    """
    ours = tmp_path / "server" / "lab"
    theirs = tmp_path / "local" / "lab"
    ours.mkdir(parents=True)
    theirs.mkdir(parents=True)

    assert video_roots.register_video_root_if_free("lab", ours) is True
    assert video_roots.video_root("lab") == ours.resolve()
    written = _count_writes(monkeypatch)
    assert video_roots.register_video_root_if_free("lab", ours) is True  # already there
    assert not written, "a registration that changes nothing rewrote the file"

    stale = locations.read_storage()
    with monkeypatch.context() as looked_earlier:
        looked_earlier.setattr(locations, "read_storage", lambda: stale)
        roots.register_root(video_roots.VIDEO_ROOTS_KEY, "rig", theirs)
        assert "rig" not in video_roots.list_video_roots(), "the look is not stale"

        assert video_roots.register_video_root_if_free("rig", ours) is False

    assert video_roots.video_root("rig") == theirs.resolve()
    assert video_roots.video_root("lab") == ours.resolve()


def test_registering_if_free_refuses_what_registering_refuses(
    isolated_storage, tmp_path
):
    with pytest.raises(ValueError, match="non-empty"):
        video_roots.register_video_root_if_free("", tmp_path)
    with pytest.raises(NotADirectoryError, match="not an existing directory"):
        video_roots.register_video_root_if_free("gone", tmp_path / "does-not-exist")
    assert video_roots.list_video_roots() == {}


def test_a_look_up_that_registers_nothing_writes_nothing(
    isolated_storage, tmp_path, monkeypatch
):
    """The locked step writes only what its block changed: a folder found under the lock, and
    an alias registered again where it already points, leave the file alone."""
    folder = tmp_path / "day1"
    folder.mkdir()
    video_roots.register_video_root("day1", folder)
    stale = {}
    monkeypatch.setattr(locations, "read_storage", lambda: dict(stale))
    written = _count_writes(monkeypatch)

    assert video_roots.resolve_or_register_root(folder / "v.mp4") == "day1"
    video_roots.register_video_root("day1", folder)

    assert not written


def test_a_path_inside_a_registered_root_resolves_when_its_folder_is_gone(
    isolated_storage, tmp_path
):
    """A registered root answers for what is under it, present or not; only registering a new
    folder needs the folder to exist."""
    library = tmp_path / "library"
    library.mkdir()
    video_roots.register_video_root("library", library)
    assert (
        video_roots.resolve_or_register_root(library / "deleted" / "v.mp4") == "library"
    )
    with pytest.raises(NotADirectoryError, match="not an existing directory"):
        video_roots.resolve_or_register_root(tmp_path / "nowhere" / "v.mp4")
