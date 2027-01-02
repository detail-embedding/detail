"""An edit of a stored record is one step: read, change and write under the record's lock.

**The class.** Two read-modify-writes of one file that do not share a lock. Each reads the whole
record, changes its own part and writes the whole record back, so the one that lands second
erases what the first had just written. Every write is atomic, so no file is torn, nothing
raises and nothing is logged: a calibration, a region or a run's entry is simply not there.

**How it hid.** ``recording.yaml`` had a lock (``recording_lock``), and the run list used it.
Every other writer did ``data = read_recording(d); ...; write_recording(d, data)`` with no lock:
the name, the import status, regions, calibration, streams, the video parts. A lock only one of
two writers takes protects neither, so the run list was not safe either: a run that recorded its
status while a calibration was being saved lost the status. ``update_recording`` looked like
the locked door and was not one; its docstring left the lock to callers, and none took it. The
longest window was the video import, which read the record, copied the video for minutes and
then wrote back what it had read.

**The rule.** The helper takes the lock, not its caller. ``recording.yaml`` is edited through
``recording_store.update_recording``, an example set through ``example_sets.update_set``,
``analysis.yaml`` through ``analysis_runs``' setters, and ``config.yaml`` and ``job.json`` as
``tests/api/test_experiment_number.py`` and ``tests/executor/test_envelope_writers.py`` say,
and an authored run's state under the run's ``edit.lock``
(``tests/api/test_authored_run_concurrency.py``).
What an edit decides from the record (a free id, a name not taken) it decides inside. A step
made of several edits holds ``recording_lock`` around them; it is re-entrant within a thread.
What is unique **across** records no record's lock covers: a recording's name is checked and
saved under ``experiment.recording_names_lock``, inside the two functions that save one (#220).

**The guard.** :func:`unlocked_rewrites` finds every function that writes a whole record it also
reads, or calls ``update_record``, outside a ``with <lock>``. Each hit is in :data:`NOT_LOCKED`
with the reason it needs no lock, or it fails. It cannot see a record read by one function and
written by another it is passed to (``Experiment._reconcile_run``), so the behavioral tests
below do the rest: each lands a second writer between the read and the write of one edit.
"""

import ast
import os
import re
import threading
from pathlib import Path

import numpy as np
import pytest

from detail.api.experiment import Experiment
from detail.core import atomic
from detail.core.examples import ExampleFrame
from detail.core.skeleton import PRESETS
from detail.storage import analysis_runs
from detail.storage import example_sets
from detail.storage import recording as recording_store
from detail.storage import runs as runs_store
from detail.storage import spatial
from detail.storage import streams
from tests.concurrency import WAIT_TIMEOUT_S
from tests.concurrency import join_all

REPO = Path(__file__).resolve().parents[2]

# --------------------------------------------------------------------------- #
# the scan
# --------------------------------------------------------------------------- #
#: A ``with`` whose call has one of these endings holds a lock.
_LOCK = re.compile(r"(lock|_exclusive|editing)$")

#: Whole-record writers whose reader is not named by the pattern in :func:`_readers_of`.
_READERS = {
    "write_config": {"read_config"},
    "write_run": {"read_run", "list_runs"},
    "write_set": {"read_set"},
    "write_tool_run": {"read_tool_run"},
    "_write_state": {"_read_state"},
    "_write_credentials": {"_read_credentials"},
    "_write_index": {"_read_index"},
    "library.write": {"library.read"},
    "save_record": {"read_record"},
    "write_record": {"read_record"},
}

_JOB = "the run's own worker, the record's one writer until its job ends"
_STATUS = (
    "the worker while it runs; anyone else only once the job's envelope is terminal"
)
_CATALOG = "one catalog entry edited by hand; a save replaces the fields it shows"
_COORDINATOR = "written by the coordinator while it lives, by others once it is gone"

#: ``(file, function): why it needs no lock``. An entry that matches nothing fails.
NOT_LOCKED = {
    # --- recording.yaml ---------------------------------------------------------------- #
    (
        "detail/storage/recording.py",
        "create_recording",
    ): "a new record, its name checked and saved under `recording_names_lock`",
    ("detail/storage/recording.py", "write_recording"): "the writer of a new record",
    (
        "detail/storage/export.py",
        "_connect_found_video",
    ): "a bundle being unpacked, in a staging folder no other process knows",
    # --- the doorway: its callers hold the lock ------------------------------------------ #
    ("detail/storage/records.py", "update_record"): "the primitive",
    ("detail/storage/records.py", "save_record"): "the primitive",
    (
        "detail/storage/heading_definitions.py",
        "_write",
    ): "both its callers hold `_lock`",
    ("detail/storage/stream_presets.py", "_write"): "both its callers hold `_lock`",
    (
        "detail/storage/experiment_lock.py",
        "_set_released",
    ): "lock.yaml is itself the lock: written by its holder, checked by token",
    # --- run.yaml, distill.yaml ----------------------------------------------------------- #
    ("detail/executor/coordinator.py", "_mark_terminal"): _COORDINATOR,
    ("detail/executor/coordinator.py", "_end_taken_over"): _COORDINATOR,
    ("detail/executor/distill_coordinator.py", "_mark_terminal"): _COORDINATOR,
    ("detail/executor/distill_coordinator.py", "_end_taken_over"): _COORDINATOR,
    ("detail/api/experiment.py", "Experiment.retry_run"): _COORDINATOR,
    ("detail/api/experiment.py", "Experiment._fail_run_record"): _COORDINATOR,
    ("detail/api/experiment.py", "Experiment.resume_distill"): _COORDINATOR,
    ("detail/api/experiment.py", "Experiment._fail_distill_record"): _COORDINATOR,
    (
        "detail/api/experiment.py",
        "Experiment.cancel_run",
    ): "read again after the coordinator is killed",
    (
        "detail/api/experiment.py",
        "Experiment.cancel_distill",
    ): "read again after the coordinator is killed",
    (
        "detail/api/experiment.py",
        "Experiment.delete_recording",
    ): "refused while a run using the recording is active; a finished run has no writer",
    # --- one-job records -------------------------------------------------------------------- #
    ("detail/storage/datasets.py", "set_dataset_status"): _STATUS,
    ("detail/storage/export_runs.py", "set_export_status"): _STATUS,
    ("detail/storage/models.py", "set_model_status"): _STATUS,
    ("detail/storage/keypoint_runs.py", "update_detect_yaml"): _JOB,
    ("detail/storage/keypoint_runs.py", "update_track_yaml"): _JOB,
    ("detail/pipeline/export_run.py", "run"): _JOB,
    ("detail/pipeline/location_analysis.py", "LocationExportModule.runner"): _JOB,
    ("detail/pipeline/query.py", "QueryModule.runner"): _JOB,
    (
        "detail/pipeline/temporal_clustering.py",
        "TemporalClusteringModule.runner",
    ): _JOB,
    (
        "detail/api/keypoint_distill.py",
        "register_student",
    ): "the distill's coordinator, after the training that made the model ended",
    (
        "detail/api/tools.py",
        "_settle",
    ): "only once the process that owns the run is gone",
    # --- new records ------------------------------------------------------------------------- #
    (
        "detail/api/keypoints.py",
        "duplicate_example_set",
    ): "the copy it has just created",
    (
        "detail/models/distilled.py",
        "register_distilled_model",
    ): "a new model, written in a staging folder",
    # --- machine settings, not an experiment's ------------------------------------------------ #
    (
        "detail/storage/previews.py",
        "key_for_video",
    ): "a memo of this machine's preview cache: a lost entry costs one more hash of that video",
    ("detail/api/models.py", "update_model_metadata"): _CATALOG,
    ("detail/api/models.py", "set_model_preview"): _CATALOG,
    ("detail/api/skeletons.py", "update_skeleton"): _CATALOG,
    ("detail/storage/credentials.py", "set_hf_token"): "one key, set by hand",
    ("detail/storage/credentials.py", "clear_hf_token"): "one key, set by hand",
}


def _name(call: ast.Call) -> str:
    """The called name: ``b`` of ``a.b()``, kept whole for the skeleton library's bare
    ``library.read`` / ``library.write``."""
    func = call.func
    if isinstance(func, ast.Attribute):
        owner = getattr(func.value, "id", "")
        return f"library.{func.attr}" if owner == "library" else func.attr
    return getattr(func, "id", "")


def _readers_of(writer: str) -> set[str]:
    if writer in _READERS:
        return _READERS[writer]
    match = re.fullmatch(r"write_(\w+_(?:yaml|state))", writer)
    return {f"read_{match.group(1)}"} if match else set()


def _calls(node: ast.AST, locked: bool):
    """``(call, whether a lock is held there)`` for every call under ``node``."""
    if isinstance(node, (ast.With, ast.AsyncWith)):
        held = locked
        for item in node.items:
            yield from _calls(item.context_expr, locked)
            expr = item.context_expr
            held = held or (
                isinstance(expr, ast.Call) and bool(_LOCK.search(_name(expr)))
            )
        for child in node.body:
            yield from _calls(child, held)
        return
    if isinstance(node, ast.Call):
        yield node, locked
    for child in ast.iter_child_nodes(node):
        yield from _calls(child, locked)


def _functions(node: ast.AST, prefix: str = ""):
    """``(qualified name, node)`` of each function; a nested one belongs to its outer one."""
    for child in getattr(node, "body", []):
        if isinstance(child, ast.ClassDef):
            yield from _functions(child, f"{prefix}{child.name}.")
        elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield prefix + child.name, child


def unlocked_rewrites(source: str) -> dict[str, list[int]]:
    """``{function: lines}`` that write back a whole record with no lock held.

    A hit is a write of a whole ``recording.yaml`` (locked or not: an edit goes through
    ``update_recording``, which also reads the file and not a cached parse), an
    ``update_record`` outside a lock, or a whole-record write outside a lock in a function
    that also reads that kind of record.
    """
    found: dict[str, list[int]] = {}
    for function, node in _functions(ast.parse(source)):
        calls = [(call, _name(call), held) for call, held in _calls(node, False)]
        names = {name for _call, name, _held in calls}
        for call, name, held in calls:
            literals = {a.value for a in call.args if isinstance(a, ast.Constant)}
            whole_recording = name == "write_recording" or (
                name in ("save_record", "write_record")
                and "recording_record" in literals
            )
            unlocked = not held and (
                name == "update_record" or bool(_readers_of(name) & names)
            )
            if whole_recording or unlocked:
                found.setdefault(function, []).append(call.lineno)
    return found


def _package_hits() -> dict[tuple[str, str], list[int]]:
    hits = {}
    for path in sorted((REPO / "detail").rglob("*.py")):
        rel = path.relative_to(REPO).as_posix()
        for function, lines in unlocked_rewrites(
            path.read_text(encoding="utf-8-sig")
        ).items():
            hits[(rel, function)] = lines
    return hits


def test_no_record_is_rewritten_outside_its_lock():
    hits = _package_hits()
    new = {key: lines for key, lines in hits.items() if key not in NOT_LOCKED}
    assert not new, (
        f"these write back a whole record they read, with no lock held: {new}. Another "
        "process's write in between is lost with no error. Edit recording.yaml through "
        "recording_store.update_recording, an example set through example_sets.update_set, "
        "and any other record inside its lock; or add an entry to NOT_LOCKED saying why no "
        "second process can write it."
    )


def test_every_exemption_still_names_a_rewrite():
    stale = sorted(set(NOT_LOCKED) - set(_package_hits()))
    assert not stale, f"NOT_LOCKED entries that match nothing, delete them: {stale}"


@pytest.mark.parametrize(
    "body",
    [
        # the shape every spatial, stream and name edit had
        "data = store.read_recording(d)\n    data['name'] = n\n    store.write_recording(d, data)",
        # one level deeper, imported by name, and the write split from the read
        "data = read_recording(d)\n    if n in data:\n        write_recording(d, data)",
        # the read under the lock and the write after it
        "with recording_lock(d):\n        data = read_recording(d)\n    write_recording(d, data)",
        # past the wrapper, through the doorway
        "records.save_record(d / 'recording.yaml', 'recording_record', n)",
        "records.update_record(d, 'model_record', n)",
        # another record's pair
        "s = example_store.read_set(d, n)\n    s.frames.clear()\n    example_store.write_set(d, s)",
        "r = analysis_store.read_analysis_yaml(d)\n    analysis_store.write_analysis_yaml(d, r)",
        "for r in runs_store.list_runs(d):\n        runs_store.write_run(d, n, r)",
        "r = library.read(n)\n    library.write(r)",
        # a `with` that is not a lock
        "with progress(d):\n        records.update_record(d, 'model_record', n)",
    ],
)
def test_the_scan_would_catch_an_unlocked_rewrite(body):
    assert "f" in unlocked_rewrites(f"def f(d, n):\n    {body}\n"), body


@pytest.mark.parametrize(
    "body",
    [
        "store.update_recording(d, lambda data: data.update(name=n))",
        "with atomic.file_lock(p):\n        records.update_record(d, 'model_record', n)",
        "with runs_lock(d):\n        write_run(d, n, read_run(d, n))",
        "return store.read_recording(d)['name']",
        "write_analysis_yaml(d, {'id': n})",
    ],
)
def test_the_scan_passes_a_locked_edit_a_read_and_a_new_record(body):
    assert not unlocked_rewrites(f"def f(d, n):\n    {body}\n"), body


# --------------------------------------------------------------------------- #
# a second writer, between the read and the write
# --------------------------------------------------------------------------- #
def _with_a_writer_in_between(monkeypatch, filename: str, edit, other) -> None:
    """Run ``edit``; just before its first write of ``filename`` lands, start ``other`` in a
    second thread and let it get as far as it can: to its end, or to waiting for the lock.

    No timing is involved. An edit that holds the lock finds ``other`` parked on it, and one
    that does not finds ``other`` already finished, its write about to be overwritten. A
    thread stands in for a process: each ``file_lock`` opens the lock file itself, so the
    kernel serializes two threads as it does two processes.
    """
    me = threading.get_ident()
    settled = threading.Event()
    others: list[threading.Thread] = []
    failures: list[BaseException] = []
    replace, acquire = atomic.replace, atomic._acquire_lock

    def acquiring(fd):
        if threading.get_ident() == me:
            return acquire(fd)
        if not atomic._try_lock(fd):
            settled.set()  # parked: the edit under way holds it
            acquire(fd)

    def run_other():
        try:
            other()
        except BaseException as exc:  # noqa: BLE001 - reported by the test
            failures.append(exc)
        finally:
            settled.set()

    def replacing(src, dst):
        if threading.get_ident() == me and not others and Path(dst).name == filename:
            others.append(threading.Thread(target=run_other))
            others[0].start()
            assert settled.wait(WAIT_TIMEOUT_S), "the second writer never settled"
        return replace(src, dst)

    monkeypatch.setattr(atomic, "_acquire_lock", acquiring)
    monkeypatch.setattr(atomic, "replace", replacing)
    edit()
    assert others, f"the edit never wrote {filename}"
    join_all(others)
    assert not failures, failures


SQUARE = [(0, [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9)])]
STREAM = {
    "name": "levers",
    "type": "events",
    "shape": "event",
    "clock": "seconds",
    "alignment": {"active": "offset", "offset_ns": 0},
}


@pytest.fixture
def recording(tmp_path):
    """A recording holding one of everything the edits below change."""
    experiment = Experiment.create("p", tmp_path)
    made = experiment.create_recording("recording_000")
    made.define_arena("box", SQUARE)
    made.define_roi("nest", SQUARE)
    spatial.write_calibration_scalar(made.dir, 2.0, (640, 480))
    streams.append_stream_to_recording_yaml(made.dir, dict(STREAM))
    made._reserve_run("detection_runs", "det", _run)

    def add_parts(data):
        data["video"] = {"storage": "default", "fps_actual": 10.0, "files": []}
        for index in range(2):
            rel = f"video/timestamps/generated/part_{index + 1:03d}.csv"
            recording_store.write_timestamps_csv(
                made.dir / rel, np.arange(3, dtype=np.int64) * 100_000_000
            )
            data["video"]["files"].append(
                {
                    "index": index,
                    "id": f"part_{index + 1:03d}",
                    "file": f"video/part_{index + 1:03d}.mp4",
                    "timestamps": {
                        "generated": rel,
                        "user": None,
                        "active": "generated",
                    },
                }
            )

    recording_store.update_recording(made.dir, add_parts)
    return made


def _run(run_id: str) -> dict:
    return {"id": run_id, "status": "running"}


def _names(data: dict, key: str) -> list[str]:
    return [entry["name"] for entry in data.get(key, [])]


#: ``name: (the edit, whether it is in the record afterwards)``.
EDITS = {
    "rename": (
        lambda r: recording_store.set_name(r.dir, "renamed"),
        lambda d: d["name"] == "renamed",
    ),
    "import status": (
        lambda r: recording_store.set_import_status(r.dir, "failed", reason="no disk"),
        lambda d: d["import_status"] == "failed",
    ),
    "calibration": (
        lambda r: spatial.write_calibration_scalar(r.dir, 7.5, (640, 480)),
        lambda d: d["calibration"]["pixels_per_mm"] == 7.5,
    ),
    "calibration removed": (
        lambda r: spatial.delete_calibration(r.dir),
        lambda d: "calibration" not in d,
    ),
    "field of view": (
        lambda r: r.define_arena("second", SQUARE),
        lambda d: _names(d, "arenas") == ["box", "second"],
    ),
    "field of view removed": (lambda r: r.clear_arenas(), lambda d: d["arenas"] == []),
    "region": (
        lambda r: r.define_roi("door", SQUARE),
        lambda d: _names(d, "rois") == ["nest", "door"],
    ),
    "region removed": (lambda r: r.delete_roi("roi_001"), lambda d: d["rois"] == []),
    "every region": (
        lambda r: r.set_rois([{"name": "a", "keyframes": SQUARE}]),
        lambda d: _names(d, "rois") == ["a"],
    ),
    "regions copied in": (
        lambda r: spatial.import_spatial(
            r.dir, [{"kind": "roi", "name": "nest", "keyframes": SQUARE}]
        ),
        lambda d: _names(d, "rois") == ["nest", "nest (2)"],
    ),
    "stream": (
        lambda r: streams.append_stream_to_recording_yaml(
            r.dir, {**STREAM, "name": "licks"}
        ),
        lambda d: _names(d, "streams") == ["levers", "licks"],
    ),
    "stream removed": (
        lambda r: streams.delete_stream(r.dir, "levers"),
        lambda d: d["streams"] == [],
    ),
    "stream offset": (
        lambda r: streams.set_stream_offset(r.dir, "levers", 5),
        lambda d: d["streams"][0]["alignment"]["offset_ns"] == 5,
    ),
    "video parts reordered": (
        lambda r: recording_store.reorder_video_parts(r.dir, [1, 0]),
        lambda d: [f["id"] for f in d["video"]["files"]] == ["part_002", "part_001"],
    ),
    "run removed": (
        lambda r: recording_store.remove_run_entry(r.dir, "detection_runs", "det_01"),
        lambda d: "det_01" not in [e["id"] for e in d["detection_runs"]],
    ),
    "run status": (
        lambda r: r._set_run_status("detection_runs", "det_01", "complete"),
        lambda d: d["detection_runs"][0]["status"] == "complete",
    ),
    "run recorded": (
        lambda r: r._reserve_run("detection_runs", "det", _run),
        lambda d: len(d["detection_runs"]) == 3,
    ),
}


@pytest.mark.parametrize("name", EDITS)
def test_an_edit_and_a_run_recorded_during_it_both_survive(
    recording, monkeypatch, name
):
    edit, landed = EDITS[name]
    reserved = []
    _with_a_writer_in_between(
        monkeypatch,
        "recording.yaml",
        lambda: edit(recording),
        lambda: reserved.append(recording._reserve_run("detection_runs", "det", _run)),
    )
    data = recording_store.read_recording(recording.dir)
    assert landed(data), f"the {name} edit was lost"
    ids = [entry["id"] for entry in data["detection_runs"]]
    assert reserved[0] in ids, f"the run recorded during the {name} edit was lost"
    assert len(ids) == len(set(ids)), f"one run id was given twice: {ids}"


#: Every door that gives a recording a name, each asking for ``boxA``.
NAMING_DOORS = {
    "import": lambda e, rid: e.add_recording("boxA"),
    "typed": lambda e, rid: e.add_recording("boxA", refuse_taken=True),
    "chosen id": lambda e, rid: e.create_recording("boxA"),
    "rename": lambda e, rid: e.get_recording(rid).set_name("boxA"),
}


@pytest.mark.parametrize("second", ["import", "typed", "rename"])
@pytest.mark.parametrize("first", NAMING_DOORS)
def test_two_recordings_named_at_once_do_not_share_the_name(
    tmp_path, monkeypatch, first, second
):
    """A name is unique across recordings, and each recording is a file of its own, so no
    record's lock covers it. Checked before the save, two programs naming a recording at
    once both found the name free (#220)."""
    experiment = Experiment.create("p", tmp_path)
    for name in ("one", "two"):
        experiment.add_recording(name)
    refused = []

    def other():
        try:
            NAMING_DOORS[second](experiment, "recording_001")
        except ValueError as exc:
            refused.append(str(exc))

    _with_a_writer_in_between(
        monkeypatch,
        "recording.yaml",
        lambda: NAMING_DOORS[first](experiment, "recording_000"),
        other,
    )
    names = sorted(experiment.recording_names().values())
    assert names.count("boxA") == 1, names
    if second == "import":
        assert "boxA_2" in names and not refused
    else:
        assert len(refused) == 1 and "already named 'boxA'" in refused[0]


TRIANGLE = [(0, [(0.2, 0.2), (0.4, 0.2), (0.4, 0.4)])]


@pytest.mark.parametrize(
    "kind, first, second",
    [
        ("arena", SQUARE, TRIANGLE),
        ("roi", SQUARE, TRIANGLE),
        ("point", [(0, [(0.1, 0.1)])], [(0, [(0.9, 0.9)])]),
    ],
)
def test_two_shapes_drawn_at_once_keep_their_own_ids_and_outlines(
    recording, monkeypatch, kind, first, second
):
    """An arena's id is the lowest free one and names its folder: picked outside the hold
    that uses it, the second arena's outline was written over the first's. A region or a
    point claims a number of its own, and lost its entry."""
    draw = getattr(recording, f"define_{kind}")
    read = getattr(recording, f"{kind}_keyframes")
    drawn = {}

    def draw_and_keep(name, keyframes):
        drawn[name] = draw(name, keyframes)

    _with_a_writer_in_between(
        monkeypatch,
        "recording.yaml",
        lambda: draw_and_keep("first", first),
        lambda: draw_and_keep("second", second),
    )
    assert drawn["first"] != drawn["second"]
    assert read(drawn["first"]) == first
    assert read(drawn["second"]) == second


def test_a_part_changed_while_the_parts_are_reordered_is_kept(recording, monkeypatch):
    """The reorder rewrites the timestamp maps first; a relink lands during that."""
    part = recording_store.video_files(recording_store.read_recording(recording.dir))[0]
    _with_a_writer_in_between(
        monkeypatch,
        "part_002.csv",
        lambda: recording_store.reorder_video_parts(recording.dir, [1, 0]),
        lambda: recording._update_part(part, fingerprint={"size": 7}),
    )
    files = recording_store.read_recording(recording.dir)["video"]["files"]
    assert [f["id"] for f in files] == ["part_002", "part_001"]
    assert files[1]["fingerprint"] == {"size": 7}


def test_a_region_drawn_during_save_all_does_not_break_it(recording, monkeypatch):
    """Save all deletes the old set and writes the new one. A region that took one of its
    names in the middle made the rest fail, with the old set already gone."""
    refused = []

    def draw():
        try:
            recording.define_roi("b", SQUARE)
        except ValueError as exc:
            refused.append(str(exc))

    wanted = [{"name": name, "keyframes": SQUARE} for name in ("a", "b")]
    _with_a_writer_in_between(
        monkeypatch, "keyframes.csv", lambda: recording.set_rois(wanted), draw
    )
    data = recording_store.read_recording(recording.dir)
    assert _names(data, "rois") == ["a", "b"]
    assert refused == ["roi name 'b' already exists in recording"]


def test_a_mark_and_a_frame_added_during_it_both_survive(tmp_path, monkeypatch):
    """The labeling screen saves a click while sampled frames are added to the set."""
    experiment = Experiment.create("p", tmp_path)
    _label, skeleton = next(iter(PRESETS.values()))
    made = example_sets.create_set(experiment.dir, "marks", skeleton)

    def add_frame(frame_idx):
        frame = ExampleFrame(
            recording_id="recording_000",
            part_id="part_001",
            frame_idx=frame_idx,
            t_ns=0,
            tracking_run_id="track_01",
            track_id=0,
            bbox=[0.1, 0.1, 0.5, 0.5],
            image=f"frames/{frame_idx}.png",
        )
        example_sets.update_set(
            experiment.dir, made.id, lambda held: held.frames.append(frame)
        )

    add_frame(1)
    point = skeleton.names[0]
    mark = {"target": point, "kind": "point", "x": 0.5, "y": 0.5, "visible": True}
    _with_a_writer_in_between(
        monkeypatch,
        "examples.yaml",
        lambda: experiment.set_example_marks(made.id, 0, [mark]),
        lambda: add_frame(2),
    )
    held = example_sets.read_set(experiment.dir, made.id)
    assert [f.frame_idx for f in held.frames] == [1, 2]
    assert [m.target for m in held.frames[0].marks] == [point]


def test_a_stale_mark_and_a_finish_during_it_both_survive(tmp_path, monkeypatch):
    """An edit in the app marks a run's results stale while a command finishes the run."""
    analysis_runs.write_analysis_yaml(tmp_path, {"id": "an_01", "status": "open"})
    _with_a_writer_in_between(
        monkeypatch,
        "analysis.yaml",
        lambda: analysis_runs.set_artifact_stale(tmp_path, True),
        lambda: analysis_runs.set_analysis_status(tmp_path, "complete"),
    )
    record = analysis_runs.read_analysis_yaml(tmp_path)
    assert record["status"] == "complete" and record["artifact_stale"] is True


def test_a_cancel_keeps_what_the_coordinator_wrote_before_it_was_killed(
    tmp_path, monkeypatch
):
    """``cancel_run`` writes the whole ``run.yaml``: it reads it once the other writer is gone."""
    experiment = Experiment.create("p", tmp_path)
    for recording_id in ("recording_000", "recording_001"):
        experiment.create_recording(recording_id)
    record = {
        "id": "run_001",
        "module_id": "detection",
        "recording_ids": ["recording_000", "recording_001"],
        "config": {},
        "per_recording": {"recording_000": {"run_id": "det_01", "status": "running"}},
        "status": "running",
        "created_at": "",
    }
    runs_store.write_run(experiment.dir, "run_001", record)

    def last_words(_run_dir, _pid):
        done = {"run_id": "det_01", "status": "complete"}
        runs_store.write_run(
            experiment.dir,
            "run_001",
            {**record, "per_recording": {"recording_000": done}},
        )

    monkeypatch.setattr("detail.api.experiment.kill_coordinator", last_words)
    experiment.cancel_run("run_001")
    after = runs_store.read_run(experiment.dir, "run_001")
    assert after["per_recording"]["recording_000"]["status"] == "complete"
    assert after["status"] == "cancelled"


# --------------------------------------------------------------------------- #
# the lock
# --------------------------------------------------------------------------- #
def test_an_edit_inside_a_held_lock_goes_ahead(recording):
    """In a thread of its own, so a lock that waits for itself fails here and does not hang."""

    def nested():
        with recording_store.recording_lock(recording.dir):
            with recording_store.recording_lock(recording.dir):
                recording_store.set_name(recording.dir, "inside")
            recording_store.set_import_status(recording.dir, "ready")

    thread = threading.Thread(target=nested, daemon=True)
    thread.start()
    join_all([thread])
    assert recording_store.read_recording(recording.dir)["name"] == "inside"


def test_the_inner_exit_does_not_release_the_outer_hold(recording):
    """Still held after a nested edit, and after one that raised; free once the outer ends."""
    lock = recording.dir / "recording.yaml.lock"

    def free() -> bool:
        fd = os.open(lock, os.O_RDWR | os.O_CREAT)
        try:
            taken = atomic._try_lock(fd)
            if taken:
                atomic._release_lock(fd)
            return taken
        finally:
            os.close(fd)

    with recording_store.recording_lock(recording.dir):
        recording_store.set_name(recording.dir, "inside")
        assert not free()
        with pytest.raises(ValueError, match="unknown stream"):
            streams.set_stream_offset(recording.dir, "none such", 1)
        assert not free()
    assert free()


def test_a_read_under_the_lock_is_the_file_and_not_a_cached_parse(recording):
    """Two writes in one tick of the file system's clock leave one mtime, which is all the
    cache compares. Another process's write must be seen by the edit that follows it."""
    path = recording.dir / "recording.yaml"
    before = recording_store.read_recording(recording.dir)
    stamp = path.stat().st_mtime_ns
    text = path.read_text(encoding="utf-8-sig")
    path.write_text(
        text.replace(f"name: {before['name']}", "name: other"), encoding="utf-8"
    )
    os.utime(path, ns=(stamp, stamp))
    assert recording_store.read_recording(recording.dir)["name"] == before["name"]
    with recording_store.recording_lock(recording.dir):
        assert recording_store.read_recording(recording.dir)["name"] == "other"


def test_an_edit_of_a_missing_recording_says_so_and_makes_nothing(tmp_path):
    gone = tmp_path / "recording_009"
    with pytest.raises(FileNotFoundError, match="no recording.yaml in"):
        recording_store.set_name(gone, "x")
    assert not gone.exists()
