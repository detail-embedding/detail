"""One probe per kind of file Detail writes (``DESIGN_PLAN.md`` section 28).

A probe names the files of one kind inside a placed sample set and reads each of them
fully, through the function Detail itself reads that file with. Where Detail reads a file
inline (``yaml.safe_load(atomic.read_text(path))``, as it does a ``track.yaml``), the probe
reads it the same way. Where Detail has no reader at all, because the file is for another
program (an export's CSV, figure, HDF5 or video), the probe reads it with that format's
own library, so a file that cannot be opened still fails.

A probe's pattern names a **unit**: one file, or one folder that is read as a whole (a
zarr store, a prompt test with its pictures). A file of a set belongs to the unit whose
path it is or is under. :func:`cover` maps every file of a set to the probes that claim
it; the rule the tests hold is *exactly one probe per file*, so a new kind of file fails
until it has a probe, and two probes never disagree about whose file one is.

Patterns are written from the placed set's root, with ``{name}`` for one path part,
``*`` for part of a name and ``**`` for any number of folders. The kind names are the ones
the table of formats uses.

**Kinds with no probe.** A set cannot hold everything Detail writes: Qt's own settings
live in the operating system's store, real model weights are gigabytes and belong to
their publishers, and the files a person hands in (a video, a stream file, a checkpoint)
are theirs, not a format of Detail's. A sample set holds the copies Detail made of the
last kind (``stream_raw``, ``video_part``), which are read back as bytes or frames.

**The machine folders.** Some readers find their files through Detail's machine folders
(the config folder, the model cache, the preview cache, the workspace). A caller points
those at the placed set's ``machine/`` and ``workspace/`` before reading; this module
only reads.
"""

from __future__ import annotations

import csv
import json
import re
import tarfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from detail.core import atomic

EXPERIMENT = "workspace/samples"
RECORDING = EXPERIMENT + "/recordings/{recording}"
ANALYSIS = EXPERIMENT + "/analysis/{run}"
TOOL_RUN = "workspace/tools/{tool}/{run}"
PREVIEWS = "machine/previews"
CODE_COPIES = "machine/config/code/{computer}"
QUEUE = "machine/config/queue/{computer}"
EXPORT = "exports/{folder}"


@dataclass(frozen=True)
class Probe:
    """One kind of file: where its units are, and how one is read."""

    kind: str
    patterns: tuple[str, ...]
    read: Callable[[Path, Path], None]  # (unit path, placed root)


def _pattern_regex(pattern: str) -> re.Pattern:
    """A pattern as a regular expression matching a unit's path from the set's root."""
    out = []
    for token in re.split(r"(\*\*/|\*\*|\*|\{[a-z_]+\})", pattern):
        if token == "**/":
            out.append(r"(?:[^/]+/)*")
        elif token == "**":
            out.append(r".*")
        elif token == "*":
            out.append(r"[^/]*")
        elif token.startswith("{") and token.endswith("}"):
            out.append(r"[^/]+")
        else:
            out.append(re.escape(token))
    return re.compile("".join(out))


# --------------------------------------------------------------------------- #
# Reading by format
# --------------------------------------------------------------------------- #
def _yaml(path: Path) -> dict:
    data = yaml.safe_load(atomic.read_text(path))
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not hold a mapping")
    return data


def _json(path: Path):
    return json.loads(atomic.read_text(path))


def _csv(path: Path) -> list[list[str]]:
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.reader(handle))


def _nonempty(path: Path) -> bytes:
    data = path.read_bytes()
    if not data:
        raise ValueError(f"{path} is empty")
    return data


def _image(path: Path) -> None:
    picture = cv2.imdecode(np.frombuffer(_nonempty(path), np.uint8), cv2.IMREAD_COLOR)
    if picture is None:
        raise ValueError(f"{path} is not a picture cv2 can decode")


def _video(path: Path) -> None:
    capture = cv2.VideoCapture(str(path))
    try:
        frames = 0
        while capture.read()[0]:
            frames += 1
    finally:
        capture.release()
    if frames == 0:
        raise ValueError(f"{path} holds no frame cv2 can decode")


def _numpy(path: Path) -> None:
    loaded = np.load(path, allow_pickle=False)
    if isinstance(loaded, np.ndarray):
        return
    with loaded:
        for name in loaded.files:
            loaded[name]


def _hdf5(path: Path) -> None:
    import h5py

    with h5py.File(path, "r") as handle:
        handle.visititems(lambda name, item: None)


def _by_format(path: Path) -> None:
    """Read a file Detail has no reader for, with its format's own library."""
    suffix = path.suffix.lower()
    if suffix in (".yaml", ".yml"):
        _yaml(path)
    elif suffix == ".json":
        _json(path)
    elif suffix == ".csv":
        _csv(path)
    elif suffix in (".png", ".jpg", ".jpeg"):
        _image(path)
    elif suffix == ".mp4":
        _video(path)
    elif suffix in (".npy", ".npz"):
        _numpy(path)
    elif suffix in (".h5", ".nwb"):
        _hdf5(path)
    elif suffix == ".pdf":
        if not _nonempty(path).startswith(b"%PDF"):
            raise ValueError(f"{path} is not a PDF")
    elif suffix in (".svg", ".md", ".tex", ".txt"):
        _nonempty(path).decode("utf-8")
    else:
        raise ValueError(f"{path}: no reader for a {suffix or 'suffix-less'} file")


def _each_file(unit: Path, read: Callable[[Path], None]) -> None:
    for path in sorted(p for p in unit.rglob("*") if p.is_file()):
        read(path)


# --------------------------------------------------------------------------- #
# Reading through Detail's readers
# --------------------------------------------------------------------------- #
def _experiment(root: Path) -> Path:
    return root / EXPERIMENT


def _read_config(unit: Path, root: Path) -> None:
    from detail.storage import experiment as experiment_store

    experiment_store.read_config(unit.parent)


def _read_metadata(unit: Path, root: Path) -> None:
    from detail.storage import metadata

    metadata.read_metadata(unit.parent)


def _read_stream_presets(unit: Path, root: Path) -> None:
    from detail.storage import stream_presets

    stream_presets.list_presets(unit.parent)


def _read_headings(unit: Path, root: Path) -> None:
    from detail.storage import heading_definitions

    heading_definitions.list_definitions(unit.parent)


def _read_notes(unit: Path, root: Path) -> None:
    from detail.storage import notes

    if not notes.read_notes(unit.parent):
        raise ValueError(f"{unit} reads as no note")


def _read_marker(unit: Path, root: Path) -> None:
    data = unit.read_bytes()
    if unit.name == "coordinator.pid":
        int(data.decode("utf-8").strip())


def _read_experiment_lock(unit: Path, root: Path) -> None:
    from detail.storage import experiment_lock

    if experiment_lock._read_lock_file(unit) is None:
        raise ValueError(f"{unit} reads as no lock")


def _read_experiment_lock_holder(unit: Path, root: Path) -> None:
    from detail.storage import experiment_lock

    # The reader takes a file it cannot read as no holder, so the probe asks for what a
    # holder file is read for: the process it names.
    int(experiment_lock._read_holder_file(unit)["pid"])


def _read_code_in_use(unit: Path, root: Path) -> None:
    from detail.storage import code_copies

    # What an in-use file is read for: the copy it keeps.
    if not code_copies._read_in_use(unit)["key"]:
        raise ValueError(f"{unit} names no copy")


def _read_copy_build(unit: Path, root: Path) -> None:
    from detail.core import buildinfo

    if not buildinfo.build_of_copy(unit.parents[2]).fingerprint:
        raise ValueError(f"{unit} holds no fingerprint")


def _read_queue_file(unit: Path, root: Path) -> None:
    from detail.storage import queue_store

    # What every reader of the queue takes from it first: the entries, in queue order.
    if not isinstance(queue_store._read_queue_file(unit)["entries"], list):
        raise ValueError(f"{unit} lists no entries")


def _read_queue_request(unit: Path, root: Path) -> None:
    from detail.storage import queue_store

    # What the scheduler needs of any request: what is asked, and the id it answers.
    request = queue_store.read_request(unit)
    if not request["id"] or not request["kind"]:
        raise ValueError(f"{unit} names no request")


def _read_queue_id(unit: Path, root: Path) -> None:
    from detail.storage import queue_store

    if queue_store._read_queue_id(unit) is None:
        raise ValueError(f"{unit} holds no id")


def _read_queue_env(unit: Path, root: Path) -> None:
    from detail.storage import queue_store

    if queue_store._read_env_file(unit) is None:
        raise ValueError(f"{unit} holds no variables")


def _read_run_libraries(unit: Path, root: Path) -> None:
    from detail.storage import run_facts

    # What a worker reads it for: the python and the libraries its run started with.
    record = run_facts.read_libraries(unit)
    if not record["python"] or not record["libraries"]:
        raise ValueError(f"{unit} names no python or no library")


def _read_example_set(unit: Path, root: Path) -> None:
    from detail.storage import example_sets

    example_sets.read_set(_experiment(root), unit.parent.name)


def _read_example_frame(unit: Path, root: Path) -> None:
    from detail.storage import example_sets

    set_id = unit.parent.parent.name
    example_sets.load_image(_experiment(root), set_id, f"frames/{unit.name}")


def _read_recording(unit: Path, root: Path) -> None:
    from detail.storage import recording as recording_store

    recording_store.read_recording(unit.parent)


def _read_video(unit: Path, root: Path) -> None:
    _video(unit)


def _read_timestamps(unit: Path, root: Path) -> None:
    from detail.storage import recording as recording_store

    recording_dir = unit.parents[3]
    data = recording_store.read_recording(recording_dir)
    stems = [
        recording_store.part_stem(entry) for entry in recording_store.video_files(data)
    ]
    recording_store.load_active_timestamps(recording_dir, data, stems.index(unit.stem))


def _read_stream_raw(unit: Path, root: Path) -> None:
    _nonempty(unit)


def _read_stream(unit: Path, root: Path) -> None:
    from detail.storage import streams

    streams.read_canonical(unit.parents[3], unit.parents[1].name)


def _read_keyframes(unit: Path, root: Path) -> None:
    from detail.storage import spatial

    recording_dir = unit.parents[2]
    kind = unit.parents[1].name.rstrip("s")
    def_id = unit.parent.name
    for entry in spatial.list_defs(recording_dir, kind):
        if entry["id"] == def_id:
            spatial.read_keyframes(recording_dir, kind, def_id, entry["n_vertices"])
            return
    raise ValueError(f"{unit}: recording.yaml lists no {kind} {def_id!r}")


def _read_envelope(unit: Path, root: Path) -> None:
    from detail.executor import rundir

    rundir.read_envelope(unit.parent)
    rundir.read_status(unit.parent)


def _read_machine(unit: Path, root: Path) -> None:
    from detail.storage import run_facts

    if run_facts.read_machine(unit.parent) is None:
        raise ValueError(f"{unit} reads as no machine record")


def _read_resources(unit: Path, root: Path) -> None:
    from detail.storage import run_facts

    if run_facts.read_resources(unit.parent) is None:
        raise ValueError(f"{unit} reads as no resources record")


def _read_activity(unit: Path, root: Path) -> None:
    from detail.storage import activity

    activity.read(unit.parent)


def _read_detection_part(unit: Path, root: Path) -> None:
    from detail.storage.zarr_io import DetectionPartReader

    DetectionPartReader(unit).read()


def _part_zarr(format: str):
    """A probe that reads a part store of ``format`` whole, through the part reader."""

    def probe(unit: Path, root: Path) -> None:
        from detail.storage.zarr_io import PartZarrReader

        PartZarrReader(unit, format).read()

    return probe


def _record(format: str):
    """A probe that reads a record of ``format`` through the record doorway, for a record
    Detail reads there without a typed reader of its own."""

    def probe(unit: Path, root: Path) -> None:
        from detail.storage import records

        records.read_record(unit, format)

    return probe


def _read_prompt_test(unit: Path, root: Path) -> None:
    _json(unit / "test.json")
    _each_file(unit / "frames", _image)


def _read_render_preview(unit: Path, root: Path) -> None:
    _json(unit / "preview.json")
    _each_file(unit / "frames", _image)


def _read_keypoint_detect_record(unit: Path, root: Path) -> None:
    from detail.storage import keypoint_runs

    keypoint_runs.read_detect_yaml(unit.parent)


def _read_keypoint_detect_part(unit: Path, root: Path) -> None:
    from detail.storage.keypoint_zarr import KeypointDetectPartReader

    KeypointDetectPartReader(unit).read()


def _read_keypoint_track_record(unit: Path, root: Path) -> None:
    from detail.storage import keypoint_runs

    keypoint_runs.read_track_yaml(unit.parent)


def _read_keypoint_assignment(unit: Path, root: Path) -> None:
    from detail.storage.keypoint_zarr import KeypointAssignmentPartReader

    KeypointAssignmentPartReader(unit).read()


def _read_keypoint_track_part(unit: Path, root: Path) -> None:
    from detail.storage.keypoint_zarr import KeypointTrackPartReader

    KeypointTrackPartReader(unit).read()


def _read_processing_run(unit: Path, root: Path) -> None:
    from detail.storage import runs

    runs.read_run(_experiment(root), unit.parent.name)


def _read_run_progress(unit: Path, root: Path) -> None:
    from detail.storage import distill_runs
    from detail.storage import runs

    store = distill_runs if unit.parents[1].name == "distill" else runs
    if store.read_progress(_experiment(root), unit.parent.name) is None:
        raise ValueError(f"{unit} reads as no progress")


def _read_analysis(unit: Path, root: Path) -> None:
    from detail.storage import analysis_runs

    analysis_runs.read_analysis_yaml(unit.parent)


def _read_location_manifest(unit: Path, root: Path) -> None:
    from detail.storage import location_export

    if location_export.read_location_manifest(unit.parent) is None:
        raise ValueError(f"{unit} reads as no manifest")


def _read_location_table(unit: Path, root: Path) -> None:
    from detail.storage import location_export

    location_export.read_location_csv(unit)


def _read_behavior_output(unit: Path, root: Path) -> None:
    from detail.storage import behavior_output

    behavior_output.read_behavior_output(unit.parent)


def _read_instance_features(unit: Path, root: Path) -> None:
    from detail.storage import behavior_output

    if behavior_output.read_instance_features(unit.parent) is None:
        raise ValueError(f"{unit} reads as no features")


def _read_audit(unit: Path, root: Path) -> None:
    from detail.storage import behavior_audit

    behavior_audit.read_audit(unit.parent)


def _read_audit_bins(unit: Path, root: Path) -> None:
    from detail.storage import behavior_audit

    behavior_audit.read_bins(unit.parent)


def _read_clip_review(unit: Path, root: Path) -> None:
    from detail.storage import clip_review

    clip_review.read_review(unit.parent)


def _read_frame_view(unit: Path, root: Path) -> None:
    from detail.storage import frame_view

    run_dir = unit.parents[1]
    recording_id, _, subject = unit.stem.rpartition("__")
    if frame_view.is_pending(run_dir):
        # A run left after an edit, before its views were brought current. The reader's
        # answer for that state is a refusal, and anything else is the break.
        try:
            frame_view.read_frame_view(run_dir, recording_id, int(subject))
        except frame_view.FrameViewsPendingError:
            return
        raise ValueError(f"{unit}: a pending frame view was read as current")
    frame_view.read_frame_view(run_dir, recording_id, int(subject))


def _read_query_state(unit: Path, root: Path) -> None:
    from detail.storage import query_runs

    query_runs.read_query_state(unit.parent)


def _read_query_background(unit: Path, root: Path) -> None:
    from detail.storage import query_runs

    if query_runs.read_background(unit.parent) is None:
        raise ValueError(f"{unit} reads as no background")


def _read_query_shard(unit: Path, root: Path) -> None:
    from detail import query_methods
    from detail.core.registries import QUERY_METHODS
    from detail.storage import query_runs

    query_methods.import_query_methods()
    state = query_runs.read_query_state(unit.parents[2])
    QUERY_METHODS[state.method]().load(unit)


def _read_temporal_state(unit: Path, root: Path) -> None:
    from detail.storage import temporal_runs

    temporal_runs.read_temporal_state(unit.parent)


def _read_temporal_fit(unit: Path, root: Path) -> None:
    from detail import cluster_methods
    from detail.core.registries import TEMPORAL_CLUSTER_METHODS
    from detail.storage import temporal_runs

    cluster_methods.import_temporal_cluster_methods()
    state = temporal_runs.read_temporal_state(unit.parents[1])
    TEMPORAL_CLUSTER_METHODS[state.method]().load(unit)


def _read_node_cache(unit: Path, root: Path) -> None:
    from detail.storage import node_cache

    node_cache.read_node_cache(unit.parent)


def _read_history(unit: Path, root: Path) -> None:
    for line in atomic.read_text(unit).splitlines():
        if line.strip():
            json.loads(line)


def _read_snapshot(unit: Path, root: Path) -> None:
    from detail.storage import snapshots

    snapshots.read_snapshot(unit.parents[2], unit.parent.name)


def _read_comparison(unit: Path, root: Path) -> None:
    from detail.storage import comparisons

    comparisons.read_comparison_yaml(unit.parent)


def _read_comparison_table(unit: Path, root: Path) -> None:
    _by_format(unit)


def _read_distill(unit: Path, root: Path) -> None:
    from detail.storage import distill_runs

    distill_runs.read_run(_experiment(root), unit.parent.name)


def _read_dataset(unit: Path, root: Path) -> None:
    from detail.storage import datasets

    datasets.read_dataset_yaml(unit.parent)


def _read_yolo_dataset(unit: Path, root: Path) -> None:
    if unit.suffix == ".txt":
        for line in atomic.read_text(unit).splitlines():
            if line.strip():
                [float(value) for value in line.split()]
        return
    _by_format(unit)


def _read_model(unit: Path, root: Path) -> None:
    from detail.storage import models

    models.read_model_yaml(unit.parent)


def _read_trainer_output(unit: Path, root: Path) -> None:
    from detail import trainers
    from detail.core.registries import TRAINERS
    from detail.storage import models

    trainers.import_trainers()
    model_dir = unit.parent
    if unit.name == "weights":
        _each_file(unit, lambda path: _nonempty(path))
        return
    trainer = TRAINERS[models.read_model_yaml(model_dir)["trainer_id"]]()
    trainer.final_metrics(model_dir)
    trainer.metric_history(model_dir)
    trainer.resolved_settings(model_dir)
    _each_file(unit / "weights", lambda path: _nonempty(path))


def _read_export_run(unit: Path, root: Path) -> None:
    from detail.storage import export_runs

    export_runs.read_export_yaml(unit.parent)


def _read_storage(unit: Path, root: Path) -> None:
    from detail.storage import locations

    if not locations.read_storage():
        raise ValueError(f"{unit} reads as no storage record")


def _read_credentials(unit: Path, root: Path) -> None:
    from detail.storage import credentials

    if not credentials._read_credentials():
        raise ValueError(f"{unit} reads as no credentials")


def _read_skeleton(unit: Path, root: Path) -> None:
    from detail.storage import skeleton_library

    ids = [record["id"] for record in skeleton_library.list_records()]
    if unit.parent.name not in ids:
        raise ValueError(f"{unit} is not listed by the skeleton library")


def _read_tool_run(unit: Path, root: Path) -> None:
    from detail.storage import tool_runs

    tool_runs.read_tool_run(unit.parent.name)


def _read_by_format(unit: Path, root: Path) -> None:
    _by_format(unit)


def _read_preview_frames(unit: Path, root: Path) -> None:
    from detail.storage import previews

    previews.read_frames(unit.parent.name)


def _read_preview_masks(unit: Path, root: Path) -> None:
    from detail.storage import previews

    previews.read_masks(unit)


def _read_archive(unit: Path, root: Path) -> None:
    from detail.storage import export

    export.read_manifest(unit)
    with tarfile.open(unit) as archive:
        for member in archive:
            if member.isfile():
                archive.extractfile(member).read()


PROBES: tuple[Probe, ...] = (
    # ---- the experiment's own files ---------------------------------------- #
    Probe("experiment_config", (EXPERIMENT + "/config.yaml",), _read_config),
    Probe("recordings_table", (EXPERIMENT + "/metadata.csv",), _read_metadata),
    Probe(
        "stream_presets", (EXPERIMENT + "/stream_presets.yaml",), _read_stream_presets
    ),
    Probe(
        "heading_definitions",
        (EXPERIMENT + "/heading_definitions.yaml",),
        _read_headings,
    ),
    Probe("notes", (EXPERIMENT + "/**/notes.md",), _read_notes),
    Probe("id_marks", ("**/.ids.yaml",), _record("id_marks")),
    Probe(
        "markers",
        (
            "**/*.lock",
            "**/.lock",
            "**/cancel",
            "**/stop",
            "**/coordinator.pid",
            ANALYSIS + "/frames/PENDING",
        ),
        _read_marker,
    ),
    Probe(
        "experiment_lock",
        (EXPERIMENT + "/.detail_lock/lock.yaml",),
        _read_experiment_lock,
    ),
    Probe(
        "experiment_lock_holder",
        (EXPERIMENT + "/.detail_lock/holder_*.yaml",),
        _read_experiment_lock_holder,
    ),
    Probe("code_in_use", (CODE_COPIES + "/in_use/*.json",), _read_code_in_use),
    Probe(
        "copy_build",
        (CODE_COPIES + "/{key}/detail/_copy/build.yaml",),
        _read_copy_build,
    ),
    Probe(
        "copy_dependencies",
        (CODE_COPIES + "/{key}/detail/_copy/dependencies.yaml",),
        _record("copy_dependencies"),
    ),
    # The job queue's files. No set holds an environment file, which is a user's own:
    # its probe reads the one a test writes (tests/storage/test_queue_store.py).
    Probe(
        "queue_file",
        (QUEUE + "/queue.json", QUEUE + "/queue.prev.json"),
        _read_queue_file,
    ),
    Probe("queue_request", (QUEUE + "/requests/*.json",), _read_queue_request),
    Probe("queue_id", (QUEUE + "/queue_id.yaml",), _read_queue_id),
    Probe("queue_env", (QUEUE + "/env/*.json",), _read_queue_env),
    # Nothing in Detail reads a run's build.yaml yet: it is for a person who opens the
    # run folder. So it is read through the doorway, as the first screen to show it will.
    Probe("run_build", (EXPERIMENT + "/**/build.yaml",), _record("run_build")),
    Probe("run_libraries", (EXPERIMENT + "/**/libraries.yaml",), _read_run_libraries),
    Probe(
        "example_set",
        (EXPERIMENT + "/examples/{set}/examples.yaml",),
        _read_example_set,
    ),
    Probe(
        "example_frame",
        (EXPERIMENT + "/examples/{set}/frames/{image}",),
        _read_example_frame,
    ),
    # ---- a recording ------------------------------------------------------- #
    Probe("recording_record", (RECORDING + "/recording.yaml",), _read_recording),
    Probe(
        "video_part", (RECORDING + "/video/{part}.mp4", "videos/{file}"), _read_video
    ),
    Probe(
        "timestamp_map",
        (RECORDING + "/video/timestamps/generated/{part}.csv",),
        _read_timestamps,
    ),
    Probe(
        "stream_raw", (RECORDING + "/streams/{stream}/raw/{file}",), _read_stream_raw
    ),
    Probe(
        "stream_canonical",
        (RECORDING + "/streams/{stream}/canonical/{part}.csv",),
        _read_stream,
    ),
    Probe(
        "keyframes",
        (
            RECORDING + "/arenas/{id}/keyframes.csv",
            RECORDING + "/rois/{id}/keyframes.csv",
            RECORDING + "/points/{id}/keyframes.csv",
        ),
        _read_keyframes,
    ),
    # ---- what every run folder holds --------------------------------------- #
    Probe("job_envelope", (EXPERIMENT + "/**/job.json",), _read_envelope),
    Probe(
        "part_progress",
        (EXPERIMENT + "/**/parts/{part}.json",),
        _record("part_progress"),
    ),
    Probe("run_machine", (EXPERIMENT + "/**/machine.yaml",), _read_machine),
    Probe("run_resources", (EXPERIMENT + "/**/resources.yaml",), _read_resources),
    Probe("activity_log", (EXPERIMENT + "/**/activity.csv",), _read_activity),
    # ---- processing stages ------------------------------------------------- #
    Probe(
        "detection_part",
        (
            RECORDING + "/detections/{run}/{part}.zarr",
            TOOL_RUN + "/{prompt}/{part}.zarr",
        ),
        _read_detection_part,
    ),
    Probe(
        "prompt_test",
        (RECORDING + "/detections/prompt_tests/{test}",),
        _read_prompt_test,
    ),
    Probe(
        "track_record",
        (RECORDING + "/tracking/{run}/track.yaml",),
        _record("track_record"),
    ),
    Probe(
        "track_handoff",
        (RECORDING + "/tracking/{run}/part_handoff.json",),
        _record("track_handoff"),
    ),
    Probe(
        "track_summary",
        (RECORDING + "/tracking/{run}/tracks.zarr",),
        _part_zarr("track_summary"),
    ),
    Probe(
        "track_assignment",
        (RECORDING + "/tracking/{run}/assignments/{part}.zarr",),
        _part_zarr("track_assignment"),
    ),
    Probe(
        "embedding_record",
        (RECORDING + "/embeddings/{run}/embedding.yaml",),
        _record("embedding_record"),
    ),
    Probe(
        "embedding_part",
        (RECORDING + "/embeddings/{run}/track_*/{part}.zarr",),
        _part_zarr("embedding_part"),
    ),
    Probe(
        "kinematics_part",
        (RECORDING + "/embeddings/{run}/track_*/kinematics/{part}.zarr",),
        _part_zarr("kinematics_part"),
    ),
    Probe(
        "render_preview",
        (RECORDING + "/embeddings/render_previews/{name}",),
        _read_render_preview,
    ),
    Probe(
        "keypoint_detect_record",
        (RECORDING + "/keypoint_detect/{run}/detect.yaml",),
        _read_keypoint_detect_record,
    ),
    Probe(
        "keypoint_detect_part",
        (RECORDING + "/keypoint_detect/{run}/{part}.zarr",),
        _read_keypoint_detect_part,
    ),
    Probe(
        "keypoint_track_record",
        (RECORDING + "/keypoint_track/{run}/track.yaml",),
        _read_keypoint_track_record,
    ),
    Probe(
        "keypoint_track_assignment",
        (RECORDING + "/keypoint_track/{run}/assignments/{part}.zarr",),
        _read_keypoint_assignment,
    ),
    Probe(
        "keypoint_track_part",
        (RECORDING + "/keypoint_track/{run}/track_*/{part}.zarr",),
        _read_keypoint_track_part,
    ),
    Probe(
        "processing_run", (EXPERIMENT + "/runs/{run}/run.yaml",), _read_processing_run
    ),
    Probe(
        "run_progress",
        (
            EXPERIMENT + "/runs/{run}/progress.json",
            EXPERIMENT + "/distill/{run}/progress.json",
        ),
        _read_run_progress,
    ),
    # ---- analysis runs ----------------------------------------------------- #
    Probe("analysis_run", (ANALYSIS + "/analysis.yaml",), _read_analysis),
    Probe(
        "location_export_manifest",
        (ANALYSIS + "/{recording}/locations.yaml",),
        _read_location_manifest,
    ),
    Probe(
        "location_tables",
        (
            ANALYSIS + "/{recording}/tracks.csv",
            ANALYSIS + "/{recording}/roi_relations.csv",
            ANALYSIS + "/{recording}/point_relations.csv",
            ANALYSIS + "/{recording}/keypoints.csv",
        ),
        _read_location_table,
    ),
    Probe(
        "behavior_output_manifest",
        (
            ANALYSIS + "/behavior_output.yaml",
            ANALYSIS + "/snapshots/{snapshot}/behavior_output.yaml",
        ),
        _read_behavior_output,
    ),
    Probe(
        "behavior_tables",
        (
            ANALYSIS + "/instances.csv",
            ANALYSIS + "/coverage.csv",
            ANALYSIS + "/snapshots/{snapshot}/instances.csv",
            ANALYSIS + "/snapshots/{snapshot}/coverage.csv",
        ),
        _read_behavior_output,
    ),
    Probe(
        "instance_features",
        (ANALYSIS + "/instance_features.csv",),
        _read_instance_features,
    ),
    Probe(
        "audit_log",
        (ANALYSIS + "/audit.csv", ANALYSIS + "/snapshots/{snapshot}/audit.csv"),
        _read_audit,
    ),
    Probe(
        "audit_bins",
        (ANALYSIS + "/audit.yaml", ANALYSIS + "/snapshots/{snapshot}/audit.yaml"),
        _read_audit_bins,
    ),
    Probe(
        "clip_review",
        (
            ANALYSIS + "/clip_review.csv",
            ANALYSIS + "/snapshots/{snapshot}/clip_review.csv",
        ),
        _read_clip_review,
    ),
    Probe(
        "frame_view",
        (
            ANALYSIS + "/frames/{view}.zarr",
            ANALYSIS + "/snapshots/{snapshot}/frames/{view}.zarr",
        ),
        _read_frame_view,
    ),
    Probe("query_state", (ANALYSIS + "/query.yaml",), _read_query_state),
    Probe("query_background", (ANALYSIS + "/background.npz",), _read_query_background),
    Probe(
        "query_search_shard",
        (ANALYSIS + "/search/{behavior}/{shard}.npz",),
        _read_query_shard,
    ),
    Probe(
        "temporal_state",
        (ANALYSIS + "/temporal_clustering.yaml",),
        _read_temporal_state,
    ),
    Probe("temporal_fit", (ANALYSIS + "/fit/fit.npz",), _read_temporal_fit),
    Probe("node_cache", (ANALYSIS + "/node_cache.zarr",), _read_node_cache),
    Probe("authored_history", (ANALYSIS + "/history.jsonl",), _read_history),
    Probe(
        "snapshot",
        (ANALYSIS + "/snapshots/{snapshot}/snapshot.yaml",),
        _read_snapshot,
    ),
    # ---- comparisons, fitting, exports ------------------------------------- #
    Probe(
        "comparison",
        (EXPERIMENT + "/comparisons/{comparison}/comparison.yaml",),
        _read_comparison,
    ),
    Probe(
        "comparison_tables",
        (
            EXPERIMENT + "/comparisons/{comparison}/*.csv",
            EXPERIMENT + "/comparisons/{comparison}/methods.txt",
        ),
        _read_comparison_table,
    ),
    Probe("distill_run", (EXPERIMENT + "/distill/{run}/distill.yaml",), _read_distill),
    Probe(
        "dataset_record",
        (EXPERIMENT + "/datasets/{dataset}/dataset.yaml",),
        _read_dataset,
    ),
    Probe(
        "yolo_dataset",
        (
            EXPERIMENT + "/datasets/{dataset}/data.yaml",
            EXPERIMENT + "/datasets/{dataset}/images/**",
            EXPERIMENT + "/datasets/{dataset}/labels/**",
            EXPERIMENT + "/datasets/{dataset}/teacher.npz",
        ),
        _read_yolo_dataset,
    ),
    Probe(
        "model_record",
        (
            EXPERIMENT + "/models/{model}/model.yaml",
            "machine/models/imported/{model}/model.yaml",
        ),
        _read_model,
    ),
    Probe(
        "model_preview",
        (
            EXPERIMENT + "/models/{model}/preview.png",
            "machine/models/imported/{model}/preview.png",
        ),
        _read_by_format,
    ),
    Probe(
        "trainer_output",
        (
            EXPERIMENT + "/models/{model}/run",
            "machine/models/imported/{model}/weights",
        ),
        _read_trainer_output,
    ),
    Probe(
        "export_run",
        (EXPERIMENT + "/exports/{run}/export_run.yaml",),
        _read_export_run,
    ),
    # ---- the machine's files ----------------------------------------------- #
    Probe("machine_storage", ("machine/config/storage.yaml",), _read_storage),
    Probe(
        "machine_credentials", ("machine/config/credentials.yaml",), _read_credentials
    ),
    Probe(
        "skeleton_entry",
        ("machine/models/skeletons/{skeleton}/skeleton.yaml",),
        _read_skeleton,
    ),
    Probe("tool_run", (TOOL_RUN + "/tool.yaml",), _read_tool_run),
    Probe(
        "quick_segment_test",
        (TOOL_RUN + "/test.json", TOOL_RUN + "/timestamps/{part}.npy"),
        _read_by_format,
    ),
    Probe("preview_index", (PREVIEWS + "/index.json",), _record("preview_index")),
    Probe(
        "preview_frames",
        (PREVIEWS + "/proxies/{key}/frames.zarr",),
        _read_preview_frames,
    ),
    Probe("preview_proxy", (PREVIEWS + "/proxies/{key}/proxy.mp4",), _read_video),
    Probe(
        "preview_masks",
        (PREVIEWS + "/proxies/{key}/masks/{masks}.zarr",),
        _read_preview_masks,
    ),
    # ---- what leaves Detail ------------------------------------------------ #
    Probe(
        "experiment_archive",
        ("exports/archives/{archive}", EXPORT + "/*.tar", EXPORT + "/*.tar.gz"),
        _read_archive,
    ),
    Probe("export_manifest", (EXPORT + "/export.yaml",), _record("export_manifest")),
    Probe(
        "comparison_report_manifest",
        (EXPORT + "/manifest.json",),
        _record("comparison_report_manifest"),
    ),
    Probe("exchange_file", ("exports/setups/**",), _read_by_format),
)

#: The files of the "what leaves Detail" group that have no probe of their own: every
#: other file an export target writes into its folder. Kept apart from ``PROBES`` because
#: it is defined by what the others do not claim, not by a pattern of its own.
EXPORT_FILES = Probe("export_files", (EXPORT + "/**",), _read_by_format)


def _units(probe: Probe) -> list[re.Pattern]:
    return [_pattern_regex(pattern) for pattern in probe.patterns]


def _unit_of(relative: str, patterns: list[re.Pattern]) -> str | None:
    """The unit of one probe that a file belongs to: the file itself, or a folder above it."""
    parts = relative.split("/")
    for depth in range(len(parts), 0, -1):
        candidate = "/".join(parts[:depth])
        if any(pattern.fullmatch(candidate) for pattern in patterns):
            return candidate
    return None


def files_of(root: Path) -> list[str]:
    """Every file of a placed set, as a sorted path from its root."""
    return sorted(
        p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()
    )


def cover(root: Path) -> dict[str, list[tuple[str, str]]]:
    """``{file: [(kind, unit), ...]}`` for every file of a placed set.

    A file under an export folder that no other probe claims is an ``export_files`` file.
    The rule for a set is that every list has exactly one entry.
    """
    compiled = [(probe, _units(probe)) for probe in PROBES]
    fallback = _units(EXPORT_FILES)
    out: dict[str, list[tuple[str, str]]] = {}
    for relative in files_of(root):
        claims = []
        for probe, patterns in compiled:
            unit = _unit_of(relative, patterns)
            if unit is not None:
                claims.append((probe.kind, unit))
        if not claims and any(pattern.fullmatch(relative) for pattern in fallback):
            claims.append((EXPORT_FILES.kind, relative))
        out[relative] = claims
    return out


def units_by_kind(root: Path) -> dict[str, list[str]]:
    """``{kind: [unit, ...]}``: what each probe reads in a placed set, sorted."""
    found: dict[str, set[str]] = {}
    for claims in cover(root).values():
        for kind, unit in claims:
            found.setdefault(kind, set()).add(unit)
    return {kind: sorted(units) for kind, units in sorted(found.items())}


def read_all(root: Path) -> dict[str, int]:
    """Read every unit of a placed set through its probe; returns ``{kind: units read}``.

    Raises:
        ValueError: A unit could not be read; the message names the kind and the unit,
            and the reader's own error is its cause.
    """
    by_kind = {probe.kind: probe for probe in (*PROBES, EXPORT_FILES)}
    counts = {}
    for kind, units in units_by_kind(root).items():
        for unit in units:
            try:
                by_kind[kind].read(root / unit, root)
            except Exception as error:
                raise ValueError(
                    f"{kind}: {unit} could not be read: {error}"
                ) from error
        counts[kind] = len(units)
    return counts
