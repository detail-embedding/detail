"""Track-clean stage: a copy of a tracking run with listed frames left out (Section 13).

A person checking a track finds frames whose outline is wrong: a hand in it, or an animal
found while it was not there. This stage copies the run with those frames' detections
unassigned (``object_id = -1``), which is how every reader already treats a frame its tracker
did not link. Nothing is re-tracked, and no other row changes. The source run stays as it is,
so what was left out can always be compared with what was there.

The output is an ordinary tracking run: the same ``assignments/part_NNN.zarr`` /
``tracks.zarr`` / ``track.yaml``, rows parallel to the same detection rows. Every later stage
reads it unchanged.

No resume: it reads only stored assignments and takes seconds, so a stop raises and a relaunch
starts fresh.
"""

import time
from pathlib import Path

import numpy as np

from detail.api import run_spec
from detail.configs.track_clean import TrackCleanConfig
from detail.core.dataclasses import TrackCleanJob
from detail.core.dataclasses import TrackingProgressEvent
from detail.core.errors import UserInputError
from detail.core.progress import ThrottledProgress
from detail.core.progress import remaining_seconds
from detail.core.utils import utc_timestamp
from detail.executor.runners import ProcessingModule
from detail.executor.runners import register_processing_module
from detail.storage import experiment
from detail.storage import frame_list
from detail.storage import recording as recording_store
from detail.storage import records
from detail.storage.zarr_io import AssignmentPartWriter
from detail.storage.zarr_io import DetectionPartReader
from detail.storage.zarr_io import PartZarrReader
from detail.storage.zarr_io import TracksSummaryWriter
from detail.trackers import _common

TRACKER_ID = "track_clean"


def track_clean_run_dir(experiment_root, job: TrackCleanJob) -> Path:
    """``recordings/<id>/tracking/<track_id>/``: a cleaned run is a tracking run (§13)."""
    return (
        experiment.recording_path(experiment_root, job.recording_id)
        / "tracking"
        / job.track_id
    )


class _TrackStats:
    """One track's ``tracks.zarr`` row, recounted over the frames it kept."""

    def __init__(self) -> None:
        self.class_name = ""
        self.first_frame: int | None = None
        self.last_frame = 0
        self.n_frames = 0
        self.conf_sum = 0.0

    def add_part(
        self, frames: np.ndarray, conf: np.ndarray, classes: np.ndarray
    ) -> None:
        """Count a part's kept rows. A frame counts once, at its most confident row: a
        track can hold several detections of one frame (§13)."""
        if not len(frames):
            return
        order = np.lexsort((-conf, frames))
        kept, first_row = np.unique(frames[order], return_index=True)
        if self.first_frame is None:
            self.first_frame = int(kept[0])
            self.class_name = str(classes[order[first_row[0]]])
        self.last_frame = int(kept[-1])
        self.n_frames += len(kept)
        self.conf_sum += float(conf[order[first_row]].sum())


def _leave_out(
    spans: list[dict], frames: np.ndarray, classes: np.ndarray
) -> np.ndarray:
    """Which rows ``spans`` leave out: a row's recording-global frame is listed for its class,
    or for every class."""
    out = np.zeros(len(frames), dtype=bool)
    for class_name in {s.get("class_name") for s in spans}:
        listed = frame_list.listed_frames(
            s for s in spans if s.get("class_name") == class_name
        )
        hit = np.isin(frames, listed)
        out |= hit if class_name is None else hit & (classes == class_name)
    return out


def run(job: TrackCleanJob, run_dir, progress_cb, stop_event) -> None:
    run_dir = Path(run_dir)
    recording_dir = run_dir.parent.parent
    source_dir = recording_dir / "tracking" / job.source_run_id
    source = records.read_record(source_dir / "track.yaml", "track_record")
    # The play index, not the folder's order, picks a part's offset: a listed frame is
    # numbered as the video plays, and a moved part keeps its file name.
    parts = recording_store.parts_in_play_order(
        recording_dir, recording_dir / "detections" / job.detection_run_id
    )
    offsets = recording_store.part_frame_offsets(recording_dir)
    if offsets is None and len(parts) > 1:
        raise UserInputError(
            f"recording {job.recording_id!r} lists no video, so the frames of its "
            f"{len(parts)} parts cannot be numbered"
        )
    (run_dir / "assignments").mkdir(parents=True, exist_ok=True)

    every_n_frames = max(1, int(job.every_n_frames or 1))
    frames_total = sum(
        int(
            np.count_nonzero(
                np.unique(DetectionPartReader(p).column("frame_idx")[:])
                % every_n_frames
                == 0
            )
        )
        for _, p in parts
    )
    frames_done = 0
    n_assigned = 0
    n_unassigned = 0
    n_left_out = 0
    tracks: dict[int, _TrackStats] = {}

    start = time.monotonic()
    emit = ThrottledProgress(progress_cb)

    def _event(parts_done: int, message: str | None = None) -> TrackingProgressEvent:
        elapsed = time.monotonic() - start
        return TrackingProgressEvent(
            parts_done=parts_done,
            parts_total=len(parts),
            frames_done=frames_done,
            frames_total=frames_total,
            n_active_tracks=len(tracks),
            elapsed_s=elapsed,
            eta_s=(
                remaining_seconds(frames_done / frames_total, elapsed)
                if frames_total
                else None
            ),
            message=message,
        )

    emit(_event(0, message="leaving frames out"), force=True)

    for parts_done, (play_index, part_path) in enumerate(parts):
        if stop_event is not None and stop_event.is_set():
            raise RuntimeError("track_clean stopped before completing")
        # No resume, and the writer appends: a part left by an earlier attempt goes first.
        _common.clear_zarr(run_dir / "assignments" / part_path.name)
        detections = DetectionPartReader(part_path)
        assignment = PartZarrReader(
            source_dir / "assignments" / part_path.name, "track_assignment"
        )
        n_rows = detections.n_rows
        object_ids = np.array(assignment.column("object_id")[:], dtype=np.int32)
        if len(object_ids) != n_rows:
            raise ValueError(
                f"{job.source_run_id}/{part_path.name} has {len(object_ids)} rows for "
                f"{n_rows} detections"
            )
        local = np.asarray(detections.column("frame_idx")[:n_rows])
        frames = local.astype(np.int64) + (offsets[play_index] if offsets else 0)
        classes = np.asarray(detections.column("class_name")[:n_rows])
        conf = np.asarray(detections.column("confidence")[:n_rows])

        dropped = _leave_out(job.frames, frames, classes) & (object_ids >= 0)
        n_left_out += len(np.unique(frames[dropped]))
        object_ids[dropped] = -1
        for track_id in np.unique(object_ids[object_ids >= 0]):
            of_track = object_ids == track_id
            tracks.setdefault(int(track_id), _TrackStats()).add_part(
                frames[of_track], conf[of_track], classes[of_track]
            )
        n_assigned += int((object_ids >= 0).sum())
        n_unassigned += int((object_ids < 0).sum())
        with AssignmentPartWriter(run_dir / "assignments" / part_path.name) as w:
            for object_id in object_ids:
                w.add_object_id(int(object_id))
        frames_done += int(np.count_nonzero(np.unique(local) % every_n_frames == 0))
        emit(_event(parts_done + 1), force=True)

    if not tracks:
        raise UserInputError(
            f"the list leaves out every frame of {job.source_run_id!r}, so there is no "
            "track to write"
        )

    _common.clear_zarr(run_dir / "tracks.zarr")
    with TracksSummaryWriter(run_dir / "tracks.zarr") as w:
        for track_id, stats in sorted(tracks.items()):
            w.add_track(
                track_id=track_id,
                class_name=stats.class_name,
                first_frame=stats.first_frame,
                last_frame=stats.last_frame,
                n_detections=stats.n_frames,
                n_gaps=_common.processed_frames_between(
                    stats.first_frame, stats.last_frame, every_n_frames, offsets
                )
                - stats.n_frames,
                mean_conf=stats.conf_sum / stats.n_frames,
            )

    _common.write_track_yaml(
        run_dir / "track.yaml",
        {
            "id": job.track_id,
            "created_at": job.created_at,
            "detection_run_id": job.detection_run_id,
            "tracker_id": TRACKER_ID,
            "hyperparams": {},
            "arena_ids": list(source.get("arena_ids") or []),
            "source_run_id": job.source_run_id,
            "n_frames_listed": frame_list.count_frames(job.frames),
            "n_frames_left_out": n_left_out,
            "subject_labels": source.get("subject_labels"),
            "n_tracks": len(tracks),
            "n_detections_assigned": n_assigned,
            "n_detections_unassigned": n_unassigned,
        },
    )


def _frame_count(recording_dir: Path, recording_data: dict) -> int | None:
    """The recording's frames, every part's timestamp map counted; None with no video."""
    files = (recording_data.get("video") or {}).get("files") or []
    if not files:
        return None
    return sum(
        len(
            recording_store.load_active_timestamps_cached(
                recording_dir, recording_data, i
            )
        )
        for i in range(len(files))
    )


@register_processing_module
class TrackCleanModule(ProcessingModule):
    """Track-clean stage (§13) as a processing module (§6.5)."""

    module_id = "track_clean"
    config_model = TrackCleanConfig
    id_prefix = "track"  # shares tracking's track_NN namespace
    runs_key = "tracking_runs"
    upstream = "tracking"
    job_class = TrackCleanJob
    progress_event_class = None  # TrackingProgressEvent, registered by "tracking"
    # frames_total is the detected frames the copy stepped through, as tracking's is
    progress_counts_frames = True
    resumes = False
    # Its records are tracking runs' records, so their identity is tracking's (§6.5)
    identity_fields = ("tracker_id", "arena_ids", "hyperparams", "every_n_frames")
    lineage_ref = ("detection", "detection_run_id")

    def runner(self, job, run_dir, progress_cb, stop_event) -> None:
        run(job, run_dir, progress_cb, stop_event)

    def run_dir_for(self, experiment_root, job):
        return track_clean_run_dir(experiment_root, job)

    def output_path(self, run_id: str) -> str:
        return f"tracking/{run_id}/"

    def validate(self, recording_dir, recording_data: dict, config: dict) -> dict:
        TrackCleanConfig.model_validate(config)
        recording_id = Path(recording_dir).name
        run_id = run_spec.resolve_spec_in_recording(
            recording_data, "tracking", config["source_spec"]
        )
        if run_id is None:
            raise UserInputError(
                f"recording {recording_id!r} has no complete tracking run matching the "
                "selected track"
            )
        recording_store.require_run_output(recording_dir, "tracking", run_id)
        by_id = {
            r["id"]: r
            for r in recording_store.run_entries(recording_data, "tracking_runs")
        }
        source = by_id[run_id]
        spans = config["frames"]
        own = frame_list.spans_for(spans, recording_id)
        self._check_classes(recording_data, source, own)
        n_frames = _frame_count(Path(recording_dir), recording_data)
        last = max((s["last_frame"] for s in own), default=None)
        if n_frames is not None and last is not None and last >= n_frames:
            raise UserInputError(
                f"the list names frame {last} of recording {recording_id!r}, which has "
                f"{n_frames} frames (0 to {n_frames - 1})"
            )

        config["source_run_id"] = run_id
        config["source_record"] = {
            key: source.get(key)
            for key in ("tracker_id", "hyperparams", "arena_ids", "arena_name")
        }
        config["detection_run_id"] = source["detection_run_id"]
        config["every_n_frames"] = int(source.get("every_n_frames") or 1)
        config["own_frames"] = own
        return config

    @staticmethod
    def _check_classes(recording_data: dict, source: dict, own: list[dict]) -> None:
        """Refuse a listed class the detection run was never asked for: it is a misspelling,
        and its frames would stay in the track. A run that records no classes (a trained
        model's) is not checked; its result says how many listed frames were left out.
        """
        detection = {
            r["id"]: r
            for r in recording_store.run_entries(recording_data, "detection_runs")
        }.get(source["detection_run_id"], {})
        asked = set(detection.get("prompt_classes") or [])
        listed = {s["class_name"] for s in own if s.get("class_name")}
        unknown = sorted(listed - asked)
        if asked and unknown:
            raise UserInputError(
                f"the list names class {', '.join(map(repr, unknown))}, but detection run "
                f"{source['detection_run_id']!r} looked for "
                f"{', '.join(map(repr, sorted(asked)))}"
            )

    def build_job(self, recording_id: str, run_id: str, config: dict) -> TrackCleanJob:
        return TrackCleanJob(
            job_id=run_id,
            recording_id=recording_id,
            track_id=run_id,
            detection_run_id=config["detection_run_id"],
            source_run_id=config["source_run_id"],
            frames=[dict(span) for span in config["own_frames"]],
            created_at=utc_timestamp(),
            every_n_frames=int(config["every_n_frames"]),
        )

    def extra_record_fields(self, config: dict) -> dict:
        source = config["source_record"]
        return {
            "detection_run_id": config["detection_run_id"],
            "source_run_id": config["source_run_id"],
            # Tracking's identity fields: run_spec reads every tracking_runs record through
            # them, whichever module wrote it (§6.5). What was cleaned and what was left out
            # are this run's settings, so they stand where a tracker's settings do. The
            # fingerprint covers the whole list, not this recording's part of it: the
            # recordings of one launch then share one identity and a later stage can take
            # them as one batch.
            "tracker_id": TRACKER_ID,
            "arena_ids": list(source.get("arena_ids") or []),
            "arena_name": source.get("arena_name"),
            "hyperparams": {
                "frame_list": frame_list.fingerprint(config["frames"]),
                "source_tracker_id": source.get("tracker_id"),
                "source_hyperparams": dict(source.get("hyperparams") or {}),
            },
            "every_n_frames": int(config["every_n_frames"]),
        }
