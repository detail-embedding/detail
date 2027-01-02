"""Track-clean (§13): a copy of a tracking run with listed frames left out.

The class it guards: a listed frame is numbered over the whole recording, as the video plays. A
part's store holds its own frames from 0 and keeps its file name when the part is moved, so
pairing stores with offsets by folder order leaves the wrong frames out without an error.
"""

import json
import threading

import numpy as np
import pytest

from detail.api import run_spec
from detail.configs.tracking import TRACKING_MODULES
from detail.core.dataclasses import TrackCleanJob
from detail.core.dataclasses import TrackingJob
from detail.executor.runners import PROCESSING_MODULES
from detail.pipeline import tracking
from detail.storage import records
from detail.storage import recording as recording_store
from detail.storage.zarr_io import DetectionPartWriter
from detail.storage.zarr_io import PartZarrReader
from tests import experiments

RID = "recording_001"
_BOX = (0.1, 0.1, 0.2, 0.2)
_FAR = (0.6, 0.6, 0.7, 0.7)


def _span(first, last, class_name=None, recording_id=RID):
    return {
        "recording_id": recording_id,
        "class_name": class_name,
        "first_frame": first,
        "last_frame": last,
        "reason": "",
    }


def _recording(tmp_path, part_lengths=(6,), every=1, classes=("mouse", "glove")):
    """A tracked recording. In each part: a mouse in every frame, with a second weaker piece
    in frame 2; in frame 3 a more confident glove, which the tracker follows instead."""
    root = tmp_path / "p"
    root.mkdir()
    sdir = experiments.build_recording_dir(experiments.build_experiment_dir(root))
    experiments.add_video_parts(sdir, list(part_lengths))
    det = sdir / "detections" / "det_01"
    det.mkdir(parents=True)
    (det / "job.json").write_text(
        json.dumps({"schema_version": 1, "mask_resolution": [24, 32]}), encoding="utf-8"
    )
    for part, n in enumerate(part_lengths, start=1):
        with DetectionPartWriter(det / f"part_{part:03d}.zarr") as w:
            for f in range(0, n, every):
                rows = [("mouse", 0.9 - 0.01 * f, _BOX)]
                if f == 2:
                    rows.append(("mouse", 0.3, (0.1, 0.1, 0.19, 0.2)))
                if f == 3:
                    rows.append(("glove", 0.95, _FAR))
                for i, (name, conf, box) in enumerate(rows):
                    w.add_row(f, f * 1000, i, name, conf, box, "")
    job = TrackingJob(
        job_id="track_01",
        recording_id=RID,
        track_id="track_01",
        detection_run_id="det_01",
        tracker_id="anchor_tracker",
        hyperparams={"conf_threshold": 0.1},
        arena_ids=[],
        created_at="2026-01-01T00:00:00Z",
        every_n_frames=every,
    )
    run_dir = sdir / "tracking" / "track_01"
    run_dir.mkdir(parents=True)
    tracking.run(job, run_dir, progress_cb=lambda e: None, stop_event=None)
    data = recording_store.read_recording(sdir)
    data["detection_runs"] = [
        {
            **experiments.run_entry("detection", "det_01", model_id="sam3"),
            "prompt_classes": list(classes),
            "every_n_frames": every,
        }
    ]
    data["tracking_runs"] = [
        experiments.run_entry(
            "tracking",
            "track_01",
            detection_run_id="det_01",
            tracker_id="anchor_tracker",
            hyperparams={"conf_threshold": 0.1},
            every_n_frames=every,
        )
    ]
    recording_store.write_recording(sdir, data)
    return sdir


def _validated(sdir, frames):
    data = recording_store.read_recording(sdir)
    spec = run_spec.spec_of(data, "tracking", data["tracking_runs"][0])
    return PROCESSING_MODULES["track_clean"].validate(
        sdir, data, {"source_spec": spec, "frames": frames}
    )


def _clean(sdir, frames, stop=None, events=None):
    config = _validated(sdir, frames)
    module = PROCESSING_MODULES["track_clean"]
    job = module.build_job(RID, "track_09", config)
    assert TrackCleanJob.from_dict(json.loads(json.dumps(job.to_dict()))) == job
    run_dir = sdir / "tracking" / "track_09"
    run_dir.mkdir(parents=True, exist_ok=True)
    module.runner(job, run_dir, (events if events is not None else []).append, stop)
    return run_dir, module.run_record("track_09", config, "complete")


def _ids(run_dir, part=1):
    store = run_dir / "assignments" / f"part_{part:03d}.zarr"
    return PartZarrReader(store, "track_assignment").read()["object_id"].tolist()


def _summary(run_dir):
    tracks = PartZarrReader(run_dir / "tracks.zarr", "track_summary").read()
    return {k: np.asarray(v).tolist() for k, v in tracks.items()}


def _files(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


# Rows of a six-frame part: mouse 0, mouse 1, mouse 2, mouse 2 (piece), mouse 3, glove 3,
# mouse 4, mouse 5. The tracker links all but the mouse of frame 3.
_TRACKED = [0, 0, 0, 0, -1, 0, 0, 0]


def test_only_the_listed_frames_lose_their_rows_and_the_source_is_untouched(tmp_path):
    sdir = _recording(tmp_path)
    source = sdir / "tracking" / "track_01"
    assert _ids(source) == _TRACKED
    before = _files(source)
    run_dir, _ = _clean(sdir, [_span(2, 3), _span(5, 5)])
    assert _ids(run_dir) == [0, 0, -1, -1, -1, -1, 0, -1]
    assert _files(source) == before
    meta = records.read_record(run_dir / "track.yaml", "track_record")
    assert (meta["tracker_id"], meta["source_run_id"]) == ("track_clean", "track_01")
    assert (meta["n_frames_listed"], meta["n_frames_left_out"]) == (3, 3)
    assert (meta["n_detections_assigned"], meta["n_detections_unassigned"]) == (3, 5)


def test_a_row_naming_a_class_leaves_out_that_class_only(tmp_path):
    sdir = _recording(tmp_path)
    run_dir, _ = _clean(sdir, [_span(2, 3, "glove")])
    assert _ids(run_dir) == [0, 0, 0, 0, -1, -1, 0, 0]
    meta = records.read_record(run_dir / "track.yaml", "track_record")
    assert (meta["n_frames_listed"], meta["n_frames_left_out"]) == (2, 1)


def test_the_summary_is_recounted_over_the_frames_kept(tmp_path):
    run_dir, _ = _clean(_recording(tmp_path), [_span(0, 0), _span(3, 3)])
    summary = _summary(run_dir)
    # kept: frames 1 2 4 5, and frame 2 counts once, at its stronger piece
    assert (summary["first_frame"], summary["last_frame"]) == ([1], [5])
    assert (summary["n_detections"], summary["n_gaps"]) == ([4], [1])
    assert summary["mean_conf"] == pytest.approx([(0.89 + 0.88 + 0.86 + 0.85) / 4])


def test_a_recording_the_list_does_not_name_gets_an_equal_copy(tmp_path):
    sdir = _recording(tmp_path)
    run_dir, _ = _clean(sdir, [_span(1, 1, recording_id="recording_002")])
    source = sdir / "tracking" / "track_01"
    assert _ids(run_dir) == _ids(source)
    assert _summary(run_dir) == _summary(source)


def test_a_moved_part_keeps_its_own_frames(tmp_path):
    """part_002 (4 frames) plays first, so frame 1 is in it and frame 9 ends part_001."""
    sdir = _recording(tmp_path, part_lengths=(6, 4))
    recording_store.reorder_video_parts(sdir, [1, 0])
    run_dir, _ = _clean(sdir, [_span(1, 1), _span(9, 9)])
    assert _ids(run_dir, 1) == [*_TRACKED[:-1], -1]
    assert _ids(run_dir, 2) == [0, -1, 0, 0, -1, 0]
    summary = _summary(run_dir)
    assert (summary["first_frame"], summary["last_frame"]) == ([0], [8])


def test_a_thinned_run_counts_only_the_frames_it_looked_at(tmp_path):
    sdir = _recording(tmp_path, every=2)
    run_dir, record = _clean(sdir, [_span(1, 2)])
    assert record["every_n_frames"] == 2
    meta = records.read_record(run_dir / "track.yaml", "track_record")
    assert (meta["n_frames_listed"], meta["n_frames_left_out"]) == (2, 1)
    # Looked at 0 2 4, kept 0 and 4: one gap, not three
    assert _summary(run_dir)["n_gaps"] == [1]


def test_a_relaunch_over_a_leftover_part_does_not_append(tmp_path):
    sdir = _recording(tmp_path)
    _clean(sdir, [_span(1, 1)])
    run_dir, _ = _clean(sdir, [_span(1, 1)])
    assert len(_ids(run_dir)) == len(_TRACKED)
    assert len(_summary(run_dir)["track_id"]) == 1


def test_progress_reaches_the_end_and_a_stop_raises(tmp_path):
    sdir = _recording(tmp_path)
    events = []
    _clean(sdir, [_span(1, 1)], events=events)
    assert (events[-1].frames_done, events[-1].frames_total) == (6, 6)
    stop = threading.Event()
    stop.set()
    with pytest.raises(RuntimeError, match="stopped"):
        _clean(sdir, [_span(1, 1)], stop=stop)


def test_one_list_gives_every_recording_one_identity_and_another_list_another(tmp_path):
    """The recordings of one launch must be one choice in the next stage's picker, whether or
    not the list names each of them."""
    sdir = _recording(tmp_path)
    lists = {
        "named": [_span(1, 1), _span(2, 2, recording_id="recording_002")],
        "same, in another order": [
            _span(2, 2, recording_id="recording_002"),
            _span(1, 1),
        ],
        "other": [_span(1, 2)],
    }
    data = recording_store.read_recording(sdir)
    specs = {}
    for name, frames in lists.items():
        config = _validated(sdir, frames)
        record = PROCESSING_MODULES["track_clean"].run_record("t", config, "complete")
        assert set(data["tracking_runs"][0]) - set(record) == set()
        specs[name] = run_spec.freeze_spec(run_spec.spec_of(data, "tracking", record))
    assert specs["named"] == specs["same, in another order"] != specs["other"]


@pytest.mark.parametrize(
    "frames, message",
    [
        ([_span(4, 6)], r"names frame 6 .* has 6 frames \(0 to 5\)"),
        (
            [_span(1, 1, "mose")],
            "names class 'mose', but .* looked for 'glove', 'mouse'",
        ),
        ([], "at least 1 item"),
    ],
)
def test_validate_names_the_refusal(tmp_path, frames, message):
    with pytest.raises(ValueError, match=message):
        _validated(_recording(tmp_path), frames)


def test_a_detection_run_that_records_no_classes_is_not_checked(tmp_path):
    _validated(_recording(tmp_path, classes=()), [_span(1, 1, "anything")])


def test_leaving_out_every_frame_is_refused(tmp_path):
    with pytest.raises(ValueError, match="leaves out every frame"):
        _clean(_recording(tmp_path), [_span(0, 5)])


def test_a_source_whose_output_is_gone_is_refused(tmp_path):
    sdir = _recording(tmp_path)
    (sdir / "tracking" / "track_01").rename(sdir / "elsewhere")
    with pytest.raises(ValueError, match="not on disk"):
        _validated(sdir, [_span(1, 1)])


def test_tracking_modules_names_every_stage_that_writes_tracking_runs():
    experiments.run_entry("tracking", "t", detection_run_id="d", tracker_id="x")
    writes = {
        m.module_id
        for m in PROCESSING_MODULES.values()
        if m.runs_key == "tracking_runs"
    }
    assert writes == TRACKING_MODULES
