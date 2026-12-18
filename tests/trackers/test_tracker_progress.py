"""Cadence net (the prevention): every registered tracker must stream *intermediate*
progress on a single-part run — a live bar, not one event at the end — and end it at
its total.

Data-driven over ``TRACKERS`` so a new tracker is covered automatically; this is
the guard for the recurring "no live bar on a single part" bug. Patching the one
shared ``core.progress.PROGRESS_INTERVAL_S`` to 0.0 makes every tracker forward
its in-loop emits deterministically — so a tracker that only emits at part
boundaries (no in-loop emit) fails here.

**A done-counter that advances only where the work succeeded, against a total that
counts every input** (#158). ``frames_total`` is every frame with a detection; both
trackers counted ``frames_done`` only on a frame where a subject was chosen, after
``if anchor is None: continue``. A frame whose only detection was below
``conf_threshold``, or outside the arena, was looked at and never counted, so a finished
run's bar ended short of 100% — and the fixture here, one confident detection on every
frame, never had such a frame. It has one now (``LOW_CONF_FRAME``). The rule: a frame
counts when it is looked at, whatever the tracker decides about it. The other half of
"ends at its total" is not overshooting it: the IoU tracker also walks a frame with no
detection, to age its track, and that frame is not in the total (``EMPTY_FRAME``).

**The tracker's clock is faked, one step a call.** The ETA check needs time to have passed
by a mid-run event, and on Windows ``time.monotonic`` ticks every ~15.6 ms, so an
eight-frame run could reach its last event with ``elapsed == 0`` and ``eta_s`` None: 9 and 5
failures in 181 runs on one Windows machine. ``patch_module_time`` gives only the
tracker's module the fake (``tests/module_clock.py``).
"""

import itertools
import json
import sys

import numpy as np
import pytest
from pycocotools import mask as mask_utils

import detail.pipeline.tracking  # noqa: F401 — imports + registers all TRACKERS
from detail.core import progress as progress_mod
from detail.core.dataclasses import TrackingJob
from detail.core.registries import TRACKERS
from detail.storage.zarr_io import DetectionPartWriter
from tests.module_clock import patch_module_time

MH, MW = 20, 20
N_FRAMES = 8
# A frame whose only detection is below every tracker's default conf_threshold: looked at,
# with no subject chosen.
LOW_CONF_FRAME = 4
# A frame with no detection at all, inside the run: not in frames_total, though the IoU
# tracker walks it.
EMPTY_FRAME = 6


def _rect_rle(bbox):
    x1, y1, x2, y2 = bbox
    m = np.zeros((MH, MW), np.uint8)
    m[int(y1 * MH) : int(y2 * MH), int(x1 * MW) : int(x2 * MW)] = 1
    return mask_utils.encode(np.asfortranarray(m))["counts"].decode("ascii")


def _single_part_run(tmp_path):
    """One part, one contiguous 'mouse' per frame over N_FRAMES — valid input for every
    tracker (anchor needs a contiguous mask; iou links by bbox) — confident on every
    frame but ``LOW_CONF_FRAME``, and none on ``EMPTY_FRAME``."""
    det = tmp_path / "det"
    det.mkdir()
    (det / "job.json").write_text(
        json.dumps({"schema_version": 1, "mask_resolution": [MH, MW]}), encoding="utf-8"
    )
    bbox = (0.3, 0.3, 0.6, 0.6)
    with DetectionPartWriter(det / "part_001.zarr") as w:
        for f in range(N_FRAMES):
            if f == EMPTY_FRAME:
                continue
            conf = 0.01 if f == LOW_CONF_FRAME else 0.9
            w.add_row(f, f * 1000, 0, "mouse", conf, bbox, _rect_rle(bbox))
    return det


def _job(tracker_id, hyperparams):
    return TrackingJob(
        job_id="track_01",
        recording_id="recording_001",
        track_id="track_01",
        detection_run_id="det_01",
        tracker_id=tracker_id,
        hyperparams=hyperparams,
        arena_ids=[],
        created_at="2026-01-01T00:00:00Z",
    )


@pytest.mark.parametrize("tracker_id", sorted(TRACKERS))
def test_tracker_streams_intermediate_progress(tmp_path, monkeypatch, tracker_id):
    monkeypatch.setattr(progress_mod, "PROGRESS_INTERVAL_S", 0.0)
    calls = itertools.count()
    patch_module_time(
        monkeypatch,
        sys.modules[TRACKERS[tracker_id].__module__],
        monotonic=lambda: next(calls) * 0.05,
    )
    tracker = TRACKERS[tracker_id]()
    det = _single_part_run(tmp_path)
    job = _job(tracker_id, tracker.validate_hyperparams({}))
    events = []
    tracker.track(job, det, tmp_path / "out", progress_cb=events.append)

    frame_events = [e for e in events if getattr(e, "frames_total", 0)]
    assert frame_events, f"{tracker_id} emitted no frame-progress events"
    total = frame_events[-1].frames_total
    # the live-bar guarantee: an intermediate frames_done below the total appears,
    # not just one terminal event (the recurring single-part "no live bar" bug)
    assert any(0 < e.frames_done < total for e in frame_events), (
        f"{tracker_id} did not stream intermediate progress on a single part "
        f"(frames_done seen: {[e.frames_done for e in frame_events]}, total={total})"
    )
    assert total == N_FRAMES - 1  # every frame with a detection, confident or not
    assert frame_events[-1].frames_done == total, (
        f"{tracker_id} finished at {frame_events[-1].frames_done} of {total} frames: a "
        "frame with no subject chosen was not counted, or a frame with no detection was "
        "(#158)"
    )
    # #18: the runner populates eta_s (not None) on a mid-run event.
    mid = [e for e in frame_events if 0 < e.frames_done < total]
    assert any(e.eta_s is not None for e in mid), f"{tracker_id} left eta_s unpopulated"
