"""Regenerate an embedding run's ``kinematics/`` sibling from the detection zarr (§14).

An embedding run made before kinematics existed carries none, and re-embedding to get it would
cost a GPU and hours for data that is already on disk: the detection zarr keeps every mask RLE
and every box, and the embedding parts say which frames were embedded. This walks the two
**pairwise, part by part** and writes the sibling the embed pass would have written.

Pairwise is the whole point. A detection is identified by ``(track_id, part_index, det_row)`` and
the embedding zarr stores no part, so flattening the parts and then matching by index resolves one
part's rows against another's — plausibly, and wrongly. Walking a part at a time never forms that
index, which is also why the inline writer collects geometry during the pass rather than
reconstructing it after.

CPU-only: no model, no torch, no video decode. The masks are re-decoded, which is the cost.
"""

from pathlib import Path

import numpy as np

from detail.analysis import geometry
from detail.core import cpu
from detail.core import lookahead
from detail.core import subject
from detail.executor import rundir
from detail.storage import records
from detail.storage.zarr_io import (
    DetectionPartReader,
    KinematicsPartWriter,
    PartZarrReader,
    kinematics_part_path,
)


def _embedding_meta(run_dir: Path) -> dict:
    return records.read_record(run_dir / "embedding.yaml", "embedding_record")


def missing_parts(recording_dir: Path | str, embed_run_id: str) -> list[Path]:
    """Embedding parts in this run with no kinematics sibling, in walk order."""
    run_dir = Path(recording_dir) / "embeddings" / embed_run_id
    return [
        part
        for track_dir in sorted(run_dir.glob("track_*"))
        for part in sorted(track_dir.glob("part_*.zarr"))
        if not kinematics_part_path(part).exists()
    ]


def backfill_run(
    recording_dir: Path | str,
    embed_run_id: str,
    *,
    progress=None,
    overwrite: bool = False,
) -> int:
    """Write the kinematics sibling for every part of one embedding run; returns parts written.

    ``progress`` is the standard ``(stage, fraction, detail)`` callback — this is minutes on a
    long recording, and a silent long op is indistinguishable from a hang.

    Already-backfilled parts are skipped unless ``overwrite``, so a re-run after an interruption
    resumes rather than redoing the work.
    """
    recording_dir = Path(recording_dir)
    run_dir = recording_dir / "embeddings" / embed_run_id
    if not (run_dir / "embedding.yaml").exists():
        raise ValueError(
            f"no embedding run {embed_run_id!r} in recording {recording_dir.name!r}"
        )
    meta = _embedding_meta(run_dir)
    tracking_dir = recording_dir / "tracking" / meta["tracking_run_id"]
    track_meta = records.read_record(tracking_dir / "track.yaml", "track_record")
    detection_dir = recording_dir / "detections" / track_meta["detection_run_id"]
    frame_hw = rundir.read_envelope(detection_dir)["mask_resolution"]

    parts = [
        part
        for track_dir in sorted(run_dir.glob("track_*"))
        for part in sorted(track_dir.glob("part_*.zarr"))
    ]
    if not overwrite:
        parts = [p for p in parts if not kinematics_part_path(p).exists()]
    written = 0
    for index, part in enumerate(parts):
        track_id = int(part.parent.name.split("_")[-1])

        def report(fraction: float, part=part, index=index) -> None:
            """Progress *within* the part as well as across parts.

            A recording is usually **one** part, so a bar that only moved at part boundaries sat
            at 0% for minutes and then jumped to 100% — which is the "looks hung" failure
            the live-progress rule exists to stop, and the reason that rule says to test the
            inner pair on a single-unit fixture.
            """
            if progress is not None:
                progress(
                    "kinematics",
                    (index + fraction) / max(len(parts), 1),
                    part.parent.name,
                )

        report(0.0)
        _backfill_part(
            part, detection_dir, tracking_dir, track_id, frame_hw, progress=report
        )
        written += 1
    if progress is not None:
        progress("kinematics", 1.0, f"{written} part(s)")
    return written


def _decode_workers() -> int:
    """Threads used to decode masks. The same rule — and the same reason — as the embedding
    worker's render pool: the RLE decode releases the GIL, so threads help, and the
    1080p decode is memory-bound so returns flatten past ~8."""
    return cpu.thread_workers()


def _backfill_part(
    embedding_part: Path,
    detection_dir: Path,
    tracking_dir: Path,
    track_id: int,
    frame_hw,
    *,
    progress=None,
) -> None:
    """One part. Reads only this part's detection rows, so no cross-part index is ever formed."""
    det = DetectionPartReader(detection_dir / embedding_part.name).read()
    object_id = np.asarray(
        PartZarrReader(
            tracking_dir / "assignments" / embedding_part.name, "track_assignment"
        ).read()["object_id"]
    )
    bbox_col = np.asarray(det["bbox"])
    # A track's detections on a frame are one subject (core/subject.py).
    groups = subject.track_frames(det["frame_idx"], object_id, track_id)
    by_frame = {
        frame: groups.rows_of(i).tolist()
        for i, frame in enumerate(groups.frames.tolist())
    }

    embedded = PartZarrReader(embedding_part, "embedding_part").read()
    out = kinematics_part_path(embedding_part)
    if out.exists():
        # A partial store from an interrupted run would otherwise be appended to, doubling
        # its rows against an embedding part that has not changed.
        import shutil

        shutil.rmtree(out)
    frames = np.asarray(embedded["frame_idx"]).tolist()
    times = np.asarray(embedded["t_ns"]).tolist()
    size = tuple(frame_hw)

    def geometry_of(frame_idx: int):
        """One frame's geometry. Decoding dominates, and it is what the pool parallelizes."""
        rows = by_frame.get(int(frame_idx), [])
        mask = (
            subject.union_mask([det["mask_rle"][r] for r in rows], size)
            if rows
            else None
        )
        return geometry.frame_geometry(
            mask, [tuple(float(v) for v in bbox_col[r]) for r in rows], frame_hw
        )

    # Decoded ahead on a thread pool, consumed in order, because serial decode took
    # minutes per recording. The rows must still be *written* in frame order, so the pool
    # runs a bounded window ahead of the writer rather than gathering everything — the seam
    # the embedding worker renders through too (`core/lookahead.py`).
    with KinematicsPartWriter(out) as writer:
        geoms = lookahead.ordered_map(
            geometry_of, frames, workers=_decode_workers(), window=512
        )
        try:
            for i, geom in enumerate(geoms):
                writer.add_row(
                    int(frames[i]),
                    int(times[i]),
                    geom.cx_norm,
                    geom.cy_norm,
                    geom.mask_area_norm,
                    geom.bbox_norm,
                )
                if progress is not None and i % 2000 == 0:
                    progress(i / max(len(frames), 1))
        finally:
            geoms.close()
