"""Read a placed stored sample set the way a user reaches it (``DESIGN_PLAN.md`` section 28).

``probes.py`` reads each file through its reader. This module goes one level up: it opens
the experiment through the public API and reads every recording, every run and every
listing through the loaders the run pages use, and validates each run's stored settings
with its module's config model, the way "Start from" takes them. Nothing here edits, starts
a run or deletes; the two tests that share it are the looping read test (no exception) and
the rewrite test (no result file changed by all of this).

Nothing here imports ``detail.gui``.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

EXPERIMENT = "workspace/samples"

#: Detail's machine folders, as the environment variables that point at them, and where
#: each is in a placed set.
MACHINE_FOLDERS = {
    "DETAIL_CONFIG_DIR": "machine/config",
    "DETAIL_MODEL_DIR": "machine/models",
    "DETAIL_PREVIEW_DIR": "machine/previews",
}

#: The analysis modules this Detail has. A run of any other module is a record that
#: outlived its module: it is listed and its record is read, and nothing else.
AUTHORED_MODULES = ("query", "temporal_clustering")
LOCATION_MODULE = "location_export"


@contextmanager
def machine_at(root: Path) -> Iterator[None]:
    """Point Detail's machine folders at a placed set's ``machine/`` for the block.

    The model cache and the preview cache are read from the environment at each call. The
    config folder is read once, at import, into module attributes, so it is pointed by the
    test isolation's own helper (``tests/conftest.py::_point_machine_storage_at``), which
    sets each of them: a second copy of that list here would miss the next one added.
    """
    import pytest

    from tests.conftest import _point_machine_storage_at

    with pytest.MonkeyPatch.context() as patch:
        _point_machine_storage_at(patch, root / MACHINE_FOLDERS["DETAIL_CONFIG_DIR"])
        for name in ("DETAIL_MODEL_DIR", "DETAIL_PREVIEW_DIR"):
            patch.setenv(name, str(root / MACHINE_FOLDERS[name]))
        yield


def open_experiment(root: Path):
    """The placed set's experiment, opened through the public API."""
    from detail.api.experiment import Experiment

    return Experiment.open(root / EXPERIMENT)


def _settings(record: dict) -> dict:
    """A run's stored settings as ``gui/start_from.py::record_settings`` takes them."""
    return dict(record.get("params") or record.get("config") or {})


def validate_settings(module_id: str, record: dict) -> int:
    """Check a run's stored settings against its module's config model, as "Start from" does.

    "Start from" never validates a whole record: a stored config names what a run resolved
    (a ``detection_spec``), not what a form asks for (a ``detection_run_id``), so the whole
    model refuses it. It summarizes the record against the model and restores each
    *setting* the model declares. This does the same without a form: the summary, then each
    stored setting validated against its own field (type and bounds).

    Returns how many settings were validated. A record of a module this Detail no longer
    has, or one that recorded no settings, has none.
    """
    from typing import Annotated

    from pydantic import TypeAdapter

    from detail.configs.describe import describe_config
    from detail.configs.describe import iter_config_models
    from detail.configs.describe import summarize_settings

    settings = _settings(record)
    model = dict(iter_config_models()).get(module_id)
    if model is None or not settings:
        return 0
    summarize_settings(model, settings)
    validated = 0
    for field in describe_config(model):
        name = field["name"]
        if field["scope"] != "setting" or settings.get(name) is None:
            continue
        info = model.model_fields[name]
        TypeAdapter(Annotated[info.annotation, info]).validate_python(settings[name])
        validated += 1
    return validated


def read_recording(recording) -> None:
    """Every property of a recording, and each of its runs through the run pages' loaders."""
    from detail.api import run_preview
    from detail.storage import keypoint_runs
    from detail.storage import spatial

    for name in (
        "import_status",
        "video_available",
        "distance_calibration",
        "pixels_per_mm",
        "streams",
        "is_annotated",
        "video_sources",
        "video_parts",
        "video_fps",
        "video_resolution",
        "part_frame_counts",
        "arenas",
        "rois",
        "points",
        "detection_runs",
        "tracking_runs",
        "embedding_runs",
        "keypoint_detect_runs",
        "keypoint_track_runs",
    ):
        getattr(recording, name)
    folder = recording.dir
    for kind in ("arena", "roi", "point"):
        spatial.read_defs(folder, kind)
    for stream in recording.streams:
        preview = run_preview.StreamPreview(folder, stream["name"])
        preview.times(aligned=True)
        preview.channels
        if preview.has_labels:
            preview.labels()
            preview.events(aligned=True)
    n_parts = len(recording.video_parts)
    for run in recording.detection_runs:
        detection = run_preview.DetectionPreview(folder, run["id"])
        detection.timestamps()
        detection.frames_processed
        detection.processed_mask()
        for part in range(n_parts):
            detection.counts(part)
    for run in recording.tracking_runs:
        tracking = run_preview.TrackingPreview(folder, run["id"])
        tracking.timestamps()
        tracking.track_presence()
    for run in recording.embedding_runs:
        embedding = run_preview.EmbeddingPreview(folder, run["id"])
        embedding.metadata()
        embedding.coverage()
        for track_id in embedding.track_ids():
            run_preview.load_track_kinematics(folder, run["id"], track_id)
            run_preview.load_track_trajectory(folder, run["id"], track_id)
            run_preview.load_track_timeline(folder, run["id"], track_id)
    for run in recording.keypoint_detect_runs:
        detect = keypoint_runs.KeypointDetectRun(folder, run["id"])
        detect.skeleton
        detect.detection_run_id
        detect.n_candidates
    for run in recording.keypoint_track_runs:
        track = keypoint_runs.KeypointTrackRun(folder, run["id"])
        track.skeleton
        track.track_ids


def _read_authored(run) -> None:
    """What an authored run's page reads: its state, its result, its snapshots, its audit."""
    run.status
    run.error
    run.state()
    run.data_sources()
    run.finish_blocker()
    run.coverage_summary()
    run.artifact_stale
    run.audit_labels()
    run.audit_decisions()
    for record in run.snapshots():
        snapshot_id = record["snapshot_id"]
        run.snapshot(snapshot_id)
        run.snapshot_artifact(snapshot_id)
        run.snapshot_interpretation(record)
        if record.get("state"):
            run.view(snapshot_id).artifact()


def read_analysis_run(experiment, ref) -> None:
    """One analysis run through the loaders its page uses."""
    from detail.storage import behavior_output
    from detail.storage import location_export
    from detail.storage import node_cache

    record = experiment.analysis_record(ref.id)
    run_dir = experiment.analysis_run_dir(ref.id)
    validate_settings(ref.module_id, record)
    if ref.module_id == LOCATION_MODULE:
        for recording_id in record.get("recording_ids") or []:
            folder = run_dir / recording_id
            manifest = location_export.read_location_manifest(folder)
            if manifest is None:
                continue
            for path in sorted(folder.glob("*.csv")):
                location_export.read_location_csv(path)
        plots = experiment.location_plots(ref.id)
        plots.recording_ids
        plots.group_columns
        plots.names()
        plots.body_measured()
        plots.keypoint_names
    elif ref.module_id == "query":
        run = experiment.query_run(ref.id)
        _read_authored(run)
        for behavior in run.behaviors():
            run.load_results(behavior.id)
            run.score_distribution(behavior.id)
    elif ref.module_id == "temporal_clustering":
        run = experiment.temporal_clustering_run(ref.id)
        _read_authored(run)
        run.instances()
        run.hierarchy()
        run.subsample_note()
        if node_cache.cache_path(run_dir).exists():
            node_cache.read_node_cache(run_dir)
    if (
        ref.module_id in AUTHORED_MODULES
        and (run_dir / behavior_output.MANIFEST_FILENAME).is_file()
    ):
        behavior_output.read_behavior_output(run_dir)
        behavior_output.read_instance_features(run_dir)


def read_comparison(comparison) -> None:
    """A comparison through its report's readers."""
    record = comparison.record()
    comparison.ranking()
    comparison.drift()
    if record.get("source") == "nodes":
        comparison.kept_nodes()


def read_experiment(root: Path) -> dict[str, int]:
    """Open a placed set and read everything in it; returns how many of each were read.

    The caller has pointed the machine folders at the set (:func:`machine_at`).
    """
    from detail.storage import datasets
    from detail.storage import distill_runs
    from detail.storage import models
    from detail.storage import skeleton_library
    from detail.storage import tool_runs

    experiment = open_experiment(root)
    counts: dict[str, int] = {}
    experiment.name
    experiment.description
    experiment.modified_at
    experiment.recording_ids
    experiment.recording_metadata
    experiment.metadata_columns
    experiment.recording_names()
    experiment.list_stream_presets()
    experiment.import_runs
    experiment.imported_models

    recordings = list(experiment.recordings)
    for recording in recordings:
        read_recording(recording)
    counts["recordings"] = len(recordings)

    counts["processing_runs"] = 0
    for record in experiment.processing_runs:
        validate_settings(record["module_id"], record)
        counts["processing_runs"] += 1

    counts["analysis_runs"] = 0
    for ref in experiment.analysis_runs:
        read_analysis_run(experiment, ref)
        counts["analysis_runs"] += 1

    comparisons = list(experiment.comparisons)
    for comparison in comparisons:
        read_comparison(comparison)
    counts["comparisons"] = len(comparisons)

    counts["distill_runs"] = 0
    for record in experiment.distill_runs:
        distill_runs.read_run(experiment.dir, record["id"])
        counts["distill_runs"] += 1
    counts["datasets"] = 0
    for ref in experiment.datasets:
        datasets.read_dataset_yaml(datasets.dataset_dir(experiment.dir, ref.id))
        counts["datasets"] += 1
    counts["models"] = 0
    for ref in experiment.models:
        models.read_model_yaml(models.model_dir(experiment.dir, ref.id))
        counts["models"] += 1
    counts["export_runs"] = 0
    for ref in experiment.export_runs:
        experiment.export_record(ref.id)
        counts["export_runs"] += 1

    counts["skeletons"] = len(skeleton_library.list_records())
    counts["tool_runs"] = len(tool_runs.list_tool_runs())
    return counts


def export_subjects(experiment) -> list:
    """Everything in an experiment that can be exported, as export subjects."""
    from detail.api.exporters import ExportSubject

    root = experiment.dir
    subjects = [ExportSubject("experiment", root)]
    subjects += [
        ExportSubject("recording", root, rid) for rid in experiment.recording_ids
    ]
    subjects += [
        ExportSubject("run", root, r["id"]) for r in experiment.processing_runs
    ]
    subjects += [
        ExportSubject("analysis_run", root, ref.id) for ref in experiment.analysis_runs
    ]
    subjects += [
        ExportSubject("comparison", root, c.id) for c in experiment.comparisons
    ]
    subjects += [
        ExportSubject("distill", root, r["id"]) for r in experiment.distill_runs
    ]
    return subjects


def in_share(index: int, share: tuple[int, int] | None) -> bool:
    """Whether the export at position ``index`` belongs to ``share``, which is ``(k, n)``:
    the k-th of n shares, every n-th export starting at the k-th. ``None`` is all of them.

    The n shares together are every export once, and taking every n-th spreads the
    long ones (a comparison's tables and figures) over the shares.
    """
    if share is None:
        return True
    k, n = share
    if not 0 <= k < n:
        raise ValueError(f"share {k} of {n}")
    return index % n == k


def export_everything(
    experiment, parent: Path, *, share: tuple[int, int] | None = None
) -> dict:
    """Export every subject with every target that applies, in process, into ``parent``.

    ``share`` does a part of them (:func:`in_share`): the exports are the long step of
    using a set, and a test that did all of them was one test of more than a minute.

    ``api/exporters.py::write_export`` is the body of the export runner, so no executor run
    starts. A target that ``requires`` a scope (a time range, a cluster) is not asked: this
    gives none, and its refusal says nothing about the set. Any other refusal is returned
    under ``"refused"`` as ``{"<kind> <id> <target>": message}``, beside the exports under
    ``"exported"``: an older shape a target used to export and now refuses is a reader
    that today's files survive and an older file does not.
    """
    from detail.api import exporters
    from detail.core.errors import UserInputError

    done: dict = {"exported": [], "refused": {}}
    index = -1
    for subject in export_subjects(experiment):
        name = f"{subject.kind} {subject.id}"
        try:
            targets = exporters.available_targets(subject)
        except UserInputError as error:
            done["refused"][f"{name} *"] = str(error)
            continue
        for target in targets:
            if target.requires:
                continue
            index += 1
            if not in_share(index, share):
                continue
            try:
                exporters.write_export(subject, target, parent)
            except UserInputError as error:
                done["refused"][f"{name} {target.id}"] = str(error)
            else:
                done["exported"].append(f"{name} {target.id}")
    return done


def use_without_editing(
    root: Path, exports: Path, *, share: tuple[int, int] | None = None
) -> dict:
    """Use a placed set the way a user does who edits nothing; returns what was done.

    ``share`` limits the exports to one share of them (:func:`export_everything`);
    everything else is done whatever the share.

    Open; every reconcile; every listing and every run's outputs (:func:`read_experiment`);
    a note written on one run; everything exported with every target that applies, to a
    folder outside the experiment; previews built into the machine cache; three CLI
    commands. The caller has pointed the machine folders at the set.
    """
    from click.testing import CliRunner

    from detail import cli
    from detail.storage import notes

    experiment = open_experiment(root)
    experiment.reconcile_imports()
    experiment.reconcile_runs()
    experiment.reconcile_job_runs()
    experiment.reconcile_recording_runs()
    experiment.reconcile_distill_runs()
    experiment.reconcile_analysis_runs()
    done: dict = {"read": read_experiment(root)}

    run_id = experiment.analysis_runs[0].id
    notes.write_notes(experiment.analysis_run_dir(run_id), "read by the rewrite test\n")

    exports.mkdir(parents=True, exist_ok=True)
    done["exports"] = export_everything(experiment, exports, share=share)
    done["previews"] = experiment.build_previews()

    done["cli"] = {}
    for command in (
        ("experiment", "status"),
        ("process", "list"),
        ("analysis", "list"),
    ):
        result = CliRunner().invoke(
            cli.main, [*command, "--experiment", str(experiment.dir)]
        )
        if result.exit_code != 0:
            raise RuntimeError(
                f"detail {' '.join(command)} exited {result.exit_code}: {result.output}"
            )
        done["cli"][" ".join(command)] = result.exit_code
    return done
