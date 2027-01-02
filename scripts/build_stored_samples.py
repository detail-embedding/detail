"""Build one small sample of every kind of file Detail writes (``DESIGN_PLAN.md`` section 28).

The build drives the public API the way a user's copy would, in an isolated machine under
``--out``: its own config folder, model cache, preview cache and workspace. Nothing on the
building computer outside ``--out`` is read or written, apart from this repository.

::

    python scripts/build_stored_samples.py --out <empty folder>
    python scripts/build_stored_samples.py --out <empty folder> --set v1.0.0
    python scripts/build_stored_samples.py --out <empty folder> --models real

``--models stand-in`` (the default) replaces every model call with the deterministic CPU
stand-ins of ``scripts/stored_samples_standins.py``, so a build needs no GPU, no weights
and no network. ``--set NAME`` also zips the result as ``tests/stored_samples/<NAME>.zip``
with its manifest ``<NAME>.yaml``. A set is frozen once committed: a later change to what a
writer writes adds a new set.

``SAMPLE_PLAN`` below is what a build runs. A new registered module, tracker, input image,
importer, method, export target or kind of note entry must be added to a step here; the
registry comparison test fails until it is.

``detail`` is imported only after the machine folders are set in the environment, because
the config folder is read when it is imported (the model and preview caches are read on each
call). That is why every ``detail`` import in this file sits inside a function.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import socket
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SAMPLE_DATA = REPO / "docs" / "assets" / "sample-data"
SETS_DIR = REPO / "tests" / "stored_samples"
STANDINS_MODULE = "stored_samples_standins"

#: What stands where the build folder stood, in every text file of a set.
PLACEHOLDER = "<samples>"
MAX_ZIP_BYTES = 8 * 1024 * 1024
MAX_FILES = 4000
#: Text for people, read back by nothing: left out of a set.
LOG_NAMES = ("worker.log", "coordinator.log")

EXPERIMENT_NAME = "samples"
CLIP_FRAMES = 60
EMBED_EVERY = 10
#: The cadence of the one embedding run the analysis steps read.
ANALYSIS_EMBED_EVERY = 2
#: The recordings every multi-recording run covers, as the keys of ``Build.made``.
COHORT_KEYS = ("a", "b", "c", "d")
#: Low, so the two-second clips keep candidates to review.
QUERY_CUTOFF = 0.1
FAKE_TOKEN = "not-a-token"


@dataclass(frozen=True)
class Step:
    """One step of a build: the registry ids and options it exercises."""

    id: str
    exercises: dict[str, tuple[str, ...]]
    summary: str


SAMPLE_PLAN: tuple[Step, ...] = (
    Step(
        "recordings",
        {},
        "a two-part copied recording, a referenced one, one with streams only, "
        "one with metadata only",
    ),
    Step(
        "metadata", {}, "the recordings table with two columns; one recording renamed"
    ),
    Step(
        "streams",
        {
            "STREAM_IMPORTERS": (
                "behavior_csv",
                "boris",
                "events_csv",
                "medpc",
                "timeseries_csv",
            )
        },
        "every stream importer once; an alignment offset",
    ),
    Step(
        "spatial",
        {},
        "an arena, an ROI, a moving point, a two-point and a scalar calibration",
    ),
    Step(
        "detection",
        {"MODELS": ("sam3",), "PROCESSING_MODULES": ("detection",)},
        "sam3 with one class and with two, every 2nd frame, a saved prompt test",
    ),
    Step(
        "tracking",
        {
            "TRACKERS": ("anchor_tracker", "iou_single_tracker"),
            "PROCESSING_MODULES": ("tracking",),
        },
        "every tracker; one inside an arena",
    ),
    Step(
        "archives",
        {"EXPORT_TARGETS": ("bundle", "metadata")},
        "the experiment bundle and the recordings table exported; an experiment "
        "archive with and without video",
    ),
    Step(
        "saved_setups",
        {},
        "a stream preset, a heading definition, an example set, an audit set, a "
        "library skeleton, and one exported file of each",
    ),
    Step(
        "keypoints",
        {
            "KEYPOINT_MODELS": ("dinov3_match",),
            "KEYPOINT_TRACK_METHODS": ("temporal_decode", "despike_smooth"),
            "PROCESSING_MODULES": ("keypoint_detect", "keypoint_track"),
        },
        "dinov3_match with both decodes; every keypoint track method",
    ),
    Step(
        "embedding",
        {
            "EMBEDDING_MODELS": ("dinov3_convnext_base", "dinov3_vit"),
            "CONSTRUCTORS": (
                "silhouette_centered",
                "masked_color_centered",
                "masked_color_centered_contrast",
                "full_frame",
            ),
            "PROCESSING_MODULES": ("embedding",),
        },
        "every input image; align rotate and mirror; a two-recording run; a saved "
        "render preview",
    ),
    Step(
        "analysis",
        {
            "ANALYSIS_MODULES": ("location_export", "query", "temporal_clustering"),
            "QUERY_METHODS": ("soft_knn",),
            "TEMPORAL_CLUSTER_METHODS": ("dtw_finch", "codebook_viterbi"),
        },
        "every analysis module and method, with a cutoff, a clip review, labels, a "
        "clip edit, a clip-review census, the node cache and frame views, a snapshot",
    ),
    Step(
        "comparison",
        {},
        "node-source, labels-source and locations-source comparisons; between and "
        "paired designs; one grouped by subject",
    ),
    Step(
        "fitting",
        {
            "TRAINERS": ("ultralytics_yolo",),
            "TRAINED_LOADERS": ("yolo",),
            "JOB_TYPES": ("dataset_export", "keypoint_dataset", "labeling", "training"),
        },
        "a dataset from a run, a labeling dataset, a training run, a detector "
        "distill with a negative prompt, a keypoint distill, the runs that read "
        "the trained models, a model imported into the catalog and one promoted",
    ),
    Step(
        "exports",
        {
            "EXPORT_TARGETS": (
                "streams",
                "timestamps",
                "video",
                "clip",
                "geometry",
                "instances",
                "ethogram",
                "frame_labels",
                "clips",
                "report",
                "vectors",
                "tracks",
                "masks",
                "keypoints",
                "keypoints_dlc",
                "keypoints_sleap",
                "keypoints_nwb",
                "keypoints_video",
                "performance",
            ),
            "JOB_TYPES": ("export",),
        },
        "every other export target once",
    ),
    Step("tools", {"TOOLS": ("quick_segment",)}, "Quick segment once"),
    Step(
        "previews",
        {},
        "the preview cache for every part, with masks for one tracking run",
    ),
    Step(
        "notes",
        {
            "NOTE_KINDS": (
                "experiment",
                "recording",
                "run",
                "analysis_run",
                "dataset",
                "model",
                "distill",
                "export_run",
                "comparison",
            )
        },
        "a note on every kind of entry that takes one",
    ),
    Step(
        "settings",
        {},
        "storage.yaml with a video root and an export root; credentials.yaml "
        "holding a fake value",
    ),
    Step(
        "queue",
        {},
        "a detection on any free GPU over two recordings, which raises the "
        "experiment's number to 2, and one on GPU 1; the job queue's own files, with "
        "one request nothing has applied",
    ),
)


@dataclass(frozen=True)
class OlderVariant:
    """One hand-made older shape: a copy of a current file, edited down to what released
    code once wrote and today's code still reads."""

    id: str
    copies: str  # the item of the build it copies, as a key of ``Build.made``
    stands_for: str  # which older shape it is, in a sentence
    make: Callable[["Build"], None]  # copies the item and makes the edit


@dataclass
class Build:
    """What a build's steps share: the folders, the experiment and the ids made so far."""

    out: Path
    models: str = "stand-in"
    experiment: object = None
    made: dict[str, object] = field(default_factory=dict)

    @property
    def machine(self) -> Path:
        return self.out / "machine"

    @property
    def workspace(self) -> Path:
        return self.out / "workspace"

    @property
    def videos(self) -> Path:
        return self.out / "videos"

    @property
    def inputs(self) -> Path:
        return self.out / "inputs"

    @property
    def exports(self) -> Path:
        return self.out / "exports"


_STEP_FUNCTIONS: dict[str, Callable[[Build], None]] = {}


def step(step_id: str) -> Callable:
    """Name the function that runs one ``SAMPLE_PLAN`` step."""

    def decorator(function: Callable[[Build], None]) -> Callable[[Build], None]:
        if step_id in _STEP_FUNCTIONS:
            raise ValueError(f"two functions run the step {step_id!r}")
        _STEP_FUNCTIONS[step_id] = function
        return function

    return decorator


# --------------------------------------------------------------------------- #
# The isolated machine
# --------------------------------------------------------------------------- #
#: The computer every sample set is built on, as the experiment lock's files name it: the
#: lock module's two environment variables (``storage/experiment_lock.py``). It is the
#: test suite's stand-in computer (``tests/conftest.py``): a set is zipped while the build
#: still holds its experiment, so a set naming any other computer is "in use" there, and
#: every test that opens a placed set would be refused. Named as the suite's, a placed set
#: is an experiment this computer left open with an older Detail, which it opens as its own.
SAMPLE_COMPUTER_ENV = {
    "DETAIL_COMPUTER_ID": "7e577e577e57",
    "DETAIL_COMPUTER_NAME": "test-computer",
}


#: What the build's processes are told this computer's GPUs are (``core/gpu_state.py``'s
#: test seam), so a build is the same on a computer with GPUs and on one with none. The
#: file is in the build folder and in no set.
STAND_IN_GPUS = {
    "state": "read",
    "error": None,
    "gpus": [
        {
            "index": index,
            "uuid": f"GPU-{index:08x}-d72c-4106-c12f-20bd9faed9f6",
            "name": "NVIDIA RTX A6000",
            "memory_total_bytes": 48 * 2**30,
            "memory_used_bytes": 0,
            "display_memory_bytes": 0,
            "compute_processes": [],
        }
        for index in (0, 1)
    ],
}


def isolate_machine(out: Path, models: str) -> None:
    """Point every machine folder at ``out`` before ``detail`` is imported.

    Raises:
        RuntimeError: ``detail`` is already imported, so its config folder is already read.
    """
    if any(name == "detail" or name.startswith("detail.") for name in sys.modules):
        raise RuntimeError(
            "detail is already imported; it reads its config folder when imported, so "
            "the machine folders must be set before it is"
        )
    machine = out / "machine"
    config_dir = machine / "config"
    for folder in (config_dir, machine / "models", machine / "previews"):
        folder.mkdir(parents=True)
    (out / "workspace").mkdir()
    os.environ["DETAIL_CONFIG_DIR"] = str(config_dir)
    os.environ["DETAIL_MODEL_DIR"] = str(machine / "models")
    os.environ["DETAIL_PREVIEW_DIR"] = str(machine / "previews")
    # The experiment lock names the computer in its files (DESIGN_PLAN.md §6): a fixed id
    # and name, so no sample names the computer that built it.
    os.environ.update(SAMPLE_COMPUTER_ENV)
    (config_dir / "storage.yaml").write_text(
        "schema_version: 1\n"
        "storage:\n"
        "  default:\n"
        f"    root: {(out / 'workspace').as_posix()}\n",
        encoding="utf-8",
    )
    scripts_dir = str(REPO / "scripts")
    inherited = os.environ.get("PYTHONPATH")
    paths = [str(REPO), scripts_dir] + ([inherited] if inherited else [])
    os.environ["PYTHONPATH"] = os.pathsep.join(paths)
    for path in (scripts_dir, str(REPO)):
        if path not in sys.path:
            sys.path.insert(0, path)
    if models == "stand-in":
        os.environ["DETAIL_EXTRA_RUNNER_MODULES"] = STANDINS_MODULE
        readings = out / "gpus.json"
        readings.write_text(json.dumps(STAND_IN_GPUS), encoding="utf-8")
        os.environ["DETAIL_GPU_STATE_FILE"] = str(readings)
        # The user's own choice of GPUs would hide the stand-ins.
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        os.environ.pop("DETAIL_EXTRA_RUNNER_MODULES", None)


def register_models() -> None:
    """Import every runner module in this process, the stand-ins last when they are on."""
    from detail.api._runner_modules import PIPELINE_RUNNERS
    from detail.executor.runners import import_runner_modules

    import_runner_modules(PIPELINE_RUNNERS)


def compute():
    """The CPU compute target every run of a stand-in build uses."""
    from detail.core.dataclasses import ComputeTarget

    return ComputeTarget(
        backend="cpu", device_indices=None, cloud_provider=None, cloud_instance=None
    )


def finished(handle, what: str):
    """Wait for a run and refuse to go on unless it completed."""
    handle.wait()
    if handle.status != "complete":
        raise RuntimeError(f"{what} ended {handle.status!r}: {handle.error}")
    return handle


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #
def cut_clip(source: Path, dest: Path, frames: int) -> None:
    """The first ``frames`` frames of a sample clip, read in order and written with cv2."""
    import cv2

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise FileNotFoundError(f"could not open sample clip {source}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    size = (
        int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    try:
        for index in range(frames):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"{source} ended at frame {index}; need {frames}")
            writer.write(frame)
    finally:
        writer.release()
        capture.release()


# --------------------------------------------------------------------------- #
# The steps
# --------------------------------------------------------------------------- #
@step("recordings")
def build_recordings(build: Build) -> None:
    from detail.api.experiment import Experiment
    from detail.storage import roots

    for name in ("boxA_am", "boxA_pm", "boxB"):
        cut_clip(SAMPLE_DATA / f"{name}.mp4", build.videos / f"{name}.mp4", CLIP_FRAMES)
    experiment = Experiment.create(EXPERIMENT_NAME)
    build.experiment = experiment
    box_a = experiment.add_recording("boxA")
    box_a.add_video_part(build.videos / "boxA_am.mp4")
    box_a.add_video_part(build.videos / "boxA_pm.mp4")
    roots.register_root("video_roots", "sample_videos", build.videos)
    box_b = experiment.add_recording("boxB")
    box_b.add_video_part(
        build.videos / "boxB.mp4", storage="reference", video_root="sample_videos"
    )
    # Two more animals' worth, so a comparison has two units in each group: the same
    # clips again, referenced in place, each as a recording of one part.
    box_c = experiment.add_recording("boxC")
    box_c.add_video_part(
        build.videos / "boxA_pm.mp4", storage="reference", video_root="sample_videos"
    )
    box_d = experiment.add_recording("boxD")
    box_d.add_video_part(
        build.videos / "boxA_am.mp4", storage="reference", video_root="sample_videos"
    )
    experiment.add_recording("streams_only")
    experiment.add_recording("metadata_only", metadata={"treatment": "saline"})
    build.made.update(box_a=box_a.id, box_b=box_b.id, box_c=box_c.id, box_d=box_d.id)
    build.made["cohort"] = [box_a.id, box_b.id, box_c.id, box_d.id]


def recording(build: Build, key: str):
    return build.experiment.get_recording(build.made[key])


def spec_of(one, module_id: str, run_id: str) -> dict:
    """A run's spec: how a run over several recordings names each one's upstream run."""
    from detail.api import run_spec

    return run_spec.spec_from_run(one, module_id, run_id)


def text_prompt(*classes: tuple[str, str]):
    """A prompt with one text target per ``(class name, text)`` pair."""
    from detail.core.dataclasses import Prompt
    from detail.core.dataclasses import PromptTarget
    from detail.core.dataclasses import TextCue

    return Prompt(
        targets=[
            PromptTarget(class_name=name, cue=TextCue(text)) for name, text in classes
        ]
    )


@step("metadata")
def build_metadata(build: Build) -> None:
    experiment = build.experiment
    experiment.add_metadata_column("treatment")
    experiment.add_metadata_column("sex")
    experiment.add_metadata_column("animal")
    rows = {
        "box_a": {"treatment": "drug_A", "sex": "M", "animal": "m1"},
        "box_b": {"treatment": "saline", "sex": "M", "animal": "m1"},
        "box_c": {"treatment": "drug_A", "sex": "F", "animal": "m2"},
        "box_d": {"treatment": "saline", "sex": "F", "animal": "m2"},
    }
    for key, values in rows.items():
        experiment.set_recording_metadata(build.made[key], values)
    recording(build, "box_b").set_name("boxB_renamed")


# The inputs of the importers that have no committed sample file. Fixed, so two builds
# of one commit import the same rows.
_BEHAVIOR_CSV = "start_frame,end_frame,label\n5,20,groom\n30,45,rear\n70,90,groom\n"
_PREDICTED_CSV = "start_frame,end_frame,label\n6,22,groom\n72,88,groom\n"
_BORIS_CSV = (
    "Observation id,Subject,Behavior,Behavior type,Time,Comment\n"
    "obs1,,groom,START,0.2,\n"
    "obs1,,groom,STOP,0.8,\n"
    "obs1,,bite,POINT,1.0,\n"
    "obs1,,groom,START,2.0,\n"
    "obs1,,groom,STOP,2.6,\n"
)
_EVENTS_CSV = "seconds,label,code\n0.5,lever,1\n1.5,pellet,2\n3.0,lever,1\n"
_TIMESERIES_CSV = (
    "seconds,temperature,light\n"
    "0.0,21.5,0\n0.5,21.6,0\n1.0,21.6,1\n1.5,21.7,1\n2.0,21.7,0\n"
)


@step("streams")
def build_streams(build: Build) -> None:
    import shutil

    inputs = build.inputs
    inputs.mkdir(parents=True, exist_ok=True)
    files = {
        "behavior.csv": _BEHAVIOR_CSV,
        "predicted.csv": _PREDICTED_CSV,
        "boris.csv": _BORIS_CSV,
        "events.csv": _EVENTS_CSV,
        "sensor.csv": _TIMESERIES_CSV,
    }
    for name, text in files.items():
        (inputs / name).write_text(text, encoding="utf-8", newline="\n")
    for name in ("PX22.txt", "Golden_Liq_SelfAdmin.MPC"):
        shutil.copyfile(SAMPLE_DATA / name, inputs / name)
    box_a = recording(build, "box_a")
    box_a.add_stream("scored", inputs / "behavior.csv", "behavior_csv")
    box_a.add_stream(
        "predicted", inputs / "predicted.csv", "behavior_csv", origin="predicted"
    )
    box_a.add_stream("boris", inputs / "boris.csv", "boris")
    box_a.add_stream("events", inputs / "events.csv", "events_csv")
    box_a.add_stream("sensor", inputs / "sensor.csv", "timeseries_csv")
    box_a.add_stream(
        "medpc",
        inputs / "PX22.txt",
        "medpc",
        aux_paths={"program": inputs / "Golden_Liq_SelfAdmin.MPC"},
    )
    box_a.set_stream_offset("events", 250_000_000)
    streams_only = build.experiment.resolve_recording("streams_only")
    streams_only.add_stream("events", inputs / "events.csv", "events_csv")


@step("spatial")
def build_spatial(build: Build) -> None:
    box_a, box_b = recording(build, "box_a"), recording(build, "box_b")
    whole = [(0.05, 0.05), (0.95, 0.05), (0.95, 0.95), (0.05, 0.95)]
    build.made["arena_a"] = box_a.define_arena("box", [(0, whole)])
    box_b.define_arena("box", [(0, whole)])
    corner = [(0.1, 0.1), (0.4, 0.1), (0.4, 0.4), (0.1, 0.4)]
    for one in (box_a, box_b):
        one.define_roi("corner", [(0, corner)])
        one.define_point("port", [(0, [(0.8, 0.5)]), (CLIP_FRAMES - 1, [(0.82, 0.5)])])
    box_a.set_distance_calibration([(0.1, 0.5), (0.9, 0.5)], 300.0)
    for key in ("box_b", "box_c", "box_d"):
        recording(build, key).set_pixels_per_mm(0.5)


@step("detection")
def build_detection(build: Build) -> None:
    box_a = recording(build, "box_a")
    one_class = text_prompt(("mouse", "mouse"))
    box_a.run_prompt_test(
        "sam3",
        [one_class, text_prompt(("mouse", "black mouse"))],
        n_sample_frames=2,
        compute=compute(),
        save_as="mouse_prompts",
        seed=0,
    )
    run = build.experiment.run_processing(
        "detection",
        build.made["cohort"],
        {"model_id": "sam3", "prompt": one_class, "compute": compute()},
    )
    finished(run, "detection of one class")
    build.made["detection_run"] = run.id
    for key in COHORT_KEYS:
        one = recording(build, f"box_{key}")
        build.made[f"detect_{key}"] = one.detection_runs[-1]["id"]
    two = finished(
        box_a.run_detection(
            "sam3",
            text_prompt(("mouse", "mouse"), ("feeder", "feeder")),
            compute=compute(),
        ),
        "detection of two classes",
    )
    build.made["detect_two_classes"] = two.id
    sparse = finished(
        box_a.run_detection("sam3", one_class, compute=compute(), every_n_frames=2),
        "detection of every 2nd frame",
    )
    build.made["detect_every_2nd"] = sparse.id


@step("tracking")
def build_tracking(build: Build) -> None:
    box_a = recording(build, "box_a")
    run = build.experiment.run_processing(
        "tracking",
        build.made["cohort"],
        {"detection_spec": spec_of(box_a, "detection", build.made["detect_a"])},
    )
    finished(run, "tracking with anchor_tracker")
    build.made["tracking_run"] = run.id
    for key in COHORT_KEYS:
        one = recording(build, f"box_{key}")
        build.made[f"track_{key}"] = one.tracking_runs[-1]["id"]
    iou = finished(
        box_a.run_tracking(build.made["detect_a"], tracker_id="iou_single_tracker"),
        "tracking with iou_single_tracker",
    )
    build.made["track_iou"] = iou.id
    arena = finished(
        box_a.run_tracking(
            build.made["detect_a"], tracker_id="anchor_tracker", arena_name="box"
        ),
        "tracking inside an arena",
    )
    build.made["track_arena"] = arena.id


def mark_along_box(frame, skeleton) -> list[dict]:
    """Marks for one example frame: the skeleton's points spread along the subject's box."""
    x1, y1, x2, y2 = frame.bbox
    count = len(skeleton.names)
    return [
        {
            "target": name,
            "x": round(x1 + (x2 - x1) * (index + 0.5) / count, 4),
            "y": round((y1 + y2) / 2.0, 4),
        }
        for index, name in enumerate(skeleton.names)
    ]


def exported(build: Build, kind: str, subject_id: str, targets: list[str], **more):
    """Export ``targets`` from one subject into the build's export folder, to the end."""
    run = build.experiment.run_export(kind, subject_id, targets, build.exports, **more)
    return finished(run, f"export of {', '.join(targets)}")


@step("archives")
def build_archives(build: Build) -> None:
    # Here, and not with the other exports, for size: an archive is a copy of the whole
    # experiment, and a set holds three of them. What an archive is made of is the same
    # after two stages as after all of them.
    experiment = build.experiment
    exported(build, "experiment", "", ["bundle", "metadata"])
    archives = build.exports / "archives"
    archives.mkdir(parents=True, exist_ok=True)
    experiment.export(archives / "samples.segproj.tar")
    experiment.export(
        archives / "samples_with_video.segproj.tar.gz", include_video=True, gzip=True
    )


@step("saved_setups")
def build_saved_setups(build: Build) -> None:
    from detail.api import skeletons

    experiment = build.experiment
    box_a = recording(build, "box_a")
    track_run = build.made["track_a"]
    track_id = box_a.track_ids(track_run)[0]
    setups = build.exports / "setups"

    experiment.save_stream_preset(
        "lab_events", "events_csv", None, offset_ns=250_000_000
    )
    experiment.export_stream_preset("lab_events", setups / "lab_events.yaml")
    experiment.save_heading_definition("head_to_tail", ["head"], ["tail"])
    experiment.export_heading_definition("head_to_tail", setups / "head_to_tail.yaml")

    library = skeletons.create_skeleton("sample_midline", "midline_3")
    build.made["skeleton"] = library["id"]
    skeletons.export_skeleton(library["id"], setups / "sample_midline.yaml")

    examples = experiment.create_example_set("mouse_points", library["id"])
    for part_id, frame_idx in (("part_001", 5), ("part_001", 30), ("part_002", 10)):
        experiment.add_example_frame(
            examples.id, box_a.id, track_run, part_id, frame_idx, track_id
        )
    examples = experiment.sample_example_frames(
        examples.id, {box_a.id: track_run}, 1, strategy="spread"
    )
    for index, frame in enumerate(examples.frames):
        experiment.set_example_marks(
            examples.id, index, mark_along_box(frame, examples.skeleton)
        )
    experiment.export_example_set(examples.id, setups / "mouse_points")
    build.made["example_set"] = examples.id

    audit = experiment.create_example_set(
        "mouse_points_audit", library["id"], purpose="audit"
    )
    experiment.add_example_frame(
        audit.id, box_a.id, track_run, "part_002", 40, track_id
    )
    build.made["audit_set"] = audit.id


@step("keypoints")
def build_keypoints(build: Build) -> None:
    box_a = recording(build, "box_a")
    cohort = build.made["cohort"]
    detect = build.experiment.run_processing(
        "keypoint_detect",
        cohort,
        {
            "detection_spec": spec_of(box_a, "detection", build.made["detect_a"]),
            "model_id": "dinov3_match",
            "example_set_id": build.made["example_set"],
            "compute": compute(),
        },
    )
    finished(detect, "keypoint detect with dinov3_match")
    build.made["keypoint_detect_run"] = detect.id
    for key in COHORT_KEYS:
        one = recording(build, f"box_{key}")
        build.made[f"kp_detect_{key}"] = one.keypoint_detect_runs[-1]["id"]
    track = build.experiment.run_processing(
        "keypoint_track",
        cohort,
        {
            "keypoint_detect_spec": spec_of(
                box_a, "keypoint_detect", build.made["kp_detect_a"]
            ),
            "tracking_spec": spec_of(box_a, "tracking", build.made["track_a"]),
            "method": "temporal_decode",
            "config": {},
        },
    )
    finished(track, "keypoint track with temporal_decode")
    build.made["keypoint_track_run"] = track.id
    for key in COHORT_KEYS:
        one = recording(build, f"box_{key}")
        build.made[f"kp_track_{key}"] = one.keypoint_track_runs[-1]["id"]
    per_point = finished(
        box_a.run_keypoint_detect(
            build.made["detect_a"],
            "dinov3_match",
            example_set_id=build.made["example_set"],
            decode="per_point",
            compute=compute(),
        ),
        "keypoint detect with the per-point decode",
    )
    smoothed = finished(
        box_a.run_keypoint_track(
            per_point.id, "despike_smooth", tracking=build.made["track_a"]
        ),
        "keypoint track with despike_smooth",
    )
    build.made["kp_track_smooth"] = smoothed.id


@step("embedding")
def build_embedding(build: Build) -> None:
    box_a = recording(build, "box_a")
    track_a = build.made["track_a"]
    tracks = box_a.track_ids(track_a)
    # First, so it is the first embedding run of every recording of the cohort: a query
    # names one embedding run id for every recording it searches. Denser than the others, and on
    # the smallest variant, so the analysis steps have enough rows in few bytes.
    shared = build.experiment.run_processing(
        "embedding",
        build.made["cohort"],
        {
            "model_id": "dinov3_vit",
            "model_variant": "vit_small",
            "constructor": "masked_color_centered_contrast",
            "canvas_scope": "shared",
            "every_n_frames": ANALYSIS_EMBED_EVERY,
            "all_tracks": True,
            "track_ids": [],
            "compute": compute(),
            "tracking_spec": spec_of(box_a, "tracking", track_a),
        },
    )
    finished(shared, "embedding over the cohort")
    build.made["embedding_run"] = shared.id
    build.made["embed"] = box_a.embedding_runs[-1]["id"]
    for key in COHORT_KEYS:
        if (
            recording(build, f"box_{key}").embedding_runs[-1]["id"]
            != build.made["embed"]
        ):
            raise RuntimeError("the shared embedding run has more than one id")
    spec = box_a.resolve_constructor(
        "silhouette_centered", track_a, tracks, model_id="dinov3_vit"
    )
    box_a.run_render_preview(track_a, tracks, spec, 2, save_as="silhouette", seed=0)
    constructors = (
        ("silhouette_centered", "dinov3_convnext_base"),
        ("masked_color_centered", "dinov3_vit"),
        ("masked_color_centered_contrast", "dinov3_convnext_base"),
        ("full_frame", "dinov3_convnext_base"),
    )
    for constructor, model_id in constructors:
        run = finished(
            box_a.run_embedding(
                track_a,
                tracks,
                model_id=model_id,
                constructor=constructor,
                every_n_frames=EMBED_EVERY,
                compute=compute(),
            ),
            f"embedding with {constructor}",
        )
        build.made[f"embed_{constructor}"] = run.id
    for align in ("rotate", "mirror"):
        run = finished(
            box_a.run_embedding(
                track_a,
                tracks,
                model_id="dinov3_vit",
                constructor="masked_color_centered",
                every_n_frames=EMBED_EVERY,
                compute=compute(),
                align=align,
                keypoint_run_id=build.made["kp_track_a"],
                heading="head_to_tail",
            ),
            f"embedding aligned by {align}",
        )
        build.made[f"embed_{align}"] = run.id


def clip(recording_id: str, start_s: float, end_s: float) -> dict:
    """An example clip of subject 0, as a query's settings name it."""
    return {
        "recording_id": recording_id,
        "track_id": 0,
        "start_t_ns": int(round(start_s * 1e9)),
        "end_t_ns": int(round(end_s * 1e9)),
    }


def analysis_finished(build: Build, module_id: str, config: dict, what: str) -> str:
    """Run one analysis module to the end and return its run id."""
    return finished(build.experiment.run_analysis(module_id, config), what).id


@step("analysis")
def build_analysis(build: Build) -> None:
    experiment = build.experiment
    box_a = build.made["box_a"]
    cohort = list(build.made["cohort"])

    # The same id in every recording of the cohort: each one's first tracking and
    # keypoint track run.
    locations = {
        "source_recording_ids": cohort,
        "tracking_run_id": build.made["track_a"],
    }
    build.made["locations"] = analysis_finished(
        build, "location_export", locations, "location export"
    )
    build.made["locations_keypoints"] = analysis_finished(
        build,
        "location_export",
        {**locations, "keypoint_run_id": build.made["kp_track_a"]},
        "location export with keypoints",
    )

    query_id = analysis_finished(
        build,
        "query",
        {
            "source_recording_ids": cohort,
            "embed_run_id": build.made["embed"],
            "track_id": 0,
            "method": "soft_knn",
            "method_params": {},
            "behaviors": [
                {
                    "name": "groom",
                    "examples": [clip(box_a, 0.2, 0.7)],
                    "negatives": [],
                },
                {
                    "name": "rear",
                    "examples": [clip(box_a, 1.0, 1.5)],
                    "negatives": [clip(box_a, 2.3, 2.7)],
                },
            ],
        },
        "query with soft_knn",
    )
    build.made["query"] = query_id
    query = experiment.query_run(query_id)
    behaviors = [behavior.id for behavior in query.state().behaviors]
    for behavior_id in behaviors:
        query.set_cutoff(behavior_id, QUERY_CUTOFF)
    query.name_behavior(behaviors[0], "grooming")
    removed = False
    for recording_id in cohort:
        to_review = query.review_clips(behaviors[0], recording_id)
        if to_review and not removed:
            query.take_out_clips(to_review[:1], behaviors[0])
            removed = True
        query.finish_review(behaviors[0], recording_id)
    if not removed:
        raise RuntimeError("the query kept no clip to review in any recording")
    query.bring_frame_views_current()

    clustering = {
        "source_recording_ids": cohort,
        "embed_run_id": build.made["embed"],
        "track_id": 0,
    }
    bouts_id = analysis_finished(
        build,
        "temporal_clustering",
        {
            **clustering,
            "method": "dtw_finch",
            # The clips are two seconds long: the default detector finds one bout in them.
            "method_params": {
                "detector": "speed",
                "percentile": 60.0,
                "min_len_s": 0.1,
                "window_s": 0.2,
            },
        },
        "temporal clustering with dtw_finch",
    )
    build.made["clusters_bouts"] = bouts_id
    frames_id = analysis_finished(
        build,
        "temporal_clustering",
        {**clustering, "method": "codebook_viterbi"},
        "temporal clustering with codebook_viterbi",
    )
    build.made["clusters"] = frames_id

    run = experiment.temporal_clustering_run(frames_id)
    tree = run.hierarchy()
    children = [
        int(n) for n in range(tree.n_nodes) if tree.parent[n] == tree.n_nodes - 1
    ]
    if len(children) < 2:
        raise RuntimeError("the clustering tree has no two branches to label")
    moving, still = children[0], children[1]
    run.name_nodes({moving: "moving", still: "still"})
    rows = run.node_view().clips(moving).rows()
    if len(rows) < 2:
        moving, still = still, moving
        rows = run.node_view().clips(moving).rows()
    label = "moving" if moving == children[0] else "still"
    run.take_out_clips(rows[:1], label)
    run.finish_review(moving)
    run.bring_frame_views_current()
    run.finalize()

    bouts = experiment.temporal_clustering_run(bouts_id)
    bout_tree = bouts.hierarchy()
    bouts.name_nodes({bout_tree.n_nodes - 1: "anything"})


@step("comparison")
def build_comparison(build: Build) -> None:
    experiment = build.experiment
    base = {"windows": {"kind": "whole"}, "draws": 50}
    # Each recording is a unit and treatment differs between them: a between design.
    between = {"group_by": ["treatment"], "aggregate_to": []}
    # Each animal has both treatments: a paired design.
    paired = {"group_by": ["treatment"], "aggregate_to": ["animal"]}
    nodes = {
        **base,
        "source_run_id": build.made["clusters"],
        "source": "nodes",
        # The clips are seconds long; the default floor is 30 s of member time.
        "candidate_floor_s": 0.2,
    }
    made = {
        "cmp_nodes_between": {**nodes, **between},
        "cmp_nodes_paired": {**nodes, **paired},
        "cmp_labels_paired": {
            **base,
            "source_run_id": build.made["clusters"],
            "source": "labels",
            **paired,
        },
        "cmp_locations": {
            **base,
            "source_run_id": build.made["locations"],
            "source": "locations",
            **between,
        },
        "cmp_by_subject": {
            **base,
            "source_run_id": build.made["query"],
            "source": "labels",
            "group_by": ["subject"],
            "aggregate_to": [],
        },
    }
    for key, config in made.items():
        build.made[key] = experiment.run_comparison(config).id


def stage_model_id(record: dict) -> str:
    """The model a finished distill run trained."""
    return record["stages"]["train"]["model_id"]


@step("fitting")
def build_fitting(build: Build) -> None:
    from detail.core.dataclasses import LabelingClass

    experiment = build.experiment
    box_a, box_b = recording(build, "box_a"), recording(build, "box_b")
    classes = [LabelingClass(0, "mouse", "mouse")]
    short = {"epochs": 2}

    from_run = finished(
        experiment.generate_dataset(
            "from_run",
            build.made["detection_run"],
            frame_selection={"mode": "every_n", "n": 20},
        ),
        "dataset from a run",
    )
    build.made["dataset_from_run"] = from_run.id
    labeled = finished(
        experiment.label_dataset(
            "labeled", classes, 6, source_recording_ids=[box_a.id], compute=compute()
        ),
        "labeling dataset",
    )
    build.made["dataset"] = labeled.id
    trained = finished(
        experiment.train_model(
            "detector",
            labeled.id,
            "ultralytics_yolo",
            "yolo11s-seg.pt",
            hyperparams=short,
            compute=compute(),
        ),
        "training run",
    )
    build.made["model"] = trained.id

    distill = finished(
        experiment.distill(
            "distilled",
            classes,
            6,
            source_recording_ids=[box_a.id],
            negative_prompt="feeder",
            label_compute=compute(),
            hyperparams=short,
            train_compute=compute(),
        ),
        "detector distill",
    )
    build.made["distill"] = distill.id
    distilled = stage_model_id(experiment.distill_run_record(distill.id))
    build.made["model_distilled"] = distilled
    students = finished(
        experiment.distill_keypoints(
            "student",
            detect_runs={box_a.id: build.made["kp_detect_a"]},
            n_frames=6,
            score_cutoff=0.0,
            tracking={box_a.id: build.made["track_a"]},
            hyperparams=short,
            label_compute=compute(),
            train_compute=compute(),
        ),
        "keypoint distill",
    )
    build.made["distill_keypoints"] = students.id
    student = stage_model_id(experiment.distill_run_record(students.id))
    build.made["model_student"] = student

    # The runs that read a trained model: a detection run whose weights are this
    # experiment's (with the distill's negative prompt), and a keypoint detect run by the
    # student, which places one candidate per point where dinov3_match keeps several.
    by_distilled = finished(
        box_b.run_detection(distilled, text_prompt(), compute=compute()),
        "detection with the distilled model",
    )
    build.made["detect_trained"] = by_distilled.id
    by_student = finished(
        box_a.run_keypoint_detect(build.made["detect_a"], student, compute=compute()),
        "keypoint detect with the student",
    )
    build.made["kp_detect_student"] = by_student.id

    if build.models == "stand-in":
        # Imported here, never above: importing it registers the stand-ins, which a
        # build with the real models must not do in this process.
        import stored_samples_standins

        weights = build.inputs / "lab_detector-seg.pt"
        stored_samples_standins.write_checkpoint(
            weights, {"task": "segment", "names": ["mouse", "feeder"]}
        )
    else:
        weights = experiment.dir / "models" / trained.id / "run" / "weights" / "best.pt"
    build.made["model_imported"] = experiment.import_model(
        weights,
        name="lab detector",
        made_by="stored samples",
        description="a checkpoint imported into the catalog",
    )
    build.made["model_promoted"] = experiment.promote_model(
        distilled, name="promoted detector"
    )


@step("exports")
def build_exports(build: Build) -> None:
    from detail.api.exporters import ExportScope

    experiment = build.experiment
    box_a = build.made["box_a"]
    exported(build, "recording", box_a, ["streams", "timestamps", "video", "geometry"])
    exported(
        build,
        "recording",
        box_a,
        ["clip"],
        scope=ExportScope(frames=(10, 30)),
        embed_run=build.made["embed"],
    )
    last = exported(
        build,
        "analysis_run",
        build.made["clusters"],
        ["instances", "ethogram", "frame_labels", "clips", "performance"],
    )
    build.made["export_run"] = last.id
    exported(build, "comparison", build.made["cmp_nodes_between"], ["report"])
    exported(build, "run", build.made["embedding_run"], ["vectors", "performance"])
    exported(build, "run", build.made["tracking_run"], ["tracks"])
    exported(build, "run", build.made["detection_run"], ["masks"])
    exported(
        build,
        "run",
        build.made["keypoint_track_run"],
        [
            "keypoints",
            "keypoints_dlc",
            "keypoints_sleap",
            "keypoints_nwb",
            "keypoints_video",
        ],
    )
    exported(build, "distill", build.made["distill"], ["performance"])
    # A query run's own export pins its results, as a clustering run's finish did.
    experiment.query_run(build.made["query"]).export(build.exports)


@step("tools")
def build_tools(build: Build) -> None:
    from detail.api import tools

    prompt = text_prompt(("mouse", "mouse"))
    video = build.videos / "boxB.mp4"
    record = tools.run_tool(
        "quick_segment",
        {
            "videos": [str(video)],
            "video": str(video),
            "prompts": [prompt],
            "prompt": prompt,
            "model_id": "sam3",
            "model_variant": None,
            "compute": compute(),
            "mode": "sample",
            "whole_video": False,
            "n_frames": 4,
        },
    )
    build.made["tool_run"] = record["id"]


@step("previews")
def build_previews(build: Build) -> None:
    build.experiment.build_previews(build.made["cohort"])
    recording(build, "box_a").build_preview(
        tracking_run_ids=[build.made["track_a"]], masks=True
    )


@step("notes")
def build_notes(build: Build) -> None:
    entries = {
        "experiment": "",
        "recording": build.made["box_a"],
        "run": build.made["detection_run"],
        "analysis_run": build.made["clusters"],
        "dataset": build.made["dataset"],
        "model": build.made["model"],
        "distill": build.made["distill"],
        "export_run": build.made["export_run"],
        "comparison": build.made["cmp_nodes_between"],
    }
    for kind, entry_id in entries.items():
        build.experiment.set_notes(kind, entry_id, f"A note on this {kind}.\n")


@step("settings")
def build_settings(build: Build) -> None:
    from detail.storage import credentials
    from detail.storage import roots

    # ``storage.yaml`` already holds the video root the recordings step registered and the
    # export root the exports step did; say so by failing if either is gone.
    if not roots.list_roots("video_roots") or not roots.list_roots("export_roots"):
        raise RuntimeError("storage.yaml holds no video root or no export root")
    # The public call validates a token over the network, and a build has none: the file
    # is written through the writer that call ends in, with a value that is not a token.
    credentials._write_credentials({credentials._HF_KEY: FAKE_TOKEN})


@step("queue")
def build_queue(build: Build) -> None:
    """The runs that ask the job queue for a GPU. The queue's own files are there since
    the first run of the build; :func:`leave_a_request` adds the request. Not on box_a:
    tests name the runs it holds."""
    from detail.core.dataclasses import ComputeTarget

    any_free = ComputeTarget("cuda", None, None, None, any_free_gpu=True)
    second = ComputeTarget("cuda", [1], None, None)
    prompt = text_prompt(("mouse", "mouse"))
    with contextlib.ExitStack() as after:
        if build.models == "stand-in":
            import stored_samples_standins as standins  # registered already

            os.environ[standins.SEES_GPUS_ENV] = "1"
            after.callback(os.environ.pop, standins.SEES_GPUS_ENV)
        run = build.experiment.run_processing(
            "detection",
            [build.made["box_c"], build.made["box_d"]],
            {
                "model_id": "sam3",
                "prompt": prompt,
                "compute": any_free,
                "every_n_frames": 4,
            },
        )
        finished(run, "detection on any free GPU")
        build.made["detection_any_free_gpu"] = run.id
        named = recording(build, "box_c").run_detection(
            "sam3", prompt, compute=second, every_n_frames=4
        )
        finished(named, "detection on GPU 1")
        build.made["detect_gpu_1"] = named.id


# --------------------------------------------------------------------------- #
# The older shapes
# --------------------------------------------------------------------------- #
def _read_yaml(path: Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8-sig"))


def _write_yaml(path: Path, data: dict) -> None:
    import yaml

    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        yaml.safe_dump(data, handle, sort_keys=False, allow_unicode=True)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def _copy_into(source: Path, target: Path) -> Path:
    """Copy one item's folder into a folder already claimed for the copy, without the
    files that belong to the process that made it."""
    import shutil

    shutil.copytree(
        source,
        target,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(*LOG_NAMES, "*.lock", "coordinator.pid"),
    )
    return target


def copy_analysis_run(build: Build, key: str) -> Path:
    """A copy of one analysis run under a new id; returns the copy's folder."""
    from detail.storage import analysis_runs

    root = build.experiment.dir
    new_id = analysis_runs.reserve_analysis_id(root)
    source = build.experiment.analysis_run_dir(build.made[key])
    target = _copy_into(source, source.parent / new_id)
    record = _read_yaml(target / "analysis.yaml")
    record["id"] = new_id
    _write_yaml(target / "analysis.yaml", record)
    envelope = _read_json(target / "job.json")
    envelope["job"]["job_id"] = new_id
    _write_json(target / "job.json", envelope)
    return target


def copy_comparison(build: Build, key: str) -> Path:
    """A copy of one comparison under a new id; returns the copy's folder."""
    from detail.storage import comparisons

    root = build.experiment.dir
    new_id = comparisons.next_comparison_id(root)
    source = comparisons.comparisons_dir(root) / build.made[key]
    target = _copy_into(source, source.parent / new_id)
    record = _read_yaml(target / "comparison.yaml")
    record["id"] = new_id
    _write_yaml(target / "comparison.yaml", record)
    return target


def _drop_csv_columns(path: Path, drop: Callable[[str], bool]) -> None:
    import csv

    with open(path, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    keep = [index for index, name in enumerate(rows[0]) if not drop(name)]
    with open(path, "w", encoding="utf-8", newline="") as handle:
        csv.writer(handle, lineterminator="\n").writerows(
            [row[index] for index in keep] for row in rows
        )


def older_no_negative_prompt(build: Build) -> None:
    from detail.storage import distill_runs
    from detail.storage import models

    root = build.experiment.dir
    model_id = models.next_model_id(root)
    source_model = models.model_dir(root, build.made["model_distilled"])
    model_dir = _copy_into(source_model, source_model.parent / model_id)
    model = _read_yaml(model_dir / "model.yaml")
    model["id"] = model_id
    model["name"] = "distilled before negative prompts"
    del model["negative_classes"]
    _write_yaml(model_dir / "model.yaml", model)

    distill_id = distill_runs.next_distill_id(root)
    source_run = distill_runs.distill_dir(root) / build.made["distill"]
    run_dir = _copy_into(source_run, source_run.parent / distill_id)
    record = _read_yaml(run_dir / "distill.yaml")
    record["id"] = distill_id
    record["name"] = "distilled before negative prompts"
    record["config"]["name"] = record["name"]
    del record["config"]["labeling"]["negative_prompt"]
    record["stages"]["train"]["model_id"] = model_id
    _write_yaml(run_dir / "distill.yaml", record)


#: What a comparison record gained with designs, strictness, the statistic and remainder
#: labels. A record from before them has none of these keys.
_COMPARISON_KEYS_SINCE = (
    "design",
    "design_column",
    "design_reason",
    "n_units",
    "min_units",
    "min_units_fraction",
    "ranking_measure",
    "ranking_statistic",
    "statistic",
    "verdict",
    "remainder_labels",
)


def older_comparison_before_designs(build: Build) -> None:
    folder = copy_comparison(build, "cmp_nodes_between")
    record = _read_yaml(folder / "comparison.yaml")
    for key in _COMPARISON_KEYS_SINCE:
        record.pop(key, None)
    _write_yaml(folder / "comparison.yaml", record)
    _drop_csv_columns(folder / "stats.csv", lambda name: name == "denominator_ns")


def older_comparison_no_anchor(build: Build) -> None:
    folder = copy_comparison(build, "cmp_locations")
    record = _read_yaml(folder / "comparison.yaml")
    del record["windows"]["anchor"]
    _write_yaml(folder / "comparison.yaml", record)


def older_label_origin_no_alpha(build: Build) -> None:
    from detail.storage import run_labels

    folder = copy_analysis_run(build, "clusters")
    state = _read_yaml(folder / "temporal_clustering.yaml")
    node = sorted(state["node_labels"])[0]
    state["label_origins"] = {
        node: {
            "comparison": build.made["cmp_nodes_between"],
            "kept": node,
            "relation": run_labels.KEPT,
            "column": "treatment",
            "screen": "drug_A vs saline · between",
            "text": "more time in drug_A",
        }
    }
    _write_yaml(folder / "temporal_clustering.yaml", state)


def older_location_job_before_options(build: Build) -> None:
    from detail.pipeline import location_analysis

    folder = copy_analysis_run(build, "locations")
    options = set(location_analysis.option_names())
    envelope = _read_json(folder / "job.json")
    envelope["job"] = {k: v for k, v in envelope["job"].items() if k not in options}
    _write_json(folder / "job.json", envelope)
    record = _read_yaml(folder / "analysis.yaml")
    if record.get("params"):
        record["params"] = {
            k: v for k, v in record["params"].items() if k not in options
        }
    _write_yaml(folder / "analysis.yaml", record)


def older_location_job_before_keypoints(build: Build) -> None:
    folder = copy_analysis_run(build, "locations")
    envelope = _read_json(folder / "job.json")
    del envelope["job"]["keypoint_run_ids"]
    _write_json(folder / "job.json", envelope)


def older_location_no_body(build: Build) -> None:
    folder = copy_analysis_run(build, "locations")
    for manifest_path in sorted(folder.glob("*/locations.yaml")):
        manifest = _read_yaml(manifest_path)
        manifest.pop("body_axis", None)
        manifest["columns"]["tracks"] = [
            name for name in manifest["columns"]["tracks"] if "body_" not in name
        ]
        _write_yaml(manifest_path, manifest)
        _drop_csv_columns(
            manifest_path.parent / "tracks.csv", lambda name: "body_" in name
        )


def older_location_thin_parts(build: Build) -> None:
    folder = copy_analysis_run(build, "locations")
    for manifest_path in sorted(folder.glob("*/locations.yaml")):
        manifest = _read_yaml(manifest_path)
        manifest["remove_thin_parts"] = True
        _write_yaml(manifest_path, manifest)
    record = _read_yaml(folder / "analysis.yaml")
    record["params"] = {**(record.get("params") or {}), "remove_thin_parts": True}
    _write_yaml(folder / "analysis.yaml", record)


def older_query_no_removed(build: Build) -> None:
    folder = copy_analysis_run(build, "query")
    state = _read_yaml(folder / "query.yaml")
    for behavior in state["behaviors"]:
        del behavior["removed"]
    _write_yaml(folder / "query.yaml", state)


def older_mixed_part_sizes(build: Build) -> None:
    import shutil

    import cv2

    experiment = build.experiment
    small_clip = build.inputs / "small.mp4"
    capture = cv2.VideoCapture(str(build.videos / "boxA_pm.mp4"))
    fps = capture.get(cv2.CAP_PROP_FPS)
    writer = cv2.VideoWriter(
        str(small_clip), cv2.VideoWriter_fourcc(*"mp4v"), fps, (80, 60)
    )
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            writer.write(cv2.resize(frame, (80, 60)))
    finally:
        writer.release()
        capture.release()

    prompt = text_prompt(("mouse", "mouse"))
    mixed = experiment.add_recording("mixed part sizes")
    mixed.add_video_part(build.videos / "boxA_am.mp4")
    small = experiment.add_recording("mixed part sizes, second part")
    small.add_video_part(small_clip)
    runs = {}
    for one in (mixed, small):
        finished(
            one.run_detection("sam3", prompt, compute=compute()),
            "detection for the mixed-size recording",
        )
        runs[one.id] = one.detection_runs[-1]["id"]

    # The second part and its masks are put in by hand: today's Detail refuses a part of
    # another size, and a detection run over one.
    shutil.copy2(small.dir / "video" / "part_001.mp4", mixed.dir / "video/part_002.mp4")
    stamps = "video/timestamps/generated"
    shutil.copy2(
        small.dir / stamps / "part_001.csv", mixed.dir / stamps / "part_002.csv"
    )
    record = _read_yaml(mixed.dir / "recording.yaml")
    second = dict(_read_yaml(small.dir / "recording.yaml")["video"]["files"][0])
    second.update(index=1, id="part_002", file="video/part_002.mp4")
    second["timestamps"] = {
        "generated": f"{stamps}/part_002.csv",
        "user": None,
        "active": "generated",
    }
    record["video"]["files"].append(second)
    _write_yaml(mixed.dir / "recording.yaml", record)

    from_dir = small.dir / "detections" / runs[small.id]
    to_dir = mixed.dir / "detections" / runs[mixed.id]
    shutil.copytree(from_dir / "part_001.zarr", to_dir / "part_002.zarr")
    shutil.copy2(from_dir / "parts/part_001.json", to_dir / "parts/part_002.json")
    envelope = _read_json(to_dir / "job.json")
    part = dict(_read_json(from_dir / "job.json")["parts"][0])
    part.update(id="part_002", file="video/part_002.mp4")
    envelope["parts"].append(part)
    envelope["progress"]["parts_done"] = envelope["progress"]["parts_total"] = 2
    frames = sum(entry["frames_done"] for entry in envelope["parts"])
    envelope["progress"]["frames_done"] = envelope["progress"]["frames_total"] = frames
    _write_json(to_dir / "job.json", envelope)
    experiment.delete_recording(small.id)


def older_removed_module_run(build: Build) -> None:
    from detail.storage import analysis_runs

    root = build.experiment.dir
    run_id = analysis_runs.reserve_analysis_id(root)
    folder = build.experiment.analysis_run_dir(build.made["query"]).parent / run_id
    created = "2026-11-20T12:00:00Z"
    params = {
        "embed_run_id": build.made["embed"],
        "behavior_stream": "scored",
        "matcher": "soft_knn",
        "n_examples": 3,
        "seed": 0,
    }
    _write_yaml(
        folder / "analysis.yaml",
        {
            "schema_version": 1,
            "id": run_id,
            "module_id": "query_eval",
            "recording_ids": [build.made["box_a"]],
            "status": "complete",
            "created_at": created,
            "params": params,
            "artifacts": [],
        },
    )
    _write_json(
        folder / "job.json",
        {
            "schema_version": 1,
            "status": "complete",
            "job": {
                "type": "query_eval",
                "job_id": run_id,
                "source_recording_ids": [build.made["box_a"]],
                "created_at": created,
                **params,
            },
            "progress": None,
            "error": None,
            "pid": None,
        },
    )


def _audit_some(folder: Path, drawn_at: str) -> list[str]:
    """Three audit rows on a copied query run, through the store's own writer."""
    import csv

    from detail.storage import behavior_audit

    with open(folder / "instances.csv", encoding="utf-8-sig", newline="") as handle:
        instances = list(csv.DictReader(handle))[:3]
    answers = (True, False, None)
    for row, answer in zip(instances, answers, strict=True):
        behavior_audit.append_audit(
            folder,
            row["instance_id"],
            score=float(row["score"]),
            human_label=answer,
            drawn_at=drawn_at,
            decided=True,
        )
    return sorted({row["source_label"] for row in instances})


def older_audit_before_bins(build: Build) -> None:
    folder = copy_analysis_run(build, "query")
    _audit_some(folder, "2026-11-20T12:00:00Z")


def older_audit_with_bins(build: Build) -> None:
    from detail.storage import behavior_output

    folder = copy_analysis_run(build, "query")
    fixed_at = "2026-11-25T12:00:00Z"
    labels = _audit_some(folder, fixed_at)
    _write_yaml(
        folder / behavior_output.AUDIT_BINS_FILENAME,
        {
            "schema_version": 1,
            "bins": {
                label: {"edges": [0.0, 0.25, 0.5, 0.75, 1.0], "fixed_at": fixed_at}
                for label in labels
            },
        },
    )


def older_libraries_before_the_queue_reference(build: Build) -> None:
    from detail.storage import run_facts

    folder = copy_analysis_run(build, "locations")
    path = folder / run_facts.LIBRARIES_FILENAME
    reference = _read_yaml(path)
    for member in run_facts.WAITS_MEMBERS:
        del reference[member]
    _write_yaml(path, reference)


#: The hand-made older shapes a set also holds (``--older-variants``). Each is its own
#: item, so the current shape stays in the set beside it.
OLDER_VARIANTS: tuple[OlderVariant, ...] = (
    OlderVariant(
        "no_negative_prompt",
        "distill, model_distilled",
        "a detector distill record and a model record with no negative prompt",
        older_no_negative_prompt,
    ),
    OlderVariant(
        "comparison_before_designs",
        "cmp_nodes_between",
        "a comparison record from before designs, strictness, the statistic and "
        "remainder labels, with a stats.csv that has no denominator_ns column",
        older_comparison_before_designs,
    ),
    OlderVariant(
        "comparison_no_anchor",
        "cmp_locations",
        "a comparison whose windows has no anchor",
        older_comparison_no_anchor,
    ),
    OlderVariant(
        "label_origin_no_alpha",
        "clusters",
        "a label origin with no alpha",
        older_label_origin_no_alpha,
    ),
    OlderVariant(
        "location_job_before_options",
        "locations",
        "a location-export job from before the options",
        older_location_job_before_options,
    ),
    OlderVariant(
        "location_job_before_keypoints",
        "locations",
        "a location-export job from before keypoints (no keypoint_run_ids)",
        older_location_job_before_keypoints,
    ),
    OlderVariant(
        "location_no_body",
        "locations",
        "a location export with no body columns",
        older_location_no_body,
    ),
    OlderVariant(
        "location_thin_parts",
        "locations",
        "a location export measured with thin parts removed",
        older_location_thin_parts,
    ),
    OlderVariant(
        "query_no_removed",
        "query",
        "a query behavior with no removed list",
        older_query_no_removed,
    ),
    OlderVariant(
        "mixed_part_sizes",
        "box_a",
        "a recording whose parts differ in size, with a detection run made before "
        "the check",
        older_mixed_part_sizes,
    ),
    OlderVariant(
        "removed_module_run",
        "query",
        "a run of the removed behavior-query evaluation module",
        older_removed_module_run,
    ),
    OlderVariant(
        "audit_before_bins",
        "query",
        "audit clips drawn before their label's score bins were recorded",
        older_audit_before_bins,
    ),
    OlderVariant(
        "audit_with_bins",
        "query",
        "audit clips with their label's score bins (audit.csv and audit.yaml, which "
        "today's code reads and no longer writes)",
        older_audit_with_bins,
    ),
    OlderVariant(
        "libraries_before_the_queue_reference",
        "locations",
        "a run's libraries reference from before it said where the run waits (no "
        "computer_id, queue or reads)",
        older_libraries_before_the_queue_reference,
    ),
)


# --------------------------------------------------------------------------- #
# Writing a set
# --------------------------------------------------------------------------- #
#: The folders of a build that a set holds.
SET_FOLDERS = ("machine", "workspace", "exports", "videos")


def set_files(out: Path) -> list[Path]:
    """Every file of a build that goes into a set, sorted: the set's folders without logs."""
    files = []
    for folder in SET_FOLDERS:
        root = out / folder
        if root.is_dir():
            files.extend(
                path
                for path in root.rglob("*")
                if path.is_file()
                and path.name not in LOG_NAMES
                and not copied_code(path.relative_to(out).as_posix())
                and not queue_leftover(path.relative_to(out).as_posix())
            )
    return sorted(files)


#: The copies of Detail's code the build's runs started from, in a build's ``machine/``.
COPIES_FOLDER = "machine/config/code/"
#: What a set keeps of a copy: its two facts files, which are stored data. The package
#: itself is Detail's own code, megabytes of it, and is in the repository already.
_COPY_FACTS = "/detail/_copy/"


def copied_code(relative: str) -> bool:
    """Whether a file of a build is a copy's package file: left out of a set.

    ``<copies>/<computer>/<key>/detail/**`` but the two facts files under ``_copy/``, and
    what a copy being made or removed leaves. The in-use files and ``code.lock`` beside
    the copies stay.
    """
    if not relative.startswith(COPIES_FOLDER):
        return False
    _computer, _, inside = relative[len(COPIES_FOLDER) :].partition("/")
    top, _, below = inside.partition("/")
    if top.startswith("."):
        return True  # a staged or a half-removed copy
    return below.startswith("detail/") and _COPY_FACTS not in f"/{below}"


#: The job queue's folders, one per computer, in a build's ``machine/``.
QUEUE_FOLDER = "machine/config/queue/"


def queue_leftover(relative: str) -> bool:
    """Whether a file of a build is in the job queue's folder and left out of a set.

    A set holds the queue's stored data: ``queue.json``, ``queue_id.yaml`` and the
    request files. Its log and lock files are not data, ``queue.prev.json`` can hold an
    entry, which names folders of the computer that built it, and a launch's saved
    environment (``env/``) is the user's own.
    """
    if not relative.startswith(QUEUE_FOLDER):
        return False
    _computer, _, inside = relative[len(QUEUE_FOLDER) :].partition("/")
    return inside not in ("queue.json", "queue_id.yaml") and not (
        inside.startswith("requests/") and inside.endswith(".json")
    )


def folder_spellings(folder: Path) -> list[str]:
    """The ways a folder is written in a text file, longest first: its native spelling,
    that spelling with each backslash doubled (as JSON and quoted YAML write one), and its
    POSIX spelling."""
    native = str(folder)
    spellings = {native, native.replace("\\", "\\\\"), folder.as_posix()}
    return sorted(spellings, key=len, reverse=True)


def replace_build_folder(out: Path) -> int:
    """Put ``PLACEHOLDER`` where the build folder stands in every text file of the set, and
    in every text member of an archive it holds (``place.ARCHIVE_SUFFIXES``).

    Some files hold a path on the building computer on purpose (``storage.yaml``'s roots,
    a tool run's source video, an exported archive's video roots). Returns how many files
    changed.
    """
    from tests.stored_samples import place

    spellings = [s.encode("utf-8") for s in folder_spellings(out)]

    def replace(text: bytes) -> bytes:
        for spelling in spellings:
            text = text.replace(spelling, PLACEHOLDER.encode("utf-8"))
        return text

    changed = 0
    for path in set_files(out):
        data = path.read_bytes()
        replaced = place.rewrite_texts(path.name, data, replace)
        if replaced != data:
            path.write_bytes(replaced)
            changed += 1
    return changed


def machine_text(out: Path) -> dict[str, str]:
    """What no text file of a set may hold, as ``{text: what it is}``."""
    forbidden = {}
    for spelling in folder_spellings(out):
        forbidden[spelling] = "the build folder"
    for spelling in folder_spellings(Path.home()):
        forbidden[spelling] = "the user's home folder"
    forbidden[sys.executable] = "the Python interpreter's path"
    forbidden[socket.gethostname()] = "this computer's name"
    return {text: what for text, what in forbidden.items() if text}


def scan_set(out: Path, forbidden: dict[str, str]) -> list[str]:
    """Every line of a text file of the set, or of a text member of an archive it holds,
    that holds a forbidden text, as ``<file>[!<member>]:<line>: holds <what>``."""
    from tests.stored_samples import place

    found = []
    for path in set_files(out):
        relative = path.relative_to(out).as_posix()
        for where, data in place.texts(relative, path.read_bytes()):
            for number, line in enumerate(data.decode("utf-8").splitlines(), start=1):
                for text, what in forbidden.items():
                    if text in line:
                        found.append(f"{where}:{number}: holds {what}")
    return found


def check_size(files: int, zip_bytes: int) -> None:
    """Refuse a set over either limit.

    Raises:
        ValueError: The set has more than ``MAX_FILES`` files or its zip is larger than
            ``MAX_ZIP_BYTES``.
    """
    if files > MAX_FILES:
        raise ValueError(
            f"the set has {files} files; a set holds at most {MAX_FILES}. Make the "
            "samples smaller, not the limit larger"
        )
    if zip_bytes > MAX_ZIP_BYTES:
        raise ValueError(
            f"the set's zip is {zip_bytes} bytes; a set is at most {MAX_ZIP_BYTES}. "
            "Make the samples smaller, not the limit larger"
        )


def write_zip(out: Path, zip_path: Path) -> int:
    """Zip the set's files with fixed dates, in sorted order; returns how many files."""
    import zipfile

    files = set_files(out)
    with zipfile.ZipFile(
        zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=9
    ) as archive:
        for path in files:
            info = zipfile.ZipInfo(
                path.relative_to(out).as_posix(), date_time=(1980, 1, 1, 0, 0, 0)
            )
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, path.read_bytes(), compresslevel=9)
    return len(files)


def write_set(out: Path, set_name: str, plan: list[str], models: str) -> Path:
    """Write ``tests/stored_samples/<set_name>.zip`` and its manifest from a finished build.

    Raises:
        FileExistsError: The set exists. A set is frozen: a change adds a new set.
        ValueError: A text file still holds a path or name of this computer, or the set is
            over a size limit.
    """
    import hashlib

    import yaml

    from detail.core import buildinfo

    zip_path = SETS_DIR / f"{set_name}.zip"
    manifest_path = SETS_DIR / f"{set_name}.yaml"
    for path in (zip_path, manifest_path):
        if path.exists():
            raise FileExistsError(
                f"{path} exists; a committed set is never rebuilt, so a change to "
                "what Detail writes adds a new set under a new name"
            )
    forbidden = machine_text(out)
    replace_build_folder(out)
    found = scan_set(out, forbidden)
    if found:
        raise ValueError(
            "the set would hold text from this computer:\n  " + "\n  ".join(found)
        )
    SETS_DIR.mkdir(parents=True, exist_ok=True)
    files = write_zip(out, zip_path)
    data = zip_path.read_bytes()
    try:
        check_size(files, len(data))
    except ValueError:
        zip_path.unlink()
        raise
    manifest = {
        "schema_version": 1,
        "set": set_name,
        "built_with": buildinfo.build_info().label(),
        "commit": buildinfo.head_sha(),
        "models": models,
        "placeholder": PLACEHOLDER,
        "plan": list(plan),
        "files": files,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as handle:
        yaml.safe_dump(manifest, handle, sort_keys=False, allow_unicode=True)
    return zip_path


# --------------------------------------------------------------------------- #
# Running a build
# --------------------------------------------------------------------------- #
def run_plan(build: Build) -> list[str]:
    """Run every step of ``SAMPLE_PLAN`` in order; returns the ids it ran."""
    missing = [s.id for s in SAMPLE_PLAN if s.id not in _STEP_FUNCTIONS]
    if missing:
        raise RuntimeError(f"SAMPLE_PLAN steps with no function: {missing}")
    ran = []
    for plan_step in SAMPLE_PLAN:
        started = time.monotonic()
        print(f"[{plan_step.id}] {plan_step.summary}", flush=True)
        _STEP_FUNCTIONS[plan_step.id](build)
        print(f"[{plan_step.id}] done in {time.monotonic() - started:.1f}s", flush=True)
        ran.append(plan_step.id)
    return ran


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", required=True, type=Path, help="an empty folder")
    parser.add_argument("--models", choices=("stand-in", "real"), default="stand-in")
    parser.add_argument("--set", dest="set_name", default=None)
    parser.add_argument(
        "--older-variants",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="also add the hand-made older shapes (on with --set or --save-shapes)",
    )
    parser.add_argument(
        "--save-shapes",
        action="store_true",
        help="also write the saved shape of each format's newest ShapeChange under "
        "tests/stored_samples/shapes/ (DESIGN_PLAN.md section 2)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        print(f"error: {out} is not empty", file=sys.stderr)
        return 2
    isolate_machine(out, args.models)
    register_models()
    from detail.storage import code_copies

    # One copy of Detail's code for the whole build, held until the set is zipped, as
    # the test session holds one: every run of the build starts from it, and the set
    # holds its facts files and the build's own in-use file (DESIGN_PLAN.md §28).
    with code_copies.for_launch():
        return _build(args, out)


#: How long the build waits for its job queue to finish and its scheduler to exit. A
#: scheduler exits 30 s after its queue is empty (``SCHEDULER_IDLE_EXIT_S``).
QUEUE_SETTLE_S = 180.0


def let_the_queue_settle(
    timeout_s: float = QUEUE_SETTLE_S, poll_s: float = 0.5
) -> None:
    """Wait until the build's job queue holds no entry, no request and no saved
    environment, and its scheduler has exited.

    Every run of the build goes through the job queue, and the scheduler outlives the
    run that started it: it deletes an entry's saved environment when the entry leaves,
    and exits a while after the queue is empty. Until then the build's folder still
    changes under whoever reads it: a file listed for the set was gone before it was
    read, and the samples check failed for it in CI, where the scheduler was still
    running when the build ended.

    Raises:
        RuntimeError: the queue has not settled after ``timeout_s``.
    """
    from detail.storage import queue_store

    deadline = time.monotonic() + timeout_s
    while True:
        folder = queue_store.queue_dir(create=False)
        if not folder.is_dir():
            return  # nothing went through the queue
        queue = queue_store.read_queue() or {}
        env = folder / queue_store.ENV_DIRNAME
        busy = (
            bool(queue.get("entries"))
            or bool(queue_store.request_paths())
            or (env.is_dir() and any(env.iterdir()))
            or queue_store.scheduler_alive()
        )
        if not busy:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"the build's job queue had not settled after {timeout_s:.0f} s: "
                f"{len(queue.get('entries') or [])} entries, scheduler running: "
                f"{queue_store.scheduler_alive()} ({folder})"
            )
        time.sleep(poll_s)


def leave_a_request() -> None:
    """Leave one request in the queue's folder, a pause, that no scheduler applies.

    Its lock is held meanwhile, as a scheduler holds it, so the sender starts none: a
    scheduler would apply the request and delete it. The file of the queue's state
    before its last write goes: it can still hold an entry, so no set holds it, and a
    build is compared with what a set holds (``scripts/check_stored_samples.py``).
    """
    from detail.core import atomic
    from detail.storage import queue_store

    lock = queue_store.queue_dir() / queue_store.SCHEDULER_LOCK_FILENAME
    with atomic.file_lock(lock):
        (lock.parent / queue_store.QUEUE_PREV_FILENAME).unlink(missing_ok=True)
        queue_store.send_request("pause_queue")


def _build(args: argparse.Namespace, out: Path) -> int:
    """Run the plan in ``out`` and write what ``args`` asks for; the exit status."""
    build = Build(out=out, models=args.models)
    started = time.monotonic()
    plan = run_plan(build)
    # Which id each step's items got, for a person reading the build. Not part of a set.
    (out / "made.json").write_text(
        json.dumps(build.made, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    older = args.older_variants
    if older is None:
        older = args.set_name is not None or args.save_shapes
    if older:
        for variant in OLDER_VARIANTS:
            print(f"[older: {variant.id}] {variant.stands_for}", flush=True)
            variant.make(build)
    let_the_queue_settle()
    leave_a_request()
    files = set_files(out)
    size = sum(path.stat().st_size for path in files)
    print(
        f"built in {time.monotonic() - started:.1f}s under {out}: "
        f"{len(files)} files, {size} bytes",
        flush=True,
    )
    if args.set_name is not None:
        try:
            zip_path = write_set(out, args.set_name, plan, args.models)
        except (FileExistsError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        print(f"wrote {zip_path} ({zip_path.stat().st_size} bytes)", flush=True)
    if args.save_shapes:
        from tests.stored_samples import shapes

        try:
            written = shapes.save_shapes(out)
        except FileExistsError as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        print(
            f"wrote {len(written)} saved shapes under {shapes.SHAPES_DIR}", flush=True
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
