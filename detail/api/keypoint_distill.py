"""Distill keypoints (§12 *Distill keypoints*): the API behind ``Experiment.keypoint_dataset``
and ``Experiment.distill_keypoints``, delegated to the way ``api/keypoints.py`` is.

A keypoint distill is the keypoint twin of the SAM3 → YOLO distill: one durable run of
``kind: keypoints`` whose stages are **label → train → register**, on the same detached
coordinator, the same record store and the same run page. Only the stage bodies differ: the
label stage is ``pipeline/keypoint_dataset.py``, training is the §12 trainer unchanged on a
``-pose`` base, and register promotes the student as ``<name> <distill_NNN>`` with
``role: keypoints``, its skeleton copy, the weights' hash and its teacher, so the keypoint
method picker can offer it.

**One of two teachers, both raw** (§12; no smoothing over time, the user's decision
2026-10-09): finished ``keypoint_detect`` runs (``detect_runs=``), or the patch
method itself (``example_set=`` + ``tracking=``), run on the sampled frames. The patch teacher
is resolved and **copied at launch** (the example-set snapshot keypoint detect records, the
method's settings, the tracking runs), so the label stage teaches from what was checked even if
the set is edited afterwards.

Either teacher's instances are **unassigned** (§26, revised 2026-10-21) and are given to the
subjects of a tracking run by §26 *Assignment*'s function, so both teacher records carry
``tracking_runs`` (``{recording_id: tracking run id}``) and the assignment's ``match``
settings. A detect-run teacher's tracking run is resolved the way keypoint track resolves its
own: the one complete tracking run on the detect run's detection run, or the one ``tracking=``
names; several and none named is refused, naming them.

Every defaulted input is resolved here and written into the job (Tenet 9): the score cut-off
comes from the teacher's method when the caller leaves it unset (its ``score_spec``'s
``distill_default()``: 0.6 for the patch method). A method with none refuses rather than
guesses, and so do detect-run teachers whose methods' defaults differ
(``core.keypoints.shared_distill_default``): never the first run's.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

from detail.api.queue import EXAMPLE_SET_INPUT
from detail.api.queue import RECORDING_INPUT
from detail.configs.keypoint_dataset import KeypointDatasetConfig
from detail.core import codefiles
from detail.core import gpus
from detail.core.dataclasses import JobStatus
from detail.core.keypoints import KeypointDatasetJob, shared_distill_default
from detail.core.registries import KEYPOINT_MODELS, TRAINERS
from detail.core.utils import default_compute, resolve_compute, utc_timestamp
from detail.models.session import release_dropped_model
from detail.storage import datasets as datasets_store
from detail.storage import code_copies
from detail.storage import distill_runs as distill_store
from detail.storage import experiment as experiment_store
from detail.storage import experiment_lock
from detail.storage import models as models_store
from detail.storage import recording as recording_store
from detail.storage.keypoint_runs import KeypointDetectRun

if TYPE_CHECKING:
    from detail.api.experiment import Experiment

#: The base checkpoint a keypoint distill trains from unless told otherwise (§12).
DEFAULT_POSE_BASE = "yolo11s-pose.pt"
KIND = "keypoints"
STAGES = ("label", "train", "register")


def _resolve_runs(
    experiment: "Experiment", refs, *, field: str, what: str, first: str
) -> dict[str, str]:
    """``{recording_id: run id}`` of one kind of complete run (``field`` in recording.yaml),
    from recording names or ids, each with a run id or ``None`` for the recording's only one.
    """
    pairs = (
        {ref: None for ref in refs}
        if isinstance(refs, (list, tuple))
        else dict(refs or {})
    )
    if not pairs:
        raise ValueError(f"a keypoint dataset needs at least one {what}")
    names = experiment.recording_names()
    out: dict[str, str] = {}
    for ref, run_id in pairs.items():
        recording = experiment.resolve_recording(ref)
        data = recording_store.read_recording(recording.dir)
        complete = [
            str(r["id"])
            for r in recording_store.run_entries(data, field)
            if str(r.get("status", "complete")) == "complete"
        ]
        name = names.get(recording.id, recording.id)
        if run_id:
            if str(run_id) not in complete:
                raise ValueError(
                    f"recording {name!r} has no complete {what} {run_id!r}; "
                    f"it has {complete or 'none'}"
                )
            out[recording.id] = str(run_id)
            continue
        if not complete:
            raise ValueError(f"recording {name!r} has no complete {what}; {first}")
        if len(complete) > 1:
            raise ValueError(
                f"recording {name!r} has {len(complete)} {what}s "
                f"({', '.join(complete)}); say which one to use"
            )
        out[recording.id] = complete[0]
    return out


def resolve_detect_runs(experiment: "Experiment", detect_runs) -> dict[str, str]:
    """``{recording_id: keypoint_detect run id}`` from recording names or ids, each with a run
    id or ``None`` for the recording's only complete one.

    Raises:
        KeyError: An unknown recording reference.
        ValueError: A recording with no complete detect run, several and none named, or a
            named run that is not complete.
    """
    return _resolve_runs(
        experiment,
        detect_runs,
        field="keypoint_detect_runs",
        what="keypoint detect run",
        first="run keypoint detect on it first",
    )


def resolve_tracking_runs(experiment: "Experiment", tracking) -> dict[str, str]:
    """``{recording_id: tracking run id}`` for the patch-method teacher: the tracking runs
    whose boxes (and masks) it is given, from recording names or ids, each with a run id or
    ``None`` for the recording's only complete one.

    Raises:
        KeyError: An unknown recording reference.
        ValueError: A recording with no complete tracking run, several and none named, or a
            named run that is not complete.
    """
    return _resolve_runs(
        experiment,
        tracking,
        field="tracking_runs",
        what="tracking run",
        first="run detection and tracking on it first",
    )


def _default_match() -> dict:
    """The assignment's settings a teacher records (§26 *Assignment*; policy, not
    measured). Resolved here so the record says what assigned its labels (Tenet 9)."""
    from detail.pipeline import pose_match

    return {
        "min_inside": float(pose_match.DEFAULT_MIN_INSIDE),
        "mask_grow": float(pose_match.DEFAULT_MASK_GROW),
    }


def _tracking_on(data: dict, detection_run_id: str) -> list[str]:
    """The complete tracking runs of a recording built on one detection run."""
    return [
        str(r["id"])
        for r in recording_store.run_entries(data, "tracking_runs")
        if str(r.get("status", "complete")) == "complete"
        and str(r.get("detection_run_id")) == str(detection_run_id)
    ]


def resolve_detect_tracking(
    experiment: "Experiment", detect_runs: dict[str, str], tracking=None
) -> dict[str, str]:
    """``{recording_id: tracking run id}``: per detect run, the tracking run whose subjects
    its instances are given to — the one ``tracking`` names for the recording (recording
    names or ids → run id), else the one complete tracking run on the detect run's detection
    run (§26: never "the first", which would assign differently tomorrow).

    Raises:
        ValueError: A named tracking run that is not complete or not on the detect run's
            detection run; none on it; several and none named.
    """
    named: dict[str, str] = {}
    if isinstance(tracking, dict):
        for ref, run_id in tracking.items():
            if run_id:
                named[experiment.resolve_recording(ref).id] = str(run_id)
    names = experiment.recording_names()
    out: dict[str, str] = {}
    for recording_id, detect_run_id in detect_runs.items():
        recording_dir = experiment_store.recording_path(experiment.dir, recording_id)
        detection_run_id = KeypointDetectRun(
            recording_dir, detect_run_id
        ).detection_run_id
        on = _tracking_on(
            recording_store.read_recording(recording_dir), detection_run_id
        )
        name = names.get(recording_id, recording_id)
        where = (
            f"detection run {detection_run_id!r} (the one keypoint detect run "
            f"{detect_run_id!r} read)"
        )
        if recording_id in named:
            if named[recording_id] not in on:
                raise ValueError(
                    f"recording {name!r} has no complete tracking run "
                    f"{named[recording_id]!r} on {where}; it has {on or 'none'}"
                )
            out[recording_id] = named[recording_id]
            continue
        if not on:
            raise ValueError(
                f"recording {name!r} has no complete tracking run on {where}: a detect "
                "run's poses are given to a tracking run's subjects; run tracking first"
            )
        if len(on) > 1:
            raise ValueError(
                f"recording {name!r} has {len(on)} complete tracking runs on {where} "
                f"({', '.join(on)}); say which one to assign the poses to (tracking=)"
            )
        out[recording_id] = on[0]
    return out


def _resolve_detect_teacher(experiment: "Experiment", detect_runs, tracking) -> dict:
    """The detect-run teacher, checked: the runs (one skeleton across them), the tracking
    run per recording their instances are assigned to, the assignment's settings, and the
    library skeleton the runs' copy came from (``skeleton_ref``).

    The ref is what keeps the skeleton listed as used once the detect runs are deleted: the
    dataset and the student record it, as they do for the patch-method teacher. Taken from the
    first run whose ref holds the runs' own skeleton; absent when none does (a bare skeleton).
    """
    resolved = resolve_detect_runs(experiment, detect_runs)
    digest = None
    refs = []
    for recording_id, run_id in resolved.items():
        recording_dir = experiment_store.recording_path(experiment.dir, recording_id)
        run = KeypointDetectRun(recording_dir, run_id)
        this = run.skeleton.digest()
        if digest is not None and this != digest:
            raise ValueError(
                f"keypoint detect run {run_id!r} of {recording_id!r} has a different "
                "skeleton from the other teachers; a dataset teaches one skeleton"
            )
        digest = this
        refs.append(run.meta.get("skeleton_ref") or {})
    skeleton_ref = next(
        (dict(r) for r in refs if isinstance(r, dict) and r.get("digest") == digest),
        None,
    )
    teacher = {
        "kind": "keypoint_detect",
        "detect_runs": resolved,
        "tracking_runs": resolve_detect_tracking(experiment, resolved, tracking),
        "match": _default_match(),
    }
    if skeleton_ref is not None:
        teacher["skeleton_ref"] = skeleton_ref
    return teacher


def _resolve_patch_teacher(
    experiment: "Experiment",
    example_set: str,
    tracking,
    model_id: str,
    model_variant: str | None,
    label_compute,
    settings: dict | None = None,
):
    """The patch-method teacher, checked and copied the way keypoint detect's ``validate``
    checks and records it (``keypoint_detect.resolve_method``): the set runnable, the method
    installed and able to run on ``label_compute``, the example-set snapshot, the settings.
    ``settings`` are keypoint detect's method settings (``decode`` / ``side_rule`` /
    ``crop_px``); one left out is the method's own default, as on a detect run.
    """
    from detail.core.protocols import ModelNotReadyError
    from detail.pipeline.keypoint_detect import METHOD_SETTINGS, resolve_method

    cls = KEYPOINT_MODELS.get(model_id)
    if cls is None or not getattr(cls, "needs_examples", False):
        learners = sorted(
            m for m, c in KEYPOINT_MODELS.items() if getattr(c, "needs_examples", False)
        )
        raise ValueError(
            f"the patch-method teacher is a method that learns from an example set; "
            f"{model_id!r} is not one (available: {learners})"
        )
    unknown = sorted(set(settings or {}) - set(METHOD_SETTINGS))
    if unknown:
        raise ValueError(
            f"unknown method setting(s) {unknown}; the settings are {list(METHOD_SETTINGS)}"
        )
    if not tracking:
        raise ValueError(
            "the patch-method teacher needs the tracking runs whose boxes it labels "
            "(tracking: recording names, or {recording: tracking run})"
        )
    tracking_runs = resolve_tracking_runs(experiment, tracking)
    method = {
        "model_id": model_id,
        "model_variant": model_variant,
        "example_set_id": example_set,
        **{name: (settings or {}).get(name) for name in METHOD_SETTINGS},
    }
    try:
        compute = resolve_method(experiment.dir, method, label_compute)
    except ModelNotReadyError as exc:
        # The model's own message already says where to install it.
        raise ValueError(f"{model_id!r} is not ready to run: {exc}") from exc
    teacher = {
        "kind": "model",
        "model_id": model_id,
        "model_variant": method["model_variant"],
        "settings": {name: method[name] for name in METHOD_SETTINGS},
        "example_set": method["example_set"],
        "skeleton": method["skeleton"],
        "skeleton_ref": method.get("skeleton_ref"),
        "tracking_runs": tracking_runs,
        "match": _default_match(),
    }
    return teacher, compute


def teacher_info(
    experiment: "Experiment", recording_id: str, detect_run_id: str
) -> dict:
    """What a form shows about a teacher detect run: its ``method``, its
    score's ``meaning`` / ``low`` / ``high``, its ``default_cutoff`` (``None`` when the method
    sets none) and ``distill_cutoff``, the cut-off a distill teaches at when none is given
    (``score_spec.distill_default()``, ``None`` when the method sets none), the
    ``example_set`` (``{id, name}``) the detect run learned from, or None,
    its ``detection_run_id`` and the ``tracking_run_ids`` its poses can be assigned to (the
    complete tracking runs on that detection run; the teacher needs exactly one, or one
    named). Reads three small records; off the UI thread in a loop over runs."""
    recording_dir = experiment_store.recording_path(experiment.dir, recording_id)
    run = KeypointDetectRun(recording_dir, detect_run_id)
    detect = run.meta
    model_id = detect["model_id"]
    from detail.models.resolve import keypoint_method_class

    cls = keypoint_method_class(experiment.dir, model_id)
    spec = None if cls is None else cls.score_spec
    examples = detect.get("example_set") or None
    return {
        "method": str(model_id),
        "default_cutoff": None if spec is None else spec.default_cutoff,
        "distill_cutoff": None if spec is None else spec.distill_default(),
        "meaning": None if spec is None else spec.meaning,
        "low": None if spec is None else spec.low,
        "high": None if spec is None else spec.high,
        "example_set": (
            None
            if examples is None
            else {"id": examples.get("id"), "name": examples.get("name")}
        ),
        "detection_run_id": run.detection_run_id,
        "tracking_run_ids": _tracking_on(
            recording_store.read_recording(recording_dir), run.detection_run_id
        ),
    }


def resolve_teacher(
    experiment: "Experiment",
    detect_runs=None,
    *,
    example_set: str | None = None,
    tracking=None,
    model_id: str = "dinov3_match",
    model_variant: str | None = None,
    label_compute=None,
    settings: dict | None = None,
):
    """``(teacher, compute)`` from the same keywords :func:`distill_keypoints` takes, checked:
    ``{kind: keypoint_detect, detect_runs, tracking_runs, match}`` (one skeleton across them;
    ``tracking`` optionally names each recording's tracking run; compute None) or the patch
    method's resolved copy and the compute it runs on. What :func:`keypoint_test` runs.

    Raises:
        ValueError: No teacher or two; a detect-run or patch-teacher refusal (see
            :func:`plan_keypoint_dataset`).
    """
    if (detect_runs is None) == (example_set is None):
        raise ValueError(
            "give one teacher: detect_runs (finished keypoint detect runs), or example_set "
            "with tracking (the patch method run on the sampled frames)"
        )
    if example_set is not None:
        return _resolve_patch_teacher(
            experiment,
            example_set,
            tracking,
            model_id,
            model_variant,
            label_compute,
            settings,
        )
    if settings:
        raise ValueError(
            "method settings are for the patch-method teacher; a detect-run teacher's "
            "settings are the ones its run recorded"
        )
    return _resolve_detect_teacher(experiment, detect_runs, tracking), label_compute


def keypoint_test(
    experiment: "Experiment",
    detect_runs=None,
    *,
    example_set: str | None = None,
    tracking=None,
    model_id: str = "dinov3_match",
    model_variant: str | None = None,
    label_compute=None,
    settings: dict | None = None,
    n_frames: int = 12,
    seed: int = 0,
    every_n_frames: int = 1,
    exclude_audit_s: float = 1.0,
    progress=None,
):
    """Test a teacher before a distill (*Test cut-off…* / *Test keypoints…*): about
    ``n_frames`` frames drawn the way the distill would, the teacher's placements on them, and
    the held-out check against the example clicks. Writes nothing; ``seed`` draws another
    sample. ``settings`` are the patch method's ``decode`` / ``side_rule`` / ``crop_px``, so
    the detect form's *Test keypoints…* places points the way its run will. Returns
    ``pipeline.keypoint_preview.TeacherTest``.

    Raises:
        ValueError: What :func:`resolve_teacher` refuses, or no frame to test on.
        GpuMemoryError: The teacher's model ran out of memory on an NVIDIA GPU; it
            carries the GPU's number, as ``nvidia-smi`` shows it.
    """
    from detail.pipeline.keypoint_preview import run_teacher_test

    teacher, compute = resolve_teacher(
        experiment,
        detect_runs,
        example_set=example_set,
        tracking=tracking,
        model_id=model_id,
        model_variant=model_variant,
        label_compute=label_compute,
        settings=settings,
    )
    try:
        return run_teacher_test(
            experiment.dir,
            teacher,
            compute=compute,
            n_frames=n_frames,
            seed=seed,
            every_n_frames=every_n_frames,
            exclude_audit_s=exclude_audit_s,
            progress=progress,
        )
    finally:
        # The teacher was loaded in this process and the test has let go of it. That
        # alone does not reliably free it or hand its memory back (``models/session.py``):
        # measured on DINOv3 ViT-L with no collection since the load, 1.16 GB stayed on
        # the GPU, and torch kept the rest reserved.
        release_dropped_model()


def plan_keypoint_dataset(
    experiment: "Experiment",
    name: str,
    detect_runs=None,
    n_frames: int | None = None,
    *,
    val_split: float = 0.15,
    score_cutoff: float | None = None,
    exclude_audit_s: float = 1.0,
    every_n_frames: int = 1,
    example_set: str | None = None,
    tracking=None,
    model_id: str = "dinov3_match",
    model_variant: str | None = None,
    label_compute=None,
    settings: dict | None = None,
    teacher: dict | None = None,
):
    """Everything a label stage needs, checked and resolved: ``(config, teacher, cutoff,
    compute)``. ``teacher`` is ``{kind: keypoint_detect, detect_runs, tracking_runs, match}``
    (one skeleton across the runs) or the patch method's resolved copy (``kind: model``);
    ``compute`` is where a patch teacher runs (None for detect runs, which need no compute).

    Exactly one teacher: ``detect_runs`` (with ``tracking`` optionally naming the tracking run
    each recording's poses are assigned to), **or** ``example_set`` with ``tracking`` (the
    patch method, ``model_id``), **or** an already-resolved ``teacher`` (a distill record
    replaying what it checked at launch).

    Raises:
        ValueError: An empty name, a config outside its bounds, no teacher or two, teacher runs
            with different skeletons, an unrunnable example set or an uninstalled method, or
            no cut-off (none was given, and a teacher's method sets no default or the
            detect-run teachers' methods set different ones).
    """
    if not str(name).strip():
        raise ValueError("a keypoint dataset needs a name")
    given = [
        detect_runs is not None,
        example_set is not None,
        teacher is not None and teacher.get("kind") == "model",
    ]
    if sum(given) != 1:
        raise ValueError(
            "give one teacher: detect_runs (finished keypoint detect runs), or example_set "
            "with tracking (the patch method run on the sampled frames)"
        )
    if settings and example_set is None:
        raise ValueError(
            "method settings are for the patch-method teacher given by example_set; a "
            "detect-run teacher's settings are the ones its run recorded, and a resolved "
            "teacher carries its own"
        )
    cfg = KeypointDatasetConfig.model_validate(
        {
            "n_frames": n_frames,
            "val_split": val_split,
            "score_cutoff": score_cutoff,
            "exclude_audit_s": exclude_audit_s,
            "every_n_frames": every_n_frames,
        }
    )
    if detect_runs is None:
        if teacher is None:
            teacher, compute = _resolve_patch_teacher(
                experiment,
                example_set,
                tracking,
                model_id,
                model_variant,
                label_compute,
                settings,
            )
        else:
            from detail.core.dataclasses import ComputeTarget

            compute = (
                label_compute
                if label_compute is not None
                else (
                    ComputeTarget.from_dict(teacher["compute"])
                    if teacher.get("compute")
                    else default_compute(
                        KEYPOINT_MODELS[teacher["model_id"]].supported_backends
                    )
                )
            )
        cutoff = cfg.score_cutoff
        if cutoff is None:
            cls = KEYPOINT_MODELS.get(teacher["model_id"])
            cutoff = None if cls is None else cls.score_spec.distill_default()
        if cutoff is None:
            raise ValueError(
                f"{teacher['model_id']} sets no default score cut-off; pass score_cutoff "
                "(a point scored below it is taught as not visible)"
            )
        return cfg, teacher, float(cutoff), compute
    cfg = KeypointDatasetConfig.model_validate(
        {
            "n_frames": n_frames,
            "val_split": val_split,
            "score_cutoff": score_cutoff,
            "exclude_audit_s": exclude_audit_s,
            "every_n_frames": every_n_frames,
        }
    )
    teacher = _resolve_detect_teacher(experiment, detect_runs, tracking)
    cutoff = cfg.score_cutoff
    if cutoff is None:
        rows = [
            teacher_info(experiment, recording_id, run_id)
            for recording_id, run_id in teacher["detect_runs"].items()
        ]
        cutoff, why = shared_distill_default(
            {row["method"]: row["distill_cutoff"] for row in rows}
        )
        if cutoff is None:
            raise ValueError(
                f"no default score cut-off to teach at: {why}; pass score_cutoff (a point "
                "scored below it is taught as not visible)"
            )
    return cfg, teacher, float(cutoff), None


def teacher_inputs(teacher: dict) -> list[dict]:
    """What a keypoint dataset reads, as a queue step's ``inputs`` name it
    (``DESIGN_PLAN.md`` §6 *What waits is protected from deletion*): each recording's
    keypoint detect run, when the teacher is detect runs; the tracking run its poses are
    assigned to; the example set the patch method labels from, whose frames are read
    from the set when the job starts; and each of those recordings itself, whose video
    the dataset's frames are cut from."""
    detect_runs = teacher.get("detect_runs") or {}
    tracking_runs = teacher.get("tracking_runs") or {}
    reads = [
        {"recording_id": recording_id, "module_id": "keypoint_detect", "run_id": run_id}
        for recording_id, run_id in detect_runs.items()
        if run_id
    ]
    reads += [
        {"recording_id": recording_id, "module_id": "tracking", "run_id": run_id}
        for recording_id, run_id in tracking_runs.items()
        if run_id
    ]
    set_id = (teacher.get("example_set") or {}).get("id")
    if set_id:
        reads.append(
            {"recording_id": None, "module_id": EXAMPLE_SET_INPUT, "run_id": set_id}
        )
    reads += [
        {
            "recording_id": recording_id,
            "module_id": RECORDING_INPUT,
            "run_id": recording_id,
        }
        for recording_id in dict.fromkeys([*detect_runs, *tracking_runs])
    ]
    return reads


def _reserve_keypoint_dataset(
    experiment: "Experiment", name: str, cfg, teacher: dict, cutoff: float, compute
) -> KeypointDatasetJob:
    """Claim a keypoint dataset's id and write its record, ``pending``, so the dataset
    is discoverable before its worker runs; the runner's completion write is the full
    record and always lands last. Returns the job."""
    by_model = teacher["kind"] == "model"
    dataset_id = datasets_store.next_dataset_id(experiment.dir)
    job = KeypointDatasetJob(
        job_id=dataset_id,
        dataset_id=dataset_id,
        name=str(name).strip(),
        teacher=dict(teacher),
        compute=compute,
        n_frames=cfg.n_frames,
        val_split=cfg.val_split,
        score_cutoff=cutoff,
        exclude_audit_s=cfg.exclude_audit_s,
        every_n_frames=cfg.every_n_frames,
        created_at=utc_timestamp(),
    )
    ddir = datasets_store.dataset_dir(experiment.dir, dataset_id)
    ddir.mkdir(parents=True, exist_ok=True)
    datasets_store.write_dataset_yaml(
        ddir,
        {
            "id": dataset_id,
            "name": job.name,
            "task": "pose",
            "source": (
                {
                    "kind": "model",
                    "model_id": teacher["model_id"],
                    "tracking_runs": dict(teacher["tracking_runs"]),
                }
                if by_model
                else {
                    "kind": "keypoint_detect",
                    "detect_runs": dict(teacher["detect_runs"]),
                    "tracking_runs": dict(teacher["tracking_runs"]),
                }
            ),
            "skeleton_ref": teacher.get("skeleton_ref"),
            "status": JobStatus.PENDING.value,
        },
    )
    return job


def keypoint_dataset(
    experiment: "Experiment",
    name: str,
    detect_runs=None,
    n_frames: int | None = None,
    *,
    val_split: float = 0.15,
    score_cutoff: float | None = None,
    exclude_audit_s: float = 1.0,
    every_n_frames: int = 1,
    example_set: str | None = None,
    tracking=None,
    model_id: str = "dinov3_match",
    model_variant: str | None = None,
    label_compute=None,
    settings: dict | None = None,
    teacher: dict | None = None,
):
    """Build a YOLO-pose dataset (the label stage of a keypoint distill, usable on its own).
    The job is added to this computer's job queue (§6 *Adding work*) and starts when the
    queue gives it its GPU or its slot. Returns a ``DatasetRun`` handle; the dataset lands
    in ``datasets/<id>/`` with ``task: pose``.

    The teacher is ``detect_runs`` (recording names or ids, each with a detect run id or
    ``None`` for the recording's only complete one; ``tracking`` may name the tracking run each
    recording's poses are assigned to), or the patch method: ``example_set`` (an
    example set id) with ``tracking`` (recording names or ids, each with a tracking run id or
    ``None``), ``model_id`` / ``model_variant``, ``label_compute`` and ``settings`` (the patch
    method's ``decode`` / ``side_rule`` / ``crop_px``, as ``keypoint_test`` takes them, recorded
    with the dataset). See
    :func:`plan_keypoint_dataset` and ``KeypointDatasetConfig`` for the rest.

    Raises:
        CodeChangedError: Detail's code changed since this process started;
            restart Detail to start new runs.
        CodeCopyError: The run's copy of Detail's code could not be made.
        QueueRefusedError: The queue on this computer refused the run (an older
            Detail's scheduler is still finishing its work). Nothing is left of this
            launch.
        QueueNotAnsweringError: The run was added and the queue has not answered yet.
            It starts once the queue answers: do not add it again.
    """
    experiment_lock.require_experiment_lock(experiment.dir)  # a launch (§15)
    codefiles.require_unchanged()  # before any check: cheap, and nothing is written
    from detail.api.experiment import DatasetRun, _PIPELINE_RUNNERS
    from detail.api.experiment import _gpus_wanted_by
    from detail.executor.handles import ExecutorRunHandle
    from detail.executor.local import QueueEntrySpec
    from detail.executor.runners import import_runner_modules

    import_runner_modules(_PIPELINE_RUNNERS)
    cfg, teacher, cutoff, compute = plan_keypoint_dataset(
        experiment,
        name,
        detect_runs,
        n_frames,
        val_split=val_split,
        score_cutoff=score_cutoff,
        exclude_audit_s=exclude_audit_s,
        every_n_frames=every_n_frames,
        example_set=example_set,
        tracking=tracking,
        model_id=model_id,
        model_variant=model_variant,
        label_compute=label_compute,
        settings=settings,
        teacher=teacher,
    )
    allowed = gpus.allowed_gpus(compute)
    # The copy is taken once the launch has passed its checks, and before its first
    # write in the experiment: a refused launch makes none (§6 *A run keeps its code*).
    with code_copies.for_launch() as code:
        experiment_store.require_features(
            experiment.dir, cfg.model_dump(), teacher, compute
        )
        job = _reserve_keypoint_dataset(experiment, name, cfg, teacher, cutoff, compute)
        dataset_id = job.dataset_id
        executor = experiment._queue_job(
            job,
            QueueEntrySpec(
                experiment_dir=experiment.dir,
                record_kind="dataset",
                run_id=dataset_id,
                label="keypoint dataset",
                gpus_wanted=_gpus_wanted_by(compute),
                allowed_gpus=allowed,
                inputs=teacher_inputs(teacher),
            ),
            code=code,
            undo=lambda: datasets_store.delete_dataset(experiment.dir, dataset_id),
        )
    return DatasetRun(ExecutorRunHandle(executor, dataset_id), experiment, dataset_id)


def _start_keypoint_dataset(
    experiment: "Experiment",
    name: str,
    detect_runs,
    n_frames: int | None,
    grant,
    *,
    code,
    val_split: float = 0.15,
    score_cutoff: float | None = None,
    exclude_audit_s: float = 1.0,
    every_n_frames: int = 1,
    example_set: str | None = None,
    tracking=None,
    model_id: str = "dinov3_match",
    model_variant: str | None = None,
    label_compute=None,
    settings: dict | None = None,
    teacher: dict | None = None,
):
    """Start a keypoint dataset's job now, on what the queue gave it: the start form of
    :func:`keypoint_dataset`, for a keypoint distill's coordinator that was given its
    ``label`` piece (§6 *Coordinators under the queue*).

    The public function's body, its checks included, with ``LocalExecutor.start`` in
    place of the add to the queue: the dataset's record is written ``pending``, and its
    worker is started from ``code``, the copy the coordinator runs from, with
    ``grant``'s GPUs. Returns a ``DatasetRun``.

    Raises:
        ValueError: what :func:`plan_keypoint_dataset` refuses.
    """
    experiment_lock.require_experiment_lock(experiment.dir)
    from detail.api.experiment import DatasetRun, _PIPELINE_RUNNERS
    from detail.api.experiment import failed_unless_started
    from detail.executor.handles import ExecutorRunHandle
    from detail.executor.local import LocalExecutor
    from detail.executor.runners import import_runner_modules
    from detail.executor.runners import launch_runner_modules

    import_runner_modules(_PIPELINE_RUNNERS)
    cfg, teacher, cutoff, compute = plan_keypoint_dataset(
        experiment,
        name,
        detect_runs,
        n_frames,
        val_split=val_split,
        score_cutoff=score_cutoff,
        exclude_audit_s=exclude_audit_s,
        every_n_frames=every_n_frames,
        example_set=example_set,
        tracking=tracking,
        model_id=model_id,
        model_variant=model_variant,
        label_compute=label_compute,
        settings=settings,
        teacher=teacher,
    )
    # Nothing to do: the run's launch raised the experiment's number.
    experiment_store.require_features(
        experiment.dir, cfg.model_dump(), teacher, compute
    )
    job = _reserve_keypoint_dataset(experiment, name, cfg, teacher, cutoff, compute)
    executor = LocalExecutor(
        experiment.dir, runner_modules=launch_runner_modules(_PIPELINE_RUNNERS)
    )
    # A start that raises ends the dataset's record `failed` with the error.
    with failed_unless_started(
        datasets_store.dataset_dir(experiment.dir, job.dataset_id),
        datasets_store.set_dataset_status,
    ):
        executor.start(job, grant, code=code)
    return DatasetRun(
        ExecutorRunHandle(executor, job.dataset_id), experiment, job.dataset_id
    )


def check_pose_base(base_model: str) -> None:
    """A keypoint distill trains from a ``-pose`` checkpoint; anything else cannot learn its
    labels (the trainer re-checks against the dataset once it exists)."""
    stem = Path(str(base_model)).stem.lower()
    if "-pose" not in stem:
        raise ValueError(
            f"base model {base_model!r} is not a pose checkpoint; a keypoint distill trains "
            f"from a -pose base (e.g. {DEFAULT_POSE_BASE})"
        )


def distill_keypoints(
    experiment: "Experiment",
    name: str,
    detect_runs=None,
    n_frames: int | None = None,
    *,
    val_split: float = 0.15,
    score_cutoff: float | None = None,
    exclude_audit_s: float = 1.0,
    every_n_frames: int = 1,
    example_set: str | None = None,
    tracking=None,
    model_id: str = "dinov3_match",
    model_variant: str | None = None,
    label_compute=None,
    settings: dict | None = None,
    base_model: str = DEFAULT_POSE_BASE,
    trainer_id: str = "ultralytics_yolo",
    hyperparams: dict | None = None,
    train_compute=None,
):
    """Distill a teacher into a fast YOLO-pose student in one durable run (§12): label →
    train → register. The teacher is ``detect_runs`` or the patch method (``example_set`` +
    ``tracking``), exactly as :func:`keypoint_dataset` takes it. Validates both halves up
    front, writes the run record ``pending`` and adds the run to this computer's job queue
    (§6 *Adding work*), its stages as the pieces ``label`` and ``train``; the ``register``
    stage runs inside the run's coordinator and needs no piece. It starts nothing: the
    queue's scheduler starts the detached distill coordinator. Returns an
    ``AttachedDistillRun``.

    Raises:
        ValueError: Anything :func:`plan_keypoint_dataset` refuses, a base model that is not a
            pose checkpoint, an unknown or unready trainer, an unsupported train backend,
            invalid hyperparameters, or a labeling and a training compute that name
            different GPUs.
        CodeChangedError: Detail's code changed since this process started;
            restart Detail to start new runs.
        CodeCopyError: The run's copy of Detail's code could not be made.
        QueueRefusedError: The queue on this computer refused the run (an older
            Detail's scheduler is still finishing its work). Nothing is left of this
            launch.
        QueueNotAnsweringError: The run was added and the queue has not answered yet.
            It starts once the queue answers: do not add it again.
    """
    experiment_lock.require_experiment_lock(experiment.dir)  # a launch (§15)
    codefiles.require_unchanged()  # before any check: cheap, and nothing is written
    from detail.api.experiment import _PIPELINE_RUNNERS
    from detail.api.experiment import distill_allowed_gpus
    from detail.api.experiment import distill_pieces
    from detail.executor.runners import import_runner_modules

    import_runner_modules(_PIPELINE_RUNNERS)
    cfg, teacher, cutoff, compute = plan_keypoint_dataset(
        experiment,
        name,
        detect_runs,
        n_frames,
        val_split=val_split,
        score_cutoff=score_cutoff,
        exclude_audit_s=exclude_audit_s,
        every_n_frames=every_n_frames,
        example_set=example_set,
        tracking=tracking,
        model_id=model_id,
        model_variant=model_variant,
        label_compute=label_compute,
        settings=settings,
    )
    by_model = teacher["kind"] == "model"
    check_pose_base(base_model)
    trainer_cls = TRAINERS.get(trainer_id)
    if trainer_cls is None:
        raise ValueError(
            f"unknown trainer_id {trainer_id!r}; available: {sorted(TRAINERS)}"
        )
    trainer = trainer_cls()
    if not trainer.is_ready():
        raise ValueError(f"trainer {trainer_id!r} is not ready (install its backend)")
    train_compute = resolve_compute(
        train_compute, trainer.supported_backends, what=f"trainer {trainer_id!r}"
    )
    hyperparams = trainer.validate_hyperparams(hyperparams or {})
    allowed = distill_allowed_gpus(compute, train_compute)
    # The copy is taken once the launch has passed its checks, and before its first
    # write in the experiment: a refused launch makes none (§6 *A run keeps its code*).
    with code_copies.for_launch() as code:
        experiment_store.require_features(
            experiment.dir,
            cfg.model_dump(),
            teacher,
            compute,
            hyperparams,
            train_compute,
        )
        run_id = distill_store.next_distill_id(experiment.dir)
        config = {
            "name": str(name).strip(),
            "base_model": base_model,
            "trainer_id": trainer_id,
            # The teacher as resolved at launch (the detect runs; or the patch method's
            # example-set snapshot, settings and tracking runs): the label stage replays it,
            # never the live set (§12).
            "teacher": (
                {**teacher, "compute": compute.to_dict()} if by_model else teacher
            ),
            "keypoint_dataset": {**cfg.model_dump(), "score_cutoff": cutoff},
            "training": hyperparams,
            "train_compute": train_compute.to_dict(),
        }
        # `pending`: the run waits in the queue, and nothing of it has started.
        record = {
            "id": run_id,
            "name": config["name"],
            "kind": KIND,
            "status": JobStatus.PENDING.value,
            "created_at": utc_timestamp(),
            "config": config,
            "stages": {
                "label": {"status": "pending", "dataset_id": None},
                "train": {"status": "pending", "model_id": None},
                "register": {"status": "pending"},
            },
            "resume": False,
        }
        distill_store.write_run(experiment.dir, run_id, record)
        experiment._add_distill(
            run_id,
            distill_pieces(record, compute, train_compute),
            allowed,
            code=code,
            undo=lambda: distill_store.delete_run(experiment.dir, run_id),
            inputs=teacher_inputs(teacher),
        )
    return experiment.attach_distill_run(run_id)


def register_student(experiment: "Experiment", run_id: str, record: dict) -> dict:
    """The register stage: promote the trained student into the experiment's catalog as
    ``<name> <distill_NNN>`` with ``role: keypoints``, the weights' sha256 and the teacher
    runs. Idempotent, so a resume after a failed register does not retrain.

    Raises:
        ValueError: The train stage recorded no model, or the model has no best weights.
    """
    stages = record.get("stages") or {}
    model_id = (stages.get("train") or {}).get("model_id")
    if not model_id:
        raise ValueError("the train stage recorded no model to register")
    model_dir = models_store.model_dir(experiment.dir, model_id)
    model = models_store.read_model_yaml(model_dir)
    best = (model.get("weights") or {}).get("best")
    if not best or not (model_dir / best).is_file():
        raise ValueError(f"model {model_id!r} has no best weights to register")
    digest = hashlib.sha256((model_dir / best).read_bytes()).hexdigest()
    cfg = record.get("config") or {}
    model["name"] = f"{cfg.get('name') or model.get('name') or model_id} {run_id}"
    model["role"] = "keypoints"
    model["task"] = "pose"
    model["model_family"] = "yolo_pose"
    model["weights_sha256"] = digest
    teacher = cfg["teacher"]
    model["teacher"] = {
        "kind": teacher["kind"],
        "distill_run_id": run_id,
        "dataset_id": (stages.get("label") or {}).get("dataset_id"),
    }
    if teacher["kind"] == "keypoint_detect":
        model["teacher"]["detect_runs"] = dict(teacher["detect_runs"])
        # the subjects the detect runs' poses were assigned to (§26 *Assignment*)
        model["teacher"]["tracking_runs"] = dict(teacher["tracking_runs"])
    if teacher["kind"] == "model":
        model["teacher"].update(
            model_id=teacher.get("model_id"),
            example_set={
                "id": (teacher.get("example_set") or {}).get("id"),
                "digest": (teacher.get("example_set") or {}).get("digest"),
            },
            tracking_runs=dict(teacher["tracking_runs"]),
        )
    if teacher.get("skeleton_ref"):
        model["skeleton_ref"] = dict(teacher["skeleton_ref"])
    if not model.get("skeleton"):
        dataset_id = (stages.get("label") or {}).get("dataset_id")
        if dataset_id:
            dataset = datasets_store.read_dataset_yaml(
                datasets_store.dataset_dir(experiment.dir, dataset_id)
            )
            if dataset.get("skeleton"):
                model["skeleton"] = dataset["skeleton"]
    models_store.write_model_yaml(model_dir, model)
    return model
