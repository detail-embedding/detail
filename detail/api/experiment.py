"""Experiment — the top-level Python API entry point (Section 15).

Wraps the experiment directory: creation, opening, and recording access. All
experiment-state mutation and path resolution happen here or in ``Recording``, never
in callers (Tenet 2).
"""

import contextlib
import copy
import functools
import logging
import os
import re
import shutil
import threading
import time

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING


from detail.api import file_check
from detail.api import models as api_models
from detail.api import run_spec
from detail.api import spatial_categories
from detail.api._runner_modules import PIPELINE_RUNNERS as _PIPELINE_RUNNERS
from detail.api.models import ImportedModelRef  # re-exported; machine-global (§5)
from detail.api.queue import ARENA_INPUT
from detail.api.queue import EXAMPLE_SET_INPUT
from detail.api.queue import RECORDING_INPUT
from detail.api.queue import STEP_KINDS
from detail.api.queue import Queue
from detail.api.queue import OtherAccountsRuns
from detail.api.queue import own_readers
from detail.api.queue import queued_readers
from detail.api.queue import refuse_if_read
from detail.api.queue import run_folder
from detail.api.queue import waiting_text
from detail.api.recording import CancelledBeforeStartError
from detail.api.recording import Recording
from detail.api.recording import _RecordedRun
from detail.configs.dataset_export import DatasetExportConfig
from detail.configs.dataset_export import every_n_of
from detail.configs.dataset_export import frame_selection as dataset_frame_selection
from detail.configs.distill import DistillConfig
from detail.configs.labeling import LabelingConfig
from detail.configs.labeling import check_classes
from detail.configs.labeling import with_negative_prompt
from detail.core import atomic
from detail.core import codefiles
from detail.core import gpus
from detail.core import progress as progress_mod
from detail.core.dataclasses import (
    ACTIVE_STATUSES,
    AUTHORED_STATUSES,
    BatchProgressEvent,
    ComputeTarget,
    DatasetExportJob,
    DistillProgress,
    ExportJob,
    InstallProgress,
    JobStatus,
    LabelingClass,
    LabelingJob,
    ModelReadiness,
    ProcessingProgress,
    ProgressEvent,
    Prompt,
    TrainingJob,
    distill_overall_fraction,
    distill_progress_from_dict,
    distill_progress_to_dict,
    processing_progress_from_dict,
    processing_progress_to_dict,
    reconciled_status,
)
from detail.core.errors import ItemInUseError
from detail.core.errors import QueueError
from detail.core.errors import QueueNotAnsweringError
from detail.core.errors import QueueRefusedError
from detail.core.errors import RunAlreadyQueuedError
from detail.core.errors import StillRunningError
from detail.core.errors import StoredFormatError
from detail.core.errors import UserInputError
from detail.core.ids import sorted_by_id
from detail.core.progress import remaining_seconds
from detail.core.registries import TRAINERS
from detail.models import distilled as distilled_store
from detail.core.utils import resolve_compute, utc_timestamp
from detail.core.visualize import rgb_to_bgr
from detail.executor import local
from detail.executor import rundir
from detail.executor.base import RunHandle
from detail.executor.handles import ExecutorRunHandle
from detail.executor.local import CUT_OFF_THEN_CANCELLED
from detail.executor.local import NOT_IN_THE_QUEUE
from detail.executor.local import added_as
from detail.executor.local import another_accounts
from detail.executor.local import end_unstarted_job
from detail.executor.local import mark_cut_off_cancelled
from detail.executor.local import not_started_reason
from detail.executor.local import unstarted_reason
from detail.executor.local import waits_by_its_reference
from detail.executor.local import (
    Grant,
    LocalExecutor,
    QueueEntrySpec,
    cancel_run_dir,
    coordinator_alive,
    kill_coordinator,
    live_process_pid,
    pid_alive,
    request_stop,
    worker_alive,
)
from detail.executor.queue_link import ENDED_STATES
from detail.executor.queue_link import NotInQueueError
from detail.executor.queue_link import QueueLink
from detail.executor.runners import (
    ANALYSIS_MODULES,
    PROCESSING_MODULES,
    import_runner_modules,
    job_params,
    launch_runner_modules,
)
from detail.executor.scheduler import SCHEDULER_TICK_S
from detail.storage import activity
from detail.storage import analysis_runs as analysis_store
from detail.storage import code_copies
from detail.storage import credentials
from detail.storage import datasets as datasets_store
from detail.storage import dirscan
from detail.storage import distill_runs as distill_store
from detail.storage import heading_definitions as heading_store
from detail.storage import export as export_store
from detail.storage import export_runs as export_runs_store
from detail.storage import locations
from detail.storage import metadata as metadata_store
from detail.storage import models as models_store
from detail.storage import notes as notes_store
from detail.storage import owner_file
from detail.storage import experiment as experiment_store
from detail.storage import experiment_lock
from detail.storage import queue_store
from detail.storage import run_facts
from detail.storage import runs as runs_store
from detail.storage import read_cache
from detail.storage import recording as recording_store
from detail.storage import stream_presets
from detail.storage import unreadable_items
from detail.trainers import import_trainers

if TYPE_CHECKING:
    from detail.api import previews
    from detail.api.active import ActiveRun
    from detail.api.location_plots import LocationPlots
    from detail.storage.code_copies import CodeCopy


class _RecordingSteps:
    """A per-recording loop reported through a ``(stage, fraction, detail)`` callback.

    Called with each recording's id before the loop reads it: the detail names the recording
    and its place (``Rat 12 (3/48)``), the fraction is what is done before it. ``finish``
    reports the end, and only for a loop that reported a step, so a hook a module does not
    override says nothing. Recordings count equally; what each costs is the module's.
    """

    def __init__(
        self,
        experiment_dir: Path,
        progress: Callable[[str, float, str], None] | None,
        stage: str,
        total: int,
    ) -> None:
        self._dir = experiment_dir
        self._progress = progress
        self._stage = stage
        self._total = total
        self._done = 0

    def __call__(self, recording_id: str) -> None:
        if self._progress is not None:
            try:
                data = recording_store.read_recording(
                    experiment_store.recording_path(self._dir, recording_id)
                )
            except FileNotFoundError:
                data = {}  # the check after this says so; the progress line need not
            name = data.get("name") or recording_id
            self._progress(
                self._stage,
                self._done / self._total,
                f"{name} ({self._done + 1}/{self._total})",
            )
        self._done += 1

    def finish(self) -> None:
        if self._progress is not None and self._done:
            self._progress(self._stage, 1.0, f"{self._total}/{self._total}")


class _UpstreamRuns:
    """The upstream run each recording of a processing run reads, chosen once by its
    launch (§6 *What a waiting run reads is decided at its launch*).

    A run over several recordings names what it reads by its settings, and each
    recording's own run with them is looked up here, the newest of the moment, the first
    time the launch asks for that recording. Every later step of the launch gets the same
    answer, and the run's record keeps it (:meth:`record`), so a run with the same
    settings that is made while this one waits is never read in its place.

    Args:
        kept: What the run's record already says (a retry): a recording it names keeps
            the run it was launched with.
    """

    def __init__(
        self,
        experiment_dir: Path,
        module,
        config: Mapping,
        kept: Mapping[str, Mapping[str, str]] | None = None,
    ) -> None:
        self._dir = experiment_dir
        self._module = module
        self._config = dict(config)
        self._chosen = {rid: dict(runs) for rid, runs in (kept or {}).items()}

    def of(self, recording_id: str) -> dict[str, str]:
        """``{ref_field: run_id}`` for one recording.

        Raises:
            ValueError: The recording has no complete run with the settings asked for.
        """
        if recording_id not in self._chosen:
            recording_dir = experiment_store.recording_path(self._dir, recording_id)
            self._chosen[recording_id] = run_spec.choose_upstream_runs(
                self._module,
                recording_dir,
                recording_store.read_recording(recording_dir),
                self._config,
            )
        return self._chosen[recording_id]

    def config_of(self, recording_id: str, config: Mapping) -> dict:
        """A copy of ``config`` that names the recording's upstream runs by id."""
        return run_spec.with_upstream_runs(
            self._module, recording_id, dict(config), self.of(recording_id)
        )

    def record(self) -> dict:
        """The run record's member: empty for a run whose config names ids itself."""
        chosen = {rid: runs for rid, runs in self._chosen.items() if runs}
        return {"upstream_runs": chosen} if chosen else {}


def _named(ids: Sequence[str], limit: int = 5) -> str:
    shown = ", ".join(ids[:limit])
    return shown + (f" and {len(ids) - limit} more" if len(ids) > limit else "")


def replace_warning(losses: "export_store.ReplaceLosses") -> list[str]:
    """One line per kind of thing a replace deletes for good, empty when it deletes nothing the
    bundle does not bring back (`export_store.replace_losses`).

    The one wording: the GUI's Replace prompt and ``experiment import --replace`` each render
    these lines, so the two cannot describe the same replace differently.
    """
    from detail.api.exporters import format_size

    lines = []
    if losses.video_files:
        lines.append(
            f"{losses.video_files} video file(s), {format_size(losses.video_bytes)}: "
            "the bundle carries no video (it can be put back from the original files "
            "with Locate video, or `detail recording relink`)"
        )
    if losses.datasets:
        lines.append(
            f"{len(losses.datasets)} dataset(s), {_named(losses.datasets)}: "
            "the bundle carries no datasets"
        )
    if losses.export_records:
        lines.append(
            f"{len(losses.export_records)} export record(s), "
            f"{_named(losses.export_records)}: no bundle carries them "
            "(the exported files themselves are not touched)"
        )
    if losses.archives:
        lines.append(
            f"{len(losses.archives)} earlier archive(s) saved in the experiment folder, "
            f"{_named(losses.archives)}"
        )
    return lines


def no_video_packed_reasons(experiment_dir: Path | str) -> str:
    """Why a bundle that was asked to include video packs none: the one wording (#29).

    ``experiment export --include-video`` and ``export run`` print it after an archive whose
    manifest says ``video_included: false``; the GUI's Export dialog shows it while Source video
    is ticked and `Experiment.video_not_packed` says so. Each surface puts its own tense in front.
    """
    missing = export_store.copied_video_missing_recordings(experiment_dir)
    referenced = export_store.referenced_video_recordings(experiment_dir)
    reasons = []
    if missing:
        reasons.append(
            f"{len(missing)} recording(s) have no video on this machine (put it back with "
            "Locate video, or `detail recording relink`)"
        )
    if referenced:
        reasons.append(
            f"{len(referenced)} recording(s) use their video in place, and video used in "
            "place never travels"
        )
    return "; ".join(reasons) or "no recording has video"


def _with_model_defaults(module, config: dict) -> dict:
    """``config`` plus the module model's default for every setting the caller omitted.

    A run must be reproducible from its own record (Tenet 9), and this record is what **Start
    from** re-seeds a form with and what ``retry_run`` re-validates. A defaulted key left out
    of it is not "unset" — it silently means *whatever the default is on the day someone reads
    it back*, so changing a default would re-run an existing run differently.

    Only absent keys are filled, and only where the model declares a default: the caller's own
    values win, and a *required* field is left alone because at this level it may still hold an
    unresolved batch spec (``detection_spec`` rather than ``detection_run_id``) that each
    recording resolves for itself. That is also why ``module.validate``'s enriched config is
    not what gets stored — its ``arena_ids`` are one recording's, and this record spans several.
    """
    model = getattr(module, "config_model", None)
    if model is None:
        return config
    filled = dict(config)
    for name, field in model.model_fields.items():
        if name not in filled and not field.is_required():
            filled[name] = field.get_default(call_default_factory=True)
    return filled


def _jsonable(value):
    """Best-effort conversion to a YAML/JSON-native value for the run record.

    Typed config values (Prompt, ComputeTarget, …) expose ``to_dict``; the full
    reproducible config also lives in each per-recording ``job.json`` (Tenet 9), so
    this record is an index, not the source of truth. ``_typed_config`` is the
    inverse for the coordinator, which reads the record back across a process
    boundary and must restore the typed objects before ``Recording.run``.
    """
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


#: The training statuses that can leave a resumable checkpoint — a worker killed (``cancelled``)
#: or crashed mid-epoch (``failed``). Not ``partial``: training only lands there when
#: Ultralytics' ``train()`` *returned*, and a return always finalizes the run, stripping
#: ``last.pt`` of its epoch and optimizer. Offering Resume on one trained a new model on
#: Ultralytics' COCO8 sample instead (#486). The one list the API, the distill resume and the
#: model page's Resume button all read — three hand-copied tuples before.
RESUMABLE_TRAINING_STATUSES = ("cancelled", "failed")

#: Where a swallowed bookkeeping failure goes. There is no per-run activity log yet, so this is
#: the only record that a progress write or a run-record write gave up — which matters most on
#: the share where it happens (#289 was found by a status stream the user ran alongside the app).
_log = logging.getLogger(__name__)

# The typed config primitives ``_jsonable`` flattens to dicts for the run record,
# keyed by the config field they live under. A run record is JSON, so type is lost;
# the detached coordinator restores these before re-running each recording because the
# validators read them as objects (``compute.backend``, ``prompt.targets``).
_TYPED_CONFIG_FIELDS = {
    "compute": ComputeTarget.from_dict,
    "prompt": Prompt.from_dict,
}


def _typed_config(config: dict) -> dict:
    """Restore the typed config values a run record flattened — the inverse of
    ``_jsonable`` for the known typed fields (§15).

    Only fields still carrying a plain ``dict`` are rebuilt, so an absent key or an
    already-typed value is left untouched (safe on a config that never round-tripped).
    """
    restored = dict(config)
    for key, from_dict in _TYPED_CONFIG_FIELDS.items():
        value = restored.get(key)
        if isinstance(value, dict):
            restored[key] = from_dict(value)
    return restored


# --- what a launch adds to the job queue, and what a coordinator records (§6) --------- #
#: A recording that never ran because its whole run was cancelled first.
_CANCELLED_FIRST = "not run: the run was cancelled first"
#: A recording that was cancelled alone, while it waited in the queue.
_CANCELLED_BEFORE_START = "not run: cancelled before it started"
#: A recording, or a distill's stage, whose worker was lost to a restart, when its run's
#: coordinator settles it before running it again.
_CUT_OFF = "cut off: the computer restarted or Detail stopped while it ran"
#: A recording that never ran because its run's coordinator stopped for another reason.
_COORDINATOR_STOPPED_FIRST = "not run: the coordinator stopped first"
#: How long a coordinator that is stopping waits for the thread of a job it has just
#: stopped to record that job's end.
_STOPPED_PIECE_WAIT_S = 10.0


def _launch_of(code: "CodeCopy") -> dict:
    """How the processes of an entry this process adds are started: from the run's copy
    of the code, with the runner modules this launch passes on."""
    return code.to_launch(runner_modules=launch_runner_modules(_PIPELINE_RUNNERS))


def _gpus_wanted_by(compute: ComputeTarget | None, *, several: bool = False) -> int:
    """How many GPUs a job that no module answers for can use (§6 *Handing out GPUs*):
    1 on cuda or mps, 0 on the CPU or with no compute. With ``several`` (training), the
    number of GPUs the user named, when they named more than one."""
    if compute is None or compute.backend not in ("cuda", "mps"):
        return 0
    if several and compute.backend == "cuda" and compute.device_indices:
        return max(1, len(compute.device_indices))
    return 1


def _refuse_while_work_is_queued(experiment_dir: Path) -> None:
    """Refuse to delete an experiment's folder while unfinished queued work belongs to
    it (§6 *What waits is protected from deletion*): that work would start on a folder
    that is gone, or on another experiment put in its place. The one check for every
    way the folder goes: ``Experiment.delete``, and an import that replaces it.

    Raises:
        ValueError: Queued work belongs to the experiment.
    """
    readers = queued_readers(experiment_dir)
    if readers:
        name = readers[0].experiment_name or Path(experiment_dir).name
        refuse_if_read(f"experiment {name}", readers)


def _reads(recording_id: str | None, module_id: str, run_id: str) -> dict:
    """One member of a step's ``inputs``: an existing run the step reads."""
    return {"recording_id": recording_id, "module_id": module_id, "run_id": run_id}


def _reads_recordings(recording_ids: Iterable[str]) -> list[dict]:
    """The members of a step's ``inputs`` for recordings the step reads themselves,
    their video and not a run on them (``api/queue.py::RECORDING_INPUT``): what keeps
    ``delete_recording`` from removing one while the step waits."""
    return [_reads(each, RECORDING_INPUT, each) for each in recording_ids]


def _processing_inputs(module, recording_id: str | None, checked: Mapping) -> list:
    """What one recording's job of a processing run reads, off its checked config: the
    run of each stage the module builds on (its ``lineage_ref`` and ``aux_refs``, the
    one declaration ``api/run_spec.py`` resolves a run's inputs through), a model of
    the user's that the config names (trained in the experiment, or of this computer's
    catalog, imported or promoted: the two never share an id), an example set it names (a keypoint run keeps a copy
    of the set's marks, and reads its frames from the set when it starts), and the
    arenas it names in that recording (``arena_ids``, a tracking run's).

    **A tracking run reads its arena's region when its job starts**, and until then
    nothing in the recording names the run: the arena is locked by the tracking runs
    ``recording.yaml`` lists (``Recording.arena_dependents``), and a waiting run has
    no entry there yet. Arena ids are given out again (``spatial.next_arena_id``), so
    an arena cleared and redrawn under a waiting run came back under the same id, and
    the run kept to the new region without a word. Listed here, the arena cannot be
    deleted or cleared while the run waits (``Recording.delete_arena``,
    ``clear_arenas``)."""
    refs = [] if module.lineage_ref is None else [module.lineage_ref]
    refs.extend(getattr(module, "aux_refs", ()) or ())
    reads = [
        _reads(recording_id, upstream, checked[ref_field])
        for upstream, ref_field in refs
        if checked.get(ref_field)
    ]
    own_model = checked.get("weights_source") in ("trained", "imported")
    if own_model and checked.get("model_id"):
        reads.append(_reads(None, "model", checked["model_id"]))
    if checked.get("example_set_id"):
        reads.append(_reads(None, EXAMPLE_SET_INPUT, checked["example_set_id"]))
    reads.extend(
        _reads(recording_id, ARENA_INPUT, arena_id)
        for arena_id in checked.get("arena_ids") or ()
    )
    return reads


def _analysis_inputs(module, checked: Mapping) -> list:
    """What an analysis run reads, off its checked config: in each recording, the run of
    the stage the module selects (``AnalysisModule.selects``), then the run of each
    stage it reads beside that one (``AnalysisModule.aux_refs``: the location export's
    keypoint tracking runs).

    For each, the checked config holds the per-recording map ``<ref>s``, or one id
    ``<ref>`` for every source recording. A recording the map leaves out, or gives no
    run, reads none.
    """
    refs = [] if module.selects is None else [module.selects]
    refs.extend(module.aux_refs)
    reads = []
    for upstream, ref_field in refs:
        by_recording = checked.get(f"{ref_field}s")
        if isinstance(by_recording, Mapping):
            reads.extend(
                _reads(recording_id, upstream, run_id)
                for recording_id, run_id in by_recording.items()
                if run_id
            )
        elif checked.get(ref_field):
            reads.extend(
                _reads(recording_id, upstream, checked[ref_field])
                for recording_id in checked.get("source_recording_ids") or []
            )
    return reads


def _export_inputs(subject_kind: str, subject_id: str) -> list[dict]:
    """What an export reads, as its step's ``inputs``: the run or the analysis run it
    exports from, or the recording. An export of the whole experiment names nothing:
    every unfinished entry already keeps its experiment from deletion."""
    if subject_kind == "recording":
        return _reads_recordings([subject_id])
    reads = {"run": "processing", "analysis_run": "analysis"}.get(subject_kind)
    return [] if reads is None else [_reads(None, reads, subject_id)]


def _unique(reads: Iterable[dict]) -> list[dict]:
    """``reads`` with each run named once, in order."""
    seen: list[dict] = []
    for read in reads:
        if read not in seen:
            seen.append(read)
    return seen


def _gpus_text(allowed: str | list) -> str:
    """A step's GPUs, as a message names them."""
    if allowed == gpus.ANY_GPU:
        return "any free GPU"
    return "GPU " + ", ".join(str(number) for number in allowed)


def _says_any_gpu(compute: ComputeTarget | None) -> bool:
    """Whether a compute names no GPU number and takes any free one."""
    return compute is not None and compute.backend == "cuda" and compute.any_free_gpu


def _names_gpu_numbers(compute: ComputeTarget | None) -> bool:
    """Whether a compute names GPU numbers: a cuda target that does not say any free
    GPU. One made before the queue names none, which is GPU 0."""
    return (
        compute is not None and compute.backend == "cuda" and not compute.any_free_gpu
    )


def distill_allowed_gpus(
    label_compute: ComputeTarget | None, train_compute: ComputeTarget | None
) -> str | list:
    """The GPUs the one step of a distill run may use (§6 *Handing out GPUs*).

    A distill has two computes, its labeling's and its training's, and its step in
    the queue has one list for both stages. **Two computes that name different GPU
    numbers are refused**: the queue could give a stage only what the other chose.
    Any free GPU names no number, so it differs from nothing. When one stage says any
    free GPU and the other names numbers, the list is those numbers, which any free
    GPU includes; so one stage's GPUs can be named with the other left out. Two that
    say any are ``"any"``. A stage that needs no GPU leaves the list to the other, and
    so does a stage that is not run again: a resume passes ``None`` for the compute of
    a stage that is complete (``resume_distill``).

    A ``CUDA_VISIBLE_DEVICES`` the user set limits each compute first, through
    ``gpus.allowed_gpus``: any free GPU is then the GPUs the variable names, and a
    named number it hides is refused there.

    Raises:
        ValueError: the two computes name different GPU numbers; or what
            ``gpus.allowed_gpus`` raises for either.
    """
    for_labeling = gpus.allowed_gpus(label_compute)
    for_training = gpus.allowed_gpus(train_compute)
    if not for_labeling or not for_training:
        return for_labeling or for_training
    if _says_any_gpu(label_compute) and _names_gpu_numbers(train_compute):
        return for_training
    if _names_gpu_numbers(label_compute) and _says_any_gpu(train_compute):
        return for_labeling
    if for_labeling != for_training:
        raise ValueError(
            "A distill's labeling and its training use the same GPUs, and these "
            f"differ: labeling {_gpus_text(for_labeling)}, training "
            f"{_gpus_text(for_training)}. Choose the same for both."
        )
    return for_labeling


def distill_pieces(
    record: Mapping,
    label_compute: ComputeTarget | None,
    train_compute: ComputeTarget | None,
) -> tuple:
    """The pieces of a distill run's step, as ``(key, recording_id, gpus_wanted)``: one
    for each stage that still has to start a job, ``label`` then ``train``.

    A stage that is complete has nothing to run again (a resume reuses a complete
    labeled dataset), so it has no piece. The ``register`` stage of a keypoint distill
    runs inside the coordinator and has none either. A resume with only that stage left
    keeps a ``train`` piece that wants no GPU: an entry holds at least one piece, and
    the scheduler starts a run's coordinator when it gives one something.
    """
    to_run = _distill_stages_to_run(record)
    pieces = []
    if "label" in to_run:
        pieces.append(("label", None, _gpus_wanted_by(label_compute)))
    if "train" in to_run:
        pieces.append(("train", None, _gpus_wanted_by(train_compute, several=True)))
    return tuple(pieces) or (("train", None, 0),)


def _distill_stages_to_run(record: Mapping) -> tuple[str, ...]:
    """Which of a distill run's two stages that start a job still have to: ``label``,
    ``train``, both, or neither.

    A stage that is complete and names what it made (its dataset, its model) is not
    run again: a resume reuses it. It then has no piece (:func:`distill_pieces`), and
    its compute says nothing of the GPUs the step may use (``resume_distill``).
    """
    stages = record.get("stages") or {}
    complete = JobStatus.COMPLETE.value
    made = {"label": "dataset_id", "train": "model_id"}
    return tuple(
        name
        for name, id_field in made.items()
        if not (
            (stages.get(name) or {}).get("status") == complete
            and (stages.get(name) or {}).get(id_field)
        )
    )


def _stored_compute(stored: Mapping | None) -> ComputeTarget | None:
    """A compute target as a record holds it, or ``None`` for none."""
    return None if not stored else ComputeTarget.from_dict(dict(stored))


def _put_libraries_back(run_dir: Path, before: Mapping | None) -> None:
    """Put a run's libraries reference back as it was before a launch that queued the
    run again replaced it: its earlier body, or no file when the run had none."""
    path = Path(run_dir) / run_facts.LIBRARIES_FILENAME
    if before is None:
        atomic.unlink(path)
    else:
        run_facts.copy_libraries(path, before, entry=before.get("entry"))


def _as_it_was(record: Mapping, before: Mapping) -> dict:
    """``record`` with what it said before it was queued again: its status and, for each
    of the others that ``before`` keeps, that value, or none when it had none."""
    restored = {**record, "status": before.get("status")}
    for name in ("error", "resume", "stages", "upstream_runs"):
        if name not in before:
            continue
        if before[name] is None:
            restored.pop(name, None)
        else:
            restored[name] = before[name]
    return restored


def _put_back(
    record: Mapping,
    restored: Mapping,
    write: Callable[[], None],
    run_dir: Path,
    before: Mapping,
) -> None:
    """Undo what queued an existing run again: write its record as it was, then put its
    libraries reference back.

    **The reference is the last**, because it names the queue entry: for as long as it
    does, the undo is not complete, and asking again finishes it (``local.launched_as``).
    A record that says neither ``pending`` nor what it said before is that of a run that
    ran since, and is left alone with its reference. Its content is compared, not its
    status: a run that failed, ran again and failed again says ``failed`` both times.
    """
    if record.get("status") == JobStatus.PENDING.value:
        write()
    elif record != restored:
        return
    _put_libraries_back(run_dir, before.get("libraries"))


@contextlib.contextmanager
def _undone_unless_added(undo: Callable[[], None]) -> Iterator[None]:
    """Around the steps that add a launch's run to the queue, once its record is
    written, and, for a run queued again, around the writes that set it back to
    ``pending``: when they raise and the run was not added, ``undo`` takes back what the
    launch wrote in the experiment, and the error is raised as it was. **A Ctrl-C counts
    as an error**: a launch in a terminal is a wait of seconds.

    **The run was added only when the error is "added, not answered"**
    (``QueueNotAnsweringError``, as ``local.add_run`` raises it): its record stays, and
    it starts once the queue answers. Everything else was raised before the request
    was written, or is the queue's refusal: building the entry, a single job's
    ``job.json``, the entry's environment file, the libraries reference. A record left
    ``pending`` by such a launch would be failed a minute later as ``not in the
    queue``, and for a run queued again that would have wiped what each recording
    ended with before.

    **Nor is anything undone when another launch queued the run**
    (``RunAlreadyQueuedError``): the record is then that launch's, and put back it would
    say that a run which waits, or runs, has ended.

    Args:
        undo: Deletes a record the launch created, or puts back one it set to
            ``pending`` (from what it kept as the entry's ``record_before``).
    """
    try:
        yield
    except (QueueNotAnsweringError, RunAlreadyQueuedError):
        raise
    except (Exception, KeyboardInterrupt):
        # A program that has a file of the new run open keeps its record, which reconcile
        # then fails. Why the run was not added is the error to raise.
        with contextlib.suppress(ItemInUseError):
            undo()
        raise


def _refuse_if_queued_meanwhile(status: object, label: str) -> None:
    """The last look at the record of a run that is queued again, right before a launch
    writes it: another process may have queued the run since this launch's checks, which
    take seconds, as does its copy of the code. Refused here, nothing is written over
    what that process, or the run's own coordinator by now, wrote. What passes this look
    all the same is refused by the scheduler (``queue_store.listed_already``).

    Args:
        status: The status the record has now.
        label: The run's label in the queue.

    Raises:
        QueueRefusedError: the record says that the run waits or runs.
    """
    if status in ACTIVE_STATUSES:
        raise QueueRefusedError(queue_store.already_queued_text(label))


@contextlib.contextmanager
def failed_unless_started(
    run_dir: Path, set_record_status: Callable[..., None]
) -> Iterator[None]:
    """Around the start of the worker of a distill stage's job, whose record is written
    ``pending``: in each of the four start forms (labeling, the keypoint dataset,
    training, and the resume of a training).

    **A start that raises ends the job's record** ``failed`` **with the error**, as a
    recording's does (``Recording._start``), and the error is raised as it was. No
    worker runs for the record, and its distill fails with this error, so nothing else
    would end it: left ``pending``, it was failed by reconcile later as ``not in the
    queue``, which says nothing of what happened.

    Args:
        run_dir: The job's run directory, where its record is (``datasets/<id>``,
            ``models/<id>``).
        set_record_status: The setter of the record there, called as
            ``(run_dir, status, error)``.
    """
    try:
        yield
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        # A job.json the start wrote before it failed (or, for a resume, the one of
        # the earlier attempt) says the same as the record.
        if (run_dir / rundir.JOB_FILENAME).is_file():
            rundir.set_status(run_dir, JobStatus.FAILED, error=error)
        set_record_status(run_dir, JobStatus.FAILED.value, error)
        raise


#: What a recording says that its run's cancel came before.
_CANCELLED_FIRST = "not run: the run was cancelled first"


def roll_up_run_status(
    recording_ids: list[str],
    per_recording: dict,
    *,
    cancelled: bool,
    unlaunched: tuple[str, str],
) -> str:
    """A processing run's status, rolled up over its **plan**, not over the entries present.

    The one place a run's recordings become a run status (issue #28, finding 1). Every
    recording in ``recording_ids`` the coordinator never launched has no ``per_recording``
    entry; it is written in here as ``unlaunched`` — ``(status, error)`` — so the record lists
    it and ``process retry`` picks it up. Before this, three copies rolled up over the entries
    *present*, and ``cancel_run``'s copy read a run cancelled after its first recording as
    ``complete``: a dataset could then be built from one of three recordings.

    Mutates ``per_recording``. Returns ``running`` while any recording is still active,
    ``cancelled`` on a cancel unless every recording really completed, ``complete`` when every
    planned recording completed, and ``failed`` otherwise.
    """
    status, error = unlaunched
    for sid in recording_ids:
        if sid not in per_recording:
            per_recording[sid] = {"run_id": None, "status": status, "error": error}
    statuses = [per_recording[sid].get("status") for sid in recording_ids]
    if any(s in ACTIVE_STATUSES for s in statuses):
        return JobStatus.RUNNING.value
    if statuses and all(s == JobStatus.COMPLETE.value for s in statuses):
        return JobStatus.COMPLETE.value
    return JobStatus.CANCELLED.value if cancelled else JobStatus.FAILED.value


#: Why a recording was not run, when it was cancelled alone while it waited.
CANCELLED_BEFORE_START = "not run: cancelled before it started"

# Whether the last look at the queue found a file that could not be read: that is said
# once, not once for every record.
_queue_unreadable = False


def _listing_kind(job_kind: str) -> str:
    """A single job's kind in ``Experiment._JOB_RUN_KINDS`` as the queue's listing
    names it (``api/active.py::RUN_KINDS``): an analysis run is ``analysis_run`` there.
    """
    return "analysis_run" if job_kind == "analysis" else job_kind


def _queue_lists(experiment_dir: Path | str, kind: str, run_id: str) -> bool:
    """Whether this computer's queue lists the run as unfinished (``Queue.find``).

    A record the queue lists is the queue's to settle: waiting, starting, running,
    paused or cut off, it is left alone by reconcile and by every attach backstop.
    **A queue file that cannot be read counts as listing everything**: it cannot be
    told which runs wait, so none is failed this time, and that is logged once. That is
    a damaged file, and one whose read is refused because another program has it open.

    **A run that waits in another account's queue on this computer counts as listed
    too** (``local.another_accounts``; §6 *Two accounts on one computer*). This
    account cannot read that queue, and the run's libraries reference says it waits
    there: it is that account's to settle, at any age. Every reconciler and every
    attach backstop asks here, or asks ``local._queue_lists`` for a single job's run
    directory, which has the same rule.

    Args:
        experiment_dir: The run's experiment.
        kind: The run's kind in ``api/active.py::RUN_KINDS``.
        run_id: The run record's id.
    """
    global _queue_unreadable
    folder = run_folder(experiment_dir, kind, run_id)
    try:
        listed = Queue.local().find(experiment_dir, kind, run_id) is not None
        if not listed and folder is not None:
            listed = waits_by_its_reference(folder)  # by another name of the folder
    except queue_store.CANNOT_READ as error:
        if not _queue_unreadable:
            _log.warning(
                "The queue file could not be read (%s); waiting runs were left as "
                "they are.",
                error,
            )
        _queue_unreadable = True
        return True
    _queue_unreadable = False
    return listed or (folder is not None and another_accounts(folder))


def _owner_listed(experiment_dir: Path | str, kind: str, run_id: str) -> bool:
    """Whether a dataset or a model is a stage of a distill run that this computer's
    queue lists as unfinished: it is then the queue's to settle, with its distill.

    A distill's labeling and its training are jobs with records and run folders of
    their own (``datasets/<id>``, ``models/<id>``), and no queue entry names them: the
    entry's step names the distill run. **The distill's record names its stages**:
    ``stages.label.dataset_id`` and ``stages.train.model_id``, written when the stage's
    job has been started. So a stage's job is found through the distill records, and
    its distill is asked about as any run is (:func:`_queue_lists`).

    A recording's job in a processing run needs none of this: its ``recording.yaml``
    entry names its run (``processing_run_id``), and
    ``Experiment._reconcile_one_recording`` asks about that.

    Args:
        experiment_dir: The experiment.
        kind: The job's kind in ``Experiment._JOB_RUN_KINDS``. Only ``dataset`` and
            ``model`` can be a distill's stage.
        run_id: The dataset's or the model's id.
    """
    return any(
        _queue_lists(experiment_dir, "distill", distill_id)
        for distill_id in _distills_naming(experiment_dir, kind, run_id)
    )


def _distills_naming(experiment_dir: Path | str, kind: str, run_id: str) -> list[str]:
    """The ids of the distill runs whose record names a dataset (``kind`` ``dataset``:
    ``stages.label.dataset_id``) or a model (``model``: ``stages.train.model_id``) as
    the one its stage made. Empty for any other kind. The one place that reads a
    distill's stages for this: :func:`_owner_listed` asks it for reconcile, and
    ``Experiment._refuse_while_a_distill_will_use`` for a delete and a resume."""
    named = {"dataset": ("label", "dataset_id"), "model": ("train", "model_id")}
    if kind not in named:
        return []
    stage_name, id_field = named[kind]
    return [
        record["id"]
        for record in distill_store.list_runs(experiment_dir, skipped=[])
        if ((record.get("stages") or {}).get(stage_name) or {}).get(id_field) == run_id
        and record.get("id")
    ]


def _run_status(run) -> str:
    """A job handle's status, or ``failed`` if its envelope cannot be read at all.

    ``run.status`` is a file read. Asking for it is the last thing the orchestrator does with a
    recording, and it must not be able to raise there — a status we cannot read after the job
    has finished is not a healthy recording, so the honest answer is ``failed`` rather than an
    exception escaping into the batch loop.
    """
    # noqa: BLE001 — an envelope we cannot read is a recording we cannot vouch for.
    try:
        return run.status
    except Exception as exc:  # noqa: BLE001
        _log.warning("could not read a job's status (%s)", exc)
        return "failed"


def _run_error(run) -> str | None:
    """A job handle's error, or a note that it cannot be read: :func:`_run_status`'s twin, read
    in the same place and for the same reason."""
    try:
        return run.error
    except Exception as exc:  # noqa: BLE001 — an unreadable reason is still an answer
        return f"its error could not be read ({type(exc).__name__}: {exc})"


def _stop_abandoned_job(run, what: str) -> None:
    """Stop a job whose driver is leaving before the job ended. Never raises.

    A coordinator that stops following a job, because ``wait()`` raised or anything else took
    it out of its loop, is the last thing that would ever stop the job: its backstop writes the
    run's terminal status, reconcile-on-open then skips the run, and the worker goes on with
    nothing watching it (#260, a labeling worker on the GPU for 9.5 minutes under a ``failed``
    distill). A job that already ended is left alone, so its own outcome is not overwritten
    with ``cancelled``; a status that cannot be read is treated as still running.

    It runs on the way out of an exception, so it logs rather than raises: the caller's error
    is the one to report. ``tests/api/test_abandoned_jobs.py`` is the class.
    """
    with contextlib.suppress(Exception):
        if run.status not in ACTIVE_STATUSES:
            return
    try:
        run.cancel()
    except Exception as exc:  # noqa: BLE001 — on the way out of the caller's own error
        _log.warning(
            "could not stop %s %s (%s: %s): its worker may still be running",
            what,
            getattr(run, "id", "?"),
            type(exc).__name__,
            exc,
        )


def _base_name(path: str) -> str:
    """The last component of a path written on either platform — a cell pasted from
    Windows Explorer splits on backslashes even when this runs on Linux."""
    return re.split(r"[\\/]", path.strip())[-1]


def _video_file_key(path: str) -> str:
    return _base_name(path).lower()


def _match_error(
    what: str, value: str, recording_ids: list[str], names: dict[str, str]
) -> str | None:
    """The refusal for a key that names no recording or several, in the user's terms."""
    if not recording_ids:
        return f"unknown {what} {value!r} — not in this experiment"
    if len(recording_ids) > 1:
        matched = ", ".join(repr(names.get(rid, rid)) for rid in recording_ids)
        return f"{what} {value!r} matches several recordings: {matched}"
    return None


class RunOrchestrator:
    """Runs one processing module over a recording selection (§15), under the job queue
    (§6 *Coordinators under the queue*). Runs **inside the detached coordinator
    subprocess** (``executor/coordinator.py``): its ``emit`` sink publishes each
    aggregate ``ProcessingProgress`` to ``runs/<id>/progress.json`` and it keeps the
    experiment-level ``run.yaml`` index current, so the whole run completes even with
    the launching app closed.

    **It does not decide when a recording starts.** The queue's scheduler gives each
    recording (a *piece* of the run's entry) its GPUs or its slot. Every tick this reads
    its pieces in ``queue.json`` and starts each one that was given something:
    ``Recording._start`` (the recording's check, its ``recording.yaml`` entry, its own
    worker and output dir, Tenet 5), then ``started``, the recording's progress, the
    wait for its end, and ``finished``. How many recordings run at once is what the
    scheduler gave. The run ends when every piece has ended.

    **A cancel of one recording that was given something is this coordinator's to act
    on.** The scheduler cannot end such a piece itself: the worker may be starting at
    that moment, on GPUs that would go to the next piece. It writes the cancel on the
    piece (``cancel_requested``) and keeps the piece's GPUs for it. This starts no
    worker for such a piece, or stops the one it started, at once, and its ``finished``
    is what ends the piece.

    ``queue`` is the run's entry in the queue; left out, the one the scheduler named
    when it started this process. ``status`` is the record's status as the coordinator
    found it: ``pending`` until the first piece starts. ``upstream_runs`` is the record's:
    the runs the launch chose for each recording, which are what a recording's start
    reads, the first time and after a restart."""

    def __init__(
        self,
        experiment: "Experiment",
        run_id: str,
        module_id: str,
        recording_ids: list[str],
        config: dict,
        emit: Callable[[ProcessingProgress], None],
        created_at: str,
        per_recording: dict[str, dict] | None = None,
        *,
        queue: QueueLink | None = None,
        status: str | None = None,
        upstream_runs: Mapping[str, Mapping[str, str]] | None = None,
    ) -> None:
        self.id = run_id
        self._experiment = experiment
        self._queue = QueueLink.from_environment() if queue is None else queue
        self._module_id = module_id
        self._upstream_runs = dict(upstream_runs or {})
        self._recording_ids = list(recording_ids)
        # The coordinator reads config from the (JSON) run record, where _jsonable
        # flattened the typed values; restore them before Recording.run re-validates,
        # whose checks read compute.backend / prompt.targets (not dicts).
        self._config = _typed_config(config)
        # Wrapped once, here, rather than guarded at each of the five call sites: publishing the
        # aggregate bar is reporting, and one of those sites is in `run()` itself — outside every
        # handler — where a failed write escapes to the coordinator's backstop and fails the
        # whole run. A rule applied per call site is a rule the sixth call site will not get.
        # The activity log rides the same wrapper, for the reason the comment above gives: one
        # site rather than five, so the sixth gets it too. It is sampled *after* the publish —
        # a bar frame is the thing a user is waiting on, and the log is the thing they read
        # afterwards. Its own write is `best_effort` in turn, so a log error cannot even reach
        # this wrapper's guard, let alone the coordinator's backstop.
        self._activity = activity.ActivityLog(
            runs_store.run_dir(experiment.dir, run_id)
        )
        #: A per-recording ETA needs a clock that restarts when the recording does, which is
        #: exactly what `PhaseClock` already does for phases — the run-wide rate cannot answer
        #: "is *this* recording stuck" when recordings differ by hours.
        self._unit_clock = progress_mod.PhaseClock(time.monotonic())

        def publish(p: ProcessingProgress) -> None:
            emit(p)
            self._log_activity(p)

        self._emit = progress_mod.best_effort("run progress")(publish)
        self._created_at = created_at
        self._start = time.monotonic()
        self._cancelled = threading.Event()
        self._live: dict[str, RunHandle] = {}  # recordings currently in flight
        self._lock = threading.Lock()  # guards _live / _per_recording / _done / record
        # A retry re-enters an existing record: seeding the prior per-recording results
        # makes this run drive only what isn't complete, while _finalize still sees a
        # status for every recording (it rolls up complete only when len(statuses) == n).
        # A fresh run passes nothing, so every recording is pending — unchanged.
        self._per_recording: dict[str, dict] = dict(per_recording or {})
        self._done = sum(
            1 for v in self._per_recording.values() if v.get("status") == "complete"
        )
        # The mark this coordinator started from. The bar spans the whole run, but
        # _elapsed() only buys the recordings run from here, so the ETA divides by the
        # work since this point (0 for a fresh run).
        self._done_at_start = self._done
        # Iterate recording_ids, not _per_recording: a recording the coordinator never
        # launched is absent from the map entirely and must still count as pending.
        self._pending_ids = [
            sid
            for sid in self._recording_ids
            if self._per_recording.get(sid, {}).get("status") != "complete"
        ]
        # `pending` until the first piece starts (§6 *States*); a coordinator started
        # again for a run that a restart cut off finds its record `running`.
        self._status = status or JobStatus.PENDING.value
        #: One thread for each piece this coordinator is doing, by the piece's key.
        self._threads: dict[str, threading.Thread] = {}
        #: The pieces whose end this coordinator has recorded.
        self._ended: set[str] = set()
        #: The pieces whose job this coordinator has stopped, or is stopping, because
        #: the queue was asked to cancel the recording after it was given something.
        self._stopped_for_cancel: set[str] = set()
        #: Set when queue.json no longer lists the run's entry.
        self._left_queue = False
        #: What took a piece's thread out of its work, for the run's own loop to raise.
        self._thread_error: BaseException | None = None

    def run(self) -> None:
        # Isolation boundary (like the executor worker): a per-recording failure is
        # recorded and the batch continues (D5); the finally guarantees a terminal
        # run.yaml even if the loop raises.
        n = len(self._recording_ids)
        if not self._pending_ids:  # a retry with nothing left to drive
            self._finalize(n)
            return
        # Publish recordings done/n immediately so a reattaching client always has a bar.
        # done is 0 for a fresh run and the seeded count for a retry, and the named
        # recording is the first *pending* one — recording_ids[0] may already be finished.
        self._emit(
            ProcessingProgress(
                self._done,
                n,
                self._pending_ids[0],
                None,
                self._elapsed(),
                self._done_at_start,
            )
        )
        try:
            # What a restart cut off is settled before anything is started.
            self._settle_cut_off()
            self._follow_queue()
        except BaseException as exc:
            self._stop_live_jobs(exc)
            # Each stopped job's own thread records its end; the roll-up comes after.
            for thread in list(self._threads.values()):
                thread.join(timeout=_STOPPED_PIECE_WAIT_S)
            raise
        finally:
            self._finalize(n)
            # The log's end is the run's end, not the last row its throttle kept (#32).
            self._activity.finish(elapsed_s=self._elapsed())

    def end_cancelled(self) -> None:
        """End a run that was cancelled before this coordinator started anything: every
        recording that has not run is recorded as not run, the run ``cancelled``, as
        ``Experiment.cancel_run`` rolls it up. Starts nothing."""
        self._cancelled.set()
        self._finalize(len(self._recording_ids))

    # ----------------------------------------------------- what a restart cut off
    def _settle_cut_off(self) -> None:
        """Settle each recording that an earlier coordinator of this run left active.

        That coordinator was lost, to a restart of the computer or because Detail
        stopped, while the recording's worker ran. A worker that wrote its terminal
        status is adopted, and told to the queue as ``finished``. One still alive is
        followed to its end. Otherwise the recording was cut off: its
        ``recording.yaml`` entry is ``failed``, and its place in the run goes back to
        ``pending`` with no run id, so the recording runs again under a new one, as
        ``Experiment.retry_run`` resets it.
        """
        module = PROCESSING_MODULES.get(self._module_id)
        if module is None or module.batch:
            return
        for sid in self._recording_ids:
            entry = self._per_recording.get(sid) or {}
            stage_run_id = entry.get("run_id")
            if entry.get("status") not in ACTIVE_STATUSES or stage_run_id is None:
                continue
            recording = self._experiment.get_recording(sid)
            job_dir = recording.dir / module.output_path(stage_run_id).rstrip("/")
            try:
                envelope = rundir.read_envelope(job_dir)
            except (OSError, StoredFormatError, ValueError):
                envelope = None
            status = None if envelope is None else envelope.get("status")
            if status is not None and status not in ACTIVE_STATUSES:
                with contextlib.suppress(FileNotFoundError, ValueError, KeyError):
                    recording._set_run_status(module.runs_key, stage_run_id, status)
                adopted = {"run_id": stage_run_id, "status": status}
                if status != JobStatus.COMPLETE.value:
                    adopted["error"] = envelope.get("error")
                with self._lock:
                    self._per_recording[sid] = adopted
                    self._done += 1
                    self._ended.add(sid)
                    self._record_best_effort()
                self._queue.tell(
                    "finished", key=sid, status=status, error=adopted.get("error")
                )
            elif status is not None and worker_alive(job_dir):
                followed = _RecordedRun(
                    AttachedJobRun(
                        job_dir, stage_run_id, experiment_dir=self._experiment.dir
                    ),
                    recording,
                    stage_run_id,
                    module.runs_key,
                )
                with self._lock:
                    self._live[sid] = followed
                self._in_a_thread(sid, self._follow, sid, followed)
            else:
                if envelope is not None:
                    with contextlib.suppress(OSError, StoredFormatError, ValueError):
                        rundir.set_status(job_dir, JobStatus.FAILED, error=_CUT_OFF)
                with contextlib.suppress(FileNotFoundError, ValueError, KeyError):
                    recording._set_run_status(
                        module.runs_key, stage_run_id, JobStatus.FAILED.value
                    )
                with self._lock:
                    self._per_recording[sid] = {
                        "run_id": None,
                        "status": JobStatus.PENDING.value,
                    }
                    self._record_best_effort()

    # ------------------------------------------------------- what the queue gives
    def _follow_queue(self) -> None:
        """Start each piece the queue gives something, until every piece has ended.

        Every ``SCHEDULER_TICK_S``, and sooner when ``queue.json`` was written again
        (``QueueLink.wait_for_change``), this reads the run's pieces in ``queue.json``.
        A piece that is ``starting`` and was not taken since that grant is started in
        a thread of its own. A cancel of the run stops it taking more; the pieces that
        run are the caller's to stop, as today. With no scheduler answering, the file
        does not change and this keeps waiting, with the experiment's lock kept fresh.
        """
        taken: dict[str, object] = {}
        while True:
            if self._thread_error is not None:
                raise self._thread_error
            self._queue.flush()
            if self._cancel_requested():
                break
            try:
                pieces = self._queue.pieces()
            except NotInQueueError:
                # Cancelled as a whole (its marker was written before the queue was
                # told), or the queue's file was put back from before this run was added.
                self._left_queue = True
                self._cancel_requested()
                break
            if pieces is not None:
                for piece in pieces:
                    self._look_at(piece, taken)
                ended = all(piece.get("state") in ENDED_STATES for piece in pieces)
                if ended and not self._working():
                    break
            self._queue.wait_for_change(SCHEDULER_TICK_S)
        # The pieces still running end by themselves, or are stopped by the cancel.
        for thread in list(self._threads.values()):
            thread.join()
        if self._thread_error is not None:
            raise self._thread_error

    def _working(self) -> bool:
        return any(thread.is_alive() for thread in self._threads.values())

    def _in_a_thread(self, key: str, target: Callable, *args) -> None:
        """Do one piece in a thread of its own. Whatever takes the thread out of its
        work is raised by the run's own loop, which stops the jobs still in flight
        and ends the run: a piece whose thread died would otherwise never end, and
        the run would wait for it for ever."""

        def work() -> None:
            try:
                target(*args)
            except BaseException as exc:  # noqa: BLE001 — raised again by the loop
                if self._thread_error is None:
                    self._thread_error = exc

        thread = threading.Thread(target=work, name=f"piece-{key}", daemon=True)
        self._threads[key] = thread
        thread.start()

    def _look_at(self, piece: Mapping, taken: dict[str, object]) -> None:
        key = str(piece.get("key"))
        state = piece.get("state")
        running = self._threads.get(key)
        if piece.get(queue_store.CANCEL_REQUESTED) is True and state in (
            "starting",
            "running",
        ):
            # A cancel of this one recording, which came after the queue had given
            # it something. The piece keeps its GPUs until this coordinator says
            # `finished`.
            granted_at = piece.get("granted_at")
            if running is not None and running.is_alive():
                # Its thread starts no worker once it sees the cancel; a worker it
                # had already started is stopped here.
                self._stop_cancelled(key, wait=False)
            elif state == "starting" and not (
                key in taken and taken[key] == granted_at
            ):
                # Not taken yet: no worker is started for it.
                taken[key] = granted_at
                self._record_cancelled_before_start(key)
            return
        if state == "starting":
            granted_at = piece.get("granted_at")
            if (running is not None and running.is_alive()) or (
                key in taken and taken[key] == granted_at
            ):
                return
            taken[key] = granted_at
            self._take(key, self._queue.grant(piece))
        elif state == "cancelled":
            self._record_not_run(key, piece)
        elif state == "done":
            self._record_ended_elsewhere(key, piece)

    def _take(self, key: str, grant: Grant) -> None:
        """Start the piece ``key``, which the queue has just given something."""
        module = PROCESSING_MODULES.get(self._module_id)
        with self._lock:
            if self._status != JobStatus.RUNNING.value:
                # The run is `running` from its first piece's start.
                self._status = JobStatus.RUNNING.value
                self._record_best_effort()
        if module is not None and module.batch:
            self._in_a_thread(key, self._run_batch_piece, module, key)
        elif key in self._recording_ids:
            self._in_a_thread(key, self._run_recording, key, grant)
        else:
            self._queue.tell(
                "finished",
                key=key,
                status=JobStatus.FAILED.value,
                error=f"run {self.id} has no recording {key}",
            )

    def _record_cancelled_before_start(self, key: str) -> None:
        """One recording the queue had given something, cancelled before a worker was
        started for it: recorded as a waiting recording's cancel is, and told to the
        queue, whose piece ends with this ``finished``."""
        if key in self._ended or key not in self._recording_ids:
            return
        prior = self._per_recording.get(key) or {}
        self._record_end(
            key,
            {
                "run_id": prior.get("run_id"),
                "status": JobStatus.CANCELLED.value,
                "error": _CANCELLED_BEFORE_START,
            },
        )

    def _stop_cancelled(self, key: str, *, wait: bool) -> None:
        """Stop the job of a recording that the queue was asked to cancel after its
        worker was started. Once for each job; nothing while the recording has no job
        yet. The recording's own thread then records how the job ended and tells the
        queue ``finished``, as for any job.

        Args:
            wait: Stop it in the calling thread. Otherwise in a thread of its own: the
                run's loop must not wait on one job while it has other pieces to start.
        """
        with self._lock:
            run = self._live.get(key)
            if run is None or key in self._stopped_for_cancel:
                return
            self._stopped_for_cancel.add(key)
        what = f"the cancelled job for {key}"
        if wait:
            _stop_abandoned_job(run, what)
        else:
            threading.Thread(
                target=_stop_abandoned_job,
                args=(run, what),
                name=f"stop-{key}",
                daemon=True,
            ).start()

    def _record_not_run(self, key: str, piece: Mapping) -> None:
        """One waiting recording that the queue cancelled: recorded as not run."""
        if key in self._ended or key not in self._recording_ids:
            return
        n = len(self._recording_ids)
        with self._lock:
            self._ended.add(key)
            prior = self._per_recording.get(key) or {}
            if prior.get("status") in ACTIVE_STATUSES or not prior:
                self._per_recording[key] = {
                    "run_id": prior.get("run_id"),
                    "status": JobStatus.CANCELLED.value,
                    "error": _CANCELLED_BEFORE_START,
                }
                self._done += 1
                self._record_best_effort()
                self._emit(
                    ProcessingProgress(
                        self._done, n, key, None, self._elapsed(), self._done_at_start
                    )
                )

    def _record_ended_elsewhere(self, key: str, piece: Mapping) -> None:
        """A piece the queue holds as ended that this coordinator did not end: an
        earlier coordinator of the run started it and was lost before it wrote the
        recording into the run's record. The queue's own outcome is recorded."""
        if key in self._ended or key not in self._recording_ids:
            return
        running = self._threads.get(key)
        if running is not None and running.is_alive():
            return
        with self._lock:
            self._ended.add(key)
            prior = self._per_recording.get(key) or {}
            if prior and prior.get("status") not in ACTIVE_STATUSES:
                return
            status = piece.get("status") or JobStatus.FAILED.value
            entry = {
                "run_id": piece.get("stage_run_id") or prior.get("run_id"),
                "status": status,
            }
            if status != JobStatus.COMPLETE.value:
                entry["error"] = piece.get("reason")
            self._per_recording[key] = entry
            self._done += 1
            self._record_best_effort()

    def _run_batch_piece(self, module, key: str) -> None:
        """A batch module's one piece: the whole subset, run in this process. The queue
        is told this process is the one doing it."""
        run_dir = runs_store.run_dir(self._experiment.dir, self.id)
        self._queue.tell(
            "started",
            key=key,
            pid=os.getpid(),
            stage_run_id=None,
            run_dir=run_dir.relative_to(self._experiment.dir).as_posix(),
        )
        self._run_batch(module, len(self._recording_ids))
        statuses = {entry.get("status") for entry in self._per_recording.values()}
        failed = next(
            (e.get("error") for e in self._per_recording.values() if e.get("error")),
            None,
        )
        self._ended.add(key)
        self._queue.tell(
            "finished",
            key=key,
            status=(
                JobStatus.COMPLETE.value
                if statuses == {JobStatus.COMPLETE.value}
                else JobStatus.FAILED.value
            ),
            error=failed,
        )

    def _run_batch(self, module, n: int) -> None:
        """Run a batch module once over the whole subset, mapping its
        ``(stage, fraction, detail)`` progress onto the aggregate bar. On success every
        recording shares the produced run id; on failure the whole batch is failed (a batch
        is atomic — retry re-runs it whole)."""

        def on_progress(stage: str, fraction: float, detail: str) -> None:
            # Fold the run's fraction into the aggregate bar: recordings_done is the whole
            # recordings written, and the remainder rides `inner` so the bar moves *within*
            # a recording — a single-recording batch would otherwise sit at 0 until the end.
            fraction = min(max(fraction, 0.0), 1.0)
            # Cap the whole-recordings count at n-1 so the "(k/n)" label never reads
            # "(n+1/n)" at fraction 1.0; the remainder rides `within`, so the folded
            # fraction stays exact.
            done = min(int(fraction * n), max(n - 1, 0))
            within = fraction * n - done
            current = (
                detail if detail in self._recording_ids else self._recording_ids[0]
            )
            inner = BatchProgressEvent(
                frames_done=round(within * 1000),
                frames_total=1000,
                message=stage,
            )
            # `self._emit` cannot raise (see __init__). It matters most here: this call is made
            # from inside the batch module's own loop, so a raised write would surface as the
            # *module* failing and take every recording in the run with it.
            self._emit(
                ProcessingProgress(
                    done, n, current, inner, self._elapsed(), self._done_at_start
                )
            )

        try:
            produced = module.run_batch(
                self._experiment,
                self._recording_ids,
                self._config,
                on_progress,
                self._cancelled,
            )
            entry = {"run_id": produced, "status": "complete"}
        except Exception as exc:  # noqa: BLE001 — boundary: record + finalize (D5)
            entry = {
                "run_id": None,
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
        with self._lock:
            for sid in self._recording_ids:
                self._per_recording[sid] = dict(entry)
            self._done = sum(
                1 for v in self._per_recording.values() if v.get("status") == "complete"
            )
            self._write_record()

    def _log_activity(self, p: "ProcessingProgress") -> None:
        """One activity row for this emission, with both ETAs kept apart.

        ``eta_run_s`` divides the run's own fraction by this coordinator's elapsed;
        ``eta_unit_s`` divides the recording's frames by the time since *that recording* started.
        Deriving the second from the first is the tempting shortcut and is wrong by hours on a
        cohort whose recordings differ by hours — which is the case this exists for.
        """
        inner = p.inner
        done = getattr(inner, "frames_done", 0) or 0
        total = getattr(inner, "frames_total", 0) or 0
        now = time.monotonic()
        unit_fraction = (done / total) if total else 0.0
        run_fraction = (
            (p.recordings_done + min(unit_fraction, 1.0)) / p.recordings_total
            if p.recordings_total
            else 0.0
        )
        self._activity.sample(
            activity.make_row(
                elapsed_s=p.elapsed_s,
                unit=p.current_recording,
                unit_index=min(p.recordings_done + 1, p.recordings_total or 1),
                unit_total=p.recordings_total,
                phase=getattr(inner, "message", "") or "",
                done=done,
                total=total,
                eta_unit_s=self._unit_clock.eta(
                    p.current_recording, unit_fraction, now
                ),
                eta_run_s=progress_mod.remaining_seconds(run_fraction, p.elapsed_s),
            )
        )

    def _elapsed(self) -> float:
        return time.monotonic() - self._start

    def _cancel_requested(self) -> bool:
        if self._cancelled.is_set() or runs_store.cancel_requested(
            self._experiment.dir, self.id
        ):
            self._cancelled.set()
            return True
        return False

    def _run_recording(self, sid: str, grant: Grant) -> None:
        """Do one recording, which the queue gave ``grant``: start it, tell the queue
        it started, pump its progress, wait for its end, record it, and tell the queue
        it finished. So everything a recording's end writes is written before its
        ``finished``."""
        if self._cancel_requested():  # given, and the run was cancelled first
            return
        # **Only the work's own outcome may fail the recording.** The `except` covers the
        # start and nothing else; everything after it is bookkeeping — writing the run record,
        # pumping progress — and a bookkeeping failure says nothing about the job. Sharing one
        # handler is #289: a transient Windows error on the coordinator's own `progress.json`
        # marked a healthy recording failed, and because the handler sits before `wait()` it
        # also abandoned a live worker, which kept the GPU and stalled the rest of the batch.
        try:
            recording_config = dict(self._config)
            recording_config["processing_run_id"] = self.id
            module = PROCESSING_MODULES.get(self._module_id)
            if module is not None:
                recording_config = run_spec.with_upstream_runs(
                    module, sid, recording_config, self._upstream_runs.get(sid) or {}
                )
            run = self._experiment.get_recording(sid)._start(
                self._module_id,
                recording_config,
                grant,
                code=code_copies.current_copy(),
            )
        except CancelledBeforeStartError:
            # The cancel came while the recording's check ran: nothing was reserved,
            # and no worker was started.
            self._record_cancelled_before_start(sid)
            return
        except Exception as exc:  # noqa: BLE001 — boundary; record + continue
            # A recording whose check fails at its start ends `failed` with the check's
            # message, and no worker is started.
            prior = self._per_recording.get(sid, {})
            self._record_end(
                sid,
                {
                    "run_id": prior.get("run_id"),
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )
            return
        with self._lock:
            self._live[sid] = run
            self._per_recording[sid] = {
                "run_id": run.id,
                "status": _run_status(run),
            }
            self._record_best_effort()
        run_dir = getattr(run, "run_dir", None)
        if run_dir is not None:
            self._queue.tell(
                "started",
                key=sid,
                pid=local.started_worker_pid(run_dir),
                stage_run_id=run.id,
                run_dir=Path(run_dir).relative_to(self._experiment.dir).as_posix(),
            )
        # A cancel of this recording that came between its check and here: the worker
        # has been started, and is stopped at once, before its runner has begun where
        # the worker is still starting (a job whose cancel marker is set runs nothing).
        # The queue has kept the piece's GPUs for it meanwhile. A cancel that comes
        # after this look is seen by the run's own loop (`_look_at`).
        if queue_store.piece_cancel_requested(grant.entry_id, grant.step, grant.key):
            self._stop_cancelled(sid, wait=True)
        self._follow(sid, run)

    def _follow(self, sid: str, run) -> None:
        """Follow a recording's job to its end and record it: one this coordinator
        started, or one that outlived the coordinator before it."""
        n = len(self._recording_ids)
        self._pump(run, sid, n)
        # Always reached, and never skipped by a bookkeeping error above: `wait` is the
        # only writer of this job's terminal status into its `recording.yaml`, and every
        # downstream gate reads that copy.
        try:
            run.wait()
        except Exception:  # noqa: BLE001 — the job's status below is what counts
            # A job this driver cannot wait for is one it would move on beside, its
            # worker still on the GPU next to the next recording's (#260).
            _stop_abandoned_job(run, f"the job for {sid}")
        entry = {"run_id": run.id, "status": _run_status(run)}
        if entry["status"] != "complete":  # surface the worker's reason (D5)
            entry["error"] = _run_error(run)
        self._record_end(sid, entry)

    def _record_end(self, sid: str, entry: dict) -> None:
        """Write how a recording ended into the run's record, then tell the queue."""
        n = len(self._recording_ids)
        with self._lock:
            self._live.pop(sid, None)
            self._per_recording[sid] = entry
            self._ended.add(sid)
            self._done += 1
            self._record_best_effort()
            # Republish so recordings_done advances promptly between recordings.
            self._emit(
                ProcessingProgress(
                    self._done, n, sid, None, self._elapsed(), self._done_at_start
                )
            )
        self._queue.tell(
            "finished", key=sid, status=entry["status"], error=entry.get("error")
        )

    def _stop_live_jobs(self, exc: BaseException) -> None:
        """Stop every recording's job still in flight when ``run()`` is left by an exception,
        and record how each ended, before ``_finalize`` rolls the run up.

        Without it the backstop in ``executor/coordinator.py`` wrote the run ``failed`` or
        ``cancelled`` with those workers still running and nothing left to follow them (#260).
        An interrupt is recorded as a cancel, as that backstop always recorded it.
        """
        if isinstance(exc, KeyboardInterrupt):
            self._cancelled.set()
        with self._lock:
            live = dict(self._live)
        for sid, run in live.items():
            _stop_abandoned_job(run, f"the job for {sid}")
            entry = {"run_id": run.id, "status": _run_status(run)}
            # A job that finished before the exception keeps its outcome, with no error.
            if entry["status"] != "complete":
                entry["error"] = (
                    f"stopped with its run's coordinator ({type(exc).__name__}: {exc})"
                )
            with self._lock:
                self._live.pop(sid, None)
                self._per_recording[sid] = entry

    def _pump(self, run, sid: str, n: int) -> None:
        """Forward a recording's progress to the aggregate bar. Reporting only — never raises.

        The emit cannot raise on its own (see ``__init__``); what this adds is the other half,
        the **stream**. ``run.progress()`` polls the worker's envelope, so it is file I/O too,
        and an exhausted read would otherwise reach the caller's boundary and be recorded as the
        job failing. Ending the pump early costs a stalled bar and nothing else — the wait that
        follows is what decides the recording's fate.
        """
        try:
            for event in run.progress():
                self._emit(
                    ProcessingProgress(
                        self._done, n, sid, event, self._elapsed(), self._done_at_start
                    )
                )
        except Exception as exc:  # noqa: BLE001 — reporting on the work, not the work
            _log.warning(
                "progress stream for %s stopped early (%s: %s); the run goes on "
                "without live progress",
                sid,
                type(exc).__name__,
                exc,
            )

    def _record_best_effort(self) -> None:
        """Persist the run record, tolerating a transient write failure.

        The record is re-written on every recording boundary, so a lost write is corrected by
        the next one. The last one has no next one, and :meth:`Experiment._reconcile_run` is
        what corrects that: it recomputes the status from each recording's own ``job.json``
        rather than trusting this index, on the next experiment open or run attach.

        Raising instead would let the index that *describes* the run decide whether the run
        failed. (This used to say `_finalize` was the corrector, which stopped being true the
        moment `_finalize` became the thing that needed correcting.)
        """
        try:
            self._write_record()
        except Exception as exc:  # noqa: BLE001 — the index, not the work
            _log.warning(
                "could not update run record %s (%s: %s) — retried at the next boundary",
                self.id,
                type(exc).__name__,
                exc,
            )

    def _finalize(self, n: int) -> None:
        """Compute the run's terminal status and record it. Best-effort, like every other
        write in this class.

        It runs in ``run()``'s ``finally``, outside every handler, so raising here does not
        merely lose the record — it escapes into ``executor/coordinator.py``'s backstop and is
        written down as ``failed: coordinator error``. A run whose every recording completed,
        recorded as failed, because of one transient ``PermissionError`` on a network share.

        Swallowing it loses nothing, which is the part worth knowing: the record stays
        ``running`` — still in ``ACTIVE_STATUSES`` — and :meth:`Experiment._reconcile_run`
        recomputes the status from each recording's own ``job.json``, the evidence rather than
        the index, on the next experiment open or run attach. That is the same backstop which
        already has to survive a SIGKILL, and a lost write is strictly less damage than one.
        """
        cancelled = self._cancelled.is_set() or (
            self._left_queue and self._cancel_requested()
        )
        if cancelled:
            unlaunched = (JobStatus.CANCELLED.value, _CANCELLED_FIRST)
        elif self._left_queue:
            # With the reason the queue kept for this run's entry, when it kept one:
            # a coordinator that could not be started for it (§6 *What it starts*).
            kept = not_started_reason(
                self._experiment.dir, "processing", self.id, self._queue.entry_id
            )
            unlaunched = (JobStatus.FAILED.value, kept or NOT_IN_THE_QUEUE)
        else:
            unlaunched = (JobStatus.FAILED.value, _COORDINATOR_STOPPED_FIRST)
        # A recording that waited and was never started (a retry, or the settling of a
        # cut-off piece, left it `pending` with no run id) ends as one never launched.
        for sid in self._recording_ids:
            waiting = self._per_recording.get(sid)
            if (
                waiting is not None
                and waiting.get("run_id") is None
                and waiting.get("status") in ACTIVE_STATUSES
            ):
                self._per_recording[sid] = {
                    "run_id": None,
                    "status": unlaunched[0],
                    "error": unlaunched[1],
                }
        self._status = roll_up_run_status(
            self._recording_ids,
            self._per_recording,
            cancelled=cancelled,
            unlaunched=unlaunched,
        )
        if cancelled:
            # A cancel is the user's decision even when it landed after the last recording
            # finished; the record says so, as it always has.
            self._status = JobStatus.CANCELLED.value
        self._record_best_effort()

    def _write_record(self) -> None:
        runs_store.write_run(
            self._experiment.dir,
            self.id,
            {
                "id": self.id,
                "module_id": self._module_id,
                "recording_ids": self._recording_ids,
                "config": _jsonable(self._config),
                **(
                    {"upstream_runs": self._upstream_runs}
                    if self._upstream_runs
                    else {}
                ),
                "per_recording": self._per_recording,
                "status": self._status,
                "created_at": self._created_at,
            },
        )


class AttachedRun(RunHandle):
    """Reattachable handle over a durable processing run (§15). Works from **any**
    process — the launching app, a GUI reopen, ``detail process attach`` — by
    polling the coordinator's ``runs/<id>/progress.json`` + ``run.yaml`` rather than
    holding an in-memory orchestrator. If the coordinator is gone, it reconciles the
    run to a terminal status (the SIGKILL backstop) so ``progress`` never hangs."""

    def __init__(
        self, experiment: "Experiment", run_id: str, poll_interval: float = 0.25
    ):
        self.id = run_id
        self._experiment = experiment
        self._poll = poll_interval
        #: How many looks in a row found no live coordinator (:meth:`_ended`).
        self._dead_reads = 0

    @property
    def owns_worker(self) -> bool:
        """False — the worker belongs to whoever launched it, which is the point of reattaching.

        This is what makes ``Ctrl-C`` detach rather than cancel on every surface that streams a
        reattached run, without any of them having to remember to ask for it.
        """
        return False

    @property
    def status(self) -> str:
        return runs_store.read_run(self._experiment.dir, self.id).get("status")

    @property
    def error(self) -> str | None:
        record = runs_store.read_run(self._experiment.dir, self.id)
        for entry in (record.get("per_recording") or {}).values():
            if entry.get("error"):
                return entry["error"]
        return None

    @property
    def waiting(self) -> str | None:
        """The queue's waiting text while the run waits; ``None`` once it has started."""
        return waiting_text(self._experiment.dir, "run", self.id)

    def progress(self) -> Iterator[ProcessingProgress]:
        last = None
        self._dead_reads = 0
        while True:
            record = runs_store.read_run(self._experiment.dir, self.id)
            data = runs_store.read_progress(self._experiment.dir, self.id)
            if data is not None and data != last:
                yield processing_progress_from_dict(data)
                last = data
            if self._ended(record):
                return
            time.sleep(self._poll)

    def ended(self) -> bool:
        """Whether the run has ended, by one look, for a caller that polls the run
        itself and must not wait for ever.

        The look is the one :meth:`progress` and :meth:`wait` make between two reads: a
        run whose coordinator is gone, or that waits with none while no queue lists it,
        is settled by reconcile's rules once two looks in a row have found it so
        (§6 *Reconcile on open and the attach backstops*). A run the queue lists is
        left to the queue, and is not ended.
        """
        return self._ended(runs_store.read_run(self._experiment.dir, self.id))

    def _ended(self, record: dict) -> bool:
        """:meth:`ended`, for the record the caller has just read."""
        if record.get("status") not in ACTIVE_STATUSES:
            return True
        # Cheap liveness on the hot path (no ps every poll); the
        # authoritative PID-reuse-guarded check runs inside _reconcile_run only
        # once the coordinator looks gone for two consecutive polls.
        #
        # No coordinator pid is a dead read too. A run that waits in the queue has
        # none, and _reconcile_run leaves it alone while the queue lists it. One
        # that no queue lists will never be started, and nothing else would end
        # a wait for it (§6, rule 7: nothing waits for ever).
        pid = runs_store.read_coordinator_pid(self._experiment.dir, self.id)
        if pid is not None and pid_alive(pid):
            self._dead_reads = 0
            return False
        self._dead_reads += 1
        if self._dead_reads < 2:
            return False
        self._dead_reads = 0
        self._experiment._reconcile_run(record)
        return (
            runs_store.read_run(self._experiment.dir, self.id).get("status")
            not in ACTIVE_STATUSES
        )

    def wait(self) -> "AttachedRun":
        for _ in self.progress():
            pass
        return self

    def cancel(self) -> None:
        self._experiment.cancel_run(self.id)


@dataclass
class DatasetRef:
    """Lightweight index entry for a training dataset (§12) — for listings."""

    id: str
    name: str
    status: str
    n_train: int
    n_val: int
    #: Read by `api/active.py` for the Active-runs "started" column, and to sort the
    #: listing. Every ref here lacked it, so four of the six run kinds showed a blank
    #: cell and sorted last in arbitrary order.
    created_at: str = ""


class AttachedJobRun(RunHandle):
    """Reattachable handle over a **single-job** run — analysis, dataset export, training,
    export (§12/§16). The one-job counterpart to :class:`AttachedRun`.

    The launch-time handles (:class:`AnalysisRun`, :class:`DatasetRun`, :class:`ModelRun`)
    wrap an ``ExecutorRunHandle`` over a ``LocalExecutor`` that keeps run
    dirs in **memory**, populated by ``submit``. That is the whole reason a reopened page
    could not stream a run: a fresh executor has no entry for a job it did not launch. This
    polls the run dir's ``job.json`` instead — the same file the worker writes — so any
    process can stream any run, after an app restart included.

    It is also the SIGKILL backstop for these runs. When the worker is gone and the record
    still reads ``running``, ``progress`` reconciles it to a terminal status instead of
    streaming forever — without which a killed run reads ``running`` for good *and cannot
    be deleted*, since the delete methods refuse an active run. Like every reconcile, it
    writes only where this process holds the experiment (§6): elsewhere a pid read here says
    nothing about a worker on the computer that holds it, so the handle keeps following.
    """

    def __init__(
        self,
        run_dir: Path | str,
        run_id: str,
        finalize: Callable[[Path, str], None] | None = None,
        poll_interval: float = 0.25,
        *,
        experiment_dir: Path | str,
        kind: str | None = None,
    ):
        self.id = run_id
        self._run_dir = Path(run_dir)
        self._experiment_dir = Path(experiment_dir)
        self._finalize_record = finalize
        self._poll = poll_interval
        # The run's kind as the queue's listing names it (``api/active.py::RUN_KINDS``):
        # what the queue is asked by. ``None``: a run the queue is never asked about.
        self._kind = kind

    @property
    def owns_worker(self) -> bool:
        """False — the worker belongs to whoever launched it, which is the point of reattaching.

        This is what makes ``Ctrl-C`` detach rather than cancel on every surface that streams a
        reattached run, without any of them having to remember to ask for it.
        """
        return False

    @property
    def status(self) -> str:
        return rundir.read_status(self._run_dir).value

    @property
    def error(self) -> str | None:
        return rundir.read_envelope(self._run_dir).get("error")

    @property
    def waiting(self) -> str | None:
        """The queue's waiting text while the run waits; ``None`` once it has started."""
        if self._kind is None:
            return None
        return waiting_text(self._experiment_dir, self._kind, self.id)

    def _queue_lists(self) -> bool:
        """Whether the run is the queue's to settle: the queue lists it, or lists the
        distill run it is a stage of."""
        if self._kind is None:
            return False
        return _queue_lists(self._experiment_dir, self._kind, self.id) or _owner_listed(
            self._experiment_dir, self._kind, self.id
        )

    def _step(self) -> tuple[str, str] | None:
        """The kind of the run's step in ``queue.json`` and its id there, or ``None``
        for a run the queue is never asked about."""
        if self._kind is None:
            return None
        return STEP_KINDS[self._kind], self.id

    def progress(self) -> Iterator[ProgressEvent]:
        last = None
        dead_strikes = 0
        while True:
            status = rundir.read_status(self._run_dir)
            event = rundir.read_progress(self._run_dir)
            if event is not None and event != last:
                yield event
                last = event
            if status.value not in ACTIVE_STATUSES:
                self._finalize(status.value)
                return
            # Two consecutive dead reads before believing it: the pid is recorded just
            # after spawn, so a single miss can be a race with a worker still starting.
            pid = rundir.read_pid(self._run_dir)
            if pid is not None and not pid_alive(pid):
                dead_strikes += 1
                if dead_strikes >= 2:
                    # A run the queue lists (cut off by a restart, say) is the queue's
                    # to settle: it keeps being polled.
                    if (
                        experiment_lock.held_here(self._experiment_dir)
                        and not self._queue_lists()
                    ):
                        # The reason the queue kept, when its worker could not be
                        # started again after a restart (§6 *What it starts*).
                        step = self._step()
                        kept = step and not_started_reason(
                            self._experiment_dir, *step, added_as(self._run_dir)
                        )
                        rundir.set_status(
                            self._run_dir,
                            JobStatus.FAILED,
                            error=kept or "worker exited without completing",
                        )
                        self._finalize(JobStatus.FAILED.value)
                        return
                    # Another computer's, only being read (§6), or the queue's.
                    dead_strikes = 0
            elif pid is None and status is JobStatus.PENDING and self._kind is not None:
                # No worker has started for it. It usually waits in the queue; one
                # that no queue lists will never be started, and nothing else would
                # end this loop (§6, rule 7: nothing waits for ever).
                dead_strikes += 1
                if dead_strikes >= 2:
                    dead_strikes = 0
                    if (
                        experiment_lock.held_here(self._experiment_dir)
                        and not self._queue_lists()
                    ):
                        step_kind, run_id = self._step()
                        ended = end_unstarted_job(
                            self._run_dir,
                            experiment_dir=self._experiment_dir,
                            step_kind=step_kind,
                            run_id=run_id,
                        )
                        if ended is not None:
                            self._finalize(ended[0].value)
                            return
            else:
                dead_strikes = 0
            time.sleep(self._poll)

    def _finalize(self, status: str) -> None:
        """Fold the job's terminal status into the run's own record.

        The runner writes the authoritative record on success, so only a record it never
        finalized needs this — a crash or kill leaves the initial ``running`` behind. The
        caller supplies that guarded write, because each run kind keeps its own record
        (``analysis.yaml`` / ``dataset.yaml`` / ``model.yaml`` / ``export_run.yaml``).
        Only where the experiment is held, as :meth:`Experiment._reconcile_job_run`.
        """
        if self._finalize_record is None or not experiment_lock.held_here(
            self._experiment_dir
        ):
            return
        with contextlib.suppress(FileNotFoundError):
            self._finalize_record(self._run_dir, status)

    def wait(self) -> "AttachedJobRun":
        for _ in self.progress():
            pass
        return self

    def cancel(self) -> None:
        cancel_run_dir(self._run_dir)


class DatasetRun(RunHandle):
    """Run handle for a dataset export; reconciles ``dataset.yaml``'s status to
    the executor's terminal status on ``wait`` (the runner writes the full record
    on success; a failure leaves the initial ``running`` record to fix up)."""

    def __init__(
        self, inner: ExecutorRunHandle, experiment: "Experiment", dataset_id: str
    ):
        self._inner = inner
        self._experiment = experiment
        self.id = dataset_id

    @property
    def status(self) -> str:
        return self._inner.status

    @property
    def error(self) -> str | None:
        return self._inner.error

    @property
    def waiting(self) -> str | None:
        """The queue's waiting text while the run waits; ``None`` once it has started."""
        return waiting_text(self._experiment.dir, "dataset", self.id)

    def progress(self):
        return self._inner.progress()

    def wait(self) -> "DatasetRun":
        self._inner.wait()
        datasets_store.set_dataset_status(
            datasets_store.dataset_dir(self._experiment.dir, self.id),
            self._inner.status,
        )
        return self

    def cancel(self) -> None:
        self._inner.cancel()


@dataclass
class ModelRef:
    """Lightweight index entry for a trained model (§12) — for listings."""

    id: str
    name: str
    status: str
    trainer_id: str
    dataset_id: str
    #: Read by `api/active.py` for the Active-runs "started" column, and to sort the
    #: listing. Every ref here lacked it, so four of the six run kinds showed a blank
    #: cell and sorted last in arbitrary order.
    created_at: str = ""
    #: What the model is for: ``"detection"`` (a segmentation / detection student) or
    #: ``"keypoints"`` (a pose student, §12 *Distill keypoints*). The detection picker skips
    #: pose models and the keypoint method picker offers them, by this and nothing else.
    role: str = "detection"


class ModelRun(RunHandle):
    """Run handle for a training run; reconciles ``model.yaml``'s status to the
    executor's terminal status on ``wait`` (the runner fills the full record on
    success; a failure leaves the initial ``running`` record to fix up)."""

    def __init__(
        self, inner: ExecutorRunHandle, experiment: "Experiment", model_id: str
    ):
        self._inner = inner
        self._experiment = experiment
        self.id = model_id

    @property
    def status(self) -> str:
        return self._inner.status

    @property
    def error(self) -> str | None:
        return self._inner.error

    @property
    def waiting(self) -> str | None:
        """The queue's waiting text while the run waits; ``None`` once it has started."""
        return waiting_text(self._experiment.dir, "model", self.id)

    def progress(self):
        return self._inner.progress()

    def wait(self) -> "ModelRun":
        self._inner.wait()
        models_store.set_model_status(
            models_store.model_dir(self._experiment.dir, self.id), self._inner.status
        )
        return self

    def cancel(self) -> None:
        self._inner.cancel()


class _StageFailed(RuntimeError):
    """A distill stage (label / train) finished non-``complete``; the orchestrator
    fails the whole run with this stage's reason."""


class _RunCancelled(RuntimeError):
    """A distill run was cancelled while one of its stages waited for the queue; the
    orchestrator ends the run ``cancelled``."""


def _prior_distill_elapsed(experiment_dir, run_id: str) -> float:
    """Seconds the previous attempt of this distill run had already been going.

    Read from the persisted progress rather than tracked in the record: the coordinator
    writes a DistillProgress on every emit, so the last one is the run's own account of
    itself, and a resume that cannot read it simply starts from zero.
    """
    with contextlib.suppress(Exception):
        data = distill_store.read_progress(experiment_dir, run_id)
        if data:
            return float(data.get("elapsed_s") or 0.0)
    return 0.0


#: A distill record's stages, in run order, by its ``kind``: the detector distill is
#: label → train; a keypoint distill (§12 *Distill keypoints*) registers the student after.
DISTILL_STAGES_BY_KIND = {
    "detection": ("label", "train"),
    "keypoints": ("label", "train", "register"),
}


def distill_stage_names(record: dict) -> tuple[str, ...]:
    """The stages a distill record runs, in order — what cancel, resume, reconcile and the
    roll-up iterate, so a third stage is one declaration rather than four hand-written
    loops over ``("label", "train")``."""
    return DISTILL_STAGES_BY_KIND[record.get("kind") or "detection"]


def distill_final_stage(record: dict) -> str:
    """The stage whose completion makes the run ``complete``."""
    return distill_stage_names(record)[-1]


class DistillOrchestrator:
    """Sequences the distill stages — label → train, and for a keypoint distill → register —
    as one durable run (§12), under the job queue (§6 *Coordinators under the queue*).
    Runs **inside the detached distill coordinator subprocess**
    (``executor/distill_coordinator.py``): it composes the start forms of labeling (or of
    the keypoint dataset) and of training (each its own worker + output dir), folding
    their dissimilar progress (frame-fraction, then per-epoch) into one
    ``DistillProgress`` it publishes to ``distill/<id>/progress.json``. It reuses a
    complete dataset and a complete model, and continues a killed or crashed training
    from its checkpoint (or trains a new model when it left none): on a resume, and when
    the queue runs a distill again that a restart cut off.

    **A stage starts when the queue gives its piece a GPU or a slot** (``label``,
    ``train``): the orchestrator waits for that, starts the stage's job on what was
    given, and tells the queue ``started`` and ``finished``. The ``register`` stage runs
    in this process and has no piece.

    ``queue`` is the run's entry in the queue; left out, the one the scheduler named
    when it started this process."""

    def __init__(
        self,
        experiment: "Experiment",
        run_id: str,
        record: dict,
        emit: Callable[[DistillProgress], None],
        *,
        queue: QueueLink | None = None,
    ) -> None:
        self.id = run_id
        self._experiment = experiment
        self._queue = QueueLink.from_environment() if queue is None else queue
        #: The grant each piece was last taken at, so that none is taken twice.
        self._taken: dict[str, object] = {}
        self._record = dict(record)
        self._config = record["config"]
        self._kind = record.get("kind") or "detection"
        self._stage_names = distill_stage_names(record)
        # Same rule as `RunOrchestrator`, and the stakes are higher here: this driver's `run()`
        # catches only `_StageFailed`, so a raised progress write escapes to the distill
        # coordinator's backstop and fails a **multi-hour training run** on a bookkeeping error.
        self._emit = progress_mod.best_effort("distill progress")(emit)
        self._stages = dict(record.get("stages") or {})
        # On a resume the bar keeps the prior run's progress, so the clock has to keep its
        # elapsed too or the two describe different runs. Seeded from the last persisted
        # DistillProgress; zero for a fresh run, which is the identity. (The ETA no longer
        # uses this clock at all — see _emit_fold — but `elapsed_s` is still read as "how
        # long this run has been going".)
        self._start = time.monotonic() - (
            _prior_distill_elapsed(experiment.dir, run_id)
            if record.get("resume")
            else 0.0
        )
        self._phase: str | None = None
        self._stage_start = self._start  # reset at each phase boundary (see _emit_fold)
        # `pending` until its first piece starts (§6 *States*); a coordinator started
        # again for a run that a restart cut off finds its record `running`.
        self._status = record.get("status") or JobStatus.PENDING.value
        self._error: str | None = None

    def run(self) -> None:
        try:
            if self._cancel_requested():
                self._finalize("cancelled")
                return
            dataset_id = self._label_stage()
            if self._cancel_requested():
                self._finalize("cancelled")
                return
            self._train_stage(dataset_id)
            if "register" in self._stage_names:
                if self._cancel_requested():
                    self._finalize("cancelled")
                    return
                self._register_stage()
            self._finalize("complete")
        except _StageFailed as exc:
            self._finalize("failed", str(exc))
        except _RunCancelled:
            self._finalize("cancelled")

    def end_cancelled(self) -> None:
        """End a run that was cancelled before this coordinator started anything: each
        stage that had not ended and the run are ``cancelled``, as
        ``Experiment.cancel_distill`` records them. Starts nothing."""
        for name in self._stage_names:
            stage = dict(self._stages.get(name) or {})
            if stage.get("status") in ACTIVE_STATUSES:
                stage["status"] = JobStatus.CANCELLED.value
                self._stages[name] = stage
        self._finalize("cancelled")

    # ------------------------------------------------------- what the queue gives
    def _await_piece(self, key: str) -> Grant:
        """Wait until the queue gives this run's piece ``key`` its GPUs or its slot, and
        return what it gave.

        Every ``SCHEDULER_TICK_S``, and sooner when ``queue.json`` was written again
        (``QueueLink.wait_for_change``), this reads the run's pieces in ``queue.json``.
        With no scheduler answering, the file does not change and this keeps waiting,
        with the experiment's lock kept fresh.

        Raises:
            _RunCancelled: the run, or the piece, was cancelled while it waited.
            _StageFailed: the queue no longer lists the run, or has no such piece
                left to give.
        """
        while True:
            self._queue.flush()
            if self._cancel_requested():
                raise _RunCancelled()
            try:
                pieces = self._queue.pieces()
            except NotInQueueError:
                if self._cancel_requested():
                    raise _RunCancelled() from None
                # With the reason the queue kept for this run's entry, when it kept
                # one (§6 *What it starts*).
                kept = not_started_reason(
                    self._experiment.dir, "distill", self.id, self._queue.entry_id
                )
                raise _StageFailed(kept or NOT_IN_THE_QUEUE) from None
            if pieces is not None:
                piece = next((p for p in pieces if p.get("key") == key), None)
                state = None if piece is None else piece.get("state")
                if state == "starting" and (
                    key not in self._taken
                    or self._taken[key] != piece.get("granted_at")
                ):
                    self._taken[key] = piece.get("granted_at")
                    if self._status != JobStatus.RUNNING.value:
                        # The run is `running` from its first piece's start.
                        self._status = JobStatus.RUNNING.value
                        self._record_best_effort()
                    return self._queue.grant(piece)
                if state == "cancelled":
                    raise _RunCancelled()
                if piece is None or state == "done":
                    raise _StageFailed(
                        f"the queue has no {key} piece left to give this run"
                    )
            self._queue.wait_for_change(SCHEDULER_TICK_S)

    def _has_piece(self, key: str) -> bool:
        """Whether the run's entry holds a piece ``key`` that has not ended."""
        try:
            pieces = self._queue.pieces()
        except (NotInQueueError, RuntimeError):
            return False
        return any(
            piece.get("key") == key and piece.get("state") not in ENDED_STATES
            for piece in pieces or []
        )

    def _stage_dir(self, name: str, art_id: str) -> Path:
        """The run directory of a stage's job: the dataset's, or the model's."""
        if name == "label":
            return datasets_store.dataset_dir(self._experiment.dir, art_id)
        return models_store.model_dir(self._experiment.dir, art_id)

    def _tell_started(self, name: str, run) -> None:
        run_dir = self._stage_dir(name, run.id)
        self._queue.tell(
            "started",
            key=name,
            pid=local.started_worker_pid(run_dir),
            stage_run_id=run.id,
            run_dir=run_dir.relative_to(self._experiment.dir).as_posix(),
        )

    def _tell_finished(self, name: str, status: str, error: str | None) -> None:
        self._queue.tell("finished", key=name, status=status, error=error)

    def _label_progress(self, ev) -> None:
        frac = ev.frames_done / ev.frames_total if ev.frames_total else 0.0
        self._emit_fold("labeling", 0, frac, ev.message or "labeling frames", ev.eta_s)

    def _train_progress(self, ev) -> None:
        frac = ev.epoch / ev.total_epochs if ev.total_epochs else 0.0
        message = ev.message or f"epoch {ev.epoch}/{ev.total_epochs}"
        self._emit_fold("training", 1, frac, message, ev.eta_s)

    def _settle_stage(self, name: str, phase: str, report: Callable) -> None:
        """Settle a stage that an earlier coordinator of this run left active.

        That coordinator was lost, to a restart of the computer or because Detail
        stopped, while the stage's worker ran. A worker that wrote its terminal status
        is adopted, and told to the queue as ``finished``. One still alive is followed
        to its end. Otherwise the stage was cut off: its job and its record are
        ``failed`` with the cut-off text, so the stage runs again as a resume runs it.

        Raises:
            _StageFailed: the stage's job ended other than ``complete``.
        """
        stage = self._stages.get(name) or {}
        art_id = stage.get("dataset_id") if name == "label" else stage.get("model_id")
        if stage.get("status") not in ACTIVE_STATUSES or not art_id:
            return
        run_dir = self._stage_dir(name, art_id)
        set_record_status = (
            datasets_store.set_dataset_status
            if name == "label"
            else models_store.set_model_status
        )
        try:
            envelope = rundir.read_envelope(run_dir)
        except (OSError, StoredFormatError, ValueError):
            envelope = None
        status = None if envelope is None else envelope.get("status")
        ids = {"dataset_id" if name == "label" else "model_id": art_id}
        if status is not None and status in ACTIVE_STATUSES and worker_alive(run_dir):
            followed = AttachedJobRun(
                run_dir, art_id, experiment_dir=self._experiment.dir
            )
            with self._following(name, followed):
                self._pump(followed, report, phase)
                followed.wait()
            envelope = rundir.read_envelope(run_dir)
            status = envelope.get("status")
        if status is not None and status not in ACTIVE_STATUSES:
            with contextlib.suppress(FileNotFoundError):
                set_record_status(run_dir, status)
            self._set_stage(name, status, **ids)
            self._tell_finished(name, status, envelope.get("error"))
            if status != JobStatus.COMPLETE.value:
                raise _StageFailed(f"{phase} {status}: {envelope.get('error')}")
            return
        if envelope is not None:
            with contextlib.suppress(OSError, StoredFormatError, ValueError):
                rundir.set_status(run_dir, JobStatus.FAILED, error=_CUT_OFF)
        with contextlib.suppress(FileNotFoundError):
            set_record_status(run_dir, JobStatus.FAILED.value, _CUT_OFF)
        self._set_stage(name, JobStatus.FAILED.value, **ids)

    def _label_stage(self) -> str:
        self._settle_stage("label", "labeling", self._label_progress)
        stage = self._stages.get("label") or {}
        if stage.get("status") == JobStatus.COMPLETE.value and stage.get("dataset_id"):
            self._emit_fold("labeling", 0, 1.0, "reused labeled dataset")
            return stage["dataset_id"]
        cfg = self._config
        grant = self._await_piece("label")
        code = code_copies.current_copy()
        # Forced phase-boundary emit before the slow SAM3 load, so the bar never sits
        # frozen on the prior phase (§6 progress rule).
        self._emit_fold("labeling", 0, 0.0, "starting labeling")
        try:
            if self._kind == "keypoints":
                from detail.api import keypoint_distill

                # The teacher is finished keypoint detect runs, or the patch method
                # resolved and copied at launch (§12 *Distill keypoints*); its config
                # was resolved then.
                teacher = cfg["teacher"]
                settings = dict(cfg["keypoint_dataset"])
                n_frames = settings.pop("n_frames", None)
                if teacher["kind"] == "model":
                    run = keypoint_distill._start_keypoint_dataset(
                        self._experiment,
                        cfg["name"],
                        None,
                        n_frames,
                        grant,
                        code=code,
                        teacher=teacher,
                        **settings,
                    )
                else:
                    # The tracking runs resolved at launch, replayed.
                    run = keypoint_distill._start_keypoint_dataset(
                        self._experiment,
                        cfg["name"],
                        teacher["detect_runs"],
                        n_frames,
                        grant,
                        code=code,
                        tracking=teacher["tracking_runs"],
                        **settings,
                    )
            else:
                lab = cfg["labeling"]
                classes = [LabelingClass.from_dict(c) for c in cfg["classes"]]
                run = self._experiment._start_label_dataset(
                    name=cfg["name"],
                    classes=classes,
                    n_frames=lab["n_frames"],
                    source_recording_ids=cfg.get("source_recording_ids"),
                    logit_threshold=lab["logit_threshold"],
                    min_contour_area=lab["min_contour_area"],
                    val_split=lab["val_split"],
                    background_share=lab["background_share"],
                    # A distill recorded before the field existed had no negative prompt.
                    negative_prompt=lab.get("negative_prompt"),
                    compute=ComputeTarget.from_dict(cfg["label_compute"]),
                    sampling=lab["sampling"],
                    model_id=lab["model_id"],
                    model_variant=lab["model_variant"],
                    grant=grant,
                    code=code,
                )
        except Exception as exc:
            # A stage whose check fails at its start starts no worker: the queue is
            # told its piece ended, and the run fails as its backstop records it.
            self._tell_finished(
                "label", JobStatus.FAILED.value, f"{type(exc).__name__}: {exc}"
            )
            raise

        with self._following("label", run):
            self._set_stage("label", "running", dataset_id=run.id)
            self._tell_started("label", run)
            self._pump(run, self._label_progress, "labeling")
            run.wait()
        # Everything the stage's end writes is written before its `finished`.
        if run.status != JobStatus.COMPLETE.value:
            self._set_stage("label", run.status)
            self._tell_finished("label", run.status, run.error)
            raise _StageFailed(f"labeling {run.status}: {run.error}")
        self._set_stage("label", "complete", dataset_id=run.id)
        self._tell_finished("label", run.status, None)
        return run.id

    def _train_stage(self, dataset_id: str) -> None:
        cfg = self._config
        self._settle_stage("train", "training", self._train_progress)
        stage = self._stages.get("train") or {}
        model_id = stage.get("model_id")
        if model_id and stage.get("status") == JobStatus.COMPLETE.value:
            if self._has_piece("train"):
                # The one piece of a resume that has only the register stage left:
                # nothing trains again, and the queue is told its piece ended.
                self._await_piece("train")
                self._tell_finished("train", JobStatus.COMPLETE.value, None)
            if self._stage_names[-1] != "train":
                # A keypoint distill that failed at register keeps its trained
                # student; a resume registers it rather than training it again.
                self._emit_fold("training", 1, 1.0, "reused trained model")
            return
        grant = self._await_piece("train")
        code = code_copies.current_copy()
        # Forced phase-boundary emit before the base-model spin-up.
        self._emit_fold("training", 1, 0.0, "starting training")
        try:
            if model_id and self._model_resumable(model_id):
                run = self._experiment._start_resume_training(
                    model_id, grant, code=code
                )
            else:
                run = self._experiment._start_train_model(
                    name=cfg["name"],
                    dataset_id=dataset_id,
                    trainer_id=cfg["trainer_id"],
                    base_model=cfg["base_model"],
                    hyperparams=cfg["training"],
                    compute=ComputeTarget.from_dict(cfg["train_compute"]),
                    grant=grant,
                    code=code,
                )
        except Exception as exc:
            self._tell_finished(
                "train", JobStatus.FAILED.value, f"{type(exc).__name__}: {exc}"
            )
            raise

        with self._following("train", run):
            self._set_stage("train", "running", model_id=run.id)
            self._tell_started("train", run)
            self._pump(run, self._train_progress, "training")
            run.wait()
        if run.status != JobStatus.COMPLETE.value:
            self._set_stage("train", run.status)
            self._tell_finished("train", run.status, run.error)
            raise _StageFailed(f"training {run.status}: {run.error}")
        self._set_stage("train", "complete", model_id=run.id)
        self._tell_finished("train", run.status, None)

    def _register_stage(self) -> None:
        """The keypoint distill's third stage: promote the trained student into the catalog
        (``api/keypoint_distill.register_student``). Sub-second and idempotent, so it gets
        the two phase-boundary emits and no pump."""
        from detail.api import keypoint_distill

        self._emit_fold("registering", 2, 0.0, "registering student")
        self._set_stage("register", "running")
        try:
            model = keypoint_distill.register_student(
                self._experiment, self.id, {**self._record, "stages": self._stages}
            )
        except (ValueError, FileNotFoundError, OSError) as exc:
            self._set_stage("register", "failed")
            raise _StageFailed(f"register failed: {exc}") from exc
        model_id = (self._stages.get("train") or {}).get("model_id")
        self._set_stage("register", "complete", model_id=model_id)
        self._emit_fold("registering", 2, 1.0, f"registered {model.get('name')}")

    def _model_resumable(self, model_id: str) -> bool:
        """Whether ``resume_training`` can continue this model: it ended early *and* left a
        checkpoint. One stopped before its first saved epoch (the libraries check always
        stops it there, §6) has nothing to continue, so the train stage starts a new one.
        """
        mdir = models_store.model_dir(self._experiment.dir, model_id)
        try:
            record = models_store.read_model_yaml(mdir)
        except FileNotFoundError:
            return False
        if record.get("status") not in RESUMABLE_TRAINING_STATUSES:
            return False
        import_runner_modules(_PIPELINE_RUNNERS)  # registers the trainers
        trainer_cls = TRAINERS.get(self._config["trainer_id"])
        return (
            trainer_cls is not None and trainer_cls().checkpoint_path(mdir) is not None
        )

    def _emit_fold(
        self,
        phase: str,
        stage_index: int,
        inner_fraction: float,
        message: str,
        eta_s: float | None = None,
    ) -> None:
        """Emit one folded progress event.

        ``overall_fraction`` is the **stage-weighted** fold — for the bar, and only the
        bar. The ETA must not be derived from it: the weights are nominal (a stage's share
        of the bar is not its share of wall clock), so feeding them to a time
        extrapolation under-reported the remaining time. The ETA comes from the running stage
        instead — its own runner's ``eta_s`` where there is one (the trainer already
        computes an exact per-epoch estimate), else a linear estimate over the stage's own
        clock, which is why ``_stage_start`` resets at each phase boundary.

        During training — the last stage — stage-remaining is run-remaining, so the number
        is exact. During labeling it is labeling's own remaining time: a whole-run estimate
        is unknowable there, because ``total_epochs`` does not exist until training starts.
        """
        if phase != self._phase:
            self._phase = phase
            self._stage_start = time.monotonic()
        overall = distill_overall_fraction(phase, inner_fraction)
        now = time.monotonic()
        if eta_s is None:
            eta_s = remaining_seconds(inner_fraction, now - self._stage_start)
        self._emit(
            DistillProgress(
                phase=phase,
                stage_index=stage_index,
                stage_count=len(self._stage_names),
                inner_fraction=max(0.0, min(1.0, inner_fraction)),
                overall_fraction=overall,
                elapsed_s=now - self._start,
                eta_s=eta_s,
                message=message,
            )
        )

    def _pump(self, run, report: Callable, phase: str) -> None:
        """Forward a stage's progress to the bar. Reporting only — never raises.

        ``run.progress()`` polls the worker's envelope, so it is file I/O. Letting it raise
        would skip the ``run.wait()`` that follows — the only adoption of the job's real status —
        and, because this driver catches only ``_StageFailed``, would fail a whole distill run
        from a read that had nothing to do with the training.
        """
        try:
            for event in run.progress():
                report(event)
        except Exception as exc:  # noqa: BLE001 — reporting on the work, not the work
            _log.warning(
                "%s progress stream stopped early (%s: %s); the stage goes on "
                "without live progress",
                phase,
                type(exc).__name__,
                exc,
            )

    @contextlib.contextmanager
    def _following(self, name: str, run) -> Iterator[None]:
        """The stretch in which this driver follows a stage's job, until the job ends.

        Left by an exception, from ``wait()`` (#260: its ``job.json`` had vanished) or anything
        else, the job is stopped and the stage records how it ended, before the coordinator's
        backstop records the run. ``run()`` catches only ``_StageFailed``, so nothing on that
        path held the job: the run was written ``failed`` and the worker labeled on, on the GPU.
        """
        try:
            yield
        except BaseException:
            _stop_abandoned_job(run, f"the distill {name} stage")
            self._set_stage(name, _run_status(run))
            raise

    def _cancel_requested(self) -> bool:
        return distill_store.cancel_requested(self._experiment.dir, self.id)

    def _set_stage(self, name: str, status: str, **ids) -> None:
        """Record a stage boundary. Best-effort, like its processing-run twin.

        #334 gave this class the `emit` half of that fix and not the record half: a stage
        write is a note about where the run has got to, and `_set_stage("train", "complete",
        model_id=…)` runs *after* the training succeeded. Raising there would let the file
        that describes the run decide whether the run failed — and because `run()`'s handler
        is narrowly `_StageFailed`, a `PermissionError` here does not even become a distill
        failure, it escapes to the coordinator's backstop and becomes "coordinator error".

        The terminal write in `_finalize` stays raising: dropping it would leave the record
        without the status the run actually reached, which is a different problem.
        """
        stage = dict(self._stages.get(name) or {})
        stage["status"] = status
        stage.update(ids)
        self._stages[name] = stage
        self._record_best_effort()

    def _record_best_effort(self) -> None:
        try:
            self._write_record()
        except Exception as exc:  # noqa: BLE001 — the index, not the work
            _log.warning(
                "could not update distill record %s (%s: %s) — retried at the next stage",
                self.id,
                type(exc).__name__,
                exc,
            )

    def _finalize(self, status: str, error: str | None = None) -> None:
        self._status = status
        self._error = error
        self._write_record()

    def _write_record(self) -> None:
        self._record["stages"] = self._stages
        self._record["status"] = self._status
        if self._error:
            self._record["error"] = self._error
        distill_store.write_run(self._experiment.dir, self.id, self._record)


class AttachedDistillRun(RunHandle):
    """Reattachable handle over a durable distill run (§12). Works from **any** process —
    the launching app, a GUI reopen, ``detail distill attach`` — by polling the
    coordinator's ``distill/<id>/progress.json`` + ``distill.yaml``. If the coordinator is
    gone, it reconciles the run to a terminal status so ``progress`` never hangs."""

    def __init__(
        self, experiment: "Experiment", run_id: str, poll_interval: float = 0.25
    ):
        self.id = run_id
        self._experiment = experiment
        self._poll = poll_interval

    @property
    def owns_worker(self) -> bool:
        """False — the worker belongs to whoever launched it, which is the point of reattaching.

        This is what makes ``Ctrl-C`` detach rather than cancel on every surface that streams a
        reattached run, without any of them having to remember to ask for it.
        """
        return False

    @property
    def experiment(self) -> "Experiment":
        """The experiment this run belongs to (a distill can be launched for any experiment
        from the machine-global Distill surface, so a caller needs to know which)."""
        return self._experiment

    @property
    def status(self) -> str:
        return distill_store.read_run(self._experiment.dir, self.id).get("status")

    @property
    def error(self) -> str | None:
        return distill_store.read_run(self._experiment.dir, self.id).get("error")

    @property
    def waiting(self) -> str | None:
        """The queue's waiting text while the run waits; ``None`` once it has started."""
        return waiting_text(self._experiment.dir, "distill", self.id)

    def progress(self) -> Iterator[DistillProgress]:
        last = None
        dead_strikes = 0
        while True:
            record = distill_store.read_run(self._experiment.dir, self.id)
            data = distill_store.read_progress(self._experiment.dir, self.id)
            if data is not None and data != last:
                yield distill_progress_from_dict(data)
                last = data
            if record.get("status") not in ACTIVE_STATUSES:
                return
            # No coordinator pid is a dead read too, as in AttachedRun.progress: a
            # run that no queue lists and that never started must not be waited on
            # for ever.
            pid = distill_store.read_coordinator_pid(self._experiment.dir, self.id)
            if pid is None or not pid_alive(pid):
                dead_strikes += 1
                if dead_strikes >= 2:
                    self._experiment._reconcile_distill_run(record)
                    if (
                        distill_store.read_run(self._experiment.dir, self.id).get(
                            "status"
                        )
                        not in ACTIVE_STATUSES
                    ):
                        return
                    dead_strikes = 0
            else:
                dead_strikes = 0
            time.sleep(self._poll)

    def wait(self) -> "AttachedDistillRun":
        for _ in self.progress():
            pass
        return self

    def cancel(self) -> None:
        self._experiment.cancel_distill(self.id)


@dataclass
class AnalysisRunRef:
    """Lightweight index entry for an analysis run (§16) — for listings."""

    id: str
    module_id: str
    recording_ids: list[str]
    status: str
    #: Read by `api/active.py` for the Active-runs "started" column, and to sort the
    #: listing. Every ref here lacked it, so four of the six run kinds showed a blank
    #: cell and sorted last in arbitrary order.
    created_at: str = ""


@dataclass
class ExportRunRef:
    """Lightweight index entry for an export run (#354) — for listings.

    Carries ``created_at``, which the other refs do not: `api/active.py` reads it per record to
    fill the Active-runs "started" column and to sort the listing, so a ref without one shows a
    blank cell and sorts last.
    """

    id: str
    subject_kind: str
    subject_id: str
    target_ids: list[str]
    status: str
    created_at: str = ""
    #: The ``{root, rel}`` alias and the folder under it — together, where the files went. Free
    #: to carry (the listing already reads the whole record to build this ref) and the one thing
    #: a *finished* export is looked up for: its output is outside the experiment, so unlike
    #: every other run kind the id does not lead to it.
    folder: str = ""
    destination: dict = field(default_factory=dict)


def _scope_dict(scope) -> dict:
    """An `ExportScope` as the job's JSON-native dict — empty when it means "everything"."""
    if scope is None or scope.is_all():
        return {}
    out: dict = {}
    if scope.cluster is not None:
        out["cluster"] = scope.cluster
    if scope.instance_ids:
        out["instance_ids"] = list(scope.instance_ids)
    if scope.frames is not None:
        # A list, not a tuple: this goes through YAML, and a tuple writes as `!!python/tuple`,
        # which `yaml.safe_load` then refuses — the run does the work and dies reporting it.
        # `ExportScope.__post_init__` turns it back into a tuple on the way out.
        out["frames"] = list(scope.frames)
    if scope.recording_ids:
        out["recording_ids"] = list(
            scope.recording_ids
        )  # a list, for the same reason as `frames`
    return out


class ExportRun(RunHandle):
    """Run handle for an export run (#354); reconciles the record's status to the executor's
    terminal status on ``wait``, the way every other single-job run does."""

    def __init__(self, inner: ExecutorRunHandle, experiment: "Experiment", run_id: str):
        self._inner = inner
        self._experiment = experiment
        self.id = run_id

    @property
    def status(self) -> str:
        return self._inner.status

    @property
    def error(self) -> str | None:
        return self._inner.error

    @property
    def waiting(self) -> str | None:
        """The queue's waiting text while the run waits; ``None`` once it has started."""
        return waiting_text(self._experiment.dir, "export", self.id)

    def progress(self):
        return self._inner.progress()

    def cancel(self) -> None:
        self._inner.cancel()

    def wait(self) -> "ExportRun":
        self._inner.wait()
        rdir = export_runs_store.export_dir(self._experiment.dir, self.id)
        status = reconciled_status(
            export_runs_store.read_export_yaml(rdir).get("status"), self._inner.status
        )
        if status is not None:
            export_runs_store.set_export_status(rdir, status, self._inner.error)
        return self


class AnalysisRun(RunHandle):
    """Run handle for an analysis run (§16); reconciles ``analysis.yaml``'s status
    to the executor's terminal status on ``wait`` (the runner writes the full
    record on success; a failure leaves the initial ``running`` record to fix up)."""

    def __init__(self, inner: ExecutorRunHandle, experiment: "Experiment", run_id: str):
        self._inner = inner
        self._experiment = experiment
        self.id = run_id

    @property
    def status(self) -> str:
        return self._inner.status

    @property
    def error(self) -> str | None:
        return self._inner.error

    @property
    def waiting(self) -> str | None:
        """The queue's waiting text while the run waits; ``None`` once it has started."""
        return waiting_text(self._experiment.dir, "analysis_run", self.id)

    def progress(self):
        return self._inner.progress()

    def wait(self) -> "AnalysisRun":
        self._inner.wait()
        adir = analysis_store.analysis_dir(self._experiment.dir, self.id)
        # The runner writes the authoritative terminal status (complete / partial /
        # failed, with per-recording detail); `reconciled_status` says when the job
        # envelope overrides it — a record the runner never finalized, and any record
        # claiming something other than a failure over a failed envelope.
        status = reconciled_status(
            analysis_store.read_analysis_yaml(adir).get("status"), self._inner.status
        )
        if status is not None:
            analysis_store.set_analysis_status(adir, status, self._inner.error)
        return self

    def cancel(self) -> None:
        self._inner.cancel()


# The cached still that identifies an experiment in a listing (``preview_image``). Lives
# in the experiment, beside its config, the way a model's preview lives beside model.yaml.
PREVIEW_FILENAME = "preview.jpg"
PREVIEW_WIDTH = 320


class Experiment:
    def __init__(self, experiment_dir: Path | str) -> None:
        self._dir = Path(experiment_dir)
        # A script or a notebook has no entry point of Detail's to do this: the first
        # experiment it makes records the code its process started with, so a launch
        # after an update can be refused (§6 *A run keeps its code*). Once per process.
        codefiles.note_started_code()

    @classmethod
    def create(cls, name: str, parent_dir: Path | str | None = None) -> "Experiment":
        """Create the experiment directory structure and config.yaml.

        ``parent_dir`` defaults to the managed workspace root (the ``default``
        storage location, §2) — the GUI never picks a folder.
        """
        if parent_dir is None:
            parent_dir = locations.experiments_root()
        experiment = cls(experiment_store.create_experiment(parent_dir, name))
        experiment.hold()
        return experiment

    @classmethod
    def open(
        cls,
        experiment_dir: Path | str,
        *,
        take_over: bool = False,
        read_only: bool = False,
    ) -> "Experiment":
        """Open an existing experiment (validates config.yaml) and take it for this computer.

        One computer works on an experiment at a time (§6, *The experiment lock*). The bare
        constructor ``Experiment(dir)`` takes nothing.

        Args:
            experiment_dir: The experiment's folder.
            take_over: Also take an experiment another computer left open. One it is still
                using is refused; :meth:`force_take_over` takes that.
            read_only: Read ``config.yaml`` and take and write nothing. Every read works;
                reconcile writes nothing; a launch still takes the experiment or is refused.

        Raises:
            ExperimentInUseError: Another computer holds the experiment.
            ExperimentLeftOpenError: Another computer left it open and ``take_over`` is false.
            ComputerIdError: This computer has no readable machine id.
            ValueError: ``read_only`` with ``take_over``.
        """
        if read_only and take_over:
            raise ValueError("read_only=True takes nothing, so it cannot take over")
        experiment_store.read_config(experiment_dir)
        experiment = cls(experiment_dir)
        if not read_only:
            experiment.hold(take_over=take_over)
        return experiment

    @classmethod
    def force_take_over(
        cls,
        experiment_dir: Path | str,
        progress: Callable[[float, str], None] | None = None,
    ) -> "Experiment":
        """Open an experiment another computer is still using, taking it from that computer.

        For when nobody can close Detail there. The runs in progress there
        (:meth:`runs_in_progress`) are stopped. The experiment is this computer's at once, and
        this call then waits about 40 s before it returns, so the other computer has seen the
        take-over and stopped writing: two computers never write at once. A surface asks
        first, and drives ``progress`` while it waits.

        Args:
            experiment_dir: The experiment's folder.
            progress: ``progress(fraction, message)``, called about once a second during
                the wait.

        Raises:
            ExperimentInUseError: The experiment is being opened elsewhere at this moment.
            ComputerIdError: This computer has no readable machine id.
        """
        experiment_store.read_config(experiment_dir)
        experiment = cls(experiment_dir)
        experiment_lock.hold(
            experiment.dir, take_over=True, force=True, progress=progress
        )
        return experiment

    def hold(self, *, take_over: bool = False) -> None:
        """Take this experiment for this computer, for an object already built.

        A hold is per process and is not counted: holding twice does nothing more, and one
        :meth:`close` lets go. Arguments and errors are :meth:`open`'s.
        """
        experiment_lock.hold(self.dir, take_over=take_over)

    def close(self) -> None:
        """Let go of the experiment, so another computer can open it. Safe to call twice;
        after a lost hold it writes nothing. A process's exit does the same."""
        experiment_lock.release(self.dir)

    @staticmethod
    def lock_holder(experiment_dir: Path | str) -> "experiment_lock.LockHolder | None":
        """Who holds the experiment, or ``None`` when nothing does. Reads only."""
        return experiment_lock.read_holder(experiment_dir)

    @staticmethod
    def runs_in_progress(experiment_dir: Path | str) -> list["ActiveRun"]:
        """The runs a forced take-over of this experiment would stop. Reads only.

        The experiment's active runs (:class:`~detail.api.active.ActiveRun`), and only when
        the lock shows a live run process on the holding computer: a run whose process died
        there still reads ``running``, since only the holding computer settles records.
        """
        from detail.api import active

        holder = experiment_lock.read_holder(experiment_dir)
        if holder is None or not {"coordinator", "worker"} & set(holder.kinds):
            return []
        return active.runs_of(experiment_dir)

    @classmethod
    def list_all(cls) -> list["Experiment"]:
        """All experiments in the managed workspace (storage ``default`` root, §2).

        Nothing is read here: an experiment whose ``config.yaml`` cannot be read raises at its
        first read (``name``, say). A screen lists through :meth:`listing_all` instead (#152).
        """
        return [cls(p) for p in locations.list_experiment_dirs()]

    @classmethod
    def listing_all(cls) -> "dirscan.Listing[Experiment]":
        """:meth:`list_all` as a listing: the experiments whose ``config.yaml`` can be read,
        and one :class:`~detail.storage.dirscan.UnreadableEntry` (``kind="experiment"``, ``id``
        the folder name) for each one that cannot. Home shows both (#152)."""
        dirs = {p.name: p for p in locations.list_experiment_dirs()}
        return dirscan.list_each(
            dirs,
            lambda name: cls.open(dirs[name], read_only=True),
            kind="experiment",
            path_of=lambda _name: experiment_store.CONFIG_FILENAME,
        )

    @classmethod
    def import_archive(
        cls,
        archive: Path | str,
        *,
        replace: bool = False,
        name: str | None = None,
        progress: Callable[[str, float, str], None] | None = None,
    ) -> "Experiment":
        """Import an exported experiment bundle into the managed workspace (§15).
        Creates it, or replaces a same-id experiment when ``replace`` is True; ``name``
        overrides the target id (import as a separate copy).

        Args:
            progress: ``(stage, fraction, detail)`` callback — ``reading`` →
                ``extracting`` → ``verifying`` → ``placing``. A callback that raises stops
                the import with nothing placed.

        A recording whose video is referenced in place is looked for where the exporting machine
        had it, and its video root registered here when a video there matches (#916);
        `referenced_video_missing` lists what was not found.

        Raises:
            ValueError: Malformed/corrupt archive or unsupported schema_version.
            FileExistsError: Target id exists and ``replace`` is False.
            ExperimentInUseError: ``replace``, and another computer holds the experiment it
                would replace; nothing is deleted.
            ValueError: ``replace``, and queued work belongs to the experiment it would
                replace (§6 *What waits is protected from deletion*); nothing is deleted.
                Asked before the extract and again just before the delete.
        """
        dest = export_store.import_experiment(
            archive,
            locations.experiments_root(),
            replace=replace,
            name=name,
            progress=progress,
            before_replace=_refuse_while_work_is_queued,
        )
        experiment = cls(dest)
        # A replace took the lock folder with the experiment. A hold this process had on it
        # is let go first (nothing to write: its lock.yaml is gone), or taking the new one
        # would wait for that lock.yaml to come back (`UNREADABLE_WAIT_S`).
        experiment_lock.release(dest)
        experiment.hold()
        return experiment

    @staticmethod
    def replace_losses(
        archive: Path | str, *, name: str | None = None
    ) -> "export_store.ReplaceLosses | None":
        """What importing ``archive`` with ``replace=True`` would delete and not bring back, or
        ``None`` when there is no experiment to replace.

        The same answer an import without ``replace`` carries on its refusal
        (`export_store.ExperimentExistsError.losses`); `replace_warning` words it. Walks the
        existing experiment, so a surface calls it off the UI thread.

        Raises:
            ValueError: ``archive`` is not a DETAIL export, or ``name`` is not a bare name.
        """
        manifest = export_store.read_manifest(archive)
        dest = export_store.import_target(locations.experiments_root(), manifest, name)
        if not dest.exists():
            return None
        return export_store.replace_losses(manifest, dest)

    def export(
        self,
        dest: Path | str | None = None,
        *,
        include_video: bool = False,
        include_datasets: bool = False,
        gzip: bool = False,
        progress: Callable[[str, float, str], None] | None = None,
    ) -> Path:
        """Pack this experiment into a single portable archive (§15). Slim by default
        (outputs + metadata + models; no source video / datasets) — pass
        ``include_video`` / ``include_datasets`` for a full transfer. Returns the
        archive path (default ``<workspace>/<id>.segproj.tar``).

        ``progress`` is a ``(stage, fraction, detail)`` callback — ``scanning`` →
        ``checking`` → ``hashing`` → ``packing``. The GUI does not call this directly: its
        Export runs the catalogue's ``bundle`` target as an export run (`run_export`), so the
        export is listed under Active processes and survives the window closing."""
        if dest is None:
            dest = self._dir.parent / f"{self._dir.name}.segproj.tar"
        return export_store.export_experiment(
            self._dir,
            dest,
            include_video=include_video,
            include_datasets=include_datasets,
            gzip=gzip,
            progress=progress,
        )

    @property
    def dir(self) -> Path:
        return self._dir

    @property
    def name(self) -> str:
        """Experiment display name (from config.yaml; decoupled from the folder)."""
        return experiment_store.read_config(self._dir)["name"]

    @property
    def description(self) -> str:
        """Experiment description (empty string if unset)."""
        return experiment_store.read_config(self._dir).get("description", "")

    @property
    def modified_at(self) -> float:
        """Unix mtime of the most recent experiment-level change.

        The max mtime across config.yaml, ``recordings/`` and ``runs/`` — a cheap
        proxy for "last activity" without walking the whole tree.
        """
        candidates = [
            self._dir / "config.yaml",
            self._dir / "recordings",
            self._dir / "runs",
        ]
        return max((p.stat().st_mtime for p in candidates if p.exists()), default=0.0)

    def preview_image(self, width: int = PREVIEW_WIDTH) -> Path | None:
        """A cached still identifying this experiment, or ``None`` if one can't be made.

        The frame comes from the **middle** of the first recording whose video is on this
        machine: the opening frames are often a blank lead-in and the last ones an empty
        arena, so a midpoint is the one place likely to show the animal. It is written once
        to ``<experiment>/preview.jpg`` and regenerated only when older than
        ``modified_at``, so listing a workspace costs a file read rather than a decode per
        experiment.

        ``None`` means there is nothing to show — no recordings, no video, a referenced
        video that isn't on this machine (§5 reference-in-place), a frame that will not
        decode, or a cache that couldn't be written (read-only media) — and the caller renders
        a placeholder. A recording whose ``recording.yaml`` cannot be read is passed over.

        Raises:
            OSError: A folder or file this needs cannot be opened (a permission, a share
                gone away).
            UserInputError: A file it reads is damaged (a timestamp map that will not
                parse). Home shows either on the experiment's own card (#157).
        """
        import cv2

        path = self._dir / PREVIEW_FILENAME
        with contextlib.suppress(OSError):
            if path.is_file() and path.stat().st_mtime >= self.modified_at:
                return path
        frame = self._middle_frame()
        if frame is None:
            return None
        height = max(int(frame.shape[0] * width / max(frame.shape[1], 1)), 1)
        thumb = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        try:
            cv2.imwrite(str(path), rgb_to_bgr(thumb))  # get_frame returns RGB
        except (OSError, cv2.error):
            return None
        return path if path.is_file() else None

    def _middle_frame(self):
        """The midpoint frame of the first recording with usable video, else ``None``."""
        for recording in self.recording_listing().items:
            if not recording.video_available:
                continue
            counts = recording.part_frame_counts
            total = sum(counts)
            if total <= 0:
                continue
            target = total // 2
            for part_index, count in enumerate(counts):
                if target < count:
                    with contextlib.suppress(IndexError, ValueError, OSError):
                        return recording.get_frame(part_index, target)
                    break
                target -= count
        return None

    def set_metadata(
        self, name: str | None = None, description: str | None = None
    ) -> None:
        """Edit experiment identity (name / description) in config.yaml.

        Only the given fields change; the experiment directory is not renamed.

        Raises:
            ValueError: If ``name`` is given but empty.
        """
        experiment_store.set_metadata(self._dir, name=name, description=description)

    # --- notes (§15) -------------------------------------------------------- #
    def notes(self, kind: str, entry_id: str = "") -> str:
        """The user's notes on one entry, or ``""`` when it has none.

        ``kind`` is one of ``storage.notes.KINDS`` (``experiment``, ``recording``, ``run``,
        ``analysis_run``, ``dataset``, ``model``, ``distill``, ``export_run``,
        ``comparison``); ``experiment`` takes no ``entry_id``.

        Raises:
            ValueError: If ``kind`` is not an entry kind, or the id is missing or extra.
            FileNotFoundError: If there is no such entry.
        """
        return notes_store.read_notes(notes_store.entry_dir(self._dir, kind, entry_id))

    def set_notes(self, kind: str, entry_id: str, text: str) -> None:
        """Replace the user's notes on one entry; empty ``text`` clears them.

        Safe while the entry's run is still going: the notes are a file of their own
        (``notes.md``), never a field in a record a worker is rewriting.

        Raises:
            ValueError: If ``kind`` is not an entry kind, or the id is missing or extra.
            FileNotFoundError: If there is no such entry.
        """
        notes_store.write_notes(notes_store.entry_dir(self._dir, kind, entry_id), text)

    @property
    def recording_ids(self) -> list[str]:
        """The recording ids in id order — the listing, without the records.

        :attr:`recordings` builds a :class:`Recording` per id, and each one reads its
        ``recording.yaml`` to learn its name. A caller that only needs *how many* there
        are, or which ids exist, pays a file read per recording for a number it could
        have had from the directory listing.
        """
        return experiment_store.discover_recordings(self._dir)

    @property
    def recordings(self) -> list[Recording]:
        """Every recording, read. **Raises** on one whose ``recording.yaml`` cannot be read,
        naming the file: a computation over "every recording" must not quietly run over fewer.
        A surface that *lists* recordings reads :meth:`recording_listing` instead."""
        return [Recording(self._dir, sid) for sid in self.recording_ids]

    def recording_listing(self) -> "dirscan.Listing[Recording]":
        """The recordings a surface lists: those that can be read, and an
        :class:`~detail.storage.dirscan.UnreadableEntry` for each that cannot (#152).

        One unreadable ``recording.yaml`` (a hand edit, a sync conflict, an interrupted copy, a
        file this user may not read) costs its own row, and the row is still there to show.
        """
        return dirscan.list_each(
            self.recording_ids,
            lambda sid: Recording(self._dir, sid),
            kind="recording",
            path_of=lambda sid: (
                experiment_store.recording_path(self._dir, sid)
                / recording_store.RECORDING_FILENAME
            )
            .relative_to(self._dir)
            .as_posix(),
        )

    def unreadable_entries(
        self,
        progress: Callable[[str, float, str], None] | None = None,
        *,
        kinds: Iterable[str] | None = None,
        files: bool = True,
    ) -> "list[dirscan.UnreadableEntry]":
        """Every item of the experiment that cannot be read, with its reason.

        Only ``config.yaml`` can stop an experiment from opening. Any other file that is
        damaged, or was made by a newer Detail, costs exactly its item: the listings leave
        it out, and this returns it (``DESIGN_PLAN.md`` §3 *One unreadable item stays
        small*). It reads what the listings read and nothing more (each item's record, a
        run's envelope and run files), writes nothing and starts no reconcile.

        Args:
            progress: Called ``("Reading records", fraction, item id)`` per item read.
            kinds: Limit the answer to these kinds and the reading to the listings that
                hold them: ``recording``, ``recording_run``, ``stream``, ``run``,
                ``analysis_run``, ``dataset``, ``model``, ``distill``, ``export_run``,
                ``comparison``, ``example_set``, ``experiment_store``, ``run_file``.
                ``None`` is every kind.
            files: Read every record in each item's folder. ``False`` reads each item's
                own record and nothing else (the file its listing already reads), so it
                finds no ``run_file`` entry and no run whose own files are damaged. A
                page drawn each time something opens passes ``False``; the file check
                (:meth:`check_files`) and the CLI read everything.

        Returns:
            One :class:`~detail.storage.dirscan.UnreadableEntry` per item, by kind.

        Raises:
            ValueError: An unknown kind.
        """
        return unreadable_items.unreadable_entries(
            self._dir, progress, kinds=kinds, files=files
        )

    def check_files(
        self,
        progress: Callable[[str, float, str], None] | None = None,
        *,
        deep: bool = False,
    ) -> "file_check.FileCheckReport":
        """Read every file of this experiment through its reader and report any this
        Detail cannot read; write nothing (``api/file_check.py``).

        Args:
            progress: Called ``(stage, fraction, detail)``: ``"Listing files"``, then
                ``"Reading"`` with the fraction of bytes read and the file being read.
                Raising ``OperationCancelled`` from it stops the check.
            deep: Also read every chunk of every array (slow on a large experiment).

        Returns:
            The report: every file found, and what reading it gave.
        """
        return file_check.check_experiment_files(self._dir, progress, deep=deep)

    def create_recording(
        self, recording_id: str, metadata: dict[str, str] | None = None
    ) -> Recording:
        """Create a recording **at a chosen id** (identity only — video/streams are
        optional, added later) and seed its ``metadata.csv`` row (§11).

        The id is the caller's, which is what a script or a test wants. An *application*
        adding a recording a user is naming should call :meth:`add_recording` instead —
        it mints the id and leaves the name to the user.
        """
        recording_store.create_recording(
            self._dir, recording_id=recording_id, name=recording_id
        )
        metadata_store.upsert_row(self._dir, recording_id, metadata)
        return Recording(self._dir, recording_id)

    def add_recording(
        self, name: str, metadata: dict[str, str] | None = None
    ) -> Recording:
        """Add a recording the user has *named*: the tool mints the id, the name is theirs.

        ``name`` is normally the video's filename — a good starting label and a terrible
        identity, since the file gets moved, renamed, or joined by a second part. The id
        is opaque and permanent (``recording_000``); the name is editable and unique, and
        is what every surface displays.

        A name already taken is **suffixed** (``m27_day3`` → ``m27_day3_2``) rather than
        refused: the caller here is the tool, importing a folder where two files can
        legitimately share a name, and failing the import over a label would be absurd.
        A name a *user* types goes through :meth:`Recording.set_name`, which refuses.
        """
        recording_id = experiment_store.next_recording_id(self._dir)
        recording_store.create_recording(
            self._dir, recording_id=recording_id, name=self.unique_name(name)
        )
        metadata_store.upsert_row(self._dir, recording_id, metadata)
        return Recording(self._dir, recording_id)

    def missing_previews(self, recording_ids: list[str] | None = None) -> list:
        """Preview builds missing on this machine across ``recording_ids`` (default: every
        recording), proxies before masks within each recording (§3 *Video preview cache*).
        One stat per part once this machine's cache knows the file."""
        from detail.api import previews

        tasks = []
        for recording_id in recording_ids or self.recording_ids:
            recording = self.get_recording(recording_id)
            tasks.extend(previews.recording_tasks(recording.dir, recording_id))
        return tasks

    def build_previews(
        self,
        recording_ids: list[str] | None = None,
        progress: Callable[[str, float, str], None] | None = None,
    ) -> "previews.PreviewBuildReport":
        """Build every missing preview for ``recording_ids`` (default: all) under one bar;
        returns a ``previews.PreviewBuildReport`` (built count, and each failure with why).
        The bar is weighed by video length across the whole batch, and its phase line names
        the recording, part and build in hand."""
        from detail.api import previews

        return previews.build_tasks(
            self.dir,
            self.missing_previews(recording_ids),
            self.recording_names(),
            progress,
        )

    def recording_names(self, *, strict: bool = False) -> dict[str, str]:
        """``{recording_id: name}`` for every recording — the display map.

        The name is the handle on every surface, so this is read per page build. It rides
        the mtime-cached ``recording_store.read_recording``, the same read the recordings
        table already makes several of per row (no new I/O class — the UI-thread rule).

        A recording whose ``recording.yaml`` cannot be read shows under its id (#152). That is
        right for showing names and wrong for *checking* them: its real name is in the file,
        so a new name may already be taken, and a typed name may be its. ``strict=True`` is
        for those checks, and raises naming the file instead.
        """
        if strict:
            return {r.id: r.name for r in self.recordings}
        listing = self.recording_listing()
        names = {r.id: r.name for r in listing.items}
        # The name lives in the file that cannot be read, so the id is all there is to show.
        names.update({entry.id: entry.id for entry in listing.unreadable})
        return {rid: names[rid] for rid in sorted_by_id(names)}

    def unique_name(self, name: str, *, exclude: str | None = None) -> str:
        """``name``, or the first free ``name_2`` / ``name_3`` … variant.

        ``exclude`` skips one recording's own name, so renaming a recording to what it is
        already called is not a collision with itself.
        """
        taken = {
            n for rid, n in self.recording_names(strict=True).items() if rid != exclude
        }
        if name not in taken:
            return name
        suffix = 2
        while f"{name}_{suffix}" in taken:
            suffix += 1
        return f"{name}_{suffix}"

    def get_recording(self, recording_id: str) -> Recording:
        return Recording(self._dir, recording_id)

    def video_not_packed(self) -> str | None:
        """Why a bundle with ``include_video`` would pack no video, or ``None`` when it would
        pack some (`no_video_packed_reasons`). Walks the experiment the way the export does, so
        a surface calls it off the UI thread."""
        if export_store.packs_video(self._dir):
            return None
        return no_video_packed_reasons(self._dir)

    def referenced_video_missing(self) -> list[str]:
        """Ids of recordings whose video is referenced in place and is not on this machine.

        What is left after an import has looked where the exporting machine kept the video:
        locating one file of such a recording (`Recording.relink_video_part`) registers its
        folder, and every recording whose video is in that folder finds it too. A stat per part,
        so a surface calls this off the UI thread.
        """
        return [
            recording_id
            for recording_id in export_store.referenced_video_recordings(self._dir)
            if not self.get_recording(recording_id).video_available
        ]

    def resolve_recording(self, ref: str) -> Recording:
        """A recording by id **or** name — what a user types is the name (§11).

        An exact id wins, so a recording perversely *named* another's id can still be
        reached by its own id. Then a unique name. Anything else raises rather than
        guessing.

        Raises:
            KeyError: no recording matches, or the name is ambiguous (only possible in an
                experiment whose names predate the uniqueness rule).
        """
        # An id needs no names, so one recording that cannot be read does not stop the others
        # from being named by id; matching a typed name is a check over every name (#152).
        if ref in self.recording_ids:
            return Recording(self._dir, ref)
        names = self.recording_names(strict=True)
        matches = [rid for rid, name in names.items() if name == ref]
        if len(matches) == 1:
            return Recording(self._dir, matches[0])
        if not matches:
            raise KeyError(
                f"no recording {ref!r} in this experiment — "
                f"known: {', '.join(sorted(names.values())) or '(none)'}"
            )
        raise KeyError(f"{ref!r} is the name of several recordings: {sorted(matches)}")

    # --- spatial-setup propagation (§10, #342) ------------------------------ #
    # Push one recording's spatial setup onto a chosen set of others — the batch form of
    # the per-recording `import_*_from` pulls, run the other way (issue #342 — the
    # one-recording-at-a-time pulls, batched). The four categories are one table in `api.spatial_categories`,
    # which also owns the two rules that make this safe: a copy never replaces, and a
    # definition's keyframe motion and active window do not survive the trip.

    def propagate_spatial(
        self,
        category_key: str,
        source: str,
        *,
        targets: list[str] | None = None,
        names: list[str] | None = None,
        progress: Callable[[str, float, str], None] | None = None,
    ) -> spatial_categories.PropagationResult:
        """Copy ``category_key`` from ``source`` onto ``targets`` (default: every other
        recording), never replacing what a target already has.

        A target that already holds this category is **skipped and reported**, not
        overwritten — the operation has no undo and spans many recordings, so a
        correction is a deliberate delete on the recording that needs it. So is a target
        the category does not fit — a calibration onto a video of another shape, which is
        another rig. A target that refuses for any other reason is skipped too rather than
        aborting the batch, the same contract as ``apply_stream_preset``.

        Returns:
            A ``PropagationResult`` — the recordings that took it, the ones that did not
            and why, and what the trip changed about the definitions themselves.

        Raises:
            KeyError: ``source`` (or a ref in ``targets``) matches no recording.
            ValueError: unknown ``category_key``, or ``source`` has nothing to copy —
                checked before any recording is touched (Tenet 10).
        """
        cat = spatial_categories.category(category_key)
        src = self.resolve_recording(source)
        if not cat.has_data(src):
            raise ValueError(
                f"recording {src.name!r} has no {cat.label.lower()} to copy"
            )
        dests = self._propagate_targets(src, targets)
        stage = f"copying {cat.label.lower()}"
        total = len(dests)
        copied: list[str] = []
        skipped: list[tuple[str, str]] = []
        flattened: list[str] = []
        refused: list[tuple[str, str, str]] = []
        for index, dest in enumerate(dests):
            detail = f"{dest.name} ({index + 1}/{total})"
            if progress is not None:
                progress(stage, index / total, detail)
            reason = cat.occupied(dest) or cat.unfit(src, dest)
            if reason is not None:
                skipped.append((dest.id, reason))
            else:
                try:
                    added, dest_flattened, dest_refused = cat.give(src, dest, names)
                except (ValueError, FileNotFoundError, KeyError, OSError) as exc:
                    skipped.append((dest.id, str(exc)))
                else:
                    # Accumulated per target and tagged with it. Assigning them here kept
                    # only the last target's notes, so a refusal on any other recording was
                    # reported as "see the notes below" with no notes (#35 finding 12).
                    flattened += [n for n in dest_flattened if n not in flattened]
                    refused += [(dest.id, name, why) for name, why in dest_refused]
                    # Only a target that actually received something counts as copied. A
                    # set-shaped kind can have every one of its names refused, which is
                    # not a failure and not a copy.
                    (copied if added else skipped).append(
                        dest.id
                        if added
                        else (
                            dest.id,
                            "nothing new to add — everything offered was refused",
                        )
                    )
            if progress is not None:
                progress(stage, (index + 1) / total, detail)
        return spatial_categories.PropagationResult(
            copied=copied, skipped=skipped, flattened=flattened, refused=refused
        )

    def _propagate_targets(
        self, src: Recording, targets: list[str] | None
    ) -> list[Recording]:
        """``targets`` resolved to recordings, defaulting to every other recording; the
        source is excluded defensively even if named explicitly."""
        if targets is None:
            return [r for r in self.recordings if r.id != src.id]
        return [r for ref in targets if (r := self.resolve_recording(ref)).id != src.id]

    def propagate_field_of_view(
        self, source: str, **kwargs
    ) -> spatial_categories.PropagationResult:
        """Copy ``source``'s field of view onto recordings that have none (Section 10).
        See ``propagate_spatial``."""
        return self.propagate_spatial("fov", source, **kwargs)

    def propagate_calibration(
        self, source: str, **kwargs
    ) -> spatial_categories.PropagationResult:
        """Copy ``source``'s distance calibration onto recordings that have none
        (Section 10). See ``propagate_spatial``."""
        return self.propagate_spatial("calibration", source, **kwargs)

    def propagate_rois(
        self, source: str, **kwargs
    ) -> spatial_categories.PropagationResult:
        """Copy ``source``'s regions of interest onto recordings that have none
        (Section 10). See ``propagate_spatial``."""
        return self.propagate_spatial("roi", source, **kwargs)

    def propagate_points(
        self, source: str, **kwargs
    ) -> spatial_categories.PropagationResult:
        """Copy ``source``'s points of interest onto recordings that have none
        (Section 10). See ``propagate_spatial``."""
        return self.propagate_spatial("point", source, **kwargs)

    def import_behavior_labels(
        self,
        manifest_path: Path | str,
        *,
        name: str = "behavior",
        importer: str = "behavior_csv",
        progress: Callable[[int, int, str, float, str], None] | None = None,
    ) -> list[tuple[str, str]]:
        """Batch-import behavior ground-truth labels onto existing recordings (Section 3).

        Loads + validates the labels manifest (all problems reported upfront,
        Tenet 10), then adds each recording's file as a ``behavior``-role stream named
        ``name`` (default ``"behavior"``), each resolved against its own timestamp
        map. Every file in one batch uses the same ``importer`` (``behavior_csv`` or
        ``boris``). ``progress(index, total, recording_id, fraction, status)`` reports
        per recording. Returns the skipped recordings as ``[(recording_id, error), ...]``.

        Raises:
            FileNotFoundError: If the manifest file is absent.
            ValueError: If the manifest is malformed or references an unknown recording
                or missing file (nothing is imported).
        """
        from detail.api import imports as imports_mod
        from detail.storage import labels_manifest as labels_store

        manifest = labels_store.load_labels_manifest(manifest_path)
        mapping = labels_store.resolve_labels_manifest(
            manifest_path, manifest, experiment_store.discover_recordings(self._dir)
        )
        return imports_mod.import_label_batch(
            self, mapping, name=name, importer=importer, on_progress=progress
        )

    # --- heading definitions (§14 egocentric alignment) ----------------------- #
    def heading_definitions(self) -> list[dict]:
        """Saved heading definitions, oldest first: ``{name, front, back}`` (``[]`` if none)."""
        return heading_store.list_definitions(self._dir)

    def get_heading_definition(self, name: str) -> dict:
        """Raises: ValueError if no definition named ``name`` exists."""
        return heading_store.get_definition(self._dir, name)

    def save_heading_definition(
        self, name: str, front: list[str], back: list[str], *, overwrite: bool = False
    ) -> dict:
        """Save a heading definition: the points whose mean is the front and the points whose
        mean is the back. Checked against a skeleton when a run uses it, not here.

        Raises:
            ValueError: An invalid name or definition, or the name exists and ``overwrite``
                is False.
        """
        return heading_store.save_definition(
            self._dir, name, front, back, overwrite=overwrite
        )

    def delete_heading_definition(self, name: str) -> None:
        """Raises: ValueError if no definition named ``name`` exists."""
        heading_store.delete_definition(self._dir, name)

    def export_heading_definition(self, name: str, out_path: Path | str) -> None:
        """Write a saved definition to a standalone, shareable YAML file.

        Raises:
            ValueError: No definition named ``name`` exists.
        """
        heading_store.export_definition(self._dir, name, out_path)

    def import_heading_definition(
        self, in_path: Path | str, *, name: str | None = None, overwrite: bool = False
    ) -> str:
        """Import a definition from a standalone file; returns the name it was saved under.

        Raises:
            FileNotFoundError: ``in_path`` does not exist.
            ValueError: A malformed file, the wrong schema version, or (without
                ``overwrite``) the name already exists.
        """
        return heading_store.import_definition(
            self._dir, in_path, name=name, overwrite=overwrite
        )

    # --- stream presets (§3) ------------------------------------------------ #
    def list_stream_presets(self) -> list[dict]:
        """Saved importer setups for this experiment, oldest first (``[]`` if none)."""
        return stream_presets.list_presets(self._dir)

    def get_stream_preset(self, name: str) -> dict:
        """Raises: ValueError if no preset named ``name`` exists."""
        return stream_presets.get_preset(self._dir, name)

    def save_stream_preset(
        self,
        name: str,
        importer: str,
        config: dict | None,
        *,
        offset_ns: int | None = None,
        overwrite: bool = False,
    ) -> None:
        """Save an importer + its config for reuse on this experiment's other recordings.

        Raises:
            ValueError: An invalid name, or the name exists and ``overwrite`` is False.
        """
        stream_presets.save_preset(
            self._dir, name, importer, config, offset_ns=offset_ns, overwrite=overwrite
        )

    def check_new_stream_preset_name(self, name: str) -> None:
        """Refuse a name :meth:`save_stream_preset` would refuse without ``overwrite``, so a
        caller that saves after other work can refuse before doing it.

        Raises:
            ValueError: An invalid name, or a preset by that name exists.
        """
        stream_presets.check_new_name(self._dir, name)

    def delete_stream_preset(self, name: str) -> None:
        """Raises: ValueError if no preset named ``name`` exists."""
        stream_presets.delete_preset(self._dir, name)

    def export_stream_preset(self, name: str, out_path: Path | str) -> None:
        """Write a saved preset to a standalone, shareable YAML file.

        Raises:
            ValueError: No preset named ``name`` exists.
        """
        stream_presets.export_preset(self._dir, name, out_path)

    def import_stream_preset(
        self,
        in_path: Path | str,
        *,
        name: str | None = None,
        overwrite: bool = False,
    ) -> str:
        """Import a preset from a standalone file; returns the name it was saved under.

        Raises:
            FileNotFoundError: ``in_path`` does not exist.
            ValueError: A malformed file, the wrong schema version, or (without
                ``overwrite``) the name already exists.
        """
        return stream_presets.import_preset(
            self._dir, in_path, name=name, overwrite=overwrite
        )

    def apply_stream_preset(
        self,
        preset: str,
        sources: list[tuple[str, Path | str, int | None]],
        *,
        name: str,
        by_video: bool = False,
        progress: Callable[[int, int, str, float, str], None] | None = None,
    ) -> list[tuple[str, str]]:
        """Import one stream per recording from a saved preset (Section 3).

        The batch shape for a mapping worked out once. ``sources`` is
        ``[(recording_ref, file, offset_ns | None), ...]`` — **one row per recording, with
        its own file and its own offset**, because those are exactly what a preset cannot
        carry: each video and logger pair has its own skew, so one number applied to sixty
        recordings is one recording's answer given to all of them.

        A recording that fails is recorded and skipped, so one unreadable file never sinks
        the batch — the same contract as ``import_behavior_labels``.

        Args:
            name: The stream name to give each import (the same on every recording).
            by_video: Each ``recording_ref`` is a **video file name**, matched by the same
                rule as a metadata import's file key (base name, any case, extension
                optional) — the key a table made alongside the recordings carries (#330).
                ``False``: an id or a name.
            progress: ``progress(index, total, recording_id, fraction, status)``.

        Returns:
            The skipped recordings as ``[(recording_ref, error), ...]``.

        Raises:
            ValueError: If ``preset`` names nothing saved (nothing is imported).
        """
        self.get_stream_preset(preset)  # fail before touching any recording (Tenet 10)
        total = len(sources)
        skipped: list[tuple[str, str]] = []
        if by_video:
            names = self.recording_names()
            matches = self._video_file_matches(ref for ref, _, _ in sources)
        for index, (ref, path, offset_ns) in enumerate(sources):
            if progress is not None:
                progress(index, total, ref, 0.0, "importing")
            error = (
                _match_error("video file", ref, matches[ref], names)
                if by_video
                else None
            )
            if error is None:
                try:
                    recording = (
                        self.get_recording(matches[ref][0])
                        if by_video
                        else self.resolve_recording(ref)
                    )
                    recording.add_stream_from_preset(
                        name, path, preset, offset_ns=offset_ns
                    )
                except (ValueError, FileNotFoundError, KeyError, OSError) as exc:
                    error = str(exc)
            if error is not None:
                skipped.append((ref, error))
            if progress is not None:
                progress(index, total, ref, 1.0, "done" if error is None else "skipped")
        return skipped

    # --- grouping variables (§11) ------------------------------------------- #
    @property
    def recording_metadata(self) -> dict[str, dict[str, str]]:
        """The cohort metadata table: ``{recording_id: {column: value}}`` (§11)."""
        return metadata_store.read_metadata(self._dir)

    @property
    def metadata_columns(self) -> list[str]:
        """User-defined grouping-variable columns (excluding ``recording_id``)."""
        return metadata_store.columns(self._dir)

    def set_recording_metadata(self, recording_id: str, values: dict[str, str]) -> None:
        """Set/merge a recording's grouping variables; new columns are added (§11)."""
        metadata_store.upsert_row(self._dir, recording_id, values)

    def add_metadata_column(self, name: str) -> None:
        """Add an empty grouping-variable column to the cohort table (§11)."""
        metadata_store.add_column(self._dir, name)

    def delete_metadata_column(self, name: str) -> None:
        """Remove a grouping-variable column and its values from every recording (§11).
        Idempotent; ``recording_id`` cannot be deleted."""
        metadata_store.delete_column(self._dir, name)

    def set_metadata_table(
        self, columns: list[str], rows: dict[str, dict[str, str]]
    ) -> None:
        """Replace the whole cohort table (§11): ``columns`` in order, ``rows`` keyed by
        recording id. Commits a fully edited table — added/deleted columns and cell edits
        together — in one write; the bulk counterpart to :meth:`set_recording_metadata`.
        """
        metadata_store.write_metadata(self._dir, columns, rows)

    def metadata_csv_key(self, path: Path | str) -> tuple[str | None, list[str]]:
        """``(key_column, header)`` for a metadata CSV: the column an import would key on
        by default — ``None`` when none is recognised — and every column it has, so a
        surface can ask which one holds the video file name (#330).

        Raises:
            FileNotFoundError: If the file is absent.
            ValueError: An empty file, or an empty or duplicate column header.
        """
        header = metadata_store.read_import_header(path)
        return metadata_store.detect_key_column(header), header

    def import_metadata_csv(
        self,
        path: Path | str,
        *,
        dry_run: bool = False,
        key_column: str | None = None,
    ) -> tuple[list[str], list[str], int]:
        """Bulk-apply recording grouping variables from a CSV (§11): merge-only,
        blank cells skipped, a row matching no recording rejected. Validates the whole
        file first — on **any** error nothing is applied (Tenet 10).

        Each row is matched to a recording by its **key column**: ``recording_id``, the
        recording's ``name``, or its **video file name** — the key a sheet prepared before
        import actually carries, since the id is minted at import and the name is right
        only once every recording has been renamed (#330). A video file name is the base
        name, any case, extension optional, and matches any of the recording's video parts.

        Args:
            key_column: The column to key on. ``None`` detects it — ``recording_id``, then
                ``name``, then a video file name column
                (``metadata_store.VIDEO_KEY_HEADERS``). A column named here that is not
                the id or the name is matched as a video file name.

        A name or file key is resolved to its id here and never *sets* anything: renaming
        is ``Recording.set_name``, which enforces uniqueness.

        Returns ``(errors, warnings, recordings_updated)``.
        """
        try:
            kind, columns, rows = metadata_store.load_import_csv(
                path, key_column, user_columns=metadata_store.columns(self._dir)
            )
        except (FileNotFoundError, ValueError) as exc:
            return [str(exc)], [], 0
        if kind != metadata_store.RECORDING_KEY:
            rows, errors = self._rekey_import_rows(kind, rows)
            if errors:
                return errors, [], 0
        errors, warnings = metadata_store.validate_import(
            columns, rows, [s.id for s in self.recordings]
        )
        if errors or dry_run:
            return errors, warnings, 0
        applied = metadata_store.apply_import(self._dir, columns, rows)
        return errors, warnings, applied

    def _rekey_import_rows(self, kind: str, rows: list) -> tuple[list, list[str]]:
        """Re-key name- or file-addressed import rows onto recording ids.

        Returns the re-keyed rows and one error per row that matched no recording, matched
        several, or matched a recording another row already did — all of them, in the
        user's own terms, rather than the first (Tenet 10).
        """
        names = self.recording_names()
        values = [value for value, _ in rows]
        if kind == metadata_store.NAME_KEY:
            ids_by_name = {name: rid for rid, name in names.items()}
            matches = {v: [ids_by_name[v]] if v in ids_by_name else [] for v in values}
            what = "recording name"
        else:
            matches = self._video_file_matches(values)
            what = "video file"
        rekeyed, errors = [], []
        first_value_by_id: dict[str, str] = {}
        for value, cells in rows:
            if not value:
                errors.append(f"a row has an empty {what}")
                continue
            error = _match_error(what, value, matches[value], names)
            if error:
                errors.append(error)
                continue
            recording_id = matches[value][0]
            if recording_id in first_value_by_id:
                errors.append(
                    f"{what}s {first_value_by_id[recording_id]!r} and {value!r} both "
                    f"match recording {names[recording_id]!r} — one row per recording"
                )
                continue
            first_value_by_id[recording_id] = value
            rekeyed.append((recording_id, cells))
        return rekeyed, errors

    def _video_file_matches(self, values: Iterable[str]) -> dict[str, list[str]]:
        """``{value: [recording_id, ...]}`` — the recordings whose video each value names.

        The one matching rule for a video-file key, wherever a table carries one (#330):
        the **base name** of the value (a pasted path is fine), **any case**, **extension
        optional** — ``M27.MP4``, ``m27`` and ``D:\\raw\\m27.mp4`` all name ``m27.mp4`` —
        matched against every video part of every recording. An empty list is no match;
        more than one is an ambiguity the caller refuses rather than resolves.
        """
        by_file: dict[str, set[str]] = {}
        by_stem: dict[str, set[str]] = {}
        with read_cache.pinned():
            for recording in self.recordings:
                for source in recording.video_sources:
                    if not source:
                        continue
                    file_name = _video_file_key(source)
                    by_file.setdefault(file_name, set()).add(recording.id)
                    stem = os.path.splitext(file_name)[0]
                    by_stem.setdefault(stem, set()).add(recording.id)
        out = {}
        for value in values:
            key = _video_file_key(value)
            out[value] = sorted(by_file.get(key) or by_stem.get(key) or ())
        return out

    def export_metadata_csv(self, path: Path | str) -> None:
        """Write the current grouping variables to ``path`` as a fill-in CSV template
        (§11) — ``recording_id``, ``name``, ``file``, then every column, one row per
        recording. A user column called ``name`` or ``file`` takes that header instead of
        the derived one (``metadata_store.derived_columns``).

        ``name`` and ``file`` (the first video part's file name, as the table shows it)
        ride along so the sheet is legible — an id alone tells a person filling it in
        nothing — and so the filled sheet can be keyed back on any of the three. Neither
        is a stored value: editing one here renames nothing.
        """
        with read_cache.pinned():
            files = {
                recording.id: next(
                    (_base_name(s) for s in recording.video_sources if s), ""
                )
                for recording in self.recordings
            }
        metadata_store.export_metadata(
            self._dir, path, names=self.recording_names(), files=files
        )

    #: How an import's own status vocabulary maps onto the shared run one. An import is
    #: ``queued`` before it starts and ``importing`` while it runs — the two states every other
    #: family calls ``pending`` and ``running``, in a dialect only this one speaks. Translating
    #: here rather than teaching every reader the dialect is what lets one listing, one quit
    #: guard and one "is it still going" predicate cover a family that keeps its status on a
    #: recording instead of in a run record. ``ready`` reads as ``complete``: on a local disk an
    #: import is usually over within a second of being asked for, so a listing that dropped
    #: finished ones showed nothing to a user who had just imported 533 MB of video.
    _IMPORT_RUN_STATUS = {
        "queued": JobStatus.PENDING.value,
        "importing": JobStatus.RUNNING.value,
        "ready": JobStatus.COMPLETE.value,
        "failed": JobStatus.FAILED.value,
        "cancelled": JobStatus.CANCELLED.value,
    }

    @property
    def import_runs(self) -> list[dict]:
        """Every recording that was imported, shaped like a run record (§3).

        An import is the one long operation this app runs that is *not* a run: it writes no run
        record, and its state lives on the recording as ``import_status``. This is the adapter
        that lets it be listed, counted and cancelled beside the families that do — the shape
        ``api.active.RUN_KINDS`` reads, carrying the recording id a surface needs to open it and
        the name a surface should show instead of that id (§11).

        ``created_at`` is the recording's own, which is the right answer rather than a
        convenient one: ``create_shell`` mints the recording synchronously when the import is
        submitted, so it is the moment the import was asked for.

        Read under a pin because every :class:`Recording` property is its own ``recording.yaml``
        read and this wants three of them per recording — and the quit guard asks this question
        **on the UI thread**, where the difference is one round trip per recording instead of
        three (`storage/read_cache.py`).
        """
        runs: list[dict] = []
        with read_cache.pinned():
            # An unreadable recording has no import to report (#152); the quit guard asks
            # this on the UI thread, so it must not raise.
            for recording in self.recording_listing().items:
                record = recording_store.read_recording(recording.dir)
                # The key, not `Recording.import_status`, which defaults a missing one to
                # "ready". Only an import writes it: a recording made before the field existed,
                # or given video by `recording add-video`, never went through one.
                status = self._IMPORT_RUN_STATUS.get(record.get("import_status"))
                if status is None:
                    continue
                # A shell created with metadata only is `ready` the moment it exists and carried
                # nothing in — calling it a finished import would list every such recording.
                imported_something = (record.get("video") or {}).get(
                    "files"
                ) or recording_store.run_entries(record, "streams")
                if status == JobStatus.COMPLETE.value and not imported_something:
                    continue
                runs.append(
                    {
                        "id": recording.id,
                        "name": recording.name,
                        "status": status,
                        "created_at": record.get("created_at", ""),
                    }
                )
        return runs

    def cancel_import(self, recording_id: str) -> None:
        """Mark a recording's unfinished import cancelled. A no-op once it is terminal.

        This records a decision; it does not reach into a worker. An import runs on a thread
        owned by whichever app has this experiment open (`gui/import_queue.py`), so there is no
        cross-process handle to pull — and on the path that matters, quitting, the worker dies
        with the process regardless. What the caller gets is a record that says ``cancelled``
        now, instead of one left at ``queued`` until the next open settles it from its owner file
        (:meth:`reconcile_imports`).

        Raises:
            FileNotFoundError: If the recording doesn't exist.
        """
        recording = self.get_recording(recording_id)
        if recording.import_status not in recording_store.ACTIVE_IMPORT_STATUSES:
            return
        recording_store.set_import_status(recording.dir, "cancelled")

    def reconcile_imports(self) -> None:
        """Settle import statuses (``queued`` / ``importing``) whose import is no longer going,
        so they're visible + deletable, not stuck. Called wherever an experiment is opened — the
        GUI, before its import queue starts (the in-memory queue can't resume — §3), and every
        CLI command.

        Decided by the import's owner file (``storage/owner_file.py``, #54): an import whose
        process is still running — another window's queue, or an import in another terminal —
        is left alone; one whose process is gone (killed outright) is ``cancelled``, with
        ``import_error`` saying so. A recording with no owner file was queued before owner
        files existed and is marked ``failed``, as it always was. One whose ``recording.yaml``
        cannot be read is skipped, so it costs only itself: the Recordings table lists it as
        unreadable (:meth:`recording_listing`, #152).
        """
        if not experiment_lock.held_here(self.dir):
            return  # another computer's, or only being read (§6)
        active = recording_store.ACTIVE_IMPORT_STATUSES

        def status(rdir: Path) -> str | None:
            """``import_status`` on disk; ``None`` for a file that cannot be read (#152),
            a permission error included: the listing reports it, so skipping it hides nothing.
            """
            try:
                return recording_store.read_recording(rdir).get("import_status")
            except dirscan.REPORTED_RECORD_ERRORS:
                return None

        # By id, not `self.recordings`: a `Recording` reads its file to be built.
        for recording_id in experiment_store.discover_recordings(self._dir):
            rdir = experiment_store.recording_path(self._dir, recording_id)
            if status(rdir) not in active:
                continue
            alive = owner_file.owner_alive(recording_store.import_owner_path(rdir))
            if alive:
                continue
            # Read again: an importer writes how its import ended before it removes its owner
            # file, so one that ended since the status above was read is seen here, not failed.
            if status(rdir) not in active:
                continue
            if alive is None:
                recording_store.set_import_status(rdir, "failed")
            else:
                recording_store.set_import_status(
                    rdir, "cancelled", reason=owner_file.GONE_REASON
                )

    def _refuse_while_queued(self, kind: str, run_id: str) -> None:
        """Refuse the delete of a run whose own queue entry is unfinished (§6 *What
        waits is protected from deletion*): cancel it, or remove it from the queue,
        first. ``kind`` is the run's kind in ``api/active.py::RUN_KINDS``.

        **Asked only of a run whose record is still ``pending`` or ``running``.** A run
        writes how it ended a moment before the scheduler takes its entry out of the
        queue; in that moment the entry is still listed, and a run that has ended
        refuses no delete.

        **A run that waits in another account's queue on this computer is refused
        the same way**, in the words for that (§6 *Two accounts on one computer*): only
        a cancel ends it from here.

        Raises:
            ValueError: The queue lists the run, or it waits in another account's.
        """
        words = {"analysis_run": "analysis run", "export": "export run"}
        target = f"{words.get(kind, f'{kind} run')} {run_id}"
        refuse_if_read(target, own_readers(self.dir, kind, run_id))

    def _refuse_while_being_removed(self, step_kind: str, run_id: str) -> None:
        """Refuse to queue a run again while its earlier entry is being removed from the
        queue: that removal may still be undoing what the earlier launch wrote.

        Raises:
            QueueError: it is.
            StoredFormatError: ``queue.json`` cannot be read.
        """
        entry = queue_store.find_entry(self._dir, step_kind, run_id)
        if entry is not None and queue_store.is_removing(entry):
            raise QueueError(queue_store.BEING_REMOVED_TEXT)

    def _refuse_while_a_distill_will_use(self, kind: str, run_id: str) -> None:
        """Refuse to delete a dataset or a model, or to resume a model's training by
        hand, while a distill run that has not ended names it as its own (§6 *What
        waits is protected from deletion*).

        A distill's entry cannot list them among what it reads: its labeling makes
        the dataset and its training makes the model, after the entry was added. The
        distill's record names them (:func:`_distills_naming`). A distill that waits
        to be resumed will train on that dataset and go on from that model's
        checkpoint: deleted from under it, its training fails when it starts, and
        resumed beside it, two trainers write in one folder.

        The distill is asked about as a run's own delete asks (``own_readers``): its
        entry in this computer's queue, or its run in another account's. **One that
        has not ended and is in neither is refused as well**, in words of its own: a
        launch writes its record a moment before it sends its ``add``.

        Args:
            kind: ``dataset`` or ``model``.
            run_id: The dataset's or the model's id.

        Raises:
            ValueError: A distill run that has not ended names it.
            StoredFormatError: ``queue.json`` cannot be read.
        """
        for distill_id in _distills_naming(self._dir, kind, run_id):
            # Reconciled: a distill whose coordinator died is no reason to refuse.
            record = self.distill_run_record(distill_id)
            if record.get("status") not in ACTIVE_STATUSES:
                continue
            refuse_if_read(
                f"{kind} {run_id}", own_readers(self.dir, "distill", distill_id)
            )
            raise ValueError(
                f"{kind} {run_id} is used by distill run {distill_id}, which has not "
                "finished. Cancel that run, or let it finish, first."
            )

    def _queue_lists(self, kind: str, run_id: str) -> bool:
        """Whether this computer's queue lists the run as unfinished: the one question
        reconcile and every attach backstop ask before they fail a record whose process
        they cannot find (``Queue.find``; ``kind`` is its kind in
        ``api/active.py::RUN_KINDS``). A queue file that cannot be read counts as
        listing it."""
        return _queue_lists(self.dir, kind, run_id)

    def reconcile_runs(self) -> None:
        """Fold each still-active processing run's real on-disk status back into its
        record on experiment open (§15). A run's coordinator + workers are detached and
        may outlive the app, but a crashed/SIGKILLed run can read ``running`` forever.
        Evidence-based (see :meth:`_reconcile_run`). Mirrors :meth:`reconcile_imports`.
        """
        import_runner_modules(_PIPELINE_RUNNERS)
        # `skipped=` makes a record this user may not read skip like a broken one, so the
        # experiment still opens (#152); the record has nothing here to settle.
        for record in runs_store.list_runs(self._dir, skipped=[]):
            self._reconcile_run(record)

    def reconcile_recording_runs(self) -> int:
        """Adopt each per-recording run's real status into its ``recording.yaml`` (§15).

        ``_RecordedRun.wait()`` is what copies a job's terminal status into the recording, and
        a one-recording run has no coordinator to call it: a Ctrl-C, a closed terminal, or a
        script that never waits left the entry ``pending`` forever, the recording refused a
        second run, and tracking refused it as "not complete" (issue #28, finding 5). This is
        the backstop, run wherever an experiment is opened — the GUI and every CLI command.

        Driven from ``PROCESSING_MODULES`` (every per-recording module's ``runs_key``), so a
        new module is covered the day it registers. Cost: one ``recording.yaml`` read per
        recording, and one ``job.json`` read only per entry still marked active — never per
        run. An entry whose job is still active is left alone while its worker lives; one with
        no run dir yet is a launch in progress and is left alone too. Returns how many entries
        changed.
        """
        import_runner_modules(_PIPELINE_RUNNERS)
        return sum(
            self._reconcile_one_recording(recording_id)
            for recording_id in experiment_store.discover_recordings(self._dir)
        )

    def _reconcile_one_recording(self, recording_id: str) -> int:
        """:meth:`reconcile_recording_runs` for one recording; how many entries changed."""
        if not experiment_lock.held_here(self.dir):
            return 0  # another computer's, or only being read (§6)
        modules = {}
        for module in PROCESSING_MODULES.values():
            if not getattr(module, "batch", False):
                modules.setdefault(module.runs_key, module)
        rdir = experiment_store.recording_path(self._dir, recording_id)
        try:
            data = recording_store.read_recording(rdir)
        except dirscan.REPORTED_RECORD_ERRORS:
            return 0  # one unreadable recording must not stop the rest (#152)
        changed = 0
        listed: dict[str, bool] = (
            {}
        )  # one look at the queue for each run, not each entry
        for runs_key, module in modules.items():
            for entry in recording_store.run_entries(data, runs_key):
                if entry.get("status") not in ACTIVE_STATUSES:
                    continue
                run = entry.get("processing_run_id")
                if run and run not in listed:
                    listed[run] = self._queue_lists("run", run)
                if (
                    run
                    and listed[run]
                    and not self._ended_elsewhere(rdir, module, entry)
                ):
                    continue  # its run is the queue's to settle
                status = self._recording_run_evidence(
                    rdir, module, entry.get("id")
                ) or self._never_started(rdir, module, entry)
                if status is None:
                    continue
                with contextlib.suppress(FileNotFoundError, ValueError, KeyError):
                    self.get_recording(recording_id)._set_run_status(
                        runs_key, entry["id"], status
                    )
                    changed += 1
        return changed

    def _never_started(self, rdir: Path, module, entry: Mapping) -> str | None:
        """How a recording's entry ends whose job was never written, once its run has
        ended: its coordinator was stopped between reserving the entry and writing the
        job, as a cancel does to recordings that are just starting. Nothing else ends
        such an entry, and while it says ``pending`` its recording cannot be deleted.
        ``None`` while the run is active or cannot be read."""
        run_id = entry.get("processing_run_id")
        out_dir = rdir / module.output_path(str(entry.get("id"))).rstrip("/")
        if not run_id or (out_dir / rundir.JOB_FILENAME).is_file():
            return None
        try:
            status = runs_store.read_run(self._dir, run_id).get("status")
        except FileNotFoundError:
            return JobStatus.CANCELLED.value
        except dirscan.REPORTED_RECORD_ERRORS:
            return None
        return None if status in ACTIVE_STATUSES else JobStatus.CANCELLED.value

    def _ended_elsewhere(self, rdir: Path, module, entry: Mapping) -> bool:
        """Whether a recording's job has ended and its run is another account's: whose
        queue it waited in no longer matters, as :meth:`_reconcile_job_run` has it."""
        folder = run_folder(self.dir, "run", entry["processing_run_id"])
        if folder is None or not another_accounts(folder):
            return False
        out_dir = rdir / module.output_path(str(entry.get("id"))).rstrip("/")
        try:
            return rundir.read_status(out_dir).value not in ACTIVE_STATUSES
        except (OSError, KeyError, ValueError):
            return False

    @staticmethod
    def _recording_run_evidence(rdir: Path, module, run_id: str | None) -> str | None:
        """The status a per-recording run's ``job.json`` says it ended with, or ``None``
        when there is nothing to adopt yet (no run dir, or a worker still working)."""
        if not run_id:
            return None
        out_dir = rdir / module.output_path(run_id).rstrip("/")
        if not (out_dir / rundir.JOB_FILENAME).is_file():
            return None
        try:
            status = rundir.read_status(out_dir).value
        except (FileNotFoundError, KeyError, ValueError):
            return None
        if status not in ACTIVE_STATUSES:
            return status
        if worker_alive(out_dir):
            return None
        reason = "worker exited without completing (reconciled on open)"
        with contextlib.suppress(Exception):
            rundir.set_status(out_dir, JobStatus.FAILED, error=reason)
        return JobStatus.FAILED.value

    def _reconcile_run(self, record: dict) -> bool:
        """Reconcile one run record against on-disk evidence; returns True if changed.
        The **coordinator pid** is the liveness authority: alive → leave running; gone
        → adopt each recording's terminal ``job.json`` status, keep an individually-alive
        recording worker running, fail recordings the coordinator never launched, and roll
        up. This is the SIGKILL backstop that guarantees a terminal status.

        **The queue is asked first** (§6 *Reconcile on open and the attach backstops*). A
        run this computer's queue lists as unfinished is left alone. A ``pending`` run
        that no queue lists and that has no ``coordinator.pid`` never ran and never
        will: it is ``failed``, each recording ``not in the queue``, once its record was
        last written more than ``NOT_LISTED_AFTER_S`` ago.

        **The reason the queue kept is copied** (§6 *What it starts*). When the
        scheduler could not start the run's coordinator, it kept why
        (``queue_store.not_started``). A run that is about to be failed here is failed
        with that reason, in place of ``not in the queue`` or of the text for a
        coordinator that is gone, and without the wait: the queue has said what
        happened. Only the row of the entry the run was last added as counts
        (``local.added_as``)."""
        if not experiment_lock.held_here(self.dir):
            return False  # another computer's, or only being read (§6)
        if record.get("status") not in ACTIVE_STATUSES:
            return False
        module = PROCESSING_MODULES.get(record.get("module_id"))
        if module is None:
            return False
        run_id = record["id"]
        if self._queue_lists("run", run_id):
            return False  # the queue's to settle: waiting, running, paused or cut off
        run_dir = runs_store.run_dir(self._dir, run_id)
        pid = runs_store.read_coordinator_pid(self._dir, run_id)
        if pid is None:
            # No coordinator ever ran for it, and no queue lists it. One written a
            # moment ago is a launch about to send its `add`.
            if record.get("status") != JobStatus.PENDING.value:
                # An earlier Detail's launch, between its record and its pid.
                return False
            reason = unstarted_reason(
                self._dir,
                "processing",
                run_id,
                run_dir,
                run_dir / runs_store.RUN_FILENAME,
            )
            if reason is None:
                return False
            ends = JobStatus.FAILED.value
            # A cancel writes its marker, then tells the queue, then ends the record.
            # Between the last two no queue lists the run, and it has not failed.
            cancelled = runs_store.cancel_requested(self._dir, run_id)
            if cancelled:
                ends, reason = JobStatus.CANCELLED.value, _CANCELLED_FIRST
            per_recording = dict(record.get("per_recording") or {})
            for entry in per_recording.values():
                if entry.get("status") in ACTIVE_STATUSES:
                    entry["status"] = ends
                    entry["error"] = reason
            # For what it writes: each planned recording that has no entry gets one.
            roll_up_run_status(
                record.get("recording_ids") or [],
                per_recording,
                cancelled=cancelled,
                unlaunched=(ends, reason),
            )
            record["per_recording"] = per_recording
            record["status"] = ends
            runs_store.write_run(self._dir, run_id, record)
            return True
        if coordinator_alive(run_dir, pid):
            return False  # the coordinator is driving it
        # Why the queue could not start a coordinator for it again (after a restart
        # cut the run off), when it kept that: said in place of "coordinator gone".
        kept = not_started_reason(self._dir, "processing", run_id, added_as(run_dir))
        never_launched = kept or "interrupted: coordinator gone before launch"
        per_recording = dict(record.get("per_recording") or {})
        changed = False
        for sid, entry in per_recording.items():
            stage_run_id = entry.get("run_id")
            if entry.get("status") not in ACTIVE_STATUSES:
                continue
            if stage_run_id is None:
                # Never launched — `retry_run` seeds its pending recordings this way, so a
                # retry whose coordinator died first left the run `running` for good.
                entry["status"] = JobStatus.FAILED.value
                entry["error"] = never_launched
                changed = True
                continue
            sess_run_dir = experiment_store.recording_path(
                self._dir, sid
            ) / module.output_path(stage_run_id)
            try:
                status = rundir.read_status(sess_run_dir).value
            except (FileNotFoundError, KeyError, ValueError):
                status = None
            if status is None or status in ACTIVE_STATUSES:
                if status is not None and worker_alive(sess_run_dir):
                    continue  # a detached recording worker still finishing — leave it
                status = JobStatus.FAILED.value
                entry["error"] = (
                    kept or "interrupted: coordinator gone (reconciled on open)"
                )
            entry["status"] = status
            changed = True
            with contextlib.suppress(FileNotFoundError, ValueError, KeyError):
                self.get_recording(sid)._set_run_status(
                    module.runs_key, stage_run_id, status
                )
        before = len(per_recording)
        new_status = roll_up_run_status(
            record.get("recording_ids") or [],
            per_recording,  # a recording the coordinator never launched → failed
            cancelled=False,
            unlaunched=(JobStatus.FAILED.value, never_launched),
        )
        changed = changed or len(per_recording) != before
        record["per_recording"] = per_recording
        if new_status != record.get("status"):
            record["status"] = new_status
            changed = True
        if changed:
            runs_store.write_run(self._dir, run_id, record)
        return changed

    def delete_recording(self, recording_id: str) -> None:
        """Delete a recording and everything it owns — its imported video, runs
        (detection / tracking / embedding / downsampling), arenas, and masks.

        A processing run merely *indexes* per-recording runs (its outputs live in
        the recordings, Tenet 5), so the recording is pruned from every processing
        run's ``per_recording`` map and an emptied run record is removed — not
        blocked. Nothing outside a recording is computed from a whole recording
        today; a future cross-recording analysis would register as a dependent.

        **Refused while a run is using the recording** (issue #28, finding 6): a processing
        run that lists it, a run of its own still going, or an analysis, distill, dataset or
        export run reading it. Deleting under a live worker orphaned it — the worker re-created
        the folder within seconds — and wiped the run record the coordinator was still writing,
        so the other recordings never ran. Every family is reconciled first, so a run that is
        only *recorded* as running (its process long gone) does not block the delete.

        The recording leaves both of a run record's fields, ``per_recording`` **and**
        ``recording_ids`` (finding 10): a deleted id left in the plan made ``process retry``
        fail reading its ``recording.yaml`` and ``process list`` count it.

        **Refused while queued work is on the recording, or reads it** (§6 *What waits
        is protected from deletion*): a piece of an unfinished queue entry that has not
        ended; a step that reads the recording itself (labeling, a distill, a keypoint
        dataset, an export of it); or a step that reads, as a whole, a processing run
        the recording is part of (a dataset from the run, an export of it). The queue
        is asked first.

        Raises:
            FileNotFoundError: If no such recording exists.
            ValueError: If a run is still using the recording — it names each one. Or
                queued work is on it.
        """
        sdir = experiment_store.recording_path(self._dir, recording_id)
        if not sdir.is_dir():
            raise FileNotFoundError(f"recording {recording_id!r} not found")
        readers = self._queued_readers_of_recording(recording_id)
        if readers:
            # Its name, read only to refuse: a recording whose file cannot be read is
            # named by its id, and is still deleted when nothing waits for it.
            name = self.recording_names().get(recording_id, recording_id)
            refuse_if_read(f"recording {name}", readers)
        blockers = self._active_runs_reading(recording_id)
        if blockers:
            raise ValueError(
                f"cannot delete recording {recording_id!r} while a run is using it — "
                "cancel it or let it finish first:\n" + "\n".join(blockers)
            )
        shutil.rmtree(sdir)
        metadata_store.remove_row(
            self._dir, recording_id
        )  # prune its grouping vars (§11)
        for record in runs_store.list_runs(self._dir):
            per = record.get("per_recording", {})
            planned = list(record.get("recording_ids") or [])
            if recording_id not in per and recording_id not in planned:
                continue
            per.pop(recording_id, None)
            record["recording_ids"] = [sid for sid in planned if sid != recording_id]
            if per or record["recording_ids"]:
                record["per_recording"] = per
                runs_store.write_run(self._dir, record["id"], record)
            else:
                runs_store.delete_run(self._dir, record["id"])

    def _queued_readers_of_recording(self, recording_id: str) -> list:
        """The unfinished queue entries a delete of ``recording_id`` would take
        something from: those with a piece on it or a step that reads the recording
        itself, else those that read, as a whole, a processing run the recording is
        part of.

        A dataset from a run and an export of a run name the processing run, not each
        recording's run of it. Which processing runs hold the recording is looked up
        here, in the run records, and only while something of this experiment waits.

        The runs that wait in another account's queue on this computer are counted
        the same way, when this account's queue gives none; the experiment's records
        are looked at once for that, whatever the number of questions.

        Raises:
            StoredFormatError: ``queue.json`` cannot be read.
        """
        others = OtherAccountsRuns(self.dir)
        readers = queued_readers(self.dir, recording_id=recording_id, others=others)
        if readers or not queued_readers(self.dir, others=others):
            return readers
        for record in runs_store.list_runs(self._dir):
            if recording_id not in (
                record.get("recording_ids") or []
            ) and recording_id not in (record.get("per_recording") or {}):
                continue
            readers = queued_readers(
                self.dir, run=("processing", record["id"]), others=others
            )
            if readers:
                return readers
        return []

    def _active_runs_reading(self, recording_id: str) -> list[str]:
        """One line per run still using ``recording_id`` — empty when it may be deleted.

        Reconciles first (processing runs, single-job runs, distill runs and this recording's
        own runs), so only a run whose process is really alive can block.
        """
        import_runner_modules(_PIPELINE_RUNNERS)
        self.reconcile_runs()
        self.reconcile_job_runs()
        self._reconcile_one_recording(recording_id)
        lines = []
        processing = {r["id"]: r for r in runs_store.list_runs(self._dir)}
        for run_id, record in processing.items():
            if record.get("status") in ACTIVE_STATUSES and (
                recording_id in (record.get("recording_ids") or [])
                or recording_id in (record.get("per_recording") or {})
            ):
                lines.append(f"  processing run {run_id!r} ({record.get('module_id')})")
        data = recording_store.read_recording(
            experiment_store.recording_path(self._dir, recording_id)
        )
        for module in PROCESSING_MODULES.values():
            if getattr(module, "batch", False):
                continue
            for entry in recording_store.run_entries(data, module.runs_key):
                if entry.get("status") in ACTIVE_STATUSES:
                    line = f"  {module.module_id} run {entry.get('id')!r} on this recording"
                    if line not in lines:
                        lines.append(line)
        analysis = {}
        for ref in self.analysis_runs:
            analysis[ref.id] = ref
            if ref.status in ACTIVE_STATUSES and recording_id in ref.recording_ids:
                lines.append(f"  analysis run {ref.id!r} ({ref.module_id})")
        for record in self.distill_runs:  # reconciled by the property
            sources = (record.get("config") or {}).get("source_recording_ids") or []
            if record.get("status") in ACTIVE_STATUSES and recording_id in sources:
                lines.append(f"  distill run {record.get('id')!r}")

        def reads(kind: str, subject_id: str) -> bool:
            if kind == "recording":
                return subject_id == recording_id
            if kind == "run" and subject_id in processing:
                return recording_id in (
                    processing[subject_id].get("recording_ids") or []
                )
            if kind == "analysis_run" and subject_id in analysis:
                return recording_id in analysis[subject_id].recording_ids
            return False

        for ref in self.export_runs:
            if ref.status in ACTIVE_STATUSES and reads(
                ref.subject_kind, ref.subject_id
            ):
                lines.append(f"  export run {ref.id!r}")
        for ref in self.datasets:
            if ref.status not in ACTIVE_STATUSES:
                continue
            ddir = datasets_store.dataset_dir(self._dir, ref.id)
            with contextlib.suppress(Exception):
                source = datasets_store.read_dataset_yaml(ddir).get("source") or {}
                if reads("run", source.get("run_id", "")):
                    lines.append(f"  dataset run {ref.id!r}")
        return lines

    def delete(self) -> None:
        """Delete the whole experiment directory — every recording, run, model, and
        dataset it owns. Nothing outside an experiment depends on it, so no run record
        blocks this (the cohesive delete strategy, gui_design §1.1). The
        ``Experiment`` instance is dead afterwards.

        **Refused while this computer's queue holds an unfinished entry of the
        experiment** (§6 *What waits is protected from deletion*): that work would start
        on a folder that is gone. Cancel it, or remove it from the queue, first.

        Never while another computer holds it (§6, rule 4): like an import that replaces
        an experiment, this deletes the folder rather than writing in it, so it asks the
        lock itself, whether or not this object was opened.

        Raises:
            FileNotFoundError: If the experiment directory no longer exists.
            ExperimentInUseError: Another computer holds the experiment
                (``ExperimentLeftOpenError`` when it left it open); nothing is deleted.
            ValueError: Queued work belongs to the experiment; nothing is deleted.
        """
        if not self._dir.is_dir():
            raise FileNotFoundError(f"experiment not found: {self._dir}")
        _refuse_while_work_is_queued(self._dir)
        experiment_lock.refuse_if_held_elsewhere(self._dir)
        shutil.rmtree(self._dir)
        # The lock folder went with it. A hold this process had is let go (nothing to
        # write), or the next experiment made at this path would wait for that lock.yaml
        # to come back (`UNREADABLE_WAIT_S`), as after an import that replaces one.
        experiment_lock.release(self._dir)

    # --- Processing runs over a recording selection (§15) --------------------- #
    def run_processing(
        self,
        module_id: str,
        recording_ids: list[str],
        config: dict,
        progress: Callable[[str, float, str], None] | None = None,
    ) -> "AttachedRun":
        """Run a processing module over a selection of recordings.

        Validates every selected recording up front (Tenet 10), writes the run record
        ``pending``, and adds the run to this computer's job queue (§6 *Adding work*):
        one piece for each recording. It starts nothing. The queue's scheduler starts
        the run's **detached coordinator** (``executor/coordinator.py``) when it gives
        the first recording its GPUs or its slot, and the coordinator starts each
        recording's worker as the queue gives it one. Returns an :class:`AttachedRun`
        polling the run's progress — so the run survives the app closing and any process
        can reattach (§15). Per-recording outputs land in each recording (Tenet 5).

        ``progress`` takes the standard ``(stage, fraction, detail)`` callback and names
        each recording as the up-front checks reach it: over a large selection they read
        every recording's outputs, which is minutes, not a moment. Its last stage is
        ``Adding to the queue``.

        Raises:
            ValueError: For an unknown ``module_id``, an empty selection, or any
                recording that fails the module's pre-run validation.
            CodeChangedError: Detail's code changed since this process started;
                restart Detail to start new runs.
            CodeCopyError: The run's copy of Detail's code could not be made.
            QueueRefusedError: The queue on this computer refused the run (an older
                Detail's scheduler is still finishing its work). Nothing is left of
                this launch.
            QueueNotAnsweringError: The run was added and the queue has not answered
                yet. It starts once the queue answers: do not add it again.
        """
        experiment_lock.require_experiment_lock(self.dir)
        codefiles.require_unchanged()  # before any check: cheap, and nothing is written
        import_runner_modules(_PIPELINE_RUNNERS)
        module = PROCESSING_MODULES.get(module_id)
        if module is None:
            raise ValueError(
                f"unknown module_id {module_id!r}; "
                f"available: {sorted(PROCESSING_MODULES)}"
            )
        # The same recording named twice (a name and its id, say) would run twice: the second
        # run's id replaces the first in `per_recording`, leaving an output no run indexes and
        # a batch marked failed though both runs completed (issue #28, finding 7). Here, not in
        # a surface, so the CLI, the GUI and a script all get it. Order is kept.
        recording_ids = list(dict.fromkeys(recording_ids))
        if not recording_ids:
            raise ValueError("recording_ids must be non-empty")
        # Each recording's checked config, kept for `require_features` below: a default
        # a recording's check fills in (its compute, say) is only in what that check
        # returned, never in the shared config the record stores.
        checked: list[dict] = []
        if module.batch:
            # A batch module validates the whole subset once and its cross-recording step
            # needs the normalized config in the record (there is no per-recording
            # re-validation by the coordinator).
            config = module.validate_batch(self._dir, recording_ids, dict(config))
            upstream = _UpstreamRuns(self._dir, module, {})
        else:
            upstream = _UpstreamRuns(self._dir, module, config)
            # Values that must agree across the selection (embedding's shared canvas)
            # are resolved once, here, and enrich the stored config — a per-recording
            # validate cannot see the other recordings (§6.5).
            shared = _RecordingSteps(
                self._dir, progress, "Resolving shared settings", len(recording_ids)
            )
            config = module.resolve_shared_config(
                self._dir,
                recording_ids,
                dict(config),
                on_recording=shared,
                upstream_runs=upstream.of,
            )
            shared.finish()
            checks = _RecordingSteps(
                self._dir, progress, "Validating", len(recording_ids)
            )
            for sid in recording_ids:
                checks(sid)
                sdir = experiment_store.recording_path(self._dir, sid)
                sdata = recording_store.read_recording(sdir)
                # The check is made on the run this recording will read (§6.5). The
                # stored config keeps the spec, which a later run may be started from;
                # what it meant for each recording is kept beside it.
                checked.append(
                    module.validate(sdir, sdata, upstream.config_of(sid, config))
                )
            checks.finish()
        config = _with_model_defaults(module, config)
        # What the queue needs of each recording, read off its checked config with the
        # check and before the copy, so a refusal here writes nothing.
        pieces, inputs, allowed = self._step_plan(
            module, recording_ids, config, checked
        )
        # The copy is taken once the launch has passed its checks, and before its first
        # write in the experiment: a refused launch makes none (§6 *A run keeps its
        # code*).
        with code_copies.for_launch(progress) as code:
            # The record's config, and what each recording's job will hold.
            experiment_store.require_features(self._dir, config, *checked)
            if progress is not None:
                progress("Adding to the queue", 0.0, "")
            # Allocate and reserve under one lock: `next_run_id` is max+1 over a directory scan,
            # so two launches racing between the scan and the write both take the same id and the
            # loser's atomic replace fails on a tmp file the winner already consumed.
            # `pending`: the run waits in the queue, and nothing of it has started.
            with runs_store.runs_lock(self._dir):
                run_id = runs_store.next_run_id(self._dir)
                runs_store.write_run(
                    self._dir,
                    run_id,
                    {
                        "id": run_id,
                        "module_id": module_id,
                        "recording_ids": recording_ids,
                        "config": _jsonable(config),
                        **upstream.record(),
                        "per_recording": {},
                        "status": JobStatus.PENDING.value,
                        "created_at": utc_timestamp(),
                    },
                )
            run_dir = runs_store.run_dir(self._dir, run_id)
            # When nothing was added, the record this launch created goes, with the
            # libraries reference beside it.
            with _undone_unless_added(lambda: runs_store.delete_run(self._dir, run_id)):
                entry = queue_store.entry_for_run(
                    self._dir,
                    "run",
                    [
                        queue_store.StepSpec(
                            kind="processing",
                            module_id=module_id,
                            run_id=run_id,
                            run_dir=run_dir.relative_to(self._dir).as_posix(),
                            allowed_gpus=allowed,
                            pieces=pieces,
                            inputs=inputs,
                        )
                    ],
                    label=module_id,
                    launch=_launch_of(code),
                    added_from=local.added_from(),
                )
                local.add_run(run_dir, entry, code=code)
        return self.attach_run(run_id)

    def _step_plan(
        self, module, recording_ids: list[str], config: dict, checked: list[dict]
    ) -> tuple[tuple, tuple, str | list]:
        """What the queue needs of a processing run's step, read off its checked
        configs: its pieces, as ``(key, recording_id, gpus_wanted)``; the existing runs
        it reads; and the GPUs it may use.

        One piece for each recording, with what the module's ``gpus_wanted`` answers for
        that recording's checked config. A batch module is one piece, ``all``. The GPUs
        are those of the run's compute (``gpus.allowed_gpus``).

        Raises:
            ValueError: the run's compute names a GPU that this process's
                ``CUDA_VISIBLE_DEVICES`` hides.
        """
        if module.batch:
            # Checked once, over the whole subset; the checked config is the record's.
            batch = checked[0] if checked else config
            pieces = [("all", None, module.gpus_wanted(self._dir, {}, batch))]
            reads = _processing_inputs(module, None, batch)
            compute = batch.get("compute")
        else:
            pieces, reads = [], []
            for sid, each in zip(recording_ids, checked, strict=True):
                sdir = experiment_store.recording_path(self._dir, sid)
                sdata = recording_store.read_recording(sdir)
                pieces.append((sid, sid, module.gpus_wanted(sdir, sdata, each)))
                reads.extend(_processing_inputs(module, sid, each))
            compute = checked[0].get("compute") if checked else None
        if isinstance(compute, dict):
            compute = ComputeTarget.from_dict(compute)
        return tuple(pieces), tuple(_unique(reads)), gpus.allowed_gpus(compute)

    def retry_run(
        self,
        run_id: str,
        progress: Callable[[str, float, str], None] | None = None,
    ) -> "AttachedRun":
        """Re-run a terminal processing run's incomplete recordings, into the same record.

        Gap-fills rather than minting a new run: each recording already owns its own stage
        run id in ``per_recording``, so the record is a map with holes in it. The run is
        added to the job queue again (§6 *Adding work*): a new entry whose pieces are the
        recordings that are not ``complete``. Its coordinator seeds the earlier results
        and runs only those, and the run rolls up to ``complete`` once every recording is
        (§15). Retried recordings get a *fresh* stage run id, so nothing appends into a
        half-written zarr — a recording is re-run whole, not resumed mid-way (§7 resume is
        not built).

        Covers ``failed`` and ``cancelled`` runs alike: the set is every recording that
        isn't complete, including ones the coordinator never launched.

        ``progress`` takes the ``(stage, fraction, detail)`` callback and names each
        recording as it is re-validated, as :meth:`run_processing` does.

        Returns:
            An :class:`AttachedRun` streaming the run, which waits in the queue.

        Raises:
            FileNotFoundError: If the run record does not exist.
            ValueError: If the run is still running, its module is unknown, every recording
                is already complete, or any incomplete recording no longer validates.
            CodeChangedError: Detail's code changed since this process started;
                restart Detail to start new runs.
            CodeCopyError: The run's copy of Detail's code could not be made.
            QueueRefusedError: The queue on this computer refused the run (an older
                Detail's scheduler is still finishing its work, or another process has
                just queued the same run). Nothing is left of this launch.
            QueueNotAnsweringError: The run was added and the queue has not answered
                yet. It starts once the queue answers: do not add it again.
        """
        experiment_lock.require_experiment_lock(self.dir)
        codefiles.require_unchanged()  # before any check: cheap, and nothing is written
        import_runner_modules(_PIPELINE_RUNNERS)
        self._refuse_while_being_removed("processing", run_id)
        record = runs_store.read_run(self._dir, run_id)
        # A SIGKILLed coordinator leaves the record "running" forever and no CLI path
        # calls reconcile, so gating on a terminal status would reject a run that is
        # genuinely retryable. Reconcile mutates + persists in place.
        self._reconcile_run(record)
        if record.get("status") in ACTIVE_STATUSES:
            raise ValueError(
                f"processing run {run_id!r} is still running — cancel it before retrying"
            )
        module_id = record.get("module_id")
        module = PROCESSING_MODULES.get(module_id)
        if module is None:
            raise ValueError(
                f"unknown module_id {module_id!r} for run {run_id!r}; "
                f"available: {sorted(PROCESSING_MODULES)}"
            )
        per_recording = dict(record.get("per_recording") or {})
        pending = [
            sid
            for sid in record.get("recording_ids") or []
            if per_recording.get(sid, {}).get("status") != JobStatus.COMPLETE.value
        ]
        if not pending:
            raise ValueError(
                f"processing run {run_id!r}: every recording is complete — nothing to retry"
            )
        # The record stores _jsonable(config); restore the typed values before validating,
        # whose checks read compute.backend / prompt.targets as objects (cf. __init__).
        config = _typed_config(record.get("config") or {})
        # The runs this run was launched with. One made before its record kept them has
        # none, and this click chooses them.
        earlier_upstream = record.get("upstream_runs")
        upstream = _UpstreamRuns(self._dir, module, config, earlier_upstream)
        errors, checked = self._validate_retry_recordings(
            module, pending, config, upstream, progress
        )
        if errors:
            detail = "; ".join(f"{sid}: {err}" for sid, err in errors.items())
            raise ValueError(f"cannot retry run {run_id!r} — {detail}")
        # All that this retry replaces in the record, so that a refused `add`, or removing
        # the entry from the queue, can put it back.
        before = {
            "status": record.get("status"),
            "error": record.get("error"),
            "per_recording": {
                sid: dict(per_recording[sid]) for sid in pending if sid in per_recording
            },
            "upstream_runs": earlier_upstream,
        }
        for sid in pending:
            per_recording[sid] = {"run_id": None, "status": JobStatus.PENDING.value}
        record["per_recording"] = per_recording
        record["status"] = JobStatus.PENDING.value
        record.pop("error", None)
        record.update(upstream.record())
        pieces, inputs, allowed = self._step_plan(module, pending, config, checked)
        # The copy is taken once the launch has passed its checks, and before its first
        # write in the experiment: a refused launch makes none (§6 *A run keeps its
        # code*).
        with code_copies.for_launch(progress) as code:
            # The record as it is stored, and what each pending recording's job will
            # hold: a default its check fills in is only in what that check returned.
            experiment_store.require_features(self._dir, record, *checked)
            _refuse_if_queued_meanwhile(
                runs_store.read_run(self._dir, run_id).get("status"), module_id
            )
            if progress is not None:
                progress("Adding to the queue", 0.0, "")
            run_dir = runs_store.run_dir(self._dir, run_id)
            before["libraries"] = run_facts.read_libraries(
                run_dir / run_facts.LIBRARIES_FILENAME
            )
            # It waits with no process: not with the pid of its earlier attempt.
            runs_store.clear_coordinator_pid(self._dir, run_id)
            undo = functools.partial(self._put_run_back, run_id, before)
            with _undone_unless_added(undo):
                runs_store.write_run(self._dir, run_id, record)
                # A cancelled run's sentinel outlives its coordinator; leave it and the fresh one
                # stops on its first recording and re-records cancelled (cf. resume_training).
                runs_store.clear_cancel(self._dir, run_id)
                # Seed the aggregate bar so a client reattaching before the coordinator's first
                # emit sees the real standing, not the finished run's stale recordings_done.
                runs_store.write_progress(
                    self._dir,
                    run_id,
                    processing_progress_to_dict(
                        ProcessingProgress(
                            len(record["recording_ids"]) - len(pending),
                            len(record["recording_ids"]),
                            pending[0],
                            None,
                            0.0,
                            len(record["recording_ids"]) - len(pending),
                        )
                    ),
                )
                entry = queue_store.entry_for_run(
                    self._dir,
                    "run",
                    [
                        queue_store.StepSpec(
                            kind="processing",
                            module_id=module_id,
                            run_id=run_id,
                            run_dir=run_dir.relative_to(self._dir).as_posix(),
                            allowed_gpus=allowed,
                            pieces=pieces,
                            inputs=inputs,
                        )
                    ],
                    label=module_id,
                    launch=_launch_of(code),
                    added_from=local.added_from(),
                    record_before=before,
                )
                local.add_run(run_dir, entry, code=code)
        return self.attach_run(run_id)

    def _put_run_back(self, run_id: str, before: Mapping) -> None:
        """Put a processing run's record back as it was before a retry queued the run
        again, and, last, its libraries reference. From what the retry kept of it (an
        entry's ``record_before``), which is all that a retry changes: the run's status
        and error, each reset recording's entry and the runs its recordings read. For a
        retry that added nothing, and for one whose entry is removed from the queue
        before anything of it started (``Queue.remove``).

        Asked again after it stopped between two writes, it finishes the rest. A record
        that is neither ``pending`` nor as it was is a newer one, and nothing is
        touched (:func:`_put_back`)."""
        record = runs_store.read_run(self._dir, run_id)
        per_recording = dict(record.get("per_recording") or {})
        earlier = before.get("per_recording") or {}
        for sid, entry in list(per_recording.items()):
            if sid in earlier:
                per_recording[sid] = dict(earlier[sid])
            elif entry.get("run_id") is None and (
                entry.get("status") == JobStatus.PENDING.value
            ):
                del per_recording[sid]  # the retry gave it an entry; it had none
        restored = _as_it_was(record, before)
        restored["per_recording"] = per_recording
        _put_back(
            record,
            restored,
            lambda: runs_store.write_run(self._dir, run_id, restored),
            runs_store.run_dir(self._dir, run_id),
            before,
        )

    def _validate_retry_recordings(
        self,
        module,
        recording_ids: list[str],
        config: dict,
        upstream: _UpstreamRuns,
        progress: Callable[[str, float, str], None] | None = None,
    ) -> tuple[dict[str, str], list[dict]]:
        """``{recording_id: reason}`` for every recording that no longer validates, and
        the checked config of every one that does (for a batch module, of the subset).

        Collects instead of raising on the first: a retry names *every* broken recording so
        the user fixes them in one pass. Broad except is the aggregation boundary — every
        reason is re-raised by the caller, nothing is swallowed.

        The checked configs are what ``retry_run`` passes to ``require_features``: a
        default a check fills in is only in what the check returned.
        """
        errors: dict[str, str] = {}
        checked: list[dict] = []
        if module.batch:
            # A batch run has no per-recording validate; re-validate the whole subset once.
            try:
                checked.append(
                    module.validate_batch(self._dir, recording_ids, dict(config))
                )
            except Exception as exc:  # noqa: BLE001 — aggregation boundary
                errors[recording_ids[0]] = f"{type(exc).__name__}: {exc}"
            return errors, checked
        checks = _RecordingSteps(self._dir, progress, "Validating", len(recording_ids))
        for sid in recording_ids:
            checks(sid)
            sdir = experiment_store.recording_path(self._dir, sid)
            try:
                sdata = recording_store.read_recording(sdir)
                checked.append(
                    module.validate(sdir, sdata, upstream.config_of(sid, config))
                )
            # Aggregation boundary; see docstring.
            except Exception as exc:  # noqa: BLE001
                errors[sid] = f"{type(exc).__name__}: {exc}"
        checks.finish()
        return errors, checked

    def attach_run(self, run_id: str) -> "AttachedRun":
        """Reattach to a processing run by id — a live one streams its coordinator's
        progress, a terminal one returns at once. Works after an app restart because
        the coordinator + workers are detached and progress is on disk (§15)."""
        return AttachedRun(self, run_id)

    def attach_active_run(self, run_id: str) -> "AttachedRun | None":
        """An :class:`AttachedRun` when the run is still active (for a live reattach
        after reopen), else ``None`` — so the GUI shows a progress bar for a run that
        is still going and a static record for a finished one."""
        with contextlib.suppress(FileNotFoundError):
            if runs_store.read_run(self._dir, run_id).get("status") in ACTIVE_STATUSES:
                return self.attach_run(run_id)
        return None

    # --- Distill runs (label → train, one durable run — §12) ------------------ #
    def _sampling_recordings(self, source_recording_ids: list[str] | None) -> list[str]:
        """The recordings a labeling sample draws from: the ones named, or every one with video.

        "None given" means *all of them that have something to sample*. It meant every
        recording, so one metadata-only recording — which Add recordings allows — refused the
        whole job naming itself, and the GUI's "none = all" could not be used at all (#35).
        Recordings that were *named* are taken as named, so a named one with no video is still
        refused, by name, by the check that follows.
        """
        if source_recording_ids:
            # Order-keeping de-duplication, as `run_processing` does (issue #28, finding 7).
            return list(dict.fromkeys(source_recording_ids))
        with read_cache.pinned():
            recordings = self.recordings
            return [r.id for r in recordings if r.video_parts]

    def distill(
        self,
        name: str,
        classes: list[LabelingClass],
        n_frames: int,
        *,
        source_recording_ids: list[str] | None = None,
        sampling: str = "stratified",
        logit_threshold: float = 0.5,
        min_contour_area: int = 100,
        val_split: float = 0.15,
        background_share: float = LabelingConfig.model_fields[
            "background_share"
        ].default,
        negative_prompt: str | None = None,
        label_model_id: str = "sam3",
        label_model_variant: str | None = None,
        label_compute: ComputeTarget | None = None,
        base_model: str = "yolo11s-seg.pt",
        trainer_id: str = "ultralytics_yolo",
        hyperparams: dict | None = None,
        train_compute: ComputeTarget | None = None,
    ) -> "AttachedDistillRun":
        """Distill a fast detector in one durable run (§12): label a frame sample with a
        prompt-capable model, then train a closed-set YOLO on those labels.
        ``negative_prompt`` names something in the video that is not the subject (a tether's
        cable): it is labelled as a class of its own so the student learns it apart, and the
        trained model never reports it (§12 *Negative prompt*).

        Validates the union of the labeling and training pre-flight up front (Tenet 10),
        writes the run record ``pending`` and adds the run to this computer's job queue
        (§6 *Adding work*), its two stages as the pieces ``label`` and ``train``. It
        starts nothing: the queue's scheduler starts the **detached distill
        coordinator**, which runs each stage when the queue gives it its GPU and
        publishes folded progress. Returns an :class:`AttachedDistillRun` — the run
        survives the app closing and any process can reattach. The trained model lands in
        ``models/<id>/`` (usable in this experiment at once); promote it with
        :meth:`promote_model` for cross-experiment reuse.

        Raises:
            ValueError: no classes, class ids not 0 to n-1, a repeated class name or
                prompt (``check_classes``), a non-prompt-capable label model, a recording
                without video, ``n_frames`` above the frames available, the label model not
                ready, an unknown/unready trainer, an unsupported train backend, or invalid
                hyperparameters; a ``negative_prompt`` that is also one of the classes; or
                a labeling and a training compute that name different GPUs.
            CodeChangedError: Detail's code changed since this process started;
                restart Detail to start new runs.
            CodeCopyError: The run's copy of Detail's code could not be made.
            QueueRefusedError: The queue on this computer refused the run (an older
                Detail's scheduler is still finishing its work). Nothing is left of
                this launch.
            QueueNotAnsweringError: The run was added and the queue has not answered
                yet. It starts once the queue answers: do not add it again.
        """
        experiment_lock.require_experiment_lock(self.dir)
        codefiles.require_unchanged()  # before any check: cheap, and nothing is written
        import_runner_modules(_PIPELINE_RUNNERS)
        recording_ids = self._sampling_recordings(source_recording_ids)
        check_classes(classes)
        # The label stage adds the negative class itself (label_dataset); the clash is refused
        # here too, so a bad combination fails before the run exists (Tenet 10).
        with_negative_prompt(classes, negative_prompt)
        capable = api_models.prompt_capable_models()
        if label_model_id not in capable:
            raise ValueError(
                f"model {label_model_id!r} cannot label — labeling needs a prompt-capable "
                f"model; choose one of {capable}"
            )
        lab_cfg = LabelingConfig.model_validate(
            {
                "model_id": label_model_id,
                "model_variant": label_model_variant,
                "n_frames": n_frames,
                "sampling": sampling,
                "logit_threshold": logit_threshold,
                "min_contour_area": min_contour_area,
                "val_split": val_split,
                "background_share": background_share,
                "negative_prompt": negative_prompt,
            }
        )
        trainer_cls = TRAINERS.get(trainer_id)
        if trainer_cls is None:
            raise ValueError(
                f"unknown trainer_id {trainer_id!r}; available: {sorted(TRAINERS)}"
            )
        trainer = trainer_cls()
        if not trainer.is_ready():
            raise ValueError(
                f"trainer {trainer_id!r} is not ready (install its backend)"
            )
        train_compute = resolve_compute(
            train_compute, trainer.supported_backends, what=f"trainer {trainer_id!r}"
        )
        hyperparams = trainer.validate_hyperparams(hyperparams or {})
        # Enforce the run-level composition + a non-empty name before the recording sweep.
        DistillConfig.model_validate(
            {
                "name": name,
                "base_model": base_model,
                "trainer_id": trainer_id,
                "labeling": lab_cfg.model_dump(),
                "training": hyperparams,
            }
        )
        if not recording_ids:
            raise ValueError("labeling needs at least one source recording with video")
        available = 0
        for sid in recording_ids:
            recording = self.get_recording(sid)  # raises if the recording is unknown
            data = recording_store.read_recording(recording.dir)
            files = data.get("video", {}).get("files", [])
            if not files:
                raise ValueError(
                    f"recording {recording.name!r} has no video to sample; choose "
                    "recordings that have video, or leave the choice empty to use all of them"
                )
            available += sum(
                len(recording_store.load_active_timestamps(recording.dir, data, i))
                for i in range(len(files))
            )
        if lab_cfg.n_frames > available:
            raise ValueError(
                f"n_frames={lab_cfg.n_frames} exceeds the {available} frames available "
                "across the selected recordings"
            )
        access = self.check_model_access(lab_cfg.model_id)
        if not access.ready:
            raise ValueError(f"{lab_cfg.model_id} is not ready — {access.message}")
        label_compute = resolve_compute(
            label_compute,
            api_models.supported_backends(lab_cfg.model_id),
            what=f"model {lab_cfg.model_id!r}",
        )
        allowed = distill_allowed_gpus(label_compute, train_compute)
        # The copy is taken once the launch has passed its checks, and before its first
        # write in the experiment: a refused launch makes none (§6 *A run keeps its
        # code*).
        with code_copies.for_launch() as code:
            experiment_store.require_features(
                self._dir,
                lab_cfg.model_dump(),
                hyperparams,
                label_compute,
                train_compute,
            )
            run_id = distill_store.next_distill_id(self._dir)
            config = {
                "name": name,
                "base_model": base_model,
                "trainer_id": trainer_id,
                "classes": [c.to_dict() for c in classes],
                "source_recording_ids": recording_ids,
                "labeling": lab_cfg.model_dump(),
                "training": hyperparams,
                "label_compute": label_compute.to_dict(),
                "train_compute": train_compute.to_dict(),
            }
            # `pending`: the run waits in the queue, and nothing of it has started.
            record = {
                "id": run_id,
                "name": name,
                "status": JobStatus.PENDING.value,
                "created_at": utc_timestamp(),
                "config": config,
                "stages": {
                    "label": {"status": "pending", "dataset_id": None},
                    "train": {"status": "pending", "model_id": None},
                },
                "resume": False,
            }
            distill_store.write_run(self._dir, run_id, record)
            self._add_distill(
                run_id,
                distill_pieces(record, label_compute, train_compute),
                allowed,
                inputs=_reads_recordings(recording_ids),
                code=code,
                undo=lambda: distill_store.delete_run(self._dir, run_id),
            )
        return self.attach_distill_run(run_id)

    def _add_distill(
        self,
        run_id: str,
        pieces: tuple,
        allowed: str | list,
        *,
        code: "CodeCopy",
        undo: Callable[[], None],
        inputs: Sequence[dict] = (),
        record_before: Mapping | None = None,
    ) -> None:
        """Add a distill run, whose record is written, to the job queue: an entry of
        kind ``distill`` with one step, its stages as the step's pieces. Starts nothing.

        Raises:
            QueueNotAnsweringError: the run was added, and no scheduler has answered.
            QueueRefusedError: the queue refused the run. ``undo`` has run first: it
                takes back what the launch wrote in the experiment.
            Exception: whatever else stopped the add before its request was written,
                as it was raised. ``undo`` has run first.
        """
        run_dir = distill_store.run_dir(self._dir, run_id)
        with _undone_unless_added(undo):
            # Asked by every function that adds to the queue; the launch already has it.
            experiment_lock.require_experiment_lock(self.dir)
            entry = queue_store.entry_for_run(
                self._dir,
                "distill",
                [
                    queue_store.StepSpec(
                        kind="distill",
                        module_id="distill",
                        run_id=run_id,
                        run_dir=run_dir.relative_to(self._dir).as_posix(),
                        allowed_gpus=allowed,
                        pieces=pieces,
                        inputs=tuple(inputs),
                    )
                ],
                label="distill",
                launch=_launch_of(code),
                added_from=local.added_from(),
                record_before=record_before,
            )
            local.add_run(run_dir, entry, code=code)

    def resume_distill(self, run_id: str) -> "AttachedDistillRun":
        """Resume a terminal (failed / cancelled) distill run into the same record: reuse a
        complete labeled dataset and continue a killed or crashed training from its
        checkpoint (or train a new model when it left none). The run is added to the job
        queue again (§6 *Adding work*): a new entry whose pieces are the stages that
        still have to run.

        Raises:
            FileNotFoundError: If the run record does not exist.
            ValueError: If the run is still running or already complete.
            CodeChangedError: Detail's code changed since this process started;
                restart Detail to start new runs.
            CodeCopyError: The run's copy of Detail's code could not be made.
            QueueRefusedError: The queue on this computer refused the run (an older
                Detail's scheduler is still finishing its work, or another process has
                just queued the same run). Nothing is left of this launch.
            QueueNotAnsweringError: The run was added and the queue has not answered
                yet. It starts once the queue answers: do not add it again.
        """
        experiment_lock.require_experiment_lock(self.dir)
        codefiles.require_unchanged()  # before any check: cheap, and nothing is written
        import_runner_modules(_PIPELINE_RUNNERS)
        self._refuse_while_being_removed("distill", run_id)
        record = distill_store.read_run(self._dir, run_id)
        # A SIGKILLed coordinator reads "running" forever; reconcile mutates + persists.
        self._reconcile_distill_run(record)
        if record.get("status") in ACTIVE_STATUSES:
            raise ValueError(
                f"distill run {run_id!r} is still running — cancel it before resuming"
            )
        stages = record.get("stages") or {}
        final = stages.get(distill_final_stage(record)) or {}
        if final.get("status") == JobStatus.COMPLETE.value:
            raise ValueError(
                f"distill run {run_id!r} is already complete — nothing to resume"
            )
        # All that this resume replaces in the record, so that a refused `add`, or removing
        # the entry from the queue, can put it back.
        before = {
            "status": record.get("status"),
            "error": record.get("error"),
            "resume": record.get("resume"),
            # Not changed by the resume: what tells this record from that of a run that
            # went on since.
            "stages": copy.deepcopy(stages),
        }
        record["status"] = JobStatus.PENDING.value
        record["resume"] = True
        record.pop("error", None)
        config = record.get("config") or {}
        if record.get("kind") == "keypoints":
            from detail.api import keypoint_distill

            teacher = config.get("teacher") or {}
            label_compute = _stored_compute(teacher.get("compute"))
            inputs = keypoint_distill.teacher_inputs(teacher)
        else:
            label_compute = _stored_compute(config.get("label_compute"))
            inputs = _reads_recordings(config.get("source_recording_ids") or [])
        train_compute = _stored_compute(config.get("train_compute"))
        # Only the stages still to run say which GPUs the step may use. A labeling that
        # is complete is not run again, whatever GPU it named: a run made before the
        # queue could label on one GPU and train on another, and is resumed on the
        # training's alone.
        to_run = _distill_stages_to_run(record)
        allowed = distill_allowed_gpus(
            label_compute if "label" in to_run else None,
            train_compute if "train" in to_run else None,
        )
        pieces = distill_pieces(record, label_compute, train_compute)
        # The copy is taken once the launch has passed its checks, and before its first
        # write in the experiment: a refused launch makes none (§6 *A run keeps its
        # code*).
        with code_copies.for_launch() as code:
            experiment_store.require_features(self._dir, record)
            _refuse_if_queued_meanwhile(
                distill_store.read_run(self._dir, run_id).get("status"), "distill"
            )
            before["libraries"] = run_facts.read_libraries(
                distill_store.run_dir(self._dir, run_id) / run_facts.LIBRARIES_FILENAME
            )
            # It waits with no process: not with the pid of its earlier attempt.
            distill_store.clear_coordinator_pid(self._dir, run_id)
            undo = functools.partial(self._put_distill_back, run_id, before)
            with _undone_unless_added(undo):
                distill_store.write_run(self._dir, run_id, record)
                # A cancelled run's sentinel outlives its coordinator; clear it so the
                # fresh one doesn't stop on its first stage (cf. retry_run /
                # resume_training).
                distill_store.clear_cancel(self._dir, run_id)
            self._add_distill(
                run_id,
                pieces,
                allowed,
                code=code,
                undo=undo,
                inputs=inputs,
                record_before=before,
            )
        return self.attach_distill_run(run_id)

    def _put_distill_back(self, run_id: str, before: Mapping) -> None:
        """Put a distill run's record back as it was before a resume queued the run
        again, from what the resume kept of it (an entry's ``record_before``): as
        :meth:`_put_run_back` does for a retry."""
        record = distill_store.read_run(self._dir, run_id)
        restored = _as_it_was(record, before)
        _put_back(
            record,
            restored,
            lambda: distill_store.write_run(self._dir, run_id, restored),
            distill_store.run_dir(self._dir, run_id),
            before,
        )

    def cancel_distill(self, run_id: str) -> None:
        """Stop an active distill run: kill the coordinator, cancel the live stage worker,
        and record the run's real status (``complete`` if training actually finished,
        else ``cancelled``). No-op once terminal. Raises FileNotFoundError if absent.

        **The queue is told first** (§6 *Every cancel tells the queue first*), so a
        distill run cancelled while it waits is never started. A stage a restart cut off
        ends ``cancelled`` with ``cut off by a restart, then cancelled``."""
        record = distill_store.read_run(self._dir, run_id)
        if record.get("status") not in ACTIVE_STATUSES:
            return
        cut_off = queue_store.cut_off_pieces(
            self._tell_queue_of_cancel("distill", run_id, distill_store.request_cancel)
        )
        # Each process of the run is stopped, whatever happened to the one before it.
        failed: list[Exception] = []
        try:
            kill_coordinator(
                distill_store.run_dir(self._dir, run_id),
                distill_store.read_coordinator_pid(self._dir, run_id),
            )
        except StillRunningError as error:
            failed.append(error)
        # Read again now that its other writer is gone (cf. `cancel_run`).
        record = distill_store.read_run(self._dir, run_id)
        stages = dict(record.get("stages") or {})
        for name in distill_stage_names(record):
            stage = dict(stages.get(name) or {})
            if stage.get("status") in ACTIVE_STATUSES:
                _, run_dir = self._distill_stage_status(name, stage)
                if run_dir is not None:
                    if name in cut_off:
                        mark_cut_off_cancelled(run_dir)
                    try:
                        cancel_run_dir(run_dir)
                    except (StillRunningError, StoredFormatError, OSError) as error:
                        failed.append(error)
                        continue
                    try:
                        stage["status"] = rundir.read_status(run_dir).value
                    except (FileNotFoundError, KeyError, ValueError):
                        stage["status"] = "cancelled"
                    if name in cut_off and stage["status"] == "cancelled":
                        stage["error"] = CUT_OFF_THEN_CANCELLED
                else:
                    stage["status"] = "cancelled"
                stages[name] = stage
        if failed:
            # The record stays active: something of the run may still run, and only an
            # active run can be cancelled again.
            raise failed[0]
        record["stages"] = stages
        final_status = (stages.get(distill_final_stage(record)) or {}).get("status")
        record["status"] = (
            "complete" if final_status == JobStatus.COMPLETE.value else "cancelled"
        )
        distill_store.write_run(self._dir, run_id, record)

    def delete_distill(self, run_id: str) -> None:
        """Delete a distill run's index record only (``distill/<id>/``). The produced
        dataset, trained model, and any promoted global model are independent artifacts
        with their own lifecycles and are left intact — delete them explicitly.

        Refused while the run is active (reconciled first, so a dead coordinator does not
        block): deleting the record under a live coordinator is the processing-run case of
        issue #28, finding 6 — the coordinator re-writes a record nothing lists any more.

        Raises:
            FileNotFoundError: If the run record does not exist.
            ValueError: If the run is still active.
        """
        record = self.distill_run_record(
            run_id
        )  # reconciled; FileNotFoundError if absent
        if record.get("status") in ACTIVE_STATUSES:
            self._refuse_while_queued("distill", run_id)
            raise ValueError(
                f"distill run {run_id!r} is still active — cancel it first"
            )
        distill_store.delete_run(self._dir, run_id)

    def attach_distill_run(self, run_id: str) -> "AttachedDistillRun":
        """Reattach to a distill run by id — a live one streams its coordinator's progress,
        a terminal one returns at once (§12)."""
        return AttachedDistillRun(self, run_id)

    def attach_active_distill_run(self, run_id: str) -> "AttachedDistillRun | None":
        """An :class:`AttachedDistillRun` when the run is still active, else ``None`` — so
        the GUI shows a live bar for a running distill and a static record for a done one.
        """
        with contextlib.suppress(FileNotFoundError):
            if (
                distill_store.read_run(self._dir, run_id).get("status")
                in ACTIVE_STATUSES
            ):
                return self.attach_distill_run(run_id)
        return None

    @property
    def distill_runs(self) -> list[dict]:
        """All distill-run records (§12), reconciled to their real on-disk status."""
        self.reconcile_distill_runs()
        return distill_store.list_runs(self._dir)

    def distill_run_record(self, run_id: str) -> dict:
        """The full ``distill.yaml`` for one run, reconciled (Tenet 2).

        Raises:
            FileNotFoundError: If the run record does not exist.
        """
        record = distill_store.read_run(self._dir, run_id)
        if self._reconcile_distill_run(record):
            record = distill_store.read_run(self._dir, run_id)
        return record

    def reconcile_distill_runs(self) -> None:
        """Fold each still-active distill run's real on-disk status back into its record on
        experiment open (§12) — the SIGKILL backstop, mirroring :meth:`reconcile_runs`.
        """
        import_runner_modules(_PIPELINE_RUNNERS)
        # `skipped=` makes a record this user may not read skip like a broken one, so the
        # experiment still opens (#152); the record has nothing here to settle.
        for record in distill_store.list_runs(self._dir, skipped=[]):
            self._reconcile_distill_run(record)

    def _distill_stage_status(
        self, name: str, stage: dict
    ) -> tuple[str | None, Path | None]:
        """The stage's on-disk ``job.json`` status + its run dir (``datasets/<id>/`` for
        label, ``models/<id>/`` for train), or ``(None, None)`` if it never produced one.
        The register stage runs inside the coordinator and has neither.
        """
        if name == "register":
            return None, None
        art_id = stage.get("dataset_id") if name == "label" else stage.get("model_id")
        if art_id is None:
            return None, None
        run_dir = (
            datasets_store.dataset_dir(self._dir, art_id)
            if name == "label"
            else models_store.model_dir(self._dir, art_id)
        )
        try:
            return rundir.read_status(run_dir).value, run_dir
        except (FileNotFoundError, KeyError, ValueError):
            return None, run_dir

    def _reconcile_distill_run(self, record: dict) -> bool:
        """Reconcile one distill record against on-disk evidence; returns True if changed.
        The **coordinator pid** is the liveness authority: alive → leave running; gone →
        adopt each stage's terminal ``job.json`` status, keep an individually-alive stage
        worker running, fail an active stage with no live worker, and roll up (complete only
        when training is).

        **The queue is asked first**, as :meth:`_reconcile_run` asks it: a listed distill
        run is left alone, and a ``pending`` one that no queue lists and that has no
        ``coordinator.pid`` is ``failed``, ``not in the queue``. The reason the queue
        kept when it could not start the run's coordinator is copied in place of that,
        or of the text for a coordinator that is gone, and without the wait, as
        :meth:`_reconcile_run` copies it."""
        if not experiment_lock.held_here(self.dir):
            return False  # another computer's, or only being read (§6)
        if record.get("status") not in ACTIVE_STATUSES:
            return False
        run_id = record["id"]
        if self._queue_lists("distill", run_id):
            return False  # the queue's to settle: waiting, running, paused or cut off
        run_dir = distill_store.run_dir(self._dir, run_id)
        pid = distill_store.read_coordinator_pid(self._dir, run_id)
        if pid is None:
            # No coordinator ever ran for it, and no queue lists it (as _reconcile_run).
            if record.get("status") != JobStatus.PENDING.value:
                # An earlier Detail's launch, between its record and its pid.
                return False
            reason = unstarted_reason(
                self._dir,
                "distill",
                run_id,
                run_dir,
                run_dir / distill_store.DISTILL_FILENAME,
            )
            if reason is None:
                return False
            # As in _reconcile_run: a cancel may be about to end it.
            cancelled = distill_store.cancel_requested(self._dir, run_id)
            ends = (JobStatus.CANCELLED if cancelled else JobStatus.FAILED).value
            stages = dict(record.get("stages") or {})
            for name, stage in stages.items():
                if (stage or {}).get("status") in ACTIVE_STATUSES:
                    stages[name] = {**stage, "status": ends}
            record["stages"] = stages
            record["status"] = ends
            if not cancelled:
                record["error"] = reason
            distill_store.write_run(self._dir, run_id, record)
            return True
        if coordinator_alive(run_dir, pid):
            return False  # the coordinator is driving it
        # Why the queue could not start a coordinator for it again (after a restart
        # cut the run off), when it kept that: said in place of "coordinator gone".
        kept = not_started_reason(self._dir, "distill", run_id, added_as(run_dir))
        stages = dict(record.get("stages") or {})
        changed = False
        alive = False
        for name in distill_stage_names(record):
            stage = dict(stages.get(name) or {})
            if stage.get("status") not in ACTIVE_STATUSES:
                stages[name] = stage
                continue
            status, run_dir = self._distill_stage_status(name, stage)
            if status is None or status in ACTIVE_STATUSES:
                if run_dir is not None and status is not None and worker_alive(run_dir):
                    alive = True  # a detached stage worker still finishing — leave it
                    stages[name] = stage
                    continue
                stage["status"] = JobStatus.FAILED.value
                stage.setdefault(
                    "error",
                    kept or "interrupted: coordinator gone (reconciled on open)",
                )
            else:
                stage["status"] = status
            changed = True
            stages[name] = stage
        record["stages"] = stages
        final = stages.get(distill_final_stage(record)) or {}
        if alive:
            new_status = "running"
        elif final.get("status") == JobStatus.COMPLETE.value:
            new_status = "complete"
        else:
            new_status = "failed"
            if kept is not None and not record.get("error"):
                # Also for a run with no stage left active to carry the reason: its
                # labeling had finished, and its training could not be started.
                record["error"] = kept
        if new_status != record.get("status"):
            record["status"] = new_status
            changed = True
        if changed:
            distill_store.write_run(self._dir, run_id, record)
        return changed

    def promote_model(self, model_id: str, name: str | None = None) -> str:
        """Promote a completed trained model into the machine-global catalog so it can be
        selected in *any* experiment (§12) — the on-demand step after a distill. The global
        model records its provenance (this experiment + the source dataset + base model +
        metrics), and its weights are copied so it stays self-contained. Returns the assigned
        global model id.

        Raises:
            FileNotFoundError: If the model (or its weights file) does not exist.
            ValueError: If the model is not complete or the derived global id collides.
        """
        import_runner_modules(
            _PIPELINE_RUNNERS
        )  # populate registries for id validation
        return distilled_store.register_distilled_model(
            self._dir,
            model_id,
            source_experiment_name=self.name,
            source_experiment_id=self._dir.name,
            name=name,
        )

    @property
    def processing_runs(self) -> list[dict]:
        """Experiment-level processing-run records — the runs index (§15)."""
        return runs_store.list_runs(self._dir)

    # --- Training datasets (§12) -------------------------------------------- #
    @property
    def datasets(self) -> list[DatasetRef]:
        """Training datasets in the experiment (scans ``datasets/``)."""
        refs = []
        for rec in dirscan.read_each(
            datasets_store.discover_datasets(self._dir),
            lambda d: datasets_store.read_dataset_yaml(
                datasets_store.dataset_dir(self._dir, d)
            ),
        ):
            refs.append(
                DatasetRef(
                    id=rec["id"],
                    name=rec.get("name", ""),
                    status=rec.get("status", "unknown"),
                    n_train=rec.get("n_train", 0),
                    n_val=rec.get("n_val", 0),
                    created_at=rec.get("created_at", ""),
                )
            )
        return refs

    def dataset_record(self, dataset_id: str) -> dict:
        """The full ``dataset.yaml`` for one dataset (for detail views — Tenet 2)."""
        return datasets_store.read_dataset_yaml(
            datasets_store.dataset_dir(self._dir, dataset_id)
        )

    def _queue_job(
        self,
        job,
        spec: QueueEntrySpec,
        *,
        code: "CodeCopy",
        undo: Callable[[], None],
    ) -> LocalExecutor:
        """Add a single job, whose record is written ``pending``, to the job queue
        (``LocalExecutor.submit``), and return the executor its handle follows it
        through. Starts nothing: the queue's scheduler starts the job's worker.

        Args:
            job: The job.
            spec: What the queue needs beyond the job and its copy of the code.
            code: The launch's copy of Detail's code.
            undo: Takes back what the launch wrote in the experiment: deletes a record
                the launch created, or puts back one it set to ``pending``.

        Raises:
            QueueNotAnsweringError: the job was added, and no scheduler has answered.
            QueueRefusedError: the queue refused the job; ``undo`` has run first.
            Exception: whatever else stopped the add before its request was written,
                as it was raised; ``undo`` has run first.
        """
        with _undone_unless_added(undo):
            # Asked by every function that adds to the queue; the launch already has it.
            experiment_lock.require_experiment_lock(self.dir)
            executor = LocalExecutor(
                self._dir, runner_modules=launch_runner_modules(_PIPELINE_RUNNERS)
            )
            executor.submit(job, code=code, entry=spec)
        return executor

    def generate_dataset(
        self,
        name: str,
        source_run_id: str,
        frame_selection: dict | None = None,
        val_split: float = DatasetExportConfig.model_fields["val_split"].default,
        min_contour_area: int = DatasetExportConfig.model_fields[
            "min_contour_area"
        ].default,
    ) -> DatasetRun:
        """Export a YOLO training dataset from a completed detection/tracking run
        (§12). No new inference — reuses the run's masks. The job is added to the job
        queue (§6 *Adding work*) and starts when the queue gives it a slot. Returns a run
        handle.

        The settings are checked against :class:`DatasetExportConfig` before anything is
        written, the same bounds the dialog's boxes read.

        Raises:
            FileNotFoundError: If the source run record is absent.
            ValueError: If the source run is not a complete detection/tracking run, or a
                setting is outside its range or ``frame_selection`` is neither
                ``{"mode": "all"}`` nor ``{"mode": "every_n", "n": N}``.
            CodeChangedError: Detail's code changed since this process started;
                restart Detail to start new runs.
            CodeCopyError: The run's copy of Detail's code could not be made.
            QueueRefusedError: The queue on this computer refused the run (an older
                Detail's scheduler is still finishing its work). Nothing is left of
                this launch.
            QueueNotAnsweringError: The run was added and the queue has not answered
                yet. It starts once the queue answers: do not add it again.
        """
        experiment_lock.require_experiment_lock(self.dir)
        codefiles.require_unchanged()  # before any check: cheap, and nothing is written
        cfg = DatasetExportConfig.model_validate(
            {
                "every_n": every_n_of(frame_selection),
                "val_split": val_split,
                "min_contour_area": min_contour_area,
            }
        )
        import_runner_modules(_PIPELINE_RUNNERS)
        record = runs_store.read_run(self._dir, source_run_id)  # raises if missing
        if record.get("module_id") not in ("detection", "tracking"):
            raise ValueError(
                f"dataset source must be a detection or tracking run, got "
                f"{record.get('module_id')!r}"
            )
        if record.get("status") != "complete":
            raise ValueError(
                f"source run {source_run_id!r} is {record.get('status')!r}, "
                "not complete"
            )
        # The copy is taken once the launch has passed its checks, and before its first
        # write in the experiment: a refused launch makes none (§6 *A run keeps its
        # code*).
        with code_copies.for_launch() as code:
            experiment_store.require_features(self._dir, cfg.model_dump())
            dataset_id = datasets_store.next_dataset_id(self._dir)
            job = DatasetExportJob(
                job_id=dataset_id,
                dataset_id=dataset_id,
                name=name,
                source_run_id=source_run_id,
                frame_selection=dataset_frame_selection(cfg.every_n),
                val_split=cfg.val_split,
                min_contour_area=cfg.min_contour_area,
                created_at=utc_timestamp(),
            )
            # An initial record so the dataset is discoverable while it runs, written
            # *before* submit so the runner's completion write (full record) is always
            # last — never clobbered by this one (the worker can finish fast).
            ddir = datasets_store.dataset_dir(self._dir, dataset_id)
            ddir.mkdir(parents=True, exist_ok=True)
            datasets_store.write_dataset_yaml(
                ddir,
                {
                    "id": dataset_id,
                    "name": name,
                    "source": {"kind": "run_export", "run_id": source_run_id},
                    "status": JobStatus.PENDING.value,
                },
            )
            # run_dir = datasets/<id>/; job.json is written there
            executor = self._queue_job(
                job,
                QueueEntrySpec(
                    experiment_dir=self._dir,
                    record_kind="dataset",
                    run_id=dataset_id,
                    label="dataset",
                    gpus_wanted=0,
                    allowed_gpus=gpus.allowed_gpus(None),
                    inputs=[_reads(None, "processing", source_run_id)],
                ),
                code=code,
                undo=lambda: datasets_store.delete_dataset(self._dir, dataset_id),
            )
        return DatasetRun(ExecutorRunHandle(executor, dataset_id), self, dataset_id)

    def label_dataset(
        self,
        name: str,
        classes: list[LabelingClass],
        n_frames: int,
        source_recording_ids: list[str] | None = None,
        logit_threshold: float = 0.5,
        min_contour_area: int = 100,
        val_split: float = 0.15,
        compute: ComputeTarget | None = None,
        sampling: str = "stratified",
        model_id: str = "sam3",
        model_variant: str | None = None,
        background_share: float = LabelingConfig.model_fields[
            "background_share"
        ].default,
        negative_prompt: str | None = None,
    ) -> DatasetRun:
        """Build a YOLO dataset by running a prompt-capable model on a sample of frames (§12) —
        the distill-into-YOLO source, no existing detection run needed. ``model_id`` picks which
        prompt-capable model labels (``sam3`` by default), ``model_variant`` its size
        (``None`` = the model's default). ``n_frames`` is sampled proportionally to recording
        length; ``sampling`` picks how frames are drawn within each video (``"stratified"`` spreads
        them evenly across time, ``"uniform"`` is fully random). ``source_recording_ids=None`` uses
        every recording. Frames where the model found none of the classes are kept with an
        empty label, up to ``background_share`` of the dataset. ``negative_prompt`` adds a class
        for something that is not the subject (a tether's cable), labelled so a detector trained
        on the dataset learns it apart and never reports it (§12 *Negative prompt*). Returns a
        run handle.

        The flat scalar parameters (``model_id``, ``model_variant``, ``n_frames``, ``sampling``,
        ``logit_threshold``, ``min_contour_area``, ``val_split``, ``background_share``,
        ``negative_prompt``) are
        validated by
        :class:`LabelingConfig`; the checks below need recording data and stay here.

        Raises:
            ValueError: no classes, class ids not 0 to n-1, a repeated class name or
                prompt (``check_classes``), a scalar out of its model bounds
                (bad ``sampling`` / ``val_split`` / ``n_frames`` / thresholds), a model that is not
                prompt-capable, a recording without video, ``n_frames`` above the frames available,
                the chosen model not ready, or a ``negative_prompt`` that is also one of the
                classes.
            CodeChangedError: Detail's code changed since this process started;
                restart Detail to start new runs.
            CodeCopyError: The run's copy of Detail's code could not be made.
            QueueRefusedError: The queue on this computer refused the run (an older
                Detail's scheduler is still finishing its work). Nothing is left of
                this launch.
            QueueNotAnsweringError: The run was added and the queue has not answered
                yet. It starts once the queue answers: do not add it again.
        """
        experiment_lock.require_experiment_lock(self.dir)
        codefiles.require_unchanged()  # before any check: cheap, and nothing is written
        plan = self._check_label_dataset(
            name=name,
            classes=classes,
            n_frames=n_frames,
            source_recording_ids=source_recording_ids,
            logit_threshold=logit_threshold,
            min_contour_area=min_contour_area,
            val_split=val_split,
            compute=compute,
            sampling=sampling,
            model_id=model_id,
            model_variant=model_variant,
            background_share=background_share,
            negative_prompt=negative_prompt,
        )
        allowed = gpus.allowed_gpus(plan["compute"])

        # The copy is taken once the launch has passed its checks, and before its first
        # write in the experiment: a refused launch makes none (§6 *A run keeps its
        # code*).
        with code_copies.for_launch() as code:
            experiment_store.require_features(
                self._dir, plan["cfg"].model_dump(), plan["compute"]
            )
            job = self._reserve_label_dataset(plan)
            dataset_id = job.dataset_id
            executor = self._queue_job(
                job,
                QueueEntrySpec(
                    experiment_dir=self._dir,
                    record_kind="dataset",
                    run_id=dataset_id,
                    label="labeling",
                    gpus_wanted=_gpus_wanted_by(plan["compute"]),
                    allowed_gpus=allowed,
                    inputs=_reads_recordings(plan["recording_ids"]),
                ),
                code=code,
                undo=lambda: datasets_store.delete_dataset(self._dir, dataset_id),
            )
        return DatasetRun(ExecutorRunHandle(executor, dataset_id), self, dataset_id)

    def _start_label_dataset(
        self,
        name: str,
        classes: list[LabelingClass],
        n_frames: int,
        source_recording_ids: list[str] | None,
        logit_threshold: float,
        min_contour_area: int,
        val_split: float,
        compute: ComputeTarget | None,
        sampling: str,
        model_id: str,
        model_variant: str | None,
        background_share: float,
        negative_prompt: str | None,
        grant: Grant,
        *,
        code: "CodeCopy",
    ) -> DatasetRun:
        """Start a labeling job now, on what the queue gave it: the start form of
        :meth:`label_dataset`, for a distill run's coordinator that was given its
        ``label`` piece (§6 *Coordinators under the queue*).

        The public method's body, its checks included, with ``LocalExecutor.start`` in
        place of the add to the queue: the dataset's record is written ``pending``,
        and its worker is started from ``code``, the copy the coordinator runs from,
        with ``grant``'s GPUs.

        Raises:
            ValueError: what :meth:`label_dataset`'s checks raise.
        """
        experiment_lock.require_experiment_lock(self.dir)
        plan = self._check_label_dataset(
            name=name,
            classes=classes,
            n_frames=n_frames,
            source_recording_ids=source_recording_ids,
            logit_threshold=logit_threshold,
            min_contour_area=min_contour_area,
            val_split=val_split,
            compute=compute,
            sampling=sampling,
            model_id=model_id,
            model_variant=model_variant,
            background_share=background_share,
            negative_prompt=negative_prompt,
        )
        # Nothing to do: the run's launch raised the experiment's number.
        experiment_store.require_features(
            self._dir, plan["cfg"].model_dump(), plan["compute"]
        )
        job = self._reserve_label_dataset(plan)
        executor = LocalExecutor(
            self._dir, runner_modules=launch_runner_modules(_PIPELINE_RUNNERS)
        )
        with failed_unless_started(
            datasets_store.dataset_dir(self._dir, job.dataset_id),
            datasets_store.set_dataset_status,
        ):
            executor.start(job, grant, code=code)
        return DatasetRun(
            ExecutorRunHandle(executor, job.dataset_id), self, job.dataset_id
        )

    def _check_label_dataset(
        self,
        *,
        name: str,
        classes: list[LabelingClass],
        n_frames: int,
        source_recording_ids: list[str] | None,
        logit_threshold: float,
        min_contour_area: int,
        val_split: float,
        compute: ComputeTarget | None,
        sampling: str,
        model_id: str,
        model_variant: str | None,
        background_share: float,
        negative_prompt: str | None,
    ) -> dict:
        """The full check of a labeling job (Tenet 10), which writes nothing: what
        :meth:`label_dataset` and its start form both make first. Returns what the job
        is built from: the checked settings, the classes with the negative class, the
        recordings and the resolved compute.

        Raises:
            ValueError: as :meth:`label_dataset` documents.
        """
        import_runner_modules(_PIPELINE_RUNNERS)
        recording_ids = self._sampling_recordings(source_recording_ids)
        check_classes(classes)
        capable = api_models.prompt_capable_models()
        if model_id not in capable:
            raise ValueError(
                f"model {model_id!r} cannot label — labeling needs a prompt-capable model; "
                f"choose one of {capable}"
            )
        cfg = LabelingConfig.model_validate(
            {
                "model_id": model_id,
                "model_variant": model_variant,
                "n_frames": n_frames,
                "sampling": sampling,
                "logit_threshold": logit_threshold,
                "min_contour_area": min_contour_area,
                "val_split": val_split,
                "background_share": background_share,
                "negative_prompt": negative_prompt,
            }
        )
        # The negative prompt is labelled as one more class, recorded by name (Tenet 9).
        labelled, negative_classes = with_negative_prompt(classes, cfg.negative_prompt)
        if not recording_ids:
            raise ValueError("labeling needs at least one source recording with video")
        available = 0
        for sid in recording_ids:
            recording = self.get_recording(sid)  # raises if the recording is unknown
            data = recording_store.read_recording(recording.dir)
            files = data.get("video", {}).get("files", [])
            if not files:
                raise ValueError(
                    f"recording {recording.name!r} has no video to sample; choose "
                    "recordings that have video, or leave the choice empty to use all of them"
                )
            # Frame count from the PTS timestamp map (Tenet 8 / CLAUDE.md frame-count rule), not
            # cv2's CAP_PROP_FRAME_COUNT estimate — so the n_frames check matches what's sampleable.
            available += sum(
                len(recording_store.load_active_timestamps(recording.dir, data, i))
                for i in range(len(files))
            )
        if cfg.n_frames > available:
            raise ValueError(
                f"n_frames={cfg.n_frames} exceeds the {available} frames available across "
                "the selected recordings"
            )
        status = self.check_model_access(cfg.model_id)
        if not status.ready:
            raise ValueError(f"{cfg.model_id} is not ready — {status.message}")
        # Last: what the user typed is checked before where it can run (#156).
        compute = resolve_compute(
            compute, api_models.supported_backends(model_id), what=f"model {model_id!r}"
        )
        return {
            "name": name,
            "cfg": cfg,
            "classes": labelled,
            "negative_classes": negative_classes,
            "recording_ids": recording_ids,
            "compute": compute,
        }

    def _reserve_label_dataset(self, plan: Mapping) -> LabelingJob:
        """Claim a labeling job's dataset id and write the dataset's record,
        ``pending``, so the dataset is discoverable before its worker runs. Returns the
        job."""
        cfg = plan["cfg"]
        dataset_id = datasets_store.next_dataset_id(self._dir)
        job = LabelingJob(
            job_id=dataset_id,
            dataset_id=dataset_id,
            name=plan["name"],
            source_recording_ids=plan["recording_ids"],
            classes=plan["classes"],
            n_frames=cfg.n_frames,
            logit_threshold=cfg.logit_threshold,
            min_contour_area=cfg.min_contour_area,
            val_split=cfg.val_split,
            background_share=cfg.background_share,
            compute=plan["compute"],
            created_at=utc_timestamp(),
            sampling=cfg.sampling,
            model_id=cfg.model_id,
            model_variant=cfg.model_variant,
            negative_classes=plan["negative_classes"],
        )
        ddir = datasets_store.dataset_dir(self._dir, dataset_id)
        ddir.mkdir(parents=True, exist_ok=True)
        datasets_store.write_dataset_yaml(
            ddir,
            {
                "id": dataset_id,
                "name": plan["name"],
                "source": {"kind": "labeling", "model": cfg.model_id},
                "status": JobStatus.PENDING.value,
            },
        )
        return job

    # --- Keypoints (§26): one-line methods delegating to api/keypoints.py -------- #
    # Each keypoint PR (2 example sets, 4 detect) adds its
    # methods here as one-liners that import `detail.api.keypoints` locally and forward
    # to it — the shape `query_run` has — so three PRs never edit one region's body.
    # -- keypoints (§26): PR 8 -- distill keypoints (api/keypoint_distill.py)
    def keypoint_dataset(
        self, name: str, detect_runs=None, n_frames: int | None = None, **options
    ) -> "DatasetRun":
        """Build a YOLO-pose dataset (§12 *Distill keypoints*, the label stage on its own).
        The teacher is ``detect_runs`` (finished keypoint detect runs: recording names or ids,
        each with a run id or ``None`` for the only one; ``tracking=`` may name the tracking
        run each recording's poses are assigned to, else the one on the detect run's
        detection run) or the patch method (``example_set=``, ``tracking=``, ``model_id=``,
        ``label_compute=``); the other options are ``KeypointDatasetConfig``'s. Returns a
        ``DatasetRun``."""
        from detail.api import keypoint_distill as _kd

        return _kd.keypoint_dataset(self, name, detect_runs, n_frames, **options)

    def test_keypoints(self, detect_runs=None, **options):
        """Test a keypoint teacher on about a dozen frames drawn the way a distill would, with
        the held-out check against the example clicks; writes nothing (§12, *Test
        cut-off…*). Takes ``distill_keypoints``'s teacher keywords plus ``n_frames`` and
        ``seed``. Returns a ``TeacherTest``. Raises ``GpuMemoryError``, with the GPU's
        number, when the teacher's model runs out of memory on an NVIDIA GPU."""
        from detail.api import keypoint_distill as _kd

        return _kd.keypoint_test(self, detect_runs, **options)

    def distill_keypoints(
        self, name: str, detect_runs=None, n_frames: int | None = None, **options
    ) -> "AttachedDistillRun":
        """Distill a teacher into a fast YOLO-pose student in one durable run (label →
        train → register). The teacher is ``detect_runs`` or the patch method
        (``example_set=`` + ``tracking=``), as :meth:`keypoint_dataset` takes it. Options:
        ``KeypointDatasetConfig``'s fields plus ``base_model`` (a ``-pose`` checkpoint),
        ``trainer_id``, ``hyperparams``, ``train_compute`` and ``label_compute``. Returns an
        :class:`AttachedDistillRun`."""
        from detail.api import keypoint_distill as _kd

        return _kd.distill_keypoints(self, name, detect_runs, n_frames, **options)

    # -- keypoints (§26): PR 2 -- example sets
    def example_sets(self, purpose: str | None = "example") -> list:
        """This experiment's example sets of one purpose (``None`` for all), id order."""
        from detail.api import keypoints as _keypoints

        return _keypoints.example_sets(self, purpose)

    def example_set(self, set_id: str):
        """One example set; ``FileNotFoundError`` names the sets that exist."""
        from detail.api import keypoints as _keypoints

        return _keypoints.example_set(self, set_id)

    def create_example_set(self, name: str, skeleton, *, purpose: str = "example"):
        """A new, empty example set holding a copy of ``skeleton``."""
        from detail.api import keypoints as _keypoints

        return _keypoints.create_example_set(self, name, skeleton, purpose=purpose)

    def sample_example_frames(self, set_id: str, sources, n_frames: int = 5, **options):
        """Copy tracked frames into an example set (``varied`` or ``spread``); see
        ``api.keypoints.sample_example_frames`` for the options."""
        from detail.api import keypoints as _keypoints

        return _keypoints.sample_example_frames(
            self, set_id, sources, n_frames, **options
        )

    def add_example_frame(
        self, set_id, recording, tracking_run_id, part_id, frame_idx, track_id
    ):
        """Copy one navigated-to frame into an example set."""
        from detail.api import keypoints as _keypoints

        return _keypoints.add_example_frame(
            self, set_id, recording, tracking_run_id, part_id, frame_idx, track_id
        )

    def set_example_marks(self, set_id: str, frame_index: int, marks):
        """Replace one frame's marks and write the set atomically."""
        from detail.api import keypoints as _keypoints

        return _keypoints.set_example_marks(self, set_id, frame_index, marks)

    def remove_example_frame(self, set_id: str, frame_index: int):
        """Drop one frame from an example set (its PNG stays)."""
        from detail.api import keypoints as _keypoints

        return _keypoints.remove_example_frame(self, set_id, frame_index)

    def example_frame_image(self, set_id: str, frame_index: int):
        """One example frame's picture as RGB uint8."""
        from detail.api import keypoints as _keypoints

        return _keypoints.example_frame_image(self, set_id, frame_index)

    def update_example_set(self, set_id: str, *, name=None, skeleton=None):
        """Rename an example set, and/or change its skeleton until its first mark."""
        from detail.api import keypoints as _keypoints

        return _keypoints.update_example_set(self, set_id, name=name, skeleton=skeleton)

    def duplicate_example_set(self, set_id: str, *, name=None):
        """A new, empty set holding a copy of this set's skeleton."""
        from detail.api import keypoints as _keypoints

        return _keypoints.duplicate_example_set(self, set_id, name=name)

    def export_example_set(self, set_id: str, out_dir):
        """Write a set (``examples.yaml`` + its frame images) to a folder."""
        from detail.api import keypoints as _keypoints

        return _keypoints.export_example_set(self, set_id, out_dir)

    def example_set_runs(self, set_id: str) -> list:
        """``(recording_id, run_id)`` of the keypoint detect runs that list a set."""
        from detail.api import keypoints as _keypoints

        return _keypoints.example_set_runs(self, set_id)

    def import_example_set(self, yaml_path):
        """Read a prepared example set (YAML + images beside it) in under a fresh id."""
        from detail.api import keypoints as _keypoints

        return _keypoints.import_example_set(self, yaml_path)

    def delete_example_set(self, set_id: str) -> None:
        """Delete an example set no keypoint run lists.

        **Refused while queued work reads the set** (§6 *What waits is protected from
        deletion*): a keypoint detection run, a keypoint dataset or a keypoint distill
        that waits reads the set's frames when it starts. The queue is asked first.

        Raises:
            FileNotFoundError: No such set.
            ValueError: Queued work reads the set, or a keypoint run lists it.
        """
        from detail.api import keypoints as _keypoints

        _keypoints.delete_example_set(self, set_id)

    # --- Trained models (§12) ---------------------------------------------- #
    @property
    def models(self) -> list[ModelRef]:
        """Trained models in the experiment (scans ``models/``)."""
        refs = []
        for rec in dirscan.read_each(
            models_store.discover_models(self._dir),
            lambda m: models_store.read_model_yaml(
                models_store.model_dir(self._dir, m)
            ),
        ):
            refs.append(
                ModelRef(
                    id=rec["id"],
                    name=rec.get("name", ""),
                    status=rec.get("status", "unknown"),
                    trainer_id=rec.get("trainer_id", ""),
                    dataset_id=rec.get("dataset_id", ""),
                    created_at=rec.get("created_at", ""),
                    role="keypoints" if rec.get("task") == "pose" else "detection",
                )
            )
        return refs

    def model_names(self) -> dict[str, str]:
        """``{model_id: name}`` for every model this experiment can name — its own trained
        models plus the machine-global imported ones (§5/§12). The model twin of
        :meth:`recording_names`.

        Records key on the model **id**, which is permanent; the **name** is what people
        read (§11). A label built from this falls back to the id for anything absent — a
        built-in model, whose id *is* its name, or a model deleted since the run. Cost is
        O(models), not O(recordings), so it is cheap enough to build per page render.
        """
        names = {m.id: m.name for m in self.models if m.name}
        names.update({m.id: m.name for m in self.imported_models if m.name})
        return names

    def model_record(self, model_id: str) -> dict:
        """The full ``model.yaml`` for one trained model (for detail views — Tenet 2)."""
        return models_store.read_model_yaml(models_store.model_dir(self._dir, model_id))

    def model_metric_history(self, model_id: str) -> list[dict[str, float]]:
        """Per-epoch metrics for a trained model, oldest first; ``[]`` if it has none yet.

        The series behind `model_record`'s summary. `final_metrics` answers *how good is this
        model*; someone deciding whether to stop training early is asking the other question —
        *is it still getting better* — and one number cannot tell a run that has been improving
        for an hour from one that plateaued forty epochs ago.

        Readable while the run is live, because it comes off the trainer's own on-disk record
        rather than progress events — so it is whole on a page opened after the run began, and a
        model that trained overnight has its curve in the morning.

        Returns ``[]`` rather than raising when the trainer is not installed on this machine:
        reading a finished run's record must not require the backend that produced it (a model
        trained elsewhere and imported has no Ultralytics here), and a missing curve is the
        honest rendering of a history we cannot read.
        """
        record = self.model_record(model_id)  # FileNotFoundError if the model is gone
        # The registry's entrypoint, not a hope that something earlier in this process ran it:
        # `train_model` does, but a GUI that opens an existing model — or watches a distill whose
        # training runs in its detached coordinator — never trains here, found `TRAINERS` empty,
        # and drew no curve at all. The test session imports every registry up front, so the
        # suite could not see it.
        import_trainers()
        trainer_cls = TRAINERS.get(record.get("trainer_id", ""))
        if trainer_cls is None:
            return []
        return trainer_cls().metric_history(models_store.model_dir(self._dir, model_id))

    def train_model(
        self,
        name: str,
        dataset_id: str,
        trainer_id: str,
        base_model: str,
        hyperparams: dict | None = None,
        compute: ComputeTarget | None = None,
    ) -> ModelRun:
        """Train a custom detection model from a dataset (§12). Returns a handle.

        Raises:
            FileNotFoundError: If the dataset does not exist.
            ValueError: If the dataset is not complete, the trainer is unknown or
                not ready, the backend is unsupported, or hyperparams are invalid.
            CodeChangedError: Detail's code changed since this process started;
                restart Detail to start new runs.
            CodeCopyError: The run's copy of Detail's code could not be made.
            QueueRefusedError: The queue on this computer refused the run (an older
                Detail's scheduler is still finishing its work). Nothing is left of
                this launch.
            QueueNotAnsweringError: The run was added and the queue has not answered
                yet. It starts once the queue answers: do not add it again.
        """
        experiment_lock.require_experiment_lock(self.dir)
        codefiles.require_unchanged()  # before any check: cheap, and nothing is written
        hyperparams, compute = self._check_train_model(
            dataset_id, trainer_id, base_model, hyperparams, compute
        )
        allowed = gpus.allowed_gpus(compute)
        # The copy is taken once the launch has passed its checks, and before its first
        # write in the experiment: a refused launch makes none (§6 *A run keeps its
        # code*).
        with code_copies.for_launch() as code:
            experiment_store.require_features(self._dir, hyperparams, compute)
            job = self._reserve_model(
                name, dataset_id, trainer_id, base_model, hyperparams, compute
            )
            model_id = job.model_id
            # run_dir = models/<id>/; job.json is written there
            executor = self._queue_job(
                job,
                QueueEntrySpec(
                    experiment_dir=self._dir,
                    record_kind="model",
                    run_id=model_id,
                    label="training",
                    gpus_wanted=_gpus_wanted_by(compute, several=True),
                    allowed_gpus=allowed,
                    inputs=[_reads(None, "dataset", dataset_id)],
                ),
                code=code,
                undo=lambda: models_store.delete_model(self._dir, model_id),
            )
        return ModelRun(ExecutorRunHandle(executor, model_id), self, model_id)

    def _start_train_model(
        self,
        name: str,
        dataset_id: str,
        trainer_id: str,
        base_model: str,
        hyperparams: dict | None,
        compute: ComputeTarget | None,
        grant: Grant,
        *,
        code: "CodeCopy",
    ) -> ModelRun:
        """Start a training now, on what the queue gave it: the start form of
        :meth:`train_model`, for a distill run's coordinator that was given its
        ``train`` piece (§6 *Coordinators under the queue*).

        The public method's body, its checks included, with ``LocalExecutor.start`` in
        place of the add to the queue: the model's record is written ``pending``, and
        its worker is started from ``code``, the copy the coordinator runs from, with
        ``grant``'s GPUs.

        Raises:
            FileNotFoundError, ValueError: what :meth:`train_model`'s checks raise.
        """
        experiment_lock.require_experiment_lock(self.dir)
        hyperparams, compute = self._check_train_model(
            dataset_id, trainer_id, base_model, hyperparams, compute
        )
        # Nothing to do: the run's launch raised the experiment's number.
        experiment_store.require_features(self._dir, hyperparams, compute)
        job = self._reserve_model(
            name, dataset_id, trainer_id, base_model, hyperparams, compute
        )
        executor = LocalExecutor(
            self._dir, runner_modules=launch_runner_modules(_PIPELINE_RUNNERS)
        )
        with failed_unless_started(
            models_store.model_dir(self._dir, job.model_id),
            models_store.set_model_status,
        ):
            executor.start(job, grant, code=code)
        return ModelRun(ExecutorRunHandle(executor, job.model_id), self, job.model_id)

    def _check_train_model(
        self,
        dataset_id: str,
        trainer_id: str,
        base_model: str,
        hyperparams: dict | None,
        compute: ComputeTarget | None,
    ) -> tuple[dict, ComputeTarget]:
        """The full check of a training (Tenet 10), which writes nothing: what
        :meth:`train_model` and its start form both make first. Returns the checked
        hyperparameters and the resolved compute.

        Raises:
            FileNotFoundError, ValueError: as :meth:`train_model` documents.
        """
        import_runner_modules(_PIPELINE_RUNNERS)
        ddir = datasets_store.dataset_dir(self._dir, dataset_id)
        if not (ddir / datasets_store.DATASET_FILENAME).is_file():
            raise FileNotFoundError(f"dataset {dataset_id!r} not found")
        if datasets_store.read_dataset_yaml(ddir).get("status") != "complete":
            raise ValueError(f"dataset {dataset_id!r} is not complete")
        trainer_cls = TRAINERS.get(trainer_id)
        if trainer_cls is None:
            raise ValueError(
                f"unknown trainer_id {trainer_id!r}; available: {sorted(TRAINERS)}"
            )
        trainer = trainer_cls()
        if not trainer.is_ready():
            raise ValueError(
                f"trainer {trainer_id!r} is not ready (install its backend)"
            )
        compute = resolve_compute(
            compute, trainer.supported_backends, what=f"trainer {trainer_id!r}"
        )
        hyperparams = trainer.validate_hyperparams(hyperparams or {})
        # A base checkpoint that cannot learn the dataset's labels (a -seg base on a pose
        # dataset, or the reverse) fails here, before anything is downloaded or written.
        check_base = getattr(trainer, "check_base_model", None)
        if check_base is not None:
            check_base(base_model, ddir)
        return hyperparams, compute

    def _reserve_model(
        self,
        name: str,
        dataset_id: str,
        trainer_id: str,
        base_model: str,
        hyperparams: dict,
        compute: ComputeTarget,
    ) -> TrainingJob:
        """Claim a training's model id and write the model's record, ``pending``,
        carrying its name and lineage; the runner fills in classes, weights, metrics
        and status on completion. Returns the job."""
        model_id = models_store.next_model_id(self._dir)
        job = TrainingJob(
            job_id=model_id,
            model_id=model_id,
            dataset_id=dataset_id,
            trainer_id=trainer_id,
            base_model=base_model,
            hyperparams=hyperparams,
            compute=compute,
            created_at=utc_timestamp(),
        )
        mdir = models_store.model_dir(self._dir, model_id)
        mdir.mkdir(parents=True, exist_ok=True)
        models_store.write_model_yaml(
            mdir,
            {
                "id": model_id,
                "name": name,
                "trainer_id": trainer_id,
                "dataset_id": dataset_id,
                "base_model": base_model,
                # Resolved (defaults filled) before the run starts: the live training curve
                # and `train status` read the epoch count from here.
                "hyperparams": dict(hyperparams),
                "status": JobStatus.PENDING.value,
            },
        )
        return job

    def resume_training(self, model_id: str) -> ModelRun:
        """Resume a training that was killed or crashed mid-run (cancelled / failed) from
        its last checkpoint instead of restarting from epoch 0 (§12). Re-submits the original
        job; the runner picks up ``run/weights/last.pt``. Returns a handle.

        A ``partial`` model is refused: it stopped cleanly, so its checkpoint was finalized
        and holds nothing to resume (:data:`RESUMABLE_TRAINING_STATUSES`).

        Raises:
            FileNotFoundError: If the model does not exist.
            ValueError: If the model finished (complete / partial) or is running, its
                recorded training job is missing/unreadable, its trainer is unknown, or it has
                no checkpoint to resume from.
            CodeChangedError: Detail's code changed since this process started;
                restart Detail to start new runs.
            CodeCopyError: The run's copy of Detail's code could not be made.
            QueueRefusedError: The queue on this computer refused the run (an older
                Detail's scheduler is still finishing its work, or another process has
                just queued the same run). Nothing is left of this launch.
            QueueNotAnsweringError: The run was added and the queue has not answered
                yet. It starts once the queue answers: do not add it again.
        """
        experiment_lock.require_experiment_lock(self.dir)
        codefiles.require_unchanged()  # before any check: cheap, and nothing is written
        # Here and not in `_check_resume_training`: a distill's own training starts
        # through that check (`_start_resume_training`), and must not refuse itself.
        self._refuse_while_a_distill_will_use("model", model_id)
        self._refuse_while_being_removed("model", model_id)
        mdir, status, job = self._check_resume_training(model_id)
        allowed = gpus.allowed_gpus(job.compute)
        # The copy is taken once the launch has passed its checks, and before its first
        # write in the experiment: a refused launch makes none (§6 *A run keeps its
        # code*).
        with code_copies.for_launch() as code:
            experiment_store.require_features(self._dir, job)
            _refuse_if_queued_meanwhile(
                models_store.read_model_yaml(mdir).get("status"), "training"
            )
            # What this resume replaces, so that a refused `add`, or removing the entry
            # from the queue, can put it back.
            before = {
                "status": status,
                "job_status": rundir.read_status(mdir).value,
                "libraries": run_facts.read_libraries(
                    mdir / run_facts.LIBRARIES_FILENAME
                ),
            }
            undo = functools.partial(self._put_model_back, model_id, before)
            with _undone_unless_added(undo):
                models_store.set_model_status(mdir, JobStatus.PENDING.value)
                # A cancelled/partial run left a `cancel` marker in the run dir; clear it or
                # the resumed worker's cancel watcher sees it and immediately re-cancels
                # (cf. api/annotation.py).
                rundir.clear_cancel(mdir)
            # A new entry, the same run dir: last.pt is present, so the runner resumes.
            # `submit` sets job.json back to pending and removes the earlier worker's pid.
            executor = self._queue_job(
                job,
                QueueEntrySpec(
                    experiment_dir=self._dir,
                    record_kind="model",
                    run_id=model_id,
                    label="training",
                    gpus_wanted=_gpus_wanted_by(job.compute, several=True),
                    allowed_gpus=allowed,
                    inputs=[
                        _reads(None, "dataset", job.dataset_id),
                        _reads(None, "model", model_id),
                    ],
                    resume=True,
                    record_before=before,
                ),
                code=code,
                undo=undo,
            )
        return ModelRun(ExecutorRunHandle(executor, model_id), self, model_id)

    def _put_model_back(self, model_id: str, before: Mapping) -> None:
        """Put a model's record back as it was before a resume queued its training
        again, from what the resume kept of it (an entry's ``record_before``): the
        status in ``job.json``, then the record's, then the libraries reference. As
        :meth:`_put_run_back` does for a retry; a resume changes neither error."""
        mdir = models_store.model_dir(self._dir, model_id)
        waits = JobStatus.PENDING.value
        now = (
            rundir.read_status(mdir).value,
            models_store.read_model_yaml(mdir).get("status"),
        )
        earlier = (before.get("job_status"), before.get("status"))
        if any(each not in (waits, was) for each, was in zip(now, earlier)):
            return  # it ran since
        rundir.set_status(mdir, JobStatus(earlier[0]))
        models_store.set_model_status(mdir, earlier[1])
        _put_libraries_back(mdir, before.get("libraries"))

    def _start_resume_training(
        self, model_id: str, grant: Grant, *, code: "CodeCopy"
    ) -> ModelRun:
        """Resume a training now, on what the queue gave it: the start form of
        :meth:`resume_training`, for a distill run's coordinator that was given its
        ``train`` piece and resumes the run's own partial model (§6 *Coordinators
        under the queue*).

        The public method's body, its checks included, with ``LocalExecutor.start`` in
        place of the add to the queue. The worker is started on the model's own run
        directory, from ``code``, the copy the coordinator runs from, with ``grant``'s
        GPUs.

        Raises:
            FileNotFoundError, ValueError: what :meth:`resume_training`'s checks raise.
        """
        experiment_lock.require_experiment_lock(self.dir)
        mdir, _status, job = self._check_resume_training(model_id)
        # Nothing to do: the run's launch raised the experiment's number.
        experiment_store.require_features(self._dir, job)
        models_store.set_model_status(mdir, JobStatus.PENDING.value)
        rundir.clear_cancel(mdir)
        executor = LocalExecutor(
            self._dir, runner_modules=launch_runner_modules(_PIPELINE_RUNNERS)
        )
        with failed_unless_started(mdir, models_store.set_model_status):
            executor.start(job, grant, code=code)
        return ModelRun(ExecutorRunHandle(executor, model_id), self, model_id)

    def _check_resume_training(self, model_id: str) -> tuple[Path, str, TrainingJob]:
        """The full check of a resumed training (Tenet 10), which writes nothing: what
        :meth:`resume_training` and its start form both make first. Returns the model's
        folder, its record's status and its recorded job.

        Raises:
            FileNotFoundError, ValueError: as :meth:`resume_training` documents.
        """
        import_runner_modules(_PIPELINE_RUNNERS)
        mdir = models_store.model_dir(self._dir, model_id)
        record = models_store.read_model_yaml(mdir)  # FileNotFoundError if absent
        status = record.get("status")
        if status == "partial":
            raise ValueError(
                f"model {model_id!r} stopped cleanly, so its training is finished and its "
                "checkpoint holds nothing to resume. Its best weights are usable as they are; "
                "train a new model to train further."
            )
        if status not in RESUMABLE_TRAINING_STATUSES:
            raise ValueError(
                f"model {model_id!r} is {status!r}; only a cancelled or failed training "
                "can be resumed"
            )
        try:
            job = rundir.read_job(
                mdir
            )  # the original TrainingJob (run_dir = models/<id>/)
        except StoredFormatError:
            raise  # a newer Detail's job: say so, not "no recorded training job"
        except (FileNotFoundError, KeyError, ValueError) as exc:
            raise ValueError(
                f"model {model_id!r} has no recorded training job to resume ({exc})"
            ) from exc
        trainer_cls = TRAINERS.get(job.trainer_id)
        if trainer_cls is None:
            raise ValueError(
                f"unknown trainer_id {job.trainer_id!r} for model {model_id!r}"
            )
        if trainer_cls().checkpoint_path(mdir) is None:
            raise ValueError(
                f"model {model_id!r} has no checkpoint to resume from — train it first"
            )
        live = live_process_pid(mdir)
        if live is not None:
            raise ValueError(
                f"model {model_id!r} still has a training process running (pid {live}) — "
                "cancel it in DETAIL before resuming. A force-kill of the trainer alone "
                "leaves the worker above it alive and holding the GPU."
            )
        return mdir, status, job

    def delete_dataset(self, dataset_id: str) -> None:
        """Delete a training dataset (images + labels + ``dataset.yaml``).

        Blocked only while *active* work would lose its inputs (gui_design §1.1):
        the dataset's own export, or a model still training from it. A *completed*
        model is self-contained (it copied its weights), so its lineage reference
        is left to dangle — it does not block.

        Raises:
            FileNotFoundError: If no such dataset exists.
            ValueError: If the dataset's export or a model training from it is active.
        """
        record = datasets_store.read_dataset_yaml(  # FileNotFoundError if absent
            datasets_store.dataset_dir(self._dir, dataset_id)
        )
        refuse_if_read(
            f"dataset {dataset_id}",
            queued_readers(self.dir, run=("dataset", dataset_id), but=dataset_id),
        )
        self._refuse_while_a_distill_will_use("dataset", dataset_id)
        if record.get("status") in ACTIVE_STATUSES:
            raise ValueError(
                f"dataset {dataset_id!r} is still being generated — wait for it"
            )
        blockers = [
            m.id
            for m in self.models
            if m.dataset_id == dataset_id and m.status in ACTIVE_STATUSES
        ]
        if blockers:
            raise ValueError(
                f"cannot delete dataset {dataset_id!r} — a model is training from "
                f"it: {', '.join(blockers)}"
            )
        datasets_store.delete_dataset(self._dir, dataset_id)

    def delete_model(self, model_id: str) -> None:
        """Delete a trained model (``model.yaml`` + trainer run + weights).

        Blocked only while *active* work would lose its inputs (gui_design §1.1):
        the model's own training, or a detection run still using it. A *completed*
        detection run keeps its own masks, so its lineage reference is left to
        dangle — it does not block.

        Raises:
            FileNotFoundError: If no such model exists.
            ValueError: If the model's training or a detection run using it is active.
        """
        record = models_store.read_model_yaml(  # FileNotFoundError if absent
            models_store.model_dir(self._dir, model_id)
        )
        refuse_if_read(
            f"model {model_id}",
            queued_readers(self.dir, run=("model", model_id), but=model_id),
        )
        self._refuse_while_a_distill_will_use("model", model_id)
        if record.get("status") in ACTIVE_STATUSES:
            raise ValueError(f"model {model_id!r} is still training — wait for it")
        blockers = [
            run["id"]
            for run in self.processing_runs
            if run.get("module_id") == "detection"
            and run.get("status") in ACTIVE_STATUSES
            and run.get("config", {}).get("weights_source") == "trained"
            and run.get("config", {}).get("model_id") == model_id
        ]
        if blockers:
            raise ValueError(
                f"cannot delete model {model_id!r} — a detection run is using it: "
                f"{', '.join(blockers)}"
            )
        models_store.delete_model(self._dir, model_id)

    def delete_run(self, run_id: str) -> None:
        """Delete a processing run: its per-recording outputs (zarr stores +
        recording.yaml entries) and the experiment-level run record.

        Refuses if any per-recording output is still depended on by a downstream
        run (e.g. tracking built on this detection) — delete those first — or if this
        Detail cannot read one of its per-recording runs (a newer Detail's). Nothing
        is removed until the whole run is clear to delete (Tenet 10).

        **Refused while a queued step reads the run** (§6 *What waits is protected from
        deletion*): the run itself, or one of its per-recording runs. The queue is asked
        first. A run that itself still waits keeps today's refusal.

        Raises:
            FileNotFoundError: If no such run record exists.
            ValueError: If the run is still active, a downstream run depends on it, or
                queued work reads it. A per-recording run this Detail cannot read does
                not stop the delete.
        """
        record = runs_store.read_run(self._dir, run_id)
        module_id = record["module_id"]
        per_recording = record.get("per_recording", {})
        # The queue first. One read when nothing of this experiment waits, however many
        # recordings the run has; and one look at the runs that wait in another
        # account's queue, whatever the number of questions.
        others = OtherAccountsRuns(self.dir)
        if queued_readers(self.dir, others=others):
            refuse_if_read(
                f"{module_id} run {run_id}",
                queued_readers(
                    self.dir, run=("processing", run_id), but=run_id, others=others
                ),
            )
            for recording_id, info in per_recording.items():
                if info.get("run_id") is None:
                    continue
                refuse_if_read(
                    f"{module_id} run {info['run_id']}",
                    queued_readers(
                        self.dir,
                        recording_id=recording_id,
                        run=(module_id, info["run_id"]),
                        but=run_id,
                        others=others,
                    ),
                )
        if record.get("status") in ACTIVE_STATUSES:
            raise ValueError(f"run {run_id!r} is still active — wait for it to finish")

        blockers = []
        for recording_id, info in per_recording.items():
            stage_run_id = info.get("run_id")
            if stage_run_id is None:
                continue
            recording = self.get_recording(recording_id)
            for dep_module, dep_run_id in recording.run_dependents(
                module_id, stage_run_id
            ):
                blockers.append(
                    f"  {recording_id}: {dep_module} run {dep_run_id!r} depends on "
                    f"{stage_run_id!r}"
                )
        if blockers:
            raise ValueError(
                f"cannot delete run {run_id!r} — delete its dependents first:\n"
                + "\n".join(blockers)
            )

        active = self._active_analysis_blockers(module_id, per_recording)
        if active:
            raise ValueError(
                f"cannot delete run {run_id!r} — an analysis run is still reading it:\n"
                + "\n".join(active)
            )

        for recording_id, info in per_recording.items():
            stage_run_id = info.get("run_id")
            if stage_run_id is not None:
                # With this delete's own look at the other accounts' runs: not one
                # more look for each recording.
                self.get_recording(recording_id)._delete_run(
                    module_id, stage_run_id, others
                )
        runs_store.delete_run(self._dir, run_id)

    def _active_analysis_blockers(
        self, module_id: str, per_recording: dict
    ) -> list[str]:
        """Active analysis runs that consume one of this run's per-recording stage runs.

        A *completed* analysis run copied its derived values into its own CSVs, so it
        never blocks (it dangles, like a dataset's source) — only an **active** run,
        mid-read of the source, does. Location export consumes tracking runs; future
        analysis modules consuming other stages would extend the field check here.
        """
        if module_id != "tracking":
            return []
        stage_ids = {info.get("run_id") for info in per_recording.values()}
        recordings = set(per_recording)
        blockers = []
        for ref in self.analysis_runs:
            if ref.status not in ACTIVE_STATUSES:
                continue
            rec = self.analysis_record(ref.id)
            if rec.get("tracking_run_id") in stage_ids and (
                set(rec.get("recording_ids", [])) & recordings
            ):
                blockers.append(f"  active analysis run {ref.id!r} is using it")
        return blockers

    def cancel_run(self, run_id: str) -> None:
        """Stop an active processing run: signal a live orchestrator (the on-disk
        cancel sentinel — works even after the app restarted), cancel each in-flight
        per-recording worker, and record each recording's real on-disk status. A recording
        the coordinator never launched is listed as ``cancelled`` (not run), so ``process
        retry`` picks it up. The run record becomes ``cancelled`` unless every *planned*
        recording actually completed (then ``complete`` — e.g. a worker that finished after
        the GUI was closed, so its results aren't hidden); see :func:`roll_up_run_status`.
        No-op once terminal.

        **The queue is told first** (§6 *Every cancel tells the queue first*), right
        after the run's cancel marker is written: the run's
        waiting recordings are cancelled there and nothing more of it is started. So a
        run that still waits is cancelled too: it has no coordinator and no worker, and
        ends ``cancelled`` with each recording ``not run: the run was cancelled first``.
        A scheduler that does not answer does not stop the cancel.

        It is also the way out of a run a restart cut off: what still said ``running``
        (each cut-off recording's job and its entry in the run's record) ends
        ``cancelled`` with ``cut off by a restart, then cancelled``.

        Raises:
            FileNotFoundError: If no such run record exists.
        """
        record = runs_store.read_run(self._dir, run_id)
        if record.get("status") not in ACTIVE_STATUSES:
            return
        entry = self._tell_queue_of_cancel(
            "processing", run_id, runs_store.request_cancel
        )
        self._end_run_cancelled(
            run_id,
            cut_off=queue_store.cut_off_pieces(entry),
            not_started=queue_store.cancelled_pieces(entry),
        )

    def _tell_queue_of_cancel(
        self,
        step_kind: str,
        run_id: str,
        request_cancel: Callable[[Path, str], None],
    ) -> dict | None:
        """Write a run's cancel marker (``request_cancel``) and tell the queue that the
        run is cancelled, before anything else of the cancel.

        **The marker first.** The queue drops the entry as soon as it is told, and the
        run's coordinator may see that before this process goes on. With no marker to
        find, it took the run for one that had left the queue by itself and ended it
        ``failed`` as ``not in the queue``. What the queue starts between the two finds
        the marker and runs nothing.

        Returns:
            The run's entry as the queue had it, for what it says of the run's pieces
            (which a restart cut off, which were cancelled one by one); ``None`` when
            the queue lists none. Also ``None`` when the queue cannot be read: that
            does not stop a cancel, and the run's cancel marker is written all the same.
        """
        try:
            entry = queue_store.find_entry(self.dir, step_kind, run_id)
        except (OSError, StoredFormatError, experiment_lock.ComputerIdError):
            entry = None
        with contextlib.suppress(OSError):  # a full disk: the caller stops the run
            request_cancel(self._dir, run_id)
        if entry is not None:
            # Refused or not, the run's own processes are stopped and its marker written.
            with contextlib.suppress(QueueRefusedError):
                queue_store.tell_cancel(entry["id"])
        return entry

    def _end_run_cancelled(
        self, run_id: str, *, cut_off: frozenset[str], not_started: frozenset[str]
    ) -> None:
        """A processing run's cancel once the queue was told: the
        coordinator, each live recording, and the roll-up of the run's record.

        Args:
            run_id: The run.
            cut_off: The recordings a restart cut off, as the queue had them. Their
                workers are gone and their jobs still say ``running``.
            not_started: The recordings the queue cancelled one by one while they
                waited. Where no coordinator has recorded one, it is recorded here.

        **One process that cannot be stopped keeps none of the others running.** Each is
        tried; then the first failure is raised, and the run's record stays active, so
        that the cancel can be asked for again.

        **What was stopped is recorded before that error is raised.** The record was
        written only at the end, which the error skips: the recordings that had been
        stopped went on saying ``running`` in the run's ``per_recording``, beside jobs
        that said ``cancelled``. Not when it is the coordinator that could not be
        stopped: it is alive and is the record's writer, and it records each recording
        as its worker ends.

        Raises:
            StillRunningError: a process of the run could not be stopped.
            OSError, StoredFormatError: a recording's files could not be read or written.
        """
        record = runs_store.read_run(self._dir, run_id)
        if record.get("status") not in ACTIVE_STATUSES:
            return
        with contextlib.suppress(OSError):
            # cooperative stop for the coordinator. `cancel_run` wrote it before it
            # told the queue; the cancel of a run's last recording comes only here.
            runs_store.request_cancel(self._dir, run_id)
        failed: list[Exception] = []
        coordinator_stopped = True
        # Kill the coordinator so it can't launch the next recording before it notices
        # the flag; its own finalize and this record write both converge on cancelled.
        try:
            kill_coordinator(
                runs_store.run_dir(self._dir, run_id),
                runs_store.read_coordinator_pid(self._dir, run_id),
            )
        except StillRunningError as error:
            failed.append(error)
            coordinator_stopped = False
        # Read again, now that nothing writes the record any more: a recording the
        # coordinator started between the read above and its kill is in the record
        # only now, and its worker is still running. One it started and had not
        # recorded yet is not in it at all; that recording's worker finds the run's
        # marker at its start and runs nothing (`executor/worker.py`).
        record = runs_store.read_run(self._dir, run_id)
        module_id = record["module_id"]
        module = PROCESSING_MODULES.get(module_id)
        per_recording = record.get("per_recording", {})
        for recording_id, info in per_recording.items():
            if info.get("status") not in ACTIVE_STATUSES:
                continue  # a recording that already finished keeps its real status
            if info.get("run_id") is not None:
                try:
                    self._cancel_recording_of_run(
                        module_id, recording_id, info, cut_off=recording_id in cut_off
                    )
                except (StillRunningError, StoredFormatError, OSError) as error:
                    failed.append(error)
                    continue
            else:
                info["status"] = "cancelled"
                if recording_id in not_started:
                    info["error"] = CANCELLED_BEFORE_START
        if failed:
            if coordinator_stopped:
                # The run's own status stays as it is. A record that cannot be written
                # either does not hide the first failure.
                record["per_recording"] = per_recording
                with contextlib.suppress(OSError, StoredFormatError):
                    runs_store.write_run(self._dir, run_id, record)
            raise failed[0]
        # A recording the queue cancelled alone, before any coordinator ran to record it.
        for recording_id in record.get("recording_ids") or []:
            if recording_id in not_started and recording_id not in per_recording:
                per_recording[recording_id] = {
                    "run_id": None,
                    "status": JobStatus.CANCELLED.value,
                    "error": CANCELLED_BEFORE_START,
                }
        # Over the plan: a recording the coordinator never launched is listed as not run
        # (cancelled), so the run reads cancelled and `process retry` picks it up.
        record["status"] = roll_up_run_status(
            record.get("recording_ids") or [],
            per_recording,
            cancelled=True,
            unlaunched=(JobStatus.CANCELLED.value, _CANCELLED_FIRST),
        )
        record["per_recording"] = per_recording
        runs_store.write_run(self._dir, run_id, record)

    def _cancel_recording_of_run(
        self, module_id: str, recording_id: str, info: dict, *, cut_off: bool
    ) -> None:
        """Cancel the job of one recording of a processing run, and write how it ended
        into ``info``, the recording's entry of the run's ``per_recording``.

        Args:
            module_id: The run's module.
            recording_id: The recording.
            info: Its entry, which names the recording's own run (``run_id``).
            cut_off: A restart cut the recording off: its worker went with the restart,
                so its job says ``cut off by a restart, then cancelled``, not that the
                user stopped it.

        Raises:
            StillRunningError: its process could not be stopped.
            OSError, StoredFormatError: its files could not be read or written.
        """
        module = PROCESSING_MODULES.get(module_id)
        was_cut_off = cut_off and module is not None
        if was_cut_off:
            mark_cut_off_cancelled(
                experiment_store.recording_path(self._dir, recording_id)
                / module.output_path(info["run_id"]).rstrip("/")
            )
        info["status"] = self.get_recording(recording_id).cancel_run(
            module_id, info["run_id"]
        )
        if was_cut_off and info["status"] == JobStatus.CANCELLED.value:
            info["error"] = CUT_OFF_THEN_CANCELLED

    def _end_cut_off_recording_cancelled(self, run_id: str, recording_id: str) -> None:
        """One recording of a processing run that a restart cut off, cancelled alone
        while its run stays in the queue for the others (``Queue.cancel`` with a
        recording, once the queue was told).

        Its job and its entry in ``recording.yaml`` end ``cancelled``, saying that a
        restart cut it off. **No coordinator lives to copy that into the run's
        record** (the restart took it too), so it is written here: left ``running``
        there, the recording read as still going until a resume, and the coordinator
        of that resume settled it as cut off and ran it again. With a coordinator
        alive, the run's record is the coordinator's to write, as for a recording that
        runs.

        Raises:
            FileNotFoundError: the run's record is gone.
            StillRunningError: a process of the recording still lives and could not
                be stopped.
            OSError, StoredFormatError: its files could not be read or written.
        """
        record = runs_store.read_run(self._dir, run_id)
        info = (record.get("per_recording") or {}).get(recording_id)
        if record.get("status") not in ACTIVE_STATUSES or not isinstance(info, dict):
            return
        if info.get("status") not in ACTIVE_STATUSES or info.get("run_id") is None:
            return
        self._cancel_recording_of_run(
            record["module_id"], recording_id, info, cut_off=True
        )
        run_dir = runs_store.run_dir(self._dir, run_id)
        if coordinator_alive(
            run_dir, runs_store.read_coordinator_pid(self._dir, run_id)
        ):
            return
        # Read again, now that it is known that no coordinator writes the record.
        record = runs_store.read_run(self._dir, run_id)
        per_recording = record.get("per_recording") or {}
        if (per_recording.get(recording_id) or {}).get("run_id") != info["run_id"]:
            return
        per_recording[recording_id] = info
        record["per_recording"] = per_recording
        runs_store.write_run(self._dir, run_id, record)

    def cancel_model(self, model_id: str) -> None:
        """Stop an active model-training run (kill its worker), then record its real
        on-disk status — ``cancelled`` if killed, but ``complete`` if the worker
        actually finished (so a done run isn't mislabeled). No-op once terminal.
        Raises FileNotFoundError if the model doesn't exist."""
        mdir = models_store.model_dir(self._dir, model_id)
        record = models_store.read_model_yaml(mdir)  # FileNotFoundError if absent
        if record.get("status") not in ACTIVE_STATUSES:
            return
        cancel_run_dir(mdir)  # models/<id>/ is the run dir (job.json lives there)
        models_store.set_model_status(mdir, rundir.read_status(mdir).value)

    def stop_model(self, model_id: str) -> None:
        """Ask a training run to stop at its next epoch and **keep what it has**.

        The counterpart to :meth:`cancel_model`, and the reason the two exist separately: cancel
        force-kills after three seconds, which on a run whose epochs take minutes means the
        worker dies mid-epoch and never writes ``weights.best`` or ``metrics`` into the record.
        The checkpoint file is on disk and nothing references it.

        This only asks. The run stops at its next epoch boundary, runs its own completion path,
        and records the best weights it reached — which is what *"the metrics look good, stop
        here"* has to mean to be worth offering. The record's status stays as the worker leaves
        it (``complete``), because the run did finish, early.

        No-op once terminal.

        Raises:
            FileNotFoundError: the model does not exist.
            ValueError: the training waits in the job queue. The request would be there
                when it starts: it stopped after one epoch and read as complete.
        """
        mdir = models_store.model_dir(self._dir, model_id)
        record = models_store.read_model_yaml(mdir)  # FileNotFoundError if absent
        if record.get("status") not in ACTIVE_STATUSES:
            return
        if self._queue_lists("model", model_id) and not worker_alive(mdir):
            raise ValueError(
                f"{model_id} waits in the queue, so there is no epoch to stop after. "
                "Cancel it, or remove it from the queue."
            )
        request_stop(mdir)

    def cancel_dataset(self, dataset_id: str) -> None:
        """Stop an active dataset-export run (kill its worker), then record its real
        on-disk status (``cancelled`` if killed, ``complete`` if it finished). No-op
        once terminal. Raises FileNotFoundError if the dataset doesn't exist."""
        ddir = datasets_store.dataset_dir(self._dir, dataset_id)
        record = datasets_store.read_dataset_yaml(ddir)  # FileNotFoundError if absent
        if record.get("status") not in ACTIVE_STATUSES:
            return
        cancel_run_dir(ddir)
        datasets_store.set_dataset_status(ddir, rundir.read_status(ddir).value)

    # --- Reattach to a single-job run (§12/§16) ------------------------------ #
    # The four single-job run kinds differ only in where their record lives, so one table
    # drives every attach. Each entry is (run_dir, read_record, set_status); the run dir is
    # also the executor's, holding the job.json AttachedJobRun polls.
    _JOB_RUN_KINDS = {
        "analysis": (
            analysis_store.analysis_dir,
            analysis_store.read_analysis_yaml,
            analysis_store.set_analysis_status,
            analysis_store.discover_analyses,
        ),
        "dataset": (
            datasets_store.dataset_dir,
            datasets_store.read_dataset_yaml,
            datasets_store.set_dataset_status,
            datasets_store.discover_datasets,
        ),
        "model": (
            models_store.model_dir,
            models_store.read_model_yaml,
            models_store.set_model_status,
            models_store.discover_models,
        ),
        # `export_runs_store`, not `export_store` — the latter is the experiment *bundle*
        # (`storage/export.py`). Three different things want the word "export" in this package
        # and the run store is the newest of them, so it is the one that qualifies its name.
        "export": (
            export_runs_store.export_dir,
            export_runs_store.read_export_yaml,
            export_runs_store.set_export_status,
            export_runs_store.discover_exports,
        ),
    }

    def attach_job_run(self, kind: str, run_id: str) -> AttachedJobRun:
        """Reattach to a single-job run — a live one streams its worker's progress, a
        terminal one returns at once. Works from any process, after an app restart
        included: the worker is detached and its progress is on disk.

        ``kind`` is a key of ``_JOB_RUN_KINDS``. The typed wrappers below are what callers
        use; this is the shared body.

        **The runner modules are imported first, and that is not optional.** A progress event is
        rebuilt from ``job.json`` by tag, and every tag outside `core/dataclasses.py` — every
        analysis module's, and the export's — is registered as a side effect of importing the
        module that defines it. Reattaching without that raises ``unknown progress event type``
        the moment the first event is read. No test saw it because ``conftest``'s autouse
        ``_isolate_registries`` imports every runner into every test, so the registry is full in
        the suite and empty in a bare ``detail analysis attach``.
        """
        import_runner_modules(_PIPELINE_RUNNERS)
        run_dir_for, read_record, set_status, _discover = self._JOB_RUN_KINDS[kind]
        run_dir = run_dir_for(self._dir, run_id)

        def finalize(rdir: Path, status: str) -> None:
            # On success the runner writes the full record, with its own detail;
            # `reconciled_status` is what decides when the envelope overrides it.
            adopted = reconciled_status(read_record(rdir).get("status"), status)
            if adopted is not None:
                set_status(rdir, adopted, rundir.read_envelope(rdir).get("error"))

        return AttachedJobRun(
            run_dir,
            run_id,
            finalize,
            experiment_dir=self._dir,
            kind=_listing_kind(kind),
        )

    def attach_active_job_run(self, kind: str, run_id: str) -> AttachedJobRun | None:
        """An :class:`AttachedJobRun` when that run is still active, else ``None`` — so the
        GUI shows a live bar for a running one and a static record for a finished one. The
        single-job twin of :meth:`attach_active_run`."""
        if self.job_run_active(kind, run_id):
            return self.attach_job_run(kind, run_id)
        return None

    def job_run_active(self, kind: str, run_id: str) -> bool:
        """Whether that run's job is still working, whatever its record already claims.

        The record is usually enough. An **authored** run (§21) is the exception: its runner
        writes ``open`` before the work that ends the job, so for that stretch the record says
        "ready to interpret" while the job is still writing what interpreting reads. Believed,
        the run page built the workspace mid-fit and its tabs read an artifact that did not
        exist yet ("no behavior_output.yaml"). So an authored status is checked against the job
        envelope, which is the one place that knows the job has not finished.
        """
        run_dir_for, read_record, _set, _discover = self._JOB_RUN_KINDS[kind]
        run_dir = run_dir_for(self._dir, run_id)
        try:
            status = read_record(run_dir).get("status")
        except FileNotFoundError:
            return False
        if status in ACTIVE_STATUSES:
            return True
        if status not in AUTHORED_STATUSES:
            return False
        try:
            return rundir.read_status(run_dir).value in ACTIVE_STATUSES
        except (FileNotFoundError, KeyError, ValueError):
            return False

    def analysis_job_active(self, run_id: str) -> bool:
        """:meth:`job_run_active` for an analysis run."""
        return self.job_run_active("analysis", run_id)

    def attach_analysis_run(self, run_id: str) -> AttachedJobRun:
        """Reattach to an analysis run by id (§16)."""
        return self.attach_job_run("analysis", run_id)

    def attach_active_analysis_run(self, run_id: str) -> AttachedJobRun | None:
        """A handle for a still-active analysis run, else ``None`` (§16)."""
        return self.attach_active_job_run("analysis", run_id)

    def attach_dataset_run(self, dataset_id: str) -> AttachedJobRun:
        """Reattach to a dataset-export run by id (§12)."""
        return self.attach_job_run("dataset", dataset_id)

    def attach_active_dataset_run(self, dataset_id: str) -> AttachedJobRun | None:
        """A handle for a still-active dataset export, else ``None`` (§12)."""
        return self.attach_active_job_run("dataset", dataset_id)

    def attach_model_run(self, model_id: str) -> AttachedJobRun:
        """Reattach to a training run by id (§12)."""
        return self.attach_job_run("model", model_id)

    def attach_active_model_run(self, model_id: str) -> AttachedJobRun | None:
        """A handle for a still-active training run, else ``None`` (§12)."""
        return self.attach_active_job_run("model", model_id)

    def attach_export_run(self, run_id: str) -> AttachedJobRun:
        """Reattach to an export run by id (#354)."""
        return self.attach_job_run("export", run_id)

    def attach_active_export_run(self, run_id: str) -> AttachedJobRun | None:
        """A handle for a still-active export, else ``None`` (#354)."""
        return self.attach_active_job_run("export", run_id)

    # --- Analysis runs (§16) ------------------------------------------------ #

    def reconcile_job_runs(self) -> None:
        """Fold every still-active single-job run's real on-disk status back into its record
        on experiment open — the SIGKILL backstop for analysis, dataset, model and export
        runs alike (§12/§16), beside :meth:`reconcile_runs` for processing runs.

        Driven by ``_JOB_RUN_KINDS``, so a fifth kind inherits the backstop by adding a
        table entry. Without it a killed worker leaves a record reading ``running`` forever,
        which also cannot be deleted — every delete method refuses an active record.
        """
        import_runner_modules(_PIPELINE_RUNNERS)
        for kind, (_dir_for, _read, _set, discover) in self._JOB_RUN_KINDS.items():
            for run_id in discover(self._dir):
                self._reconcile_job_run(kind, run_id)

    def _reconcile_job_run(self, kind: str, run_id: str) -> bool:
        """Reconcile one single-job record against on-disk evidence; True if changed.

        The job envelope is the authority: ``reconciled_status`` says when its terminal
        status overrides the record's, and a record whose job is still nominally active but
        whose worker pid is gone is failed. A record with no envelope at all is left alone —
        that job was reserved but never submitted.

        Deliberately **not** gated on the record being ``pending`` / ``running``. An authored
        run (§21) writes ``open`` mid-job, so gating on an active record skipped exactly the
        runs that write a terminal-looking status before the work that justifies it — which is
        how a failed pose-clustering run went on reporting ``open`` through every surface.

        **The queue is asked first** (§6 *Reconcile on open and the attach backstops*): a
        job this computer's queue lists as unfinished is left alone. A ``pending`` job
        with no pid that no queue lists never started and never will: it is ``failed``,
        ``not in the queue``, in ``job.json`` and in the record, once ``job.json`` (the
        last file its launch wrote before its ``add``) is older than
        ``NOT_LISTED_AFTER_S``.

        **The reason the queue kept is copied** (§6 *What it starts*): a job that is
        about to be failed here, whose worker the scheduler could not start, is failed
        with the reason the queue kept for it, in place of ``not in the queue`` or of
        ``worker exited without completing``, and without the wait.

        **A stage's job of a listed distill run is left alone too.** A distill's
        labeling and training are a dataset and a model with jobs of their own, which
        no queue entry names. While the queue lists their distill run they are its to
        settle (:func:`_owner_listed`): between such a job's ``job.json`` and its
        worker's pid, and after a restart cut the distill off.
        """
        if not experiment_lock.held_here(self.dir):
            return False  # another computer's, or only being read (§6)
        run_dir_for, read_record, set_status, _discover = self._JOB_RUN_KINDS[kind]
        run_dir = run_dir_for(self._dir, run_id)
        try:
            record = read_record(run_dir)
        except dirscan.REPORTED_RECORD_ERRORS:
            # **A record we cannot parse is one we cannot reconcile**, and that is all it is.
            # This runs on every experiment open, so an exception here does not fail a run — it
            # makes the *experiment* impossible to open, and there is no way back to the record
            # from inside the app to fix it. One malformed file, written by a half-finished
            # write, a hand-edit, or a version that stored something this one cannot read, took
            # the whole project down.
            #
            # The isolation holds the read and nothing else (CLAUDE.md): the reconciliation
            # below is a verdict on the run, and must not be skipped for any reason except that
            # there is no record to pass a verdict on.
            return False
        record_status = record.get("status")
        try:
            status = rundir.read_status(run_dir)
        except (FileNotFoundError, KeyError, ValueError):
            return False
        adopted = reconciled_status(record_status, status.value)
        if adopted is None:
            if status.value not in ACTIVE_STATUSES:
                return False
            # The envelope still says the job is running. That is only believable while
            # the record is one the job is still writing — active, or an authored run
            # mid-projection.
            if record_status not in ACTIVE_STATUSES + AUTHORED_STATUSES:
                return False
        if adopted is not None and another_accounts(run_dir):
            # The job has ended: its worker wrote its last status. Whose queue it waited
            # in no longer matters, and that queue cannot be asked from here, where its
            # entry would never be seen to leave. (A copy of an experiment carries the
            # references of the queue its runs were made in, too.)
            set_status(run_dir, adopted, rundir.read_envelope(run_dir).get("error"))
            return True
        # From here on something may be written. A job the queue lists is the queue's to
        # settle, so it is asked first, and only here: not once for every finished run.
        if self._queue_lists(_listing_kind(kind), run_id):
            return False
        if _owner_listed(self._dir, kind, run_id):
            return False  # a stage of a distill run the queue lists
        if adopted is not None:
            set_status(run_dir, adopted, rundir.read_envelope(run_dir).get("error"))
            return True
        step_kind = STEP_KINDS[_listing_kind(kind)]
        pid = rundir.read_pid(run_dir)
        if pid is not None and not pid_alive(pid):
            # With the reason the queue kept, when its worker could not be started
            # again after a restart cut the job off.
            kept = not_started_reason(self._dir, step_kind, run_id, added_as(run_dir))
            reason = kept or "worker exited without completing"
            rundir.set_status(run_dir, JobStatus.FAILED, error=reason)
            set_status(run_dir, JobStatus.FAILED.value, reason)
            return True
        if pid is None and status is JobStatus.PENDING:
            # It waits, no queue lists it, and no worker ever started for it.
            ended = end_unstarted_job(
                run_dir, experiment_dir=self._dir, step_kind=step_kind, run_id=run_id
            )
            if ended is not None:
                status, reason = ended
                set_status(run_dir, status.value, reason)
                return True
        return False

    def reconcile_analysis_runs(self) -> None:
        """The analysis slice of :meth:`reconcile_job_runs` — kept because callers name it,
        and because a caller that only touched analysis should not sweep every kind."""
        import_runner_modules(_PIPELINE_RUNNERS)
        for run_id in analysis_store.discover_analyses(self._dir):
            self._reconcile_job_run("analysis", run_id)

    def reconcile_analysis_run(self, run_id: str) -> bool:
        """Reconcile one analysis run against its job envelope; ``True`` if the record moved.

        One ``job.json`` read, so a surface can afford it on the way into a run's page rather
        than trusting a record last reconciled when the experiment was opened. That gap is
        real: a run that fails *during* a session keeps its optimistic record until something
        sweeps, and the surface that shows it is exactly the one about to offer its results.
        """
        import_runner_modules(_PIPELINE_RUNNERS)
        return self._reconcile_job_run("analysis", run_id)

    def analysis_record_as_settled(self, run_id: str, record: dict) -> dict:
        """``record`` as settling it against its job envelope would leave it; writes nothing.

        For a reader that holds nothing (§15's read-only commands), which must still not
        report a run whose job failed as one somebody is working on: where
        ``reconciled_status`` says the envelope wins, the copy takes the envelope's status,
        and its error when it has one, as ``set_analysis_status`` would write them. Only that
        rule of :meth:`_reconcile_job_run`: whether a worker still marked running is alive is
        judged from its pid, by the computer that holds the experiment (§6).
        """
        run_dir = analysis_store.analysis_dir(self._dir, run_id)
        try:
            envelope = rundir.read_envelope(run_dir)
            job_status = JobStatus(envelope["status"]).value
        except (FileNotFoundError, KeyError, ValueError):
            return record
        adopted = reconciled_status(record.get("status"), job_status)
        if adopted is None:
            return record
        settled = {**record, "status": adopted}
        if envelope.get("error") is not None:
            settled["error"] = envelope["error"]
        return settled

    @property
    def analysis_runs(self) -> list[AnalysisRunRef]:
        """Analysis runs in the experiment (scans ``analysis/``)."""
        refs = []
        for rec in dirscan.read_each(
            analysis_store.discover_analyses(self._dir),
            lambda r: analysis_store.read_analysis_yaml(
                analysis_store.analysis_dir(self._dir, r)
            ),
        ):
            refs.append(
                AnalysisRunRef(
                    id=rec["id"],
                    module_id=rec.get("module_id", ""),
                    recording_ids=rec.get("recording_ids", []),
                    status=rec.get("status", "unknown"),
                    created_at=rec.get("created_at", ""),
                )
            )
        return refs

    # --- Export runs (#354) -------------------------------------------------- #

    @property
    def export_runs(self) -> list["ExportRunRef"]:
        """Every export run in the experiment (scans ``exports/``)."""
        refs = []
        for record in dirscan.read_each(
            export_runs_store.discover_exports(self._dir),
            lambda r: export_runs_store.read_export_yaml(
                export_runs_store.export_dir(self._dir, r)
            ),
        ):
            refs.append(
                ExportRunRef(
                    id=record["id"],
                    subject_kind=record.get("subject_kind", ""),
                    subject_id=record.get("subject_id", ""),
                    target_ids=list(record.get("target_ids") or []),
                    status=record.get("status", "unknown"),
                    created_at=record.get("created_at", ""),
                    folder=record.get("folder", ""),
                    destination=dict(record.get("destination") or {}),
                )
            )
        return refs

    def export_record(self, run_id: str) -> dict:
        """The full record for one export run (for detail views)."""
        return export_runs_store.read_export_yaml(
            export_runs_store.export_dir(self._dir, run_id)
        )

    def run_export(
        self,
        subject_kind: str,
        subject_id: str,
        target_ids: Sequence[str],
        parent: Path | str,
        *,
        scope=None,
        **options,
    ) -> "ExportRun":
        """Export ``target_ids`` from a subject into a new folder under ``parent``, as a run.

        **One request is one run**, however many targets it covers: they share a destination
        folder and a manifest because that is what was asked for once. The targets become the
        run's units.

        ``parent`` is resolved to a machine-local alias (`storage/roots.py`) before it reaches
        the job: everything in a job lands in the run record via ``runners.job_params``, a record
        is ``.yaml``, and an absolute path in one would make ``experiment.export`` refuse this
        experiment permanently (Tenet 6).

        The folder name is minted here rather than in the worker so a surface can say where the
        files are going before the run starts.

        Raises:
            ExportError: if a target is unknown, cannot run for this subject, or the request is
                one ``exporters.check_request`` refuses (a target twice, a scope a target does
                not take, a cluster or frame range the subject does not have, a clip ``size``
                outside ``clip_render.CLIP_SIZE_RANGE``).
            ValueError: if ``options["theme"]`` is not a chart theme (``light`` / ``dark``).
            CodeChangedError: Detail's code changed since this process started;
                restart Detail to start new runs.
            CodeCopyError: The run's copy of Detail's code could not be made.
            QueueRefusedError: The queue on this computer refused the run (an older
                Detail's scheduler is still finishing its work). Nothing is left of
                this launch.
            QueueNotAnsweringError: The run was added and the queue has not answered
                yet. It starts once the queue answers: do not add it again.
        """
        experiment_lock.require_experiment_lock(self.dir)
        codefiles.require_unchanged()  # before any check: cheap, and nothing is written
        from detail.api import exporters
        from detail.pipeline.export_run import EXPORT_ROOTS_KEY
        from detail.storage import roots

        import_runner_modules(_PIPELINE_RUNNERS)
        subject = exporters.ExportSubject(subject_kind, self._dir, subject_id)
        targets = [exporters.target(subject_kind, t) for t in target_ids]
        for target in targets:
            reason = exporters.unavailable_reason(target, subject)
            if reason is not None:
                raise exporters.ExportError(
                    f"cannot export {target.label.lower()}: {reason}"
                )
        self._check_export_recordings(subject, scope)
        exporters.check_request(subject, targets, scope, options)
        if options.get("theme") is not None:
            from detail.core.chart_theme import theme as chart_theme

            # Refused here, where the caller can see it, rather than in the worker minutes later
            # as a failed run.
            chart_theme(options["theme"])

        parent = Path(parent).expanduser()
        parent.mkdir(parents=True, exist_ok=True)
        alias = roots.resolve_or_register(EXPORT_ROOTS_KEY, parent)
        rel = parent.resolve().relative_to(
            roots.root(EXPORT_ROOTS_KEY, alias).resolve()
        )

        # What the run will read: the run, the analysis run or the recording it
        # exports from.
        inputs = _export_inputs(subject_kind, subject_id)
        # The copy is taken once the launch has passed its checks, and before its first
        # write in the experiment: a refused launch makes none (§6 *A run keeps its
        # code*).
        with code_copies.for_launch() as code:
            experiment_store.require_features(self._dir, _scope_dict(scope), options)
            run_id = export_runs_store.reserve_export_id(self._dir)
            job = ExportJob(
                job_id=run_id,
                subject_kind=subject_kind,
                subject_id=subject_id,
                target_ids=[t.id for t in targets],
                destination={"root": alias, "rel": rel.as_posix()},
                folder=exporters.folder_name(subject),
                created_at=utc_timestamp(),
                scope=_scope_dict(scope),
                options=dict(options),
            )
            # Written before submit so the run is discoverable while it runs, and so the runner's
            # completion write is always last — the worker can finish before this returns.
            rdir = export_runs_store.export_dir(self._dir, run_id)
            export_runs_store.write_export_yaml(
                rdir,
                {
                    "id": run_id,
                    "subject_kind": subject_kind,
                    "subject_id": subject_id,
                    "target_ids": [t.id for t in targets],
                    "folder": job.folder,
                    "destination": dict(job.destination),
                    "params": job_params(job),
                    "status": JobStatus.PENDING.value,
                    "created_at": job.created_at,
                },
            )
            executor = self._queue_job(
                job,
                QueueEntrySpec(
                    experiment_dir=self._dir,
                    record_kind="export",
                    run_id=run_id,
                    label="export",
                    gpus_wanted=0,
                    allowed_gpus=gpus.allowed_gpus(None),
                    inputs=inputs,
                ),
                code=code,
                undo=lambda: export_runs_store.delete_export(self._dir, run_id),
            )
        return ExportRun(ExecutorRunHandle(executor, run_id), self, run_id)

    def _check_export_recordings(self, subject, scope) -> None:
        """Refuse a recordings scope that names something this export does not span.

        Refused here, where the caller can see it, rather than writing an empty folder: a
        misspelt id on a large run would otherwise read as "nothing to write". Only a run
        or analysis run has a set of recordings to choose between; for anything else the one
        thing a scope may name is the subject's own recording.
        """
        from detail.api import exporters

        if scope is None or not scope.recording_ids:
            return
        if subject.kind in ("run", "analysis_run"):
            known = set(exporters.recordings_of(subject))
            unknown = [r for r in scope.recording_ids if r not in known]
            if unknown:
                raise exporters.ExportError(
                    f"{', '.join(unknown)} is not one of the recordings in this "
                    f"{subject.kind.replace('_', ' ')} ({len(known)}: "
                    f"{', '.join(sorted(known)[:6])}{', ...' if len(known) > 6 else ''})"
                )
            return
        if subject.kind == "recording" and set(scope.recording_ids) <= {subject.id}:
            return
        raise exporters.ExportError(
            f"a {subject.kind.replace('_', ' ')} export has no recordings to choose between; "
            "choose recordings when exporting a run or an analysis run"
        )

    def estimate_export(
        self,
        subject_kind: str,
        subject_id: str,
        target_ids: Sequence[str],
        parent: Path | str | None = None,
        *,
        scope=None,
        **options,
    ):
        """How big an export would be and how long it would take, without writing it.

        The same arguments as :meth:`run_export`, and the answer is what the Export dialog and
        ``detail export run`` show before they start: an :class:`exporters.ExportEstimate`, one
        entry per target plus the free space on ``parent``'s drive. A video target times a few
        dozen frames on this machine to answer (about a second); everything else reads sizes and
        row counts from disk.

        Raises:
            ExportError: if a target is unknown, ``scope`` names a recording the export does
                not span, or the request is one ``exporters.check_request`` refuses.
        """
        from detail.api import exporters

        subject = exporters.ExportSubject(subject_kind, self._dir, subject_id)
        targets = [exporters.target(subject_kind, t) for t in target_ids]
        scope = scope or exporters.ExportScope()
        self._check_export_recordings(subject, scope)
        exporters.check_request(subject, targets, scope, options)
        return exporters.estimate(
            subject, targets, scope=scope, parent=parent, **options
        )

    def cancel_export(self, run_id: str) -> None:
        """Stop an active export run. No-op once terminal.

        Raises:
            FileNotFoundError: If the run doesn't exist.
        """
        rdir = export_runs_store.export_dir(self._dir, run_id)
        record = export_runs_store.read_export_yaml(rdir)
        if record.get("status") not in ACTIVE_STATUSES:
            return
        cancel_run_dir(rdir)
        export_runs_store.set_export_status(rdir, rundir.read_status(rdir).value)

    def delete_export(self, run_id: str) -> None:
        """Delete an export run's record. Blocked while it is still active.

        Deletes the record, never the exported files: those are in the user's own folder,
        outside the experiment, and forgetting a run is not a request to delete its output.
        """
        record = export_runs_store.read_export_yaml(
            export_runs_store.export_dir(self._dir, run_id)
        )
        if record.get("status") in ACTIVE_STATUSES:
            self._refuse_while_queued("export", run_id)
            raise ValueError(
                f"export run {run_id!r} is still {record.get('status')}; cancel it first"
            )
        export_runs_store.delete_export(self._dir, run_id)

    def analysis_record(self, run_id: str) -> dict:
        """The full ``analysis.yaml`` for one analysis run (for detail views)."""
        return analysis_store.read_analysis_yaml(
            analysis_store.analysis_dir(self._dir, run_id)
        )

    def analysis_run_dir(self, run_id: str) -> Path:
        """The on-disk output directory for an analysis run (``analysis/<run_id>/``)
        — for opening it in a file manager."""
        return analysis_store.analysis_dir(self._dir, run_id)

    def location_plots(self, run_id: str) -> "LocationPlots":
        """Plots of a completed location-export run (DESIGN_PLAN §16 "Location plots"): its
        animals' paths, occupancy, speed and body, drawn from the run's own CSVs.

        Returns:
            A ``LocationPlots``: ``build(view)`` for a ``PlotSpec``, ``export(view, stem)``
            for files.

        Raises:
            ValueError: The run is not a location export, or has no completed recording.
        """
        from detail.api.location_plots import LocationPlots

        return LocationPlots(self, run_id)

    def run_analysis(self, module_id: str, config: dict) -> AnalysisRun:
        """Launch an experiment-scoped analysis run (§16): one module over a selection
        of recordings, producing artifacts in ``analysis/<run_id>/``. A single
        executor job (not a per-recording fan-out). Returns a run handle.

        Raises:
            ValueError: If the module is unknown or config validation fails.
            CodeChangedError: Detail's code changed since this process started;
                restart Detail to start new runs.
            CodeCopyError: The run's copy of Detail's code could not be made.
            QueueRefusedError: The queue on this computer refused the run (an older
                Detail's scheduler is still finishing its work). Nothing is left of
                this launch.
            QueueNotAnsweringError: The run was added and the queue has not answered
                yet. It starts once the queue answers: do not add it again.
        """
        experiment_lock.require_experiment_lock(self.dir)
        codefiles.require_unchanged()  # before any check: cheap, and nothing is written
        import_runner_modules(_PIPELINE_RUNNERS)
        module = ANALYSIS_MODULES.get(module_id)
        if module is None:
            raise ValueError(f"unknown analysis module: {module_id!r}")
        config = module.validate(self._dir, dict(config))
        # What the queue needs of the run, read off its checked config.
        compute = config.get("compute")
        if isinstance(compute, dict):
            compute = ComputeTarget.from_dict(compute)
        allowed = gpus.allowed_gpus(compute)
        gpus_wanted = module.gpus_wanted(config)
        inputs = _unique(_analysis_inputs(module, config))
        # The copy is taken once the launch has passed its checks, and before its first
        # write in the experiment: a refused launch makes none (§6 *A run keeps its
        # code*).
        with code_copies.for_launch() as code:
            experiment_store.require_features(self._dir, config)
            run_id = analysis_store.reserve_analysis_id(self._dir)
            job = module.build_job(run_id, config)
            # An initial record so the run is discoverable while it runs, written
            # *before* submit so the runner's completion write (full record) is always
            # last — never clobbered by this one (the worker can finish fast).
            adir = analysis_store.analysis_dir(self._dir, run_id)
            adir.mkdir(parents=True, exist_ok=True)
            analysis_store.write_analysis_yaml(
                adir,
                {
                    "id": run_id,
                    "module_id": module_id,
                    "recording_ids": config.get("source_recording_ids", []),
                    "status": JobStatus.PENDING.value,
                    "created_at": utc_timestamp(),
                },
            )
            # run_dir = analysis/<run_id>/; job.json is written there
            executor = self._queue_job(
                job,
                QueueEntrySpec(
                    experiment_dir=self._dir,
                    record_kind="analysis",
                    run_id=run_id,
                    label=module_id,
                    gpus_wanted=gpus_wanted,
                    allowed_gpus=allowed,
                    inputs=inputs,
                ),
                code=code,
                undo=lambda: analysis_store.delete_analysis(self._dir, run_id),
            )
        return AnalysisRun(ExecutorRunHandle(executor, run_id), self, run_id)

    def run_comparison(self, config, *, progress=None, stop_check=None):
        """Run a §24 comparison — group statistics across recording metadata — and save it."""
        from detail.api.comparison import run_comparison

        return run_comparison(self, config, progress=progress, stop_check=stop_check)

    def get_comparison(self, comparison_id: str):
        """Handle for an existing comparison in this experiment."""
        from detail.api.comparison import Comparison

        return Comparison(self, comparison_id)

    def measures(self, run_id: str):
        """The §23 measures of one analysis run's behavior artifact (§19)."""
        from detail.api.measures import Measures

        return Measures(self, run_id)

    @property
    def comparisons(self) -> list:
        """The saved comparisons of this experiment that can be read.

        One whose record is damaged, or was made by a newer Detail, is left out like any
        other listing's unreadable row (``dirscan.read_each``) and returned by
        :meth:`unreadable_entries`: every caller reads each handle's record next, so one
        unreadable comparison would otherwise stop the list, the page and the rail.
        """
        from detail.api.comparison import Comparison
        from detail.storage import comparisons as comparisons_store

        def read(comparison_id: str) -> dict:
            comparisons_store.read_comparison_yaml(
                comparisons_store.comparison_dir(self._dir, comparison_id)
            )
            return {"id": comparison_id}

        readable = dirscan.read_each(
            comparisons_store.discover_comparisons(self._dir), read
        )
        return [Comparison(self, record["id"]) for record in readable]

    #: Which handle an authored module's runs are reached through (§21). One table rather than a
    #: copy per caller: the GUI, the CLI and the comparison path all need it, and three parallel
    #: dicts is how the fourth authored module gets forgotten by one of them.
    _AUTHORED_RUN_ACCESSORS = {
        "temporal_clustering": "temporal_clustering_run",
        "query": "query_run",
    }

    def authored_run(self, run_id: str):
        """The §21 handle for an authored run, or ``None`` if this run is not one.

        A computed run (a location export, an eval) has no authored state and pins nothing, so it
        has no handle of this kind — the caller shows no snapshot surface rather than an empty one.
        """
        try:
            record = self.analysis_record(run_id)
        except (FileNotFoundError, KeyError):
            return None
        accessor = self._AUTHORED_RUN_ACCESSORS.get(record.get("module_id"))
        if accessor is None:
            return None
        try:
            return getattr(self, accessor)(run_id)
        except (KeyError, ValueError, FileNotFoundError):
            return None

    def comparisons_using(self, run_id: str) -> dict[str, list[str]]:
        """``{snapshot_id: [comparison_id, ...]}`` for one analysis run's pinned artifacts.

        **Derived, never stored.** A snapshot records why it was taken but not what consumed it:
        an export has no stable identifier to keep (its path lies outside the experiment, and an
        absolute path in an experiment file is a hard rule), and a comparison id does not exist
        until after the pin. So the link is read back off the consumers, which is also the §21 rule
        that a fact checkable from the store gets no second writer.

        One pass over ``comparisons/``, which holds tens of records in a real experiment rather
        than thousands. Records written before ``source_snapshot`` existed carry none and are
        skipped rather than guessed at.
        """
        from detail.storage import comparisons as comparisons_store

        out: dict[str, list[str]] = {}
        for cid in comparisons_store.discover_comparisons(self._dir):
            try:
                record = comparisons_store.read_comparison_yaml(
                    comparisons_store.comparison_dir(self._dir, cid)
                )
            except dirscan.UNREADABLE_RECORD_ERRORS:
                continue  # a half-written or foreign folder is not a comparison
            if not isinstance(record, dict) or record.get("source_run_id") != run_id:
                continue
            snapshot = record.get("source_snapshot")
            if snapshot:
                out.setdefault(str(snapshot), []).append(cid)
        return out

    def delete_comparison(self, comparison_id: str) -> None:
        """Delete a comparison and everything it wrote, exports included.

        Raises:
            FileNotFoundError: no comparison with that id.
        """
        from detail.storage import comparisons as comparisons_store

        if comparison_id not in comparisons_store.discover_comparisons(self._dir):
            raise FileNotFoundError(
                f"no comparison {comparison_id!r} in {self._dir}; "
                f"have {comparisons_store.discover_comparisons(self._dir)}"
            )
        comparisons_store.delete_comparison(self._dir, comparison_id)

    def query_run(self, run_id: str):
        """Reopen an existing §20 Query run as a ``QueryRun`` handle (no active search job) —
        for calibrating a cutoff, naming a behavior, or exporting the artifact.

        The way a searched run is reached to be calibrated: the search leaves the run ``open``
        rather than ``complete``, and the whole of calibration happens through this handle.
        """
        from detail.api.query import QueryRun

        self._require_analysis_run(run_id, "query")
        return QueryRun(None, self, run_id)

    def temporal_clustering_run(self, run_id: str):
        """Reopen an existing §22 temporal-clustering run as a ``TemporalClusteringRun`` handle
        (no active fit job) — for choosing a granularity, naming clusters, or exporting.

        The way a fitted run is reached to be interpreted: the fit leaves the run ``open`` rather
        than ``complete``, and the whole of interpretation happens through this handle.
        """
        from detail.api.temporal_clustering import TemporalClusteringRun

        self._require_analysis_run(run_id, "temporal-clustering")
        return TemporalClusteringRun(None, self, run_id)

    def _require_analysis_run(self, run_id: str, kind: str) -> None:
        """Refuse a run id that names no analysis run, before a handle is built on it.

        Raises:
            UserInputError: no ``analysis/<run_id>/analysis.yaml`` in this experiment.
        """
        adir = analysis_store.analysis_dir(self._dir, run_id)
        if not (adir / analysis_store.ANALYSIS_FILENAME).is_file():
            raise UserInputError(
                f"no {kind} run {run_id!r} in this experiment; `detail analysis list` "
                "shows its runs"
            )

    def cancel_analysis(self, run_id: str) -> None:
        """Stop an active analysis run (kill its worker), then record its real
        on-disk status (``cancelled`` if killed, ``complete`` if it finished). No-op
        once terminal. Raises FileNotFoundError if the run doesn't exist."""
        adir = analysis_store.analysis_dir(self._dir, run_id)
        record = analysis_store.read_analysis_yaml(adir)  # FileNotFoundError if absent
        if record.get("status") not in ACTIVE_STATUSES:
            return
        cancel_run_dir(adir)
        analysis_store.set_analysis_status(adir, rundir.read_status(adir).value)

    def delete_analysis(self, run_id: str) -> None:
        """Delete an analysis run (its ``analysis/<run_id>/`` directory).

        A *completed* analysis run is self-contained (it copied the derived values
        into its own CSVs), so it never blocks deleting its source runs — the
        analogue of the dataset/model lineage-dangle. Blocked only while the run is
        still active, or while queued work reads it (an export of it; §6 *What waits is
        protected from deletion*).

        Raises:
            FileNotFoundError: If no such analysis run exists.
            ValueError: If the run is still active, or queued work reads it.
        """
        record = analysis_store.read_analysis_yaml(  # FileNotFoundError if absent
            analysis_store.analysis_dir(self._dir, run_id)
        )
        if record.get("status") in ACTIVE_STATUSES:
            self._refuse_while_queued("analysis_run", run_id)
            raise ValueError(
                f"analysis run {run_id!r} is still active — cancel it first"
            )
        refuse_if_read(
            f"analysis run {run_id}",
            queued_readers(self.dir, run=("analysis", run_id)),
        )
        analysis_store.delete_analysis(self._dir, run_id)

    # --- Credentials and model install (Section 5) -------------------------- #
    def set_hf_token(self, token: str) -> str:
        """Validate and store the Hugging Face token; return the account name.

        Writes the machine-global ``~/.config/detail/credentials.yaml`` (not
        experiment state), exposed here as the single API boundary (Tenet 2).
        """
        return credentials.set_hf_token(token)

    # Models are machine-global (§5) — these delegate to the experiment-free
    # ``api.models`` catalog (the GUI's top-level Models tab uses it directly).
    def check_model_access(
        self, model_id: str, variant: str | None = None
    ) -> ModelReadiness:
        """Proactive readiness for a model — drives 'set up access' UI states."""
        return api_models.model_readiness(model_id, variant)

    def install_model(
        self,
        model_id: str,
        progress_cb: Callable[[InstallProgress], None] | None = None,
        *,
        variant: str | None = None,
    ) -> None:
        """Ensure a model's weights are present; raises ModelNotReadyError if blocked.

        ``variant`` picks the size — each is a separate download (§5)."""
        api_models.install_model(model_id, progress_cb, variant=variant)

    def import_model(
        self,
        weights_path: Path | str,
        *,
        family: str | None = None,
        skeleton=None,
        name: str | None = None,
        made_by: str | None = None,
        description: str | None = None,
        notes: str | None = None,
        preview: Path | str | None = None,
    ) -> str:
        """Import an external checkpoint into the machine-global catalog — usable in *any*
        experiment. A pose checkpoint lands as a keypoint model and needs ``skeleton`` (a
        preset, library id or skeleton YAML) that fits it; see
        :func:`detail.api.models.import_model`. Optional ``made_by`` / ``description`` /
        ``notes`` / ``preview`` are stored as catalog metadata (§12). Returns the assigned
        id."""
        return api_models.import_model(
            weights_path,
            family=family,
            skeleton=skeleton,
            name=name,
            made_by=made_by,
            description=description,
            notes=notes,
            preview=preview,
        )

    @property
    def imported_models(self) -> list[ImportedModelRef]:
        """The machine-global imported models (shared across all experiments)."""
        return api_models.imported_models()

    def remove_imported_model(self, model_id: str) -> None:
        """Delete a machine-global imported model (raises if absent, and while queued
        work of any experiment will use it)."""
        api_models.remove_imported_model(model_id)
