"""The table of formats: one line per kind of file Detail stores (``DESIGN_PLAN.md`` §2).

Every copy of Detail in a lab reads the same experiment, so what a writer writes is read by
copies older and newer than itself. This module is the one place that says, for each kind of
file: where it lives, which format number it carries (or that it carries none yet), which code
writes and reads it, which of its parts hold someone else's members, and every shape it has
had. It does not list the members a file may hold: a reader reads past a member it does not
know and a rewrite keeps it, and a change an older reader would misread raises the format's
number (``DESIGN_PLAN.md`` §2 *Members this Detail does not know*). The saved shape of each :class:`ShapeChange` is
``tests/stored_samples/shapes/<format>/<number>.<revision>.json``, generated from a stored
sample set and never written by hand.

A line changes only in the change that alters what its writer writes (skill
``change-a-stored-format``). ``tests/storage/test_formats.py`` holds the table well formed;
``scripts/check_stored_samples.py`` fails while a writer and the table disagree.

This module imports nothing from ``detail``, so any module, ``core/`` included, can import
it. Writers and readers are named by dotted strings (``"package.module:name"``) and never
imported here.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field

#: The roots a place is written from.
ROOTS = (
    "experiment",
    "config_dir",
    "model_cache",
    "preview_cache",
    "workspace",
    "export_folder",
    "user_file",
    # This computer's copies of Detail's code (`storage/code_copies.py`): the default
    # folder is inside `config_dir`, and a path under it is placed from here.
    "code_copies",
)

#: Kinds whose files have a shape (``storage/format_shapes.py``); a folder's is its record's.
SHAPED_KINDS = ("yaml", "json", "jsonl", "csv", "zarr", "npz", "folder")
#: Kinds that are listed and never parsed as a format of Detail's.
UNSHAPED_KINDS = ("media", "text", "marker", "external")
#: Kinds read and written through the record doorway.
RECORD_KINDS = ("yaml", "json")
#: Kinds matched by the path of a folder; every file under it belongs to the line.
FOLDER_KINDS = ("zarr", "folder")


@dataclass(frozen=True)
class ShapeChange:
    """One shape a format has had.

    ``raises`` has no default: whoever records a change says whether an older Detail would
    misread a file of this shape (``True``, on the first shape of a new number) or can read
    past what was added (``False``). Nothing else refuses a file for an addition
    (``DESIGN_PLAN.md`` §2 *Members this Detail does not know*).
    """

    number: int
    revision: int
    change: str
    raises: bool
    old_meaning: str = ""
    sample_set: str = ""


#: What a marker's condition can test of a member: that it is there, that it is not, that
#: it holds one value, or that it holds a value that says something (not null, and not an
#: empty list, mapping or text), for a key a later writer still writes, as ``null``.
CONDITION_TESTS = ("has", "lacks", "equals", "set")

#: The part that is the folder a record file is in, for a form told apart by what lies
#: beside the file (an experiment's ``sessions/``); its member is a folder name or a glob,
#: and its tests are ``has`` and ``lacks``. A zarr group is never tested this way: its
#: check reads nothing beyond the group's own ``zarr.json``, whose attributes are its
#: part ``""``.
FOLDER_PART = "<folder>"


@dataclass(frozen=True)
class Condition:
    """One test a pre-release marker makes of a file or an entry."""

    part: str
    test: str  # one of CONDITION_TESTS
    member: str
    value: object = None


@dataclass(frozen=True)
class PreReleaseMarker:
    """How a form written only before the first release is told apart."""

    number: int
    scope: str  # "file" | "entry"
    when: tuple[Condition, ...]
    what: str


@dataclass(frozen=True)
class Format:
    """One kind of file Detail stores."""

    name: str
    title: str
    noun: str
    kind: str
    places: tuple[tuple[str, str], ...]
    current: int = 1
    numbered: bool = True
    numbered_by: str = ""
    writer: str = ""
    readers: tuple[str, ...] = ()
    spec: str = ""  # the DESIGN_PLAN.md section that describes it, by number
    rewritten: bool = False
    cache: bool = False
    in_run_folder: bool = False
    remainder: bool = False
    # A part whose member names are someone else's (a user's columns, ids), with whose:
    # a saved shape does not list them.
    open: Mapping[str, str] = field(default_factory=dict)
    # Members of an open part that are Detail's own, which its saved shape does list.
    named: Mapping[str, frozenset[str]] = field(default_factory=dict)
    # Lists read one entry at a time, so an entry with a pre-release form costs only itself.
    entry_lists: tuple[str, ...] = ()
    dims: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    # A column, or a record member by its dotted path, to its type: "str", "null|str".
    column_types: Mapping[str, str] = field(default_factory=dict)
    shapes: tuple[ShapeChange, ...] = ()
    pre_release: tuple[PreReleaseMarker, ...] = ()


@dataclass(frozen=True)
class ExperimentFeature:
    """One feature that raises the experiment's number (``DESIGN_PLAN.md`` §3 *Old data*).

    A copy of Detail older than ``v1.1.0`` reads a file holding the feature and does the
    wrong thing with it, without an error. So the experiment's ``config.yaml`` goes to 2
    before the first such file is written, and every copy that reads only 1 refuses the
    experiment whole.
    """

    id: str  # "compound_prompt"
    label: str  # what a user would call it
    stored: str  # where it is stored
    why: str  # what a copy older than v1.1.0 does with it, with file:line
    owner: str  # the feature that adds it
    raised_by: str  # the call that raises the number before the first file holding it
    detector: str  # "module:function": does a stored body hold it? (for the file check)


#: The features that raise the experiment's number. Each feature that stores something an
#: older copy would misread adds its row and its case in
#: ``core/stored_features.job_features``, in the change that adds the feature. Every launch
#: already passes what it is about to write to ``storage/experiment.require_features``,
#: which raises the number for each feature the detector finds.
EXPERIMENT_FEATURES: dict[str, ExperimentFeature] = {
    "compute_field": ExperimentFeature(
        id="compute_field",
        label='the GPU choice "any free GPU"',
        stored="a compute block that holds `any_free_gpu`, in any record that stores one",
        why=(
            "a copy older than v1.1.0 builds a ComputeTarget with `cls(**d)` and stops "
            "with a TypeError on the key (detail/core/dataclasses.py:339 at 5f632dc, the "
            "last change before v1.1.0)"
        ),
        owner="#281",
        raised_by="detail.storage.experiment:require_features",
        detector="detail.core.stored_features:job_features",
    ),
}


@dataclass(frozen=True)
class MayWrite:
    """One kind of file the app may write in a run folder after the run's own outputs.

    ``pattern`` is matched against the file's path from the run folder (``*`` crosses
    folders). ``keys`` lists what a ``keys`` entry may change, as dotted paths where ``*``
    stands for any one key. An entry whose ``how`` starts with ``at start`` describes what
    starting a run again changes, and permits no change to a test that starts no run.
    """

    pattern: str
    how: str
    why: str
    keys: tuple[str, ...] = ()


# --------------------------------------------------------------------------------------
# The initial rows, as of v1.0.0.
# --------------------------------------------------------------------------------------

_SET = "v1.0.0"
_R = "recordings/{recording}"
_A = "analysis/{run}"
_AS = "analysis/{run}/snapshots/{snapshot}"

_FIRST = (
    ShapeChange(1, 1, "The shape at the first release.", raises=False, sample_set=_SET),
)
#: The set #184 (the pre-release clean-up) carries: what changed after v1.1.0.
_SET_V111 = "v1.1.1"
#: A clustering state, its snapshots and its artifact stopped writing the cluster count a
#: pre-release run was read at, and the names it stored per count (#185). Every released run
#: holds `granularity: null` and `names_by_granularity: {}`, which an older reader takes as
#: absent, so the number stays.
_NO_GRANULARITY = (
    *_FIRST,
    ShapeChange(
        1,
        2,
        "No `granularity` and no `names_by_granularity`: only a pre-release Detail set them.",
        raises=False,
        old_meaning="`granularity: null` and `names_by_granularity: {}`, which say nothing",
        sample_set=_SET_V111,
    ),
)
_PARTIAL_STATUS = (
    "`partial`, written on a stopped run before the fix, reads as not complete"
)
#: The commit Detail ran from, or null where it does not run from a git checkout (an
#: installed copy): the computer's, so a line with a provenance block states its type.
_PROVENANCE_TYPES = {"provenance.code_sha": "null|str"}


def _old(what: str, *when: Condition, scope: str = "file") -> PreReleaseMarker:
    """A form only a Detail from before the first release (2026-11-11) wrote, at number
    1. The rows and how each was checked against the release are #185's."""
    return PreReleaseMarker(number=1, scope=scope, when=when, what=what)


_C = Condition
_PER_TRACK_DETECT = (
    "a keypoint detect run in the per-track layout, from before 2026-10-21"
)
_PER_TRACK_TRACK = "a keypoint track run made from a per-track keypoint detect run"
_DOWNSAMPLED = "a run made on downsampled video, a stage removed before the release"
_OLD_NODE_CACHE = "a node cache from before every node listed its clips"


def _names_before_ids(part: str, *per_node: Condition) -> tuple[PreReleaseMarker, ...]:
    """A clustering state's names from before labels had ids, for the state at ``part``.

    On two lines: the run's own state, and the copy of it a snapshot keeps, which a
    snapshot's view reads with the state's own reader. ``per_node`` adds to the per-node
    form's conditions where ``lacks`` alone would hold for a state that is not one: a
    snapshot pinned without its run's state keeps ``state: {}``, and a Query run's state
    has no labels.
    """
    return (
        _old(
            "names stored per node, from before labels had ids",
            *per_node,
            _C(part, "lacks", "labels"),
            _C(part, "lacks", "node_labels"),
        ),
        _old(
            "names stored per cluster count, from before labels had ids",
            _C(part, "set", "names_by_granularity"),
        ),
        _old(
            "names stored at one cluster count, from before labels had ids",
            _C(part, "set", "granularity"),
        ),
        _old(
            "names stored at one cluster count, from before labels had ids",
            _C(part, "set", "names"),
        ),
    )


#: ``recording.yaml``'s lists that are read one entry at a time
#: (``storage/recording.run_entries``): a run or a stream entry with a pre-release form
#: costs that run or that stream, never the recording (``DESIGN_PLAN.md`` §3 *One
#: unreadable item*).
_RECORDING_ENTRY_LISTS: tuple[str, ...] = (
    "detection_runs",
    "tracking_runs",
    "embedding_runs",
    "keypoint_detect_runs",
    "keypoint_track_runs",
    "streams",
)


#: The experiment lock's two files (``DESIGN_PLAN.md`` §6, *The experiment lock*). Every
#: copy of Detail on every computer sharing the drive reads them, old and new, so every
#: part is open and their number never goes up: a key a newer copy adds must never lock an
#: older copy out of its own experiment. Neither raises the experiment's number; a copy
#: installed before the lock does not know the folder.
_LOCK_OPEN = (
    "read by every copy of Detail sharing the drive, old and new; a key one does not know "
    "is ignored and kept"
)
#: The first set built with the lock, as the test suite's own computer left them
#: (``scripts/build_stored_samples.py``, ``SAMPLE_COMPUTER_ENV``).
_SET_V120 = "v1.2.0"
_LOCK_FIRST = (
    ShapeChange(
        1, 1, "The shape when the lock was added.", raises=False, sample_set=_SET_V120
    ),
)


#: The files of the copies of Detail's code a run's processes start from (§6 *A run keeps
#: its code*). The set this feature's last part builds is the first to hold them.
_SET_V130 = "v1.3.0"
_CODE_OPEN = (
    "read by every Detail on this computer, old and new; the file changes only by "
    "addition, and a key a reader does not know is ignored"
)
_CODE_FIRST = (
    ShapeChange(
        1,
        1,
        "The shape when runs began to keep their code.",
        raises=False,
        sample_set=_SET_V130,
    ),
)


#: The job queue's files (§6 *The job queue*), all in this computer's config folder and
#: none in an experiment. ``queue.json`` and a request file pass between processes that
#: run different copies of Detail: each run starts from its own copy, and the scheduler
#: from the copy of the run that started it. So they change only by adding, every part of
#: them is open, and their number never goes up for an addition. The level under the top
#: is named too (``.*`` is how a value of an open top level is spelled): its keys are
#: request ids under ``answers``, and a request's ``body`` differs with its kind. With
#: every part open a saved shape lists no member by name, so no member's type can be
#: stated on these lines (``column_types``).
_QUEUE_DIR = "queue/{computer}"
_QUEUE_OPEN = (
    "passed between processes that run different copies of Detail; the file changes "
    "only by adding, and a key a reader does not know is ignored and kept, at every level"
)
#: The first set that holds the job queue's files (#281).
_SET_V140 = "v1.4.0"
_QUEUE_FIRST = (
    ShapeChange(
        1,
        1,
        "The shape when the job queue was added.",
        raises=False,
        sample_set=_SET_V140,
    ),
)
#: What sending every launch through the queue changed in files that sets already held
#: (#285). None raises its number.
#:
#: A worker writes the GPUs it was given into its ``job.json`` when it starts. An older
#: Detail reads past the key: nothing it computes depends on it.
#:
#: The same revision holds ``started_on``, which only the new run of a job that a restart
#: cut off has: the folder that run's worker was started on, as a POSIX path from the
#: experiment's folder (``executor/rundir.py::set_started_on``). It is how a cancel of the
#: new run knows its worker's process. An older Detail reads past it too, and none runs
#: a job again as a new run, so the number stays. It is no revision of its own: a
#: revision is what changed between two sets. No sample build runs a job again after a
#: restart, so the saved shape, written from a build, does not list it.
_JOB_UNDER_THE_QUEUE = ShapeChange(
    1,
    3,
    "A run's worker records the GPUs it was given in `gpus` when it starts: a list, "
    "empty for work on the CPU. The new run of a job that a restart cut off also "
    "records the folder its worker was started on, in `started_on`: a path from the "
    "experiment's folder.",
    raises=False,
    old_meaning="no `gpus`: made before the job queue; its GPU was what "
    "`compute.device_indices` named, null meaning GPU 0. No `started_on`: not the "
    "new run of a job run again",
    sample_set=_SET_V140,
)
#: A run of one recording is a processing run like any other, so it has a ``run.yaml``
#: where it had none. Its ``config`` is the one-recording form of the module's settings,
#: which names the run it reads by id where a run of several recordings names a spec.
#: None of it is new to what Detail writes here: every Detail since the first release
#: stores the settings ``run_processing`` was given as they came, an id in place of a
#: spec included, and reads them back the same way. So an older Detail lists, retries
#: and starts from such a run as it does from its own, and the number stays.
#:
#: The same revision holds ``upstream_runs``. A run over several recordings names what it
#: reads by its settings, and its launch looks up each recording's own run with them. The
#: record keeps what was found, so a run that waited in the queue, a retry and a
#: recording that runs again after a restart read the run that was launched with (§6
#: *What a waiting run reads is decided at its launch*). An older Detail reads past it:
#: its retry looks the runs up again, as it does for its own runs, and each stage run's
#: own entry names the run it read.
_RUN_UNDER_THE_QUEUE = ShapeChange(
    1,
    2,
    "A run of one recording has a run.yaml too. Its `config` names the runs it reads "
    "by id (`detection_run_id`, `detect_run_id`, `tracking_run_id`, `keypoint_run_id`) "
    "where a run of several recordings names a spec, and it holds `renderer_spec`. A "
    "run whose `config` names a spec says which run each recording was launched with: "
    "`upstream_runs`, by recording id, then by the setting that names the run.",
    raises=False,
    old_meaning="before the job queue only a run started over a selection of "
    "recordings had a run.yaml; a run of one recording had none. No `upstream_runs`: "
    "the run was made before its record kept them, or its `config` names the runs by "
    "id",
    sample_set=_SET_V140,
)
#: Every run of a recording is part of a processing run now, one of a single recording
#: included, so its entry in ``recording.yaml`` always says which. The member itself is
#: as old as the file, so an older Detail reads it as it always has.
_EVERY_RUN_IN_A_RUN = ShapeChange(
    1,
    2,
    "Every run entry holds `processing_run_id`, that of a run of one recording "
    "included.",
    raises=False,
    old_meaning="an entry with no `processing_run_id` is a run of one recording made "
    "before the job queue",
    sample_set=_SET_V140,
)


#: A run's libraries reference says which queue its run waits in and what the run will
#: read (#285; §6 *Two accounts on one computer*). A queue belongs to one user account,
#: and another account of the same computer cannot read it, so it reads this instead.
#: An older Detail reads past the three members: it compares ``python`` and
#: ``libraries`` only, so nothing it computes changes, and the number stays. What it
#: does not do is leave another account's waiting run alone, which no Detail did before
#: this.
_WAITS_IN_A_QUEUE = ShapeChange(
    1,
    2,
    "A run's libraries reference says where the run waits: this computer's id "
    "(`computer_id`), the id of the job queue the run was added to (`queue`), and "
    "what the run will read (`reads`: its `inputs` and the `recordings` it is on).",
    raises=False,
    old_meaning="none of the three: written before a reference said where its run "
    "waits; the run is read as waiting in the reader's own queue",
    sample_set=_SET_V140,
)


def _x(*patterns: str) -> tuple[tuple[str, str], ...]:
    """Places under an experiment."""
    return tuple(("experiment", pattern) for pattern in patterns)


def _at(root: str, *patterns: str) -> tuple[tuple[str, str], ...]:
    return tuple((root, pattern) for pattern in patterns)


_ROWS: tuple[Format, ...] = (
    # ---- the experiment's own files ------------------------------------------------ #
    Format(
        "experiment_config",
        "an experiment's settings file",
        "experiment",
        "yaml",
        _x("config.yaml"),
        writer="detail.storage.experiment:write_config",
        readers=("detail.storage.experiment:read_config",),
        spec="1",
        current=2,
        rewritten=True,
        shapes=(
            *_FIRST,
            ShapeChange(
                2,
                1,
                "The experiment holds a feature a copy older than v1.1.0 would misread "
                "(EXPERIMENT_FEATURES). The file's own shape is the same as at 1.",
                raises=True,
                old_meaning="1: no such feature is stored anywhere in the experiment",
                sample_set=_SET_V140,
            ),
        ),
        pre_release=(
            _old(
                "a sessions/ folder and no recordings/, from before recordings were "
                "called that",
                _C(FOLDER_PART, "has", "sessions"),
                _C(FOLDER_PART, "lacks", "recordings"),
            ),
        ),
    ),
    Format(
        "recordings_table",
        "the recordings table",
        "recordings table",
        "csv",
        _x("metadata.csv"),
        numbered=False,
        writer="detail.storage.metadata:write_metadata",
        readers=("detail.storage.metadata:read_metadata",),
        spec="11",
        rewritten=True,
        open={"columns": "the user's own columns"},
        named={"columns": frozenset({"recording_id"})},
        shapes=_FIRST,
    ),
    Format(
        "stream_presets",
        "the saved importer setups",
        "settings file",
        "yaml",
        _x("stream_presets.yaml"),
        writer="detail.storage.stream_presets:save_preset",
        readers=("detail.storage.stream_presets:list_presets",),
        spec="3",
        rewritten=True,
        open={"presets[].config": "an importer's own"},
        shapes=_FIRST,
    ),
    Format(
        "heading_definitions",
        "the saved headings",
        "settings file",
        "yaml",
        _x("heading_definitions.yaml"),
        writer="detail.storage.heading_definitions:save_definition",
        readers=("detail.storage.heading_definitions:list_definitions",),
        spec="14",
        rewritten=True,
        shapes=_FIRST,
    ),
    Format(
        "id_marks",
        "the highest id handed out in a folder",
        "file",
        "yaml",
        _x("**/.ids.yaml")
        + _at("workspace", "**/.ids.yaml")
        + _at("model_cache", "**/.ids.yaml"),
        numbered=False,
        writer="detail.storage.id_allocator:claim",
        readers=("detail.storage.id_allocator:claim",),
        spec="3",
        rewritten=True,
        open={"": "keyed by the id family's stem"},
        shapes=_FIRST,
    ),
    Format(
        "notes",
        "a note",
        "note",
        "text",
        _x("**/notes.md"),
        writer="detail.storage.notes:write_notes",
        readers=("detail.storage.notes:read_notes",),
        spec="15",
    ),
    Format(
        "markers",
        "a lock or marker file",
        "file",
        "marker",
        _x(
            "**/*.lock",
            "**/cancel",
            "**/stop",
            "**/coordinator.pid",
            "recordings/{recording}/import.pid",
            _A + "/frames/PENDING",
        )
        + _at("workspace", "**/*.lock", "tools/{tool}/{run}/tool.pid")
        + _at("model_cache", "**/*.lock")
        + _at("preview_cache", "**/*.lock")
        + _at("code_copies", "code.lock")
        + _at(
            "config_dir",
            _QUEUE_DIR + "/scheduler.lock",
            _QUEUE_DIR + "/start.lock",
            _QUEUE_DIR + "/remove.lock",
        ),
        spec="6",
    ),
    Format(
        "experiment_lock",
        "the experiment lock",
        "lock",
        "yaml",
        _x(".detail_lock/lock.yaml"),
        writer="detail.storage.experiment_lock:_create_lock",
        readers=("detail.storage.experiment_lock:_read_lock_file",),
        spec="6",
        rewritten=True,
        open={"": _LOCK_OPEN},
        shapes=_LOCK_FIRST,
    ),
    Format(
        "experiment_lock_holder",
        "a process holding the experiment lock",
        "holder file",
        "yaml",
        _x(".detail_lock/holder_{computer}_{pid}.yaml"),
        writer="detail.storage.experiment_lock:_write_holder",
        readers=("detail.storage.experiment_lock:_read_holder_file",),
        spec="6",
        rewritten=True,
        open={"": _LOCK_OPEN},
        shapes=_LOCK_FIRST,
    ),
    Format(
        "code_in_use",
        "a process running from a copy of Detail's code",
        "in-use file",
        "json",
        _at("code_copies", "in_use/{name}.json"),
        writer="detail.storage.code_copies:record_in_use",
        readers=("detail.storage.code_copies:_read_in_use",),
        spec="6",
        open={"": _CODE_OPEN},
        shapes=_CODE_FIRST,
    ),
    Format(
        "copy_build",
        "the build facts of a copy of Detail's code",
        "facts file",
        "yaml",
        _at("code_copies", "{key}/detail/_copy/build.yaml"),
        writer="detail.core.buildinfo:write_copy_facts",
        readers=(
            "detail.core.buildinfo:copy_facts",
            "detail.core.buildinfo:build_of_copy",
        ),
        spec="6",
        column_types={
            "label": "null|str",
            "changes_since_label": "int|null",
            "commit": "null|str",
            "commit_sha": "null|str",
            "commit_date": "null|str",
        },
        shapes=_CODE_FIRST,
    ),
    Format(
        "copy_dependencies",
        "the libraries a copy of Detail's code needs",
        "facts file",
        "yaml",
        _at("code_copies", "{key}/detail/_copy/dependencies.yaml"),
        writer="detail.core.buildinfo:write_copy_facts",
        spec="6",
        open={"optional": "the names of extras"},
        shapes=_CODE_FIRST,
    ),
    Format(
        "code_copy_package",
        "a copy of Detail's code",
        "copy",
        "external",
        _at(
            "code_copies",
            "{key}/detail/**",
            ".{key}.staging-*/**",
            ".removing-*/**",
        ),
        spec="6",
        remainder=True,
    ),
    Format(
        "run_logs",
        "a run's log",
        "log",
        "text",
        _x("**/worker.log", "**/coordinator.log")
        + _at("workspace", "**/worker.log", "**/coordinator.log")
        # The job queue's scheduler: its log, and the one before it.
        + _at(
            "config_dir", _QUEUE_DIR + "/scheduler.log", _QUEUE_DIR + "/scheduler.log.1"
        ),
        spec="6",
        in_run_folder=True,
    ),
    # A new value of a member that says what the scheduler must do (`executor/scheduler.py`,
    # `_ENTRY_KINDS` and the lists after it) raises this number: an older scheduler is kept
    # off the file by nothing else.
    Format(
        "queue_file",
        "this computer's job queue",
        "queue",
        "json",
        _at("config_dir", _QUEUE_DIR + "/queue.json", _QUEUE_DIR + "/queue.prev.json"),
        writer="detail.executor.scheduler:write_queue_file",
        readers=("detail.storage.queue_store:read_queue",),
        spec="6",
        rewritten=True,
        open={"": _QUEUE_OPEN, ".*": _QUEUE_OPEN},
        shapes=_QUEUE_FIRST,
    ),
    Format(
        "queue_request",
        "a request to this computer's job queue",
        "queue request",
        "json",
        _at("config_dir", _QUEUE_DIR + "/requests/{name}.json"),
        writer="detail.storage.queue_store:send_request",
        readers=("detail.storage.queue_store:read_request",),
        spec="6",
        open={"": _QUEUE_OPEN, ".*": _QUEUE_OPEN},
        shapes=_QUEUE_FIRST,
    ),
    Format(
        "queue_env",
        "the environment a queued run was launched from",
        "environment file",
        "json",
        _at("config_dir", _QUEUE_DIR + "/env/{entry}.json"),
        writer="detail.storage.queue_store:write_launch_env",
        readers=("detail.storage.queue_store:read_launch_env",),
        spec="6",
        open={
            "": _QUEUE_OPEN,
            ".*": "the names of the variables are the user's own",
        },
        # It is a user's own environment (private paths and names), so no sample set
        # holds one: the change names no set.
        shapes=(
            ShapeChange(1, 1, "The shape when the job queue was added.", raises=False),
        ),
    ),
    Format(
        "queue_id",
        "the id of this computer's job queue",
        "queue id",
        "yaml",
        _at("config_dir", _QUEUE_DIR + "/queue_id.yaml"),
        writer="detail.storage.queue_store:queue_id",
        readers=("detail.storage.queue_store:queue_id",),
        spec="6",
        # Made once with the queue's folder and never rewritten. A random token, and no
        # name of a person or an account.
        shapes=_QUEUE_FIRST,
    ),
    Format(
        "queue_set_aside",
        "a job queue file that could not be read, set aside",
        "file",
        "external",
        _at("config_dir", _QUEUE_DIR + "/queue.unreadable-*.json"),
        spec="6",
    ),
    Format(
        "example_set",
        "an example set",
        "example set",
        "yaml",
        _x("examples/{set}/examples.yaml"),
        writer="detail.storage.example_sets:write_set",
        readers=("detail.storage.example_sets:read_set",),
        spec="26",
        rewritten=True,
        open={"": "carried as read: the reader keeps what it does not know"},
        shapes=_FIRST,
    ),
    Format(
        "example_frame",
        "an example set's picture",
        "picture",
        "media",
        _x("examples/{set}/frames/{image}"),
        writer="detail.storage.example_sets:add_frame_image",
        readers=("detail.storage.example_sets:load_image",),
        spec="26",
    ),
    # ---- a recording ----------------------------------------------------------------- #
    Format(
        "recording_record",
        "a recording's record",
        "recording",
        "yaml",
        _x(_R + "/recording.yaml"),
        writer="detail.storage.recording:write_recording",
        readers=("detail.storage.recording:read_recording",),
        spec="3",
        rewritten=True,
        open={"streams[].metadata": "an importer's own"},
        entry_lists=_RECORDING_ENTRY_LISTS,
        shapes=(*_FIRST, _EVERY_RUN_IN_A_RUN),
        pre_release=(
            _old(
                _DOWNSAMPLED,
                _C("detection_runs[]", "set", "downsampling_run_id"),
                scope="entry",
            ),
            _old(
                "a stream with a type and no shape, from before streams had shapes",
                _C("streams[]", "has", "type"),
                _C("streams[]", "lacks", "shape"),
                scope="entry",
            ),
        ),
    ),
    Format(
        "video_part",
        "a recording's video",
        "video",
        "media",
        _x(_R + "/video/{file}"),
        spec="3",
    ),
    Format(
        "timestamp_map",
        "a video part's frame times",
        "recording",
        "csv",
        _x(_R + "/video/timestamps/generated/{part}.csv"),
        numbered_by="recording_record",
        writer="detail.storage.recording:write_timestamps_csv",
        readers=("detail.storage.recording:load_active_timestamps",),
        spec="3",
        shapes=_FIRST,
    ),
    Format(
        "stream_raw",
        "the copy of a stream file a person handed in",
        "stream",
        "external",
        _x(_R + "/streams/{stream}/raw/{file}"),
        spec="3",
    ),
    Format(
        "stream_canonical",
        "a stream in Detail's own columns",
        "stream",
        "csv",
        _x(_R + "/streams/{stream}/canonical/{part}.csv"),
        numbered_by="recording_record",
        writer="detail.storage.streams:write_canonical_csv",
        readers=("detail.storage.streams:read_canonical",),
        spec="3",
        open={"columns": "an importer's own"},
        shapes=_FIRST,
    ),
    Format(
        "keyframes",
        "a field of view, region or point over time",
        "recording",
        "csv",
        _x(_R + "/{arenas,rois,points}/{id}/keyframes.csv"),
        numbered_by="recording_record",
        writer="detail.storage.spatial:write_keyframes",
        readers=("detail.storage.spatial:read_keyframes",),
        spec="10",
        rewritten=True,
        open={"columns": "one pair of columns per vertex"},
        shapes=_FIRST,
    ),
    # ---- what every run folder holds --------------------------------------------- #
    Format(
        "job_envelope",
        "a run's job and status",
        "run",
        "json",
        _x("**/job.json"),
        writer="detail.executor.rundir:init_run_dir",
        readers=("detail.executor.rundir:read_envelope",),
        spec="6",
        rewritten=True,
        in_run_folder=True,
        open={
            "job": "a job's own, read by its typed reader",
            "progress.metrics": "keyed by metric name",
        },
        column_types={
            # The computer's: the GPU a pool worker ran a part on, where the run had
            # more than one; null where it ran in one process.
            "parts[].gpu": "int|null",
        },
        shapes=(
            *_FIRST,
            ShapeChange(
                1,
                2,
                "Every run's job.json keeps its `pid`: the launcher's write of it and the "
                "worker's first status write could each drop the other's field (fixed in "
                "v1.1.0).",
                raises=False,
                old_meaning="a job.json without `pid` reads as a run whose worker was never "
                "recorded",
                sample_set=_SET_V111,
            ),
            _JOB_UNDER_THE_QUEUE,
        ),
        pre_release=(
            _old(_DOWNSAMPLED, _C("job", "set", "downsampling_run_id")),
            _old(
                _PER_TRACK_DETECT,
                _C("job", "equals", "type", "keypoint_detect"),
                _C("job", "lacks", "detection_run_id"),
            ),
            _old(
                _PER_TRACK_TRACK,
                _C("job", "equals", "type", "keypoint_track"),
                _C("job", "lacks", "tracking_run_id"),
            ),
        ),
    ),
    Format(
        "part_progress",
        "a worker's live progress on one part",
        "run",
        "json",
        _x("**/parts/{part}.json"),
        numbered=False,
        spec="9",
        rewritten=True,
        in_run_folder=True,
        shapes=_FIRST,
    ),
    Format(
        "run_build",
        "the code and libraries a job ran with",
        "run",
        "yaml",
        _x("**/build.yaml"),
        writer="detail.storage.run_facts:record_build",
        spec="6",
        in_run_folder=True,
        open={"libraries": "the names of installed packages"},
        column_types={
            # The checkout's, and so the merge's and the computer's: null with no git,
            # and with no tag of the code's own version.
            "label": "null|str",
            "changes_since_label": "int|null",
            "commit": "null|str",
            "commit_sha": "null|str",
        },
        shapes=_CODE_FIRST,
    ),
    Format(
        "run_libraries",
        "the libraries a run started with",
        "run",
        "yaml",
        _x("**/libraries.yaml"),
        writer="detail.storage.run_facts:record_libraries",
        readers=("detail.storage.run_facts:read_libraries",),
        spec="6",
        in_run_folder=True,
        open={"libraries": "the names of installed packages"},
        column_types={
            # The queue entry the reference belongs to; null for a run no entry names.
            "entry": "null|str",
            # What the run reads: a run on a recording, or something of the experiment
            # as a whole (a model, a dataset, an example set), which names none.
            "reads.inputs[].recording_id": "null|str",
        },
        shapes=_CODE_FIRST + (_WAITS_IN_A_QUEUE,),
    ),
    Format(
        "run_machine",
        "what a run ran on",
        "run",
        "yaml",
        _x("**/machine.yaml"),
        writer="detail.storage.run_facts:record",
        readers=("detail.storage.run_facts:read_machine",),
        spec="6",
        in_run_folder=True,
        column_types={
            # The computer's: a size where the run loaded torch on a GPU, words where it
            # did not ("not loaded by this run", "shared", "unknown").
            "gpu_memory_gb": "float|str",
            "ram_gb": "float|str",
            # A count, or "unknown" where the computer will not say.
            "cpu_cores": "int|str",
        },
        shapes=_FIRST,
    ),
    Format(
        "run_resources",
        "a run's peak memory",
        "run",
        "yaml",
        _x("**/resources.yaml"),
        writer="detail.storage.run_facts:record",
        readers=("detail.storage.run_facts:read_resources",),
        spec="6",
        in_run_folder=True,
        column_types={
            # The computer's: "cuda" and two byte counts where the run used CUDA, "mps"
            # and one count on an Apple GPU, null where it used neither; no RAM figure
            # where the memory probe is missing.
            "gpu_backend": "null|str",
            "peak_gpu_reserved_bytes": "int|null",
            "peak_gpu_allocated_bytes": "int|null",
            "peak_ram_bytes": "int|null",
        },
        shapes=_FIRST,
    ),
    Format(
        "activity_log",
        "what a run did, and when",
        "run",
        "csv",
        _x("**/activity.csv"),
        numbered_by="job_envelope",
        readers=("detail.storage.activity:read",),
        spec="6",
        rewritten=True,
        in_run_folder=True,
        shapes=_FIRST,
    ),
    # ---- processing stages ------------------------------------------------------- #
    Format(
        "detection_part",
        "a detection run's detections for one video part",
        "run",
        "zarr",
        _x(_R + "/detections/{run}/{part}.zarr")
        + _at("workspace", "tools/{tool}/{run}/{prompt}/{part}.zarr"),
        writer="detail.storage.zarr_io:DetectionPartWriter",
        readers=("detail.storage.zarr_io:DetectionPartReader",),
        spec="9",
        in_run_folder=True,
        shapes=_FIRST,
    ),
    Format(
        "prompt_test",
        "a saved prompt test",
        "prompt test",
        "folder",
        _x(_R + "/detections/prompt_tests/{test}"),
        numbered=False,
        writer="detail.pipeline.prompt_test:save_prompt_test_results",
        spec="8",
        shapes=_FIRST,
    ),
    Format(
        "track_record",
        "a tracking run's record",
        "run",
        "yaml",
        _x(_R + "/tracking/{run}/track.yaml"),
        writer="detail.trackers._common:write_track_yaml",
        spec="13",
        in_run_folder=True,
        open={"hyperparams": "a tracker's own"},
        shapes=(
            ShapeChange(
                1,
                1,
                "The shape at the first release. A stopped run's status is"
                " `cancelled` (#158).",
                raises=False,
                old_meaning=_PARTIAL_STATUS,
                sample_set=_SET,
            ),
        ),
    ),
    Format(
        "track_assignment",
        "a tracking run's assignments for one video part",
        "run",
        "zarr",
        _x(_R + "/tracking/{run}/assignments/{part}.zarr"),
        writer="detail.storage.zarr_io:AssignmentPartWriter",
        readers=("detail.storage.zarr_io:PartZarrReader",),
        spec="13",
        in_run_folder=True,
        shapes=_FIRST,
    ),
    Format(
        "track_summary",
        "a tracking run's summary of its tracks",
        "run",
        "zarr",
        _x(_R + "/tracking/{run}/tracks.zarr"),
        writer="detail.storage.zarr_io:TracksSummaryWriter",
        readers=("detail.storage.zarr_io:PartZarrReader",),
        spec="13",
        in_run_folder=True,
        shapes=_FIRST,
    ),
    Format(
        "track_handoff",
        "a tracker's state between video parts",
        "run",
        "json",
        _x(_R + "/tracking/{run}/part_handoff.json"),
        writer="detail.trackers._common:write_handoff",
        spec="13",
        rewritten=True,
        in_run_folder=True,
        open={"state": "a tracker's own"},
        shapes=_FIRST,
    ),
    Format(
        "embedding_record",
        "an embedding run's record",
        "run",
        "yaml",
        _x(_R + "/embeddings/{run}/embedding.yaml"),
        writer="detail.pipeline.embedding:_write_embedding_yaml",
        spec="14",
        in_run_folder=True,
        open={
            "heading_coverage": "keyed by track id",
            "heading_coverage.*": "keyed by video part",
            "renderer_spec[]": "a renderer's own",
        },
        shapes=(
            ShapeChange(
                1,
                1,
                "The shape at the first release. `status` says what the run did:"
                " `complete`, `failed` or `cancelled` (#150).",
                raises=False,
                old_meaning=_PARTIAL_STATUS,
                sample_set=_SET,
            ),
        ),
        pre_release=(
            _old(
                "an embedding run made with temporal stacking",
                _C("", "has", "temporal_stack_s"),
            ),
            _old("a derived embedding run", _C("", "has", "derived_basis_digest")),
        ),
    ),
    Format(
        "embedding_part",
        "an embedding run's embeddings for one video part",
        "run",
        "zarr",
        _x(_R + "/embeddings/{run}/track_*/{part}.zarr"),
        writer="detail.storage.zarr_io:EmbeddingPartWriter",
        readers=("detail.storage.zarr_io:PartZarrReader",),
        spec="14",
        in_run_folder=True,
        dims={"embedding": ("D",)},
        shapes=_FIRST,
    ),
    Format(
        "kinematics_part",
        "what the subject was, per embedded frame",
        "run",
        "zarr",
        _x(_R + "/embeddings/{run}/track_*/kinematics/{part}.zarr"),
        writer="detail.storage.zarr_io:KinematicsPartWriter",
        readers=("detail.storage.zarr_io:PartZarrReader",),
        spec="14",
        in_run_folder=True,
        shapes=_FIRST,
    ),
    Format(
        "render_preview",
        "a saved input-image preview",
        "preview",
        "folder",
        _x(_R + "/embeddings/render_previews/{name}"),
        numbered=False,
        writer="detail.pipeline.render_preview:run_render_preview",
        spec="14",
        shapes=_FIRST,
    ),
    Format(
        "keypoint_detect_record",
        "a keypoint detect run's record",
        "run",
        "yaml",
        _x(_R + "/keypoint_detect/{run}/detect.yaml"),
        writer="detail.storage.keypoint_runs:write_detect_yaml",
        readers=("detail.storage.keypoint_runs:read_detect_yaml",),
        spec="26",
        in_run_folder=True,
        open={"coverage": "keyed by video part", "resolved": "a method's own"},
        shapes=_FIRST,
        pre_release=(
            _old(_PER_TRACK_DETECT, _C("", "lacks", "detection_run_id")),
            _old(_PER_TRACK_DETECT, _C(FOLDER_PART, "has", "track_*")),
        ),
    ),
    Format(
        "keypoint_detect_part",
        "a keypoint detect run's points for one video part",
        "run",
        "zarr",
        _x(_R + "/keypoint_detect/{run}/{part}.zarr"),
        writer="detail.storage.keypoint_zarr:KeypointDetectPartWriter",
        readers=("detail.storage.keypoint_zarr:KeypointDetectPartReader",),
        spec="26",
        in_run_folder=True,
        open={"groups/extras": "a method's own"},
        dims={
            "points": ("K", "2"),
            "point_scores": ("K",),
            "candidates": ("K", "C", "2"),
            "candidate_scores": ("K", "C"),
        },
        shapes=_FIRST,
        pre_release=(
            _old(
                _PER_TRACK_DETECT,
                _C("", "has", "skeleton_names"),
                _C("", "lacks", "layout"),
            ),
        ),
    ),
    Format(
        "keypoint_track_record",
        "a keypoint track run's record",
        "run",
        "yaml",
        _x(_R + "/keypoint_track/{run}/track.yaml"),
        writer="detail.storage.keypoint_runs:write_track_yaml",
        readers=("detail.storage.keypoint_runs:read_track_yaml",),
        spec="26",
        in_run_folder=True,
        open={
            "assignment": "keyed by video part",
            "coverage": "keyed by track id",
            "coverage.*": "keyed by video part",
        },
        shapes=_FIRST,
        pre_release=(_old(_PER_TRACK_TRACK, _C("", "lacks", "tracking_run_id")),),
    ),
    Format(
        "keypoint_track_assignment",
        "a keypoint track run's assignments for one video part",
        "run",
        "zarr",
        _x(_R + "/keypoint_track/{run}/assignments/{part}.zarr"),
        writer="detail.storage.keypoint_zarr:KeypointAssignmentPartWriter",
        readers=("detail.storage.keypoint_zarr:KeypointAssignmentPartReader",),
        spec="26",
        in_run_folder=True,
        shapes=_FIRST,
    ),
    Format(
        "keypoint_track_part",
        "a subject's keypoints for one video part",
        "run",
        "zarr",
        _x(_R + "/keypoint_track/{run}/track_*/{part}.zarr"),
        writer="detail.storage.keypoint_zarr:KeypointTrackPartWriter",
        readers=("detail.storage.keypoint_zarr:KeypointTrackPartReader",),
        spec="26",
        in_run_folder=True,
        dims={"points": ("K", "2"), "point_scores": ("K",), "changed": ("K",)},
        shapes=_FIRST,
    ),
    Format(
        "processing_run",
        "a processing run's record",
        "run",
        "yaml",
        _x("runs/{run}/run.yaml"),
        writer="detail.storage.runs:write_run",
        readers=("detail.storage.runs:read_run",),
        spec="15",
        rewritten=True,
        in_run_folder=True,
        open={
            "per_recording": "keyed by recording id",
            "upstream_runs": "keyed by recording id",
        },
        shapes=(*_FIRST, _RUN_UNDER_THE_QUEUE),
    ),
    Format(
        "run_progress",
        "a run's live progress",
        "run",
        "json",
        _x("runs/{run}/progress.json", "distill/{run}/progress.json"),
        numbered=False,
        writer="detail.storage.runs:write_progress",
        readers=(
            "detail.storage.runs:read_progress",
            "detail.storage.distill_runs:read_progress",
        ),
        spec="15",
        rewritten=True,
        in_run_folder=True,
        shapes=_FIRST,
    ),
    # ---- analysis ------------------------------------------------------------------ #
    Format(
        "analysis_run",
        "an analysis run's record",
        "run",
        "yaml",
        _x(_A + "/analysis.yaml"),
        writer="detail.storage.analysis_runs:write_analysis_yaml",
        readers=("detail.storage.analysis_runs:read_analysis_yaml",),
        spec="16",
        rewritten=True,
        in_run_folder=True,
        open={
            "behaviors_failed": "keyed by behavior id",
            "per_recording": "keyed by recording id",
            "provenance.environment": "keyed by package name",
            "provenance.recordings": "keyed by recording id",
            "provenance.recordings.*.members": "keyed by member id",
            "provenance.recordings.*.videos": "keyed by video part",
            "tracking_run_ids": "keyed by recording id",
        },
        column_types=_PROVENANCE_TYPES,
        shapes=_FIRST,
    ),
    Format(
        "location_export_manifest",
        "a location export's record for one recording",
        "run",
        "yaml",
        _x(_A + "/{recording}/locations.yaml"),
        writer="detail.storage.location_export:write_location_tables",
        readers=("detail.storage.location_export:read_location_manifest",),
        spec="16",
        in_run_folder=True,
        shapes=_FIRST,
    ),
    Format(
        "location_tables",
        "a location export's tables",
        "run",
        "csv",
        _x(_A + "/{recording}/{tracks,roi_relations,point_relations,keypoints}.csv"),
        numbered_by="location_export_manifest",
        writer="detail.storage.location_export:write_location_tables",
        readers=("detail.storage.location_export:read_location_csv",),
        spec="16",
        in_run_folder=True,
        shapes=_FIRST,
    ),
    Format(
        "behavior_output_manifest",
        "a behavior output's record",
        "run",
        "yaml",
        _x(_A + "/behavior_output.yaml", _AS + "/behavior_output.yaml"),
        writer="detail.storage.behavior_output:write_behavior_output",
        readers=("detail.storage.behavior_output:read_behavior_output",),
        spec="19",
        rewritten=True,
        in_run_folder=True,
        open={
            "behavior_types": "keyed by behavior name",
            "label_paths": "keyed by label id",
            "method.cutoffs": "keyed by label id",
            "method.params": "a method's own",
            "names": "keyed by label id",
            "provenance.environment": "keyed by package name",
            "provenance.recordings": "keyed by recording id",
            "provenance.recordings.*.members": "keyed by member id",
            "provenance.recordings.*.videos": "keyed by video part",
        },
        column_types=_PROVENANCE_TYPES,
        shapes=_NO_GRANULARITY,
    ),
    Format(
        "behavior_tables",
        "a behavior output's instances and coverage",
        "run",
        "csv",
        _x(_A + "/{instances,coverage}.csv", _AS + "/{instances,coverage}.csv"),
        numbered_by="behavior_output_manifest",
        writer="detail.storage.behavior_output:write_behavior_output",
        readers=("detail.storage.behavior_output:read_behavior_output",),
        spec="19",
        rewritten=True,
        in_run_folder=True,
        shapes=_FIRST,
    ),
    Format(
        "instance_features",
        "what was measured about each instance",
        "run",
        "csv",
        _x(_A + "/instance_features.csv"),
        numbered_by="behavior_output_manifest",
        writer="detail.storage.behavior_output:write_instance_features",
        readers=("detail.storage.behavior_output:read_instance_features",),
        spec="19",
        rewritten=True,
        in_run_folder=True,
        open={"columns": "a producer's own feature columns"},
        shapes=_FIRST,
    ),
    Format(
        "frame_view",
        "a behavior output expanded to one row per frame",
        "cache",
        "zarr",
        _x(_A + "/frames/{view}.zarr", _AS + "/frames/{view}.zarr"),
        writer="detail.storage.frame_view:write_frame_view",
        readers=("detail.storage.frame_view:read_frame_view",),
        spec="19",
        rewritten=True,
        cache=True,
        in_run_folder=True,
        open={"arrays": "one array per source label, named by the run"},
        named={"arrays": frozenset({"t_ns", "observed", "instance_id"})},
        shapes=_FIRST,
    ),
    Format(
        "audit_bins",
        "the score bins an audit drew from",
        "run",
        "yaml",
        _x(_A + "/audit.yaml", _AS + "/audit.yaml"),
        readers=("detail.storage.behavior_audit:read_bins",),
        spec="19",
        rewritten=True,
        in_run_folder=True,
        open={"bins": "keyed by label id"},
        shapes=_FIRST,
    ),
    Format(
        "audit_log",
        "an audit's answers",
        "run",
        "csv",
        _x(_A + "/audit.csv", _AS + "/audit.csv"),
        numbered_by="behavior_output_manifest",
        writer="detail.storage.behavior_audit:append_audit",
        readers=("detail.storage.behavior_audit:read_audit",),
        spec="19",
        rewritten=True,
        in_run_folder=True,
        shapes=_FIRST,
    ),
    Format(
        "clip_review",
        "a clip review's answers",
        "run",
        "csv",
        _x(_A + "/clip_review.csv", _AS + "/clip_review.csv"),
        numbered_by="behavior_output_manifest",
        writer="detail.storage.clip_review:append_rows",
        readers=("detail.storage.clip_review:read_review",),
        spec="22",
        rewritten=True,
        in_run_folder=True,
        shapes=_FIRST,
    ),
    Format(
        "authored_history",
        "an authored run's history of edits",
        "run",
        "jsonl",
        _x(_A + "/history.jsonl"),
        numbered_by="analysis_run",
        writer="detail.storage.append_log:append_line",
        spec="21",
        rewritten=True,
        in_run_folder=True,
        shapes=_FIRST,
    ),
    Format(
        "query_state",
        "a query run's authored state",
        "run",
        "yaml",
        _x(_A + "/query.yaml"),
        writer="detail.storage.query_runs:write_query_state",
        readers=("detail.storage.query_runs:read_query_state",),
        spec="20",
        rewritten=True,
        in_run_folder=True,
        open={"method_params": "a method's own"},
        shapes=_FIRST,
    ),
    Format(
        "query_background",
        "a query run's background sample",
        "run",
        "npz",
        _x(_A + "/background.npz"),
        numbered_by="query_state",
        writer="detail.storage.query_runs:write_background",
        readers=("detail.storage.query_runs:read_background",),
        spec="20",
        in_run_folder=True,
        dims={"vectors": ("D",)},
        shapes=_FIRST,
    ),
    Format(
        "query_search_shard",
        "one piece of a query run's search index",
        "run",
        "npz",
        _x(_A + "/search/{behavior}/{shard}.npz"),
        numbered_by="query_state",
        spec="20",
        in_run_folder=True,
        shapes=_FIRST,
    ),
    Format(
        "temporal_state",
        "a temporal clustering run's authored state",
        "run",
        "yaml",
        _x(_A + "/temporal_clustering.yaml"),
        writer="detail.storage.temporal_runs:write_temporal_state",
        readers=("detail.storage.temporal_runs:read_temporal_state",),
        spec="22",
        rewritten=True,
        in_run_folder=True,
        open={
            "embed_run_ids": "keyed by recording id",
            "label_origins": "keyed by label id",
            "labels": "keyed by label id",
            "membership_changed_at": "keyed by label id",
            "method_params": "a method's own",
            "node_labels": "keyed by node id",
            "resolved_names": "keyed by label id",
            "resolved_paths": "keyed by label id",
        },
        shapes=_NO_GRANULARITY,
        pre_release=_names_before_ids(""),
    ),
    Format(
        "temporal_fit",
        "a temporal clustering run's fitted model",
        "run",
        "npz",
        _x(_A + "/fit/fit.npz"),
        numbered_by="temporal_state",
        spec="22",
        in_run_folder=True,
        # The embedding's width; a bout method's distances, one row and one column per
        # bout; a codebook's levels, one label per sampled row.
        dims={"sample": ("D",), "dist": ("N",), "levels": ("S",)},
        shapes=_FIRST,
    ),
    Format(
        "node_cache",
        "a clustering run's clips for every node",
        "cache",
        "zarr",
        _x(_A + "/node_cache.zarr"),
        writer="detail.storage.node_cache:write_node_cache",
        readers=("detail.storage.node_cache:read_node_cache",),
        spec="22",
        rewritten=True,
        cache=True,
        in_run_folder=True,
        dims={"leaf_rec_pos": ("R", "16", "16"), "leaf_rec_time_ns": ("R",)},
        shapes=_FIRST,
        pre_release=(
            _old(_OLD_NODE_CACHE, _C("", "has", "pictured")),
            _old(_OLD_NODE_CACHE, _C("", "has", "min_cluster_s")),
            _old(_OLD_NODE_CACHE, _C("", "lacks", "clips")),
            _old(_OLD_NODE_CACHE, _C("", "lacks", "built_from")),
            _old(_OLD_NODE_CACHE, _C("built_from", "lacks", "rules")),
            _old(_OLD_NODE_CACHE, _C("built_from", "equals", "rules", 1)),
        ),
    ),
    Format(
        "snapshot",
        "a pinned copy of a result",
        "run",
        "yaml",
        _x(_AS + "/snapshot.yaml"),
        writer="detail.storage.snapshots:pin",
        readers=("detail.storage.snapshots:read_snapshot",),
        spec="21",
        in_run_folder=True,
        open={
            "state.embed_run_ids": "keyed by recording id",
            "state.label_origins": "keyed by label id",
            "state.labels": "keyed by label id",
            "state.membership_changed_at": "keyed by label id",
            "state.method_params": "a method's own",
            "state.node_labels": "keyed by node id",
            "state.resolved_names": "keyed by label id",
            "state.resolved_paths": "keyed by label id",
        },
        column_types={"code_sha": "null|str"},
        shapes=_NO_GRANULARITY,
        pre_release=_names_before_ids("state", _C("state", "set", "node_names")),
    ),
    # ---- comparisons, datasets, models, distill, exports --------------------------- #
    Format(
        "comparison",
        "a saved comparison",
        "comparison",
        "yaml",
        _x("comparisons/{comparison}/comparison.yaml"),
        writer="detail.storage.comparisons:write_comparison_yaml",
        readers=("detail.storage.comparisons:read_comparison_yaml",),
        spec="24",
        open={
            "provenance.environment": "keyed by package name",
            "provenance.recordings": "keyed by recording id",
            "provenance.recordings.*.members": "keyed by member id",
            "provenance.recordings.*.videos": "keyed by video part",
            "screened_labels": "keyed by label id",
        },
        column_types=_PROVENANCE_TYPES,
        shapes=(
            ShapeChange(
                1,
                1,
                "The shape at the first release. `windows` holds `anchor`,"
                ' `"recording_start"` or `"subject_start"` (#151).',
                raises=False,
                old_meaning="a `windows` without `anchor` was built over each"
                " unit's coverage span (read as `subject_start`)",
                sample_set=_SET,
            ),
        ),
    ),
    Format(
        "comparison_tables",
        "a saved comparison's tables",
        "comparison",
        "csv",
        _x("comparisons/{comparison}/*.csv", "comparisons/{comparison}/methods.txt"),
        numbered_by="comparison",
        writer="detail.analysis.comparison_report:write_result_tables",
        spec="24",
        shapes=_FIRST,
    ),
    Format(
        "dataset_record",
        "a dataset's record",
        "dataset",
        "yaml",
        _x("datasets/{dataset}/dataset.yaml"),
        writer="detail.storage.datasets:write_dataset_yaml",
        readers=("detail.storage.datasets:read_dataset_yaml",),
        spec="12",
        rewritten=True,
        in_run_folder=True,
        open={
            "per_class": "keyed by class id",
            "source.detect_runs": "keyed by recording id",
            "source.example_sets": "keyed by recording id",
            "source.tracking_runs": "keyed by recording id",
        },
        shapes=_FIRST,
    ),
    Format(
        "yolo_dataset",
        "a dataset's images and labels, in the trainer's layout",
        "dataset",
        "external",
        _x(
            "datasets/{dataset}/data.yaml",
            "datasets/{dataset}/images/**",
            "datasets/{dataset}/labels/**",
            "datasets/{dataset}/teacher.npz",
        ),
        writer="detail.storage.datasets:write_data_yaml",
        spec="12",
    ),
    Format(
        "model_record",
        "a trained model's record",
        "model",
        "yaml",
        _x("models/{model}/model.yaml")
        + _at("model_cache", "imported/{model}/model.yaml"),
        writer="detail.storage.models:write_model_yaml",
        column_types={
            # The trainer backend's version, or none where it is not installed.
            "trained_with.version": "null|str",
            "provenance.trained_with.version": "null|str",
        },
        readers=("detail.storage.models:read_model_yaml",),
        spec="12",
        rewritten=True,
        in_run_folder=True,
        open={
            "hyperparams": "a trainer's own",
            "metrics": "a trainer's own",
            "provenance.hyperparams": "a trainer's own",
            "provenance.metrics": "a trainer's own",
            "provenance.trained_with.args": "a trainer's own",
            "teacher.detect_runs": "keyed by recording id",
            "teacher.tracking_runs": "keyed by recording id",
            "trained_with.args": "a trainer's own",
        },
        shapes=_FIRST,
    ),
    Format(
        "model_preview",
        "a trained model's preview picture",
        "picture",
        "media",
        _x("models/{model}/preview.png")
        + _at("model_cache", "imported/{model}/preview.png"),
        writer="detail.pipeline.training:_capture_preview",
        readers=("detail.models.distilled:_copy_preview",),
        spec="12",
    ),
    Format(
        "trainer_output",
        "a trainer's own output and weights",
        "model",
        "external",
        _x("models/{model}/run/**") + _at("model_cache", "imported/{model}/weights/**"),
        spec="12",
    ),
    Format(
        "distill_run",
        "a distill run's record",
        "run",
        "yaml",
        _x("distill/{run}/distill.yaml"),
        writer="detail.storage.distill_runs:write_run",
        readers=("detail.storage.distill_runs:read_run",),
        spec="12",
        rewritten=True,
        in_run_folder=True,
        open={
            "config.teacher.detect_runs": "keyed by recording id",
            "config.teacher.tracking_runs": "keyed by recording id",
        },
        shapes=_FIRST,
    ),
    Format(
        "export_run",
        "an export run's record",
        "run",
        "yaml",
        _x("exports/{run}/export_run.yaml"),
        writer="detail.storage.export_runs:write_export_yaml",
        readers=("detail.storage.export_runs:read_export_yaml",),
        spec="18",
        rewritten=True,
        in_run_folder=True,
        open={"params.options": "a target's own"},
        shapes=_FIRST,
    ),
    # ---- the workspace and the machine ----------------------------------------------- #
    Format(
        "tool_run",
        "a tool run's record",
        "run",
        "yaml",
        _at("workspace", "tools/{tool}/{run}/tool.yaml"),
        writer="detail.storage.tool_runs:write_tool_run",
        readers=("detail.storage.tool_runs:read_tool_run",),
        spec="27",
        rewritten=True,
        in_run_folder=True,
        open={"config": "a tool's own", "result": "a tool's own"},
        shapes=_FIRST,
    ),
    Format(
        "quick_segment_test",
        "Quick segment's sampled frames",
        "run",
        "json",
        _at(
            "workspace",
            "tools/{tool}/{run}/test.json",
            "tools/{tool}/{run}/timestamps/{part}.npy",
        ),
        numbered=False,
        readers=("detail.tools.quick_segment:read_sampled",),
        spec="27",
        in_run_folder=True,
        open={
            "frame_results[].counts": "keyed by prompt",
            "prompt_colors": "keyed by prompt",
        },
        shapes=_FIRST,
    ),
    Format(
        "machine_storage",
        "this computer's storage settings",
        "settings file",
        "yaml",
        _at("config_dir", "storage.yaml"),
        writer="detail.storage.roots:register_root",
        readers=("detail.storage.locations:read_storage",),
        spec="2",
        rewritten=True,
        open={"": "several copies of Detail on one computer share it"},
        shapes=_FIRST,
    ),
    Format(
        "machine_credentials",
        "this computer's credentials",
        "settings file",
        "yaml",
        _at("config_dir", "credentials.yaml"),
        numbered=False,
        writer="detail.storage.credentials:set_hf_token",
        readers=("detail.storage.credentials:get_hf_token",),
        spec="1",
        rewritten=True,
        open={"": "several copies of Detail on one computer share it"},
        shapes=_FIRST,
    ),
    Format(
        "skeleton_entry",
        "a skeleton in this computer's library",
        "skeleton",
        "yaml",
        _at("model_cache", "skeletons/{skeleton}/skeleton.yaml"),
        writer="detail.storage.skeleton_library:write",
        readers=("detail.storage.skeleton_library:list_records",),
        spec="26",
        shapes=_FIRST,
    ),
    Format(
        "model_weights",
        "a publisher's model files",
        "model",
        "external",
        _at("model_cache", "**"),
        spec="5",
        remainder=True,
    ),
    Format(
        "preview_index",
        "the preview cache's index of videos",
        "cache",
        "json",
        _at("preview_cache", "index.json"),
        numbered=False,
        writer="detail.storage.previews:_write_index",
        readers=("detail.storage.previews:_read_index",),
        spec="3",
        rewritten=True,
        cache=True,
        open={"": "keyed by a video's resolved path"},
        shapes=_FIRST,
    ),
    Format(
        "preview_proxy",
        "a video's preview",
        "cache",
        "media",
        _at("preview_cache", "proxies/{key}/proxy.mp4"),
        spec="3",
        cache=True,
    ),
    Format(
        "preview_frames",
        "which source frame each preview frame shows",
        "cache",
        "zarr",
        _at("preview_cache", "proxies/{key}/frames.zarr"),
        writer="detail.storage.previews:write_frames",
        readers=("detail.storage.previews:read_frames",),
        spec="3",
        cache=True,
        shapes=_FIRST,
    ),
    Format(
        "preview_masks",
        "a tracking run's masks at preview size",
        "cache",
        "zarr",
        _at("preview_cache", "proxies/{key}/masks/{masks}.zarr"),
        writer="detail.storage.previews:MaskWriter",
        readers=("detail.storage.previews:read_masks",),
        spec="3",
        cache=True,
        shapes=_FIRST,
    ),
    # ---- what an export writes ----------------------------------------------------- #
    Format(
        "export_manifest",
        "an export's record",
        "export",
        "yaml",
        _at("export_folder", "export.yaml"),
        writer="detail.api.exporters:write_export",
        readers=("detail.api.exporters:read_manifest",),
        spec="18",
        shapes=_FIRST,
    ),
    Format(
        "comparison_report_manifest",
        "a comparison report's list of files",
        "export",
        "json",
        _at("export_folder", "manifest.json"),
        numbered=False,
        writer="detail.analysis.comparison_report:_write_manifest",
        spec="24",
        open={
            "artifacts": "keyed by file path",
            "provenance.environment": "keyed by package name",
            "provenance.recordings": "keyed by recording id",
            "provenance.recordings.*.members": "keyed by member id",
            "provenance.recordings.*.videos": "keyed by video part",
        },
        column_types=_PROVENANCE_TYPES,
        shapes=_FIRST,
    ),
    Format(
        "experiment_archive",
        "an experiment archive",
        "archive",
        "external",
        _at("export_folder", "*.tar", "*.tar.gz", "*.tgz"),
        writer="detail.storage.export:export_experiment",
        readers=("detail.storage.export:read_manifest",),
        spec="15",
    ),
    Format(
        "export_files",
        "an export's tables, figures and files for other programs",
        "export",
        "external",
        _at("export_folder", "**"),
        spec="18",
        remainder=True,
    ),
    # ---- files a person hands in, or Detail writes for handing on ------------------ #
    *(
        Format(
            name,
            title,
            noun,
            "yaml",
            _at("user_file", ""),
            spec=spec,
        )
        for name, title, noun, spec in (
            ("bundle_manifest", "an import bundle's manifest", "manifest", "3"),
            ("labels_manifest", "a behavior labels manifest", "manifest", "3"),
            ("heading_definition_file", "an exported heading", "file", "14"),
            ("stream_preset_file", "an exported importer setup", "file", "3"),
            ("skeleton_file", "an exported skeleton", "file", "26"),
            ("example_set_file", "an exported example set", "file", "26"),
            ("archive_manifest", "an experiment archive's manifest", "archive", "15"),
            ("measures_manifest", "a measures export's record", "export", "23"),
        )
    ),
)


FORMATS: dict[str, Format] = {row.name: row for row in _ROWS}

#: A single job's record, and a distill run's: `pending` at the add to the job queue,
#: `running` when its worker (a distill's first stage) starts, the outcome after.
_STATUS = "status adopted by a reconcile"

#: Every file Detail writes into a run folder after the run's own outputs.
MAY_WRITE_IN_RUN: tuple[MayWrite, ...] = (
    MayWrite("notes.md", "any", "the user's note"),
    # The job queue (DESIGN_PLAN.md section 6, *The job queue*, *Stored formats*): a run
    # waits `pending` from its add; its worker writes its own `pid` and the `gpus` it was
    # given when it starts; reconcile fails a `pending` run no queue lists; and a run's
    # coordinator, started again after a restart, settles each recording that was cut
    # off, which resets the recording's entry as a retry does.
    MayWrite(
        "job.json",
        "keys",
        "status adopted by a reconcile, a stop or a cancel; a worker's own pid and the"
        " GPUs it was given, written at its start",
        ("status", "error", "progress", "pid", "gpus"),
    ),
    MayWrite(
        "run.yaml",
        "keys",
        "status adopted by a reconcile or a cancel",
        ("status", "per_recording.*.status", "per_recording.*.error"),
    ),
    MayWrite(
        "run.yaml",
        "at start: keys",
        "a retry or a resume sets the status back and resets each rerun"
        " recording's entry; so does a run's coordinator, started again after a"
        " restart, for each recording the restart cut off; a retry of a record that"
        " does not say which runs it reads adds them",
        ("status", "per_recording.*", "upstream_runs"),
    ),
    MayWrite(
        "libraries.yaml",
        "at start: any",
        "a retry or a resume is a new start, and records the libraries it starts with",
    ),
    MayWrite(
        "build.yaml",
        "at start: any",
        "a job started again in its own run folder records the code it now runs",
    ),
    MayWrite("analysis.yaml", "keys", _STATUS, ("status", "error")),
    MayWrite("model.yaml", "keys", _STATUS, ("status", "error")),
    MayWrite("dataset.yaml", "keys", _STATUS, ("status", "error")),
    MayWrite("export_run.yaml", "keys", _STATUS, ("status", "error")),
    MayWrite(
        "distill.yaml",
        "keys",
        _STATUS,
        ("status", "error", "stages.*.status", "stages.*.error"),
    ),
    MayWrite("node_cache.zarr/*", "replace", "a cache"),
    MayWrite("frames/*", "replace", "a cache"),
    MayWrite("snapshots/*", "add", "an export or a comparison pins a result"),
    MayWrite("audit.csv", "append", "human decisions"),
    MayWrite("clip_review.csv", "append", "human decisions"),
    MayWrite("history.jsonl", "append", "the log of edits"),
    MayWrite("activity.csv", "append", "the activity log"),
    MayWrite("worker.log", "any", "a log"),
    MayWrite("coordinator.log", "any", "a log"),
    MayWrite("*.lock", "any", "a lock"),
    MayWrite(".ids.yaml", "any", "the id mark"),
    MayWrite(".ids.lock", "any", "a lock"),
    MayWrite("cancel", "any", "a request to cancel"),
    MayWrite("stop", "any", "a request to stop"),
    # Written by the run's coordinator once it holds its experiment, and removed when
    # the run is queued again.
    MayWrite("coordinator.pid", "any", "live process state"),
    MayWrite("tool.pid", "any", "live process state"),
    MayWrite("progress.json", "any", "live progress"),
    MayWrite("parts/*.json", "any", "live progress"),
)


def get(name: str) -> Format:
    """The line named ``name``.

    Raises:
        KeyError: no format has that name; the message names it.
    """
    try:
        return FORMATS[name]
    except KeyError:
        raise KeyError(f"no stored format is named {name!r}") from None


def current(name: str) -> int:
    """The number this Detail writes for ``name``, and the highest it reads."""
    return get(name).current


_TOKEN = re.compile(r"(\*\*/|\*\*|\*|\{[^{}]*\})")


def pattern_regex(pattern: str, *, folder: bool = False) -> re.Pattern[str]:
    """``pattern`` as a regular expression over a POSIX path from its root.

    ``{name}`` is one path segment that does not start with ``.``; ``{a,b}`` either
    alternative; ``*`` part of a segment; ``**`` any number of segments. With ``folder``,
    the pattern names a folder and every path under it matches too.
    """
    out = []
    for token in _TOKEN.split(pattern):
        if token == "**/":
            out.append(r"(?:[^/]+/)*")
        elif token == "**":
            out.append(r".*")
        elif token == "*":
            out.append(r"[^/]*")
        elif token.startswith("{") and "," in token:
            out.append("(?:" + "|".join(map(re.escape, token[1:-1].split(","))) + ")")
        elif token.startswith("{"):
            out.append(r"[^/.][^/]*")
        else:
            out.append(re.escape(token))
    tail = r"(?P<inside>/.*)?" if folder else ""
    return re.compile("(?P<unit>" + "".join(out) + ")" + tail)


@dataclass(frozen=True)
class Match:
    """Where a path falls in the table: its line, the place that matched, and its unit.

    ``unit`` is the path of the file, or of the store or folder it is in, from the root.
    """

    format: Format
    pattern: str
    unit: str


def _compiled() -> dict[str, list[tuple[Format, str, re.Pattern[str]]]]:
    by_root: dict[str, list[tuple[Format, str, re.Pattern[str]]]] = {}
    for row in FORMATS.values():
        for root, pattern in row.places:
            if not pattern:
                continue
            regex = pattern_regex(pattern, folder=row.kind in FOLDER_KINDS)
            by_root.setdefault(root, []).append((row, pattern, regex))
    return by_root


_BY_ROOT: dict[int, dict[str, list[tuple[Format, str, re.Pattern[str]]]]] = {}


def _places(root: str) -> list[tuple[Format, str, re.Pattern[str]]]:
    key = id(FORMATS)
    if key not in _BY_ROOT:
        _BY_ROOT.clear()
        _BY_ROOT[key] = _compiled()
    return _BY_ROOT[key].get(root, [])


def matches(rel_path: str, root: str) -> list[Match]:
    """Every line that places ``rel_path`` under ``root``, the remainder line left out
    when another line matches. More than one entry is a mistake in the table."""
    found: list[Match] = []
    remainder: list[Match] = []
    for row, pattern, regex in _places(root):
        hit = regex.fullmatch(rel_path)
        if hit is None:
            continue
        entry = Match(row, pattern, hit.group("unit"))
        (remainder if row.remainder else found).append(entry)
    return found or remainder


def match_place(rel_path: str, root: str) -> Match | None:
    """The line, place and unit of ``rel_path`` under ``root``, or ``None``."""
    found = matches(rel_path, root)
    return found[0] if found else None


def match(rel_path: str, root: str) -> Format | None:
    """The line for the file at ``rel_path`` (relative POSIX) under ``root``.

    ``None`` for a file no line places: not a file of Detail's.
    """
    found = match_place(rel_path, root)
    return found.format if found else None
