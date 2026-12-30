"""Fail-closed guard: no GUI widget calls a known-slow seam inline on the UI thread.

A slow seam (a video frame decode, a run-data preview read, a synchronous export)
called directly in a widget ``__init__`` or slot freezes the GUI with no feedback,
the recurring "black preview / dead button" bug. Such work must run off the UI
thread: through ``detail/gui/busy.py``'s ``run_busy`` / ``run_progress``, a
``*Worker``, or the scrubber's ``set_decoder``.

This scans ``detail/gui`` for the seams and fails on any call not on a line that also
names an off-thread wrapper, unless the ``(file, seam)`` pair is on ``ALLOWED`` (the
shrinking list of not-yet-migrated surfaces). New inline offenders fail immediately;
migrated ones must be removed from ``ALLOWED`` (a stale entry also fails). ``ALLOWED``
shrinks to empty as the migration lands.

**A second class, added after a freeze this scan structurally could not see.** *A cost
model that assumes local disk, applied to a workspace that can be configured onto a network
share.* The seams above are method **calls**, so a ``name(`` pattern finds them;
``.recordings`` / ``.processing_runs`` / ``.analysis_runs`` are **properties** — no
parentheses, nothing to match — and each is an O(recordings) or O(runs) sweep of reads that
are individually tiny. This file reasoned its way out of covering exactly that shape ("a
small YAML is not a slow seam"), which is true on an SSD and false sixty times over on SMB:
Home's ``_ExperimentCard`` was measured at **seconds of blocking I/O for a single card**
on a workspace held on a share, and it scales with the number of experiments. So the property
seams are scanned too, on the same terms — a line that also names an off-thread wrapper is
fine, everything else needs an ``ALLOWED`` entry.

**A third class: a launch called inside the click that asks for it** (#274). A launch takes
the experiment's lock, imports the runner modules, checks its input against files that may sit
on a network share, writes the run's record and starts a process. The launch dialogs, Retry,
the comparison and the export window already started theirs off the UI thread; the four fit
windows and the model and distill pages' Resume did not, and no launch was a seam here, so
nothing said so. Every launch method is a seam now. They are not a hand-kept list:
``test_every_launch_method_is_a_seam`` reads the launches off ``require_experiment_lock``'s
callers, as ``tests/gui/test_launch_refusals.py`` does, so a launch added to the API is
scanned the day it is added or is listed in ``_LAUNCHES_NOT_SEAMS`` with the reason.
``tests/gui/test_launch_windows.py`` is the behaviour, through the six windows.

**A fourth class: a call that can wait for another process** (#285). The job queue's
``pick_up_requests`` and ``wake`` look like reads of one small file, and most of the time
they are. When the queue holds work and no scheduler runs they start one, and then they
wait: for a lock another process has, for the new scheduler to name itself (seconds, each),
and for a copy of Detail's code to be made. The app called both inside the open of an
experiment, so the window could stand still for that long with nothing said. They are seams
now, with ``ensure_scheduler``, the call under both that does the waiting.
``tests/gui/test_queue_on_open.py`` is the behaviour.

**A fifth class: a request another process answers, sent inside a click** (#287). Every
change of the job queue (pause, resume, move, start anyway, remove, cancel, the setting) is
a request the scheduler answers, and the sender waits up to ten seconds for the answer and
may start a scheduler first. Every read of the queue is a read of ``queue.json``, cheap and
still a file that may sit on a share. So **nothing of this computer's queue is asked on the
UI thread**: ``Queue.local(`` is the seam, wherever it is written, with the methods whose
names are theirs alone for a call through a bound name, and ``read_gpus(``, which asks the
GPU driver. A function that runs off the UI thread as a whole says so on the line
(``# off-thread``), like every other seam here.
``tests/gui/test_active_processes.py`` is the behaviour: each button's request is spied and
the spy records its thread.

The question before Remove from queue reads the queue file too (``remove_question(``), and
the quit prompt's second look at the open experiment's records costs what its first does
(``waiting_ids(``): both are seams. ``tests/gui/test_run_queue.py`` and
``tests/gui/test_status_notices.py`` are the behaviour for a waiting run's page and for the
queue's notice.

The window an interactive tool opens when it runs out of GPU memory asks which run of the
queue is on the GPU (``gpu_memory_holder(``) and which other GPU is free
(``pick_free_gpu_among(``, ``pick_free_gpu(``): seams too. ``tests/gui/test_gpu_memory.py``
is the behaviour.
"""

import re
from pathlib import Path

import detail

_GUI = Path(detail.__file__).parent / "gui"

# Method-call substrings that block the UI thread when run inline.
_SEAMS = (
    "get_frame(",
    "resolve_constructor(",
    "frame_timestamps(",
    "stream_events(",
    # A per-stream row count reads each stream's file to the end (#35: 3 s for one
    # 400,000-row sensor trace), so it is a seam like the read it replaced.
    "stream_row_counts(",
    "detection_preview(",
    "tracking_preview(",
    "input_image_preview(",
    "stream_preview(",
    "track_presence(",
    "frame_view(",
    "measure_run(",
    "track_continuity(",
    "check_examples(",
    ".export_ethogram(",  # dotted: skip the `def _export_ethogram(` method name
    "export_spatial_csv(",
    "export_metadata_csv(",
    "ensure_site_built(",
    # §20 calibration: the calls that do the work, not the ones that read its cache.
    # `load_results` reads a shard per searched unit and forces the extraction;
    # `read_behavior_output` / `.artifact(` grow with the artifact; `source_crop` is a video
    # seek per thumbnail.
    #
    # Deliberately **not** here: `frequency_curve(`, `candidates_at(` and
    # `score_distribution(`. Each is a bisect slice over the candidates `load_results` already
    # extracted, and the calibration view calls them on every drag *because* they are cheap —
    # listing them would mean allow-listing them straight back. Guarding `load_results` is
    # what makes them cheap, so that is the one to guard. `read_query_state(` is out for the
    # same reason a `read_recording` would be: a small YAML is not a slow seam.
    # Sweeps every run family of the open experiment. Added when the quit guard stopped
    # reading `.processing_runs` / `.analysis_runs` itself and started asking `api.active`:
    # the *cost* did not move, only the spelling, and a property seam that becomes a function
    # call in another package drops out of this scan silently. Guard the call instead.
    "active_ids(",
    "load_results(",
    # §3 video previews: what a run is missing is a stat (and, for a part never seen here, a
    # fingerprint read) per part, and a recording's tracking run is a YAML read per recording —
    # O(recordings) on what may be a share. The clustering page asks both off the UI thread.
    "missing_previews(",
    "clip_tiles.missing(",
    "clip_tiles.tracking_runs(",
    # §22 Time in session: each recording's first and last frame time, from its timestamp map
    # (a CSV parse per part, the first time) — O(recordings), read with the page off the UI
    # thread.
    "session_spans(",
    # §12 *Test cut-off…*: loads the teacher's model and labels a dozen frames.
    "test_keypoints(",
    "run_teacher_test(",
    "read_behavior_output(",
    ".artifact(",  # dotted: skip the `def artifact(` definition
    "source_crop(",
    # The masked forms are separate strings: `"source_crop("` does not match
    # `source_crop_masked(`, so the strip's thumbnail and playback decodes were outside the
    # scan the day they were written. `source_crops_masked(` is the span form — one open and
    # one seek for a whole clip, but still seconds of decode.
    "source_crop_masked(",
    "source_crops_masked(",
    # §22 clip window. One frame with every mask, the keypoint run the embedding read (its
    # whole series per part, the first time a part is asked for), the strips' curves over a
    # window of the kinematics sidecar; ranking a node's members on demand loads the fit
    # (megabytes) and ranks every member; an enlarged pane's export decodes and draws every
    # frame it writes.
    "clip_frame(",
    "clip_views(",
    "clip_curves(",
    "clip_has_points(",
    "typical_members(",
    "export_clip_pane(",
    # §22 clip montage. Finding a montage's clips ranks every member of a node; preparing
    # reads every clip's frame times and boxes; the exports decode and draw every frame they
    # write, a clip list reads every clip's frame span.
    "montage_members(",
    "clip_boxes(",
    "export_clip_gifs(",
    "export_clip_list(",
    # §24 comparisons. `rank_by_difference` is a permutation test -- 200 shuffles of every
    # observation -- and it ran three times per page open because three widgets each re-read
    # `stats.csv` and re-ranked it, about a second to open the page on a small cohort.
    # `_read_comparison(` is the one seam that does both, so guarding
    # it covers the read as well. `drift(` shells out to `git`.
    "rank_by_difference(",
    "_read_comparison(",
    # §21's repair: re-derives the whole §19 artifact — a shard read and a frame-view zarr per
    # analyzed unit, slow on a share.
    ".reproject(",  # dotted: skip the `def reproject(` definition
    ".drift(",  # dotted: skip the `def drift(` definition
    # `core/buildinfo` shells out to `git` — several processes for the build, a `fetch` over
    # the network for the update check. Module-qualified to skip the popover's
    # `def _check_for_updates(` slot and any other `history(`.
    # §19 audit reads. Each reads the run's artifact and its audit log — a file that may sit on
    # a network share. The one-by-one audit's draw and judge were here too, until that audit
    # was removed; it wrote an answer inline on every key press until the review that added
    # these.
    "audit_by_cluster(",
    "audit_decisions(",
    "audit_labels(",
    "audit_precision(",
    # A query run's review reads its search the first time: as slow as the shard load.
    "review_by_recording(",
    "review_clips(",
    "buildinfo.build_info(",
    "buildinfo.history(",
    "buildinfo.check_for_updates(",
    "buildinfo.head_sha(",
    "provenance.code_version(",
    # §26 example sets: a sample decodes frames (seconds), an add decodes one, and a marks
    # write rewrites the set's YAML and hashes its images — the labeling screen saves on
    # every click, so all three run through a worker.
    "sample_example_frames(",
    "add_example_frame(",
    "set_example_marks(",
    # §26 keypoints: every pose instance a detect run placed in one part — the whole part's
    # zarr, each column. The run viewer reads a frame at a time (`KeypointDetectRun.at`); a
    # surface wanting a part must read it off the UI thread.
    "keypoint_instances(",
    # §12 *Keypoint models in the catalog*: a restore unzips weights and may add a skeleton
    # to the library; an import copies and hashes them; reading a checkpoint loads it
    # through Ultralytics to learn its task, point count and flip_idx. Seconds, each.
    "import_model_archive(",
    "restore_model_archive(",
    ".import_model(",  # dotted: skip the `def _import_model(` slot
    "read_checkpoint(",
    # The clustering montage's tile pictures: a preview-cache read, crop, shrink and mask draw
    # per tile per tick. `LiveMontage` asks its worker; nothing calls a source inline.
    "source.frame(",
    # §22 BROWSE's cluster lane: a node's stretches through `NodeView.labelled_runs`, a Python
    # walk over every leaf run of the fit. INTERPRET asks for it on every node click, and it ran
    # inline on each one while BROWSE was a hidden tab.
    "labelled_runs(",
    # The launches (the third class above). The first seven are what the four fit windows
    # and the model and distill pages' Resume call. `.distill(` is dotted so that it is not
    # also `resume_distill(`, `cancel_distill(` and `delete_distill(`.
    # `start_keypoint_distill(` is the keypoint form's own call of `distill_keypoints`: a
    # seam too, or the Distill window's keypoint branch could call it inside the click, hidden
    # behind the comment on the one line that makes the launch. The last five were already
    # off the UI thread, or are called by no window.
    "generate_dataset(",
    "label_dataset(",
    "train_model(",
    ".distill(",
    "distill_keypoints(",
    "start_keypoint_distill(",
    "resume_training(",
    "resume_distill(",
    "run_processing(",
    "run_analysis(",
    "retry_run(",
    "run_comparison(",
    "keypoint_dataset(",
    # The job queue's calls that can start a scheduler and wait for it (the fourth class
    # above). `queue_store.wake(` is module-qualified so that no other `wake(` is taken
    # for it. The app's wake at start hands the function itself to a `BackgroundCall`,
    # with no parentheses, so it is no call on that line.
    "pick_up_requests(",
    "queue_store.wake(",
    "ensure_scheduler(",
    # The job queue from the app (the fifth class above). `Queue.local(` is every use of
    # this computer's queue: its reads (`state`, `find`, `entry`, `readers_of`) and its
    # requests (`pause`, `resume`, `move`, `remove`, `cancel`), whose names alone would
    # match half the package (`.move(`, `.remove(`, `.cancel(`, `.find(`). The rest are the
    # methods and functions whose names are the queue's own, for a call through a name the
    # queue was bound to: the two entry requests, Start anyway and the figures of its
    # question, the setting, the GPU's holder and the two notices. `.start_anyway(` is
    # dotted so that a method named `_confirm_start_anyway(` is not taken for it.
    "Queue.local(",
    "pause_entry(",
    "resume_entry(",
    ".start_anyway(",
    "start_anyway_figures(",
    "set_cpu_slots(",
    "gpu_holder(",
    "restart_notice(",
    "rebuilt_notice(",
    # One reading of the computer's GPUs asks the driver, which can take a while and can
    # hang (#283). A window takes it once, in a `BackgroundCall`.
    "read_gpus(",
    # The out-of-memory window of an interactive tool (`gui/gpu_memory.py`): which run of
    # the queue is on the GPU is a read of the queue's file under another name
    # (`gpu_memory_holder(` does not contain `gpu_holder(`), and the GPU ticked under
    # Choose another GPU is a reading of the GPUs, by either of its two names.
    "gpu_memory_holder(",
    "pick_free_gpu(",
    "pick_free_gpu_among(",
    # The question before Remove from queue reads the queue file for its answer.
    "remove_question(",
    # The quit prompt's second look at the open experiment's records, beside `active_ids(`.
    "waiting_ids(",
)

#: Launch methods this scan does not look for, and why. An entry that is no longer a launch
#: fails (`test_every_launch_method_is_a_seam`).
_LAUNCHES_NOT_SEAMS: dict[str, str] = {
    "_queue_job": (
        "`Experiment._queue_job`, private: the shared end of the single-job launches "
        "(the copy, the record, the `add`). A window reaches it only through a public "
        "launch method, each of which is a seam"
    ),
    "_add_distill": (
        "`Experiment._add_distill`, private: the shared end of the distill launches. A "
        "window reaches it only through `distill`, `distill_keypoints` or "
        "`resume_distill`, each of which is a seam"
    ),
    "_start": (
        "`Recording._start`, private: what a run's coordinator calls to start one "
        "recording's worker on the GPUs the queue gave it. No window calls it"
    ),
    "run_export": (
        "four windows call `gui/animation_export.run_export`, another function of the same "
        "name that runs its own work through `run_progress`, on lines that name no wrapper. "
        "The export window is the launch's one caller, from a `BackgroundCall`; "
        "`tests/gui/test_launch_refusals.py` tells the two functions apart"
    ),
}

# Property seams: an O(recordings) / O(runs) sweep spelled as an attribute, so nothing
# above can match it. `\b` keeps `.recordings_dir` and `.recording_ids` out — the latter is
# the *listing*, one enumeration, which is what a caller wanting a count should reach for.
# `.recording_listing(` reads every `recording.yaml` just as `.recordings` does — it only
# keeps the ones it cannot read as rows (#152) — so it is the same seam under another name;
# a screen moved to it must not slip out of this scan.
_PROPERTY_SEAMS = {
    ".recordings": re.compile(r"\.recording(?:s|_listing)\b"),
    ".processing_runs": re.compile(r"\.processing_runs\b"),
    ".analysis_runs": re.compile(r"\.analysis_runs\b"),
}

# A seam call on a line that also names one of these is already off-thread.
_WRAPPERS = (
    "run_busy",
    "run_progress",
    "set_decoder",
    "lambda",
    "# off-thread",
    "BackgroundCall",
    "StageProgressWorker",
    "_CallTask",
    "_ExportWorker",
    "def compute",  # a decoder compute_fn run via set_decoder
)

# (file relative to gui/, seam) still called inline on the UI thread. Every preview,
# editor, export, and stream dialog is migrated, and so is the per-stream row count on the
# recording-detail streams table: "typically small streams" was the reason it stayed inline,
# and a 400,000-row trace froze the page for 3 s on every build (#35). It is a
# `BackgroundCall` filling the Rows column now, so no `stream_events(` allowance is left.
ALLOWED: set[tuple[str, str]] = {
    # --- the property seams, still built inline (see the second class above) ------- #
    # Home's card is migrated (`_card_facts` runs through a BackgroundCall), the experiment
    # overview always was, and the **rail** followed in #316 — `sections.py` now reads a
    # section's children in a `BackgroundCall` when that section opens, so its three entries
    # are gone from here. What remains is the launch/selection surfaces. Each entry is one
    # file's worth of sites; it shrinks as the migration lands, and a surface that stops
    # offending fails as a stale entry.
    # `closeEvent` asks which runs are in flight before deciding whether to prompt. It is the
    # one moment a blocking read is the lesser evil: the alternative is closing the window and
    # *then* discovering there was a distill run to offer to cancel. Kept declared rather than
    # migrated, and kept visible rather than dropped when the read moved into `api.active`.
    ("app.py", "active_ids("),
    # The same moment, the same records, read a second time to tell the runs that wait in
    # the job queue from those that run (`MainWindow._waiting_runs`).
    ("app.py", "waiting_ids("),
    ("comparison.py", ".recordings"),
    ("fit.py", ".processing_runs"),
    ("fit.py", ".recordings"),
    ("launch.py", ".recordings"),
    # `pages.py`'s `.analysis_runs` is gone: the analysis index reads its rows in a
    # `BackgroundCall` too. `.recordings` and `.processing_runs` remain for the surfaces that
    # still build inline — the metadata table, the runs index, the bundle-import validate and
    # two detail dialogs.
    ("pages.py", ".processing_runs"),
    ("pages.py", ".recordings"),
    ("start_from.py", ".analysis_runs"),
    ("start_from.py", ".processing_runs"),
    # A query run's AUDIT tab draws and writes inline: its batches are small and it predates
    # the audit seams. Clustering's AUDIT (`label_check.py`) does both off the UI thread.
}


def _seams_in(line: str) -> set[str]:
    """The seams a source line calls inline — empty if it is a comment or already wrapped.

    Factored out of the scan so the scan itself can be shown to catch something: a source
    scan that matches nothing passes vacuously forever, and this file had no such case.
    """
    stripped = line.strip()
    if stripped.startswith("#"):
        return set()
    # A definition is not a call site. `.artifact(` dodged this with a leading dot; a
    # module-level helper named after the work it does cannot, so say it once here.
    if stripped.startswith("def ") or stripped.startswith("async def "):
        return set()
    if any(wrapper in stripped for wrapper in _WRAPPERS):
        return set()
    found = {seam for seam in _SEAMS if seam in stripped}
    found |= {seam for seam, rx in _PROPERTY_SEAMS.items() if rx.search(stripped)}
    return found


def _violations() -> set[tuple[str, str]]:
    found = set()
    for path in _GUI.rglob("*.py"):
        rel = path.relative_to(_GUI).as_posix()
        for raw in path.read_text(encoding="utf-8-sig").splitlines():
            for seam in _seams_in(raw):
                found.add((rel, seam))
    return found


def test_no_unwrapped_slow_seam_outside_allowlist():
    new = _violations() - ALLOWED
    assert not new, (
        "slow seam called inline on the UI thread — wrap the call in "
        f"run_busy / run_progress (or add # off-thread if already off-thread): {new}"
    )


def test_the_scan_would_actually_catch_one():
    """Guard the guard: a source scan that matches nothing passes vacuously forever."""
    assert _seams_in("        rgb = preview.source_crop(sid, emb, 0, 12, 150)") == {
        "source_crop("
    }
    # ...and it does not fire on a call that is already off the UI thread, or on prose.
    assert (
        _seams_in("        run_busy(self, lambda: run.load_results(bid), self._show)")
        == set()
    )
    assert _seams_in("    # source_crop( is named in this comment, not called") == set()
    # The two spellings the streams table's Rows column has had: the old inline read, and
    # the count that replaced it, which is just as slow if called inline.
    assert _seams_in(
        '                n_events = len(self._recording.stream_events(s["name"]))'
    ) == {"stream_events("}
    assert _seams_in("        counts = self._recording.stream_row_counts()") == {
        "stream_row_counts("
    }
    assert (
        _seams_in(
            "        call = BackgroundCall(lambda: recording.stream_row_counts(), "
            "receiver=table)"
        )
        == set()
    )
    # The spelling the lane read had while it ran inline on every INTERPRET node click.
    assert _seams_in(
        "            for run in view.labelled_runs({str(int(node)): name}, apply_edits=False):"
    ) == {"labelled_runs("}


def test_the_scan_would_catch_an_inline_launch():
    """The six windows' launches, as each was written inside its slot before #274."""
    inline = {
        "            self.run_handle = self._experiment.generate_dataset(": (
            "generate_dataset("
        ),
        "            self.run_handle = self._experiment.label_dataset(": "label_dataset(",
        "            self.run_handle = self._experiment.train_model(": "train_model(",
        "            self.run_handle = self._experiment.distill(": ".distill(",
        "            return self._experiment.distill_keypoints(": "distill_keypoints(",
        "            run = self._experiment.resume_training(self._model_id)": (
            "resume_training("
        ),
        "            run = self._experiment.resume_distill(self._run_id)": (
            "resume_distill("
        ),
    }
    for line, seam in inline.items():
        assert _seams_in(line) == {seam}, line
    # Distill's keypoint branch reaches its launch through the form's function. Called inside
    # the click, that is the same freeze one call further away.
    assert _seams_in(
        "            self.run_handle = start_keypoint_distill(experiment, name, settings)"
    ) == {"start_keypoint_distill("}
    # ...and none fires on the launch as it is written now, handed to the launch thread,
    assert (
        _seams_in("            lambda _progress: experiment.distill(name, **settings),")
        == set()
    )
    assert (
        _seams_in("            lambda: experiment.resume_training(model_id),") == set()
    )
    # nor on the other calls that end in `distill(`, which start nothing.
    assert (
        _seams_in("            self._experiment.delete_distill(self._run_id)") == set()
    )


def test_the_scan_would_catch_a_queue_request_or_read_on_the_ui_thread():
    """Each button of the queue's screen as it would read with its request sent inside
    the click, and the page's read as it would read inside a timer's slot."""
    inline = {
        "        Queue.local().pause()": {"Queue.local("},
        "        Queue.local().move(entry.id, by=-1)": {"Queue.local("},
        "        Queue.local().cancel(entry.id)": {"Queue.local("},
        "        Queue.local().pause_entry(entry.id)": {"Queue.local(", "pause_entry("},
        "        Queue.local().start_anyway(entry.id)": {
            "Queue.local(",
            ".start_anyway(",
        },
        "        Queue.local().set_cpu_slots(self.cpu_slots())": {
            "Queue.local(",
            "set_cpu_slots(",
        },
        "        self._show(Queue.local().state())": {"Queue.local("},
        "        entry = Queue.local().find(experiment.dir, kind, run_id)": {
            "Queue.local("
        },
        # Through a name the queue was bound to: the binding is the line that is caught,
        "        queue = Queue.local()": {"Queue.local("},
        # and so is each call whose name is the queue's own.
        "            queue.resume_entry(entry.id)": {"resume_entry("},
        "        notice = queue.rebuilt_notice()": {"rebuilt_notice("},
        "        holder = queue.gpu_holder(gpu)": {"gpu_holder("},
        "        figures = api_queue.start_anyway_figures(entry.id)": {
            "start_anyway_figures("
        },
        "        reading = gpu_state.read_gpus()": {"read_gpus("},
    }
    for line, seams in inline.items():
        assert _seams_in(line) == seams, line
    # ...and none fires on the request as it is written now, handed to a busy call,
    assert _seams_in("            self._ask(lambda: Queue.local().pause())") == set()
    assert (
        _seams_in("        call = BackgroundCall(gpu_state.read_gpus, receiver=self)")
        == set()
    )
    # nor on a function that runs off the UI thread as a whole and says so,
    assert _seams_in("    queue = Queue.local()  # off-thread") == set()
    # nor on the page's own method that asks the question before Start anyway.
    assert _seams_in("        self._confirm_start_anyway(entry, figures)") == set()


def test_the_scan_would_catch_a_queue_call_inside_an_open_or_a_click():
    """The two calls as the app's open of an experiment made them before #285, and
    the call under both."""
    assert _seams_in("            queue_store.pick_up_requests()") == {
        "pick_up_requests("
    }
    assert _seams_in("            queue_store.wake()") == {"queue_store.wake("}
    assert _seams_in("        queue_store.ensure_scheduler(code)") == {
        "ensure_scheduler("
    }
    # ...and not on the two ways they are handed to a thread: the function itself, and
    # a call inside the function a `BackgroundCall` runs.
    assert (
        _seams_in("        wake = BackgroundCall(queue_store.wake, receiver=self)")
        == set()
    )
    assert (
        _seams_in("            queue_store.pick_up_requests()  # off-thread") == set()
    )
    assert _seams_in("            queue_store.wake()  # off-thread") == set()
    # Another object's `wake(` is not the queue's.
    assert _seams_in("        self._timer.wake()") == set()


def test_the_scan_would_catch_the_queue_reached_inside_a_click():
    """Each button of a waiting run's page as it would read written inside its slot, and
    the status check's read as it would read on the UI thread."""
    inline = (
        "        Queue.local().pause_entry(entry.id)",
        "        Queue.local().resume_entry(self._entry.id)",
        "        Queue.local().remove(entry_id)",
        "        entry = Queue.local().find(self._experiment_dir, kind, run_id)",
        "        queue = Queue.local()",
        "        text = api_queue.Queue.local().restart_notice()",
    )
    for line in inline:
        # Each reaches the queue, which is enough to be caught; a line that also names
        # a method whose name is the queue's own (`pause_entry(`) is caught twice.
        assert "Queue.local(" in _seams_in(line), line
    assert _seams_in("        text = api_queue.remove_question(entry_id)") == {
        "remove_question("
    }
    assert _seams_in("        return api_active.waiting_ids(self._experiment)") == {
        "waiting_ids("
    }
    # ...and not on the ways the app does reach it: inside the function a thread runs,
    assert (
        _seams_in(
            "            lambda: Queue.local().find(experiment_dir, kind, run_id), "
            "receiver=self"
        )
        == set()
    )
    assert (
        _seams_in("            Queue.local().remove(entry_id)  # off-thread") == set()
    )
    # nor on a list's `remove(`, a path's or a dict's method of the same name.
    assert _seams_in("        self._rows.remove(row)") == set()
    assert _seams_in("        found = self._index.find(text)") == set()


def test_every_launch_method_is_a_seam():
    """The launches are read off the lock call every launch makes first, not kept by hand: a
    launch added to the API is scanned from the day it is added, or says here why not.
    """
    from tests.gui.test_launch_refusals import launch_methods

    launches = launch_methods()
    assert {"generate_dataset", "train_model", "resume_distill"} <= launches, launches
    stale = sorted(set(_LAUNCHES_NOT_SEAMS) - launches)
    assert not stale, f"_LAUNCHES_NOT_SEAMS names that are no longer launches: {stale}"
    unscanned = sorted(
        name
        for name in launches - set(_LAUNCHES_NOT_SEAMS)
        if not _seams_in(f"        run = self._experiment.{name}(run_id)")
    )
    assert not unscanned, (
        "launch methods no seam matches, so a window could call them inside a click: "
        f"{unscanned}. Add each to _SEAMS, or to _LAUNCHES_NOT_SEAMS with the reason"
    )


def test_the_scan_would_catch_a_property_seam():
    """The half a `name(` pattern is blind to — no parentheses, nothing to match on."""
    assert _seams_in("        n = len(self._experiment.recordings)") == {".recordings"}
    assert _seams_in("        rows = self._experiment.recording_listing().items") == {
        ".recordings"
    }
    assert _seams_in("        for run in experiment.processing_runs:") == {
        ".processing_runs"
    }
    # ...off-thread on the line, or handed to a worker, and it is not an offender.
    assert _seams_in("    runs = experiment.processing_runs  # off-thread") == set()
    assert (
        _seams_in(
            "        BackgroundCall(lambda: [_card_facts(e) for e in experiments])"
        )
        == set()
    )
    # ...and the listing, which is one enumeration rather than a read per recording, is
    # deliberately not a seam: it is what a caller wanting a *count* should reach for.
    assert _seams_in("        n = len(experiment.recording_ids)") == set()
    assert _seams_in("        root = experiment_store.recordings_dir(d)") == set()


def test_allowlist_has_no_stale_entries():
    stale = ALLOWED - _violations()
    assert (
        not stale
    ), f"ALLOWED entries are no longer inline offenders — remove them: {stale}"
