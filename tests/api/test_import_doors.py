"""Every door that brings data into a recording says how it went, through one bracket (#302).

**The class.** *Work that fills a record in a later step than the one that made it, where the
step not finishing leaves the record reading as finished.* A recording is made first
(``Experiment.add_recording``) and given its video and streams afterwards
(``Recording.add_video_part``, ``Recording.add_stream``). ``import_status`` says how that went,
and a missing one reads ``ready``. Only the queued import (``api/imports.py::import_data``)
wrote it. So an add called directly, which is what ``detail recording add-video``,
``detail recording add-stream``, the app's Add video part and Add stream windows and every
script do, left nothing when it did not finish: the recording read ``ready`` and held no video.

**How it hid.** Nothing is wrong at the line where it is written. ``add_video_part`` raised,
which is correct, and the recording it left is a valid one: a recording with no video is what a
metadata-only recording is. The report came from a script that imported 320 recordings, ran out
of memory on one, and on its next run skipped that one by name.

Three siblings sat beside it:

- **a process killed part-way** runs no handler at all, so marking only a raise would have left
  the same recording after the out-of-memory killer that was left after ``MemoryError``. The
  status is written *before* the work, with its owner (``storage/owner_file.py``), which is
  what ``Experiment.reconcile_imports`` settles. That half needs a real process and is in
  ``tests/api/test_killed_owner.py``;
- **a status nothing ever cleared**: a recording a queued import left ``failed`` stayed
  ``failed`` after its video was added by hand, because the add wrote no status either way;
- **a copy that failed** (a full disk is the usual reason) left the part's partial file, which
  no entry names; only a *stopped* copy removed it.

**The rule.** One bracket, ``storage/recording.py::importing``, is the only code that writes
``importing``, and with ``reconcile_imports`` the only code that writes ``failed``. Every
function that makes a recording hold video or a stream is reached through a door that enters
it, or joins the import already going. Both halves are source scans here, because a door added
next month is wrong at no line either; each door then has its behaviour checked below.

**Every raise marks, a refusal included.** A part of another size, a file that is not there and
a stream file that does not parse all leave ``failed``: the recording was given something that
is not in it. Marking only failures that started work would leave a script the same hole for a
video that was still being copied when it was read.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from dataclasses import dataclass
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

import detail
from detail.api import imports as imports_api
from detail.api import recording as recording_api
from detail.api.experiment import Experiment
from detail.core import atomic
from detail.core.errors import UserInputError
from detail.storage import owner_file
from detail.storage import recording as recording_store
from detail.storage import streams as streams_store
from detail.storage import video as video_store

_SOURCE = Path(detail.__file__).parent

_EVENTS_CSV = "seconds,code,label\n1.0,5,press\n2.0,,release\n"

OUT_OF_MEMORY = MemoryError("[Errno 12] Cannot allocate memory")


def _video(path: Path, size: int = 16) -> Path:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (size, size)
    )
    for i in range(4):
        writer.write(np.full((size, size, 3), i * 40, np.uint8))
    writer.release()
    return path


@dataclass(frozen=True)
class Door:
    """One way data is added to a recording: the call, and the work inside it."""

    #: The public method on ``Recording``.
    method: str
    #: Makes the call: ``(recording, folder of input files)``.
    add: Callable
    #: ``(module, function)`` of a step of the work, replaced to make the add fail part-way.
    work: tuple[object, str]
    #: Whether the recording holds what was added.
    holds: Callable


def _add_stream_from_preset(recording, files: Path) -> None:
    recording.save_stream_preset("presses", "events_csv", None, overwrite=True)
    recording.add_stream_from_preset("events", files / "events.csv", "presses")


DOORS = {
    "add_video_part": Door(
        "add_video_part",
        lambda recording, files: recording.add_video_part(files / "clip.mp4"),
        (video_store, "generate_timestamps"),
        lambda recording: len(recording.video_parts) == 1,
    ),
    "add_video_part, referenced": Door(
        "add_video_part",
        lambda recording, files: recording.add_video_part(
            files / "clip.mp4", storage="reference"
        ),
        (video_store, "generate_timestamps"),
        lambda recording: len(recording.video_parts) == 1,
    ),
    "add_stream": Door(
        "add_stream",
        lambda recording, files: recording.add_stream(
            "events", files / "events.csv", "events_csv"
        ),
        (streams_store, "write_canonical_csv"),
        lambda recording: [s["name"] for s in recording.streams] == ["events"],
    ),
    "add_stream_from_preset": Door(
        "add_stream",
        _add_stream_from_preset,
        (streams_store, "write_canonical_csv"),
        lambda recording: [s["name"] for s in recording.streams] == ["events"],
    ),
}


@pytest.fixture
def files(tmp_path) -> Path:
    """A folder holding one small video and one events file."""
    folder = tmp_path / "inputs"
    folder.mkdir()
    _video(folder / "clip.mp4")
    (folder / "events.csv").write_text(_EVENTS_CSV, encoding="utf-8")
    return folder


@pytest.fixture
def experiment(tmp_path) -> Experiment:
    return Experiment.create("p", tmp_path / "experiments")


def _raising(exc: BaseException) -> Callable:
    def work(*args, **kwargs):
        raise exc

    return work


def _stored_status(recording) -> str | None:
    """``import_status`` as the file holds it: ``None`` when no import ever wrote it."""
    return recording_store.read_recording(recording.dir).get("import_status")


# --------------------------------------------------------------------------- #
# Each door: failed, stopped, going, in
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("door", DOORS.values(), ids=list(DOORS))
def test_an_add_that_fails_leaves_the_recording_failed_and_raises_unchanged(
    door, experiment, files, monkeypatch
):
    """The report: made, then its video did not go in, and it read ``ready``."""
    recording = experiment.add_recording("mouse_07")
    with monkeypatch.context() as broken:
        broken.setattr(*door.work, _raising(OUT_OF_MEMORY))
        with pytest.raises(MemoryError) as raised:
            door.add(recording, files)

    assert raised.value is OUT_OF_MEMORY
    assert not door.holds(recording)
    assert recording.import_status == "failed"
    assert _stored_status(recording) == "failed"
    assert not recording_store.import_owner_path(recording.dir).exists()
    # Visible wherever imports are listed, not only to a caller that asks this recording.
    assert [(run["name"], run["status"]) for run in experiment.import_runs] == [
        ("mouse_07", "failed")
    ]

    door.add(recording, files)  # the same add, with nothing in its way

    assert door.holds(recording)
    assert recording.import_status == "ready"


@pytest.mark.parametrize("door", DOORS.values(), ids=list(DOORS))
@pytest.mark.parametrize(
    "stop", [KeyboardInterrupt(), video_store.ImportStopped()], ids=["ctrl-c", "stop"]
)
def test_an_add_that_is_stopped_leaves_the_recording_cancelled(
    door, stop, experiment, files, monkeypatch
):
    recording = experiment.add_recording("mouse_07")
    monkeypatch.setattr(*door.work, _raising(stop))

    with pytest.raises(type(stop)):
        door.add(recording, files)

    assert recording.import_status == "cancelled"
    assert not recording_store.import_owner_path(recording.dir).exists()


@pytest.mark.parametrize("door", DOORS.values(), ids=list(DOORS))
def test_an_add_reads_importing_and_names_its_owner_while_it_works(
    door, experiment, files, monkeypatch
):
    """What a process killed here leaves behind, and what settles it at the next open.

    Written before the work and not after it: a killed process runs no handler. The kill
    itself is ``test_killed_owner.py``'s, with a real process.
    """
    recording = experiment.add_recording("mouse_07")
    real = getattr(*door.work)
    seen: list[tuple[str | None, bool | None]] = []

    def work(*args, **kwargs):
        seen.append(
            (
                _stored_status(recording),
                owner_file.owner_alive(
                    recording_store.import_owner_path(recording.dir)
                ),
            )
        )
        return real(*args, **kwargs)

    monkeypatch.setattr(*door.work, work)
    door.add(recording, files)

    assert seen == [("importing", True)]
    assert recording.import_status == "ready"


@pytest.mark.parametrize("door", DOORS.values(), ids=list(DOORS))
def test_an_add_that_goes_in_is_listed_as_a_finished_import(door, experiment, files):
    """Listed beside the queued imports, which were the only ones that could be.

    ``detail recording add-video``, the Add video part window and a script all call these
    methods, and none of them wrote a status: the longest thing they do was the one import
    the Active processes listing (``Experiment.import_runs``) could not show.
    """
    door.add(experiment.add_recording("by_hand"), files)

    assert [(run["name"], run["status"]) for run in experiment.import_runs] == [
        ("by_hand", "complete")
    ]


# --------------------------------------------------------------------------- #
# One import, one status: a step of an import already going leaves the status to it
# --------------------------------------------------------------------------- #
def _statuses_written(monkeypatch) -> list[str]:
    real = recording_store.set_import_status
    written: list[str] = []

    def record(recording_dir, status, **kwargs):
        written.append(status)
        return real(recording_dir, status, **kwargs)

    monkeypatch.setattr(recording_store, "set_import_status", record)
    return written


def test_a_queued_import_is_one_import_however_many_parts_and_streams_it_adds(
    experiment, files, monkeypatch
):
    """Not ``ready`` after its first part: each add inside it joins it.

    A status that read ``ready`` between two parts would be the bug again, for the length of
    the second part: a process killed there would leave a recording short of video and
    saying it had everything.
    """
    spec = imports_api.RecordingImportSpec(
        name="two_parts",
        video_parts=[files / "clip.mp4", files / "clip.mp4"],
        streams=[
            imports_api.StreamImportSpec("events", "events_csv", files / "events.csv")
        ],
    )
    imports_api.create_shell(experiment, spec)
    written = _statuses_written(monkeypatch)

    imports_api.import_data(experiment, spec)

    assert written == ["importing", "ready"]
    recording = experiment.get_recording(spec.id)
    assert len(recording.video_parts) == 2 and len(recording.streams) == 1


def test_an_add_to_a_recording_whose_import_is_going_leaves_its_status_alone(
    experiment, files
):
    """``queued``, owned by a process that is running (this one): the queue's to settle."""
    spec = imports_api.RecordingImportSpec(
        name="queued", video_parts=[files / "clip.mp4"]
    )
    recording = imports_api.create_shell(experiment, spec)

    recording.add_stream("events", files / "events.csv", "events_csv")

    assert _stored_status(recording) == "queued"
    assert owner_file.owner_alive(recording_store.import_owner_path(recording.dir))


def test_an_add_takes_over_a_status_whose_owner_is_gone(experiment, files):
    """``importing``, left by a process that was killed: nothing else will ever finish it."""
    recording = experiment.add_recording("killed")
    recording_store.set_import_status(recording.dir, "importing")
    # This process's id with another start time: the importer is gone, as after a kill.
    recording_store.import_owner_path(recording.dir).write_text(
        f'{{"pid": {os.getpid()}, "create_time": 1.0}}', encoding="utf-8"
    )
    assert not recording_store.import_going(recording.dir)

    recording.add_video_part(files / "clip.mp4")

    assert recording.import_status == "ready"
    assert not recording_store.import_owner_path(recording.dir).exists()


def test_an_add_waiting_for_another_writes_no_status(experiment, files):
    """Stopped while it waits its turn, it started nothing: the status is the other add's."""
    recording = experiment.add_recording("busy")
    with atomic.file_lock(recording.dir / recording_api.VIDEO_LOCK_FILENAME):
        with pytest.raises(video_store.ImportStopped):
            recording.add_video_part(files / "clip.mp4", should_stop=lambda: True)

    assert _stored_status(recording) is None


# --------------------------------------------------------------------------- #
# The siblings
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("left", ["failed", "cancelled"])
def test_an_add_that_goes_in_clears_what_an_earlier_import_left(
    left, experiment, files
):
    """It stayed ``failed`` for good: the add that repaired it wrote no status either way."""
    recording = experiment.add_recording("repaired")
    recording_store.set_import_status(recording.dir, left, reason="why")

    recording.add_video_part(files / "clip.mp4")

    record = recording_store.read_recording(recording.dir)
    assert record["import_status"] == "ready"
    assert "import_error" not in record


def test_a_refused_part_leaves_the_recording_failed_and_its_video_as_it_was(
    experiment, files
):
    """A refusal marks too: the recording was given a part that is not in it."""
    recording = experiment.add_recording("two_sizes")
    recording.add_video_part(files / "clip.mp4")

    with pytest.raises(UserInputError, match="cannot be another part"):
        recording.add_video_part(_video(files / "wide.mp4", size=32))

    assert recording.import_status == "failed"
    assert [part["id"] for part in recording.video_parts] == ["part_001"]


def test_a_missing_file_leaves_the_recording_failed(experiment, files):
    recording = experiment.add_recording("typo")

    with pytest.raises(FileNotFoundError, match="video file not found"):
        recording.add_video_part(files / "no_such.mp4")

    assert recording.import_status == "failed"


@pytest.mark.parametrize(
    "failure",
    [OSError(28, "No space left on device"), KeyboardInterrupt()],
    ids=["disk-full", "ctrl-c"],
)
def test_a_copy_that_does_not_finish_leaves_no_partial_part(
    failure, experiment, files, monkeypatch
):
    """Only a *stopped* copy removed it; a full disk kept the file that had filled it."""
    recording = experiment.add_recording("big")

    def copy(src, dst, **kwargs):
        Path(dst).write_bytes(b"half a video")
        raise failure

    monkeypatch.setattr(video_store, "copy_with_progress", copy)
    with pytest.raises(type(failure)):
        recording.add_video_part(files / "clip.mp4")

    assert not (recording.dir / "video" / "part_001.mp4").exists()
    assert recording.video_parts == []


# --------------------------------------------------------------------------- #
# The scans: one bracket, and every writer behind a door that enters it
# --------------------------------------------------------------------------- #
#: status -> the functions that may write it, as ``(module under detail/, function)``. A status
#: not named here may be written anywhere: ``queued`` and a metadata-only shell's ``ready`` are
#: the queue's, ``cancelled`` is a decision several surfaces record.
ONLY_WRITTEN_BY = {
    "importing": {("storage/recording.py", "importing")},
    "failed": {
        ("storage/recording.py", "importing"),
        # A status left by a process that wrote no owner file, from before there were any.
        ("api/experiment.py", "reconcile_imports"),
    },
}

#: The function that puts the data in the record -> the door it is reached through.
WRITERS = {
    ("api/recording.py", "_add_video_part"): "add_video_part",
    ("api/recording.py", "_add_stream"): "add_stream",
}

_BRACKET = "_importing"


def _functions(tree: ast.AST):
    """Every function in ``tree`` with the names of the functions it is nested in."""

    def walk(node, outer):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                yield child, outer + (child.name,)
                yield from walk(child, outer + (child.name,))
            else:
                yield from walk(child, outer)

    yield from walk(tree, ())


def _own_nodes(function: ast.AST):
    """The nodes of a function that are not inside a function nested in it."""
    stack = list(ast.iter_child_nodes(function))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        yield node
        stack.extend(ast.iter_child_nodes(node))


def _called(node: ast.AST) -> str:
    if not isinstance(node, ast.Call):
        return ""
    func = node.func
    return func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")


def _statuses(arg: ast.AST) -> set[str]:
    """The statuses an argument can be; ``{"?"}`` for one that cannot be read off the source."""
    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
        return {arg.value}
    if isinstance(arg, ast.IfExp):
        return _statuses(arg.body) | _statuses(arg.orelse)
    return {"?"}


def _parsed(sources: dict[str, str], *needles: str) -> dict[str, ast.AST]:
    """The modules that hold one of ``needles``, parsed: a scan for a name reads only the
    files that spell it, which is a handful of the package's several hundred."""
    return {
        rel: ast.parse(text)
        for rel, text in sources.items()
        if any(needle in text for needle in needles)
    }


def status_writes(sources: dict[str, str]) -> set[tuple[str, str, str]]:
    """``(module, outermost function, status)`` for every ``set_import_status`` call."""
    found = set()
    for rel, tree in _parsed(sources, "set_import_status").items():
        for function, names in _functions(tree):
            if len(names) != 1:
                continue  # a nested function is reported under the one it is in
            for node in ast.walk(function):
                if _called(node) != "set_import_status":
                    continue
                arg = node.args[1] if len(node.args) > 1 else None
                for keyword in node.keywords:
                    if keyword.arg == "status":
                        arg = keyword.value
                for status in _statuses(arg) if arg is not None else {"?"}:
                    found.add((rel, names[0], status))
    return found


def misplaced_status_writes(sources: dict[str, str]) -> list[str]:
    out = []
    for rel, function, status in sorted(status_writes(sources)):
        if function == "set_import_status":
            continue  # the writer itself
        if status == "?":
            out.append(f"{rel}::{function} writes a status the scan cannot read")
        elif (rel, function) not in ONLY_WRITTEN_BY.get(status, {(rel, function)}):
            out.append(f"{rel}::{function} writes {status!r} by hand")
    return out


def writers(sources: dict[str, str]) -> set[tuple[str, str]]:
    """The functions that make a recording hold video or a stream.

    The two things ``Experiment.import_runs`` counts as imported: a ``video`` section put on
    a record, and a stream entry appended to one.
    """
    found = set()
    needles = ("append_stream_to_recording_yaml", '"video"]', "'video']")
    for rel, tree in _parsed(sources, *needles).items():
        for function, names in _functions(tree):
            if len(names) != 1:
                continue
            for node in ast.walk(function):
                appends_stream = _called(node) == "append_stream_to_recording_yaml"
                sets_video = isinstance(node, ast.Assign) and any(
                    isinstance(target, ast.Subscript)
                    and isinstance(target.slice, ast.Constant)
                    and target.slice.value == "video"
                    for target in node.targets
                )
                if appends_stream or sets_video:
                    found.add((rel, names[0]))
    return found


def unbracketed_calls(sources: dict[str, str], writer: str, door: str) -> list[str]:
    """Calls of ``writer`` that are not in ``door``, inside ``with self._importing():``."""
    out = []
    for rel, tree in _parsed(sources, writer).items():
        for function, names in _functions(tree):
            bracketed = {
                id(node)
                for block in _own_nodes(function)
                if isinstance(block, ast.With)
                and any(_called(item.context_expr) == _BRACKET for item in block.items)
                for node in ast.walk(block)
            }
            for node in _own_nodes(function):
                if _called(node) != writer:
                    continue
                if names[-1] != door:
                    out.append(f"{rel}::{names[-1]} calls {writer}, not {door}")
                elif id(node) not in bracketed:
                    out.append(f"{rel}::{door} calls {writer} outside the bracket")
    return out


@pytest.fixture(scope="module")
def package() -> dict[str, str]:
    """The source of every module of ``detail``, by its path under the package."""
    return {
        path.relative_to(_SOURCE).as_posix(): path.read_text(encoding="utf-8-sig")
        for path in _SOURCE.rglob("*.py")
    }


def test_only_the_bracket_writes_importing_and_failed(package):
    assert misplaced_status_writes(package) == []
    written = status_writes(package)
    for status, allowed in ONLY_WRITTEN_BY.items():
        for rel, function in allowed:
            assert (rel, function, status) in written, (
                f"{rel}::{function} no longer writes {status!r}: remove it from "
                "ONLY_WRITTEN_BY"
            )


def test_every_writer_of_video_or_a_stream_is_behind_a_door_that_enters_the_bracket(
    package,
):
    assert writers(package) == set(WRITERS), (
        "a function now makes a recording hold video or a stream (or one stopped): give it "
        "a door in WRITERS and a row in DOORS"
    )
    for (_, writer), door in WRITERS.items():
        assert unbracketed_calls(package, writer, door) == []
        assert door in {d.method for d in DOORS.values()}, f"{door} has no row in DOORS"


_HAND_WRITTEN = """
def add_keypoint_file(self, path):
    recording_store.set_import_status(self.dir, "importing")
    try:
        self._copy(path)
    except Exception:
        recording_store.set_import_status(self.dir, "failed")
        raise
    recording_store.set_import_status(self.dir, status)
"""

_NEW_WRITER = """
class Recording:
    def add_audio(self, path):
        def change(held):
            held["video"] = {"files": []}
        recording_store.update_recording(self.dir, change)

    def add_stream(self, name):
        self._add_stream(name)

    def add_everything(self, name):
        with self._importing():
            self._add_stream(name)

    def _add_stream(self, name):
        streams_store.append_stream_to_recording_yaml(self.dir, {"name": name})
"""


def test_the_scans_would_catch_a_second_bracket_and_a_door_without_one():
    assert misplaced_status_writes({"api/keypoints.py": _HAND_WRITTEN}) == [
        "api/keypoints.py::add_keypoint_file writes a status the scan cannot read",
        "api/keypoints.py::add_keypoint_file writes 'failed' by hand",
        "api/keypoints.py::add_keypoint_file writes 'importing' by hand",
    ]
    planted = {"api/recording.py": _NEW_WRITER}
    assert writers(planted) == {
        ("api/recording.py", "add_audio"),
        ("api/recording.py", "_add_stream"),
    }
    assert unbracketed_calls(planted, "_add_stream", "add_stream") == [
        "api/recording.py::add_stream calls _add_stream outside the bracket",
        "api/recording.py::add_everything calls _add_stream, not add_stream",
    ]


def test_the_scans_pass_the_bracket_itself_and_a_door_that_enters_it():
    bracket = """
def importing(recording_dir):
    set_import_status(recording_dir, "importing")
    try:
        yield
    except Exception:
        set_import_status(recording_dir, "failed")
        raise
    set_import_status(recording_dir, "ready")

def create_shell(experiment, spec):
    set_import_status(recording.dir, "queued" if spec.has_deferred_work else "ready")
"""
    door = """
class Recording:
    def add_stream(self, name):
        with self._importing():
            self._add_stream(name)
"""
    assert misplaced_status_writes({"storage/recording.py": bracket}) == []
    assert (
        unbracketed_calls({"api/recording.py": door}, "_add_stream", "add_stream") == []
    )
