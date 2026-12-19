"""One unreadable record costs its own row on a screen, never the screen (#152).

**The class.** *A screen that lists every record of a kind through a reader that raises on the
first one it cannot read.* One ``recording.yaml`` that would not parse stopped its experiment
from opening (the four reconciles on open read every recording), and with that patched over,
the Recordings table and the rail came up empty with nothing said: each read
``Experiment.recordings`` in a background worker whose failure handler did nothing. One
``config.yaml`` that would not parse did the same to Home, which read every experiment's name
while it built the cards, and to the Distill dialog's experiment list.

**How it hid.** Every fixture writes good records, and the readers are right to raise: a
computation over "every recording" must not quietly run over fewer. The listings that
``storage.dirscan.read_each`` already made tolerant were the run records
(``tests/storage/test_crash_consistency.py``); the recordings and the experiments themselves
were read through a strict property, which nothing compared with them.

**How a file gets that way** — each one reproduced, and each one below: a hand edit that
breaks the YAML, a sync tool's conflict markers, a copy cut short (to nothing, or to zeros on
NTFS), a file written by a newer Detail (``schema_version: 2``), one saved in a non-UTF-8
encoding, and one this user may not read.

**The rule.**

- A screen lists through a *listing* — :meth:`Experiment.recording_listing`,
  :meth:`Experiment.listing_all`, both ``storage.dirscan.list_each`` — which returns the
  records it read **and** an ``UnreadableEntry`` (file, reason) for each it could not.
  ``Listing`` is not iterable, so a screen has to decide what to show for the second half.
- ``Experiment.recordings`` and ``Experiment.list_all`` stay strict, for computations. The scan
  below fails on either in ``detail/gui/`` or ``detail/cli.py`` unless ``STRICT_ON_PURPOSE``
  says why.
- A permission error is skipped only by a listing that reports what it skipped
  (``dirscan.REPORTED_RECORD_ERRORS``); one that drops silently still raises on it.
"""

import ast
import os
import pathlib
import sys

import pytest
from click.testing import CliRunner

from detail.api.experiment import Experiment
from detail.cli import main
from detail.core.errors import UserInputError
from detail.storage import dirscan
from detail.storage import recording as recording_store

REPO = pathlib.Path(__file__).resolve().parents[2]

#: How each cause leaves ``recording.yaml``: a function of the good file's text.
DAMAGE = {
    "hand_edit": lambda good: good.replace("name:", "name", 1),
    "conflict_markers": lambda good: f"<<<<<<< HEAD\n{good}=======\n{good}>>>>>>> theirs\n",
    "copy_cut_short": lambda good: good[: len(good) // 3] + "name: [unclosed\n",
    "empty": lambda good: "",
    "zero_filled": lambda good: "\0" * len(good),
    "newer_detail": lambda good: good.replace("schema_version: 1", "schema_version: 2"),
    "not_utf8": lambda good: good.replace("Tank B", "Tank B \xe9t\xe9"),
}
#: Damage written as cp1252 bytes rather than UTF-8.
_ENCODINGS = {"not_utf8": "cp1252"}
CAUSES = sorted(DAMAGE) + ["no_permission"]

_POSIX_USER = sys.platform != "win32" and os.geteuid() != 0


def _break(path: pathlib.Path, cause: str) -> None:
    if cause == "no_permission":
        path.chmod(0)
        return
    text = DAMAGE[cause](path.read_text(encoding="utf-8-sig"))
    path.write_bytes(text.encode(_ENCODINGS.get(cause, "utf-8")))
    recording_store.clear_recording_cache()


@pytest.fixture(params=CAUSES)
def broken(request, tmp_path):
    """An experiment of two recordings whose second ``recording.yaml`` cannot be read."""
    if request.param == "no_permission" and not _POSIX_USER:
        pytest.skip("chmod 0 does not stop this user from reading the file")
    experiment = Experiment.create("study", tmp_path)
    experiment.create_recording("recording_001").set_name("Tank A")
    experiment.create_recording("recording_002").set_name("Tank B")
    target = experiment.dir / "recordings" / "recording_002" / "recording.yaml"
    _break(target, request.param)
    yield Experiment.open(experiment.dir)
    target.chmod(0o644)


def test_the_experiment_opens_and_every_reconcile_on_open_runs(broken):
    # What `MainWindow._activate_experiment` calls; any one raising kept the experiment shut.
    broken.reconcile_imports()
    broken.reconcile_runs()
    broken.reconcile_job_runs()
    broken.reconcile_recording_runs()
    broken.reconcile_distill_runs()


def test_the_listing_keeps_the_rest_and_names_the_file_it_could_not_read(broken):
    listing = broken.recording_listing()
    assert [r.name for r in listing.items] == ["Tank A"]
    (entry,) = listing.unreadable
    assert (entry.kind, entry.id) == ("recording", "recording_002")
    assert entry.path == "recordings/recording_002/recording.yaml"
    # The short form a row shows names the file relative to the experiment, not by the
    # absolute path, and says why on the same line.
    assert entry.detail.startswith(entry.path), entry.detail
    assert len(entry.detail) > len(entry.path) + 3, entry.detail
    assert "\n" not in entry.detail
    assert str(broken.dir) not in entry.detail, entry.detail


def test_a_listing_is_not_iterable_so_a_screen_decides_what_to_show(broken):
    with pytest.raises(TypeError):
        iter(broken.recording_listing())


def test_names_keep_an_unreadable_recording_under_its_id(broken):
    assert broken.recording_names() == {
        "recording_001": "Tank A",
        "recording_002": "recording_002",
    }


def test_a_name_is_not_checked_against_names_nobody_can_read(broken):
    # Its real name is in the file: "Tank C" may be it. Refusing, naming the file, is the
    # honest answer; the display map's id placeholder would have let a duplicate through.
    with pytest.raises((UserInputError, PermissionError)) as caught:
        broken.add_recording("Tank C")
    assert "recording_002" in getattr(caught.value, "text", str(caught.value))
    with pytest.raises((UserInputError, PermissionError)):
        broken.get_recording("recording_001").set_name("Tank C")


def test_an_id_still_resolves_and_a_typed_name_is_checked_strictly(broken):
    assert broken.resolve_recording("recording_001").id == "recording_001"
    with pytest.raises((UserInputError, PermissionError)):
        broken.resolve_recording("Tank A")


def test_the_strict_list_still_raises_naming_the_file(broken):
    with pytest.raises((UserInputError, PermissionError)) as caught:
        broken.recordings
    assert "recording_002" in getattr(caught.value, "text", str(caught.value))


def test_experiment_status_prints_the_rest_and_says_which_cannot_be_read(broken):
    result = CliRunner().invoke(
        main, ["experiment", "status", "--experiment", str(broken.dir)]
    )
    assert result.exit_code == 0, result.output
    assert "recordings: 2" in result.output
    assert "Tank A" in result.output
    line = next(line for line in result.output.splitlines() if "recording_002" in line)
    assert line.startswith("  recording_002  ") and line.count("cannot be read") == 1
    assert (
        "recordings/recording_002/recording.yaml cannot be read: " in line
        or "made by a newer Detail" in line
    )
    assert str(broken.dir) not in line  # the file is named from the experiment
    assert '1 item cannot be read; run "detail experiment check' in result.output


# --------------------------------------------------------------------------- #
# Experiments on Home
# --------------------------------------------------------------------------- #


def test_one_unreadable_config_costs_its_own_experiment(tmp_path, monkeypatch):
    from detail.storage import locations

    monkeypatch.setattr(locations, "DEFAULT_ROOT", tmp_path / "DetailExperiments")
    Experiment.create("healthy")
    broken = Experiment.create("broken")
    (broken.dir / "config.yaml").write_text("name: [unclosed\n", encoding="utf-8")

    listing = Experiment.listing_all()
    assert [e.name for e in listing.items] == ["healthy"]
    (entry,) = listing.unreadable
    assert (entry.kind, entry.id, entry.path) == ("experiment", "broken", "config.yaml")
    assert entry.detail.startswith("config.yaml cannot be read: line"), entry.detail


# --------------------------------------------------------------------------- #
# The seam: what a listing that reports may skip, and one that does not
# --------------------------------------------------------------------------- #


def _denied(_item_id, filename="/x/recordings/r/recording.yaml"):
    raise PermissionError(13, "Permission denied", filename)


@pytest.mark.parametrize(
    "absolute",
    ["/x/recordings/r/recording.yaml", r"C:\x\recordings\r\recording.yaml"],
    ids=["posix", "windows"],
)
def test_a_reporting_listing_counts_a_permission_error_as_unreadable(absolute):
    # The message names the file the way its OS spells it; the row names it relative and
    # POSIX on either (#200: on Windows the row carried the whole absolute path).
    listing = dirscan.list_each(
        ["r"],
        lambda item_id: _denied(item_id, absolute),
        kind="recording",
        path_of=lambda r: "recordings/r/recording.yaml",
    )
    (entry,) = listing.unreadable
    assert entry.detail == (
        "recordings/r/recording.yaml cannot be read: Permission denied"
    )


@pytest.mark.parametrize(
    "absolute",
    [
        "/data/old_recordings/e/recordings",
        "/data/recordings/e/recordings",
        r"D:\recordings\e\recordings",
    ],
    ids=["inside-a-folder-name", "a-parent-of-the-same-name", "the-same-on-windows"],
)
def test_a_file_is_named_from_its_own_folder_not_a_parent_of_the_same_name(absolute):
    # Found looking for `recordings` anywhere in the message, the row was cut mid-word under
    # `old_recordings/`, and named the parent under a workspace folder `recordings/` (#157).
    exc = PermissionError(13, "Permission denied", absolute)
    entry = dirscan.unreadable_entry("experiment", "e", "recordings", exc)
    assert entry.detail == "recordings cannot be read: Permission denied"


@pytest.mark.parametrize(
    "exc",
    [
        FileNotFoundError(
            2, "No such file or directory", "/x/recordings/r/recording.yaml"
        ),
        FileNotFoundError(
            2, "No such file or directory", r"C:\x\recordings\r\recording.yaml"
        ),
        OSError(
            64,
            "The specified network name is no longer available",
            r"C:\x\recordings\r\recording.yaml",
        ),
    ],
    ids=["missing-posix", "missing-windows", "share-gone-windows"],
)
def test_an_os_error_names_the_file_and_keeps_why(exc):
    # `str(OSError)` ends with the path, quoted; cut at the path, the row said only
    # "recordings/r/recording.yaml'" and lost the reason (#157).
    entry = dirscan.unreadable_entry(
        "recording", "r", "recordings/r/recording.yaml", exc
    )
    assert entry.detail == (
        f"recordings/r/recording.yaml cannot be read: {exc.strerror}"
    )


def test_a_silent_listing_still_raises_on_a_permission_error():
    # `read_each` with no `skipped` list drops what it cannot read with only a log line, so
    # it must not drop a file the user may simply lack the right to read.
    with pytest.raises(PermissionError):
        dirscan.read_each(["r"], _denied)
    skipped = []
    assert dirscan.read_each(["r"], _denied, skipped=skipped, kind="run") == []
    assert [e.id for e in skipped] == ["r"]


# --------------------------------------------------------------------------- #
# The scan: screen code reads through a listing
# --------------------------------------------------------------------------- #

#: The strict readers, and what a screen uses instead.
_STRICT = {
    "recordings": "Experiment.recording_listing()",
    "list_all": "Experiment.listing_all()",
}

#: ``"path:line"`` → why a screen reads strictly there on purpose. Empty: no screen does.
STRICT_ON_PURPOSE: dict[str, str] = {}


def _screen_files() -> list[pathlib.Path]:
    return sorted((REPO / "detail" / "gui").rglob("*.py")) + [
        REPO / "detail" / "cli.py"
    ]


def _strict_reads(source: str, name: str) -> list[str]:
    hits = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Attribute) and node.attr in _STRICT:
            hits.append(
                f"{name}:{node.lineno}: .{node.attr} — use {_STRICT[node.attr]}"
            )
    return hits


def _package_strict_reads() -> list[str]:
    hits = []
    for path in _screen_files():
        name = path.relative_to(REPO).as_posix()
        hits += _strict_reads(path.read_text(encoding="utf-8-sig"), name)
    return [h for h in hits if h.split(": .")[0] not in STRICT_ON_PURPOSE]


def test_no_screen_lists_through_a_strict_reader():
    assert _package_strict_reads() == [], (
        "a screen reads every recording or experiment through a reader that raises on the "
        "first one it cannot read, so one bad file empties the screen (#152). List through "
        "the listing, or record the site in STRICT_ON_PURPOSE with why"
    )


def test_every_strict_on_purpose_entry_still_excuses_something():
    found = set()
    for path in _screen_files():
        name = path.relative_to(REPO).as_posix()
        found |= {
            h.split(": .")[0]
            for h in _strict_reads(path.read_text(encoding="utf-8-sig"), name)
        }
    assert set(STRICT_ON_PURPOSE) <= found, set(STRICT_ON_PURPOSE) - found


@pytest.mark.parametrize(
    "source",
    [
        "rows = [r.name for r in experiment.recordings]",
        "for r in self._experiment.recordings:\n    pass",
        "n = len(list(exp.recordings))",
        "experiments = Experiment.list_all()",
    ],
)
def test_scan_catches_a_planted_strict_read(source):
    assert _strict_reads(source, "planted.py"), source


def test_scan_accepts_a_listing_and_a_private_attribute():
    source = (
        "items = experiment.recording_listing().items\n"
        "self._recordings.clear()\n"
        "listing = Experiment.listing_all()\n"
    )
    assert _strict_reads(source, "fine.py") == []
