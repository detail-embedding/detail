"""What a run records about its code and its libraries (``DESIGN_PLAN.md`` §6 *What each
run records*).

Two files. ``build.yaml`` is each job's own: the build, the Python version and the exact
library versions it ran with, for a person who opens the run folder. ``libraries.yaml`` is
a run's: written by the launch that started the run, and compared by each of the run's
workers with the libraries installed when that worker starts, because the libraries are
one shared environment and are not copied with the code.

**The class the check holds:** a run whose recordings were computed with different
libraries and nothing says so. A check that cannot run (no record, or one that cannot be
read) must refuse too: letting the work go ahead unchecked is the same fault.
"""

from __future__ import annotations

import platform

import pytest
import yaml

from detail.core import buildinfo
from detail.core import hostinfo
from detail.core.errors import LibrariesChangedError
from detail.core.errors import StoredFormatError
from detail.storage import run_facts
from tests import code_package
from tests import code_stand_in

CHANGED = "The libraries changed while this run was going. Start the rest again."
MISSING = (
    "The record of the libraries this run started with is missing, so they cannot be "
    "checked. Start the rest again."
)


def _on_disk(path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8-sig"))


# --- build.yaml -------------------------------------------------------------------- #
def test_a_job_records_the_build_and_the_libraries_it_ran_with(tmp_path):
    run_facts.record_build(tmp_path)
    record = _on_disk(tmp_path / "build.yaml")
    assert list(record) == [
        "schema_version",
        "label",
        "changes_since_label",
        "local_changes",
        "fingerprint",
        "commit",
        "commit_sha",
        "described",
        "python",
        "libraries",
    ]
    build = buildinfo.build_info()
    assert record["schema_version"] == 1
    assert record["commit_sha"] == build.commit_sha
    assert record["fingerprint"] == build.fingerprint
    assert record["described"] == build.described()
    assert record["python"] == platform.python_version()
    assert record["libraries"] == dict(hostinfo.package_versions())
    assert not any("gpu" in key.lower() for key in record)  # machine.yaml's, not this


def test_a_job_started_again_in_its_run_folder_replaces_its_build_record(
    tmp_path, monkeypatch
):
    run_facts.record_build(tmp_path)
    monkeypatch.setattr(hostinfo.platform, "python_version", lambda: "3.99.0")
    monkeypatch.setattr(run_facts.platform, "python_version", lambda: "3.99.0")
    run_facts.record_build(tmp_path)
    assert _on_disk(tmp_path / "build.yaml")["python"] == "3.99.0"


def test_a_build_record_that_cannot_be_written_never_fails_the_job(tmp_path):
    """A record about the work is not the work."""
    blocker = tmp_path / "a-file"
    blocker.write_text("", encoding="utf-8")
    run_facts.record_build(blocker / "run")  # no folder can be made there


# --- libraries.yaml ----------------------------------------------------------------- #
def test_the_reference_holds_the_launchers_python_and_libraries(tmp_path):
    copy = code_stand_in.session_copy()
    path = tmp_path / "run" / "libraries.yaml"
    written = run_facts.record_libraries(path, entry=None, copy_root=copy.root)
    record = _on_disk(path)
    assert list(record) == ["schema_version", "entry", "python", "libraries"]
    assert record["entry"] is None
    assert record["python"] == platform.python_version()
    assert record["libraries"] == dict(hostinfo.package_versions(names_from=copy.root))
    assert written == {key: record[key] for key in ("entry", "python", "libraries")}
    assert run_facts.read_libraries(path) == record


_WAITS = {
    "computer_id": "7e577e577e57",
    "queue": "0123456789abcdef",
    "reads": {
        "inputs": [
            {"recording_id": "recording_001", "module_id": "detection", "run_id": "d1"},
            {"recording_id": None, "module_id": "model", "run_id": "model_002"},
        ],
        "recordings": ["recording_001"],
    },
}


def test_the_reference_says_where_its_run_waits(tmp_path):
    """A launch writes which queue the run waits in and what the run will read, for
    another account of the computer, which cannot read that queue (#285). The queue is
    named by a random token: nothing says who someone is."""
    copy = code_stand_in.session_copy()
    path = tmp_path / "run" / "libraries.yaml"
    written = run_facts.record_libraries(
        path, entry="q3f9a1c", copy_root=copy.root, waits=_WAITS
    )
    record = _on_disk(path)
    assert list(record) == [
        "schema_version",
        "entry",
        "computer_id",
        "queue",
        "reads",
        "python",
        "libraries",
    ]
    assert run_facts.WAITS_MEMBERS == ("computer_id", "queue", "reads")
    assert {name: record[name] for name in run_facts.WAITS_MEMBERS} == _WAITS
    assert written == {
        key: value for key, value in record.items() if key != "schema_version"
    }
    assert run_facts.read_libraries(path) == record
    # A worker compares the python and the libraries, as before.
    run_facts.check_libraries(path)


@pytest.mark.parametrize("missing", run_facts.WAITS_MEMBERS)
def test_where_a_run_waits_is_written_whole_or_not_at_all(tmp_path, missing):
    """The three members are read together: a reference with two of them would be
    read as one from before they existed."""
    copy = code_stand_in.session_copy()
    path = tmp_path / "libraries.yaml"
    waits = {name: value for name, value in _WAITS.items() if name != missing}
    with pytest.raises(KeyError) as refused:
        run_facts.record_libraries(path, entry="q1", copy_root=copy.root, waits=waits)
    assert refused.value.args == (missing,)
    assert not path.exists()


def test_a_copied_reference_keeps_where_its_run_waits(tmp_path):
    """The new run of a cut-off single job waits in the queue of the run it replaces,
    and a reference put back is put back as it was: the three members are kept."""
    recorded = {
        "schema_version": 1,
        "entry": "q3f9a1c",
        **_WAITS,
        "python": "3.0.1",
        "libraries": {"numpy": "0.0.1"},
    }
    path = tmp_path / "libraries.yaml"
    run_facts.copy_libraries(path, recorded, entry="q0000aa")
    assert _on_disk(path) == {**recorded, "entry": "q0000aa"}
    # One written before a reference said where its run waits gains none of them.
    before = {key: value for key, value in recorded.items() if key not in _WAITS}
    run_facts.copy_libraries(path, before, entry="q3f9a1c")
    assert _on_disk(path) == before
    assert not set(run_facts.WAITS_MEMBERS) & set(_on_disk(path))


def test_a_new_start_replaces_the_reference(tmp_path):
    copy = code_stand_in.session_copy()
    path = tmp_path / "libraries.yaml"
    path.write_text(
        "schema_version: 1\npython: '0.0'\nlibraries: {}\n", encoding="utf-8"
    )
    run_facts.record_libraries(path, entry=None, copy_root=copy.root)
    assert _on_disk(path)["python"] == platform.python_version()


def test_a_run_from_before_has_no_reference(tmp_path):
    assert run_facts.read_libraries(tmp_path / "libraries.yaml") is None


def test_a_copied_reference_is_the_clicks_own_not_what_is_installed_now(tmp_path):
    """The new run of a cut-off single job is the same click as the cut-off run, and a
    retry's entry that is removed leaves the run with the reference it had. Either way
    the reference is written as it was recorded: reading what is installed now would
    let a reinstall since the click pass the check (#285)."""
    recorded = {
        "schema_version": 1,
        "entry": "q3f9a1c",
        "python": "3.0.1",
        "libraries": {"not-installed-here": "9.9", "numpy": "0.0.1"},
        "from_a_later_detail": ["kept"],
    }
    path = tmp_path / "new_run" / "libraries.yaml"
    path.parent.mkdir()
    path.write_text("schema_version: 1\npython: '0.0'\n", encoding="utf-8")

    run_facts.copy_libraries(path, recorded, entry="q3f9a1c")

    written = _on_disk(path)
    assert written == recorded
    assert list(written)[:4] == ["schema_version", "entry", "python", "libraries"]
    assert run_facts.read_libraries(path) == recorded
    # A worker that compares with it is refused: these are not the libraries here.
    with pytest.raises(LibrariesChangedError):
        run_facts.check_libraries(path)
    # The entry it belongs to is the caller's to say: none, for a run put back as it
    # was before runs were queued.
    run_facts.copy_libraries(path, recorded, entry=None)
    assert _on_disk(path) == {**recorded, "entry": None}


# --- the check ----------------------------------------------------------------------- #
@pytest.fixture
def reference(tmp_path):
    """A run's reference, as its launch wrote it a moment ago."""
    return code_stand_in.give_libraries(tmp_path)


def _rewrite(path, **changes) -> None:
    record = _on_disk(path)
    record["libraries"].update(changes.pop("libraries", {}))
    for name in changes.pop("without", ()):
        del record["libraries"][name]
    record.update(changes)
    path.write_text(yaml.safe_dump(record, sort_keys=False), encoding="utf-8")


def test_unchanged_libraries_pass(reference):
    run_facts.check_libraries(reference)


def test_each_difference_is_named_python_first(reference):
    """A changed version, a package that is there now and was not, one that was and is
    not: one line each, in the message a user reads in the failed recording."""
    numpy = hostinfo.metadata.version("numpy")
    _rewrite(
        reference,
        python="3.0.0",
        libraries={"numpy": "0.1", "gonesince": "4.2"},
        without=["psutil"],
    )
    with pytest.raises(LibrariesChangedError) as refused:
        run_facts.check_libraries(reference)
    assert str(refused.value) == (
        f"{CHANGED} Changed: python 3.0.0 → {platform.python_version()}; "
        f"gonesince 4.2 → not installed; numpy 0.1 → {numpy}; "
        f"psutil not installed → {hostinfo.metadata.version('psutil')}."
    )


@pytest.mark.parametrize(
    "damage",
    [
        lambda path: path.unlink(),
        lambda path: path.write_text("{not yaml", encoding="utf-8"),
        lambda path: path.write_text("", encoding="utf-8"),
        lambda path: path.write_text(
            "schema_version: 2\npython: x\n", encoding="utf-8"
        ),
        lambda path: path.write_text(
            "schema_version: 1\nentry: null\npython: x\nlibraries: [numpy]\n",
            encoding="utf-8",
        ),
    ],
    ids=["missing", "not-yaml", "empty", "newer", "libraries-not-a-map"],
)
def test_a_reference_that_is_missing_or_cannot_be_read_refuses_too(reference, damage):
    """A check that cannot run does not let the work go ahead."""
    damage(reference)
    with pytest.raises(LibrariesChangedError) as refused:
        run_facts.check_libraries(reference)
    assert str(refused.value) == MISSING


def test_a_check_that_cannot_read_this_processs_libraries_refuses_with_a_sentence(
    reference, tmp_path, monkeypatch
):
    """A worker lists its libraries by the names in the copy it runs from. When that list
    is damaged the comparison cannot be made: the job is refused with a sentence, and
    the reason travels with it for the log. It is never a bare crash, which would leave
    the job saying only that its worker ended."""
    source = tmp_path / "source"
    package = code_package.make_package(source)
    copy_root = tmp_path / "copies" / "abc"
    written = buildinfo.copy_package(package, copy_root / "detail")
    buildinfo.write_copy_facts(copy_root, source, fingerprint=written)
    code_package.use_package(monkeypatch, copy_root / "detail")
    (copy_root / "detail" / "_copy" / "dependencies.yaml").write_text(
        "{not yaml", encoding="utf-8"
    )
    with pytest.raises(LibrariesChangedError) as refused:
        run_facts.check_libraries(reference)
    assert str(refused.value) == (
        "The libraries installed here could not be read, so they cannot be checked. "
        "Start the rest again."
    )
    assert isinstance(refused.value.__cause__, StoredFormatError)
