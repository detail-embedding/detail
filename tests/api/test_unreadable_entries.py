"""One file that cannot be read costs its own item, and the item is listed with its reason.

**The class.** *A file that cannot be read costs more than the item it belongs to, or costs
it without a word.* Only ``config.yaml`` can stop an experiment from opening
(``DESIGN_PLAN.md`` §3 *One unreadable item stays small*). #152 fixed this for an
unreadable experiment on Home, for reconciles and for the Recordings table; these tests
hold it for every kind of item: a recording, one of its runs, one entry of a run list or
of ``streams[]``, an experiment-level record, and a file kept beside a run's outputs.

**How it hides.** A listing that skips what it cannot read looks right: nothing raises and
every row shown is correct. What is wrong is the row that is not there. So each case below
breaks exactly one file of a copy of the newest stored samples and asserts three things:
the experiment still opens and every listing still returns, the broken item is in
``unreadable_entries()`` with its kind, id, path and reason, and nothing else is.

No run is started: the samples are a finished experiment, and the listing only reads.

**Its inverse.** *An action that changes, deletes or overwrites an item this Detail cannot
read, because the check guarding it looked only at the items it can read.* Leaving a run
or a stream out of ``run_entries`` is right for a reader and wrong for a check that a name
is free or that nothing depends on something: in #181's first version, importing a stream
under the name of one a newer Detail wrote cleared that stream's folder (the name check
no longer saw it), and an arena that stream's tracking run used could be deleted. Such a
check reads ``recording_store.every_entry``; and ``update_recording`` refuses a write
that changes or drops an entry this Detail cannot use, with that entry's own reason, so
a writer added later is covered too. The tests under *an item that cannot be read is
never damaged* hold each.

**Deleting is the exception** (decided 2026-12-19): nobody is kept from removing data
because of which version made it. A delete of a run or a stream names the entry it
removes (``update_recording(removing=...)``), and goes ahead whatever made it.

**A writer walks past an entry it cannot use.** A writer that looks through a run list or
``streams[]`` for the entry it changes (a status, the next id, a stream's offset) walks
``recording_store.every_entry``. One that called ``entry.get`` on every entry stopped at
one that is not a mapping, and the reconcile every open runs is such a writer: a run still
marked active beside one kept the experiment from opening.

**A member this Detail does not know is not what makes an entry unusable**
(``DESIGN_PLAN.md`` §2 *Members this Detail does not know*): such an entry is used. An
entry this Detail cannot use is one that is not a mapping, or has a pre-release form.
No line of the table has an entry marker yet, so those tests plant one in a test copy
of the table (``entry_marker``).
"""

from __future__ import annotations

import dataclasses
import logging
import shutil
from pathlib import Path

import pytest
import yaml

from detail.api.experiment import Experiment
from detail.core import formats
from detail.core.errors import NewerFormatError
from detail.core.errors import PreReleaseFormatError
from detail.storage import recording as recording_store
from detail.storage import streams as streams_store
from detail.storage import unreadable_items
from tests.stored_samples import place

NEWEST = place.set_names()[-1]
RECORDING = "recordings/recording_000"


@pytest.fixture(scope="module")
def placed(tmp_path_factory):
    return place.place_set(NEWEST, tmp_path_factory.mktemp("set") / NEWEST)


@pytest.fixture
def experiment_dir(placed, tmp_path):
    """A copy of the samples' experiment that a test may break."""
    source = next(p.parent for p in placed.rglob("config.yaml"))
    target = tmp_path / "workspace" / source.name
    shutil.copytree(source, target)
    return target


def _edit(path: Path, change) -> None:
    body = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    change(body)
    path.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")


def _raise_number(path: Path, format: str) -> None:
    above = formats.current(format) + 1
    _edit(path, lambda body: body.update(schema_version=above))


def _everything_else_reads(experiment_dir: Path) -> Experiment:
    """Open the experiment and walk every listing: none may raise."""
    experiment = Experiment.open(experiment_dir)
    for recording in experiment.recording_listing().items:
        recording.detection_runs, recording.tracking_runs, recording.embedding_runs
        recording.keypoint_detect_runs, recording.keypoint_track_runs
        recording.streams
    experiment.processing_runs, experiment.analysis_runs, experiment.datasets
    experiment.models, experiment.comparisons, experiment.export_runs
    return experiment


def _only(entries):
    assert len(entries) == 1, [(e.kind, e.id, e.path) for e in entries]
    return entries[0]


def test_the_samples_have_no_unreadable_item(experiment_dir):
    assert Experiment.open(experiment_dir).unreadable_entries() == []


def test_an_empty_run_envelope_costs_that_run(experiment_dir):
    (experiment_dir / RECORDING / "detections/det_01/job.json").write_bytes(b"")
    experiment = _everything_else_reads(experiment_dir)
    entry = _only(experiment.unreadable_entries())
    assert (entry.kind, entry.id) == ("recording_run", "det_01")
    assert entry.path == f"{RECORDING}/detections/det_01/job.json"
    assert entry.reason.endswith("cannot be read: the file is empty.")
    recording = experiment.get_recording("recording_000")
    assert [e.id for e in recording.unreadable_runs()] == ["det_01"]


def test_a_newer_run_record_costs_that_run(experiment_dir):
    record = experiment_dir / RECORDING / "embeddings/emb_01/embedding.yaml"
    _raise_number(record, "embedding_record")
    experiment = _everything_else_reads(experiment_dir)
    entry = _only(experiment.unreadable_entries())
    assert (entry.kind, entry.id) == ("recording_run", "emb_01")
    assert entry.reason == (
        "This run was made by a newer Detail. Update Detail to open it."
    )
    assert "number 2; this Detail reads up to 1" in entry.detail


def test_a_pre_release_run_record_costs_that_run(experiment_dir):
    """An embedding run made with temporal stacking, which only a pre-release Detail made
    (#185): listed with the sentence, and everything else reads."""
    record = experiment_dir / RECORDING / "embeddings/emb_01/embedding.yaml"
    _edit(record, lambda body: body.update(temporal_stack_s=0.2))
    experiment = _everything_else_reads(experiment_dir)
    entry = _only(experiment.unreadable_entries())
    assert (entry.kind, entry.id) == ("recording_run", "emb_01")
    assert entry.reason == "Made by a pre-release Detail; not supported."
    assert "temporal stacking" in entry.detail


def test_an_unknown_member_in_an_analysis_record_is_read_past(experiment_dir):
    """A member this Detail does not know is never why an item is unreadable
    (``DESIGN_PLAN.md`` §2 *Members this Detail does not know*)."""
    record = experiment_dir / "analysis/an_01/analysis.yaml"
    _edit(record, lambda body: body["artifacts"][0].update(from_the_future=1))
    experiment = _everything_else_reads(experiment_dir)
    assert experiment.unreadable_entries() == []
    assert "an_01" in [ref.id for ref in experiment.analysis_runs]


def test_a_newer_recording_costs_the_recording_and_lists_none_of_its_runs(
    experiment_dir,
):
    _raise_number(experiment_dir / RECORDING / "recording.yaml", "recording_record")
    experiment = _everything_else_reads(experiment_dir)
    entry = _only(experiment.unreadable_entries())
    assert (entry.kind, entry.id) == ("recording", "recording_000")
    assert entry.reason == (
        "This recording was made by a newer Detail. Update Detail to open it."
    )
    assert entry.path == f"{RECORDING}/recording.yaml"
    listing = experiment.recording_listing()
    assert [e.id for e in listing.unreadable] == ["recording_000"]
    assert "recording_000" not in [r.id for r in listing.items]


def test_a_run_entry_with_an_unknown_member_is_used(experiment_dir):
    path = experiment_dir / RECORDING / "recording.yaml"
    _edit(path, lambda body: body["detection_runs"][1].update(from_the_future=1))
    experiment = _everything_else_reads(experiment_dir)
    assert experiment.unreadable_entries() == []
    recording = experiment.get_recording("recording_000")
    assert [r["id"] for r in recording.detection_runs] == ["det_01", "det_02", "det_03"]
    assert recording.detection_runs[1]["from_the_future"] == 1
    assert recording.unreadable_runs() == []


def test_a_run_entry_that_is_not_a_mapping_costs_that_run_only(experiment_dir):
    path = experiment_dir / RECORDING / "recording.yaml"
    _edit(path, lambda body: body["detection_runs"].__setitem__(1, "torn"))
    experiment = _everything_else_reads(experiment_dir)
    entry = _only(experiment.unreadable_entries())
    assert (entry.kind, entry.id) == ("recording_run", "detection_runs[1]")
    assert "an entry is not a mapping" in f"{entry.reason} {entry.detail}"
    recording = experiment.get_recording("recording_000")
    assert [r["id"] for r in recording.detection_runs] == ["det_01", "det_03"]
    assert recording.tracking_runs and recording.embedding_runs
    assert [e.id for e in recording.unreadable_runs()] == ["detection_runs[1]"]


def test_a_rewrite_carries_an_entry_with_an_unknown_member_through(experiment_dir):
    path = experiment_dir / RECORDING / "recording.yaml"
    _edit(path, lambda body: body["detection_runs"][1].update(from_the_future=1))
    Experiment.open(experiment_dir).get_recording("recording_000").set_name("renamed")
    stored = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    assert stored["name"] == "renamed"
    assert stored["detection_runs"][1]["from_the_future"] == 1


# --- an item that cannot be read is never damaged ------------------------------------ #


#: The member that gives an entry a pre-release form in these tests.
OLD_MEMBER = "session_id"
PRE_RELEASE = "Made by a pre-release Detail; not supported."


@pytest.fixture
def entry_marker(monkeypatch):
    """``recording.yaml``'s line with a marker for a pre-release form of an entry: one
    that names a session."""
    row = formats.get("recording_record")
    marker = formats.PreReleaseMarker(
        number=1,
        scope="entry",
        when=(formats.Condition("*[]", "has", OLD_MEMBER),),
        what="it names a session",
    )
    planted = dataclasses.replace(row, pre_release=(*row.pre_release, marker))
    monkeypatch.setitem(formats.FORMATS, "recording_record", planted)


def _refuse(
    experiment_dir: Path, list_name: str, named: str, recording: str = RECORDING
) -> Path:
    """Make the ``named`` entry of ``list_name`` one this Detail cannot use (needs
    ``entry_marker``)."""
    key = "name" if list_name == "streams" else "id"
    path = experiment_dir / recording / "recording.yaml"

    def change(body):
        entry = next(e for e in body[list_name] if e[key] == named)
        entry[OLD_MEMBER] = "s1"

    _edit(path, change)
    return path


def _files(folder: Path) -> list[str]:
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*"))


@pytest.mark.parametrize("name", ["scored", "SCORED"])
def test_a_new_stream_takes_neither_the_name_nor_the_folder_of_one_that_cannot_be_read(
    experiment_dir, tmp_path, name, entry_marker
):
    _refuse(experiment_dir, "streams", "scored")
    folder = experiment_dir / RECORDING / "streams/scored"
    before = _files(folder)
    raw = tmp_path / "behavior.csv"
    shutil.copy(folder / "raw/behavior.csv", raw)
    recording = Experiment.open(experiment_dir).get_recording("recording_000")
    # Its name check read only the streams it can use: it cleared the folder as a failed
    # import's leftovers, then found the name taken when it wrote the entry.
    with pytest.raises(ValueError, match="'scored'"):
        recording.add_stream(name, raw, "behavior_csv")
    assert _files(folder) == before


def test_an_arena_a_run_that_cannot_be_read_used_is_kept(experiment_dir, entry_marker):
    body = yaml.safe_load(
        (experiment_dir / RECORDING / "recording.yaml").read_text(encoding="utf-8-sig")
    )
    run = next(t for t in body["tracking_runs"] if t.get("arena_ids"))
    arena = run["arena_ids"][0]
    users = [
        t["id"] for t in body["tracking_runs"] if arena in (t.get("arena_ids") or [])
    ]
    for run_id in users:
        _refuse(experiment_dir, "tracking_runs", run_id)
    recording = Experiment.open(experiment_dir).get_recording("recording_000")
    assert recording.arena_dependents(arena) == users
    with pytest.raises(ValueError, match="used by tracking runs"):
        recording.delete_arena(arena)
    assert arena in [a["id"] for a in recording.arenas]


def test_a_stream_that_cannot_be_read_is_not_changed_but_can_be_deleted(
    experiment_dir, entry_marker
):
    path = _refuse(experiment_dir, "streams", "events")
    folder = experiment_dir / RECORDING / "streams/events"
    files, text = _files(folder), path.read_bytes()
    recording = Experiment.open(experiment_dir).get_recording("recording_000")
    with pytest.raises(PreReleaseFormatError, match=PRE_RELEASE):
        recording.set_stream_offset("events", 1_000_000)
    assert _files(folder) == files and path.read_bytes() == text
    recording.delete_stream("events")
    assert not folder.exists()
    assert "events" not in [
        entry.get("name")
        for entry in recording_store.every_entry(
            recording_store.read_recording(experiment_dir / RECORDING), "streams"
        )
    ]


def test_a_rewrite_that_changes_or_drops_an_entry_that_cannot_be_read_is_refused(
    experiment_dir, entry_marker
):
    path = _refuse(experiment_dir, "detection_runs", "det_02")
    text = path.read_bytes()
    recording_dir = experiment_dir / RECORDING
    with pytest.raises(PreReleaseFormatError, match=PRE_RELEASE):
        recording_store.set_run_status(
            recording_dir, "detection_runs", "det_02", "failed"
        )
    # A drop the write does not name as its delete: a writer that rebuilt the list
    # from the entries it can use.
    with pytest.raises(PreReleaseFormatError, match=PRE_RELEASE):
        recording_store.update_recording(
            recording_dir,
            lambda body: body.update(
                detection_runs=recording_store.run_entries(body, "detection_runs")
            ),
        )
    assert path.read_bytes() == text
    # Adding one is a writer's bug, said where it is written.
    with pytest.raises(ValueError, match="tracking_runs entry 'x'"):
        recording_store.update_recording(
            recording_dir,
            lambda body: body["tracking_runs"].append({"id": "x", OLD_MEMBER: "s1"}),
        )
    assert path.read_bytes() == text


def test_a_run_that_cannot_be_read_can_be_deleted(experiment_dir, entry_marker):
    path = _refuse(experiment_dir, "detection_runs", "det_02")
    output = experiment_dir / RECORDING / "detections/det_02"
    assert output.is_dir()
    recording = Experiment.open(experiment_dir).get_recording("recording_000")
    recording.delete_run("detection", "det_02")
    assert not output.exists()
    assert "det_02" not in [
        entry.get("id")
        for entry in recording_store.every_entry(
            recording_store.read_recording(experiment_dir / RECORDING),
            "detection_runs",
        )
    ]


def test_a_processing_run_with_a_run_that_cannot_be_read_deletes_all_of_them(
    experiment_dir, entry_marker
):
    # One run made emb_01 in every recording; this Detail cannot read the last one's.
    outputs = sorted(experiment_dir.glob("recordings/*/embeddings/emb_01"))
    assert len(outputs) > 1
    last = outputs[-1].parent.parent.name
    _refuse(experiment_dir, "embedding_runs", "emb_01", f"recordings/{last}")
    experiment = Experiment.open(experiment_dir)
    (made,) = [
        entry["processing_run_id"]
        for entry in experiment.get_recording("recording_000").embedding_runs
        if entry["id"] == "emb_01"
    ]
    experiment.delete_run(made)
    assert [folder for folder in outputs if folder.exists()] == []
    assert not (experiment_dir / "runs" / made).exists()


def test_a_stream_entry_with_an_unknown_member_is_used(experiment_dir):
    path = experiment_dir / RECORDING / "recording.yaml"
    _edit(path, lambda body: body["streams"][0].update(from_the_future=1))
    experiment = _everything_else_reads(experiment_dir)
    assert experiment.unreadable_entries() == []
    recording = experiment.get_recording("recording_000")
    assert "scored" in [s["name"] for s in recording.streams]


def test_a_stream_entry_that_is_not_a_mapping_costs_that_stream_only(experiment_dir):
    path = experiment_dir / RECORDING / "recording.yaml"
    _edit(path, lambda body: body["streams"].__setitem__(0, "torn"))
    experiment = _everything_else_reads(experiment_dir)
    entry = _only(experiment.unreadable_entries())
    assert (entry.kind, entry.id) == ("stream", "streams[0]")
    recording = experiment.get_recording("recording_000")
    assert "scored" not in [s["name"] for s in recording.streams]
    assert recording.detection_runs


def test_an_entry_that_is_not_a_mapping_stops_no_writer(experiment_dir):
    """A writer that walks a run list or ``streams[]`` itself (to set a status, take the
    next id, add a stream or set an offset) passes over an entry that is not a mapping
    and writes it back: the entry costs itself only. The reconcile every open runs is
    one of them, so a run still marked active beside such an entry stopped the
    experiment from opening."""
    path = experiment_dir / RECORDING / "recording.yaml"
    lists = (*recording_store.RUN_LISTS, recording_store.STREAMS_LIST)

    def tear(body: dict) -> None:
        for name in lists:
            body.setdefault(name, []).insert(0, "torn")
        body["detection_runs"][1]["status"] = "running"  # det_01; its job ended

    _edit(path, tear)
    experiment = Experiment.open(experiment_dir)
    assert experiment.reconcile_recording_runs() == 1
    recording = experiment.get_recording("recording_000")
    recording_store.set_run_status(recording.dir, "tracking_runs", "track_01", "failed")
    added = recording._reserve_run(
        "tracking_runs", "track", lambda run_id: {"id": run_id, "status": "pending"}
    )
    streams_store.append_stream_to_recording_yaml(
        recording.dir, {"name": "added", "clock": "stream_seconds"}
    )
    streams_store.set_stream_offset(recording.dir, "events", 5)

    stored = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    assert [stored[name][0] for name in lists] == ["torn"] * len(lists)
    det_01 = stored["detection_runs"][1]
    assert (det_01["id"], det_01["status"]) == ("det_01", "complete")
    tracking = {e["id"]: e["status"] for e in stored["tracking_runs"][1:]}
    assert tracking["track_01"] == "failed" and tracking[added] == "pending"
    streams = {s["name"]: s for s in stored["streams"][1:]}
    assert "added" in streams
    assert streams["events"]["alignment"]["offset_ns"] == 5


def test_an_unknown_member_inside_a_streams_metadata_is_the_importers_own(
    experiment_dir,
):
    path = experiment_dir / RECORDING / "recording.yaml"
    _edit(path, lambda body: body["streams"][0]["metadata"].update(anything=1))
    assert Experiment.open(experiment_dir).unreadable_entries() == []


def test_a_run_file_costs_only_itself(experiment_dir):
    machine = experiment_dir / RECORDING / "detections/det_01/machine.yaml"
    _raise_number(machine, "run_machine")
    experiment = _everything_else_reads(experiment_dir)
    entry = _only(experiment.unreadable_entries())
    assert (entry.kind, entry.id) == ("run_file", "det_01")
    assert entry.path.endswith("detections/det_01/machine.yaml")
    assert "newer Detail" in entry.reason
    recording = experiment.get_recording("recording_000")
    assert "det_01" in [r["id"] for r in recording.detection_runs]  # still offered
    assert recording.unreadable_runs() == []


def test_a_newer_experiment_does_not_open(experiment_dir):
    _raise_number(experiment_dir / "config.yaml", "experiment_config")
    with pytest.raises(NewerFormatError) as refused:
        Experiment.open(experiment_dir)
    assert str(refused.value) == (
        "This experiment was made by a newer Detail. Update Detail to open it."
    )


@pytest.mark.parametrize(
    "kind, record",
    [
        ("run", "runs/run_001/run.yaml"),
        ("analysis_run", "analysis/an_01/analysis.yaml"),
        ("dataset", "datasets/{id}/dataset.yaml"),
        ("model", "models/{id}/model.yaml"),
        ("distill", "distill/{id}/distill.yaml"),
        ("export_run", "exports/{id}/export_run.yaml"),
        ("comparison", "comparisons/{id}/comparison.yaml"),
        ("example_set", "examples/{id}/examples.yaml"),
    ],
)
def test_every_kind_of_experiment_level_item(experiment_dir, kind, record):
    folder, _, name = record.partition("/")
    found = sorted((experiment_dir / folder).glob(f"*/{name.split('/')[-1]}"))
    assert found, f"the samples hold no {kind}"
    found[0].write_text("not: [closed", encoding="utf-8")
    experiment = _everything_else_reads(experiment_dir)
    entry = _only(experiment.unreadable_entries(kinds={kind}))
    assert (entry.kind, entry.id) == (kind, found[0].parent.name)
    assert entry.path == found[0].relative_to(experiment_dir).as_posix()
    assert "not valid YAML" in entry.reason or "cannot be read" in entry.reason


def test_a_store_at_the_root_costs_that_store(experiment_dir):
    store = experiment_dir / "stream_presets.yaml"
    store.write_text("not: [closed", encoding="utf-8")
    experiment = _everything_else_reads(experiment_dir)
    entry = _only(experiment.unreadable_entries())
    assert (entry.kind, entry.id) == ("experiment_store", "stream_presets.yaml")


# --------------------------------------------------------------------------- #
# kinds, progress, and reading without writing
# --------------------------------------------------------------------------- #
def test_kinds_limits_the_answer_and_the_reading(experiment_dir, monkeypatch):
    (experiment_dir / RECORDING / "detections/det_01/job.json").write_bytes(b"")
    _raise_number(
        experiment_dir / "recordings/recording_001/recording.yaml", "recording_record"
    )
    experiment = Experiment.open(experiment_dir)
    read = []
    real = unreadable_items.folder_entries

    def spy(experiment_dir, folder, kind, item_id):
        read.append(kind)
        return real(experiment_dir, folder, kind, item_id)

    monkeypatch.setattr(unreadable_items, "folder_entries", spy)
    only = experiment.unreadable_entries(kinds={"recording"})
    assert [(e.kind, e.id) for e in only] == [("recording", "recording_001")]
    assert read == [], "kinds={'recording'} read a run folder"
    both = experiment.unreadable_entries(kinds={"recording", "recording_run"})
    assert [e.kind for e in both] == ["recording", "recording_run"]
    assert set(read) == {"recording_run"}


def test_files_false_reads_each_items_own_record_and_nothing_else(
    experiment_dir, monkeypatch
):
    """What a screen drawn on every open asks for: the record its listing already reads."""
    run_record = sorted(experiment_dir.glob("runs/*/run.yaml"))[0]
    _raise_number(run_record, "processing_run")
    (experiment_dir / RECORDING / "detections/det_01/job.json").write_bytes(b"")
    _raise_number(
        experiment_dir / RECORDING / "detections/det_02/machine.yaml", "run_machine"
    )
    experiment = Experiment.open(experiment_dir)
    scanned = []
    monkeypatch.setattr(
        unreadable_items,
        "folder_entries",
        lambda *args: scanned.append(args) or [],
    )
    found = experiment.unreadable_entries(files=False)
    assert [(e.kind, e.id) for e in found] == [("run", run_record.parent.name)]
    assert scanned == [], "files=False scanned a folder"
    assert experiment.get_recording("recording_000").unreadable_runs(files=False) == []
    assert scanned == []


def test_files_false_still_lists_a_run_entry_recording_yaml_refuses(
    experiment_dir, entry_marker
):
    _refuse(experiment_dir, "detection_runs", "det_02")
    experiment = Experiment.open(experiment_dir)
    recording = experiment.get_recording("recording_000")
    assert [e.id for e in recording.unreadable_runs(files=False)] == ["det_02"]
    found = experiment.unreadable_entries(kinds={"recording_run"}, files=False)
    assert [(e.kind, e.id) for e in found] == [("recording_run", "det_02")]


def test_an_unknown_kind_is_refused_naming_the_kinds(experiment_dir):
    with pytest.raises(ValueError, match="unknown kind of item 'recordings'"):
        Experiment.open(experiment_dir).unreadable_entries(kinds={"recordings"})


def test_it_writes_nothing(experiment_dir):
    (experiment_dir / RECORDING / "detections/det_01/job.json").write_bytes(b"")

    def state():
        return {
            p.relative_to(experiment_dir).as_posix(): (
                p.stat().st_mtime_ns,
                p.stat().st_size,
            )
            for p in experiment_dir.rglob("*")
            if p.is_file()
        }

    # Opened first: holding the experiment writes its lock folder, which is the open's
    # doing, not the listing's.
    experiment = Experiment.open(experiment_dir)
    before = state()
    experiment.unreadable_entries()
    assert state() == before


def test_progress_advances_per_item_and_names_it(experiment_dir):
    reports = []
    Experiment.open(experiment_dir).unreadable_entries(
        lambda stage, fraction, detail: reports.append((stage, fraction, detail))
    )
    assert {stage for stage, _, _ in reports} == {"Reading records"}
    fractions = [fraction for _, fraction, _ in reports]
    assert fractions == sorted(fractions) and fractions[0] == 0.0
    assert fractions[-1] == 1.0
    assert len(set(fractions)) > 20, "one report per item, not one per listing"
    details = [detail for _, _, detail in reports]
    assert "recording_000" in details and "run_001" in details


# --------------------------------------------------------------------------- #
# the CLI prints the item where it would have been, and still exits 0
# --------------------------------------------------------------------------- #
def _cli(*args: str):
    from click.testing import CliRunner

    from detail import cli

    result = CliRunner().invoke(cli.main, list(args), catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return result.output


def test_experiment_status_lists_every_unreadable_item_and_counts_them(
    experiment_dir, caplog
):
    (experiment_dir / RECORDING / "detections/det_01/job.json").write_bytes(b"")
    _raise_number(
        experiment_dir / RECORDING / "detections/det_02/machine.yaml", "run_machine"
    )
    _raise_number(
        experiment_dir / "recordings/recording_001/recording.yaml", "recording_record"
    )
    (experiment_dir / "analysis/an_01/analysis.yaml").write_text(
        "a: [", encoding="utf-8"
    )
    out = _cli("experiment", "status", "--experiment", str(experiment_dir))
    assert (
        "  recording_001  cannot be read: This recording was made by a newer Detail. "
        "Update Detail to open it." in out
    )
    # Once, in the recordings list, not again with the other items.
    assert out.count("recording_001  cannot be read") == 1
    assert (
        f"  det_01  {RECORDING}/detections/det_01/job.json cannot be read: "
        "the file is empty." in out
    )
    assert "  det_02  machine.yaml cannot be read: This run was made by" in out
    assert "  an_01  analysis/an_01/analysis.yaml cannot be read: line 1" in out
    assert (
        f'4 items cannot be read; run "detail experiment check {experiment_dir}" '
        "for details." in out
    )
    # Nor a second time on stderr (`test_every_list_command_prints_its_unreadable_item`).
    warned = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert not [m for m in warned if "newer Detail" in m or "cannot be read" in m]


def test_experiment_status_says_nothing_extra_when_everything_reads(experiment_dir):
    out = _cli("experiment", "status", "--experiment", str(experiment_dir))
    assert "cannot be read" not in out


@pytest.mark.parametrize(
    "command, record",
    [
        (("process", "list"), "runs/run_001/run.yaml"),
        (("analysis", "list"), "analysis/an_01/analysis.yaml"),
        (("dataset", "list"), "datasets/*/dataset.yaml"),
        (("train", "list"), "models/*/model.yaml"),
        (("distill", "list"), "distill/*/distill.yaml"),
        (("comparison", "list"), "comparisons/*/comparison.yaml"),
    ],
)
def test_every_list_command_prints_its_unreadable_item(
    experiment_dir, command, record, caplog
):
    path = sorted(experiment_dir.glob(record))[0]
    path.write_text("a: [", encoding="utf-8")
    out = _cli(*command, "--experiment", str(experiment_dir))
    shown = path.relative_to(experiment_dir).as_posix()
    assert f"  {path.parent.name}  {shown} cannot be read: line 1" in out
    assert out.count("cannot be read") == 1
    # Nothing configures logging, so Python prints a warning to stderr: the listing's
    # own skip logged at WARNING put the reason on a second line above the item's.
    # (Under pytest a capture handler takes it, so `out` cannot show that.)
    warned = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert not [m for m in warned if "cannot be read" in m], warned
    # After the readable ones, as `docs/cli.md` says. The last line with text: when the
    # read is slow (a busy computer, a coverage run) the command shows its progress bar
    # on stderr and clears it, which leaves a bare carriage return after the last line,
    # and `out` holds both streams.
    printed = [line for line in out.splitlines() if line.strip()]
    assert "cannot be read" in printed[-1], repr(out)


def test_recording_status_lists_its_unreadable_runs_and_streams(experiment_dir):
    path = experiment_dir / RECORDING / "recording.yaml"
    _edit(path, lambda body: body["detection_runs"].__setitem__(1, "torn"))
    _edit(path, lambda body: body["streams"].__setitem__(0, "torn"))
    _raise_number(
        experiment_dir / RECORDING / "detections/det_01/machine.yaml", "run_machine"
    )
    out = _cli(
        "recording",
        "status",
        "--experiment",
        str(experiment_dir),
        "--recording",
        "recording_000",
    )
    assert "  detection_runs[1]  " in out and "  streams[0]  " in out
    assert out.count("an entry is not a mapping") == 2
    assert "  det_01  machine.yaml cannot be read: " in out
    assert "detection: det_01" in out and "detection: det_02" not in out


def test_process_status_names_a_run_file_of_one_of_its_recordings(experiment_dir):
    _raise_number(
        experiment_dir / RECORDING / "detections/det_01/machine.yaml", "run_machine"
    )
    out = _cli("process", "status", "run_001", "--experiment", str(experiment_dir))
    assert "  det_01  machine.yaml cannot be read: " in out
    assert "recording_000: run=det_01 status=complete" in out
