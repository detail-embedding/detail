"""The file check reads every file of an experiment, reports what it cannot read, and
writes nothing.

``api/file_check.py`` is what a maintainer runs on real experiments before a change to a
writer goes out, and what a user runs when something will not open (``DESIGN_PLAN.md`` §15
*Unreadable items and the file check*). Two things would make it worse than nothing: a
check that changes the experiment it is asked about, and a check that says a file this
Detail wrote cannot be read. So every committed sample set must come back ``ok`` with no
byte and no modification time changed, and each kind of problem is planted one at a time
and found.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from detail.api import file_check
from detail.api.experiment import Experiment
from detail.core import formats
from detail.core.progress import OperationCancelled
from tests.stored_samples import place
from tests.stored_samples import reading

RECORDING = "recordings/recording_000"
EMBEDDING = f"{RECORDING}/embeddings/emb_01/embedding.yaml"


@pytest.fixture(scope="module", params=place.set_names())
def placed(request, tmp_path_factory):
    name = request.param
    return place.place_set(name, tmp_path_factory.mktemp("set") / name)


@pytest.fixture
def experiment_dir(placed, tmp_path):
    source = next(
        p.parent
        for p in placed.rglob("config.yaml")
        if p.parent.parent.name == "workspace"
    )
    target = tmp_path / "workspace" / source.name
    shutil.copytree(source, target)
    return target


def _state(folder: Path) -> dict:
    return {
        p.relative_to(folder).as_posix(): (p.stat().st_mtime_ns, p.stat().st_size)
        for p in folder.rglob("*")
    }


def _edit(path: Path, change) -> None:
    body = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    change(body)
    path.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")


def _raise_number(path: Path, format: str) -> None:
    _edit(path, lambda b: b.update(schema_version=formats.current(format) + 1))


def _by_path(report) -> dict:
    return {result.path: result for result in report.files}


def test_every_committed_set_is_read_whole_and_nothing_is_written(placed):
    with reading.machine_at(placed):
        for config in sorted(placed.rglob("config.yaml")):
            if config.parent.parent.name != "workspace":
                continue
            before = _state(config.parent)
            report = file_check.check_experiment_files(config.parent)
            assert report.ok, file_check.report_text(report)
            assert report.counts["ok"] == len(report.files) > 500
            assert report.experiment == config.parent.name
            assert report.experiment_number == 1
            assert report.detail_version.startswith("v")
            assert _state(config.parent) == before


def test_deep_reads_every_chunk_and_agrees(experiment_dir):
    before = _state(experiment_dir)
    quick = file_check.check_experiment_files(experiment_dir)
    deep = file_check.check_experiment_files(experiment_dir, deep=True)
    assert deep.ok and [r.path for r in deep.files] == [r.path for r in quick.files]
    assert _state(experiment_dir) == before


def test_a_newer_a_damaged_and_a_users_own_file(experiment_dir):
    _raise_number(experiment_dir / EMBEDDING, "embedding_record")
    (experiment_dir / "analysis/an_01/analysis.yaml").write_text(
        "a: [", encoding="utf-8"
    )
    (experiment_dir / "notes from me.txt").write_text("mine", encoding="utf-8")
    before = _state(experiment_dir)
    report = file_check.check_experiment_files(experiment_dir)
    assert _state(experiment_dir) == before
    found = _by_path(report)
    newer = found[EMBEDDING]
    assert (newer.status, newer.format, newer.number) == (
        "newer",
        "embedding_record",
        2,
    )
    assert (
        newer.reason == "This run was made by a newer Detail. Update Detail to open it."
    )
    assert newer.detail.endswith("number 2; this Detail reads up to 1")
    damaged = found["analysis/an_01/analysis.yaml"]
    assert (damaged.status, damaged.format) == ("unreadable", "analysis_run")
    assert "cannot be read: line 1" in damaged.reason
    mine = found["notes from me.txt"]
    assert (mine.status, mine.format, mine.reason) == ("not_detail", None, "")
    assert not report.ok
    assert [r.path for r in report.problems] == [
        "analysis/an_01/analysis.yaml",
        EMBEDDING,
    ]
    assert report.counts == {
        "ok": len(report.files) - 3,
        "not_detail": 1,
        "newer": 1,
        "pre_release": 0,
        "unreadable": 1,
    }


def test_a_users_own_file_alone_is_not_a_problem(experiment_dir):
    (experiment_dir / "notes from me.txt").write_text("mine", encoding="utf-8")
    assert file_check.check_experiment_files(experiment_dir).ok


def test_a_damaged_zarr_store_is_one_unreadable_row(experiment_dir):
    store = sorted(experiment_dir.glob(f"{RECORDING}/detections/det_01/*.zarr"))[0]
    (store / "zarr.json").write_text("{", encoding="utf-8")
    report = file_check.check_experiment_files(experiment_dir)
    rel = store.relative_to(experiment_dir).as_posix()
    rows = [r for r in report.files if r.path.startswith(rel)]
    assert [(r.path, r.status) for r in rows] == [(rel, "unreadable")]


def test_an_unknown_setting_in_a_runs_stored_settings_is_read(experiment_dir):
    """A member this Detail does not know is not why a file is reported
    (``DESIGN_PLAN.md`` §2 *Members this Detail does not know*)."""
    _edit(
        experiment_dir / "runs/run_001/run.yaml",
        lambda body: body["config"].update(from_the_future=1),
    )
    result = _by_path(file_check.check_experiment_files(experiment_dir))[
        "runs/run_001/run.yaml"
    ]
    assert result.status == "ok"


def test_a_newer_experiment_is_reported_and_nothing_below_it_is_read(experiment_dir):
    _raise_number(experiment_dir / "config.yaml", "experiment_config")
    (experiment_dir / EMBEDDING).write_text("a: [", encoding="utf-8")
    report = file_check.check_experiment_files(experiment_dir)
    (only,) = report.files
    assert (only.path, only.status) == ("config.yaml", "newer")
    assert only.reason == (
        "This experiment was made by a newer Detail. Update Detail to open it."
    )
    assert report.experiment_number == 3 and not report.ok


def test_a_run_folder_with_no_record_is_listed_and_is_not_a_problem(experiment_dir):
    (experiment_dir / "runs/run_999").mkdir()
    report = file_check.check_experiment_files(experiment_dir)
    row = _by_path(report)["runs/run_999/"]
    assert (row.status, row.format) == ("not_detail", None)
    assert row.detail == "a run folder with no record: an id claimed and never written"
    assert report.ok


def test_not_an_experiment_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="holds no config.yaml"):
        file_check.check_experiment_files(tmp_path)


def test_check_paths_reads_a_staged_run_folder_as_its_final_place(
    experiment_dir, tmp_path
):
    final = f"{RECORDING}/embeddings/emb_01"
    staged = tmp_path / "staging" / "emb_01.partial"
    shutil.copytree(experiment_dir / final, staged)
    _raise_number(staged / "embedding.yaml", "embedding_record")
    rels = sorted(
        p.relative_to(staged).as_posix() for p in staged.rglob("*") if p.is_file()
    )
    before = _state(staged)
    report = file_check.check_paths(staged, rels, matched_as=final)
    assert _state(staged) == before
    statuses = {r.path: r.status for r in report.files}
    assert statuses.pop("embedding.yaml") == "newer"
    assert statuses and set(statuses.values()) == {"ok"}
    assert {r.format for r in report.files} >= {"embedding_record", "job_envelope"}
    assert report.experiment == "emb_01.partial"
    assert report.experiment_number is None and report.feature_problems == ()


def test_check_paths_without_matched_as_treats_root_as_the_experiment(experiment_dir):
    report = file_check.check_paths(experiment_dir, [EMBEDDING, "config.yaml"])
    assert [(r.path, r.format, r.status) for r in report.files] == [
        ("config.yaml", "experiment_config", "ok"),
        (EMBEDDING, "embedding_record", "ok"),
    ]


# --------------------------------------------------------------------------- #
# the experiment's number
# --------------------------------------------------------------------------- #
def holds_planted(body) -> bool:
    """A planted feature's detector: a detection job with more than one target."""
    job = body.get("job") if isinstance(body.get("job"), dict) else {}
    return job.get("type") == "detection"


PLANTED = formats.ExperimentFeature(
    id="planted_feature",
    label="a planted feature",
    stored="a detection job",
    why="an older copy would misread it (tests/api/test_check_files.py:1)",
    owner="this test",
    raised_by="detail.storage.experiment:require_number",
    detector="tests.api.test_check_files:holds_planted",
)


def test_a_feature_found_below_number_2_is_a_feature_problem(
    experiment_dir, monkeypatch
):
    monkeypatch.setitem(formats.EXPERIMENT_FEATURES, PLANTED.id, PLANTED)
    report = file_check.check_experiment_files(experiment_dir)
    assert report.features == ("planted_feature",)
    (problem,) = report.feature_problems
    assert problem.startswith(
        "a planted feature in recordings/recording_000/detections/"
    )
    assert problem.endswith("job.json, but config.yaml is at 1")
    assert not report.ok and report.problems == ()
    assert problem in file_check.report_text(report)


def test_the_same_feature_at_number_2_is_no_problem(experiment_dir, monkeypatch):
    monkeypatch.setitem(formats.EXPERIMENT_FEATURES, PLANTED.id, PLANTED)
    _edit(experiment_dir / "config.yaml", lambda body: body.update(schema_version=2))
    report = file_check.check_experiment_files(experiment_dir)
    assert report.features == ("planted_feature",) and report.feature_problems == ()
    assert report.ok and report.experiment_number == 2


# --------------------------------------------------------------------------- #
# progress and cancel
# --------------------------------------------------------------------------- #
def test_progress_lists_then_reads_and_advances_per_file(experiment_dir):
    reports = []
    report = file_check.check_experiment_files(
        experiment_dir,
        lambda stage, fraction, detail: reports.append((stage, fraction, detail)),
    )
    stages = [stage for stage, _, _ in reports]
    first_read = stages.index("Reading")
    assert set(stages[:first_read]) == {"Listing files"}
    assert set(stages[first_read:]) == {"Reading"}
    assert all(fraction == 0.0 for _, fraction, _ in reports[:first_read])
    assert reports[first_read - 1][2].endswith(" files")
    fractions = [fraction for _, fraction, _ in reports[first_read:]]
    assert fractions == sorted(fractions) and fractions[-1] == 1.0
    assert len(set(fractions)) > 100, "the fraction moves as files are read"
    read = [detail for _, _, detail in reports[first_read:] if detail]
    assert len(read) == len(report.files) and "config.yaml" in read


def test_cancelling_from_the_callback_stops_it_with_nothing_written(experiment_dir):
    before = _state(experiment_dir)
    seen = []

    def cancel_on_the_tenth_file(stage, fraction, detail):
        seen.append(stage)
        if seen.count("Reading") == 10:
            raise OperationCancelled

    with pytest.raises(OperationCancelled):
        file_check.check_experiment_files(experiment_dir, cancel_on_the_tenth_file)
    assert seen.count("Reading") == 10
    assert _state(experiment_dir) == before


# --------------------------------------------------------------------------- #
# the API method and the one renderer
# --------------------------------------------------------------------------- #
def test_the_experiments_method_gives_the_same_report(experiment_dir):
    _raise_number(experiment_dir / EMBEDDING, "embedding_record")
    direct = file_check.check_experiment_files(experiment_dir)
    through = Experiment.open(experiment_dir).check_files()
    assert through.files == direct.files and through.ok == direct.ok


def test_report_text(experiment_dir):
    _raise_number(experiment_dir / EMBEDDING, "embedding_record")
    (experiment_dir / "analysis/an_01/analysis.yaml").write_text(
        "a: [", encoding="utf-8"
    )
    (experiment_dir / "mine.txt").write_text("mine", encoding="utf-8")
    report = file_check.check_experiment_files(experiment_dir)
    count = len(report.files)
    assert file_check.report_text(report).splitlines() == [
        f"Checked {count:,} files in samples (experiment number 1) "
        f"with Detail {report.detail_version}",
        f"  {count - 3:,} read · 1 not Detail files · 1 made by a newer Detail · "
        "1 cannot be read",
        "  analysis/an_01/analysis.yaml",
        "    cannot be read: line 1, column 5: expected the node content, but found "
        "'<stream end>'.",
        f"  {EMBEDDING}",
        "    This run was made by a newer Detail. Update Detail to open it.",
        "    number 2; this Detail reads up to 1",
    ]
    everything = file_check.report_text(report, all_files=True).splitlines()
    assert len([line for line in everything if line == "    read"]) == count - 3
    assert "  mine.txt" in everything and "    not a Detail file" in everything


def test_a_clean_report_is_two_lines(experiment_dir):
    report = file_check.check_experiment_files(experiment_dir)
    lines = file_check.report_text(report).splitlines()
    assert len(lines) == 2 and lines[1] == f"  {len(report.files):,} read"
