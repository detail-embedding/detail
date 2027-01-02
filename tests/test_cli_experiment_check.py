"""``detail experiment check``: the file check from the command line.

The check itself is tested in ``tests/api/test_check_files.py``. This file holds what the
command adds: the exit status, that what it prints is ``report_text`` and nothing else,
``--all`` and ``--json``, and that it works on an experiment this Detail refuses to open,
because it never opens one.
"""

from __future__ import annotations

import json
import shutil

import pytest
import yaml
from click.testing import CliRunner

from detail import cli
from detail.api import file_check
from detail.core import formats
from tests.stored_samples import place

EMBEDDING = "recordings/recording_000/embeddings/emb_01/embedding.yaml"


@pytest.fixture(scope="module")
def placed(tmp_path_factory):
    name = place.set_names()[-1]
    return place.place_set(name, tmp_path_factory.mktemp("set") / name)


@pytest.fixture
def experiment_dir(placed, tmp_path):
    source = placed / "workspace" / "samples"
    target = tmp_path / "workspace" / "samples"
    shutil.copytree(source, target)
    return target


def _make_newer(path, format: str) -> None:
    body = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    body["schema_version"] = formats.current(format) + 1
    path.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")


def _check(*args: str):
    return CliRunner().invoke(
        cli.main, ["experiment", "check", *args], catch_exceptions=False
    )


def test_a_clean_experiment_exits_0_and_prints_the_report(experiment_dir):
    result = _check(str(experiment_dir))
    assert result.exit_code == 0, result.output
    report = file_check.check_experiment_files(experiment_dir)
    assert result.stdout == file_check.report_text(report) + "\n"


def test_a_newer_file_exits_1_and_is_named(experiment_dir):
    _make_newer(experiment_dir / EMBEDDING, "embedding_record")
    result = _check(str(experiment_dir))
    assert result.exit_code == 1
    report = file_check.check_experiment_files(experiment_dir)
    assert result.stdout == file_check.report_text(report) + "\n"
    assert result.stdout.splitlines()[2:] == [
        f"  {EMBEDDING}",
        "    This run was made by a newer Detail. Update Detail to open it.",
        "    number 2; this Detail reads up to 1",
    ]


def test_all_lists_every_file(experiment_dir):
    result = _check(str(experiment_dir), "--all")
    report = file_check.check_experiment_files(experiment_dir)
    assert result.exit_code == 0
    assert result.stdout == file_check.report_text(report, all_files=True) + "\n"
    counts = report.counts
    assert result.stdout.count("\n    read\n") == counts["ok"]
    assert result.stdout.count("\n    listed, not opened\n") == counts["listed"]
    assert counts["ok"] + counts["listed"] == len(report.files)


def test_json_prints_one_object_that_is_the_report(experiment_dir):
    _make_newer(experiment_dir / EMBEDDING, "embedding_record")
    result = _check(str(experiment_dir), "--json")
    assert result.exit_code == 1
    body = json.loads(result.stdout)
    report = file_check.check_experiment_files(experiment_dir)
    assert body["experiment"] == "samples"
    # The newest set holds runs on any free GPU, which take an experiment to 2.
    assert body["experiment_number"] == report.experiment_number == 2
    assert body["detail_version"] == report.detail_version
    assert body["ok"] is False and body["counts"] == report.counts
    assert body["features"] == ["compute_field"] and body["feature_problems"] == []
    assert [file_check.FileResult(**entry) for entry in body["files"]] == list(
        report.files
    )


def test_it_works_on_an_experiment_this_detail_refuses_to_open(experiment_dir):
    _make_newer(experiment_dir / "config.yaml", "experiment_config")
    result = _check(str(experiment_dir))
    assert result.exit_code == 1
    assert result.stdout.splitlines() == [
        "Checked 1 file in samples (experiment number 3) with Detail "
        + file_check.check_experiment_files(experiment_dir).detail_version,
        "  0 read · 1 made by a newer Detail",
        "  config.yaml",
        "    This experiment was made by a newer Detail. Update Detail to open it.",
        "    number 3; this Detail reads up to 2",
    ]


def test_a_folder_that_is_not_an_experiment_is_an_error_in_words(tmp_path):
    result = _check(str(tmp_path))
    assert result.exit_code == 1
    assert "holds no config.yaml" in result.stderr and "Traceback" not in result.stderr


def test_the_status_command_names_this_command(experiment_dir):
    """`experiment status` tells the user to run this; the two must agree on its form."""
    (experiment_dir / "analysis/an_01/analysis.yaml").write_text(
        "a: [", encoding="utf-8"
    )
    status = CliRunner().invoke(
        cli.main, ["experiment", "status", "--experiment", str(experiment_dir)]
    )
    said = f'run "detail experiment check {experiment_dir}" for details.'
    assert said in status.stdout
    assert _check(str(experiment_dir)).exit_code == 1
