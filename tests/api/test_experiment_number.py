"""The experiment's number: 1 when made, raised by one call, never lowered.

``config.yaml``'s ``schema_version`` is the experiment's number (``DESIGN_PLAN.md`` §3
*The experiment's number*). 2 means the experiment holds a feature a copy of Detail
older than ``v1.1.0`` would misread; such a copy reads only 1 and refuses the experiment
whole. So ``config.yaml`` is the one file whose writer does not always write the current
number: ``create_experiment`` writes 1, every other write keeps the number the file
carries, and only ``require_number`` raises it.

``formats.EXPERIMENT_FEATURES`` has no row yet, so these tests plant one. Each feature
that is added brings its own case to ``FEATURE_CASES``.
"""

from __future__ import annotations

import multiprocessing

import pytest
import yaml

from detail.core import formats
from detail.core.errors import NewerFormatError
from detail.storage import experiment as experiment_store
from detail.storage import records

SENTENCE = "This experiment was made by a newer Detail. Update Detail to open it."

PLANTED = formats.ExperimentFeature(
    id="planted_feature",
    label="a planted feature",
    stored="nowhere: a test's stand-in",
    why="an older copy would drop it (tests/api/test_experiment_number.py:1)",
    owner="this test",
    raised_by="tests.api.test_experiment_number:test_require_number_raises_1_to_2",
    detector="detail.core.stored_features:job_features",
)


@pytest.fixture
def feature(monkeypatch):
    monkeypatch.setitem(formats.EXPERIMENT_FEATURES, PLANTED.id, PLANTED)
    return PLANTED.id


@pytest.fixture
def experiment_dir(tmp_path):
    return experiment_store.create_experiment(tmp_path, "cohort")


def _number(experiment_dir) -> int:
    return records.record_number(experiment_dir / "config.yaml", "experiment_config")


def _stored(experiment_dir) -> dict:
    text = (experiment_dir / "config.yaml").read_text(encoding="utf-8-sig")
    return yaml.safe_load(text)


def test_a_new_experiment_is_at_1_though_this_detail_reads_2(experiment_dir):
    assert formats.current("experiment_config") == 2
    assert list(_stored(experiment_dir))[0] == "schema_version"
    assert _stored(experiment_dir)["schema_version"] == 1


def test_every_way_a_new_config_is_written_is_at_1(tmp_path):
    """A ``config.yaml`` written as a new file is at 1 whichever doorway writes it, not at
    the highest number this Detail reads: only ``require_number`` raises it."""
    path = tmp_path / "config.yaml"

    def written() -> int:
        return yaml.safe_load(path.read_text(encoding="utf-8-sig"))["schema_version"]

    records.write_record(path, "experiment_config", {"name": "p"})
    assert written() == 1
    path.write_text("name: [unclosed\n", encoding="utf-8")  # cannot be parsed: replaced
    records.save_record(path, "experiment_config", {"name": "p"})
    assert written() == 1
    path.write_text("# nothing filled in yet\n", encoding="utf-8")
    records.update_record(
        path, "experiment_config", lambda held: held.update(name="p"), empty_ok=True
    )
    assert written() == 1


def test_the_other_writers_keep_the_number(experiment_dir, feature):
    assert experiment_store.next_recording_id(experiment_dir) == "recording_000"
    experiment_store.set_metadata(experiment_dir, name="renamed")
    assert _number(experiment_dir) == 1
    experiment_store.require_number(experiment_dir, 2, feature)
    assert experiment_store.next_recording_id(experiment_dir) == "recording_001"
    experiment_store.set_metadata(experiment_dir, description="day 3")
    stored = _stored(experiment_dir)
    assert stored["schema_version"] == 2 and list(stored)[0] == "schema_version"
    assert stored["name"] == "renamed" and stored["next_recording_index"] == 2


def test_require_number_raises_1_to_2(experiment_dir, feature):
    experiment_store.require_number(experiment_dir, 2, feature)
    assert _number(experiment_dir) == 2
    before = (experiment_dir / "config.yaml").read_bytes()
    experiment_store.require_number(experiment_dir, 2, feature)  # already there
    experiment_store.require_number(experiment_dir, 1, feature)  # never back
    assert (experiment_dir / "config.yaml").read_bytes() == before
    assert experiment_store.read_config(experiment_dir)["name"] == "cohort"  # it opens


def test_an_unknown_feature_is_a_code_bug(experiment_dir):
    with pytest.raises(KeyError, match="not an experiment feature"):
        experiment_store.require_number(experiment_dir, 2, "never_registered")
    assert _number(experiment_dir) == 1


def test_a_config_above_current_is_refused_with_the_experiments_sentence(
    experiment_dir, feature
):
    stored = _stored(experiment_dir)
    stored["schema_version"] = 3
    (experiment_dir / "config.yaml").write_text(
        yaml.safe_dump(stored, sort_keys=False), encoding="utf-8"
    )
    with pytest.raises(NewerFormatError) as refused:
        experiment_store.require_number(experiment_dir, 2, feature)
    assert str(refused.value) == SENTENCE
    with pytest.raises(NewerFormatError) as refused:
        experiment_store.read_config(experiment_dir)
    assert str(refused.value) == SENTENCE
    assert refused.value.detail == "config.yaml: number 3; this Detail reads up to 2"


def test_a_copy_that_reads_only_1_refuses_an_experiment_at_2(
    experiment_dir, feature, monkeypatch
):
    experiment_store.require_number(experiment_dir, 2, feature)
    older = formats.get("experiment_config")
    monkeypatch.setitem(
        formats.FORMATS,
        "experiment_config",
        type(older)(**{**older.__dict__, "current": 1}),
    )
    with pytest.raises(NewerFormatError) as refused:
        experiment_store.read_config(experiment_dir)
    assert str(refused.value) == SENTENCE
    assert refused.value.detail == "config.yaml: number 2; this Detail reads up to 1"


def test_only_require_number_may_change_the_number(experiment_dir):
    path = experiment_dir / "config.yaml"
    with pytest.raises(ValueError, match="only goes up"):
        records.update_record(path, "experiment_config", lambda held: None, number=3)
    records.update_record(path, "experiment_config", lambda held: None, number=2)
    with pytest.raises(ValueError, match="only goes up"):
        records.update_record(path, "experiment_config", lambda held: None, number=1)
    run = experiment_dir / "runs" / "run.yaml"
    records.write_record(run, "processing_run", {"id": "run_001"})
    with pytest.raises(ValueError, match="never changed by a rewrite"):
        records.update_record(run, "processing_run", lambda held: None, number=1)


# --------------------------------------------------------------------------- #
# two processes: no change is lost
# --------------------------------------------------------------------------- #
def _mint(experiment_dir: str, count: int, out) -> None:
    out.put([experiment_store.next_recording_id(experiment_dir) for _ in range(count)])


def _raise(experiment_dir: str, count: int) -> None:
    formats.EXPERIMENT_FEATURES[PLANTED.id] = PLANTED
    for _ in range(count):
        experiment_store.require_number(experiment_dir, 2, PLANTED.id)
        experiment_store.set_metadata(experiment_dir, description="still here")


def test_a_raise_beside_new_recordings_loses_neither(experiment_dir):
    """Two read-modify-writes of ``config.yaml`` in two processes: without the shared
    lock each writes back what it read, and either the number goes back to 1 or an id is
    handed out twice."""
    context = multiprocessing.get_context("spawn")
    out = context.Queue()
    count = 25
    minter = context.Process(target=_mint, args=(str(experiment_dir), count, out))
    raiser = context.Process(target=_raise, args=(str(experiment_dir), count))
    minter.start()
    raiser.start()
    ids = out.get(timeout=120)
    minter.join(60)
    raiser.join(60)
    assert (minter.exitcode, raiser.exitcode) == (0, 0)
    assert ids == [f"recording_{index:03d}" for index in range(count)]
    stored = _stored(experiment_dir)
    assert stored["schema_version"] == 2
    assert stored["next_recording_index"] == count
    assert stored["description"] == "still here"


# --------------------------------------------------------------------------- #
# every feature raises the number on every launch path
# --------------------------------------------------------------------------- #
#: feature id -> the test function here that writes the feature through every launch
#: path and finds ``config.yaml`` at 2. Empty with the list; a feature without its case
#: fails ``test_every_feature_has_its_case``.
FEATURE_CASES: dict[str, str] = {}


def test_every_feature_has_its_case():
    assert sorted(formats.EXPERIMENT_FEATURES) == sorted(FEATURE_CASES)
    for name in FEATURE_CASES.values():
        assert callable(globals().get(name)), f"{name} is not a test in this file"


def test_a_feature_with_no_case_would_be_caught(feature):
    assert sorted(formats.EXPERIMENT_FEATURES) != sorted(FEATURE_CASES)
