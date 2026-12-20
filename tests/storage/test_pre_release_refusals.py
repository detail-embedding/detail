"""A form only a pre-release Detail wrote is refused with one sentence (#185, ``DESIGN_PLAN.md``
§2 *Stored formats*).

**The class: a pre-release form read as if it were today's.** Each of the eight forms below was
written only by a Detail from before the first public release (2026-11-11), and today's readers
would read it wrong without an error: a run on downsampled video counts another video's frames,
a stacked embedding pools with single-frame ones, a clustering state's names land on the wrong
clusters. Each used to be refused, or quietly defaulted, at its own call sites, in its own words.
Now each is a marker on its format's line in ``core/formats.py``, checked by the doorway on files
of the marker's number only, with one sentence: "Made by a pre-release Detail; not supported."

Two halves. **Every marker in the table** is driven here from its own conditions: a body built to
meet them is refused, and the same body at a number above the marker's is not the marker's
business. So a marker added later is covered the day it is added, and one whose conditions could
never all hold fails here. **Each reader path** has a case of its own, because a marker on a line
is only as good as the readers that go through the doorway: the experiment, a recording's run and
stream entries, ``job.json``, an embedding record, a clustering state and the copy of one a
snapshot keeps. A file that meets only some of a marker's conditions is read.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
import yaml

from detail.core import formats
from detail.core import records
from detail.core.errors import NewerFormatError
from detail.core.errors import PreReleaseFormatError
from detail.executor import rundir
from detail.storage import experiment as experiment_store
from detail.storage import recording as recording_store
from detail.storage import snapshots as snapshots_store
from detail.storage import temporal_runs

SENTENCE = "Made by a pre-release Detail; not supported."

MARKERS = [
    pytest.param(row.name, index, marker, id=f"{row.name}-{index}")
    for row in formats.FORMATS.values()
    for index, marker in enumerate(row.pre_release)
]


def test_the_eight_forms_have_their_markers():
    """The rows #185 refuses, by format: removing a marker is a decision, not an accident."""
    by_format = {
        name: len(formats.get(name).pre_release)
        for name in {name for name, _, _ in (p.values for p in MARKERS)}
    }
    assert by_format == {
        "experiment_config": 1,  # row 1
        "recording_record": 2,  # rows 2 and 27
        "job_envelope": 3,  # rows 2 and 3
        "embedding_record": 2,  # rows 5 and 9
        "keypoint_detect_record": 2,  # row 3
        "keypoint_detect_part": 1,  # row 3
        "keypoint_track_record": 1,  # row 3
        "temporal_state": 4,  # row 14
        "snapshot": 4,  # row 14: the state a snapshot copies
        "node_cache": 6,  # row 16
    }


# --------------------------------------------------------------------------- #
# every marker, from its own conditions
# --------------------------------------------------------------------------- #
def _block(body: dict, part: str) -> dict:
    """The mapping at the part path ``part``, made along the way: ``a[]`` is a one-entry
    list."""
    for head in [segment for segment in part.split(".") if segment]:
        if head.endswith("[]"):
            entries = body.setdefault(head[:-2], [{}])
            body = entries[0]
        else:
            body = body.setdefault(head, {})
    return body


def _meeting(marker: formats.PreReleaseMarker, folder: Path) -> dict:
    """A body, and the folder beside it, that meet every one of ``marker``'s conditions."""
    body: dict = {}
    for condition in marker.when:
        if condition.part == formats.FOLDER_PART:
            if condition.test == "has":
                (folder / condition.member.replace("*", "0")).mkdir(parents=True)
            continue
        block = _block(body, condition.part)
        if condition.test == "has":
            block.setdefault(condition.member, 1)
        elif condition.test == "set":
            block[condition.member] = "a value"
        elif condition.test == "equals":
            block[condition.member] = condition.value
    return body


@pytest.fixture
def alone(monkeypatch):
    """Leave ``marker`` the only one on its line, so a refusal is known to be its own: a body
    built for one marker can meet another's conditions too."""

    def leave(name: str, marker: formats.PreReleaseMarker) -> None:
        row = dataclasses.replace(formats.get(name), pre_release=(marker,))
        monkeypatch.setitem(formats.FORMATS, name, row)

    return leave


@pytest.mark.parametrize(("name", "index", "marker"), MARKERS)
def test_a_body_that_meets_a_markers_conditions_is_refused(
    tmp_path, alone, name, index, marker
):
    alone(name, marker)
    folder = tmp_path / "run"
    folder.mkdir()
    body = _meeting(marker, folder)
    path = folder / "file"
    if marker.scope == "entry":
        ((list_name, (entry,)),) = body.items()
        with pytest.raises(PreReleaseFormatError) as refused:
            records.check_entry(entry, name, path, list_name)
    else:
        with pytest.raises(PreReleaseFormatError) as refused:
            records.check_body(body, name, path)
    assert str(refused.value) == SENTENCE
    assert refused.value.detail.endswith(marker.what)


@pytest.mark.parametrize(("name", "index", "marker"), MARKERS)
def test_a_markers_form_at_a_later_number_is_not_the_markers(
    tmp_path, name, index, marker
):
    """A later number may hold the same key for a reason of its own: it gets that number's own
    result, never the pre-release sentence."""
    if marker.scope == "entry":
        pytest.skip("an entry carries no number of its own")
    folder = tmp_path / "run"
    folder.mkdir()
    body = {
        "schema_version": marker.number + 1,
        **_meeting(marker, folder),
    }
    path = folder / "file"
    if marker.number + 1 > formats.current(name):
        with pytest.raises(NewerFormatError):
            records.check_body(body, name, path)
    else:
        assert records.check_body(body, name, path) == marker.number + 1


# --------------------------------------------------------------------------- #
# each reader path
# --------------------------------------------------------------------------- #
def _yaml(path: Path, body: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
    return path


def test_an_experiment_with_sessions_and_no_recordings_is_refused(tmp_path):
    """Row 1. And one that holds both, or only ``recordings/``, opens."""
    old = tmp_path / "old"
    _yaml(old / "config.yaml", {"schema_version": 1, "name": "old"})
    (old / "sessions").mkdir()
    with pytest.raises(PreReleaseFormatError) as refused:
        experiment_store.read_config(old)
    assert str(refused.value) == SENTENCE
    assert refused.value.detail == (
        "config.yaml: a sessions/ folder and no recordings/, from before recordings were "
        "called that"
    )
    (old / "recordings").mkdir()
    assert experiment_store.read_config(old)["name"] == "old"


def _recording(tmp_path: Path, **lists) -> dict:
    path = _yaml(
        tmp_path / "recording.yaml",
        {"schema_version": 1, "id": "recording_001", **lists},
    )
    return recording_store.read_recording(path.parent)


def test_a_run_on_downsampled_video_costs_that_run_only(tmp_path):
    """Row 2, an entry marker: the recording and its other runs still read, and a null
    ``downsampling_run_id``, which older test fixtures and records hold, is no mark at all.
    """
    recording = _recording(
        tmp_path,
        detection_runs=[
            {"id": "det_01", "downsampling_run_id": "ds_01"},
            {"id": "det_02", "downsampling_run_id": None},
            {"id": "det_03"},
        ],
    )
    runs = recording_store.run_entries(recording, "detection_runs")
    assert [run["id"] for run in runs] == ["det_02", "det_03"]


def test_a_stream_with_a_type_and_no_shape_costs_that_stream_only(tmp_path):
    """Row 27: the marker names ``streams[]``, so a run entry, which never has a shape, is
    not its business."""
    recording = _recording(
        tmp_path,
        detection_runs=[{"id": "det_01"}],
        streams=[
            {"name": "old", "type": "events"},
            {"name": "new", "type": "events", "shape": "event"},
        ],
    )
    streams = recording_store.run_entries(recording, "streams")
    assert [stream["name"] for stream in streams] == ["new"]
    assert recording_store.run_entries(recording, "detection_runs") == [
        {"id": "det_01"}
    ]


@pytest.mark.parametrize(
    ("job", "refused"),
    [
        ({"type": "detection", "downsampling_run_id": "ds_01"}, True),
        ({"type": "detection", "downsampling_run_id": None}, False),
        ({"type": "keypoint_detect", "tracking_run_id": "track_01"}, True),
        ({"type": "keypoint_detect", "detection_run_id": "det_01"}, False),
        ({"type": "keypoint_track", "detect_run_id": "kd_01"}, True),
        ({"type": "keypoint_track", "tracking_run_id": "track_01"}, False),
        # the keypoint conditions name the job's type: a tracking job has neither id
        ({"type": "tracking"}, False),
    ],
)
def test_a_pre_release_job_is_refused_where_job_json_is_read(tmp_path, job, refused):
    """Rows 2 and 3: the jobs' own refusals moved here, so a pre-release job meets this
    sentence and never the typed reader's."""
    (tmp_path / "job.json").write_text(
        json.dumps({"schema_version": 1, "status": "complete", "job": job}),
        encoding="utf-8",
    )
    if refused:
        with pytest.raises(PreReleaseFormatError, match=SENTENCE):
            rundir.read_envelope(tmp_path)
    else:
        assert rundir.read_envelope(tmp_path)["job"] == job


@pytest.mark.parametrize(
    ("member", "what"),
    [
        ({"temporal_stack_s": 0.2}, "an embedding run made with temporal stacking"),
        ({"derived_basis_digest": "0224086f"}, "a derived embedding run"),
    ],
)
def test_a_stacked_or_derived_embedding_run_is_refused(tmp_path, member, what):
    """Rows 5 and 9."""
    path = _yaml(
        tmp_path / "embedding.yaml", {"schema_version": 1, "id": "emb_01", **member}
    )
    with pytest.raises(PreReleaseFormatError) as refused:
        records.read_record(path, "embedding_record")
    assert refused.value.detail == f"embedding.yaml: {what}"


_STATE = {
    "schema_version": 1,
    "embed_run_id": "emb_01",
    "track_id": 0,
    "method": "dtw_finch",
    "labels": {"L1": "rearing"},
    "node_labels": {"9": "L1"},
    "resolved_names": {"L1": "rearing"},
    "clip_edits": [],
}


#: A key a case takes out of ``_STATE``.
_GONE = object()


def _state(change: dict) -> dict:
    """``_STATE`` with ``change`` made: a value set, or a key taken out (``_GONE``)."""
    return {
        key: value for key, value in {**_STATE, **change}.items() if value is not _GONE
    }


@pytest.mark.parametrize(
    ("change", "refused"),
    [
        # names per node, before labels had ids
        ({"labels": _GONE, "node_labels": _GONE, "node_names": {"9": "rearing"}}, True),
        # names per cluster count
        ({"names_by_granularity": {"4": {"0": "rearing"}}}, True),
        ({"granularity": 4}, True),
        ({"names": {"0": "rearing"}}, True),
        # what every released state holds: a null count and an empty map say nothing
        ({"granularity": None, "names_by_granularity": {}}, False),
        ({}, False),
    ],
)
def test_a_clustering_state_with_pre_release_names_is_refused(
    tmp_path, change, refused
):
    """Row 14. A state that only a pre-release Detail wrote is refused rather than folded:
    its names were given at a cut of the tree, and read as today's they land on other
    clusters."""
    _yaml(tmp_path / temporal_runs.TEMPORAL_FILENAME, _state(change))
    if refused:
        with pytest.raises(PreReleaseFormatError, match=SENTENCE):
            temporal_runs.read_temporal_state(tmp_path)
    else:
        assert temporal_runs.read_temporal_state(tmp_path).names == {"L1": "rearing"}


def test_todays_clustering_state_writes_neither_old_field(tmp_path):
    """Row 14's writer change, the reason for the ``v1.1.1`` sample set."""
    state = temporal_runs.TemporalClusteringState.from_dict(dict(_STATE))
    temporal_runs.write_temporal_state(tmp_path, state)
    written = yaml.safe_load(
        (tmp_path / temporal_runs.TEMPORAL_FILENAME).read_text(encoding="utf-8-sig")
    )
    assert "granularity" not in written and "names_by_granularity" not in written


@pytest.mark.parametrize(
    ("state", "refused"),
    [
        (
            _state({"labels": _GONE, "node_labels": _GONE, "node_names": {"9": "x"}}),
            True,
        ),
        (_state({"names_by_granularity": {"4": {"0": "rearing"}}}), True),
        (_state({"granularity": 4}), True),
        (_state({"names": {"0": "rearing"}}), True),
        (_state({"granularity": None, "names_by_granularity": {}}), False),
        (_state({}), False),
        # pinned without its run's state, and a Query run's state: neither has labels
        ({}, False),
        (
            {"embed_run_id": "emb_01", "track_id": 0, "method": "knn", "behaviors": []},
            False,
        ),
    ],
)
def test_a_snapshot_of_a_pre_release_clustering_state_is_refused(
    tmp_path, state, refused
):
    """Row 14 through its second path. A snapshot keeps the whole state, and its view reads
    that copy with the state's own reader: refused only on the state's line, a pre-release
    state frozen in a snapshot read as having no labels."""
    _yaml(
        snapshots_store.snapshot_dir(tmp_path, "snap_01")
        / snapshots_store.SNAPSHOT_FILENAME,
        {"schema_version": 1, "snapshot_id": "snap_01", "state": state},
    )
    if refused:
        with pytest.raises(PreReleaseFormatError, match=SENTENCE):
            snapshots_store.read_snapshot(tmp_path, "snap_01")
    else:
        assert snapshots_store.read_snapshot(tmp_path, "snap_01")["state"] == state
