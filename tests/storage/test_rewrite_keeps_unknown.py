"""A rewrite keeps what the file held: an older Detail never removes what a newer one added.

Two copies of Detail in a lab open the same experiment. The class: **a read-modify-write
that rebuilds the file from what this copy knows**. Renaming a recording with the older
copy then drops the member the newer copy stored, and nothing is wrong at the line where
the rename is written (``DESIGN_PLAN.md`` §2 *The rewrite rule*).

A copy that does not know a member is this Detail with a table of formats that does not
list it: for a whole file, today's table (no part of ``config.yaml`` or ``storage.yaml``
is closed, so an unknown key is simply unknown); for a run entry, a planted table whose
``detection_runs[]`` entry does not list the member, so the entry is one this copy would
refuse to *use* and must still carry.

Every case is also run against a planted rewrite that rebuilds the mapping from the keys
it knows, to show the assertions can fail.
"""

from __future__ import annotations

import copy
import dataclasses

import pytest
import yaml

from detail.core import formats
from detail.core.errors import NewerFormatError
from detail.storage import experiment as experiment_store
from detail.storage import locations
from detail.storage import recording as recording_store
from detail.storage import records
from detail.storage import video_roots

#: A run entry a newer Detail wrote: ``tiles`` and ``sampler`` are not in this copy's table.
NEWER_ENTRY = {
    "id": "det_01",
    "status": "complete",
    "created_at": "2026-01-02T00:00:00Z",
    "tiles": {"rows": 2, "cols": 3},
    "sampler": "stride",
}
KNOWN_ENTRY_MEMBERS = frozenset({"id", "status", "created_at"})


def _load(path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8-sig"))


@pytest.fixture
def older_copy(monkeypatch):
    """This Detail as a copy that checks ``detection_runs[]`` entries and does not know
    ``tiles`` or ``sampler``."""
    row = dataclasses.replace(
        formats.get("recording_record"),
        entry_scope={"detection_runs[]": KNOWN_ENTRY_MEMBERS},
    )
    monkeypatch.setitem(formats.FORMATS, "recording_record", row)
    return row


@pytest.fixture
def recording_dir(tmp_path):
    """A recording whose record a newer Detail wrote: an unknown run-entry member, an
    unknown top-level block, and three detection runs."""
    path = recording_store.create_recording(tmp_path, "recording_000", name="m27")
    record = recording_store.read_recording(path)
    record["detection_runs"] = [
        copy.deepcopy(NEWER_ENTRY),
        {"id": "det_02", "status": "running", "created_at": "2026-01-03T00:00:00Z"},
        {"id": "det_03", "status": "failed", "created_at": "2026-01-04T00:00:00Z"},
    ]
    record["review"] = {"by": "kc", "flags": ["dim"]}
    recording_store.write_recording(path, record)
    return path


def _rewrite_the_recording(recording_dir) -> None:
    """Four everyday rewrites: add a run entry, set a status, rename, remove an entry."""
    with recording_store.recording_lock(recording_dir):
        record = recording_store.read_recording(recording_dir)
        record["detection_runs"].append(
            {"id": "det_04", "status": "running", "created_at": "2026-01-05T00:00:00Z"}
        )
        recording_store.write_recording(recording_dir, record)
    assert recording_store.set_run_status(
        recording_dir, "detection_runs", "det_02", "complete"
    )
    recording_store.set_name(recording_dir, "m27 day 3")
    assert recording_store.remove_run_entry(recording_dir, "detection_runs", "det_03")


def _assert_the_recording_kept_everything(recording_dir) -> None:
    stored = _load(recording_dir / recording_store.RECORDING_FILENAME)
    runs = {entry["id"]: entry for entry in stored["detection_runs"]}
    assert runs["det_01"] == NEWER_ENTRY, "the entry this copy cannot use was changed"
    assert stored["review"] == {"by": "kc", "flags": ["dim"]}
    assert list(runs) == ["det_01", "det_02", "det_04"]
    assert runs["det_02"]["status"] == "complete" and stored["name"] == "m27 day 3"
    assert list(stored)[0] == "schema_version" and stored["schema_version"] == 1


def test_recording_rewrites_keep_an_entry_this_copy_cannot_use(
    recording_dir, older_copy
):
    _rewrite_the_recording(recording_dir)  # nothing is refused
    _assert_the_recording_kept_everything(recording_dir)
    # ...and the entry is still refused where it would be used
    path = recording_dir / recording_store.RECORDING_FILENAME
    entry = recording_store.read_recording(recording_dir)["detection_runs"][0]
    with pytest.raises(NewerFormatError) as refused:
        records.check_entry(entry, "recording_record", "detection_runs[]", path)
    assert str(refused.value) == (
        "This recording was made by a newer Detail. Update Detail to open it."
    )
    assert refused.value.detail == (
        "recording.yaml: unknown setting 'detection_runs[].tiles'"
    )
    records.check_entry(  # an entry this copy knows is not
        {"id": "det_02", "status": "complete"},
        "recording_record",
        "detection_runs[]",
        path,
    )


def test_stream_rewrites_keep_what_the_record_holds(recording_dir, older_copy):
    from detail.storage import streams

    streams.append_stream_to_recording_yaml(
        recording_dir, {"name": "licks", "clock": "video", "extra_from_newer": 7}
    )
    streams.delete_stream(recording_dir, "never_there")
    stored = _load(recording_dir / recording_store.RECORDING_FILENAME)
    assert stored["detection_runs"][0] == NEWER_ENTRY
    assert stored["review"] == {"by": "kc", "flags": ["dim"]}
    assert stored["streams"] == [
        {"name": "licks", "clock": "video", "extra_from_newer": 7}
    ]


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """``storage.yaml`` in a throwaway config folder, holding what a newer Detail wrote."""
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    monkeypatch.setattr(locations, "CONFIG_DIR", config_dir)
    monkeypatch.setattr(locations, "STORAGE_PATH", config_dir / "storage.yaml")
    (config_dir / "storage.yaml").write_text(
        "video_roots:\n"
        "  old_rig: /data/old\n"
        "sync:\n"
        "  server: nas\n"
        "  every_s: 30\n"
        "telemetry: off\n",
        encoding="utf-8",
    )
    return config_dir


def _assert_storage_kept_everything(machine, folder) -> None:
    stored = _load(machine / "storage.yaml")
    assert stored["sync"] == {"server": "nas", "every_s": 30}  # an unknown block
    assert (
        stored["telemetry"] == "off" or stored["telemetry"] is False
    )  # a top-level key
    assert stored["video_roots"] == {"old_rig": "/data/old", "rig": folder.as_posix()}
    assert "schema_version" not in stored, "a rewrite stamped a number on an older file"


def test_registering_a_root_keeps_unknown_keys(machine, tmp_path):
    folder = tmp_path / "rig"
    folder.mkdir()
    video_roots.register_video_root("rig", folder)
    _assert_storage_kept_everything(machine, folder.resolve())


@pytest.fixture
def experiment_dir(tmp_path):
    path = experiment_store.create_experiment(tmp_path, "cohort")
    config = _load(path / "config.yaml")
    config["sharing"] = {"lab": "coffey", "members": ["kc", "mm"]}
    (path / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    return path


def _assert_config_kept_everything(experiment_dir, index: int) -> None:
    stored = _load(experiment_dir / "config.yaml")
    assert stored["sharing"] == {"lab": "coffey", "members": ["kc", "mm"]}
    assert stored["next_recording_index"] == index and stored["name"] == "renamed"
    assert list(stored)[0] == "schema_version"


def test_bumping_the_recording_index_keeps_an_unknown_key(experiment_dir):
    assert experiment_store.next_recording_id(experiment_dir) == "recording_000"
    assert experiment_store.next_recording_id(experiment_dir) == "recording_001"
    experiment_store.set_metadata(experiment_dir, name="renamed")
    _assert_config_kept_everything(experiment_dir, 2)


# --------------------------------------------------------------------------- #
# The negative case: a rewrite that rebuilds the file from what it knows
# --------------------------------------------------------------------------- #
def _rebuilding(known: frozenset[str], entries: dict[str, frozenset[str]]):
    """``update_record`` as the bug writes it: the mapping rebuilt from known members."""
    real = records._core.update_record

    def update_record(path, format, change, **kwargs):
        def rebuild(body: dict):
            returned = change(body)
            body = returned if isinstance(returned, dict) else body
            out = {key: value for key, value in body.items() if key in known}
            for list_name, members in entries.items():
                out[list_name] = [
                    {key: value for key, value in entry.items() if key in members}
                    for entry in body.get(list_name, [])
                ]
            return out

        return real(path, format, rebuild, **kwargs)

    return update_record


def test_a_rebuilding_rewrite_of_a_recording_would_be_caught(
    recording_dir, older_copy, monkeypatch
):
    known = frozenset({"schema_version", "id", "name", "created_at"})
    monkeypatch.setattr(
        records._core,
        "update_record",
        _rebuilding(known, {"detection_runs": KNOWN_ENTRY_MEMBERS}),
    )
    _rewrite_the_recording(recording_dir)
    with pytest.raises(AssertionError, match="cannot use was changed"):
        _assert_the_recording_kept_everything(recording_dir)


def test_a_rebuilding_rewrite_of_storage_would_be_caught(
    machine, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        records._core, "update_record", _rebuilding(frozenset({"video_roots"}), {})
    )
    folder = tmp_path / "rig"
    folder.mkdir()
    video_roots.register_video_root("rig", folder)
    with pytest.raises((AssertionError, KeyError)):
        _assert_storage_kept_everything(machine, folder.resolve())


def test_a_rebuilding_rewrite_of_the_config_would_be_caught(
    experiment_dir, monkeypatch
):
    known = frozenset({"schema_version", "name", "created_at", "next_recording_index"})
    monkeypatch.setattr(records._core, "update_record", _rebuilding(known, {}))
    experiment_store.next_recording_id(experiment_dir)
    experiment_store.next_recording_id(experiment_dir)
    experiment_store.set_metadata(experiment_dir, name="renamed")
    with pytest.raises((AssertionError, KeyError)):
        _assert_config_kept_everything(experiment_dir, 2)
