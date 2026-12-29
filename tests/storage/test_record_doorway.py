"""Every record is read and written through the record doorway (``DESIGN_PLAN.md`` §2).

The class this guards: **a record parsed or dumped beside the doorway**. A reader that
calls a YAML or JSON parser itself checks no format number, so it misreads a file a newer
Detail made; a writer that dumps a record itself writes whatever number it likes, or none.
Nothing is wrong at the line where either is written.

- The scan: every call to a YAML or JSON parser or dumper in ``detail/`` outside the
  doorway is in ``ALLOWED`` with its exact count and why. A planted call is found.
  **A ``json.dumps`` string written straight into a file is a dump** (``write_text``,
  ``write``, ``append_line``). The first scan did not count ``json.dumps``, and four
  writers hid behind that: the detection and embedding workers' ``parts/<part>.json``,
  Quick segment's ``test.json`` and a comparison report's ``manifest.json`` were each
  read through the doorway and written beside it, so a number given to their formats
  would have been checked on the read and never written.
- For every record format: a file one number above current is refused with its noun's
  sentence and the detail line; a missing number reads as 1; an empty, a zero-filled, a
  non-UTF-8 and a non-mapping file are each refused in words; the number is written first
  and replaces one in the body; a failed write leaves no temp file; a value the reader
  would refuse (an enum, a path) stops the write instead of making the file unreadable.
- A member this Detail does not know is read, and written, in every record format
  (``DESIGN_PLAN.md`` §2 *Members this Detail does not know*): the number is what refuses
  a file. A member check planted back into the doorway is caught.
- On a line planted in a test copy of the table: a marker refuses files of its number.
"""

from __future__ import annotations

import ast
import dataclasses
import errno
import json
import os
import pathlib
import textwrap

import pytest
import yaml

from detail.core import formats
from detail.core import records
from detail.core.dataclasses import JobStatus
from detail.core.errors import NewerFormatError
from detail.core.errors import PreReleaseFormatError
from detail.core.errors import StoredFormatError
from detail.core.errors import UnreadableFileError
from detail.core.errors import UserInputError
from detail.storage import records as storage_records

PACKAGE = pathlib.Path(__file__).resolve().parents[2] / "detail"

#: The modules that are the doorway.
DOORWAY = frozenset({"core/records.py", "storage/user_yaml.py"})

_YAML_CALLS = frozenset(
    {"safe_load", "load", "full_load", "unsafe_load", "dump", "safe_dump"}
)
_JSON_CALLS = frozenset({"load", "loads", "dump"})

#: Calls that put a string into a file: ``json.dumps`` handed to one is a dump.
_WRITES = frozenset({"write_text", "write", "append_line"})

RECORD_FORMATS = sorted(
    name
    for name, row in formats.FORMATS.items()
    if row.kind in formats.RECORD_KINDS and row.places[0][0] != "user_file"
)


def parser_calls(source: str) -> int:
    """How many calls ``source`` makes to a YAML or JSON parser or dumper on a file.

    ``json.dumps`` builds a string and is not counted, unless the string goes straight into
    a file: an argument to ``write_text``, ``write`` or ``append_line``, alone or as the
    left side of a ``+`` (``path.write_text(json.dumps(body))`` writes a record as surely as
    ``json.dump`` does). A name imported from ``yaml`` or ``json`` (``from yaml import
    safe_load``) counts under whatever it is called here.
    """
    tree = ast.parse(source)
    modules: dict[str, str] = {}
    direct: set[str] = set()
    direct_dumps: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in ("yaml", "json"):
                    modules[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module in ("yaml", "json"):
            calls = _YAML_CALLS if node.module == "yaml" else _JSON_CALLS
            direct |= {a.asname or a.name for a in node.names if a.name in calls}
            if node.module == "json":
                direct_dumps |= {
                    a.asname or a.name for a in node.names if a.name == "dumps"
                }

    def is_json_dumps(node: ast.AST) -> bool:
        if not isinstance(node, ast.Call):
            return False
        func = node.func
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            return modules.get(func.value.id) == "json" and func.attr == "dumps"
        return isinstance(func, ast.Name) and func.id in direct_dumps

    count = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            module = modules.get(func.value.id)
            calls = _YAML_CALLS if module == "yaml" else _JSON_CALLS
            count += bool(module) and func.attr in calls
        elif isinstance(func, ast.Name):
            count += func.id in direct
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        if name in _WRITES:
            for arg in node.args:
                count += is_json_dumps(arg.left if isinstance(arg, ast.BinOp) else arg)
    return count


def found_calls() -> dict[str, int]:
    out = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        rel = path.relative_to(PACKAGE).as_posix()
        if rel in DOORWAY:
            continue
        count = parser_calls(path.read_text(encoding="utf-8-sig"))
        if count:
            out[rel] = count
    return out


#: ``{path under detail/: (calls, why)}``. **An entry is a claim**: a count that no longer
#: matches fails. None of these is a record Detail owns and reads back by its number.
ALLOWED: dict[str, tuple[int, str]] = {
    "api/checks.py": (1, "a probe subprocess's output line, not a file"),
    "api/export_targets.py": (1, "a COCO JSON export: another program's format"),
    "configs/baselines.py": (1, "the baselines shipped inside the package"),
    "core/gpu_state.py": (
        1,
        "the GPU reading a test gives through DETAIL_GPU_STATE_FILE: a test's input, "
        "never a stored record and never written by Detail, so it has no format number",
    ),
    "storage/datasets.py": (1, "Ultralytics' data.yaml: its format, its reader"),
    "trainers/ultralytics_yolo.py": (
        4,
        "Ultralytics' data.yaml and args.yaml: files the trainer hands to it and reads "
        "back from it",
    ),
    "storage/format_shapes.py": (
        1,
        "one line of an append log (history.jsonl); the log takes its record's number, "
        "and a record itself is parsed by the doorway",
    ),
    "storage/owner_file.py": (
        2,
        "an owner file (tool.pid, import.pid): live process state with no number, "
        "gone when the work ends",
    ),
    "pipeline/query.py": (
        1,
        "a line appended to history.jsonl, an append log of operations; the log takes "
        "its record's number, and a record itself is written by the doorway",
    ),
    "pipeline/temporal_clustering.py": (
        1,
        "a line appended to history.jsonl, an append log of operations; the log takes "
        "its record's number, and a record itself is written by the doorway",
    ),
    "pipeline/prompt_test.py": (
        1,
        "test.json in a prompt test's folder: written once beside the overlay images "
        "for a person to inspect; nothing in detail/ reads it back",
    ),
    "pipeline/render_preview.py": (
        1,
        "preview.json in a render preview's folder: written once beside the rendered "
        "frames for a person to inspect; nothing in detail/ reads it back",
    ),
    "storage/previews.py": (
        1,
        "zarr's own zarr.json, read for a cache entry's number without opening the "
        "store; the zarr doorway reads it on the open",
    ),
}


def test_a_temporary_files_name_says_who_was_writing_it(tmp_path):
    """A folder that cleans up after killed writers (the copies of Detail's code) asks the
    doorway whose file one is. It never repeats the naming itself."""
    left = records.temporary_path(tmp_path / "in_use" / "12-34-abc123.json")
    assert left.parent == tmp_path / "in_use"
    assert left.name.startswith("12-34-abc123.json.") and left.name.endswith(".tmp")
    assert records.temporary_writer(left.name) == os.getpid()
    assert storage_records.temporary_writer(left.name) == os.getpid()
    for name in ("12-34-abc123.json", "x.json.tmp", "x.json.12.tmp", "notes.txt", ""):
        assert records.temporary_writer(name) is None, name


def test_a_write_is_made_through_that_temporary_file(tmp_path, monkeypatch):
    asked = []
    real = records.temporary_path

    def spy(path):
        asked.append(real(path))
        return asked[-1]

    monkeypatch.setattr(records, "temporary_path", spy)
    target = tmp_path / "storage.yaml"
    records.write_record(target, "machine_storage", {"storage": {}})
    (left,) = asked
    assert left.parent == tmp_path and not left.exists()
    assert target.is_file()


def test_every_record_is_parsed_and_dumped_by_the_doorway():
    found = found_calls()
    drift = []
    for rel in sorted(set(found) | set(ALLOWED)):
        have, allowed = found.get(rel, 0), ALLOWED.get(rel, (0, ""))[0]
        if have != allowed:
            drift.append(f"detail/{rel}: {have} call(s), ALLOWED says {allowed}")
    assert not drift, (
        "read a record with storage/records.read_record and write it with write_record "
        "or update_record: they check and write the format's number. A file Detail "
        "does not own goes in ALLOWED with its count and why:\n" + "\n".join(drift)
    )


def test_every_exemption_says_why():
    for rel, (count, why) in ALLOWED.items():
        assert (PACKAGE / rel).is_file(), rel
        assert count > 0 and len(why) > 20, rel


def test_the_scan_would_catch_a_planted_call():
    source = textwrap.dedent('''
        import json
        import yaml
        import yaml as y
        from json import load as parse
        from yaml import safe_dump

        def a(path):
            """Never call yaml.safe_load( here."""
            return yaml.safe_load(path.read_text())

        def b(handle, body):
            json.dump(body, handle)
            return json.dumps(body), parse(handle)

        def c(body, handle):
            y.dump(body, handle)
            safe_dump(body, handle)
            return yaml.full_load(handle), yaml.unsafe_load(handle), json.loads("{}")

        def d(path, handle, body):
            path.write_text(json.dumps(body), encoding="utf-8")
            handle.write(json.dumps(body) + "\\n")
            append_line(path, json.dumps(body))
            return json.dumps(body)
        ''')
    assert parser_calls(source) == 11
    assert parser_calls("def a(body):\n    return json.dumps(body)\n") == 0
    no_import = "def a(p, b):\n    p.write_text(json.dumps(b))\n"
    assert parser_calls(no_import) == 0  # `json` here is not the module
    assert parser_calls("def a(p):\n    return records.read_record(p, 'x')\n") == 0


# --------------------------------------------------------------------------- #
# Every record format, through the doorway
# --------------------------------------------------------------------------- #
def _path(tmp_path: pathlib.Path, format: str) -> pathlib.Path:
    """A path of the kind the format's files have, outside any experiment."""
    suffix = ".json" if formats.get(format).kind == "json" else ".yaml"
    return tmp_path / f"{format}{suffix}"


def _text(path: pathlib.Path, body: dict) -> str:
    return json.dumps(body) if path.suffix == ".json" else yaml.safe_dump(body)


#: What a body of these formats must hold so that none of the line's pre-release markers
#: does (``core/formats.py``, #185): without it, the body is the form only a pre-release
#: Detail wrote, and is refused for that rather than read. A marker added later that refuses
#: a minimal body fails the tests below until it has its row here.
TODAYS = {
    "keypoint_detect_record": {"detection_run_id": "det_01"},
    "keypoint_track_record": {"tracking_run_id": "track_01"},
    "temporal_state": {"labels": {}, "node_labels": {}},
}


def _body(format: str, count: int = 2) -> dict:
    """A body of up to ``count`` members, after what ``TODAYS`` says the format needs. Any
    will do otherwise: no format refuses a member, and this file's tests are about the
    number."""
    return {
        **TODAYS.get(format, {}),
        **{name: "x" for name in ["id", "name"][:count]},
    }


@pytest.mark.parametrize("format", RECORD_FORMATS)
def test_a_file_one_number_above_current_is_refused(tmp_path, format):
    row = formats.get(format)
    path = _path(tmp_path, format)
    newer = row.current + 1
    body = _body(format, 1)
    path.write_text(_text(path, {"schema_version": newer, **body}), encoding="utf-8")

    for read in (records.read_record, records.record_number):
        with pytest.raises(NewerFormatError) as refused:
            read(path, format)
        assert str(refused.value) == (
            f"This {row.noun} was made by a newer Detail. Update Detail to open it."
        )
        assert refused.value.detail == (
            f"{path.name}: number {newer}; this Detail reads up to {row.current}"
        )
        assert (refused.value.found, refused.value.supported) == (newer, row.current)
        assert (refused.value.format, refused.value.path) == (format, path.name)
    with pytest.raises(NewerFormatError):  # and it is never rewritten by an older copy
        records.update_record(
            path, format, lambda held: held.update(dict.fromkeys(body, "y"))
        )
    assert '"y"' not in path.read_text(encoding="utf-8-sig") and ": y" not in (
        path.read_text(encoding="utf-8-sig")
    )


@pytest.mark.parametrize("format", RECORD_FORMATS)
def test_a_missing_number_reads_as_1(tmp_path, format):
    path = _path(tmp_path, format)
    body = _body(format, 1)
    path.write_text(_text(path, body), encoding="utf-8")
    assert records.read_record(path, format) == body
    assert records.record_number(path, format) == 1


@pytest.mark.parametrize("format", RECORD_FORMATS)
@pytest.mark.parametrize(
    "content, reason",
    [
        (b"", "the file is empty"),
        (b"  \n\n", "the file is empty"),
        (b"\x00" * 64, "the file is empty"),
        (b"\xff\xfe\x00\x9c", "the file is not UTF-8 text"),
        (b"[1, 2]", "the top level is not a mapping"),
        (b'"just a string"', "the top level is not a mapping"),
    ],
)
def test_a_damaged_file_is_refused_in_words(tmp_path, format, content, reason):
    path = _path(tmp_path, format)
    path.write_bytes(content)
    with pytest.raises(UnreadableFileError) as refused:
        records.read_record(path, format)
    assert str(refused.value) == f"{path.name} cannot be read: {reason}."
    assert isinstance(refused.value, UserInputError)  # one `Error:` line in the CLI
    assert (refused.value.format, refused.value.path) == (format, path.name)


def test_a_torn_file_names_the_line(tmp_path):
    path = tmp_path / "run.yaml"
    path.write_text("schema_version: 1\nid: run_001\nrecordings: [", encoding="utf-8")
    with pytest.raises(UnreadableFileError, match=r"run\.yaml cannot be read: line 3"):
        records.read_record(path, "processing_run")
    path = tmp_path / "job.json"
    path.write_text('{"schema_version": 1, "status": ', encoding="utf-8")
    with pytest.raises(
        UnreadableFileError, match=r"job\.json cannot be read: line 1, column \d+: "
    ):
        records.read_record(path, "job_envelope")


def test_a_key_written_twice_is_refused(tmp_path):
    path = tmp_path / "run.yaml"
    path.write_text("id: a\nstatus: running\nid: b\n", encoding="utf-8")
    with pytest.raises(UnreadableFileError, match="key 'id' appears twice"):
        records.read_record(path, "processing_run")


@pytest.mark.parametrize("found", [0, -1, "2", 1.5, True, None])
def test_a_number_that_is_not_a_whole_number_is_refused(tmp_path, found):
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump({"schema_version": found}), encoding="utf-8")
    with pytest.raises(UnreadableFileError, match="not a whole number"):
        records.read_record(path, "processing_run")


@pytest.mark.parametrize("format", RECORD_FORMATS)
def test_the_number_is_written_first_and_replaces_one_in_the_body(tmp_path, format):
    row = formats.get(format)
    path = _path(tmp_path, format)
    body = _body(format)
    first, *rest = body
    records.write_record(
        path, format, {first: "x", "schema_version": 99, **dict.fromkeys(rest, "x")}
    )
    text = path.read_text(encoding="utf-8-sig")
    parsed = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
    # A new experiment is at 1 whatever this Detail reads: only `require_number` raises
    # it (DESIGN_PLAN.md §3 *The experiment's number*).
    new = 1 if format == "experiment_config" else row.current
    if row.numbered:
        assert list(parsed) == ["schema_version", *body]
        assert parsed["schema_version"] == new
    else:  # "none yet" in the table: written with no number, read as 1
        assert list(parsed) == list(body)
    assert records.read_record(path, format) == parsed
    assert records.record_number(path, format) == (new if row.numbered else 1)
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name]


def test_some_formats_have_no_number_yet():
    """The case above runs on both kinds; this keeps it from passing on one alone."""
    numbered = {formats.get(name).numbered for name in RECORD_FORMATS}
    assert numbered == {True, False}


@pytest.mark.parametrize("format", ["processing_run", "job_envelope"])
def test_a_failed_write_leaves_the_old_file_and_no_temp(tmp_path, format, monkeypatch):
    path = _path(tmp_path, format)
    records.write_record(path, format, {"status": "before"})

    def refused(_source, _target):
        raise PermissionError(13, "The process cannot access the file")

    monkeypatch.setattr(records.atomic, "replace", refused)
    with pytest.raises(PermissionError):
        records.write_record(path, format, {"status": "after"})
    with pytest.raises(PermissionError):
        records.update_record(path, format, lambda body: body.update(status="after"))
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name]
    assert records.read_record(path, format)["status"] == "before"


@pytest.mark.parametrize("value", [JobStatus.COMPLETE, pathlib.PurePosixPath("a/b")])
def test_a_value_the_reader_would_refuse_is_never_written(tmp_path, value):
    """``yaml.dump`` wrote an enum or a path with a Python tag, which the doorway's
    reader (a SafeLoader) then refused: one wrong value made the whole file unreadable
    after a write that said nothing. The write stops instead, and the file is kept."""
    path = _path(tmp_path, "processing_run")
    records.write_record(path, "processing_run", {"status": "before"})
    with pytest.raises(yaml.representer.RepresenterError):
        records.write_record(path, "processing_run", {"status": value})
    with pytest.raises(yaml.representer.RepresenterError):
        records.update_record(path, "processing_run", lambda b: b.update(status=value))
    with pytest.raises(yaml.representer.RepresenterError):
        records.record_text("processing_run", {"status": value})
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name]
    assert records.read_record(path, "processing_run")["status"] == "before"


def test_only_the_experiments_number_may_be_given(tmp_path):
    path = tmp_path / "config.yaml"
    records.write_record(path, "experiment_config", {"name": "p"}, number=1)
    assert records.record_number(path, "experiment_config") == 1
    with pytest.raises(ValueError, match="has no number 9"):
        records.write_record(path, "experiment_config", {"name": "p"}, number=9)
    with pytest.raises(ValueError, match="always written with its current number"):
        records.write_record(tmp_path / "run.yaml", "processing_run", {}, number=1)


def test_a_rewrite_keeps_the_number_the_file_carries(tmp_path, monkeypatch):
    """An older file is rewritten as it is: a status change never stamps today's number
    on a record another copy of Detail started."""
    path = tmp_path / "run.yaml"
    path.write_text("id: run_001\nstatus: running\n", encoding="utf-8")  # no number
    records.update_record(path, "processing_run", lambda body: body.update(status="ok"))
    assert path.read_text(encoding="utf-8-sig") == "id: run_001\nstatus: ok\n"

    records.write_record(path, "processing_run", {"id": "run_001", "status": "running"})
    newer = dataclasses.replace(formats.get("processing_run"), current=2)
    monkeypatch.setitem(formats.FORMATS, "processing_run", newer)
    written = storage_records.update_record(
        path, "processing_run", lambda body: body.update(status="complete")
    )
    assert written == {"schema_version": 1, "id": "run_001", "status": "complete"}
    storage_records.save_record(
        path, "processing_run", {"id": "run_001", "status": "x"}
    )
    assert records.record_number(path, "processing_run") == 1
    fresh = tmp_path / "new" / "run.yaml"
    storage_records.save_record(fresh, "processing_run", {"id": "run_002"})
    assert records.record_number(fresh, "processing_run") == 2


@pytest.mark.parametrize("text", ["# hf_token: (to fill in)\n", "---\n", "null\n"])
def test_a_settings_file_holding_only_comments_reads_as_empty(tmp_path, text):
    """A person may create ``storage.yaml`` or ``credentials.yaml`` with a comment and
    nothing else; every path lookup reads the first, so refusing it stops the app."""
    path = tmp_path / "storage.yaml"
    path.write_text(text, encoding="utf-8")
    assert records.read_record(path, "machine_storage", empty_ok=True) == {}
    with pytest.raises(UnreadableFileError, match="the top level is not a mapping"):
        records.read_record(path, "machine_storage")


def test_a_file_that_held_nothing_is_rewritten_with_the_number(tmp_path):
    """An empty settings file is no record an older Detail started, so its first
    rewrite numbers it as a new file is numbered; a file with content keeps its own."""
    row = formats.get("heading_definitions")
    path = tmp_path / "heading_definitions.yaml"
    path.write_text("# none yet\n", encoding="utf-8")
    records.update_record(
        path, "heading_definitions", lambda b: b.update(definitions=[]), empty_ok=True
    )
    assert path.read_text(encoding="utf-8-sig").startswith(
        f"schema_version: {row.current}\n"
    )


def test_the_cached_read_sees_a_write_at_once(tmp_path):
    path = tmp_path / "run.yaml"
    storage_records.write_record(path, "processing_run", {"status": "running"})
    assert storage_records.read_record(path, "processing_run", cached=True)[
        "status"
    ] == ("running")
    storage_records.update_record(
        path, "processing_run", lambda body: body.update(status="complete")
    )
    assert storage_records.read_record(path, "processing_run", cached=True)[
        "status"
    ] == ("complete")


def test_the_path_shown_is_from_the_experiment(tmp_path):
    (tmp_path / "config.yaml").write_text("name: p\n", encoding="utf-8")
    path = tmp_path / "recordings" / "recording_000" / "recording.yaml"
    path.parent.mkdir(parents=True)
    path.write_text("schema_version: 2\nid: recording_000\n", encoding="utf-8")
    with pytest.raises(NewerFormatError) as refused:
        records.read_record(path, "recording_record")
    assert refused.value.path == "recordings/recording_000/recording.yaml"
    assert refused.value.text.splitlines() == [
        "This recording was made by a newer Detail. Update Detail to open it.",
        "recordings/recording_000/recording.yaml: number 2; this Detail reads up to 1",
    ]


# --------------------------------------------------------------------------- #
# Unknown members, and markers, on a line planted in a copy of the table
# --------------------------------------------------------------------------- #
@pytest.fixture
def planted(monkeypatch):
    """``processing_run`` at number 2, with an open block and a marker for a pre-release
    form of number 1."""
    row = dataclasses.replace(
        formats.get("processing_run"),
        current=2,
        open={"notes": "whatever a user typed"},
        pre_release=(
            formats.PreReleaseMarker(
                number=1,
                scope="file",
                when=(formats.Condition("", "has", "sessions"),),
                what="it lists sessions, from before recordings were called that",
            ),
        ),
    )
    monkeypatch.setitem(formats.FORMATS, "processing_run", row)
    return row


def _run(tmp_path: pathlib.Path, body: dict) -> pathlib.Path:
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "body",
    [
        {"id": "r", "priority": 3},
        {"id": "r", "params": {"model": "m", "stride": 2}},
        {"id": "r", "recordings": [{"id": "a"}, {"id": "b", "gpu": 1}]},
        {"id": "r", "notes": {"anything": 1, "at all": [2]}},
    ],
)
def test_an_unknown_member_is_read_wherever_it_is(tmp_path, planted, body):
    stored = {"schema_version": 2, **body}
    assert records.read_record(_run(tmp_path, stored), "processing_run") == stored


def test_a_writer_adds_a_member_without_listing_it_anywhere(tmp_path, planted):
    path = tmp_path / "run.yaml"
    records.write_record(path, "processing_run", {"id": "r", "priority": 1})
    records.update_record(
        path, "processing_run", lambda body: body.update(params={"stride": 2})
    )
    assert records.read_record(path, "processing_run") == {
        "schema_version": 2,
        "id": "r",
        "priority": 1,
        "params": {"stride": 2},
    }


def test_a_marker_refuses_files_of_its_number_only(tmp_path, planted):
    old = _run(tmp_path, {"id": "r", "sessions": ["s1"]})  # number 1: the marker's
    with pytest.raises(PreReleaseFormatError) as refused:
        records.read_record(old, "processing_run")
    assert str(refused.value) == records.PRE_RELEASE
    assert refused.value.detail == (
        "run.yaml: it lists sessions, from before recordings were called that"
    )
    assert isinstance(refused.value, StoredFormatError)
    # the same member in a file of number 2 is not the marker's business: it is read
    newer = {"schema_version": 2, "id": "r", "sessions": []}
    assert records.read_record(_run(tmp_path, newer), "processing_run") == newer
    # and a number 1 file without the marker's member is read
    assert records.read_record(_run(tmp_path, {"id": "r"}), "processing_run") == {
        "id": "r"
    }


def test_an_entry_marker_refuses_the_entry_and_nothing_else(tmp_path, planted):
    row = dataclasses.replace(
        planted,
        pre_release=(
            formats.PreReleaseMarker(
                number=1,
                scope="entry",
                when=(formats.Condition("recordings[]", "has", "session_id"),),
                what="it names a session",
            ),
        ),
    )
    formats.FORMATS["processing_run"] = row  # the fixture's setitem restores it
    path = _run(tmp_path, {"schema_version": 2, "id": "r"})
    records.check_entry({"id": "a", "later": 1}, "processing_run", path, "recordings")
    with pytest.raises(PreReleaseFormatError) as refused:
        records.check_entry(
            {"id": "a", "session_id": "s"}, "processing_run", path, "recordings"
        )
    assert refused.value.detail == "run.yaml: it names a session"
    # the marker names its list: the same entry in another list is read
    records.check_entry({"id": "a", "session_id": "s"}, "processing_run", path, "other")


# --------------------------------------------------------------------------- #
# an unknown member in every record format, at the top level and in each open part
# --------------------------------------------------------------------------- #
# Data-driven over the table, so a format is covered the day it has a line. A body is
# built along the part's path: ``a.b`` nests a block, ``a[]`` a one-entry list, ``a.*``
# one value under a made-up id.
LATER = "zz_later"


def _nest(part: str, leaf: dict) -> dict:
    """The smallest body that holds ``leaf`` at the part path ``part``."""
    if not part:
        return leaf
    body = leaf
    for segment in reversed(part.split(".")):
        each = segment.endswith("[]")
        key = segment.removesuffix("[]")
        key = "an_id" if key == "*" else key
        body = {key: [body] if each else body}
    return body


PARTS = [
    (name, part)
    for name in RECORD_FORMATS
    for part in sorted({"", *formats.get(name).open})
]


@pytest.mark.parametrize("format, part", PARTS)
def test_an_unknown_member_is_read_in_every_format(tmp_path, format, part):
    path = _path(tmp_path, format)
    body = {**TODAYS.get(format, {}), **_nest(part, {LATER: 1})}
    path.write_text(_text(path, body), encoding="utf-8")
    assert records.read_record(path, format) == body


@pytest.mark.parametrize("format", RECORD_FORMATS)
def test_an_unknown_member_is_written_in_every_format(tmp_path, format):
    path = _path(tmp_path, format)
    records.write_record(path, format, {**TODAYS.get(format, {}), LATER: 1})
    assert records.read_record(path, format)[LATER] == 1
    records.update_record(path, format, lambda body: body.update(zz_more=2))
    assert records.read_record(path, format)["zz_more"] == 2


def test_a_member_check_planted_back_would_be_caught(tmp_path, monkeypatch):
    """The negative case: the doorway as it was, refusing a member it does not know."""
    real = records.check_body

    def strict(body, format, path):
        if LATER in body:
            raise NewerFormatError("refused", detail=f"unknown setting '{LATER}'")
        return real(body, format, path)

    monkeypatch.setattr(records, "check_body", strict)
    format = RECORD_FORMATS[0]
    path = _path(tmp_path, format)
    path.write_text(_text(path, {LATER: 1}), encoding="utf-8")
    with pytest.raises(NewerFormatError):
        records.read_record(path, format)


def test_the_per_part_cases_cover_the_table():
    """The sweeps above are not empty."""
    assert len(PARTS) > len(RECORD_FORMATS) > 30
    assert _nest("a.b[].*.c", {LATER: 1}) == {
        "a": {"b": [{"an_id": {"c": {LATER: 1}}}]}
    }


# --- the exclusive create (the experiment lock's first lock.yaml, DESIGN_PLAN.md §6) ---- #
def test_an_exclusive_create_writes_the_number_first_and_only_once(tmp_path):
    path = tmp_path / "lock.yaml"
    storage_records.create_record_exclusive(
        path, "experiment_lock", {"computer_id": "a", "schema_version": 9}
    )
    assert path.read_text(encoding="utf-8-sig").splitlines()[0] == "schema_version: 1"
    assert records.read_record(path, "experiment_lock") == {
        "schema_version": 1,
        "computer_id": "a",
    }
    with pytest.raises(FileExistsError):
        storage_records.create_record_exclusive(
            path, "experiment_lock", {"computer_id": "b"}
        )
    assert records.read_record(path, "experiment_lock")["computer_id"] == "a"


def test_an_exclusive_create_of_a_value_that_is_not_plain_data_leaves_no_file(tmp_path):
    path = tmp_path / "lock.yaml"
    with pytest.raises(yaml.representer.RepresenterError):
        records.create_record_exclusive(path, "experiment_lock", {"token": object()})
    assert not path.exists()


def test_an_exclusive_create_is_for_yaml_records_only(tmp_path):
    with pytest.raises(ValueError, match="not a YAML record"):
        records.create_record_exclusive(tmp_path / "a.csv", "recordings_table", {})


# --- the whole create (the job queue's queue_id.yaml, DESIGN_PLAN.md §6) ---------------- #
def test_a_whole_create_writes_the_number_first_and_only_once(tmp_path):
    path = tmp_path / "queue_id.yaml"
    storage_records.create_record_whole(path, "queue_id", {"id": "a" * 16})
    assert path.read_text(encoding="utf-8-sig").splitlines() == [
        "schema_version: 1",
        "id: " + "a" * 16,
    ]
    with pytest.raises(FileExistsError):
        storage_records.create_record_whole(path, "queue_id", {"id": "b" * 16})
    assert records.read_record(path, "queue_id")["id"] == "a" * 16
    assert [entry.name for entry in tmp_path.iterdir()] == ["queue_id.yaml"]


def test_a_whole_create_that_stops_before_its_end_leaves_no_file(tmp_path, monkeypatch):
    """The class: a file made and then written. A process that stopped between the two
    left an empty ``queue_id.yaml``, which no later create replaced, and every launch of
    that account then failed until the user deleted it by hand. Here the name appears
    only with the text in it: stopped at the last step before, there is no file."""
    path = tmp_path / "queue_id.yaml"

    def stop(staged, name):
        assert pathlib.Path(name) == path and not path.exists()
        assert (
            b"id: " in pathlib.Path(staged).read_bytes()
        ), "the name is given to a written file"
        raise KeyboardInterrupt

    monkeypatch.setattr(records.os, "link", stop)
    with pytest.raises(KeyboardInterrupt):
        records.create_record_whole(path, "queue_id", {"id": "a" * 16})
    assert list(tmp_path.iterdir()) == []

    monkeypatch.undo()
    records.create_record_whole(path, "queue_id", {"id": "c" * 16})
    assert records.read_record(path, "queue_id")["id"] == "c" * 16


def test_a_whole_create_where_there_are_no_hard_links_is_the_exclusive_create(
    tmp_path, monkeypatch
):
    def no_links(staged, name):
        raise OSError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(records.os, "link", no_links)
    path = tmp_path / "queue_id.yaml"
    records.create_record_whole(path, "queue_id", {"id": "a" * 16})
    assert records.read_record(path, "queue_id")["id"] == "a" * 16
    with pytest.raises(FileExistsError):
        records.create_record_whole(path, "queue_id", {"id": "b" * 16})
    assert records.read_record(path, "queue_id")["id"] == "a" * 16
    assert [entry.name for entry in tmp_path.iterdir()] == ["queue_id.yaml"]


def test_a_whole_create_is_for_yaml_records_only(tmp_path):
    with pytest.raises(ValueError, match="not a YAML record"):
        records.create_record_whole(tmp_path / "a.csv", "recordings_table", {})
    with pytest.raises(yaml.representer.RepresenterError):
        records.create_record_whole(tmp_path / "q.yaml", "queue_id", {"id": object()})
    assert list(tmp_path.iterdir()) == []
