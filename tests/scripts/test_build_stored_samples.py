"""The parts of the stored samples build that decide what a committed set may hold.

``scripts/build_stored_samples.py`` runs every module of Detail to make a sample of each
kind of file it writes (``DESIGN_PLAN.md`` section 28). A build belongs outside the test
run, so nothing here builds samples or starts an executor run. These tests cover the
checks that stand between a build and a committed, frozen set, on small folders:

- a set never names the computer that built it: the build folder becomes ``<samples>``,
  and a file that still holds the build folder, the home folder, the interpreter's path or
  the computer's name stops the set, naming the file and the line;
- a set stays small enough to commit: both size limits refuse;
- a placed set points at the folder it was placed in, which is what lets a test read it.

Each refusal has a passing case beside it, so a check that stopped refusing would fail here.
"""

from __future__ import annotations

import json
import os
import sys
import zipfile
from pathlib import Path

import pytest
import yaml

from scripts import build_stored_samples as build
from tests.stored_samples import place
from tests.stored_samples import probes


def _write(root: Path, relative: str, text: str) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_every_plan_step_has_one_id_and_one_function():
    ids = [step.id for step in build.SAMPLE_PLAN]
    assert len(ids) == len(set(ids))
    assert set(ids) == set(build._STEP_FUNCTIONS)


def test_a_second_function_for_a_step_is_refused():
    with pytest.raises(ValueError, match="two functions run the step 'recordings'"):
        build.step("recordings")(lambda made: None)


def test_older_variants_name_what_they_copy_and_stand_for():
    for variant in build.OLDER_VARIANTS:
        assert variant.id and variant.copies and variant.stands_for
    ids = [variant.id for variant in build.OLDER_VARIANTS]
    assert len(ids) == len(set(ids))


def test_the_build_refuses_to_isolate_after_detail_is_imported(tmp_path):
    import detail  # noqa: F401 - the point is that it is imported

    with pytest.raises(RuntimeError, match="detail is already imported"):
        build.isolate_machine(tmp_path / "out", "stand-in")
    assert not (tmp_path / "out").exists()


def test_the_build_names_the_suites_computer():
    """The experiment lock writes the computer's id and name into each experiment it
    opens; a set built with the builder's own would name that computer
    (DESIGN_PLAN.md §6). The build sets the two variables the lock reads, to the suite's
    stand-in computer: a set is zipped while the build holds its experiment, so a set
    naming another computer is in use there, and the suite could not open it."""
    import inspect

    from detail.storage import experiment_lock

    suite = {
        name: os.environ[name]
        for name in (experiment_lock.COMPUTER_ID_ENV, experiment_lock.COMPUTER_NAME_ENV)
    }
    assert build.SAMPLE_COMPUTER_ENV == suite
    assert "os.environ.update(SAMPLE_COMPUTER_ENV)" in inspect.getsource(
        build.isolate_machine
    )


def test_logs_and_other_folders_stay_out_of_a_set(tmp_path):
    _write(tmp_path, "workspace/samples/config.yaml", "schema_version: 1\n")
    _write(tmp_path, "workspace/samples/runs/run_001/worker.log", "text\n")
    _write(tmp_path, "workspace/samples/runs/run_001/coordinator.log", "text\n")
    _write(tmp_path, "inputs/events.csv", "seconds,label\n")
    files = [p.relative_to(tmp_path).as_posix() for p in build.set_files(tmp_path)]
    assert files == ["workspace/samples/config.yaml"]


def test_a_set_keeps_the_queues_stored_data_and_nothing_else_of_its_folder(tmp_path):
    """``queue.prev.json`` can hold an entry, which names folders of the computer that
    built it; a saved environment is the user's own; the rest is a log and locks."""
    queue = "machine/config/queue/7e577e577e57"
    kept = [f"{queue}/queue.json", f"{queue}/queue_id.yaml", f"{queue}/requests/1.json"]
    for name in (
        "env/q-1.json",
        "queue.prev.json",
        "queue.unreadable-1.json",
        "requests/1.json.tmp",
        "requests.lock",
        "scheduler.lock",
        "scheduler.log",
        "start.lock",
    ):
        _write(tmp_path, f"{queue}/{name}", "text\n")
    for relative in kept:
        _write(tmp_path, relative, "text\n")
    files = [p.relative_to(tmp_path).as_posix() for p in build.set_files(tmp_path)]
    assert files == kept


def test_the_request_a_build_leaves_starts_no_scheduler(monkeypatch):
    """A scheduler would apply the request and delete it, and the set would hold none."""
    from detail.executor import local
    from detail.storage import queue_store

    started = []
    monkeypatch.setattr(local, "start_scheduler", lambda *a, **k: started.append(a))
    # How long a sender looks again at a lock that is taken with no scheduler named.
    monkeypatch.setattr(queue_store, "SCHEDULER_LOCK_WAIT_S", 0.0)

    build.leave_a_request()

    (request,) = queue_store.request_paths()
    assert queue_store.read_request(request)["kind"] == "pause_queue"
    assert started == []


def test_a_builds_gpus_are_stand_ins_and_one_step_uses_them(tmp_path, monkeypatch):
    """A build is the same on a computer with GPUs and on one with none."""
    import inspect

    from detail.core import gpu_state

    readings = _write(tmp_path, "gpus.json", json.dumps(build.STAND_IN_GPUS))
    monkeypatch.setenv(gpu_state.STATE_FILE_ENV, str(readings))
    reading = gpu_state.read_gpus()
    assert reading.state is gpu_state.GpuReadingState.READ
    assert [gpu.index for gpu in reading.gpus] == [0, 1]
    assert f'"{gpu_state.STATE_FILE_ENV}"' in inspect.getsource(build.isolate_machine)
    asking = [
        name
        for name, function in build._STEP_FUNCTIONS.items()
        if "SEES_GPUS_ENV" in inspect.getsource(function)
    ]
    assert asking == ["queue"]


def test_both_spellings_of_the_build_folder_become_the_placeholder(tmp_path):
    out = tmp_path / "out"
    native = str(out)
    posix = out.as_posix()
    storage = _write(out, "machine/config/storage.yaml", f"root: {posix}/workspace\n")
    tool = _write(
        out,
        "workspace/tools/quick_segment/run_001/tool.yaml",
        f"source_video: {native}\n",
    )
    escaped = _write(
        out, "workspace/samples/x.json", json.dumps({"path": f"{native}"}) + "\n"
    )
    binary = out / "workspace" / "samples" / "weights.bin"
    binary.write_bytes(b"\x00" + posix.encode("utf-8"))
    untouched = _write(out, "workspace/samples/config.yaml", "schema_version: 1\n")

    assert build.replace_build_folder(out) == 3

    assert storage.read_text(encoding="utf-8-sig") == "root: <samples>/workspace\n"
    assert tool.read_text(encoding="utf-8-sig") == "source_video: <samples>\n"
    assert json.loads(escaped.read_text(encoding="utf-8-sig")) == {"path": "<samples>"}
    assert binary.read_bytes() == b"\x00" + posix.encode("utf-8")
    assert untouched.read_text(encoding="utf-8-sig") == "schema_version: 1\n"
    assert build.scan_set(out, build.machine_text(out)) == []


def test_a_windows_build_folder_is_found_in_all_three_spellings():
    from pathlib import PureWindowsPath

    spellings = build.folder_spellings(PureWindowsPath(r"C:\work\out"))
    assert spellings == sorted(spellings, key=len, reverse=True)
    assert set(spellings) == {r"C:\work\out", r"C:\\work\\out", "C:/work/out"}


def test_machine_text_names_the_four_things_a_set_may_not_hold(tmp_path):
    forbidden = build.machine_text(tmp_path)
    assert set(forbidden.values()) == {
        "the build folder",
        "the user's home folder",
        "the Python interpreter's path",
        "this computer's name",
    }
    assert forbidden[sys.executable] == "the Python interpreter's path"
    assert "" not in forbidden


@pytest.mark.parametrize(
    ("text", "what"),
    [
        ("/builds/out", "the build folder"),
        ("/home/someone", "the user's home folder"),
        ("/opt/python/bin/python3", "the Python interpreter's path"),
        ("lab-desktop-7", "this computer's name"),
    ],
)
def test_the_scan_names_the_file_and_line_that_holds_machine_text(tmp_path, text, what):
    _write(tmp_path, "workspace/samples/clean.yaml", "schema_version: 1\n")
    _write(
        tmp_path,
        "workspace/samples/runs/run_001/machine.yaml",
        f"schema_version: 1\nfirst: fine\nfound: {text}/more\n",
    )
    found = build.scan_set(tmp_path, {text: what})
    assert found == [f"workspace/samples/runs/run_001/machine.yaml:3: holds {what}"]


def test_the_scan_passes_a_clean_folder_and_skips_binary_files(tmp_path):
    _write(tmp_path, "workspace/samples/config.yaml", "schema_version: 1\n")
    (tmp_path / "workspace" / "samples" / "chunk.bin").write_bytes(
        b"\x00/home/someone\x00"
    )
    assert build.scan_set(tmp_path, {"/home/someone": "the user's home folder"}) == []


def _tar(members: list[tuple[str, bytes]], gz: bool) -> bytes:
    import io
    import tarfile

    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode="w:gz" if gz else "w") as archive:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mtime = 1_700_000_000
            archive.addfile(info, io.BytesIO(data))
    return packed.getvalue()


def _members(data: bytes) -> list[tuple[str, bytes]]:
    import io
    import tarfile

    with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as archive:
        return [
            (member.name, archive.extractfile(member).read())
            for member in archive.getmembers()
        ]


@pytest.mark.parametrize("suffix", place.ARCHIVE_SUFFIXES)
def test_the_build_folder_in_an_archive_is_found_replaced_and_placed(tmp_path, suffix):
    """An exported archive's manifest records the exporting machine's video roots, and an
    archive is binary: the build folder in one escaped the placeholder and the scan."""
    out = tmp_path / "out"
    name = f"exports/archives/samples{suffix}"
    chunk = b"\x00" + out.as_posix().encode("utf-8")
    archive = out / name
    archive.parent.mkdir(parents=True)
    archive.write_bytes(
        _tar(
            [
                (
                    "export.yaml",
                    f"video_roots:\n  v: {out.as_posix()}/videos\n".encode(),
                ),
                ("experiment/chunk.bin", chunk),
            ],
            gz=suffix.endswith(".gz"),
        )
    )

    # Only the build folder: on Windows a temporary folder is under the home folder too.
    assert build.scan_set(out, {out.as_posix(): "the build folder"}) == [
        f"{name}!export.yaml:2: holds the build folder"
    ]
    assert build.replace_build_folder(out) == 1
    assert build.scan_set(out, build.machine_text(out)) == []
    assert _members(archive.read_bytes()) == [
        ("export.yaml", b"video_roots:\n  v: <samples>/videos\n"),
        ("experiment/chunk.bin", chunk),
    ]

    sets = tmp_path / "sets"
    sets.mkdir()
    build.write_zip(out, sets / "v9.9.8.zip")
    root = place.place_set("v9.9.8", tmp_path / "placed", sets_dir=sets)
    [(_, manifest), _] = _members((root / name).read_bytes())
    assert yaml.safe_load(manifest)["video_roots"]["v"] == f"{root.as_posix()}/videos"


def test_an_archive_with_nothing_to_replace_is_left_as_it_was():
    data = _tar([("export.yaml", b"schema_version: 1\n")], gz=True)
    assert place.rewrite_texts("a.tar.gz", data, lambda text: text) is data


def test_a_set_over_either_size_limit_is_refused():
    build.check_size(build.MAX_FILES, build.MAX_ZIP_BYTES)
    with pytest.raises(ValueError, match=f"at most {build.MAX_FILES}"):
        build.check_size(build.MAX_FILES + 1, 1)
    with pytest.raises(ValueError, match=f"at most {build.MAX_ZIP_BYTES}"):
        build.check_size(1, build.MAX_ZIP_BYTES + 1)


def test_the_zip_has_fixed_dates_and_sorted_names(tmp_path):
    out = tmp_path / "out"
    _write(out, "workspace/samples/b.yaml", "schema_version: 1\n")
    _write(out, "machine/config/storage.yaml", "schema_version: 1\n")
    _write(out, "workspace/samples/worker.log", "left out\n")
    first, second = tmp_path / "first.zip", tmp_path / "second.zip"
    assert build.write_zip(out, first) == 2
    build.write_zip(out, second)
    assert first.read_bytes() == second.read_bytes()
    with zipfile.ZipFile(first) as archive:
        assert archive.namelist() == [
            "machine/config/storage.yaml",
            "workspace/samples/b.yaml",
        ]
        assert {info.date_time for info in archive.infolist()} == {
            (1980, 1, 1, 0, 0, 0)
        }


def test_a_placed_set_points_at_the_folder_it_was_placed_in(tmp_path):
    sets = tmp_path / "sets"
    sets.mkdir()
    with zipfile.ZipFile(sets / "v9.9.9.zip", "w") as archive:
        archive.writestr(
            "machine/config/storage.yaml",
            "schema_version: 1\nstorage:\n  default:\n    root: <samples>/workspace\n",
        )
        archive.writestr(
            "workspace/tools/quick_segment/run_001/test.json",
            json.dumps({"source_videos": ["<samples>/videos/boxB.mp4"]}),
        )
        archive.writestr("workspace/samples/chunk.bin", b"\x00<samples>\x00")
    folder = tmp_path / "placed"

    root = place.place_set("v9.9.9", folder, sets_dir=sets)

    assert root == folder.resolve()
    storage = yaml.safe_load(
        (root / "machine/config/storage.yaml").read_text(encoding="utf-8-sig")
    )
    assert Path(storage["storage"]["default"]["root"]) == root / "workspace"
    test = json.loads(
        (root / "workspace/tools/quick_segment/run_001/test.json").read_text(
            encoding="utf-8-sig"
        )
    )
    assert [Path(v) for v in test["source_videos"]] == [root / "videos" / "boxB.mp4"]
    assert (root / "workspace/samples/chunk.bin").read_bytes() == b"\x00<samples>\x00"


def test_a_native_windows_placeholder_gets_the_native_folder():
    from pathlib import PureWindowsPath

    folder = PureWindowsPath(r"C:\tmp\placed")
    assert (
        place.place_text(rb"a: <samples>\videos", folder) == rb"a: C:\tmp\placed\videos"
    )
    assert (
        place.place_text(rb'{"a": "<samples>\\videos"}', folder)
        == rb'{"a": "C:\\tmp\\placed\\videos"}'
    )
    assert (
        place.place_text(b"a: <samples>/videos", folder) == b"a: C:/tmp/placed/videos"
    )


def test_placing_refuses_a_missing_set_and_a_folder_in_use(tmp_path):
    sets = tmp_path / "sets"
    sets.mkdir()
    with pytest.raises(FileNotFoundError, match="no stored sample set 'v0.0.0'"):
        place.place_set("v0.0.0", tmp_path / "placed", sets_dir=sets)
    with zipfile.ZipFile(sets / "v0.0.1.zip", "w") as archive:
        archive.writestr("workspace/samples/config.yaml", "schema_version: 1\n")
    used = tmp_path / "used"
    used.mkdir()
    (used / "something").write_text("here", encoding="utf-8")
    with pytest.raises(FileExistsError, match="is not empty"):
        place.place_set("v0.0.1", used, sets_dir=sets)


def test_sets_are_listed_oldest_first(tmp_path, monkeypatch):
    for name in ("v1.10.0", "v1.2.0", "v1.0.0"):
        (tmp_path / f"{name}.zip").write_bytes(b"")
    monkeypatch.setattr(place, "SETS_DIR", tmp_path)
    assert place.set_names() == ["v1.0.0", "v1.2.0", "v1.10.0"]


def test_the_design_plan_lists_the_steps_the_script_runs():
    plan = (build.REPO / "DESIGN_PLAN.md").read_text(encoding="utf-8-sig")
    rows = [f"| `{step.id}` | {step.summary} |" for step in build.SAMPLE_PLAN]
    assert "\n".join(rows) + "\n" in plan


def test_every_probe_has_its_own_kind_and_a_pattern():
    kinds = [probe.kind for probe in (*probes.PROBES, probes.EXPORT_FILES)]
    assert len(kinds) == len(set(kinds))
    for probe in probes.PROBES:
        assert probe.patterns, probe.kind
        assert callable(probe.read), probe.kind


def test_a_file_belongs_to_the_unit_it_is_or_is_under(tmp_path):
    record = "workspace/samples/recordings/recording_000/recording.yaml"
    chunk = (
        "workspace/samples/recordings/recording_000/detections/det_01/part_001.zarr/c/0"
    )
    _write(tmp_path, record, "schema_version: 1\n")
    _write(tmp_path, chunk, "x")
    _write(tmp_path, "exports/one_export/export.yaml", "schema_version: 1\n")
    _write(tmp_path, "exports/one_export/tracks.csv", "a,b\n")
    _write(tmp_path, "workspace/samples/unknown.bin", "x")

    cover = probes.cover(tmp_path)

    assert cover[record] == [("recording_record", record)]
    assert cover[chunk] == [("detection_part", chunk.rsplit("/", 2)[0])]
    assert cover["exports/one_export/export.yaml"] == [
        ("export_manifest", "exports/one_export/export.yaml")
    ]
    assert cover["exports/one_export/tracks.csv"] == [
        ("export_files", "exports/one_export/tracks.csv")
    ]
    assert cover["workspace/samples/unknown.bin"] == []


def test_a_unit_that_cannot_be_read_names_its_kind_and_path(tmp_path):
    record = "workspace/samples/exports/export_001/export_run.yaml"
    _write(tmp_path, record, "schema_version: 1\nid: [unclosed\n")
    with pytest.raises(ValueError, match=f"export_run: {record} could not be read"):
        probes.read_all(tmp_path)


def test_the_build_waits_for_its_job_queue_before_it_lists_its_files():
    """Every run of the build goes through the job queue, whose scheduler deletes an
    entry's saved environment when the entry leaves and exits a while later. A file
    listed while the queue still worked was gone before it was read, and the samples
    check failed for it in CI. The build waits until nothing of the queue is left."""
    from detail.storage import queue_store

    build.let_the_queue_settle(timeout_s=0.2, poll_s=0.02)  # no queue folder at all
    env = queue_store.queue_dir() / queue_store.ENV_DIRNAME
    env.mkdir(exist_ok=True)
    build.let_the_queue_settle(
        timeout_s=0.2, poll_s=0.02
    )  # a folder with nothing in it
    left = env / "q123456.json"
    left.write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="had not settled after"):
        build.let_the_queue_settle(timeout_s=0.2, poll_s=0.02)
    left.unlink()
    build.let_the_queue_settle(timeout_s=0.2, poll_s=0.02)
