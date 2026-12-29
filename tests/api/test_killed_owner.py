"""A record whose process was killed outright is settled at the next read; a live one is not (#54).

**The class.** A record that says work is going, whose process was killed outright (not
cancelled, not Ctrl-C: ``SIGKILL``, ``taskkill /F``), reads as going for ever, because nothing
recorded which process owns it. Two such records were left after #40:

- a Quick tools run's ``tool.yaml``, written ``running`` by ``api/tools.py::run_tool`` in the
  caller's own process; a killed run stayed ``running`` in the Quick tools list;
- an import's ``import_status`` in ``recording.yaml`` (``queued`` / ``importing``), which a
  command-line import killed outright left behind. ``Experiment.reconcile_imports`` could not
  tell it from a live import in another terminal, so it failed every one it found, the live
  ones included.

A third wrote no record at all (#302): ``Recording.add_video_part`` called directly (a script,
``detail recording add-video``, the app's Add video part window) left a recording that read
``ready`` with no video when its process was killed, which is what the out-of-memory killer
does. It now enters the same bracket a queued import does
(``storage/recording.py::importing``; ``tests/api/test_import_doors.py`` holds every door to
it), so it is the second import case below.

**The mechanism** is ``storage/owner_file.py``: the owner writes its process id and start time
beside the record before the record says the work is going, and removes it after the record says
the work ended. A reader settles a going record only when that process is gone.

**Why the processes are real.** The owner check asks the operating system about a process id. A
stand-in (a patched liveness function, a made-up pid) proves only that the check calls the stand-in;
it cannot catch a pid written by the wrong process, a start time that does not round-trip, or a
killed child the system still lists. Each test here starts the work in a child process, waits
until the record says it is going, reads it while the child lives (left alone), kills the child
outright, and reads again (settled). Without the owner file the killed record stays going and
the second assertion fails.

**Who reads, and when.** A `detail` command that writes settles imports when it opens the
experiment (a read-only one takes and settles nothing, the experiment lock, §15), as the
app does, so a command-line import killed outright is not left `importing` until someone opens
the app; a `recording.yaml` it cannot read costs only that recording (#152). And an importer
writes how its import ended *before* it removes its owner file, so a reader that finds no owner
file reads the status again before settling: otherwise an import that ended while the reader
looked would be failed.
"""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from click.testing import CliRunner
import pytest

import detail
from detail.api import tools as api_tools
from detail.api.experiment import Experiment
from detail.cli import main
from detail.executor import local
from detail.storage import locations
from detail.storage import owner_file
from detail.storage import recording as recording_store
from detail.storage import tool_runs

_REPO = Path(detail.__file__).resolve().parents[1]
#: Hang detector for a child to reach the point it blocks at. It starts in about a second.
_START_TIMEOUT_S = 60.0

_TOOL_CHILD = """
import sys, time
from pathlib import Path
import pydantic
from detail.storage import locations
locations.DEFAULT_ROOT = Path(sys.argv[1])
from detail.api import tools
from detail.core.registries import TOOLS

class _Config(pydantic.BaseModel):
    pass

class _Blocking:
    tool_id, label, description, category = "blocking", "Blocking", "", ""
    config_model = _Config
    def run(self, config, out_dir, progress, stop_check):
        Path(sys.argv[2]).touch()
        time.sleep(600)

class _Plain:
    def to_dict(self):
        return {}

tools.import_tools()
TOOLS["blocking"] = _Blocking
tools.run_tool("blocking", {"video": "clip.mp4", "prompt": _Plain(), "compute": _Plain()})
"""

_IMPORT_CHILD = """
import sys, time
from pathlib import Path
from detail.api.experiment import Experiment
from detail.api.imports import RecordingImportSpec, create_shell, import_data

experiment = Experiment.open(sys.argv[1])
spec = RecordingImportSpec(name="clip", video_parts=[Path(sys.argv[3])])
create_shell(experiment, spec)

def block(fraction, status):
    Path(sys.argv[2]).touch()
    time.sleep(600)

import_data(experiment, spec, progress_cb=block)
"""

_ADD_VIDEO_CHILD = """
import sys, time
from pathlib import Path
from detail.api.experiment import Experiment

def block(stage, fraction, detail):
    Path(sys.argv[2]).touch()
    time.sleep(600)

recording = Experiment.open(sys.argv[1]).add_recording("clip")
recording.add_video_part(Path(sys.argv[3]), progress=block)
"""


def _start(script: str, where: str, *rest: str, started: Path) -> subprocess.Popen:
    """Run ``script`` with ``argv[1:] == [where, started, *rest]`` in a fresh interpreter, and
    return once it touched ``started``."""
    proc = subprocess.Popen(
        [sys.executable, "-c", script, where, str(started), *rest],
        cwd=_REPO,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        **local.new_process_group_kwargs(),
    )
    deadline = time.monotonic() + _START_TIMEOUT_S
    while not started.exists():
        if proc.poll() is not None:
            _, err = proc.communicate()
            pytest.fail(
                f"child exited {proc.returncode} before starting:\n{err.decode()}"
            )
        if time.monotonic() > deadline:
            _kill(proc)
            pytest.fail(f"child did not start within {_START_TIMEOUT_S}s")
        time.sleep(0.05)
    return proc


def _kill(proc: subprocess.Popen) -> None:
    """Kill the child outright — no handler of its own runs — and reap it."""
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True
        )
    else:
        os.kill(proc.pid, signal.SIGKILL)
    proc.communicate(timeout=_START_TIMEOUT_S)


def test_a_killed_tool_run_is_failed_at_the_next_read_and_a_live_one_is_not(tmp_path):
    proc = _start(
        _TOOL_CHILD, str(locations.DEFAULT_ROOT), started=tmp_path / "started"
    )
    try:
        (run,) = api_tools.list_tool_runs("blocking")
        assert run["status"] == "running"  # its process is alive in another process
        owner = tool_runs.owner_path("blocking", run["id"])
        assert owner_file.owner_alive(owner) is True
    finally:
        _kill(proc)

    settled = api_tools.read_tool_run(run["id"])
    assert settled["status"] == "failed"
    assert settled["error"] == owner_file.GONE_REASON
    assert not owner.exists()
    assert [r["status"] for r in api_tools.list_tool_runs("blocking")] == ["failed"]


@pytest.mark.parametrize(
    "child", [_IMPORT_CHILD, _ADD_VIDEO_CHILD], ids=["queued import", "add_video_part"]
)
def test_a_killed_import_is_cancelled_by_reconcile_and_a_live_one_is_not(
    child, tmp_path, write_vfr_video
):
    experiment = Experiment.create("p", tmp_path / "experiments")
    video = write_vfr_video(tmp_path / "clip.mp4")
    proc = _start(
        child,
        str(experiment.dir),
        str(video),
        started=tmp_path / "started",
    )
    try:
        (recording,) = Experiment.open(experiment.dir).recordings
        assert recording.import_status == "importing"
        Experiment.open(experiment.dir).reconcile_imports()
        assert recording.import_status == "importing"  # its importer is alive
    finally:
        _kill(proc)

    Experiment.open(experiment.dir).reconcile_imports()
    data = recording_store.read_recording(recording.dir)
    assert data["import_status"] == "cancelled"
    assert data["import_error"] == owner_file.GONE_REASON
    assert not recording_store.import_owner_path(recording.dir).exists()


def test_a_writing_cli_command_settles_a_killed_import_and_survives_an_unreadable_recording(
    tmp_path,
):
    experiment = Experiment.create("p", tmp_path)
    killed, live, damaged = (
        experiment.create_recording(name).dir for name in ("killed", "live", "damaged")
    )
    for rdir in (killed, live):
        recording_store.set_import_status(rdir, "importing")  # owned by this process
    # This process's id with another start time: the importer is gone, as after a kill.
    recording_store.import_owner_path(killed).write_text(
        f'{{"pid": {os.getpid()}, "create_time": 1.0}}', encoding="utf-8"
    )
    (damaged / recording_store.RECORDING_FILENAME).write_text("{not", encoding="utf-8")

    # A read-only command takes nothing and settles nothing (the experiment lock, §15): it
    # works while another computer holds the experiment, whose imports are not ours to judge.
    result = CliRunner().invoke(
        main, ["experiment", "status", "--experiment", str(experiment.dir)]
    )
    assert result.exit_code == 0, result.output
    assert recording_store.read_recording(killed)["import_status"] == "importing"

    # A command that writes opens the experiment for this computer, and settles as it opens.
    result = CliRunner().invoke(
        main, ["experiment", "add-column", "--experiment", str(experiment.dir), "dose"]
    )

    assert result.exit_code == 0, result.output
    assert recording_store.read_recording(killed)["import_status"] == "cancelled"
    assert recording_store.read_recording(live)["import_status"] == "importing"


def test_reconcile_reads_again_so_an_import_that_ends_meanwhile_is_not_failed(
    tmp_path, monkeypatch
):
    # The real owner check runs; the wrapper only has the importer end as it is asked, which is
    # the order a finishing importer writes in: its outcome, then the owner file removed.
    experiment = Experiment.create("p", tmp_path)
    rdir = experiment.create_recording("one").dir
    recording_store.set_import_status(rdir, "importing")
    check = owner_file.owner_alive

    def the_importer_ends_first(path):
        recording_store.set_import_status(rdir, "ready")
        return check(path)

    monkeypatch.setattr(
        "detail.api.experiment.owner_file.owner_alive", the_importer_ends_first
    )
    experiment.reconcile_imports()

    assert recording_store.read_recording(rdir)["import_status"] == "ready"


def test_an_import_that_ends_removes_its_owner_file(tmp_path):
    experiment = Experiment.create("p", tmp_path)
    rdir = experiment.create_recording("one").dir
    recording_store.set_import_status(rdir, "queued")
    assert owner_file.owner_alive(recording_store.import_owner_path(rdir)) is True
    recording_store.set_import_status(rdir, "ready")
    assert not recording_store.import_owner_path(rdir).exists()
    assert "import_error" not in recording_store.read_recording(rdir)


def test_an_owner_file_naming_a_process_that_reused_the_id_is_gone(tmp_path):
    # Same pid, different start: the system gave this process's id to another one.
    path = tmp_path / "x.pid"
    owner_file.claim(path)
    assert owner_file.owner_alive(path) is True
    path.write_text(f'{{"pid": {os.getpid()}, "create_time": 1.0}}', encoding="utf-8")
    assert owner_file.owner_alive(path) is False
    assert owner_file.owner_alive(tmp_path / "absent.pid") is None
