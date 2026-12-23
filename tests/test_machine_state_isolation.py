"""No test reaches this machine's real state, even from a thread that outlives it.

**The class: per-test isolation that a background thread outlives.** The suite isolates the
model cache, the video preview cache, the built docs site and ``~/.config/detail`` with
per-test ``monkeypatch`` fixtures (``tests/conftest.py``). A GUI page starts work on a thread;
when that thread runs after its test, the monkeypatch has already reverted, and the path it
resolves is the developer's real one. Nothing fails: the write succeeds, somewhere it should
not. Found twice: the model cache on a network share faulted the process, and a GUI test's
temporary video path turned up in a developer's real ``~/.cache/detail/previews/index.json``
(a page's preview lookup writes the cache index).

**And state no fixture isolated at all.** The experiments root falls back to the real
``~/Documents/DetailExperiments`` whenever storage.yaml names no root, which the isolated one
never does. Tests redirected it one at a time; the tool-run case of ``test_id_reuse.py`` did
not, and every full run since 2026-11-17 left two stub tool runs in a developer's real
``tools/`` folder (42 by 2026-11-23), on which the app's Quick tools rail raised
``KeyError: 'tool_id'``. ``_isolate_machine_storage`` now moves it, per test and at the floor.

**The rule.** Every piece of machine-local state has a session-wide floor below its per-test
isolation (``conftest._machine_state_floor``), so what a stray thread sees after revert is
still inside the pytest basetemp. QSettings is isolated separately by the ``qapp`` fixture
(``tests/gui/conftest.py``), which points the store at the basetemp for the whole session.

**This computer's GPUs are machine state too** (#283). What a check, a device choice or
``detail doctor``'s GPU row says depends on the GPUs ``gpu_state.read_gpus`` reads, so a test
that read the real ones would pass on a GPU computer and fail on CI, or the other way round.
The suite reads a file instead (``DETAIL_GPU_STATE_FILE``, set for the whole session by
``conftest._no_real_gpus``), and the reading is asked for below like every folder.

**The guard** reverts this test's own isolation, which is exactly what a stray thread sees,
and asks every resolver where it points now.
"""

from __future__ import annotations

import os
import pathlib

import pytest

from detail import docs_access
from detail.core import gpu_state
from detail.models import hf_access
from detail.storage import code_copies
from detail.storage import credentials
from detail.storage import locations


def _machine_state_paths() -> dict[str, pathlib.Path]:
    """Where each piece of machine-local state resolves right now."""
    return {
        "preview cache": locations.preview_cache_dir(),
        "model cache": hf_access.model_cache_dir(),
        "docs cache": docs_access.docs_cache_dir(),
        "config dir": locations.CONFIG_DIR,
        "storage.yaml": locations.STORAGE_PATH,
        "credentials": credentials.CREDENTIALS_PATH,
        # Resolved without creating it: with the floor missing, asking must not make the
        # real folder.
        "experiments root": locations._experiments_root_path(),
        # Asked without making it, for the same reason.
        "code copies": code_copies.copies_dir(create=False),
        "GPU reading": _gpu_reading_source(),
    }


#: Where :func:`_gpu_reading_source` points when nothing names a file: NVML, which is not
#: a path at all, so it can never be inside the basetemp.
_THIS_COMPUTERS_GPUS = pathlib.Path(pathlib.Path.home().anchor) / "NVML"


def _gpu_reading_source() -> pathlib.Path:
    """The file ``read_gpus`` reads in place of this computer's GPUs, or the stand-in
    path for "it asks NVML" when no file is named."""
    named = os.environ.get(gpu_state.STATE_FILE_ENV)
    return pathlib.Path(named) if named else _THIS_COMPUTERS_GPUS


def _escapes(
    paths: dict[str, pathlib.Path], basetemp: pathlib.Path
) -> dict[str, pathlib.Path]:
    """The entries that resolve outside the pytest basetemp."""
    root = basetemp.resolve()
    return {
        name: path
        for name, path in paths.items()
        if not pathlib.Path(path).expanduser().resolve().is_relative_to(root)
    }


def test_machine_state_stays_in_the_basetemp_after_a_test_reverts(
    monkeypatch, tmp_path_factory
):
    inside = _escapes(_machine_state_paths(), tmp_path_factory.getbasetemp())
    assert (
        not inside
    ), f"isolated per test, yet resolving outside the basetemp: {inside}"
    monkeypatch.undo()  # what a thread that outlives its test sees
    escaped = _escapes(_machine_state_paths(), tmp_path_factory.getbasetemp())
    assert not escaped, (
        "After this test's own isolation reverts, these resolve to the machine's real state, "
        f"so a background thread that outlives a test writes there: {escaped}. Give each a "
        "session-wide floor in tests/conftest.py::_machine_state_floor."
    )


def test_the_isolation_check_would_catch_the_real_preview_cache(tmp_path_factory):
    """Negative case: the real default location is outside the basetemp."""
    real = {"preview cache": pathlib.Path.home() / ".cache" / "detail" / "previews"}
    assert _escapes(real, tmp_path_factory.getbasetemp()) == real


def test_the_check_would_catch_a_missing_floor(monkeypatch, tmp_path_factory):
    """Negative case through the resolver: with no env var and no storage.yaml entry, the
    preview cache resolves to its real default, and the check names it."""
    monkeypatch.delenv(locations.PREVIEW_DIR_ENV, raising=False)
    monkeypatch.setattr(locations, "read_storage", lambda: {})
    escaped = _escapes(_machine_state_paths(), tmp_path_factory.getbasetemp())
    assert "preview cache" in escaped


def test_the_check_would_catch_the_real_experiments_root(monkeypatch, tmp_path_factory):
    """Negative case through the resolver: with no root in storage.yaml and the real default,
    the experiments root (and the tools workspace under it) resolves to the developer's
    ``~/Documents/DetailExperiments``, and the check names it."""
    monkeypatch.setattr(locations, "read_storage", lambda: {})
    monkeypatch.setattr(
        locations,
        "DEFAULT_ROOT",
        pathlib.Path.home() / "Documents" / "DetailExperiments",
    )
    escaped = _escapes(_machine_state_paths(), tmp_path_factory.getbasetemp())
    assert "experiments root" in escaped


def test_the_check_would_catch_the_real_code_copies(monkeypatch, tmp_path_factory):
    """Negative case through the resolver: with no folder named and the real config
    folder, the copies of Detail's code resolve to the developer's
    ``~/.config/detail/code``, and the check names them."""
    monkeypatch.delenv(code_copies.COPIES_DIR_ENV, raising=False)
    monkeypatch.setattr(
        locations, "CONFIG_DIR", pathlib.Path.home() / ".config" / "detail"
    )
    escaped = _escapes(_machine_state_paths(), tmp_path_factory.getbasetemp())
    assert "code copies" in escaped


def test_the_check_would_catch_a_test_that_reads_the_real_gpus(
    monkeypatch, tmp_path_factory
):
    """Negative case through the resolver: with the variable unset, ``read_gpus`` asks
    this computer's driver, and the check names it."""
    monkeypatch.delenv(gpu_state.STATE_FILE_ENV, raising=False)
    escaped = _escapes(_machine_state_paths(), tmp_path_factory.getbasetemp())
    assert "GPU reading" in escaped


def test_with_no_file_of_its_own_a_test_reads_a_computer_with_no_nvidia_driver(
    monkeypatch,
):
    """What the session's file holds, read the way every caller reads it: no GPU, and the
    reason, on a computer with GPUs and on one with none."""
    monkeypatch.undo()
    assert gpu_state.read_gpus() == gpu_state.GpuReading(
        gpu_state.GpuReadingState.NONE,
        error="no NVIDIA driver library (NVML) was found",
    )


@pytest.mark.parametrize(
    "name",
    [
        "DETAIL_MODEL_DIR",
        "DETAIL_PREVIEW_DIR",
        "DETAIL_CODE_COPIES_DIR",
        "DETAIL_GPU_STATE_FILE",
    ],
)
def test_every_per_test_isolation_has_a_floor(name, monkeypatch):
    """Each env var a per-test fixture sets is still set once that fixture reverts. The
    copies of Detail's code have the floor alone: one folder per test process. So does the
    reading of the computer's GPUs: one file per test process."""
    monkeypatch.undo()
    assert os.environ.get(name), f"{name} has no session floor in tests/conftest.py"
