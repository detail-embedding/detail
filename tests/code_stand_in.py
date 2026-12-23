"""The run's copy of Detail's code, for tests that reach below a launch (``DESIGN_PLAN.md``
§6 *A run keeps its code*).

A launch takes its run's copy and hands it to whatever starts the run's first process. A
test that calls ``LocalExecutor.submit``, ``spawn_coordinator`` or ``start_detached``
itself, or calls a run process's ``main`` in its own process, has no launch to do that for
it. This is the one place such a test gets what a launch would have given it, as
``tests/lock_stand_in.py`` is for a second computer. No test sets ``DETAIL_CODE_COPY`` by
hand.
"""

from __future__ import annotations

import time

from detail.core import codefiles
from detail.core.dataclasses import ComputeTarget
from detail.core.dataclasses import DetectionJob
from detail.core.dataclasses import Prompt
from detail.core.dataclasses import PromptTarget
from detail.core.dataclasses import TextCue
from detail.storage.code_copies import CodeCopy

#: The copy this test process holds for its whole session (``conftest._session_code_copy``).
_session_copy: CodeCopy | None = None


def session_copy() -> CodeCopy:
    """This test process's copy of Detail's code: what ``submit(job, code=)``,
    ``spawn_coordinator(..., code=)`` and ``start_detached(..., code=)`` are handed."""
    if _session_copy is None:
        raise RuntimeError(
            "no session copy: conftest._session_code_copy has not run in this process"
        )
    return _session_copy


def prepare_run(monkeypatch) -> CodeCopy:
    """Ready a hand-built run for a test that starts or enters its process itself.

    For a ``main`` called in the test's own process (``worker.main``, a coordinator's
    ``main``), the copy guard is told that this process runs the copy its run named: the
    package this process really runs. The session's copy is returned for a process the
    test starts.

    Args:
        monkeypatch: The test's, so the variable is gone when the test ends.
    """
    monkeypatch.setenv(codefiles.COPY_ENV, str(codefiles.package_dir().parent))
    return session_copy()


#: Hang detector for a wait on another process: it reaches the awaited state in about a
#: second, and a test that waits this long has found a process that never will.
WAIT_S = 60.0


def until(condition, what: str, timeout: float = WAIT_S) -> None:
    """Wait for ``condition()`` to hold; fail saying ``what`` never happened."""
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.02)


def detection_job(job_id: str = "det_01") -> DetectionJob:
    """A job for a stand-in runner registered as ``detection``: its fields are valid and
    mean nothing."""
    return DetectionJob(
        job_id=job_id,
        recording_id="recording_001",
        model_id="sam3",
        prompt=Prompt(targets=[PromptTarget("mouse", TextCue("mouse"))]),
        conf_threshold=0.5,
        compute=ComputeTarget("cpu", None, None, None),
        created_at="2026-01-01T00:00:00Z",
    )
