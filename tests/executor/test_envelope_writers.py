"""Two processes write a run's ``job.json``, and neither loses the other's field.

The class (``docs/recorded_classes.md``): two read-modify-writes of one file that do not
share a lock. Each reads the whole file, changes its own field and writes the whole file
back, so the one that lands second drops whatever the other wrote in between. Nothing is
wrong at any one line, and a single-process test cannot see it.

``job.json`` has two writers at a run's start: the launcher records the worker's pid right
after the spawn (``rundir.set_pid``) while the worker writes ``status: running`` and then
its progress. ``init_run_dir`` already gave each writer its own temp name, because a shared
one let one writer's replace take the other's file; the read-modify-write itself was left
bare, on the belief that the worker is the envelope's only writer once running. A pid lost
that way is a worker no cancel can find and no reattach can watch. Every write now goes
through ``rundir._change_envelope``, under ``job.json.lock``.

Seen to fail: the lock in ``_change_envelope`` replaced by ``contextlib.nullcontext()`` →
failed 3 runs of 3 on Windows, each writer losing 4 to 14 of its 150 writes.
"""

from __future__ import annotations

import multiprocessing

from detail.core.dataclasses import ComputeTarget
from detail.core.dataclasses import DetectionJob
from detail.core.dataclasses import Prompt
from detail.core.dataclasses import PromptTarget
from detail.core.dataclasses import TextCue
from detail.executor import rundir

COUNT = 150


def _job() -> DetectionJob:
    return DetectionJob(
        job_id="det_01",
        recording_id="recording_001",
        model_id="sam3",
        prompt=Prompt(targets=[PromptTarget("mouse", TextCue("mouse"))]),
        conf_threshold=0.5,
        compute=ComputeTarget("cpu", None, None, None),
        created_at="2026-01-01T00:00:00Z",
    )


def _write_pids(run_dir: str, start, out) -> None:
    """The launcher's side: each pid it wrote must still be there before the next."""
    start.wait(60)
    lost = 0
    for index in range(COUNT):
        rundir.set_pid(run_dir, index)
        lost += rundir.read_pid(run_dir) != index
    out.put(("pid", lost))


def _write_payload(run_dir: str, start, out) -> None:
    """The worker's side, through ``update_payload`` (the same write as its status): the
    payload a detection worker records, a new value each time."""
    start.wait(60)
    lost = 0
    for index in range(COUNT):
        rundir.update_payload(run_dir, mask_resolution=[index, index])
        lost += rundir.read_envelope(run_dir).get("mask_resolution") != [index, index]
    out.put(("mask_resolution", lost))


def test_the_launcher_and_the_worker_lose_neither_field(tmp_path):
    rundir.init_run_dir(tmp_path, _job())
    context = multiprocessing.get_context("spawn")
    start = context.Event()
    out = context.Queue()
    writers = [
        context.Process(target=target, args=(str(tmp_path), start, out))
        for target in (_write_pids, _write_payload)
    ]
    for writer in writers:
        writer.start()
    start.set()
    for writer in writers:
        writer.join(90)
    # Exit codes first: a writer that raised puts nothing, and its traceback is in the log.
    assert [writer.exitcode for writer in writers] == [0, 0]
    lost = dict(out.get(timeout=10) for _ in writers)
    assert lost == {"pid": 0, "mask_resolution": 0}
    envelope = rundir.read_envelope(tmp_path)
    assert envelope["pid"] == COUNT - 1
    assert envelope["mask_resolution"] == [COUNT - 1, COUNT - 1]
