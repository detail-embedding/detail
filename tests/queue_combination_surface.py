"""The surface process of the job queue's combination test: a stand-in for the app, a
command or a script (``DESIGN_PLAN.md`` §6 *The job queue*, *The tests*, **The
combination test**).

Run as ``python -P -m tests.queue_combination_surface``, by
``tests/queue_combinations.py``. **Never imported by a test.**

The test's own process calls nothing of Detail that writes: it reads the files a run
leaves, and removes the files a stand-in waits on. Everything a person's Detail would do
is done here, in a process that is a surface as the app is one: it has the stand-in job
types registered (``DETAIL_EXTRA_RUNNER_MODULES``), it takes the copy of Detail's code
its launches name, it adds runs to the queue, and it calls ``Queue`` and sends
``queue_store`` requests. So a test can close it (the app closed), or kill it with every
other Detail process (a restart) and start another for the next command.

**What it is told** comes as one JSON object a line on its standard input,
``{"id": n, "do": name, ...}``, and each is answered on its standard output with
``{"id": n, "result": ...}`` or ``{"id": n, "error": text}``. Each is done in a thread of
its own, so that a cancel that waits for a worker does not hold up the next one.
Anything Detail prints goes to standard error.

**A launch here is the tail of a real one**: the record written ``pending``, the entry
built by the one builder of an entry, and ``local.add_run`` or ``LocalExecutor.submit``.
It calls neither ``run_processing`` nor ``run_analysis``: the checks of a real launch are
other tests'.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import sys
import threading
import traceback
from pathlib import Path

from detail.api._runner_modules import PIPELINE_RUNNERS
from detail.api.experiment import Experiment
from detail.api.queue import Queue
from detail.core import gpus
from detail.core.dataclasses import ComputeTarget
from detail.core.dataclasses import JobStatus
from detail.core.utils import utc_timestamp
from detail.executor import local
from detail.executor.runners import ANALYSIS_MODULES
from detail.executor.runners import PROCESSING_MODULES
from detail.executor.runners import import_runner_modules
from detail.executor.runners import launch_runner_modules
from detail.storage import analysis_runs as analysis_store
from detail.storage import code_copies
from detail.storage import experiment_lock
from detail.storage import models as models_store
from detail.storage import queue_store
from detail.storage import recording as recording_store
from detail.storage import runs as runs_store
from tests import queue_combination_jobs as jobs

#: The experiments this process keeps open, by folder: an app has its experiment.
_open: dict[str, Experiment] = {}
_lock = threading.Lock()

#: The copy of Detail's code this process's launches name, held from its first launch
#: until it is told to let go (``let_go``) or ends.
_copy: list = []


def _code():
    with _lock:
        if not _copy:
            held = code_copies.for_launch()
            _copy.extend([held, held.__enter__()])
        return _copy[1]


def _let_go() -> None:
    with _lock:
        if _copy:
            held = _copy[0]
            _copy.clear()
            held.__exit__(None, None, None)


def _launch_of(code) -> dict:
    return code.to_launch(runner_modules=launch_runner_modules(PIPELINE_RUNNERS))


# --------------------------------------------------------------------------- #
# what it is told to do
# --------------------------------------------------------------------------- #
def _experiment(name: str, recordings: list[str], parent: str, keep_open: bool) -> dict:
    """Make an experiment with these recordings. It stays open here when asked, as an
    app's experiment does."""
    made = Experiment.create(name, parent)
    for recording_id in recordings:
        made.create_recording(recording_id)
    folder = queue_store.experiment_key(made.dir)
    if keep_open:
        with _lock:
            _open[folder] = made
    else:
        made.close()
    return {"dir": folder}


def _set_points(entry_dir: Path, points: dict[str, list[str]]) -> None:
    for key, names in points.items():
        for point in names:
            jobs.hold_file(entry_dir, point, key).write_text("", encoding="utf-8")


def _add(
    experiment: str,
    step: str,
    recordings: list[str],
    gpus_given: list[int],
    points: dict[str, list[str]],
) -> dict:
    """Add a stand-in run of ``step`` to the queue, as the tail of its launch does."""
    root = Path(experiment)
    config = jobs.run_config(step, gpus_given)
    allowed = gpus.allowed_gpus(config.get("compute"))
    code = _code()
    if jobs.per_recording(step):
        return _add_run(root, step, recordings, config, allowed, points, code)
    return _add_job(root, step, gpus_given, allowed, points, code)


def _add_run(root, step, recordings, config, allowed, points, code) -> dict:
    module = PROCESSING_MODULES[jobs.module_id(step)]
    experiment = Experiment(root)
    pieces, reads = [], []
    for recording_id in recordings:
        recording_dir = experiment.get_recording(recording_id).dir
        data = recording_store.read_recording(recording_dir)
        wanted = module.gpus_wanted(recording_dir, data, config)
        pieces.append((recording_id, recording_id, wanted))
        for read in jobs.inputs(step, recording_id, config):
            if read not in reads:
                reads.append(read)
    stored = dict(config)
    if "compute" in stored:
        stored["compute"] = stored["compute"].to_dict()
    with runs_store.runs_lock(root):
        run_id = runs_store.next_run_id(root)
        runs_store.write_run(
            root,
            run_id,
            {
                "id": run_id,
                "module_id": module.module_id,
                "recording_ids": list(recordings),
                "config": stored,
                "per_recording": {},
                "status": JobStatus.PENDING.value,
                "created_at": utc_timestamp(),
            },
        )
    run_dir = runs_store.run_dir(root, run_id)
    _set_points(run_dir, points)
    entry = queue_store.entry_for_run(
        root,
        "run",
        [
            queue_store.StepSpec(
                kind="processing",
                module_id=module.module_id,
                run_id=run_id,
                run_dir=run_dir.relative_to(root).as_posix(),
                allowed_gpus=allowed,
                pieces=tuple(pieces),
                inputs=tuple(reads),
            )
        ],
        label=step,
        launch=_launch_of(code),
        added_from=local.added_from(),
    )
    local.add_run(run_dir, entry, code=code)
    return {
        "entry_id": entry["id"],
        "run_id": run_id,
        "run_dir": entry["steps"][0]["run_dir"],
        "pieces": [list(piece) for piece in pieces],
        "allowed_gpus": entry["steps"][0]["allowed_gpus"],
    }


def _training_gpus_wanted(compute) -> int:
    """What a training's launch asks the queue for (``Experiment.train_model``)."""
    from detail.api import experiment as api

    return api._gpus_wanted_by(compute, several=True)


def _add_job(root, step, gpus_given, allowed, points, code) -> dict:
    kind, run_dir_of = jobs.SINGLE_JOBS[step]
    compute = jobs.run_config(step, gpus_given).get("compute")
    if step == "training":
        run_id = models_store.next_model_id(root)
        run_dir = run_dir_of(root, run_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        models_store.write_model_yaml(
            run_dir,
            {
                "id": run_id,
                "name": "stand-in",
                "trainer_id": jobs.module_id(step),
                "dataset_id": "dataset_001",
                "base_model": "none",
                "hyperparams": {},
                "status": JobStatus.PENDING.value,
            },
        )
        wanted = _training_gpus_wanted(compute)
    else:
        (real_id,) = jobs.REAL[step][1]
        run_id = analysis_store.reserve_analysis_id(root)
        run_dir = run_dir_of(root, run_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        analysis_store.write_analysis_yaml(
            run_dir,
            {
                "id": run_id,
                "module_id": jobs.module_id(step),
                "recording_ids": [],
                "status": JobStatus.PENDING.value,
                "created_at": utc_timestamp(),
            },
        )
        wanted = ANALYSIS_MODULES[real_id].gpus_wanted({})
    _set_points(run_dir, points)
    return _submit(
        root,
        jobs.single_job(step, run_id, gpus_given),
        kind,
        run_id,
        step,
        wanted,
        allowed,
        code,
    )


def _submit(root, job, kind, run_id, label, wanted, allowed, code) -> dict:
    executor = local.LocalExecutor(
        root, runner_modules=launch_runner_modules(PIPELINE_RUNNERS)
    )
    executor.submit(
        job,
        code=code,
        entry=local.QueueEntrySpec(
            experiment_dir=root,
            record_kind=kind,
            run_id=run_id,
            label=label,
            gpus_wanted=wanted,
            allowed_gpus=allowed,
            inputs=[],
        ),
    )
    entry = queue_store.find_entry(root, kind, run_id)
    step = entry["steps"][0]
    return {
        "entry_id": entry["id"],
        "run_id": run_id,
        "run_dir": step["run_dir"],
        "pieces": [[jobs.JOB_KEY, None, wanted]],
        "allowed_gpus": step["allowed_gpus"],
    }


def _block(experiment: str, name: str, gpus_given: list[int]) -> dict:
    """Add a job that takes these GPUs (a slot when there is none) and holds them
    until its ``running`` point is removed."""
    root = Path(experiment)
    job = jobs.blocker_job(name, gpus_given)
    run_dir = root / jobs.BLOCKERS_DIRNAME / name
    run_dir.mkdir(parents=True, exist_ok=True)
    _set_points(run_dir, {jobs.JOB_KEY: ["running"]})
    compute = None if job.compute is None else ComputeTarget.from_dict(job.compute)
    return _submit(
        root,
        job,
        "analysis",
        name,
        "blocker",
        len(gpus_given),
        gpus.allowed_gpus(compute),
        _code(),
    )


def _jsonable(value):
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _jsonable(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(key): _jsonable(each) for key, each in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(each) for each in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _queue(method: str, args: list | None = None, kwargs: dict | None = None):
    """Call one method of ``Queue``, as any surface does."""
    return _jsonable(getattr(Queue.local(), method)(*(args or []), **(kwargs or {})))


def _ask(kind: str, body: dict | None = None) -> dict:
    """Send one request to the scheduler and wait for its answer."""
    return queue_store.ask(kind, body)


def _wake() -> None:
    """What every command does first: pick up requests left behind, wake the queue."""
    queue_store.pick_up_requests()
    queue_store.wake()


def _close_experiments() -> None:
    with _lock:
        held = list(_open.values())
        _open.clear()
    for experiment in held:
        experiment.close()


_DOES = {
    "experiment": _experiment,
    "add": _add,
    "block": _block,
    "queue": _queue,
    "ask": _ask,
    "wake": _wake,
    "sweep": code_copies.sweep,
    "let_go": _let_go,
    "close_experiments": _close_experiments,
}


# --------------------------------------------------------------------------- #
# the loop
# --------------------------------------------------------------------------- #
def main() -> int:
    # The answers go where standard output went; whatever Detail prints goes to
    # standard error, so no print can be read as an answer.
    answers = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    written = threading.Lock()

    def answer(body: dict) -> None:
        with written:
            answers.write(json.dumps(body) + "\n")
            answers.flush()

    def do(request: dict) -> None:
        said = {"id": request.pop("id")}
        try:
            said["result"] = _jsonable(_DOES[request.pop("do")](**request))
        except Exception as failed:  # noqa: BLE001 - told to the test, which raises it
            said["error"] = f"{type(failed).__name__}: {failed}"
            said["traceback"] = traceback.format_exc()
        answer(said)

    experiment_lock.set_process_kind("app")
    import_runner_modules(PIPELINE_RUNNERS)
    answer(
        {
            "id": 0,
            "result": {
                "pid": os.getpid(),
                "queue_dir": str(queue_store.queue_dir()),
                "copies_dir": str(code_copies.copies_dir()),
                "declared": {step: jobs.declared(step) for step in jobs.STEPS},
            },
        }
    )
    threads = []
    for line in sys.stdin:
        request = json.loads(line)
        if request.get("do") == "exit":
            break
        thread = threading.Thread(target=do, args=(request,), daemon=True)
        threads.append(thread)
        thread.start()
    for thread in threads:
        thread.join()
    # An app that closes lets go of its experiments and of its hold on the copy.
    _close_experiments()
    with contextlib.suppress(OSError):
        _let_go()
    return 0


if __name__ == "__main__":
    sys.exit(main())
