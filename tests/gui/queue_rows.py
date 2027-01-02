"""A workspace whose job queue is full, for the tests of the queue's screen (Active
processes, ``DESIGN_PLAN.md`` §15 *In the app*).

**No scheduler runs.** The queue file is written as a scheduler that has since exited left
it, with the helper every reader of the queue is tested against
(``tests/queue_files.py``), from entries the one builder of an entry made
(``tests/queue_stand_in.py``). The run records are written as a launch leaves them. So a
screen built over this workspace reads what it would read beside a real queue, and a test
that clicks a button spies the ``Queue`` method the button calls. A test that builds the
whole app over it calls :func:`no_wake` first: the app wakes the queue when it starts, and
a wake of a queue that holds work starts a scheduler.

:func:`full_queue` is the one shape the screen's tests share: five runs in the queue, one
of each thing a row can be (running on a GPU, waiting for a GPU, waiting for a GPU another
program is using, paused by the user, cut off by a restart), and one failed run the queue
does not list.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from detail.api.experiment import Experiment
from detail.storage import queue_store
from detail.storage import runs as runs_store
from tests import queue_files
from tests import queue_stand_in

#: Why the third run waits: the one waiting reason Start anyway is offered for.
BUSY_GPU = {"code": "gpu_other", "text": "waiting for GPU 1, in use by another program"}
PAUSED = {"code": "paused", "text": "paused"}
CUT_OFF = {"code": "cut_off", "text": "cut off by a restart; resume it to run it again"}

#: The computer's two GPUs as the scheduler last read them: GPU 0 has the running run,
#: GPU 1 is another program's. The figures of the Start anyway question are GPU 1's.
GPUS = [
    {
        "index": 0,
        "uuid": "GPU-0",
        "name": "NVIDIA RTX A6000",
        "memory_gb": 48.0,
        "memory_used_gb": 3.0,
        "use": "detail",
        "other_pids": [],
    },
    {
        "index": 1,
        "uuid": "GPU-1",
        "name": "NVIDIA RTX A6000",
        "memory_gb": 48.0,
        "memory_used_gb": 11.2,
        "use": "other",
        "other_pids": [4242],
    },
]


def no_wake(monkeypatch) -> list[int]:
    """Stand in for the wake of the queue (``queue_store.wake``), which the app calls
    once when it starts: with a hand-written queue file that holds work and no
    scheduler, a wake would start a real one, which would then act on the entries a
    test wrote. Returns the calls made, one item each."""
    woken: list[int] = []
    monkeypatch.setattr(queue_store, "wake", lambda: woken.append(1))
    return woken


def write_run(
    experiment: Experiment,
    run_id: str,
    status: str,
    *,
    module_id: str = "detection",
    created_at: str = "2026-12-28T09:00:00Z",
) -> None:
    """A processing run's record, as its launch (or its end) leaves it."""
    runs_store.run_dir(experiment.dir, run_id).mkdir(parents=True, exist_ok=True)
    runs_store.write_run(
        experiment.dir,
        run_id,
        {
            "id": run_id,
            "module_id": module_id,
            "recording_ids": [],
            "config": {},
            "per_recording": {},
            "created_at": created_at,
            "status": status,
        },
    )


def entry(
    experiment: Experiment, run_id: str, module_id: str = "detection", **listed
) -> dict:
    """A processing run's entry on one recording, as the scheduler lists it."""
    made = queue_stand_in.run_entry(experiment.dir, run_id=run_id, module_id=module_id)
    return queue_files.listed(made, **listed)


@dataclass(frozen=True)
class FullQueue:
    """The workspace :func:`full_queue` made: its two experiments and its entries."""

    open_field: Experiment
    home_cage: Experiment
    running: dict
    waiting: dict
    busy_gpu: dict
    paused: dict
    cut_off: dict

    @property
    def entries(self) -> list[dict]:
        """The entries, in queue order."""
        return [self.running, self.waiting, self.busy_gpu, self.paused, self.cut_off]

    def write(self, entries: list[dict] | None = None, **changes) -> Path:
        """Write the queue file again: ``entries`` in that order (all five by default),
        the GPUs as read, and whatever else ``changes`` replaces."""
        return queue_files.write_queue(
            self.entries if entries is None else entries, **{"gpus": GPUS, **changes}
        )


def full_queue(
    root: Path, names: tuple[str, str] = ("open_field", "home_cage")
) -> FullQueue:
    """Two experiments under ``root`` and a queue of five runs across them, with one
    failed run the queue does not list. The docs' pictures are drawn from it too, under the
    names of the guide's experiments (``scripts/gen_docs_screens.py``).

    | place | experiment | run | what | state |
    |---|---|---|---|---|
    | 1 | open_field | run_021 | detection | running on GPU 0, ``detection · 14 of 50`` |
    | 2 | open_field | run_022 | tracking | waiting for a GPU |
    | 3 | home_cage | run_004 | detection | waiting for GPU 1, in use by another program |
    | 4 | home_cage | run_005 | embedding | paused by the user |
    | 5 | open_field | run_019 | detection | cut off by a restart |
    | | open_field | run_017 | detection | failed, not in the queue |
    """
    open_field, home_cage = (Experiment.create(name, root) for name in names)
    write_run(open_field, "run_021", "running", created_at="2026-12-28T09:10:00Z")
    write_run(
        open_field,
        "run_022",
        "pending",
        module_id="tracking",
        created_at="2026-12-28T09:20:00Z",
    )
    write_run(home_cage, "run_004", "pending", created_at="2026-12-28T09:30:00Z")
    write_run(
        home_cage,
        "run_005",
        "pending",
        module_id="embedding",
        created_at="2026-12-28T09:40:00Z",
    )
    write_run(open_field, "run_019", "running", created_at="2026-12-27T22:00:00Z")
    write_run(open_field, "run_017", "failed", created_at="2026-12-27T18:00:00Z")
    made = FullQueue(
        open_field=open_field,
        home_cage=home_cage,
        running=entry(
            open_field,
            "run_021",
            state="running",
            status_text="detection · 14 of 50",
            pieces={
                "recording_001": {
                    "state": "running",
                    "gpus": [0],
                    "started_at": "2026-12-28T09:12:00Z",
                }
            },
        ),
        waiting=entry(open_field, "run_022", "tracking"),
        busy_gpu=entry(
            home_cage,
            "run_004",
            waiting_for=BUSY_GPU,
            status_text=BUSY_GPU["text"],
            start_anyway_gpu=1,
        ),
        paused=entry(
            home_cage,
            "run_005",
            "embedding",
            state="paused",
            paused=True,
            paused_reason="user",
            waiting_for=PAUSED,
            status_text=PAUSED["text"],
        ),
        cut_off=entry(
            open_field,
            "run_019",
            state="cut_off",
            paused=True,
            paused_reason="restart",
            waiting_for=CUT_OFF,
            status_text=CUT_OFF["text"],
            pieces={
                "recording_001": {
                    "state": "cut_off",
                    "started_at": "2026-12-27T22:01:00Z",
                }
            },
        ),
    )
    made.write()
    return made
