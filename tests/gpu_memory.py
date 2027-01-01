"""An interactive tool that runs out of GPU memory, for a test (``DESIGN_PLAN.md`` §6
*Interactive tools, and running out of GPU memory*), beside ``tests/gpu_readings.py``
and ``tests/queue_files.py``.

CI has no GPU, so nothing here runs a model on one. A test stands in for three things,
and for nothing else:

- **The failure**: :func:`out_of_memory` is PyTorch's own out-of-memory error, the class
  the library raises, made the way the library words it. A test raises it from its
  stand-in model's ``load`` or ``predict``. It is never a look-alike class: the code
  under test tells the failure by its type, so a look-alike would test nothing.
- **The computer's GPUs**: :func:`two_numberings` is a computer on which the number
  ``nvidia-smi`` shows for a GPU is not the number PyTorch gives it. The error's text
  names PyTorch's number, as the library's does, so a test that passes on this computer
  did not read the GPU from the text, and did not take PyTorch's number for it.
- **The queue**: :func:`a_run_on` writes a queue file in which a run is running on a
  GPU, and gives the sentence both surfaces must say of it.
"""

from __future__ import annotations

import contextlib
import os
import pathlib
from collections.abc import Iterator

from detail.api import queue as api_queue
from tests import gpu_readings
from tests import queue_files
from tests import queue_stand_in

#: The GPU the tool of a test is told to use, by the number ``nvidia-smi`` shows
#: (``--device 1``, a ticked ``GPU 1``), on the computer of :func:`two_numberings`.
TOOL_GPU = 1
#: The same GPU as this process's own CUDA device, on that computer: PyTorch's number,
#: which the library's error names and no surface may show.
PYTORCHS_NUMBER = 0
#: A GPU of that computer the tool is not on, and the queue's run in :func:`a_run_on` is
#: not on either.
OTHER_GPU = 2

#: The words of the sentence, typed here so a change of wording fails a test.
NO_HOLDER_TEXT = "GPU 1 ran out of memory. Pause the queue, or choose another GPU."
HOLDER_TEXT = (
    "GPU 1 ran out of memory. It is also being used by detection run_014 in {name}. "
    "Pause the queue, or choose another GPU. The GPU is free once the running work "
    "finishes."
)
#: What a command adds after it.
PAUSE_SENTENCE = 'Run "detail queue pause" to pause the queue.'


def out_of_memory() -> BaseException:
    """PyTorch's own out-of-memory error, worded as the library words it for the tool's
    device: by PyTorch's number for the GPU (:data:`PYTORCHS_NUMBER`), which is not the
    one a surface may show (:data:`TOOL_GPU`)."""
    import torch

    return torch.cuda.OutOfMemoryError(
        "CUDA out of memory. Tried to allocate 2.00 GiB. "
        f"GPU {PYTORCHS_NUMBER} has a total capacity of 47.50 GiB of which 1.20 GiB "
        "is free."
    )


#: Where a stand-in model's call can run out: while its weights load, or in a prediction.
RUNS_OUT_AT = ("load", "predict")
#: The id :func:`detection_model` registers its stand-in under.
DETECTION_MODEL_ID = "runs_out_of_memory"


def detection_model(
    monkeypatch, at: str | None, error=out_of_memory, *, only_on: str | None = None
) -> list[str]:
    """Register a stand-in open-vocabulary detector, :data:`DETECTION_MODEL_ID`, that
    runs on cuda and raises ``error()`` from its ``load`` or its ``predict`` (``at``,
    one of :data:`RUNS_OUT_AT`); with ``at`` ``None`` it runs. With ``only_on`` it runs
    out only when it was loaded on that device (a ``utils.resolve_device`` string), and
    runs on any other: a GPU a queued run fills, beside one that is free. Returns the
    list of the devices it was loaded on, in order."""
    import numpy as np

    from detail.core.dataclasses import Detection
    from detail.core.dataclasses import FrameResult
    from detail.core.dataclasses import ModelReadiness
    from detail.core.dataclasses import TextCue
    from detail.core.protocols import DetectionModel
    from detail.core.registries import MODELS

    assert at is None or at in RUNS_OUT_AT, at
    loaded_on: list[str] = []

    class _RunsOut(DetectionModel):
        model_id = DETECTION_MODEL_ID
        supported_cue_types = [TextCue]
        supported_backends = ["cuda", "cpu"]

        def readiness(self):
            return ModelReadiness(True, "ok", "", None, None)

        def load(self, device):
            loaded_on.append(device)
            self.runs_out = only_on is None or device == only_on
            if at == "load" and self.runs_out:
                raise error()

        def set_conf_threshold(self, threshold):
            pass

        def predict(self, frame, prompt):
            if at == "predict" and self.runs_out:
                raise error()
            height, width = frame.shape[:2]
            mask = np.zeros((height, width), dtype=bool)
            mask[: height // 2, : width // 2] = True
            return FrameResult.from_detections(
                0, 0, [Detection(mask, (0.1, 0.1, 0.5, 0.5), "mouse", 0.9, None)]
            )

        def predict_batch(self, frames, prompts):
            return [self.predict(f, p) for f, p in zip(frames, prompts)]

    monkeypatch.setitem(MODELS, DETECTION_MODEL_ID, _RunsOut)
    return loaded_on


def two_numberings(
    monkeypatch, tmp_path: pathlib.Path, *, used: dict[int, int] | None = None
) -> None:
    """Make this test's computer one with three GPUs that PyTorch numbers its own way:
    its device 0 is the GPU ``nvidia-smi`` numbers 1, its device 1 is GPU 2 and its
    device 2 is GPU 0. ``used`` is the memory in use on a GPU, in bytes, by its
    ``nvidia-smi`` number; a GPU it leaves out is empty."""
    used = used or {}
    gpu_readings.use(
        monkeypatch,
        tmp_path,
        *(gpu_readings.gpu(index, used=used.get(index, 0)) for index in range(3)),
    )
    gpu_readings.visible_to_pytorch(monkeypatch, 1, 2, 0)


#: On the computer of :func:`two_numberings` with :data:`GPU_0_NEARLY_FULL`, the GPU
#: ``pick_free_gpu`` answers among the tool's other GPUs (0 and 2), and this process's
#: own device number for it. Not the lowest-numbered other GPU, so a window that ticks
#: it took the answer and did not count.
GPU_0_NEARLY_FULL = {0: 40 * gpu_readings.GIB}
FREE_GPU = 2
FREE_GPUS_DEVICE = "1"


def a_holder(experiment_name: str = "open_field") -> api_queue.QueueEntry:
    """A run of the queue that is on :data:`TOOL_GPU`, as ``Queue.gpu_holder`` returns
    one: a detection run, ``run_014``, one recording of which is running there. For a
    test that hands a window its holder and writes no queue file."""
    pieces = (
        api_queue.QueuePiece(
            "recording_001", "recording_001", "running", (TOOL_GPU,), "det_04", None,
            None,
        ),
        api_queue.QueuePiece(
            "recording_002", "recording_002", "waiting", (), None, None, None
        ),
    )  # fmt: skip
    step = api_queue.QueueStep(0, "detection", "run_014", "running", 0, 2, pieces)
    return api_queue.QueueEntry(
        id="q3f9a1c",
        position=1,
        kind="run",
        experiment_dir=pathlib.Path(experiment_name),
        experiment_name=experiment_name,
        label="detection",
        run_id="run_014",
        state="running",
        status_text="detection · 0 of 2",
        waiting_for=("gpu", "waiting for a GPU"),
        gpus=(TOOL_GPU,),
        paused=False,
        paused_reason=None,
        use_busy_gpus=False,
        why_not_removed="detection has started, so it cannot be removed. Cancel it instead.",
        added_at="2026-12-15T09:43:00Z",
        started_at="2026-12-15T09:43:14Z",
        steps=(step,),
    )


@contextlib.contextmanager
def a_run_on(
    monkeypatch, experiment_dir: pathlib.Path, gpu: int = TOOL_GPU
) -> Iterator[str]:
    """While this holds, the queue lists a detection run, ``run_014``, one recording of
    which is running on ``gpu``. Yields what
    :func:`~detail.api.queue.gpu_memory_text` says of it for a tool that ran out of
    memory on :data:`TOOL_GPU`.

    **No scheduler is started** (``queue_files.no_scheduler_answers``): the file is
    written as a scheduler that is running would have left it, and a command that
    opens an experiment would otherwise start one for the work the file lists, which
    would find the run's process gone and take the run off its GPU."""
    entry = queue_stand_in.run_entry(
        experiment_dir,
        ("recording_001", "recording_002"),
        run_id="run_014",
        module_id="detection",
    )
    entry = queue_files.listed(
        entry,
        state="running",
        status_text="detection · 0 of 2",
        waiting_for={"code": "gpu", "text": "waiting for a GPU"},
        pieces={
            "recording_001": {
                "state": "running",
                "gpus": [gpu],
                "stage_run_id": "det_04",
                "started_at": "2026-12-15T09:43:14Z",
            }
        },
    )
    queue_files.write_queue([entry])
    holder = api_queue.Queue.local().gpu_holder(TOOL_GPU)
    text = (
        NO_HOLDER_TEXT
        if holder is None
        else HOLDER_TEXT.format(name=holder.experiment_name)
    )
    with queue_files.no_scheduler_answers(monkeypatch):
        yield text


def assert_the_one_error_line(result, text: str, *, held: bool) -> None:
    """What each of the three commands that run a model in their own process prints
    when that model runs out of GPU memory: one ``Error:`` line, its last, with the
    text of :func:`a_run_on` and then the command that pauses the queue; exit status 1;
    and its ``bye`` still sent. ``result`` is the command's; ``held`` is whether the
    queue's run is on the tool's GPU."""
    wanted = HOLDER_TEXT.format(name=_NAME_IN(text)) if held else NO_HOLDER_TEXT
    assert text == wanted, text
    assert result.exit_code == 1, result.output
    # A command with a progress bar may have drawn it before the model ran out; what
    # the command says of the failure is its last line, and its only ``Error:`` line.
    lines = result.output.splitlines()
    assert lines[-1] == f"Error: {text} {PAUSE_SENTENCE}", result.output
    assert sum("Error:" in line for line in lines) == 1, result.output
    assert "Traceback" not in result.output, result.output
    me = os.getpid()
    said = queue_files.said_to_the_queue()
    assert said == [("hello", "command", me), ("bye", None, me)], said


def _NAME_IN(text: str) -> str:
    """The experiment's name in a :data:`HOLDER_TEXT`; ``""`` in a text without one."""
    before, found, after = text.partition(" in ")
    return after.split(". Pause", 1)[0] if found else ""
