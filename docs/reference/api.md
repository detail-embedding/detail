# Python API

The Python API is the boundary the GUI and CLI drive. This reference is generated from the
docstrings.

## Experiment and recording

::: detail.api.experiment.Experiment

::: detail.api.recording.Recording

## Run handles and the queue

Every method that starts a run adds it to this computer's queue and returns a handle at once.
The run starts when a GPU is free. Every handle has `waiting`: why the run waits, as the queue
says it, and `None` once the run has started. `wait()` waits through the queue.

A run of one recording (`Recording.run_detection`, `run_tracking`, `run_embedding` and their
siblings) returns a `RecordingRun`. Its `id` is `None` until the queue has started the
recording, so call `wait()` before you read it, or name the run by `processing_run_id`
meanwhile.

```python
det = recording.run_detection(...)          # queued; returns at once
print(det.processing_run_id, det.waiting)   # run_014, "waiting for a GPU"
det.wait()                                  # until it has run
track = recording.run_tracking(det.id, ...).wait()
```

::: detail.api.recording.RecordingRun

## Analysis runs

An analysis run is experiment-level, over a selection of recordings. `AnalysisRun` is the base
every module's run handle shares; `AuthoredRun` adds the editable state that a run you keep
working on needs.

::: detail.api.experiment.AnalysisRun

::: detail.api.authored_run.AuthoredRun

::: detail.api.query.QueryRun

::: detail.api.temporal_clustering.TemporalClusteringRun

## Results

::: detail.api.measures.Measures

::: detail.api.comparison.Comparison

## The queue

`Queue.local()` is this computer's queue, for your account: what waits and what runs, across
your experiments. Every method reads the queue's file. A change (pause, resume, move, remove,
cancel, Start anyway, the setting) is a request the queue's background process answers, so
each can raise `QueueRefusedError`, with the reason, or `QueueNotAnsweringError`. The same
actions from a terminal are [`detail queue`](../cli.md#queue).

```python
from detail.api import Queue

queue = Queue.local()
print(queue.state().headline)               # "Queue: running. 1 running, 4 waiting."
entries = queue.state().entries
for entry in entries:
    print(entry.position, entry.label, entry.run_id, entry.status_text)
if entries:
    queue.move(entries[-1].id, to=1)        # the last run goes next
```

::: detail.api.queue.Queue

::: detail.api.queue.QueueState

::: detail.api.queue.QueueEntry

::: detail.api.queue.QueueStep

::: detail.api.queue.QueuePiece

::: detail.core.errors.QueueError

::: detail.core.errors.QueueRefusedError

::: detail.core.errors.QueueNotAnsweringError

Two questions go with two of the changes, each made in one place so that every surface asks
the same words: `start_anyway_question` (with `start_anyway_figures` for its numbers) before
`Queue.start_anyway`, and `remove_question` before `Queue.remove`.

::: detail.api.queue.start_anyway_question

::: detail.api.queue.start_anyway_figures

::: detail.api.queue.remove_question

A prompt test, a keypoint test and a tool run are not queued: they run at once, in your own
process, beside queued runs. When their model runs out of memory on an NVIDIA GPU,
`Recording.run_prompt_test`, `Experiment.test_keypoints` and `detail.api.tools.run_tool` raise
`GpuMemoryError`, which carries the GPU's number as `nvidia-smi` shows it; PyTorch's own error
is its cause. `Queue.gpu_holder` says which queued run is on that GPU, and `gpu_memory_text` is
the sentence the app and the command line say of it.

```python
from detail.api.queue import Queue, gpu_memory_text
from detail.core.errors import GpuMemoryError

try:
    results = recording.run_prompt_test("sam3", prompts, n_sample_frames=6)
except GpuMemoryError as error:
    holder = Queue.local().gpu_holder(error.gpu_index)   # the queued run on that GPU, or None
    print(gpu_memory_text(error.gpu_index, holder))
```

::: detail.core.errors.GpuMemoryError

::: detail.api.queue.gpu_memory_text

## Machine-global catalogs

These take no experiment: the model catalog is per machine, and a tool run is saved outside any
experiment.

::: detail.api.models
    options:
      members:
        - list_models
        - model_readiness
        - is_installed
        - install_model
        - import_model
        - remove_imported_model

::: detail.api.tools
    options:
      members:
        - list_tools
        - run_tool
        - list_tool_runs
        - read_tool_run
        - delete_tool_run
