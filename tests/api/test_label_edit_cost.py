"""A label edit over a large study costs what the edit changes, not a question per instance.

**The class: a study-sized read or sort repeated inside an edit** — once per instance, or once
per edit that waits. One label over several hundred one-hour recordings and two million instances
took one to two minutes, and the page writes labels one after another, so naming twelve clusters
took about a quarter of an hour to save. It

- sorted the run's labels again for every instance (``authored_run.source_labels``);
- read every recording's timeline again for every edit, though no edit changes one;
- wrote every instance's position again after a rename, which moves none;
- rebuilt the output once for each label in the queue, when only the last was ever read
  (``AuthoredRun.one_projection``; its rules are in ``test_authored_run_concurrency.py``, and the
  queue's in ``tests/gui/test_run_writes.py``).

Counts, not seconds: each is invisible on a fixture's two recordings. What the edit writes is
compared with a full rebuild of the same labels, byte for byte.
"""

import pytest

from detail.api import run_preview
from detail.pipeline import behavior_artifact
from detail.pipeline import temporal_clustering as pipeline
from detail.storage import behavior_output
from detail.storage import run_labels

FILES = ("instances.csv", "instance_features.csv", "coverage.csv")


def _branches(run) -> list[int]:
    view = run.node_view()
    return [int(node) for node in view.children(view.root)]


def _written(run) -> dict[str, bytes]:
    return {name: (run._run_dir() / name).read_bytes() for name in FILES}


def _counted(monkeypatch, owner, name) -> list:
    """The calls of ``owner.name`` from here on, each as its positional arguments."""
    calls: list = []
    real = getattr(owner, name)

    def counted(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, name, counted)
    return calls


@pytest.mark.parametrize("fixture", ["fitted_codebook", "fitted_temporal"])
def test_an_edit_writes_what_a_full_rebuild_writes(request, fixture):
    experiment, run_id = request.getfixturevalue(fixture)
    run = experiment.authored_run(run_id)
    first, second = _branches(run)[:2]
    for names in ({first: "one"}, {first: "two"}, {second: "three"}, {first: ""}):
        run.name_nodes(names)
        edited = _written(run)
        labels = {row.label for row in run.artifact().instances if row.label}
        assert labels == {n for n in run.state().node_names.values()}
        fresh = experiment.authored_run(run_id)  # keeps nothing from the edits
        fresh.reproject()
        assert _written(run) == edited


def test_an_edit_orders_the_labels_once_not_once_per_instance(
    fitted_codebook, monkeypatch
):
    experiment, run_id = fitted_codebook
    run = experiment.authored_run(run_id)
    branch = _branches(run)[0]
    ordered = _counted(monkeypatch, run_labels, "order")
    run.name_nodes({branch: "climbing"})
    instances = len(run.artifact().instances)
    assert instances > 4, "fewer could not be told from asking once"
    assert 0 < len(ordered) <= 3


def test_a_run_reads_each_timeline_once_however_many_edits(
    fitted_codebook, monkeypatch
):
    experiment, run_id = fitted_codebook
    run = experiment.authored_run(run_id)
    recordings = run.state().source_recording_ids
    branch = _branches(run)[0]
    read = _counted(monkeypatch, run_preview, "load_track_timeline")
    for name in ("one", "two", "three"):
        run.name_nodes({branch: name})
    assert len(read) == len(recordings)

    # A study too large to keep is read for each edit, and gives the same output.
    kept = _written(run)
    monkeypatch.setattr(pipeline, "_free_memory_bytes", lambda: 0)
    small = experiment.authored_run(run_id)
    read.clear()
    small.name_nodes({branch: "four"})
    small.name_nodes({branch: "three"})
    assert len(read) == 2 * len(recordings) and not small._timelines
    assert _written(run) == kept


def test_a_rename_leaves_every_position_alone(fitted_codebook, monkeypatch):
    experiment, run_id = fitted_codebook
    run = experiment.authored_run(run_id)
    branch = _branches(run)[0]
    run.name_nodes({branch: "one"})
    written = _counted(monkeypatch, behavior_output, "write_instance_features")
    run.name_nodes({branch: "two"})
    assert not written
    # The negative case: a label that changes instances does write them.
    run.name_nodes({branch: ""})
    assert len(written) == 1


def test_an_instances_frame_is_its_nearest_rows():
    """One look-up for all of a unit's times, for times on, between, before and after its rows."""
    frames = behavior_artifact.UnitFrames([10, 20, 40, 41], [3, 4, 9, 10])
    times = [0, 10, 14, 15, 16, 20, 29, 30, 31, 40, 41, 99]
    want = [3, 3, 3, 4, 4, 4, 4, 9, 9, 9, 10, 10]
    assert frames.frames_at(times).tolist() == want
    assert [frames.frame_at(t) for t in times] == want
