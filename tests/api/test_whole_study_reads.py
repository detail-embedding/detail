"""A page over a large study reads each whole-study file once, and only the ones it needs.

**The class: a question asked per recording, per label or per thread, each answered by a read the
size of the study.** Every call is obviously cheap in a test's experiment of one recording, and
nothing fails: the page is only slow. INTERPRET over 509 one-hour recordings took 6 to 7 minutes
to open. It read

- every recording's timestamp map (108,000 rows) to weigh preview builds nobody needed, since
  every preview existed (``previews.recording_tasks``);
- the run's artifact (a row per bout, about 10 s) three times per label, for a one-by-one audit
  the run never had (``AuthoredRun.audit_precision``), and again for each figure of an audited one;
- the fit, once per thread that asked before the first load finished, and the node cache the
  same way: INTERPRET and AUDIT each read it whole (``NodeCacheMixin.node_view``);
- the shown cluster's clips, listed again for each line the **Export** menu says
  (``MontageExport.sync``), on the UI thread.

A query run's REVIEW had the same shape per recording: each recording's figure read the artifact
twice, to learn which way its scores sort (``QueryReview._kept``), so 509 recordings were 1,019
reads for one behavior's rows. The direction is asked once and handed down. The command
``analysis audit`` asked per label what the Labels page asked per label.

``AuthoredRun.artifact_held`` is the one way to ask several questions of one read, and every
audit reader takes its artifact from it (``_held_artifact``): a reader that calls ``artifact()``
itself reads again inside a block that was meant to read once. A snapshot view never shares its
run's block: it answers from its own frozen artifact.

With those fixed it still took about two minutes from a cold disk, reading

- the machine's index of every video it has seen, again for each video, and every folder above
  each video to resolve its links (``storage.previews.key_for_video``);
- every row of every recording's timestamp map, for its first and last time
  (``recording.session_span_ns``, ``AuthoredRun._video_ns``);
- the fit's columns of a row per frame, gigabytes, for the tree beside them
  (``cluster_methods/_stored_columns.py``);
- every recording's record, once per recording, in the preview queue behind the page
  (``Experiment.build_previews``).

What is counted here is **reads**, not seconds: a clock would pass on a small fixture and flake on
a busy machine. The export menu's own count is in ``tests/gui/test_montage_export.py``, the
query review's in ``tests/api/test_query_review.py``, and the two pages' in
``tests/gui/test_label_check.py`` and ``tests/gui/test_query_review.py``.
"""

import threading
import time

import numpy as np
import pytest

from detail.api import previews
from detail.storage import behavior_audit
from detail.storage import behavior_output
from detail.storage import node_cache as node_cache_store
from detail.storage import previews as preview_store
from detail.storage import recording as recording_store

from tests.api.test_cluster_audit import _nested_artifact


class _Counted:
    """A callable that counts its calls and passes them on."""

    def __init__(self, function):
        self.function = function
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self.function(*args, **kwargs)


@pytest.fixture
def artifact_reads(monkeypatch):
    counted = _Counted(behavior_output.read_behavior_output)
    monkeypatch.setattr(behavior_output, "read_behavior_output", counted)
    return counted


def _audited(run) -> None:
    """One judgment on record, so the run has an audit to report."""
    row = next(r for r in run.artifact().instances if r.label == "grooming")
    behavior_audit.append_audit(run._run_dir(), row.instance_id, human_label=True)


# --- the timestamp map -----------------------------------------------------------------------


def test_a_recording_with_its_previews_built_reads_no_timestamp_map(
    processed_recording, write_vfr_video, monkeypatch
):
    from tests.api.test_previews import _tracked_recording

    _built, recording, _ = _tracked_recording(processed_recording, write_vfr_video)
    maps = _Counted(recording_store.load_active_timestamps_cached)
    monkeypatch.setattr(recording_store, "load_active_timestamps_cached", maps)

    # The negative case: a build to do is still weighed by its frames.
    tasks = recording.missing_previews()
    assert [t.kind for t in tasks] == [previews.PROXY, previews.MASKS]
    assert tasks[0].work == 60.0
    assert tasks[1].work == 60.0 * previews.MASK_WORK_SHARE
    assert maps.calls == 1

    recording.build_preview()
    maps.calls = 0
    assert recording.missing_previews() == []
    assert maps.calls == 0


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("0,0\n1,33333333\n", [0, 33333333]),
        (
            "0,0\r\n1,9007199254740993\r\n",
            [0, 9007199254740993],
        ),  # past a float's reach
        ("0,5\n", [5]),
        ("", []),
    ],
)
def test_a_timestamp_map_reads_exactly(tmp_path, body, expected):
    path = tmp_path / "part_001.csv"
    path.write_bytes(("\ufeffframe_idx,t_ns\n" + body).encode("utf-8"))
    values = recording_store.TimestampMap.from_csv(path).values
    assert values.dtype == np.int64
    assert values.tolist() == expected


@pytest.mark.parametrize("body", ["0,0\n2,5\n", "0,0.5\n", "0,abc\n", "0\n"])
def test_a_malformed_timestamp_map_is_refused(tmp_path, body):
    path = tmp_path / "part_001.csv"
    path.write_text("frame_idx,t_ns\n" + body, encoding="utf-8")
    with pytest.raises(ValueError):
        recording_store.TimestampMap.from_csv(path)


@pytest.mark.parametrize(
    "body",
    [
        "0,0\n1,33333333\n",
        "0,0\r\n1,9007199254740993\r\n",
        "0,5",
        '"0","7"\n"1","9"\n\n',
        "\n0,3\n1,4\n",
        "".join(f"{i},{i * 33_333_333}\n" for i in range(5_000)),
    ],
)
def test_the_ends_of_a_map_are_its_first_and_last_row(tmp_path, body):
    path = tmp_path / "part_001.csv"
    path.write_bytes(("\ufeffframe_idx,t_ns\n" + body).encode("utf-8"))
    values = recording_store.TimestampMap.from_csv(path).values
    ends = recording_store.TimestampMap.ends_of_csv(path)
    assert ends == (values[0], values[-1], len(values))


def test_the_ends_of_a_long_map_are_a_short_read(tmp_path, monkeypatch):
    path = tmp_path / "part_001.csv"
    rows = "".join(f"{i},{i * 33_333_333}\n" for i in range(108_000))
    path.write_text("frame_idx,t_ns\n" + rows, encoding="utf-8")
    taken = []

    class Counted:
        def __init__(self, file):
            self._file = file

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._file.close()

        def __getattr__(self, name):
            real = getattr(self._file, name)
            if not name.startswith("read"):
                return real

            def read(*args):
                out = real(*args)
                taken.append(len(out))
                return out

            return read

    monkeypatch.setattr(
        recording_store,
        "open",
        lambda path, _mode: Counted(open(path, "rb")),
        raising=False,
    )
    ends = recording_store.TimestampMap.ends_of_csv(path)
    assert ends == (0, 107_999 * 33_333_333, 108_000)
    assert 0 < sum(taken) < 10_000 < path.stat().st_size


@pytest.mark.parametrize("body", ["", "\n\n"])
def test_a_map_with_no_rows_has_no_ends(tmp_path, body):
    path = tmp_path / "part_001.csv"
    path.write_text("frame_idx,t_ns\n" + body, encoding="utf-8")
    assert recording_store.TimestampMap.ends_of_csv(path) is None


@pytest.mark.parametrize("body", ["1,0\n2,5\n", "0,0.5\n", "0,abc\n", "0\n"])
def test_the_ends_of_a_malformed_map_are_refused(tmp_path, body):
    path = tmp_path / "part_001.csv"
    path.write_text("frame_idx,t_ns\n" + body, encoding="utf-8")
    with pytest.raises(ValueError):
        recording_store.TimestampMap.ends_of_csv(path)


def test_a_recordings_length_is_read_without_its_rows(fitted_temporal, monkeypatch):
    from detail.storage import experiment as experiment_store
    from detail.storage import video as video_store

    experiment, run_id = fitted_temporal
    run = experiment.temporal_clustering_run(run_id)
    recording_id = experiment.recording_ids[0]
    folder = experiment_store.recording_path(experiment.dir, recording_id)
    data = recording_store.read_recording(folder)
    if not (data.get("video") or {}).get("files"):
        stamps = folder / "video" / "part_001.csv"
        stamps.parent.mkdir(parents=True, exist_ok=True)
        rows = "".join(f"{i},{i * 40_000_000}\n" for i in range(50))
        stamps.write_text("frame_idx,t_ns\n" + rows, encoding="utf-8")
        part = {
            "index": 0,
            "timestamps": {"generated": "video/part_001.csv", "active": "generated"},
        }
        recording_store.update_recording(
            folder, lambda held: held.update(video={"files": [part]})
        )
        data = recording_store.read_recording(folder)
    values = recording_store.load_active_timestamps(folder, data, 0).values

    def refuse(*_args, **_kwargs):
        raise AssertionError("read every row of a map for its length")

    monkeypatch.setattr(recording_store.TimestampMap, "from_csv", refuse)
    span = recording_store.session_span_ns(folder)
    assert span == (values[0], values[-1])
    length = int(values[0]) + video_store.part_duration_ns(values, 0.0)
    assert run._video_ns(recording_id) == length


# --- the preview cache's index ---------------------------------------------------------------


def test_videos_this_machine_knows_are_looked_up_in_one_read_of_the_index(
    tmp_path, monkeypatch
):
    videos = []
    for i in range(6):
        videos.append(tmp_path / f"day_{i}" / "clip.mp4")
        videos[-1].parent.mkdir()
        videos[-1].write_bytes(bytes([i]) * 4096)
    keys = [preview_store.key_for_video(v) for v in videos]
    assert len(set(keys)) == len(videos)

    reads = _Counted(preview_store._read_index)
    monkeypatch.setattr(preview_store, "_read_index", reads)

    def refuse(*_args, **_kwargs):
        raise AssertionError("read or resolved a video the index knows")

    monkeypatch.setattr(preview_store.integrity, "file_fingerprint", refuse)
    with monkeypatch.context() as unresolved:
        unresolved.setattr(type(tmp_path), "resolve", refuse)
        assert [preview_store.key_for_video(v) for v in videos] == keys
    assert reads.calls <= 1

    # The negative case: a video that changed is not answered from what was read before.
    monkeypatch.undo()
    videos[0].write_bytes(b"another recording" * 512)
    assert preview_store.key_for_video(videos[0], compute=False) is None
    assert preview_store.key_for_video(videos[0]) not in keys
    assert [preview_store.key_for_video(v) for v in videos[1:]] == keys[1:]


def test_building_nothing_reads_no_other_recordings_record(tmp_path, monkeypatch):
    from detail.api.experiment import Experiment

    experiment = Experiment.create("p", tmp_path)
    first = experiment.add_recording("first")
    experiment.add_recording("second")

    def refuse(_self):
        raise AssertionError("named every recording to build one's previews")

    monkeypatch.setattr(Experiment, "recording_names", refuse)
    assert experiment.build_previews([first.id]).built == 0


# --- the artifact ----------------------------------------------------------------------------


def test_a_run_never_audited_says_so_without_reading_its_artifact(
    fitted_temporal, artifact_reads
):
    experiment, run_id = fitted_temporal
    run = experiment.temporal_clustering_run(run_id)
    assert run.audit_precision(path="climb") is None
    assert artifact_reads.calls == 0


def test_a_run_with_no_artifact_still_says_so(fitted_temporal):
    experiment, run_id = fitted_temporal
    run = experiment.temporal_clustering_run(run_id)
    (run._run_dir() / behavior_output.MANIFEST_FILENAME).unlink()
    with pytest.raises(FileNotFoundError):
        run.audit_precision(path="climb")


def test_an_audited_figure_reads_the_artifact_once_and_a_held_page_once_in_all(
    fitted_temporal, artifact_reads
):
    experiment, run_id = fitted_temporal
    run = experiment.temporal_clustering_run(run_id)
    _nested_artifact(run)
    _audited(run)
    artifact_reads.calls = 0
    alone = run.audit_precision(path="grooming")
    assert alone["n_decisions"] == 1
    assert artifact_reads.calls == 1

    artifact_reads.calls = 0
    with run.artifact_held():
        labels = run.audit_labels()
        held = {path: run.audit_precision(path=path) for path in labels}
    assert len(labels) >= 3
    assert held["grooming"] == alone
    assert artifact_reads.calls == 1

    # Let go at the end of the block: the next question sees what was written since.
    assert run.audit_labels() == labels
    assert artifact_reads.calls == 2


def test_every_audit_reader_answers_from_the_held_read(fitted_temporal, artifact_reads):
    """A reader that calls ``artifact()`` itself reads again inside a block meant to read once:
    the per-cluster and per-recording figures did, and the per-recording one three times.
    """
    experiment, run_id = fitted_temporal
    run = experiment.temporal_clustering_run(run_id)
    _nested_artifact(run)
    _audited(run)
    artifact_reads.calls = 0
    alone = run.audit_precision_by_recording(path="grooming")
    assert [row["recording_id"] for row in alone] == ["recording_001"]
    assert artifact_reads.calls == 1

    artifact_reads.calls = 0
    with run.artifact_held():
        for path in run.audit_labels():
            run.audit_precision(path=path)
            run.audit_by_cluster(path=path)
            assert run.audit_precision_by_recording(path=path) is not None
    assert artifact_reads.calls == 1


def test_the_audit_command_reads_an_audited_runs_artifact_once(
    fitted_temporal, artifact_reads
):
    """The command asks per label what the Labels page asks per label."""
    from click.testing import CliRunner

    from detail.cli import main

    experiment, run_id = fitted_temporal
    run = experiment.temporal_clustering_run(run_id)
    _nested_artifact(run)
    _audited(run)
    artifact_reads.calls = 0
    result = CliRunner().invoke(
        main,
        [
            "analysis", "audit", "--experiment", str(experiment.dir), "--run", run_id,
            "--by-cluster", "--by-recording",
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    earlier = result.output.split("Earlier one-by-one audit:")[1]
    assert "grooming: " in earlier and "recording_001" in earlier, result.output
    assert artifact_reads.calls == 1


def test_a_snapshot_view_answers_from_its_own_artifact_inside_its_runs_block(
    fitted_temporal,
):
    """A view is built from its run's attributes. With the run's held read among them, a view
    asked inside the run's block answered from the run's artifact, not its own frozen one.
    """
    experiment, run_id = fitted_temporal
    run = experiment.temporal_clustering_run(run_id)
    with run.artifact_held():
        frozen = run.audit_labels()  # the run has held a read before the view is made
    view = run.view(run.pin(reason="export"))
    _nested_artifact(run)  # the live artifact moves on; the snapshot's does not
    live = run.audit_labels()
    assert live != frozen, "the fixture must make the two differ"
    with run.artifact_held():
        assert run.audit_labels() == live
        assert view.audit_labels() == frozen
    with view.artifact_held():
        assert view.audit_labels() == frozen
        assert run.audit_labels() == live


def test_a_held_read_is_this_threads_only(fitted_temporal, artifact_reads):
    experiment, run_id = fitted_temporal
    run = experiment.temporal_clustering_run(run_id)
    with run.artifact_held():
        run.audit_labels()
        other = threading.Thread(target=run.audit_labels)
        other.start()
        other.join()
    assert artifact_reads.calls == 2


# --- the fit ---------------------------------------------------------------------------------


def test_two_threads_that_want_the_fit_load_it_once(fitted_temporal, monkeypatch):
    experiment, run_id = fitted_temporal
    run = experiment.temporal_clustering_run(run_id)
    method = type(run._method())
    real, loads = method.load, []

    def slow_load(self, path):
        loads.append(path)
        time.sleep(0.2)  # long enough for the second thread to ask meanwhile
        return real(self, path)

    monkeypatch.setattr(method, "load", slow_load)
    fits = []
    threads = [
        threading.Thread(target=lambda: fits.append(run._load_fit())) for _ in range(3)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(loads) == 1
    assert len(fits) == 3 and all(fit is fits[0] for fit in fits)

    # A handle that has its fit does not wait while another handle of the run loads one.
    second = experiment.temporal_clustering_run(run_id)
    started, release = threading.Event(), threading.Event()

    def held_load(self, path):
        started.set()
        assert release.wait(20)
        return real(self, path)

    monkeypatch.setattr(method, "load", held_load)
    loading = threading.Thread(target=second._load_fit)
    loading.start()
    assert started.wait(20)
    asked = threading.Thread(target=run._load_fit)
    asked.start()
    asked.join(timeout=5)
    waited = asked.is_alive()
    release.set()
    loading.join()
    asked.join()
    assert not waited


# --- the node cache --------------------------------------------------------------------------


def test_two_threads_that_want_the_node_view_read_the_cache_once(
    fitted_temporal, monkeypatch
):
    """INTERPRET and AUDIT ask for the nodes from their own threads as the page opens."""
    experiment, run_id = fitted_temporal
    run = experiment.temporal_clustering_run(run_id)
    real, reads = node_cache_store.read_node_cache, []

    def slow_read(run_dir):
        reads.append(run_dir)
        time.sleep(0.2)  # long enough for the other threads to ask meanwhile
        return real(run_dir)

    monkeypatch.setattr(node_cache_store, "read_node_cache", slow_read)
    views = []
    threads = [
        threading.Thread(target=lambda: views.append(run.node_view())) for _ in range(3)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(reads) == 1
    assert len(views) == 3 and all(view is views[0] for view in views)


@pytest.mark.parametrize("fixture", ["fitted_codebook"])
def test_a_page_reads_the_tree_and_leaves_the_rows_in_the_file(
    request, fixture, monkeypatch
):
    """What the page shows of a fit needs none of its per-row columns; labelling does."""
    from detail.cluster_methods import _stored_columns

    experiment, run_id = request.getfixturevalue(fixture)
    run = experiment.temporal_clustering_run(run_id)
    columns = []
    real = _stored_columns.StoredColumns.read

    def counted(self, name):
        columns.append(name)
        return real(self, name)

    monkeypatch.setattr(_stored_columns.StoredColumns, "read", counted)
    view = run.node_view()
    run.subsample_note()
    assert view.tree.n_leaves > 1 and columns == []

    # The negative case, and each column is read once however often it is asked for.
    run.name_nodes({view.children(view.root)[0]: "climbing"})
    assert "fine_labels" in columns
    assert len(columns) == len(set(columns))
