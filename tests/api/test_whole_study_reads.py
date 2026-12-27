"""A page over a large study reads each whole-study file once, and only the ones it needs.

**The class: a question asked per recording, per label or per thread, each answered by a read the
size of the study.** Every call is obviously cheap in a test's experiment of one recording, and
nothing fails: the page is only slow. INTERPRET over 509 one-hour recordings took 6 to 7 minutes
to open. It read

- every recording's timestamp map (108,000 rows) to weigh preview builds nobody needed, since
  every preview existed (``previews.recording_tasks``);
- the run's artifact (a row per bout, about 10 s) three times per label, for a one-by-one audit
  the run never had (``AuthoredRun.audit_precision``), and again for each figure of an audited one;
- the fit, once per thread that asked before the first load finished;
- the shown cluster's clips, listed again for each line the **Export** menu says
  (``MontageExport.sync``), on the UI thread.

What is counted here is **reads**, not seconds: a clock would pass on a small fixture and flake on
a busy machine. The export menu's own count is in ``tests/gui/test_montage_export.py``.
"""

import threading
import time

import numpy as np
import pytest

from detail.api import previews
from detail.storage import behavior_audit
from detail.storage import behavior_output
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
