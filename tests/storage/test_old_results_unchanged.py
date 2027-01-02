"""Using Detail on an older experiment rewrites no result (``DESIGN_PLAN.md`` section 28).

The class this guards: **a read path that writes**. A loader that "tidies" a record on the
way in, a reconcile that re-saves a record it only looked at, an export that stamps the
run it exported: each changes a result a user made with an older Detail, and nothing
fails, because the new bytes read fine. The rule is that a run's files change only when
the user edits; ``tests/stored_samples/may_write.py`` is the whole list of what the app
may write into a run folder otherwise.

For every stored set: place it, record every file in every run folder, use the app
without editing anything (open, every reconcile, every listing and loader, a note on one
run, every export that applies, previews, three CLI commands), and compare. Each changed,
added or removed file must match an entry of the list. The GUI half is
``tests/gui/test_old_results_unchanged_gui.py``.

The cases over a small folder show the comparison itself can fail, one per kind of entry.
No test here builds samples or starts an executor run: the exports run in process.

**The exports are done in shares.** They are the long step: 84 of them for a set, a
minute of the 72 seconds one set took alone, and one test did them all. In a full run,
beside 31 other workers, that test took 111 of the 120 seconds a test is given, and any
change that added parallel work pushed it over (it failed in 10 of 313 runs on one
computer, and in every run once the job queue's tests had landed). Each set is now used
in ``EXPORT_SHARES`` tests, each doing everything else and its share of the exports, with
the same comparison. Together the shares are every export, once.
"""

from __future__ import annotations

import json

import pytest

from tests.stored_samples import may_write
from tests.stored_samples import place
from tests.stored_samples import reading

SETS = place.set_names()

#: How many tests share one set's exports. Three keeps each near 25 seconds alone.
EXPORT_SHARES = 3


@pytest.mark.parametrize("share", range(EXPORT_SHARES))
@pytest.mark.parametrize("set_name", SETS)
def test_using_the_app_rewrites_no_result(set_name, share, tmp_path):
    root = place.place_set(set_name, tmp_path / "set")
    before = may_write.snapshot(root)
    assert before, "the set holds no run folder"

    with reading.machine_at(root):
        done = reading.use_without_editing(
            root, tmp_path / "exports", share=(share, EXPORT_SHARES)
        )

    assert done["exports"]["refused"] == {}, "an export refused a stored sample"
    # More than 20 for a set, as before the exports were shared out.
    assert len(done["exports"]["exported"]) > 20 // EXPORT_SHARES, done["exports"]
    found = may_write.rewrites(before, may_write.snapshot(root), root)
    assert found == [], "using the app changed result files:\n" + "\n".join(found)


def test_the_shares_are_every_export_once():
    """A share that skipped an export, or two that did the same one, would leave an
    export unused with every test green."""
    for count in (0, 1, 2, 83, 84, 85):
        taken = [
            [i for i in range(count) if reading.in_share(i, (k, EXPORT_SHARES))]
            for k in range(EXPORT_SHARES)
        ]
        assert sorted(i for part in taken for i in part) == list(range(count))
        sizes = [len(part) for part in taken]
        assert max(sizes) - min(sizes) <= 1, sizes
    assert [i for i in range(5) if reading.in_share(i, None)] == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError, match="share 3 of 3"):
        reading.in_share(0, (3, EXPORT_SHARES))


@pytest.mark.parametrize("set_name", SETS)
def test_a_planted_rewrite_is_found(set_name, tmp_path):
    root = place.place_set(set_name, tmp_path / "set")
    before = may_write.snapshot(root)
    record = sorted(
        (root / reading.EXPERIMENT / "comparisons").glob("*/comparison.yaml")
    )[0]
    record.write_bytes(record.read_bytes() + b"tidied: true\n")
    relative = record.relative_to(root).as_posix()
    assert may_write.rewrites(before, may_write.snapshot(root), root) == [
        f"{relative}: changed, and nothing allows it"
    ]


def _run(tmp_path, **files):
    """A small run folder: ``analysis.yaml`` plus the files given, by name."""
    run = tmp_path / "analysis" / "an_01"
    run.mkdir(parents=True)
    (run / "analysis.yaml").write_text(
        "schema_version: 1\nid: an_01\nstatus: running\nparams:\n  k: 3\n",
        encoding="utf-8",
    )
    for name, text in files.items():
        path = run / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return run


def _changes(tmp_path, run, change) -> list[str]:
    before = may_write.snapshot(tmp_path)
    change(run)
    return may_write.rewrites(before, may_write.snapshot(tmp_path), tmp_path)


def test_a_status_may_change_and_a_setting_may_not(tmp_path):
    run = _run(tmp_path)
    record = run / "analysis.yaml"

    def adopt(run):
        record.write_text(
            "schema_version: 1\nid: an_01\nstatus: failed\nerror: gone\nparams:\n  k: 3\n",
            encoding="utf-8",
        )

    assert _changes(tmp_path, run, adopt) == []

    def tidy(run):
        record.write_text(
            "schema_version: 1\nid: an_01\nstatus: failed\nparams:\n  k: 4\n",
            encoding="utf-8",
        )

    assert _changes(tmp_path, run, tidy) == [
        "analysis/an_01/analysis.yaml: changed outside status, error "
        "(allowed: keys, status adopted by a reconcile)"
    ]


def test_a_nested_status_may_change_and_its_neighbour_may_not(tmp_path):
    run = tmp_path / "runs" / "run_001"
    run.mkdir(parents=True)
    record = run / "run.yaml"

    def write(status, output):
        record.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "status": "running",
                    "per_recording": {"r0": {"status": status, "run_id": output}},
                }
            ),
            encoding="utf-8",
        )

    write("running", "det_01")
    assert _changes(tmp_path, run, lambda run: write("failed", "det_01")) == []

    def adopt_one_never_started(run):
        record.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "status": "failed",
                    "per_recording": {
                        "r0": {"status": "failed", "run_id": "det_01"},
                        "r1": {"status": "failed", "error": "never started"},
                    },
                }
            ),
            encoding="utf-8",
        )

    assert _changes(tmp_path, run, adopt_one_never_started) == []
    write("failed", "det_01")
    (found,) = _changes(tmp_path, run, lambda run: write("failed", "det_02"))
    assert found.startswith("runs/run_001/run.yaml: changed outside status")


def test_a_log_of_decisions_may_grow_and_may_not_change(tmp_path):
    run = _run(tmp_path, **{"clip_review.csv": "clip,answer\na,yes\n"})
    log = run / "clip_review.csv"
    grow = lambda run: log.write_text("clip,answer\na,yes\nb,no\n", encoding="utf-8")
    assert _changes(tmp_path, run, grow) == []
    edit = lambda run: log.write_text("clip,answer\na,no\nb,no\n", encoding="utf-8")
    assert _changes(tmp_path, run, edit) == [
        "analysis/an_01/clip_review.csv: earlier rows changed "
        "(allowed: append, human decisions)"
    ]


def test_a_snapshot_may_be_added_and_never_changed(tmp_path):
    run = _run(tmp_path, **{"snapshots/snap_01/instances.csv": "a\n1\n"})
    pinned = run / "snapshots" / "snap_01" / "instances.csv"

    def pin(run):
        (run / "snapshots" / "snap_02").mkdir()
        (run / "snapshots" / "snap_02" / "instances.csv").write_text(
            "a\n2\n", encoding="utf-8"
        )

    assert _changes(tmp_path, run, pin) == []
    (found,) = _changes(
        tmp_path, run, lambda run: pinned.write_text("a\n9\n", encoding="utf-8")
    )
    assert "an existing pinned file changed" in found


def test_a_result_file_may_not_change_be_added_or_removed(tmp_path):
    run = _run(tmp_path, **{"instances.csv": "a\n1\n"})
    result = run / "instances.csv"
    changed = _changes(
        tmp_path, run, lambda run: result.write_text("a\n2\n", encoding="utf-8")
    )
    assert changed == ["analysis/an_01/instances.csv: changed, and nothing allows it"]
    added = _changes(
        tmp_path,
        run,
        lambda run: (run / "extra.csv").write_text("a\n", encoding="utf-8"),
    )
    assert added == ["analysis/an_01/extra.csv: added, and nothing allows it"]
    removed = _changes(tmp_path, run, lambda run: result.unlink())
    assert removed == ["analysis/an_01/instances.csv: removed, and nothing allows it"]


def test_caches_logs_and_the_note_may_change(tmp_path):
    run = _run(tmp_path, **{"node_cache.zarr/c/0": "x", "notes.md": "old\n"})

    def use(run):
        (run / "node_cache.zarr" / "c" / "0").write_text("y", encoding="utf-8")
        (run / "frames").mkdir()
        (run / "frames" / "view.zarr").write_text("z", encoding="utf-8")
        (run / "notes.md").write_text("new\n", encoding="utf-8")
        (run / "worker.log").write_text("line\n", encoding="utf-8")
        (run / "analysis.yaml.lock").write_text("", encoding="utf-8")

    assert _changes(tmp_path, run, use) == []
