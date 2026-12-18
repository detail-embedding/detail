"""Opening every page on an older experiment rewrites no result: the GUI half of the
rewrite test (``DESIGN_PLAN.md`` section 28).

``tests/storage/test_old_results_unchanged.py`` holds the class and the API half. A page
is a read path of its own: it reconciles on open, loads through its own workers and may
save what it restored. So for every stored set, the experiment is opened in the real
window, offscreen, and every recording, run, analysis run, comparison, dataset, model and
export page is opened through the window's own entry points; then every file in every run
folder is compared with what it was. ``tests/stored_samples/may_write.py`` is the list of
what may differ.

Nothing is clicked or edited, and no run is started.
"""

from __future__ import annotations

import pytest

from tests.gui.conftest import drain_busy_calls
from tests.gui.conftest import drain_thread_pool
from tests.stored_samples import may_write
from tests.stored_samples import place
from tests.stored_samples import reading

SETS = place.set_names()


def _settle(qapp) -> None:
    drain_busy_calls(qapp, timeout_ms=30_000)
    drain_thread_pool(qapp, timeout_ms=30_000)


@pytest.mark.parametrize("set_name", SETS)
def test_opening_every_page_rewrites_no_result(set_name, tmp_path, qapp):
    from detail.gui.app import MainWindow

    root = place.place_set(set_name, tmp_path / "set")
    before = may_write.snapshot(root)
    opened = 0
    with reading.machine_at(root):
        experiment = reading.open_experiment(root)
        window = MainWindow()
        window._open_experiment(experiment)
        _settle(qapp)
        pages = (
            [(window._open_recording, rid) for rid in experiment.recording_ids]
            + [(window._open_run, r["id"]) for r in experiment.processing_runs]
            + [(window._open_analysis_run, ref.id) for ref in experiment.analysis_runs]
            + [(window._open_comparison, c.id) for c in experiment.comparisons]
            + [(window._open_dataset, ref.id) for ref in experiment.datasets]
            + [(window._open_model, ref.id) for ref in experiment.models]
            + [(window._open_export_run, ref.id) for ref in experiment.export_runs]
        )
        for open_page, item_id in pages:
            open_page(item_id)
            _settle(qapp)
            opened += 1
        window.close()
        _settle(qapp)

    assert opened > 30, opened
    found = may_write.rewrites(before, may_write.snapshot(root), root)
    assert found == [], "opening pages changed result files:\n" + "\n".join(found)
