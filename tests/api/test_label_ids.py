"""A clustering run's label ids are never reused, and a label made again starts unreviewed
(§3 *Ids are never reused*, §22).

**The class: a removed thing's references answer for the next thing that looks like it.** A
label is referred to in two ways, and each came back to life on its own:

- **by id.** ``run_labels.mint`` gave one past the highest id *still in use*, so removing the
  newest label freed its id while the clip edits (``from_label`` / ``to_label``) and the
  one-by-one audit's instance ids went on naming it. "sniffing", made after "rear" was cleared,
  was missing the clips taken out of "rear", held the clips moved into it, and reported a
  precision nobody had judged.
- **by name.** A clip-review answer counts under the label *path* it was given as, and what sets
  old answers aside is the label's ``membership_changed_at``, which goes when the label does. So
  "climb", reviewed at 69%, deleted and made again with its good cluster alone, read 100% and
  fully reviewed: the score was raised by choosing the clusters that scored.

**How it hid.** Each reference is left in place on purpose, because an undo brings the label back
under its own id and wants them. Nothing is wrong at the line that removes a label or the line that
makes one, and every test removed a label that was not the newest or never made another.

**The rule.** The run's state keeps the highest label number ever used
(``TemporalClusteringState.last_label_number``), which only goes up, through an undo too. A label
that comes to hold a path whose recorded answers are not its own is stamped as changed by the same
edit (``LabelOperations._takes_over_answers``); an undo restores the stamps it was given instead.
"""

import time

import pytest

from detail.api import authored_run as authored
from detail.storage import audit_figures
from detail.storage import behavior_audit
from detail.storage import run_labels
from detail.storage import temporal_runs

from tests.audit_seed import draw, judge


def _run(fitted_codebook):
    experiment, run_id = fitted_codebook
    run = experiment.temporal_clustering_run(run_id)
    view = run.node_view()
    climb, rear = view.children(view.root)
    return run, climb, rear


def _id(run, name: str) -> str | None:
    return run_labels.find(run.state().labels, name)


def _clips(run, name: str) -> int:
    (row,) = [r for r in run.review_by_cluster() if r["label"] == name]
    return row["size"]


def _next_second() -> None:
    time.sleep(1.1)  # the change stamps are whole seconds


def _side(change, index):
    return tuple({k: v[index] for k, v in part.items()} for part in change)


# -- by id ------------------------------------------------------------------------------


@pytest.mark.parametrize("how", ["cleared", "deleted", "merged", "restored away"])
def test_the_newest_labels_id_is_not_given_to_the_next_label(fitted_codebook, how):
    run, climb, rear = _run(fitted_codebook)
    run.name_nodes({climb: "climb"})
    before = run.label_maps()
    run.name_nodes({rear: "rear"})
    freed = _id(run, "rear")
    if how == "cleared":
        run.name_nodes({rear: ""})
    elif how == "deleted":
        run.delete_label(freed)
    elif how == "merged":
        run.merge_labels(freed, _id(run, "climb"))
    else:
        run.restore_labels(*_side(authored.label_change(before, run.label_maps()), 0))
    assert freed not in run.state().labels

    made = run.create_label("sniffing")

    assert made != freed


def test_a_new_label_takes_no_clip_edit_made_under_a_removed_one(fitted_codebook):
    """Clips taken out of "rear", and clips moved into it, are not "sniffing"'s."""
    run, climb, rear = _run(fitted_codebook)
    view = run.node_view()
    run.name_nodes({climb: "climb", rear: "rear"})
    run.take_out_clips(view.clips(rear).rows()[:3], "rear")
    run.take_out_clips(view.clips(climb).rows()[:2], "climb", "rear")
    run.name_nodes({rear: ""})

    run.name_nodes({rear: "sniffing"})

    sniffing = _id(run, "sniffing")
    edits = run.state().clip_edits
    assert len(edits) == 5, "the edits are kept, for an undo"
    assert not [e for e in edits if sniffing in (e["from_label"], e.get("to_label"))]
    run.finish_review(rear)
    assert run.review_precision("sniffing")["precision"] == 1.0


def test_an_undo_still_brings_a_label_back_under_its_own_id(fitted_codebook):
    """The mark goes up, and a restore by id goes past it: undo, another label, redo."""
    run, climb, rear = _run(fitted_codebook)
    run.name_nodes({climb: "climb"})
    before = run.label_maps()
    run.name_nodes({rear: "rear"})
    change = authored.label_change(before, run.label_maps())
    rear_id = _id(run, "rear")
    run.restore_labels(*_side(change, 0))
    mark = run.state().last_label_number
    run.restore_labels(*_side(change, 1))
    assert _id(run, "rear") == rear_id
    assert run.state().last_label_number == mark, "an undo and a redo use up no id"


def test_verdicts_on_a_removed_label_do_not_join_the_next_one(fitted_codebook):
    """The one-by-one audit's verdicts join by instance id, which holds the label's id."""
    run, climb, rear = _run(fitted_codebook)
    run.name_nodes({climb: "climb", rear: "rear"})
    for row in draw(run, path="rear", budget=4):
        judge(run, row.instance_id, True)
    judged = {d.instance_id for d in behavior_audit.latest_decisions(run._run_dir())}
    run.name_nodes({rear: ""})
    run.name_nodes({rear: "sniffing"})
    assert judged, "the fixture judged nothing"
    assert run._audit_pool(_id(run, "sniffing")), "sniffing has no instances"
    assert run.audit_precision(path="sniffing")["n"] == 0


# -- a state written before the mark ------------------------------------------------------


def _older_state(**changes) -> dict:
    data = temporal_runs.TemporalClusteringState(
        embed_run_id="emb_01", track_id=0, method="codebook_viterbi"
    ).to_dict()
    del data["last_label_number"]
    return {**data, **changes}


def test_an_older_state_starts_past_every_id_it_still_names():
    """An id freed before the mark existed, and still named by a clip edit, is not handed out."""
    edit = {"recording_id": "recording_001", "subject": 0, "t_ns": 0, "end_t_ns": 1}
    edit |= {"from_label": "L7", "to_label": "L9", "at": "2026-12-01T00:00:00Z"}
    state = temporal_runs.TemporalClusteringState.from_dict(
        _older_state(labels={"L2": "climb"}, clip_edits=[edit])
    )
    assert run_labels.mint(state) == "L10"
    assert run_labels.mint(state) == "L11", "spent when minted, not when written"


def test_a_state_an_older_detail_went_on_editing_counts_the_ids_it_made():
    """An older Detail keeps the mark without raising it, so the labels are read beside it."""
    state = temporal_runs.TemporalClusteringState.from_dict(
        {**_older_state(labels={"L5": "climb"}), "last_label_number": 3}
    )
    assert run_labels.mint(state) == "L6"


def test_the_highest_label_removed_after_an_older_detail_made_it_stays_spent():
    """Counted when the state is read: by the time it is written the label is gone."""
    state = temporal_runs.TemporalClusteringState.from_dict(
        {**_older_state(labels={"L5": "climb"}), "last_label_number": 3}
    )
    del state.labels["L5"]
    again = temporal_runs.TemporalClusteringState.from_dict(state.to_dict())
    assert run_labels.mint(again) == "L6"


# -- by name ------------------------------------------------------------------------------


def _reviewed_climb(run):
    """ "climb" over two clusters, both reviewed, the second with half its clips wrong."""
    view = run.node_view()
    good, bad = view.children(view.children(view.root)[0])
    run.name_nodes({good: "climb", bad: "climb"})
    clips = {c["node"]: c["clips"] for c in run._review_clusters("climb")}
    run.take_out_clips(clips[bad][: max(1, len(clips[bad]) // 2)], "climb")
    run.finish_review(good)
    run.finish_review(bad)
    figure = run.review_precision("climb")
    assert audit_figures.complete(figure) and figure["precision"] < 1.0
    _next_second()
    return good, bad, figure["precision"]


@pytest.mark.parametrize("how", ["by name", "by id", "by renaming another label"])
def test_a_label_made_again_under_an_old_name_starts_unreviewed(fitted_codebook, how):
    run, _climb, _rear = _run(fitted_codebook)
    good, _bad, _precision = _reviewed_climb(run)
    run.delete_label(_id(run, "climb"))

    if how == "by name":
        run.name_nodes({good: "climb"})
    elif how == "by id":
        run.label_nodes({good: run.create_label("climb")})
    else:
        run.name_nodes({good: "scale"})
        run.rename_label(_id(run, "scale"), "climb")

    assert run.review_precision("climb") is None
    run.finish_review(good)
    assert audit_figures.complete(run.review_precision("climb"))


def test_undoing_back_past_a_remade_label_restores_the_review(fitted_codebook):
    """Deleted, made again, both undone: the label that was reviewed is back, and so is its
    review. Redoing the remake leaves the remade one unreviewed."""
    run, _climb, _rear = _run(fitted_codebook)
    good, _bad, precision = _reviewed_climb(run)
    maps = [run.label_maps()]
    run.delete_label(_id(run, "climb"))
    maps.append(run.label_maps())
    run.name_nodes({good: "climb"})
    maps.append(run.label_maps())
    deleted = authored.label_change(maps[0], maps[1])
    remade = authored.label_change(maps[1], maps[2])

    run.restore_labels(*_side(remade, 0))
    run.restore_labels(*_side(deleted, 0))
    assert run.review_precision("climb")["precision"] == pytest.approx(precision)

    run.restore_labels(*_side(deleted, 1))
    run.restore_labels(*_side(remade, 1))
    assert run.review_precision("climb") is None


def test_a_label_renamed_and_renamed_back_keeps_its_review(fitted_codebook):
    """The answers at the old name are the label's own, so nothing is set aside."""
    run, _climb, _rear = _run(fitted_codebook)
    _good, _bad, precision = _reviewed_climb(run)
    label = _id(run, "climb")
    run.rename_label(label, "climbing")
    run.rename_label(label, "climb")
    assert run.review_precision("climb")["precision"] == pytest.approx(precision)
    assert run.state().membership_changed_at == {}


def test_a_reviewed_label_renamed_to_a_name_used_elsewhere_keeps_its_review(
    fitted_codebook,
):
    """The old "climb" answers are about other clusters, so they say nothing about this one."""
    run, _climb, rear = _run(fitted_codebook)
    _reviewed_climb(run)
    run.delete_label(_id(run, "climb"))
    run.name_nodes({rear: "rear"})
    run.finish_review(rear)
    _next_second()

    run.rename_label(_id(run, "rear"), "climb")

    assert audit_figures.complete(run.review_precision("climb"))
    assert run.state().membership_changed_at == {}


def test_a_new_label_nobody_reviewed_is_not_stamped(fitted_codebook):
    """Stamping every new label said "edited after the audit" for labels never audited."""
    run, _climb, rear = _run(fitted_codebook)
    good, _bad, _precision = _reviewed_climb(run)
    run.name_nodes({rear: "rear"})
    assert run.state().membership_changed_at == {}
