"""What the cohort table says about itself, before anything is measured.

These are the facts a comparison dialog offers a user at the moment of choosing, so the thing
being pinned is a *judgement*, not a return value: which column identifies a repeated animal, and
whether the unit-of-analysis question arises at all. A test that only checked "it returned a
string" would pass while the surface confidently named the drug column as the animal.

The shapes below are the ones that actually occur. `CROSSOVER` is a synthetic stand-in for a
single-animal crossover study (one animal, two treatments); `BETWEEN` is the `UNBALANCED` fixture
that `tests/api/test_comparison.py` uses; `PAIRED_UNIQUE` is the trap where nothing repeats and
the question must not be asked.

**The class: a batch taken for the animal, because a structural signal is vacuous on it.** A
one-value column was admitted as the animal if it "determined" another column, the evidence that
tells a single animal (`animal` with its constant `sex`) from a track slot. But a one-value column
can only determine another one-value column, and any two do: a cohort filmed in one session,
whose `date` and `session` are constant, had `session` named as its animal, so the form asked what
one observation is although every mouse had one recording, and the CLI refused to compare without
``--aggregate-to``. The same shape with two values survived any one-value rule: filmed over two
sessions, each mouse once, `session` crossed the drug groups and was named the animal again.

**The rule:** structure decides except where it cannot, and there the name decides, matched on
its words (`AnimalID`, `Subject ID`, `mouse_name`), never its spelling. A one-value column is the
animal only when named like one; a column not named like one is refused when it mixes the
animals of a complete column that is. The name list holds words for *one* animal: a first fix
that kept `cohort` and `cage` in it, and matched the name exactly, re-broke the bug for any
cohort with a constant `cohort` column and silently dropped a one-animal study whose column was
`AnimalID`. ``ONE_SESSION`` and ``TWO_SESSIONS`` are the guards.
"""

import pytest

from detail.analysis import cohort
from detail.analysis.cohort import (
    describe_columns,
    group_preview,
    infer_subject_column,
    named_like_an_animal,
)

# One animal, two treatments — the animal crosses the compared column. Synthetic values.
CROSSOVER = {
    "subject_01_baseline": {
        "animal": "S1",
        "sex": "X",
        "animal_id": "1",
        "treatment": "baseline",
        "date": "2000-01-01",
    },
    "subject_01_treatment": {
        "animal": "S1",
        "sex": "X",
        "animal_id": "1",
        "treatment": "treatment_low",
        "date": "2000-01-08",
    },
}

# Animal A contributed three recordings, animal B one — nested within one treatment arm.
BETWEEN = {
    "r1": {"animal": "A", "drug": "veh"},
    "r2": {"animal": "A", "drug": "veh"},
    "r3": {"animal": "A", "drug": "veh"},
    "r4": {"animal": "B", "drug": "veh"},
}

# Every animal appears once. Nothing repeats, so there is nothing to average within.
PAIRED_UNIQUE = {
    "r1": {"animal": "A", "drug": "veh"},
    "r2": {"animal": "B", "drug": "veh"},
    "r3": {"animal": "C", "drug": "drug_a"},
    "r4": {"animal": "D", "drug": "drug_a"},
}


def _all(metadata):
    return sorted(metadata), sorted({k for row in metadata.values() for k in row})


# --------------------------------------------------------------------------- #
# which column is the animal
# --------------------------------------------------------------------------- #
def test_a_crossover_names_the_animal_not_the_treatment():
    """The sharpest signal there is: `S1` appears under both treatments, so it identifies a
    subject. A treatment column essentially never partitions its own recordings across another
    treatment's levels *and* repeats."""
    recordings, columns = _all(CROSSOVER)

    picked = infer_subject_column(
        CROSSOVER, recordings, group_by=["treatment"], columns=columns
    )

    assert picked in ("animal", "animal_id"), picked


def test_nesting_within_one_arm_still_finds_the_animal():
    recordings, columns = _all(BETWEEN)

    picked = infer_subject_column(
        BETWEEN, recordings, group_by=["drug"], columns=columns
    )

    assert picked == "animal"


def test_no_repeats_means_no_question_to_ask():
    """The case the whole feature hinges on. Four animals, four recordings, nobody twice — the
    unit-of-analysis question does not arise and a surface must not raise it."""
    recordings, columns = _all(PAIRED_UNIQUE)

    picked = infer_subject_column(
        PAIRED_UNIQUE, recordings, group_by=["drug"], columns=columns
    )

    assert picked is None


def test_the_compared_column_is_never_its_own_subject():
    recordings, columns = _all(BETWEEN)

    picked = infer_subject_column(
        BETWEEN, recordings, group_by=["animal"], columns=columns
    )

    assert picked != "animal"


def test_a_column_with_a_blank_is_refused():
    """A blank is stored as `""` and `compare._factors` turns a missing value into that same
    `""`, so a half-filled column would pool every unfilled recording into one convincing extra
    animal. Refusing outright is the only safe reading."""
    holey = {
        "r1": {"animal": "A", "drug": "veh"},
        "r2": {"animal": "A", "drug": "veh"},
        "r3": {"animal": "", "drug": "drug_a"},
        "r4": {"animal": "", "drug": "drug_a"},
    }
    recordings, columns = _all(holey)

    assert (
        infer_subject_column(holey, recordings, group_by=["drug"], columns=columns)
        is None
    )


def test_the_choice_is_stable_when_two_columns_say_the_same_thing():
    """`animal` and `animal_id` are the same fact twice — common, and it must not flip between
    runs, or the same command reports a different unit tomorrow.

    **Vary the input order, not the call count.** The first version called the same pure function
    five times with identical arguments and asserted one answer came back, which no
    implementation can fail. What actually varies between runs is the order the columns arrive
    in — `metadata.csv`'s header, a `set` iteration — so that is what this permutes, holding
    everything the answer may legitimately depend on fixed.
    """
    import itertools

    recordings, columns = _all(CROSSOVER)

    picks = {
        infer_subject_column(
            CROSSOVER, recordings, group_by=["treatment"], columns=list(order)
        )
        for order in itertools.permutations(columns)
    }

    assert len(picks) == 1, f"the inferred subject depends on column order: {picks}"
    # And it is one of the two identity columns. Without this the assertion above passes on any
    # implementation that returns a *constant* -- including `max` over a tuple with the
    # tiebreaking name removed, which then indexes a number rather than a column.
    (pick,) = picks
    assert pick in {"animal", "animal_id"}, pick


def test_the_track_slot_is_not_a_subject():
    """`subject` is a per-recording track index, `0` in every experiment that exists — and it is
    *structurally identical* to a single-animal crossover: it repeats, it has no blanks, and it
    crosses every group. Structure cannot tell them apart, so the name does, and `subject` is
    Detail's row key, not a name for the user's animal (`cohort.ROW_KEYS`).
    """
    flat = {
        "r1": {"subject": "0", "drug": "veh"},
        "r2": {"subject": "0", "drug": "drug_a"},
    }
    recordings, columns = _all(flat)

    picked = infer_subject_column(flat, recordings, group_by=["drug"], columns=columns)

    assert picked is None


def test_a_one_animal_cohort_is_still_found_because_it_is_named_like_one():
    """The other half of the same rule, and the single-animal crossover shape: `animal` is
    also a single value, and its name is what says it is an animal rather than a track slot or a
    day."""
    recordings, columns = _all(CROSSOVER)

    picked = infer_subject_column(
        CROSSOVER, recordings, group_by=["treatment"], columns=columns
    )

    assert picked in ("animal", "animal_id"), picked


def _one_animal(column, *, covariates=True):
    """One animal measured twice under each of two treatments, its column called ``column``."""
    extra = {"sex": "F", "date": "2000-01-01"} if covariates else {}
    return {
        f"r{i}": {column: "S1", "treatment": treatment, **extra}
        for i, treatment in enumerate(["veh", "veh", "drug", "drug"])
    }


@pytest.mark.parametrize(
    "column",
    [
        "animal",
        "AnimalID",
        "Animal ID",
        "Subject ID",
        "mouse_name",
        "RAT_NO",
        "individual",
    ],
)
def test_a_one_animal_cohort_is_found_however_its_column_is_spelled(column):
    """Two recordings per treatment from one animal: count them separately and the test is
    pseudo-replicated, n=2 a side from a single mouse. The name is matched on its words, because
    a header says `AnimalID` or `Subject ID` as often as `animal_id`; an exact match on the
    spelling dropped these and nothing asked."""
    meta = _one_animal(column)
    recordings, columns = _all(meta)

    picked = infer_subject_column(
        meta, recordings, group_by=["treatment"], columns=columns
    )

    assert picked == column


def test_a_one_animal_cohort_needs_no_covariate_to_be_found():
    """`animal` and the compared column alone. Requiring a constant column to determine another
    was how the track slot was told apart; the name does that now, and the requirement only lost
    the barest one-animal study."""
    meta = _one_animal("animal", covariates=False)
    recordings, columns = _all(meta)

    picked = infer_subject_column(
        meta, recordings, group_by=["treatment"], columns=columns
    )

    assert picked == "animal"


def test_a_one_animal_cohort_not_named_like_one_is_not_found():
    """The trade the name rule makes, pinned so a change to either half is seen: one animal
    called `panda`, with a sex, is a constant column like a single day's `date`, and nothing
    structural separates them. Name the column like an animal and it is found."""
    meta = _one_animal("panda")
    recordings, columns = _all(meta)

    picked = infer_subject_column(
        meta, recordings, group_by=["treatment"], columns=columns
    )

    assert picked is None


def test_several_animals_not_named_like_one_are_still_found():
    """Where structure *can* decide, the name is only a tiebreak: two animals called `panda`,
    each under both treatments, cross the compared column, and no batch column contradicts it.
    """
    meta = {
        f"r{i}": {"panda": panda, "treatment": treatment}
        for i, (panda, treatment) in enumerate(
            [("P1", "veh"), ("P1", "drug"), ("P2", "veh"), ("P2", "drug")]
        )
    }
    recordings, columns = _all(meta)

    picked = infer_subject_column(
        meta, recordings, group_by=["treatment"], columns=columns
    )

    assert picked == "panda"


@pytest.mark.parametrize(
    "column",
    [
        "animal",
        "animal_id",
        "AnimalID",
        "Animal ID",
        "subject_id",
        "Subject ID",
        "Subject",
    ]
    + ["mouse", "MouseNo", "mouse_name", "ratID", "RAT_NO", "individual", "MOUSE_ID"],
)
def test_names_for_one_animal_are_recognised(column):
    assert named_like_an_animal(column)


@pytest.mark.parametrize(
    "column",
    ["cohort", "cage", "session", "date", "box", "id", "ID", "sex", "panda", "animals"]
    + [
        "animal_cage",
        "mouse_strain",
        "animal_sex",
        "recording_id",
        "subject",
        "window_id",
    ],
)
def test_the_name_test_rejects_batches_covariates_and_row_keys(column):
    """A batch word in the name list makes a batch the animal wherever the name decides; a row
    key is Detail's own (`subject` is the track slot); a bare `id` may number the recordings.
    """
    assert not named_like_an_animal(column)


# Three mice, one recording each, all filmed in one session on one day — the shape of the
# docs' example experiment. `date` and `session` hold one value each, so each "determines" the
# other, exactly as a one-animal cohort's `animal` determines its `sex`. Synthetic values.
ONE_SESSION = {
    "box1": {
        "box": "1",
        "drug": "on",
        "animal": "17",
        "date": "2000-01-01",
        "session": "16",
    },
    "box2": {
        "box": "2",
        "drug": "off",
        "animal": "18",
        "date": "2000-01-01",
        "session": "16",
    },
    "box3": {
        "box": "3",
        "drug": "on",
        "animal": "19",
        "date": "2000-01-01",
        "session": "16",
    },
}


def test_two_constant_bookkeeping_columns_are_not_a_subject():
    """A one-value column can only ever determine another one-value column, and any two such
    columns determine each other. So determination cannot separate a single animal's `animal`
    and `sex` from a single day's `date` and `session`: both pairs are constant and explain each
    other. Picking `session` here made the form ask what one observation is in a cohort where
    every mouse has one recording, and the CLI refuse to run without ``--aggregate-to``.
    """
    recordings, columns = _all(ONE_SESSION)

    picked = infer_subject_column(
        ONE_SESSION, recordings, group_by=["drug"], columns=columns
    )

    assert picked is None


def test_constant_columns_alone_are_not_a_subject_either():
    """The same trap with no animal column at all: two constant columns, nothing named."""
    flat = {
        r: {k: v for k, v in row.items() if k != "animal"}
        for r, row in ONE_SESSION.items()
    }
    recordings, columns = _all(flat)

    assert (
        infer_subject_column(flat, recordings, group_by=["drug"], columns=columns)
        is None
    )


@pytest.mark.parametrize("batch", ["cohort", "cage", "Cohort", "subject"])
def test_a_constant_batch_column_is_not_a_subject(batch):
    """`cohort` and `cage` name several animals at once. Kept in the name list once the name
    decided for constant columns, one constant `cohort` column brought the one-session bug back
    whole: the form asked, and the CLI refused without ``--aggregate-to``."""
    meta = {r: {**row, batch: "C1"} for r, row in ONE_SESSION.items()}
    recordings, columns = _all(meta)

    picked = infer_subject_column(meta, recordings, group_by=["drug"], columns=columns)

    assert picked is None


def _nested(cohort_of):
    """Animals A and B on vehicle, C and D on drug, two recordings each."""
    return {
        f"{animal}{k}": {
            "animal": animal,
            "drug": drug,
            "cohort": cohort_of(animal),
            "experimenter": "KM",
        }
        for animal, drug in [("A", "veh"), ("B", "veh"), ("C", "drug"), ("D", "drug")]
        for k in range(2)
    }


@pytest.mark.parametrize(
    "cohort_of",
    [lambda animal: "C1", lambda animal: "C1" if animal in "AC" else "C2"],
    ids=["one cohort", "two cohorts across both arms"],
)
def test_a_batch_that_crosses_the_groups_does_not_outrank_the_animal(cohort_of):
    """A cohort holds animals from both arms, so it crosses the compared column and the animal,
    nested within its arm, does not; ranked on crossing, the cohort won and every animal in it
    was averaged into one observation. It mixes the animals of a column named like one, so it is
    not the animal."""
    meta = _nested(cohort_of)
    recordings, columns = _all(meta)

    picked = infer_subject_column(meta, recordings, group_by=["drug"], columns=columns)

    assert picked == "animal"


# Six mice, one recording each, filmed over two sessions on two days. `date` and `session` hold
# two values each and cross the drug groups, so no one-value rule reaches them. Synthetic values.
TWO_SESSIONS = {
    f"r{i}": {
        "animal": str(i),
        "drug": "on" if i % 2 == 0 else "off",
        "date": "2000-01-01" if i < 3 else "2000-01-02",
        "session": "s1" if i < 3 else "s2",
    }
    for i in range(6)
}


def test_a_session_holding_several_animals_is_not_a_subject():
    """Every mouse has one recording, so there is no question to ask; `session` repeats, crosses
    the groups and is named the animal by structure alone. It holds three different `animal`
    values, which is what a batch is."""
    recordings, columns = _all(TWO_SESSIONS)

    picked = infer_subject_column(
        TWO_SESSIONS, recordings, group_by=["drug"], columns=columns
    )

    assert picked is None


# --------------------------------------------------------------------------- #
# what a column holds
# --------------------------------------------------------------------------- #
def test_a_column_reports_its_values_and_their_sizes():
    recordings, _ = _all(BETWEEN)

    (animal,) = describe_columns(BETWEEN, recordings, ["animal"])

    assert animal.counts == {"A": 3, "B": 1}
    assert animal.describe() == "A (3), B (1)"
    assert animal.usable_for_grouping is None
    assert animal.has_repeats


def test_a_constant_column_says_why_it_cannot_group():
    """`subject` is `0` in every experiment that exists, so offering it as a comparison axis is
    offering a guaranteed one-group result."""
    flat = {"r1": {"subject": "0"}, "r2": {"subject": "0"}}

    (column,) = describe_columns(flat, sorted(flat), ["subject"])

    assert column.usable_for_grouping == "every recording says '0'"


def test_a_small_study_is_not_refused():
    """Two recordings, one each — a pilot pair. Small is a fact to report, not a reason to
    refuse; a single-animal crossover study is exactly this."""
    recordings, _ = _all(CROSSOVER)

    (treatment,) = describe_columns(CROSSOVER, recordings, ["treatment"])

    assert treatment.usable_for_grouping is None
    assert not treatment.has_repeats


def test_many_values_collapse_to_a_shape():
    wide = {f"r{i}": {"date": f"2026-07-{i:02d}"} for i in range(1, 9)}

    (date,) = describe_columns(wide, sorted(wide), ["date"])

    assert date.describe() == "8 values, 1 each"


def test_blanks_are_counted_apart_from_values():
    holey = {"r1": {"drug": "veh"}, "r2": {"drug": ""}, "r3": {"drug": "veh"}}

    (drug,) = describe_columns(holey, sorted(holey), ["drug"])

    assert drug.counts == {"veh": 2}
    assert drug.blank == 1
    assert "1 blank" in drug.describe()


# --------------------------------------------------------------------------- #
# the groups, sized before the run
# --------------------------------------------------------------------------- #
def test_groups_are_sized_in_recordings_and_animals():
    recordings, _ = _all(PAIRED_UNIQUE)

    groups = group_preview(
        PAIRED_UNIQUE,
        recordings,
        group_by=["drug"],
        subject_column="animal",
    )

    assert [(g.label, g.n_recordings, g.n_subjects) for g in groups] == [
        ("drug_a", 2, 2),
        ("veh", 2, 2),
    ]


def test_unknown_subjects_are_none_not_the_recording_count():
    """ "one animal per recording" and "we do not know" are different facts, and rendering the
    second as the first is how a surface invents a denominator."""
    recordings, _ = _all(PAIRED_UNIQUE)

    groups = group_preview(PAIRED_UNIQUE, recordings, group_by=["drug"])

    assert all(g.n_subjects is None for g in groups)


def test_the_unbalanced_shape_is_visible_before_the_run():
    """The whole reason the question exists: animal A would outvote animal B three to one, and
    the dialog can say so without measuring anything."""
    recordings, _ = _all(BETWEEN)

    (group,) = group_preview(
        BETWEEN, recordings, group_by=["drug"], subject_column="animal"
    )

    assert group.n_recordings == 4 and group.n_subjects == 2


# --------------------------------------------------------------------------- #
# a column metadata.csv does not have
# --------------------------------------------------------------------------- #
DEFERRED_COHORT = {
    "r1": {"animal": "S1", "drug": "veh"},
    "r2": {"animal": "S1", "drug": "drug_a"},
    "r3": {"animal": "S2", "drug": "veh"},
}


def test_a_column_off_the_artifact_is_named_as_deferred():
    """`subject` and `window_id` are offered as grouping columns on purpose — they come from the
    behavior result's rows and from the window spec, not from `metadata.csv`."""
    recordings = list(DEFERRED_COHORT)

    assert cohort.deferred_columns(DEFERRED_COHORT, recordings, ["subject"]) == [
        "subject"
    ]
    assert cohort.deferred_columns(DEFERRED_COHORT, recordings, ["drug"]) == []
    assert cohort.deferred_columns(
        DEFERRED_COHORT, recordings, ["drug", "window_id"]
    ) == ["window_id"]


def test_a_deferred_column_previews_nothing_rather_than_one_blank_group():
    """Reading a column no row carries gave every recording `""`, so grouping by `subject`
    previewed as a single group labelled "(blank)" holding the whole cohort — and a comparison
    that will produce one group per subject was described as producing one. An empty preview is
    the honest answer; the surface says the sizes are known once it runs."""
    recordings = list(DEFERRED_COHORT)

    assert cohort.group_preview(DEFERRED_COHORT, recordings, group_by=["subject"]) == []
    # The negative case: a column that *is* there still previews.
    assert (
        len(cohort.group_preview(DEFERRED_COHORT, recordings, group_by=["drug"])) == 2
    )


def test_a_missing_token_counts_as_blank():
    """``NA`` and ``nan`` are how a spreadsheet writes an empty cell. A column summary reads them
    as blank, never as a value, so neither becomes a level to tick."""
    meta = {
        "r1": {"dose": "10"},
        "r2": {"dose": "NA"},
        "r3": {"dose": "nan"},
        "r4": {"dose": ""},
    }
    summary = cohort.describe_columns(meta, list(meta), ["dose"])[0]
    assert summary.counts == {"10": 1}
    assert summary.blank == 3


def test_a_recording_with_no_value_is_left_out_of_the_preview_and_named():
    """A recording with no value for a grouping column is not a group of its own: the preview
    leaves it out and names it, the same way the run will (section 24)."""
    meta = {
        "r1": {"animal": "A", "dose": "0"},
        "r2": {"animal": "A", "dose": "10"},
        "r3": {"animal": "A", "dose": ""},
        "r4": {"animal": "B", "dose": "NA"},
    }
    assert cohort.left_out(meta, list(meta), ["dose"]) == ["r3", "r4"]
    groups = cohort.group_preview(meta, list(meta), group_by=["dose"])
    assert [g.group for g in groups] == [("0",), ("10",)]
    # A deferred column leaves nothing out: its values are not knowable yet.
    assert cohort.left_out(meta, list(meta), ["subject"]) == []
