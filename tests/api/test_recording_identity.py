"""A recording's id is the tool's; its name is the user's (§3).

The id used to be the video filename's stem, so the *file* was the identity: nowhere to
put a better label, an arbitrary choice for a recording spanning several files, and no way
to correct a bad one. These pin the split, and the forward-compatibility of every
experiment created before it.

**The class this guards: a surface handing a user's name to the explicit-id form.**
``Experiment.create_recording(id)`` is for a caller that owns the id — a script, a test, a
bundle restore. ``detail recording create --name X`` called it, so the CLI alone still
made the label a user typed into the permanent id, and ``docs/cli.md`` described that as a
feature. A surface naming a recording calls ``add_recording``, refuses a taken name the way
``Recording.set_name`` does, and every other ``create_recording`` caller in ``detail/`` is
listed below with its reason (``test_only_a_restore_chooses_a_recordings_id``).

**The second class: a new value checked against one of the two sets it has to be unique in.**
An explicit id is also the recording's first name, so it has to be free as both. The bundle
check compared ids with ids, and ``create_recording`` compared nothing, so a bundle's ``boxA``
landed beside a recording named boxA; a metadata table keyed by name then kept the last of the
two and wrote to it without a word (#220). Each door had to remember the check, and the one that
forgot was the bug, so the check moved into the save: ``storage.recording``'s
``create_recording`` and ``set_name`` refuse a taken name themselves, over names read strictly
and under one lock (``tests/storage/test_recording_write_lock.py``). Deliberately not: a *name* may
still equal another recording's id, because an exact id always wins a lookup
(``test_an_id_beats_a_name_that_impersonates_it``).
"""

import numpy as np
import pytest

from detail.api.experiment import Experiment
from detail.storage import experiment as experiment_store


def _video(path, frames=4):
    import cv2

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (16, 16))
    for _ in range(frames):
        writer.write(np.zeros((16, 16, 3), np.uint8))
    writer.release()
    return path


# --------------------------------------------------------------------------- #
# Minting ids
# --------------------------------------------------------------------------- #
def test_ids_are_assigned_in_order(tmp_path):
    experiment = Experiment.create("p", tmp_path)
    ids = [experiment.add_recording(f"clip_{i}").id for i in range(3)]
    assert ids == ["recording_000", "recording_001", "recording_002"]


def test_a_deleted_recordings_id_is_never_handed_out_again(tmp_path):
    """The counter is persisted rather than derived from the highest existing id. Reuse
    would point every run record, export and analysis row naming it at a different
    animal."""
    experiment = Experiment.create("p", tmp_path)
    experiment.add_recording("first")
    second = experiment.add_recording("second")
    experiment.delete_recording(second.id)

    assert experiment.add_recording("third").id == "recording_002"


def test_minting_skips_an_id_that_already_exists(tmp_path):
    """A hand-made recording_000 (or one restored from a bundle) can't be collided with."""
    experiment = Experiment.create("p", tmp_path)
    experiment.create_recording("recording_000")  # chosen explicitly, counter untouched
    assert experiment.add_recording("mine").id == "recording_001"


def test_create_recording_still_takes_the_id_it_is_given(tmp_path):
    """The library contract scripts and tests rely on: the caller chooses the key."""
    experiment = Experiment.create("p", tmp_path)
    recording = experiment.create_recording("r1")
    assert recording.id == "r1" and experiment.get_recording("r1").name == "r1"


# --------------------------------------------------------------------------- #
# Unique names, two ways
# --------------------------------------------------------------------------- #
def test_the_tool_suffixes_a_name_it_chose(tmp_path):
    """Two files of the same name in different folders is routine; failing the import
    over a label would not be."""
    experiment = Experiment.create("p", tmp_path)
    names = [experiment.add_recording("m27_day3").name for _ in range(3)]
    assert names == ["m27_day3", "m27_day3_2", "m27_day3_3"]


def test_a_name_a_user_typed_is_refused_not_renamed(tmp_path):
    """Silently changing what someone deliberately typed is the worse failure."""
    experiment = Experiment.create("p", tmp_path)
    experiment.add_recording("m27_day3")
    other = experiment.add_recording("m27_day4")

    with pytest.raises(ValueError, match="already named"):
        other.set_name("m27_day3")
    assert experiment.get_recording(other.id).name == "m27_day4"  # unchanged


def test_renaming_a_recording_to_its_own_name_is_not_a_collision(tmp_path):
    experiment = Experiment.create("p", tmp_path)
    recording = experiment.add_recording("m27_day3")
    recording.set_name("m27_day3")  # no-op, must not raise


def test_a_refused_name_makes_nothing_and_uses_up_no_id(tmp_path):
    experiment = Experiment.create("p", tmp_path)
    experiment.add_recording("m27")

    with pytest.raises(ValueError, match="already named 'm27'"):
        experiment.add_recording("m27", refuse_taken=True)

    assert experiment.recording_ids == ["recording_000"]
    assert experiment.add_recording("m28").id == "recording_001"


# --------------------------------------------------------------------------- #
# Every surface a user names a recording through
# --------------------------------------------------------------------------- #
def test_the_cli_names_a_recording_and_mints_its_id(tmp_path):
    """``recording create --name`` called the explicit-id form, so the name a user typed
    became the permanent id: the one surface that still made the label the identity."""
    from click.testing import CliRunner

    from detail.cli import main

    experiment = Experiment.create("p", tmp_path)
    result = CliRunner().invoke(
        main,
        ["recording", "create", "--experiment", str(experiment.dir), "--name", "m27"],
    )
    assert result.exit_code == 0, result.output
    assert experiment.recording_names() == {"recording_000": "m27"}


def test_the_cli_refuses_a_name_already_taken_rather_than_renaming_it(tmp_path):
    """A name typed at the CLI is a name a user typed: refused when taken, as
    :meth:`Recording.set_name` refuses it, never suffixed the way an import's filenames
    are."""
    from click.testing import CliRunner

    from detail.cli import main

    experiment = Experiment.create("p", tmp_path)
    experiment.add_recording("m27")
    result = CliRunner().invoke(
        main,
        ["recording", "create", "--experiment", str(experiment.dir), "--name", "m27"],
    )
    assert result.exit_code != 0
    assert "already named 'm27' (id recording_000)" in result.output
    assert experiment.recording_names() == {"recording_000": "m27"}


#: Every caller of the explicit-id form in ``detail/``, with why it may choose the id. A
#: surface adding a recording a user is naming calls ``add_recording`` instead.
_EXPLICIT_ID_CALLERS = {
    "detail/api/imports.py": "a bundle restore keeps the ids its other files reference",
}


def _explicit_id_callers(source: str) -> int:
    """How many ``.create_recording(`` calls ``source`` makes (any receiver)."""
    import ast

    return sum(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "create_recording"
        for node in ast.walk(ast.parse(source))
    )


def test_only_a_restore_chooses_a_recordings_id():
    """The class behind the CLI's ``--name``: a surface calling ``create_recording`` with
    something a user typed. Fail-closed over ``detail/``: a new caller must be listed with
    its reason. ``Experiment.create_recording`` itself delegates to the store's function of
    the same name, and the store is where the id is written, so both are the definition,
    not a caller."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    found = {}
    for path in sorted((root / "detail").rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if rel in ("detail/api/experiment.py", "detail/storage/recording.py"):
            continue
        count = _explicit_id_callers(path.read_text(encoding="utf-8-sig"))
        if count:
            found[rel] = count
    assert set(found) == set(_EXPLICIT_ID_CALLERS), found


def test_the_explicit_id_scan_would_catch_the_old_cli():
    """The negative case: the CLI's old body, and a call wrapped across lines."""
    assert _explicit_id_callers("proj.create_recording(name)\n") == 1
    assert (
        _explicit_id_callers("x = (\n    proj\n    .create_recording(\n name)\n)\n")
        == 1
    )
    assert _explicit_id_callers("proj.add_recording(name)\n") == 0


# --------------------------------------------------------------------------- #
# A bundle's ids become names too
# --------------------------------------------------------------------------- #
def _bundle(tmp_path, *ids):
    bundle = tmp_path / "bundle"
    bundle.mkdir(exist_ok=True)
    (bundle / "manifest.yaml").write_text(
        "recordings:\n" + "".join(f"  - id: {rid}\n" for rid in ids), encoding="utf-8"
    )
    return bundle


def _import_bundle_cli(experiment, bundle, *flags):
    from click.testing import CliRunner

    from detail.cli import main

    args = ["recording", "import", "--experiment", str(experiment.dir)]
    return CliRunner().invoke(main, [*args, "--bundle", str(bundle), *flags])


@pytest.mark.parametrize("flags", [(), ("--dry-run",)])
def test_a_bundle_id_that_is_another_recordings_name_is_refused(tmp_path, flags):
    """The bundle check compared ids with ids only, and a bundle's recording is named after
    its id: ``boxA`` beside a recording already *named* boxA made two of that name, and a
    metadata table keyed by name then wrote to one of them without a word (#220)."""
    experiment = Experiment.create("p", tmp_path)
    experiment.add_recording("boxA")

    result = _import_bundle_cli(experiment, _bundle(tmp_path, "boxB", "boxA"), *flags)

    assert result.exit_code != 0
    assert (
        "recording 'boxA': another recording is already named 'boxA' "
        "(id recording_000)" in result.output
    )
    assert experiment.recording_names() == {"recording_000": "boxA"}, "nothing imported"


def test_a_bundle_id_that_was_only_once_a_name_is_free(tmp_path):
    """The check is on today's names: renaming the recording is the way out it offers."""
    experiment = Experiment.create("p", tmp_path)
    experiment.add_recording("boxA").set_name("mouse 7")

    result = _import_bundle_cli(experiment, _bundle(tmp_path, "boxA"))

    assert result.exit_code == 0, result.output
    assert experiment.recording_names() == {"boxA": "boxA", "recording_000": "mouse 7"}


@pytest.mark.parametrize("flags", [(), ("--dry-run",)])
def test_a_bundle_beside_an_unreadable_recording_says_which_file(tmp_path, flags):
    """Its name is in the file that cannot be read, so no id can be shown to be free."""
    experiment = Experiment.create("p", tmp_path)
    broken = experiment.add_recording("boxA")
    (broken.dir / "recording.yaml").write_text("{", encoding="utf-8")

    result = _import_bundle_cli(experiment, _bundle(tmp_path, "boxA"), *flags)

    assert result.exit_code == 1 and "recording.yaml" in result.output
    assert isinstance(result.exception, SystemExit), "a traceback, not a message"
    assert experiment.recording_ids == ["recording_000"]


def test_the_explicit_form_refuses_another_recordings_name(tmp_path):
    """``create_recording`` names the recording after its id, so it is a naming door too."""
    experiment = Experiment.create("p", tmp_path)
    experiment.add_recording("boxA")

    with pytest.raises(ValueError, match="already named 'boxA' \\(id recording_000\\)"):
        experiment.create_recording("boxA", metadata={"dose": "1"})

    assert experiment.recording_ids == ["recording_000"]
    assert "boxA" not in experiment.recording_metadata


def test_metadata_by_a_name_two_recordings_share_is_refused(tmp_path):
    """An experiment that already holds two recordings of one name (#220) is not guessed
    at: the row went to whichever came last."""
    from detail.storage import recording as recording_store

    experiment = Experiment.create("p", tmp_path)
    for name in ("boxA", "other"):
        experiment.add_recording(name)
    # The state the old bundle import left; no door makes it now.
    recording_store.update_recording(
        experiment.get_recording("recording_001").dir, lambda d: d.update(name="boxA")
    )
    sheet = tmp_path / "meta.csv"
    sheet.write_text("name,dose\nboxA,5\n", encoding="utf-8")

    errors, _warnings, applied = experiment.import_metadata_csv(sheet)

    assert errors == [
        "recording name 'boxA' matches several recordings: "
        "'recording_000', 'recording_001'"
    ]
    assert applied == 0
    assert not any("dose" in row for row in experiment.recording_metadata.values())


# --------------------------------------------------------------------------- #
# Resolving what a user types
# --------------------------------------------------------------------------- #
def test_resolve_takes_a_name_or_an_id(tmp_path):
    experiment = Experiment.create("p", tmp_path)
    recording = experiment.add_recording("m27_day3")
    assert experiment.resolve_recording("m27_day3").id == recording.id
    assert experiment.resolve_recording(recording.id).name == "m27_day3"


def test_an_id_beats_a_name_that_impersonates_it(tmp_path):
    """A recording perversely *named* another's id must still be reachable by its own."""
    experiment = Experiment.create("p", tmp_path)
    first = experiment.add_recording("first")
    impostor = experiment.add_recording(first.id)  # named "recording_000"

    assert experiment.resolve_recording(first.id).id == first.id
    assert impostor.id != first.id


def test_resolving_something_that_does_not_exist_says_what_does(tmp_path):
    experiment = Experiment.create("p", tmp_path)
    experiment.add_recording("m27_day3")
    with pytest.raises(KeyError, match="m27_day3"):
        experiment.resolve_recording("ghost")


# --------------------------------------------------------------------------- #
# Experiments made before any of this
# --------------------------------------------------------------------------- #
def test_an_experiment_with_filename_derived_ids_keeps_working(tmp_path):
    """Forward-only: an id is an opaque string, so nothing migrates. Its recordings
    resolve, list, carry metadata, and new ones mint alongside them."""
    experiment = Experiment.create("p", tmp_path)
    legacy = experiment.create_recording("m27_day3", metadata={"dose": "0.5"})
    assert "next_recording_index" not in experiment_store.read_config(experiment.dir)

    fresh = experiment.add_recording("m27_day4")

    # Sorted by id, so a legacy filename-derived one can sort either side of a minted one.
    assert sorted(r.id for r in experiment.recordings) == [legacy.id, fresh.id]
    assert experiment.resolve_recording("m27_day3").id == "m27_day3"
    assert experiment.recording_metadata["m27_day3"]["dose"] == "0.5"
    assert fresh.id == "recording_000"


# --------------------------------------------------------------------------- #
# Where the footage came from
# --------------------------------------------------------------------------- #
def test_a_copied_part_records_where_it_came_from(tmp_path):
    """Provenance, not a location: the tool holds the footage, so nothing reads this to
    find pixels — but "which file was this?" still needs an answer once the name has been
    edited away from the filename."""
    experiment = Experiment.create("p", tmp_path)
    recording = experiment.add_recording("m27_day3")
    source = _video(tmp_path / "m27_day3.mp4")
    recording.add_video_part(source)

    assert recording.video_sources == [str(source.resolve())]


def test_a_copied_parts_origin_is_stored_relative_and_shown_absolute(tmp_path):
    """Tenet 6: the experiment file carries {root, rel} through the machine-local video-root
    registry, and the absolute path is composed at display time — the same mechanism a
    referenced part uses, so an experiment stays portable."""
    experiment = Experiment.create("p", tmp_path)
    recording = experiment.add_recording("m27_day3")
    recording.add_video_part(_video(tmp_path / "m27_day3.mp4"))

    text = (recording.dir / "recording.yaml").read_text(encoding="utf-8-sig")
    assert str(tmp_path) not in text  # no absolute path in the experiment file
    part = recording.video_parts[0]
    assert part["origin"]["rel"] == "m27_day3.mp4"
    # ...and not under `source`, which is what resolve_part_video_path reads to find the
    # pixels — a copy's reads must stay on the copy, or deleting the original would break
    # runs we hold the footage for.
    assert "source" not in part
    assert recording.video_parts[0]["file"] == "video/part_001.mp4"


def test_a_recording_with_no_video_has_no_source(tmp_path):
    experiment = Experiment.create("p", tmp_path)
    assert experiment.add_recording("planned").video_sources == []
