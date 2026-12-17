"""A recordings table survives an export and an import, whatever its columns are called.

The class: **a header an export adds for legibility, which a user column may also carry.**
The recordings export (`Experiment.export_metadata_csv`) writes `recording_id`, then a
`name` and a `file` column derived from each recording, then every user column, so the
person filling the sheet in can tell the rows apart. Only `recording_id` was reserved as
a column name, so a user could add a column called `name` or `file`.

How it hid (#153): each half was right on its own terms. The export wrote both columns,
one header twice, and the import, which refuses a repeated header, refused the sheet. The
import also treated every `name` and `file` column as derived and dropped it, so fixing
the export alone would have turned that refusal into a silent loss of the user's column.
The tests exercised each half on a table whose columns never carried those names.

The rule: one function, `storage.metadata.derived_columns`, says which columns are
derived, and both halves read it. A user column takes its header and the derived one is
left out; the import keeps a column the experiment holds as its own. `load_import_csv`
takes the experiment's columns as a required argument, so no caller can forget them.

The cases are read from `derived_columns`, so a column the export comes to derive is
round-tripped under a user column of its name the day it is added.

Found and left (#198): comparisons group by user columns and by two keys Detail reads off
each row, `subject` and `window_id`, in one list of names, so a user column of either
name is silently replaced by Detail's value. Giving way, as here, cannot fix that: a
comparison needs both. And the GUI's Recording information table shows a fixed `file`
column beside the user columns, so a user column called `file` appears twice on screen.
Each cell is saved by position, so nothing is lost there.
"""

import pytest

from detail.api.experiment import Experiment
from detail.storage import metadata as metadata_store
from tests.api.test_experiment import _give_video_files

#: Every column the export derives, as the experiment with no columns sees it.
_DERIVED = metadata_store.derived_columns([])


@pytest.mark.parametrize(
    "own_columns",
    [(), *((column,) for column in _DERIVED), _DERIVED],
    ids=["neither", *_DERIVED, "all"],
)
def test_an_exported_table_imports_back_unchanged_whatever_its_columns_are_called(
    tmp_path, own_columns
):
    """A round trip gives the table back exactly: the user's column with its values,
    and no derived column gained when the user has none."""
    experiment = Experiment.create("p", tmp_path)
    recording = experiment.add_recording("m27_day3")
    _give_video_files(recording, "/data/rig1/m27_day3.mp4")
    table = {"dose": "0.5", **{column: f"user {column}" for column in own_columns}}
    experiment.set_recording_metadata(recording.id, table)
    columns_before = experiment.metadata_columns
    out = tmp_path / "template.csv"

    experiment.export_metadata_csv(out)
    header = out.read_text(encoding="utf-8-sig").splitlines()[0].split(",")
    assert len(header) == len(set(header))
    assert set(_DERIVED) <= set(header)  # the user's column, or the derived one
    experiment.set_recording_metadata(recording.id, dict.fromkeys(table, ""))
    errors, _warnings, applied = experiment.import_metadata_csv(out)

    assert errors == [] and applied == 1
    assert experiment.metadata_columns == columns_before
    assert experiment.recording_metadata[recording.id] == table
