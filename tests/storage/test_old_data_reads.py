"""Every stored sample still reads: the looping read test (``DESIGN_PLAN.md`` section 28).

The class this guards: **a change to a reader that today's files survive and an older
file does not**. Every other test writes its files with today's writer and reads them
back with today's reader, so the pair always agree; the file a user made last month is
read by nothing. A stored sample set is that file, frozen. This test reads every set in
``tests/stored_samples/``, oldest first:

- every file belongs to exactly one probe of ``tests/stored_samples/probes.py`` (a file
  no probe covers fails, naming it), and each probe reads its files fully, through the
  reader Detail itself uses;
- then through the API, as a user reaches it: the experiment opened, every recording's
  properties, every run listed and its outputs read through the loaders the run pages use,
  and each run's stored settings checked against its module's config model, the way
  "Start from" takes them.

Expected: no exception. The negative cases below show that a missing probe and an
unreadable file each fail. No test here builds samples or starts an executor run.
"""

from __future__ import annotations

import pytest

from detail.core import formats
from tests.stored_samples import place
from tests.stored_samples import probes
from tests.stored_samples import reading
from tests.stored_samples import shapes

SETS = place.set_names()


@pytest.fixture(scope="module", params=SETS)
def placed(request, tmp_path_factory):
    """One set, placed once for this module's read-only tests."""
    return place.place_set(
        request.param, tmp_path_factory.mktemp("set") / request.param
    )


def test_every_file_has_exactly_one_probe(placed):
    cover = probes.cover(placed)
    unclaimed = [path for path, claims in cover.items() if not claims]
    twice = {
        path: [kind for kind, _ in claims]
        for path, claims in cover.items()
        if len(claims) > 1
    }
    assert unclaimed == [], "files no probe reads; add a probe for each new kind"
    assert twice == {}, "files two probes claim"


def test_every_format_in_a_set_has_a_probe(placed):
    """The table of formats names each file's format, and a probe reads each format."""
    found, unplaced = shapes.units(placed)
    assert unplaced == []
    kinds = {probe.kind for probe in (*probes.PROBES, probes.EXPORT_FILES)}
    stored = {match.format.name for match in found.values()}
    assert stored - kinds == set(), "formats with a file in this set and no probe"


def _first_written_after(kind: str, set_name: str) -> bool:
    """Whether ``kind`` was first written after ``set_name`` was built: its first
    ``ShapeChange`` names a later set, as the experiment lock's files name ``v1.2.0``.
    """
    row = formats.FORMATS.get(kind)
    if row is not None and row.shapes and _no_set_holds(kind, row.shapes[0]):
        return True  # no set holds it yet, or ever (``shapes.NO_SAMPLE_YET`` says why)
    first = row.shapes[0].sample_set if row is not None and row.shapes else ""
    return bool(first) and SETS.index(first) > SETS.index(set_name)


def _no_set_holds(kind: str, change: formats.ShapeChange) -> bool:
    return (kind, change.number, change.revision) in shapes.NO_SAMPLE_YET


def test_every_kind_of_file_has_a_sample(placed):
    """A kind first written after this set was built is not expected in it. The newest
    set has no set after it, so it is held to every kind."""
    with_units = set(probes.units_by_kind(placed))
    every = {
        probe.kind
        for probe in (*probes.PROBES, probes.EXPORT_FILES)
        if not _first_written_after(probe.kind, placed.name)
    }
    assert every - with_units == set(), "kinds with a probe and no sample in this set"


def test_every_probe_reads_its_files(placed):
    with reading.machine_at(placed):
        counts = probes.read_all(placed)
    assert counts and all(count > 0 for count in counts.values())


def test_the_api_reads_everything(placed):
    with reading.machine_at(placed):
        counts = reading.read_experiment(placed)
    assert all(count > 0 for count in counts.values()), counts


def test_no_item_of_a_set_is_listed_as_unreadable(placed):
    """Every committed set is a finished experiment this Detail reads whole: if the
    unreadable-items listing names anything in one, either a reader has started refusing
    files it wrote, or the listing reads a file its own way."""
    from detail.api.experiment import Experiment

    with reading.machine_at(placed):
        for config in sorted(placed.rglob("config.yaml")):
            if config.parent.parent.name != "workspace":
                continue
            entries = Experiment.open(config.parent).unreadable_entries()
            assert entries == [], [(e.kind, e.id, e.path, e.detail) for e in entries]


def test_a_file_no_probe_covers_is_named(placed, tmp_path):
    root = place.place_set(placed.name, tmp_path / "copy")
    stray = root / reading.EXPERIMENT / "analysis" / "new_kind.bin"
    stray.write_bytes(b"x")
    cover = probes.cover(root)
    assert [path for path, claims in cover.items() if not claims] == [
        stray.relative_to(root).as_posix()
    ]


def test_a_file_its_reader_refuses_fails_naming_it(placed, tmp_path):
    root = place.place_set(placed.name, tmp_path / "copy")
    record = sorted(
        (root / reading.EXPERIMENT / "comparisons").glob("*/comparison.yaml")
    )[0]
    record.write_text("schema_version: 1\nid: [unclosed\n", encoding="utf-8")
    relative = record.relative_to(root).as_posix()
    with reading.machine_at(root):
        with pytest.raises(
            ValueError, match=f"comparison: {relative} could not be read"
        ):
            probes.read_all(root)
