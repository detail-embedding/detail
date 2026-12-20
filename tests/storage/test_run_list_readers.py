"""A recording's run lists and streams are read through one accessor.

**The class.** *A reader that takes a list of entries straight from a record's mapping,
past the check that says which entries this Detail can use.* ``recording.yaml`` holds five
run lists and ``streams``. Each entry is checked on its own
(``storage/recording.run_entries``, ``DESIGN_PLAN.md`` §3 *One unreadable item stays
small*): one this Detail cannot use (not a mapping, or a pre-release form) costs that run
or that stream, and is listed as unreadable. A reader that does
``recording.get("tracking_runs", [])`` gets the refused entry with the rest and uses it,
which is the silent misread the check exists to stop.

**How it hid.** About fifty places in thirteen modules read these lists from the mapping.
Every one of them is correct on every file this Detail wrote, so no behavioural test can
tell an accessor call from a direct read.

**The rule.** Outside ``storage/recording.py`` (the accessor and the writers) no module
reads one of these lists from a mapping: not by ``.get("tracking_runs")``, not by
``["tracking_runs"]``, and not by ``.get(module.runs_key)``. A mapping that is not a
recording's record but uses the same key (a keypoint teacher's ``tracking_runs``) is
listed in ``NOT_A_RECORDING`` with what it is, and an entry that excuses nothing fails.

**Where the scan stops.** It sees a key it can read: a literal, or a name or attribute
called ``runs_key``. A read through any other variable is not seen. A check that must see
every entry (a name already taken, a run that depends on something) reads
``recording_store.every_entry``: reading it through ``run_entries`` is the inverse bug,
guarded by ``tests/api/test_unreadable_entries.py``. So does a writer that walks a list to
find the entry it changes (``Recording._reserve_run`` and ``_set_run_status``,
``set_run_status``, the stream writers): ``every_entry`` passes over an entry that is not
a mapping, where a bare ``entry.get`` on one stopped the reconcile every open runs
(``test_an_entry_that_is_not_a_mapping_stops_no_writer``).
"""

from __future__ import annotations

import ast
import pathlib

import detail
from detail.storage import recording as recording_store

ROOT = pathlib.Path(detail.__file__).resolve().parent
LISTS = frozenset({*recording_store.RUN_LISTS, recording_store.STREAMS_LIST})

#: The accessor, its writers, and the table that names the lists.
OWNERS = frozenset({"storage/recording.py", "core/formats.py"})

#: ``(file, key) -> what the mapping is``, where it is not a recording's record.
NOT_A_RECORDING: dict[tuple[str, str], str] = {
    ("api/keypoint_distill.py", "tracking_runs"): (
        "a keypoint teacher's {recording: tracking run id}"
    ),
    ("pipeline/keypoint_dataset.py", "tracking_runs"): (
        "a keypoint teacher's {recording: tracking run id}"
    ),
    ("api/experiment.py", "tracking_runs"): (
        "a keypoint teacher's {recording: tracking run id}"
    ),
    ("api/experiment.py", "runs_key"): (
        "the reconcile's own table of modules, keyed by the list each one writes"
    ),
    ("storage/streams.py", "streams"): (
        "the stream writers: each edits the list inside update_recording, which carries "
        "a refused entry through; list_streams itself goes through the accessor"
    ),
}


def _key(node: ast.AST) -> str | None:
    """The list a subscript or ``.get`` argument names, or ``None``."""
    if isinstance(node, ast.Constant) and node.value in LISTS:
        return node.value
    name = node.attr if isinstance(node, ast.Attribute) else getattr(node, "id", "")
    return "runs_key" if name == "runs_key" else None


def direct_reads(source: str) -> list[tuple[int, str]]:
    """``(line, key)`` for each read of a run list or of ``streams`` from a mapping."""
    found = []
    for node in ast.walk(ast.parse(source)):
        key = None
        if isinstance(node, ast.Subscript):
            key = _key(node.slice)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("get", "setdefault", "pop")
            and node.args
        ):
            key = _key(node.args[0])
        if key is not None:
            found.append((node.lineno, key))
    return sorted(found)


def _findings() -> dict[tuple[str, str], list[int]]:
    out: dict[tuple[str, str], list[int]] = {}
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        if rel in OWNERS:
            continue
        for line, key in direct_reads(path.read_text(encoding="utf-8-sig")):
            out.setdefault((rel, key), []).append(line)
    return out


def test_no_module_reads_a_run_list_or_streams_from_the_mapping():
    offenders = [
        f"detail/{rel}:{line} reads {key!r}"
        for (rel, key), lines in _findings().items()
        if (rel, key) not in NOT_A_RECORDING
        for line in lines
    ]
    assert not offenders, (
        "read a recording's run list or streams through "
        "storage/recording.run_entries (or streams.list_streams), which leaves out an "
        "entry this Detail cannot use:\n  " + "\n  ".join(offenders)
    )


def test_every_exemption_still_excuses_a_read():
    found = _findings()
    stale = [f"{rel}: {key}" for rel, key in NOT_A_RECORDING if (rel, key) not in found]
    assert not stale, f"NOT_A_RECORDING entries that excuse nothing: {stale}"


def test_the_scan_catches_each_spelling():
    source = (
        "def f(data, module, recording):\n"
        "    a = data.get('tracking_runs', [])\n"
        "    b = data['detection_runs']\n"
        "    c = data.get(module.runs_key) or []\n"
        "    d = data.setdefault('streams', [])\n"
        "    e = recording_store.run_entries(data, 'tracking_runs')\n"  # the accessor
        "    f = recording.tracking_runs\n"  # the API property
        "    g = data.get('video', {})\n"  # another member
    )
    assert direct_reads(source) == [
        (2, "tracking_runs"),
        (3, "detection_runs"),
        (4, "runs_key"),
        (5, "streams"),
    ]


def test_the_accessor_uses_an_entry_with_an_unknown_member_and_leaves_out_a_non_entry():
    newer = {"id": "b", "from_the_future": 1}
    recording = {"tracking_runs": [{"id": "a"}, newer, "not a mapping"]}
    assert recording_store.run_entries(recording, "tracking_runs") == [
        {"id": "a"},
        newer,
    ]
