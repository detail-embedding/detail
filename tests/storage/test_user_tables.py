"""A user table is written whole and atomically, and its edits are serialized (#149).

**The class:** a CSV table that several windows or processes read and edit, rewritten in place
with ``open(path, "w")``. ``"w"`` empties the file before the first row goes in, so a reader
mid-write counts no rows or some of them; and two read-modify-writes with nothing ordering
them each write back the table they read, so the second drops the first one's change. The
experiment's recordings table, ``metadata.csv``, was such a table: every cell edit, import and
new recording rewrote it that way.

``tests/pipeline/test_atomic_write_seam.py`` catches the first half by reading the source (a
``csv.writer`` into a truncating open that is never ``atomic.replace``'s source). No source
scan can see the second half, a missing lock, so the tests here run the race: writers and
readers on threads, which hold separate file descriptors and so contend for the lock the way
two processes do.

**The read side, on Windows.** A table replaced by a file move is exposed to a concurrent
``open`` there: ``core/atomic.py`` says the read must retry as well as the replace. The first
version of this fix left both readers of these tables (``importers/_csv_common.read_user_csv``,
which reads ``metadata.csv``, and ``spatial.read_keyframes``) on a bare ``open``, where the old
in-place write had never refused a reader. POSIX never refuses, so no run on Linux can show it;
:func:`test_every_reader_of_a_replaced_table_retries` reads the source instead.
"""

import ast
import csv
import threading
from pathlib import Path

import pytest

import detail
from detail.storage import experiment as experiment_store
from detail.storage import metadata as md
from detail.storage import user_tables

_ROWS = 500


def _rows_in(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return sum(1 for _ in csv.reader(f)) - 1


def test_write_table_writes_header_then_rows_and_leaves_no_temporary_file(tmp_path):
    path = tmp_path / "t.csv"
    user_tables.write_table(path, ["a", "b"], [["1", "x,y"], [2, ""]])
    with open(path, newline="", encoding="utf-8-sig") as f:
        assert list(csv.reader(f)) == [["a", "b"], ["1", "x,y"], ["2", ""]]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["t.csv"]


def test_a_failed_write_keeps_the_old_table_and_removes_its_temporary_file(tmp_path):
    path = tmp_path / "t.csv"
    user_tables.write_table(path, ["a"], [["old"]])

    def rows():
        yield ["new"]
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        user_tables.write_table(path, ["a"], rows())
    with open(path, newline="", encoding="utf-8-sig") as f:
        assert list(csv.reader(f)) == [["a"], ["old"]]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["t.csv"]


def test_the_lock_is_a_sibling_named_for_the_table(tmp_path):
    assert user_tables.lock_path(tmp_path / "metadata.csv") == (
        tmp_path / "metadata.csv.lock"
    )


def test_a_reader_never_sees_the_recordings_table_part_written(tmp_path):
    proj = experiment_store.create_experiment(tmp_path, "p")
    md.write_metadata(
        proj,
        ["animal_id"],
        {f"recording_{i:05d}": {"animal_id": "M"} for i in range(_ROWS)},
    )
    stop = threading.Event()
    seen = []

    def edit():
        n = 0
        while not stop.is_set():
            md.upsert_row(proj, "recording_00000", {"animal_id": str(n)})
            n += 1

    writer = threading.Thread(target=edit)
    writer.start()
    try:
        for _ in range(100):
            seen.append(len(md.read_metadata(proj)))
    finally:
        stop.set()
        writer.join()
    short = [n for n in seen if n != _ROWS]
    assert (
        not short
    ), f"a reader saw {len(short)} part-written tables, e.g. {short[:5]} rows"


def _new_rows(proj):
    return len(md.read_metadata(proj)) - 100


def _new_columns(proj):
    return len(md.columns(proj))


@pytest.mark.parametrize(
    "edit, count",
    [
        (
            lambda proj, i, k: md.upsert_row(proj, f"r_{i}_{k}", {"w": str(i)}),
            _new_rows,
        ),
        (lambda proj, i, k: md.add_column(proj, f"column_{i}_{k}"), _new_columns),
    ],
    ids=["upsert_row", "add_column"],
)
def test_two_writers_never_drop_each_others_change(tmp_path, edit, count):
    proj = experiment_store.create_experiment(tmp_path, "p")
    md.write_metadata(proj, [], {f"seed_{i}": {} for i in range(100)})
    writers, edits = 3, 15

    def run(i):
        for k in range(edits):
            edit(proj, i, k)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(writers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert count(proj) == writers * edits


def test_an_import_holds_the_lock_once_and_merges_every_row(tmp_path):
    # apply_import used to call add_column and upsert_row per row; under a lock that is not
    # re-entrant, calling them inside one held lock would deadlock, so it edits in memory.
    proj = experiment_store.create_experiment(tmp_path, "p")
    md.upsert_row(proj, "recording_001", {"animal_id": "M001"})
    md.upsert_row(proj, "recording_002")
    md.apply_import(
        proj,
        ["dose", "sex"],
        [
            ("recording_001", {"dose": "0.5", "sex": ""}),
            ("recording_002", {"dose": "1"}),
        ],
    )
    assert md.read_metadata(proj) == {
        "recording_001": {"animal_id": "M001", "dose": "0.5", "sex": ""},
        "recording_002": {"animal_id": "", "dose": "1", "sex": ""},
    }
    assert md.columns(proj) == ["animal_id", "dose", "sex"]


def test_an_import_that_changes_nothing_writes_nothing(tmp_path):
    proj = experiment_store.create_experiment(tmp_path, "p")
    md.apply_import(proj, [], [])
    assert not md.metadata_path(proj).exists()
    md.upsert_row(proj, "recording_001", {"dose": "0.5"})
    before = md.metadata_path(proj).stat().st_mtime_ns
    md.apply_import(proj, ["dose"], [("recording_001", {"dose": ""})])
    md.apply_import(proj, ["dose"], [("recording_001", {"dose": "0.5"})])
    assert md.metadata_path(proj).stat().st_mtime_ns == before


# --- the read side: a table replaced by a move is read with the Windows retry ---------- #
_PKG = Path(detail.__file__).parent
#: Readers of a table ``write_table`` replaces, outside the modules that write it: the module,
#: and the functions in it on that read path (the rest of ``_csv_common`` reads files a user
#: hands to an importer, which nothing replaces).
_READERS_ELSEWHERE = {"importers/_csv_common.py": {"read_user_csv", "_read_cells"}}


def _is_retry(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "retry_on_lock"
    )


def _unretried_reads(tree: ast.AST, only: set[str] | None = None) -> list[int]:
    """Lines of a read-mode ``open(...)`` in a function no ``retry_on_lock`` call runs.

    A function counts as retried when it is passed to ``retry_on_lock`` by name, or called
    from a lambda that is.
    """
    retried = set()
    for node in ast.walk(tree):
        if not (_is_retry(node) and node.args):
            continue
        arg = node.args[0]
        if isinstance(arg, ast.Lambda):
            arg = arg.body.func if isinstance(arg.body, ast.Call) else arg.body
        if isinstance(arg, ast.Name):
            retried.add(arg.id)
    found = []
    for func in ast.walk(tree):
        if not isinstance(func, ast.FunctionDef) or func.name in retried:
            continue
        if only is not None and func.name not in only:
            continue
        for node in ast.walk(func):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "open"
            ):
                continue
            mode = node.args[1] if len(node.args) > 1 else None
            mode = next((k.value for k in node.keywords if k.arg == "mode"), mode)
            text = mode.value if isinstance(mode, ast.Constant) else "r"
            if not set(text) & set("wax+"):
                found.append(node.lineno)
    return found


def _table_modules() -> list[tuple[Path, set[str] | None]]:
    writers = [
        (path, None)
        for path in sorted(_PKG.rglob("*.py"))
        if "user_tables.write_table(" in path.read_text(encoding="utf-8-sig")
    ]
    return writers + [(_PKG / rel, only) for rel, only in _READERS_ELSEWHERE.items()]


def test_every_reader_of_a_replaced_table_retries():
    modules = _table_modules()
    paths = [path for path, _ in modules]
    assert _PKG / "storage" / "metadata.py" in paths
    assert _PKG / "storage" / "spatial.py" in paths
    offenders = [
        f"detail/{path.relative_to(_PKG).as_posix()}:{line}"
        for path, only in modules
        for line in _unretried_reads(
            ast.parse(path.read_text(encoding="utf-8-sig")), only
        )
    ]
    assert not offenders, (
        "a table write_table replaces is read through core.atomic.retry_on_lock — on "
        "Windows an open during the move fails:\n" + "\n".join(offenders)
    )


def test_the_read_scan_catches_a_bare_open_and_passes_a_retried_one():
    bare = "def read(path):\n    with open(path, encoding='utf-8-sig') as f:\n        return f.read()\n"
    assert _unretried_reads(ast.parse(bare)) == [2]
    retried = (
        bare + "def load(path):\n    return atomic.retry_on_lock(lambda: read(path))\n"
    )
    assert _unretried_reads(ast.parse(retried)) == []
    written = "def write(path):\n    with open(path, 'w', encoding='utf-8') as f:\n        f.write('')\n"
    assert _unretried_reads(ast.parse(written)) == []
