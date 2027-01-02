"""A piece keeps the identity of each GPU it was given (``DESIGN_PLAN.md`` §6
*`queue.json`*, a piece; *How a piece gets its GPUs*).

**The class: a thing given at one moment, described by a look taken at another.** The
job queue's scheduler gives a piece its GPUs from one reading of the computer's GPUs,
and the piece's worker is started later: by the scheduler in a later tick, or by the
run's coordinator, a process that takes a second or more to come up. ``queue.json`` kept
only the GPUs' numbers on the piece. Whoever started the worker looked each number up
again, in the rows of the scheduler's latest reading, to get the uuid the worker is
pinned by, and left out a number those rows did not hold.

**How it hid.** Nothing is wrong at either line. The give is right, and the lookup is
right for as long as the driver answers, which is every test and nearly every tick. A
reading that fails between the give and the start (the driver does not answer for a
moment, a GPU drops out of the list) has no rows, so the grant was built with no GPU
and said nothing. The worker then started with neither ``CUDA_VISIBLE_DEVICES`` nor
``DETAIL_GPUS`` while the queue's file said the piece had GPU 0, and an empty grant
does not mean "no GPU" to a worker. It means "nothing was given", and the worker
goes by what its run asked for (``gpus.devices_for``):

- a run on any free GPU failed: "this job asks for any free GPU but was given none";
- **a run that names GPUs 0 and 1, and was given GPU 0 because GPU 1 was another
  run's or another program's, loaded on both**: every GPU the run may use, not the
  one it was given;
- a run that names no GPU loaded on the first GPU it could see, whichever GPU the
  queue had given it.

Each worker saw every GPU of the computer, and its ``job.json`` recorded ``gpus: []``.

**The rule.** What is given is written down whole at the give, and read from there.

- The scheduler writes, with a piece's ``gpus`` (the numbers every scheduler counts by
  and a person is shown), its ``granted_gpus``: each GPU's number, uuid and name, from
  the reading it gave by. One function writes both, from one list
  (``scheduler._hold_gpus``), so the two cannot name different GPUs.
- A grant's GPUs are read off the piece in one function
  (``queue_store.granted_gpus``), which the scheduler and a coordinator's link both
  call, and which reads no reading. Nothing else in ``detail/`` builds a
  ``GrantedGpu``.
- A piece that lists a GPU and does not hold which GPU that is (a file a Detail from
  before this wrote, or one edited by hand) is refused at its start, with a reason.
  It is never started with no GPU.

Neither half has a behaviour that fails when it is broken on a computer whose driver
answers, so both are source scans here, each with its negative cases. The behaviour
itself, through a real scheduler and a real link, is in
``tests/executor/test_scheduler.py`` (*a piece keeps the identity of each GPU it was
given*), and every look of the combination tests asserts that a piece's two members
name the same GPUs (``tests/queue_combinations.py``).

**The same class inside a worker.** The number a worker records for a part
(``gpus.recorded_number``) is found by uuid in a reading the worker takes. Where that
reading failed, it fell back to the process's own count, so a part that ran on GPU 3,
the one GPU given, was recorded on GPU 0. The number came with the grant
(``DETAIL_GPUS``, in the order of the process's devices), and is read from there
(``tests/core/test_gpus.py``).

**Where it stops.** The *name* in ``job.json``'s ``gpus`` (``gpus.job_gpus``) is still
the name a reading taken by the worker has for the number, and empty when the GPUs
cannot be read: a worker's environment carries the number and the uuid of each GPU
and no name, and a name decides nothing. And nothing compares the uuid a piece holds
with a later reading: what a number that names another uuid by then should mean for
a piece that is still at work is not decided (``DESIGN_PLAN.md`` §6).
"""

from __future__ import annotations

import ast
import textwrap
from pathlib import Path

import pytest

from detail.core import gpu_state
from detail.core.errors import GrantIdentityError
from detail.core.gpus import GrantedGpu
from detail.executor import scheduler
from detail.storage import queue_store

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PACKAGE = _REPO_ROOT / "detail"
_SCHEDULER = "detail/executor/scheduler.py"
_STORE = "detail/storage/queue_store.py"
#: The one function that writes which GPUs a piece has, and the one that reads a
#: grant's GPUs off a piece.
_WRITER = "_hold_gpus"
_READER = "granted_gpus"
_NUMBERS = "gpus"
_IDENTITY = queue_store.GRANTED_GPUS
#: The name the identity member's key is bound to, for code that does not spell it.
_IDENTITY_NAME = "GRANTED_GPUS"
#: What holds the scheduler's latest reading under the same key as a piece's numbers:
#: the top of ``queue.json``. A write of ``gpus`` there is no write of a piece's.
_THE_TOP = {"queue", "self.queue"}
#: The calls of a dict that write a key.
_WRITING_CALLS = {"setdefault", "update", "pop"}


def _key(node: ast.expr | None) -> str | None:
    """The member a subscript or an argument names, when it is one of the two."""
    if isinstance(node, ast.Constant) and node.value in (_NUMBERS, _IDENTITY):
        return node.value
    named = node.attr if isinstance(node, ast.Attribute) else None
    named = node.id if isinstance(node, ast.Name) else named
    return _IDENTITY if named == _IDENTITY_NAME else None


def _keys_written(node: ast.AST) -> list[tuple[str, str]]:
    """``(what holds it, member)`` for each of the two members ``node`` writes: an
    assignment to a subscript, a ``del`` of one, or a call of a dict that writes."""
    targets: list[ast.expr] = []
    if isinstance(node, ast.Assign):
        targets = list(node.targets)
    elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
        targets = [node.target]
    elif isinstance(node, ast.Delete):
        targets = list(node.targets)
    found = []
    for target in targets:
        for each in target.elts if isinstance(target, ast.Tuple) else [target]:
            if isinstance(each, ast.Subscript) and _key(each.slice) is not None:
                found.append((ast.unparse(each.value), _key(each.slice)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr in _WRITING_CALLS:
            holder = ast.unparse(node.func.value)
            keys = [_key(arg) for arg in node.args[:1]]
            keys += [k.arg for k in node.keywords if k.arg in (_NUMBERS, _IDENTITY)]
            for arg in node.args[:1]:
                if isinstance(arg, ast.Dict):
                    keys += [_key(key) for key in arg.keys]
            found += [(holder, key) for key in keys if key is not None]
    return found


def piece_gpu_writes(source: str) -> list[tuple[str, str, int]]:
    """``(function, member, line)`` for each write in ``source`` of a piece's ``gpus``
    or ``granted_gpus``. A write of ``gpus`` at the top of the queue's file (the
    scheduler's reading) is none."""
    found = []

    def visit(node: ast.AST, function: str) -> None:
        for child in ast.iter_child_nodes(node):
            inside = function
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                inside = child.name
            for holder, key in _keys_written(child):
                if key == _NUMBERS and holder in _THE_TOP:
                    continue
                found.append((function, key, child.lineno))
            visit(child, inside)

    visit(ast.parse(source), "<module>")
    return sorted(found)


def grants_built(source: str) -> list[tuple[str, int]]:
    """``(function, line)`` for each ``GrantedGpu(...)`` built in ``source``."""
    found = []

    def visit(node: ast.AST, function: str) -> None:
        for child in ast.iter_child_nodes(node):
            inside = function
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                inside = child.name
            if isinstance(child, ast.Call):
                called = child.func
                name = called.attr if isinstance(called, ast.Attribute) else None
                name = called.id if isinstance(called, ast.Name) else name
                if name == GrantedGpu.__name__:
                    found.append((function, child.lineno))
            visit(child, inside)

    visit(ast.parse(source), "<module>")
    return sorted(found)


def _package_sources() -> dict[str, str]:
    return {
        path.relative_to(_REPO_ROOT).as_posix(): path.read_text(encoding="utf-8-sig")
        for path in sorted(_PACKAGE.rglob("*.py"))
    }


# --- one place writes which GPUs a piece has ------------------------------------------- #
def test_one_function_writes_a_pieces_gpus_and_their_identity_together():
    sources = _package_sources()
    assert _SCHEDULER in sources and _STORE in sources  # the scan reads the package
    # The identity, anywhere in the package: only the scheduler writes the queue's file
    # (``test_scheduler_seam``), and a write elsewhere would be a second truth.
    identity = {
        path: found
        for path, source in sources.items()
        if (_IDENTITY in source or _IDENTITY_NAME in source)
        and (found := piece_gpu_writes(source))
    }
    assert list(identity) == [_SCHEDULER], identity
    # In the scheduler, every write of either member is in the one function, which
    # writes both.
    writes = piece_gpu_writes(sources[_SCHEDULER])
    assert {function for function, _key, _line in writes} == {_WRITER}, writes
    assert sorted(key for _function, key, _line in writes) == [_NUMBERS, _IDENTITY]


@pytest.mark.parametrize(
    ("write", "member"),
    [
        ('piece["gpus"] = given', _NUMBERS),
        ('piece["granted_gpus"] = rows', _IDENTITY),
        ("piece[queue_store.GRANTED_GPUS] = rows", _IDENTITY),
        ("piece[GRANTED_GPUS] = rows", _IDENTITY),
        ('piece["gpus"] += [3]', _NUMBERS),
        ('piece.setdefault("gpus", [])', _NUMBERS),
        ('piece.setdefault("granted_gpus", [])', _IDENTITY),
        ("piece.update(gpus=[])", _NUMBERS),
        ('piece.update({"granted_gpus": []})', _IDENTITY),
        ('piece.pop("gpus", None)', _NUMBERS),
        ('del piece["granted_gpus"]', _IDENTITY),
        ('piece["pid"], piece["gpus"] = None, []', _NUMBERS),
        ('step["pieces"][0]["gpus"] = []', _NUMBERS),
    ],
)
def test_the_scan_would_catch_each_other_way_to_write_a_pieces_gpus(write, member):
    in_a_function = f"def cut_off(piece, step):\n{textwrap.indent(write, '    ')}\n"
    assert piece_gpu_writes(in_a_function) == [("cut_off", member, 2)]


def test_the_scan_passes_a_read_of_a_piece_and_a_write_of_the_reading():
    passed = (
        "def _take_reading(self, queue, piece):\n"
        '    self.queue["gpus"] = rows\n'
        '    queue.setdefault("gpus", [])\n'
        '    listed = piece.get("gpus")\n'
        '    held = piece["granted_gpus"]\n'
        '    piece["pid"] = None\n'
        '    return [row["index"] for row in piece.get(queue_store.GRANTED_GPUS)]\n'
    )
    assert piece_gpu_writes(passed) == []


def _gpu(index: int, uuid: str, name: str = "NVIDIA RTX A6000") -> gpu_state.GpuState:
    return gpu_state.GpuState(
        index=index,
        uuid=uuid,
        name=name,
        memory_total_bytes=0,
        memory_used_bytes=0,
        display_memory_bytes=None,
        compute_processes=(),
    )


def test_the_one_place_writes_both_members_from_one_list_and_empties_both():
    piece = {"key": "job"}
    scheduler._hold_gpus(piece, [_gpu(3, "GPU-c"), _gpu(1, "GPU-a")])
    assert piece == {
        "key": "job",
        "granted_gpus": [
            {"index": 3, "uuid": "GPU-c", "name": "NVIDIA RTX A6000"},
            {"index": 1, "uuid": "GPU-a", "name": "NVIDIA RTX A6000"},
        ],
        "gpus": [3, 1],
    }
    # What is read back is what was given, in the order given.
    assert queue_store.granted_gpus(piece) == (
        GrantedGpu(3, "GPU-c", "NVIDIA RTX A6000"),
        GrantedGpu(1, "GPU-a", "NVIDIA RTX A6000"),
    )
    scheduler._hold_gpus(piece, [])
    assert (piece["gpus"], piece["granted_gpus"]) == ([], [])
    assert queue_store.granted_gpus(piece) == ()


# --- a grant is read off the piece, in one place --------------------------------------- #
def test_a_grant_is_built_only_from_what_its_piece_holds():
    built = {
        path: found
        for path, source in _package_sources().items()
        if GrantedGpu.__name__ in source and (found := grants_built(source))
    }
    assert list(built) == [_STORE], built
    assert {function for function, _line in built[_STORE]} == {_READER}
    # And that function is handed the piece alone: it has no reading to look in.
    tree = ast.parse((_REPO_ROOT / _STORE).read_text(encoding="utf-8-sig"))
    (reader,) = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == _READER
    ]
    assert [arg.arg for arg in reader.args.args] == ["piece"]
    called = {
        node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
        for node in ast.walk(reader)
        if isinstance(node, ast.Call)
        and isinstance(node.func, (ast.Attribute, ast.Name))
    }
    assert not called & {"read_queue", "read_gpus", "_read_queue_file"}, called


@pytest.mark.parametrize(
    "built",
    [
        'GrantedGpu(index=number, uuid=rows[number]["uuid"], name="")',
        "gpus.GrantedGpu(number, row['uuid'], row['name'])",
        "[\n    GrantedGpu(n, u, '')\n    for n, u in found\n]",
    ],
)
def test_the_scan_would_catch_a_grant_built_from_a_later_reading(built):
    in_a_function = f"def grant(self, piece):\n    return {built}\n"
    ((function, _line),) = grants_built(in_a_function)
    assert function == "grant"
    assert grants_built("def grant(piece):\n    return Grant(gpus=held)\n") == []


# --- what the reader makes of a piece --------------------------------------------------- #
_ROW = {"index": 0, "uuid": "GPU-a", "name": "NVIDIA RTX A6000"}


@pytest.mark.parametrize(
    "piece",
    [
        {"key": "job"},  # a piece no scheduler has filled in yet
        {"key": "job", "gpus": [], "granted_gpus": []},
        {"key": "job", "gpus": []},  # written before the identity was kept
        {"key": "job", "gpus": None, "granted_gpus": None},
    ],
)
def test_a_piece_that_was_given_no_gpu_has_an_empty_grant(piece):
    assert queue_store.granted_gpus(piece) == ()


def test_the_mps_gpu_of_a_mac_is_read_like_any_other():
    mps = {"index": 0, "uuid": "mps", "name": "Apple GPU"}
    piece = {"key": "job", "gpus": [0], "granted_gpus": [mps]}
    assert queue_store.granted_gpus(piece) == (GrantedGpu(0, "mps", "Apple GPU"),)


@pytest.mark.parametrize(
    ("piece", "numbers"),
    [
        # As a Detail from before the identity was kept wrote it.
        ({"key": "recording_001", "gpus": [0]}, "GPU 0"),
        ({"key": "recording_001", "gpus": [0], "granted_gpus": []}, "GPU 0"),
        ({"key": "recording_001", "gpus": [0, 1], "granted_gpus": [_ROW]}, "GPU 0, 1"),
        # Another GPU than the one listed.
        ({"key": "recording_001", "gpus": [1], "granted_gpus": [_ROW]}, "GPU 1"),
        # A row that does not say which GPU it is.
        (
            {"key": "recording_001", "gpus": [0], "granted_gpus": [{"index": 0}]},
            "GPU 0",
        ),
        (
            {
                "key": "recording_001",
                "gpus": [0],
                "granted_gpus": [{**_ROW, "uuid": ""}],
            },
            "GPU 0",
        ),
        ({"key": "recording_001", "gpus": [0], "granted_gpus": "GPU-a"}, "GPU 0"),
    ],
)
def test_a_piece_that_lists_a_gpu_without_its_identity_is_refused(piece, numbers):
    with pytest.raises(GrantIdentityError) as refused:
        queue_store.granted_gpus(piece)
    assert str(refused.value) == (
        f"the queue lists {numbers} for recording_001 and does not hold which GPUs "
        "those are, so nothing was started on them. Start the run again."
    )


def test_an_identity_the_numbers_do_not_list_is_refused_too():
    """The two members name different GPUs the other way round: nothing is counted as
    taken for the piece, so a worker started on what the identity names would be on a
    GPU the scheduler may give to another piece."""
    piece = {"key": "job", "gpus": [], "granted_gpus": [_ROW]}
    with pytest.raises(GrantIdentityError, match="lists no GPU for job and holds"):
        queue_store.granted_gpus(piece)
