"""Only the scheduler writes ``queue.json``, and the scheduler runs no module's code
(``DESIGN_PLAN.md`` §6 *The job queue*, rules 2 and 4).

Two classes, each invisible to a behaviour test:

- **A second writer of ``queue.json``.** Every other process asks the scheduler by
  writing a request file. A function elsewhere that wrote the file itself would work in
  every test of it, and in use would lose whatever the scheduler wrote in the same
  moment: a GPU given twice, an entry that comes back. So no call of the record doorway
  that writes names the format ``queue_file`` outside ``executor/scheduler.py``, and
  there it is one call, in the function the table of formats names as the writer.
- **A scheduler that imports a pipeline module.** It starts every run from the run's
  own copy of the code, so its own version must not matter to a run. One import under
  ``detail.pipeline`` registers that copy's modules in the scheduler's process, and
  from then on it could check or record with code no run chose. Nothing fails when
  that happens. So a fresh interpreter imports the scheduler and says what it loaded,
  and the scheduler's source never names ``import_runner_modules``.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from detail.core import formats

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PACKAGE = _REPO_ROOT / "detail"
_SCHEDULER = "detail/executor/scheduler.py"
_FORMAT = "queue_file"
#: The record doorway's calls that write a file, in ``storage/records.py`` and
#: ``core/records.py``.
_WRITERS = {
    "write_record",
    "save_record",
    "update_record",
    "create_record_exclusive",
    "create_record_whole",
}
_FORBIDDEN_NAME = "import_runner_modules"
_FORBIDDEN_PACKAGE = "detail.pipeline"


def _text_constants(tree: ast.AST) -> dict[str, str]:
    """Each module-level name bound to a string: ``_QUEUE_FORMAT = "queue_file"``."""
    found = {}
    for node in getattr(tree, "body", []):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            if isinstance(node.value.value, str):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        found[target.id] = node.value.value
    return found


def queue_file_writes(source: str) -> list[tuple[str, int]]:
    """``(function, line)`` for each call in ``source`` that writes a record of the
    format ``queue_file``: a doorway call that writes, whose format (the second
    argument, or ``format=``) is the text itself or a module-level name bound to it."""
    tree = ast.parse(source)
    constants = _text_constants(tree)

    def is_the_format(node: ast.expr | None) -> bool:
        if isinstance(node, ast.Constant):
            return node.value == _FORMAT
        return isinstance(node, ast.Name) and constants.get(node.id) == _FORMAT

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
                named = [k.value for k in child.keywords if k.arg == "format"]
                given = child.args[1] if len(child.args) > 1 else None
                if name in _WRITERS and any(map(is_the_format, [given, *named])):
                    found.append((function, child.lineno))
            visit(child, inside)

    visit(tree, "<module>")
    return sorted(found)


def _package_sources() -> dict[str, str]:
    return {
        path.relative_to(_REPO_ROOT).as_posix(): path.read_text(encoding="utf-8-sig")
        for path in sorted(_PACKAGE.rglob("*.py"))
    }


def test_only_the_scheduler_writes_the_queue_file_and_in_one_place():
    sources = _package_sources()
    assert "detail/storage/queue_store.py" in sources  # the scan reads the package
    # Only a file that holds the format's name can name it in a call.
    writes = {
        path: found
        for path, source in sources.items()
        if _FORMAT in source and (found := queue_file_writes(source))
    }
    assert list(writes) == [_SCHEDULER], writes
    ((function, _line),) = writes[_SCHEDULER]
    # The one the table of formats names, so the two cannot drift apart.
    assert formats.get(_FORMAT).writer == f"detail.executor.scheduler:{function}"


@pytest.mark.parametrize(
    "source",
    [
        'records.write_record(path, "queue_file", queue)',
        'write_record(folder / "queue.json", "queue_file", body)',
        '_FORMAT = "queue_file"\nrecords.write_record(path, _FORMAT, queue)',
        'records.save_record(path, "queue_file", queue)',
        'records.update_record(path, "queue_file", change)',
        '_core.create_record_exclusive(path, "queue_file", body)',
        'records.create_record_whole(path, "queue_file", body)',
        'records.write_record(path, format="queue_file", body=queue)',
        'records.write_record(\n    path,\n    "queue_file",\n    queue,\n)',
    ],
)
def test_the_scan_would_catch_each_way_to_write_the_queue_file(source):
    # A name for the format is bound at the top of the module, as the store binds its.
    bound, _, call = source.rpartition('_FORMAT = "queue_file"\n')
    top = '_FORMAT = "queue_file"\n' if _ else ""
    in_a_function = f"{top}def pause(queue):\n{textwrap.indent(call, '    ')}\n"
    assert not bound
    assert queue_file_writes(in_a_function) == [("pause", 3 if top else 2)]


def test_the_scan_passes_a_reader_and_a_writer_of_another_format():
    readers = (
        '_QUEUE_FORMAT = "queue_file"\n'
        "def read_queue():\n"
        "    return records.read_record(path, _QUEUE_FORMAT)\n"
        "def send_request(kind):\n"
        '    records.write_record(path, "queue_request", body)\n'
        '    records.parse_record(path, "queue_file")\n'
    )
    assert queue_file_writes(readers) == []


# --- the scheduler runs no module's code ----------------------------------------------- #
def pipeline_modules(loaded: list[str]) -> list[str]:
    """The modules of ``loaded`` that are pipeline modules."""
    return sorted(
        name
        for name in loaded
        if name == _FORBIDDEN_PACKAGE or name.startswith(_FORBIDDEN_PACKAGE + ".")
    )


def _loaded_by(statement: str) -> list[str]:
    """Every ``detail`` module a fresh interpreter has loaded after ``statement``."""
    code = (
        "import json, sys\n"
        f"{statement}\n"
        "print(json.dumps(sorted(m for m in sys.modules if m.startswith('detail'))))\n"
    )
    inherited = os.environ.get("PYTHONPATH", "")
    env = {**os.environ, "PYTHONPATH": str(_REPO_ROOT) + os.pathsep + inherited}
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        env=env,
        timeout=120,
    )
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def test_importing_the_scheduler_loads_no_pipeline_module():
    loaded = _loaded_by("import detail.executor.scheduler")
    assert "detail.executor.scheduler" in loaded and "detail.executor.local" in loaded
    assert pipeline_modules(loaded) == []


def test_the_check_would_catch_a_pipeline_module():
    loaded = [
        "detail.executor.scheduler",
        "detail.pipeline",
        "detail.pipeline.tracking",
    ]
    assert pipeline_modules(loaded) == ["detail.pipeline", "detail.pipeline.tracking"]
    assert pipeline_modules(["detail.pipelines", "detail.core.pipeline"]) == []
    # And through a real interpreter: a module that is one is seen as one.
    assert pipeline_modules(_loaded_by("import detail.pipeline")) != []


def names_runner_imports(source: str) -> list[int]:
    """The lines of ``source`` that name ``import_runner_modules``: a call, an import
    or a reference of any spelling."""
    lines = []
    for node in ast.walk(ast.parse(source)):
        named = (
            (isinstance(node, ast.Name) and node.id == _FORBIDDEN_NAME)
            or (isinstance(node, ast.Attribute) and node.attr == _FORBIDDEN_NAME)
            or (
                isinstance(node, ast.ImportFrom)
                and any(alias.name == _FORBIDDEN_NAME for alias in node.names)
            )
        )
        if named:
            lines.append(node.lineno)
    return sorted(set(lines))


def test_the_scheduler_never_imports_a_runs_runner_modules():
    source = (_REPO_ROOT / _SCHEDULER).read_text(encoding="utf-8-sig")
    assert "class Scheduler" in source  # the file the scan means
    assert names_runner_imports(source) == []


@pytest.mark.parametrize(
    "source",
    [
        "from detail.executor.runners import import_runner_modules",
        "runners.import_runner_modules(entry['launch']['runner_modules'])",
        "load = import_runner_modules",
        "import_runner_modules(modules)",
    ],
)
def test_the_scan_would_catch_a_scheduler_that_imports_runner_modules(source):
    assert names_runner_imports(source) == [1]
