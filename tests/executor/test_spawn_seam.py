"""Every process of a run starts in one place, from the run's copy, and checks its copy
first (``DESIGN_PLAN.md`` §6 *A run keeps its code*).

The class: **a process of a run that starts some other way runs other code than its
run started with, and nothing fails.** A run keeps the code it was started with because
every one of its processes is started by ``local.start_detached`` from the run's copy,
and checks first thing that the copy is what it imported. Each of these would break that
without a failing behaviour test, since the run still works, on the installed code:

- a second place in ``detail/executor/`` that starts a Python, which would set neither
  the copy's interpreter, nor its folder on the path, nor the in-use file that keeps
  the copy;
- a ``code`` parameter given a default, so that a launch path which takes no copy can
  start a process anyway;
- a ``main`` that imports its runner modules, or holds its experiment, before it has
  asked whether it runs the copy, or that never asks.

What the scan reads as "starts a process", and as "names a Python", is in
:func:`process_starts` and :func:`python_references`. Nothing is started here, so the
file runs in the guard tier; the behaviour is in
``tests/executor/test_start_detached.py``.
"""

import ast
import functools
import inspect
from pathlib import Path

import pytest

from detail.executor import base
from detail.executor import local

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EXECUTOR = _REPO_ROOT / "detail" / "executor"
_LOCAL = "detail/executor/local.py"
_THE_ONE_START = (_LOCAL, "start_detached")

#: The modules whose calls start a process, and which of their functions do. Every call
#: of ``multiprocessing`` and of its submodules counts, whatever its name.
_STARTERS = {
    "subprocess": {
        "Popen",
        "run",
        "call",
        "check_call",
        "check_output",
        "getoutput",
        "getstatusoutput",
    },
    "os": {"system", "popen", "fork", "forkpty", "startfile"},
    "multiprocessing": set(),
    "concurrent.futures": {"ProcessPoolExecutor"},
}
_OS_FAMILIES = ("spawn", "exec", "posix_spawn")

#: The other process starts in ``detail/executor/``: where, how many, and what they run.
#: None runs a Python. A count, so one more in the same function is still caught.
_OTHER_STARTS = {
    # `taskkill /T /PID`, Windows' way to stop a process and its children.
    (_LOCAL, "_kill_tree", "subprocess.run"): 1,
    # `ps`, or PowerShell on Windows: reads one process's command line.
    (_LOCAL, "_is_our_worker", "subprocess.run"): 1,
}

#: The three modules a run's processes are, by the function each starts in.
_RUN_PROCESSES = ("worker.py", "coordinator.py", "distill_coordinator.py")
_GUARD = "start_run_process"
#: What a ``main`` may call before the guard: reading its own arguments, nothing else.
_BEFORE_THE_GUARD = {"Path", "SystemExit"}


def _dotted(node: ast.expr) -> str | None:
    """``a.b.c`` for a name or an attribute chain; ``None`` for anything else."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    return ".".join([node.id, *reversed(parts)])


def _is_starter_module(module: str | None) -> bool:
    return module in _STARTERS or (module or "").startswith("multiprocessing.")


def _starts_a_process(real: str) -> bool:
    """Whether the real dotted name of a call, ``subprocess.Popen``, starts a process."""
    module, _, function = real.rpartition(".")
    if real.startswith("multiprocessing."):
        return True
    if function in _STARTERS.get(module, ()):
        return True
    return module == "os" and function.startswith(_OS_FAMILIES)


def _imported_names(tree: ast.AST) -> dict[str, str]:
    """Each local name an import binds to a starter module or one of its functions, as
    the real dotted name: ``sp`` -> ``subprocess``, ``P`` -> ``subprocess.Popen``."""
    names = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _is_starter_module(alias.name):
                    # `import a.b` binds `a`; `import a.b as c` binds `c` to `a.b`.
                    bound = alias.asname or alias.name.split(".")[0]
                    names[bound] = alias.name if alias.asname else bound
        elif isinstance(node, ast.ImportFrom) and _is_starter_module(node.module):
            for alias in node.names:
                names[alias.asname or alias.name] = f"{node.module}.{alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module == "concurrent":
            for alias in node.names:
                if alias.name == "futures":
                    names[alias.asname or alias.name] = "concurrent.futures"
    return names


def _functions(tree: ast.AST) -> list[tuple[str, ast.AST]]:
    """``(name, node)`` of every function, and ``("<module>", tree)`` for the rest. A
    node inside a function is reported under the innermost function that holds it."""
    found = [("<module>", tree)]
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            found.append((node.name, node))
    return found


def _own_nodes(node: ast.AST):
    """The nodes of a function's (or the module's) body outside any nested function."""
    pending = list(ast.iter_child_nodes(node))
    while pending:
        child = pending.pop()
        yield child
        if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            pending.extend(ast.iter_child_nodes(child))


def process_starts(source: str) -> list[tuple[str, str]]:
    """``(function, call)`` for each call in ``source`` that starts a process.

    A call of ``subprocess`` (``Popen``, ``run``, ``call``, ``check_call``,
    ``check_output``), of ``os`` (``system``, ``popen``, ``fork``, ``startfile`` and
    every ``spawn*``, ``exec*`` and ``posix_spawn*``), anything of ``multiprocessing``,
    and ``ProcessPoolExecutor``. Told through the file's own imports, so
    ``import subprocess as sp`` and ``from subprocess import Popen`` are seen. ``call``
    is the real dotted name, ``subprocess.Popen``.
    """
    tree = ast.parse(source)
    names = _imported_names(tree)
    found = []
    for function, node in _functions(tree):
        for child in _own_nodes(node):
            if not isinstance(child, ast.Call):
                continue
            dotted = _dotted(child.func)
            if dotted is None:
                continue
            head, _, rest = dotted.partition(".")
            if head not in names:
                continue
            real = names[head] + (f".{rest}" if rest else "")
            # `multiprocessing.get_context("spawn").Pool(...)` is not a dotted name, but
            # the `get_context` call inside it is, and is found.
            if _starts_a_process(real):
                found.append((function, real))
    return sorted(found)


def python_references(source: str) -> list[tuple[str, str]]:
    """``(function, name)`` for each place ``source`` names a Python to run.

    ``module_command`` and ``interpreter`` (``core/child_python.py``, the only names
    for the running interpreter: ``tests/core/test_child_python.py``), and any
    ``.python`` or ``.executable`` attribute, which is how a copy's interpreter and
    ``sys``'s are read. An import of a name is not a use of it.
    """
    tree = ast.parse(source)
    found = []
    for function, node in _functions(tree):
        for child in _own_nodes(node):
            if isinstance(child, ast.Attribute) and child.attr in (
                "module_command",
                "interpreter",
                "python",
                "executable",
            ):
                found.append((function, child.attr))
            elif isinstance(child, ast.Name) and child.id in (
                "module_command",
                "interpreter",
            ):
                found.append((function, child.id))
    return sorted(found)


def unexpected_starts(
    starts: dict[str, list[tuple[str, str]]],
) -> list[tuple[str, str, str]]:
    """What ``starts`` (file -> :func:`process_starts`) holds beyond the one ``Popen``
    of ``start_detached`` and the counted other starts, and what it lacks of them."""
    expected = {(*_THE_ONE_START, "subprocess.Popen"): 1, **_OTHER_STARTS}
    counts: dict[tuple[str, str, str], int] = {}
    for path, found in starts.items():
        for function, call in found:
            key = (path, function, call)
            counts[key] = counts.get(key, 0) + 1
    return sorted(
        key
        for key in counts.keys() | expected.keys()
        if counts.get(key, 0) != expected.get(key, 0)
    )


def references_outside_the_one_start(
    references: dict[str, list[tuple[str, str]]],
) -> list[tuple[str, str, str]]:
    """Each ``(file, function, name)`` naming a Python outside ``start_detached``."""
    return sorted(
        (path, function, name)
        for path, found in references.items()
        for function, name in found
        if (path, function) != _THE_ONE_START
    )


@functools.cache
def _executor_sources() -> dict[str, str]:
    return {
        path.relative_to(_REPO_ROOT).as_posix(): path.read_text(encoding="utf-8-sig")
        for path in sorted(_EXECUTOR.rglob("*.py"))
    }


# --- one place starts a Python ------------------------------------------------------ #


def test_the_only_python_the_executor_starts_is_started_by_start_detached():
    sources = _executor_sources()
    starts = {path: process_starts(source) for path, source in sources.items()}
    # The scan reads the package: it sees the start that is there.
    assert ("start_detached", "subprocess.Popen") in starts[_LOCAL]
    assert unexpected_starts(starts) == []


def test_the_executor_names_a_python_only_in_start_detached():
    sources = _executor_sources()
    references = {path: python_references(source) for path, source in sources.items()}
    # Both are there to find: the command, and the copy's interpreter given to it.
    assert ("start_detached", "module_command") in references[_LOCAL]
    assert ("start_detached", "python") in references[_LOCAL]
    assert references_outside_the_one_start(references) == []


@pytest.mark.parametrize(
    "source, call",
    [
        ("import subprocess\nsubprocess.Popen(cmd)", "subprocess.Popen"),
        ("import subprocess as sp\nsp.Popen(cmd, env=env)", "subprocess.Popen"),
        ("from subprocess import Popen\nPopen(cmd)", "subprocess.Popen"),
        (
            "from subprocess import Popen as P\nproc = P(\n    cmd,\n)",
            "subprocess.Popen",
        ),
        ("import subprocess\nsubprocess.run([python, '-m', 'x'])", "subprocess.run"),
        ("import subprocess\nsubprocess.check_output(cmd)", "subprocess.check_output"),
        ("import os\nos.system('python -m detail.executor.worker')", "os.system"),
        ("import os\nos.execv(python, [python, '-m', 'x'])", "os.execv"),
        ("import os\nos.spawnv(os.P_NOWAIT, python, args)", "os.spawnv"),
        (
            "from os import posix_spawn\nposix_spawn(python, args, env)",
            "os.posix_spawn",
        ),
        (
            "import multiprocessing\nmultiprocessing.Process(target=work).start()",
            "multiprocessing.Process",
        ),
        (
            "import multiprocessing as mp\nmp.get_context('spawn').Pool(2)",
            "multiprocessing.get_context",
        ),
        (
            "from multiprocessing.pool import Pool\nPool(2)",
            "multiprocessing.pool.Pool",
        ),
        (
            "from concurrent.futures import ProcessPoolExecutor as Pool\nPool(2)",
            "concurrent.futures.ProcessPoolExecutor",
        ),
        (
            "import concurrent.futures\nconcurrent.futures.ProcessPoolExecutor(2)",
            "concurrent.futures.ProcessPoolExecutor",
        ),
    ],
)
def test_the_scan_would_catch_each_way_to_start_a_process(source, call):
    assert process_starts(source) == [("<module>", call)]


def test_the_scan_names_the_function_a_start_is_written_in():
    source = (
        "import subprocess\n"
        "def submit(job):\n"
        "    def start():\n"
        "        return subprocess.Popen(cmd)\n"
        "    subprocess.run(['ps'])\n"
        "    return start()\n"
    )
    assert process_starts(source) == [
        ("start", "subprocess.Popen"),
        ("submit", "subprocess.run"),
    ]


def test_the_scan_passes_calls_that_start_nothing():
    source = (
        "import os\nimport subprocess\n"
        "os.environ.get('X')\nos.path.join(a, b)\nos.kill(pid, 0)\n"
        "orchestrator.run()\nproc.wait(timeout=subprocess.TimeoutExpired)\n"
        "kwargs = {'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP}\n"
    )
    assert process_starts(source) == []


def test_the_table_would_catch_a_second_start_and_a_missing_one():
    popen = ("start_detached", "subprocess.Popen")
    others = [(function, call) for _path, function, call in _OTHER_STARTS]
    today = {_LOCAL: [popen, *others]}
    assert unexpected_starts(today) == []
    # A worker started beside `start_detached`, in the same file or another.
    submit = ("submit", "subprocess.Popen")
    assert unexpected_starts({_LOCAL: [*today[_LOCAL], submit]}) == [(_LOCAL, *submit)]
    other_file = "detail/executor/coordinator.py"
    assert unexpected_starts({**today, other_file: [popen]}) == [(other_file, *popen)]
    # A second start inside `start_detached` itself.
    assert unexpected_starts({_LOCAL: [*today[_LOCAL], popen]}) == [(_LOCAL, *popen)]
    # One more `subprocess.run` in a function that is allowed one.
    assert unexpected_starts({_LOCAL: [*today[_LOCAL], others[0]]}) == [
        (_LOCAL, *others[0])
    ]
    # The one start gone: the table is then describing nothing.
    assert unexpected_starts({_LOCAL: others}) == [(_LOCAL, *popen)]


@pytest.mark.parametrize(
    "source, name",
    [
        (
            "cmd = child_python.module_command('detail.executor.worker')",
            "module_command",
        ),
        (
            "from detail.core.child_python import module_command\nmodule_command('x')",
            "module_command",
        ),
        ("cmd = [child_python.interpreter(), '-m', 'x']", "interpreter"),
        ("cmd = [code.python, '-P', '-m', 'detail.executor.worker']", "python"),
        ("cmd = [sys.executable, '-m', 'x']", "executable"),
    ],
)
def test_the_scan_would_catch_each_way_to_name_a_python(source, name):
    assert python_references(source) == [("<module>", name)]
    found = {_LOCAL: [("submit", name)]}
    assert references_outside_the_one_start(found) == [(_LOCAL, "submit", name)]
    assert references_outside_the_one_start({_LOCAL: [("start_detached", name)]}) == []
    elsewhere = {"detail/executor/worker.py": [("start_detached", name)]}
    assert references_outside_the_one_start(elsewhere) != []


# --- no launch path can leave the copy out ------------------------------------------ #


def required_keyword(function, name: str) -> bool:
    """Whether ``function`` takes ``name`` by keyword only and gives it no default."""
    parameter = inspect.signature(function).parameters.get(name)
    return (
        parameter is not None
        and parameter.kind is inspect.Parameter.KEYWORD_ONLY
        and parameter.default is inspect.Parameter.empty
    )


@pytest.mark.parametrize(
    "function",
    [
        local.start_detached,
        local.spawn_coordinator,
        local.LocalExecutor.submit,
        base.Executor.submit,
    ],
    ids=lambda function: function.__qualname__,
)
def test_the_copy_is_a_keyword_with_no_default(function):
    assert required_keyword(function, "code")


def test_the_signature_check_would_catch_a_default_and_a_missing_parameter():
    def required(job, *, code): ...
    def defaulted(job, *, code=None): ...
    def positional(job, code): ...
    def absent(job): ...
    def swallowed(job, **kwargs): ...

    assert required_keyword(required, "code")
    for function in (defaulted, positional, absent, swallowed):
        assert not required_keyword(function, "code"), function.__name__


# --- every process of a run asks first ---------------------------------------------- #


def _calls(node: ast.AST) -> list[str]:
    """The dotted name of every call under ``node``, nested functions included."""
    return [
        dotted
        for child in ast.walk(node)
        if isinstance(child, ast.Call) and (dotted := _dotted(child.func)) is not None
    ]


def _name_of(node: ast.AST) -> str | None:
    """The name a node uses, imports or reads as an attribute."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.alias):
        return node.name.split(".")[-1]
    return None


def _asks(node: ast.AST) -> bool:
    """Whether ``node`` is a call of the guard, under any prefix."""
    if not isinstance(node, ast.Call):
        return False
    return (_dotted(node.func) or "").split(".")[-1] == _GUARD


def guard_problems(source: str) -> list[str]:
    """What is wrong with how the module ``source`` asks whether it runs its run's copy.

    Right is: ``main`` calls ``start_run_process()`` once and keeps its answer; before
    that statement ``main`` only reads its arguments (it imports nothing and calls
    nothing but ``Path`` and ``SystemExit``), so no runner module is imported and no
    experiment is held first; later in ``main`` an ``if`` on the answer ends in a
    ``return``, so a process that is not running its copy does no work; no other
    function of the module calls it; and the module never names
    ``import_runner_modules``, which would import the runner modules whatever the guard
    found.
    """
    tree = ast.parse(source)
    problems = []
    for node in ast.walk(tree):
        if _name_of(node) == "import_runner_modules":
            problems.append(f"line {node.lineno}: names import_runner_modules")
    mains = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    ]
    if len(mains) != 1:
        return [*problems, "no main"]
    main = mains[0]
    for name, function in _functions(tree):
        if function is not main and any(map(_asks, _own_nodes(function))):
            problems.append(f"{name} calls {_GUARD}: it belongs in main only")
    asked = [
        index
        for index, statement in enumerate(main.body)
        if any(map(_asks, ast.walk(statement)))
    ]
    if not asked:
        return [*problems, f"main never calls {_GUARD}"]
    if len(asked) > 1:
        problems.append(f"main calls {_GUARD} more than once")
    statement = main.body[asked[0]]
    for earlier in main.body[: asked[0]]:
        for node in ast.walk(earlier):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                problems.append(f"line {node.lineno}: an import before {_GUARD}")
        for call in _calls(earlier):
            if call not in _BEFORE_THE_GUARD:
                problems.append(f"line {earlier.lineno}: {call} before {_GUARD}")
    kept = (
        isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and isinstance(statement.targets[0], ast.Name)
        and _asks(statement.value)
    )
    if not kept:
        return [*problems, f"line {statement.lineno}: the answer is not kept"]
    answer = statement.targets[0].id
    acted_on = any(
        isinstance(node, ast.If)
        and any(_name_of(part) == answer for part in ast.walk(node.test))
        and isinstance(node.body[-1], ast.Return)
        for later in main.body[asked[0] + 1 :]
        for node in ast.walk(later)
    )
    if not acted_on:
        problems.append(f"no `if` on the answer {answer!r} that ends in a return")
    return problems


@pytest.mark.parametrize("module", _RUN_PROCESSES)
def test_a_run_process_asks_for_its_copy_before_anything_else(module):
    assert guard_problems(_executor_sources()[f"detail/executor/{module}"]) == []


#: A ``main`` shaped like the worker's, to plant each mistake in.
_MAIN = """
import os
import sys
from pathlib import Path
from detail.executor.runners import start_run_process

def run_job(run_dir, experiment_dir=None):
    return work(run_dir)

def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        raise SystemExit("usage: python -m detail.executor.worker <run_dir>")
    run_dir = Path(argv[0])
    not_the_copy = start_run_process()
    experiment_lock.set_process_kind("worker")
    if not _hold_experiment(run_dir, os.environ.get("DETAIL_EXPERIMENT_DIR")):
        return 1
    if not_the_copy is not None:
        rundir.set_status(run_dir, JobStatus.FAILED, error=not_the_copy)
        return 1
    return run_job(run_dir)
"""
_ASKS = "    not_the_copy = start_run_process()\n"
_HOLDS = '    experiment_lock.set_process_kind("worker")\n'
_REFUSES = "    if not_the_copy is not None:\n"


def _planted(old: str, new: str) -> str:
    assert old in _MAIN
    return _MAIN.replace(old, new)


def test_the_guard_scan_passes_a_main_that_asks_first():
    assert guard_problems(_MAIN) == []


@pytest.mark.parametrize(
    "source, problem",
    [
        # The check taken out, its answer still read.
        (_planted(_ASKS, "    not_the_copy = None\n"), "main never calls"),
        # Asked twice, or from inside a block instead of first thing.
        (_planted(_HOLDS, _HOLDS + _ASKS), "more than once"),
        (_planted(_ASKS, "    if argv:\n    " + _ASKS), "not kept"),
        # The runner modules imported the old way, before or after asking.
        (
            _planted(_ASKS, "    import_runner_modules(modules())\n" + _ASKS),
            "names import_runner_modules",
        ),
        (
            _planted(_ASKS, _ASKS + "    runners.import_runner_modules(modules())\n"),
            "names import_runner_modules",
        ),
        (
            _planted(
                "from detail.executor.runners import start_run_process",
                "from detail.executor.runners import import_runner_modules as load\n"
                "from detail.executor.runners import start_run_process",
            ),
            "names import_runner_modules",
        ),
        # The experiment held, or a module imported, before asking.
        (
            _planted(_HOLDS, "").replace(_ASKS, _HOLDS + _ASKS),
            "set_process_kind before",
        ),
        (
            _planted(
                _ASKS, "    held = experiment_lock.hold(run_dir.parents[1])\n" + _ASKS
            ),
            "experiment_lock.hold before",
        ),
        (
            _planted(_ASKS, "    import detail.pipeline.detection\n" + _ASKS),
            "an import before",
        ),
        (
            _planted(_ASKS, "    importlib.import_module(name)\n" + _ASKS),
            "importlib.import_module before",
        ),
        # Asked, and the answer dropped, never looked at, or looked at and the work
        # done all the same.
        (
            _planted(_ASKS, "    start_run_process()\n    not_the_copy = None\n"),
            "not kept",
        ),
        (_planted(_REFUSES, "    if False:\n"), "no `if` on the answer"),
        (
            _planted(_REFUSES, _REFUSES + "        say(not_the_copy)\n    if False:\n"),
            "no `if` on the answer",
        ),
        # Asked where a test calling `run_job` directly would be refused.
        (
            _planted(
                "    return work(run_dir)\n",
                "    start_run_process()\n    return work(run_dir)\n",
            ),
            "run_job calls",
        ),
        (_planted("def main(argv=None):", "def start(argv=None):"), "no main"),
    ],
)
def test_the_guard_scan_would_catch_each_way_to_get_it_wrong(source, problem):
    problems = guard_problems(source)
    assert any(problem in found for found in problems), problems


# --- an entry of the job queue has one builder -------------------------------------- #
# The class: **an entry of the queue built by hand, somewhere other than its one builder,
# lacks a key the scheduler or a reader relies on, and nothing fails where it is
# written.** The queue's files pass between processes that run different copies of Detail
# (``DESIGN_PLAN.md`` §6 *The job queue*), so an entry's shape has two writers and no
# more: ``queue_store.entry_for_run``, which builds the entry an ``add`` request carries,
# and the scheduler, which writes what it knows of the entry afterwards. A launch that
# wrote its own dict would work today and go wrong the day a key is added to one of the
# two. An entry is the one dict in ``detail/`` with a ``launch`` key, so the scan looks
# for a ``launch`` key being written, in any of the three ways a dict gets one.
_DETAIL = _REPO_ROOT / "detail"
_ENTRY_BUILDER = ("detail/storage/queue_store.py", "entry_for_run")
#: The scheduler rewrites the entries it holds; every function of it may.
_SCHEDULER = "detail/executor/scheduler.py"


def launch_keys(source: str) -> list[tuple[str, int]]:
    """``(function, line)`` for each place ``source`` writes a ``launch`` key into a
    dict: a dict literal that holds one, ``dict(launch=...)``, and ``x["launch"] = ...``.
    Reading the key, and a keyword ``launch=`` of any other call, are not writes."""
    found = []
    for function, node in _functions(ast.parse(source)):
        for child in _own_nodes(node):
            if isinstance(child, ast.Dict):
                written = any(
                    isinstance(key, ast.Constant) and key.value == "launch"
                    for key in child.keys
                )
            elif isinstance(child, ast.Call):
                written = _dotted(child.func) == "dict" and any(
                    keyword.arg == "launch" for keyword in child.keywords
                )
            elif isinstance(child, ast.Subscript):
                written = (
                    isinstance(child.ctx, ast.Store)
                    and isinstance(child.slice, ast.Constant)
                    and child.slice.value == "launch"
                )
            else:
                written = False
            if written:
                found.append((function, child.lineno))
    return sorted(found)


def launch_keys_outside_the_builder(
    written: dict[str, list[tuple[str, int]]],
) -> list[str]:
    """``file:line in function`` for each ``launch`` key written anywhere but in the
    entry's builder and the scheduler."""
    return sorted(
        f"{path}:{line} in {function}"
        for path, found in written.items()
        if path != _SCHEDULER
        for function, line in found
        if (path, function) != _ENTRY_BUILDER
    )


def test_only_the_entry_builder_and_the_scheduler_write_a_queue_entry():
    written = {
        path.relative_to(_REPO_ROOT).as_posix(): launch_keys(
            path.read_text(encoding="utf-8-sig")
        )
        for path in sorted(_DETAIL.rglob("*.py"))
    }
    assert len(written) > 100, "the scan did not read the package"
    # The scan reads the package: it sees the one builder that is there.
    builder_file, builder = _ENTRY_BUILDER
    assert [function for function, _line in written[builder_file]] == [builder]
    assert launch_keys_outside_the_builder(written) == []


@pytest.mark.parametrize(
    "source",
    [
        'entry = {"id": new_id(), "launch": code.to_launch(runner_modules=())}\n',
        "entry = {'launch': launch, **rest}\n",
        'body = {"kind": "add", "body": {"launch": launch}}\n',
        "entry = dict(id=new_id(), launch=launch)\n",
        'entry = dict(base)\nentry["launch"] = launch\n',
        'request["body"]["launch"] = code.to_launch(runner_modules=modules)\n',
    ],
)
def test_the_scan_would_catch_each_way_to_write_a_launch_key(source):
    assert [function for function, _line in launch_keys(source)] == ["<module>"]


def test_the_scan_passes_what_only_reads_a_launch_or_passes_one_on():
    source = (
        'launch = entry["launch"]\n'
        'key = entry.get("launch", {}).get("code_key")\n'
        "entry = entry_for_run(folder, kind, steps, label=label, launch=launch)\n"
        'names = {"launcher": 1, "relaunch": 2}\n'
        'del entry["launch"]\n'
        'if "launch" in entry:\n    pass\n'
    )
    assert launch_keys(source) == []


def test_the_launch_key_scan_names_the_function_and_spares_only_the_two_writers():
    source = (
        "def add_run(run_dir, code):\n"
        "    def build():\n"
        '        return {"launch": code.to_launch(runner_modules=())}\n'
        "    return build()\n"
    )
    assert launch_keys(source) == [("build", 3)]
    written = {
        "detail/api/experiment.py": [("run_processing", 10)],
        _SCHEDULER: [("_apply_add", 5), ("tick", 9)],
        _ENTRY_BUILDER[0]: [("entry_for_run", 3), ("send_request", 9)],
    }
    assert launch_keys_outside_the_builder(written) == [
        "detail/api/experiment.py:10 in run_processing",
        "detail/storage/queue_store.py:9 in send_request",
    ]
