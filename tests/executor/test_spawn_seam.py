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
  start a process, or add a run to the job queue, anyway;
- a ``main`` that imports its runner modules, or holds its experiment, before it has
  asked whether it runs the copy, or that never asks.

The job queue (§6 *The job queue*) adds two processes that are no run's, and four ways
to break the same thing:

- its scheduler, and the launcher that starts the scheduler on Windows
  (``executor/detach.py``). The launcher holds the one other start of a Python: it is
  counted, in the one function it is in, and a second one fails. Each of the two is
  started from a copy, so each asks ``codefiles.require_copy()`` before anything else in
  its ``main``, and so does any module of ``detail/executor/`` with a ``main`` that is
  not a run's process;
- an entry of the queue says how its processes are started, in its ``launch`` member:
  the Python, the copy and the runner modules. A second place that writes one could
  name the installed code. So a mapping with a ``launch`` key is built in
  ``queue_store.entry_for_run`` and in the scheduler, and nowhere else in ``detail/``;
- **a launch that starts a process itself.** A launch adds its run to the queue and
  starts nothing: only the scheduler starts a run's first process, and only a
  coordinator that was given a piece starts that piece's worker. A launch method that
  called ``start_detached`` or ``LocalExecutor.start`` would run its work at once, beside
  whatever the queue had given the GPU to, and every test of the launch would still
  pass. So those two are called only in ``executor/local.py``, in the scheduler, and in
  the start forms a coordinator calls (:data:`_STARTS_A_WORKER`).

One more rule covers every process ``detail/`` starts, a run's or not: **it is given an
input of its own** (:func:`starts_with_the_callers_input`). On Windows a child that
inherits a pipe its starter is reading does not start.

What the scan reads as "starts a process", and as "names a Python", is in
:func:`process_starts` and :func:`python_references`. Nothing is started here, so the
file runs in the guard tier; the behaviour is in
``tests/executor/test_start_detached.py`` and ``tests/executor/test_detach.py``.
"""

import ast
import functools
import inspect
import textwrap
from pathlib import Path

import pytest

from detail.executor import base
from detail.executor import local

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PACKAGE = _REPO_ROOT / "detail"
_EXECUTOR = _PACKAGE / "executor"
_LOCAL = "detail/executor/local.py"
_THE_ONE_START = (_LOCAL, "start_detached")
_DETACH = "detail/executor/detach.py"
#: The launcher's one start: what ``start_detached`` asks it to start, on Windows, so
#: that the scheduler is no child of a run's process. The same Python, the same copy.
_THE_LAUNCHERS_START = (_DETACH, "_start")
#: Where the launcher names the Python it starts: its ``main``, through ``child_python``.
_THE_LAUNCHERS_COMMAND = (_DETACH, "main")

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
    # `ps`: reads one process's command line, where the system is not Windows.
    (_LOCAL, "_ps_command_line", "subprocess.run"): 1,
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
    of ``start_detached``, the launcher's one and the counted other starts, and what it
    lacks of them."""
    expected = {
        (*_THE_ONE_START, "subprocess.Popen"): 1,
        (*_THE_LAUNCHERS_START, "subprocess.Popen"): 1,
        **_OTHER_STARTS,
    }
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
    """Each ``(file, function, name)`` naming a Python outside ``start_detached`` and
    the launcher's ``main``."""
    return sorted(
        (path, function, name)
        for path, found in references.items()
        for function, name in found
        if (path, function) not in (_THE_ONE_START, _THE_LAUNCHERS_COMMAND)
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
    # The scan reads the package: it sees the starts that are there.
    assert ("start_detached", "subprocess.Popen") in starts[_LOCAL]
    assert ("_start", "subprocess.Popen") in starts[_DETACH]
    assert unexpected_starts(starts) == []


def test_the_executor_names_a_python_only_in_start_detached():
    sources = _executor_sources()
    references = {path: python_references(source) for path, source in sources.items()}
    # Both are there to find: the command, and the copy's interpreter given to it.
    assert ("start_detached", "module_command") in references[_LOCAL]
    assert ("start_detached", "python") in references[_LOCAL]
    # The launcher starts what it is told with its own Python, the copy's: it names the
    # command through `child_python`, and no interpreter of its own.
    assert references[_DETACH] == [("main", "module_command")]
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
    launchers = ("_start", "subprocess.Popen")
    today = {_LOCAL: [popen, *others], _DETACH: [launchers]}
    assert unexpected_starts(today) == []
    # A worker started beside `start_detached`, in the same file or another.
    submit = ("submit", "subprocess.Popen")
    assert unexpected_starts({**today, _LOCAL: [*today[_LOCAL], submit]}) == [
        (_LOCAL, *submit)
    ]
    other_file = "detail/executor/coordinator.py"
    assert unexpected_starts({**today, other_file: [popen]}) == [(other_file, *popen)]
    # A second start inside `start_detached` itself.
    assert unexpected_starts({**today, _LOCAL: [*today[_LOCAL], popen]}) == [
        (_LOCAL, *popen)
    ]
    # One more `subprocess.run` in a function that is allowed one.
    assert unexpected_starts({**today, _LOCAL: [*today[_LOCAL], others[0]]}) == [
        (_LOCAL, *others[0])
    ]
    # The one start gone: the table is then describing nothing.
    assert unexpected_starts({**today, _LOCAL: others}) == [(_LOCAL, *popen)]
    # The launcher: a second start in it, one in another of its functions, and none.
    assert unexpected_starts({**today, _DETACH: [launchers, launchers]}) == [
        (_DETACH, *launchers)
    ]
    in_main = ("main", "subprocess.Popen")
    assert unexpected_starts({**today, _DETACH: [launchers, in_main]}) == [
        (_DETACH, *in_main)
    ]
    assert unexpected_starts({_LOCAL: today[_LOCAL]}) == [(_DETACH, *launchers)]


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
    # The launcher's `main` is the one other place, and only that function of it.
    assert references_outside_the_one_start({_DETACH: [("main", name)]}) == []
    assert references_outside_the_one_start({_DETACH: [("_start", name)]}) != []
    assert references_outside_the_one_start({_LOCAL: [("main", name)]}) != []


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
        # The job queue (§6 *Adding work*): the two functions every launch adds its run
        # through, and the one a coordinator starts a worker with.
        local.add_run,
        local.LocalExecutor.submit,
        local.LocalExecutor.start,
        base.Executor.submit,
    ],
    ids=lambda function: function.__qualname__,
)
def test_the_copy_is_a_keyword_with_no_default(function):
    assert required_keyword(function, "code")


def test_what_the_queue_needs_of_a_single_job_has_no_default_either():
    """``LocalExecutor.submit`` adds to the queue and starts nothing, so a call that
    says nothing of the entry could only be one that meant to start a worker."""
    assert required_keyword(local.LocalExecutor.submit, "entry")


def test_the_signature_check_would_catch_a_default_and_a_missing_parameter():
    def required(job, *, code): ...
    def defaulted(job, *, code=None): ...
    def positional(job, code): ...
    def absent(job): ...
    def swallowed(job, **kwargs): ...

    assert required_keyword(required, "code")
    for function in (defaulted, positional, absent, swallowed):
        assert not required_keyword(function, "code"), function.__name__


# --- no launch starts a process: only the queue does --------------------------------- #

_START = "start_detached"
#: The files that hold the mechanism: ``start_detached`` itself, with ``LocalExecutor``,
#: and the scheduler, which starts every run's first process.
_STARTS_ANYTHING = (_LOCAL, "detail/executor/scheduler.py")
#: The start forms: what a run's coordinator calls for a piece the queue gave something.
#: Each starts that piece's worker through ``LocalExecutor.start``, and is no launch.
_STARTS_A_WORKER = {
    ("detail/api/recording.py", "_start"),
    ("detail/api/experiment.py", "_start_label_dataset"),
    ("detail/api/experiment.py", "_start_train_model"),
    ("detail/api/experiment.py", "_start_resume_training"),
    ("detail/api/keypoint_distill.py", "_start_keypoint_dataset"),
}


def process_starts_outside_the_queue(source: str) -> list[tuple[str, int]]:
    """``(function, line)`` for each place ``source`` starts a detached process of a
    run: a use of the name ``start_detached``, under any prefix and also where it is
    only given another name, and a call of a method ``start`` that is handed the copy
    (``code=``), which only ``LocalExecutor.start`` takes."""
    found = []
    for function, node in _functions(ast.parse(source)):
        for child in _own_nodes(node):
            names_it = (
                isinstance(child, (ast.Name, ast.Attribute))
                and _name_of(child) == _START
            ) or (isinstance(child, ast.alias) and _name_of(child) == _START)
            starts_a_worker = (
                isinstance(child, ast.Call)
                and isinstance(child.func, ast.Attribute)
                and child.func.attr == "start"
                and any(keyword.arg == "code" for keyword in child.keywords)
            )
            if names_it or starts_a_worker:
                found.append((function, child.lineno))
    return sorted(set(found))


def starts_by_a_launch(
    starts: dict[str, list[tuple[str, int]]],
) -> list[tuple[str, str, int]]:
    """Each ``(file, function, line)`` of ``starts`` (file ->
    :func:`process_starts_outside_the_queue`) that is neither in the mechanism's own
    files nor in a start form a coordinator calls."""
    return sorted(
        (path, function, line)
        for path, found in starts.items()
        if path not in _STARTS_ANYTHING
        for function, line in found
        if (path, function) not in _STARTS_A_WORKER
    )


def test_no_launch_starts_a_process_itself():
    from tests.api.test_experiment_open_lock import LAUNCHES

    sources = _package_sources()
    starts = {
        path: process_starts_outside_the_queue(source)
        for path, source in sources.items()
    }
    # The scan reads the mechanism, and finds every start form.
    assert starts[_LOCAL]
    found = {(path, function) for path in starts for function, _ in starts[path]}
    assert _STARTS_A_WORKER <= found, sorted(_STARTS_A_WORKER - found)
    assert starts_by_a_launch(starts) == []
    # None of the launch methods is a start form.
    launches = {name for _owner, name in LAUNCHES}
    assert not launches & {function for _path, function in _STARTS_A_WORKER}


@pytest.mark.parametrize(
    "source",
    [
        "proc = local.start_detached('detail.executor.worker', [run_dir], code=code)",
        "proc = start_detached('detail.executor.coordinator', [run_dir], code=code)",
        "start = local.start_detached",
        "from detail.executor.local import start_detached",
        "from detail.executor.local import start_detached as begin",
        "executor.start(job, grant, code=code)",
        "LocalExecutor(root).start(job, Grant(None, 1, 'job', ()), code=code)",
    ],
)
def test_the_start_scan_would_catch_a_launch_that_starts_a_process(source):
    assert process_starts_outside_the_queue(source) == [("<module>", 1)]
    in_a_launch = (
        f"def run_analysis(self, config):\n{textwrap.indent(source, '    ')}\n"
    )
    found = {"detail/api/experiment.py": process_starts_outside_the_queue(in_a_launch)}
    assert starts_by_a_launch(found) == [
        ("detail/api/experiment.py", "run_analysis", 2)
    ]


def test_the_start_scan_passes_the_mechanism_the_start_forms_and_other_starts():
    start = (
        "def _start(self, module_id, config, grant, *, code):\n"
        "    executor.start(job, grant, code=code)\n"
    )
    found = process_starts_outside_the_queue(start)
    assert found == [("_start", 2)]
    assert starts_by_a_launch({"detail/api/recording.py": found}) == []
    # The same call in another function of the file, or the same name in another file,
    # is a start by something that is no start form.
    assert starts_by_a_launch({"detail/api/experiment.py": found}) == [
        ("detail/api/experiment.py", "_start", 2)
    ]
    for path in _STARTS_ANYTHING:
        assert starts_by_a_launch({path: found}) == []
    # A thread, a sampler and a process pool are started too, and none is handed a copy.
    others = (
        "def run(self):\n"
        "    threading.Thread(target=work, daemon=True).start()\n"
        "    peaks = PeakSampler().start()\n"
        "    self._keeper.start()\n"
        "    executor.submit(job, code=code, entry=entry)\n"
    )
    assert process_starts_outside_the_queue(others) == []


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


# --- a process of no run asks first too --------------------------------------------- #

_COPY_GUARD = "require_copy"
#: What such a ``main`` may call before the guard: reading its own arguments.
_BEFORE_THE_COPY_GUARD = _BEFORE_THE_GUARD | {"len"}
#: The calls that end a process, for a handler that ends in one.
_ENDS_THE_PROCESS = {"sys.exit", "os._exit"}


def _ends_the_work(statement: ast.stmt) -> bool:
    """Whether a handler that ends in ``statement`` does no work after a refusal."""
    if isinstance(statement, (ast.Return, ast.Raise)):
        return True
    return (
        isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Call)
        and _dotted(statement.value.func) in _ENDS_THE_PROCESS
    )


def _main_of(tree: ast.AST) -> ast.FunctionDef | None:
    mains = [
        node
        for node in getattr(tree, "body", [])
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    ]
    return mains[0] if len(mains) == 1 else None


def _where(node: ast.AST) -> tuple[int, int]:
    return (node.lineno, node.col_offset)


def copy_guard_problems(source: str) -> list[str]:
    """What is wrong with how the module ``source`` checks that it runs the copy it was
    started from, for a process that is no run's (the scheduler, its launcher).

    Right is: ``main`` calls ``codefiles.require_copy()``; nothing is imported and
    nothing is called before it in ``main`` but ``Path``, ``SystemExit`` and ``len``,
    which read its arguments; and when the call is in a ``try``, each handler of that
    ``try`` ends in a ``return``, a ``raise`` or ``sys.exit(...)``, so a process that is
    not running its copy does no work.
    """
    tree = ast.parse(source)
    main = _main_of(tree)
    if main is None:
        return ["no main"]
    asks = [
        node
        for node in ast.walk(main)
        if isinstance(node, ast.Call)
        and (_dotted(node.func) or "").split(".")[-1] == _COPY_GUARD
    ]
    if not asks:
        return [f"main never calls {_COPY_GUARD}"]
    first = min(asks, key=_where)
    problems = []
    for node in ast.walk(main):
        if isinstance(node, (ast.Import, ast.ImportFrom)) and _where(node) < _where(
            first
        ):
            problems.append(f"line {node.lineno}: an import before {_COPY_GUARD}")
        elif isinstance(node, ast.Call) and _where(node) < _where(first):
            called = _dotted(node.func)
            if called not in _BEFORE_THE_COPY_GUARD:
                problems.append(f"line {node.lineno}: {called} before {_COPY_GUARD}")
    for node in ast.walk(main):
        if not isinstance(node, ast.Try):
            continue
        if not any(first is inner for part in node.body for inner in ast.walk(part)):
            continue
        for handler in node.handlers:
            if not _ends_the_work(handler.body[-1]):
                problems.append(
                    f"line {handler.lineno}: a refusal of {_COPY_GUARD} is caught "
                    "and the work goes on"
                )
    return sorted(problems)


def _processes_of_no_run() -> dict[str, str]:
    """Each module of ``detail/executor/`` that has a ``main`` and is not one of a
    run's three processes, with its source: found, not listed, so a new one is checked
    the day it is added."""
    return {
        path: source
        for path, source in _executor_sources().items()
        if _main_of(ast.parse(source)) is not None
        and Path(path).name not in _RUN_PROCESSES
    }


def test_every_process_of_no_run_asks_for_its_copy_before_anything_else():
    found = _processes_of_no_run()
    # The sweep reads the package: it sees the launcher, and passes over a run's.
    assert _DETACH in found
    assert not {f"detail/executor/{name}" for name in _RUN_PROCESSES} & set(found)
    assert {path: copy_guard_problems(source) for path, source in found.items()} == {
        path: [] for path in found
    }


#: A ``main`` shaped like the launcher's, to plant each mistake in.
_NO_RUN_MAIN = """
import sys
from detail.core import codefiles
from detail.core.errors import CodeCopyMissingError

def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        raise SystemExit("usage: python -m detail.executor.detach <module>")
    try:
        codefiles.require_copy()
    except CodeCopyMissingError as refused:
        print(refused, file=sys.stderr)
        return 1
    proc = _start(command(argv))
    print(proc.pid)
    return 0
"""
_TRY = "    try:\n        codefiles.require_copy()\n"
_REFUSED = "        return 1\n"


def _planted_in_no_run_main(old: str, new: str) -> str:
    assert old in _NO_RUN_MAIN
    return _NO_RUN_MAIN.replace(old, new)


def test_the_copy_guard_scan_passes_a_main_that_asks_first():
    assert copy_guard_problems(_NO_RUN_MAIN) == []
    # Asked outside any `try`: a refusal then ends the process by itself.
    bare = _planted_in_no_run_main(
        _TRY + "    except CodeCopyMissingError as refused:\n"
        "        print(refused, file=sys.stderr)\n" + _REFUSED,
        "    codefiles.require_copy()\n",
    )
    assert copy_guard_problems(bare) == []
    # A refusal that ends the process another way, and arguments counted first.
    exits = _planted_in_no_run_main(_REFUSED, "        sys.exit(1)\n")
    assert copy_guard_problems(exits) == []
    counted = _planted_in_no_run_main(
        _TRY, "    if len(argv) != 1:\n        return 2\n" + _TRY
    )
    assert copy_guard_problems(counted) == []


@pytest.mark.parametrize(
    "source, problem",
    [
        # The check taken out.
        (
            _planted_in_no_run_main(
                "        codefiles.require_copy()\n", "        pass\n"
            ),
            "main never calls",
        ),
        # Something started, taken or imported before asking.
        (
            _planted_in_no_run_main(_TRY, "    proc = _start(command(argv))\n" + _TRY),
            "_start before",
        ),
        (
            _planted_in_no_run_main(_TRY, "    lock = file_lock(argv[0])\n" + _TRY),
            "file_lock before",
        ),
        (
            _planted_in_no_run_main(
                _TRY, "    import detail.storage.queue_store\n" + _TRY
            ),
            "an import before",
        ),
        (
            _planted_in_no_run_main(
                _TRY, "    try:\n        set_process_kind('scheduler')\n" + _TRY[9:]
            ),
            "set_process_kind before",
        ),
        # Asked, refused, and the work done all the same.
        (
            _planted_in_no_run_main(_REFUSED, "        status = 1\n"),
            "the work goes on",
        ),
        (
            _planted_in_no_run_main(_REFUSED, "        pass\n"),
            "the work goes on",
        ),
        # Asked somewhere a start by hand would not reach.
        (
            _planted_in_no_run_main("def main(argv=None):", "def run(argv=None):"),
            "no main",
        ),
    ],
)
def test_the_copy_guard_scan_would_catch_each_way_to_get_it_wrong(source, problem):
    problems = copy_guard_problems(source)
    assert any(problem in found for found in problems), problems


# --- how an entry's processes are started is written in one place -------------------- #

_LAUNCH = "launch"
_QUEUE_STORE = "detail/storage/queue_store.py"
_SCHEDULER = "detail/executor/scheduler.py"
#: Where a mapping with a ``launch`` key may be built: the one builder of a queue entry,
#: and the scheduler, the one writer of ``queue.json``.
_MAY_BUILD_A_LAUNCH = ((_QUEUE_STORE, "entry_for_run"), (_SCHEDULER, None))


def launch_mappings(source: str) -> list[tuple[str, int]]:
    """``(function, line)`` for each place ``source`` builds a mapping with a ``launch``
    key: a dict literal that has the key, ``dict(launch=...)``, an ``update`` or a
    ``setdefault`` with it, and an assignment to ``x["launch"]``.
    """
    tree = ast.parse(source)
    found = []
    for function, node in _functions(tree):
        for child in _own_nodes(node):
            hit = False
            if isinstance(child, ast.Dict):
                hit = any(
                    isinstance(key, ast.Constant) and key.value == _LAUNCH
                    for key in child.keys
                )
            elif isinstance(child, ast.Call):
                name = (_dotted(child.func) or "").split(".")[-1]
                hit = any(keyword.arg == _LAUNCH for keyword in child.keywords) and (
                    name in ("dict", "update")
                )
                hit = hit or (
                    name == "setdefault"
                    and bool(child.args)
                    and isinstance(child.args[0], ast.Constant)
                    and child.args[0].value == _LAUNCH
                )
            elif isinstance(child, ast.Subscript) and isinstance(child.ctx, ast.Store):
                hit = (
                    isinstance(child.slice, ast.Constant)
                    and child.slice.value == _LAUNCH
                )
            if hit:
                found.append((function, child.lineno))
    return sorted(found)


def launches_built_elsewhere(
    mappings: dict[str, list[tuple[str, int]]],
) -> list[tuple[str, str, int]]:
    """Each ``(file, function, line)`` of ``mappings`` (file ->
    :func:`launch_mappings`) outside ``entry_for_run`` and the scheduler."""
    return sorted(
        (path, function, line)
        for path, found in mappings.items()
        for function, line in found
        if (path, function) not in _MAY_BUILD_A_LAUNCH
        and (path, None) not in _MAY_BUILD_A_LAUNCH
    )


@functools.cache
def _package_sources() -> dict[str, str]:
    return {
        path.relative_to(_REPO_ROOT).as_posix(): path.read_text(encoding="utf-8-sig")
        for path in sorted(_PACKAGE.rglob("*.py"))
    }


def test_only_the_entry_builder_and_the_scheduler_build_a_launch():
    sources = _package_sources()
    assert _LOCAL in sources  # the scan reads the package
    mappings = {path: launch_mappings(source) for path, source in sources.items()}
    assert launches_built_elsewhere(mappings) == []


@pytest.mark.parametrize(
    "source",
    [
        'entry = {"id": entry_id, "launch": {"python": python, "pythonpath": root}}',
        "entry = {\n    'kind': 'job',\n    'launch': code.to_launch(),\n}",
        "entry = dict(kind='job', launch=launch)",
        "entry.update(launch=launch)",
        'entry.setdefault("launch", {})',
        'entry["launch"] = {"python": sys.executable}',
        'body["entry"]["launch"] = launch',
    ],
)
def test_the_launch_scan_would_catch_each_way_to_build_one(source):
    assert launch_mappings(source) == [("<module>", 1)]
    in_a_launch_path = (
        f"def add_run(entry_id, code):\n{textwrap.indent(source, '    ')}\n"
    )
    assert [function for function, _line in launch_mappings(in_a_launch_path)] == [
        "add_run"
    ]
    for path in ("detail/api/queue.py", "detail/executor/local.py", _QUEUE_STORE):
        found = {path: launch_mappings(in_a_launch_path)}
        assert launches_built_elsewhere(found) == [(path, "add_run", 2)]


def test_the_launch_scan_passes_the_two_writers_and_every_reader():
    builder = (
        "def entry_for_run(experiment_dir, kind, steps, *, launch):\n"
        '    return {"id": new_id(), "kind": kind, "launch": dict(launch)}\n'
    )
    assert launch_mappings(builder) == [("entry_for_run", 2)]
    assert launches_built_elsewhere({_QUEUE_STORE: launch_mappings(builder)}) == []
    # The scheduler rewrites entries whole, in any of its functions.
    rewrite = (
        "def _apply_add(self, entry):\n"
        '    kept = {**entry, "launch": entry["launch"]}\n'
    )
    assert launch_mappings(rewrite) == [("_apply_add", 2)]
    assert launches_built_elsewhere({_SCHEDULER: launch_mappings(rewrite)}) == []
    # Reading one, naming the key, and a keyword of the same name are not building one.
    readers = (
        "def start(entry, code):\n"
        '    launch = entry["launch"]\n'
        '    code = CodeCopy.from_launch(entry.get("launch"))\n'
        '    keys = ("python", "pythonpath", "launch")\n'
        "    return entry_for_run(experiment_dir, kind, steps, launch=launch)\n"
    )
    assert launch_mappings(readers) == []


# --------------------------------------------------------------------------- #
# no process Detail starts reads its starter's input
# --------------------------------------------------------------------------- #
#: The starts that pass this process's own input on, by ``(file, function)``, and why.
_SHARES_ITS_INPUT = {
    ("detail/cli.py", "docs_cmd"): "`detail docs --serve` runs in the user's terminal",
    ("detail/gui/pages.py", "_open_terminal"): "a terminal for the user to type in",
}


def starts_with_the_callers_input(source: str) -> list[str]:
    """The functions of ``source`` that start a process with ``subprocess`` and do not
    say what its standard input is.

    On Windows a program that inherits a pipe its starter is waiting to read does not
    start until that read returns: its C runtime asks about the handle first, and the
    question waits behind the read. So under a program that drives Detail through a
    pipe, a launch gave up after 30 seconds with no scheduler started. A Python and a
    ``git`` both hang so, and no test that starts from a terminal or a file shows it.

    Two answers are strict on purpose. A start whose arguments come from ``**more`` is
    found even when that dict holds ``stdin``: the scan cannot see inside it, and failing
    is the safe mistake, so name ``stdin`` in the call. ``subprocess.getoutput`` and
    ``getstatusoutput`` are found always, since they take no ``stdin``: use
    ``subprocess.run``.
    """
    tree = ast.parse(source)
    names = _imported_names(tree)
    found = []
    for function, scope in _functions(tree):
        for node in _own_nodes(scope):
            if not isinstance(node, ast.Call):
                continue
            dotted = _dotted(node.func)
            if dotted is None:
                continue
            first, _, rest = dotted.partition(".")
            real = ".".join(part for part in (names.get(first, first), rest) if part)
            if not real.startswith("subprocess.") or not _starts_a_process(real):
                continue
            if not {"stdin", "input"} & {keyword.arg for keyword in node.keywords}:
                found.append(function)
    return found


def test_every_process_is_started_with_an_input_of_its_own():
    found = {
        (path, function)
        for path, source in _package_sources().items()
        for function in starts_with_the_callers_input(source)
    }
    assert found == set(_SHARES_ITS_INPUT), (
        "a process is started with this process's own input: pass "
        "`stdin=subprocess.DEVNULL`, or it may never start on Windows"
    )


@pytest.mark.parametrize(
    "source",
    [
        "import subprocess\ndef f():\n    subprocess.run(['git'], capture_output=True)\n",
        "import subprocess as sp\ndef f():\n    sp.Popen(['x'], env={}, **more)\n",
        "from subprocess import check_output\ndef f():\n    check_output(['x'])\n",
    ],
)
def test_the_input_scan_would_catch_a_start_that_does_not_say(source):
    assert starts_with_the_callers_input(source) == ["f"]


def test_the_input_scan_passes_a_start_that_says():
    source = (
        "import subprocess\n"
        "def f():\n"
        "    subprocess.run(['x'], stdin=subprocess.DEVNULL)\n"
        "    subprocess.run(['x'], input=b'')\n"
    )
    assert starts_with_the_callers_input(source) == []
