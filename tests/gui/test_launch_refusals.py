"""Every window that starts a run shows the launch's refusal through ``show_refusal``.

**The class.** *A refusal a launch can raise that the window starting it does not catch.* Each
window that starts a run caught its own exception types, written when those were the only
refusals a launch had: ``(ValueError, FileNotFoundError)`` in the fit windows and the run
pages' Resume, ``ValueError`` alone in Distill's keypoint branch. The experiment lock made every
launch refuse with ``ExperimentInUseError`` and ``ComputerIdError``, both ``RuntimeError``s, and
nothing at the line where a window catches was wrong: from those windows the lock's refusal
escaped the Qt slot as a traceback (#192).

**How it hid.** In two lists. The first version of this scan named the launch methods and the
windows that launch off the UI thread by hand, and both lists were short of one: it missed
``run_comparison``, whose dialog showed every failure as bare text, a bug's type included. A
comparison had not been thought of as a launch; the lock knew it was one.

**The rule.** The launch methods are **derived**: every function in ``detail/api/`` that calls
``require_experiment_lock``, the call every launch makes first (§15). Every call to one of those
names in ``detail/gui/`` is

- inside a ``try`` whose handlers catch ``LAUNCH_REFUSALS`` and show them with
  ``show_refusal``. A handler that re-raises hands the refusal to its caller, and the enclosing
  function's name then counts as a launch (the keypoint form's ``start_keypoint_distill``); or
- in work run off the UI thread, started by a function listed in ``OFF_THREAD`` with the
  function its failure reaches, which calls ``show_refusal``. A handler in another file is
  named ``file::function`` (the fit windows launch through ``gui/launch.py``'s helper).

Since #274 every launch in the app is of the second kind. Whether a launch runs off the UI
thread at all is the other guard's question: ``tests/gui/test_ui_thread_blocking.py``.

A call in neither is a refusal that escapes. The tables are claims: an entry that no longer
matches anything fails.

**Where it stops.** It matches by name, without type inference:

- A call that shares a launch's name and is another function is listed in ``NOT_A_LAUNCH``
  (``gui/animation_export.run_export``), and a launch whose name is every thread's would be
  in ``NOT_SCANNED`` (none today).
- A launch reached through a variable, ``getattr`` or a helper that forwards its arguments is not
  seen, and nor is an API launch that asks for the lock through a helper of its own.
- ``OFF_THREAD`` says which handler a worker's failure reaches; the scan checks that handler,
  not the wiring between the two.
- Opening an experiment takes it rather than launching in it (``Experiment.create``,
  ``import_archive``, ``hold``, ``force_take_over``). Those windows say *Cannot open the
  experiment* or show their own text: ``tests/gui/test_experiment_lock_gui.py``.
"""

import ast
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[2]
API = REPO / "detail" / "api"
GUI = REPO / "detail" / "gui"

#: The call every launch makes first (§15).
LOCK_CALL = "require_experiment_lock"

#: A launch whose name is too common to match, and why the app needs no scan of it. An entry
#: whose name stops being a launch fails.
#: None today. `Recording.run` was one (every thread and worker has a `run`) until it
#: became a call of `run_processing`, which asks for the lock and is scanned.
NOT_SCANNED: dict[str, str] = {}

#: The launch dialogs' helper, as a window in another file names it.
_LAUNCH_HELPER = "detail/gui/launch.py::launch_in_background"

#: The run pages' Resume, which both pages start through one method of their base.
_RESUME_HELPER = "_FitDetailPage._resume_in_background"

#: ``(file, function that starts the work) -> the function its failure reaches``, for a launch
#: run off the UI thread, which reports its refusal through a callback instead of raising it.
#: The function is in the same file unless it is written ``file::function``.
OFF_THREAD: dict[tuple[str, str], str] = {
    ("detail/gui/comparison.py", "ComparisonLaunchDialog._launch"): (
        "ComparisonLaunchDialog._failed"
    ),
    ("detail/gui/export.py", "ExportDialog._export"): "ExportDialog._on_submit_failed",
    ("detail/gui/fit.py", "DistillDialog._run"): _LAUNCH_HELPER,
    ("detail/gui/fit.py", "GenerateDatasetDialog._run"): _LAUNCH_HELPER,
    ("detail/gui/fit.py", "GenerateLabelingDialog._run"): _LAUNCH_HELPER,
    ("detail/gui/fit.py", "TrainModelDialog._run"): _LAUNCH_HELPER,
    ("detail/gui/launch.py", "LaunchAnalysisDialog._work"): "launch_in_background",
    ("detail/gui/launch.py", "LaunchRunDialog._work"): "launch_in_background",
    ("detail/gui/pages.py", "DistillRunDetail._resume"): _RESUME_HELPER,
    ("detail/gui/pages.py", "ModelDetailPage._resume"): _RESUME_HELPER,
    ("detail/gui/pages.py", "RunDetailPage._retry"): "RunDetailPage._retry",
}

_ANIMATION = (
    "`gui/animation_export.run_export`, which shares the name: it writes a GIF or MP4 to a "
    "file the user picked, outside the experiment, and takes no lock"
)

#: ``(file, function) -> what the call is``, for a call that shares a launch's name and is not
#: that launch. An entry that no longer excuses a call fails.
NOT_A_LAUNCH: dict[tuple[str, str], str] = {
    ("detail/gui/clip_pane_window.py", "ClipPaneWindow.write"): _ANIMATION,
    ("detail/gui/clip_popup.py", "ClipPopup.write_view"): _ANIMATION,
    ("detail/gui/montage_export.py", "MontageExport.write_list"): _ANIMATION,
    ("detail/gui/montage_export.py", "MontageExport.write_montage"): _ANIMATION,
}


def launch_methods() -> set[str]:
    """Every function in ``detail/api/`` whose body calls ``require_experiment_lock``."""
    names = set()
    for path in sorted(API.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for call in ast.walk(fn):
                if isinstance(call, ast.Call) and _called_name(call) == LOCK_CALL:
                    names.add(fn.name)
                    break
    return names


def _called_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    if isinstance(call.func, ast.Name):
        return call.func.id
    return None


def _shows_refusal(node: ast.AST) -> bool:
    return any(
        isinstance(call, ast.Call) and _called_name(call) == "show_refusal"
        for call in ast.walk(node)
    )


def _reraises(handler: ast.ExceptHandler) -> bool:
    return any(isinstance(n, ast.Raise) for n in ast.walk(handler))


class _Site:
    """One call to a launch name, and what stands between its refusal and the user."""

    def __init__(self, name, line, scope, guard, deferred):
        self.name = name
        self.line = line
        self.scope = scope  # "Class.method" or "function": the outermost named function
        self.inner = None  # the innermost named function, for a re-raise's caller
        self.guard = (
            guard  # the innermost ``try`` around it in its own function, or None
        )
        self.deferred = (
            deferred  # inside a lambda or a nested def: runs later, elsewhere
        )


def launch_sites(source: str, names: set[str]) -> list[_Site]:
    """Every call to one of ``names`` in ``source``. Pure, so a negative case can hand it a
    literal."""
    sites = []

    def visit(node, classes, functions, guard, deferred):
        if isinstance(node, ast.ClassDef) and not functions:
            classes = classes + [node.name]
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            deferred = deferred or bool(functions)
            functions = functions + [node.name]
            guard = None  # a try around a def does not catch what the def raises later
        elif isinstance(node, ast.Lambda):
            deferred, guard = True, None
        elif isinstance(node, ast.Call) and _called_name(node) in names:
            scope = ".".join(classes + functions[:1]) or "<module>"
            site = _Site(_called_name(node), node.lineno, scope, guard, deferred)
            site.inner = functions[-1] if functions else None
            sites.append(site)
        if (
            isinstance(node, ast.Try) and node.handlers
        ):  # a bare try/finally catches nothing
            for child in node.body:
                visit(child, classes, functions, node, deferred)
            for child in node.handlers + node.orelse + node.finalbody:
                visit(child, classes, functions, guard, deferred)
            return
        for child in ast.iter_child_nodes(node):
            visit(child, classes, functions, guard, deferred)

    visit(ast.parse(source), [], [], None, False)
    return sites


def problems_in(
    rel: str,
    source: str,
    names: set[str],
    off_thread: dict[tuple[str, str], str],
    not_a_launch: dict[tuple[str, str], str] | None = None,
    sources: dict[str, str] | None = None,
) -> tuple[list[str], set[str], set[tuple[str, str]]]:
    """``(problems, names forwarded by a re-raise, table keys used)`` for one file.

    ``sources`` is every file's text by path, for a handler named ``file::function``.
    """
    problems, forwarded, used = [], set(), set()
    trees = {rel: ast.parse(source)}
    for site in launch_sites(source, names):
        where = f"{rel}:{site.line} .{site.name}("
        if (rel, site.scope) in (not_a_launch or {}):
            used.add((rel, site.scope))
            continue
        if site.guard is not None:
            handlers = [h for h in site.guard.handlers if not _reraises(h)]
            if len(handlers) < len(site.guard.handlers) and site.inner:
                forwarded.add(site.inner)
            for handler in handlers:
                caught = ast.unparse(handler.type) if handler.type is not None else ""
                if caught != "LAUNCH_REFUSALS" or not _shows_refusal(handler):
                    problems.append(f"{where} caught as {caught!r}")
            continue
        if site.deferred:
            handler_name = off_thread.get((rel, site.scope))
            if handler_name is None:
                problems.append(
                    f"{where} runs off the UI thread from {site.scope}, which is not in "
                    "OFF_THREAD with the handler its failure reaches"
                )
                continue
            used.add((rel, site.scope))
            handler_rel, _, qualname = handler_name.rpartition("::")
            handler_rel = handler_rel or rel
            if handler_rel not in trees and handler_rel in (sources or {}):
                trees[handler_rel] = ast.parse(sources[handler_rel])
            tree = trees.get(handler_rel)
            handler = _function(tree, qualname) if tree is not None else None
            if handler is None or not _shows_refusal(handler):
                problems.append(f"{where}: {handler_name} does not call show_refusal")
            continue
        problems.append(
            f"{where} in {site.scope} is not inside a try: its refusal escapes"
        )
    return problems, forwarded, used


def _function(tree: ast.Module, qualname: str) -> ast.AST | None:
    """The module-level function or the method ``Class.name`` called ``qualname``."""
    *owner, name = qualname.split(".")
    body = tree.body
    if owner:
        classes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
        found = [c for c in classes if c.name == owner[0]]
        if not found:
            return None
        body = found[0].body
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name == name:
                return node
    return None


def _scan() -> tuple[list[str], set[tuple[str, str]], int]:
    names = launch_methods() - set(NOT_SCANNED)
    sources = {
        path.relative_to(REPO).as_posix(): path.read_text(encoding="utf-8-sig")
        for path in sorted(GUI.rglob("*.py"))
    }
    problems, used, sites = [], set(), 0
    seen: set[str] = set()
    called: set[str] = set()
    reraised: set[str] = set()
    while (
        names - seen
    ):  # a re-raise makes its function a launch: follow it to a fixpoint
        new = names - seen
        seen |= new
        for rel, source in sources.items():
            found_here = launch_sites(source, new)
            sites += len(found_here)
            for name in new:
                if any(site.name == name for site in found_here):
                    called.add(name)
            found, forwarded, keys = problems_in(
                rel, source, new, OFF_THREAD, NOT_A_LAUNCH, sources
            )
            problems += found
            used |= keys
            names |= forwarded
            reraised |= forwarded
    # A refusal handed up to callers the scan cannot see (a slot Qt calls) is not caught.
    problems += [
        f"{name} re-raises a launch refusal, and nothing in detail/gui calls it"
        for name in sorted(reraised - called)
    ]
    return problems, used, sites


def test_the_launch_methods_are_derived_from_the_lock_call():
    """Not vacuous: the derived set is the real one, the comparison among it."""
    names = launch_methods()
    assert {
        "run_processing",
        "run_analysis",
        "run_comparison",
        "distill_keypoints",
        "run_export",
        "retry_run",
        "resume_training",
    } <= names, sorted(names)
    stale = sorted(set(NOT_SCANNED) - names)
    assert not stale, f"NOT_SCANNED names that are no longer launches: {stale}"


def test_every_window_that_starts_a_run_shows_its_refusals_through_show_refusal():
    problems, _used, sites = _scan()
    assert (
        sites >= 12
    ), f"the scan found {sites} launch calls in the app, too few to mean much"
    assert not problems, (
        "a window that starts a run lets a launch refusal escape, or shows it in its own way: "
        "catch `LAUNCH_REFUSALS` and call `show_refusal` (`gui/refusals.py`)\n  "
        + "\n  ".join(problems)
    )


def test_every_table_entry_still_matches_a_call():
    _problems, used, _sites = _scan()
    stale = sorted((set(OFF_THREAD) | set(NOT_A_LAUNCH)) - used)
    assert not stale, f"OFF_THREAD / NOT_A_LAUNCH entries that match no call: {stale}"


_WINDOW = """
from somewhere import LAUNCH_REFUSALS, show_refusal

class TrainModelDialog:
    def _run(self):
        try:
            self.run_handle = self._experiment.train_model(name)
        except (ValueError, FileNotFoundError) as exc:
            QMessageBox.critical(self, "Train model", str(exc))

    def _go(self):
        worker = Worker(lambda: self._experiment.train_model(name))
        worker.failed.connect(self._failed)

    def _failed(self, exc):
        QMessageBox.critical(self, "Train model", str(exc))

    def _bare(self):
        self._experiment.train_model(name)
"""


def test_the_scan_catches_each_way_a_refusal_gets_out():
    names = {"train_model"}
    problems, _f, _u = problems_in("w.py", _WINDOW, names, {})
    assert problems == [
        "w.py:7 .train_model( caught as '(ValueError, FileNotFoundError)'",
        "w.py:12 .train_model( runs off the UI thread from TrainModelDialog._go, which is "
        "not in OFF_THREAD with the handler its failure reaches",
        "w.py:19 .train_model( in TrainModelDialog._bare is not inside a try: its refusal "
        "escapes",
    ]
    listed = {("w.py", "TrainModelDialog._go"): "TrainModelDialog._failed"}
    problems, _f, used = problems_in("w.py", _WINDOW, names, listed)
    assert (
        "w.py:12 .train_model(: TrainModelDialog._failed does not call show_refusal"
        in (problems)
    )
    assert used == {("w.py", "TrainModelDialog._go")}


def test_the_scan_rejects_nothing_once_the_window_is_fixed():
    fixed = (
        _WINDOW.replace("(ValueError, FileNotFoundError)", "LAUNCH_REFUSALS")
        .replace(
            'QMessageBox.critical(self, "Train model", str(exc))',
            "show_refusal(self, 'T', exc)",
        )
        .replace(
            "    def _bare(self):\n        self._experiment.train_model(name)\n",
            "",
        )
    )
    listed = {("w.py", "TrainModelDialog._go"): "TrainModelDialog._failed"}
    assert problems_in("w.py", fixed, {"train_model"}, listed)[0] == []


def test_a_handler_in_another_file_is_read_from_that_file():
    """The fit windows' failures reach ``gui/launch.py``'s helper. The scan reads the named
    function where it is, and still rejects one that shows the refusal its own way or is
    not there."""
    names = {"train_model"}
    window = _WINDOW.replace("worker.failed.connect(self._failed)", "start(worker)")
    listed = {("w.py", "TrainModelDialog._go"): "helpers.py::start"}
    shows = "def start(worker):\n    show_refusal(None, 'T', worker.error)\n"
    own_way = "def start(worker):\n    QMessageBox.critical(None, 'T', 'no')\n"

    def off_thread_problems(sources):
        problems, _f, _u = problems_in("w.py", window, names, listed, None, sources)
        return [p for p in problems if p.startswith("w.py:12 ")]

    assert off_thread_problems({"helpers.py": shows}) == []
    wrong = "w.py:12 .train_model(: helpers.py::start does not call show_refusal"
    assert off_thread_problems({"helpers.py": own_way}) == [wrong]
    assert off_thread_problems({}) == [wrong]


def test_a_handler_that_reraises_makes_its_function_a_launch():
    source = """
class Panel:
    def launch(self, name):
        try:
            return self._experiment.distill_keypoints(name)
        except (FileNotFoundError, KeyError) as exc:
            raise ValueError(str(exc)) from exc
"""
    problems, forwarded, _used = problems_in("p.py", source, {"distill_keypoints"}, {})
    assert problems == [] and forwarded == {"launch"}
