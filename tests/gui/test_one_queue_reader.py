"""One reader of the job queue for the app: no other file under ``detail/gui/`` reads the
queue on a timer.

**The class: the same background poll written once for each place that needs it.** Active
processes, the queue's line on a run's page and the strip under the top buttons each read
the queue on their own timer, and each had its own flags for a read that is slow, that
fails, or that started before a change and lands after it. A rule learned in one (drop
what was read before the user's own change) had to be learned again in the next. They now
listen to ``gui/queue_reader.py``, whose own tests are ``tests/gui/test_queue_reader.py``.

**What the scan sees.** In each file, what every timer calls (``timeout.connect``,
``QTimer.singleShot``, ``timerEvent``), and what that calls in turn in the same file, by
name, also on a worker thread. Any use there of the queue's two modules (``detail.api.queue``,
``detail.storage.queue_store``) is an offence. A read that a timer reaches through
another file is not seen.
"""

import ast
import pathlib

import detail

GUI = pathlib.Path(detail.__file__).parent / "gui"
READER = GUI / "queue_reader.py"
QUEUE_MODULES = ("detail.api.queue", "detail.storage.queue_store")
_FUNCTION = (ast.FunctionDef, ast.AsyncFunctionDef)
#: The calls that set a timer, and those that run what they are given.
TIMED = ("connect", "singleShot")
RUN_FOR_IT = ("singleShot", "BackgroundCall", "BackgroundEach", "run_busy")


def _queue_names(tree: ast.Module) -> set[str]:
    """The names a file calls the queue's modules, their functions and ``Queue`` by."""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                whole = f"{node.module}.{alias.name}"
                calls = alias.name == "Queue" or alias.name.islower()
                if whole in QUEUE_MODULES or (node.module in QUEUE_MODULES and calls):
                    names.add(alias.asname or alias.name)
        elif isinstance(node, ast.Import):
            names |= {a.asname for a in node.names if a.name in QUEUE_MODULES} - {None}
    return names


def _last_name(node: ast.AST) -> str | None:
    return getattr(node, "attr", None) or getattr(node, "id", None)


def _handed_over(call: ast.Call) -> list[ast.AST]:
    """What a call has run for it: by a worker thread, or by a timer."""
    on = getattr(call.func, "value", None)
    ticks = _last_name(call.func) == "connect" and _last_name(on) == "timeout"
    return call.args if ticks or _last_name(call.func) in RUN_FOR_IT else []


def _run_by(code: ast.AST) -> list[ast.AST]:
    """Every node ``code`` runs, with what it hands to a worker. A lambda or an inner
    function it only makes (a button's) is not run by it."""
    made = (ast.Lambda, *_FUNCTION)
    left = list(ast.iter_child_nodes(code)) if isinstance(code, made) else [code]
    found = []
    while left:
        node = left.pop()
        if isinstance(node, made):
            continue
        found.append(node)
        left += ast.iter_child_nodes(node)
        if isinstance(node, ast.Call):
            left += [a.body for a in _handed_over(node) if isinstance(a, ast.Lambda)]
    return found


def queue_reads_on_a_timer(source: str) -> list[str]:
    """What in ``source`` uses the job queue and is reached from a timer."""
    tree = ast.parse(source)
    names = _queue_names(tree)
    defined = [node for node in ast.walk(tree) if isinstance(node, _FUNCTION)]
    methods = {
        id(each)
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef)
        for each in node.body
    }

    def of_this_file(node: ast.AST) -> list[ast.AST]:
        """The functions ``name``, or the methods ``self.name``, may be."""
        on_self = _last_name(getattr(node, "value", None)) == "self"
        return [
            each
            for each in defined
            if each.name == _last_name(node)
            and (on_self if id(each) in methods else isinstance(node, ast.Name))
        ]

    offences, seen = set(), set()
    left = [each for each in defined if each.name == "timerEvent"]
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _last_name(node.func) in TIMED:
            for each in _handed_over(node):
                left += [each, *of_this_file(each)]
    while left:
        code = left.pop()
        if id(code) in seen:
            continue
        seen.add(id(code))
        run = _run_by(code)
        constants = [
            node.value
            for node in run
            if isinstance(node, ast.Attribute) and node.attr.isupper()
        ]
        for node in run:
            if (
                isinstance(node, ast.Name)
                and node.id in names
                and node not in constants
            ):
                offences.add(getattr(code, "name", "the timer's own call"))
            if isinstance(node, ast.Call):
                for each in (node.func, *_handed_over(node)):
                    left += of_this_file(each)
    return sorted(offences)


def test_only_the_reader_reads_the_queue_on_a_timer():
    files = [path for path in sorted(GUI.rglob("*.py")) if path != READER]
    offences = {
        path.relative_to(GUI).as_posix(): found
        for path in files
        if (found := queue_reads_on_a_timer(path.read_text(encoding="utf-8-sig")))
    }
    assert offences == {}, (
        "these read the job queue on a timer of their own. Listen to the window's one "
        f"reader instead (gui/queue_reader.py::queue_reader): {offences}"
    )


_A_PAGE = """
from detail.api import queue as api_queue
from detail.api.queue import Queue
from detail.storage import queue_store

def _read_it():
    return Queue.local().state()

class Page:
    def __init__(self):
        self._timer = QTimer(self)
        self._timer.timeout.connect({callback})

    def _tick(self):
        self._read()

    def _read(self):
        call = BackgroundCall(_read_it, receiver=self)
        call.start()

    def _paint(self):
        self.pause.clicked.connect(lambda: Queue.local().pause())
        self.setToolTip(queue_store.BEING_REMOVED_TEXT)
"""


def test_the_scan_would_catch_a_poll_of_the_queue():
    """As each of the three places read it before they shared a reader, and the other
    ways a person would write one."""
    through_a_worker = _A_PAGE.format(callback="self._tick")
    assert queue_reads_on_a_timer(through_a_worker) == ["_read_it"]
    for callback in (
        "lambda: self._read()",
        "lambda: Queue.local().find(a, b, c)",
        "queue_store.read_queue",
        "lambda: api_queue.listed_runs()",
    ):
        assert queue_reads_on_a_timer(_A_PAGE.format(callback=callback)), callback
    again = (
        "from detail.api.queue import Queue as Q\n"
        "def read():\n    Q.local().state()\n    QTimer.singleShot(2000, read)\n"
    )
    assert queue_reads_on_a_timer(again) == ["read"]
    event = (
        "import detail.storage.queue_store as store\n"
        "class P:\n    def timerEvent(self, e):\n        store.read_queue()\n"
    )
    assert queue_reads_on_a_timer(event) == ["timerEvent"]


def test_the_scan_leaves_a_timer_that_reads_no_queue_alone():
    """A file may hold both a timer and a request to the queue: a button's, or a page's
    reading handed to the one reader."""
    assert queue_reads_on_a_timer(_A_PAGE.format(callback="self._paint")) == []
