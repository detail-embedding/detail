"""``python -m detail.gui`` — launch the desktop GUI."""

import logging
import subprocess
import sys
import threading
import traceback
from importlib.resources import files

from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import QApplication, QMessageBox

from detail.api.queue import Queue
from detail.gui import ui_thread_gc
from detail.gui.app import MainWindow
from detail.gui.style import apply_style
from detail.core import child_python
from detail.core import codefiles
from detail.executor import local
from detail.storage import code_copies
from detail.storage import experiment_lock

APP_NAME = "detail"

_log = logging.getLogger(__name__)

#: How long the app waits, as it stops, for its ``bye`` to be written. A ``bye`` is one
#: small file in the queue's folder; a folder that does not answer must not keep the
#: app from closing.
BYE_WAIT_S = 5

#: How long a restart watches the new Detail for a start that fails. An update that needs
#: a library this environment lacks ends within its imports.
RESTART_WATCH_S = 15


def _set_macos_menu_name(name: str) -> None:
    """Set the macOS menu-bar app name (the bold entry next to the Apple menu).

    That name is the bundle's ``CFBundleName``; Qt can't set it for an unbundled
    ``python`` process, so patch the bundle info dict via pyobjc. Must run *before*
    ``QApplication`` (which starts ``NSApplication`` and reads it). Best-effort: a
    no-op off macOS or when ``pyobjc-framework-Cocoa`` isn't installed.
    """
    try:
        from Foundation import NSBundle

        bundle = NSBundle.mainBundle()
        info = bundle.localizedInfoDictionary() or bundle.infoDictionary()
        info["CFBundleName"] = name
    except Exception:  # noqa: BLE001 — cosmetic; never block launch on it
        pass


def configure_application(app: QApplication) -> None:
    """Apply the app's visual identity: Fusion style, name (window titles / taskbar),
    and the window/Dock icon. Split out from ``main`` so it's testable without
    ``app.exec()``."""
    apply_style(app)  # Fusion, one scrollbar look (gui/style.py, gui_design.md §3.1)
    app.setOrganizationName(
        APP_NAME
    )  # so a default QSettings() resolves a stable store
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_NAME)  # shown in window titles
    app.setDesktopFileName(APP_NAME)  # Linux: link to the .desktop entry
    icon_path = files("detail.gui") / "resources" / "app_icon.png"
    app.setWindowIcon(QIcon(str(icon_path)))  # Dock (macOS) / taskbar icon


def install_excepthook() -> None:
    """Report an exception that escapes a Qt slot instead of killing the app.

    PyQt6's default hook ends in ``qFatal()`` → SIGABRT, so a *single* unguarded read of
    something that vanished — a deleted experiment, a video root not registered on this
    machine — takes the whole window down mid-session, with no dialog and any unsaved
    edits lost. Nothing in a desktop app justifies that: the user should be told and left
    holding their work.

    This is an explicit isolation boundary (CLAUDE.md's carve-out for catching broadly).
    It is deliberately installed only by :func:`main`, never at import: under pytest the
    runner's own hook must keep failing tests loudly. ``KeyboardInterrupt`` passes
    straight through, and the traceback still goes to stderr, so nothing is hidden.
    """
    previous = sys.excepthook

    def hook(exc_type, exc, tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            previous(exc_type, exc, tb)
            return
        traceback.print_exception(exc_type, exc, tb)
        try:
            QMessageBox.critical(
                None,
                "Something went wrong",
                f"{exc_type.__name__}: {exc}\n\n"
                "The app is still running — your unsaved work is intact. "
                "Details were written to the terminal.",
            )
        except Exception:  # a dialog must never be the thing that kills the app
            pass

    sys.excepthook = hook


def _sweep_code_copies() -> None:
    """Remove the copies of Detail's code that nothing uses any more, off the UI thread
    (§6 *When a copy is removed*). The app does this once at its start; every launch does
    it too. A daemon thread: a sweep touches no widget, reports nothing, and must never
    keep the app from closing."""
    threading.Thread(
        target=code_copies.sweep, name="code-copies-sweep", daemon=True
    ).start()


def _tell_queue(tell, what: str) -> threading.Thread:
    """Tell the job queue of this computer that the app is open, or that it has stopped
    (``DESIGN_PLAN.md`` §6 *Interactive tools*), off the UI thread.

    An interactive tool of the app can load a model on a GPU without being in the queue.
    The app's ``hello`` is how the queue knows that memory for Detail's own, not another
    program's; its ``bye`` takes that back. Neither starts a scheduler and neither waits
    for an answer: each writes one small file. That file may be on a folder that is slow
    to answer, so it is written on a thread of its own.

    **The one place both are called from.** A queue folder that cannot be named or
    written (``ComputerIdError``, ``OSError``) is logged and stops nothing: the app
    opens, and closes, all the same.

    Args:
        tell: ``Queue.hello`` with its kind bound, or ``Queue.bye``.
        what: The request's name, for the log.

    Returns:
        The started thread, a daemon: it never keeps the app from closing.
    """

    def run() -> None:
        try:
            tell()
        except (experiment_lock.ComputerIdError, OSError):
            _log.exception("could not send %s to the job queue", what)

    thread = threading.Thread(target=run, name=f"queue-{what}", daemon=True)
    thread.start()
    return thread


def _say_hello() -> threading.Thread:
    """Send the app's ``hello`` to the queue, once its window is built."""
    return _tell_queue(lambda: Queue.local().hello("app"), "hello")


def _say_bye() -> None:
    """Send the app's ``bye`` to the queue as the app stops, and give it a moment to be
    written: the process ends right after, and a thread still writing would be cut."""
    _tell_queue(lambda: Queue.local().bye(), "bye").join(BYE_WAIT_S)


def _start_again() -> None:
    """Start Detail again after its window closed for a restart (§15).

    A new process, since this one has the old code loaded. It is started as every child
    that imports ``detail`` is, so it runs the package this one ran, updated. The old
    window is gone by now, so a start that fails would leave the user with nothing on
    screen: it is watched for a moment, and said.
    """
    title = "Restart Detail"
    try:
        started = subprocess.Popen(
            child_python.module_command("detail.gui"),
            env=child_python.module_env(),
            stdin=subprocess.DEVNULL,
            **local.new_process_group_kwargs(),
        )
    except OSError as exc:
        QMessageBox.critical(
            None,
            title,
            f"Detail could not be started again:\n{exc}\n\nStart it yourself.",
        )
        return
    try:
        ended = started.wait(timeout=RESTART_WATCH_S)
    except subprocess.TimeoutExpired:
        return  # it is running
    if ended != 0:
        QMessageBox.critical(
            None,
            title,
            "Detail closed again while it was starting. The reason is in the terminal "
            "Detail was started from.\n\nIf the update needs new libraries, install Detail "
            "again as Update Detail in the docs says, then start it yourself.",
        )


def main() -> int:
    # First: the code this process started with, so a launch made after an update is
    # refused (§6 *A run keeps its code*). Then the sweep, which the start record precedes.
    codefiles.note_started_code()
    _sweep_code_copies()
    _set_macos_menu_name(APP_NAME)  # before QApplication — see the helper's docstring
    app = QApplication(sys.argv)
    install_excepthook()  # before any window exists, so early failures are reported too
    configure_application(app)
    ui_thread_gc.install(app)  # the collector never runs on a worker thread
    # Before the window is built: the app's holder files say `app` (§6, the experiment lock).
    experiment_lock.set_process_kind("app")
    window = MainWindow()
    window.show()
    hello = _say_hello()
    code = app.exec()
    # The hello first: a bye written before it would be taken back by it.
    hello.join(BYE_WAIT_S)
    _say_bye()
    if window.restart_wanted:
        _start_again()
    return code


if __name__ == "__main__":
    sys.exit(main())
