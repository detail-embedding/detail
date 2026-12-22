"""How a window that starts a run shows why the run did not start.

One function for all of them (`gui/launch.py::_launch_in_background`, the fit windows, the
run pages' Retry and Resume, the export window), so a refusal reads the same from each and
none lets one escape its Qt slot as a traceback. Before this, each window caught its own
pair of exception types, and the experiment lock's refusals (``RuntimeError``s) were caught
by none of them.
"""

from PyQt6.QtWidgets import QMessageBox
from PyQt6.QtWidgets import QWidget

from detail.core.protocols import ModelNotReadyError
from detail.storage.experiment_lock import ComputerIdError
from detail.storage.experiment_lock import ExperimentInUseError

#: What a launch refuses with: the user's input or the state of the experiment, said in words
#: meant for them. Every window that starts a run shows them through :func:`show_refusal`,
#: from the handler its launch's failure reaches (a launch runs off the UI thread, so there
#: is no ``try`` around it); anything else is a bug and keeps its type in the message.
LAUNCH_REFUSALS: tuple[type[BaseException], ...] = (
    ValueError,  # UserInputError and its subclasses
    FileNotFoundError,  # what the fit windows show today
    ModelNotReadyError,
    ExperimentInUseError,  # the experiment lock (a RuntimeError)
    ComputerIdError,  # the experiment lock (a RuntimeError)
)


def refusal_text(exc: BaseException) -> str:
    """The exception's text alone for a refusal, ``"{type}: {text}"`` for anything else."""
    if isinstance(exc, LAUNCH_REFUSALS):
        return str(exc)
    return f"{type(exc).__name__}: {exc}"


def show_refusal(parent: QWidget, title: str, exc: BaseException) -> None:
    """Show why a run did not start, in a critical message box.

    The one function every window that starts a run shows its refusals through, so a refusal
    reads the same from each of them and none lets one escape its slot as a traceback.
    """
    QMessageBox.critical(parent, title, refusal_text(exc))
