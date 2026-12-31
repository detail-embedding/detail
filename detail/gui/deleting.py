"""Deleting an item from a page: off the UI thread, with one way to say it was refused.

A delete may wait up to a second for a file that is about to be closed, and clearing a large
item takes as long as its files do, so none runs inside the click (``storage/removal.py``).
"""

from collections.abc import Callable

from PyQt6.QtWidgets import QMessageBox
from PyQt6.QtWidgets import QWidget

from detail.gui.busy import run_busy


def run_delete(
    page: QWidget,
    title: str,
    delete: Callable[[], object],
    on_deleted: Callable[[], object] | None,
) -> None:
    """Run ``delete`` behind a busy overlay, then ``on_deleted``.

    The overlay covers the page's whole window, so the page cannot be left while the delete
    runs: a refusal delivered to a page that is gone would be dropped, and the item would
    stay without a word. A refusal is shown in a box titled ``title``; the page stays.
    """

    def refused(exc: BaseException) -> None:
        QMessageBox.critical(page, title, str(exc) or type(exc).__name__)

    run_busy(
        page.window(),
        delete,
        lambda _result: on_deleted() if on_deleted is not None else None,
        label="Deleting…",
        on_error=refused,
    )
