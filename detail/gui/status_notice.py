"""One line of news in the main window's status bar (``DESIGN_PLAN.md`` §15, *A run's code
in the API, the CLI and the app*).

Some news is about the app, not about a page or an experiment: Detail was updated under
the open window. A transient status message is the wrong place for it, because the next
message replaces it, and a page is the wrong place, because the next page replaces that.
So it is a permanent widget of the status bar, beside the import and preview bars: it
stays while the news is true, on every page, with an experiment open or with none.

The widget says the news and, when it is given a ``route_text``, offers one button that
leads to it. It has no dismiss button: the line goes when what it reports is no longer
true, so a user cannot hide a warning that still holds.
"""

from PyQt6.QtCore import Qt
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QFrame
from PyQt6.QtWidgets import QHBoxLayout
from PyQt6.QtWidgets import QLabel
from PyQt6.QtWidgets import QPushButton
from PyQt6.QtWidgets import QSizePolicy

from detail.gui.status_color import WARN
from detail.gui.status_color import set_label_color


class StatusNotice(QFrame):
    """One line of news in the main window's status bar, with an optional way to it."""

    #: The notice's button was clicked. Only a notice built with a ``route_text`` has one.
    routed = pyqtSignal()

    def __init__(self, route_text: str | None = None) -> None:
        """``route_text`` labels the button that leads to the news; ``None``: no button."""
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._label = QLabel("")
        # Set here: the shell makes a page's text selectable, and the status bar is not a
        # page. A user quotes this line when they ask what it means.
        self._label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        set_label_color(self._label, WARN)
        layout.addWidget(self._label)
        if route_text is not None:
            button = QPushButton(route_text)
            # As wide as its text: a button grows by default, and this row has nothing
            # else to take the spare width a status bar may hand it.
            button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            button.clicked.connect(self.routed)
            layout.addWidget(button)
        self.hide()

    def text(self) -> str | None:
        """The line on show, or ``None`` when the notice is hidden."""
        return None if self.isHidden() else self._label.text()

    def set_text(self, text: str | None) -> None:
        """Show ``text`` in WARN, selectable; hide when None."""
        if text is None:
            self._label.setText("")
            self.hide()
            return
        self._label.setText(text)
        self.show()
