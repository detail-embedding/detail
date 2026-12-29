"""One line of news about the app, in a strip under the main window's top buttons
(``DESIGN_PLAN.md`` §15, *A run's code in the API, the CLI and the app*).

Some news is about the app, not about a page or an experiment: Detail was updated under
the open window. A transient status message is the wrong place for it, because the next
message replaces it, and a page is the wrong place, because the next page replaces that.
The status bar is too: at the bottom right corner of the window nobody saw it. So it is a
strip of the window itself, above the page: it stays while the news is true, on every page,
with an experiment open or with none.

The widget says the news and, when it is given a ``route_text``, offers one button that
leads to it. It has no dismiss button: the line goes when what it reports is no longer
true, so a user cannot hide a warning that still holds.
"""

from PyQt6.QtCore import QEvent
from PyQt6.QtCore import Qt
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QFrame
from PyQt6.QtWidgets import QHBoxLayout
from PyQt6.QtWidgets import QLabel
from PyQt6.QtWidgets import QPushButton
from PyQt6.QtWidgets import QSizePolicy

from detail.gui.status_color import set_label_color
from detail.gui.status_color import warn_ink


class StatusNotice(QFrame):
    """One line of news about the app, with an optional way to it."""

    #: The notice's button was clicked. Only a notice built with a ``route_text`` has one.
    routed = pyqtSignal()

    def __init__(self, route_text: str | None = None) -> None:
        """``route_text`` labels the button that leads to the news; ``None``: no button."""
        super().__init__()
        self.setFrameShape(QFrame.Shape.StyledPanel)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        self._label = QLabel("")
        self._label.setWordWrap(True)  # a narrow window wraps the line, never widens
        # Set here: the shell makes a page's text selectable, and this strip is not a
        # page. A user quotes this line when they ask what it means.
        self._label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self._ink()
        layout.addWidget(self._label, 1)
        if route_text is not None:
            button = QPushButton(route_text)
            # As wide as its text: the line beside it takes the spare width.
            button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(self.routed)
            layout.addWidget(button)
        self.hide()

    def changeEvent(self, event) -> None:
        """Pick the ink again when the theme changes under the open window."""
        super().changeEvent(event)
        if event.type() == QEvent.Type.PaletteChange:
            self._ink()

    def _ink(self) -> None:
        set_label_color(self._label, warn_ink(self))

    def text(self) -> str | None:
        """The line on show, or ``None`` when the notice is hidden."""
        return None if self.isHidden() else self._label.text()

    def set_text(self, text: str | None) -> None:
        """Show ``text`` in the warning ink, selectable; hide when None."""
        if text is None:
            self._label.setText("")
            self.hide()
            return
        self._label.setText(text)
        self.show()
