"""What the file check found, in a window (``DESIGN_PLAN.md`` §15).

The experiment overview's **Check this experiment's files** reads every file of the
experiment (``api/file_check.py``) behind a bar, then opens :class:`FileCheckDialog` with
the report. The dialog reads nothing itself: it is handed the report, and its summary and
its **Copy report** come from the same functions the command line prints with
(``file_check.summary_line``, ``counts_line``, ``report_text``), so the two never differ.

A reason is always the message a person can act on, never a status code.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtWidgets import QCheckBox, QDialogButtonBox, QLabel

from detail.api import file_check
from detail.core import formats
from detail.gui.dialog import Dialog
from detail.gui.pages import MONO, IndexTable
from detail.gui.status_color import ERROR, set_label_color
from detail.gui.tables import give_slack_to
from detail.gui.tables import refit_slack

EVERY_FILE_READ = "(every file was read)"
SHOW_ALL = "Show all files"
COPY = "Copy report"

_HEADERS = ["File", "What it is", "Number", "Result"]
_NO_NUMBER = "—"
_NO_LIMIT = 16777215  # Qt's QWIDGETSIZE_MAX
#: Column -> the most width its content may claim: the file's path, what it is.
_WIDEST = {0: 440, 1: 240}


def _what(result: file_check.FileResult) -> str:
    """The format's title, as the table of formats words it."""
    if result.format is None:
        return "not a Detail file"
    return formats.get(result.format).title


class FileCheckDialog(Dialog):
    """The report of one file check: what was read, and each file that could not be."""

    def __init__(self, report: file_check.FileCheckReport, parent=None) -> None:
        super().__init__(parent)
        self._report = report
        self.setWindowTitle(f"Files of {report.experiment}")
        body = self.body()
        body.addWidget(QLabel(file_check.summary_line(report)))
        body.addWidget(QLabel(file_check.counts_line(report)))
        for problem in report.feature_problems:
            line = QLabel(problem)
            line.setWordWrap(True)
            set_label_color(line, ERROR)
            body.addWidget(line)
        self._table = IndexTable(_HEADERS, empty_text=EVERY_FILE_READ, navigable=False)
        # With nothing to list the table is its notice, which belongs under the summary
        # lines, not in the middle of the height the table would have had.
        for notice in self._table.findChildren(QLabel):
            notice.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        # The reason is the column a person reads, so it takes the spare width.
        give_slack_to(self._table.view, _HEADERS.index("Result"))
        # The table takes the spare height: with every file shown it is the whole point
        # of the window, and without the factor the slack sat between the summary lines.
        body.addWidget(self._table, 1)
        self._show_all = QCheckBox(SHOW_ALL)
        self._show_all.toggled.connect(self._fill)
        body.addWidget(self._show_all)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        copy = buttons.addButton(COPY, QDialogButtonBox.ButtonRole.ActionRole)
        copy.clicked.connect(self._copy)
        buttons.rejected.connect(self.reject)
        self.set_buttons(buttons)
        self._fill(False)
        self.resize(1040, 520)

    def shown_files(self) -> tuple[file_check.FileResult, ...]:
        """The files in the table: the ones that could not be read, or every file."""
        return (
            self._report.files if self._show_all.isChecked() else self._report.problems
        )

    def _fill(self, _all: bool) -> None:
        files = self.shown_files()
        self._table.set_rows(
            [
                (
                    result.path,
                    _what(result),
                    _NO_NUMBER if result.number is None else str(result.number),
                    file_check.result_text(result),
                )
                for result in files
            ]
        )
        view = self._table.view
        # The shared table fits its height to its rows, for a page that stacks tables.
        # Here it is the one table of a window a person resizes, so it takes what there is.
        view.setMinimumHeight(0)
        view.setMaximumHeight(_NO_LIMIT)
        # A long path or title must not push the reason off the right edge: each is
        # shown in full by its tooltip, and its border can be dragged.
        for column, widest in _WIDEST.items():
            view.setColumnWidth(column, min(view.columnWidth(column), widest))
        refit_slack(view)
        model = view.model()
        for row, result in enumerate(files):
            model.item(row, 0).setFont(MONO)
            model.item(row, 0).setToolTip(result.path)
            # The whole reason and its detail, for a column too narrow to show them.
            detail = file_check.detail_text(result)
            if result.status in file_check.PROBLEMS:
                tip = file_check.result_text(result)
                model.item(row, 3).setToolTip(f"{tip}\n{detail}" if detail else tip)

    def report_text(self) -> str:
        """What **Copy report** copies: the text ``detail experiment check`` prints, with
        ``--all`` when every file is shown."""
        return file_check.report_text(
            self._report, all_files=self._show_all.isChecked()
        )

    def _copy(self) -> None:
        QGuiApplication.clipboard().setText(self.report_text())
