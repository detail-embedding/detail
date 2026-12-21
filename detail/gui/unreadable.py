"""Showing an item a listing could not read: a row, a card, and what clicking it says (#152).

One unreadable file — a hand edit, a sync conflict, an interrupted copy, a file this user may
not read — used to cost the whole listing: the experiment would not open, or the Recordings
table and the rail went empty with nothing said. A listing now returns what it could not read
(`storage.dirscan.Listing`), and a surface shows it where the item would have been. Clicking
it opens :class:`UnreadableDialog`, which says which file, why, that nothing was deleted, and
offers the folder it is in.

**Two causes have wording of their own: a file a newer Detail made (#174), and one only a
pre-release Detail made (#185).** Nothing is wrong with either file, so "fix or replace the
file" would be advice to break it: the card shows the sentence, which says what to do or that
nothing can be done, and the dialog says to update Detail or to make the item again.
:func:`refusal_sentence` tells them apart by the error's text (`records.NEWER_ENDING`,
`records.PRE_RELEASE`), because an ``UnreadableEntry`` keeps the message and not the
exception. Before, only a newer *experiment* was told apart: a pre-release experiment's card
showed its detail line with no sentence, and its dialog, like a newer recording's, said to fix
the file.
"""

import contextlib
import os
from dataclasses import replace
from pathlib import Path

from PyQt6.QtWidgets import QDialogButtonBox, QLabel

from detail.core import records
from detail.gui.dialog import Dialog
from detail.gui.status_color import WARN
from detail.gui.status_color import set_label_color
from detail.storage import dirscan
from detail.storage.dirscan import UnreadableEntry

#: What a row or card says in place of the name it could not read.
CANNOT_BE_READ = "cannot be read"

_KIND_TITLES = {"experiment": "Experiment", "recording": "Recording"}


def failure(kind: str, item_id: str, root: Path, exc: BaseException) -> UnreadableEntry:
    """An item a background read failed on, worded as a listing words one it skipped (#157).

    ``root`` is the folder the item lives in: a file the error names is shown relative to it,
    as a listing's row shows it, and the full message is ``reason``, for a tooltip.
    """
    root = Path(root)
    filename = getattr(exc, "filename", None)
    path = ""
    if filename:
        with contextlib.suppress(ValueError):
            path = Path(filename).relative_to(root).as_posix()
    entry = dirscan.unreadable_entry(kind, item_id, path, exc)
    return replace(entry, detail=entry.detail.replace(f"{root}{os.sep}", ""))


def refusal_sentence(entry: UnreadableEntry) -> str | None:
    """The sentence, when ``entry``'s file is whole and this Detail refuses it: one a newer
    Detail made, or one only a pre-release Detail made. ``None`` for any other cause."""
    for line in entry.reason.splitlines():
        if line == records.PRE_RELEASE or line.endswith(records.NEWER_ENDING):
            return line
    return None


def made_by_pre_release_detail(entry: UnreadableEntry) -> bool:
    """Whether ``entry`` is an item this Detail refused as made by a pre-release one (#185)."""
    return refusal_sentence(entry) == records.PRE_RELEASE


def failure_line(entry: UnreadableEntry) -> str:
    """``cannot be read: <why>`` — the line a card shows in place of what it lost.

    A refused permission is already worded ``<file> cannot be read: Permission denied``
    (`dirscan.unreadable_entry`), and says it once. A file a newer or a pre-release Detail
    made shows its sentence alone (``DESIGN_PLAN.md`` §2: a surface with room for one line
    shows the sentence); which file, and what in it, is the detail, which the tooltip and
    the dialog show.
    """
    sentence = refusal_sentence(entry)
    if sentence is not None:
        return sentence
    if CANNOT_BE_READ in entry.detail:
        return entry.detail
    return f"{CANNOT_BE_READ}: {entry.detail}"


def table_notice(what: str, entry: UnreadableEntry) -> str:
    """What an index table says when its rows could not be read, in place of "reading…".

    Before, the failure was dropped and the table said "(reading analysis runs…)" for as
    long as the page was open (#157).
    """
    return f"({what} could not be read: {entry.detail})"


def item_label(entry: UnreadableEntry) -> str:
    """``run_004 — cannot be read``: a rail row, a run-history row, the item page's heading."""
    return f"{entry.id} — {CANNOT_BE_READ}"


def tooltip(entry: UnreadableEntry) -> str:
    """The reason, and on a second line which file, and what in it."""
    if entry.detail and entry.detail not in entry.reason:
        return f"{entry.reason}\n{entry.detail}"
    return entry.reason


def run_file_line(entry: UnreadableEntry) -> str:
    """``machine.yaml: cannot be read — <reason>``, where the file's content would be."""
    name = entry.path.rsplit("/", 1)[-1]
    return f"{name}: {CANNOT_BE_READ} — {entry.reason}"


def recordings_note(count: int) -> str:
    """A launch window's note under its recordings list."""
    recordings = "1 recording" if count == 1 else f"{count} recordings"
    return f"{recordings} {CANNOT_BE_READ}"


def row_label(entry: UnreadableEntry) -> str:
    """``recording_001   (cannot be read)``: the id is all there is, the name is in the file."""
    return f"{entry.id}   ({CANNOT_BE_READ})"


class RunFilesNote(QLabel):
    """On a run's page, a line for each file beside the run's outputs that cannot be read
    (``machine.yaml``, ``resources.yaml``): ``{file}: cannot be read — {reason}``.

    Such a file costs only itself, so the run is shown as usual and this says what is
    missing and why, where the file's content would be. ``read`` returns the run's
    ``run_file`` entries; it opens a few small files, so it runs off the UI thread, and
    the note stays hidden when there is nothing to say.
    """

    def __init__(self, read, parent=None) -> None:
        super().__init__("", parent)
        self.setWordWrap(True)
        self.setVisible(False)
        set_label_color(self, WARN)
        # Lazily: `gui.workers` is heavier than this module, which Home imports.
        from detail.gui.workers import BackgroundCall

        self._worker = BackgroundCall(read, receiver=self)
        self._worker.done.connect(self.show_entries)
        self._worker.failed.connect(self.show_failure)
        self._worker.start()

    def show_failure(self, exc: BaseException) -> None:
        """Say the check itself failed, where its answer would have gone."""
        self.setText(f"This run's files could not be checked: {exc}")
        self.setToolTip("")
        self.setVisible(True)

    def show_entries(self, entries) -> None:
        self.setText("\n".join(run_file_line(entry) for entry in entries))
        self.setToolTip("\n".join(tooltip(entry) for entry in entries))
        self.setVisible(bool(entries))


class UnreadableDialog(Dialog):
    """What an unreadable item's row or card opens: which file, why, and its folder.

    ``root`` is the folder ``unreadable.path`` is relative to: the experiment's own folder.
    """

    def __init__(self, unreadable: UnreadableEntry, root: Path, parent=None) -> None:
        super().__init__(parent)
        self._entry = unreadable
        self._file = Path(root) / unreadable.path
        kind = _KIND_TITLES.get(unreadable.kind, unreadable.kind.capitalize())
        self.setWindowTitle(f"{kind} {CANNOT_BE_READ}")
        body = self.body()
        heading = QLabel(f"{kind} {unreadable.id} {CANNOT_BE_READ}.")
        font = heading.font()
        font.setBold(True)
        heading.setFont(font)
        body.addWidget(heading)
        refused = refusal_sentence(unreadable)
        # The short form: the full path is the File line below, not twice. A file a newer
        # or a pre-release Detail made gets its sentence, then the detail: the number
        # found, or which pre-release form it is.
        reason = QLabel(tooltip(unreadable) if refused else unreadable.detail)
        reason.setWordWrap(True)
        body.addWidget(reason)
        body.addWidget(QLabel(f"File: {self._file}"))
        after = (
            "The other experiments are not affected."
            if unreadable.kind == "experiment"
            else "The rest of the experiment is not affected."
        )
        # Nothing is wrong with a file a newer or a pre-release Detail made, so "fix or
        # replace" would be advice to break it.
        if refused is None:
            remedy = "Fix or replace the file, then open the experiment again."
        elif made_by_pre_release_detail(unreadable):
            remedy = (
                "This version of Detail does not read it. Make it again with this "
                "version."
            )
        else:
            remedy = "Update Detail on this computer, then open the experiment again."
        note = QLabel(f"Nothing was deleted. {after} {remedy}")
        note.setWordWrap(True)
        body.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        open_folder = buttons.addButton(
            "Open folder", QDialogButtonBox.ButtonRole.ActionRole
        )
        open_folder.clicked.connect(self._open_folder)
        buttons.rejected.connect(self.reject)
        self.set_buttons(buttons)

    def _open_folder(self) -> None:
        # Lazily: `gui.pages` imports this module, and its helper is the one that checks
        # whether the OS actually opened anything (#475).
        from detail.gui.pages import _open_local_path

        _open_local_path(self, self._file.parent)
