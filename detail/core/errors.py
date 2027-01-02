"""The error an ordinary input mistake raises, so every surface can show it as one line.

A user who hands DETAIL a YAML with a missing bracket, a CSV saved in the wrong encoding or
a file that is not an archive has made an everyday mistake, not found a bug. The reader that
notices raises :class:`UserInputError` with a message that names the file (and the line,
row or field) and says what to do. The CLI's root group turns it into ``Error: <message>``
and exit 1 (``detail/cli.py::_ConsoleSafeGroup.invoke``); the GUI's import dialogs already
catch ``ValueError`` and show the message.

It is a ``ValueError`` so every existing ``except (FileNotFoundError, ValueError)`` keeps
catching it. The CLI root catches **this type, not ``ValueError``**: a ``ValueError`` from a
real programming mistake still prints its traceback, where it can be reported and fixed.
"""


class UserInputError(ValueError):
    """An ordinary input mistake: the message names the thing and says how to fix it."""


class ItemInUseError(UserInputError):
    """An item could not be deleted, because a file in it is open or its folder may not be
    changed (``storage/removal.py``). The message says why and what became of the item.
    """


class StoredFormatError(UserInputError):
    """A stored file this Detail cannot read as its format (``DESIGN_PLAN.md`` §2).

    ``str(exc)`` is the sentence alone, the one line a surface with room for one line
    shows. ``detail`` is the second line where there is room: which file, and which number
    or member.

    Attributes:
        path: The file, relative POSIX from its root where that could be worked out.
        format: The name of the file's line in the table of formats.
        reason: The sentence; also ``str(exc)``.
        found: The number the file carries, when the number is the reason.
        supported: The highest number this Detail reads, when the number is the reason.
        detail: The one-line detail, or ``""``.
    """

    def __init__(
        self,
        reason: str,
        *,
        path: str = "",
        format: str = "",
        found: int | None = None,
        supported: int | None = None,
        detail: str = "",
    ) -> None:
        super().__init__(reason)
        self.reason = reason
        self.path = path
        self.format = format
        self.found = found
        self.supported = supported
        self.detail = detail

    @property
    def text(self) -> str:
        """The sentence, and the detail on a second line where there is one: what a
        surface with room for two lines shows (a dialog, a terminal)."""
        return f"{self.reason}\n{self.detail}" if self.detail else self.reason


class NewerFormatError(StoredFormatError):
    """The file was made by a newer Detail: it carries a higher number than this Detail
    reads. A member this Detail does not know is never the reason."""


class PreReleaseFormatError(StoredFormatError):
    """The file has a form written only before the first release."""


class UnreadableFileError(StoredFormatError):
    """The file is damaged: empty, not text, not parseable, or not the kind of file its
    place says it is."""


class OlderFormatAppendError(StoredFormatError):
    """A store an older Detail started was opened to be grown by this one."""


class CodeChangedError(UserInputError):
    """Detail's code changed since this process started; a launch now would mix two
    versions (``DESIGN_PLAN.md`` §6 *A run keeps its code*)."""


class CodeCopyError(UserInputError):
    """A run's copy of Detail's code could not be made. The message says why and what to
    do."""


class StillRunningError(UserInputError):
    """A cancel could not stop a process, or could not tell whether the process is
    Detail's and so left it alone. Nothing is recorded as cancelled: the message says
    which process, and what to do."""


class CodeCopyMissingError(RuntimeError):
    """A process of a run is not running the run's copy of Detail's code."""


class LibrariesChangedError(RuntimeError):
    """The libraries under a run's worker are not those its run started with, or the
    record of what it started with cannot be read."""


class GpuMemoryError(RuntimeError):
    """An interactive tool's model ran out of memory on a GPU (``DESIGN_PLAN.md`` §6
    *Interactive tools, and running out of GPU memory*).

    Raised where the tool's model runs (``core/gpus.py::GpuMemoryGuard``), in place of
    the GPU library's own out-of-memory error, which stays its cause (``__cause__``). A
    surface catches this one type and says which run of the queue is using that GPU
    (``api/queue.py::gpu_memory_text``); no surface reads an error's words to tell.

    ``str(exc)`` is the library's own text, unchanged, so a place that only shows a
    failure's text (a failed tool run's saved record) reads as it did before.

    Attributes:
        gpu_index: The GPU's number, as ``nvidia-smi`` shows it.
    """

    def __init__(self, gpu_index: int, reason: str) -> None:
        super().__init__(reason)
        self.gpu_index = gpu_index


class QueueError(ValueError):
    """Something asked of the job queue cannot be done (``DESIGN_PLAN.md`` §6 *The job
    queue*). The message says what, and what to do."""


class GrantIdentityError(QueueError):
    """A piece of the queue's file lists GPUs by number and does not hold which GPUs
    those are (``queue_store.granted_gpus``), so no process may be started for it: one
    started all the same would have no GPU assigned, or another one than was given."""


class QueueRefusedError(QueueError):
    """The queue's scheduler refused a request. The message is the scheduler's."""


class RunAlreadyQueuedError(QueueRefusedError):
    """A launch queued a run again that another launch had queued a moment before. The
    run is in the queue, by the other launch, and its record is that launch's: this one
    undoes nothing."""


class QueueNotAnsweringError(QueueError):
    """The queue's scheduler did not answer a request in time. The request stays in the
    queue folder, and the next scheduler applies it."""
