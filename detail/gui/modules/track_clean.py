"""Track-clean module UI (§13): which track, and the file of frames to leave out of it.

The file is read when it is chosen, so a misspelled recording shows here and not as a refused
launch. Recordings the list does not name stay covered: each gets an unchanged copy, which
keeps the batch one run for the stages after it.

``load_config`` stays the base no-op: both fields name this launch's data.
"""

from pathlib import Path

from PyQt6.QtWidgets import QFileDialog
from PyQt6.QtWidgets import QHBoxLayout
from PyQt6.QtWidgets import QLabel
from PyQt6.QtWidgets import QPushButton
from PyQt6.QtWidgets import QSizePolicy
from PyQt6.QtWidgets import QWidget

from detail.configs.track_clean import TrackCleanConfig
from detail.gui._pydantic_form import field_meta
from detail.gui.busy import run_busy
from detail.gui.forms import ConfigForm
from detail.gui.help_ui import field_label
from detail.gui.modules._common import UpstreamSpecPicker
from detail.gui.modules.registry import ConfigWidget
from detail.gui.modules.registry import ModuleUI
from detail.gui.modules.registry import register_module_ui
from detail.gui.status_color import ERROR
from detail.gui.status_color import MUTED
from detail.gui.status_color import set_label_color
from detail.storage import frame_list

_NO_FILE = "No file chosen"


def _summary(name: str, frames: list[dict], recording_names: dict[str, str]) -> str:
    """``name: 155 frames in 2 recordings`` and each recording's own count."""
    by_recording: dict[str, list[dict]] = {}
    for span in frames:
        by_recording.setdefault(span["recording_id"], []).append(span)
    lines = []
    total = 0
    for recording_id, spans in by_recording.items():
        # Per class: one frame listed for two animals is left out of two tracks.
        by_class: dict[str | None, list[dict]] = {}
        for span in spans:
            by_class.setdefault(span["class_name"], []).append(span)
        counts = {
            c: frame_list.count_frames(of_class) for c, of_class in by_class.items()
        }
        total += sum(counts.values())
        detail = ", ".join(
            f"{n:,}" if c is None else f"{n:,} {c}" for c, n in counts.items()
        )
        lines.append(f"{recording_names.get(recording_id, recording_id)}: {detail}")
    n = len(by_recording)
    head = (
        f"{name}: {total:,} frame{'' if total == 1 else 's'} in "
        f"{n} recording{'' if n == 1 else 's'}"
    )
    return "\n".join([head, *lines])


class _TrackCleanConfig(ConfigWidget):
    def __init__(self):
        super().__init__()
        self._experiment = None
        self._model_names: dict = {}
        self._frames: list[dict] = []
        self._config_form = ConfigForm(self)
        form = self._config_form.main
        intro = QLabel(
            "Makes a copy of a track without the frames you list. The track itself is kept."
        )
        intro.setWordWrap(True)
        form.addRow(intro)
        self._source = UpstreamSpecPicker("tracking")
        self._source.combo.currentIndexChanged.connect(
            lambda _index: self.coverage_changed.emit()
        )
        form.addRow(
            field_label("track_clean", "source_spec", "Track to clean:"),
            self._source.combo,
        )
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        self._choose = QPushButton("Choose file…")
        self._choose.setToolTip(field_meta(TrackCleanConfig, "frames")["help"])
        self._choose.clicked.connect(self._browse)
        layout.addWidget(self._choose)
        layout.addStretch(1)
        form.addRow(field_label("track_clean", "frames", "Frames to leave out:"), row)
        self._status = QLabel(_NO_FILE)
        self._status.setWordWrap(True)
        self._status.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        set_label_color(self._status, MUTED)
        form.addRow(self._status)

    def on_experiment_set(self, experiment) -> None:
        self._experiment = experiment
        self._model_names = experiment.model_names() if experiment is not None else {}

    def resolve_recordings(self, recordings: list) -> dict:
        return {
            "groups": self._source.resolve(recordings, self._model_names),
            "total": len(recordings),
        }

    def apply_recordings(self, recordings: list, resolved: dict) -> None:
        self._source.apply(resolved["groups"], resolved["total"])
        if self._source.combo.count() == 0:
            self._source.combo.addItem(
                "(no tracking run in the selected recordings)", None
            )

    def on_recordings_changed(self, recordings: list) -> None:
        self.apply_recordings(recordings, self.resolve_recordings(recordings))

    def prefer_upstream_spec(self, module_id: str, spec: dict) -> None:
        """Opened from a tracking run's page: start on that run."""
        if module_id == "tracking":
            self._source.prefer(spec)

    def covered_recording_ids(self) -> set[str] | None:
        return self._source.covered()

    def _browse(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(
            self, "Frames to leave out", "", "Frame list (*.csv)"
        )
        if path:
            self.read_file(path)

    def read_file(self, path: str) -> None:
        """Read the list at ``path`` and say what it holds, or why it cannot be used."""
        experiment = self._experiment
        name = Path(path).name
        self._frames = []

        def read(result: tuple[list[dict], str]) -> None:
            self._frames, summary = result
            self._status.setText(summary)
            set_label_color(self._status, MUTED)

        def refuse(exc: Exception) -> None:
            self._status.setText(f"{name}: {exc}")
            set_label_color(self._status, ERROR)

        def load() -> tuple[list[dict], str]:
            frames = experiment.read_frame_list(path)
            return frames, _summary(name, frames, experiment.recording_names())

        run_busy(
            self,
            load,
            read,
            label="Reading the frame list…",
            on_error=refuse,
            supersedes="frame list",
        )

    def config(self) -> dict:
        return {"source_spec": self._source.spec(), "frames": list(self._frames)}

    def validation_error(self) -> str | None:
        if self._source.spec() is None:
            return "Pick the track to clean. Run tracking first if there is none."
        if not self._frames:
            return "Choose a file that lists the frames to leave out."
        return None


@register_module_ui
class TrackCleanModuleUI(ModuleUI):
    module_id = "track_clean"

    def config_widget(self) -> ConfigWidget:
        return _TrackCleanConfig()

    def preview_widget(self, recording, run_id: str) -> QWidget | None:
        from detail.gui.run_preview import TrackingRunPreview

        return TrackingRunPreview(recording, run_id)
