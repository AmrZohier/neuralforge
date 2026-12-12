"""Watch the model learn: the newest pictures while it trains, and a replay of the whole run afterwards."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QComboBox, QGridLayout, QHBoxLayout, QPushButton, QSlider, QVBoxLayout, QWidget

from ..history import Recording
from .picture_view import PictureView
from .theme import icon
from .widgets import label, scrolling

TWO_COLUMNS = 760
REPLAY_SECONDS = 20


class WatchTab(QWidget):
    def __init__(self):
        super().__init__()
        self._recording: Recording | None = None
        self._views: list[PictureView] = []
        self._following = True  # the newest pictures, rather than a moment the user picked
        self._explaining = True
        self._live = False

        self._stage = QComboBox()
        self._stage.setAccessibleName("Stage to watch")
        self._stage.currentIndexChanged.connect(self._stage_chosen)
        self._play = QPushButton("Replay")
        self._play.clicked.connect(self._toggle_play)
        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setAccessibleName("Moment in the training")
        self._slider.valueChanged.connect(self._moved)
        self._slider.sliderPressed.connect(self._pause)
        self._when = label(muted=True)
        self._when.setMinimumWidth(110)
        self._latest = QPushButton("Latest")
        self._latest.setToolTip("Go back to what the model is doing now")
        self._latest.clicked.connect(self._follow)
        self._bar = QWidget()
        bar = QHBoxLayout(self._bar)
        bar.setContentsMargins(0, 8, 16, 0)
        for widget, stretch in ((self._stage, 0), (self._play, 0), (self._slider, 1), (self._when, 0), (self._latest, 0)):
            bar.addWidget(widget, stretch)

        self._waiting = label(muted=True, wrap=True)
        self._waiting.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._waiting.setContentsMargins(0, 16, 16, 0)
        body = QWidget()
        self._grid = QGridLayout(body)
        self._grid.setContentsMargins(0, 12, 16, 16)
        self._grid.setHorizontalSpacing(28)
        self._grid.setVerticalSpacing(28)
        self._area = scrolling(body)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._bar)
        layout.addWidget(self._waiting)
        layout.addWidget(self._area, 1)
        self._timer = QTimer(self, timeout=self._next)

    @property
    def has_pictures(self) -> bool:
        return bool(self._recording and self._recording.stages)

    def show_run(self, folder: Path) -> None:
        self._pause()
        self._recording, self._following = Recording(folder), True
        self._stage.blockSignals(True)
        self._stage.clear()
        self._stage.blockSignals(False)
        self._clear()

    def refresh(self, live: bool) -> None:
        """Called on a timer."""
        changed = self._recording.refresh() or live != self._live
        self._live = live
        names = list(self._recording.stages)
        if [self._stage.itemData(i) for i in range(self._stage.count())] != names:
            self._stage.blockSignals(True)
            chosen = self._stage.currentData()
            self._stage.clear()
            for name in names:
                self._stage.addItem("Final test" if name == "test" else f"Stage: {name}", name)
            training = [n for n in names if n != "test"]
            follow = training[-1] if training else names[-1] if names else None
            self._stage.setCurrentIndex(self._stage.findData(follow if self._following or chosen not in names else chosen))
            self._stage.blockSignals(False)
            changed = True
        if changed:
            self._update()

    def explain(self, on: bool) -> None:
        self._explaining = on
        for view in self._views:
            view.about.setVisible(on)

    def restyle(self) -> None:
        self._play.setIcon(icon("pause" if self._timer.isActive() else "play"))
        self._area.widget().update()

    # ---- moving through time
    def _frames(self) -> list[dict]:
        return self._recording.stages.get(self._stage.currentData(), []) if self._recording else []

    def _update(self) -> None:
        frames = self._frames()
        self._bar.setVisible(bool(frames))
        self._area.setVisible(bool(frames))
        self._waiting.setVisible(not frames)
        self._waiting.setText("The first pictures appear here as soon as training starts." if self._live else
                              "No pictures were recorded for this run. Runs started from now on will have them.")
        if not frames:
            return
        self._stage.setVisible(self._stage.count() > 1)
        for widget in (self._play, self._slider, self._when):
            widget.setVisible(len(frames) > 1)
        self._slider.blockSignals(True)
        self._slider.setRange(0, len(frames) - 1)
        if self._following:
            self._slider.setValue(len(frames) - 1)
        self._slider.blockSignals(False)
        self._draw(smooth=True)

    def _stage_chosen(self) -> None:
        self._following = self._stage.currentIndex() == self._stage.count() - 1
        self._pause()
        self._slider.blockSignals(True)
        self._slider.setRange(0, max(0, len(self._frames()) - 1))
        self._slider.setValue(self._slider.maximum())
        self._slider.blockSignals(False)
        self._update()

    def _moved(self) -> None:
        self._following = self._slider.value() == self._slider.maximum() and not self._timer.isActive()
        self._draw(smooth=self._timer.isActive())

    def _follow(self) -> None:
        self._pause()
        self._following = True
        self._stage.setCurrentIndex(max(0, next((i for i in reversed(range(self._stage.count())) if self._stage.itemData(i) != "test"), 0)))
        self._following = True
        self._update()

    def _toggle_play(self) -> None:
        if self._timer.isActive():
            self._pause()
            return
        if self._slider.value() == self._slider.maximum():
            self._slider.setValue(0)
        self._following = False
        self._timer.start(round(max(80, min(600, 1000 * REPLAY_SECONDS / max(1, self._slider.maximum())))))
        self._show_playing()

    def _next(self) -> None:
        if self._slider.value() == self._slider.maximum():
            self._pause()
            self._following = True
        else:
            self._slider.setValue(self._slider.value() + 1)

    def _pause(self) -> None:
        self._timer.stop()
        self._show_playing()

    def _show_playing(self) -> None:
        playing = self._timer.isActive()
        self._play.setText("Pause" if playing else "Replay")
        self._play.setIcon(icon("pause" if playing else "play"))

    # ---- drawing
    def _draw(self, smooth: bool) -> None:
        frames = self._frames()
        if not frames:
            return
        frame = frames[min(self._slider.value(), len(frames) - 1)]
        self._when.setText("Before learning" if frame["at"] == 0 else f"Epoch {frame['at']:.1f}" + (", kept" if frame["kept"] else ""))
        self._latest.setVisible(self._live and not self._following)
        kinds = [p["kind"] for p in frame["pictures"]]
        if [v.kind for v in self._views] != kinds:
            self._clear()
            self._views = [PictureView(kind) for kind in kinds]
            for view in self._views:
                view.about.setVisible(self._explaining)
            self._arrange()
        for view, picture in zip(self._views, frame["pictures"]):
            view.show_picture(picture, smooth)

    def _arrange(self) -> None:
        columns = 2 if self.width() >= TWO_COLUMNS else 1
        row = column = 0
        for view in self._views:
            if view.wide and column:
                row, column = row + 1, 0
            self._grid.addWidget(view, row, column, 1, columns if view.wide else 1, Qt.AlignmentFlag.AlignTop)
            column += columns if view.wide else 1
            if column >= columns:
                row, column = row + 1, 0
        self._grid.setColumnStretch(0, 1)
        self._grid.setColumnStretch(1, 1 if columns == 2 else 0)
        for r in range(self._grid.rowCount()):
            self._grid.setRowStretch(r, 0)
        self._grid.setRowStretch(self._grid.rowCount(), 1)

    def resizeEvent(self, event) -> None:
        if event.oldSize().width() < TWO_COLUMNS <= event.size().width() or event.size().width() < TWO_COLUMNS <= event.oldSize().width():
            for view in self._views:
                self._grid.removeWidget(view)
            self._arrange()

    def _clear(self) -> None:
        for view in self._views:
            self._grid.removeWidget(view)
            view.hide()
            view.deleteLater()
        self._views = []
