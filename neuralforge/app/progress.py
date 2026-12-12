"""Progress that glides. Training reports a few times a second; these fill the time between two reports with movement."""
from __future__ import annotations

import time

from PySide6.QtCore import QRectF, Qt, QTimer, QVariantAnimation
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget

from .theme import motion_allowed, theme
from .widgets import duration, label

GLIDE_MS = 900  # a little longer than the time between two reports, so it never has to stop and wait
SWEEP_MS = 1600
HEIGHT = 8


class SmoothBar(QWidget):
    """A bar from 0 to 1. `None` means busy without knowing how far."""

    def __init__(self):
        super().__init__()
        self._shown, self._goal = 0.0, None
        self._sweep = 0.0
        self._glide = QVariantAnimation(self, duration=GLIDE_MS)
        self._glide.valueChanged.connect(self._move)
        self._wait = QVariantAnimation(self, startValue=0.0, endValue=1.0, duration=SWEEP_MS, loopCount=-1)
        self._wait.valueChanged.connect(self._move_sweep)
        self.setFixedHeight(HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    @property
    def goal(self) -> float | None:
        return self._goal

    def show_progress(self, share: float | None) -> None:
        if share == self._goal and (share is not None or self._wait.state() == QVariantAnimation.State.Running):
            return
        smooth = motion_allowed()
        before, self._goal = self._goal, share
        self._glide.stop()
        if share is None:
            self._shown = 0.0
            if smooth:
                self._wait.start()
            self.update()
            return
        self._wait.stop()
        share = max(0.0, min(share, 1.0))
        if not smooth or before is None or share < self._shown:  # something else is shown now; gliding back would look like losing progress
            self._move(share)
            return
        self._glide.setStartValue(self._shown)
        self._glide.setEndValue(share)
        self._glide.start()

    def _move(self, value: float) -> None:
        self._shown = value
        self.update()

    def _move_sweep(self, value: float) -> None:
        self._sweep = value
        self.update()

    def hideEvent(self, event) -> None:
        self._wait.stop()

    def showEvent(self, event) -> None:
        if self._goal is None and motion_allowed():
            self._wait.start()

    def paintEvent(self, event) -> None:
        t, painter = theme(), QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        whole = QRectF(self.rect())
        round_ = HEIGHT / 2
        painter.setBrush(QColor(t.line))
        painter.drawRoundedRect(whole, round_, round_)
        painter.setBrush(QColor(t.accent))
        if self._goal is None:
            part = whole.width() * 0.28
            left = -part + (whole.width() + part) * self._sweep
            painter.setClipRect(whole)
            painter.drawRoundedRect(QRectF(left, 0, part, HEIGHT), round_, round_)
        elif self._shown > 0:
            painter.drawRoundedRect(QRectF(0, 0, max(HEIGHT, whole.width() * self._shown), HEIGHT), round_, round_)


class Countdown:
    """Time left that ticks down evenly. New estimates pull it gently, so it doesn't jump about."""

    def __init__(self):
        self._ends: float | None = None

    def forget(self) -> None:
        self._ends = None

    def update(self, seconds: float) -> None:
        ends = time.monotonic() + seconds
        if self._ends is None or abs(ends - self._ends) > max(20, 0.5 * seconds):
            self._ends = ends
        else:
            self._ends += 0.2 * (ends - self._ends)

    @property
    def seconds(self) -> float | None:
        return None if self._ends is None else max(0.0, self._ends - time.monotonic())


class Figure(QWidget):
    """A number and what it is."""

    def __init__(self, name: str):
        super().__init__()
        self._value = label("–", size=5, bold=True)
        self._name = label(name, size=-0.5, muted=True)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        column.addWidget(self._value)
        column.addWidget(self._name)

    def show_figure(self, value: str, name: str = "") -> None:
        self._value.setText(value)
        if name:
            self._name.setText(name)


class LiveProgress(QWidget):
    """How far a training is: a gliding bar, and the four numbers worth knowing while it runs."""

    def __init__(self):
        super().__init__()
        self._bar = SmoothBar()
        self._epoch, self._best, self._latest, self._left = (Figure(n) for n in ("Epoch", "Best so far", "Latest", "Time left"))
        self._countdown = Countdown()
        figures = QHBoxLayout()
        figures.setSpacing(16)
        for figure in (self._epoch, self._best, self._latest, self._left):
            figures.addWidget(figure, 1)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 4, 0, 4)
        column.setSpacing(12)
        column.addLayout(figures)
        column.addWidget(self._bar)
        self._clock = QTimer(self, interval=250, timeout=self._show_left)

    def forget(self) -> None:
        self._countdown.forget()

    def starting(self) -> None:
        self._bar.show_progress(None)
        for figure in (self._epoch, self._best, self._latest, self._left):
            figure.show_figure("–")
        self._countdown.forget()

    def show_stage(self, at: float, epochs: int, best: tuple[str, str], latest: tuple[str, str], seconds_left: float | None, stage: str) -> None:
        self._bar.show_progress(at / epochs)
        self._epoch.show_figure(f"{min(int(at) + 1, epochs)} of {epochs}", f"Epoch, {stage}" if stage else "Epoch")
        self._best.show_figure(*best)
        self._latest.show_figure(*latest)
        if seconds_left is not None:
            self._countdown.update(seconds_left)
        self._show_left()

    def _show_left(self) -> None:
        left = self._countdown.seconds
        self._left.show_figure("–" if left is None else duration(left) if left >= 1 else "almost done", "Time left, at most")

    def showEvent(self, event) -> None:
        self._clock.start()

    def hideEvent(self, event) -> None:
        self._clock.stop()
