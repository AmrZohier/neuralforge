"""Draws the pictures described in pictures.py, and moves smoothly from one to the next."""
from __future__ import annotations

import base64
from collections.abc import Callable
from functools import lru_cache

from PySide6.QtCore import QEasingCurve, QEvent, QPointF, QRectF, Qt, QVariantAnimation
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QSizePolicy, QToolTip, QVBoxLayout, QWidget

from .theme import motion_allowed, series_colour, theme
from .widgets import label

ROW = 26
MOVE_MS = 450
THUMB, CAPTION = 96, 50  # of a gallery, in pixels
Spots = list[tuple[QRectF, str]]  # areas with something to say when the mouse is over them


class PictureView(QWidget):
    """One picture with its title, what it shows now, and how to read it."""

    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind
        self._title = label(size=1, bold=True, wrap=True)
        self._says = label(wrap=True)
        self._canvas = _Canvas()
        self.about = label(muted=True, wrap=True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        for widget in (self._title, self._says, self._canvas, self.about):
            layout.addWidget(widget)
        layout.addStretch()

    @property
    def wide(self) -> bool:
        return self.kind in ("boards", "gallery")

    def show_picture(self, picture: dict, smooth: bool) -> None:
        self._title.setText(picture["title"])
        self._says.setText(picture["says"])
        self._says.setVisible(bool(picture["says"]))
        self.about.setText(picture["about"])
        self._canvas.setAccessibleName(f"{picture['title']}. {picture['says']}")
        self._canvas.show_picture(picture, smooth)


class _Canvas(QWidget):
    def __init__(self):
        super().__init__()
        self._picture: dict | None = None
        self._from: dict | None = None
        self._spots: Spots = []
        self._move = QVariantAnimation(self, startValue=0.0, endValue=1.0, duration=MOVE_MS, easingCurve=QEasingCurve.Type.OutCubic)
        self._move.valueChanged.connect(lambda: self.update())
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def show_picture(self, picture: dict, smooth: bool) -> None:
        self._from = self._now() if smooth and self._picture and motion_allowed() else None
        self._picture = picture
        self._resize()
        self._move.stop()
        if self._from:
            self._move.start()
        self.update()

    def _now(self) -> dict:
        """The picture as it is on screen, which may be part-way between two."""
        if self._from and self._move.state() == QVariantAnimation.State.Running:
            return between(self._from, self._picture, self._move.currentValue())
        return self._picture

    def _resize(self) -> None:
        if self._picture:
            self.setFixedHeight(round(HEIGHTS[self._picture["kind"]](self._picture, self.width())))

    def resizeEvent(self, event) -> None:
        self._resize()

    def paintEvent(self, event) -> None:
        if not self._picture:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._spots = PAINTERS[self._picture["kind"]](painter, QRectF(self.rect()), self._now())

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.ToolTip:
            found = next((words for area, words in reversed(self._spots) if area.contains(QPointF(event.pos()))), "")
            QToolTip.showText(event.globalPos(), found, self)
            return True
        return super().event(event)


def between(a: dict, b: dict, t: float) -> dict:
    """The picture a share `t` of the way from a to b. Whatever can't be mixed is taken from b."""
    def mix(p, q):
        if isinstance(p, list) and isinstance(q, list) and len(p) == len(q):
            return [mix(x, y) for x, y in zip(p, q)]
        return p + (q - p) * t if isinstance(p, float) and isinstance(q, float) else q

    if a["kind"] == "bars":  # the order can change, so bars are matched by name
        old = dict(zip(a["names"], a["values"]))
        return b | {"values": [mix(old.get(n, 0.0), v) for n, v in zip(b["names"], b["values"])]}
    moving = {"map": ("x", "y"), "matrix": ("values",), "curve": ("predicted",), "diagonal": ("predicted",)}.get(b["kind"], ())
    return b | {k: mix(a[k], b[k]) for k in moving}


# ---- one painter per kind. Each returns what the mouse can point at.
def _text(painter: QPainter, area: QRectF, words: str, colour: str, align=Qt.AlignmentFlag.AlignLeft, *, bold: bool = False, size: float = 0) -> None:
    painter.save()
    font = QFont(painter.font())
    if size:
        font.setPixelSize(max(8, round(size)))
    if bold:
        font.setWeight(QFont.Weight.DemiBold)
    painter.setFont(font)
    painter.setPen(QColor(colour))
    painter.drawText(area, align | Qt.AlignmentFlag.AlignVCenter, painter.fontMetrics().elidedText(words, Qt.TextElideMode.ElideRight, int(area.width()) + 1))
    painter.restore()


def _shade(value: float) -> QColor:
    """From the background (0) to blue (1)."""
    low, high, v = QColor(theme().surface), QColor(theme().series[0]), max(0.0, min(value, 1.0))
    return QColor.fromRgbF(*(a + (b - a) * v for a, b in zip(low.getRgbF()[:3], high.getRgbF()[:3])))


def _map(painter: QPainter, area: QRectF, p: dict) -> Spots:
    t, names = theme(), p["names"]
    painter.fillRect(area, QColor(t.surface))
    legend = area.adjusted(10, 6, -10, 0)
    legend.setHeight(20)
    x = legend.left()
    shown = names if len(names) <= 8 else [*names[:7], "other"]
    for i, name in enumerate(shown):
        wide = painter.fontMetrics().horizontalAdvance(name)
        if x + wide + 30 > legend.right():
            break
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(series_colour(i, len(names))))
        painter.drawEllipse(QPointF(x + 5, legend.center().y()), 4.5, 4.5)
        _text(painter, QRectF(x + 14, legend.top(), wide + 4, 20), name, t.muted)
        x += wide + 30
    plot = area.adjusted(12, 32, -12, -12)
    reach = max(1.0, *(abs(v) for v in p["x"]), *(abs(v) for v in p["y"]))
    reach = min(reach, 1.6)  # a few far-away examples may touch the edge rather than shrink everything else
    spots = []
    painter.setPen(QPen(QColor(t.surface), 0.8))
    for group, x, y in zip(p["groups"], p["x"], p["y"]):
        at = QPointF(plot.center().x() + max(-1, min(x / reach, 1)) * plot.width() / 2, plot.center().y() - max(-1, min(y / reach, 1)) * plot.height() / 2)
        painter.setBrush(QColor(series_colour(group, len(names))))
        painter.drawEllipse(at, 4, 4)
        spots.append((QRectF(at.x() - 6, at.y() - 6, 12, 12), names[group]))
    return spots


def _bars(painter: QPainter, area: QRectF, p: dict) -> Spots:
    t, widest = theme(), min(area.width() * 0.4, max(painter.fontMetrics().horizontalAdvance(n) for n in p["names"]) + 12)
    room, most, spots = area.width() - widest - 60, max(max(p["values"]), 1e-9), []
    for i, (name, value) in enumerate(zip(p["names"], p["values"])):
        row = QRectF(area.left(), area.top() + i * ROW, area.width(), ROW)
        _text(painter, QRectF(row.left(), row.top(), widest - 8, ROW), name, t.ink)
        bar = QRectF(row.left() + widest, row.top() + 6, max(2.0, room * value / most), ROW - 12)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(t.series[0]))
        painter.drawRoundedRect(bar, 3, 3)
        _text(painter, QRectF(bar.right() + 6, row.top(), 54, ROW), f"{value:.2g}", t.muted)
        spots.append((row, f"{name}: {value:.4g}"))
    return spots


def _matrix(painter: QPainter, area: QRectF, p: dict) -> Spots:
    t, rows, columns, values = theme(), p["rows"], p["columns"], p["values"]
    side = min(area.width() * 0.32, max(painter.fontMetrics().horizontalAdvance(r) for r in rows) + 12)
    top = 24 if columns else 0
    wide = (area.width() - side) / len(values[0])
    tall = (area.height() - top) / len(rows)
    spots = []
    if columns and wide > 26:
        for j, name in enumerate(columns):
            _text(painter, QRectF(area.left() + side + j * wide, area.top(), wide, top), name, t.muted, Qt.AlignmentFlag.AlignHCenter)
    for i, row in enumerate(values):
        if tall > 11:
            _text(painter, QRectF(area.left(), area.top() + top + i * tall, side - 8, tall), rows[i], t.ink if columns else t.muted)
        for j, v in enumerate(row):
            cell = QRectF(area.left() + side + j * wide, area.top() + top + i * tall, wide, tall).adjusted(1, 1, -1, -1)
            painter.setPen(QPen(QColor(t.grid), 1))
            painter.setBrush(_shade(v))
            painter.drawRoundedRect(cell, min(3, wide / 4), min(3, wide / 4))
            if columns:
                if wide > 34 and tall > 14:
                    _text(painter, cell, f"{v:.0%}", "#ffffff" if v > 0.6 else t.ink, Qt.AlignmentFlag.AlignHCenter)
                spots.append((cell, f"{v:.1%} of {rows[i]} is called {columns[j]}"))
            else:
                spots.append((cell, f"{rows[i]}, concept {j + 1}: " + ("never used" if v == 0 else f"{v:.0%} as often as the most used one")))
    return spots


def _scale(values: list[float], low: float, high: float) -> Callable[[float], float]:
    least, most = min(values), max(values)
    span = (most - least) or 1.0
    return lambda v: low + (v - least) / span * (high - low)


def _curve(painter: QPainter, area: QRectF, p: dict) -> Spots:
    t = theme()
    painter.fillRect(area, QColor(t.surface))
    plot = area.adjusted(14, 14, -14, -14)
    across, up = _scale(p["x"], plot.left(), plot.right()), _scale(p["real"], plot.bottom(), plot.top())
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(t.muted))
    for x, y in zip(p["x"], p["real"]):
        painter.drawEllipse(QPointF(across(x), up(y)), 2, 2)
    painter.setPen(QPen(QColor(t.series[0]), 2.5))
    painter.drawPolyline([QPointF(across(x), up(y)) for x, y in zip(p["x"], p["predicted"])])
    return []


def _diagonal(painter: QPainter, area: QRectF, p: dict) -> Spots:
    t = theme()
    painter.fillRect(area, QColor(t.surface))
    plot = area.adjusted(14, 14, -14, -26)
    across, up = _scale(p["actual"], plot.left(), plot.right()), _scale(p["actual"], plot.bottom(), plot.top())
    painter.setPen(QPen(QColor(t.muted), 1, Qt.PenStyle.DashLine))
    painter.drawLine(plot.bottomLeft(), plot.topRight())
    painter.setPen(Qt.PenStyle.NoPen)
    shade = QColor(t.series[0])
    shade.setAlpha(170)
    painter.setBrush(shade)
    spots = []
    for real, guess in zip(p["actual"], p["predicted"]):
        at = QPointF(across(real), max(plot.top(), min(up(guess), plot.bottom())))
        painter.drawEllipse(at, 3, 3)
        spots.append((QRectF(at.x() - 5, at.y() - 5, 10, 10), f"real {real:.4g}, model says {guess:.4g}"))
    _text(painter, QRectF(plot.left(), plot.bottom() + 4, plot.width(), 20), "real value →      model's answer ↑", t.muted)
    return spots


def _boards(painter: QPainter, area: QRectF, p: dict) -> Spots:
    t, gap = theme(), 18
    side = _board_side(p, area.width())
    for i, board in enumerate(p["boards"]):
        left = area.left() + i * (side + gap)
        _text(painter, QRectF(left, area.top(), side, 22), board["label"], t.muted)
        _board(painter, QRectF(left, area.top() + 24, side, side), board)
        if board.get("moves"):
            _text(painter, QRectF(left, area.top() + 24 + side, side, 20), board["moves"].rstrip("."), t.muted)
    return []


def _board_side(p: dict, width: float) -> float:
    n = len(p["boards"])
    return max(40.0, min(230.0, (width - 18 * (n - 1)) / n))


def _board(painter: QPainter, area: QRectF, b: dict) -> None:
    t, n, kind = theme(), b["n"], b["kind"]
    size = area.width() / n
    broken = QColor(t.problem)
    broken.setAlpha(70)
    painter.fillRect(area, QColor(t.surface))

    def cell(i: int) -> QRectF:
        return QRectF(area.left() + i % n * size, area.top() + i // n * size, size, size)

    if kind == "sudoku":
        for i, value in enumerate(b["vals"]):
            if i in b["bad"]:
                painter.fillRect(cell(i), broken)
            if value:
                _text(painter, cell(i), str(value), t.ink if b["given"][i] else t.series[0], Qt.AlignmentFlag.AlignHCenter, bold=bool(b["given"][i]),
                      size=size * 0.55)
        for k in range(n + 1):
            for strong, along in ((k % b["box"][1] == 0, (QPointF(area.left() + k * size, area.top()), QPointF(area.left() + k * size, area.bottom()))),
                                  (k % b["box"][0] == 0, (QPointF(area.left(), area.top() + k * size), QPointF(area.right(), area.top() + k * size)))):
                painter.setPen(QPen(QColor(t.muted if strong else t.grid), 1.5 if strong else 1))
                painter.drawLine(*along)
        return

    painter.setPen(Qt.PenStyle.NoPen)
    wall = QColor(t.muted)
    wall.setAlpha(150)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)  # or thin gaps show between the cells
    for i, tile in enumerate(b["grid"]):
        if tile == 1:
            painter.fillRect(cell(i), wall)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    if kind == "maze":
        for i in b["path"]:
            painter.setBrush(QColor(t.problem if i in b["bad"] else t.series[0]))
            painter.drawRoundedRect(cell(i).adjusted(size * .15, size * .15, -size * .15, -size * .15), size * .2, size * .2)
        for i, tile in enumerate(b["grid"]):
            if tile in (2, 3):
                _text(painter, cell(i), "S" if tile == 2 else "G", "#ffffff" if i in b["path"] else t.ink,
                      Qt.AlignmentFlag.AlignHCenter, bold=True, size=size * .6)
        return
    for i, tile in enumerate(b["grid"]):
        if tile == 3:
            painter.setPen(QPen(QColor(t.good), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(cell(i).center(), size * .28, size * .28)
    painter.setPen(Qt.PenStyle.NoPen)
    for i in b["boxes"]:
        painter.setBrush(QColor(t.good if b["grid"][i] == 3 else t.series[1]))
        painter.drawRoundedRect(cell(i).adjusted(size * .16, size * .16, -size * .16, -size * .16), 3, 3)
    painter.setBrush(QColor(t.series[0]))
    painter.drawEllipse(cell(b["player"]).center(), size * .26, size * .26)


def _gallery(painter: QPainter, area: QRectF, p: dict) -> Spots:
    t, spots = theme(), []
    across = _per_row(p, area.width())
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)  # small images look sharper in whole pixels
    for i, image in enumerate(p["images"]):
        left, top = area.left() + i % across * (THUMB + 14), area.top() + i // across * (THUMB + CAPTION)
        spot = QRectF(left, top, THUMB, THUMB)
        painter.drawPixmap(spot.toRect(), _pixmap(image["png"]))
        words = QRectF(left, spot.bottom() + 2, THUMB + 10, 20)
        _text(painter, words, f"{'✓' if image['right'] else '✗'} {image['answer']}", t.ink if image["right"] else t.problem)
        if not image["right"]:
            _text(painter, words.translated(0, 18), f"is {image['real']}", t.muted)
        spots.append((spot, f"The model says {image['answer']}. It is {image['real']}."))
    return spots


@lru_cache(maxsize=512)
def _pixmap(png: str) -> QPixmap:
    found = QPixmap()
    found.loadFromData(base64.b64decode(png), "PNG")
    return found


def _per_row(p: dict, width: float) -> int:
    return max(1, int((width + 14) // (THUMB + 14)))


PAINTERS = {"gallery": _gallery, "map": _map, "bars": _bars, "matrix": _matrix, "curve": _curve, "diagonal": _diagonal, "boards": _boards}
HEIGHTS = {
    "gallery": lambda p, width: -(-len(p["images"]) // _per_row(p, width)) * (THUMB + CAPTION),
    "map": lambda p, width: min(400, max(260, width * 0.72)),
    "bars": lambda p, width: ROW * len(p["names"]),
    "matrix": lambda p, width: 24 + min(44, max(18, 320 / len(p["rows"]))) * len(p["rows"]) if p["columns"] else 22 * len(p["rows"]),
    "curve": lambda p, width: 260,
    "diagonal": lambda p, width: min(380, max(240, width * 0.7)),
    "boards": lambda p, width: _board_side(p, width) + 24 + (20 if any(b.get("moves") for b in p["boards"]) else 0),
}
