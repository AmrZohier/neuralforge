"""Colours, fonts and icons. Controls keep the Windows 11 look; this only covers what Windows doesn't draw."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QGuiApplication, QIcon, QPainter, QPainterPath, QPen, QPixmap

from ..palette import SERIES_ON_DARK, SERIES_ON_LIGHT, colour_of


@dataclass(frozen=True)
class Theme:
    ink: str
    muted: str
    grid: str
    surface: str
    validation: str
    training: str
    good: str
    tip: str
    warning: str
    problem: str
    series: tuple[str, ...]  # for telling things apart, always used in this order


LIGHT = Theme(ink="#191919", muted="#5f5f5f", grid="#e7e7e7", surface="#ffffff", validation="#257de0", training="#f47230",
              good="#006c10", tip="#1b64be", warning="#8a5a00", problem="#b3261e",
              series=SERIES_ON_LIGHT)
DARK = Theme(ink="#efefef", muted="#a6a6a6", grid="#303030", surface="#191919", validation="#338ced", training="#e76624",
             good="#4cc35c", tip="#6aabf1", warning="#fbb315", problem="#ff7b7c",
             series=SERIES_ON_DARK)


def theme() -> Theme:
    return DARK if QGuiApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark else LIGHT


def series_colour(i: int, total: int) -> str:
    return colour_of(i, total, theme().series, theme().muted)


def motion_allowed() -> bool:
    """Windows' own "Animation effects" setting."""
    on = ctypes.c_int(1)
    ctypes.windll.user32.SystemParametersInfoW(0x1042, 0, ctypes.byref(on), 0)  # SPI_GETCLIENTAREAANIMATION
    return bool(on.value)


# Codepoints in Segoe Fluent Icons (Windows 11), which are the same in Segoe MDL2 Assets (Windows 10).
GLYPHS = {"add": 0xE710, "compare": 0xE9D2, "paper": 0xE8A5, "pause": 0xE769,
          "todo": 0xEA3A, "doing": 0xE9D9, "done": 0xE930, "data": 0xE9F9,
          "stop": 0xE71A, "play": 0xE768, "copy": 0xE8C8, "folder": 0xE8B7, "delete": 0xE74D, "more": 0xE712,
          "good": 0xE930, "tip": 0xEA80, "warning": 0xE7BA, "problem": 0xEA39, "queued": 0xE823,
          "running": 0xE9D9, "starting": 0xE9D9, "stopped": 0xE769, "finished": 0xE930, "failed": 0xEA39}


def glyph_font(size: int) -> QFont:
    family = next(f for f in ("Segoe Fluent Icons", "Segoe MDL2 Assets", "") if not f or f in QFontDatabase.families())
    font = QFont(family)
    font.setPixelSize(size)
    return font


def icon(name: str, colour: str = "") -> QIcon:
    picture = QPixmap(64, 64)
    picture.fill(Qt.GlobalColor.transparent)
    painter = QPainter(picture)
    painter.setFont(glyph_font(60))
    painter.setPen(QColor(colour or theme().ink))
    painter.drawText(picture.rect(), Qt.AlignmentFlag.AlignCenter, chr(GLYPHS[name]))
    painter.end()
    return QIcon(picture)


def app_icon() -> QIcon:
    """A loss curve falling towards its floor."""
    picture = QPixmap(256, 256)
    picture.fill(Qt.GlobalColor.transparent)
    painter = QPainter(picture)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    tile = QPainterPath()
    tile.addRoundedRect(QRectF(8, 8, 240, 240), 52, 52)
    painter.fillPath(tile, QColor("#1757ac"))
    curve = QPainterPath(QPointF(56, 60))
    curve.cubicTo(QPointF(76, 190), QPointF(120, 188), QPointF(200, 192))
    painter.setPen(QPen(QColor("white"), 22, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    painter.drawPath(curve)
    painter.end()
    return QIcon(picture)
