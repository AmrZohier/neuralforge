"""Colours and icons. style.py turns them into the look of every control."""
from __future__ import annotations

import ctypes
import winreg
from dataclasses import dataclass, replace
from functools import cache

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QGuiApplication, QIcon, QPainter, QPainterPath, QPen, QPixmap

from ..palette import SERIES_ON_DARK, SERIES_ON_LIGHT, colour_of


@dataclass(frozen=True)
class Theme:
    page: str  # behind everything
    side: str  # the navigation
    surface: str  # panels and charts
    raised: str  # buttons and menus
    field: str  # what you type in
    hover: str
    selected: str
    line: str
    grid: str  # fainter than a line, inside charts and tables
    ink: str
    muted: str
    faint: str  # disabled text and the edges of empty controls
    validation: str
    training: str
    good: str
    tip: str
    warning: str
    problem: str
    surprise: str
    series: tuple[str, ...]  # for telling things apart, always used in this order
    accent: str = ""
    accent_hover: str = ""
    on_accent: str = ""


LIGHT = Theme(page="#f6f6f8", side="#eeeef1", surface="#ffffff", raised="#ffffff", field="#ffffff", hover="#e8e8ec", selected="#e0e0e6",
              line="#dddde2", grid="#ececef", ink="#1a1b1e", muted="#5c5e66", faint="#92949c", validation="#257de0", training="#f47230",
              good="#006c10", tip="#1b64be", warning="#8a5a00", problem="#b3261e", surprise="#7a3fc0", series=SERIES_ON_LIGHT)
DARK = Theme(page="#17181b", side="#121316", surface="#1e1f23", raised="#292a2f", field="#1a1b1f", hover="#303137", selected="#2c2d33",
             line="#34353b", grid="#2a2b30", ink="#ededf0", muted="#a5a7af", faint="#6f7179", validation="#338ced", training="#e76624",
             good="#4cc35c", tip="#6aabf1", warning="#fbb315", problem="#ff7b7c", surprise="#b79cf5", series=SERIES_ON_DARK)
OUR_BLUE = {False: "#1757ac", True: "#6aabf1"}


def theme() -> Theme:
    dark = QGuiApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark
    accent = QColor(_windows_accent(dark) or OUR_BLUE[dark])
    on_accent = "#17181b" if _brightness(accent) > 0.36 else "#ffffff"
    return replace(DARK if dark else LIGHT, accent=accent.name(), accent_hover=(accent.lighter(110) if dark else accent.darker(112)).name(),
                   on_accent=on_accent)


@cache
def _windows_accent(dark: bool) -> str:
    """The user's own accent colour, in the shade Windows uses for this mode."""
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Explorer\Accent") as key:
            shades = winreg.QueryValueEx(key, "AccentPalette")[0]  # eight shades from light to dark, four bytes each
    except OSError:
        return ""
    start = 4 * (1 if dark else 4)
    return "#" + shades[start:start + 3].hex() if len(shades) >= start + 3 else ""


def _brightness(colour: QColor) -> float:
    """Relative luminance, as WCAG defines it."""
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (colour.redF(), colour.greenF(), colour.blueF()))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def series_colour(i: int, total: int) -> str:
    return colour_of(i, total, theme().series, theme().muted)


def motion_allowed() -> bool:
    """Windows' own "Animation effects" setting."""
    on = ctypes.c_int(1)
    ctypes.windll.user32.SystemParametersInfoW(0x1042, 0, ctypes.byref(on), 0)  # SPI_GETCLIENTAREAANIMATION
    return bool(on.value)


# Codepoints in Segoe Fluent Icons (Windows 11), which are the same in Segoe MDL2 Assets (Windows 10).
GLYPHS = {"home": 0xE80F, "runs": 0xE9D9, "coach": 0xE82F, "surprise": 0xE735, "back": 0xE72B, "right": 0xE76C, "down": 0xE70D, "add": 0xE710,
          "compare": 0xE9D2, "paper": 0xE8A5, "pause": 0xE769,
          "models": 0xE950, "up": 0xE70E, "todo": 0xEA3A, "doing": 0xE9D9, "done": 0xE930, "data": 0xE9F9,
          "stop": 0xE71A, "play": 0xE768, "copy": 0xE8C8, "folder": 0xE8B7, "delete": 0xE74D, "more": 0xE712,
          "good": 0xE930, "tip": 0xEA80, "warning": 0xE7BA, "problem": 0xEA39, "queued": 0xE823,
          "running": 0xE9D9, "starting": 0xE9D9, "stopped": 0xE769, "finished": 0xE930, "failed": 0xEA39}


def glyph_font(size: int) -> QFont:
    family = next(f for f in ("Segoe Fluent Icons", "Segoe MDL2 Assets", "") if not f or f in QFontDatabase.families())
    font = QFont(family)
    font.setPixelSize(size)
    return font


def icon(name: str, colour: str = "", *, gap: bool = False) -> QIcon:
    """`gap` leaves room on the right, for a button that also has text."""
    picture = QPixmap(96 if gap else 64, 64)
    picture.fill(Qt.GlobalColor.transparent)
    painter = QPainter(picture)
    painter.setFont(glyph_font(60))
    painter.setPen(QColor(colour or theme().ink))
    painter.drawText(QRectF(0, 0, 64, 64), Qt.AlignmentFlag.AlignCenter, chr(GLYPHS[name]))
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
