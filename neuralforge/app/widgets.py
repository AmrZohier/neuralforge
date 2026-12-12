"""Small building blocks that every page uses."""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (QAbstractItemView, QFrame, QHeaderView, QLabel, QLayout, QScrollArea, QStyledItemDelegate, QTableWidget,
                               QTableWidgetItem, QWidget)

from .theme import theme


def label(text: str = "", *, size: float = 0, bold: bool = False, muted: bool = False, wrap: bool = False) -> QLabel:
    """Plain text. `size` is in points on top of the Windows default."""
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setWordWrap(wrap)
    font = widget.font()
    font.setPointSizeF(font.pointSizeF() + size)
    if bold:
        font.setWeight(QFont.Weight.DemiBold)
    widget.setFont(font)
    if muted:
        mute(widget)
    return widget


def mute(widget: QWidget) -> None:
    """Secondary text. The window recolours these when Windows switches between light and dark."""
    widget.setProperty("muted", True)
    colour(widget, theme().muted)


def colour(widget: QWidget, value: str) -> None:
    palette = widget.palette()
    palette.setColor(widget.foregroundRole(), QColor(value))
    widget.setPalette(palette)


def line() -> QFrame:
    rule = QFrame()
    rule.setFrameShape(QFrame.Shape.HLine)
    rule.setFrameShadow(QFrame.Shadow.Plain)
    rule.setProperty("rule", True)
    colour(rule, theme().grid)
    return rule


def empty(layout: QLayout, keep: int = 0) -> None:
    """Remove a layout's widgets, except the last `keep` items. Hidden at once, because Qt deletes them a moment later."""
    while layout.count() > keep:
        widget = layout.takeAt(0).widget()
        widget.hide()
        widget.deleteLater()


def recolour(root: QWidget) -> None:
    for widget in root.findChildren(QWidget):
        if widget.property("muted"):
            colour(widget, theme().muted)
        elif widget.property("rule"):
            colour(widget, theme().grid)


def scrolling(content: QWidget) -> QScrollArea:
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QScrollArea.Shape.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    area.setWidget(content)
    return area


class _RoomyCells(QStyledItemDelegate):
    """The Windows 11 style draws cells with more padding than it reports, which cuts off text in fitted columns."""

    def sizeHint(self, option, index) -> QSize:
        return super().sizeHint(option, index) + QSize(20, 8)


def simple_table(*headers: str) -> QTableWidget:
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setItemDelegate(_RoomyCells(table))
    table.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    table.horizontalHeader().setStretchLastSection(True)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    table.horizontalHeader().setSectionResizeMode(len(headers) - 1, QHeaderView.ResizeMode.Stretch)
    table.verticalHeader().hide()
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setShowGrid(False)
    table.setWordWrap(True)
    return table


def fill(table: QTableWidget, rows: list[tuple[str, ...]]) -> None:
    table.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            table.setItem(r, c, QTableWidgetItem(text))
    table.resizeRowsToContents()
