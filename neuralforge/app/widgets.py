"""Small building blocks that every page uses."""
from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontDatabase
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QFrame, QHeaderView, QLabel, QLayout, QPushButton, QScrollArea,
                               QStyledItemDelegate, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from .theme import icon, theme


def label(text: str = "", *, size: float = 0, bold: bool = False, muted: bool = False, wrap: bool = False) -> QLabel:
    """Plain text. `size` is in points on top of the Windows default."""
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setWordWrap(wrap)
    font = QApplication.font()
    font.setPointSizeF(font.pointSizeF() + size)
    if size >= 3 and "Segoe UI Variable Display" in QFontDatabase.families():
        font.setFamily("Segoe UI Variable Display")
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
    if isinstance(widget, QLabel):  # a palette would lose to the style sheet of the button or panel the text is in
        widget.setStyleSheet(f"color: {value}; background: transparent;")
        return
    palette = widget.palette()
    palette.setColor(widget.foregroundRole(), QColor(value))
    widget.setPalette(palette)


def button(text: str, action: Callable[[], object] | None = None, *, kind: str = "", tip: str = "") -> QPushButton:
    """`kind` is "primary" for the one thing a page is for, "quiet" for the least important, "flush" when it lines up with text,
    or nothing."""
    widget = QPushButton(text)
    if kind:
        widget.setProperty(kind, True)
    if tip:
        widget.setToolTip(tip)
    if action:
        widget.clicked.connect(lambda: action())
    return widget


def show_icon(widget: QPushButton, name: str, colour: str = "") -> None:
    """An icon with some room before the button's text."""
    widget.setIcon(icon(name, colour, gap=True))
    widget.setIconSize(QSize(24, 16))


def panel(*, spacing: int = 8, margin: int = 18) -> tuple[QFrame, QVBoxLayout]:
    """A rounded surface, and the layout to fill."""
    frame = QFrame()
    frame.setProperty("panel", True)
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(margin, margin, margin, margin)
    layout.setSpacing(spacing)
    return frame, layout


def duration(seconds: float) -> str:
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds} s"
    if seconds < 3600:
        return f"{seconds // 60} min {seconds % 60} s"
    return f"{seconds // 3600} h {seconds % 3600 // 60} min"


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
        item = layout.takeAt(0)
        if widget := item.widget():
            widget.hide()
            widget.deleteLater()


def recolour(root: QWidget) -> None:
    for widget in root.findChildren(QWidget):
        if widget.property("muted"):
            colour(widget, theme().muted)
        elif widget.property("rule"):
            colour(widget, theme().grid)
        elif isinstance(widget, Fold):
            widget.restyle()


def scrolling(content: QWidget) -> QScrollArea:
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QScrollArea.Shape.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    content.setObjectName("content")  # so the style sheet can let the page show through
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
    """Only changes the cells that are different, so the table keeps its place and selection while a run updates it."""
    changed = table.rowCount() != len(rows)
    table.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            item = table.item(r, c)
            if not item:
                table.setItem(r, c, QTableWidgetItem(text))
            elif item.text() != text:
                item.setText(text)
            else:
                continue
            changed = True
    if changed:
        table.resizeRowsToContents()


class Fold(QWidget):
    """A heading that opens and closes what is under it."""

    toggled = Signal(bool)

    def __init__(self, title: str, *, open: bool = False):
        super().__init__()
        self._head = button(title, kind="flush")
        self._head.setCheckable(True)
        self._head.setChecked(open)
        self._head.toggled.connect(self._show)
        self._inside = QWidget()
        self.body = QVBoxLayout(self._inside)
        self.body.setContentsMargins(0, 4, 0, 4)
        self.body.setSpacing(0)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._head)
        layout.addWidget(self._inside)
        self._show(open)

    def restyle(self) -> None:
        show_icon(self._head, "down" if self._head.isChecked() else "right", theme().muted)

    def _show(self, on: bool) -> None:
        self._inside.setVisible(on)
        self.restyle()
        self.toggled.emit(on)
