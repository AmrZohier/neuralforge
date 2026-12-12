"""How every control looks. One style sheet, filled in from the theme, so pages never set colours of their own."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication

from .theme import Theme, theme

ICONS = (Path(__file__).parent / "icons").as_posix()

SHEET = """
QToolTip {{ background: {raised}; color: {ink}; border: 1px solid {line}; padding: 6px 8px; }}
QMenu {{ background: {raised}; border: 1px solid {line}; border-radius: 8px; padding: 5px; }}
QMenu::item {{ padding: 7px 26px 7px 12px; border-radius: 5px; }}
QMenu::item:selected {{ background: {hover}; }}
QMenu::item:disabled {{ color: {muted}; }}

QWidget#side {{ background: {side}; }}
QFrame[panel="true"] {{ background: {surface}; border: 1px solid {line}; border-radius: 10px; }}
QScrollArea, QScrollArea > QWidget > QWidget#content {{ background: transparent; border: none; }}

QPushButton, QToolButton {{ background: {raised}; border: 1px solid {line}; border-radius: 7px; padding: 6px 14px; min-height: 19px; }}
QToolButton {{ padding: 6px 8px; }}
QToolButton::menu-indicator {{ image: none; }}
QPushButton:hover, QToolButton:hover {{ background: {hover}; }}
QPushButton:pressed, QToolButton:pressed {{ background: {line}; }}
QPushButton:focus, QToolButton:focus {{ border-color: {accent}; }}
QPushButton:disabled, QToolButton:disabled {{ color: {faint}; background: transparent; }}
QPushButton[primary="true"] {{ background: {accent}; color: {on_accent}; border-color: {accent}; font-weight: 600; }}
QPushButton[primary="true"]:hover {{ background: {accent_hover}; border-color: {accent_hover}; }}
QPushButton[primary="true"]:focus {{ border-color: {ink}; }}
QPushButton[primary="true"]:disabled {{ background: {line}; border-color: {line}; color: {muted}; }}
QPushButton[quiet="true"], QToolButton[quiet="true"] {{ background: transparent; border-color: transparent; }}
QPushButton[quiet="true"]:hover, QToolButton[quiet="true"]:hover {{ background: {hover}; }}
QPushButton[quiet="true"]:focus, QToolButton[quiet="true"]:focus {{ border-color: {accent}; }}
QPushButton[flush="true"] {{ background: transparent; border: 1px solid transparent; text-align: left; padding: 6px 4px 6px 0; }}
QPushButton[flush="true"]:hover {{ color: {accent}; }}
QPushButton[flush="true"]:focus {{ border-color: {accent}; }}
QPushButton[nav="true"] {{ background: transparent; border: 1px solid transparent; text-align: left; padding: 8px 12px; }}
QPushButton[nav="true"]:hover {{ background: {hover}; }}
QPushButton[nav="true"]:checked {{ background: {selected}; font-weight: 600; }}
QPushButton[nav="true"]:focus {{ border-color: {accent}; }}
QPushButton[row="true"] {{ background: transparent; border: 1px solid transparent; border-radius: 8px; text-align: left; padding: 0; }}
QPushButton[row="true"]:hover {{ background: {hover}; }}
QPushButton[row="true"]:focus {{ border-color: {accent}; }}

QLineEdit, QPlainTextEdit, QSpinBox, QComboBox, QDateEdit {{ background: {field}; border: 1px solid {line}; border-radius: 7px; padding: 6px 10px;
  min-height: 19px; selection-background-color: {accent}; selection-color: {on_accent}; }}
QPlainTextEdit {{ padding: 8px; }}
QLineEdit:hover, QSpinBox:hover, QComboBox:hover, QDateEdit:hover {{ border-color: {faint}; }}
QLineEdit:focus, QPlainTextEdit:focus, QSpinBox:focus, QComboBox:focus, QDateEdit:focus {{ border-color: {accent}; }}
QLineEdit:disabled, QSpinBox:disabled, QComboBox:disabled, QDateEdit:disabled {{ color: {faint}; }}
QComboBox::drop-down, QDateEdit::drop-down {{ border: none; width: 28px; }}
QComboBox::down-arrow, QDateEdit::down-arrow {{ image: url({icons}/down.svg); width: 12px; height: 12px; }}
QComboBox {{ combobox-popup: 0; }}
QComboBoxPrivateContainer {{ background: {raised}; border: 1px solid {line}; border-radius: 8px; }}
QComboBox QAbstractItemView {{ background: {raised}; border: 1px solid {line}; border-radius: 8px; padding: 4px; outline: none;
  selection-background-color: {hover}; selection-color: {ink}; }}
QComboBox QAbstractItemView::item {{ min-height: 28px; padding: 0 8px; border-radius: 5px; border: none; }}
QComboBox QAbstractItemView::item:hover, QComboBox QAbstractItemView::item:selected {{ background: {hover}; color: {ink}; }}
QSpinBox::up-button, QSpinBox::down-button {{ border: none; width: 24px; subcontrol-origin: border; }}
QSpinBox::up-button {{ subcontrol-position: top right; margin-top: 3px; }}
QSpinBox::down-button {{ subcontrol-position: bottom right; margin-bottom: 3px; }}
QSpinBox::up-arrow {{ image: url({icons}/up.svg); width: 10px; height: 10px; }}
QSpinBox::down-arrow {{ image: url({icons}/down.svg); width: 10px; height: 10px; }}

QCheckBox {{ spacing: 9px; }}
QCheckBox::indicator, QListView::indicator {{ width: 17px; height: 17px; border: 1px solid {faint}; border-radius: 5px; background: {field}; }}
QCheckBox::indicator:hover, QListView::indicator:hover {{ border-color: {accent}; }}
QCheckBox:focus {{ color: {accent}; }}
QCheckBox::indicator:checked, QListView::indicator:checked {{ background: {accent}; border-color: {accent}; image: url({icons}/{check}.svg); }}
QCheckBox::indicator:disabled {{ border-color: {line}; }}

QTabWidget::pane {{ border: none; }}
QTabBar {{ background: transparent; qproperty-drawBase: 0; }}
QTabBar::tab {{ background: transparent; color: {muted}; border: none; border-bottom: 2px solid transparent; padding: 8px 2px; margin-right: 24px; }}
QTabBar::tab:hover {{ color: {ink}; }}
QTabBar::tab:selected {{ color: {ink}; border-bottom-color: {accent}; }}
QTabBar::tab:focus {{ color: {accent}; }}

QListWidget {{ background: transparent; border: none; outline: none; }}
QListWidget::item {{ border-radius: 8px; padding: 8px 10px; }}
QListWidget::item:hover {{ background: {hover}; }}
QListWidget::item:selected {{ background: {selected}; color: {ink}; }}
QListWidget[boxed="true"] {{ background: {field}; border: 1px solid {line}; border-radius: 7px; padding: 4px; }}
QListWidget[boxed="true"]::item {{ padding: 4px 6px; }}
QTreeWidget {{ background: transparent; border: none; outline: none; show-decoration-selected: 0; }}
QTreeWidget::item {{ padding: 5px 6px; }}
QTreeWidget::item:hover {{ background: {hover}; }}
QTreeWidget::item:selected {{ background: {selected}; color: {ink}; }}
QTreeWidget::branch:selected {{ background: {selected}; }}
QTreeWidget::branch:has-children:closed {{ image: url({icons}/right.svg); padding: 0 2px; }}
QTreeWidget::branch:has-children:open {{ image: url({icons}/down.svg); padding: 0 2px; }}
QTableWidget {{ background: transparent; border: none; outline: none; selection-background-color: {hover}; selection-color: {ink}; }}
QTableWidget::item {{ border-bottom: 1px solid {grid}; }}
QHeaderView {{ background: transparent; }}
QHeaderView::section {{ background: transparent; color: {muted}; border: none; border-bottom: 1px solid {line}; padding: 7px 10px; }}

QSlider::groove:horizontal {{ background: {line}; height: 4px; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {accent}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {accent}; width: 16px; height: 16px; margin: -6px 0; border-radius: 8px; }}
QSlider::handle:horizontal:hover, QSlider::handle:horizontal:focus {{ background: {accent_hover}; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle {{ background: {line}; border-radius: 3px; }}
QScrollBar::handle:vertical {{ min-height: 32px; }}
QScrollBar::handle:horizontal {{ min-width: 32px; }}
QScrollBar::handle:hover {{ background: {faint}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
"""


def apply_style(app: QApplication) -> None:
    """Call again when Windows switches between light and dark."""
    t = theme()
    app.setStyle("Fusion")
    app.setPalette(_palette(t))
    families = QFontDatabase.families()
    font = QFont("Segoe UI Variable Text" if "Segoe UI Variable Text" in families else "Segoe UI")
    font.setPointSizeF(10)
    app.setFont(font)
    app.setStyleSheet(SHEET.format(**vars(t), icons=ICONS, check="check-light" if t.on_accent == "#ffffff" else "check-dark"))


def _palette(t: Theme) -> QPalette:
    palette, role = QPalette(), QPalette.ColorRole
    for which, value in ((role.Window, t.page), (role.Base, t.surface), (role.AlternateBase, t.page), (role.Button, t.raised), (role.ToolTipBase, t.raised),
                         (role.WindowText, t.ink), (role.Text, t.ink), (role.ButtonText, t.ink), (role.ToolTipText, t.ink), (role.Highlight, t.accent),
                         (role.HighlightedText, t.on_accent), (role.Accent, t.accent), (role.PlaceholderText, t.muted), (role.Link, t.tip)):
        palette.setColor(which, QColor(value))
    for which in (role.WindowText, role.Text, role.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, which, QColor(t.faint))
    return palette
