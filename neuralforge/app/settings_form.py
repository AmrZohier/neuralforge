"""A form for a recipe's settings, built from the recipe itself. The few that matter most are in view; the rest are folded away."""
from __future__ import annotations

import dataclasses
from collections.abc import Collection

from PySide6.QtCore import QEvent, QObject, Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QHBoxLayout, QLineEdit, QListWidget, QListWidgetItem, QPushButton, QSpinBox, QVBoxLayout, QWidget)

from ..data import read_table
from ..recipe import Recipe, applies, label_of
from ..workspace import Workspace
from .theme import theme
from .widgets import Fold, colour, empty, label, line, panel

GROUPS = ("Data", "Model", "Training")
NONE = "None"
EDITOR_WIDTH = 230


class _IgnoreWheel(QObject):
    """Scrolling the form must not change the number or choice that happens to be under the mouse."""

    def eventFilter(self, widget, event) -> bool:
        if event.type() == QEvent.Type.Wheel and not widget.hasFocus():
            event.ignore()
            return True
        return False


class SettingsForm(QWidget):
    edited = Signal()
    add_data = Signal(str)  # "dataset" or "images"
    problem = Signal(str)  # "" when it is solved

    def __init__(self, workspace: Workspace):
        super().__init__()
        self._workspace = workspace
        self._wheel = _IgnoreWheel(self)
        self._recipe: type[Recipe] | None = None
        self._kept: dict = {}  # settings that have no editor here
        self.editors: dict[str, QWidget] = {}
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(16)

    def show_settings(self, recipe: type[Recipe], settings: dict, changes: dict | None = None, *, only: Collection[str] | None = None,
                      without: Collection[str] = ()) -> QWidget | None:
        """Build the form. `changes` replace `settings`, and the form says what they were before. `only` and `without` pick groups.
        Returns the first editor that was changed."""
        changes = changes or {}
        self.blockSignals(True)
        empty(self._layout)
        self._recipe, self.editors, self._rows = recipe, {}, {}
        fields, known = dataclasses.fields(recipe.Settings), recipe.Settings().to_dict() | settings
        shown = [f for f in fields if (only is None or f.metadata["group"] in only) and f.metadata["group"] not in without
                 and f.metadata["kind"] != "model" and (not f.metadata["only_then"] or applies(f, known))]
        self._kept = {f.name: known[f.name] for f in fields if f not in shown and (f.name in settings or f.metadata["kind"] == "model")}
        groups = dict.fromkeys(f.metadata["group"] for f in shown)
        for group in sorted(groups, key=lambda g: GROUPS.index(g) if g in GROUPS else len(GROUPS)):
            self._add_group(group, [f for f in shown if f.metadata["group"] == group], {f.name: known.get(f.name, f.default) for f in shown},
                            changes)
        self._connect_columns(settings)
        self._hide_unused(shown)
        self.blockSignals(False)
        return next((self.editors[name] for name in changes if name in self.editors), None)

    def values(self) -> dict:
        """What the form says now, as typed. Recipe.Settings.from_dict checks it."""
        return self._kept | {name: _read(editor) for name, editor in self.editors.items()}

    def _add_group(self, group: str, members: list[dataclasses.Field], values: dict, changes: dict) -> None:
        main = [f for f in members if f.metadata["main"] or f.name in changes]
        rest = [f for f in members if f not in main]
        box, column = panel(spacing=0)
        if main:
            column.addWidget(label(group, size=1, bold=True))
            column.addSpacing(6)
        for i, f in enumerate(main):
            self._add_row(column, f, values[f.name], changes, rule=i > 0)
        if rest:
            fold = Fold(f"More {group.lower()} settings" if main else f"{group} settings")
            for i, f in enumerate(rest):
                self._add_row(fold.body, f, values[f.name], changes, rule=i > 0)
            column.addWidget(fold)
        self._layout.addWidget(box)

    def _add_row(self, column: QVBoxLayout, f: dataclasses.Field, value, changes: dict, rule: bool) -> None:
        editor = self._editor(f, changes.get(f.name, value))
        self.editors[f.name] = editor
        editor.setAccessibleName(label_of(f))
        caption = label(label_of(f))
        caption.setBuddy(editor)
        words = QVBoxLayout()
        words.setSpacing(1)
        words.addWidget(caption)
        words.addWidget(label(f.metadata["help"], size=-0.5, muted=True, wrap=True))
        if f.name in changes and changes[f.name] != value:
            changed = label(f"Changed by the hint. It was {value if not isinstance(value, bool) else ('on' if value else 'off')}.", bold=True)
            colour(changed, theme().tip)
            words.addWidget(changed)
        row = QWidget()
        whole = QVBoxLayout(row)
        whole.setContentsMargins(0, 0, 0, 0)
        whole.setSpacing(0)
        if rule:
            whole.addWidget(line())
        across = QHBoxLayout()
        across.setContentsMargins(0, 11, 0, 11)
        across.setSpacing(28)
        across.addLayout(words, 1)
        across.addWidget(editor, alignment=Qt.AlignmentFlag.AlignVCenter)
        whole.addLayout(across)
        column.addWidget(row)
        self._rows[f.name] = row

    def _editor(self, f: dataclasses.Field, value) -> QWidget:
        kind, choices = f.metadata["kind"], f.metadata["choices"]
        if kind in ("dataset", "images") and not self._workspace.datasets_of(kind):
            editor = QPushButton("Add a folder of images…" if kind == "images" else "Add a data file…")
            editor.clicked.connect(lambda: self.add_data.emit(kind))
        elif kind in ("dataset", "images"):
            editor = QComboBox()
            if f.name != "dataset":
                editor.addItem(NONE, "")
            for name in self._workspace.datasets_of(kind):
                editor.addItem(name, name)
            editor.setCurrentIndex(max(editor.findData(value), 0))
        elif kind in ("column", "column or none"):
            editor = QComboBox()
        elif kind == "columns":
            editor = QListWidget()
            editor.setProperty("boxed", True)
            editor.setFixedHeight(150)
            editor.itemChanged.connect(lambda: self.edited.emit())
        elif choices:
            editor = QComboBox()
            for choice in choices:
                editor.addItem(f.metadata["names"].get(choice, choice), choice)
            editor.setCurrentIndex(editor.findData(value))
        elif isinstance(value, bool):
            editor = QCheckBox("On")
            editor.setChecked(value)
            editor.toggled.connect(lambda: self.edited.emit())
        elif isinstance(value, int):
            editor = QSpinBox()
            editor.setRange(int(f.metadata["low"]), int(f.metadata["high"]))
            editor.setGroupSeparatorShown(True)
            editor.setValue(value)
            editor.valueChanged.connect(lambda: self.edited.emit())
        else:
            editor = QLineEdit(f"{value:g}" if isinstance(value, float) else value)
            editor.textEdited.connect(lambda: self.edited.emit())
        editor.setFixedWidth(EDITOR_WIDTH)
        if isinstance(editor, QComboBox):
            editor.currentIndexChanged.connect(lambda: self.edited.emit())
        if isinstance(editor, (QComboBox, QSpinBox)):
            editor.installEventFilter(self._wheel)
            editor.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        return editor

    def _hide_unused(self, shown: list[dataclasses.Field]) -> None:
        """Show only the settings that matter for the choices made so far."""
        def update() -> None:
            values = self.values()
            for f in shown:
                self._rows[f.name].setVisible(applies(f, values))

        for name in {f.metadata["only_if"][0] for f in shown if f.metadata["only_if"]} & self.editors.keys():
            self.editors[name].currentIndexChanged.connect(update)
        update()

    def _connect_columns(self, settings: dict) -> None:
        source = self.editors.get("dataset")
        if not isinstance(source, QComboBox) or self._recipe.Settings.__dataclass_fields__["dataset"].metadata["kind"] != "dataset":
            return
        fields = self._recipe.Settings.__dataclass_fields__
        of_kind = {k: [self.editors[n] for n, f in fields.items() if f.metadata["kind"] == k and n in self.editors] for k in ("column", "column or none", "columns")}
        wanted = {self.editors[n]: settings.get(n) for n, f in fields.items() if f.metadata["kind"] in of_kind and n in self.editors}

        def load() -> None:
            problem = ""
            try:
                columns = list(read_table(self._workspace.datasets[source.currentData()], rows=50).columns)
            except (OSError, ValueError) as e:
                columns, problem = [], f"Can't read {source.currentText()}: {e}"
            for editor in of_kind["column"]:
                editor.clear()
                for c in columns:
                    editor.addItem(c, c)
                # The target is most often the last column.
                chosen = editor.findData(wanted[editor])
                editor.setCurrentIndex(chosen if chosen >= 0 else len(columns) - 1)
            for editor in of_kind["column or none"]:
                editor.clear()
                editor.addItem(NONE, "")
                for c in columns:
                    editor.addItem(c, c)
                editor.setCurrentIndex(max(editor.findData(wanted[editor]), 0))
            for editor in of_kind["columns"]:
                editor.clear()
                for c in columns:
                    item = QListWidgetItem(c, editor)
                    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                    item.setCheckState(Qt.CheckState.Checked if c in (wanted[editor] or []) else Qt.CheckState.Unchecked)
            self.problem.emit(problem)

        source.currentIndexChanged.connect(load)
        load()


def _read(editor: QWidget):
    match editor:
        case QComboBox():
            return editor.currentData() or ""
        case QCheckBox():
            return editor.isChecked()
        case QSpinBox():
            return editor.value()
        case QListWidget():
            items = [editor.item(i) for i in range(editor.count())]
            return [i.text() for i in items if i.checkState() == Qt.CheckState.Checked]
        case QLineEdit():
            return editor.text().strip()
    return ""
