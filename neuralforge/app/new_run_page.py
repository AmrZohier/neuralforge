"""The form for a new run. It is built from the recipe's Settings, so a new recipe gets one for free."""
from __future__ import annotations

import dataclasses
import itertools

from PySide6.QtCore import QEvent, QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QLineEdit, QListWidget, QListWidgetItem, QPushButton,
                               QSpinBox, QVBoxLayout, QWidget)

from ..data import read_table
from ..recipe import Recipe, applies, label_of
from ..workspace import Workspace
from .theme import theme
from .widgets import colour, empty, label, scrolling

GROUPS = ("Data", "Model", "Training")
NONE = "None"


class _IgnoreWheel(QObject):
    """Scrolling the form must not change the number or choice that happens to be under the mouse."""

    def eventFilter(self, widget, event) -> bool:
        if event.type() == QEvent.Type.Wheel and not widget.hasFocus():
            event.ignore()
            return True
        return False


class NewRunPage(QWidget):
    created = Signal(list)  # the new runs
    add_data = Signal()

    def __init__(self, workspace: Workspace, recipes: dict[str, type[Recipe]]):
        super().__init__()
        self._workspace, self._recipes = workspace, recipes
        self._editors: dict[str, QWidget] = {}
        self._parent = ""
        self._wheel = _IgnoreWheel(self)

        self._recipe = QComboBox()
        for recipe in recipes.values():
            self._recipe.addItem(recipe.title or recipe.name, recipe.name)
        self._recipe.currentIndexChanged.connect(lambda: self._build({}, {}))
        self._recipe.installEventFilter(self._wheel)
        self._about = label(muted=True, wrap=True)
        recipe_row = QHBoxLayout()
        recipe_row.addWidget(label("Recipe"))
        recipe_row.addWidget(self._recipe)
        recipe_row.addWidget(self._about, 1)

        self._form = QVBoxLayout()
        body = QWidget()
        inner = QVBoxLayout(body)
        inner.setContentsMargins(0, 0, 16, 16)
        inner.addLayout(recipe_row)
        inner.addLayout(self._form)
        inner.addStretch()

        self._name = QLineEdit()
        self._name.setPlaceholderText("Name this run")
        self._name.setAccessibleName("Run name")
        self._repeats = QSpinBox()
        self._repeats.setRange(1, 20)
        self._repeats.setAccessibleName("Number of seeds")
        self._repeats.setToolTip("Trains the same settings several times with different random seeds, one after another. "
                                 "Three or more shows how much of a result is luck.")
        self._start = QPushButton("Start training")
        self._start.setDefault(True)
        self._start.clicked.connect(self._create)
        self._problem = label(wrap=True)
        bar = QHBoxLayout()
        bar.addWidget(self._name, 1)
        bar.addWidget(label("Repeat with different seeds"))
        bar.addWidget(self._repeats)
        bar.addWidget(self._start)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 20, 16, 16)
        layout.setSpacing(12)
        layout.addWidget(label("New run", size=8, bold=True))
        self._scroll = scrolling(body)
        layout.addWidget(self._scroll, 1)
        layout.addWidget(self._problem)
        layout.addLayout(bar)

    def open(self, recipe: str = "", settings: dict | None = None, changes: dict | None = None, name: str = "", parent: str = "") -> None:
        """Show the form. `changes` replace `settings`, and the form says what they were before."""
        if not recipe:  # the first one that can use what was given, such as a dataset
            recipe = next((name for name, r in self._recipes.items() if set(settings or {"dataset": ""}) <= set(r.Settings.__dataclass_fields__)), "")
        index = max(self._recipe.findData(recipe), 0)
        self._recipe.blockSignals(True)
        self._recipe.setCurrentIndex(index)
        self._recipe.blockSignals(False)
        self._name.setText(name)
        self._repeats.setValue(1)
        self._parent = parent
        self._build(settings or {}, changes or {})

    def values(self) -> dict:
        return {name: _read(editor) for name, editor in self._editors.items()}

    # ---- building
    def _build(self, settings: dict, changes: dict) -> None:
        self._say("")
        empty(self._form)
        self._editors = {}
        self._rows: dict[str, tuple[QWidget, ...]] = {}
        recipe = self._recipes[self._recipe.currentData()]
        self._about.setText(recipe.about)
        fields = dataclasses.fields(recipe.Settings)
        defaults = recipe.Settings()
        extra = [g for g in dict.fromkeys(f.metadata["group"] for f in fields) if g not in GROUPS]
        for group in (*GROUPS, *extra):
            members = [f for f in fields if f.metadata["group"] == group]
            if not members:
                continue
            box = QWidget()
            grid = QGridLayout(box)
            grid.setContentsMargins(0, 20, 0, 0)
            grid.setHorizontalSpacing(18)
            grid.setVerticalSpacing(14)
            grid.setColumnStretch(2, 1)
            grid.addWidget(label(group, size=3, bold=True), 0, 0, 1, 3)
            for row, f in enumerate(members, 1):
                value = settings.get(f.name, getattr(defaults, f.name))
                editor = self._editor(f, changes.get(f.name, value))
                self._editors[f.name] = editor
                caption = label(label_of(f))
                caption.setFixedWidth(150)
                caption.setWordWrap(True)
                caption.setContentsMargins(0, 4, 0, 0)  # level with the text inside the editor
                caption.setBuddy(editor)
                editor.setAccessibleName(label_of(f))
                grid.addWidget(caption, row, 0, Qt.AlignmentFlag.AlignTop)
                grid.addWidget(editor, row, 1, Qt.AlignmentFlag.AlignTop)
                about_box = QWidget()
                about = QVBoxLayout(about_box)
                about.setSpacing(2)
                about.setContentsMargins(0, 4, 0, 0)
                if f.name in changes and changes[f.name] != value:
                    changed = label(f"Changed by the hint. It was {value if not isinstance(value, bool) else ('on' if value else 'off')}.", bold=True)
                    colour(changed, theme().tip)
                    about.addWidget(changed)
                about.addWidget(label(f.metadata["help"], muted=True, wrap=True))
                about.addStretch()
                grid.addWidget(about_box, row, 2)
                self._rows[f.name] = (caption, editor, about_box)
            self._form.addWidget(box)
        self._connect_columns(settings)
        self._hide_unused(fields)
        # Once the new form has its layout: show the settings the hint changed, or start at the top.
        target = next((self._editors[name] for name in changes if name in self._editors), None)
        QTimer.singleShot(0, self, lambda: self._scroll.ensureWidgetVisible(target, 0, 200) if target
                          else self._scroll.verticalScrollBar().setValue(0))

    def _editor(self, f: dataclasses.Field, value) -> QWidget:
        kind, choices = f.metadata["kind"], f.metadata["choices"]
        if kind == "dataset":
            editor = QComboBox()
            if f.default == "" and f.name != "dataset":
                editor.addItem(NONE, "")
            for name in self._workspace.datasets:
                editor.addItem(name, name)
            editor.setCurrentIndex(max(editor.findData(value), 0))
            if not self._workspace.datasets:
                editor = QPushButton("Add a data file…")
                editor.clicked.connect(self.add_data)
        elif kind == "column":
            editor = QComboBox()
        elif kind == "columns":
            editor = QListWidget()
            editor.setFixedHeight(150)
        elif choices:
            editor = QComboBox()
            for choice in choices:
                editor.addItem(choice, choice)
            editor.setCurrentIndex(editor.findData(value))
        elif isinstance(value, bool):
            editor = QCheckBox("On")
            editor.setChecked(value)
        elif isinstance(value, int):
            editor = QSpinBox()
            editor.setRange(int(f.metadata["low"]), int(f.metadata["high"]))
            editor.setGroupSeparatorShown(True)
            editor.setValue(value)
        else:
            editor = QLineEdit(f"{value:g}" if isinstance(value, float) else value)
        editor.setFixedWidth(230)
        if isinstance(editor, (QComboBox, QSpinBox)):
            editor.installEventFilter(self._wheel)
            editor.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        return editor

    def _hide_unused(self, fields: tuple[dataclasses.Field, ...]) -> None:
        """Show only the settings that matter for the choices made so far."""
        def update() -> None:
            values = self.values()
            for f in fields:
                for widget in self._rows[f.name]:
                    widget.setVisible(applies(f, values))

        for name in {f.metadata["only_if"][0] for f in fields if f.metadata["only_if"]}:
            self._editors[name].currentIndexChanged.connect(update)
        update()

    def _connect_columns(self, settings: dict) -> None:
        source = self._editors.get("dataset")
        if not isinstance(source, QComboBox):
            return
        fields = self._recipes[self._recipe.currentData()].Settings.__dataclass_fields__
        of_kind = {k: [self._editors[n] for n, f in fields.items() if f.metadata["kind"] == k] for k in ("column", "columns")}
        wanted = {self._editors[n]: settings.get(n) for n, f in fields.items() if f.metadata["kind"] in of_kind}

        def load() -> None:
            self._say("")
            try:
                columns = list(read_table(self._workspace.datasets[source.currentData()], rows=50).columns)
            except (OSError, ValueError) as e:
                columns = []
                self._say(f"Can't read {source.currentText()}: {e}")
            for editor in of_kind["column"]:
                editor.clear()
                for c in columns:
                    editor.addItem(c, c)
                # The target is most often the last column.
                chosen = editor.findData(wanted[editor])
                editor.setCurrentIndex(chosen if chosen >= 0 else len(columns) - 1)
            for editor in of_kind["columns"]:
                editor.clear()
                for c in columns:
                    item = QListWidgetItem(c, editor)
                    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                    item.setCheckState(Qt.CheckState.Checked if c in (wanted[editor] or []) else Qt.CheckState.Unchecked)

        source.currentIndexChanged.connect(load)
        load()

    # ---- starting
    def _create(self) -> None:
        recipe = self._recipes[self._recipe.currentData()]
        try:
            settings = recipe.Settings.from_dict(self.values()).to_dict()
        except ValueError as e:
            self._say(str(e))
            return
        if "dataset" in settings and not settings["dataset"]:
            self._say("Choose a dataset first")
            return
        name = self._name.text().strip() or " ".join(filter(None, (settings.get("dataset"), settings.get("target")))) or recipe.title
        taken = {run.name for run in self._workspace.runs()}
        if name in taken:
            name = next(n for i in itertools.count(2) if (n := f"{name} {i}") not in taken)
        repeats, first = self._repeats.value(), settings["seed"]
        self.created.emit(self._workspace.create_seeds(recipe.name, settings, range(first, first + repeats), name, self._parent))

    def _say(self, problem: str) -> None:
        self._problem.setText(problem)
        self._problem.setVisible(bool(problem))
        colour(self._problem, theme().problem)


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
