"""Setting up a training: pick a starting point, change what you like, start."""
from __future__ import annotations

import itertools

from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLineEdit, QSpinBox, QVBoxLayout, QWidget

from ..recipe import Recipe
from ..workspace import Workspace
from .settings_form import SettingsForm
from .theme import theme
from .widgets import button, colour, label, panel, scrolling

ADD = object()  # the last line of the list of models


class NewRunPage(QWidget):
    created = Signal(list)  # the new runs
    add_data = Signal(str)
    add_model = Signal(str)  # the recipe it is for

    def __init__(self, workspace: Workspace, recipes: dict[str, type[Recipe]]):
        super().__init__()
        self._workspace, self._recipes = workspace, recipes
        self._parent = ""

        self._recipe = QComboBox()
        self._recipe.setAccessibleName("What to train")
        for recipe in recipes.values():
            self._recipe.addItem(recipe.title or recipe.name, recipe.name)
        self._recipe.currentIndexChanged.connect(lambda: self._build({}, {}))
        self._model = QComboBox()
        self._model.setAccessibleName("Model")
        self._model.activated.connect(self._model_chosen)
        self._about = label(muted=True, wrap=True)
        start, column = panel(spacing=10)
        choices = QHBoxLayout()
        choices.setSpacing(10)
        choices.addWidget(label("Train"))
        choices.addWidget(self._recipe)
        choices.addWidget(label("with"))
        choices.addWidget(self._model)
        choices.addStretch()
        column.addLayout(choices)
        column.addWidget(self._about)

        self.form = SettingsForm(workspace)
        self.form.add_data.connect(self.add_data)
        self.form.problem.connect(self._say)
        body = QWidget()
        inner = QVBoxLayout(body)
        inner.setContentsMargins(0, 0, 12, 16)
        inner.setSpacing(16)
        inner.addWidget(start)
        inner.addWidget(self.form)
        inner.addStretch()

        self._name = QLineEdit()
        self._name.setPlaceholderText("Name (optional)")
        self._name.setAccessibleName("Name")
        self._repeats = QSpinBox()
        self._repeats.setRange(1, 20)
        self._repeats.setSuffix(" time")
        self._repeats.valueChanged.connect(lambda n: self._repeats.setSuffix(" times" if n > 1 else " time"))
        self._repeats.setAccessibleName("How many times to train it")
        self._repeats.setToolTip("Trains the same settings several times with different random seeds, one after another. "
                                 "Three or more shows how much of a result is luck.")
        self._start = button("Start training", self._create, kind="primary")
        self._problem = label(wrap=True)
        bar = QHBoxLayout()
        bar.setSpacing(10)
        bar.addWidget(self._name, 1)
        bar.addWidget(label("Train it", muted=True))
        bar.addWidget(self._repeats)
        bar.addWidget(self._start)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(32, 24, 20, 20)
        layout.setSpacing(16)
        layout.addWidget(label("New training", size=9, bold=True))
        self._scroll = scrolling(body)
        layout.addWidget(self._scroll, 1)
        layout.addWidget(self._problem)
        layout.addLayout(bar)

    def open(self, recipe: str = "", settings: dict | None = None, changes: dict | None = None, name: str = "", parent: str = "") -> None:
        """Show the form. `changes` replace `settings`, and the form says what they were before."""
        recipe = recipe or "table"
        self._recipe.blockSignals(True)
        self._recipe.setCurrentIndex(max(self._recipe.findData(recipe), 0))
        self._recipe.blockSignals(False)
        self._name.setText(name)
        self._repeats.setValue(1)
        self._parent = parent
        self._build(settings or {}, changes or {})

    def choose_model(self, model: str) -> None:
        """Use another kind of model on the data chosen so far."""
        fields = self._recipes[self._recipe.currentData()].Settings.__dataclass_fields__
        self._parent = ""
        self._build({k: v for k, v in self.values().items() if k in fields and fields[k].metadata["group"] == "Data"} | {"model": model}, {})

    def values(self) -> dict:
        return self.form.values()

    # ---- building
    def _build(self, settings: dict, changes: dict) -> None:
        """Start again for the chosen recipe. Without settings it starts from the recipe's first model."""
        self._say("")
        recipe = self._recipes[self._recipe.currentData()]
        self._model.clear()
        for model in recipe.models:
            self._model.addItem(model.name, model)
        if self._parent:
            self._model.insertItem(0, "the settings you copied")
        if "model" in recipe.Settings.__dataclass_fields__:
            self._model.insertSeparator(self._model.count())
            self._model.addItem("Add a model…", ADD)
        chosen = next((i for i, m in enumerate(recipe.models) if m.settings.get("model") == settings.get("model")), 0)
        self._model.setCurrentIndex(0 if self._parent else chosen)
        if not self._parent:
            settings = recipe.models[chosen].settings | settings
        self._last_model = self._model.currentIndex()
        self._describe()
        changed = self.form.show_settings(recipe, settings, changes)
        # Once the new form has its layout: show the settings the hint changed, or start at the top.
        QTimer.singleShot(0, self, lambda: self._scroll.ensureWidgetVisible(changed, 0, 200) if changed else self._scroll.verticalScrollBar().setValue(0))

    def _model_chosen(self, index: int) -> None:
        """Another model on the same data."""
        if self._model.currentData() is ADD:
            self._model.setCurrentIndex(self._last_model)
            self.add_model.emit(self._recipe.currentData())
            return
        self._last_model = index
        self._describe()
        if model := self._model.currentData():
            recipe = self._recipes[self._recipe.currentData()]
            data = {k: v for k, v in self.values().items() if recipe.Settings.__dataclass_fields__[k].metadata["group"] == "Data"}
            self.form.show_settings(recipe, data | model.settings)

    def _describe(self) -> None:
        model = self._model.currentData()
        self._about.setText(f"{self._recipes[self._recipe.currentData()].about} {model.about if model else ''}".strip())

    # ---- starting
    def _create(self) -> None:
        recipe = self._recipes[self._recipe.currentData()]
        try:
            settings = recipe.Settings.from_dict(self.values()).to_dict()
        except ValueError as e:
            self._say(str(e))
            return
        if "dataset" in settings and not settings["dataset"]:
            self._say("Choose what to learn from first")
            return
        model = self._model.currentData()
        name = self._name.text().strip() or " ".join(filter(None, (settings.get("dataset"), settings.get("target")))) or (model.name if model else recipe.title)
        taken = {run.name for run in self._workspace.runs()}
        if name in taken:
            name = next(n for i in itertools.count(2) if (n := f"{name} {i}") not in taken)
        repeats, first = self._repeats.value(), settings["seed"]
        self.created.emit(self._workspace.create_seeds(recipe.name, settings, range(first, first + repeats), name, self._parent))

    def _say(self, problem: str) -> None:
        self._problem.setText(problem)
        self._problem.setVisible(bool(problem))
        colour(self._problem, theme().problem)
