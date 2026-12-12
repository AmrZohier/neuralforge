"""Choosing what a paper compares. Nothing has to be trained first."""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QLineEdit, QVBoxLayout, QWidget

from ..compare import Method, main_metric, method_key
from ..hints import metric_name
from ..papers import Option, Paper, options, task_of
from ..recipe import Recipe, complete
from ..workspace import Workspace
from .settings_form import SettingsForm
from .theme import theme
from .widgets import button, colour, empty, label, line, panel, scrolling, show_icon

TYPING_MS = 600


class OptionRow(QWidget):
    def __init__(self, option: Option, chosen: bool, toggled):
        super().__init__()
        m = option.method
        tick = QCheckBox()
        tick.setChecked(chosen)
        tick.setAccessibleName(m.name)
        tick.toggled.connect(toggled)
        words = QVBoxLayout()
        words.setSpacing(1)
        words.addWidget(label(m.name, bold=True))
        words.addWidget(label(option.about, size=-0.5, muted=True, wrap=True))
        metric = main_metric([m])
        seeds = len(m.seeds)
        state = f"{metric_name(metric)} {m.score(metric).text}  ·  trained {seeds} time{'s' if seeds != 1 else ''}" if metric else ""
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 11, 0, 11)
        row.setSpacing(12)
        row.addWidget(tick)
        row.addLayout(words, 1)
        row.addWidget(label(state, size=-0.5, muted=True))


class ModelsView(QWidget):
    changed = Signal()
    finished = Signal()
    add_data = Signal(str)
    add_model = Signal(str)  # the recipe it is for

    def __init__(self, workspace: Workspace, recipes: dict[str, type[Recipe]]):
        super().__init__()
        self._recipes = recipes
        self._paper: Paper | None = None
        self._every: list[Method] = []

        self._back = button("Back to the paper", self._finish, kind="flush")
        self._recipe = QComboBox()
        self._recipe.setAccessibleName("Kind of problem")
        for recipe in recipes.values():
            self._recipe.addItem(recipe.title or recipe.name, recipe.name)
        self._recipe.activated.connect(self._another_recipe)
        self._task = SettingsForm(workspace)
        self._task.edited.connect(lambda: self._typing.start())
        self._task.add_data.connect(self.add_data)
        self._task.problem.connect(self._say)
        self._typing = QTimer(self, singleShot=True, interval=TYPING_MS, timeout=self._save_task)
        self._problem = label(wrap=True)
        what, column = panel(spacing=10)
        row = QHBoxLayout()
        row.addWidget(label("Every model learns the same problem", size=1, bold=True), 1)
        row.addWidget(self._recipe)
        column.addLayout(row)
        self._task_about = label(muted=True, wrap=True)
        column.addWidget(self._task_about)

        self._list = QVBoxLayout()
        self._list.setSpacing(0)
        which, column = panel(spacing=6)
        column.addWidget(label("Models to compare", size=1, bold=True))
        column.addWidget(label("Tick at least two: yours, and what it should beat.", muted=True, wrap=True))
        column.addLayout(self._list)
        self._own_button = button("Change the settings of one", self._open_own)
        row = QHBoxLayout()
        row.addWidget(self._own_button)
        self._add_button = button("Add a new kind of model", lambda: self.add_model.emit(self._recipe.currentData()), kind="quiet")
        row.addWidget(self._add_button)
        row.addStretch()
        column.addLayout(row)

        self._own = QWidget()
        own = QVBoxLayout(self._own)
        own.setContentsMargins(0, 0, 0, 0)
        own.setSpacing(12)
        self._name = QLineEdit()
        self._name.setPlaceholderText("Name your model")
        self._name.setAccessibleName("Name of your model")
        self._start_from = QComboBox()
        self._start_from.setAccessibleName("Start from")
        self._start_from.activated.connect(lambda: self._fill_own())
        self._settings = SettingsForm(workspace)
        self._own_problem = label(wrap=True)
        head = QHBoxLayout()
        head.setSpacing(10)
        head.addWidget(self._name, 1)
        head.addWidget(label("Start from", muted=True))
        head.addWidget(self._start_from)
        foot = QHBoxLayout()
        foot.addWidget(button("Add this model", self._add_own, kind="primary"))
        foot.addWidget(button("Cancel", self._own.hide, kind="quiet"))
        foot.addStretch()
        own.addLayout(head)
        own.addWidget(self._settings)
        own.addWidget(self._own_problem)
        own.addLayout(foot)

        content = QWidget()
        inside = QVBoxLayout(content)
        inside.setContentsMargins(0, 0, 12, 16)
        inside.setSpacing(16)
        for widget in (what, self._task, self._problem, which, self._own):
            inside.addWidget(widget)
        inside.addStretch()
        self._scroll = scrolling(content)
        top = QHBoxLayout()
        top.addWidget(label("Choose models", size=9, bold=True), 1)
        self._count = label(muted=True)
        top.addWidget(self._count)
        top.addSpacing(8)
        top.addWidget(button("Done", self._finish, kind="primary"))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(32, 16, 20, 12)
        layout.setSpacing(8)
        layout.addWidget(self._back, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addLayout(top)
        layout.addWidget(self._scroll, 1)

    def open(self, paper: Paper, every: list[Method]) -> None:
        self._paper, self._every = paper, every
        self._own.hide()
        self._say("")
        name, task = task_of(paper, paper.chosen(every), self._recipes)
        self._recipe.setCurrentIndex(max(self._recipe.findData(name), 0))
        self._show_task(task)
        if not name:
            self._save_task()
        self._show_options()

    def refresh(self, every: list[Method]) -> None:
        self._every = every
        self._show_options()

    def restyle(self) -> None:
        show_icon(self._back, "back")

    # ---- the problem
    @property
    def _current(self) -> type[Recipe]:
        return self._recipes[self._recipe.currentData()]

    def _another_recipe(self) -> None:
        self._own.hide()
        self._show_task({})
        self._save_task()

    def _show_task(self, task: dict) -> None:
        self._task_about.setText(self._current.about)
        self._add_button.setVisible("model" in self._current.Settings.__dataclass_fields__)
        self._task.show_settings(self._current, task, only=("Data",))

    def _save_task(self) -> None:
        self._typing.stop()
        values = {k: v for k, v in self._task.values().items() if k in self._task.editors}
        try:
            checked = self._current.Settings.from_dict(values).to_dict()
        except ValueError as e:
            self._say(str(e))
            return
        if checked.get("dataset") == "":
            self._say("Add a data file to learn from first.")
            return
        self._say("")
        task = {k: checked[k] for k in values}
        chosen = self._paper.chosen(self._every)
        if (self._current.name, task) != task_of(self._paper, chosen, self._recipes):
            self._paper.set_task(self._current.name, task, chosen)
            self._show_options()
            self.changed.emit()

    def _say(self, problem: str) -> None:
        self._problem.setText(problem)
        self._problem.setVisible(bool(problem))
        colour(self._problem, theme().problem)

    # ---- the models
    def _show_options(self) -> None:
        empty(self._list)
        chosen = {m.key for m in self._paper.chosen(self._every)}
        for i, option in enumerate(options(self._paper, self._every, self._recipes)):
            if i:
                self._list.addWidget(line())
            self._list.addWidget(OptionRow(option, option.method.key in chosen, lambda on, o=option: self._choose(o, on)))
        self._count.setText(f"{len(chosen)} chosen")

    def _choose(self, option: Option, on: bool) -> None:
        m = option.method
        if on:
            self._paper.plan(m.recipe, m.settings, m.name)
        else:
            self._paper.choose(m.key, False)
        self._count.setText(f"{len(self._paper.chosen(self._every))} chosen")
        self.changed.emit()

    # ---- the user's own
    def _open_own(self) -> None:
        self._start_from.clear()
        for option in options(self._paper, self._every, self._recipes):
            self._start_from.addItem(option.method.name, option.method.settings)
        self._name.clear()
        self._fill_own()
        self._own.show()
        self._name.setFocus()
        QTimer.singleShot(50, self, lambda: self._scroll.ensureWidgetVisible(self._name, 0, 400))

    def _fill_own(self) -> None:
        self._own_say("")
        self._settings.show_settings(self._current, self._start_from.currentData() or {}, without=("Data",))

    def _add_own(self) -> None:
        name = self._name.text().strip()
        if not name:
            self._own_say("Give it a name first, so you can tell it apart.")
            return
        try:
            settings = complete(self._current, self._settings.values())
        except ValueError as e:
            self._own_say(str(e))
            return
        same = next((o for o in options(self._paper, self._every, self._recipes) if o.method.key == method_key(self._current.name, settings)), None)
        if same:
            self._own_say(f"That is the same as {same.method.name}. Change a setting first.")
            return
        self._paper.plan(self._current.name, settings, name)
        self._own.hide()
        self._show_options()
        self.changed.emit()

    def _own_say(self, problem: str) -> None:
        self._own_problem.setText(problem)
        self._own_problem.setVisible(bool(problem))
        colour(self._own_problem, theme().problem)

    def _finish(self) -> None:
        if self._typing.isActive():
            self._save_task()
        self.finished.emit()
