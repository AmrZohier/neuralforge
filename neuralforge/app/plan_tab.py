"""A paper's overview: the next thing to do, how far the trainings are, and every other step, folded away."""
from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QLineEdit, QMenu, QProgressBar, QSizePolicy, QSpinBox, QToolButton, QVBoxLayout, QWidget

from ..compare import Method, main_metric
from ..hints import metric_name
from ..papers import Paper, Step, Training, next_step, options, steps, trainings
from ..recipe import Recipe
from .theme import GLYPHS, glyph_font, icon, theme
from .widgets import Fold, button, colour, duration, empty, label, line, panel, scrolling

STATE_LOOK = {"todo": ("todo", "muted", "To do"), "doing": ("doing", "tip", "Under way"), "done": ("done", "good", "Done"),
              "skipped": ("todo", "muted", "Skipped")}


class SeedBar(QWidget):
    """One block per training: full when it is done, filling up while it runs, hollow while it waits."""

    def __init__(self):
        super().__init__()
        self._training: Training | None = None
        self.setFixedHeight(10)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def show_training(self, t: Training) -> None:
        self._training = t
        self.setFixedWidth(26 * t.wanted)
        self.setToolTip(f"{t.done} of {t.wanted} trained")
        self.update()

    def paintEvent(self, event) -> None:
        if not (t := self._training):
            return
        painter, colours = QPainter(self), theme()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for i in range(t.wanted):
            block = QRectF(26 * i + 0.5, 1.5, 21, 7)
            painter.setPen(QPen(QColor(colours.faint if i < t.done + bool(t.running) + t.queued else colours.line), 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(block, 3.5, 3.5)
            share = 1.0 if i < t.done else t.share if i == t.done and t.running else 0.0
            if share:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(colours.good if i < t.done else colours.accent))
                block.setWidth(max(7.0, block.width() * share))
                painter.drawRoundedRect(block, 3.5, 3.5)


class TrainingRow(QWidget):
    def __init__(self, tab: PlanTab, key: str, about: str, is_main: bool):
        super().__init__()
        self._name = label(bold=True)
        about_label = label(about, size=-0.5, muted=True, wrap=True)
        words = QVBoxLayout()
        words.setSpacing(1)
        title = QHBoxLayout()
        title.setSpacing(8)
        title.addWidget(self._name)
        if is_main:
            title.addWidget(label("the paper's own model", size=-0.5, muted=True))
        title.addStretch()
        words.addLayout(title)
        words.addWidget(about_label)
        self._bar = SeedBar()
        self._state = label(size=-0.5, muted=True)
        self._state.setAlignment(Qt.AlignmentFlag.AlignRight)
        progress = QVBoxLayout()
        progress.setSpacing(5)
        progress.addWidget(self._bar, alignment=Qt.AlignmentFlag.AlignRight)
        progress.addWidget(self._state)
        more = QToolButton()
        more.setProperty("quiet", True)
        more.setIcon(icon("more"))
        more.setToolTip("More")
        more.setAccessibleName("More about this model")
        more.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self)
        if not is_main:
            menu.addAction("Make it the paper's own model", lambda: tab.make_main.emit(key))
        self._open = menu.addAction("See its training", lambda: tab.open_run.emit(self._latest))
        menu.addAction("Take it out of the paper", lambda: tab.remove_model.emit(key))
        more.setMenu(menu)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 10, 0, 10)
        row.setSpacing(16)
        row.addLayout(words, 1)
        row.addLayout(progress)
        row.addWidget(more)

    def show_training(self, t: Training) -> None:
        m = t.method
        self._name.setText(m.name)
        self._bar.show_training(t)
        metric = main_metric([m])
        score = f"{metric_name(metric)} {m.score(metric).text}" if metric else ""
        now = f"Training {t.done + 1} of {t.wanted}" if t.running else f"{t.queued} waiting" if t.queued else "" if not t.to_go else f"{t.to_go} to train"
        self._state.setText("  ·  ".join(filter(None, (score, now))))
        self._latest = t.running or (m.runs[0] if m.runs else None)
        self._open.setEnabled(self._latest is not None)


class StepRow(QWidget):
    def __init__(self, step: Step, tab: PlanTab):
        super().__init__()
        glyph, shade, says = STATE_LOOK[step.state]
        mark = label(chr(GLYPHS[glyph]))
        mark.setFont(glyph_font(15))
        mark.setAccessibleName(says)
        colour(mark, getattr(theme(), shade))
        words = QVBoxLayout()
        words.setSpacing(1)
        words.addWidget(label(step.title, muted=step.state in ("skipped", "done"), wrap=True))
        if step.why and step.state != "done":
            words.addWidget(label(step.why, size=-0.5, muted=True, wrap=True))
        row = QHBoxLayout(self)
        row.setContentsMargins(8, 8, 0, 8)
        row.setSpacing(12)
        row.addWidget(mark, alignment=Qt.AlignmentFlag.AlignTop)
        row.addLayout(words, 1)
        if step.id.startswith("own:"):
            buttons = [("Done" if step.state == "todo" else "Not done", lambda: tab.tick_own.emit(step)), ("Remove", lambda: tab.remove_own.emit(step))]
        elif step.state == "todo":
            buttons = [(step.button, lambda: tab.do.emit(step)), ("Skip", lambda: tab.skip.emit(step, True))]
        elif step.state == "skipped":
            buttons = [("Bring back", lambda: tab.skip.emit(step, False))]
        else:
            buttons = []
        for i, (text, action) in enumerate(buttons):
            widget = button(text, action, kind="quiet" if i else "")
            widget.setAccessibleName(f"{text}: {step.title}")
            row.addWidget(widget, alignment=Qt.AlignmentFlag.AlignTop)


class PlanTab(QWidget):
    do = Signal(object)  # a Step
    skip = Signal(object, bool)
    tick_own = Signal(object)
    remove_own = Signal(object)
    add_own = Signal(str)
    train = Signal(list)  # Plans
    choose_models = Signal()
    make_main = Signal(str)
    remove_model = Signal(str)
    open_run = Signal(object)
    seeds_changed = Signal(int)

    def __init__(self, recipes: dict[str, type[Recipe]]):
        super().__init__()
        self._recipes = recipes
        self._steps: list[Step] | None = None
        self._rows: dict[str, TrainingRow] = {}
        self._shape: list = []
        self._open_groups: set[str] = set()
        self._plans: list = []

        content = QWidget()
        column = QVBoxLayout(content)
        column.setContentsMargins(0, 12, 12, 12)
        column.setSpacing(16)
        column.addWidget(self._build_next())
        column.addWidget(self._build_trainings())
        column.addWidget(self._build_steps())
        column.addStretch()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(scrolling(content))

    # ---- building
    def _build_next(self) -> QWidget:
        box, column = panel(spacing=6)
        self._next_title = label(size=3, bold=True, wrap=True)
        self._next_why = label(muted=True, wrap=True)
        self._next_button = button("", self._do_next, kind="primary")
        self._next_skip = button("Skip", lambda: self.skip.emit(self._following, True), kind="quiet")
        row = QHBoxLayout()
        row.addWidget(self._next_button)
        row.addWidget(self._next_skip)
        row.addStretch()
        column.addWidget(self._next_title)
        column.addWidget(self._next_why)
        column.addSpacing(6)
        column.addLayout(row)
        return box

    def _build_trainings(self) -> QWidget:
        self._trainings_box, column = panel(spacing=8)
        self._trainings_title = label(size=1, bold=True)
        self._train_all = button("", lambda: self.train.emit(self._plans), tip="They train one after another, so you can leave it running.")
        head = QHBoxLayout()
        head.addWidget(self._trainings_title, 1)
        head.addWidget(self._train_all)
        self._bar = QProgressBar()
        self._bar.setTextVisible(False)
        self._left = label(muted=True, wrap=True)
        self._models = QVBoxLayout()
        self._models.setSpacing(0)
        self._seeds = QSpinBox()
        self._seeds.setRange(1, 20)
        self._seeds.setSuffix(" times")
        self._seeds.setAccessibleName("How many times to train each model")
        self._seeds.setToolTip("Each time starts from different random numbers. The average of three or more is what a paper reports.")
        self._seeds.valueChanged.connect(self.seeds_changed)
        foot = QHBoxLayout()
        foot.addWidget(button("Choose models", self.choose_models.emit))
        foot.addStretch()
        foot.addWidget(label("Train each one", muted=True))
        foot.addWidget(self._seeds)
        column.addLayout(head)
        column.addWidget(self._bar)
        column.addWidget(self._left)
        column.addLayout(self._models)
        column.addLayout(foot)
        return self._trainings_box

    def _build_steps(self) -> QWidget:
        box, column = panel(spacing=2, margin=12)
        self._progress_text = label(size=1, bold=True)
        self._progress_text.setContentsMargins(6, 4, 0, 6)
        self._groups = QVBoxLayout()
        self._groups.setSpacing(2)
        self._own = QLineEdit()
        self._own.setPlaceholderText("Add a step of your own")
        self._own.setAccessibleName("Add a step of your own")
        self._own.returnPressed.connect(self._add_own)
        column.addWidget(self._progress_text)
        column.addLayout(self._groups)
        column.addSpacing(6)
        column.addWidget(self._own)
        return box

    # ---- keeping up
    def refresh(self, paper: Paper, every: list[Method], *, force: bool = False) -> None:
        """Cheap to call often. Rows are only rebuilt when the models or steps changed."""
        chosen = paper.chosen(every)
        found = steps(paper, every, self._recipes)
        self._show_trainings(paper, chosen, every, force)
        self._show_next(found)
        if found != self._steps or force:
            self._steps = found
            self._show_steps(found)

    def _do_next(self) -> None:
        if self._following.id.startswith("seeds:"):
            self.train.emit(self._plans)
        else:
            self.do.emit(self._following)

    def _show_next(self, found: list[Step]) -> None:
        self._following = following = next_step(found)
        waiting = any(s.state == "doing" for s in found)
        all_of_them = bool(following) and following.id.startswith("seeds:") and len(self._plans) > 1
        self._train_all.setVisible(bool(self._plans) and (waiting or not all_of_them))
        if waiting:
            title, why = "Your models are training", "You can leave this running, or start on the writing below."
        elif all_of_them:
            title, why = "Train your models", "They train one after another. You can close the app; the one that is training goes on, and the rest continue next time."
        elif following:
            title, why = following.title, following.why
        else:
            title, why = "Everything is done", "Export the paper from the Figures tab."
        self._next_title.setText(title)
        self._next_why.setText(why)
        self._next_button.setText(self._train_all.text() if all_of_them else following.button if following else "")
        for widget in (self._next_button, self._next_skip):
            widget.setVisible(bool(following) and not waiting and not following.id.startswith("own:"))

    def _show_trainings(self, paper: Paper, chosen: list[Method], every: list[Method], force: bool) -> None:
        found = trainings(paper, chosen)
        self._trainings_box.setVisible(bool(chosen))
        shape = [paper.folder, paper.get("main"), *((m.key, m.name) for m in chosen)]
        if shape != self._shape or force:
            self._shape = shape
            about = {o.method.key: o.about for o in options(paper, every, self._recipes)}
            empty(self._models)
            self._rows = {}
            for i, t in enumerate(found):
                if i:
                    self._models.addWidget(line())
                row = TrainingRow(self, t.method.key, about.get(t.method.key, ""), is_main=i == 0 and len(found) > 1)
                self._rows[t.method.key] = row
                self._models.addWidget(row)
        for t in found:
            self._rows[t.method.key].show_training(t)

        wanted, done = sum(t.wanted for t in found), sum(t.done for t in found)
        missing = sum(t.missing.size for t in found if t.missing)
        self._plans = [t.missing for t in found if t.missing]
        self._trainings_title.setText(f"{done} of {wanted} trainings done" if done < wanted else f"All {wanted} trainings are done")
        self._train_all.setText(f"Train all {missing}" if missing > 1 else "Train it")
        self._bar.setRange(0, 100 * max(wanted, 1))
        self._bar.setValue(round(100 * (done + sum(t.share for t in found if t.running))))
        self._left.setText(_time_left(found, wanted - done))
        self._left.setVisible(bool(self._left.text()))
        self._seeds.blockSignals(True)
        self._seeds.setValue(paper.get("seeds"))
        self._seeds.blockSignals(False)

    def _show_steps(self, found: list[Step]) -> None:
        counted = [s for s in found if s.state != "skipped"]
        done = sum(s.state == "done" for s in counted)
        self._progress_text.setText(f"{done} of {len(counted)} steps done")
        empty(self._groups)
        for group in dict.fromkeys(s.group for s in found):
            members = [s for s in found if s.group == group and not s.id.startswith("seeds:")]  # those are shown above
            if not members:
                continue
            left = sum(s.state in ("todo", "doing") for s in members)
            fold = Fold(f"{group}:  {f'{left} left' if left else 'done'}", open=group in self._open_groups)
            fold.toggled.connect(lambda on, group=group: (self._open_groups.add if on else self._open_groups.discard)(group))
            for i, step in enumerate(members):
                if i:
                    fold.body.addWidget(line())
                fold.body.addWidget(StepRow(step, self))
            self._groups.addWidget(fold)

    def _add_own(self) -> None:
        if text := self._own.text().strip():
            self._own.clear()
            self._open_groups.add("Your own")
            self.add_own.emit(text)


def _time_left(found: list[Training], to_go: int) -> str:
    if not to_go:
        return ""
    known = [t.seconds_left for t in found if t.to_go and t.seconds_left is not None]
    if not known:
        return "How long this takes will be clear after the first one."
    unknown = any(t.to_go and t.seconds_left is None for t in found)
    return f"{'More than' if unknown else 'About'} {duration(sum(known))} of training left."
