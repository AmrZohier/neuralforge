"""One training: what is happening, the pictures and charts, the results, and the coach next to it."""
from __future__ import annotations

import time

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QMenu, QMessageBox, QTabWidget, QToolButton, QVBoxLayout, QWidget

from ..compare import Method, methods
from ..hints import METRIC_HELP, advise, explain_now, format_metric, metric_name
from ..history import History, StageHistory
from ..recipe import Recipe, label_of, shown
from ..workspace import ACTIVE, RunRecord
from .background import in_background
from .charts import Chart, draw_stage
from .code_tab import CodeTab
from .coach_panel import Coach, CoachPanel
from .progress import LiveProgress
from .theme import icon
from .watch_tab import WatchTab
from .widgets import button, fill, label, scrolling, show_icon, simple_table


class RunPage(QWidget):
    stop = Signal(object)
    resume = Signal(object)
    copy = Signal(object, dict)  # run, changed settings
    open_folder = Signal(object)
    delete = Signal(object)
    back = Signal()
    show_other = Signal(object)  # another seed of the same model

    def __init__(self, recipes: dict[str, type[Recipe]], coach: Coach, explain: bool):
        super().__init__()
        self._recipes, self._coach = recipes, coach
        self._runs: list[RunRecord] = []
        self.run: RunRecord | None = None
        self._history: History | None = None
        self._charts: list[Chart] = []
        self._shown_stage: StageHistory | None = None

        self._back = button("Trainings", self.back.emit, kind="flush")
        self._title = label(size=9, bold=True)
        self._seed = QComboBox()
        self._seed.setAccessibleName("Which training of this model")
        self._seed.activated.connect(lambda i: self.show_other.emit(self._seed.itemData(i)))
        self._subtitle = label(muted=True)
        self._stop = button("Stop", lambda: self.stop.emit(self.run), tip="Stops now. Resuming continues from the last finished epoch.")
        self._resume = button("Resume", lambda: self.resume.emit(self.run), kind="primary")
        self._more = QToolButton()
        self._more.setToolTip("More")
        self._more.setAccessibleName("More")
        self._more.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self)
        menu.addAction("Train a changed copy…", lambda: self.copy.emit(self.run, {}))
        self._figures = menu.addAction("Save its charts and pictures", self._save_figures)
        menu.addAction("Open its folder", lambda: self.open_folder.emit(self.run))
        menu.addSeparator()
        self._delete = menu.addAction("Move to the Recycle Bin", lambda: self.delete.emit(self.run))
        self._more.setMenu(menu)

        names = QHBoxLayout()
        names.setSpacing(14)
        names.addWidget(self._title)
        names.addWidget(self._seed)
        names.addStretch()
        for widget in (self._stop, self._resume, self._more):
            names.addWidget(widget)

        self._now = label(size=0.5, wrap=True)
        self._progress = LiveProgress()

        self._stage = QComboBox()
        self._stage.currentIndexChanged.connect(lambda: self._draw())
        self._explain = QCheckBox("Explain")
        self._explain.setToolTip("Adds a few words about what each picture and chart means")
        self._explain.setChecked(explain)
        self._explain.toggled.connect(self._toggle_explanations)
        options = QHBoxLayout()
        options.addWidget(self._stage)
        options.addStretch()

        charts = QWidget()
        self._chart_area = QVBoxLayout(charts)
        self._chart_area.setContentsMargins(0, 8, 16, 16)
        self._chart_area.setSpacing(24)
        self._chart_area.addLayout(options)
        self._chart_area.addStretch()

        self._results = simple_table("Measure", "Value", "What it means")
        self._settings = simple_table("Setting", "Value", "What it does")
        self._tabs = QTabWidget()
        self._tabs.setDocumentMode(True)
        self._watch = WatchTab()
        self._watch.explain(explain)
        self._tabs.setCornerWidget(self._explain)
        self._charts_tab = scrolling(charts)
        self._code = CodeTab(recipes)
        for tab, name in ((self._watch, "Watch"), (self._charts_tab, "Charts"), (self._results, "Results"), (self._settings, "Settings"), (self._code, "Code")):
            self._tabs.addTab(tab, name)
        self._coach_panel = CoachPanel()
        self._coach_panel.try_fix.connect(lambda changes: self.copy.emit(self.run, changes))
        self._coach_panel.asked.connect(self._ask_coach)
        coach.spoke.connect(self._coach_spoke)
        self._tabs.currentChanged.connect(lambda: (self._draw(), self._show_code()))

        left = QVBoxLayout()
        left.setSpacing(10)
        for widget in (self._now, self._progress):
            left.addWidget(widget)
        left.addSpacing(4)
        left.addWidget(self._tabs, 1)
        body = QHBoxLayout()
        body.setSpacing(24)
        body.addLayout(left, 1)
        body.addWidget(self._coach_panel)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(32, 16, 20, 20)
        layout.setSpacing(6)
        layout.addWidget(self._back, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addLayout(names)
        layout.addWidget(self._subtitle)
        layout.addSpacing(10)
        layout.addLayout(body, 1)

    @property
    def explaining(self) -> bool:
        return self._explain.isChecked()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._coach_panel.setFixedWidth(min(340, max(270, self.width() * 3 // 10)))

    def show_run(self, run: RunRecord, runs: list[RunRecord]) -> None:
        self.run, self._history, self._shown_stage = run, History(run.folder), None
        recipe = self._recipes.get(run.info["recipe"])
        about = [recipe.title if recipe else run.info["recipe"], run.info["settings"].get("dataset"),
                 time.strftime("%d %B %Y, %H:%M", time.localtime(run.info["created"]))]
        self._subtitle.setText("  ·  ".join(x for x in about if x))
        self._fill_settings(recipe)
        self._coach_panel.start_over()
        self._progress.forget()
        self._stage.clear()
        self._clear_charts()
        self._watch.show_run(run.folder)
        self._tabs.setCurrentIndex(0 if self._watch.has_pictures or run.status["state"] in (*ACTIVE, "queued") else 1)
        self.refresh(runs, force=True)

    def refresh(self, runs: list[RunRecord], force: bool = False) -> None:
        """Called on a timer. Only redraws what changed."""
        if not self.run:
            return
        self._runs = runs
        changed = self._history.refresh() or force
        status = self.run.status
        state = status["state"]
        self._show_siblings()
        self._stop.setVisible(state in (*ACTIVE, "queued"))
        self._stop.setText("Take out of the queue" if state == "queued" else "Stop")
        stopping = state in ACTIVE and (self.run.folder / "stop").exists()
        self._stop.setEnabled(not stopping)
        self._resume.setVisible(state in ("stopped", "failed") and not status.get("diverged"))
        self._resume.setText("Resume" if self._history.stages else "Try again")
        self._delete.setEnabled(state not in ACTIVE)
        self._figures.setEnabled(any(len(stage.finished) > 1 for stage in self._history.stages))

        now = explain_now(self._history, state)
        if state == "failed" and not status.get("diverged"):
            now = f"It failed: {status['error']}"
        self._now.setText("Stopping…" if stopping else now)
        self._show_progress(state)
        self._watch.refresh(live=state in (*ACTIVE, "queued"))
        self._show_coach(state)
        if changed:
            while self._stage.count() < len(self._history.stages):
                self._stage.addItem(f"Stage: {self._history.stages[self._stage.count()].name}")
                self._stage.setCurrentIndex(self._stage.count() - 1)
            self._stage.setVisible(self._stage.count() > 1)
            self._draw()
            self._fill_results()
        self._show_code()

    @property
    def _method(self) -> Method:
        return next(m for m in methods(self._runs) if any(r.id == self.run.id for r in m.runs))

    def _show_code(self) -> None:
        """Costs nothing while another tab is open. Code needs the room, so the coach steps aside."""
        reading = self._tabs.currentWidget() is self._code
        self._coach_panel.setVisible(not reading)
        if self.run and reading:
            self._code.show_method(self._method)

    def _show_siblings(self) -> None:
        """The other seeds of the same model, to switch between."""
        mine = self._method
        self._title.setText(mine.name)
        siblings = sorted(mine.runs, key=lambda r: r.info["settings"].get("seed", 0))
        if [self._seed.itemData(i).id for i in range(self._seed.count())] != [r.id for r in siblings]:
            self._seed.clear()
            for r in siblings:
                self._seed.addItem(f"Seed {r.info['settings'].get('seed', 0)}", r)
        self._seed.setCurrentIndex([r.id for r in siblings].index(self.run.id))
        self._seed.setVisible(len(siblings) > 1)

    # ---- the coach
    def _show_coach(self, state: str) -> None:
        hints = advise(self._history, self.run.info["settings"], state, self.run.info["repeats"], self._recipes.get(self.run.info["recipe"], Recipe))
        found = self._coach.moments(self.run, self._history, self._runs)
        self._coach_panel.show_notes(hints, found, self._coach.said(self.run), live=state in ACTIVE)
        self._coach.explain(self.run, self._history, found, gpu_busy=self._gpu_busy)

    @property
    def _gpu_busy(self) -> bool:
        return any(r.status["state"] in ACTIVE for r in self._runs)

    def _ask_coach(self, question: str) -> None:
        self._coach.answer(self.run, self._history, self._coach.moments(self.run, self._history, self._runs), question, gpu_busy=self._gpu_busy,
                           over=self._coach_panel.say)

    def _coach_spoke(self, run_id: str) -> None:
        if self.run and self.run.id == run_id:
            self._show_coach(self.run.status["state"])

    def restyle(self) -> None:
        """Windows switched between light and dark."""
        show_icon(self._back, "back")
        self._more.setIcon(icon("more"))
        self._watch.restyle()
        self._code.restyle()
        self._coach_panel.restyle()
        self.refresh(self._runs, force=True)

    def _show_progress(self, state: str) -> None:
        stage = self._history.stages[-1] if self._history.stages else None
        running = state in ACTIVE
        self._progress.setVisible(running)
        if not running:
            return
        if not stage:
            self._progress.starting()
            return
        left = None
        best = latest = ("–", "First score after this epoch")
        if stage.finished:
            recent = [e["seconds"] for e in stage.finished[-5:]]
            left = (stage.epochs - stage.progress) * sum(recent) / len(recent)
            metric = _headline(list(stage.finished[0]["val"]), stage.monitor)
            name = metric_name(metric).lower()
            best = (format_metric(metric, stage.best["val"][metric]), f"Version kept, epoch {stage.best['epoch']}")
            latest = (format_metric(metric, stage.finished[-1]["val"][metric]), f"Latest {name}")
        self._progress.show_stage(stage.progress, stage.epochs, best, latest, left, stage.name if len(self._history.stages) > 1 else "")

    def _save_figures(self) -> None:
        run = self.run

        def saved(folder) -> None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

        def failed(problem: str) -> None:
            QMessageBox.warning(self, "NeuralForge", f"The figures couldn't be saved: {problem}")

        def draw():
            from .. import figures  # here because loading matplotlib would slow down opening the app
            folder = run.folder / "figures"
            figures.save(figures.of_run(run), folder)
            return folder
        in_background(draw, saved, failed)

    # ---- charts
    def _draw(self) -> None:
        """Costs nothing while another tab is open."""
        index = self._stage.currentIndex()
        if self._tabs.currentWidget() is not self._charts_tab or not self._history or index < 0 or index >= len(self._history.stages):
            return
        stage = self._history.stages[index]
        metrics = list(stage.finished[0]["val"]) if stage.finished else ["val_loss"]
        metrics = sorted(metrics, key=lambda m: m != "val_loss") + ["learning_rate", "gradient_norm"]
        if stage is not self._shown_stage or [c.metric for c in self._charts] != metrics:
            self._clear_charts()
            for metric in metrics:
                chart = Chart(metric, height=240 if not self._charts else 170)
                chart.explain(self.explaining)
                self._charts.append(chart)
                self._chart_area.insertWidget(self._chart_area.count() - 1, chart)
            self._shown_stage = stage
        for chart in self._charts:
            draw_stage(chart, stage)

    def _clear_charts(self) -> None:
        for chart in self._charts:
            self._chart_area.removeWidget(chart)
            chart.hide()
            chart.deleteLater()
        self._charts = []

    def _toggle_explanations(self, on: bool) -> None:
        self._watch.explain(on)
        for chart in self._charts:
            chart.explain(on)

    # ---- tables
    def _fill_results(self) -> None:
        rows = []
        if self._history.final:
            rows += [(_result_name(k), format_metric(k, v), _meaning(k)) for k, v in self._history.final.items()]
        for stage in self._history.stages:
            if stage.best:
                rows += [(f"Best validation {metric_name(k).lower()}", format_metric(k, v),
                          f"Epoch {stage.best['epoch']}" + (f" of stage {stage.name}" if len(self._history.stages) > 1 else ""))
                         for k, v in stage.best["val"].items()]
            rows.append(("Size of the model", f"{stage.parameters:,}", "Numbers the model can adjust while learning"))
        rows += [("Note", "", note) for note in self._history.notes]
        if not rows:
            rows = [("Nothing measured yet", "", "")]
        fill(self._results, rows)

    def _fill_settings(self, recipe: type[Recipe] | None) -> None:
        fields = recipe.Settings.__dataclass_fields__ if recipe else {}
        rows = []
        for name, value in self.run.info["settings"].items():
            field = fields.get(name)
            rows.append((label_of(field) if field else name, shown(field, value), field.metadata["help"] if field else ""))
        fill(self._settings, rows)


def _headline(metrics: list[str], monitor: str) -> str:
    """The score people understand best: a share of right answers if there is one."""
    return next((m for m in ("val_accuracy", "val_solved", "val_r2") if m in metrics), monitor)


def _result_name(key: str) -> str:
    if key.startswith("recall_"):
        return f"Recall, {key.removeprefix('recall_')}"
    return f"{metric_name(key)}, test set" if key.startswith("test_") else metric_name(key)


def _meaning(metric: str) -> str:
    if metric.startswith("recall_"):
        return f"Share of real {metric.removeprefix('recall_')} examples that the model found"
    if metric.startswith("test_"):
        known = METRIC_HELP.get(metric.removeprefix("test_"), "").split(". ")[0].rstrip(".")
        return f"{known}. Measured once, on examples kept aside until the end" if known else \
            "Measured once, on examples kept aside until the end"
    return METRIC_HELP.get(metric, "")
