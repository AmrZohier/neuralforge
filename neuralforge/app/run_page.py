"""One run: what is happening, the charts, the hints, and the results."""
from __future__ import annotations

import time

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QCheckBox, QComboBox, QHBoxLayout, QMenu, QMessageBox, QProgressBar, QPushButton, QSizePolicy, QTabWidget, QToolButton,
                               QVBoxLayout, QWidget)

from ..hints import METRIC_HELP, Hint, advise, explain_now, format_metric, metric_name
from ..history import History, StageHistory
from ..recipe import Recipe, label_of
from ..workspace import ACTIVE, RunRecord
from .background import in_background
from .charts import Chart, draw_stage
from .theme import GLYPHS, glyph_font, icon, theme
from .watch_tab import WatchTab
from .widgets import colour, empty, fill, label, line, scrolling, simple_table


def duration(seconds: float) -> str:
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds} s"
    if seconds < 3600:
        return f"{seconds // 60} min {seconds % 60} s"
    return f"{seconds // 3600} h {seconds % 3600 // 60} min"


class HintView(QWidget):
    def __init__(self, hint: Hint, try_fix):
        super().__init__()
        mark = label(chr(GLYPHS[hint.level]))
        mark.setFont(glyph_font(18))
        mark.setAlignment(Qt.AlignmentFlag.AlignTop)
        mark.setAccessibleName(hint.level)
        colour(mark, getattr(theme(), hint.level))

        text = QVBoxLayout()
        text.setSpacing(6)
        text.addWidget(label(hint.title, size=1, bold=True, wrap=True))
        text.addWidget(label(hint.seen, wrap=True))
        text.addWidget(label(hint.why, muted=True, wrap=True))
        if hint.todo:
            text.addWidget(label(hint.todo, wrap=True))
        if hint.changes:
            button = QPushButton("Set up a run with this fix")
            button.clicked.connect(lambda: try_fix(hint.changes))
            text.addWidget(button, alignment=Qt.AlignmentFlag.AlignLeft)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 12, 12, 12)
        layout.setSpacing(10)
        layout.addWidget(mark)
        layout.addLayout(text, 1)


class RunPage(QWidget):
    stop = Signal(object)
    resume = Signal(object)
    copy = Signal(object, dict)  # run, changed settings
    open_folder = Signal(object)
    delete = Signal(object)

    def __init__(self, recipes: dict[str, type[Recipe]], explain: bool):
        super().__init__()
        self._recipes = recipes
        self.run: RunRecord | None = None
        self._history: History | None = None
        self._charts: list[Chart] = []
        self._shown_stage: StageHistory | None = None
        self._shown_hints: list[Hint] = []

        self._title = label(size=8, bold=True)
        self._subtitle = label(muted=True)
        self._stop = QPushButton("Stop")
        self._stop.setToolTip("Stops now. Resuming continues from the last finished epoch.")
        self._stop.clicked.connect(lambda: self.stop.emit(self.run))
        self._resume = QPushButton("Resume")
        self._resume.clicked.connect(lambda: self.resume.emit(self.run))
        copy = QPushButton("Copy to a new run")
        copy.setToolTip("Opens the New run page with these settings filled in")
        copy.clicked.connect(lambda: self.copy.emit(self.run, {}))
        self._figures = QPushButton("Save figures")
        self._figures.setToolTip("Every chart and picture as PDF and PNG, ready for a paper")
        self._figures.clicked.connect(self._save_figures)
        self._more = QToolButton()
        self._more.setToolTip("More")
        self._more.setAccessibleName("More")
        self._more.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self)
        menu.addAction("Open the run's folder", lambda: self.open_folder.emit(self.run))
        self._delete = menu.addAction("Move to the Recycle Bin", lambda: self.delete.emit(self.run))
        self._more.setMenu(menu)

        names = QVBoxLayout()
        names.setSpacing(0)
        names.addWidget(self._title)
        names.addWidget(self._subtitle)
        header = QHBoxLayout()
        header.addLayout(names, 1)
        for button in (self._stop, self._resume, copy, self._figures, self._more):
            header.addWidget(button, alignment=Qt.AlignmentFlag.AlignTop)

        self._now = label(size=1, wrap=True)
        self._progress = QProgressBar()
        self._progress.setTextVisible(False)
        self._progress_text = label(muted=True)

        self._stage = QComboBox()
        self._stage.currentIndexChanged.connect(lambda: self._draw(force=True))
        self._explain = QCheckBox("Explain what I'm seeing")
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
        self._tabs.addTab(self._watch, "Watch it learn")
        self._tabs.addTab(scrolling(charts), "Charts")
        self._tabs.addTab(self._results, "Results")
        self._tabs.addTab(self._settings, "Settings")

        side = QWidget()
        side.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        self._hint_area = QVBoxLayout(side)
        self._hint_area.setContentsMargins(0, 0, 0, 0)
        self._hint_area.setSpacing(0)
        self._hint_area.addStretch()
        hints = scrolling(side)
        hints.setFixedWidth(340)
        side_column = QVBoxLayout()
        side_column.addWidget(label("Hints", size=2, bold=True))
        side_column.addWidget(hints, 1)

        body = QHBoxLayout()
        body.setSpacing(24)
        body.addWidget(self._tabs, 1)
        body.addLayout(side_column)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 20, 16, 12)
        layout.setSpacing(10)
        layout.addLayout(header)
        layout.addWidget(self._now)
        layout.addWidget(self._progress)
        layout.addWidget(self._progress_text)
        layout.addLayout(body, 1)

    @property
    def explaining(self) -> bool:
        return self._explain.isChecked()

    def show_run(self, run: RunRecord) -> None:
        self.run, self._history = run, History(run.folder)
        self._shown_stage, self._shown_hints = None, []
        self._title.setText(run.name)
        recipe = self._recipes.get(run.info["recipe"])
        about = [recipe.title if recipe else run.info["recipe"], run.info["settings"].get("dataset"),
                 time.strftime("%d %B %Y, %H:%M", time.localtime(run.info["created"]))]
        self._subtitle.setText("  ·  ".join(x for x in about if x))
        self._fill_settings(recipe)
        self._clear_hints()
        self._stage.clear()
        self._clear_charts()
        self._watch.show_run(run.folder)
        self._tabs.setCurrentIndex(0 if self._watch.has_pictures or run.status["state"] in (*ACTIVE, "queued") else 1)
        self.refresh(force=True)

    def refresh(self, force: bool = False) -> None:
        """Called on a timer. Only redraws what changed."""
        if not self.run:
            return
        changed = self._history.refresh() or force
        status = self.run.status
        state = status["state"]
        self._stop.setVisible(state in (*ACTIVE, "queued"))
        self._stop.setText("Take out of the queue" if state == "queued" else "Stop")
        stopping = state in ACTIVE and (self.run.folder / "stop").exists()
        self._stop.setEnabled(not stopping)
        self._resume.setVisible(state in ("stopped", "failed"))
        self._resume.setText("Resume" if self._history.stages else "Try again")
        self._resume.setEnabled(not status.get("diverged"))
        self._resume.setToolTip("Resuming would explode again. Use the fix in the hints." if status.get("diverged") else "")
        self._delete.setEnabled(state not in ACTIVE)
        self._figures.setVisible(any(len(stage.finished) > 1 for stage in self._history.stages))
        self._more.setIcon(icon("more"))

        now = explain_now(self._history, state)
        if state == "failed" and not status.get("diverged"):
            now = f"It failed: {status['error']}"
        self._now.setText("Stopping…" if stopping else now)
        self._show_progress(state)
        self._watch.refresh(live=state in (*ACTIVE, "queued"))
        self._show_hints(advise(self._history, self.run.info["settings"], state, self.run.info["repeats"],
                                self._recipes.get(self.run.info["recipe"], Recipe)))
        if changed:
            while self._stage.count() < len(self._history.stages):
                self._stage.addItem(f"Stage: {self._history.stages[self._stage.count()].name}")
                self._stage.setCurrentIndex(self._stage.count() - 1)
            self._stage.setVisible(self._stage.count() > 1)
            self._draw()
            self._fill_results()

    def restyle(self) -> None:
        """Windows switched between light and dark."""
        self._shown_hints = []
        self._watch.restyle()
        self.refresh(force=True)

    def _show_progress(self, state: str) -> None:
        stage = self._history.stages[-1] if self._history.stages else None
        running = state in ACTIVE
        self._progress.setVisible(running)
        self._progress_text.setVisible(running)
        if not running:
            return
        if not stage:
            self._progress.setRange(0, 0)
            self._progress_text.setText("Starting")
            return
        self._progress.setRange(0, 1000)
        self._progress.setValue(int(1000 * stage.progress / stage.epochs))
        text = f"Epoch {min(int(stage.progress) + 1, stage.epochs)} of {stage.epochs}"
        if stage.finished:
            recent = [e["seconds"] for e in stage.finished[-5:]]
            left = (stage.epochs - stage.progress) * sum(recent) / len(recent)
            text += f"  ·  at most {duration(left)} left"
        self._progress_text.setText(f"{text}  ·  training on the {'GPU' if stage.device.startswith('cuda') else 'processor'}")

    def _save_figures(self) -> None:
        run = self.run
        self._figures.setEnabled(False)
        self._figures.setText("Saving…")

        def over() -> None:
            self._figures.setText("Save figures")
            self._figures.setEnabled(True)

        def saved(folder) -> None:
            over()
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

        def failed(problem: str) -> None:
            over()
            QMessageBox.warning(self, "NeuralForge", f"The figures couldn't be saved: {problem}")

        def draw():
            from .. import figures  # here because loading matplotlib would slow down opening the app
            folder = run.folder / "figures"
            figures.save(figures.of_run(run), folder)
            return folder
        in_background(draw, saved, failed)

    # ---- charts
    def _draw(self, force: bool = False) -> None:
        index = self._stage.currentIndex()
        if not self._history or index < 0 or index >= len(self._history.stages):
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

    # ---- hints
    def _show_hints(self, hints: list[Hint]) -> None:
        if hints == self._shown_hints and self._hint_area.count() > 1:
            return
        self._clear_hints()
        self._shown_hints = hints
        if not hints:
            self._hint_area.insertWidget(0, label("Hints appear here once there is something to go on, usually after two epochs.",
                                                  muted=True, wrap=True))
        for hint in hints:
            if self._hint_area.count() > 1:
                self._hint_area.insertWidget(self._hint_area.count() - 1, line())
            self._hint_area.insertWidget(self._hint_area.count() - 1, HintView(hint, lambda changes: self.copy.emit(self.run, changes)))

    def _clear_hints(self) -> None:
        empty(self._hint_area, keep=1)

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
            shown = ", ".join(value) if isinstance(value, list) else str(value)
            rows.append((label_of(field) if field else name, shown or "none", field.metadata["help"] if field else ""))
        fill(self._settings, rows)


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
