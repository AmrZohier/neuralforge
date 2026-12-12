"""Put models side by side: which is better, by how much, and whether that could be luck."""
from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QPainter, QPen
from PySide6.QtWidgets import (QComboBox, QHBoxLayout, QListWidget, QListWidgetItem, QPushButton, QSizePolicy, QVBoxLayout, QWidget)

from ..compare import (Method, cautions, differences, learning_curve, main_metric, methods, same_test, shared_metrics, verdicts)
from ..draft import save_comparison
from ..hints import metric_name
from ..recipe import Recipe, label_of
from ..workspace import RunRecord, Workspace
from .background import in_background
from .charts import Chart, Line
from .theme import series_colour, theme
from .widgets import empty, fill, label, scrolling, simple_table

ROW = 40
KEY = Qt.ItemDataRole.UserRole


class MethodList(QListWidget):
    """Every model trained so far, with a tick for the chosen ones. Seeds of the same settings are one line."""

    toggled = Signal(str, bool)  # the method's key

    def __init__(self):
        super().__init__()
        self.setFrameShape(QListWidget.Shape.NoFrame)
        self.setAccessibleName("Models")
        self.setWordWrap(True)
        self.setSpacing(2)
        self.itemChanged.connect(lambda item: self.toggled.emit(item.data(KEY), item.checkState() == Qt.CheckState.Checked))

    def show_methods(self, every: list[Method], chosen: set[str]) -> None:
        self.blockSignals(True)
        self.clear()
        for m in every:
            metric = main_metric([m])
            seeds = len(m.seeds)
            state = f"{metric_name(metric)} {m.score(metric).text}, {seeds} seed{'s' if seeds != 1 else ''}" if metric else "Nothing finished yet"
            item = QListWidgetItem(f"{m.name}\n{state}", self)
            item.setData(KEY, m.key)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if m.key in chosen else Qt.CheckState.Unchecked)
        self.blockSignals(False)


class ScoreView(QWidget):
    """One row per model: a dot for each seed, and the average with its 95% range."""

    def __init__(self):
        super().__init__()
        self._methods: list[Method] = []
        self._metric = ""
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def show_scores(self, chosen: list[Method], metric: str) -> None:
        self._methods, self._metric = chosen, metric
        self.setFixedHeight(ROW * len(chosen) + 8)
        self.setAccessibleName("; ".join(f"{m.name}: {m.score(metric).text}" for m in chosen))
        self.update()

    def paintEvent(self, event) -> None:
        painter, t = QPainter(self), theme()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(t.surface))
        scores = [m.score(self._metric) for m in self._methods]
        texts = [s.text for s in scores]
        metrics = painter.fontMetrics()
        names = min(self.width() * 0.35, max(metrics.horizontalAdvance(m.name) for m in self._methods) + 24)
        room = QRectF(names, 4, self.width() - names - max(map(metrics.horizontalAdvance, texts)) - 40, self.height() - 8)
        ends = [v for s in scores for v in (*s.values, s.low, s.high)]
        low, high = min(ends), max(ends)

        def x(value: float) -> float:
            return room.left() + (value - low) / (high - low) * room.width() if high > low else room.center().x()

        for i, (method, score, text) in enumerate(zip(self._methods, scores, texts)):
            y = 4 + ROW * (i + 0.5)
            colour = QColor(series_colour(i, len(self._methods)))
            painter.setPen(QColor(t.ink))
            name = metrics.elidedText(method.name, Qt.TextElideMode.ElideRight, int(names) - 20)
            painter.drawText(QRectF(10, y - ROW / 2, names, ROW), Qt.AlignmentFlag.AlignVCenter, name)
            painter.setPen(QPen(QColor(t.grid), 1))
            painter.drawLine(QPointF(room.left(), y), QPointF(room.right(), y))
            painter.setPen(QPen(colour, 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(QPointF(x(score.low), y), QPointF(x(score.high), y))
            painter.setPen(QPen(QColor(t.surface), 1.5))
            faint = QColor(colour)
            faint.setAlpha(150)
            painter.setBrush(faint)
            for value in score.values:
                painter.drawEllipse(QPointF(x(value), y), 4, 4)
            painter.setBrush(colour)
            painter.drawRoundedRect(QRectF(x(score.mean) - 3, y - 10, 6, 20), 3, 3)
            painter.setPen(QColor(t.ink))
            painter.drawText(QRectF(room.right() + 20, y - ROW / 2, self.width(), ROW), Qt.AlignmentFlag.AlignVCenter, text)


class ComparePage(QWidget):
    start_paper = Signal(list)  # method keys

    def __init__(self, workspace: Workspace, recipes: dict[str, type[Recipe]]):
        super().__init__()
        self._workspace, self._recipes = workspace, recipes
        self._every: list[Method] = []
        self._picked: dict[str, None] = {}  # in the order they were ticked, so a model keeps its colour
        self._touched = False  # until the user picks, the page picks what is most worth comparing
        self._seen: list = []

        self.list = MethodList()
        self.list.setFixedWidth(280)
        self.list.toggled.connect(self._pick)
        self._metric = QComboBox()
        self._metric.setAccessibleName("Score to compare")
        self._metric.currentIndexChanged.connect(self._draw)
        self._save = QPushButton("Save figures and tables")
        self._save.setToolTip("PDF and PNG figures, with LaTeX and CSV tables")
        self._save.clicked.connect(self._save_figures)
        self._paper = QPushButton("Start a paper with these")
        self._paper.clicked.connect(lambda: self.start_paper.emit(list(self._picked)))
        top = QHBoxLayout()
        top.addWidget(label("Compare", size=8, bold=True), 1)
        for button in (self._save, self._paper):
            top.addWidget(button, alignment=Qt.AlignmentFlag.AlignTop)

        self._verdicts = label(size=1, wrap=True)
        self._cautions = label(muted=True, wrap=True)
        self._scores = ScoreView()
        self._how = label("Each dot is one seed and the mark is their average. With three seeds or more, the line is the range the true average "
                          "probably lies in (95%). With two it only joins them.",
                          muted=True, wrap=True)
        chart = QWidget()
        self._chart_box = QVBoxLayout(chart)
        self._chart_box.setContentsMargins(0, 0, 0, 0)
        self._table_box = QVBoxLayout()
        self._changes_title = label("What differs between them", size=2, bold=True)
        self._changes_box = QVBoxLayout()
        right = QWidget()
        column = QVBoxLayout(right)
        column.setContentsMargins(24, 0, 16, 16)
        column.setSpacing(14)
        column.addWidget(self._metric, alignment=Qt.AlignmentFlag.AlignLeft)
        for widget in (self._verdicts, self._cautions, self._scores, self._how, chart):
            column.addWidget(widget)
        column.addLayout(self._table_box)
        column.addWidget(self._changes_title)
        column.addLayout(self._changes_box)
        column.addStretch()
        self._results = scrolling(right)
        self._nothing = label(wrap=True, muted=True)
        self._nothing.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._nothing.setContentsMargins(24, 4, 16, 0)

        body = QHBoxLayout()
        body.addWidget(self.list)
        body.addWidget(self._results, 1)
        body.addWidget(self._nothing, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 20, 16, 12)
        layout.setSpacing(12)
        layout.addLayout(top)
        layout.addLayout(body, 1)

    def refresh(self, runs: list[RunRecord]) -> None:
        """Called on a timer. Only does something when a run was added, removed or finished."""
        seen = [(r.id, r.status["state"]) for r in runs]
        if seen == self._seen:
            return
        self._seen, self._every = seen, [m for m in methods(runs) if m.finished]
        known = {m.key for m in self._every}
        self._picked = {k: None for k in self._picked if k in known}
        if not self._touched:
            self._picked = {m.key: None for m in worth_comparing(self._every)}
        self._show()

    def restyle(self) -> None:
        if self._every:
            self._draw()

    def _pick(self, key: str, on: bool) -> None:
        self._touched = True
        self._picked.pop(key, None)
        if on:
            self._picked[key] = None
        self._show()

    def _chosen(self) -> list[Method]:
        by_key = {m.key: m for m in self._every}
        return [by_key[k] for k in self._picked]

    def _show(self) -> None:
        self.list.show_methods(self._every, set(self._picked))
        shared = shared_metrics(self._chosen())
        chosen = self._metric.currentData()
        self._metric.blockSignals(True)
        self._metric.clear()
        for metric in shared:
            self._metric.addItem(metric_name(metric), metric)
        self._metric.setCurrentIndex(max(self._metric.findData(chosen if chosen in shared else main_metric(self._chosen())), 0))
        self._metric.blockSignals(False)
        self._results.setVisible(bool(shared))
        self._nothing.setVisible(not shared)
        self._save.setEnabled(bool(shared))
        self._paper.setEnabled(bool(self._picked))
        self._nothing.setText("Finished models appear here. Train the same data with two different settings to compare them." if not self._every else
                              "Tick the models to compare." if not self._picked else "These models don't report any score in common.")
        if shared:
            self._draw()

    def _draw(self) -> None:
        chosen, metric = self._chosen(), self._metric.currentData()
        if not metric:
            return
        found = verdicts(chosen, metric)
        self._verdicts.setText("\n".join(v.words for v in found))
        self._verdicts.setVisible(bool(found))
        warnings = cautions(chosen)
        self._cautions.setText("\n".join(warnings))
        self._cautions.setVisible(bool(warnings))
        self._scores.show_scores(chosen, metric)
        self._draw_curves(chosen, metric.replace("test_", "val_"))

        metrics = shared_metrics(chosen)[:6]
        self._fill(self._table_box, ["Model", "Parameters", "Seeds", *map(metric_name, metrics)],
                   [(m.name, f"{m.parameters:,}", str(len(m.seeds)), *(m.score(k).text for k in metrics)) for m in chosen])
        fields = {k: f for m in chosen if m.recipe in self._recipes for k, f in self._recipes[m.recipe].Settings.__dataclass_fields__.items()}
        changed = [(label_of(fields[k]) if k in fields else k.capitalize(), *map(_shown, values)) for k, values in differences(chosen)]
        self._changes_title.setVisible(bool(changed))
        self._fill(self._changes_box, ["Setting", *(m.name for m in chosen)], changed)

    def _draw_curves(self, chosen: list[Method], metric: str) -> None:
        empty(self._chart_box)
        lines = []
        for i, method in enumerate(chosen):
            epochs, points = learning_curve(method, metric)
            if points:
                band = ([p.low for p in points], [p.high for p in points]) if len(method.finished) > 1 else None
                lines.append(Line(method.name, series_colour(i, len(chosen)), epochs, [p.mean for p in points], band))
        if lines:
            chart = Chart(metric)
            chart.caption.setText("The average of the seeds after each epoch, on validation examples. The shade is the same range as above.")
            chart.show_lines(lines, epochs=max(x.xs[-1] for x in lines))
            self._chart_box.addWidget(chart)

    def _fill(self, box: QVBoxLayout, head: list[str], rows: list[tuple[str, ...]]) -> None:
        empty(box)
        if not rows:
            return
        table = simple_table(*head)
        fill(table, rows)
        table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        table.setFixedHeight(table.horizontalHeader().sizeHint().height() + sum(table.rowHeight(r) for r in range(len(rows))) + 20)
        box.addWidget(table)

    def _save_figures(self) -> None:
        chosen, folder = self._chosen(), self._workspace.root / "figures" / time.strftime("%Y%m%d-%H%M%S")
        self._save.setEnabled(False)
        self._save.setText("Saving…")

        def saved(_) -> None:
            self._saving_over()
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

        def failed(problem: str) -> None:
            self._saving_over()
            self._cautions.setText(f"The figures couldn't be saved: {problem}")
            self._cautions.show()
        in_background(lambda: save_comparison(chosen, self._recipes, Path(folder)), saved, failed)

    def _saving_over(self) -> None:
        self._save.setText("Save figures and tables")
        self._save.setEnabled(True)


def worth_comparing(every: list[Method]) -> list[Method]:
    """The newest model and the others scored on the same test, up to six."""
    return [m for m in every if m is every[0] or same_test(every[0], m)][:6]


def _shown(value) -> str:
    if isinstance(value, bool):
        return "on" if value else "off"
    return "not used" if value is None else ", ".join(value) or "none" if isinstance(value, list) else str(value)
