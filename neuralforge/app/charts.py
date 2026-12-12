"""One line chart over epochs, with a legend, a plain-language caption and a readout under the mouse."""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass

import pyqtgraph as pg
from PySide6.QtCore import QEasingCurve, QPointF, Qt, QVariantAnimation
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from ..hints import METRIC_HELP, format_metric, metric_name
from ..history import StageHistory
from .theme import motion_allowed, theme
from .widgets import label

pg.setConfigOptions(antialias=True)
ZOOM_MS = 350


@dataclass
class Line:
    name: str
    colour: str
    xs: list[float]
    ys: list[float]
    band: tuple[list[float], list[float]] | None = None  # shaded between a low and a high value at each point
    faint: bool = False  # a noisy background trace, left out of the legend and the readout


class Chart(QWidget):
    def __init__(self, metric: str, height: int = 200):
        super().__init__()
        self.metric = metric
        self._lines: list[Line] = []
        self._reference: float | None = None
        self._reference_fits = False
        self._kept: tuple[float, float] | None = None
        self._looks: list = []
        self._range: tuple[float, float] | None = None
        self._zoom = QVariantAnimation(self, duration=ZOOM_MS, easingCurve=QEasingCurve.Type.OutCubic)
        self._zoom.valueChanged.connect(lambda at: self._plot.setYRange(at.x(), at.y(), padding=0.08))
        self._legend = label(wrap=True)
        self._legend.setTextFormat(Qt.TextFormat.RichText)

        top = QHBoxLayout()
        top.addWidget(label(metric_name(metric), size=1, bold=True), alignment=Qt.AlignmentFlag.AlignTop)
        top.addSpacing(12)
        top.addWidget(self._legend, 1)

        self.caption = label(METRIC_HELP.get(metric.removeprefix("val_"), ""), muted=True, wrap=True)

        self._plot = pg.PlotWidget(enableMenu=False)
        self._plot.setFixedHeight(height)
        self._plot.setAccessibleName(f"{metric_name(metric)} chart")
        self._plot.setMouseEnabled(x=False, y=False)
        self._plot.hideButtons()
        self._plot.scene().sigMouseMoved.connect(self._hover)
        self._plot.setLabel("bottom", "Epoch")
        self._plot.getAxis("left").setWidth(56)
        self._crosshair = pg.InfiniteLine(angle=90)
        self._crosshair.hide()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addLayout(top)
        layout.addWidget(self.caption)
        layout.addWidget(self._plot)

    def explain(self, on: bool) -> None:
        self.caption.setVisible(on and bool(self.caption.text()))

    def show_lines(self, lines: list[Line], *, reference: float | None = None, kept: tuple[float, float] | None = None,
                   epochs: float = 1) -> None:
        """reference is the score of a trivial guess; kept is the point of the version that was saved. The same lines with
        new points move on screen; nothing is taken away and drawn again."""
        t = theme()
        self._lines, self._kept = [x for x in lines if not x.faint and x.xs], kept
        self._has_faint = any(x.faint for x in lines)
        looks = [(x.name, x.colour, x.faint, x.band is not None) for x in lines] + [t]
        if looks != self._looks:
            self._build(lines)
            self._looks = looks
        self._plot.setXRange(0, max(epochs, 1), padding=0.01)
        for x, (curve, edges) in zip(lines, self._curves):
            curve.setData(x.xs, x.ys, symbol="o" if len(x.xs) == 1 else None)  # one point is a dot, because a line needs two
            for edge, ys in zip(edges, x.band or ()):
                edge.setData(x.xs, ys)
        self._reference = reference
        self._guess.setVisible(reference is not None)
        if reference is not None:
            self._guess.setPos(reference)
        self._dot.setData(*([[v] for v in kept] if kept else ([], [])))
        self._fit(lines)
        self._fill_legend()

    def _build(self, lines: list[Line]) -> None:
        t = theme()
        self._plot.clear()
        self._plot.setBackground(t.surface)
        for side in ("left", "bottom"):
            axis = self._plot.getAxis(side)
            axis.setPen(t.grid)
            axis.setTextPen(t.muted)
        self._plot.showGrid(y=True, alpha=0.15)
        self._curves = []
        for x in lines:
            shade, pale, edges = pg.mkColor(x.colour), pg.mkColor(x.colour), []
            shade.setAlpha(70 if x.faint else 255)
            pale.setAlpha(45)
            if x.band:
                edges = [pg.PlotCurveItem(), pg.PlotCurveItem()]
                self._plot.addItem(pg.FillBetweenItem(*edges, brush=pale))
            curve = self._plot.plot([], [], pen=pg.mkPen(shade, width=1 if x.faint else 2), symbolSize=8, symbolBrush=shade, symbolPen=None)
            self._curves.append((curve, edges))
        self._guess = pg.InfiniteLine(0, angle=0, pen=pg.mkPen(t.muted, width=1, style=Qt.PenStyle.DashLine))
        self._dot = self._plot.plot([], [], pen=None, symbol="o", symbolSize=10, symbolBrush=t.validation, symbolPen=pg.mkPen(t.surface, width=2))
        self._crosshair.setPen(pg.mkPen(t.muted, width=1))
        for item in (self._guess, self._crosshair):
            self._plot.addItem(item, ignoreBounds=True)
        self._range = None

    def _fit(self, lines: list[Line]) -> None:
        """Fit the view to the averaged lines. An early spike in the raw loss, or a guess that is far worse than the model,
        would flatten them, so those may fall outside."""
        main = [y for x in self._lines for ys in (x.ys, *(x.band or ())) for y in ys] or [y for x in lines for y in x.ys]
        if not main:
            return
        low, high = min(main), max(main)
        if self._reference is not None and max(high, self._reference) - min(low, self._reference) < 3 * (high - low):
            low, high = min(low, self._reference), max(high, self._reference)
        if high - low < 1e-6 * abs(high):
            low, high = low - 0.05 * abs(low), high + 0.05 * abs(high)
        self._reference_fits = self._reference is not None and low <= self._reference <= high
        self._zoom_to(low, high)

    def _zoom_to(self, low: float, high: float) -> None:
        """Glide to a new range rather than jump."""
        if self._range == (low, high):
            return
        before, self._range = self._range, (low, high)
        self._zoom.stop()
        if not before or not self.isVisible() or not motion_allowed():
            self._plot.setYRange(low, high, padding=0.08)
            return
        self._zoom.setStartValue(QPointF(*before))
        self._zoom.setEndValue(QPointF(low, high))
        self._zoom.start()

    def _fill_legend(self, at: int | None = None) -> None:
        """Names the lines. With `at`, also gives their values at that epoch."""
        entries = []
        for x in self._lines:
            value = f" <b>{format_metric(self.metric, x.ys[at])}</b>" if at is not None and at < len(x.ys) else ""
            entries.append(f'<span style="color:{x.colour}">●</span>&nbsp;{x.name}{value}')
        if at is not None:
            entries.append(f"at epoch {self._lines[0].xs[at]:.3g}")
        else:
            if self._kept:
                entries.append(f"dot:&nbsp;version&nbsp;kept, epoch&nbsp;{self._kept[0]:g}")
            if self._reference is not None:
                entries.append(f"{'dashed' if self._reference_fits else 'off the chart'}:&nbsp;trivial&nbsp;guess, "
                               f"{format_metric(self.metric, self._reference)}")
            if self._has_faint:
                entries.append("faint:&nbsp;training,&nbsp;every&nbsp;few&nbsp;batches")
        self._legend.setText(" &nbsp; ".join(entries))

    def _hover(self, position) -> None:
        box = self._plot.getViewBox()
        if not self._lines or not box.sceneBoundingRect().contains(position):
            self.leaveEvent(None)
            return
        xs, wanted = self._lines[0].xs, box.mapSceneToView(position).x()
        i = min(bisect_left(xs, wanted), len(xs) - 1)
        if i and wanted - xs[i - 1] < xs[i] - wanted:
            i -= 1
        self._crosshair.setPos(xs[i])
        self._crosshair.show()
        self._fill_legend(i)

    def leaveEvent(self, event) -> None:
        if self._crosshair.isVisible():
            self._crosshair.hide()
            self._fill_legend()


def draw_stage(chart: Chart, stage: StageHistory) -> None:
    """Fill a chart with whatever the stage has measured for its metric."""
    t, metric = theme(), chart.metric
    epochs = [e["epoch"] for e in stage.finished]
    if metric in ("learning_rate", "gradient_norm"):
        chart.show_lines([Line("training", t.training, [s["at"] for s in stage.steps], [s[metric] for s in stage.steps])],
                         epochs=stage.progress if stage.over else stage.epochs)
        return
    name = metric.removeprefix("val_")
    lines = [Line("validation", t.validation, epochs, stage.series("val", metric))]
    training = stage.series("train", name)
    if training:
        lines.append(Line("training", t.training, epochs, training))
    if name == "loss":
        lines.insert(0, Line("every few batches", t.training, [s["at"] for s in stage.steps], [s["loss"] for s in stage.steps], faint=True))
    best = stage.best
    chart.show_lines(lines, reference=stage.reference.get(metric),
                     kept=(best["epoch"], best["val"][metric]) if best and metric in best["val"] else None,
                     epochs=len(epochs) if stage.over else stage.epochs)
