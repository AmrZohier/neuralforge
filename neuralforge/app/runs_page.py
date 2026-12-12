"""Every training, with the seeds of one model on one line."""
from __future__ import annotations

from PySide6.QtCore import QModelIndex, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import QHBoxLayout, QListWidget, QListWidgetItem, QStyle, QStyledItemDelegate, QStyleOptionViewItem, QVBoxLayout, QWidget

from ..compare import Method, main_metric, methods
from ..hints import metric_name
from ..recipe import Recipe
from ..workspace import RunRecord
from .theme import GLYPHS, glyph_font, theme
from .widgets import button, label

METHOD = Qt.ItemDataRole.UserRole
STATE = METHOD + 1
DETAIL = METHOD + 2
RESULT = METHOD + 3
STATE_COLOURS = {"running": "tip", "starting": "tip", "finished": "good", "failed": "problem"}
ORDER = ("running", "starting", "queued", "failed", "stopped", "finished")  # what a group of seeds is shown as


class RunDelegate(QStyledItemDelegate):
    """The model's name with where it ran under it, and its score at the end of the line."""

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        return QSize(0, 62)

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        t, state = theme(), index.data(STATE)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        flags = QStyle.StateFlag
        if option.state & (flags.State_MouseOver | flags.State_HasFocus):
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(t.hover))
            painter.drawRoundedRect(QRectF(option.rect).adjusted(0, 2, -4, -2), 8, 8)
        area: QRect = option.rect.adjusted(14, 10, -20, -10)
        painter.setPen(QColor(getattr(t, STATE_COLOURS.get(state, "muted"))))
        painter.setFont(glyph_font(17))
        painter.drawText(QRect(area.left(), area.top(), 20, area.height()), Qt.AlignmentFlag.AlignVCenter, chr(GLYPHS[state]))
        right = max(160, area.width() // 3)
        text = area.adjusted(34, 0, -right - 16, 0)
        result = QRect(area.right() - right, area.top(), right, area.height())
        bold = QFont(option.font)
        bold.setWeight(QFont.Weight.DemiBold)
        top, bottom, end = Qt.AlignmentFlag.AlignTop, Qt.AlignmentFlag.AlignBottom, Qt.AlignmentFlag.AlignRight
        score, below = index.data(RESULT)
        for font, pen, words, box, align in ((bold, t.ink, index.data(Qt.ItemDataRole.DisplayRole), text, top), (option.font, t.muted, index.data(DETAIL), text, bottom),
                                             (bold, t.ink, score, result, end | top), (option.font, t.muted, below, result, end | bottom)):
            painter.setFont(font)
            painter.setPen(QColor(pen))
            painter.drawText(box, align, painter.fontMetrics().elidedText(words, Qt.TextElideMode.ElideRight, box.width()))
        painter.restore()


def state_of(method: Method) -> str:
    """The most pressing state among a model's seeds."""
    states = {r.status["state"] for r in method.runs}
    return next(s for s in ORDER if s in states)


def to_open(method: Method) -> RunRecord:
    """The seed someone clicking the model most likely wants to see."""
    state = state_of(method)
    return next(r for r in method.runs if r.status["state"] == state)


def _result(method: Method, state: str) -> tuple[str, str]:
    metric = main_metric([method])
    score = (method.score(metric).text, metric_name(metric)) if metric else ("", "")
    words = {"running": "Training", "starting": "Starting", "queued": "Waiting", "failed": "Failed", "stopped": "Stopped"}.get(state, "Finished")
    if len(method.runs) > 1 and state != "finished":
        words += f", {len(method.seeds)} of {len(method.runs)} done"
    return score if state == "finished" and metric else (score[0] or words, words if score[0] else "")


class RunsPage(QWidget):
    open_run = Signal(object)
    new_run = Signal()

    def __init__(self, recipes: dict[str, type[Recipe]]):
        super().__init__()
        self._recipes = recipes
        self.list = QListWidget()
        self.list.setItemDelegate(RunDelegate(self.list))
        self.list.setMouseTracking(True)
        self.list.setAccessibleName("Trainings")
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.list.itemClicked.connect(self._open)
        self.list.itemActivated.connect(self._open)
        self._nothing = QWidget()
        column = QVBoxLayout(self._nothing)
        column.setContentsMargins(0, 8, 0, 0)
        column.setSpacing(12)
        column.addWidget(label("Nothing has been trained yet. Start one, and the coach explains what happens while it learns.", muted=True, wrap=True))
        column.addWidget(button("New training", self.new_run.emit, kind="primary"), alignment=Qt.AlignmentFlag.AlignLeft)
        column.addStretch()
        head = QHBoxLayout()
        head.addWidget(label("Trainings", size=9, bold=True), 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(32, 24, 20, 12)
        layout.setSpacing(16)
        layout.addLayout(head)
        layout.addWidget(self._nothing, 1)
        layout.addWidget(self.list, 1)

    def refresh(self, runs: list[RunRecord]) -> None:
        """Called on a timer."""
        every = methods(runs)
        self._nothing.setVisible(not every)
        self.list.setVisible(bool(every))
        if [m.key for m in every] != [self.list.item(i).data(METHOD).key for i in range(self.list.count())]:
            self.list.clear()
            for m in every:
                item = QListWidgetItem(m.name, self.list)
                item.setData(METHOD, m)
        for i, m in enumerate(every):
            item, state = self.list.item(i), state_of(m)
            item.setData(METHOD, m)
            item.setData(STATE, state)
            item.setData(DETAIL, self._about(m))
            item.setData(RESULT, _result(m, state))

    def _about(self, m: Method) -> str:
        recipe = self._recipes.get(m.recipe)
        where = m.settings.get("dataset") or " ".join(filter(None, (m.settings.get("puzzle"), m.settings.get("difficulty"))))
        seeds = f"{len(m.runs)} seeds" if len(m.runs) > 1 else ""
        return "  ·  ".join(filter(None, (recipe.title if recipe else m.recipe, where, seeds)))

    def _open(self, item: QListWidgetItem) -> None:
        self.open_run.emit(to_open(item.data(METHOD)))
