"""The main window: runs on the left, one page on the right."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QFile, QModelIndex, QRect, QSettings, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QColor, QDesktopServices, QFont, QGuiApplication, QKeySequence, QPainter, QPalette
from PySide6.QtWidgets import (QApplication, QGridLayout, QHBoxLayout, QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPushButton,
                               QStackedWidget, QStyle, QStyledItemDelegate, QStyleOptionViewItem, QVBoxLayout, QWidget)

from ..hints import format_metric, metric_name
from ..recipe import load_recipes
from ..workspace import ACTIVE, RunRecord, Workspace
from .compare_page import ComparePage
from .data_page import DataPage
from .new_run_page import NewRunPage
from .papers_page import PapersPage
from .run_page import RunPage
from .theme import GLYPHS, app_icon, glyph_font, icon, theme
from .widgets import label, recolour

REFRESH_MS = 700
STATE = Qt.ItemDataRole.UserRole + 1
DETAIL = Qt.ItemDataRole.UserRole + 2
STATE_COLOURS = {"running": "tip", "starting": "tip", "finished": "good", "failed": "problem"}


class RunDelegate(QStyledItemDelegate):
    """Two lines per run: its name, then its state or score."""

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        return QSize(0, 52)

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        box = QStyleOptionViewItem(option)
        self.initStyleOption(box, index)
        name, box.text = box.text, ""
        box.widget.style().drawControl(QStyle.ControlElement.CE_ItemViewItem, box, painter, box.widget)
        t, state = theme(), index.data(STATE)
        area: QRect = option.rect.adjusted(14, 7, -10, -7)
        painter.save()
        painter.setPen(QColor(getattr(t, STATE_COLOURS.get(state, "muted"))))
        painter.setFont(glyph_font(16))
        painter.drawText(QRect(area.left(), area.top(), 20, area.height()), Qt.AlignmentFlag.AlignVCenter, chr(GLYPHS[state]))
        text = area.adjusted(28, 0, 0, 0)
        for font_weight, pen, words, align in ((QFont.Weight.DemiBold, box.palette.color(QPalette.ColorRole.Text), name, Qt.AlignmentFlag.AlignTop),
                                               (QFont.Weight.Normal, QColor(t.muted), index.data(DETAIL), Qt.AlignmentFlag.AlignBottom)):
            font = QFont(option.font)
            font.setWeight(font_weight)
            painter.setFont(font)
            painter.setPen(pen)
            painter.drawText(text, align, painter.fontMetrics().elidedText(words, Qt.TextElideMode.ElideRight, text.width()))
        painter.restore()


def summary(status: dict) -> str:
    """The second line for a run in the list."""
    if status["state"] != "finished":
        return {"queued": "Waiting", "starting": "Starting", "running": "Training", "stopped": "Stopped", "failed": "Failed"}[status["state"]]
    final = status.get("final", {})
    key = next((k for k in ("test_accuracy", "test_r2", "test_solved", *final) if k in final), None)
    return f"{metric_name(key)} {format_metric(key, final[key])}" if key else "Finished"


class MainWindow(QMainWindow):
    def __init__(self, workspace: Workspace, settings: QSettings):
        super().__init__()
        self._workspace, self._settings = workspace, settings
        self._states: dict[str, str] = {}
        self.setWindowTitle("NeuralForge")
        self.setWindowIcon(app_icon())
        self.setAcceptDrops(True)
        self.setMinimumSize(980, 640)
        recipes, self.problems = load_recipes()

        self._new = QPushButton("New run")
        self._new.setShortcut(QKeySequence.StandardKey.New)
        self._new.clicked.connect(lambda: self.show_new_run())
        self._data = QPushButton("Data")
        self._data.clicked.connect(self.show_data)
        self._compare = QPushButton("Compare")
        self._compare.clicked.connect(self.show_compare)
        self._papers = QPushButton("Papers")
        self._papers.clicked.connect(self.show_papers)
        self.list = QListWidget()
        self.list.setItemDelegate(RunDelegate(self.list))
        self.list.setAccessibleName("Runs")
        self.list.setFrameShape(QListWidget.Shape.NoFrame)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.itemClicked.connect(self._open_item)
        self.list.currentItemChanged.connect(lambda item: item and self._open_item(item))

        buttons = QGridLayout()
        for i, button in enumerate((self._new, self._data, self._compare, self._papers)):
            buttons.addWidget(button, i // 2, i % 2)
        side = QWidget()
        side.setFixedWidth(270)
        column = QVBoxLayout(side)
        column.setContentsMargins(12, 20, 0, 12)
        column.setSpacing(12)
        column.addLayout(buttons)
        column.addWidget(label("Runs", muted=True))
        column.addWidget(self.list, 1)
        if self.problems:
            warning = label("Some recipes couldn't be loaded:\n" + "\n".join(self.problems), muted=True, wrap=True)
            column.addWidget(warning)

        self.compare_page = ComparePage(workspace, recipes)
        self.papers_page = PapersPage(workspace, recipes)
        self.run_page = RunPage(recipes, explain=settings.value("explain", True, type=bool))
        self.new_page = NewRunPage(workspace, recipes)
        self.data_page = DataPage(workspace)
        self.pages = QStackedWidget()
        for page in (self.run_page, self.new_page, self.data_page, self.compare_page, self.papers_page):
            self.pages.addWidget(page)
        whole = QWidget()
        layout = QHBoxLayout(whole)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(side)
        layout.addWidget(self.pages, 1)
        self.setCentralWidget(whole)

        self.run_page.stop.connect(self._act(workspace.stop))
        self.run_page.resume.connect(self._act(workspace.requeue))
        self.run_page.copy.connect(self._copy_run)
        self.run_page.open_folder.connect(lambda run: QDesktopServices.openUrl(QUrl.fromLocalFile(str(run.folder))))
        self.run_page.delete.connect(self._delete_run)
        self.new_page.created.connect(self._runs_created)
        self.new_page.add_data.connect(self._add_data_for_run)
        self.data_page.use.connect(lambda name: self.show_new_run(settings={"dataset": name}))

        self.compare_page.start_paper.connect(self._start_paper)
        self.papers_page.runs_added.connect(self.tick)

        refresh = QAction(self, shortcut=QKeySequence.StandardKey.Refresh, triggered=self.tick)
        self.addAction(refresh)
        QGuiApplication.styleHints().colorSchemeChanged.connect(self._restyle)
        self._restyle()

        self.tick()
        if self.list.count():
            self.list.setCurrentRow(0)
        elif workspace.datasets:
            self.show_new_run()
        else:
            self.show_data()
        if geometry := settings.value("geometry"):
            self.restoreGeometry(geometry)
        else:
            self.resize(1320, 860)
        self._timer = QTimer(self, interval=REFRESH_MS, timeout=self.tick)
        self._timer.start()

    # ---- pages
    def show_new_run(self, **prefill) -> None:
        self._leave_list()
        self.new_page.open(**prefill)
        self.pages.setCurrentWidget(self.new_page)

    def show_data(self) -> None:
        self._leave_list()
        self.data_page.reload()
        self.pages.setCurrentWidget(self.data_page)

    def show_compare(self) -> None:
        self._leave_list()
        self.compare_page.refresh(self._workspace.runs())
        self.pages.setCurrentWidget(self.compare_page)

    def show_papers(self) -> None:
        self._leave_list()
        self.papers_page.refresh(self._workspace.runs())
        self.papers_page.reload()
        self.pages.setCurrentWidget(self.papers_page)

    def _start_paper(self, method_keys: list[str]) -> None:
        self.show_papers()
        self.papers_page.new_paper(method_keys)

    def show_run(self, run: RunRecord) -> None:
        if not (self.run_page.run and self.run_page.run.id == run.id):
            self.run_page.show_run(run)
        self.pages.setCurrentWidget(self.run_page)

    def _leave_list(self) -> None:
        self.list.setCurrentItem(None)
        self.list.clearSelection()

    def _open_item(self, item: QListWidgetItem) -> None:
        self.show_run(item.data(Qt.ItemDataRole.UserRole))

    # ---- keeping up with the runs
    def tick(self) -> None:
        self._workspace.start_next()
        runs = self._workspace.runs()
        if [r.id for r in runs] != [self.list.item(i).data(Qt.ItemDataRole.UserRole).id for i in range(self.list.count())]:
            self._rebuild_list(runs)
        for i, run in enumerate(runs):
            status, item = run.status, self.list.item(i)
            item.setData(STATE, status["state"])
            item.setData(DETAIL, summary(status))
            item.setToolTip(run.name)
            if self._states.get(run.id) in ACTIVE and status["state"] in ("finished", "failed"):
                QApplication.alert(self)
            self._states[run.id] = status["state"]
        page = self.pages.currentWidget()
        if page is self.run_page:
            page.refresh()
        elif page in (self.compare_page, self.papers_page):
            page.refresh(runs)

    def _rebuild_list(self, runs: list[RunRecord]) -> None:
        current = self.list.currentItem()
        chosen = current.data(Qt.ItemDataRole.UserRole).id if current else None
        self.list.blockSignals(True)
        self.list.clear()
        for run in runs:
            item = QListWidgetItem(run.name, self.list)
            item.setData(Qt.ItemDataRole.UserRole, run)
            item.setData(STATE, "queued")
            item.setData(DETAIL, "")
            if run.id == chosen:
                self.list.setCurrentItem(item)
        self.list.blockSignals(False)

    # ---- actions
    def _act(self, action):
        def run_it(run: RunRecord) -> None:
            try:
                action(run)
            except (OSError, ValueError) as e:
                QMessageBox.warning(self, "NeuralForge", str(e))
            self.tick()
        return run_it

    def _copy_run(self, run: RunRecord, changes: dict) -> None:
        self.show_new_run(recipe=run.info["recipe"], settings=run.info["settings"], changes=changes, parent=run.id,
                          name=f"{run.name}, {'fixed' if changes else 'copy'}")

    def _runs_created(self, runs: list[RunRecord]) -> None:
        self.tick()
        ids = [self.list.item(i).data(Qt.ItemDataRole.UserRole).id for i in range(self.list.count())]
        self.list.setCurrentRow(ids.index(runs[0].id))

    def _delete_run(self, run: RunRecord) -> None:
        answer = QMessageBox.question(self, "Move to the Recycle Bin?", f"Move {run.name!r}, with its charts and trained model, to the "
                                      "Recycle Bin?", QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        if answer != QMessageBox.StandardButton.Yes:
            return
        if not QFile.moveToTrash(str(run.folder)):
            QMessageBox.warning(self, "NeuralForge", "Windows couldn't move the folder. A file in it may be open in another program.")
            return
        self.run_page.run = None
        self.tick()
        if self.list.count():
            self.list.setCurrentRow(0)
        else:
            self.show_new_run()

    def _add_data_for_run(self) -> None:
        self.show_data()
        self.data_page.choose_file()

    # ---- window
    def _restyle(self) -> None:
        self._new.setIcon(icon("add"))
        self._data.setIcon(icon("data"))
        self._compare.setIcon(icon("compare"))
        self._papers.setIcon(icon("paper"))
        recolour(self)
        for page in (self.run_page, self.compare_page, self.papers_page):
            page.restyle()

    def dragEnterEvent(self, event) -> None:
        if any(u.isLocalFile() for u in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        self.show_data()
        for url in event.mimeData().urls():
            self.data_page.add(Path(url.toLocalFile()))

    def closeEvent(self, event) -> None:
        self.papers_page.save()
        self.papers_page.writing.stop_ai()
        self._settings.setValue("geometry", self.saveGeometry())
        self._settings.setValue("explain", self.run_page.explaining)
        super().closeEvent(event)
