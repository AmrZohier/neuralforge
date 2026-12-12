"""The main window: where to go on the left, with what is training now under it, and one page on the right."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QFile, QSettings, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QDesktopServices, QGuiApplication, QKeySequence
from PySide6.QtWidgets import QApplication, QHBoxLayout, QMainWindow, QMessageBox, QStackedWidget, QVBoxLayout, QWidget

from ..architectures import Architecture
from ..coach import Moment
from ..compare import methods
from ..history import History
from ..recipe import load_recipes
from ..workspace import ACTIVE, RunRecord, Workspace
from .coach_panel import Coach
from .compare_page import ComparePage
from .data_page import DataPage
from .model_editor import ModelEditor
from .models_page import ModelsPage
from .new_run_page import NewRunPage
from .papers_page import PapersPage
from .progress import SmoothBar
from .run_page import RunPage
from .runs_page import RunsPage
from .style import apply_style
from .theme import app_icon, theme
from .widgets import button, label, panel, recolour, show_icon

REFRESH_MS = 700
NEWS = ("surprise", "problem", "warning")  # worth flashing the taskbar for


class NowTraining(QWidget):
    """What is training, how far it is and the last thing the coach noticed, in view on every page. The result of the last
    training stays until the user has looked at it."""

    open = Signal(object)

    def __init__(self, coach: Coach):
        super().__init__()
        self._coach = coach
        self._run: RunRecord | None = None
        self._history: History | None = None
        self._told: set[str] = set()
        self._before = ""  # how the training before this one ended
        box, column = panel(spacing=6, margin=12)
        self._name = label(bold=True, wrap=True)
        self._bar = SmoothBar()
        self._said = label(size=-0.5, muted=True, wrap=True)
        self._said.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._said.setMinimumHeight(2 * self._said.fontMetrics().lineSpacing())  # so the card doesn't jump when the words change
        self._waiting = label(size=-0.5, muted=True)
        for widget in (self._name, self._bar, self._said, self._waiting):
            column.addWidget(widget)
        self._look = button("Watch", lambda: self.open.emit(self._run))
        column.addWidget(self._look)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(box)

    def refresh(self, runs: list[RunRecord]) -> None:
        run = next((r for r in runs if r.status["state"] in ACTIVE), None)
        live = run is not None
        if not run and self._run:
            run = next((r for r in runs if r.id == self._run.id), None)
        self.setVisible(run is not None)
        if not run:
            self._run = None
            return
        if not self._run or self._run.id != run.id:
            ended = self._notice(runs) if self._run else []
            self._before = f"{self._run.name}: {ended[0].title}" if ended else ""
            self._run, self._history, self._told = run, History(run.folder), set()
        found = self._notice(runs)
        self._coach.explain(run, self._history, found, gpu_busy=live)
        self._name.setText(run.name if live else f"{run.name} is {run.status['state']}")
        self._look.setText("Watch" if live else "See why")
        self._said.setText(found[0].title if found else self._before or "Just started")
        stage = self._history.stages[-1] if self._history.stages else None
        self._bar.setVisible(live)
        self._bar.show_progress(stage.progress / stage.epochs if stage else None)
        waiting = sum(r.status["state"] == "queued" for r in runs)
        self._waiting.setText(f"{waiting} more waiting")
        self._waiting.setVisible(bool(waiting))

    def seen(self, run: RunRecord) -> None:
        """The user opened a run. If it had ended, the card has done its job."""
        if self._run and self._run.id == run.id and run.status["state"] not in ACTIVE:
            self._run = None
            self.hide()

    def _notice(self, runs: list[RunRecord]) -> list[Moment]:
        """What the coach sees in the run on the card. Flashes the taskbar when there is news in it."""
        self._history.refresh()
        found = self._coach.moments(self._run, self._history, runs)
        news = {m.id for m in found if m.level in NEWS}
        if news - self._told:
            self._told |= news
            QApplication.alert(self.window())
        return found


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
        self._recipes = recipes  # every page has this same dictionary

        self._new = button("New training", lambda: self.show_new_run(), kind="primary")
        self._new.setShortcut(QKeySequence.StandardKey.New)
        self._places = {"runs": button("Trainings", self.show_runs, kind="nav"), "paper": button("Papers", self.show_papers, kind="nav"),
                        "compare": button("Compare", self.show_compare, kind="nav"), "models": button("Models", lambda: self.show_models(), kind="nav"),
                        "data": button("Data", self.show_data, kind="nav")}
        self.coach = Coach(recipes)
        self._now = NowTraining(self.coach)
        side = QWidget()
        side.setObjectName("side")
        side.setFixedWidth(224)
        column = QVBoxLayout(side)
        column.setContentsMargins(12, 24, 12, 12)
        column.setSpacing(4)
        column.addWidget(self._new)
        column.addSpacing(12)
        for place in self._places.values():
            place.setCheckable(True)
            column.addWidget(place)
        column.addStretch()
        if self.problems:
            column.addWidget(label("Some recipes couldn't be loaded:\n" + "\n".join(self.problems), muted=True, wrap=True))
        column.addWidget(self._now)

        self.runs_page = RunsPage(recipes)
        self.compare_page = ComparePage(workspace, recipes)
        self.papers_page = PapersPage(workspace, recipes)
        self.run_page = RunPage(recipes, self.coach, explain=settings.value("captions", False, type=bool))
        self.new_page = NewRunPage(workspace, recipes)
        self.data_page = DataPage(workspace)
        self.models_page = ModelsPage(workspace)
        self.editor = ModelEditor(workspace)
        self.pages = QStackedWidget()
        for page in (self.runs_page, self.run_page, self.new_page, self.data_page, self.compare_page, self.papers_page, self.models_page, self.editor):
            self.pages.addWidget(page)
        whole = QWidget()
        layout = QHBoxLayout(whole)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(side)
        layout.addWidget(self.pages, 1)
        self.setCentralWidget(whole)

        self._now.open.connect(self.show_run)
        self.runs_page.open_run.connect(self.show_run)
        self.runs_page.new_run.connect(lambda: self.show_new_run())
        self.run_page.back.connect(self.show_runs)
        self.run_page.show_other.connect(self.show_run)
        self.papers_page.open_run.connect(self.show_run)
        self.papers_page.add_data.connect(self._add_data_for_run)
        self.run_page.stop.connect(self._act(workspace.stop))
        self.run_page.resume.connect(self._act(workspace.requeue))
        self.run_page.copy.connect(self._copy_run)
        self.run_page.open_folder.connect(lambda run: QDesktopServices.openUrl(QUrl.fromLocalFile(str(run.folder))))
        self.run_page.delete.connect(self._delete_run)
        self.new_page.created.connect(self._runs_created)
        self.new_page.add_data.connect(self._add_data_for_run)
        self.data_page.use.connect(lambda name, recipe: self.show_new_run(recipe=recipe, settings={"dataset": name}))
        self.models_page.add.connect(lambda: self._edit_model())
        self.models_page.edit.connect(lambda model: self._edit_model(model=model))
        self.models_page.train.connect(lambda kind, model: self.show_new_run(recipe=kind, settings={"model": model}))
        self.models_page.changed.connect(self._reload_models)
        self.editor.saved.connect(self._model_saved)
        self.editor.cancelled.connect(lambda: self._after_editor(None))
        self.new_page.add_model.connect(self._add_model_for_run)
        self.papers_page.add_model.connect(self._add_model_for_paper)

        self.compare_page.start_paper.connect(self._start_paper)
        self.papers_page.runs_added.connect(self.tick)

        refresh = QAction(self, shortcut=QKeySequence.StandardKey.Refresh, triggered=self.tick)
        self.addAction(refresh)
        QGuiApplication.styleHints().colorSchemeChanged.connect(self._restyle)
        self._restyle()

        self.tick()
        if workspace.runs() or workspace.datasets:
            self.show_runs()
        else:
            self.show_data()
        if geometry := settings.value("geometry"):
            self.restoreGeometry(geometry)
        else:
            self.resize(1320, 860)
        self._timer = QTimer(self, interval=REFRESH_MS, timeout=self.tick)
        self._timer.start()

    # ---- pages
    def _go(self, page: QWidget, place: str = "") -> None:
        for name, widget in self._places.items():
            widget.setChecked(name == place)
        self.pages.setCurrentWidget(page)

    def show_new_run(self, **prefill) -> None:
        self.new_page.open(**prefill)
        self._go(self.new_page)

    def show_runs(self) -> None:
        self.runs_page.refresh(self._workspace.runs())
        self._go(self.runs_page, "runs")

    def show_data(self) -> None:
        self.data_page.reload()
        self._go(self.data_page, "data")

    def show_models(self, select: str = "") -> None:
        self.models_page.reload(select)
        self._go(self.models_page, "models")

    def show_compare(self) -> None:
        self.compare_page.refresh(self._workspace.runs())
        self._go(self.compare_page, "compare")

    def show_papers(self) -> None:
        self.papers_page.refresh(self._workspace.runs())
        self.papers_page.reload()
        self._go(self.papers_page, "paper")

    def _start_paper(self, method_keys: list[str]) -> None:
        self.show_papers()
        self.papers_page.new_paper(method_keys)

    def show_run(self, run: RunRecord) -> None:
        if not (self.run_page.run and self.run_page.run.id == run.id):
            self.run_page.show_run(run, self._workspace.runs())
        self._now.seen(run)
        self._go(self.run_page, "runs")

    # ---- keeping up with the runs
    def tick(self) -> None:
        self._workspace.start_next()
        runs = self._workspace.runs()
        states = {r.id: r.status["state"] for r in runs}
        if any(self._states.get(i) in ACTIVE and state in ("finished", "failed") for i, state in states.items()):
            QApplication.alert(self)
        self._states = states
        self._now.refresh(runs)
        page = self.pages.currentWidget()
        if page in (self.runs_page, self.run_page, self.compare_page, self.papers_page):
            page.refresh(runs)
        if page is self.run_page and page.run:
            self._now.seen(page.run)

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
        self.show_run(runs[0])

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
        self.show_runs()

    def _add_data_for_run(self, kind: str) -> None:
        self.show_data()
        (self.data_page.choose_folder if kind == "images" else self.data_page.choose_file)()

    def _edit_model(self, kind: str = "table", model: Architecture | None = None, after: Callable[[Architecture | None], None] | None = None) -> None:
        """`after` goes back to where the user was, with the new model, or None when they cancelled."""
        self._after_editor = after or (lambda saved: self.show_models(saved.id if saved else ""))
        self.editor.open(kind, model)
        self._go(self.editor, "models")

    def _reload_models(self) -> None:
        self._recipes.update(load_recipes()[0])

    def _model_saved(self, model: Architecture) -> None:
        self._reload_models()
        self._after_editor(model)

    def _add_model_for_run(self, kind: str) -> None:
        def back(model: Architecture | None) -> None:
            if model and kind in model.reads:
                self.new_page.choose_model(model.id)
            self._go(self.new_page)
        self._edit_model(kind, after=back)

    def _add_model_for_paper(self, kind: str) -> None:
        def back(model: Architecture | None) -> None:
            self._go(self.papers_page, "paper")
            self.papers_page.choosing.refresh(methods(self._workspace.runs()))
        self._edit_model(kind, after=back)

    # ---- window
    def _restyle(self) -> None:
        apply_style(QApplication.instance())
        show_icon(self._new, "add", theme().on_accent)
        for name, place in self._places.items():
            show_icon(place, name)
        recolour(self)
        for page in (self.run_page, self.compare_page, self.papers_page, self.models_page, self.editor):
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
        self._settings.setValue("captions", self.run_page.explaining)
        super().closeEvent(event)
