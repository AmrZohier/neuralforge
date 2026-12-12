"""Papers in progress: where you were, what is left, and the writing itself."""
from __future__ import annotations

from PySide6.QtCore import QDate, QFile, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QIcon
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDateEdit, QHBoxLayout, QInputDialog, QLineEdit, QListWidget, QListWidgetItem, QMenu,
                               QMessageBox, QPlainTextEdit, QStackedWidget, QTabWidget, QToolButton, QVBoxLayout, QWidget)

from .. import draft
from ..compare import Method, methods
from ..papers import Paper, Plan, Step, create_paper, papers, recap, start, version_of
from ..project import export_code
from ..recipe import Recipe
from ..workspace import ACTIVE, RunRecord, Workspace
from .background import in_background
from .models_view import ModelsView
from .plan_tab import PlanTab
from .theme import icon
from .widgets import button, label
from .write_tab import SAVE_AFTER_MS, WriteTab

MAKING = "Drawing the figures…"
PICTURES = "Double-click a figure to open its PDF."


class PapersPage(QWidget):
    runs_added = Signal()
    open_run = Signal(object)
    add_data = Signal(str)
    add_model = Signal(str)

    def __init__(self, workspace: Workspace, recipes: dict[str, type[Recipe]]):
        super().__init__()
        self._workspace, self._recipes = workspace, recipes
        self._paper: Paper | None = None
        self._every: list[Method] = []
        self._seen: list = []

        self._picker = QComboBox()
        self._picker.setAccessibleName("Paper")
        self._picker.setMinimumWidth(320)
        self._picker.currentIndexChanged.connect(lambda i: self._open(self._picker.itemData(i)))
        self._new = button("New paper", lambda: self.new_paper([]))
        self._more = QToolButton()
        self._more.setToolTip("More")
        self._more.setAccessibleName("More")
        self._more.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self)
        menu.addAction("Open the paper's folder", self._open_the_folder)
        menu.addAction("Move to the Recycle Bin", self._delete_paper)
        self._more.setMenu(menu)
        header = QHBoxLayout()
        header.addWidget(label("Papers", size=9, bold=True))
        header.addSpacing(16)
        header.addWidget(self._picker)
        header.addStretch()
        header.addWidget(self._new)
        header.addWidget(self._more)

        self._empty = QWidget()
        column = QVBoxLayout(self._empty)
        column.setContentsMargins(0, 8, 0, 0)
        column.setSpacing(12)
        column.addWidget(label("A paper keeps its question, models, trainings, figures and text together. Choose what to compare before you train "
                               "anything; it then trains the models and tells you what is left.", muted=True, wrap=True))
        column.addWidget(button("Start a paper", lambda: self.new_paper([]), kind="primary"), alignment=Qt.AlignmentFlag.AlignLeft)
        self._question = QLineEdit()
        self._question.setPlaceholderText("What question does this paper answer?")
        self._question.setAccessibleName("The question")
        self._question.editingFinished.connect(self._save_question)
        self._recap = label(muted=True, wrap=True)

        self.plan = PlanTab(recipes)
        self.plan.do.connect(self.do)
        self.plan.skip.connect(self.skip)
        self.plan.tick_own.connect(self.tick_own)
        self.plan.remove_own.connect(self.remove_own)
        self.plan.add_own.connect(self._add_own)
        self.plan.train.connect(self._train)
        self.plan.choose_models.connect(self._choose_models)
        self.plan.make_main.connect(self._choose_main)
        self.plan.remove_model.connect(self._remove_model)
        self.plan.open_run.connect(self.open_run)
        self.plan.seeds_changed.connect(self._save_seeds)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.writing = WriteTab(recipes)
        self.writing.saved.connect(self._show_plan)
        self._figures_tab = self._build_figures()
        for tab, name in ((self.plan, "Overview"), (self.writing, "Write"), (self._figures_tab, "Figures"), (self._build_notes(), "Notes")):
            self.tabs.addTab(tab, name)
        self._body = QWidget()
        body = QVBoxLayout(self._body)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(10)
        for widget in (self._question, self._recap):
            body.addWidget(widget)
        body.addWidget(self.tabs, 1)

        main = QWidget()
        layout = QVBoxLayout(main)
        layout.setContentsMargins(32, 24, 20, 12)
        layout.setSpacing(14)
        layout.addLayout(header)
        layout.addWidget(self._empty)
        layout.addWidget(self._body, 1)
        layout.addStretch()
        self.choosing = ModelsView(workspace, recipes)
        self.choosing.changed.connect(self._show_everything)
        self.choosing.finished.connect(lambda: self._views.setCurrentIndex(0))
        self.choosing.add_data.connect(self.add_data)
        self.choosing.add_model.connect(self.add_model)
        self._views = QStackedWidget()
        self._views.addWidget(main)
        self._views.addWidget(self.choosing)
        whole = QVBoxLayout(self)
        whole.setContentsMargins(0, 0, 0, 0)
        whole.addWidget(self._views)
        self._saver = QTimer(self, singleShot=True, interval=SAVE_AFTER_MS, timeout=self._save_notes)

    # ---- building
    def _build_figures(self) -> QWidget:
        self._make = button("Make the figures and tables", lambda: self._make_files(draft.make_figures, PICTURES))
        self._export = button("Export the paper", lambda: self._make_files(draft.export, "Saved paper.tex and paper.md in {folder}"),
                              tip="Saves paper.tex for LaTeX or Overleaf, and paper.md, next to the figures")
        self._export_code = button("Export the code", lambda: self._make_files(export_code, "Saved the code in {folder}", "Saving the code…"),
                                   tip="Saves a project with the models, their settings and their results, that runs without this app")
        row = QHBoxLayout()
        for widget in (self._make, self._export, self._export_code, button("Open the folder", self._open_the_folder, kind="quiet")):
            row.addWidget(widget)
        row.addStretch()
        self._figures_say = label(muted=True, wrap=True)
        self.figures = QListWidget()
        self.figures.setViewMode(QListWidget.ViewMode.IconMode)
        self.figures.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.figures.setMovement(QListWidget.Movement.Static)
        self.figures.setIconSize(QSize(240, 180))
        self.figures.setGridSize(QSize(264, 232))
        self.figures.setWordWrap(True)
        self.figures.setAccessibleName("Figures")
        self.figures.itemActivated.connect(lambda item: QDesktopServices.openUrl(QUrl.fromLocalFile(item.data(Qt.ItemDataRole.UserRole))))
        tab = QWidget()
        column = QVBoxLayout(tab)
        column.setContentsMargins(0, 12, 16, 0)
        column.addLayout(row)
        column.addWidget(self._figures_say)
        column.addWidget(self.figures, 1)
        return tab

    def _build_notes(self) -> QWidget:
        self._has_deadline = QCheckBox("Deadline")
        self._has_deadline.toggled.connect(self._save_deadline)
        self._deadline = QDateEdit(calendarPopup=True)
        self._deadline.setAccessibleName("Deadline")
        self._deadline.dateChanged.connect(self._save_deadline)
        row = QHBoxLayout()
        row.addWidget(self._has_deadline)
        row.addWidget(self._deadline)
        row.addStretch()
        self.notes = QPlainTextEdit()
        self.notes.setAccessibleName("Notes")
        self.notes.setPlaceholderText("Ideas, papers to cite, how the method works, what surprised you. The AI reads these when it drafts a section.")
        self.notes.textChanged.connect(lambda: self._saver.start())
        tab = QWidget()
        column = QVBoxLayout(tab)
        column.setContentsMargins(0, 12, 16, 0)
        column.addLayout(row)
        column.addWidget(self.notes, 1)
        return tab

    # ---- choosing a paper
    def reload(self) -> None:
        """The page was opened: go to the paper worked on last."""
        found = papers(self._workspace)
        self._picker.blockSignals(True)
        self._picker.clear()
        for paper in found:
            self._picker.addItem(paper.name, paper)
        self._picker.blockSignals(False)
        self._open(found[0] if found else None)

    def new_paper(self, method_keys: list[str]) -> None:
        name, given = QInputDialog.getText(self, "New paper", "Working title")
        if not given or not name.strip():
            return
        self.save()
        paper = create_paper(self._workspace, name.strip())
        for key in method_keys:
            paper.choose(key, True)
        self.reload()

    def _open(self, paper: Paper | None) -> None:
        self.save()
        self._paper = paper
        self.writing.open(paper)
        self._views.setCurrentIndex(0)
        for widget in (self._picker, self._more, self._new, self._body):
            widget.setVisible(paper is not None)
        self._empty.setVisible(paper is None)
        if not paper:
            return
        self._question.setText(paper.get("question"))
        quiet = (self.notes, self._has_deadline, self._deadline)
        for widget in quiet:
            widget.blockSignals(True)
        self.notes.setPlainText(paper.get("notes"))
        self._has_deadline.setChecked(bool(paper.get("deadline")))
        self._deadline.setEnabled(bool(paper.get("deadline")))
        self._deadline.setDate(QDate.fromString(paper.get("deadline"), Qt.DateFormat.ISODate) if paper.get("deadline") else QDate.currentDate().addDays(30))
        for widget in quiet:
            widget.blockSignals(False)
        self._show_recap()
        self.tabs.setCurrentIndex(0)
        self._show_everything()

    def _open_the_folder(self) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._paper.folder)))

    def _delete_paper(self) -> None:
        answer = QMessageBox.question(self, "Move to the Recycle Bin?", f"Move the paper {self._paper.name!r}, with its text and figures, to the Recycle Bin? "
                                      "The runs stay.", QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        if answer == QMessageBox.StandardButton.Yes:
            self.save()
            if not QFile.moveToTrash(str(self._paper.folder)):
                QMessageBox.warning(self, "NeuralForge", "Windows couldn't move the folder. A file in it may be open in another program.")
                return
            self._paper = None
            self.writing.open(None)
            self.reload()

    # ---- keeping up
    def refresh(self, runs: list[RunRecord]) -> None:
        """Called on a timer."""
        seen = [(r.id, r.status["state"]) for r in runs]
        if seen != self._seen:
            self._seen, self._every = seen, methods(runs)
            if self._paper:
                self._show_everything()
                self.choosing.refresh(self._every)
        elif self._paper and self._training and self._views.currentIndex() == 0:
            self._show_plan()

    def restyle(self) -> None:
        self._more.setIcon(icon("more"))
        self.choosing.restyle()
        if self._paper:
            self._show_plan(force=True)
            self._show_writing()

    @property
    def _training(self) -> bool:
        return any(state in ACTIVE for _, state in self._seen)

    def _chosen(self) -> list[Method]:
        return self._paper.chosen(self._every)

    def _show_everything(self) -> None:
        self._show_plan()
        self._show_writing()
        self._show_figures()

    def _show_writing(self) -> None:
        self.writing.refresh(self._chosen(), gpu_busy=self._training)

    def _show_plan(self, force: bool = False) -> None:
        self.plan.refresh(self._paper, self._every, force=force)

    # ---- doing steps
    def do(self, step: Step) -> None:
        if step.plans:
            self._train(step.plans)
        elif step.goto == "question":
            self._question.setFocus()
        elif step.goto == "models":
            self._choose_models()
        elif step.goto == "figures":
            self.tabs.setCurrentWidget(self._figures_tab)
            self._draw_files(draft.make_figures)
        else:
            self.tabs.setCurrentWidget(self.writing)
            self.writing.go_to(step.goto)

    def _train(self, plans: list[Plan]) -> None:
        for plan in plans:
            start(self._workspace, plan)
            self._paper.plan(plan.recipe, plan.settings, plan.name)
        self._paper.note("adding trainings")
        self.runs_added.emit()

    def skip(self, step: Step, on: bool) -> None:
        self._paper.set("skipped", [s for s in self._paper.get("skipped") if s != step.id] + ([step.id] if on else []))
        self._show_plan()

    def _add_own(self, text: str) -> None:
        self._paper.set("own", [*self._paper.get("own"), {"text": text, "done": False}], "planning")
        self._show_plan()

    def tick_own(self, step: Step) -> None:
        own, i = self._paper.get("own"), int(step.id.partition(":")[2])
        own[i]["done"] = not own[i]["done"]
        self._paper.set("own", own, "planning")
        self._show_plan()

    def remove_own(self, step: Step) -> None:
        own, i = self._paper.get("own"), int(step.id.partition(":")[2])
        self._paper.set("own", own[:i] + own[i + 1:], "planning")
        self._show_plan()

    # ---- its models
    def _choose_models(self) -> None:
        self.choosing.open(self._paper, self._every)
        self._views.setCurrentWidget(self.choosing)

    def _choose_main(self, key: str) -> None:
        self._paper.set("main", key, "choosing the models to compare")
        self._show_everything()

    def _remove_model(self, key: str) -> None:
        self._paper.choose(key, False)
        self._show_everything()

    def _save_seeds(self, n: int) -> None:
        self._paper.set("seeds", n, "planning the trainings")
        self._show_plan()

    # ---- saving what is typed
    def save(self) -> None:
        """Write down anything typed but not saved yet."""
        self.writing.save()
        if self._saver.isActive():
            self._saver.stop()
            self._save_notes()

    def _save_notes(self) -> None:
        self._paper.set("notes", self.notes.toPlainText(), "writing notes")

    def _save_question(self) -> None:
        if self._paper and self._question.text().strip() != self._paper.get("question"):
            self._paper.set("question", self._question.text().strip(), "writing the question")
            self._show_plan()

    def _save_deadline(self) -> None:
        self._deadline.setEnabled(self._has_deadline.isChecked())
        self._paper.set("deadline", self._deadline.date().toString(Qt.DateFormat.ISODate) if self._has_deadline.isChecked() else "")
        self._show_recap()

    def _show_recap(self) -> None:
        words = recap(self._paper, self._chosen())
        self._recap.setText(words)
        self._recap.setVisible(bool(words))

    # ---- figures
    def _show_figures(self) -> None:
        self.figures.clear()
        folder = self._paper.folder / "figures"
        for path in [*sorted(folder.glob("*.png")), *sorted(folder.glob("our_model/*.png"))]:
            item = QListWidgetItem(QIcon(str(path)), path.stem.replace("_", " ").capitalize(), self.figures)
            item.setData(Qt.ItemDataRole.UserRole, str(path.with_suffix(".pdf")))
        if self._make.isEnabled():  # nothing is being made right now
            made = self._paper.get("figures_of")
            self._figures_say.setText("Nothing has been made yet." if not made else PICTURES
                                      if made == version_of(self._chosen()) else "The results changed since these were made.")

    def _make_files(self, make, done: str, meanwhile: str = MAKING) -> None:
        """`make` writes files for the paper, which takes a few seconds, and returns their folder."""
        self.save()
        paper, chosen = self._paper, self._chosen()
        for widget in (self._make, self._export, self._export_code):
            widget.setEnabled(False)
        self._figures_say.setText(meanwhile)

        def over(message: str) -> None:
            for widget in (self._make, self._export, self._export_code):
                widget.setEnabled(True)
            if self._paper is paper:
                self._show_figures()
                self._show_plan()
                self._figures_say.setText(message)

        in_background(lambda: make(paper, chosen, self._recipes), lambda folder: over(done.format(folder=folder)), lambda problem: over(f"That didn't work: {problem}"))
