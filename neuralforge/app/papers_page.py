"""Papers in progress: where you were, what is left, and the writing itself."""
from __future__ import annotations

from PySide6.QtCore import QDate, QFile, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QIcon
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDateEdit, QHBoxLayout, QInputDialog, QLineEdit, QListWidget, QListWidgetItem, QMenu,
                               QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QTabWidget, QToolButton, QVBoxLayout, QWidget)

from .. import draft
from ..compare import Method, methods
from ..papers import Paper, Step, create_paper, next_step, papers, recap, steps, version_of
from ..recipe import Recipe
from ..workspace import ACTIVE, RunRecord, Workspace
from .background import in_background
from .compare_page import MethodList
from .theme import GLYPHS, glyph_font, icon, theme
from .widgets import colour, empty, label, line, scrolling
from .write_tab import SAVE_AFTER_MS, WriteTab

STATE_LOOK = {"todo": ("todo", "muted"), "doing": ("doing", "tip"), "done": ("done", "good"), "skipped": ("todo", "muted")}
MAKING = "Drawing the figures…"


class StepView(QWidget):
    def __init__(self, step: Step, page: PapersPage):
        super().__init__()
        glyph, shade = STATE_LOOK[step.state]
        mark = label(chr(GLYPHS[glyph]))
        mark.setFont(glyph_font(16))
        mark.setAccessibleName({"todo": "To do", "doing": "Under way", "done": "Done", "skipped": "Skipped"}[step.state])
        colour(mark, getattr(theme(), shade))
        words = QVBoxLayout()
        words.setSpacing(1)
        words.addWidget(label(step.title, bold=step.state in ("todo", "doing"), muted=step.state == "skipped", wrap=True))
        if step.why:
            words.addWidget(label(step.why, muted=True, wrap=True))
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 6, 0, 6)
        row.setSpacing(12)
        row.addWidget(mark, alignment=Qt.AlignmentFlag.AlignTop)
        row.addLayout(words, 1)
        own = step.id.startswith("own:")
        buttons = []
        if own:
            buttons = [("Done" if step.state == "todo" else "Not done", lambda: page.tick_own(step)), ("Remove", lambda: page.remove_own(step))]
        elif step.state == "todo":
            buttons = [(step.button, lambda: page.do(step)), ("Skip", lambda: page.skip(step, True))]
        elif step.state == "skipped":
            buttons = [("Bring back", lambda: page.skip(step, False))]
        for text, action in buttons:
            button = QPushButton(text)
            button.setAccessibleName(f"{text}: {step.title}")
            button.clicked.connect(action)
            row.addWidget(button, alignment=Qt.AlignmentFlag.AlignTop)


class PapersPage(QWidget):
    runs_added = Signal()

    def __init__(self, workspace: Workspace, recipes: dict[str, type[Recipe]]):
        super().__init__()
        self._workspace, self._recipes = workspace, recipes
        self._paper: Paper | None = None
        self._every: list[Method] = []
        self._seen: list = []
        self._shown_steps: list[Step] | None = None

        self._picker = QComboBox()
        self._picker.setAccessibleName("Paper")
        self._picker.setMinimumWidth(320)
        self._picker.currentIndexChanged.connect(lambda i: self._open(self._picker.itemData(i)))
        new = QPushButton("New paper")
        new.clicked.connect(lambda: self.new_paper([]))
        self._more = QToolButton()
        self._more.setToolTip("More")
        self._more.setAccessibleName("More")
        self._more.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self)
        menu.addAction("Open the paper's folder", self._open_the_folder)
        menu.addAction("Move to the Recycle Bin", self._delete_paper)
        self._more.setMenu(menu)
        header = QHBoxLayout()
        header.addWidget(label("Papers", size=8, bold=True))
        header.addSpacing(16)
        header.addWidget(self._picker)
        header.addStretch()
        header.addWidget(new)
        header.addWidget(self._more)

        self._empty = label("A paper keeps its question, models, figures and text together. It works out what is left to do from your runs, "
                            "so you can stop any time and find your place again.", muted=True, wrap=True)
        self._question = QLineEdit()
        self._question.setPlaceholderText("What question does this paper answer?")
        self._question.setAccessibleName("The question")
        self._question.editingFinished.connect(self._save_question)
        self._recap = label(size=1, wrap=True)
        self._progress = QProgressBar()
        self._progress.setTextVisible(False)
        self._progress_text = label(muted=True)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.writing = WriteTab(recipes)
        self.writing.saved.connect(lambda: self._show_steps())
        self._models_tab, self._figures_tab = self._build_models(), self._build_figures()
        for tab, name in ((self._build_plan(), "What's left"), (self._models_tab, "Models"), (self.writing, "Write"), (self._figures_tab, "Figures"),
                          (self._build_notes(), "Notes")):
            self.tabs.addTab(tab, name)
        self._body = QWidget()
        body = QVBoxLayout(self._body)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(10)
        for widget in (self._question, self._recap, self._progress, self._progress_text):
            body.addWidget(widget)
        body.addWidget(self.tabs, 1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 20, 16, 12)
        layout.setSpacing(12)
        layout.addLayout(header)
        layout.addWidget(self._empty)
        layout.addWidget(self._body, 1)
        layout.addStretch()
        self._saver = QTimer(self, singleShot=True, interval=SAVE_AFTER_MS, timeout=self._save_notes)

    # ---- building
    def _build_plan(self) -> QWidget:
        content = QWidget()
        self._steps_box = QVBoxLayout(content)
        self._steps_box.setContentsMargins(0, 8, 16, 8)
        self._steps_box.setSpacing(0)
        self._show_done = QCheckBox("Show finished and skipped steps")
        self._show_done.toggled.connect(lambda: self._show_steps(force=True))
        self._own = QLineEdit()
        self._own.setPlaceholderText("Add a step of your own")
        self._own.setAccessibleName("Add a step of your own")
        self._own.returnPressed.connect(self._add_own)
        add = QPushButton("Add")
        add.clicked.connect(self._add_own)
        bottom = QHBoxLayout()
        bottom.setContentsMargins(0, 0, 16, 0)
        bottom.addWidget(self._own, 1)
        bottom.addWidget(add)
        bottom.addSpacing(16)
        bottom.addWidget(self._show_done)
        tab = QWidget()
        column = QVBoxLayout(tab)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(scrolling(content), 1)
        column.addLayout(bottom)
        return tab

    def _build_models(self) -> QWidget:
        self._main = QComboBox()
        self._main.setAccessibleName("The model this paper is about")
        self._main.activated.connect(lambda i: self._choose_main(self._main.itemData(i)))
        row = QHBoxLayout()
        row.addWidget(label("This paper is about"))
        row.addWidget(self._main)
        row.addStretch()
        self.models = MethodList()
        self.models.toggled.connect(self._choose)
        tab = QWidget()
        column = QVBoxLayout(tab)
        column.setContentsMargins(0, 12, 16, 0)
        column.addWidget(label("Tick every model the paper compares. New seeds of a ticked model join by themselves.", muted=True, wrap=True))
        column.addLayout(row)
        column.addWidget(self.models, 1)
        return tab

    def _build_figures(self) -> QWidget:
        self._make = QPushButton("Make the figures and tables")
        self._make.clicked.connect(lambda: self._draw_files(draft.make_figures))
        self._export = QPushButton("Export the paper")
        self._export.setToolTip("Saves paper.tex for LaTeX or Overleaf, and paper.md, next to the figures")
        self._export.clicked.connect(lambda: self._draw_files(draft.export))
        open_folder = QPushButton("Open the folder")
        open_folder.clicked.connect(self._open_the_folder)
        row = QHBoxLayout()
        for button in (self._make, self._export, open_folder):
            row.addWidget(button)
        row.addStretch()
        self._figures_say = label(muted=True, wrap=True)
        self.figures = QListWidget()
        self.figures.setViewMode(QListWidget.ViewMode.IconMode)
        self.figures.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.figures.setMovement(QListWidget.Movement.Static)
        self.figures.setIconSize(QSize(240, 180))
        self.figures.setGridSize(QSize(264, 232))
        self.figures.setWordWrap(True)
        self.figures.setFrameShape(QListWidget.Shape.NoFrame)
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
        for widget in (self._picker, self._more, self._body):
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
        """Called on a timer. Only does something when a run was added, removed or changed state."""
        seen = [(r.id, r.status["state"]) for r in runs]
        if seen != self._seen:
            self._seen, self._every = seen, methods(runs)
            if self._paper:
                self._show_everything()

    def restyle(self) -> None:
        self._more.setIcon(icon("more"))
        if self._paper:
            self._show_steps(force=True)
            self._show_writing()

    def _chosen(self) -> list[Method]:
        return self._paper.chosen(self._every)

    def _show_everything(self) -> None:
        chosen = self._chosen()
        self.models.show_methods(self._every, {m.key for m in chosen})
        self._main.clear()
        for m in chosen:
            self._main.addItem(m.name, m.key)
        self._main.setEnabled(bool(chosen))
        self._show_steps()
        self._show_writing()
        self._show_figures()

    def _show_writing(self) -> None:
        self.writing.refresh(self._chosen(), gpu_busy=any(state in ACTIVE for _, state in self._seen))

    def _show_steps(self, force: bool = False) -> None:
        found = steps(self._paper, self._every, self._recipes)
        if found == self._shown_steps and not force:
            return
        self._shown_steps = found
        counted = [s for s in found if s.state != "skipped"]
        done = sum(s.state == "done" for s in counted)
        self._progress.setRange(0, len(counted))
        self._progress.setValue(done)
        following = next_step(found)
        waiting = sum(s.state == "doing" for s in found)
        self._progress_text.setText(f"{done} of {len(counted)} steps done" + (f"  ·  Next: {following.title}" if following else
                                    "  ·  Waiting for runs to finish" if waiting else "  ·  Everything is done"))
        empty(self._steps_box)
        shown = [s for s in found if self._show_done.isChecked() or s.state in ("todo", "doing")]
        group = ""
        for step in shown:
            if step.group != group:
                members = [s for s in counted if s.group == step.group]
                title = label(f"{step.group}, {sum(s.state == 'done' for s in members)} of {len(members)} done", size=1, bold=True)
                title.setContentsMargins(0, 14 if group else 0, 0, 4)
                self._steps_box.addWidget(title)
                group = step.group
            else:
                self._steps_box.addWidget(line())
            self._steps_box.addWidget(StepView(step, self))
        if not shown:
            self._steps_box.addWidget(label("Nothing is left. Export the paper from the Figures tab.", muted=True))
        rest = QWidget()
        self._steps_box.addWidget(rest, 1)

    # ---- doing steps
    def do(self, step: Step) -> None:
        if step.plans:
            for plan in step.plans:
                runs = self._workspace.create_seeds(plan.recipe, plan.settings, plan.seeds, plan.name, already=plan.already)
                self._paper.include(methods(runs)[0].key)
            self._paper.note("adding runs")
            self.runs_added.emit()
        elif step.goto == "question":
            self._question.setFocus()
        elif step.goto == "models":
            self.tabs.setCurrentWidget(self._models_tab)
        elif step.goto == "figures":
            self.tabs.setCurrentWidget(self._figures_tab)
            self._draw_files(draft.make_figures)
        else:
            self.tabs.setCurrentWidget(self.writing)
            self.writing.go_to(step.goto)

    def skip(self, step: Step, on: bool) -> None:
        self._paper.set("skipped", [s for s in self._paper.get("skipped") if s != step.id] + ([step.id] if on else []))
        self._show_steps()

    def _add_own(self) -> None:
        if text := self._own.text().strip():
            self._paper.set("own", [*self._paper.get("own"), {"text": text, "done": False}], "planning")
            self._own.clear()
            self._show_steps()

    def tick_own(self, step: Step) -> None:
        own, i = self._paper.get("own"), int(step.id.partition(":")[2])
        own[i]["done"] = not own[i]["done"]
        self._paper.set("own", own, "planning")
        self._show_steps()

    def remove_own(self, step: Step) -> None:
        own, i = self._paper.get("own"), int(step.id.partition(":")[2])
        self._paper.set("own", own[:i] + own[i + 1:], "planning")
        self._show_steps()

    def _choose(self, key: str, on: bool) -> None:
        self._paper.choose(key, on)
        self._show_everything()

    def _choose_main(self, key: str) -> None:
        self._paper.set("main", key, "choosing the models to compare")
        self._show_everything()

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
            self._show_steps()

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
        if self._figures_say.text() != MAKING:
            made = self._paper.get("figures_of")
            self._figures_say.setText("Nothing has been made yet." if not made else "Double-click a figure to open its PDF."
                                      if made == version_of(self._chosen()) else "The results changed since these were made.")

    def _draw_files(self, make) -> None:
        """`make` writes files for the paper, which takes a few seconds."""
        self.save()
        paper, chosen = self._paper, self._chosen()
        self._make.setEnabled(False)
        self._export.setEnabled(False)
        self._figures_say.setText(MAKING)

        def over(message: str) -> None:
            self._make.setEnabled(True)
            self._export.setEnabled(True)
            self._figures_say.setText(message)
            if self._paper is paper:
                self._show_figures()
                self._show_steps()

        in_background(lambda: make(paper, chosen, self._recipes),
                      lambda folder: over(f"Saved paper.tex and paper.md in {folder}" if make is draft.export else "Double-click a figure to open its PDF."),
                      lambda problem: over(f"That didn't work: {problem}"))
