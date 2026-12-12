"""Writing a paper, section by section, with first drafts from the results and a small local AI."""
from __future__ import annotations

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtWidgets import QHBoxLayout, QListWidget, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget

from .. import assistant, draft
from ..compare import Method
from ..papers import FROM_RESULTS, PLACEHOLDER, SECTIONS, Paper, version_of
from ..recipe import Recipe
from .background import in_background
from .theme import theme
from .widgets import colour, label, mute

SAVE_AFTER_MS = 800
HONEST = ("Its numbers match your results, but check what it says they mean. Claims about other people's work are marked [CITE]. "
          "Many journals ask you to say when AI helped.")


class _Pieces(QObject):
    """Carries the AI's words from its thread to the window's."""

    arrived = Signal(str)


class WriteTab(QWidget):
    saved = Signal()

    def __init__(self, recipes: dict[str, type[Recipe]]):
        super().__init__()
        self._recipes = recipes
        self._paper: Paper | None = None
        self._chosen: list[Method] = []
        self._gpu_busy = False
        self._section = "Method"
        self._stop_ai = False

        self.sections = QListWidget()
        self.sections.setFixedWidth(150)
        self.sections.setFrameShape(QListWidget.Shape.NoFrame)
        self.sections.setAccessibleName("Sections")
        self.sections.addItems(list(SECTIONS))
        self.sections.currentTextChanged.connect(self._open_section)
        self._purpose = label(muted=True, wrap=True)
        self._stale = label("The results changed since this was drafted, so its numbers may be old.", wrap=True)
        self._checked = QPushButton("I checked the numbers")
        self._checked.clicked.connect(lambda: self._save_as_current(self.editor.toPlainText()))
        stale = QHBoxLayout()
        stale.addWidget(self._stale, 1)
        stale.addWidget(self._checked)
        self.editor = QPlainTextEdit()
        self.editor.setAccessibleName("The section's text")
        self.editor.textChanged.connect(self._typed)
        self._from_results = QPushButton("Draft it from the results")
        self._from_results.setToolTip("Written from your runs, without AI")
        self._from_results.clicked.connect(self._draft_from_results)
        self.ask = QPushButton("Ask the AI for a draft")
        self.ask.setToolTip("A small AI on this computer. It reads your notes, results and this section's text. Nothing leaves the computer.")
        self.ask.clicked.connect(self._ask_ai)
        self._words = label(muted=True)
        buttons = QHBoxLayout()
        buttons.addWidget(self._from_results)
        buttons.addWidget(self.ask)
        buttons.addStretch()
        buttons.addWidget(self._words)

        column = QVBoxLayout()
        column.addWidget(self._purpose)
        column.addLayout(stale)
        column.addWidget(self.editor, 3)
        column.addLayout(buttons)
        column.addWidget(self._build_suggestion(), 2)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 12, 16, 0)
        row.setSpacing(16)
        row.addWidget(self.sections)
        row.addLayout(column, 1)
        self._saver = QTimer(self, singleShot=True, interval=SAVE_AFTER_MS, timeout=self.save)

    def _build_suggestion(self) -> QWidget:
        self.suggestion_title = label(bold=True, wrap=True)
        self.suggestion = QPlainTextEdit(readOnly=True)
        self.suggestion.setAccessibleName("The suggestion")
        self.suggestion_check = label(wrap=True)
        self._use = QPushButton("Use this text")
        self._use.clicked.connect(self._use_suggestion)
        self._discard = QPushButton()
        self._discard.clicked.connect(self._discard_suggestion)
        choice = QHBoxLayout()
        choice.addWidget(self._use)
        choice.addWidget(self._discard)
        choice.addStretch()
        self._suggestion_box = QWidget()
        box = QVBoxLayout(self._suggestion_box)
        box.setContentsMargins(0, 8, 0, 0)
        for widget in (self.suggestion_title, self.suggestion, self.suggestion_check):
            box.addWidget(widget)
        box.addLayout(choice)
        self._suggestion_box.hide()
        return self._suggestion_box

    # ---- what the page tells it
    def open(self, paper: Paper | None) -> None:
        self.save()
        self._paper = paper
        if paper:
            self.sections.blockSignals(True)
            self.go_to("Method")
            self.sections.blockSignals(False)
            self._open_section("Method")

    def refresh(self, chosen: list[Method], gpu_busy: bool) -> None:
        self._chosen, self._gpu_busy = chosen, gpu_busy
        self._show_stale()

    def go_to(self, section: str) -> None:
        self.sections.setCurrentRow(list(SECTIONS).index(section))
        self.editor.setFocus()

    def save(self) -> None:
        """Write down what was typed but not saved yet."""
        if self._saver.isActive():
            self._saver.stop()
        if self._paper and self.editor.toPlainText() != self._paper.text(self._section):
            self._paper.write(self._section, self.editor.toPlainText())
            self.saved.emit()

    def stop_ai(self) -> None:
        self._stop_ai = True

    # ---- the text
    def _open_section(self, section: str) -> None:
        self.save()
        self._discard_suggestion()
        self._section = section
        self._purpose.setText(SECTIONS[section])
        self.editor.blockSignals(True)
        self.editor.setPlainText(self._paper.text(section))
        self.editor.blockSignals(False)
        self._from_results.setVisible(section in FROM_RESULTS)
        self._count_words()
        self._show_stale()

    def _typed(self) -> None:
        self._saver.start()
        self._count_words()

    def _count_words(self) -> None:
        text = self.editor.toPlainText()
        gaps = len(PLACEHOLDER.findall(text))
        self._words.setText(f"{len(text.split())} words" + (f", {gaps} gap{'s' if gaps > 1 else ''} to fill" if gaps else ""))

    def _show_stale(self) -> None:
        source = self._paper.get("drafted_from").get(self._section) if self._paper else None
        stale = bool(source) and source != version_of(self._chosen) and bool(self.editor.toPlainText().strip())
        colour(self._stale, theme().warning)
        self._stale.setVisible(stale)
        self._checked.setVisible(stale)

    def _save_as_current(self, text: str) -> None:
        """Save text that describes the latest results."""
        self._saver.stop()
        self._paper.write(self._section, text, drafted_from=version_of(self._chosen))
        self._show_stale()
        self.saved.emit()

    def _replace(self, text: str) -> None:
        """In one go, so Ctrl+Z brings the old text back."""
        cursor = self.editor.textCursor()
        cursor.select(cursor.SelectionType.Document)
        cursor.insertText(text)
        self._save_as_current(text)

    # ---- suggestions
    def _draft_from_results(self) -> None:
        text = draft.first_draft(self._section, self._chosen, self._recipes)
        if not text:
            self._offer("There are no finished runs to write about yet.")
        elif self.editor.toPlainText().strip():
            self._offer("A new draft from the latest results", text)
        else:
            self._replace(text)

    def _ask_ai(self) -> None:
        section, current, busy = self._section, self.editor.toPlainText(), self._gpu_busy
        known = draft.facts(self._paper, self._chosen, self._recipes)
        self._stop_ai = False
        self.ask.setEnabled(False)
        self._offer("The AI is reading your results…" + (" It runs on the processor, because a model is training on the GPU." if busy else ""))
        self._discard.setText("Stop")
        pieces = _Pieces()
        pieces.arrived.connect(self._more_text)

        def write() -> str:
            model = assistant.find_model()
            for piece in assistant.write(model, section, SECTIONS[section], known, current, gpu_busy=busy):
                if self._stop_ai:
                    break
                pieces.arrived.emit(piece)
            return model

        def done(model: str) -> None:
            self.ask.setEnabled(True)
            if self._stop_ai:
                return
            text = draft.ask_for_sources(self.suggestion.toPlainText().strip())
            odd = draft.unsupported(text, known + current)
            self._offer(f"Suggested by {model}. Read it as you would a stranger's draft.", text,
                        f"Not in your results, so probably made up: {', '.join(odd)}. Check every other claim too." if odd else HONEST, warn=bool(odd))

        def failed(problem: str) -> None:
            self.ask.setEnabled(True)
            if not self._stop_ai:
                self._offer(problem)
        in_background(write, done, failed)

    def _more_text(self, piece: str) -> None:
        if not self._stop_ai:
            self.suggestion.show()
            self.suggestion.insertPlainText(piece)
            self.suggestion.ensureCursorVisible()

    def _offer(self, title: str, text: str = "", check: str = "", warn: bool = False) -> None:
        """Show a suggestion, or with no text only a message, under the editor. Nothing is replaced until the user says so."""
        self.suggestion_title.setText(title)
        self.suggestion.setPlainText(text)
        self.suggestion.setVisible(bool(text))
        self.suggestion_check.setText(check)
        self.suggestion_check.setVisible(bool(check))
        if warn:
            colour(self.suggestion_check, theme().warning)
        else:
            mute(self.suggestion_check)
        self._use.setVisible(bool(text))
        self._discard.setText("Discard" if text else "Close")
        self._suggestion_box.show()

    def _use_suggestion(self) -> None:
        self._replace(self.suggestion.toPlainText())
        self._discard_suggestion()

    def _discard_suggestion(self) -> None:
        self._stop_ai = True
        self._suggestion_box.hide()
