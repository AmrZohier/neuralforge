"""The coach on screen: it watches whichever training is running, and talks next to the one you are looking at."""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLineEdit, QVBoxLayout, QWidget

from .. import assistant, coach
from ..coach import Moment
from ..compare import methods
from ..files import read_json, write_json
from ..hints import Hint
from ..history import History
from ..recipe import Recipe
from ..workspace import RunRecord
from .background import in_background
from .theme import GLYPHS, glyph_font, theme
from .widgets import button, colour, empty, label, panel, scrolling

TRY_AGAIN_AFTER = 300  # seconds without asking once the AI turned out not to be there
OLDER = 3  # moments in view before "Show earlier"


class Coach(QObject):
    """Finds what happened in a run, and has the local AI explain it, one thing at a time. What it said is kept in the run's
    folder, so nothing is explained twice."""

    spoke = Signal(str)  # the id of a run with something new to read

    def __init__(self, recipes: dict[str, type[Recipe]]):
        super().__init__()
        self._recipes = recipes
        self._earlier: dict[str, tuple] = {}
        self._busy = False
        self._quiet_until = 0.0

    def moments(self, run: RunRecord, history: History, runs: list[RunRecord]) -> list[Moment]:
        recipe = self._recipes.get(run.info["recipe"])
        if not recipe:
            return []
        before = [r for r in runs if r.info["created"] < run.info["created"] and r.status["state"] == "finished"]
        ids = tuple(r.id for r in before)
        if self._earlier.get(run.id, ((),))[0] != ids or run.id not in self._earlier:
            self._earlier[run.id] = (ids, methods(before))
        return coach.moments(history, run.info["settings"], run.status["state"], recipe, self._earlier[run.id][1])

    @staticmethod
    def said(run: RunRecord) -> dict:
        """What the AI has said about a run: its explanations by moment, and the questions it answered."""
        return {"why": {}, "asked": []} | read_json(run.folder / "coach.json", {})

    def explain(self, run: RunRecord, history: History, found: list[Moment], *, gpu_busy: bool) -> None:
        """Explain the newest moment that deserves it and has no explanation yet. Call it as often as you like."""
        if self._busy or time.monotonic() < self._quiet_until:
            return
        known = self.said(run)["why"]
        moment = next((m for m in found if m.worth_asking and m.id not in known), None)
        if moment:
            facts = coach.situation(history, run.info["settings"], self._recipes[run.info["recipe"]])
            self._ask(run, lambda: coach.ask_why(moment, facts, gpu_busy=gpu_busy), lambda said, text: said["why"].update({moment.id: text}))

    def answer(self, run: RunRecord, history: History, found: list[Moment], question: str, *, gpu_busy: bool, over: Callable[[str], None]) -> None:
        """Calls `over` at the end, with what went wrong or nothing."""
        facts = "\n".join([coach.situation(history, run.info["settings"], self._recipes[run.info["recipe"]]),
                           *(f"{m.when}: {m.title}. {m.body}" for m in found[:8])])
        self._ask(run, lambda: coach.answer(question, facts, gpu_busy=gpu_busy),
                  lambda said, text: said["asked"].append({"question": question, "answer": text}), over)

    def _ask(self, run: RunRecord, work: Callable[[], str], keep: Callable[[dict, str], None],
             over: Callable[[str], None] = lambda problem: None) -> None:
        self._busy = True

        def done(text: str) -> None:
            self._busy = False
            if run.folder.exists():
                said = self.said(run)
                keep(said, text)
                write_json(run.folder / "coach.json", said)
                self.spoke.emit(run.id)
            over("")

        def failed(problem: str) -> None:
            self._busy = False
            self._quiet_until = time.monotonic() + TRY_AGAIN_AFTER
            over(problem)
        in_background(work, done, failed)


@dataclass(frozen=True)
class Note:
    """One thing in the panel, whether it comes from a hint, a moment or a question."""

    level: str
    title: str
    when: str
    paragraphs: tuple[str, ...]
    ai: str = ""
    changes: tuple[tuple[str, object], ...] = ()


class NoteView(QFrame):
    """The title is always in view. A click opens the rest."""

    def __init__(self, note: Note, is_open: bool, toggled: Callable[[bool], None], try_fix: Callable[[dict], None]):
        super().__init__()
        mark = label(chr(GLYPHS[note.level]))
        mark.setFont(glyph_font(15))
        mark.setAccessibleName(note.level)
        colour(mark, theme().tip if note.level == "coach" else getattr(theme(), note.level))
        title = label(note.title, bold=True, wrap=True)
        when = label(note.when, size=-1, muted=True)
        words = QVBoxLayout()
        words.setSpacing(0)
        words.addWidget(title)
        if note.when:
            words.addWidget(when)
        head = button("", lambda: self._toggle(toggled), kind="row")
        head.setAccessibleName(f"{note.title}. {note.when}")
        inside = QHBoxLayout(head)
        inside.setContentsMargins(8, 7, 8, 7)
        inside.setSpacing(10)
        inside.addWidget(mark, alignment=Qt.AlignmentFlag.AlignTop)
        inside.addLayout(words, 1)
        for widget in (mark, title, when):
            widget.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._head = head

        self._more = QWidget()
        more = QVBoxLayout(self._more)
        more.setContentsMargins(33, 0, 8, 10)
        more.setSpacing(8)
        for text in note.paragraphs:
            more.addWidget(label(text, wrap=True))
        if note.ai:
            thought, column = panel(spacing=3, margin=10)
            column.addWidget(label(note.ai, wrap=True))
            column.addWidget(label("From the local AI, so it may be wrong", size=-1, muted=True))
            more.addWidget(thought)
        if note.changes:
            more.addWidget(button("Set up a run with this fix", lambda: try_fix(dict(note.changes))), alignment=Qt.AlignmentFlag.AlignLeft)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(head)
        layout.addWidget(self._more)
        self._more.setVisible(is_open)  # only now: a widget without a parent would open as a window of its own

    def resizeEvent(self, event) -> None:
        """A button doesn't grow with the wrapped text inside it, so it is told how tall to be."""
        super().resizeEvent(event)
        self._head.setMinimumHeight(self._head.layout().heightForWidth(self.width()))

    def open(self, on: bool) -> None:
        self._more.setVisible(on)

    def _toggle(self, toggled: Callable[[bool], None]) -> None:
        on = not self._more.isVisible()
        self._more.setVisible(on)
        toggled(on)


class CoachPanel(QWidget):
    try_fix = Signal(dict)
    asked = Signal(str)

    def __init__(self):
        super().__init__()
        self._notes: list[Note] = []
        self._shown: list[tuple[Note, NoteView]] = []
        self._open: dict[str, bool] = {}  # what the user opened or closed
        self._all = False
        self._list = QVBoxLayout()
        self._list.setContentsMargins(0, 0, 6, 0)
        self._list.setSpacing(2)
        content = QWidget()
        column = QVBoxLayout(content)
        column.setContentsMargins(0, 0, 0, 0)
        column.addLayout(self._list)
        column.addStretch()
        self._state = label(size=-1, muted=True, wrap=True)
        self._question = QLineEdit()
        self._question.setPlaceholderText("Ask about this training")
        self._question.setAccessibleName("Ask about this training")
        self._question.returnPressed.connect(self._ask)
        box, layout = panel(spacing=10, margin=14)
        layout.addWidget(label("Coach", size=2, bold=True))
        layout.addWidget(scrolling(content), 1)
        layout.addWidget(self._state)
        layout.addWidget(self._question)
        whole = QVBoxLayout(self)
        whole.setContentsMargins(0, 0, 0, 0)
        whole.addWidget(box)
        self.say("")

    def start_over(self) -> None:
        """Another run is shown."""
        self._notes, self._open, self._all, self._shown = [], {}, False, []
        self._question.clear()
        self.say("")
        empty(self._list)

    def show_notes(self, hints: list[Hint], moments: list[Moment], said: dict, live: bool) -> None:
        urgent = [h for h in hints if h.level in ("problem", "warning") or h.changes]
        notes = [Note("coach", x["question"], "You asked", (), x["answer"]) for x in reversed(said["asked"])]
        results = [m for m in moments if m.when == "Result"]
        notes += [self._note(m, said) for m in results]
        notes += [Note(h.level, h.title, "Worth doing", (h.seen, h.why, h.todo), changes=tuple(h.changes.items())) for h in urgent]
        notes += [self._note(m, said) for m in moments if m not in results]
        notes += [Note(h.level, h.title, "", tuple(filter(None, (h.seen, h.why, h.todo)))) for h in hints if h not in urgent]
        if notes == self._notes and self._list.count():
            return
        self._notes = notes
        self._draw(live)

    @staticmethod
    def _note(m: Moment, said: dict) -> Note:
        return Note(m.level, m.title, m.when, (m.body,), said["why"].get(m.id, ""))

    def _draw(self, live: bool = False) -> None:
        """Notes that haven't changed stay as they are, so nothing on screen moves without a reason."""
        self.setUpdatesEnabled(False)
        kept = {note: view for note, view in self._shown}
        shown = self._notes if self._all else self._notes[:OLDER + 1]
        for view in (view for note, view in kept.items() if note in shown):
            self._list.removeWidget(view)
        empty(self._list)
        self._shown = []
        if not self._notes:
            self._list.addWidget(label("I'm watching. I'll speak up when something happens." if live else "Nothing to say about this one yet.",
                                       muted=True, wrap=True))
        for i, note in enumerate(shown):
            key = note.title + note.when
            view = kept.get(note) or NoteView(note, self._open.get(key, i == 0), lambda on, key=key: self._open.update({key: on}), self.try_fix.emit)
            if key not in self._open:
                view.open(i == 0)
            self._shown.append((note, view))
            self._list.addWidget(view)
        if len(shown) < len(self._notes):
            self._list.addWidget(button(f"Show {len(self._notes) - len(shown)} earlier", self._show_all, kind="quiet"),
                                 alignment=Qt.AlignmentFlag.AlignLeft)
        self.setUpdatesEnabled(True)

    def restyle(self) -> None:
        empty(self._list)
        self._shown = []
        self._draw()

    def _show_all(self) -> None:
        self._all = True
        self._draw()

    def _ask(self) -> None:
        if question := self._question.text().strip():
            self._question.clear()
            self.say("Thinking…")
            self.asked.emit(question)

    def say(self, words: str) -> None:
        self._state.setText(words)
        self._state.setVisible(bool(words))
