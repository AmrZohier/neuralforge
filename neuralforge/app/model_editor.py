"""Adding a model: describe it, stack its layers, or write its code. All three end up as the same thing, one PyTorch file."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QHBoxLayout, QLineEdit, QMenu, QPushButton, QSpinBox, QStackedWidget, QToolButton, QVBoxLayout,
                               QWidget)

from ..architectures import KINDS as DATA
from ..architectures import Architecture, describe, save
from ..designer import design, reachable, request_for_another_ai
from ..files import write_json
from ..layers import KINDS, READY_MADE, Choice, clean, forms, write
from ..papers import models_in_use
from ..try_model import Trial, try_model
from ..workspace import ACTIVE, Workspace
from .background import in_background
from .code_view import CodeView
from .theme import icon, theme
from .widgets import button, colour, empty, label, line, panel, scrolling, show_icon

PAUSE_MS = 500  # after the last change, before a design is tried
CODE_WARNING = "This code runs on your computer when you check, save or train it. Only use code you trust."


class LayerRow(QWidget):
    def __init__(self, layer: dict, editor: "ModelEditor", index: int, last: bool):
        super().__init__()
        self._kind = kind = KINDS[layer["layer"]]
        self._shape = label(size=-0.5, muted=True)
        top = QHBoxLayout()
        top.setSpacing(2)
        top.addWidget(label(kind.title, bold=True))
        top.addSpacing(8)
        top.addWidget(self._shape, 1)
        for glyph, words, action, on in (("up", "Move up", lambda: editor.move_layer(index, -1), index > 0),
                                         ("down", "Move down", lambda: editor.move_layer(index, 1), not last),
                                         ("delete", "Remove", lambda: editor.remove_layer(index), True)):
            small = QToolButton()
            small.setProperty("quiet", True)
            small.setIcon(icon(glyph))
            small.setToolTip(words)
            small.setAccessibleName(f"{words}: {kind.title}")
            small.setEnabled(on)
            small.clicked.connect(action)
            top.addWidget(small)
        self._about = label(kind.about, size=-0.5, muted=True, wrap=True)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 8, 0, 10)
        column.setSpacing(4)
        column.addLayout(top)
        column.addWidget(self._about)
        if kind.choices:
            choices = QHBoxLayout()
            choices.setSpacing(8)
            for choice in kind.choices:
                named = QVBoxLayout()
                named.setSpacing(2)
                named.addWidget(label(choice.name.capitalize(), size=-0.5, muted=True))
                named.addWidget(_chooser(choice, layer, editor, kind.title))
                named.addStretch()
                choices.addLayout(named)
            choices.addStretch()
            column.addLayout(choices)

    def show_result(self, shape: str, problem: str) -> None:
        self._shape.setText(f"gives {shape}" if shape else "")
        self._about.setText(problem or self._kind.about)
        colour(self._about, theme().problem if problem else theme().muted)


def _chooser(choice: Choice, layer: dict, editor: "ModelEditor", of: str) -> QWidget:
    def keep(value) -> None:
        layer[choice.name] = value
        editor.layers_changed(rebuild=False)

    if choice.options:
        widget = QComboBox()
        widget.addItems(choice.options)
        widget.setCurrentText(layer[choice.name])
        widget.currentTextChanged.connect(keep)
    else:
        widget = QSpinBox() if isinstance(choice.default, int) else QDoubleSpinBox()
        widget.setRange(choice.low, choice.high)
        widget.setValue(layer[choice.name])
        widget.setMinimumWidth(92)
        widget.setKeyboardTracking(False)
        if isinstance(widget, QDoubleSpinBox):
            widget.setSingleStep(0.05)
        widget.valueChanged.connect(keep)
    widget.setAccessibleName(f"{choice.name} of {of}")
    return widget


class ModelEditor(QWidget):
    saved = Signal(object)  # an Architecture
    cancelled = Signal()

    def __init__(self, workspace: Workspace):
        super().__init__()
        self._workspace = workspace
        self._scratch = tempfile.TemporaryDirectory(prefix="neuralforge-", ignore_cleanup_errors=True)
        self._replacing: Architecture | None = None
        self._reads: tuple[str, ...] = ()
        self._layers: list[dict] = []
        self._rows: list[LayerRow] = []
        self._by_hand = False
        self._trial: Trial | None = None  # of the code as it is now
        self._trying = self._save_next = False
        self._pause = QTimer(self, singleShot=True, interval=PAUSE_MS, timeout=self._try)

        self._back = button("Back", self.cancelled.emit, kind="flush")
        self._title = label(size=9, bold=True)
        self._note = label(muted=True, wrap=True)
        middle = QHBoxLayout()
        middle.setSpacing(16)
        middle.addWidget(self._build_layers(), 5)
        middle.addWidget(self._build_code(), 6)
        self._says = label(wrap=True)
        self._check = button("Check the code", self._try)
        foot = QHBoxLayout()
        foot.setSpacing(10)
        foot.addWidget(self._says, 1)
        foot.addWidget(button("Cancel", self.cancelled.emit, kind="quiet"))
        foot.addWidget(self._check)
        foot.addWidget(button("Save the model", self._save, kind="primary"))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(32, 16, 20, 16)
        layout.setSpacing(10)
        layout.addWidget(self._back, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self._title)
        layout.addWidget(self._note)
        layout.addWidget(self._build_top())
        layout.addLayout(middle, 1)
        layout.addLayout(foot)

    # ---- building
    def _build_top(self) -> QWidget:
        self._name = QLineEdit()
        self._name.setPlaceholderText("Name, such as: LSTM with attention")
        self._name.setAccessibleName("Name of the model")
        self._name.textEdited.connect(lambda: self._refresh_code())
        self._kind = QComboBox()
        self._kind.setAccessibleName("What it learns from")
        for kind, words in DATA.items():
            self._kind.addItem(words, kind)
        self._kind.activated.connect(lambda: self._kind_changed())
        self._wish = QLineEdit()
        self._wish.setPlaceholderText("Describe it, such as: a small CNN with residual blocks and dropout")
        self._wish.setAccessibleName("Describe the model")
        self._wish.returnPressed.connect(self._design)
        self._design_button = button("Design it", self._design, tip="The AI on this computer picks the layers. Nothing is sent anywhere.")
        self._wish_says = label(size=-0.5, muted=True, wrap=True)
        first = QHBoxLayout()
        first.setSpacing(10)
        first.addWidget(self._name, 1)
        first.addWidget(label("for", muted=True))
        first.addWidget(self._kind)
        second = QHBoxLayout()
        second.setSpacing(10)
        second.addWidget(self._wish, 1)
        second.addWidget(self._design_button)
        second.addWidget(button("Copy a request for another AI", self._copy_request, kind="quiet",
                                tip="Paste it into ChatGPT, Claude or another assistant, then paste its code here"))
        box, column = panel(spacing=10, margin=14)
        column.addLayout(first)
        column.addLayout(second)
        column.addWidget(self._wish_says)
        return box

    def _build_layers(self) -> QWidget:
        self._list = QVBoxLayout()
        self._list.setSpacing(0)
        self._menu = QMenu(self)
        self._menu.setToolTipsVisible(True)
        self._menu.aboutToShow.connect(self._fill_menu)
        add = QPushButton("Add a layer")
        add.setMenu(self._menu)
        stacked = QWidget()
        column = QVBoxLayout(stacked)
        column.setContentsMargins(0, 0, 10, 0)
        column.setSpacing(8)
        column.addLayout(self._list)
        column.addWidget(add, alignment=Qt.AlignmentFlag.AlignLeft)
        column.addWidget(label("After these, the app adds one last layer that turns the result into an answer: one number for each class, or the prediction.",
                               size=-0.5, muted=True, wrap=True))
        column.addStretch()
        by_hand = QWidget()
        column = QVBoxLayout(by_hand)
        column.setContentsMargins(0, 0, 10, 0)
        column.setSpacing(10)
        column.addWidget(label("This code was written by hand, so there are no layers to show.", wrap=True))
        column.addWidget(label("Two values are filled in from your data: inputs, the shape of one example, and outputs, how many numbers to answer with. "
                               "Every other value with a default becomes a setting in the app.", muted=True, wrap=True))
        column.addWidget(button("Build it from layers instead", self._back_to_layers, tip="Replaces the code"), alignment=Qt.AlignmentFlag.AlignLeft)
        column.addStretch()
        self._left = QStackedWidget()
        self._left.addWidget(scrolling(stacked))
        self._left.addWidget(by_hand)
        box, column = panel(spacing=6, margin=14)
        column.addWidget(label("Layers", size=1, bold=True))
        column.addWidget(self._left, 1)
        return box

    def _build_code(self) -> QWidget:
        self._code = CodeView(editable=True)
        self._code.setPlaceholderText("Paste or write a PyTorch model here")
        self._code.textChanged.connect(self._code_typed)
        head = QHBoxLayout()
        head.addWidget(label("Code", size=1, bold=True))
        head.addStretch()
        head.addWidget(label("You can paste or write your own here", size=-0.5, muted=True))
        box, column = panel(spacing=6, margin=14)
        column.addLayout(head)
        column.addWidget(self._code, 1)
        return box

    # ---- opening
    def open(self, kind: str = "table", model: Architecture | None = None) -> None:
        """A new model, or a change to `model`. One that has been used is copied, so that old results keep their code."""
        used = model is not None and model.own and model.id in models_in_use(self._workspace)
        self._replacing = model if model and model.own and not used else None
        self._reads = model.reads if model else ()
        self._title.setText(f"Change {model.title}" if self._replacing else f"Copy and change {model.title}" if model else "Add a model")
        self._note.setText(f"{model.title} has been used in a training or a paper, so this is saved as a new model. Old results always keep the code "
                           "they came from." if used else "")
        self._note.setVisible(used)
        self._name.setText(model.title if self._replacing else f"{model.title} 2" if model else "")
        self._kind.setCurrentIndex(self._kind.findData(model.reads[0] if model else kind))
        self._wish.clear()
        self._wish_says.hide()
        self._save_next = False
        if model and not model.layers_file.exists():
            self._layers = []
            self._set_code(model.code)
            self._code_typed()
        else:
            self._layers = clean(json.loads(model.layers_file.read_text(encoding="utf-8")) if model else READY_MADE[kind])
            self._show_layers()
        self._name.setFocus()

    def restyle(self) -> None:
        show_icon(self._back, "back")
        self._code.restyle()

    @property
    def _data(self) -> str:
        return self._kind.currentData()

    # ---- layers
    def _show_layers(self) -> None:
        self._by_hand = False
        self._left.setCurrentIndex(0)
        self.layers_changed(rebuild=True)

    def layers_changed(self, rebuild: bool) -> None:
        if rebuild:
            empty(self._list)
            self._rows = []
            for i, layer in enumerate(self._layers):
                if i:
                    self._list.addWidget(line())
                self._rows.append(LayerRow(layer, self, i, last=i == len(self._layers) - 1))
                self._list.addWidget(self._rows[-1])
        self._refresh_code()

    def move_layer(self, index: int, by: int) -> None:
        self._layers.insert(index + by, self._layers.pop(index))
        self.layers_changed(rebuild=True)

    def remove_layer(self, index: int) -> None:
        del self._layers[index]
        self.layers_changed(rebuild=True)

    def add_layer(self, name: str) -> None:
        self._layers += clean([name])
        self.layers_changed(rebuild=True)

    def _fill_menu(self) -> None:
        self._menu.clear()
        now = forms(self._data, self._layers)[-1]
        for name, kind in KINDS.items():
            if reachable(self._data, name) and now in kind.works_on:
                self._menu.addAction(kind.title, lambda name=name: self.add_layer(name)).setToolTip(kind.about)

    def _refresh_code(self) -> None:
        """Write the code of the layers again. Code written by hand is left alone."""
        if self._by_hand:
            return
        result = write(self._name.text().strip() or "My model", self._wish.text(), self._data, self._layers)
        for i, row in enumerate(self._rows):
            row.show_result(result.shapes[i] if i < len(result.shapes) else "", result.problem if i == result.at else "")
        self._trial = Trial(result.problem) if result.problem else None
        if result.problem:
            self._pause.stop()
        else:
            self._set_code(result.code)
            self._pause.start()
        self._show_state()

    def _kind_changed(self) -> None:
        self._reads = ()
        if self._by_hand:
            self._code_typed()
        else:
            self._layers = clean(READY_MADE[self._data])
            self._show_layers()

    def _back_to_layers(self) -> None:
        self._layers = self._layers or clean(READY_MADE[self._data])
        self._show_layers()

    # ---- code
    def _set_code(self, code: str) -> None:
        self._code.blockSignals(True)
        self._code.show_code(code)
        self._code.blockSignals(False)

    def _code_typed(self) -> None:
        self._by_hand, self._trial = True, None
        self._pause.stop()
        self._left.setCurrentIndex(1)
        self._show_state()

    # ---- the AI
    def _design(self) -> None:
        wish, kind = self._wish.text().strip(), self._data
        if not wish:
            self._tell("Describe the model first: which kind of layers, how big, or just what it should be good at.", bad=True)
            return
        busy = any(r.status["state"] in ACTIVE for r in self._workspace.runs())
        self._design_button.setEnabled(False)
        self._tell("Choosing the layers…" + (" A training is using the graphics card, so this runs on the processor and can take a minute." if busy else ""))

        def ready(found: tuple[str, list[dict]]) -> None:
            self._design_button.setEnabled(True)
            if (wish, kind) != (self._wish.text().strip(), self._data):
                return
            name, self._layers = found
            if not self._name.text().strip():
                self._name.setText(" ".join(name.replace("_", " ").replace("-", " ").split()).capitalize())
            self._tell("Here is a first design. Change whatever you like.")
            self._show_layers()

        def failed(problem: str) -> None:
            self._design_button.setEnabled(True)
            self._tell(problem, bad=True)
        in_background(lambda: design(kind, wish, gpu_busy=busy), ready, failed)

    def _copy_request(self) -> None:
        QGuiApplication.clipboard().setText(request_for_another_ai(self._data, self._wish.text()))
        self._tell("Copied. Paste it into ChatGPT, Claude or another assistant, then paste the code it writes into the box on the right.")

    def _tell(self, words: str, bad: bool = False) -> None:
        self._wish_says.setText(words)
        colour(self._wish_says, theme().problem if bad else theme().muted)
        self._wish_says.show()

    # ---- checking and saving
    def _try(self) -> None:
        """Run the model once, in a process of its own. Code written by hand is only run when the user asks."""
        if self._trying:
            return
        code, kind, path = self._code.toPlainText(), self._data, Path(self._scratch.name) / "model.py"
        try:
            describe(code, path).from_data(kind)
        except ValueError as e:
            self._tried(code, kind, Trial(str(e)))
            return
        path.write_text(code, encoding="utf-8")
        self._trying = True
        self._show_state()
        in_background(lambda: try_model(path, kind), lambda trial: self._tried(code, kind, trial), lambda problem: self._tried(code, kind, Trial(problem)))

    def _tried(self, code: str, kind: str, trial: Trial) -> None:
        self._trying = False
        if (code, kind) != (self._code.toPlainText(), self._data):  # changed in the meantime
            if self._save_next or not self._by_hand:
                self._try()
            else:
                self._show_state()
            return
        self._trial = trial
        self._show_state()
        if self._save_next:
            self._save()

    def _show_state(self) -> None:
        trial, shade = self._trial, theme().muted
        if self._trying:
            words = "Trying it…"
        elif not trial:
            words = CODE_WARNING if self._by_hand else ""
        elif trial.problem:
            words, shade = trial.problem, theme().problem
        elif trial.warnings:
            words, shade = " ".join(trial.warnings), theme().warning
        else:
            words = f"It works. It has {trial.parameters:,} parameters on a small example."
        self._say(words, shade)
        self._check.setVisible(self._by_hand)
        self._check.setEnabled(not self._trying and not trial)

    def _say(self, words: str, shade: str) -> None:
        self._says.setText(words)
        colour(self._says, shade)

    def _save(self) -> None:
        name, self._save_next = self._name.text().strip(), False
        if not name:
            self._say("Give it a name first.", theme().problem)
            self._name.setFocus()
            return
        if not self._trial:
            self._save_next = True
            self._try()
            return
        if self._trial.problem:
            self._show_state()
            return
        reads = self._reads if self._by_hand and self._data in self._reads else (self._data,)
        try:
            model = save(self._code.toPlainText(), name, reads, self._replacing)
            if self._by_hand:
                model.layers_file.unlink(missing_ok=True)
            else:
                write_json(model.layers_file, self._layers)
        except (OSError, ValueError) as e:
            self._say(str(e), theme().problem)
            return
        self.saved.emit(model)
