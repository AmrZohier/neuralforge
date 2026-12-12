"""Every kind of model there is: how it is built, its code, and a way to add your own."""
from __future__ import annotations

from PySide6.QtCore import QFile, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QHBoxLayout, QListWidget, QListWidgetItem, QMenu, QMessageBox, QTabWidget, QToolButton, QVBoxLayout, QWidget

from ..architectures import KINDS, Architecture, find
from ..layers import EXAMPLE, NAMED
from ..papers import models_in_use
from ..try_model import OUTPUTS, Trial, try_model
from ..workspace import Workspace
from .background import in_background
from .code_view import CodeView
from .theme import icon, theme
from .widgets import button, colour, fill, label, simple_table

ID = Qt.ItemDataRole.UserRole


class ModelsPage(QWidget):
    add = Signal()
    edit = Signal(object)  # an Architecture
    train = Signal(str, str)  # the kind of data, the model
    changed = Signal()

    def __init__(self, workspace: Workspace):
        super().__init__()
        self._workspace = workspace
        self._every: dict[str, Architecture] = {}
        self._trials: dict[tuple, Trial | None] = {}  # None while it is being tried

        self._list = QListWidget()
        self._list.setFixedWidth(220)
        self._list.setAccessibleName("Models")
        self._list.currentItemChanged.connect(lambda: self._show())
        self._problems = label(muted=True, wrap=True)
        side = QVBoxLayout()
        side.addWidget(button("Add a model…", self.add.emit))
        side.addSpacing(8)
        side.addWidget(self._list, 1)
        side.addWidget(self._problems)

        self._title = label(size=3, bold=True)
        self._reads = label(muted=True)
        self._about = label(wrap=True)
        self._train = button("Train with it", lambda: self.train.emit(self._current.reads[0], self._current.id), kind="primary")
        self._change = button("", lambda: self.edit.emit(self._current))
        self._more = QToolButton()
        self._more.setToolTip("More")
        self._more.setAccessibleName("More")
        self._more.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self)
        menu.addAction("Show its file", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._current.path.parent))))
        self._delete = menu.addAction("Move to the Recycle Bin", self._move_to_bin)
        self._more.setMenu(menu)
        head = QHBoxLayout()
        head.addWidget(self._title, 1)
        for widget in (self._change, self._train, self._more):
            head.addWidget(widget)

        self._layers = simple_table("Part", "Kind", "Parameters", "What comes out")
        self._says = label(muted=True, wrap=True)
        structure = QWidget()
        column = QVBoxLayout(structure)
        column.setContentsMargins(0, 10, 0, 0)
        column.addWidget(self._says)
        column.addWidget(self._layers, 1)
        self._code = CodeView()
        self._settings = simple_table("Setting", "Usually", "What it does")
        self._tabs = QTabWidget()
        self._tabs.setDocumentMode(True)
        for tab, name in ((structure, "Layers"), (self._code, "Code"), (self._settings, "Settings")):
            self._tabs.addTab(tab, name)
        detail = QVBoxLayout()
        detail.setSpacing(6)
        detail.addLayout(head)
        detail.addWidget(self._reads)
        detail.addWidget(self._about)
        detail.addSpacing(6)
        detail.addWidget(self._tabs, 1)
        body = QHBoxLayout()
        body.setSpacing(24)
        body.addLayout(side)
        body.addLayout(detail, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(32, 24, 20, 16)
        layout.setSpacing(12)
        layout.addWidget(label("Models", size=9, bold=True))
        layout.addWidget(label("The kinds of neural network you can train. Add any other by describing it, stacking layers, or pasting PyTorch code.",
                               muted=True, wrap=True))
        layout.addLayout(body, 1)

    @property
    def _current(self) -> Architecture | None:
        item = self._list.currentItem()
        return self._every.get(item.data(ID)) if item else None

    def reload(self, select: str = "") -> None:
        select = select or (self._current.id if self._current else "")
        self._every, problems = find()
        self._problems.setText("\n".join(problems))
        self._problems.setVisible(bool(problems))
        self._list.blockSignals(True)
        self._list.clear()
        for title, members in (("Yours", [a for a in self._every.values() if a.own]), ("Built in", [a for a in self._every.values() if not a.own])):
            if not members:
                continue
            heading = QListWidgetItem(title, self._list)
            heading.setFlags(Qt.ItemFlag.NoItemFlags)
            for a in sorted(members, key=lambda a: a.title.lower()):
                item = QListWidgetItem(a.title, self._list)
                item.setData(ID, a.id)
                if a.id == select:
                    self._list.setCurrentItem(item)
        if not self._current:
            self._list.setCurrentRow(1)
        self._list.blockSignals(False)
        self._show()

    def restyle(self) -> None:
        self._more.setIcon(icon("more"))
        self._code.restyle()

    def _show(self) -> None:
        a = self._current
        if not a:
            return
        used = a.own and a.id in models_in_use(self._workspace)
        self._title.setText(a.title)
        self._reads.setText(f"For {_listed([KINDS[k].lower() for k in a.reads])}")
        self._about.setText(a.about)
        self._about.setVisible(bool(a.about))
        self._change.setText("Change" if a.own and not used else "Copy and change")
        self._delete.setEnabled(a.own and not used)
        self._delete.setText("Move to the Recycle Bin" + ("  (it has been used)" if used else ""))
        self._code.show_code(a.code)
        self._code.verticalScrollBar().setValue(0)
        fill(self._settings, [(p.name, str(p.default), p.help) for p in a.parameters])
        self._show_trial(a)

    def _show_trial(self, a: Architecture) -> None:
        kind, key = a.reads[0], (a.id, a.path.stat().st_mtime_ns)
        if key not in self._trials:
            self._trials[key] = None

            def keep(trial: Trial) -> None:
                self._trials[key] = trial
                if self._current and self._current.id == a.id:
                    self._show_trial(a)
            in_background(lambda: try_model(a.path, kind), keep, lambda problem: keep(Trial(problem)))
        trial = self._trials[key]
        colour(self._says, theme().problem if trial and trial.problem else theme().muted)
        self._says.setText("Trying it…" if not trial else trial.problem or _size_of(trial, kind))
        fill(self._layers, [(name, what, count, gives) for name, what, gives, count in trial.layers] if trial else [])

    def _move_to_bin(self) -> None:
        a = self._current
        answer = QMessageBox.question(self, "Move to the Recycle Bin?", f"Move the model {a.title!r} to the Recycle Bin?",
                                      QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        if answer != QMessageBox.StandardButton.Yes:
            return
        for path in (a.path, a.layers_file):
            if path.exists() and not QFile.moveToTrash(str(path)):
                QMessageBox.warning(self, "NeuralForge", f"Windows couldn't move {path.name}. It may be open in another program.")
                return
        self.changed.emit()
        self.reload()


def _size_of(trial: Trial, kind: str) -> str:
    shape = ", ".join(f"{size} {name}" for name, size in zip(NAMED[kind], EXAMPLE[kind]))
    return f"{trial.parameters:,} parameters for data with {shape}, and {OUTPUTS} classes. The sizes follow your own data when you train." \
        + "".join(f"\n{w}" for w in trial.warnings)


def _listed(words: list[str]) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"
