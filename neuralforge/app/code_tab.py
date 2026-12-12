"""The code behind a model: a project of its own, to read here and to save anywhere."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget

from ..compare import Method
from ..project import Project, folder_for, project_of, save
from ..recipe import Recipe
from .background import in_background
from .code_view import CodeView
from .theme import theme
from .widgets import button, colour, label

PATH = Qt.ItemDataRole.UserRole
TOO_LONG = 200_000  # characters; such a file is data, not something to read


class CodeTab(QWidget):
    def __init__(self, recipes: dict[str, type[Recipe]]):
        super().__init__()
        self._recipes = recipes
        self._method: Method | None = None
        self._project: Project | None = None
        self._shown_for = ""
        self._says = label("Everything needed to train this model again, as a project that runs without this app.", muted=True, wrap=True)
        self._save = button("Save as a project…", self._choose_folder)
        head = QHBoxLayout()
        head.addWidget(self._says, 1)
        head.addWidget(self._save)
        self._tree = QTreeWidget()
        self._tree.setHeaderHidden(True)
        self._tree.setFixedWidth(210)
        self._tree.setIndentation(14)
        self._tree.setAccessibleName("Files of the project")
        self._tree.currentItemChanged.connect(lambda item: self._open(item))
        self._code = CodeView()
        body = QHBoxLayout()
        body.setSpacing(12)
        body.addWidget(self._tree)
        body.addWidget(self._code, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(10)
        layout.addLayout(head)
        layout.addLayout(body, 1)

    def show_method(self, method: Method) -> None:
        """Does nothing when nothing changed since last time."""
        version = f"{method.key} {sorted(r.id for r in method.finished)}"
        if version == self._shown_for:
            return
        self._method, self._shown_for = method, version
        at = self._tree.currentItem().data(0, PATH) if self._tree.currentItem() else ""
        self._tree.clear()
        try:
            self._project = project_of([method], method.name, self._recipes)
        except (KeyError, OSError, ValueError) as e:
            self._project = None
            self._code.show_code("")
            self._say(f"The code can't be shown: {e}", bad=True)
            self._save.setEnabled(False)
            return
        self._save.setEnabled(True)
        self._fill_tree()
        self._select(at if at in self._project.files else _most_interesting(self._project))

    def restyle(self) -> None:
        self._code.restyle()

    def _fill_tree(self) -> None:
        folders: dict[str, QTreeWidgetItem] = {}

        def folder_of(path: str) -> QTreeWidgetItem:
            parent, _, _ = path.rpartition("/")
            if not parent:
                return self._tree.invisibleRootItem()
            if parent not in folders:
                folders[parent] = QTreeWidgetItem(folder_of(parent), [parent.rpartition("/")[2]])
                folders[parent].setFlags(Qt.ItemFlag.ItemIsEnabled)
            return folders[parent]
        for path in sorted(self._project.files, key=_folders_first):
            QTreeWidgetItem(folder_of(path), [path.rpartition("/")[2]]).setData(0, PATH, path)
        for name in ("models", "data", "ncm"):
            if name in folders:
                folders[name].setExpanded(True)

    def _select(self, path: str) -> None:
        for item in self._tree.findItems("*", Qt.MatchFlag.MatchWildcard | Qt.MatchFlag.MatchRecursive):
            if item.data(0, PATH) == path:
                self._tree.setCurrentItem(item)

    def _open(self, item: QTreeWidgetItem | None) -> None:
        path = item.data(0, PATH) if item else None
        if path:
            text = self._project.files[path]
            self._code.show_code(text if len(text) < TOO_LONG else text[:TOO_LONG] + "\n…", python=path.endswith(".py"))
            self._code.verticalScrollBar().setValue(0)

    def _choose_folder(self) -> None:
        parent = QFileDialog.getExistingDirectory(self, "Where should the project go?")
        if parent:
            self.save_in(Path(parent))

    def save_in(self, parent: Path) -> None:
        project, folder = self._project, folder_for(parent, self._project.title)
        self._save.setEnabled(False)
        self._say("Saving the project, and running it once to check it…")

        def saved(problem: str) -> None:
            self._save.setEnabled(True)
            self._say(f"Saved in {folder}, but its code didn't run: {problem}" if problem else f"Saved in {folder}. Its code was run once and works.", bad=bool(problem))
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

        def failed(problem: str) -> None:
            self._save.setEnabled(True)
            self._say(f"The project couldn't be saved: {problem}", bad=True)
        in_background(lambda: save(project, folder), saved, failed)

    def _say(self, words: str, bad: bool = False) -> None:
        self._says.setText(words)
        colour(self._says, theme().problem if bad else theme().muted)


def _folders_first(path: str) -> list[tuple[bool, str]]:
    *folders, name = path.split("/")
    return [*((False, f) for f in folders), (True, name)]


def _most_interesting(project: Project) -> str:
    """The file to open first: the model itself."""
    return next((p for p in project.files if p.startswith("models/") and not p.endswith(("inputs.py", "__init__.py"))),
                "ncm/generator.py" if "ncm/generator.py" in project.files else "recipe.py")
