"""Registered datasets, and what is inside each one."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QIcon, QImageReader, QPixmap
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QListWidget, QListWidgetItem, QMenu, QTabWidget, QVBoxLayout, QWidget

from ..data import read_table
from ..image_data import find_images
from ..samples import make_demand, make_shapes
from ..workspace import Workspace
from .background import in_background
from .widgets import button, fill, label, simple_table

PREVIEW_ROWS = 100
EXAMPLES, THUMB = 40, 96  # of images


def describe(frame: pd.DataFrame) -> list[tuple[str, ...]]:
    """One row per column: name, kind, gaps, different values, and what is typical."""
    rows = []
    for name in frame.columns:
        column = frame[name]
        missing = column.isna().mean()
        numeric = pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column)
        different = column.nunique()
        if different == 0:
            typical = "Empty"
        elif numeric and different > 20:
            typical = f"{column.min():.4g} to {column.max():.4g}, average {column.mean():.4g}"
        else:
            shares = column.value_counts(normalize=True).head(4)
            typical = ",  ".join(f"{value} {share:.0%}" for value, share in shares.items())
            if different > 4:
                typical += f"  and {different - 4:,} more"
        rows.append((str(name), "Number" if numeric else "Category", f"{missing:.1%}" if missing else "None", f"{different:,}", typical))
    return rows


def _look_inside(folder: Path) -> dict:
    """The classes of a folder of images, and a few examples of each."""
    ready = next((folder / n for n in ("train", "training") if (folder / n).is_dir()), folder)
    classes, files, labels = find_images(ready)
    counts = [labels.count(i) for i in range(len(classes))]
    examples = []
    for i, name in enumerate(classes[:EXAMPLES]):
        for path in [f for f, label in zip(files, labels) if label == i][:max(2, EXAMPLES // len(classes))]:
            image = QImageReader(str(path))
            image.setAutoTransform(True)
            size = image.size()
            if size.isValid():
                image.setScaledSize(size.scaled(THUMB, THUMB, Qt.AspectRatioMode.KeepAspectRatio))
            examples.append((name, image.read()))
    return {"images": len(files), "classes": [(c, f"{n:,}", f"{n / len(files):.0%}") for c, n in zip(classes, counts)], "examples": examples}


def _look_at(path: str) -> dict:
    if Path(path).is_dir():
        return _look_inside(Path(path))
    try:
        frame = read_table(path)
    except FileNotFoundError:
        raise FileNotFoundError("The file is no longer there") from None
    return {"rows": len(frame), "columns": describe(frame), "names": [str(c) for c in frame.columns],
            "first": [tuple("" if pd.isna(v) else str(v) for v in row) for row in frame.head(PREVIEW_ROWS).itertuples(index=False)]}


class DataPage(QWidget):
    changed = Signal()
    use = Signal(str, str)  # the dataset, and the kind of problem

    def __init__(self, workspace: Workspace):
        super().__init__()
        self._workspace = workspace
        self._read: dict[str, dict] = {}
        self._reading: set[str] = set()

        add = button("Add a data file…", self.choose_file)
        add_images = button("Add a folder of images…", self.choose_folder, tip="Each subfolder should hold the images of one class")
        self._samples = button("Add sample data", kind="quiet", tip="Made on this computer, to try a kind of model before you have data for it")
        menu = QMenu(self)
        menu.addAction("Images of four shapes", lambda: self._add_sample("Shapes", lambda: make_shapes(self._workspace.root / "samples" / "Shapes")))
        menu.addAction("Hourly electricity demand", lambda: self._add_sample("Demand", lambda: make_demand(self._workspace.root / "samples" / "Demand.csv")))
        self._samples.setMenu(menu)
        self._list = QListWidget()
        self._list.setFixedWidth(220)
        self._list.setAccessibleName("Datasets")
        self._list.currentItemChanged.connect(lambda item: self._show(item.text() if item else ""))

        self._title = label(size=3, bold=True)
        self._about = label(muted=True, wrap=True)
        self._about.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._use = button("Train on this", lambda: self.use.emit(self._current, "images" if self._is_images else "table"), kind="primary")
        self._use_series = button("Forecast with it", lambda: self.use.emit(self._current, "series"), tip="For rows that follow each other in time")
        self._remove = button("Remove from the list", self._forget, kind="quiet", tip="The file itself stays where it is")
        self._columns = simple_table("Column", "Kind", "Missing", "Different values", "What's in it")
        self._preview = simple_table("")
        self._tabs = QTabWidget()
        self._tabs.setDocumentMode(True)
        self._classes = simple_table("Class", "Images", "Share")
        self._examples = QListWidget()
        self._examples.setViewMode(QListWidget.ViewMode.IconMode)
        self._examples.setResizeMode(QListWidget.ResizeMode.Adjust)
        self._examples.setMovement(QListWidget.Movement.Static)
        self._examples.setIconSize(QSize(THUMB, THUMB))
        self._examples.setGridSize(QSize(THUMB + 28, THUMB + 40))
        self._examples.setAccessibleName("Examples")
        self._tabs.addTab(self._columns, "Columns")
        self._tabs.addTab(self._preview, f"First {PREVIEW_ROWS} rows")
        self._tabs.addTab(self._examples, "Examples")
        self._tabs.addTab(self._classes, "Classes")

        head = QHBoxLayout()
        head.addWidget(self._title, 1)
        head.addWidget(self._use_series)
        head.addWidget(self._use)
        head.addWidget(self._remove)
        detail = QVBoxLayout()
        detail.addLayout(head)
        detail.addWidget(self._about)
        detail.addWidget(self._tabs, 1)
        side = QVBoxLayout()
        side.addWidget(add)
        side.addWidget(add_images)
        side.addSpacing(8)
        side.addWidget(self._list, 1)
        side.addWidget(self._samples)
        body = QHBoxLayout()
        body.setSpacing(24)
        body.addLayout(side)
        body.addLayout(detail, 1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(32, 24, 20, 16)
        layout.setSpacing(12)
        layout.addWidget(label("Data", size=9, bold=True))
        layout.addWidget(label("Files are listed here once and stay where they are. Every run records which file it used, and a "
                               "fingerprint of its contents.", muted=True, wrap=True))
        layout.addLayout(body, 1)
        self.reload()

    @property
    def _current(self) -> str:
        item = self._list.currentItem()
        return item.text() if item else ""

    def reload(self, select: str = "") -> None:
        select = select or self._current
        self._list.clear()
        for name in self._workspace.datasets:
            QListWidgetItem(name, self._list)
        found = self._list.findItems(select, Qt.MatchFlag.MatchExactly)
        if self._list.count():
            self._list.setCurrentItem(found[0] if found else self._list.item(0))
        else:
            self._show("")

    def choose_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Add a data file", "", "Tables (*.csv *.tsv *.txt *.parquet)")
        if path:
            self.add(Path(path))

    def choose_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Add a folder with one subfolder for each class")
        if path:
            self.add(Path(path))

    def _add_sample(self, name: str, make: Callable[[], Path]) -> None:
        def ready(path: Path) -> None:
            self._samples.setEnabled(True)
            self.add(path)

        def failed(problem: str) -> None:
            self._samples.setEnabled(True)
            self._about.setText(f"The sample couldn't be made. {problem}")
        if name in self._workspace.datasets:
            self.reload(select=name)
            return
        self._samples.setEnabled(False)
        in_background(make, ready, failed)

    @property
    def _is_images(self) -> bool:
        return self._current in self._workspace.datasets_of("images")

    def add(self, path: Path) -> None:
        try:
            if path.is_dir():
                find_images(next((path / n for n in ("train", "training") if (path / n).is_dir()), path))
            else:
                read_table(path, rows=5)
            name = self._workspace.add_dataset(path)
        except (OSError, ValueError) as e:
            self._about.setText(f"Can't add {path.name}: {e}")
            return
        self._read.pop(name, None)
        self.reload(select=name)
        self.changed.emit()

    def _forget(self) -> None:
        self._workspace.remove_dataset(self._current)
        self.reload()
        self.changed.emit()

    def _show(self, name: str) -> None:
        for widget in (self._use, self._remove, self._tabs):
            widget.setVisible(bool(name))
        images = bool(name) and self._is_images
        self._use_series.setVisible(bool(name) and not images)
        for i in range(self._tabs.count()):
            self._tabs.setTabVisible(i, (self._tabs.widget(i) in (self._examples, self._classes)) == images)
        self._title.setText(name or "No data yet")
        if not name:
            self._about.setText("Add a CSV, TSV or Parquet file with one example in each row, or a folder of images with one subfolder for each "
                                "class. You can also drop them onto this window. No data yet? Add sample data at the bottom left.")
            return
        path = self._workspace.datasets[name]
        result = self._read.get(name)
        if result is None:
            self._about.setText(f"{path}\nReading…")
            fill(self._columns, [])
            fill(self._preview, [])
            fill(self._classes, [])
            self._examples.clear()
            if name not in self._reading:
                self._reading.add(name)
                in_background(lambda: _look_at(path), lambda found: self._finished_reading(name, found),
                              lambda problem: self._finished_reading(name, {"error": problem}))
        elif "error" in result:
            self._tabs.hide()
            self._use.hide()
            self._use_series.hide()
            self._about.setText(f"{path}\nCan't read it. {result['error']}")
        elif "images" in result:
            self._about.setText(f"{path}\n{result['images']:,} images, {len(result['classes'])} classes")
            fill(self._classes, result["classes"])
            self._examples.clear()
            for words, image in result["examples"]:
                QListWidgetItem(QIcon(QPixmap.fromImage(image)), words, self._examples)
        else:
            self._about.setText(f"{path}\n{result['rows']:,} rows, {len(result['names'])} columns")
            fill(self._columns, result["columns"])
            self._preview.setColumnCount(len(result["names"]))
            self._preview.setHorizontalHeaderLabels(result["names"])
            fill(self._preview, result["first"])

    def _finished_reading(self, name: str, result: dict) -> None:
        self._reading.discard(name)
        self._read[name] = result
        if name == self._current:
            self._show(name)
