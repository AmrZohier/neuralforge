"""Registered datasets, and what is inside each one."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QListWidget, QListWidgetItem, QPushButton, QTabWidget, QVBoxLayout, QWidget

from ..data import read_table
from ..workspace import Workspace
from .widgets import fill, label, simple_table

PREVIEW_ROWS = 100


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


class _Read(QRunnable):
    """Reads a file away from the window's thread, because a big one takes seconds."""

    class Signals(QObject):
        done = Signal(str, object)

    def __init__(self, name: str, path: str):
        super().__init__()
        self.name, self.path, self.signals = name, path, self.Signals()

    def run(self) -> None:
        try:
            frame = read_table(self.path)
            result = {"rows": len(frame), "columns": describe(frame), "names": [str(c) for c in frame.columns],
                      "first": [tuple("" if pd.isna(v) else str(v) for v in row) for row in frame.head(PREVIEW_ROWS).itertuples(index=False)]}
        except Exception as e:  # any unreadable file is the user's to fix, so show why
            result = {"error": f"{type(e).__name__}: {e}" if not isinstance(e, FileNotFoundError) else "The file is no longer there"}
        self.signals.done.emit(self.name, result)


class DataPage(QWidget):
    changed = Signal()
    use = Signal(str)

    def __init__(self, workspace: Workspace):
        super().__init__()
        self._workspace = workspace
        self._read: dict[str, dict] = {}
        self._jobs: dict[str, _Read] = {}

        add = QPushButton("Add a data file…")
        add.clicked.connect(self.choose_file)
        self._list = QListWidget()
        self._list.setFixedWidth(220)
        self._list.setAccessibleName("Datasets")
        self._list.currentItemChanged.connect(lambda item: self._show(item.text() if item else ""))

        self._title = label(size=3, bold=True)
        self._about = label(muted=True, wrap=True)
        self._about.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._use = QPushButton("Train on this")
        self._use.clicked.connect(lambda: self.use.emit(self._current))
        self._remove = QPushButton("Remove from the list")
        self._remove.setToolTip("The file itself stays where it is")
        self._remove.clicked.connect(self._forget)
        self._columns = simple_table("Column", "Kind", "Missing", "Different values", "What's in it")
        self._preview = simple_table("")
        self._tabs = QTabWidget()
        self._tabs.setDocumentMode(True)
        self._tabs.addTab(self._columns, "Columns")
        self._tabs.addTab(self._preview, f"First {PREVIEW_ROWS} rows")

        head = QHBoxLayout()
        head.addWidget(self._title, 1)
        head.addWidget(self._use)
        head.addWidget(self._remove)
        detail = QVBoxLayout()
        detail.addLayout(head)
        detail.addWidget(self._about)
        detail.addWidget(self._tabs, 1)
        side = QVBoxLayout()
        side.addWidget(add)
        side.addWidget(self._list, 1)
        body = QHBoxLayout()
        body.setSpacing(24)
        body.addLayout(side)
        body.addLayout(detail, 1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 20, 16, 16)
        layout.setSpacing(12)
        layout.addWidget(label("Data", size=8, bold=True))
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

    def add(self, path: Path) -> None:
        try:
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
        self._title.setText(name or "No data yet")
        if not name:
            self._about.setText("Add a CSV, TSV or Parquet file, or drop one onto this window. Each row should be one example, and each "
                                "column one thing you know about it.")
            return
        path = self._workspace.datasets[name]
        result = self._read.get(name)
        if result is None:
            self._about.setText(f"{path}\nReading…")
            fill(self._columns, [])
            fill(self._preview, [])
            if name not in self._jobs:
                job = self._jobs[name] = _Read(name, path)
                job.setAutoDelete(False)
                job.signals.done.connect(self._finished_reading)
                QThreadPool.globalInstance().start(job)
        elif "error" in result:
            self._tabs.hide()
            self._use.hide()
            self._about.setText(f"{path}\nCan't read this file. {result['error']}")
        else:
            self._about.setText(f"{path}\n{result['rows']:,} rows, {len(result['names'])} columns")
            fill(self._columns, result["columns"])
            self._preview.setColumnCount(len(result["names"]))
            self._preview.setHorizontalHeaderLabels(result["names"])
            fill(self._preview, result["first"])

    def _finished_reading(self, name: str, result: dict) -> None:
        self._jobs.pop(name, None)
        self._read[name] = result
        if name == self._current:
            self._show(name)
