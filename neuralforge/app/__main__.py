"""Opens the app: python -m neuralforge.app"""
from __future__ import annotations

import ctypes
import sys

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from ..workspace import Workspace
from .style import apply_style
from .window import MainWindow


def main() -> int:
    if sys.platform == "win32":
        # Gives the app its own taskbar button and icon instead of Python's.
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("NeuralForge")
    app = QApplication(sys.argv)
    app.setApplicationName("NeuralForge")
    apply_style(app)  # before any text is made, because it sets the font
    workspace = Workspace()
    window = MainWindow(workspace, QSettings(str(workspace.root / "window.ini"), QSettings.Format.IniFormat))
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
