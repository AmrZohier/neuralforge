"""Slow work away from the window's thread, so the app never freezes."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress

from PySide6.QtCore import QObject, QThreadPool, Signal

_running: set["_Task"] = set()  # keeps each task alive until it has reported back


class _Task(QObject):
    """Lives in the window's thread. Qt delivers a signal to a QObject's own methods in that object's thread, which is not
    true of plain functions, so the callbacks are called from here."""

    _done = Signal(object)
    _failed = Signal(str)

    def __init__(self, work: Callable[[], object], done: Callable, failed: Callable[[str], None]):
        super().__init__()
        self._work, self._on_done, self._on_failed = work, done, failed
        self._done.connect(self._finish)
        self._failed.connect(self._fail)

    def run(self) -> None:
        try:
            result = self._work()
        except Exception as e:  # whatever went wrong, the user should read it rather than wait forever
            report, result = self._failed, str(e) or type(e).__name__
        else:
            report = self._done
        with suppress(RuntimeError):  # the app was closed in the meantime
            report.emit(result)

    def _finish(self, result: object) -> None:
        _running.discard(self)
        self._on_done(result)

    def _fail(self, problem: str) -> None:
        _running.discard(self)
        self._on_failed(problem)


def in_background(work: Callable[[], object], done: Callable, failed: Callable[[str], None]) -> None:
    """Run `work` in a thread. One of the two callbacks then runs in the window's thread."""
    task = _Task(work, done, failed)
    _running.add(task)
    QThreadPool.globalInstance().start(task.run)
