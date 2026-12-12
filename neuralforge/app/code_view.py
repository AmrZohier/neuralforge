"""Python code on screen, coloured and, where it is allowed, editable."""
from __future__ import annotations

import re

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QSyntaxHighlighter, QTextCharFormat
from PySide6.QtWidgets import QPlainTextEdit

from .theme import theme

KEYWORDS = ("and as assert break class continue def del elif else except False finally for from global if import in is lambda None nonlocal not or pass "
            "raise return True try while with yield match case").split()
RULES = (("name", re.compile(r"(?<=\bdef )\w+|(?<=\bclass )\w+")), ("keyword", re.compile(rf"\b(?:{'|'.join(KEYWORDS)})\b")),
         ("number", re.compile(r"\b\d[\d_]*(?:\.\d+)?(?:e-?\d+)?\b")), ("text", re.compile(r"[rbfRBF]?(\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*')")),
         ("comment", re.compile(r"#.*$")))
QUOTES = re.compile(r'"""|\'\'\'')


class _Colours(QSyntaxHighlighter):
    def restyle(self) -> None:
        t = theme()
        self._looks = {}
        for name, shade, bold in (("keyword", t.tip, False), ("name", t.ink, True), ("number", t.warning, False), ("text", t.good, False), ("comment", t.muted, False)):
            look = QTextCharFormat()
            look.setForeground(QColor(shade))
            if bold:
                look.setFontWeight(QFont.Weight.Bold)
            self._looks[name] = look
        self.rehighlight()

    def highlightBlock(self, line: str) -> None:
        for name, pattern in RULES:
            for found in pattern.finditer(line):
                self.setFormat(found.start(), len(found[0]), self._looks[name])
        # Text between triple quotes can run over many lines. State 1 means a line ends inside it.
        inside, start = self.previousBlockState() == 1, 0
        for quote in QUOTES.finditer(line):
            if inside:
                self.setFormat(start, quote.end() - start, self._looks["text"])
            else:
                start = quote.start()
            inside = not inside
        if inside:
            self.setFormat(start, len(line) - start, self._looks["text"])
        self.setCurrentBlockState(1 if inside else 0)


class CodeView(QPlainTextEdit):
    def __init__(self, *, editable: bool = False):
        super().__init__()
        font = QFont("Cascadia Mono" if "Cascadia Mono" in QFontDatabase.families() else "Consolas")
        font.setPointSizeF(9.5)
        self.setFont(font)
        self.setReadOnly(not editable)
        self.setTextInteractionFlags(self.textInteractionFlags() | Qt.TextInteractionFlag.TextSelectableByKeyboard)
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.setTabStopDistance(4 * self.fontMetrics().horizontalAdvance(" "))
        self.setAccessibleName("Code")
        self._colours = _Colours(self.document())
        self._colours.restyle()

    def show_code(self, code: str, python: bool = True) -> None:
        """Replace the text, and stay at the same place when most of it is the same."""
        self._colours.setDocument(self.document() if python else None)
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap if python else QPlainTextEdit.LineWrapMode.WidgetWidth)
        if code != self.toPlainText():
            at = self.verticalScrollBar().value()
            self.setPlainText(code)
            self.verticalScrollBar().setValue(at)

    def restyle(self) -> None:
        self.blockSignals(True)  # new colours are not an edit
        self._colours.restyle()
        self.blockSignals(False)

    def keyPressEvent(self, event) -> None:
        if not self.isReadOnly() and event.key() == Qt.Key.Key_Tab and event.modifiers() == Qt.KeyboardModifier.NoModifier:
            self.insertPlainText(" " * 4)
        elif not self.isReadOnly() and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            line = self.textCursor().block().text()[:self.textCursor().positionInBlock()]
            self.insertPlainText("\n" + " " * (len(line) - len(line.lstrip()) + (4 if line.rstrip().endswith(":") else 0)))
        else:
            super().keyPressEvent(event)
