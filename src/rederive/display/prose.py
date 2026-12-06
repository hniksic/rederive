"""Laying out styled text on the rows of a terminal.

Unlike an expression, prose is wrapped: words fill a row up to the width and the rest
goes on the next. A paragraph keeps its layout as far as a terminal can: each tab
advances to the next tab stop, `TAB` columns apart, and the first tab of a line short
of the paragraph's indent goes there; every line starts at the indent, the first one
`hang` stops further left; a bullet item has its bullet where the first line starts and
its text where the others do; and a centered or right-aligned row is moved across. A
line break inside a paragraph starts a row at the indent, and an empty paragraph is an
empty row.

A word longer than a row is broken where the row ends. Blanks where a row is broken
are dropped, but those a paragraph or a line break starts with are kept, as an author
indents with them. Raised and lowered text is written in Unicode's superscript and
subscript characters where all of it has them; otherwise it stays on the line.

The layout keeps each run's style for the caller to draw; it chooses no colors.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rederive.model.prose import PLAIN, Align, Paragraph, Prose, Script, Style

#: Columns between tab stops: Derive's stops are half an inch apart, about six
#: characters of its fonts.
TAB = 6

#: What a bullet item's bullet is drawn as.
BULLET = "•"

#: Columns a pane leaves left of prose, where it marks highlighted prose.
MARGIN = 2


#: Pieces of a run's text: blanks, a tab, a line break, or anything else.
_PIECE = re.compile(r"( +)|(\t)|(\n)|([^ \t\n]+)")

_SUPERSCRIPTS = str.maketrans(
    "0123456789+-=()ni", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ"
)
_SUBSCRIPTS = str.maketrans("0123456789+-=()", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎")
_RAISED = {Script.SUPER: _SUPERSCRIPTS, Script.SUB: _SUBSCRIPTS}


@dataclass(frozen=True)
class Span:
    """A run of a row, from `start` up to `end`, in `style`."""

    start: int
    end: int
    style: Style


@dataclass(frozen=True)
class ProseLayout:
    """Prose on rows: each row's text, and the styled spans of it.

    Columns between spans are blanks, which have no style.
    """

    lines: tuple[str, ...]
    spans: tuple[tuple[Span, ...], ...]

    @property
    def height(self) -> int:
        return len(self.lines)

    @property
    def width(self) -> int:
        return max((len(line) for line in self.lines), default=0)


def lay_out(text: Prose, width: int) -> ProseLayout:
    """`text` on rows of at most `width` columns, a word too long for one aside."""
    width = max(1, width)
    rows: list[list[tuple[int, str, Style]]] = []
    for paragraph in text.paragraphs:
        rows.extend(_Rows(paragraph, width).rows)
    lines = []
    spans = []
    for row in rows:
        line = ""
        placed = []
        for column, piece, style in row:
            line = line.ljust(column) + piece
            placed.append(Span(column, column + len(piece), style))
        lines.append(line)
        spans.append(tuple(placed))
    return ProseLayout(tuple(lines), tuple(spans))


class _Rows:
    """The rows of one paragraph, each a list of pieces: column, text and style."""

    def __init__(self, paragraph: Paragraph, width: int) -> None:
        self.width = width
        self.align = paragraph.align
        # An indent never takes more than half the row.
        self.indent = min(paragraph.indent * TAB, width // 2)
        first = min(max(0, paragraph.indent - paragraph.hang) * TAB, self.indent)
        self.rows: list[list[tuple[int, str, Style]]] = []
        self.row: list[tuple[int, str, Style]] = []
        #: Where the row's text starts, where the next piece goes, and the blanks
        #: waiting to be placed before it.
        self.start = self.column = first
        self.blanks: list[tuple[str, Style]] = []
        #: Whether the row holds anything yet, and whether it was started by a wrap,
        #: whose leading blanks are dropped.
        self.filled = False
        self.wrapped = False
        if paragraph.bullet:
            self.row.append((first, BULLET, PLAIN))
            self.indent = max(self.indent, first + len(BULLET) + 1)
            self.column = self.indent
            self.filled = True
        for word in _words(paragraph):
            self._place(word)
        self._end()

    def _place(self, word: list[tuple[str, Style]]) -> None:
        text = word[0][0]
        if text == "\n":
            self._end()
            self._begin(wrapped=False)
        elif text == "\t":
            self.blanks = []
            stop = self.indent if self.column < self.indent else _next_stop(self.column)
            if stop >= self.width:
                # A tab past the end of the row goes to the start of the next, and
                # one that starts a row goes nowhere.
                if self.filled:
                    self._end()
                    self._begin(wrapped=True)
                stop = self.column
            self.column = stop
            self.filled = True
        elif text.startswith(" "):
            if self.filled or not self.wrapped:
                self.blanks.append(word[0])
        else:
            self._word(word)

    def _word(self, word: list[tuple[str, Style]]) -> None:
        length = sum(len(text) for text, _ in word)
        blanks = sum(len(text) for text, _ in self.blanks)
        if self.filled and self.column + blanks + length > self.width:
            self._end()
            self._begin(wrapped=True)
        for text, style in self.blanks:
            self.row.append((self.column, text, style))
            self.column += len(text)
        self.blanks = []
        for text, style in word:
            while self.column + len(text) > self.width:
                room = self.width - self.column
                if room <= 0 and not self.row:
                    # Not even a character fits after the indent.
                    break
                if room > 0:
                    self.row.append((self.column, text[:room], style))
                    text = text[room:]
                self._end()
                self._begin(wrapped=True)
            self.row.append((self.column, text, style))
            self.column += len(text)
            self.filled = True

    def _begin(self, wrapped: bool) -> None:
        self.start = self.column = self.indent
        self.blanks = []
        self.filled = False
        self.wrapped = wrapped

    def _end(self) -> None:
        """End the row, moving it across if the paragraph is not aligned left."""
        row = self.row
        if row and self.align is not Align.LEFT:
            begin = row[0][0]
            end = max(column + len(text) for column, text, _ in row)
            if self.align is Align.CENTER:
                room = self.width - self.start
                shift = self.start + (room - (end - begin)) // 2 - begin
            else:
                shift = self.width - end
            if shift > 0:
                row = [(column + shift, text, style) for column, text, style in row]
        self.rows.append(row)
        self.row = []


def _next_stop(column: int) -> int:
    return (column // TAB + 1) * TAB


def _words(paragraph: Paragraph) -> list[list[tuple[str, Style]]]:
    """The paragraph's text as words, each its pieces in their styles: blanks, a tab, a
    line break, or a word, which may change style within it, as `x²` does."""
    words: list[list[tuple[str, Style]]] = []
    joining = False
    for run in paragraph.runs:
        text = run.text
        if run.style.script is not Script.NONE:
            raised = text.translate(_RAISED[run.style.script])
            if all(after != before for after, before in zip(raised, text, strict=True)):
                text = raised
        for found in _PIECE.finditer(text):
            piece = found.group()
            if found.group(4) is not None:
                if joining:
                    words[-1].append((piece, run.style))
                else:
                    words.append([(piece, run.style)])
                joining = True
            else:
                words.append([(piece, run.style)])
                joining = False
    return words
