"""Printing the worksheet: the pages Transfer Print prints, and the PDF document of
them it writes.

The page shows the worksheet as the screen does, in the screen's own font: each entry
with its label left of it, on the row the screen puts it on, and the expression drawn
as the screen draws it, in rows of characters. The pieces of built-up delimiters and
the box drawing, fraction bars among them, are drawn as lines rather than taken from the
font (see `glyphs.SHAPES`), so they join where the screen's may not.

What the screen does that a page can't is scroll, so an expression wider than the page
is broken into lines as Derive 6 breaks one (see `display.wrapping`), each continued
line indented under the first. A built-up form too wide for the page, such as a
fraction, is drawn linearly so that it can be broken too, and a part with no place to
break, such as a long number, is broken where the line ends, which then ends in `~`.
Everything is drawn in the one type size, and nothing is cut off.

An entry's annotation, unless the print options leave it out, is drawn in gray at the
right edge, on the label's row if the expression leaves room there and on a row of its
own above it if not. Prose is wrapped to the width of the page, in its styles, with bold
and italics made from the one font (see `pdf`).

Entries are separated by a blank row, as on the screen. A page breaks between entries,
or between the lines of a broken expression, and inside a line only when it is taller
than a page: then each page holds as many of its rows as fit, ending at a row with
nothing on it but the sides of delimiters where there is one in the page's lower half,
such as the blank row between two rows of a matrix. Each page has its number at the
foot.

The page follows the print options: the paper, its orientation, and the type size.
The type is 10 points unless they say otherwise, at which a row of an A4 page with
three-quarter-inch margins holds 80 columns, the width of a DOS screen.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import cache
from importlib import resources

from rederive.display import DisplayOptions, glyphs, wrap
from rederive.display.prose import lay_out
from rederive.model import pdf
from rederive.model.expr import Node
from rederive.model.prose import Prose, Style

SUFFIX = ".pdf"
MEDIA_TYPE = "application/pdf"

#: The paper sizes, in points.
PAPERS: dict[str, tuple[float, float]] = {
    "A4": (595.276, 841.89),
    "Letter": (612.0, 792.0),
}

#: The margin on every side, in points: three quarters of an inch.
MARGIN = 54.0

#: The type size, in points, unless the print options say otherwise.
SIZE = 10

#: Minimum width of the label field, as on the screen.
LABEL = 5

#: The color of an annotation and of the page numbers.
GRAY = (0.45, 0.45, 0.45)

#: Shapes for characters the font lacks, drawn as `glyphs.SHAPES` are.
_MISSING = {"⊻": "M.22,.3 L.5,.68 L.78,.3 M.22,.8 L.78,.8"}


_ITALIC = pdf.Ink(italic=True)

#: What a row of an expression may hold and still count as blank, a place for a page to
#: break: the sides of delimiters, which go on through the rows around it.
_SIDES = frozenset(
    {glyphs.INTEGRAL[1]}
    | {
        piece
        for fence in (glyphs.PARENS, glyphs.BRACKETS, glyphs.BRACES, glyphs.RAILS)
        for piece in (fence.left[1], fence.right[1])
    }
)


@cache
def _font() -> pdf.Font:
    fonts = resources.files("rederive.model") / "fonts"
    return pdf.Font((fonts / "DejaVuSansMono.ttf").read_bytes(), "DejaVuSansMono")


@dataclass(frozen=True)
class Page:
    """The page the print options describe: the paper, whether it is turned on its
    side, and the type size in points."""

    paper: str = "A4"
    landscape: bool = False
    size: int = SIZE

    @property
    def dimensions(self) -> tuple[float, float]:
        """The page's width and height, in points."""
        width, height = PAPERS[self.paper]
        return (height, width) if self.landscape else (width, height)


#: An expression's number, annotation, tree, display options and whether to center it.
Expression = tuple[int, str | None, Node, DisplayOptions, bool]


def pages(entries: Iterable[Expression | Prose], page: Page = Page()) -> list[pdf.Page]:
    """The pages that show `entries` on pages like `page`."""
    sheet = _Sheet(_font(), page)
    for entry in entries:
        if isinstance(entry, Prose):
            sheet.prose(entry)
        else:
            sheet.entry(*entry)
    return sheet.finish()


def document(drawn: list[pdf.Page], title: str | None = None) -> bytes:
    """The PDF document of `drawn`, pages that `pages` made."""
    return pdf.document(drawn, _font(), title)


def write(
    entries: Iterable[Expression | Prose],
    page: Page = Page(),
    title: str | None = None,
) -> bytes:
    """The PDF document of `entries`, as `pages` lays them out."""
    return document(pages(entries, page), title)


class _Sheet:
    """The pages being filled, and where the next thing goes."""

    def __init__(self, font: pdf.Font, page: Page) -> None:
        self.font = font
        self.width, self.height = page.dimensions
        self.size = float(page.size)
        em = self.size / font.units
        self.advance = font.advances[font.glyph(" ")] * em
        self.ascent = font.ascender * em
        self.pitch = (font.ascender - font.descender) * em
        self.line = font.bounds(font.glyph("│"))
        self.stroke = (self.line[2] - self.line[0]) * em
        self.left = MARGIN
        self.columns = int((self.width - 2 * MARGIN) // self.advance)
        self.room = self.height - 2 * MARGIN
        self.pages: list[pdf.Page] = []
        #: Where the next thing goes down from: its top, in points from the bottom.
        self.y = 0.0
        #: Whether anything is on the current page yet.
        self.filled = False

    # -- what is printed -----------------------------------------------------------

    def entry(
        self,
        number: int,
        annotation: str | None,
        node: Node,
        options: DisplayOptions,
        centered: bool,
    ) -> None:
        label = f"#{number}:"
        indent = max(LABEL, len(label) + 1)
        room = self.columns - indent
        lines = wrap(node, options, room)
        if centered and len(lines) == 1:
            indent += max(0, room - lines[0].width) // 2
        note = annotation[: self.columns] if annotation else ""
        alongside = bool(note) and (
            indent + min(lines[0].width, room) + 2 + len(note) <= self.columns
        )
        gap = self.pitch
        if note and not alongside:
            top = self._place(self.pitch, gap)
            self._note(note, top - self.ascent)
            gap = 0.0
        previous = None
        for line in lines:
            if previous is not None:
                tall = previous.height > 1 or line.height > 1
                gap = self.pitch if tall else 0.0
            x = self.left + (indent + line.indent) * self.advance
            middle = line.height // 2
            for start, end, top in self._pieces(line.rows, gap):
                self._rows(line.rows[start:end], x, top)
                if previous is None and start <= middle < end:
                    baseline = top - (middle - start) * self.pitch - self.ascent
                    self._text(label, self.left, baseline, [pdf.PLAIN] * len(label))
                    if alongside:
                        self._note(note, baseline)
            previous = line

    def prose(self, text: Prose) -> None:
        laid = lay_out(text, self.columns)
        gap = self.pitch
        for line, spans in zip(laid.lines, laid.spans, strict=True):
            top = self._place(self.pitch, gap)
            gap = 0.0
            inks = [pdf.PLAIN] * len(line)
            for span in spans:
                inks[span.start : span.end] = [_ink(span.style)] * (span.end - span.start)
            baseline = top - self.ascent
            self._text(line, self.left, baseline, inks)
            for span in spans:
                if span.style.underline:
                    self._underline(span.start, span.end, baseline, inks[span.start])

    def finish(self) -> list[pdf.Page]:
        """The pages, numbered."""
        if not self.pages:
            self._page()
        size = 0.8 * self.size
        for number, page in enumerate(self.pages, 1):
            shown = str(number)
            x = (self.width - len(shown) * self.advance * 0.8) / 2
            digits = [self.font.glyph(each) for each in shown]
            page.text(x, MARGIN / 2, size, digits, pdf.Ink(GRAY))
        return self.pages

    # -- placing -------------------------------------------------------------------

    def _place(self, height: float, gap: float) -> float:
        """Make room for `height` points after `gap`, on a new page if this one is too
        full, and return where its top is."""
        if not self.pages or (self.filled and self.y - gap - height < MARGIN):
            self._page()
        elif self.filled:
            self.y -= gap
        top = self.y
        self.y -= height
        self.filled = True
        return top

    def _pieces(
        self, rows: tuple[str, ...], gap: float
    ) -> Iterator[tuple[int, int, float]]:
        """Make room for `rows` after `gap`, and yield the start and end of each piece
        of them on a page, and where its top is.

        The rows are one piece if they fit on a page, and broken across pages if not
        (see the module's docstring). A piece is yielded once there is room for it and
        before there is room for the next, so that it is drawn on its own page.
        """
        count = len(rows)
        if count * self.pitch <= self.room:
            yield 0, count, self._place(count * self.pitch, gap)
            return
        if not self.pages:
            self._page()
        start = 0
        while True:
            free = self.y - MARGIN - (gap if self.filled else 0.0)
            fit = int(free / self.pitch + 1e-6)
            if fit < 1:
                self._page()
                continue
            end = min(count, start + fit)
            if end < count:
                blank = [
                    index
                    for index in range(start + fit // 2, end)
                    if all(each == " " or each in _SIDES for each in rows[index])
                ]
                if blank:
                    end = blank[-1] + 1
            yield start, end, self._place((end - start) * self.pitch, gap)
            if end == count:
                return
            self._page()
            start = end

    def _page(self) -> None:
        self.pages.append(pdf.Page(self.width, self.height, self.font))
        self.y = self.height - MARGIN
        self.filled = False

    # -- drawing -------------------------------------------------------------------

    def _note(self, note: str, baseline: float) -> None:
        x = self.left + (self.columns - len(note)) * self.advance
        self._text(note, x, baseline, [pdf.Ink(GRAY)] * len(note))

    def _rows(self, rows: tuple[str, ...], x: float, top: float) -> None:
        """Rows of an expression, drawn from `x`, the first row's top at `top`."""
        for index, row in enumerate(rows):
            cell = top - index * self.pitch
            inks = [_ITALIC if each in glyphs.ITALIC else pdf.PLAIN for each in row]
            plain = "".join(glyphs.ITALIC.get(each, each) for each in row)
            self._text(plain, x, cell - self.ascent, inks)

    def _text(self, row: str, x: float, baseline: float, inks: list[pdf.Ink]) -> None:
        """A row of characters from `x`, one column each, on `baseline`: text in runs
        of one ink, and shapes as lines."""
        page = self.pages[-1]
        top = baseline + self.ascent
        column = 0
        while column < len(row):
            character = row[column]
            if character == " ":
                column += 1
                continue
            if character == glyphs.BAR:
                end = column
                while end < len(row) and row[end] == glyphs.BAR:
                    end += 1
                length = end - column
                if end < len(row) and row[end] == glyphs.HALF_BAR:
                    length += 0.5
                    end += 1
                y = top - self.pitch / 2
                left = x + column * self.advance
                page.stroke(
                    [("M", [(left, y)]), ("L", [(left + length * self.advance, y)])],
                    self.stroke,
                )
                column = end
                continue
            shape = self._shape(character)
            if shape is not None:
                self._draw_shape(shape, x + column * self.advance, top)
                column += 1
                continue
            ink = inks[column]
            end = column + 1
            while (
                end < len(row)
                and row[end] != " "
                and inks[end] == ink
                and self._shape(row[end]) is None
                and row[end] != glyphs.BAR
            ):
                end += 1
            self._run(row[column:end], x + column * self.advance, baseline, ink)
            column = end

    def _shape(self, character: str) -> str | None:
        shape = glyphs.SHAPES.get(character)
        if shape is None and not self.font.glyph(character):
            shape = _MISSING.get(character)
        return shape

    def _run(self, text: str, x: float, baseline: float, ink: pdf.Ink) -> None:
        """Characters of one ink, broken where a glyph is not as wide as a column, so
        that every glyph stays in its column."""
        page = self.pages[-1]
        usual = self.font.advances[self.font.glyph(" ")]
        start = 0
        for index in range(len(text) + 1):
            odd = index < len(text) and (
                self.font.advances[self.font.glyph(text[index])] != usual
            )
            if index == len(text) or odd:
                if index > start:
                    found = [self.font.glyph(each) for each in text[start:index]]
                    page.text(x + start * self.advance, baseline, self.size, found, ink)
                if odd:
                    found = [self.font.glyph(text[index])]
                    page.text(x + index * self.advance, baseline, self.size, found, ink)
                start = index + 1

    def _underline(self, start: int, end: int, baseline: float, ink: pdf.Ink) -> None:
        """A line under the columns `start` to `end` of prose, blanks included."""
        y = baseline - 0.15 * self.size
        left = self.left + start * self.advance
        right = self.left + end * self.advance
        self.pages[-1].stroke(
            [("M", [(left, y)]), ("L", [(right, y)])], 0.05 * self.size, ink.color
        )

    def _draw_shape(self, shape: str, x: float, top: float) -> None:
        width = self.advance
        height = self.pitch
        path = []
        for command, numbers in _commands(shape):
            points = [
                (x + numbers[at] * width, top - numbers[at + 1] * height)
                for at in range(0, len(numbers), 2)
            ]
            path.append((command, points))
        self.pages[-1].stroke(path, self.stroke)


def _commands(shape: str) -> list[tuple[str, list[float]]]:
    """An SVG path of moves, lines and curves, as commands and their numbers."""
    found: list[tuple[str, list[float]]] = []
    for word in shape.replace(",", " ").split():
        if word[0].isalpha():
            found.append((word[0], []))
            word = word[1:]
        if word:
            found[-1][1].append(float(word))
    return found


def _ink(style: Style) -> pdf.Ink:
    """How prose in `style` is drawn. Raised and lowered text stays on the line, as on
    the screen, where the prose layout hasn't written it in superscript or subscript
    characters."""
    color = (0.0, 0.0, 0.0)
    if style.color is not None:
        value = int(style.color[1:], 16)
        red, green, blue = (((value >> shift) & 0xFF) / 255 for shift in (16, 8, 0))
        color = (red, green, blue)
    return pdf.Ink(color, style.italic, style.bold)
