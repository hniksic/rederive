"""Widgets for the bands of an Algebra pane.

These only render model state, with no navigation rules or parsing. Colors are read
from the app's palette at render time, so `Options Color` takes effect on the next
render.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Awaitable, Callable, Collection, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import pairwise
from typing import Any

from rich.cells import cell_len, set_cell_size, split_text
from rich.segment import Segment
from rich.style import Style
from rich.text import Text
from textual import events
from textual.binding import Binding
from textual.containers import Container, VerticalScroll
from textual.geometry import Offset, Region, Size
from textual.message import Message
from textual.strip import Strip
from textual.widget import Widget
from textual.widgets import Input, Static, TextArea
from textual.widgets.text_area import Edit, EditResult, Location, WrappedDocument

from rederive import memory
from rederive.display.glyphs import ITALIC
from rederive.model import prose
from rederive.display.prose import MARGIN
from rederive.model.session import WIDTH, Entry, Item, Note, Rect
from rederive.model.settings import (
    ChoiceField,
    DialogEditor,
    Field,
    Item,
    NumberField,
    TextField,
)
from rederive.model.windows import Drawing
from rederive.syntax.layout import INDENT, continued
from rederive.ui.menu import Menu, Popup

#: Width of the label field, i.e. the column where renders start. `#1:` and `#10:` both
#: start the expression at column 5, as in Derive; longer labels push it right.
_LABEL_WIDTH = 5

#: Ctrl-Right and Ctrl-Left scroll by a third of the visible width, as in Derive, and
#: Ctrl-Up and Ctrl-Down by a third of the visible height.
#: Keeping two thirds in place makes it read as a slide rather than a new screen.
_SCROLL_SHARE = 3

#: The glyphs a row of expressions draws as plain characters in a style, with the
#: character and the style of each: the constants' as italic letters.
_STYLED: dict[str, tuple[str, Style]] = {
    glyph: (letter, Style(italic=True)) for glyph, letter in ITALIC.items()
}

#: Columns kept visible on either side of a highlight the pane scrolls to follow. Derive
#: keeps two, which shows the expression continues past the edge.
_SCROLL_MARGIN = 2

#: Blanks between two fields of an Options dialog.
_FIELD_GAP = "  "

#: How much further than the field the rows of a split dialog field are indented.
_HANG = 2

#: Blanks between two words of a menu.
_WORD_GAP = 1

#: Minimum height of a command band; Derive reserves two rows even for a short menu.
_BAND_ROWS = 2

#: Rows a band leaves for the rest of the screen when it grows on a narrow terminal: the
#: rule above, the message and status lines below, and two for expressions. If the
#: screen is too short, the band is cut off rather than pushing lines off the bottom.
_BAND_RESERVE = 5

#: Width of a number field's value, so the next field doesn't shift while typing. Derive
#: uses the same width.
_NUMBER_WIDTH = 5

#: Status line column showing the file the session last read or wrote.
_FILE_COLUMN = 22

#: The start of a word, where the word movements and deletions on a line stop. This is
#: Textual's input's rule, which the Author line follows too.
_WORD_START = re.compile(r"(?<=\W)\w")

#: Number of kills the prompt line keeps for Ctrl-Y, as in Bash. Plenty for a line of
#: algebra, and bounded so a long session doesn't keep every deleted scrap.
_KILLS_KEPT = 10

#: Seconds between updates of the memory field, which shows the app plus the engine
#: worker. A runaway computation must show up while there's still time to press Esc.
#: Two `psutil` calls a second are cheap, and it repaints only when the figure changes.
_MEMORY_PERIOD = 0.5


#: A dialog field's choices, each with the columns it was drawn at.
_Choices = tuple[tuple[str, int, int], ...]


@dataclass(frozen=True)
class _Place:
    """Where a dialog field was drawn, and its clickable choices.

    `start` and `end` are band columns, against which clicks on that row are checked.
    `choices` are the field's values with their columns, empty if it offers none.
    """

    row: int
    start: int
    end: int
    index: int
    choices: _Choices


def _broken(
    text: Text, choices: _Choices, first: int, rest: int
) -> list[tuple[Text, _Choices]]:
    """Split a drawn field into rows between its choices, with columns for each row.

    The first row has `first` columns and holds the label with as many choices as fit;
    later rows have `rest` and start with a choice, without the blank drawn before it.
    A choice too wide for a row is left to be clipped.
    """
    plain = text.plain
    # Each choice goes with the blank before it, so a row breaks where one choice ends.
    label = [choices[0][1]] if choices[0][1] else []
    cuts = [end for _, _, end in choices[:-1]]
    bounds = [0, *label, *cuts, len(plain)]
    rows = [(0, bounds[1])]
    for start, end in pairwise(bounds[1:]):
        begun, _ = rows[-1]
        room = first if len(rows) == 1 else rest
        if cell_len(plain[begun:end].rstrip()) <= room:
            rows[-1] = (begun, end)
        else:
            blanks = len(plain[start:end]) - len(plain[start:end].lstrip())
            rows.append((start + blanks, end))
    return [
        (
            text[start:end],
            tuple(
                (value, max(begin, start) - start, finish - start)
                for value, begin, finish in choices
                if start < finish <= end
            ),
        )
        for start, end in rows
    ]


def _width(field: Field) -> int:
    """Width of a field's value; text fields specify their own."""
    return field.width if isinstance(field, TextField) else _NUMBER_WIDTH


def _captioned(item: Item) -> bool:
    """Whether a dialog line item prints a caption before its value.

    True for plain words and labeled fields. An unlabeled field starts with the space
    before its value.
    """
    return isinstance(item, str) or bool(item.label)


#: The styled runs of each row that has them, by row: a start and end column, and the
#: style. Rows of prose have them, and rows of expressions with strings.
Spans = dict[int, list[tuple[int, int, Style]]]


def _label(entry: Entry) -> str:
    return f"#{entry.number}:"


#: What marks highlighted prose, on each of its rows, in the margin left of it.
_BAR = "▌"


def _indent(entry: Item) -> int:
    """The column the entry starts at: past its label, or past the margin for prose."""
    if isinstance(entry, Note):
        return MARGIN
    return max(_LABEL_WIDTH, len(_label(entry)) + 1)


def _label_row(entry: Entry) -> int:
    """The row of the entry's render that holds the label.

    Vertically centered, biased downward for even heights: a four-row fraction has its
    label on the third row.
    """
    return entry.height // 2


def _painted(entry: Entry, offset: int = 0) -> list[str]:
    """The entry's render, each line prefixed with the label field.

    `offset` is the horizontal scroll. The label doesn't scroll, so it stays readable.
    """
    indent = _indent(entry)
    label = _label(entry).ljust(indent)
    blank = " " * indent
    on = _label_row(entry)
    return [
        (label if row == on else blank) + line[offset:]
        for row, line in enumerate(entry.layout.lines)
    ]


def _strings(
    entry: Entry, first: int, style: Style, offset: int = 0
) -> Spans:
    """Where `_painted` drew the entry's strings, in `style`, by row from `first`."""
    indent = _indent(entry)
    spans: Spans = {}
    for row, start, end in entry.layout.strings:
        begin, finish = max(indent, indent + start - offset), indent + end - offset
        if finish > begin:
            spans.setdefault(first + row, []).append((begin, finish, style))
    return spans


def _marks(
    first: int,
    indent: int,
    rect: tuple[int, int, int, int],
    offset: int = 0,
) -> dict[int, tuple[int, int]]:
    """The columns the selection inverts on each row it covers.

    The rectangle includes blanks, so a built-up fraction highlights as a solid block.
    `offset` is the horizontal scroll; parts of the selection scrolled off the left edge
    are not painted.
    """
    top, left, height, width = rect
    marks: dict[int, tuple[int, int]] = {}
    for row in range(top, top + height):
        begin, end = max(indent + left - offset, indent), indent + left + width - offset
        if end > begin:
            marks[first + row] = (begin, end)
    return marks


class _Rows(Widget):
    """Rows of plain text, each drawn only when the screen requests it.

    A worksheet can have thousands of rows while a pane shows a few dozen, and moving
    the highlight should cost only what's visible. So rows are plain strings with at
    most one inverted run each, and the height is simply their count. A row of prose,
    or of an expression with a string, has its styled runs too.

    The `ITALIC` glyphs of a row of expressions are drawn as their letters in italics.
    The letter takes the glyph's one cell, so columns are the same either way. Prose has no such glyphs: an `ê` in
    it is a letter.
    """

    def __init__(self, **arguments: Any) -> None:
        super().__init__(**arguments)
        self._lines: list[str] = []
        self._plain = ""
        self._marked = ""
        self._marks: dict[int, tuple[int, int]] = {}
        self._spans: Spans = {}
        self._prose: set[int] = set()
        self._target: dict[int, tuple[int, int]] = {}
        self._inks = (Style(), Style())

    def paint(
        self,
        lines: list[str],
        plain: str,
        marked: str = "",
        marks: dict[int, tuple[int, int]] | None = None,
        spans: Spans | None = None,
        prose: set[int] | None = None,
        target: dict[int, tuple[int, int]] | None = None,
        inks: tuple[str, str] = ("", ""),
    ) -> None:
        """Show `lines` in style `plain`, with the `marks` runs in `marked`, and the
        `spans` of the rows that have them in their own styles. The rows in `prose` are
        prose. The `target` runs are lettered in the first of `inks`, or in the second
        where they are marked."""
        relaid = len(lines) != len(self._lines)
        self._lines, self._plain, self._marked = lines, plain, marked
        self._marks = marks or {}
        self._spans = spans or {}
        self._prose = prose or set()
        self._target = target or {}
        self._inks = (Style.parse(inks[0]), Style.parse(inks[1]))
        self.refresh(layout=relaid)

    @property
    def content(self) -> Text:
        """The rows as a single text, with marked runs, prose and styled glyphs."""
        text = Text(style=self._plain, no_wrap=True)
        for row, line in enumerate(self._lines):
            start = len(text)
            if row:
                text.append("\n")
                start += 1
            if row in self._prose:
                text.append(line)
            else:
                text.append(line.translate(_PLAIN))
                for glyph in _GLYPHS.finditer(line):
                    style = _STYLED[glyph[0]][1]
                    text.stylize(style, start + glyph.start(), start + glyph.end())
            for begin, end, style in self._spans.get(row, ()):
                text.stylize(style, start + begin, start + min(end, len(line)))
            for begin, end, style in self._runs(row):
                text.stylize(style, start + begin, start + min(end, len(line)))
        return text

    def _runs(self, row: int) -> list[tuple[int, int, Style | str]]:
        """The runs that `row` draws over its spans, in order: the edit target in its
        ink, the marked run, and the target's run under the mark in the other ink."""
        runs: list[tuple[int, int, Style | str]] = []
        target = self._target.get(row)
        mark = self._marks.get(row)
        if target is not None:
            runs.append((*target, self._inks[0]))
        if mark is not None:
            runs.append((*mark, self._marked))
        if target is not None and mark is not None:
            begin, end = max(target[0], mark[0]), min(target[1], mark[1])
            if end > begin:
                runs.append((begin, end, self._inks[1]))
        return runs

    def get_content_height(self, container: Size, viewport: Size, width: int) -> int:
        return len(self._lines)

    def render_line(self, y: int) -> Strip:
        base = self.rich_style
        if y >= len(self._lines):
            return Strip.blank(self.size.width, base)
        # Only what fits is drawn: Textual measures a strip cell by cell to crop it, so
        # a render thousands of columns wide would cost that on every row and frame.
        line = self._lines[y][: self.size.width]
        plain = base + Style.parse(self._plain)
        mark = self._marks.get(y)
        spans = self._spans.get(y)
        if spans is not None or y in self._target:
            styled = Strip(self._styled(line, plain, [*(spans or ()), *self._runs(y)]))
            return styled if y in self._prose else _restyled(styled)
        if mark is None:
            return _restyled(Strip([Segment(line, plain)]))
        begin, end = mark
        marked = base + Style.parse(self._marked)
        pieces = [(line[:begin], plain), (line[begin:end], marked), (line[end:], plain)]
        segments = [Segment(piece, style) for piece, style in pieces if piece]
        return _restyled(Strip(segments))

    def _styled(
        self, line: str, plain: Style, runs: list[tuple[int, int, Style | str]]
    ) -> list[Segment]:
        """A row as segments, each of `runs` in its style over those before it."""
        cells = [plain] * len(line)
        for begin, end, run in runs:
            # Runs overlap, as a string does the edit target and the mark, so each
            # adds its style to what is there.
            style = Style.parse(run) if isinstance(run, str) else run
            cells[begin:end] = [cell + style for cell in cells[begin:end]]
        segments = []
        start = 0
        for at in range(1, len(line) + 1):
            if at == len(line) or cells[at] != cells[start]:
                segments.append(Segment(line[start:at], cells[start]))
                start = at
        return segments


#: What finds the glyphs of `_STYLED`, and what puts their characters in their place.
_GLYPHS = re.compile("[" + "".join(_STYLED) + "]")
_PLAIN = str.maketrans({glyph: plain for glyph, (plain, _) in _STYLED.items()})


def _restyled(strip: Strip) -> Strip:
    """`strip` with its `_STYLED` glyphs drawn as their characters in their styles."""
    if not any(_GLYPHS.search(segment.text) for segment in strip):
        return strip
    segments: list[Segment] = []
    for segment in strip:
        text, style, control = segment
        if control:
            segments.append(segment)
            continue
        start = 0
        for glyph in _GLYPHS.finditer(text):
            at = glyph.start()
            if at > start:
                segments.append(Segment(text[start:at], style))
            plain, own = _STYLED[glyph[0]]
            segments.append(Segment(plain, own if style is None else style + own))
            start = at + 1
        if start < len(text):
            segments.append(Segment(text[start:], style))
    return Strip(segments, strip.cell_length)


class _Constants:
    """Draws a line's `ITALIC` glyphs as italic letters, as the work area does.

    Alt-E and Alt-I insert the glyphs, so this is how they look on the line, like what
    Derive 6's buttons for them insert. Only the drawing changes: the text keeps the
    glyph, which reads as the constant.
    """

    def render_line(self, y: int) -> Strip:
        strip = super().render_line(y)  # type: ignore[misc]
        return _restyled(strip)


def _packed(
    widths: list[int],
    items: range,
    room: int,
    gap: int,
    tails: list[int] | None = None,
) -> list[list[int]]:
    """Split `items` into rows of `room` columns, with `gap` between items.

    An item that doesn't fit on the current row starts a new one; an item too wide for
    any row is left to be clipped.

    `tails` gives each item's width when it ends a row, which can be smaller because a
    field's padding is unnecessary when nothing follows it.
    """
    tails = widths if tails is None else tails
    rows: list[list[int]] = []
    for index in items:
        taken = sum(widths[at] + gap for at in rows[-1]) if rows else 0
        if not rows or taken + tails[index] > room:
            rows.append([])
        rows[-1].append(index)
    return rows


class Band(Static):
    """A widget that takes its colors from the app's palette.

    The command bands (the menu, and Options dialogs shown in its place) lay out for the
    actual width rather than Derive's eighty columns. A line too long for the terminal
    wraps and the band grows a row, taken from the work area above, so that no command
    becomes unreachable.
    """

    #: The width the band was last laid out for, or 0. A resize updates `size` before
    #: `on_resize` redraws the band, so this tells whether the drawing has caught up.
    drawn_width: int = 0

    @property
    def colors(self) -> dict[str, str]:
        return self.app.palette.styles

    @property
    def width(self) -> int:
        """The band's width, or the screen's before the first layout."""
        return self.size.width or self.app.size.width

    def room(self, prefix: int) -> int:
        """Columns available on a row after a prefix of width `prefix`."""
        return max(1, self.width - prefix)

    def put(self, rows: list[Text]) -> int:
        """Show `rows`, growing the band to fit them.

        Returns how many rows fit, since rows cut off at the bottom can't be clicked.
        """
        limit = max(_BAND_ROWS, self.app.size.height - _BAND_RESERVE)
        rows = rows[:limit]
        for row in rows:
            # Truncate rather than let the widget wrap a row, which would push the last
            # row off the band.
            row.truncate(self.width)
        self.styles.height = max(_BAND_ROWS, len(rows))
        self.update(Text("\n").join(rows))
        self.drawn_width = self.width
        return len(rows)

    def within(self, offset: Offset) -> Offset:
        """Convert screen cell `offset` to a position within this band's contents."""
        return offset - self.content_region.offset


class WorkArea(VerticalScroll):
    """The numbered expression history, scrolled to keep the selection visible.

    Each entry is painted as its rendered lines with a label on the left, separated by
    a blank line, stacking upward from the bottom of the pane.

    No expression wraps: a render wider than the pane is clipped at the right edge until
    Ctrl-Right scrolls it into view. This preserves the guarantee the selection relies
    on, one rectangle per subexpression. The text of a string, drawn without quotes, is
    in a color of its own, so that a string reads apart from a name.

    Prose has no label and does wrap, to the width of the pane less a margin, in its own
    styles and colors (see `Palette.nearest`). Highlighted, it is not inverted but
    marked, as Derive for Windows marks a text object, by a bar in the highlight's color
    down its margin, so nothing moves as the highlight does.

    As in Derive, horizontal scrolling moves only the selected entry, so the others stay
    aligned with their labels. Ctrl-Right and Ctrl-Left scroll manually, and moving the
    highlight past either edge scrolls along with it.

    Vertically the pane scrolls as a whole, by Textual's own scrolling. It follows the
    highlight there too, again only when the highlight moves, so a pane scrolled by the
    wheel or by Ctrl-Up and Ctrl-Down stays put. The pane maps clicks back to entries,
    since only it knows which row each entry was painted on.

    While a demonstration is read (`read` to `stop_reading`), the pane follows the
    reader rather than the highlight: it never moves past a row that hasn't been shown.
    What is appended is shown from where the reader got to, the newest rows at the
    bottom if all of it fits, and `turn_page` moves on by a paneful.
    """

    can_focus = False

    def __init__(self, *args, **kwargs) -> None:
        # Built here rather than composed, because a pane is painted as soon as its
        # window is created, before Textual composes it. Identified by class rather
        # than id since there is one per window.
        self.content = _Rows(classes="work-content")
        super().__init__(self.content, *args, **kwargs)
        #: How many columns the selected entry is scrolled left.
        self.shift = 0
        #: The selection last scrolled into view, so that an unchanged highlight isn't
        #: chased and a manually scrolled pane stays put.
        self._followed: object = None
        #: The selected entry's width and label width at the last render, which bound
        #: the shift.
        self._widest = 0
        self._indent = _LABEL_WIDTH
        #: Where the last render put each entry: start row, start column, and height.
        #: Used to map clicks to entries.
        self._drawn: list[tuple[int, int, int]] = []
        #: Which entry was drawn shifted, so clicks on it can account for the shift.
        self._shifted: int | None = None
        #: The selection's rows while waiting to be scrolled into view; see `_reveal`.
        self._revealing: Region | None = None
        #: The selected entry, its start row, the selection and the pane size when the
        #: selection was last scrolled into view, so that a pane scrolled by hand stays
        #: put until one of them changes.
        self._revealed: tuple[Item, int, Rect | None, Size] | None = None
        #: The terminal style of each style of prose drawn, for the colors it was drawn
        #: in.
        self._styles: dict[tuple[prose.Style, str, str], Style] = {}
        #: How many rows the last render painted, and the pane's height then.
        self._rows = 0
        self._tall = 0
        #: While a demonstration is read, the first row its reader hasn't been shown.
        self._unread: int | None = None
        #: The row to put at the top of the pane, while waiting for the layout; see
        #: `_reveal`.
        self._placing: int | None = None
        #: The row put at the top for the reader, with the rows and the height there
        #: were then, so that a pane scrolled by hand stays put until one of them
        #: changes.
        self._placed: tuple[int, int, int] | None = None

    def reset(self) -> None:
        """Reset scroll and layout state, for reuse in a new window."""
        self.shift = 0
        self._followed = None
        self._widest = 0
        self._indent = _LABEL_WIDTH
        self._drawn = []
        self._shifted = None
        self._revealing = None
        self._revealed = None
        self._rows = 0
        self._tall = 0
        self._unread = None
        self._placing = None
        self._placed = None

    def show(
        self,
        entries: list[Item],
        selected: int | None,
        rect: tuple[int, int, int, int] | None,
        width: int | None = None,
        edited: tuple[int, Rect | None] | None = None,
        height: int | None = None,
        extra: Collection[int] = (),
    ) -> None:
        """Paint `entries`, the one at `selected` highlighted where `rect` says, or if it
        is prose, by a bar in its margin. Prose is wrapped to `width`, the pane's by
        default, and `height` is how many rows the pane shows, its own by default.

        The entries at `extra` are highlighted too, each whole: an expression inverted
        from corner to corner, prose by its bar. The pane follows only the one at
        `selected`, the cursor.

        `edited` is the entry being edited and the rectangle of what is edited in it, or
        None for the whole of a text, which is drawn in the palette's edit ink, as Derive
        6 hatches it, with a darker ink where the highlight covers it. The highlight may
        be elsewhere, or around more than the edited part."""
        styles = self.app.palette.styles
        width = max(1, width or self.size.width or WIDTH)
        extra = {
            index for index in extra if 0 <= index < len(entries) and index != selected
        }
        marked_note = selected is not None and isinstance(entries[selected], Note)
        if marked_note:
            note = entries[selected]
            assert isinstance(note, Note)
            laid = note.layout(width)
            rect = (0, 0, laid.height, laid.width)
        self._follow(entries, selected, rect, width)
        bar = Style(color=self.app.palette.dimmed("work-foreground"))
        lines: list[str] = []
        spans: Spans = {}
        prose_rows: set[int] = set()
        string = Style.parse(styles["string"])
        # Each entry's start line, start column and height.
        starts: list[int] = []
        indents: list[int] = []
        heights: list[int] = []
        for index, entry in enumerate(entries):
            if index:
                lines.append("")
            starts.append(len(lines))
            indents.append(_indent(entry))
            heights.append(entry.rows(width))
            if isinstance(entry, Note):
                laid = entry.layout(width)
                barred = index == selected or index in extra
                margin = (_BAR if barred else "").ljust(MARGIN)
                for line, runs in zip(laid.lines, laid.spans, strict=True):
                    spans[len(lines)] = [
                        (MARGIN + span.start, MARGIN + span.end, self._style(span.style))
                        for span in runs
                    ]
                    if barred:
                        spans[len(lines)].append((0, len(_BAR), bar))
                    prose_rows.add(len(lines))
                    lines.append(margin + line.ljust(laid.width))
            else:
                shift = self.shift if index == selected else 0
                if entry.layout.strings:
                    spans |= _strings(entry, len(lines), string, shift)
                lines.extend(_painted(entry, shift))
        self._drawn = list(zip(starts, indents, heights, strict=True))
        self._shifted = selected
        target = None
        if edited is not None:
            index, area = edited
            if area is None:
                note = entries[index]
                assert isinstance(note, Note)
                laid = note.layout(width)
                area = (0, 0, laid.height, laid.width)
            shift = self.shift if index == selected else 0
            target = _marks(starts[index], indents[index], area, shift)
        marks: dict[int, tuple[int, int]] = {}
        if selected is not None and rect is not None and not marked_note:
            marks = _marks(starts[selected], indents[selected], rect, self.shift)
        for index in extra:
            entry = entries[index]
            whole = None if isinstance(entry, Note) else entry.layout.at(())
            if whole is not None:
                # A row belongs to one entry, so it still has one inverted run.
                marks |= _marks(starts[index], indents[index], whole.rect)
        self.content.paint(
            lines,
            styles["work"],
            styles["selection"],
            marks,
            spans,
            prose_rows,
            target,
            self.app.palette.edit_inks(),
        )
        self._rows = len(lines)
        self._tall = height or self.size.height
        if self._unread is not None:
            # The reader is followed, not the highlight.
            self._revealing = self._revealed = None
            self._place()
            return
        if selected is None:
            self._revealing = self._revealed = None
            return
        entry = entries[selected]
        top, _, height, _ = rect if rect is not None else (0, 0, heights[selected], 0)
        at = (entry, starts[selected], rect, self._tall)
        last = self._revealed
        if last is not None and last[0] is entry and last[1:] == at[1:]:
            return
        self._revealed = at
        self._revealing = Region(0, starts[selected] + top, 1, height)
        self.call_after_refresh(self._reveal)

    def _style(self, style: prose.Style) -> Style:
        """How prose of `style` is drawn: its color as the palette has it, and larger
        text in bold."""
        palette = self.app.palette
        key = (style, palette.color("text"), palette.color("work-background"))
        drawn = self._styles.get(key)
        if drawn is None:
            drawn = self._styles[key] = Style(
                color=palette.nearest(style.color),
                bold=style.bold or style.larger,
                italic=style.italic,
                underline=style.underline,
            )
        return drawn

    def _reveal(self) -> None:
        """Scroll the selection into view, or the pane to the row its reader is at, once
        the layout has room for it.

        A selection taller than the pane is shown from its top.

        A post-refresh callback can run before the layout grows the scrollable region,
        and scrolling then would be clamped to the old height, leaving the newest entry
        out of view. So this waits until the virtual height includes the region, or the
        rows painted, and is retried when that height changes.

        Likewise a pane about to shrink, as when a menu taller than the line it replaces
        comes back, still has its old height, and what is in view at that height may not
        be once it has shrunk. So this also waits until the pane is no taller than it was
        painted for, and is retried when its size changes. The height to ask for is the
        container's, which is what limits the scroll: Textual updates it last, after
        announcing the new virtual height.

        The scroll is forced because, when this content is the first to overflow, the
        scrollbar doesn't exist yet and Textual won't scroll a pane without one.
        """
        if self.container_size.height > self._tall:
            return
        if self._placing is not None:
            if self._rows > self.virtual_size.height:
                return
            top, self._placing = self._placing, None
            self.scroll_to(y=top, animate=False, force=True, immediate=True)
            return
        region = self._revealing
        if region is None or region.bottom > self.virtual_size.height:
            return
        self._revealing = None
        self.scroll_to_region(region, animate=False, force=True, immediate=True)

    def watch_virtual_size(self) -> None:
        self._reveal()

    def on_resize(self) -> None:
        self._reveal()

    def read(self, skipping: bool = False) -> None:
        """Begin following a demonstration's reader, who has seen what is painted, or if
        `skipping`, who is not waiting to see what comes, so that the pane keeps to the
        newest rows."""
        self._unread = sys.maxsize if skipping else self._rows
        self._placed = None

    def stop_reading(self) -> None:
        """Follow the highlight again."""
        self._unread = None
        self._placing = self._placed = None

    @property
    def read_through(self) -> bool:
        """Whether the rows the reader hasn't been shown all fit in the pane, so that
        the last of them is in view."""
        return (
            self._unread is None
            or self._tall <= 0
            or self._rows - self._unread <= self._tall
        )

    def turn_page(self) -> bool:
        """Take what the pane shows as read, and show the next paneful of the rows
        after it. False, changing nothing, if there are none."""
        if self._unread is None:
            return False
        top = self._placing if self._placing is not None else round(self.scroll_y)
        self._unread = max(self._unread, min(top + self._tall, self._rows))
        if self._placing is None and top >= self.max_scroll_y:
            # The pane is at its end, so its last row is in view, whatever height the
            # rows were painted for.
            self._unread = self._rows
        if self._unread >= self._rows or self._tall <= 0:
            return False
        # Placed afresh, even where the last page was put: the pane may not have got
        # there, as when it was taller when scrolled and shrank after.
        self._placed = None
        self._place()
        return True

    def _place(self) -> None:
        """Put the first row the reader hasn't been shown at the top of the pane, or
        the last row at its bottom if that shows more."""
        assert self._unread is not None
        top = max(0, min(self._unread, self._rows - self._tall))
        at = (top, self._rows, self._tall)
        if at == self._placed:
            return
        self._placed = at
        self._placing = top
        # At once if the rows are laid out already, as when a page is turned.
        self._reveal()
        if self._placing is not None:
            self.call_after_refresh(self._reveal)

    def show_greeting(
        self, lines: Sequence[str], footer: Sequence[str], rows: int, width: int
    ) -> None:
        """Paint the opening notice in place of this window's expressions.

        Centered horizontally, with the name block `lines` in the upper third and the
        `footer` lines a row from the bottom, spaced like a title page as in Derive. It
        is padded to the pane's full height. If the pane is too short, the end of the
        name block is dropped before any of the footer, which names the keys, and the
        footer loses its last lines first.
        """
        styles = self.app.palette.styles
        self._drawn, self._shifted = [], None
        self._revealing = self._revealed = None
        self._rows = 0
        centred = [line.center(width).rstrip()[:width] for line in lines]
        foot = [line.center(width).rstrip()[:width] for line in footer]
        above = max(1, (rows - len(centred) - len(foot) - 2) // 3)
        page = ([""] * above + centred)[: max(0, rows - len(foot) - 1)]
        at = max(len(page), rows - len(foot) - 2)
        page += [""] * (at - len(page))
        page += foot[: max(0, rows - len(page))]
        page += [""] * (rows - len(page))
        self.content.paint(page, styles["work"])

    def pointed(self, offset: Offset) -> tuple[int, int, int] | None:
        """The entry under screen cell `offset`, and the row and column within its render.

        The row and column index the entry's layout lines. A column left of the render,
        in the label field, is negative; it refers to the whole expression.

        Returns None if the cell is on no entry, such as the blank row between entries
        or the space above a short history.
        """
        column, row = offset - self.content.region.offset
        for index, (start, indent, height) in enumerate(self._drawn):
            if start <= row < start + height:
                across = column - indent
                if across >= 0 and index == self._shifted:
                    across += self.shift
                return index, row - start, across
        return None

    @property
    def showable(self) -> int:
        """Columns available for a render, excluding the label field."""
        return max(1, self.size.width - self._indent)

    def _inside(self, shift: int) -> int:
        """`shift` clamped so the pane doesn't scroll past either end of the render."""
        return max(0, min(shift, self._widest - self.showable))

    def _follow(
        self,
        entries: list[Item],
        selected: int | None,
        rect: tuple[int, int, int, int] | None,
        width: int,
    ) -> None:
        """Update the scroll state and bring a moved highlight into view.

        The render scrolls minimally, and only when the highlight has moved, so a
        manually scrolled pane stays put until the selection leaves it. A couple of
        columns of margin are kept on either side, since a subexpression flush against
        the edge looks cut off.

        If the selection is wider than the pane, its left edge is kept in view.
        """
        if selected is None:
            self.shift, self._widest, self._indent = 0, 0, _LABEL_WIDTH
            return
        entry = entries[selected]
        laid = entry.layout(width) if isinstance(entry, Note) else entry.layout
        self._widest, self._indent = laid.width, _indent(entry)
        # Until the pane has a size, leave the selection unfollowed rather than follow
        # it wrongly.
        if rect is None or not self.size.width:
            return
        at = (selected, rect)
        moved, self._followed = at != self._followed, at
        if moved:
            _, left, _, width = rect
            most = left - _SCROLL_MARGIN
            least = left + width + _SCROLL_MARGIN - self.showable
            self.shift = min(max(self.shift, least), most)
        self.shift = self._inside(self.shift)

    def scroll_across(self, direction: int) -> None:
        """Scroll the selected entry sideways by a third of the visible width."""
        self.shift = self._inside(
            self.shift + direction * max(1, self.showable // _SCROLL_SHARE)
        )

    def scroll_along(self, direction: int) -> None:
        """Scroll the pane up or down by a third of the visible height."""
        step = direction * max(1, self.size.height // _SCROLL_SHARE)
        self.scroll_relative(y=step, animate=False, immediate=True)


class MessageLine(Band):
    """One line saying what is happening or what input is expected."""

    def show(self, message: str) -> None:
        self.update(Text(f" {message}", style=self.colors["prompt"]))


class KillRing:
    """An Emacs-style kill ring, for the two widgets that edit a line.

    Ctrl-U, Ctrl-K, Ctrl-W and Alt-Backspace save what they delete, Ctrl-Y yanks the
    last kill, and Alt-Y right after Ctrl-Y cycles back through earlier kills.
    Consecutive kills join into one, so a line deleted word by word comes back whole.
    The ring is shared by the line widgets, which last for the whole session, so text
    deleted from one Author line can be yanked into the next one or into a Substitute
    value.

    The widget supplies the text, the cursor and the selection as offsets into it, and
    a way to replace a range; the ring works in those terms.
    """

    def _start_ring(self, kills: list[str]) -> None:
        #: Killed text, oldest first, shared with the other line widget.
        self.kills = kills
        #: Direction of the kill in progress: -1 for text before the cursor, 1 for text
        #: after it, or None if the current deletion isn't a kill.
        self._killing: int | None = None
        #: The text and cursor after the last kill, to tell whether the next kill
        #: continues it.
        self._killed_at: tuple[str, int] | None = None
        #: The last yank: kill index, start, end, and resulting text. Alt-Y uses these
        #: to check that the yanked text hasn't been edited since.
        self._yanked: tuple[int, int, int, str] | None = None

    def _contents(self) -> str:
        raise NotImplementedError

    def _caret(self) -> int:
        raise NotImplementedError

    def _marked(self) -> tuple[int, int]:
        """The selection as offsets, start first; empty at the cursor."""
        raise NotImplementedError

    def _write(self, text: str, start: int, end: int) -> None:
        """Replace the text between two offsets, leaving the cursor after `text`."""
        raise NotImplementedError

    def _kill(self, direction: int, delete: Callable[[], object]) -> None:
        """Run `delete`, saving whatever it removes as a kill in `direction`.

        The base class decides how much each action deletes (and some delegate to
        others), so this only sets a flag that the deletion checks.
        """
        was, self._killing = self._killing, direction
        try:
            delete()
        finally:
            self._killing = was

    async def _kill_async(
        self, direction: int, delete: Callable[[], Awaitable[object]]
    ) -> None:
        """`_kill` for an action that runs other actions."""
        was, self._killing = self._killing, direction
        try:
            await delete()
        finally:
            self._killing = was

    def _capture(self, start: int, end: int, delete: Callable[[], object]) -> None:
        """Run `delete`, which removes the text between two offsets, keeping the text.

        All deletions pass through the widget's `delete`, making it the one place to
        capture killed text; it calls this only while a kill is in progress.
        """
        text = self._contents()
        start, end = sorted((max(0, start), min(len(text), end)))
        taken = text[start:end]
        before = (text, self._caret())
        delete()
        if not taken or self._contents() == before[0]:
            # An empty kill, such as Ctrl-K at the end of the line, doesn't break the
            # run, so kills on either side still join.
            return
        self._keep(taken, joins=before == self._killed_at)
        self._killed_at = (self._contents(), self._caret())

    def _keep(self, taken: str, joins: bool) -> None:
        """Add `taken` to the ring, or append it to the previous kill if `joins`.

        A kill that starts where the last one ended continues it. Text killed leftwards
        is prepended, and text killed rightwards appended.
        """
        if joins and self.kills:
            last = self.kills[-1]
            self.kills[-1] = last + taken if self._killing == 1 else taken + last
            return
        self.kills.append(taken)
        del self.kills[:-_KILLS_KEPT]

    def action_yank(self) -> None:
        """Ctrl-Y: insert the last kill at the cursor, replacing any selection.

        The cursor ends up after the inserted text.
        """
        if self.kills:
            self._put(len(self.kills) - 1, *self._marked())

    def action_yank_pop(self) -> None:
        """Alt-Y: replace the text just yanked with the previous kill.

        Works only right after a yank, while the yanked text is unchanged and the cursor
        is at its end. Repeating it cycles back through the ring, wrapping from oldest
        to newest.
        """
        if self._yanked is None:
            return
        index, start, end, text = self._yanked
        if text != self._contents() or self._caret() != end:
            self._yanked = None
            return
        self._put((index - 1) % len(self.kills), start, end)

    def _put(self, index: int, start: int, end: int) -> None:
        """Write kill `index` over the text between `start` and `end`."""
        text = self.kills[index]
        self._write(text, start, end)
        self._yanked = (index, start, start + len(text), self._contents())


async def _completion_key(
    line: PromptLine | AuthorText, event: events.Key, handle: Callable[[str], bool]
) -> bool:
    """Process completion keys in order with edits on the line.

    In a single terminal read, an app priority binding could overtake a typed
    character, and waiting for Backspace to bubble to the app could let a following
    Tab overtake it.
    """
    if event.is_printable:
        return False
    if not handle(event.key):
        active = line.app.active_bindings.get(event.key)
        if not active or active.node is not line or not active.enabled:
            return False
        if not await line.app.run_action(active.binding.action, line):
            return False
    event.stop()
    event.prevent_default()
    return True


class PromptLine(_Constants, KillRing, Input):
    """The input line used by every command that reads a line, except Author.

    Textual's input only inserts, so this adds Derive's overwrite mode: with
    `overwrite` set, a typed character replaces the one at the cursor. The key is
    intercepted before the base class would insert it. Typing over a selection replaces
    it in either mode, as the base class already does. It also has the kill ring.
    """

    BINDINGS = [
        Binding("ctrl+y", "yank", "Restore deleted text", show=False),
        Binding("alt+y", "yank_pop", "Restore an earlier deletion", show=False),
    ]

    overwrite = False
    file_key: Callable[[str], bool] | None = None

    def __init__(self, kills: list[str], **arguments: Any) -> None:
        super().__init__(**arguments)
        self._start_ring(kills)

    class Pasted(Message):
        """Text pasted from the terminal or browser, for the app to insert."""

        def __init__(self, text: str) -> None:
            super().__init__()
            self.text = text

    def _on_paste(self, event: events.Paste) -> None:
        """Forward a paste from the terminal or browser to the app.

        The base class would replace the selection, which on a line offering a label
        leaves the `#` in front of the pasted text. The app handles it like Ctrl-V,
        replacing the `#` too.
        """
        event.prevent_default()
        event.stop()
        self.post_message(self.Pasted(event.text))

    async def _on_key(self, event: events.Key) -> None:
        if self.file_key and await _completion_key(self, event, self.file_key):
            return
        if not (self.overwrite and event.is_printable and self.selection.is_empty):
            await super()._on_key(event)
            return
        assert event.character is not None
        event.stop()
        event.prevent_default()
        self._restart_blink()
        at = self.cursor_position
        self.replace(event.character, at, at + 1)

    def write(self, text: str) -> None:
        """Insert `text` at the cursor, replacing any selection."""
        self._write(text, *self._marked())

    # -- kill and yank -------------------------------------------------------

    def _contents(self) -> str:
        return self.value

    def _caret(self) -> int:
        return self.cursor_position

    def _marked(self) -> tuple[int, int]:
        start, end = sorted(self.selection)
        return start, end

    def _write(self, text: str, start: int, end: int) -> None:
        self.replace(text, start, end)

    def action_delete_left_all(self) -> None:
        """Ctrl-U: kill the text before the cursor."""
        self._kill(-1, super().action_delete_left_all)

    def action_delete_left_word(self) -> None:
        """Ctrl-W: kill the word before the cursor."""
        self._kill(-1, super().action_delete_left_word)

    def action_delete_right_all(self) -> None:
        """Ctrl-K: kill the text from the cursor to the end."""
        self._kill(1, super().action_delete_right_all)

    def action_delete_right_word(self) -> None:
        """Alt-Backspace: kill the word after the cursor."""
        self._kill(1, super().action_delete_right_word)

    def delete(self, start: int, end: int) -> None:
        """Delete the text between `start` and `end`, saving it if it's a kill.

        Backspace and Delete pass through without saving anything.
        """
        if self._killing is None:
            super().delete(start, end)
            return
        self._capture(start, end, partial(Input.delete, self, start, end))


class AuthorText(_Constants, KillRing, TextArea):
    """The Author line, which grows to several rows for a long expression.

    Enter enters the expression when it is complete, and otherwise starts a new row, so
    a program is typed the way it is laid out: `LOOP(` followed by Enter continues on
    the next row. Once the text has several rows, Enter also continues while the cursor
    is before the end, so a row can be added in the middle. Shift-Enter and Alt-Enter
    always start a new row, to break a complete expression. Whether the text is
    complete is up to `unfinished`, which parses it.

    A new row is indented as laid-out text is (see `layout.continued`): a level deeper
    than the row with the innermost bracket still open, so the arguments of a call line
    up a level under it. Tab and Shift-Tab adjust it where they aren't completing
    a name.

    While the line holds prose rather than an expression (`prose`), nothing is parsed. A
    text is complete once it ends with an empty row: Enter on an empty last row enters
    it, and anywhere else starts a new paragraph at the cursor. A new row starts at the
    left edge, and the glyphs of the constants are drawn as the characters they are, as
    prose draws them. A paragraph too long for the field wraps at its words onto further
    rows on screen, while it stays one row of the text: Up, Down, Home, End, Ctrl-U and
    Ctrl-K go by the rows on screen, and Enter's empty last row is a paragraph's.

    The field grows with its text, a row for each row on screen, up to `MAX_ROWS` rows
    for an expression and `text_rows` for prose, then scrolls. An expression's long row
    scrolls sideways instead of wrapping, as the other lines do. The field has the same
    overwrite mode and kill ring as the other lines. Ctrl-K at the end of a row kills
    the line break, joining the rows.
    """

    BINDINGS = [
        Binding("ctrl+y", "yank", "Restore deleted text", show=False),
        Binding("alt+y", "yank_pop", "Restore an earlier deletion", show=False),
        Binding("shift+enter,alt+enter", "new_row", "New row", show=False),
        Binding("tab", "indent", "Indent", show=False),
        Binding("shift+tab", "dedent", "Dedent", show=False),
        Binding("ctrl+home", "text_start", "Start of text", show=False),
        Binding("ctrl+end", "text_end", "End of text", show=False),
    ]

    #: Rows the field grows to before it scrolls: room for a short program, while the
    #: expressions it is built from stay in view.
    MAX_ROWS = 5

    #: Rows of the screen under the field: a blank row, the message line and the status
    #: line, which `text_rows` counts with the field.
    BELOW = 3

    #: One level of indentation, as laid-out text uses.
    INDENT = INDENT

    overwrite = False

    #: Whether the line holds prose, rather than an expression (see `prose`).
    _prose = False

    class Submitted(Message):
        """Enter on a complete expression, or on prose ended by an empty row."""

        def __init__(self, value: str) -> None:
            super().__init__()
            self.value = value

    #: A paste goes to the app, as from the other line.
    Pasted = PromptLine.Pasted

    def __init__(
        self,
        kills: list[str],
        unfinished: Callable[[str], bool],
        room: Callable[[], int],
        name_key: Callable[[str], bool],
        **arguments: Any,
    ) -> None:
        super().__init__(
            soft_wrap=False,
            compact=True,
            highlight_cursor_line=False,
            tab_behavior="focus",
            **arguments,
        )
        self._start_ring(kills)
        self.unfinished = unfinished
        self.name_key = name_key
        #: The columns the field takes on its line, scrollbar included, which the line
        #: knows before the field is laid out.
        self.room = room

    @property
    def value(self) -> str:
        return self.text

    @value.setter
    def value(self, text: str) -> None:
        self.load_text(text)
        self.move_cursor(self.document.end)
        self.fit()

    @property
    def prose(self) -> bool:
        """Whether the line holds prose, a paragraph per row wrapped to the field, rather
        than an expression."""
        return self._prose

    @prose.setter
    def prose(self, prose: bool) -> None:
        self._prose = prose
        self.soft_wrap = prose
        self.fit()

    @property
    def rows(self) -> int:
        """The rows the text takes on screen: one per row of the text, and for prose,
        one more for each place a paragraph wraps."""
        return self.wrapped_document.height

    @property
    def wrap_width(self) -> int:
        """The columns prose wraps to: the field's, less a column for the cursor at the
        end of a row, and one for the scrollbar where the text needs it.

        They come from `room` rather than from the field's place on the screen, which a
        field just shown doesn't have yet: so the text that comes up on the line is
        wrapped, and the field sized, before it is first drawn."""
        if not self.soft_wrap:
            return 0
        width = max(1, self.room() - 1)
        wrapped = WrappedDocument(self.document, width, self.indent_width)
        if wrapped.height > self.text_rows:
            width = max(1, width - int(self.styles.scrollbar_size_vertical))
        return width

    @property
    def text_rows(self) -> int:
        """The rows prose grows to before it scrolls: `MAX_ROWS` at least, and up to
        what leaves half the screen to the windows above, the field and the rows under
        it taking the other half. A paragraph of a worksheet often wraps to more rows
        than a program has."""
        return max(self.MAX_ROWS, self.app.size.height // 2 - self.BELOW)

    def fit(self) -> None:
        """Size the field to its text, up to its limit, keeping the cursor in view.

        Prose is wrapped to the field as it is, so this follows a change of the text and
        of the screen's size."""
        limit = self.text_rows if self.prose else self.MAX_ROWS
        self.styles.height = min(self.rows, limit)
        self.call_after_refresh(self.scroll_cursor_visible)

    def _on_resize(self) -> None:
        """Wrap prose to the field's new width, and size the field to the result."""
        super()._on_resize()
        self.fit()

    def edit(self, edit: Edit) -> EditResult:
        """Make an edit and resize to the result; every change of the text ends here."""
        result = super().edit(edit)
        self.fit()
        return result

    async def _on_key(self, event: events.Key) -> None:
        if not self.prose and await _completion_key(self, event, self.name_key):
            return
        if event.key == "enter":
            event.stop()
            event.prevent_default()
            if self._submits():
                self.post_message(self.Submitted(self.text))
            else:
                self.action_new_row()
            return
        if event.is_printable and self.overwrite and self.selection.is_empty:
            event.stop()
            event.prevent_default()
            assert event.character is not None
            self.type_character(event.character)
            return
        await super()._on_key(event)

    async def _on_paste(self, event: events.Paste) -> None:
        """Forward a paste from the terminal or browser to the app, like Ctrl-V."""
        event.prevent_default()
        event.stop()
        self.post_message(self.Pasted(event.text))

    def _submits(self) -> bool:
        """Whether Enter enters the text, rather than starting a new row.

        Prose is entered from an empty last row, one of blanks included, with no
        selection for Enter to replace: the row that ends the text is no paragraph of it,
        and `prose.trimmed` drops it. A blank row to keep is typed with Shift-Enter and
        followed by more text.
        """
        if self.prose:
            row, _ = self.cursor_location
            return (
                self.selection.is_empty
                and row == self.document.line_count - 1
                and not self.document[row].strip()
            )
        text = self.text
        if self.unfinished(text):
            return False
        return self.rows == 1 or not text[self._caret() :].strip()

    def action_new_row(self) -> None:
        """Shift-Enter and Alt-Enter, and Enter where it doesn't enter the line: start a
        new row at the cursor, replacing any selection, indented if the line holds an
        expression, and otherwise a new paragraph."""
        start, _ = self._marked()
        self.write("\n" + ("" if self.prose else continued(self.text[:start])))

    def render_line(self, y: int) -> Strip:
        if self.prose:
            return TextArea.render_line(self, y)
        return super().render_line(y)

    def action_indent(self) -> None:
        """Tab: indent to the next level at the cursor, replacing any selection."""
        _, column = self.cursor_location
        width = len(self.INDENT)
        self.write(" " * (width - column % width))

    def action_dedent(self) -> None:
        """Shift-Tab: take a level of indentation off the cursor's row."""
        row, column = self.cursor_location
        line = self.document[row]
        taken = min(len(self.INDENT), len(line) - len(line.lstrip(" ")))
        if taken:
            self.delete((row, 0), (row, taken), maintain_selection_offset=False)
            self.move_cursor((row, max(0, column - taken)))

    def get_cursor_word_left_location(self) -> Location:
        """Where Ctrl-Left and Ctrl-W stop: the start of a word, as on the other lines."""
        before = self.text[: self._caret()]
        starts = [hit.start() for hit in _WORD_START.finditer(before)]
        return self.document.get_location_from_index(starts[-1] if starts else 0)

    def get_cursor_word_right_location(self) -> Location:
        """Where Ctrl-Right stops: the start of the next word, as on the other lines."""
        caret = self._caret()
        hit = _WORD_START.search(self.text[caret:])
        return self.document.get_location_from_index(
            len(self.text) if hit is None else caret + hit.start()
        )

    def action_text_start(self) -> None:
        self.move_cursor((0, 0))

    def action_text_end(self) -> None:
        self.move_cursor(self.document.end)

    def type_character(self, character: str) -> None:
        """Type one character, over the one at the cursor in overwrite mode.

        In overwrite mode a character at the end of a row is added, rather than replacing
        the line break.
        """
        if not (self.overwrite and self.selection.is_empty):
            self.write(character)
            return
        row, column = self.cursor_location
        end = (row, column + 1) if column < len(self.document[row]) else (row, column)
        self.replace(character, (row, column), end, maintain_selection_offset=False)

    def write(self, text: str) -> None:
        """Insert `text` at the cursor, replacing any selection."""
        self._write(text, *self._marked())

    def complete(self, start: int, value: str) -> None:
        """Replace the name from `start` up to the cursor."""
        self._write(value, start, self._caret())

    @property
    def before_cursor(self) -> str:
        """The text before the cursor, or before the selection that typing replaces."""
        return self.text[: self._marked()[0]]

    @property
    def cursor_position(self) -> int:
        """The cursor as an offset into the text, as the other lines give it."""
        return self._caret()

    @cursor_position.setter
    def cursor_position(self, offset: int) -> None:
        self.move_cursor(self.document.get_location_from_index(offset))

    def delete_selection(self) -> None:
        """Delete the selected text."""
        self._write("", *self._marked())

    # -- kill and yank -------------------------------------------------------

    def _contents(self) -> str:
        return self.text

    def _caret(self) -> int:
        return self.document.get_index_from_location(self.cursor_location)

    def _marked(self) -> tuple[int, int]:
        index = self.document.get_index_from_location
        start, end = sorted(map(index, self.selection))
        return start, end

    def _write(self, text: str, start: int, end: int) -> None:
        place = self.document.get_location_from_index
        self.replace(text, place(start), place(end), maintain_selection_offset=False)

    def action_delete_to_start_of_line(self) -> None:
        """Ctrl-U: kill the text before the cursor on its row, the row on screen where
        prose wraps."""
        self._kill(-1, super().action_delete_to_start_of_line)

    def action_delete_word_left(self) -> None:
        """Ctrl-W and Alt-Backspace: kill the word before the cursor."""
        self._kill(-1, super().action_delete_word_left)

    def action_delete_word_right(self) -> None:
        """Alt-Delete: kill the word after the cursor."""
        self._kill(1, super().action_delete_word_right)

    def action_delete_to_end_of_line(self) -> None:
        self._kill(1, super().action_delete_to_end_of_line)

    async def action_delete_to_end_of_line_or_delete_line(self) -> None:
        """Ctrl-K: kill to the end of the row, the row on screen where prose wraps, or
        at its end the line break, or the blank a paragraph wraps at."""
        await self._kill_async(
            1, super().action_delete_to_end_of_line_or_delete_line
        )

    def action_delete_line(self) -> None:
        """Ctrl-Shift-K: kill the row."""
        self._kill(1, super().action_delete_line)

    def delete(
        self, start: Location, end: Location, *, maintain_selection_offset: bool = True
    ) -> EditResult:
        """Delete the text between two locations, saving it if it's a kill."""
        if self._killing is None:
            return super().delete(
                start, end, maintain_selection_offset=maintain_selection_offset
            )
        index = self.document.get_index_from_location
        done: list[EditResult] = []
        delete = partial(
            TextArea.delete,
            self,
            start,
            end,
            maintain_selection_offset=maintain_selection_offset,
        )
        self._capture(index(start), index(end), lambda: done.append(delete()))
        return done[0]


class CompletionList(Band):
    """The possible completions of a name on the Author line or a file prompt.

    It opens above the input line with one name per row, the one currently shown on the
    line highlighted in inverse video. Directories keep their trailing separator.

    At most `MAX_ROWS` names are shown at once, scrolled to keep the highlight visible,
    with a count in the border title showing how many are hidden. That makes it usable
    for browsing a directory tree.
    """

    #: Maximum rows taken from the work area. Enough to take in a directory at a glance
    #: while leaving the newest expressions visible on a typical terminal.
    MAX_ROWS = 10

    #: Below this many free cells a description would be a fragment. A long
    #: name can use the whole row without squeezing the other rows' descriptions.
    MIN_DESCRIPTION = 16

    #: Screen rows needed for everything but the names: the list's two border rows, the
    #: rule, the two-row prompt band, the message and status lines, and one row of work
    #: area. On a short terminal the list shrinks rather than hide the input line.
    ROWS_ELSEWHERE = 8

    def __init__(self, *arguments: object, **named: object) -> None:
        super().__init__(*arguments, **named)
        #: What the list currently shows, kept for redrawing on resize, since the
        #: highlight bar and title depend on the width, unknown until layout.
        self._showing: tuple[list[str], int | None, str] = ([], None, "")
        self._descriptions: dict[str, str] | None = None
        #: Index of the name on the top row, for mapping clicked rows to names.
        self._first = 0

    def visible_rows(self, count: int) -> int:
        """How many of `count` names fit on screen at once."""
        author = self.app.query_one(AuthorText)
        extra = min(author.rows, author.MAX_ROWS) - 1 if author.display else 0
        room = self.app.size.height - self.ROWS_ELSEWHERE - extra
        return max(1, min(count, self.MAX_ROWS, room))

    def rows_for(self, count: int) -> int:
        """The list's height for `count` names, including borders."""
        return self.visible_rows(count) + 2

    def on_resize(self) -> None:
        """Redraw for the new width and height.

        The height is recomputed here too, since a shrinking terminal reduces the rows
        the list may take.
        """
        names, at, where = self._showing
        self.styles.height = self.rows_for(len(names))
        self.show(names, at, where, self._descriptions)

    def show(
        self,
        names: list[str],
        at: int | None,
        where: str,
        descriptions: dict[str, str] | None = None,
    ) -> None:
        """Draw the names, `at` highlighted, under a title naming `where`."""
        self._showing = (names, at, where)
        self._descriptions = descriptions
        rows = self.visible_rows(len(names))
        first = self._first = self._first_shown(len(names), at, rows)
        shown = names[first : first + rows]
        text = Text(style=self.colors["work"])
        width = self.size.width or max(1, self.app.size.width - 2)
        # Align the second column across the list so it stays put when scrolling.
        # Leave one blank at each edge and two between the columns.
        limit = width - 4 - self.MIN_DESCRIPTION
        lengths = map(cell_len, descriptions or ())
        column = max((n for n in lengths if n <= limit), default=0)
        for row, name in enumerate(shown):
            highlight = at is not None and first + row == at
            style = self.colors["selection"] if highlight else self.colors["work"]
            # One screen row per click target.
            name = name.replace("\n", " ").replace("\r", " ").replace("\t", " ")
            length = cell_len(name)
            description = descriptions.get(name) if descriptions else None
            if description and length <= column:
                room = width - column - 4
                if cell_len(description) > room:
                    head, _ = split_text(description, room - 1)
                    description = (head.rpartition(" ")[0] or head) + "…"
                text.append(set_cell_size(f" {name}", column + 3), style=style)
                ink = style if highlight else f"{style} dim"
                text.append(set_cell_size(description, room + 1) + "\n", style=ink)
                continue
            if description and "(" in name and length >= width:
                # Keep the function's name intact in preference to the arguments.
                name = name.partition("(")[0] + "("
                length = cell_len(name)
            # Keep both ends of a long name so files with a shared prefix can
            # still be told apart.
            if length >= width and width >= 5:
                left = (width - 4) // 2
                right = width - 4 - left
                start, _ = split_text(name, left)
                _, end = split_text(name, length - right)
                name = start + "..." + end
            text.append(set_cell_size(f" {name}", width) + "\n", style=style)
        self.border_title = self._title(where, len(names), first, len(shown))
        self.update(text)

    def name_at(self, offset: Offset) -> int | None:
        """The index of the name at screen cell `offset`, or None.

        Each name spans the full row, so only the row matters. Returns None on the
        border or past the last name.
        """
        names, _, _ = self._showing
        if not names:
            return None
        point = self.within(offset)
        if not 0 <= point.x < self.content_region.width:
            return None
        at = self._first + point.y
        return at if 0 <= point.y < self.visible_rows(len(names)) else None

    def _first_shown(self, count: int, at: int | None, rows: int) -> int:
        """The index of the first visible name, chosen to keep `at` visible."""
        if at is None or count <= rows:
            return 0
        # Center the highlighted name when possible.
        return max(0, min(at - rows // 2, count - rows))

    def _title(self, where: str, count: int, first: int, shown: int) -> str:
        """The border title: the directory, and how many names are showing.

        The count is always shown in full, and the directory is truncated from the left
        to fit, since the end of a path is the informative part.
        """
        seen = f"{first + 1}-{first + shown}"
        tally = f"{count}" if shown >= count else f"{seen} of {count}"
        # Leave room for the corners, padding and the hyphen between the two parts.
        room = self.width - len(tally) - 10
        if room <= 3:
            return f" {tally} "
        length = cell_len(where)
        if length > room:
            where = "..." + split_text(where, length - room + 3)[1]
        return f" {where} - {tally} "


class PopupMenu(Band):
    """A popup menu, as a right-click opens on an expression: a column of words in a
    frame, at the pointer, over everything else.

    Each word has the key that does the same at the command menu on its right, and its
    mnemonic underlined. The highlighted word is in inverse video like a menu band's,
    and a word that can't be invoked is greyed. The stylesheet keeps the menu on
    screen, however near an edge it opened.
    """

    #: Blanks between the longest word and the keys.
    GAP = 3

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        #: Which item each row shows, None for a rule.
        self._rows: list[int | None] = []

    def show(self, popup: Popup) -> None:
        """Draw `popup` where it opened."""
        items = [item for item in popup.items if item is not None]
        words = max(len(item.word) for item in items)
        keys = max(len(item.key) for item in items)
        width = 1 + words + self.GAP + keys + 1
        colors = self.colors
        rows: list[Text] = []
        self._rows = []
        for index, item in enumerate(popup.items):
            self._rows.append(None if item is None else index)
            if item is None:
                rows.append(Text("─" * width, style=colors["frame"]))
                continue
            label = f" {item.word.ljust(words)}{' ' * self.GAP}{item.key.rjust(keys)} "
            if not popup.takes(index):
                rows.append(Text(label, style=colors["option-disabled"]))
                continue
            style = colors["option-highlight" if index == popup.index else "option"]
            row = Text(label, style=style)
            at = 1 + item.word.lower().find(item.mnemonic)
            row.stylize("underline", at, at + 1)
            rows.append(row)
        self.update(Text("\n").join(rows))
        self.styles.offset = popup.at

    def item_at(self, offset: Offset) -> int | None:
        """The index of the item at screen cell `offset`, or None, as on a rule or
        outside the menu."""
        point = self.within(offset)
        inside = 0 <= point.x < self.content_region.width
        if not inside or not 0 <= point.y < len(self._rows):
            return None
        return self._rows[point.y]


class MenuBand(Band):
    """A menu of words, one of them highlighted in inverse video.

    Word positions are recorded while drawing, so clicks can be mapped to words. The
    title isn't clickable.

    The word under the mouse pointer is underlined, to show that the keyboard-driven
    menu is also clickable.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        #: The menu shown, kept for relayout on resize.
        self._showing: tuple[Menu, int | None] | None = None
        #: The text shown in place of a menu, likewise.
        self._said: str | None = None
        #: Each word's row, start column, end column, and index in the menu.
        self._words: list[tuple[int, int, int, int]] = []
        #: The screen cell under the pointer, or None. Stored as a cell rather than a
        #: word, so that after a redraw (a submenu opening, a resize) the word now at
        #: that cell is marked.
        self._pointer: Offset | None = None

    def say(self, text: str) -> None:
        """Show plain text instead of a menu.

        Used by demonstrations to show the comment for the expression just run. Text
        too long for one row is broken between words, as a menu's words are packed, and
        the band grows to hold the rows; text that fits is shown as it is.
        """
        self._showing = None
        self._said = text
        self._words = []
        room = self.room(1)
        if len(text) <= room:
            lines = [text]
        else:
            words = text.split()
            widths = [len(word) for word in words]
            rows = _packed(widths, range(len(words)), room, _WORD_GAP)
            gap = " " * _WORD_GAP
            lines = [gap.join(words[index] for index in row) for row in rows]
        style = self.colors["option"]
        self.put([Text(f" {line}", style=style, no_wrap=True) for line in lines])

    def show(self, menu: Menu, highlighted: int | None) -> None:
        """Render `menu`. `None` highlights nothing, as while Quit asks to confirm."""
        self._showing = (menu, highlighted)
        self._said = None
        prefix = f" {menu.title} "
        indent = " " * len(prefix)
        rows: list[Text] = []
        words: list[tuple[int, int, int, int]] = []
        for group in self._rows(menu, len(prefix)):
            row = len(rows)
            line, placed = self._line(
                menu, prefix if row == 0 else indent, group, highlighted
            )
            words += [(row, start, end, index) for start, end, index in placed]
            rows.append(line)
        self._mark(rows, words)
        shown = self.put(rows)
        self._words = [word for word in words if word[0] < shown]

    def point_at(self, offset: Offset | None) -> None:
        """Record the pointer at screen cell `offset`, or nowhere if None.

        Redraws only when the word under the pointer changes.
        """
        moved = self.word_at(offset) != self.word_at(self._pointer)
        self._pointer = offset
        if moved and self._showing is not None:
            self.show(*self._showing)

    def word_at(self, offset: Offset | None) -> int | None:
        """The index of the menu word at screen cell `offset`, or None."""
        if offset is None:
            return None
        point = self.within(offset)
        for row, start, end, index in self._words:
            if row == point.y and start <= point.x < end:
                return index
        return None

    def on_resize(self) -> None:
        """Relayout the menu, or the text, for the new terminal width."""
        if self._showing is not None:
            self.show(*self._showing)
        elif self._said is not None:
            self.say(self._said)

    def _mark(self, rows: list[Text], words: list[tuple[int, int, int, int]]) -> None:
        """Underline the word under the pointer, if any.

        Uses the new layout rather than the previous one, so a word that moved under a
        stationary pointer is the one marked.
        """
        if self._pointer is None:
            return
        point = self.within(self._pointer)
        for row, start, end, _ in words:
            if row == point.y and start <= point.x < end:
                rows[row].stylize(self.colors["option-pointed"], start, end)
                return

    def _rows(self, menu: Menu, prefix: int) -> list[list[int]]:
        """The words on each row, as indices into the menu.

        Every row has a prefix of the same width (the title, or an indent under it).

        The menu's own line break is kept while both lines fit, so eighty columns look
        like Derive. Otherwise all words are packed across rows, which takes fewer rows
        than wrapping each line separately.
        """
        room, widths = self.room(prefix), [len(word) for word in menu.words]
        break_at = min(menu.first_line, len(menu.words))
        named = [
            _packed(widths, range(0, break_at), room, _WORD_GAP),
            _packed(widths, range(break_at, len(widths)), room, _WORD_GAP),
        ]
        if all(len(rows) <= 1 for rows in named):
            return [row for rows in named for row in rows]
        return _packed(widths, range(len(widths)), room, _WORD_GAP)

    def _line(
        self,
        menu: Menu,
        prefix: str,
        indices: list[int],
        highlighted: int | None,
    ) -> tuple[Text, list[tuple[int, int, int]]]:
        """One row of the menu, and the columns of each word on it."""
        colors = self.colors
        text = Text(prefix, style=colors["option"], no_wrap=True)
        placed = []
        for position, index in enumerate(indices):
            if position:
                text.append(" " * _WORD_GAP)
            highlight = index == highlighted
            style = colors["option-highlight"] if highlight else colors["option"]
            at = len(text.plain)
            text.append(menu.words[index], style=style)
            placed.append((at, len(text.plain), index))
        return text, placed


class FieldBand(Band):
    """An Options dialog: its title and fields, with the active one editable.

    As in Derive, inactive fields show their value in parentheses, distinguishing the
    current setting from the one being edited.

    A line may also contain a plain word that isn't a field, such as the variable name
    between the two bounds in `Declare Variable Interval`.

    Positions of fields and their choices are recorded while drawing, so clicks can be
    mapped to a field or value. The layout depends on the width, so they can't be
    computed afterwards.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        #: The dialog shown, kept for relayout on resize.
        self._showing: DialogEditor | None = None
        #: Where each field and its choices were drawn.
        self._places: list[_Place] = []

    def show(self, editor: DialogEditor) -> None:
        self._showing = editor
        title = editor.dialog.title
        indent = " " * (len(title) + 2)
        rows: list[Text] = []
        places: list[_Place] = []
        index = 0
        for number, items in enumerate(editor.lines):
            prefix = f" {title} " if number == 0 else indent
            if not _captioned(items[0]):
                # An uncaptioned field starts with a space, so drop the title's trailing
                # space: `MANAGE BRANCH: Principal Real Any`. The value still starts at
                # the column the next line indents to.
                prefix = prefix[:-1]
            drawn: list[Text] = []
            # The field index of each item and its choices; None and () for plain words.
            owners: list[int | None] = []
            choices: list[_Choices] = []
            for item in items:
                if isinstance(item, str):
                    drawn.append(Text(item, style=self.colors["option"], no_wrap=True))
                    owners.append(None)
                    choices.append(())
                    continue
                text, offered = self._field(editor, item, active=index == editor.active)
                drawn.append(text)
                owners.append(index)
                choices.append(offered)
                index += 1
            # A line too wide for the terminal wraps between fields and continues under
            # the title, like a menu. A field is split only if it is too wide for a row
            # of its own; its choices then continue on rows indented under it.
            widths = [item.cell_len for item in drawn]
            tails = [cell_len(item.plain.rstrip()) for item in drawn]
            room = self.room(len(indent))
            packed = _packed(widths, range(len(drawn)), room, len(_FIELD_GAP), tails)
            laid: list[tuple[str, list[tuple[Text, int | None, _Choices]]]] = []
            for group in packed:
                lead = indent if laid else prefix
                at = group[0]
                if len(group) == 1 and tails[at] > room and choices[at]:
                    # The rows hang under the field, or further left if the widest
                    # choice, with its parentheses, would not fit there.
                    widest = max(len(value) for value, _, _ in choices[at]) + 2
                    hanging = max(1, min(len(indent) + _HANG, self.width - widest))
                    hang = " " * hanging
                    broken = _broken(drawn[at], choices[at], room, self.room(hanging))
                    for part, (piece, offered) in enumerate(broken):
                        start = hang if part else lead
                        laid.append((start, [(piece, owners[at], offered)]))
                else:
                    items = [(drawn[item], owners[item], choices[item]) for item in group]
                    laid.append((lead, items))
            for lead, pieces in laid:
                line = Text(lead, style=self.colors["option"], no_wrap=True)
                for position, (piece, owner, offered) in enumerate(pieces):
                    if position:
                        line.append(_FIELD_GAP)
                    column = len(line.plain)
                    line.append(piece)
                    if owner is not None:
                        places.append(
                            _Place(
                                len(rows),
                                column,
                                len(line.plain),
                                owner,
                                tuple(
                                    (value, column + start, column + end)
                                    for value, start, end in offered
                                ),
                            )
                        )
                rows.append(line)
        shown = self.put(rows)
        self._places = [place for place in places if place.row < shown]

    def field_at(self, offset: Offset) -> tuple[int, str | None] | None:
        """The field and choice at screen cell `offset`.

        The choice is None if the cell is on the field but not on a value, such as its
        label or a number field's padding. Returns None if the cell is on no field, such
        as a plain word or the title.
        """
        point = self.within(offset)
        for place in self._places:
            if place.row != point.y or not place.start <= point.x < place.end:
                continue
            for value, start, end in place.choices:
                if start <= point.x < end:
                    return place.index, value
            return place.index, None
        return None

    def on_resize(self) -> None:
        """Relayout the dialog for the new terminal width."""
        if self._showing is not None:
            self.show(self._showing)

    def _field(
        self, editor: DialogEditor, field: Field, active: bool
    ) -> tuple[Text, _Choices]:
        """A field as drawn, and the columns of its choices.

        The columns are relative to the field; the caller offsets them. Typed fields,
        and fields with too many choices to print, return no choices.
        """
        colors = self.colors
        # A field without a label prints only its value, as with interval strictness.
        label = f"{field.label}:" if field.label else ""
        text = Text(label, style=colors["option"], no_wrap=True)
        current = editor.value(field)
        if isinstance(field, NumberField | TextField):
            self._typed(text, editor, current, active, _width(field))
        elif not field.inline:
            # Too many choices to print, so only the current one is shown.
            style = colors["option-highlight"] if active else colors["option"]
            text.append(" ")
            text.append(str(current), style=style)
        elif active:
            return text, self._choices(text, field, current)
        else:
            return text, self._parenthesized(text, field, current)
        return text, ()

    def _typed(
        self,
        text: Text,
        editor: DialogEditor,
        current: str | int,
        active: bool,
        width: int,
    ) -> None:
        """Append a typed field's value, with the cursor if it is active."""
        if not active:
            text.append(f" {str(current).ljust(width)}")
            return
        cursor = self.colors["option-highlight"]
        typed = editor.text or ""
        text.append(" ")
        for position, character in enumerate(typed):
            text.append(character, style=cursor if position == editor.cursor else None)
        written = len(typed)
        if editor.cursor >= len(typed):
            # At the end of the text, the cursor occupies its own cell.
            text.append(" ", style=cursor)
            written += 1
        text.append(" " * max(0, width - written))

    def _choices(self, text: Text, field: ChoiceField, current: str | int) -> _Choices:
        colors = self.colors
        offered = []
        for choice in field.choices:
            text.append(" ")
            style = colors["option-highlight"] if choice == current else colors["option"]
            at = len(text.plain)
            text.append(choice, style=style)
            offered.append((choice, at, len(text.plain)))
        return tuple(offered)

    @staticmethod
    def _parenthesized(text: Text, field: ChoiceField, current: str | int) -> _Choices:
        """`Mode:(Character)Word`, where the parentheses replace the adjacent spaces.

        Each choice includes the blank before it, so a click between two choices lands
        on one of them.
        """
        offered = []
        for index, choice in enumerate(field.choices):
            at = len(text.plain)
            if choice == current:
                text.append(f"({choice})")
            elif index and field.choices[index - 1] == current:
                text.append(choice)
            else:
                text.append(f" {choice}")
            offered.append((choice, at, len(text.plain)))
        return tuple(offered)


class Panes(Container):
    """The region holding the windows, with their borders and contents.

    The work areas, one per window, are positioned absolutely over it, and the frame
    beneath draws the borders. Both are recomputed on resize, since divider positions
    depend on the size.
    """

    def drawing(self) -> Drawing:
        """The current border drawing, one row taller than this widget."""
        return self.app.windows.frame(self.size.height, self.size.width)

    def on_resize(self) -> None:
        self.app.place_windows()


class Frame(Band):
    """The borders around and between the windows.

    Blank with a single window, as in Derive, where an unsplit screen has no frame. Each
    window's number is drawn in its upper left corner, and the active window's number
    is in inverse video, the only indication of which window commands act on.
    """

    def render(self) -> Text:
        drawing = self.screen.query_one(Panes).drawing()
        colors = self.colors
        text = Text("\n".join(drawing.rows[:-1]), style=colors["frame"], no_wrap=True)
        active = self.app.windows.number - 1
        if active < len(drawing.numbers):
            row, column, width = drawing.numbers[active]
            at = sum(len(line) + 1 for line in drawing.rows[:row]) + column
            text.stylize(colors["selection"], at, at + width)
        return text


class MenuRule(Band):
    """The rule between the work area and the command bands.

    It is the bottom edge of the window frame, so it includes the corners and the ends
    of vertical dividers once the screen is split.
    """

    def render(self) -> Text:
        rule = self.screen.query_one(Panes).drawing().rows[-1]
        return Text(rule[: self.size.width], style=self.colors["frame"], no_wrap=True)


class StatusLine(Band):
    """Bottom line: selection annotation, current file, memory field, pane type.

    Everything on it refers to the active window: the annotation of its highlighted
    expression and its pane type. As in Derive, there is one status line regardless of
    the number of windows.
    """

    annotation = ""
    file = ""
    #: Memory used by the process, in place of Derive's muLISP free-heap gauge. Empty on
    #: platforms that don't report it.
    center = ""
    #: Mode indicators next to the memory field: `Ovr` in overwrite mode, `Lin` when the
    #: arrow keys move within the input line rather than the highlight. Each appears only
    #: in the non-default state, and neither when no line is being edited.
    flags = ""
    pane = "Rederive Algebra"

    def on_mount(self) -> None:
        self._read_memory()
        self.set_interval(_MEMORY_PERIOD, self._read_memory)

    def _read_memory(self) -> None:
        """Update the memory field, repainting only when it changes."""
        center = memory.label()
        if center != self.center:
            self.center = center
            self.refresh()

    def show(
        self, annotation: str, file: str = "", flags: str = "", pane: str = ""
    ) -> None:
        self.annotation = annotation
        self.file = file
        self.flags = flags
        if pane:
            self.pane = pane
        self.refresh()

    def indicate(self, flags: str) -> None:
        """Update only the mode indicators.

        A full refresh would need to know which band the interrupted command had up.
        """
        if flags != self.flags:
            self.flags = flags
            self.refresh()

    def render(self) -> Text:
        style = self.colors["status"]
        width = max(self.size.width, len(self.pane) + 2)
        text = Text(" ", no_wrap=True)
        text.append(self.annotation, style=style)
        used = 1 + len(self.annotation)
        if self.file:
            file_at = max(used + 1, _FILE_COLUMN)
            text.append(" " * (file_at - used))
            text.append(self.file, style=style)
            used = file_at + len(self.file)
        center_at = max(used + 1, (width - len(self.center)) // 2)
        text.append(" " * (center_at - used))
        text.append(self.center, style=style)
        used = center_at + len(self.center)
        if self.flags:
            text.append(" ")
            text.append(self.flags, style=style)
            used += 1 + len(self.flags)
        pane_at = max(used + 1, width - 1 - len(self.pane))
        text.append(" " * (pane_at - used))
        text.append(self.pane, style=style)
        return text
