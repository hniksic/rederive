"""The help dialog: a topic tree beside a reading pane, over the dimmed worksheet.

Up and Down preview the visible entries. Enter and Right expand a topic, move
to its first page if already expanded, or focus the reader on a page. Left
returns to the tree or folds a topic. Page Up and Page Down scroll within the page.
Backspace returns to the previous view, including its scroll position and selection.

Search with /. Up and Down preview results without adding them to history. Enter
accepts one, Esc restores the view before the search. Another / recalls the last
accepted query and result. Names and commands lead to their table row, text matches
to the first occurrence in the page.

On the page, Tab and Shift-Tab pick its examples, programs and links in turn (see
`HelpScreen`). Enter follows a link or copies the rest, and a click on an example or a
program copies it too.

Below `NARROW` columns the tree and the page take turns at the whole width.
Left returns to the tree and Esc closes help at either width. F toggles full-width
reading in a wide terminal. W switches between wrapped code and scrolling sideways
with Shift-Left/Right.

Every color comes from the `$rd-*` slots, styled in `rederive.tcss`. Code blocks are
shown plain, since syntax highlighting would bring colors of its own.
"""

from __future__ import annotations

import ast
import re
import textwrap
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from typing import Any

from rich.cells import cell_len
from rich.segment import Segment
from rich.style import Style
from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.content import Content
from textual.geometry import Region, Size
from textual.screen import ModalScreen
from textual.strip import Strip
from textual.timer import Timer
from textual.widget import Widget
from textual.widgets import Input, Label, OptionList, Static
from textual.widgets.markdown import Markdown, MarkdownBlock, MarkdownFence
from textual.widgets.option_list import Option

from rederive.model import help as helps
from rederive.model.settings import Settings

#: Below this width the tree and the page alternate instead of sitting side by side.
NARROW = 80

#: Below this width, reclaim the outer margins and some of the page padding.
COMPACT = 96

#: The separator between a topic and a sub-topic, in the line over the page.
CRUMB = " \N{SINGLE RIGHT-POINTING ANGLE QUOTATION MARK} "

#: Disclosure markers on topics, and the current page under an open topic.
OPEN = "▾ "
FOLDED = "▸ "
SHOWN = "• "

#: The style of a link picked. The link's own colors are drawn over any a span gives
#: it, so it is picked by showing them in inverse video.
PICKED_LINK = "reverse"

#: The marker at the right edge of every snippet's first line: it can be copied.
MARKER = "\N{TWO JOINED SQUARES}"

#: What the footer says for a while after a copy, and for how many seconds.
COPIED = "Copied"
COPIED_SECONDS = 1.5

#: What a search result's kind is shown as, after its label.
KIND_NOTES = {"command": "command", "library": "utility", "text": "text"}


class PlainFence(MarkdownFence):
    """A code block shown as written, in the text color.

    A block marked `examples` or `program` holds snippets to copy (`helps.snippets`).
    Each has `MARKER` at the right edge of its first line, in the option color.
    Long lines wrap for display only. The snippet picked from the keyboard is drawn in the
    highlight, and the one under the pointer in the selection color, each across the
    block. A click copies the snippet under the pointer and picks it.
    """

    def __init__(self, markdown: Markdown, token: Any, code: str) -> None:
        super().__init__(markdown, token, code)
        self.snippets = helps.snippets(token.info, code)
        self.found: int | None = None
        self._wrap_width: int | None = None
        self._rows: list[str] = []
        self._offsets: list[int] = []
        #: The snippet picked and the one under the pointer, by index, or None.
        self.picked: int | None = None
        self.pointed: int | None = None

    @classmethod
    def highlight(
        cls, code: str, language: str, ansi: bool = False, dark: bool = False
    ) -> Content:
        return Content(code)

    def compose(self) -> ComposeResult:
        yield FenceCode(id="code-content")

    def rows(self, width: int) -> list[str]:
        """Wrap the code, recording which display row starts each source line."""
        if self._wrap_width == width:
            return self._rows
        starts = {snippet.lines[0] for snippet in self.snippets}
        self._rows = []
        self._offsets = [0]
        for number, text in enumerate(self.code.split("\n")):
            room = width - len(MARKER) - 1 if number in starts else width
            indent = len(text) - len(text.lstrip()) + 2
            wrapped = textwrap.wrap(
                text,
                width=max(1, room),
                subsequent_indent=" " * indent if indent < room // 2 else "",
                break_on_hyphens=False,
            )
            self._rows.extend(wrapped or [""])
            self._offsets.append(len(self._rows))
        self._wrap_width = width
        return self._rows

    def wrap_code(self, wrap: bool) -> None:
        """In the unwrapped view, make the label wide enough for the longest line."""
        width = max(map(cell_len, self.code.splitlines()), default=0)
        # Allow for the copy marker, its space and the label's padding.
        self.query_one(FenceCode).styles.min_width = None if wrap else width + 4
        self.set_class(not wrap, "-unwrapped")

    def line_offset(self, number: int) -> int:
        """The display row at which a source line starts."""
        self.rows(self.query_one(FenceCode).content_size.width)
        return self._offsets[number]

    def snippet_lines(self, index: int) -> tuple[int, int]:
        """The display rows of a snippet, for scrolling and mouse clicks."""
        first, last = self.snippets[index].lines
        return self.line_offset(first), self.line_offset(last)

    def snippet_at(self, line: int) -> int | None:
        """The snippet taking up `line` of the block, or None."""
        for index in range(len(self.snippets)):
            first, last = self.snippet_lines(index)
            if first <= line < last:
                return index
        return None

    def pick(self, index: int | None) -> None:
        self.picked = index
        self.query_one(FenceCode).refresh()

    def point(self, index: int | None) -> None:
        if index != self.pointed:
            self.pointed = index
            self.query_one(FenceCode).refresh()

    def drawn(self, width: int) -> Content:
        """The block drawn `width` cells wide."""
        rows = self.rows(width)
        styles = self.app.palette.styles  # type: ignore[attr-defined]
        shown: dict[int, str] = {}
        if self.found is not None:
            start, end = self._offsets[self.found : self.found + 2]
            shown.update(dict.fromkeys(range(start, end), styles["option-highlight"]))
        for index, style in (
            (self.pointed, styles["selection"]),
            (self.picked, styles["option-highlight"]),
        ):
            if index is not None and index < len(self.snippets):
                first, last = self.snippet_lines(index)
                shown.update(dict.fromkeys(range(first, last), style))
        starts = {self._offsets[snippet.lines[0]] for snippet in self.snippets}
        lines: list[Content] = []
        for number, text in enumerate(rows):
            style = shown.get(number)
            if number in starts:
                room = max(0, width - len(MARKER) - 1)
                text = text.ljust(room) + " "
                line = Content.assemble(
                    Content.styled(text, style or ""),
                    Content.styled(MARKER, style or styles["option"]),
                )
            elif style is None:
                line = Content(text)
            else:
                line = Content.styled(text.ljust(width), style)
            lines.append(line)
        return Content("\n").join(lines)


class FenceCode(Label):
    """The lines of a code block, which follow the pointer over its snippets."""

    @property
    def fence(self) -> PlainFence:
        parent = self.parent
        assert isinstance(parent, PlainFence)
        return parent

    def get_content_height(self, container: Size, viewport: Size, width: int) -> int:
        return len(self.fence.rows(width))

    def render(self) -> Content:
        return self.fence.drawn(self.content_size.width)

    def _snippet(self, event: events.MouseEvent) -> int | None:
        offset = event.get_content_offset(self)
        return None if offset is None else self.fence.snippet_at(offset.y)

    def on_mouse_move(self, event: events.MouseMove) -> None:
        self.fence.point(self._snippet(event))

    def on_leave(self, event: events.Leave) -> None:
        self.fence.point(None)

    def on_click(self, event: events.Click) -> None:
        index = self._snippet(event)
        if index is not None:
            event.stop()
            self.screen.clicked(self.fence, index)  # type: ignore[attr-defined]


class HelpTable(MarkdownBlock):
    """A table, drawn as lines of text rather than a grid of widgets.

    Columns take their natural widths when the table fits. Otherwise we reserve
    half the room for descriptions where possible. In two-column tables a long
    name can take a line of its own above the indented description.
    """

    #: Columns between two cells.
    GAP = 2

    def __init__(self, markdown: Markdown, token: Any) -> None:
        super().__init__(markdown, token)
        self.headers: list[Content] = []
        self.rows: list[list[Content]] = []
        #: The highlighted row, 0 for the header, or None.
        self.found: int | None = None
        #: The link picked, as its body row, its cell and its span in the cell, or None.
        self.picked: tuple[int, int, int, int] | None = None
        #: The lines of each body row in the drawing, as (first, past the last).
        self.row_lines: dict[int, tuple[int, int]] = {}
        #: The width, highlighted row and picked link the lines were last made for, and
        #: the lines.
        self._made: tuple[int, int | None, tuple[int, ...] | None] | None = None
        self._lines: list[Content] = []

    def compose(self) -> ComposeResult:
        # The header and body cells were parsed as blocks of their own; only their
        # contents are kept.
        for block in _flattened(self):
            if block.name == "th_open":
                self.headers.append(block._content)
            elif block.name == "tr_open":
                self.rows.append([])
            elif block.name == "td_open" and self.rows:
                self.rows[-1].append(block._content)
        self.rows = [row for row in self.rows if row]
        self._blocks.clear()
        return iter(())

    def get_content_height(self, container: Size, viewport: Size, width: int) -> int:
        # The lines are made for the width the layout offers, so the table has its
        # height in the layout that first shows it.
        return len(self.lines(width))

    def render(self) -> Content:
        return Content("\n").join(self.lines(self.size.width))

    def mark(self, row: int | None) -> None:
        """Highlight `row`, or none."""
        self.found = row
        self.refresh()

    def pick(self, link: tuple[int, int, int, int] | None) -> None:
        """Highlight a link, given as `links` gives it, or none."""
        self.picked = link
        self.refresh()

    def links(self) -> Iterator[tuple[tuple[int, int, int, int], str]]:
        """Each link in the body rows, as (row, cell, start, end), and its target."""
        for number, row in enumerate(self.rows, 1):
            for column, cell in enumerate(row):
                for start, end, href in _links(cell):
                    yield (number, column, start, end), href

    def lines(self, width: int) -> list[Content]:
        """The table drawn `width` cells wide."""
        if not width or not self.headers:
            return []
        made = (width, self.found, self.picked)
        if self._made == made:
            return self._lines
        styles = self.app.palette.styles  # type: ignore[attr-defined]
        header = "option-highlight" if self.found == 0 else "option"
        # A title spans both columns and doesn't count towards either width.
        title = len(self.headers) == 2 and not self.headers[1].plain
        labels = [Content(), Content()] if title else self.headers
        widths = _fitted(labels, self.rows, width, self.GAP)
        lines = _row(
            self.headers[:1] if title else self.headers,
            [width] if title else widths,
            self.GAP,
            styles[header] + " bold",
        )
        rule = "\N{BOX DRAWINGS LIGHT HORIZONTAL}" * width
        lines.append(Content.styled(rule, styles["frame"]))
        self.row_lines = {}
        for number, row in enumerate(self.rows, 1):
            first = len(lines)
            style = styles["option-highlight"] if number == self.found else ""
            if self.picked is not None and self.picked[0] == number:
                _, column, start, end = self.picked
                row = list(row)
                row[column] = row[column].stylize(PICKED_LINK, start, end)
            lines += _row(row, widths, self.GAP, style, width)
            self.row_lines[number] = (first, len(lines))
        self._made, self._lines = made, lines
        return lines

    def row_region(self, row: int) -> Region | None:
        """Where body row `row` is, relative to this table."""
        if row not in self.row_lines:
            return None
        first, last = self.row_lines[row]
        return Region(0, first, self.size.width, last - first)


def _links(content: Content) -> Iterator[tuple[int, int, str]]:
    """The links in a block's text: the span of each, and its target."""
    for span in content.spans:
        meta = getattr(span.style, "meta", None) or {}
        action = _LINK.fullmatch(str(meta.get("@click", "")))
        if action is not None:
            yield span.start, span.end, ast.literal_eval(action.group(1))


#: The click action of a link, with its target as a Python literal.
_LINK = re.compile(r"link\((.*)\)")


def _line_of(content: Content, offset: int, width: int) -> int:
    """The line that character `offset` of `content` is on, wrapped `width` wide."""
    plain = content.plain
    at = 0
    for number, line in enumerate(content.wrap(max(1, width))):
        text = line.plain.strip()
        found = plain.find(text, at) if text else at
        if found > offset:
            return max(0, number - 1)
        at = found + len(text)
        if offset < at:
            return number
    return 0


def _flattened(block: MarkdownBlock) -> Iterator[MarkdownBlock]:
    for child in block._blocks:
        yield child
        yield from _flattened(child)


def _fitted(
    headers: list[Content], rows: list[list[Content]], width: int, gap: int
) -> list[int]:
    """Column widths for a table drawn `width` cells wide."""
    columns = len(headers)
    cells = [headers, *rows]
    widths = [
        max(
            (
                max((line.cell_length for line in row[column].split("\n")), default=0)
                for row in cells
                if column < len(row)
            ),
            default=0,
        )
        for column in range(columns)
    ]
    least = [
        max(
            (
                max((cell_len(word) for word in row[column].plain.split()), default=1)
                for row in cells
                if column < len(row)
            ),
            default=1,
        )
        for column in range(columns)
    ]
    room = width - gap * (columns - 1)
    last = columns - 1
    # The last column, where the descriptions are, keeps half the room, or what it
    # needs if that is less: the other columns give up a cell at a time, the widest
    # first, never below their longest word.
    wanted = min(widths[last], max(room // 2, least[last]))
    if columns == 2 and sum(widths) > room and room > wanted:
        left = _name_width(rows, headers[0].cell_length, room - wanted, room)
        return [left, min(widths[1], room - left)]
    while sum(widths[:last]) + wanted > room:
        shrinkable = [
            column for column in range(last) if widths[column] > least[column]
        ]
        if not shrinkable:
            break
        widths[max(shrinkable, key=lambda column: widths[column])] -= 1
    widths[last] = max(least[last], min(widths[last], room - sum(widths[:last])))
    if sum(widths) > room:
        # Words longer than their column are folded.
        widths = [max(1, room * share // max(1, sum(widths))) for share in widths]
    return widths


def _name_width(
    rows: list[list[Content]], label: int, widest: int, room: int
) -> int:
    """Choose the shortest table, breaking ties in favor of more side-by-side rows."""
    # Widening the column only helps when another name fits. Longer names use
    # the full table width, so their height is independent of the split.
    candidates = {
        name.cell_length for name, _ in rows if label <= name.cell_length <= widest
    }

    def score(left: int) -> tuple[int, int]:
        right = room - left
        extra = separate = 0
        for name, description in rows:
            if name.cell_length > left:
                separate += 1
            if description.cell_length > right:
                extra += len(description.wrap(right)) - 1
        return separate + extra, separate

    # If every name stands alone, only the header and gap need space on the left.
    return min(candidates, key=score, default=min(label, widest))


def _row(
    cells: list[Content], widths: list[int], gap: int, style: str, width: int = 0
) -> list[Content]:
    """The lines of one table row, its cells wrapped to their columns."""
    lines: list[Content] = []
    if width and len(widths) == 2 and cells[0].cell_length > widths[0]:
        lines = _row(cells[:1], [width], gap, style, width)
        cells = [Content(), cells[1]]
    wrapped = [
        cell.wrap(column) if column else [Content()]
        for cell, column in zip(cells, widths)
    ]
    height = max((len(lines) for lines in wrapped), default=1)
    for index in range(height):
        parts: list[Content] = []
        for column, (cell, size) in enumerate(zip(wrapped, widths)):
            text = cell[index] if index < len(cell) else Content()
            text = text.pad_right(size - text.cell_length)
            parts.append(text if column == len(widths) - 1 else text.pad_right(gap))
        line = Content("").join(parts).rstrip()
        if width:
            line = line.pad_right(width - line.cell_length)
        lines.append(line.stylize(style) if style else line)
    return lines


class HelpDocument(Markdown):
    """A page of help, its links handled by the dialog rather than a browser."""

    BLOCKS = {
        **Markdown.BLOCKS,
        "fence": PlainFence,
        "code_block": PlainFence,
        "table_open": HelpTable,
    }

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(parser_factory=helps.parser, open_links=False, **kwargs)


@dataclass(frozen=True)
class Spot:
    """An item of the page on screen (`helps.Item`), and where it is drawn.

    `at` says where in `block`: the index of the snippet in a code block, the link as
    `HelpTable.links` gives it in a table, and the span of the link in the text of any
    other block.
    """

    kind: str
    text: str
    block: MarkdownBlock
    at: Any

    @property
    def copied(self) -> bool:
        """Whether the item is something to copy rather than a link."""
        return self.kind != "link"


@dataclass(frozen=True)
class HelpView:
    """A location in help, independent of the widgets used to display it."""

    place: helps.Place
    match: str = ""
    query: str = ""
    result: int = 0
    scroll: int | None = None
    tree_scroll: int | None = None
    picked: int | None = None
    reading: bool = False
    expanded: frozenset[str] = frozenset()
    full: bool = False
    wrap: bool = True
    pan: int = 0

    @property
    def address(self) -> str:
        return self.place.address


@dataclass(frozen=True)
class Closed:
    """Where to reopen help, and any text to insert on the waiting line."""

    view: HelpView
    insert: str | None = None


class HelpPage(VerticalScroll, inherit_bindings=False):
    """The reading pane.

    Enter acts on the item picked, and F3 inserts it on the line help was opened from.
    """

    BINDINGS = [
        Binding("up", "scroll_up", "Scroll up", show=False),
        Binding("down", "scroll_down", "Scroll down", show=False),
        Binding("home", "scroll_home", "Top", show=False),
        Binding("end", "scroll_end", "Bottom", show=False),
        Binding("pageup", "page_up", "Page up", show=False),
        Binding("pagedown", "page_down", "Page down", show=False),
        Binding("enter", "screen.act", "Act", show=False),
        Binding("f3", "screen.insert", "Insert", show=False),
        Binding("w", "screen.wrap", "Wrap code", show=False),
        Binding("shift+left", "screen.pan(-1)", "Pan left", show=False),
        Binding("shift+right", "screen.pan(1)", "Pan right", show=False),
    ]

    def on_resize(self, event: events.Resize) -> None:
        # A previously hidden page only knows whether it scrolls after layout.
        if isinstance(self.screen, HelpScreen) and self.screen.reading:
            self.screen._shown()

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        super().watch_scroll_y(old_value, new_value)
        if isinstance(self.screen, HelpScreen):
            self.screen.scrolled()

    def on_blur(self, event: events.Blur) -> None:
        if isinstance(self.screen, HelpScreen):
            self.screen.unpick()

    def action_page_up(self) -> None:
        self.scroll_page_up(animate=False)

    def action_page_down(self) -> None:
        self.scroll_page_down(animate=False)


def _line(text: str) -> Text:
    """A line of the tree. The stylesheet cuts it short rather than wrap it."""
    return Text(text)


class TopicList(OptionList):
    """The topic tree, or the search results while a query is typed.

    A key that moves the highlight tells the dialog before the next key is handled.
    """

    BINDINGS = (
        Binding("enter,right", "screen.open", "Open", show=False),
    )

    # When reopening help the list has no size until the first layout.
    initial_scroll: int | None = None

    def render_line(self, y: int) -> Strip:
        """Keep the hover underline on the label and the mouse target on the row."""
        strip = super().render_line(y)
        if not any(part.style and part.style.underline for part in strip):
            return strip
        text = strip.text
        label = text.strip()
        if label.startswith((OPEN, FOLDED, SHOWN)):
            label = label[2:]
        start = cell_len(text[:text.index(label)])
        end = start + cell_len(label)

        def plain(part: Strip) -> Strip:
            return Strip(Segment.apply_style(part, post_style=Style(underline=False)))

        return Strip.join(
            [plain(strip.crop(0, start)), strip.crop(start, end), plain(strip.crop(end))]
        )

    def on_resize(self) -> None:
        if self.initial_scroll is not None:
            self.scroll_to(y=self.initial_scroll, animate=False, immediate=True)
            self.initial_scroll = None
        self.scroll_to_highlight()

    def _walk(self, move: Callable[[], None]) -> None:
        self.screen.walk(move)  # type: ignore[attr-defined]

    def action_cursor_up(self) -> None:
        # The list ends at its first and last lines: the highlight doesn't wrap around.
        if self.highlighted:
            self._walk(super().action_cursor_up)

    def action_cursor_down(self) -> None:
        if self.highlighted is None or self.highlighted < self.option_count - 1:
            self._walk(super().action_cursor_down)

    def action_first(self) -> None:
        self._walk(super().action_first)

    def action_last(self) -> None:
        self._walk(super().action_last)

    def action_page_up(self) -> None:
        self._walk(super().action_page_up)

    def action_page_down(self) -> None:
        self._walk(super().action_page_down)


class HelpScreen(ModalScreen[Closed]):
    """The help dialog. Dismissed with the page last shown, and what to insert.

    The items of the page shown, its examples, programs and links in the order they
    appear, can be picked: Tab and Shift-Tab step through them while the page has the
    keys, Enter follows a link or copies the rest, and, with `line`, when help was
    opened from a line that takes an expression, F3 closes help to insert the example
    or program there. With nothing picked, Tab picks the first item not above the view,
    and Shift-Tab returns to the tree, as Tab and Shift-Tab do past the last and the
    first item. The pick is let go when it is scrolled out of view, when the page loses
    the keys, and when another page is shown.

    The tree has the keys at first, or with `read` the page.
    """

    BINDINGS = [
        Binding("escape", "escape", "Close", show=False),
        Binding("q", "escape", "Close", show=False),
        Binding("slash", "search", "Search", show=False),
        Binding("backspace", "back", "Back", show=False),
        Binding("f", "full", "Full width", show=False),
        Binding("left", "topics", "Topics", show=False),
        Binding("tab", "switch(1)", "Pane", priority=True, show=False),
        Binding("shift+tab", "switch(-1)", "Pane", priority=True, show=False),
    ]

    def __init__(
        self,
        document: helps.Document,
        settings: Settings,
        place: helps.Place | HelpView,
        line: bool = False,
        read: bool = False,
    ) -> None:
        super().__init__()
        self.document = document
        self.line = line
        self.settings = settings
        self.view = (
            place if isinstance(place, HelpView) else HelpView(place, reading=read)
        )
        self.history: list[HelpView] = []
        self.expanded = set(self.view.expanded)
        self._before_search: HelpView | None = None
        self._match: tuple[MarkdownBlock, int] | None = None
        #: The search results the list shows, or None while it shows the tree.
        self.results: list[helps.Entry] | None = None
        #: The query the results are for.
        self._query = ""
        self._wanted: HelpView | None = None
        self.fetching = False
        #: The items of the page shown, found when first wanted, and the one picked.
        self._spots: list[Spot] | None = None
        self.picked: Spot | None = None
        #: The timer that ends the footer saying something was copied, while it does.
        self._copied: Timer | None = None

    def compose(self) -> ComposeResult:
        with Vertical(id="help-dialog") as dialog:
            dialog.border_title = "Help"
            with Horizontal(id="help-body"):
                with Vertical(id="help-side"):
                    yield Input(placeholder="/ search", id="help-search", compact=True)
                    yield Static("No matches", id="help-empty")
                    yield TopicList(id="help-topics")
                with Vertical(id="help-reader"):
                    yield Static(id="help-crumb")
                    with HelpPage(id="help-page"):
                        yield HelpDocument(id="help-document")
            yield Static(id="help-keys")

    async def on_mount(self) -> None:
        self._layout(self.size.width)
        self.tree.initial_scroll = self.view.tree_scroll
        self._point(self.view)
        (self.page if self.view.reading else self.tree).focus()
        self._wanted = self.view
        self.fetching = True
        await self._load()

    @property
    def address(self) -> str:
        return self.view.address

    # -- parts -------------------------------------------------------------

    @property
    def tree(self) -> TopicList:
        return self.query_one(TopicList)

    @property
    def search(self) -> Input:
        return self.query_one("#help-search", Input)

    @property
    def page(self) -> HelpPage:
        return self.query_one(HelpPage)

    @property
    def markdown(self) -> HelpDocument:
        return self.query_one(HelpDocument)

    @property
    def narrow(self) -> bool:
        return self.query_one("#help-dialog").has_class("-narrow")

    @property
    def reading(self) -> bool:
        """Whether the page has the keys (and, when narrow, the whole width)."""
        return self.focused is self.page

    # -- layout ------------------------------------------------------------

    def on_resize(self, event: events.Resize) -> None:
        was_narrow = self.narrow
        self._layout(event.size.width)
        if was_narrow and not self.narrow and self.results:
            self._preview(self.tree.highlighted or 0)

    def _layout(self, width: int) -> None:
        dialog = self.query_one("#help-dialog")
        dialog.set_class(width < NARROW, "-narrow")
        dialog.set_class(width < COMPACT, "-compact")
        self._shown()

    def _shown(self) -> None:
        """Show the active pane and fit complete hints into the footer."""
        dialog = self.query_one("#help-dialog")
        dialog.set_class(self.reading, "-reading")
        dialog.set_class(self.view.full and self.reading, "-full")
        self.tree.set_class(self.results is not None, "-results")
        self.query_one("#help-empty").display = self.results == []
        styles = self.app.palette.styles  # type: ignore[attr-defined]
        hints = Text(" ")
        gap = " " if self.size.width < COMPACT else "  "
        width = self.size.width - (2 if self.size.width < COMPACT else 6)
        if self._copied is not None:
            hints.append(COPIED + "  ", styles["option"])
        # Leave room for the way out even when some navigation hints don't fit.
        reserve = len(gap + "Esc close")
        for key, meaning in self._hints():
            if key == "Esc":
                reserve = 0
            if hints.cell_len + cell_len(key + " " + meaning) <= width - reserve:
                hints.append(key, styles["option"])
                hints.append(f" {meaning}{gap}", styles["work"])
        self.query_one("#help-keys", Static).update(hints)

    def _hints(self) -> Iterator[tuple[str, str]]:
        if self.focused is self.search or self.results is not None:
            if self.results:
                yield "↑↓", "result"
                yield "Enter", "go"
            yield "Esc", "cancel"
            return
        if self.reading:
            if self.picked is not None:
                yield "Enter", "copy" if self.picked.copied else "follow"
                if self.picked.copied and self.line:
                    yield "F3", "insert"
            elif self.page.max_scroll_y:
                yield "↑↓", "scroll"
            if not self.view.wrap:
                yield "Shift+←→", "pan"
                yield "W", "wrap"
            if self._tab_selects():
                yield "Tab", "select"
            elif not self.narrow:
                yield "Tab", "pane"
            yield "←", "topics"
        else:
            yield "↑↓", "browse"
            if self.address != self._topic():
                yield "Enter/→", "read"
            elif self.address in self.expanded:
                yield "Enter/→", "first page"
            else:
                yield "Enter/→", "expand"
            if self._topic() in self.expanded:
                yield "←", "fold"
            if self.narrow and self.address == self._topic() and self._has_text():
                yield "Tab", "intro"
        yield "/", "search"
        yield "Esc", "close"
        if self.history:
            yield "⌫", "back"
        if not self.narrow and self._has_text():
            yield "F", "split" if self.reading and self.view.full else "full"
        if self.reading:
            if self.view.wrap and self.markdown.query(PlainFence):
                yield "W", "unwrap"
            if self.page.max_scroll_y:
                yield "PgUp/PgDn", "scroll"

    def _tab_selects(self) -> bool:
        """Tab returns to the tree after the final item or below it."""
        if self.fetching or not self.spots:
            return False
        last = self.spots[-1]
        if self.picked is not None:
            return self.picked != last
        return self._place(last)[0] >= self._view()[0]

    def on_descendant_focus(self, event: events.DescendantFocus) -> None:
        if self.reading and self.results:
            # Clicking in a preview accepts it just as Enter does.
            self._go_to_result(self.tree.highlighted or 0)
        if self.results is None and self.focused is not self.search:
            self._before_search = None
        self._shown()

    def action_full(self) -> None:
        if self.narrow or self.results is not None or not self._has_text():
            return
        self.view = replace(self.view, full=not (self.reading and self.view.full))
        self.page.focus()
        self._shown()
        self.call_after_refresh(self._reveal_selection)

    def action_wrap(self) -> None:
        if not self.markdown.query(PlainFence):
            return
        self.view = replace(self.view, wrap=not self.view.wrap, pan=0)
        for block in self.markdown.query(PlainFence):
            block.wrap_code(self.view.wrap)
        self._shown()
        self.call_after_refresh(self._reveal_selection)

    def action_pan(self, direction: int) -> None:
        if self.view.wrap:
            return
        blocks = list(self.markdown.query(PlainFence))
        limit = max((block.max_scroll_x for block in blocks), default=0)
        pan = max(0, min(limit, self.view.pan + direction * 8))
        self.view = replace(self.view, pan=pan)
        for block in blocks:
            block.scroll_to(x=pan, animate=False, immediate=True)

    # -- showing a page ----------------------------------------------------

    def _snapshot(self) -> HelpView:
        """Save widget state only when it belongs to the current page."""
        view = replace(
            self.view,
            tree_scroll=round(self.tree.scroll_y),
            expanded=frozenset(self.expanded),
            reading=self.reading,
        )
        if self.fetching:
            return view
        return replace(
            view,
            scroll=round(self.page.scroll_y),
            picked=self.spots.index(self.picked) if self.picked is not None else None,
        )

    def go(self, place: helps.Place, *, previous: HelpView | None = None) -> None:
        """Navigate immediately. During rapid navigation only load the last page."""
        if self.document.page(place.address) is None:
            return
        if place != self.view.place or self.view.match:
            self.history.append(previous or self._snapshot())
        self._visit(
            HelpView(
                place,
                query=self.view.query,
                result=self.view.result,
                full=self.view.full,
                reading=self.reading,
            )
        )

    def _visit(self, view: HelpView) -> None:
        self._point(view)
        self._wanted = view
        if not self.fetching:
            self.fetching = True
            self.run_worker(self._load(), group="help")

    def _point(self, view: HelpView) -> None:
        self.view = view
        page = self.document.page(view.address)
        assert page is not None
        self.query_one("#help-crumb", Static).update(CRUMB.join(page.crumbs))
        if self.results is None:
            if page.title:
                self.expanded.add(self._topic())
            self._fill_tree(view.tree_scroll)
        self._shown()

    async def _load(self) -> None:
        """Display the latest requested page, then locate the match after layout."""
        try:
            while self._wanted is not None:
                view, self._wanted = self._wanted, None
                page = self.document.page(view.address)
                assert page is not None
                self.picked, self._spots = None, None
                source = self.document.text(page, self.settings)
                await self.markdown.update(source or "Choose a page in the topic tree.")
                self._spots = None
                if self._wanted is not None:
                    continue
                self.page.scroll_home(animate=False, immediate=True)
                if not view.wrap:
                    for block in self.markdown.query(PlainFence):
                        block.wrap_code(False)
                self._mark(view)
                self._shown()
                self.call_after_refresh(self._restore, view)
        finally:
            self.fetching = False

    def _mark(self, view: HelpView) -> None:
        """Mark the indexed row or the first occurrence of a full-text match."""
        self._match = None
        place = view.place
        if place.table is not None and place.row is not None:
            tables = list(self.markdown.query(HelpTable))
            if place.table < len(tables):
                tables[place.table].mark(place.row)
                self._match = tables[place.table], place.row
            return
        if not view.match:
            return
        pattern = re.compile(re.escape(view.match.strip()), re.IGNORECASE)
        for block in self.markdown.query(MarkdownBlock):
            if isinstance(block, HelpTable):
                for row, cells in enumerate([block.headers, *block.rows]):
                    if any(pattern.search(cell.plain) for cell in cells):
                        block.mark(row)
                        self._match = block, row
                        return
            elif isinstance(block, PlainFence):
                for number, line in enumerate(block.code.splitlines()):
                    if pattern.search(line):
                        block.found = number
                        block.query_one(FenceCode).refresh()
                        self._match = block, number
                        return
            elif match := pattern.search(block._content.plain):
                block.update(block._content.stylize("reverse bold", *match.span()))
                self._match = block, match.start()
                return

    def _restore(self, view: HelpView) -> None:
        if self.view is not view:
            return
        self._shown()
        if view.pan:
            self.action_pan(0)
        if view.scroll is not None:
            self.page.scroll_to(y=view.scroll, animate=False, immediate=True)
        else:
            self._reveal_selection()
        if view.picked is not None and view.picked < len(self.spots):
            self.pick(self.spots[view.picked])

    def _reveal_selection(self) -> None:
        if self.picked is not None:
            self.pick(self.picked)
            return
        if self._match is None:
            return
        block, at = self._match
        if not block.is_attached:
            return
        if isinstance(block, HelpTable):
            offset = block.row_lines.get(at, (0, 0))[0]
        elif isinstance(block, PlainFence):
            offset = block.line_offset(at)
        else:
            offset = _line_of(block._content, at, block.content_size.width)
        self.page.scroll_to(
            y=max(0, self._top(block) + offset - 1), animate=False, immediate=True
        )

    @property
    def marked(self) -> list[str]:
        """The lines of the highlighted table row."""
        for table in self.markdown.query(HelpTable).results(HelpTable):
            if table.found is not None and table.found in table.row_lines:
                first, last = table.row_lines[table.found]
                text = str(table.render()).splitlines()
                return [line.rstrip() for line in text[first:last]]
        return []

    # -- the tree ----------------------------------------------------------

    def _has_text(self) -> bool:
        page = self.document.page(self.address)
        return bool(page and page.source)

    def _topic(self) -> str:
        return self.address.partition("/")[0]

    def _fill_tree(self, scroll: int | None = None) -> None:
        """Moving the highlight leaves each topic's disclosure state intact."""
        options: list[Option] = []
        highlight = 0
        for topic in self.document.topics:
            address = topic.intro.address
            opened = address in self.expanded
            if address == self.address:
                highlight = len(options)
            mark = OPEN if opened else FOLDED
            options.append(Option(_line(mark + topic.title), id=address))
            if opened:
                for page in topic.pages[1:]:
                    if page.address == self.address:
                        highlight = len(options)
                    mark = SHOWN if page.address == self.address else "  "
                    options.append(
                        Option(_line("  " + mark + page.title), id=page.address)
                    )
        # set_options scrolls to the top. Restore the viewport before setting the
        # highlight so the list only scrolls if the new row is outside it.
        tree = self.tree
        top = tree.scroll_y if scroll is None else scroll
        tree.set_options(options)
        tree.scroll_to(y=top, animate=False, immediate=True)
        tree.highlighted = highlight

    def _expand_topic(self) -> None:
        """Show at least the first child when opening a topic at the bottom."""
        self.expanded.add(self.address)
        self._fill_tree()
        tree = self.tree
        if tree.highlighted is not None and tree.size.height >= 2:
            tree.scroll_to_region(
                Region(0, tree.highlighted, 1, 2), animate=False, immediate=True
            )
        self._shown()

    def walk(self, move: Callable[[], None]) -> None:
        # The move itself can scroll the list. Save the old view for Backspace.
        previous = self._snapshot() if self.results is None else None
        move()
        tree = self.tree
        if tree.highlighted is None:
            return
        if self.results is not None:
            self._preview(tree.highlighted)
        else:
            address = tree.get_option_at_index(tree.highlighted).id
            if address is not None and address != self.address:
                self.go(helps.Place(address), previous=previous)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Click to toggle a topic or show a page. In split view the tree keeps focus.
        """
        event.stop()
        if self.results is not None:
            self._go_to_result(event.option_index)
            return
        if event.option_id is not None and event.option_id != self.address:
            self.go(helps.Place(event.option_id))
        if self.address in self.expanded:
            self.action_topics()
        elif self.address == self._topic() or self.narrow:
            self.action_open()

    # -- search ------------------------------------------------------------

    def _fill_results(self, query: str, index: int = 0) -> None:
        if self._before_search is None:
            self._before_search = self._snapshot()
        self._query = query
        self.results = self.document.search(query)
        options: list[Option] = []
        for number, entry in enumerate(self.results):
            label = _line("  " + entry.label)
            note = entry.note or KIND_NOTES.get(entry.kind, "")
            if note:
                label.append(f"  {note}", "italic")
            options.append(Option(label, id=str(number)))
        self.tree.set_options(options)
        self.tree.highlighted = index if options else None
        if options:
            self._preview(index)
        elif self.view != self._before_search:
            self._visit(self._before_search)
        self._shown()

    def _result(self, index: int) -> HelpView:
        assert self.results and self._before_search is not None
        entry = self.results[index]
        return HelpView(
            entry.place,
            match=self._query if entry.kind == "text" else "",
            query=self._query,
            result=index,
            tree_scroll=self._before_search.tree_scroll,
            reading=entry.kind != "topic",
            full=self._before_search.full,
        )

    def _preview(self, index: int) -> None:
        if not self.narrow:
            self._visit(self._result(index))

    def on_input_changed(self, event: Input.Changed) -> None:
        event.stop()
        if event.value != self.search.value:
            return
        if event.value.strip():
            self._fill_results(event.value)
        elif self.results is not None:
            # Erasing the last character restores the tree but keeps the
            # original view for Esc, even if another query is typed.
            self._visit(self._clear_search(editing=True))

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        if event.value.strip() and self._query != event.value:
            self._fill_results(event.value)
        if self.results:
            self._go_to_result(self.tree.highlighted or 0)

    def on_key(self, event: events.Key) -> None:
        """Up and Down in the search box move through the results."""
        if self.focused is self.search and self.results and event.key in ("up", "down"):
            event.stop()
            event.prevent_default()
            if event.key == "up":
                self.tree.action_cursor_up()
            else:
                self.tree.action_cursor_down()

    def _go_to_result(self, index: int) -> None:
        if not self.results or not 0 <= index < len(self.results):
            return
        view = self._result(index)
        previous = self._clear_search()
        if (previous.place, previous.match) != (view.place, view.match):
            self.history.append(previous)
        (self.page if view.reading else self.tree).focus()
        if self.view == view and not self.narrow:
            # Keep the already rendered preview and any selection made with the mouse.
            self._point(self.view)
            if view.full:
                self.call_after_refresh(self._reveal_selection)
        else:
            self._visit(view)
        if not view.reading:
            self._expand_topic()

    def _clear_search(self, *, editing: bool = False) -> HelpView:
        assert self._before_search is not None
        previous = self._before_search
        if not editing:
            self._before_search = None
        self.results = None
        self._query = ""
        with self.search.prevent(Input.Changed):
            self.search.value = ""
        return previous

    # -- items -------------------------------------------------------------

    @property
    def spots(self) -> list[Spot]:
        """The items of the page shown, in the order they appear."""
        if self._spots is not None:
            return self._spots
        spots: list[Spot] = []
        for block in self.markdown.query(MarkdownBlock).results(MarkdownBlock):
            if isinstance(block, PlainFence):
                kind = helps.ITEM_KINDS.get(block.lexer.strip(), "")
                spots += [
                    Spot(kind, snippet.text, block, index)
                    for index, snippet in enumerate(block.snippets)
                ]
            elif isinstance(block, HelpTable):
                spots += [Spot("link", href, block, at) for at, href in block.links()]
            else:
                spots += [
                    Spot("link", href, block, (start, end))
                    for start, end, href in _links(block._content)
                ]
        if not self.fetching:
            self._spots = spots
        return spots

    def _place(self, spot: Spot) -> tuple[int, int]:
        """The lines of the page `spot` takes up, as (first, past the last)."""
        block = spot.block
        top = self._top(block)
        if isinstance(block, PlainFence):
            first, last = block.snippet_lines(spot.at)
        elif isinstance(block, HelpTable):
            first, last = block.row_lines.get(spot.at[0], (0, 1))
        else:
            first = _line_of(block._content, spot.at[0], block.content_size.width)
            last = first + 1
        return top + first, top + last

    def _top(self, block: MarkdownBlock) -> int:
        top = 0
        widget: Widget | None = block
        while widget is not None and widget is not self.page:
            top += widget.virtual_region.y
            widget = widget.parent  # type: ignore[assignment]
            if isinstance(widget, Widget) and widget is not self.page:
                top += widget.styles.border.spacing.top
        return top

    def _view(self) -> tuple[int, int]:
        """The lines of the page in view, as (first, past the last)."""
        top = round(self.page.scroll_y)
        return top, top + self.page.scrollable_content_region.height

    def _show(self, spot: Spot, picked: bool) -> None:
        """Draw `spot` picked, or not."""
        block = spot.block
        if isinstance(block, (PlainFence, HelpTable)):
            block.pick(spot.at if picked else None)
        else:
            content = block._content
            block.update(content.stylize(PICKED_LINK, *spot.at) if picked else content)

    def pick(self, spot: Spot | None) -> None:
        """Pick `spot`, or nothing, and scroll it into view."""
        if self.picked is not None and self.picked.block.is_attached:
            self._show(self.picked, False)
        self.picked = spot
        if spot is not None:
            # The search highlight gives way to the selection.
            if self._match is not None:
                block, _ = self._match
                if isinstance(block, HelpTable):
                    block.mark(None)
                elif isinstance(block, PlainFence):
                    block.found = None
                    block.query_one(FenceCode).refresh()
                else:
                    block.update(block._content)
                self._match = None
            self._show(spot, True)
            first, last = self._place(spot)
            self.page.scroll_to_region(
                Region(0, first, 1, last - first), animate=False, immediate=True
            )
        self._shown()

    def unpick(self) -> None:
        if self.picked is not None:
            self.pick(None)

    def scrolled(self) -> None:
        """Let go of the pick once it is out of view, and of the snippet that was under
        the pointer, which the text has moved from under."""
        for fence in self.markdown.query(PlainFence).results(PlainFence):
            fence.point(None)
        if self.picked is None or not self.picked.block.is_attached:
            if self.reading and not self.fetching:
                self._shown()
            return
        first, last = self._place(self.picked)
        top, bottom = self._view()
        if last <= top or first >= bottom:
            self.unpick()

    def _step(self, direction: int) -> None:
        """Pick the next item (the previous, for -1), or leave the page past the end."""
        spots = self.spots
        if self.picked in spots:
            index = spots.index(self.picked) + direction  # type: ignore[arg-type]
        elif direction > 0:
            top = self._view()[0]
            index = next(
                (at for at, spot in enumerate(spots) if self._place(spot)[0] >= top),
                len(spots),
            )
        else:
            index = -1
        if 0 <= index < len(spots):
            self.pick(spots[index])
        else:
            self.unpick()
            self.tree.focus()

    def action_act(self) -> None:
        """Enter on the page: follow the link picked, or copy the item."""
        spot = self.picked
        if spot is None:
            return
        if spot.copied:
            self.copy(spot.text)
        else:
            self._follow(spot.text)

    def action_insert(self) -> None:
        """F3 on the page: close help, to insert the item picked on the line."""
        spot = self.picked
        if spot is not None and spot.copied and self.line:
            self.dismiss(Closed(self._snapshot(), spot.text))

    def clicked(self, fence: PlainFence, index: int) -> None:
        """A click on a snippet: pick it and copy it."""
        spot = next(
            (spot for spot in self.spots if spot.block is fence and spot.at == index),
            None,
        )
        if spot is None:
            return
        self.page.focus()
        self.pick(spot)
        self.copy(spot.text)

    def copy(self, text: str) -> None:
        """Copy `text` as Ctrl-C does, and say so in the footer for a while."""
        self.app.copy_to_clipboard(text)
        if self._copied is not None:
            self._copied.stop()
        self._copied = self.set_timer(COPIED_SECONDS, self._copy_said)
        self._shown()

    def _copy_said(self) -> None:
        self._copied = None
        if self.is_attached:
            self._shown()

    # -- links -------------------------------------------------------------

    def on_markdown_link_clicked(self, event: Markdown.LinkClicked) -> None:
        event.stop()
        self._follow(event.href)

    def _follow(self, href: str) -> None:
        if self.results:
            self._go_to_result(self.tree.highlighted or 0)
        if href.startswith("#"):
            # Jump immediately, even when the heading is many screens away.
            for _, title, block_id in self.markdown.table_of_contents:
                if helps.slug(title) == href[1:]:
                    block = self.markdown.query_one(f"#{block_id}", MarkdownBlock)
                    self.history.append(self._snapshot())
                    self.unpick()
                    self.page.focus()
                    self.page.scroll_to(
                        y=self._top(block), animate=False, immediate=True
                    )
                    break
            return
        place = self.document.resolve(href)
        if place is not None:
            self.go(place)
            if self.address == self._topic():
                self._expand_topic()
                self.tree.focus()
            else:
                self.page.focus()

    # -- keys --------------------------------------------------------------

    def action_search(self) -> None:
        if self.results is None:
            self._before_search = self._snapshot()
            if self.view.query:
                with self.search.prevent(Input.Changed):
                    self.search.value = self.view.query
                self._fill_results(self.view.query, self.view.result)
        self.search.focus()

    def action_back(self) -> None:
        if self.results is not None:
            self.action_escape()
        elif self.history:
            view = self.history.pop()
            self.expanded = set(view.expanded)
            (self.page if view.reading else self.tree).focus()
            self._visit(view)

    def action_open(self) -> None:
        """Enter and Right have the same meaning throughout the tree."""
        if self.results is not None:
            self._go_to_result(self.tree.highlighted or 0)
        elif self.address != self._topic():
            self.page.focus()
        elif self.address in self.expanded:
            self.tree.action_cursor_down()
        else:
            self._expand_topic()

    def action_topics(self) -> None:
        if self.reading:
            self.tree.focus()
        elif self.focused is self.tree and self.results is None:
            topic = self._topic()
            if topic in self.expanded:
                self.expanded.remove(topic)
                if topic == self.address:
                    self._fill_tree()
                    self._shown()
                else:
                    self.go(helps.Place(topic))

    def action_switch(self, direction: int) -> None:
        if self.reading:
            self._step(direction)
        elif self.results is not None:
            if self.results:
                (self.tree if self.focused is self.search else self.search).focus()
        elif self._has_text():
            self.page.focus()
        else:
            self.action_open()

    def action_escape(self) -> None:
        if self.focused is self.search or self.results is not None:
            previous = self._before_search
            # Even an empty search blurs the reader and releases its pick.
            if self.results is not None or (previous and previous.picked is not None):
                self._visit(self._clear_search())
            (self.page if previous and previous.reading else self.tree).focus()
        else:
            self.dismiss(Closed(self._snapshot()))
