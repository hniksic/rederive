"""Laying written text out on several rows, for editing.

The writer puts an expression on one line, which is right for the worksheet, for files,
and for a short expression on the Author line. A program on one line is unreadable,
though, so text headed for the Author line or the clipboard is laid out in the shape
the worksheet displays a program in, keeping the brackets and commas that make it text
to type:

    Rev(v, w) :=
      PROG(
        w := [],
        LOOP(
          IF(v = [],
            RETURN(w)),
          w := ADJOIN(FIRST(v), w),
          v := REST(v)))

Where the worksheet draws a block (see `programs`), the text has one row for each of
the block's lines: a `PROG` or `LOOP` puts each statement on a row of its own, a level
deeper than the row its head is on, and an `IF` its clauses, its test staying on the row
of its head. The closing bracket follows the last of them. A definition of a program
starts its body on a row of its own, a level deeper. Everything else stays on its row,
however long, as the worksheet draws it, so the text is the same wherever it goes.

The text changes only in blanks, so it parses back to the same expression; a line break
is a blank to the parser. `continued` gives the indentation the Author line starts a
typed row with, by the same rule, so typing continues text the way it is laid out.
"""

from __future__ import annotations

from rederive.model.expr import Kind, Node
from rederive.syntax.programs import blocks, exits, lines

__all__ = ["INDENT", "continued", "laid_out"]

#: One level of indentation.
INDENT = "  "

#: Brackets that open and close a list.
_OPENERS = "([{"
_CLOSERS = ")]}"

#: The assignment operators a row may end with, its right side following on the next.
_ASSIGNMENTS = (":=", ":-")


def continued(text: str) -> str:
    """The indentation for a row that continues `text`.

    It is a level deeper than the row holding the innermost bracket still open, or than
    the last row if that ends with an assignment operator, and otherwise the same as the
    last row's. Brackets in strings don't count.
    """
    opened: list[int] = []
    quoted = False
    for at, character in enumerate(text):
        if character == '"':
            quoted = not quoted
        elif quoted:
            continue
        elif character in _OPENERS:
            opened.append(at)
        elif character in _CLOSERS and opened:
            opened.pop()
    if opened:
        return _indentation(text, opened[-1]) + INDENT
    last = _indentation(text, len(text))
    return last + INDENT if text.rstrip().endswith(_ASSIGNMENTS) else last


def _indentation(text: str, at: int) -> str:
    """The leading blanks of the row of `text` that position `at` is on."""
    row = text[text.rfind("\n", 0, at) + 1 :]
    return row[: len(row) - len(row.lstrip(" "))]


def laid_out(text: str, node: Node, before: str = "", root: Node | None = None) -> str:
    """`node`'s span of `text`, laid out on rows.

    `node` must be a tree of `text`, its spans indexing it, as the writer returns, or a
    part of `root` if that is given, which is. A part is laid out in the shape it has
    where `root` draws it, so a statement of a program keeps its block.

    `before` is what precedes the result on the row it starts on, and on the rows above
    it: rows are indented from the row it ends with.
    """
    shown = node if root is None else root
    drawn = [block for block in blocks(shown) if not exits(block)]
    layout = _Layout(text, before, drawn)
    layout.node(node)
    return layout.out[len(before) :]


class _Layout:
    def __init__(self, text: str, before: str, blocks: list[Node]) -> None:
        self.text = text
        self.out = before
        #: The nodes laid out as blocks, by identity, since equal nodes may differ in
        #: where they stand.
        self.blocks = {id(block) for block in blocks}

    def node(self, node: Node) -> None:
        """Append `node`'s text, laid out, to `out`."""
        flat = self.text[node.start : node.end]
        if id(node) in self.blocks:
            self._block(node, flat)
        elif not self._holds_block(node):
            self.out += flat
        elif (
            node.kind in (Kind.FUNDEF, Kind.ASSIGN)
            and len(node.children) > 1
            and self._ordered(node)
        ):
            self._assignment(node)
        else:
            self._within(node, flat)

    def _block(self, node: Node, flat: str) -> None:
        """Append a block with each of its lines on a row a level deeper than its
        head's, and what comes before them, an `IF`'s test, on the head's row."""
        items = self._items(node)
        if items is None:
            self._within(node, flat)
            return
        kept = len(items) - len(lines(node))
        deeper = _indentation(self.out, len(self.out)) + INDENT
        for at, item in enumerate(items):
            between = self.text[items[at - 1].end if at else node.start : item.start]
            if at < kept:
                self.out += between
            else:
                self.out += between.rstrip() + "\n" + deeper
            self.node(item)
        self.out += self.text[items[-1].end : node.end].lstrip()

    def _assignment(self, node: Node) -> None:
        """Append a definition or assignment, its right side a row deeper if laid out."""
        *left, right = node.children
        self._within(node, None, until=right)
        operator = self.text[left[-1].end : right.start]
        if self._holds_block(right):
            self.out += operator.rstrip()
            self.out += "\n" + _indentation(self.out, len(self.out)) + INDENT
        else:
            self.out += operator
        self.node(right)
        self.out += self.text[right.end : node.end]

    def _within(self, node: Node, flat: str | None, until: Node | None = None) -> None:
        """Append a node that is neither a block nor laid out as an assignment, laying
        out what is inside it; with `until`, only the part before that child.

        The text between its children is kept as it is. Children that don't follow one
        another in the text can't be laid out separately, so the node stays as written.
        """
        if not node.children or not self._ordered(node):
            assert flat is not None
            self.out += flat
            return
        at = node.start
        for child in node.children:
            if child is until:
                return
            self.out += self.text[at : child.start]
            self.node(child)
            at = child.end
        self.out += self.text[at : node.end]

    def _ordered(self, node: Node) -> bool:
        """Whether `node`'s children follow one another in the text."""
        children = node.children
        return all(left.end <= right.start for left, right in zip(children, children[1:]))

    def _items(self, node: Node) -> tuple[Node, ...] | None:
        """The items of a bracketed, comma-separated call, or None if it isn't written
        as one."""
        children = node.children[1:]
        if not children:
            return None
        opening = self.text[node.start : children[0].start].rstrip()
        closing = self.text[children[-1].end : node.end].strip()
        if not opening or opening[-1] not in _OPENERS:
            return None
        if not closing or closing[0] not in _CLOSERS:
            return None
        for left, right in zip(children, children[1:]):
            if self.text[left.end : right.start].strip() != ",":
                return None
        return children

    def _holds_block(self, node: Node) -> bool:
        """Whether `node` is or holds a block, whose lines go on rows."""
        return id(node) in self.blocks or any(
            self._holds_block(child) for child in node.children
        )
