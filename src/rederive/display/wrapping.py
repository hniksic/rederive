"""Breaking an expression across lines, for a page, which can't scroll.

The screen never wraps an expression (see the package's docstring), but a printed page
has a fixed width. An expression too wide for it is broken as Derive 6 breaks one: after
an operator of a run drawn along one baseline, such as the terms of a sum, the sides of
an equation, the operands of a disjunction or the arguments of a call. The operator ends
its line and the rest continues on the next, indented as described below. What is
built up in two dimensions, a fraction, a raised exponent, a matrix or an integral, is
never broken, since its pieces only make sense together.

The breaks are found in the boxes the layout builds rather than in the tree, because
the boxes say what is drawn side by side: a box with no text of its own whose parts sit
next to each other on its baseline is a run, and can be broken between its parts. A run
between built-up delimiters, whose rails (the columns of the delimiter's pieces) are as
tall as all of it, can be broken too: each line gets the pieces it holds, drawn as tall
as its own part of the run, the opening one on the line where the run starts and the
closing one on the line where it ends. A raised exponent goes with the closing
delimiter of its base, so that a power of a long base breaks too. Any other run with a
rail among its parts, such as an integral, is a whole and is not broken.

Each line is filled as far as it goes, but a break in a run nested in another, such as
a product among the terms of a sum, or the arguments of a call, gives way to a break
in the run around it, as long as that leaves the line at least half full: a sum of
products breaks between its terms rather than inside one, and `x = 2·SIN(a + b) + c`
breaks before `c` rather than inside the call. A break after the comma between two
arguments, or two elements, is taken however short it leaves the line if the next one
can't fit on a line of its own anyway: it is broken either way, and starts a line of
its own at its indent rather than ending this one.

A continued line is indented by `CONTINUED` columns, and by `NESTED` more for each
group it starts inside: the parentheses of a call or of a fenced operand, the brackets
of a vector, the bars of an absolute value. The lines of an argument line up, and those
of a group inside it further in, so the nesting shows at the left edge, as it does in
code. The indent stops at a third of the width, to leave deep nesting room.

A built-up form too wide for a line is drawn linearly instead: a fraction as `(a + b)/c`,
a matrix as `[[1, 2], [3, 4]]`, a raised exponent as `x^(a + b)`, an integral as
`∫(u, x)`, which then break like any other run. The outermost goes first, so the forms
inside it stay built up where they fit.

What is still wider than a line has no place to break, such as a long number, name or
string. It is broken at the column where the line ends, and the line ends in `TILDE`
to show that what it holds goes on. A part of several rows that can't be broken
otherwise is broken the same way, column by column, with the mark on its baseline. A
line is never wider than asked for, as long as it has room for one column and the mark.

A definition drawn as a program is broken line by line: each line of the program that
is too wide is broken as an expression is, its continued lines indented from where it
starts.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace

from rederive.display import forms, glyphs
from rederive.display.boxes import Box, Placed, draw, rail, row, text
from rederive.display.layout import build
from rederive.display.options import DisplayOptions
from rederive.model.expr import Kind, Node
from rederive.syntax.programs import defines_program

#: Columns a continued line is indented by, past where the expression starts, and by
#: how many more for each group open where it starts.
CONTINUED = 2
NESTED = 2

#: What ends a line broken inside a part with no place to break.
TILDE = "~"

#: The marks a break may follow: the operators of runs, and the separators of lists.
_OPERATORS = frozenset("+-±·*=≠<>≤≥,;∧∨⊻→↔∙•×∪∩⊆\\")

#: The delimiters, each with the height above which it is built up. Brackets and braces
#: are built up as soon as what they hold is taller than a row, as a vector's are.
_FENCES = {
    glyphs.PARENS: 2,
    glyphs.BRACKETS: 1,
    glyphs.BRACES: 1,
    glyphs.RAILS: 0,
}

#: What starts a delimited run, which nests the run inside it although it has no node
#: of its own.
_OPENING = frozenset(fence.short[0] for fence in _FENCES)

#: The delimiter a built-up rail belongs to, by its top piece, and whether it opens.
_RAILED = {fence.left[0]: (fence, True) for fence in _FENCES} | {
    fence.right[0]: (fence, False) for fence in _FENCES if fence is not glyphs.RAILS
}


@dataclass(frozen=True)
class Line:
    """One line of a wrapped expression: its rows, the baseline row among them, and the
    columns it is indented by."""

    rows: tuple[str, ...]
    baseline: int
    indent: int

    @property
    def width(self) -> int:
        """The columns the line reaches, its indent included."""
        return self.indent + max((len(each) for each in self.rows), default=0)

    @property
    def height(self) -> int:
        return len(self.rows)


@dataclass(frozen=True)
class _Atom:
    """A part that is not broken further: its box, how many runs it is nested in, how
    many delimited groups it is inside, and whether a line may end after it. A built-up
    delimiter is an atom too, with its `fence`, which `opens` the run or closes it; the
    line draws its rail, and the `script` raised after a closing one. A column of a part
    broken where it has no place to break is `cut` from the columns after it, and a
    line that ends after it ends in `TILDE`."""

    box: Box
    depth: int
    groups: int
    breaks: bool
    fence: glyphs.Fence | None = None
    opens: bool = False
    script: Box | None = None
    cut: bool = False


def wrap(node: Node, options: DisplayOptions, width: int) -> tuple[Line, ...]:
    """`node` drawn in lines of `width` columns."""
    flat: frozenset[int] = frozenset()
    while True:
        box = build(node, options, flat)
        if box.width <= width:
            return (_line(box, 0),)
        if defines_program(node):
            return _program(box, width)
        atoms: list[_Atom] = []
        _collect(box, 0, 0, atoms)
        wide = next(
            (
                found
                for atom in atoms
                for room in [width - _indent(atom.groups, width)]
                if atom.box.width > room
                for found in [_built_up_within(atom.box, room, flat)]
                if found is not None
            ),
            None,
        )
        if wide is None:
            break
        flat |= {id(wide)}
    return _broken(_divided(atoms, width), width)


def _program(box: Box, width: int) -> tuple[Line, ...]:
    """A definition drawn as a program, as `box` draws it, each of its lines broken as
    an expression is, its continued lines indented from where it starts."""
    lines: list[Line] = []
    for indent, statement in _statements(box, 0):
        room = width - indent
        if statement.width <= room:
            lines.append(_line(statement, indent))
            continue
        atoms: list[_Atom] = []
        _collect(statement, 0, 0, atoms)
        for line in _broken(_divided(atoms, room), room):
            lines.append(replace(line, indent=indent + line.indent))
    return tuple(lines)


def _statements(box: Box, indent: int) -> list[tuple[int, Box]]:
    """The lines of a program `box` drawn `indent` columns in, each with its indent.
    Every line of a program is one row (see `layout.Engine.program`)."""
    if box.height == 1:
        return [(indent, box)]
    return [
        found
        for placed in box.parts
        for found in _statements(placed.box, indent + placed.dx)
    ]


def _broken(atoms: list[_Atom], width: int) -> tuple[Line, ...]:
    lines: list[Line] = []
    start = 0
    while start < len(atoms):
        indent = _indent(atoms[start].groups, width) if lines else 0
        end = _end(atoms, start, max(1, width - indent), width)
        held = atoms[start:end]
        if held[-1].cut:
            held.append(_Atom(text(TILDE), held[-1].depth, held[-1].groups, False))
        lines.append(_line(_assembled(held), indent))
        start = end
    return tuple(lines)


def _indent(groups: int, width: int) -> int:
    """How far a continued line is indented, starting inside `groups` groups: `NESTED`
    columns a group, but never past a third of the width, so that deep nesting leaves
    the line room."""
    return min(CONTINUED + NESTED * groups, max(CONTINUED, width // 3))


def _divided(atoms: list[_Atom], width: int) -> list[_Atom]:
    """`atoms`, with each too wide for a line of its own broken into its columns.

    The columns are a run nested in the part, so that a break around the part goes
    first where it leaves the line at least half full (see `_end`).
    """
    divided = []
    for atom in atoms:
        if atom.box.width <= width - _indent(atom.groups, width):
            divided.append(atom)
            continue
        rows = draw(atom.box)
        box = atom.box
        for column in range(box.width):
            cells = tuple(
                Placed(text(each[column]), 0, index - box.above)
                for index, each in enumerate(rows)
            )
            piece = Box(1, box.above, box.below, None, "", cells)
            last = column == box.width - 1
            breaks = atom.breaks if last else True
            divided.append(
                _Atom(piece, atom.depth + 1, atom.groups, breaks, cut=not last)
            )
    return divided


def _assembled(atoms: list[_Atom]) -> Box:
    """One line of `atoms`, its delimiters drawn as tall as what each holds on it.

    A run opened on an earlier line holds everything on this one up to where it
    closes, and one that goes on to the next holds everything after it opens.
    """
    frames: list[tuple[glyphs.Fence | None, list[Box]]] = [(None, [])]
    for atom in atoms:
        if atom.fence is None:
            frames[-1][1].append(atom.box)
        elif atom.opens:
            frames.append((atom.fence, []))
        elif len(frames) > 1:
            _, held = frames.pop()
            closed = _delimited(held, atom.fence, True, True, atom.script)
            frames[-1][1].append(closed)
        else:
            closed = _delimited(frames[0][1], atom.fence, False, True, atom.script)
            frames[0] = (None, [closed])
    while len(frames) > 1:
        fence, held = frames.pop()
        assert fence is not None
        frames[-1][1].append(_delimited(held, fence, True, False))
    return row(frames[0][1])


def _delimited(
    held: list[Box],
    fence: glyphs.Fence,
    left: bool,
    right: bool,
    script: Box | None = None,
) -> Box:
    """`held` side by side, between the sides of `fence` that the line has, with
    `script` raised after the closing one."""
    inner = row(held)
    if inner.height <= _FENCES[fence]:
        sides = (text(fence.short[0]), text(fence.short[1]))
    else:
        point = fence.point or (None, None)
        sides = (
            rail(fence.left, inner.above, inner.below, None, point[0]),
            rail(fence.right, inner.above, inner.below, None, point[1]),
        )
    closing = sides[1] if script is None else _raised(sides[1], script)
    return row([*([sides[0]] if left else []), inner, *([closing] if right else [])])


def _raised(base: Box, script: Box) -> Box:
    """`script` raised after `base`, as `Engine.raised` raises an exponent."""
    return Box(
        base.width + script.width,
        max(base.above, script.height),
        base.below,
        None,
        "",
        (Placed(base, 0, 0), Placed(script, base.width, -1 - script.below)),
    )


def _line(box: Box, indent: int) -> Line:
    rows = tuple(each.rstrip() for each in draw(box))
    return Line(rows, box.above, indent)


def _collect(box: Box, depth: int, groups: int, atoms: list[_Atom]) -> None:
    """Append the parts of `box` that are not broken further to `atoms`.

    `depth` counts the runs `box` is nested in, and `groups` those of them that are
    delimited. An opening delimiter is outside its group, and what follows it,
    the closing delimiter included, is inside.
    """
    script = None
    if _is_power(box) and _fence(box.parts[0].box) is not None:
        box, script = box.parts[0].box, box.parts[1].box
    fence = _fence(box)
    if fence is not None:
        opening, inner, closing = (placed.box for placed in box.parts)
        if script is not None:
            closing = _raised(closing, script)
        atoms.append(_Atom(opening, depth + 1, groups, False, fence, True))
        _collect(inner, depth + 1, groups + 1, atoms)
        atoms.append(_Atom(closing, depth + 1, groups + 1, False, fence, False, script))
        return
    if not _is_run(box):
        breaks = box.node is None and _breaks_after(box.text)
        atoms.append(_Atom(box, depth, groups, breaks))
        return
    first = box.parts[0].box
    opens = first.node is None and _leading(first) in _OPENING
    inner = depth + (box.node is not None or opens)
    for index, placed in enumerate(box.parts):
        _collect(placed.box, inner, groups + (opens and index > 0), atoms)


def _is_power(box: Box) -> bool:
    """Whether `box` is a power drawn with its exponent raised."""
    node = box.node
    return (
        node is not None
        and node.kind is Kind.BINOP
        and node.value == "^"
        and len(box.parts) == 2
        and box.parts[1].dy < 0
    )


def _fence(box: Box) -> glyphs.Fence | None:
    """The delimiter `box` is a run between, built up, or None if it isn't one."""
    if not _side_by_side(box) or len(box.parts) != 3:
        return None
    sides = []
    for placed in (box.parts[0], box.parts[2]):
        side = placed.box
        if side.node is not None or side.text or _side_by_side(side) or not side.parts:
            return None
        sides.append(_RAILED.get(side.parts[0].box.text))
    if sides[0] is None or sides[1] is None or sides[0][0] is not sides[1][0]:
        return None
    if not sides[0][1] or (sides[1][1] and sides[1][0] is not glyphs.RAILS):
        return None
    return sides[0][0]


def _side_by_side(box: Box) -> bool:
    """Whether `box` is only its parts, next to each other on its baseline."""
    if box.text or not box.parts:
        return False
    column = 0
    for placed in box.parts:
        if placed.dy or placed.dx != column:
            return False
        column += placed.box.width
    return column == box.width


def _is_run(box: Box) -> bool:
    """Whether `box` may be broken between its parts: side by side, and with no rail
    among them, which only a delimited whole has."""
    return _side_by_side(box) and not any(
        placed.box.node is None
        and not placed.box.text
        and not _side_by_side(placed.box)
        for placed in box.parts
    )


def _built_up_within(box: Box, room: int, flat: frozenset[int]) -> Node | None:
    """The outermost built-up form in `box` wider than `room`, which isn't drawn
    linearly yet, or None if there is none."""
    waiting = deque([box])
    while waiting:
        each = waiting.popleft()
        node = each.node
        if (
            node is not None
            and each.width > room
            and id(node) not in flat
            and _linear_form(node)
            and not _is_run(each)
        ):
            return node
        waiting.extend(placed.box for placed in each.parts)
    return None


def _linear_form(node: Node) -> bool:
    """Whether `node` is a form that the layout can draw linearly instead of built
    up: a division, a matrix, a raised or lowered script, or a special form other
    than `√`, which is a run already."""
    match node.kind:
        case Kind.BINOP:
            return node.value in ("/", "^")
        case Kind.VECTOR:
            return forms.is_matrix(node)
        case Kind.SUB | Kind.FUNCPOW:
            return True
        case Kind.CALL | Kind.APPLY:
            name, _ = forms.application(node)
            return forms.special(node) is not None and name.value != "SQRT"
    return False


def _leading(box: Box) -> str:
    """The text `box` starts with, as far as one row of it shows."""
    if box.text:
        return box.text
    if _side_by_side(box):
        return _leading(box.parts[0].box)
    return ""


def _breaks_after(text: str) -> bool:
    """Whether a line may end after `text`: an operator or a separator, spaced or not,
    or the blank of implicit multiplication."""
    mark = text.rstrip()
    if not mark:
        return bool(text)
    if mark.endswith(":=") or mark[-1] in _OPERATORS:
        return True
    # A word operator, such as ` ROW `, rather than a name and its blank, `DET `.
    return text.startswith(" ") and text.endswith(" ")


def _end(atoms: list[_Atom], start: int, room: int, width: int) -> int:
    """Where the line starting at `atoms[start]` ends, as an index into `atoms`, the
    line having `room` columns and each continued line `width` less its indent."""
    used = 0
    fits: list[tuple[int, int, int]] = []
    for index in range(start, len(atoms)):
        atom = atoms[index]
        used += atom.box.width
        if index == len(atoms) - 1:
            if used <= room:
                return len(atoms)
            break
        # A line of nothing but an operator, such as a sign, says nothing.
        if not atom.breaks or index == start:
            continue
        drawn = used - (len(atom.box.text) - len(atom.box.text.rstrip())) + atom.cut
        if drawn > room:
            if not fits:
                # Nothing fits: the line holds as little as it can and comes out wide.
                return index + 1
            break
        fits.append((index + 1, atom.depth, drawn))
    if not fits:
        return len(atoms)
    for depth in sorted({depth for _, depth, _ in fits}):
        end, _, drawn = max(fit for fit in fits if fit[1] == depth)
        if 2 * drawn >= room:
            return end
        alone = width - _indent(atoms[end].groups, width)
        if _separates(atoms[end - 1]) and _following(atoms, end, depth) > alone:
            return end
    return fits[-1][0]


def _separates(atom: _Atom) -> bool:
    """Whether `atom` separates the elements of a list: arguments, elements of a
    vector, rows of a matrix written on one line."""
    return atom.box.text.rstrip() in (",", ";")


def _following(atoms: list[_Atom], start: int, depth: int) -> int:
    """The width of the part of a run from `atoms[start]` to its next break at `depth`
    or shallower, or to the end."""
    used = 0
    for atom in atoms[start:]:
        used += atom.box.width
        if atom.breaks and atom.depth <= depth:
            break
    return used
