"""Layout: turning a `Node` into a `Box`.

A single functional pass, driven by the script level.

The script level is the nesting depth inside superscripts and subscripts. Fractions and
matrices are built up at level 0 and linear below it, and `^` stops raising at level 2,
so an exponent tower flattens to `y^z^w` instead of climbing off the top of the pane.

Nothing limits the height: the pane scrolls over a tall expression, and a page continues
it on the next. Each node's box is memoized, so a part laid out to decide how to draw
what holds it, as a call's argument is to decide whether the call keeps its
parentheses, isn't laid out twice.

Each box lists its selectable operands, following Derive's rule that you select what you
see: a chain of sums offers its terms rather than nested pairs, a call offers its
arguments but not its name, and special forms choose their own.
"""

from __future__ import annotations

from rederive.display import forms, glyphs
from rederive.display.boxes import (
    Box,
    Layout,
    Placed,
    centered,
    fenced,
    paint,
    row,
    text,
)
from rederive.display.options import DisplayOptions
from rederive.model.expr import FOLDING_LEFT, VARIADIC, Kind, Node, is_chain, logical_run
from rederive.syntax.programs import block_name, defines_program, exits

#: The symbols of the logical operators, by node kind.
_LOGICAL = {
    kind: glyphs.LOGICAL[kind.name]
    for kind in (Kind.NOT, Kind.AND, Kind.OR, Kind.XOR, Kind.IMP, Kind.IFF)
}

#: Beyond this level a script is written flat, `^` as `a^b` and `SUB` as `a↓b`.
LINEAR_SCRIPTS = 2

#: The tallest box whose parentheses are still single characters, `fenced`'s default.
_SHORT_FENCE = 2

#: `after` for an operand with nothing drawn to its right. Lower than every precedence on
#: the ladder.
ALONE = -1

#: Default options, shared so the common call doesn't construct new ones.
_DEFAULTS = DisplayOptions()


def render(node: Node, options: DisplayOptions = _DEFAULTS) -> Layout:
    """Typeset `node`. The width is unlimited; the pane clips it."""
    return paint(build(node, options))


def build(
    node: Node, options: DisplayOptions = _DEFAULTS, flat: frozenset[int] = frozenset()
) -> Box:
    """`node` as a box, ready to paint, with the built-up forms in `flat` drawn
    linearly (see `Engine`).

    A function defined by a program is drawn as an indented block (see
    `Engine.program`).
    """
    if defines_program(node):
        return Engine(options, linear=True).program(node)
    return Engine(options, flat=flat).box(node, 0)


class Engine:
    """Layout state for one render.

    Passed to the functions in `forms.py`, so they don't need to import this module.

    A `linear` engine writes everything on one row, as Derive writes the lines of a
    program: at the level where scripts go flat, which also makes fractions linear,
    with a matrix as `[1, 2; 3, 4]`, a string in quotes, and every special form but
    `√` written as the call it is, such as `ABS(x)` and `∑(k, k, 1, n)`.

    `flat` holds the identities of the built-up forms drawn linearly wherever they are,
    as a page draws one too wide for it (see `wrapping`): divisions, matrices, raised
    and lowered scripts, and special forms, which are then written as the calls they
    are.
    """

    def __init__(
        self,
        options: DisplayOptions,
        linear: bool = False,
        flat: frozenset[int] = frozenset(),
    ) -> None:
        self.options = options
        self.linear = linear
        self.flat = flat
        self._boxes: dict[tuple[int, int], Box] = {}

    # -- what the forms use -------------------------------------------------

    def box(self, node: Node, level: int) -> Box:
        """`node` as a box, memoized."""
        if self.linear:
            level = max(level, LINEAR_SCRIPTS)
        key = (id(node), level)
        box = self._boxes.get(key)
        if box is None:
            box = self._build(node, level)
            self._boxes[key] = box
        return box

    def operand(self, node: Node, level: int, required: int, after: int = ALONE) -> Box:
        """`node` in a position that needs at least `required` precedence.

        `after` is the precedence of the operator drawn to the right of the operand, or
        `ALONE` if there is none. It matters for forms ending in a body, which a single
        precedence can't describe: `Σ k` is fenced before `+ 1` but not after `2·`.
        Commas, closing brackets and an integral's `dx` are terminators, so an operand
        before them is `ALONE`.
        """
        box = self.box(node, level)
        if forms.needs_fences(node, required, after):
            return self.fence(box)
        return box

    def fence(self, box: Box) -> Box:
        return fenced(box, glyphs.PARENS)

    def bar(self, width: int) -> str:
        """A fraction bar. Compressed format ends it in a half-width cell."""
        if self.options.compressed:
            return glyphs.BAR * (width - 1) + glyphs.HALF_BAR
        return glyphs.BAR * width

    def raised(
        self,
        base: Box,
        script: Box,
        node: Node | None = None,
        operands: tuple[Box, ...] = (),
    ) -> Box:
        """`script` immediately right of `base`, raised one row above its baseline.

        The script's columns stay blank on the baseline row, so `x^2 + 2x` renders as
        `x  + 2·x` with two spaces.
        """
        return Box(
            base.width + script.width,
            max(base.above, script.height),
            base.below,
            node,
            "",
            (Placed(base, 0, 0), Placed(script, base.width, -1 - script.below)),
            operands,
        )

    def built_up(self, node: Node, level: int) -> bool:
        """Whether a division or matrix is drawn built-up here."""
        return level == 0 and id(node) not in self.flat

    # -- program blocks -----------------------------------------------------

    def program(self, node: Node) -> Box:
        """A definition whose body is a program, as Derive draws one: the head on a
        line of its own and the body indented under it as a block.

        Only a definition's body is drawn this way, and the statements of a block; a
        `PROG`, `LOOP` or `IF` anywhere else, the top level included, is drawn as the
        call it is. The engine is a `linear` one, so every line is one row.
        """
        head = self._head(node)
        body = self.block(node.children[1])
        assert body is not None, "only a definition of a program is drawn as one"
        lines = [(0, row([head, text(" :=")])), (2, body)]
        return _stacked(lines, node, (head, body))

    def block(self, node: Node) -> Box | None:
        """`node` drawn as an indented block of lines, or None if it isn't one.

        One statement to a line: `PROG` as a line `Prog` with its statements indented
        under it, `LOOP` likewise as `Loop`, and an `IF` as a line `If test` with its
        clauses indented under the test (`IF(test, exit)` stays on its line, `If test
        exit`).
        """
        keyword = _block_keyword(node)
        if keyword is None:
            return None
        arguments = node.children[1:]
        if keyword == "If":
            return self._if_block(node, arguments)
        statements = [self.statement(argument) for argument in arguments]
        lines = [(0, text(keyword)), *((2, line) for line in statements)]
        return _stacked(lines, node, tuple(statements))

    def statement(self, node: Node) -> Box:
        """`node` as a line of a block: a block itself, `RETURN u`, or as drawn
        anywhere."""
        block = self.block(node)
        if block is not None:
            return block
        if node.kind is Kind.CALL and len(node.children) == 2:
            name, operand = node.children
            if name.value == "RETURN":
                inner = self.box(operand, 0)
                return row([text("RETURN "), inner], node, (inner,))
        return self.box(node, 0)

    def _if_block(self, node: Node, arguments: tuple[Node, ...]) -> Box:
        test_node, *clauses = arguments
        test = self.box(test_node, 0)
        if exits(node):
            leave = self.box(clauses[0], 0)
            return row([text("If "), test, text(" "), leave], node, (test, leave))
        lines = [self.statement(clause) for clause in clauses]
        header = row([text("If "), test])
        return _stacked(
            [(0, header), *((3, line) for line in lines)], node, (test, *lines)
        )

    def _head(self, node: Node) -> Box:
        """The head `F(x, y)` of a definition, selectable as one operand, name
        included, offering the parameters inside it."""
        parameters = node.children[0]
        listed = self._joined(parameters.children, 0)
        if parameters.value == VARIADIC:
            return row([text(f"{node.value} "), listed], parameters, (listed,))
        listed = fenced(listed, glyphs.PARENS)
        return row([text(str(node.value)), listed], parameters, (listed,))

    # -- dispatch -----------------------------------------------------------

    def _build(self, node: Node, level: int) -> Box:
        match node.kind:
            case Kind.NUMBER:
                options = self.options
                shown = glyphs.numeral(
                    glyphs.drawn_value(str(node.value), node.surface, options.computed),
                    options.output_base,
                    options.notation_digits,
                )
                return text(shown, node)
            case Kind.NAME:
                return text(glyphs.name(str(node.value)), node)
            case Kind.STRING:
                # Without quotes, as Derive shows a string, except on a program's
                # lines; `Layout.strings` tells it from a name.
                if self.linear:
                    return text(f'"{node.value}"', node)
                return text(str(node.value), node)
            case Kind.UNKNOWN:
                return text("?", node)
            case Kind.SUM | Kind.PRODUCT:
                return self._run(node, level)
            case Kind.BINOP:
                return self._binop(node, level)
            case Kind.UNOP:
                return self._sign(node, level)
            case Kind.POSTOP:
                inner = self.operand(
                    node.children[0], level, forms.POSTFIX, forms.POSTFIX
                )
                operator = str(node.value)
                if operator == "DEG":
                    operator = glyphs.DEGREE
                return row([inner, text(operator)], node, (inner,))
            case Kind.SUB:
                return self._subscript(node, level)
            case Kind.ABS:
                return forms.absolute_value(self, node, node.children, level)
            case Kind.CALL | Kind.APPLY:
                return self._application(node, node, level)
            case Kind.FUNCPOW:
                # The application and the exponent are two operands, as in Derive, which
                # represents this as a power of an application. Here it's a single node,
                # so both regions refer to it.
                inner = self._application(node, node, level)
                if id(node) in self.flat:
                    exponent = self.operand(node.children[1], level + 1, forms.POW)
                    return row([inner, text("^"), exponent], node, (inner, exponent))
                exponent = self.box(node.children[1], level + 1)
                return self.raised(inner, exponent, node, (inner, exponent))
            case Kind.VECTOR:
                return self._vector(node, level)
            case Kind.SET:
                return fenced(
                    self._joined(node.children, level),
                    glyphs.BRACES,
                    threshold=1,
                    node=node,
                )
            case Kind.ELLIPSIS:
                return text(str(node.value), node)
            case Kind.SETOP:
                return self._set_operation(node, level)
            case Kind.REL:
                return self._relation(node, level)
            case Kind.NOT:
                inner = self.operand(node.children[0], level, forms.NOT)
                sign = _LOGICAL[Kind.NOT]
                if not self.options.compressed:
                    sign += " "
                return row([text(sign), inner], node, (inner,))
            case Kind.AND | Kind.OR | Kind.XOR | Kind.IMP | Kind.IFF:
                return self._logical(node, level)
            case Kind.INFIX:
                return self._infix(node, level)
            case Kind.ASSIGN:
                return self._assignment(node, level)
            case Kind.FUNDEF:
                return self._definition(node, level)
            case Kind.PARAMS:
                # Definitions draw their own parameter list, so this only handles a
                # standalone `PARAMS`, keeping the dispatch total over all kinds.
                return self._joined(node.children, level, node)
            case Kind.DOMAIN:
                return self._domain(node, level)
            case Kind.INTERVAL:
                return self._interval(node, level)
            case Kind.SHOWVALUE:
                inner = self.operand(
                    node.children[0], level, forms.ASSIGNMENT, forms.RELATION
                )
                return row([inner, text(self._spaced("=").rstrip())], node, (inner,))
            case Kind.QUOTE:
                inner = self.operand(node.children[0], level, forms.ATOM)
                return row([text("'"), inner], node, (inner,))
        raise AssertionError(f"unrenderable node kind: {node.kind}")

    # -- spacing ------------------------------------------------------------

    def _spaced(self, symbol: str) -> str:
        """A symbol operator, spaced unless the format is Compressed."""
        return symbol if self.options.compressed else f" {symbol} "

    # -- operators ----------------------------------------------------------

    def _binop(self, node: Node, level: int) -> Box:
        """`/`, `^` and the dot product, the only true binary operators."""
        operator = str(node.value)
        if operator == "/":
            return self._division(node, level)
        if operator == "^":
            return self._power(node, level)
        left, right = node.children
        first = self.operand(left, level, forms.MUL, forms.MUL)
        second = self.operand(right, level, forms.MUL)
        return row([first, text(glyphs.DOT_PRODUCT), second], node, (first, second))

    def _run(self, node: Node, level: int) -> Box:
        """A sum or product, drawn as a flat run of terms.

        Each gap has its own operator, so `a + b - c` offers three operands rather than
        `a + b` and `c`.
        """
        own = forms.precedence(node)
        gaps = [self._gap(node, index) for index in range(len(node.children) - 1)]
        operands = []
        parts: list[Box] = []
        for index, child in enumerate(node.children):
            if index:
                parts.append(text(gaps[index - 1]))
            after = own if index < len(gaps) else ALONE
            box = self.operand(child, level, own, after)
            if forms.fenced_in_run(node, child):
                box = self.fence(box)
            operands.append(box)
            parts.append(box)
        return row(parts, node, tuple(operands))

    def _gap(self, node: Node, index: int) -> str:
        """How the operator before term `index + 1` is drawn.

        All gaps in a product look the same, juxtaposition included: Derive writes `a b`
        as `a·b`.
        """
        if node.kind is Kind.PRODUCT:
            return glyphs.TIMES[self.options.times]
        return self._spaced(str(node.value)[index])

    def _sign(self, node: Node, level: int, detached: bool = False) -> Box:
        """`-u`, `+u` or `±u`.

        The sign touches a single-token operand and is separated by a space from anything
        else: `-x` and `3 - -2`, but `- SIN(x)`, `- √x`, `- [1, 2]` and `- a/b`.
        """
        operand = self.operand(node.children[0], level, forms.MUL)
        sign = glyphs.operator(str(node.value))
        if detached or not node.children[0].is_atom:
            sign += " "
        return row([text(sign), operand], node, (operand,))

    def _division(self, node: Node, level: int) -> Box:
        numerator, denominator = node.children
        if self.built_up(node, level):
            # The bar groups the operands, so they never need fences.
            top = self.box(numerator, level)
            bottom = self.box(denominator, level)
            width = max(top.width, bottom.width) + 2
            return Box(
                width,
                top.height,
                bottom.height,
                node,
                "",
                (
                    Placed(text(self.bar(width)), 0, 0),
                    Placed(top, centered(width, top.width), -1 - top.below),
                    Placed(bottom, centered(width, bottom.width), 1 + bottom.above),
                ),
                (top, bottom),
            )
        left = self._quotient_operand(numerator, level, forms.MUL, forms.MUL)
        right = self._quotient_operand(denominator, level, forms.NEG, ALONE)
        return row([left, text("/"), right], node, (left, right))

    def _quotient_operand(
        self, node: Node, level: int, required: int, after: int
    ) -> Box:
        """An operand of a linear `/`. A built-up fraction needs no fences here."""
        if _is_quotient(node) and self.built_up(node, level):
            return self.box(node, level)
        return self.operand(node, level, required, after)

    def _power(self, node: Node, level: int) -> Box:
        base, exponent = node.children
        under = self.operand(base, level, forms.POSTFIX, forms.POW)
        if level >= LINEAR_SCRIPTS or id(node) in self.flat:
            # A negative exponent is fenced, `ê^(-x)`, as Derive writes it.
            script = self.operand(exponent, level + 1, forms.POW)
            return row([under, text("^"), script], node, (under, script))
        # A raised exponent never needs fences.
        script = self.box(exponent, level + 1)
        return self.raised(under, script, node, (under, script))

    def _subscript(self, node: Node, level: int) -> Box:
        base, script = node.children
        if level >= LINEAR_SCRIPTS or id(node) in self.flat:
            # Flat `a↓b`: the arrow replaces lowering, just as `a^b` replaces raising.
            flat = self.operand(base, level, forms.POSTFIX, forms.POSTFIX)
            deeper = self.operand(script, level, forms.SCRIPT)
            if script.kind is Kind.SUB:
                # `a↓b↓c` reads as the chain `a SUB b SUB c`.
                deeper = self.fence(deeper)
            return row(
                [flat, text(glyphs.LOWERED), deeper], node, (flat, deeper)
            )
        # A lowered script is written flat, whatever it holds: `x SUB (y^z)` lowers
        # `y^z`, and `x SUB (y SUB z)` lowers `y↓z`.
        lowered = self.box(script, LINEAR_SCRIPTS)
        under = self.operand(base, level, forms.POSTFIX, forms.POSTFIX)
        if self._bare_call(base, level):
            # Without its parentheses the call would seem to subscript its argument.
            under = self.fence(under)
        parts = [Placed(under, 0, 0)]
        dx = under.width
        if base.kind is Kind.SUB:
            # Nested subscripts merge: `v SUB 1 SUB 2` draws `v` with subscript `1,2`,
            # on the row the first subscript already occupies.
            dy = under.below + lowered.above
            parts.append(Placed(text(","), dx, dy))
            dx += 1
        else:
            # The script goes on a row of its own below the base, however tall the base
            # is: a matrix's subscript sits under its bottom corner.
            dy = under.below + 1 + lowered.above
        parts.append(Placed(lowered, dx, dy))
        return Box(
            max(under.width, dx + lowered.width),
            under.above,
            max(under.below, dy + lowered.below),
            node,
            "",
            tuple(parts),
            (under, lowered),
        )

    def _relation(self, node: Node, level: int) -> Box:
        """`a = b`. Chains nest to the left and draw flat.

        The left operand may itself be an unfenced relation, so `a=b<c` renders as
        `a = b < c`; a relation on the right is fenced, as in `a=(b<c)`.
        """
        left, right = node.children
        first = self.operand(left, level, forms.RELATION, forms.RELATION)
        second = self.operand(right, level, forms.ADD)
        operator = glyphs.operator(str(node.value))
        return row([first, text(self._spaced(operator)), second], node, (first, second))

    def _set_operation(self, node: Node, level: int) -> Box:
        """A union, intersection or difference, left-associative like the grammar."""
        own = forms.precedence(node)
        left, right = node.children
        # A conjunction inside a disjunction is fenced although `AND` binds more
        # tightly, as the original draws a disjunction of solutions.
        fenced = forms.AND + 1 if node.kind is Kind.OR else 0
        first_needs = max(own, fenced if left.kind is Kind.AND else 0)
        second_needs = max(own + 1, fenced if right.kind is Kind.AND else 0)
        first = self.operand(left, level, first_needs, own)
        second = self.operand(right, level, second_needs)
        operator = str(node.value)
        if operator == "\\":
            symbol = operator
        else:
            symbol = self._spaced(glyphs.SET_OPERATORS[operator])
        return row([first, text(symbol), second], node, (first, second))

    def _infix(self, node: Node, level: int) -> Box:
        """A word operator of Derive 6. A subscript link (`A ROW i`, `A↓↓j`) takes an
        index as a lowered subscript does; the others are left-associative."""
        left, right = node.children
        word = str(node.value)
        symbol = f" {glyphs.INFIX.get(word, word)} "
        if is_chain(node):
            first = self.operand(left, level, forms.POSTFIX, forms.POSTFIX)
            second = self.operand(right, level, forms.SCRIPT)
            if word in glyphs.INFIX:
                symbol = glyphs.INFIX[word]
            elif word.startswith("SUB"):
                symbol = glyphs.LOWERED * len(word.split())
        else:
            own = forms.precedence(node)
            first = self.operand(left, level, own, own)
            second = self.operand(right, level, own + 1)
            if own == forms.RELATION:
                # `⊆` is spaced as the other relations are.
                symbol = self._spaced(glyphs.INFIX[word])
        return row([first, text(symbol), second], node, (first, second))

    def _logical(self, node: Node, level: int) -> Box:
        """A logical connective. A chain of `AND`, `OR` or `XOR` is drawn as one row of
        its run, whose operands are selected as siblings, as in Derive 6."""
        symbol = self._spaced(_LOGICAL[node.kind])
        own = forms.precedence(node)
        first_needs, second_needs = forms.logical_operands(node)
        chain = node.children if node.kind in FOLDING_LEFT else logical_run(node)
        *operands, last = chain
        boxes = [self.operand(each, level, first_needs, own) for each in operands]
        boxes.append(self.operand(last, level, second_needs))
        parts = [boxes[0]]
        for box in boxes[1:]:
            parts += [text(symbol), box]
        return row(parts, node, tuple(boxes))

    # -- applications -------------------------------------------------------

    def _application(self, node: Node, owner: Node | None, level: int) -> Box:
        """A call, a bare application, or the application inside a `FUNCPOW`.

        `owner` is the node the box belongs to.
        """
        form = forms.special(node)
        name, arguments = forms.application(node)
        linear = self.linear or id(owner) in self.flat
        if form is not None and (not linear or name.value == "SQRT"):
            return form(self, owner, arguments, level)
        # Arguments never need fences inside the call's parentheses. The name has no
        # node, so it is never selectable.
        joined = self._joined(arguments, level)
        if self._bare_call(node, level):
            return row([text(f"{name.value} "), joined], owner, (joined,))
        listed = fenced(joined, glyphs.PARENS)
        if form is not None:
            shown = glyphs.LINEAR_FORMS.get(str(name.value), str(name.value))
        else:
            shown = str(name.value)
        return row([text(shown), listed], owner, (listed,))

    def _bare_call(self, node: Node, level: int) -> bool:
        """Whether `node` is a call drawn without parentheses, as `DET [...]`.

        Following the original, they are dropped when the only argument is a vector or
        matrix tall enough that the parentheses would be built up too: the brackets
        delimit the argument on their own, and a space follows the name instead. A
        two-row vector keeps its one-cell parentheses, as in `DIV([1, 2·y, 3·z^2])`.
        """
        if node.kind not in forms.APPLICATIONS or forms.special(node) is not None:
            return False
        _, arguments = forms.application(node)
        if len(arguments) != 1 or arguments[0].kind is not Kind.VECTOR:
            return False
        return self.box(arguments[0], level).height > _SHORT_FENCE

    def _joined(
        self,
        children: tuple[Node, ...],
        level: int,
        node: Node | None = None,
    ) -> Box:
        """A comma-separated list, spaced the same way in both formats.

        Elements never need fences: the enclosing brackets or parentheses group the list,
        and a comma terminates a form's body.
        """
        parts: list[Box] = []
        elements: list[Box] = []
        for index, child in enumerate(children):
            if index:
                parts.append(text(", "))
            elements.append(self.box(child, level))
            parts.append(elements[-1])
        return row(parts, node, tuple(elements))

    # -- vectors ------------------------------------------------------------

    def _vector(self, node: Node, level: int) -> Box:
        if forms.is_matrix(node) and self.built_up(node, level):
            return self._matrix(node, level)
        if self.linear and forms.is_matrix(node):
            # Rows separated by semicolons, as Derive writes a matrix on one row.
            lines = [self._joined(line.children, level, line) for line in node.children]
            parts = []
            for index, line in enumerate(lines):
                if index:
                    parts.append(text("; "))
                parts.append(line)
            return fenced(
                row(parts, None, tuple(lines)), glyphs.BRACKETS, threshold=1, node=node
            )
        # A single row needs no bracket padding, but the brackets are built up as soon as
        # an element is taller than one row.
        return fenced(
            self._joined(node.children, level),
            glyphs.BRACKETS,
            threshold=1,
            node=node,
        )

    def _matrix(self, node: Node, level: int) -> Box:
        cells = [
            [self.box(cell, level) for cell in line.children]
            for line in node.children
        ]
        widths = [
            max(line[column].width for line in cells) for column in range(len(cells[0]))
        ]
        width = sum(widths) + 2 * (len(widths) - 1)
        lines = []
        for source, line in zip(node.children, cells, strict=True):
            parts = []
            offset = 0
            for column, cell in enumerate(line):
                # A cell's middle column goes on the column's middle column, so an
                # even-width cell in an odd-width column leans left: `27` over `125`.
                dx = offset + widths[column] // 2 - cell.width // 2
                parts.append(Placed(cell, dx, 0))
                offset += widths[column] + 2
            lines.append(
                Box(
                    width,
                    max(cell.above for cell in line),
                    max(cell.below for cell in line),
                    source,
                    "",
                    tuple(parts),
                    tuple(line),
                )
            )
        # One blank row between rows, with the baseline in the middle so the fences sit
        # symmetrically.
        height = sum(line.height for line in lines) + len(lines) - 1
        baseline = height // 2
        parts = []
        top = 0
        for line in lines:
            parts.append(Placed(line, 0, top + line.above - baseline))
            top += line.height + 1
        grid = Box(
            width, baseline, height - 1 - baseline, None, "", tuple(parts), tuple(lines)
        )
        return fenced(grid, glyphs.BRACKETS, pad=1, threshold=1, node=node)

    # -- declarations -------------------------------------------------------

    def _assignment(self, node: Node, level: int) -> Box:
        operator = str(node.value)
        left = self.box(node.children[0], level)
        if len(node.children) == 1:
            return row([left, text(self._spaced(operator).rstrip())], node, (left,))
        right = self.box(node.children[1], level)
        return row([left, text(self._spaced(operator)), right], node, (left, right))

    def _definition(self, node: Node, level: int) -> Box:
        head = self._head(node)
        if len(node.children) == 1:
            spelling = ":=" if self.options.compressed else " :="
            return row([head, text(spelling)], node, (head,))
        body = self.box(node.children[1], level)
        return row([head, text(self._spaced(":=")), body], node, (head, body))

    def _domain(self, node: Node, level: int) -> Box:
        name = self.box(node.children[0], level)
        domain = text(str(node.value))
        if len(node.children) == 1:
            return row([name, text(glyphs.DOMAIN), domain], node, (name,))
        # The domain and its interval are selected together, so the interval's box is
        # widened to include the domain.
        interval = self.box(node.children[1], level)
        span = row(
            [domain, text(" "), interval], node.children[1], interval.operands
        )
        return row([name, text(glyphs.DOMAIN), span], node, (name, span))

    def _interval(self, node: Node, level: int) -> Box:
        """`[0, ∞)`, always drawn flat.

        Derive writes interval bounds linearly, in author notation: `x :ε Real (1/2, 5)`
        and `y :ε Real (2^10, 1/3)` are each one row. The bounds are laid out at the level
        where scripts go flat, which also makes fractions linear.
        """
        opening, closing = str(node.value)
        level = max(level, LINEAR_SCRIPTS)
        low = self.box(node.children[0], level)
        high = self.box(node.children[1], level)
        return row(
            [text(opening), low, text(", "), high, text(closing)], node, (low, high)
        )


#: The keyword that heads each block, by the name of its construct.
_KEYWORDS = {"PROG": "Prog", "LOOP": "Loop", "IF": "If"}


def _block_keyword(node: Node) -> str | None:
    """The keyword heading `node` drawn as a block, or None if it can't be one (see
    `programs.block_name`)."""
    name = block_name(node)
    return None if name is None else _KEYWORDS[name]


def _stacked(
    lines: list[tuple[int, Box]], node: Node, operands: tuple[Box, ...]
) -> Box:
    """Boxes one under the other, each at its indentation, the baseline the first's."""
    first = lines[0][1]
    parts = []
    bottom = -1 - first.above
    for indent, box in lines:
        dy = bottom + 1 + box.above
        parts.append(Placed(box, indent, dy))
        bottom = dy + box.below
    width = max(indent + box.width for indent, box in lines)
    return Box(width, first.above, bottom, node, "", tuple(parts), operands)


def _is_quotient(node: Node) -> bool:
    return node.kind is Kind.BINOP and node.value == "/"
