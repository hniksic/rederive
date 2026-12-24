"""The worksheet language of mathematical values.

A tree in this language can be read by the non-running evaluator.
No operation binds or assigns a name, executes a definition, requests
a search, draws a random number or prescribes a presentation. Check the
entire tree before reading it, including arguments a program might skip.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import sympy as sp

from rederive.engine import factored
from rederive.engine.context import Context
from rederive.engine.evaluate import Environment, _Evaluator
from rederive.engine.rewriting import bounded
from rederive.engine.sets import SetOf
from rederive.engine.signs import PlusMinus
from rederive.engine.to_sympy import FUNCTIONS, SCALAR_FUNCTIONS
from rederive.engine.vectors import Vector
from rederive.model.expr import Kind, Node, variable_key
from rederive.syntax.names import EXIT, KNOWN_FUNCTIONS, PRIME_MARK

_CONSTRUCTORS = frozenset({
    Kind.NUMBER, Kind.UNKNOWN, Kind.SUM, Kind.PRODUCT, Kind.BINOP, Kind.UNOP,
    Kind.POSTOP, Kind.SUB, Kind.ABS, Kind.VECTOR, Kind.SET, Kind.SETOP, Kind.REL,
    Kind.INFIX, Kind.ELLIPSIS,
    Kind.NOT, Kind.AND, Kind.OR, Kind.XOR, Kind.IMP, Kind.IFF,
})


def value_syntax(node: Node, context: Context) -> bool:
    """Whether a tree denotes a value directly in this environment."""
    pending = [node]
    while pending:
        item = pending.pop()
        if item.kind in (Kind.NAME, Kind.STRING):
            name = variable_key(item)
            if name == EXIT or context.assigned(name) is not None:
                return False
        elif item.kind in (Kind.CALL, Kind.APPLY, Kind.FUNCPOW):
            name = str(item.children[0].value)
            if name.endswith(PRIME_MARK):
                return False
            arity = 1 if item.kind is Kind.FUNCPOW else len(item.children) - 1
            if (name in KNOWN_FUNCTIONS or name in FUNCTIONS) and name not in SCALAR_FUNCTIONS:
                return False
            definition = context.function(name)
            if definition is not None:
                # A declaration with all its arguments present is opaque.
                # A missing argument can run a default expression.
                if definition.body is not None or definition.variadic:
                    return False
                if arity != len(definition.names):
                    return False
            # The extra argument asks for a partial sum of a series.
            if (name, arity) in {("EI", 2), ("POLYLOG", 3)}:
                return False
            pending.extend(item.children[1:])
        elif item.kind in _CONSTRUCTORS:
            pending.extend(item.children)
        else:
            return False
    return True


def _arithmetic(node: Node) -> bool:
    return (
        node.kind in (Kind.SUM, Kind.PRODUCT)
        or node.kind is Kind.BINOP and node.value == "/"
        or node.kind is Kind.UNOP and node.value == "-"
    )


def _ordinary(value: sp.Basic) -> bool:
    """Whether this operand belongs to commutative scalar arithmetic."""
    return (
        isinstance(value, sp.Expr) and value.is_commutative
        and not value.has(
            Vector, SetOf, PlusMinus, sp.AccumBounds, sp.MatrixExpr,
            sp.nan, sp.zoo, sp.oo, -sp.oo,
        )
    )


class ValueReader(_Evaluator):
    """Read connected arithmetic before asking SymPy for an expression.

    In a product such as 2*(x+1)/y neither 2*(x+1) nor 1/y need
    exist as an expression. Resolve names and calls through the usual
    evaluator. A power is also a boundary, so branch selection happens
    before its value can participate in any cancellation. Operations
    on vectors, statements, independent signs and infinities retain
    their language semantics.
    """

    def __init__(
        self, env: Environment, zero: Callable[[sp.Expr], bool],
        build: Callable[[sp.Basic], sp.Basic],
    ):
        super().__init__(env)
        self._vanishes = zero
        self._build = build
        self._checked: dict[sp.Expr, sp.Expr] = {}

    def convert(self, node: Node) -> sp.Basic:
        # A previous use in a program may have compiled this very node.
        # Its closure performs program arithmetic one operator at a time.
        return self._converted(node)

    def _raw(self, node: Node):
        if not _arithmetic(node):
            return super()._raw(node)
        return _export(self._arithmetic_value(node))

    def call(self, name: str, args: Sequence[sp.Basic]) -> sp.Basic:
        # Two occurrences of SIGN(0) are independent. Detect the jump
        # before the surrounding sum or product can identify them.
        if name in ("SIGN", "STEP") and len(args) == 1:
            args = [self._at_zero(args[0])]
        value = super().call(name, args)
        if name in ("TAN", "COT", "SEC", "CSC") and isinstance(value, sp.Expr):
            # An implicit reciprocal needs the same check as an
            # explicit division. Settle the angle before the free
            # product can cancel a pole or multiply it by zero.
            # A regular call keeps its head for the enclosing
            # constructor. Lowering it here would change the operand
            # seen by ABS, for instance, depending on its origin.
            built = self._build(value)
            if not _ordinary(built):
                return built
        return value

    def _operated(self, operator: str, left: sp.Basic, right: sp.Basic) -> sp.Basic:
        if operator == "/":
            # Mixed arithmetic, including each side of an equation.
            right = self._at_zero(right)
            if right == 0:
                left = self._at_zero(left)
        elif operator == "^" and right.is_Rational and right < 0:
            left = self._at_zero(left)
        return super()._operated(operator, left, right)

    def _at_zero(self, value: sp.Basic) -> sp.Basic:
        """Resolve zero where an operation is discontinuous there.

        A sum can represent zero in a quotient ring even though it has
        several distinct rows in the free arithmetic. Inspect its coordinates
        without spelling a denominator independently of the numerator.
        """
        if value.is_Atom or not _ordinary(value):
            return value
        if value not in self._checked:
            self._checked[value] = bounded(value, self._checked_operand)
        return self._checked[value]

    def _checked_operand(self, value: sp.Expr) -> sp.Expr:
        if value.is_Mul:
            zero = any(self._at_zero(a) == 0 for a in value.args)
            if not zero and value.has(sp.Abs, sp.sign, sp.Piecewise):
                # Piecewise functions have zero divisors. For example
                # (|x|-x)(|x|+x) vanishes everywhere on the real axis.
                zero = self._vanishes(value)
        elif value.is_Pow and value.exp.is_Rational:
            zero = value.exp > 0 and self._at_zero(value.base) == 0
        else:
            zero = self._vanishes(value)
        return sp.S.Zero if zero else value

    def _arithmetic_value(self, node: Node) -> factored.Value | sp.Basic:
        if not _arithmetic(node):
            operand = self.convert(node)
            if _ordinary(operand):
                return factored.read(operand)
            return operand
        parts = [self._arithmetic_value(a) for a in node.children]
        if all(isinstance(a, (factored.Term, factored.Sum)) for a in parts):
            if node.kind is Kind.SUM:
                signs = "+" + str(node.value)
                return factored.total(
                    (a, -1 if sign == "-" else 1)
                    for a, sign in zip(parts, signs, strict=True)
                )
            elif node.kind is Kind.PRODUCT:
                return factored.product((a, 1) for a in parts)
            elif node.kind is Kind.UNOP:
                return factored.total(((parts[0], -1),))
            else:
                divisor = self._at_zero(_export(parts[1]))
                if divisor == 0 or divisor.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
                    return self.binary("/", [_export(parts[0]), divisor])
                # Keep the numerator and divisor together for the
                # quotient calculation. Either may supply its axis.
                return factored.product(((parts[0], 1), (parts[1], -1)))

        operands = self.operands_of([_export(a) for a in parts])
        if node.kind is Kind.SUM:
            return self.summed(str(node.value), operands)
        if node.kind is Kind.PRODUCT:
            return self.multiplied_out(operands)
        if node.kind is Kind.UNOP:
            return self.prefixed("-", operands)
        return self.binary("/", operands)


def _export(value: factored.Value | sp.Basic) -> sp.Basic:
    return value if isinstance(value, sp.Basic) else factored.expression(value)
