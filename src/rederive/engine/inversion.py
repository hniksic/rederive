"""Invert one chain of real operations for both Simplify and Solve.

SymPy solves the integer-power inequalities and returns the interval
sets. The domain restrictions and the distinction between signed and
principal powers come from the operands of the original relation.
"""

from __future__ import annotations

import sympy as sp
from sympy.core.relational import Relational

from rederive.engine.branches import RealPower
from rederive.engine.context import Branch


def inverted(relation: Relational, variable: sp.Symbol, branch: Branch) -> sp.Set | None:
    """Real solutions of a relation in which the variable occurs just once.

    The variable may sit under sums and products with real numbers, numeric powers
    (roots and `1/x` among them), ABS and LN, as `_invertible` describes. An exponential is
    not inverted: `2^x < 8` and `#e^x < 2` stay, as in Derive.

    The relation is solved over the reals, an undeclared variable being real. Where a
    side has no real value, as `SQRT(x)` for negative `x`, an ordering doesn't hold,
    nor does an equation with a real number: `SQRT(x) < 2` is `0 <= x < 4`, and
    `[x^2 = -4]` is `[false]`, as in Derive 6.10 and as `IF(x^2 = -4, 1, 2, 3)` is 2.
    An inequation is the negation of the equation: `x^2 /= 4` is `x /= -2 AND x /= 2`.
    """
    left, right = relation.args
    if not finite_real(right) or left == variable or left.free_symbols != {variable}:
        return None
    if not isinstance(variable, sp.Symbol) or variable.is_real is not True:
        return None
    if sum(1 for node in sp.preorder_traversal(left) if node == variable) != 1:
        return None
    if not _invertible(left, variable, branch):
        return None
    func = sp.Eq if isinstance(relation, sp.Unequality) else type(relation)
    try:
        found = _solved_set(func, left, right, variable)
    except (ArithmeticError, NotImplementedError, TypeError, ValueError, sp.PolynomialError):
        return None
    return found if _plain_set(found) else None


def _solved_set(
    func, left: sp.Expr, right: sp.Expr, variable: sp.Symbol
) -> sp.Set:
    """The real values of `variable` at which `func(left, right)` holds, `left` holding
    `variable` once and `right` a number (see `inverted`).

    Replace u^(p/q) by t^p and solve for t. For a signed odd root t
    runs over the real line. For a principal root it runs over the
    nonnegative half-line. In either domain u = t^q is increasing,
    so the endpoints of every interval can be raised to q directly.
    """
    # SymPy issue, still in 1.15.0rc3: for a real `x`, `solveset` reads `x**(1/3)` as
    # the real cube root, but not `x**(-1/3)` (`x**(-1/3) < 2` is `Interval.open(1/8,
    # oo)`, without the negative numbers) or `x**(5/3)` (`Eq(x**(5/3), -32)` is
    # `EmptySet`), nor `Abs(x)**(2/3)` (`Abs(x)**(2/3) < 4` is all reals); and
    # `imageset(Lambda(t, t**3), Interval.open(-oo, 0))` is closed at 0. The root is
    # taken apart by hand, with only integer powers left to sympy.
    root = next((
        node for node in sp.preorder_traversal(left)
        if isinstance(node, (RealPower, sp.Pow)) and node.base.has(variable)
        and node.exp.is_Rational and not node.exp.is_Integer
    ), None)
    if root is None:
        return sp.solveset(func(left, right), variable, sp.S.Reals)
    base, exponent = root.args
    root_value = sp.Dummy("t", real=True)
    outer = sp.solveset(
        func(left.xreplace({root: root_value**exponent.p}), right),
        root_value,
        sp.S.Reals if isinstance(root, RealPower) else sp.Interval(0, sp.oo),
    )
    if not _plain_set(outer):
        raise ValueError(f"no plain solution for {root_value}: {outer}")
    q = exponent.q
    found: sp.Set = sp.S.EmptySet
    pieces = outer.args if isinstance(outer, sp.Union) else (outer,)
    for piece in pieces:
        if piece is sp.S.EmptySet:
            continue
        if isinstance(piece, sp.FiniteSet):
            for value in piece:
                found = found.union(_solved_set(sp.Eq, base, value**q, variable))
            continue
        part: sp.Set = sp.S.Reals
        if piece.start.is_finite:
            above = sp.StrictGreaterThan if piece.left_open else sp.GreaterThan
            part = part.intersect(
                _solved_set(above, base, piece.start**q, variable)
            )
        if piece.end.is_finite:
            below = sp.StrictLessThan if piece.right_open else sp.LessThan
            part = part.intersect(
                _solved_set(below, base, piece.end**q, variable)
            )
        found = found.union(part)
    return found


def _plain_set(found: sp.Basic) -> bool:
    """Whether `found` is a set of reals written with intervals and finitely many
    points, which a relation can describe."""
    if isinstance(found, sp.Union):
        return all(_plain_set(part) for part in found.args)
    return isinstance(found, sp.Interval | sp.FiniteSet) or found in (
        sp.S.EmptySet,
        sp.S.Reals,
    )


def _invertible(expression: sp.Expr, variable: sp.Symbol, branch: Branch) -> bool:
    """Check that the solution can be found by real preimages.

    A power or ABS may turn a nonreal value real again. Require a real
    operand wherever such an operation would otherwise lose solutions.
    The principal root of a negative number cannot itself be a real
    solution. Its domain restriction is enforced in _solved_set.
    """
    node = expression
    while node != variable:
        if isinstance(node, sp.Add | sp.Mul):
            inner = [arg for arg in node.args if arg.has(variable)]
            constants = [arg for arg in node.args if not arg.has(variable)]
            if len(inner) != 1 or not all(finite_real(arg) for arg in constants):
                return False
            node = inner[0]
        elif isinstance(node, (sp.Pow, RealPower)):
            base, exponent = node.args
            if not exponent.is_Rational or not _real_valued(base, variable):
                return False
            if not exponent.is_Integer and branch is Branch.ANY:
                return False
            node = base
        elif isinstance(node, sp.Abs):
            if not _real_valued(node.args[0], variable):
                return False
            node = node.args[0]
        elif isinstance(node, sp.log) and len(node.args) == 1:
            node = node.args[0]
        else:
            return False
    return True


def finite_real(value: sp.Basic) -> bool:
    """Whether `value` is a finite real number."""
    return (
        isinstance(value, sp.Expr)
        and not value.free_symbols
        and value.is_extended_real is True
        and value.is_finite is True
    )


def _real_valued(expression: sp.Basic, variable: sp.Symbol) -> bool:
    """Whether `expression` is real wherever it is defined, for a real `variable`: made
    of it and real numbers by sums, products, integer powers, real odd roots and ABS."""
    if expression == variable or finite_real(expression):
        return True
    if isinstance(expression, (sp.Pow, RealPower)):
        base, exponent = expression.args
        real_root = isinstance(expression, RealPower) and exponent.is_Rational
        return (exponent.is_Integer or real_root) and _real_valued(base, variable)
    if isinstance(expression, sp.Add | sp.Mul | sp.Abs):
        return all(_real_valued(arg, variable) for arg in expression.args)
    return False
