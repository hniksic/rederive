"""Applying a scalar rewrite inside a non-scalar entry.

Factor and Expand rewrite scalars but receive whole entries, which may be relations,
vectors, matrices or definitions. The structure must survive the rewrite, so it is
walked here and the command sees only the scalars inside, as in Simplify.
"""

from __future__ import annotations

from collections.abc import Callable

import sympy as sp
from sympy.core.relational import Relational
from sympy.logic.boolalg import Boolean

from rederive.engine.sets import SetOf
from rederive.engine.to_sympy import Assign, Declare, FunDef, Logical, Vector

__all__ = ["attempt", "distributed"]

#: A rewrite of one scalar.
Leaf = Callable[[sp.Basic], sp.Basic]


def distributed(
    expression: sp.Basic, leaf: Leaf, logical: Leaf | None = None
) -> sp.Basic:
    """Apply `leaf` to every scalar in `expression`.

    A relation is rewritten side by side, a vector, matrix or set element-wise, and a
    definition on its value only. A logical formula has its relations rewritten, then
    the whole is passed to `logical`, which puts it in a normal form (Expand gives the
    disjunctive one, Factor the conjunctive one); without `logical` it is left as it is.

    Derive 6.10 gives `{x^2 - 1}` for `FACTOR({x^2 - 1})`, `(x^2 - 1)*[1]` for
    `FACTOR([x^2 - 1])` and `{(x + 1)^2}` for `EXPAND({(x + 1)^2})` (observed
    2026-12-05). Rederive factors or expands each element: `{(x + 1)*(x - 1)}`, `[(x +
    1)*(x - 1)]` and `{x^2 + 2*x + 1}`. Leaving the elements of a set alone, and taking
    a vector's only element out as its content, is a limitation of Derive's. This
    departure is the maintainer's decision, made on 2026-12-05 after reviewing Derive's
    answer; don't change it to follow Derive without asking.
    """

    def again(part: sp.Basic) -> sp.Basic:
        return distributed(part, leaf, logical)

    if isinstance(expression, Relational):
        left, right = again(expression.lhs), again(expression.rhs)
        try:
            return expression.func(left, right, evaluate=False)
        except Exception:
            return expression.func(left, right)
    if isinstance(expression, Declare):
        return expression
    if isinstance(expression, (Assign, FunDef)):
        head, operator, *value = expression.args
        return expression.func(head, operator, *(again(part) for part in value))
    if isinstance(expression, (Vector, SetOf, Logical)):
        return expression.func(*(again(argument) for argument in expression.args))
    if isinstance(expression, _CONNECTIVES):
        rebuilt = expression.func(*(again(argument) for argument in expression.args))
        return rebuilt if logical is None else logical(rebuilt)
    if isinstance(expression, Boolean):
        return expression
    return leaf(expression)


#: The logical operators a normal form is taken of.
_CONNECTIVES = (sp.And, sp.Or, sp.Not, sp.Xor, sp.Implies, sp.Equivalent)


def attempt(expression: sp.Expr, rewrite: Callable[[sp.Expr], sp.Basic]) -> sp.Expr:
    """Apply `rewrite`, or return the expression unchanged if it fails.

    Unlike Simplify's gated rewrites this doesn't require the answer to be shorter,
    since the rewrite was explicitly requested: `(x + 2)*(x - 2)` is Factor's answer
    though it has more operations than `x^2 - 4`.
    """
    try:
        candidate = rewrite(expression)
    except Exception:
        return expression
    return candidate if isinstance(candidate, sp.Expr) else expression
