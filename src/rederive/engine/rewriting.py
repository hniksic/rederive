"""Applying rewrites and deciding whether to keep them.

Simplify tries every rewrite with `attempt`, which treats a rewrite that raises as not
applicable. `forced` keeps a rewrite's result regardless of cost, and `pays` decides
whether an optional rewrite is worth keeping.
"""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module

import sympy as sp
from sympy.functions.elementary.trigonometric import TrigonometricFunction

__all__ = ["Rewrite", "attempt", "forced", "larger_than", "pays", "rationalized"]


Rewrite = Callable[[sp.Basic], sp.Basic]


def larger_than(expression: sp.Basic, limit: int) -> bool:
    """Whether `expression` has more than `limit` nodes, counting each occurrence of a
    subexpression.

    The size gates of optional work use it: it stops counting past `limit`, so it costs
    at most that many steps however large the expression, and depends only on the
    expression, so a gate decides alike on every machine."""
    count = 0
    pending = [expression]
    while pending:
        count += 1
        if count > limit:
            return True
        node = pending.pop()
        if isinstance(node, sp.Basic):
            pending.extend(node.args)
    return False


def forced(expression: sp.Basic, rewrite: Rewrite) -> sp.Basic:
    """Apply `rewrite` regardless of cost (for a requested direction, a fact, or a
    spelling), keeping `expression` if it fails."""
    candidate = attempt(expression, rewrite)
    return expression if candidate is None else candidate


def attempt(expression: sp.Basic, rewrite: Rewrite) -> sp.Basic | None:
    try:
        candidate = rewrite(expression)
    except Exception:
        return None
    return candidate if isinstance(candidate, sp.Basic) else None


def pays(candidate: sp.Basic, previous: sp.Basic) -> bool:
    """Whether a rewrite is worth keeping.

    Losing a variable always pays, however long the result, since the manual says a
    simplified expression has no superfluous variables. Likewise for removing a nested
    denominator. Otherwise the rewrite must be shorter.
    """
    try:
        if candidate == previous:
            return False
        if len(candidate.free_symbols) < len(previous.free_symbols):
            return True
        if _compound(candidate) != _compound(previous):
            return _compound(previous)
        return sp.count_ops(candidate) < sp.count_ops(previous)
    except Exception:
        return False


# SymPy issue, still in 1.15.0rc3: `radsimp` rewrites the denominator with `powdenest(...,
# force=True)`, which takes every symbol in it for positive, and puts what comes of that
# back into the answer: `radsimp(x/sqrt(Abs(x)))` is `sqrt(Abs(x))`, though the two have
# opposite signs for a negative `x`, and `radsimp((sqrt(v**3) + 1)/(v**(3/2) + 1))` is 1,
# though at `v = -1` the quotient is `I`. The same cause as item R2 of
# https://github.com/sympy/sympy/issues/31283.
def rationalized(expression: sp.Basic) -> sp.Basic:
    """`radsimp` of `expression` where it holds for every value of the variables. A sum of
    which that can't be told is taken term by term, and of another expression only the
    denominators under the denominator are cleared.

    What sympy writes otherwise where its variables are positive, as `ABS(x)` or `0^n`,
    stands under a placeholder meanwhile, and so do a root of a power or product that may
    be negative, as `SQRT(v^3)`, and a power of a root, as `v^(3/2)`. What is left is
    arithmetic with roots, where `SQRT(u)^2` is `u` for every `u`. There the one step that
    needs a sign is the joining of two roots, `SQRT(x)*SQRT(y)` into `SQRT(x*y)`. While
    the joined root stands for that product, the arithmetic holds for either sign, so an
    answer is right if it has no root but the ones it started from, and if joining two of
    these can't give a third.
    """
    standing: dict[sp.Basic, sp.Basic] = {}
    positive = {
        symbol: sp.Dummy(symbol.name, positive=True)
        for symbol in sp.ordered(expression.free_symbols)
        if symbol.is_positive is None
    }
    plain = {placeholder: symbol for symbol, placeholder in positive.items()}

    def held(part: sp.Basic, name: str, **known: bool | None) -> sp.Basic:
        if part not in standing:
            standing[part] = sp.Dummy(name, **known)
        return standing[part]

    def opened(node: sp.Basic) -> sp.Basic:
        if node.is_Atom:
            return node
        if isinstance(node, _OPENED):
            arguments = [opened(argument) for argument in node.args]
            if any(new is not old for new, old in zip(arguments, node.args)):
                node = node.func(*arguments)
        if isinstance(node, (sp.Add, sp.Mul)) or node.is_Atom:
            return node
        if isinstance(node, sp.Pow) and (
            _root_of_compound(node) or _power_of_root(node)
        ):
            return held(node, "root")
        if node.xreplace(positive).xreplace(plain) != node:
            return held(node, "part", real=node.is_real)
        return node

    seen = opened(expression)
    radicands = _radicands(seen)
    # Of more than two radicands `radsimp` isn't asked: it is slowest there.
    found = sp.radsimp(seen) if len(radicands) <= 2 else None
    if found == seen:
        return expression
    if found is None or radicands and not _radicands(found) <= radicands:
        if expression.is_Add:
            return sp.Add(*(rationalized(term) for term in expression.args))
        return expression.normal()
    back = {placeholder: part for part, placeholder in standing.items()}
    # A part held may hold others.
    while found.free_symbols & back.keys():
        found = found.xreplace(back)
    return found


def _radicands(expression: sp.Basic) -> set[sp.Basic]:
    """What stands under the roots in `expression` that hold a variable, each multiplied
    out and without its content."""
    return {
        sp.expand(power.base).primitive()[1]
        for power in expression.atoms(sp.Pow)
        if power.exp.is_Rational and not power.exp.is_Integer and power.free_symbols
    }


#: The heads whose arguments `rationalized` looks into.
_OPENED = (sp.Add, sp.Mul, sp.Pow, sp.Function)


def _root_of_compound(power: sp.Pow) -> bool:
    """Whether `power` is a root of a power or product not known to be nonnegative."""
    base, exponent = power.args
    return (
        not exponent.is_integer
        and (base.is_Pow or base.is_Mul)
        and base.is_nonnegative is not True
    )


def _power_of_root(power: sp.Pow) -> bool:
    """Whether `power` is a power of a root, like `v^(3/2)`, of a base not known to be
    nonnegative."""
    base, exponent = power.args
    return (
        exponent.is_Rational
        and not exponent.is_Integer
        and abs(exponent.p) != 1
        and base.is_nonnegative is not True
    )


def _compound(expression: sp.Basic) -> bool:
    """Whether a denominator in `expression` has a denominator of its own.

    Derive always removes these: `DIF(ATAN(x/a), x)` is `1/(a + x^2/a)` to sympy and
    `a/(a^2 + x^2)` to Derive. Both have the same length, so counting operations can't
    tell them apart.

    Numeric inner denominators don't count: `x + 1/2` is shorter than putting it over
    two.
    """
    for power in expression.atoms(sp.Pow):
        if not power.exp.is_negative:
            continue
        for inner in power.base.atoms(sp.Pow):
            if inner.exp.is_negative and not inner.base.is_number:
                return True
    return False


# SymPy issue, still in 1.15.0rc3: `trigsimp(cos(pi/3 - I*log(3)/3))` is `cosh(log(3)/3 +
# pi/3)`, a different number. `trigsimp` rewrites hyperbolic functions as trigonometric
# ones of `d` times the argument, for a dummy `d` that stands for `-I`, and back. On the
# way back `_osbornei` splits the constant off the angle `u*d + c`, whose hyperbolic
# argument is `u + I*c`, but it doesn't see the constant in an angle written as a
# product, `(u*d + c)/3`, and takes that for `(u + c)/3`.
def _hyperbolic_again(expression: sp.Basic, unit: sp.Dummy) -> sp.Basic:
    """Sympy's `_osbornei`, the hyperbolic functions that trigonometric ones of `unit`
    times an argument stand for, with each angle that has a constant part given to it as
    a sum."""

    def hides_a_constant(part: sp.Basic) -> bool:
        if not isinstance(part, TrigonometricFunction):
            return False
        _, multiple = part.args[0].as_independent(unit, as_Add=True)
        return multiple.xreplace({unit: sp.S.Zero}).is_zero is not True

    written = expression.replace(
        hides_a_constant, lambda call: call.func(sp.expand(call.args[0]))
    )
    return _sympy_osbornei(written, unit)


# `sympy.simplify.fu` names a function as well as this module. The conversion is reached
# from `trigsimp` and so from `simplify`, which are called in many places.
_fu = import_module("sympy.simplify.fu")
_sympy_osbornei = _fu._osbornei
_fu._osbornei = _hyperbolic_again
