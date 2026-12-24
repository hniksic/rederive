"""Sums over square roots, and their conjugates.

A square root `r` of `u` obeys `r^2 = u` for every `u`. A sum `p + q*r` therefore has a
conjugate over `r`, `p - q*r`, and their product, the norm `p^2 - q^2*u`, is free of the
root. That is ring arithmetic, so what is made of it holds for every value of the
variables, whatever the sign of `u`.

This is the arithmetic alone. When a quotient is written over a conjugate is decided by
the normal form (see `normal`), and when two logarithms are taken together by the
logarithm rules (see `logarithms`).
"""

from __future__ import annotations

import sympy as sp

from rederive.engine.enclosure import proved_sign
from rederive.engine.generators import (
    Quadratic,
    expanded_form,
    multiplied_out,
    operands,
    powers_of,
    with_kernel_symbols,
)
from rederive.engine.reach import expanded_terms

__all__ = ["conjugates", "free_product", "minuses"]

#: The most terms a sum may have, multiplied out, for its conjugates to be sought: its
#: norm has the square of that many, before terms are collected.
_TERMS = 12

#: The most terms the product of two sums may have, multiplied out, before terms are
#: collected, for it to be sought.
_PRODUCT_TERMS = 144


def conjugates(total: sp.Expr) -> list[tuple[sp.Expr, sp.Expr]]:
    """The conjugates of a sum, one over each square root in it, each with the norm: the
    product of the two, multiplied out. A conjugate is taken up to its sign, so that the
    norm is positive if it is a number, and else with the fewer minus signs: that of `r +
    1` is `r - 1`.

    A norm of zero, which shows that the radicands depend on each other, as in `SQRT(x)*
    SQRT(y) - SQRT(x*y)`, is left out. So is one that still holds the root, which then
    stands under another root as well.
    """
    if not (total.is_Add and _radicands(total)) or expanded_terms(total) > _TERMS:
        return []
    if total.is_number:
        return _of_number(total)
    # Read each occurrence of u^(p/2) as the p-th power of the same
    # principal root. A root inside a reciprocal or a call is no factor.
    roots: dict[sp.Expr, dict[sp.Expr, int]] = {}
    (written,), back = with_kernel_symbols([total])
    expanded = expanded_form(written, back)
    for term in sp.Add.make_args(expanded):
        for factor in sp.Mul.make_args(term):
            if (
                factor.is_Pow
                and factor.exp.is_Rational
                and factor.exp.q == 2
                and not factor.base.xreplace(back).is_number
            ):
                roots.setdefault(factor.base, {})[factor] = factor.exp.p
    found = []
    for base, powers in roots.items():
        value = Quadratic.reduced(powers_of(expanded, powers), base, _TERMS)
        if value is None or value.linear == 0:
            continue
        norm = value.norm(base)
        if expanded_terms(norm) > _PRODUCT_TERMS:
            continue
        norm = expanded_form(norm, back).xreplace(back)
        if norm == 0 or base.xreplace(back) in _radicands(norm):
            continue
        conjugate = value.conjugate().at(sp.sqrt(base)).xreplace(back)
        if norm.is_number:
            turned = proved_sign(norm) == -1
        else:
            turned = minuses(-conjugate) <= minuses(conjugate)
        found.append((-conjugate, -norm) if turned else (conjugate, norm))
    return found


def _of_number(total: sp.Add) -> list[tuple[sp.Expr, sp.Expr]]:
    """The conjugate of a sum of two numbers, one of which changes its sign: numeric roots
    stand for themselves, as they may depend on each other."""
    if len(total.args) != 2:
        return []
    first, second = total.args
    norm = multiplied_out(first**2 - second**2)
    sign = proved_sign(norm)
    if sign == -1:
        return [(second - first, -norm)]
    return [(first - second, norm)] if sign == 1 else []


def minuses(total: sp.Expr) -> int:
    """How many terms of `total` are written with a minus."""
    return sum(term.could_extract_minus_sign() for term in sp.Add.make_args(total))


def free_product(first: sp.Expr, second: sp.Expr) -> sp.Expr | None:
    """The product of two sums, multiplied out, where it is free of a root that both
    hold, as a conjugate leaves it, or else None: `x - 1` for `SQRT(x) + 1` and `SQRT(x) -
    1`, and also for `x^(1/3) - 1` and `x^(2/3) + x^(1/3) + 1`."""
    shared = _radicands(first) & _radicands(second)
    if not shared or expanded_terms(first * second) > _PRODUCT_TERMS:
        return None
    product = multiplied_out(first * second)
    return None if shared <= _radicands(product) else product


def _radicands(expression: sp.Expr) -> set[sp.Expr]:
    """What stands under the roots in `expression`."""
    return {
        root.base
        for root in operands([expression])
        if root.is_Pow and root.exp.is_Rational and not root.exp.is_Integer
    }
