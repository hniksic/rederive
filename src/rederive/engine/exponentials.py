"""Products of exponentials and of sums of them.

An exponential here is a power of a base proved positive to an exponent with a variable,
`#e^x`, `2^(-n)`, or `a^x` for a positive `a`. The exponentials of multiples of one
exponent are powers of one thing, which sympy relates only where it multiplies them, so
that a product of sums of them hides what adds up in it. These are the steps by which the
normal form (see `normal`) writes such products; each is ring arithmetic, as an
exponential is never zero.

Exponentials are told apart by their base and the terms of their exponents: `#e^(2*x - y)`
is `#e^x` to the power 2 and `#e^y` to the power -1. Those of two bases are not multiplied
into each other: `2^x*#e^(2*x)` is an exponential of a third base, `(2*#e^2)^x`.

Whether a product of exponentials is written as one is the direction of the Exponential
setting, and `exponentials_written` alone decides it. The other steps leave their products
as they come, for the normal form to write.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import sympy as sp

from rederive.engine import positivity
from rederive.engine.conjugates import multiplied_out
from rederive.engine.reach import expanded_terms

__all__ = [
    "exponential_powers",
    "exponentials_multiplied_in",
    "exponentials_taken_out",
    "exponentials_written",
    "is_exponential",
    "is_sum_of_exponentials",
    "one_base",
    "sums_multiplied",
]

#: The most terms a power of a sum in an exponent is multiplied out to. About as many
#: exponentials as can still be read in a product: `#e^((x + 1)^20)` is one.
_POWER_TERMS = 12

#: The most terms a product in an exponent is multiplied out to.
_PRODUCT_TERMS = 1000

#: The powers of the exponentials in a product, by the base and a term of the exponent.
Powers = dict[tuple[sp.Expr, sp.Expr], sp.Expr]


def is_exponential(factor: sp.Expr) -> bool:
    """Whether `factor` is a power of a base proved positive to an exponent with a
    variable."""
    base, exponent = factor.as_base_exp()
    return bool(exponent.free_symbols) and positivity.positive(base)


def exponent_terms(exponent: sp.Expr) -> tuple[sp.Expr, ...]:
    """The terms of an exponent, by which exponentials are told apart: those of a sum,
    however many, with their products multiplied out, `x*(y + 1)` into `x*y` and `x`. A
    power of a sum with more than `_POWER_TERMS` terms is one thing, and so is a call, a
    root or a denominator, whatever it holds.

    A term has itself for its only term, and the sum of some terms has these, so that what
    is built of them is read back as what it was built of."""
    if not exponent.has(sp.Add):
        return sp.Add.make_args(exponent)
    whole: dict[sp.Expr, sp.Dummy] = {}

    def opened(node: sp.Expr) -> sp.Expr:
        if node.is_Atom:
            return node
        if node.is_Mul or node.is_Add:
            return node.func(*map(opened, node.args))
        if node.is_Pow and node.exp.is_Integer and node.exp > 0:
            power = opened(node.base) ** node.exp
            if expanded_terms(power) <= _POWER_TERMS:
                return power
        return whole.setdefault(node, sp.Dummy())

    terms: list[sp.Expr] = []
    for term in sp.Add.make_args(opened(exponent)):
        if expanded_terms(term) <= _PRODUCT_TERMS:
            term = multiplied_out(term)
        terms.extend(sp.Add.make_args(term))
    back = {symbol: node for node, symbol in whole.items()}
    # Added up, as terms of two products may meet.
    return sp.Add.make_args(sp.Add(*terms).xreplace(back))


def exponentials_written(
    product: sp.Expr, apart: bool, write: Callable[[sp.Expr], sp.Expr]
) -> sp.Expr:
    """`product` with its exponentials of one base written as one, `#e^(x + y)`, or with
    `apart` one for each term of an exponent, `#e^x*#e^y`. `write` writes an exponent that
    is new."""
    exponents: dict[sp.Expr, list[sp.Expr]] = {}
    others = []
    for factor in sp.Mul.make_args(product):
        if is_exponential(factor):
            base, exponent = factor.as_base_exp()
            exponents.setdefault(base, []).append(exponent)
        else:
            others.append(factor)
    written = []
    for base, parts in exponents.items():
        terms = [term for part in parts for term in exponent_terms(part)]
        if apart:
            written += [sp.Pow(base, term) for term in terms]
        else:
            added = parts[0] if len(parts) == 1 else write(sp.Add(*terms))
            written.append(sp.Pow(base, added))
    return sp.Mul(*others, *written) if written else product


def exponential_powers(product: sp.Expr) -> Powers:
    """The powers of the exponentials among the factors of `product`."""
    powers: Powers = {}
    for factor in sp.Mul.make_args(product):
        if is_exponential(factor):
            base, exponent = factor.as_base_exp()
            for term in exponent_terms(exponent):
                number, rest = term.as_coeff_Mul()
                powers[base, rest] = powers.get((base, rest), sp.S.Zero) + number
    return powers


def one_base(expressions: Iterable[sp.Expr]) -> bool:
    """Whether the exponentials in `expressions` have one base."""
    bases = {
        power.as_base_exp()[0]
        for expression in expressions
        for power in expression.atoms(sp.Pow, sp.exp)
        if is_exponential(power)
    }
    return len(bases) == 1


def is_sum_of_exponentials(total: sp.Expr) -> bool:
    """Whether `total` is a sum of numbers times exponentials of one base."""
    return total.is_Add and one_base(total.args) and all(
        factor.is_number or is_exponential(factor)
        for term in total.args
        for factor in sp.Mul.make_args(term)
    )


def sums_multiplied(first: sp.Expr, second: sp.Expr) -> sp.Expr | None:
    """The product of two sums of exponentials of one base, one of them reciprocal,
    multiplied out, if some of its terms then add up or cancel, or None: `#e^(2*x) -
    #e^(-2*x)` for `#e^x - #e^(-x)` and `#e^x + #e^(-x)`."""
    if not (is_sum_of_exponentials(first) and is_sum_of_exponentials(second)):
        return None
    terms = [*first.args, *second.args]
    if not one_base(terms) or not any(
        power.is_negative for term in terms for power in exponential_powers(term).values()
    ):
        return None
    product = sp.Add(
        *(
            exponentials_written(term, False, lambda exponent: exponent)
            for term in sp.Add.make_args(multiplied_out(first * second))
        )
    )
    count = len(first.args) * len(second.args)
    return product if len(sp.Add.make_args(product)) < count else None


def exponentials_taken_out(factors: list[sp.Expr]) -> list[sp.Expr]:
    """`factors` with each exponential that all terms of a sum have a factor of its own,
    as it is printed: `x*#e^y + #e^y` is `#e^y*(x + 1)`."""
    apart = []
    for factor in factors:
        base, power = factor.as_base_exp()
        shared: set[sp.Expr] = set()
        if base.is_Add and power.is_Integer:
            shared = set.intersection(
                *(set(filter(is_exponential, sp.Mul.make_args(t))) for t in base.args)
            )
        if shared:
            apart += [exponential**power for exponential in sp.ordered(shared)]
            factor = sp.Add(*(term / sp.Mul(*shared) for term in base.args)) ** power
        apart.append(factor)
    return apart


def exponentials_multiplied_in(factors: list[sp.Expr]) -> list[sp.Expr] | None:
    """`factors` with a reciprocal exponential multiplied into a sum with an exponential
    that it cancels, as Derive writes `COSH` and `SINH`, or None where there is none:
    `(#e^(2*x) - 1)*#e^(-x)` is `#e^x - #e^(-x)`. What of its power is more than cancels
    stays a factor."""
    for place, factor in enumerate(factors):
        below = {key: -p for key, p in exponential_powers(factor).items() if p < 0}
        for index, top in enumerate(factors):
            shared = _cancelled_powers(top, below) if below and top.is_Add else {}
            if not any(term.free_symbols for _, term in shared):
                continue
            if not one_base([factor, top]):
                continue
            left = sp.Mul(
                *(key[0] ** ((p - below[key]) * key[1]) for key, p in shared.items())
            )
            rest = [other for i, other in enumerate(factors) if i not in (place, index)]
            spread = sp.Add(*(sp.Mul(term, factor, 1 / left) for term in top.args))
            return [*rest, left, spread]
    return None


def _cancelled_powers(total: sp.Add, below: Powers) -> Powers:
    """How much of the powers `below` the exponentials in the terms of `total` cancel."""
    return {
        key: min(power, below[key])
        for key, power in _highest_powers(total).items()
        if key in below and power > 0
    }


def _highest_powers(expression: sp.Expr) -> Powers:
    """The highest powers of the exponentials in `expression`, multiplied out."""
    if expression.is_Add:
        highest: Powers = {}
        for term in expression.args:
            for key, power in _highest_powers(term).items():
                highest[key] = max(highest.get(key, power), power)
        return highest
    powers = exponential_powers(expression)
    for factor in sp.Mul.make_args(expression):
        base, times = factor.as_base_exp()
        if base.is_Add and times.is_Integer and times > 0:
            for key, power in _highest_powers(base).items():
                powers[key] = powers.get(key, sp.S.Zero) + times * power
    return powers
