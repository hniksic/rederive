"""Joining logarithms of rational numbers, which Simplify and the solver's answers share.

`numbers_joined` writes the logarithms of positive rationals in a sum as one, over the
common denominator of their coefficients; `small_rational` and `small_power` bound the
powers that the logarithm rules build.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import lcm

import sympy as sp

__all__ = [
    "LOG_BITS",
    "LOG_POWER",
    "logarithms_joined",
    "numbers_joined",
    "root_of_rational",
    "small_power",
    "small_rational",
]


def logarithms_joined(expression: sp.Basic) -> sp.Basic:
    """`expression` with each logarithm of a root of a rational written as a multiple
    of a rational's, and the logarithms of rationals in each of its sums joined by
    `numbers_joined`: `LN(3*3^(2/3)/4)` is `LN(243/64)/3`, and `LN(3)/5 + 3*LN(2)/10 -
    LN(53)/10` is `LN(72/53)/10`."""

    def rational(log: sp.log) -> sp.Basic:
        root = root_of_rational(log.args[0])
        if root is None:
            return log
        value, q = root
        base, exponent = sp.perfect_power(value) or (value, 1)
        return sp.Rational(exponent, q) * sp.log(base)

    def joined(total: sp.Basic) -> sp.Basic:
        terms, one = numbers_joined(sp.Add.make_args(total))
        return sp.Add(*terms, one)

    expression = expression.replace(sp.log, lambda *args: rational(sp.log(*args)))
    return expression.replace(lambda e: e.is_Add and e.has(sp.log), joined)


def numbers_joined(terms: Sequence[sp.Basic]) -> tuple[list[sp.Basic], sp.Basic]:
    """The terms `k*LN(a)` for rational `k` and positive rational `a` joined into one
    logarithm over the common denominator `q` of the coefficients, `LN(r)/q` with a
    rational `r`: the other terms, and the joined one or 0.

    `LN(3)/6 - LN(2)/3` is `LN(3/4)/6` and `LN(7)/2 + LN(2)` is `LN(28)/2`. Nothing is
    joined unless there are two such terms and a fractional coefficient among them,
    since whole coefficients are powers of the arguments, which the general rule
    builds. Where `r` is a `q`th power the term is a plain logarithm and stays with
    the others, for that rule to join.
    """
    numbers = {}
    for term in terms:
        coefficient, log = term.as_coeff_Mul()
        argument = log.args[0] if isinstance(log, sp.log) else None
        if argument is not None and argument.is_Rational and argument.is_positive:
            numbers[term] = (coefficient, argument)
    q = lcm(*(coefficient.q for coefficient, _ in numbers.values())) if numbers else 1
    if len(numbers) < 2 or q == 1 or not all(
        small_rational(coefficient) and small_power(argument, coefficient * q)
        for coefficient, argument in numbers.values()
    ):
        return list(terms), sp.S.Zero
    rest = [term for term in terms if term not in numbers]
    value = sp.Mul(*(a ** (k * q) for k, a in numbers.values()))
    base, exponent = sp.perfect_power(value) or (value, 1)
    joined = sp.Rational(exponent, q) * sp.log(base)
    if exponent % q == 0:
        return [*rest, joined], sp.S.Zero
    return rest, joined


def root_of_rational(argument: sp.Basic) -> tuple[sp.Rational, int] | None:
    """`(r, q)` where `argument` is the `q`th root of the positive rational `r`, for the
    least `q` above one, or None: a product of rational powers of positive rationals,
    such as `6^(1/4)*7^(3/4)/7`, the fourth root of 6/7."""
    if not argument.is_number or argument.is_Rational:
        return None
    factors = sp.Mul.make_args(argument)
    if not all(
        (factor.is_Rational and factor.is_positive)
        or (factor.is_Pow and factor.exp.is_Rational and factor.base.is_Rational
            and factor.base.is_positive)
        for factor in factors
    ):
        return None
    q = lcm(*(factor.exp.q for factor in factors if factor.is_Pow))
    if q > LOG_POWER or not all(
        small_power(base, exponent * q)
        for base, exponent in (factor.as_base_exp() for factor in factors)
    ):
        return None
    return sp.Mul(*(factor**q for factor in factors)), q


# SymPy issue, still in 1.15.0rc3: `logcombine(12345678901/98765432109*log(13/20))`
# exhausts memory, as `Integer._eval_power` takes the root of a rational for a long
# exponent denominator.
def small_rational(number: sp.Basic) -> bool:
    return bool(number.is_Rational) and max(abs(number.p), number.q) <= LOG_POWER


def small_power(argument: sp.Basic, power: sp.Rational) -> bool:
    """Whether `argument^power` is a number of at most `LOG_BITS` bits, when the
    argument is a rational."""
    if not argument.is_Rational:
        return True
    bits = max(abs(argument.p), argument.q).bit_length()
    return bits * abs(power.p) <= LOG_BITS


#: The largest numerator or denominator of a rational the logarithm's power rule takes.
LOG_POWER = 1000

#: The largest power of a number, in bits, the logarithm's power rule builds.
LOG_BITS = 4096
