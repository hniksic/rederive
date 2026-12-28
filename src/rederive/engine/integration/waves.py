"""The zeros of functions built from waves, all of them or none.

An integrand breaks where a wave in a step of it is zero, and an integral is wrong if one
such point is missed. `solveset` misses some, so what it finds is taken only where a count
of the zeros by exact arithmetic agrees.
"""

from __future__ import annotations

from math import gcd, lcm

import sympy as sp
from sympy.core.cache import cacheit
from sympy.functions.elementary.trigonometric import TrigonometricFunction

from rederive.engine import budget
from rederive.engine.budget import within
from rederive.engine.rewriting import attempt

__all__ = ["waving", "zeros_between", "zeros_in_a_period"]

#: The most zeros that are listed.
_ZEROS = 256


def waving(expression: sp.Basic, variable: sp.Basic) -> bool:
    """Whether the expression has a trigonometric function of the variable in it."""
    return any(wave.has(variable) for wave in expression.atoms(TrigonometricFunction))


def zeros_between(
    expression: sp.Basic, variable: sp.Basic, low: sp.Basic, high: sp.Basic
) -> list[sp.Basic] | None:
    """The zeros of a function with waves in it strictly between two numbers, in
    increasing order, or None if they can't all be found.

    Those of a product are its factors'. Those of a periodic function are moved from one
    period (see `zeros_in_a_period`). Only for a function linear in a single wave, such as
    `SIN(x^2)`, which is solved by inverting the wave, is `solveset` believed uncounted.
    """
    found: set[sp.Basic] = set()
    for factor in sp.Mul.make_args(expression):
        if not factor.has(variable):
            continue
        zeros = _zeros_of_a_factor(factor, variable, low, high)
        if zeros is None:
            return None
        found |= zeros
    return _in_order(found)


def _zeros_of_a_factor(
    factor: sp.Basic, variable: sp.Basic, low: sp.Basic, high: sp.Basic
) -> set[sp.Basic] | None:
    inside = sp.Interval.open(low, high)
    if waving(factor, variable):
        periodic = zeros_in_a_period(factor, variable)
        if periodic is not None:
            period, zeros = periodic
            turns = attempt((high - low) / period, sp.ceiling)
            if turns is None or not turns.is_Integer or turns * len(zeros) > _ZEROS:
                return None
            first = attempt(low / period, sp.floor)
            if first is None or not first.is_Integer:
                return None
            moved = [
                sp.expand(zero + (first + turn) * period)
                for zero in zeros
                for turn in range(int(turns) + 1)
            ]
            within_them = [inside.contains(zero) for zero in moved]
            if not all(there in (sp.true, sp.false) for there in within_them):
                return None
            return {zero for zero, there in zip(moved, within_them) if there is sp.true}
        if _linear_in_one_wave(factor, variable) is None:
            return None
    found = attempt(
        sp.Eq(factor, 0, evaluate=False), lambda r: sp.solveset(r, variable, inside)
    )
    if found is sp.S.EmptySet:
        return set()
    return set(found) if isinstance(found, sp.FiniteSet) else None


# SymPy issue, partly fixed in 1.15.0rc3: solveset misses solutions of relations in waves.
# Still in 1.15.0rc3, `solveset(sin(t) < 0, t, Interval.open(7, 20))` is empty, as is that
# on any interval past the first period, and so is `solveset(Eq(2*sin(t/2) + sin(2*t)/3,
# 0), t, Interval.open(pi/2, 3*pi))`, though `2*pi` solves it. In 1.14 an equation in
# several waves has no solutions on `Interval.open(0, oo)` either.
def zeros_in_a_period(
    expression: sp.Basic, variable: sp.Basic
) -> tuple[sp.Basic, list[sp.Basic]] | None:
    """A period `T` of the expression and its zeros from 0 up to, but without, `T`, in
    increasing order, or None unless it is a rational function of sines, cosines and
    tangents of linear arguments with commensurable slopes, and as many zeros are found
    as there are.

    With `u = TAN(w*x/2)`, for a `w` every slope is a multiple of, the expression is a
    rational function of `u`, whose real zeros a Sturm sequence counts. The one other zero
    there may be is where `u` is infinite.
    """
    found = within(
        budget.DECIDING,
        lambda: attempt(expression, lambda e: _zeros(e, variable)),
    )
    if not found:
        return None
    period, *zeros = found
    return period, zeros


# A sign check and the cuts of several intervals can need the very same
# period. Remember its immutable list for this command, inside the budget so
# that an interrupted search doesn't count as having found no answer.
@cacheit
def _zeros(expression: sp.Basic, variable: sp.Basic) -> sp.Tuple:
    return sp.Tuple(*_counted_zeros(expression, variable))


def _counted_zeros(expression: sp.Basic, variable: sp.Basic) -> list[sp.Basic]:
    """The period and the zeros of `zeros_in_a_period`, or none of them."""
    waves = [
        wave for wave in expression.atoms(TrigonometricFunction) if wave.has(variable)
    ]
    if not waves or not all(
        isinstance(wave, (sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc))
        and wave.args[0].is_polynomial(variable)
        and sp.degree(wave.args[0], variable) == 1
        for wave in waves
    ):
        return []
    slopes = {wave: sp.Poly(wave.args[0], variable).LC() for wave in waves}
    first = slopes[waves[0]]
    ratios = [sp.cancel(slope / first) for slope in slopes.values()]
    if not (first.is_number and first.is_extended_real) or not all(
        ratio.is_Rational for ratio in ratios
    ):
        return []
    unit = sp.Abs(first) * sp.Rational(
        gcd(*(abs(ratio.p) for ratio in ratios)), lcm(*(ratio.q for ratio in ratios))
    )
    period = 2 * sp.pi / unit
    # The zeros of the unshifted waves are known in order.
    if (
        expression.func in (sp.sin, sp.cos, sp.tan, sp.cot)
        and expression.args[0] == unit * variable
    ):
        if expression.func in (sp.sin, sp.tan):
            return [period, sp.S.Zero, period / 2]
        return [period, period / 4, 3 * period / 4]
    count = _number_of_zeros(expression, variable, unit)
    if count is None:
        return []
    if not count:
        return [period]
    found = attempt(
        sp.Eq(expression, 0, evaluate=False),
        lambda r: sp.solveset(r, variable, sp.Interval.Ropen(0, period)),
    )
    # Where `u` is 0 or infinite, the zero that `solveset` misses most often.
    listed = {
        point
        for point in (sp.S.Zero, period / 2)
        if attempt(expression, lambda e: e.subs(variable, point)) == 0
    }
    if isinstance(found, sp.FiniteSet):
        listed |= set(found)
    zeros = _in_order(listed)
    if zeros is None or len(zeros) != count:
        return []
    return [period, *zeros]


def _number_of_zeros(
    expression: sp.Basic, variable: sp.Basic, unit: sp.Basic
) -> int | None:
    """How many zeros the expression has in each period of `2*pi/unit`, or None."""
    linear = _linear_in_one_wave(expression, variable)
    if linear is not None and isinstance(linear[0], (sp.sin, sp.cos)):
        # `SIN(u) = c` with any real number `c`.
        room = 1 - linear[1] ** 2
        if room.is_zero:
            return 1
        if room.is_positive or room.is_negative:
            return 2 if room.is_positive else 0
        return None
    angle, half = sp.Dummy("a", real=True), sp.Dummy("u", real=True)
    written = expression.replace(
        lambda e: isinstance(e, (sp.tan, sp.cot, sp.sec, sp.csc)) and e.has(variable),
        lambda e: {
            sp.tan: sp.sin(e.args[0]) / sp.cos(e.args[0]),
            sp.cot: sp.cos(e.args[0]) / sp.sin(e.args[0]),
            sp.sec: 1 / sp.cos(e.args[0]),
            sp.csc: 1 / sp.sin(e.args[0]),
        }[e.func],
    )
    written = written.replace(
        lambda e: isinstance(e, (sp.sin, sp.cos)) and e.has(variable),
        lambda e: sp.expand_trig(
            e.func(sp.expand(e.args[0].subs(variable, angle / unit)))
        ),
    )
    written = written.subs(
        {
            sp.sin(angle): 2 * half / (1 + half**2),
            sp.cos(angle): (1 - half**2) / (1 + half**2),
        }
    )
    if written.free_symbols != {half} or not written.is_rational_function(half):
        return None
    top, bottom = sp.fraction(sp.cancel(sp.together(written), extension=True))
    polynomial = sp.Poly(top, half, extension=True)
    domain = polynomial.domain
    if not (domain.is_ZZ or domain.is_QQ or domain.is_Algebraic) or polynomial.is_zero:
        return None
    at_infinity = int(bool(polynomial.degree() < sp.degree(bottom, half)))
    if polynomial.degree() == 0:
        return at_infinity
    leading = [(part.LC(), part.degree()) for part in sp.sturm(polynomial.to_field())]
    if not all(lead.is_positive or lead.is_negative for lead, _ in leading):
        return None
    above = [bool(lead.is_positive) for lead, _ in leading]
    below = [sign == (degree % 2 == 0) for sign, (_, degree) in zip(above, leading)]
    changes = [
        sum(one != other for one, other in zip(signs, signs[1:]))
        for signs in (below, above)
    ]
    return changes[0] - changes[1] + at_infinity


def _linear_in_one_wave(
    expression: sp.Basic, variable: sp.Basic
) -> tuple[sp.Basic, sp.Basic] | None:
    """The wave and the number it equals at a zero of an expression that is a number times
    the wave plus a number, or None for any other."""
    waves = [
        wave for wave in expression.atoms(TrigonometricFunction) if wave.has(variable)
    ]
    if len(waves) != 1:
        return None
    (wave,) = waves
    held = sp.Dummy("w")
    written = sp.expand(expression.xreplace({wave: held}))
    slope = sp.diff(written, held)
    rest = written - slope * held
    if not (slope.is_number and slope.is_zero is False and sp.expand(rest).is_number):
        return None
    level = -sp.expand(rest) / slope
    return (wave, level) if level.is_extended_real else None


def _in_order(points: set[sp.Basic]) -> list[sp.Basic] | None:
    """Numbers in increasing order, or None if two can't be told apart."""
    try:
        ordered = sorted(points)
    except TypeError:
        return None
    if all((right - left).is_positive for left, right in zip(ordered, ordered[1:])):
        return ordered
    return None
