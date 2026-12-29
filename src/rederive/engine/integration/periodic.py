"""Integrals over an infinite range of integrands that break in every period.

Sympy writes the antiderivative of a step function as it is near the origin, so over a
range where the steps go on forever its answer counts only the first few of them. Here
such an integral is summed over the periods, the integral over each computed between its
jumps. `breaks_endlessly` in `definite` tells the integrands this is for.
"""

from __future__ import annotations

from math import gcd, lcm

import sympy as sp

# Import the modules rather than their names, since they import from this one.
from rederive.engine.integration import definite, indefinite
from rederive.engine.integration.proof import Stretch
from rederive.engine.reach import expands_within_reach, manageable
from rederive.engine.rewriting import attempt

__all__ = ["over_the_periods"]

#: The most periods of one function in the common period, and the highest power of the
#: number of the period that the sum is taken of.
_PERIODS = 12
_POWERS = 8

#: The functions with a period of their own, and those it is `pi` of, not `2*pi`.
_WAVES = (sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc)
_HALF_WAVES = (sp.tan, sp.cot)
_ROUNDING = (sp.floor, sp.ceiling, sp.frac)


def over_the_periods(head: sp.Basic) -> sp.Basic | None:
    """A definite integral over an infinite range, of exponentials times functions that
    break in every period, as a sum over the periods, or None.

    `INT(#e^(-t)*ABS(SIN(t)), t, 0, inf)` is `1/(1 - #e^(-pi))` times the integral from
    0 to `pi`; see `_from` for the sum. A range infinite below is reflected, one
    infinite on both sides is taken in halves, and where steps of polynomials break
    finitely often besides, the range is cut at those breaks.
    """
    variable, low, high = head.limits[0]
    if variable.is_real is not True or low.has(variable) or high.has(variable):
        return None
    sign = 1
    if low is sp.oo or high is -sp.oo:
        low, high, sign = high, low, -1
    parts = []
    if high is sp.oo:
        parts.append((head.function, sp.S.Zero if low is -sp.oo else low))
    if low is -sp.oo:
        reflected = attempt(head.function, lambda f: f.subs(variable, -variable))
        if reflected is None:
            return None
        parts.append((reflected, sp.S.Zero if high is sp.oo else -high))
    if not parts:
        return None
    values = []
    for integrand, start in parts:
        if not (start.is_extended_real and start.is_finite):
            return None
        value = _past_the_single_breaks(integrand, variable, start)
        if value is None:
            return None
        values.append(value)
    total = sign * sp.Add(*(value for value, _ in values))
    if total is sp.nan:
        return None
    conditions = {condition for _, condition in values} - {sp.true}
    if not conditions:
        return total
    if len(conditions) > 1 or total.is_infinite:
        return None
    return sp.Piecewise((total, conditions.pop()), (head, sp.true))


#: The value of an integral and the condition it holds under.
_Value = tuple[sp.Basic, sp.Basic]


def _past_the_single_breaks(
    integrand: sp.Basic, variable: sp.Basic, start: sp.Basic
) -> _Value | None:
    """The integral from `start` to infinity: between the zeros of the polynomials in
    its steps, and from the last of them on, where those steps are constant, over the
    periods."""
    steps = [
        step
        for step in integrand.atoms(sp.Abs, sp.sign, sp.Heaviside)
        if step.has(variable) and step.args[0].is_polynomial(variable)
    ]
    total = sp.S.Zero
    if steps:
        if not start.is_number:
            return None
        breaks: set[sp.Basic] = set()
        for step in steps:
            found = definite.jumps_between(step, variable, start, sp.oo)
            if found is None:
                return None
            breaks |= found
        points = definite.in_increasing_order(breaks | {start})
        if points is None:
            return None
        for left, right in zip(points, points[1:]):
            part = indefinite.integral(sp.Integral(integrand, (variable, left, right)))
            if part.has(sp.Integral) or part.is_finite is not True:
                return None
            total += part
        start = points[-1]
        held = {step: definite.held_at(step, variable, start + 1) for step in steps}
        if None in held.values():
            return None
        integrand = integrand.xreplace(held)
    value = _from(integrand, variable, start)
    return None if value is None else (total + value[0], value[1])


def _from(
    integrand: sp.Basic, variable: sp.Basic, start: sp.Basic
) -> _Value | None:
    """The integral of `integrand` from `start` to infinity as a sum over the periods, or
    None.

    The integrand is a sum of `#e^(-p*x)*h(x)`, one for each rate `p`. Where a shift of
    `x` by `k` periods `T` makes `h` a polynomial in `k` with coefficients `g_j(x)`, as
    it makes `x*ABS(SIN(x))` or a floor, the integral over the `k`-th period is the sum
    of `q^k*k^j*G_j`, with `q = #e^(-p*T)` and `G_j` the integral of `#e^(-p*x)*g_j`
    over the first. For a positive `p` the sums over `k` converge, and so does the
    integral, what it gains within the `k`-th period tending to 0 with `q^k*k^j`.
    """
    terms = sp.Add.make_args(integrand)
    rates: dict[sp.Basic, list[sp.Basic]] = {}
    for term in terms:
        rate, rest = _rate(term, variable)
        rates.setdefault(rate, []).append(rest)
    if set(rates) == {sp.S.Zero}:
        return _by_the_mean(integrand, variable, start)
    total, conditions = sp.S.Zero, set()
    for rate, parts in rates.items():
        decay = rate
        if not rate.is_positive:
            # Of an unknown sign, taken as positive, and the answer only where it is.
            if rate.is_number or rate.is_extended_real is not True:
                return None
            if rate.is_nonpositive:
                return None
            conditions.add(sp.StrictGreaterThan(rate, 0))
            decay = sp.Dummy("p", positive=True)
        value = _summed(sp.Add(*parts), decay, variable, start)
        if value is None:
            return None
        total += value.subs(decay, rate)
    if len(conditions) > 1:
        return None
    return total, conditions.pop() if conditions else sp.true


def _rate(term: sp.Basic, variable: sp.Basic) -> tuple[sp.Basic, sp.Basic]:
    """`p` and `h` for a `term` that is `#e^(-p*x)*h(x)`, with the exponentials of
    linear functions of `x` in `p`."""
    rate, rest = sp.S.Zero, []
    for factor in sp.Mul.make_args(term):
        base, exponent = factor.as_base_exp()
        if base.is_positive and not base.has(variable) and exponent.has(variable):
            exponent = sp.expand(exponent)
            slope = exponent.coeff(variable)
            if not slope.has(variable):
                rate -= slope * sp.log(base)
                factor = base ** (exponent - slope * variable)
        rest.append(factor)
    return sp.expand(rate), sp.Mul(*rest)


def _slope(expression: sp.Basic, variable: sp.Basic) -> sp.Basic | None:
    """The slope of an expression linear in the variable, or None."""
    if expression.is_polynomial(variable) is not True:
        return None
    polynomial = sp.Poly(expression, variable)
    return polynomial.LC() if polynomial.degree() == 1 else None


def _summed(
    function: sp.Basic, rate: sp.Basic, variable: sp.Basic, start: sp.Basic
) -> sp.Basic | None:
    """The integral of `#e^(-rate*x)*function` from `start` to infinity for a positive
    `rate`, or None; see `_from`."""
    found = _period(function, variable)
    if found is None:
        return None
    period, coefficients = found
    total = sp.S.Zero
    ratio = sp.Dummy("q")
    # The sum of `k^j*q^k` over every `k >= 0`, for `j` from 0 up.
    series = 1 / (1 - ratio)
    for coefficient in coefficients:
        if coefficient != 0:
            constant, rest = coefficient.as_independent(variable, as_Add=False)
            over_one = constant * indefinite.integral(
                sp.Integral(
                    sp.exp(-rate * variable) * rest, (variable, start, start + period)
                )
            )
            if over_one.has(sp.Integral, sp.Piecewise) or (
                over_one.is_finite is False or over_one.has(sp.oo, sp.zoo, sp.nan)
            ):
                return None
            total += over_one * series.subs(ratio, sp.exp(-rate * period))
        series = sp.cancel(ratio * sp.diff(series, ratio))
    return _cancelled(total, rate * period)


def _cancelled(total: sp.Basic, exponent: sp.Basic) -> sp.Basic:
    """A sum over the periods over one denominator and cancelled, with the exponentials
    of rational multiples of `exponent` as powers of one of them, so that `(10 -
    10*#e^(-pi/10))/(1 - #e^(-pi/5))` is `10/(1 + #e^(-pi/10))`."""
    shares = {}
    for power in total.atoms(sp.exp):
        share = attempt(power.args[0] / exponent, sp.cancel)
        if share is not None and share.is_Rational:
            shares[power] = share
    if not shares:
        return total
    unit = sp.Integer(lcm(*(share.q for share in shares.values())))
    # Clearing rate denominators can make even two monomials far apart.
    if any(abs(share * unit) > 2048 for share in shares.values()):
        return total
    root = sp.Dummy("r", positive=True)
    written = total.xreplace(
        {power: root ** (-share * unit) for power, share in shares.items()}
    )
    if not all(
        manageable(part) for part in sp.fraction(sp.together(written))
    ):
        return total
    spellings = [
        attempt(written, lambda w: sp.factor_terms(sp.cancel(w))),
        attempt(written, sp.factor),
    ]
    cancelled = min(
        (spelling for spelling in spellings if spelling is not None),
        key=sp.count_ops,
        default=written,
    )
    return cancelled.subs(root, sp.exp(-exponent / unit))


def _period(
    function: sp.Basic, variable: sp.Basic
) -> tuple[sp.Basic, list[sp.Basic]] | None:
    """A period `T`, and the coefficients of the powers of `k`, from the zeroth up, in
    `function` shifted by `k*T` for every integer `k`, or None if it isn't such a
    polynomial in `k` or nothing in it is periodic."""
    single = set()
    for part in function.atoms(*_WAVES, *_ROUNDING):
        slope = _slope(part.args[0], variable)
        if slope is None:
            continue
        if not (slope.is_number and slope.is_extended_real):
            return None
        if isinstance(part, _ROUNDING):
            single.add(1 / sp.Abs(slope))
        elif isinstance(part, _HALF_WAVES):
            single.add(sp.pi / sp.Abs(slope))
        else:
            single.add(2 * sp.pi / sp.Abs(slope))
    if not single:
        return None
    first, *others = sp.ordered(single)
    ratios = [sp.S.One]
    for other in others:
        ratio = attempt(other / first, sp.cancel)
        if ratio is None or not ratio.is_Rational:
            return None
        ratios.append(ratio)
    multiple = sp.Rational(
        lcm(*(ratio.p for ratio in ratios)), gcd(*(ratio.q for ratio in ratios))
    )
    if any(multiple / ratio > _PERIODS for ratio in ratios):
        return None
    period = multiple * first
    # A wave that changes sign over half of its period has half the period in `ABS`, and a
    # power of -1 has twice the period of the floor in its exponent.
    for candidate in (period / 2, period, 2 * period):
        found = _shifted_coefficients(function, variable, candidate)
        if found is not None:
            return candidate, found
    return None


def _shifted_coefficients(
    function: sp.Basic, variable: sp.Basic, period: sp.Basic
) -> list[sp.Basic] | None:
    """The coefficients `_period` gives for a period, or None."""
    index = sp.Dummy("k", integer=True)
    even, odd = (
        attempt(function, lambda f: _shifted(f, variable, period, index, parity))
        for parity in (1, -1)
    )
    if even is None or odd is None:
        return None
    if even != odd and sp.expand(even - odd) != 0:
        return None
    if not even.has(index):
        return [even]
    if even.is_polynomial(index) is not True or not expands_within_reach(even):
        return None
    coefficients = sp.Poly(even, index).all_coeffs()[::-1]
    return coefficients if len(coefficients) <= _POWERS + 1 else None


def _shifted(
    expression: sp.Basic,
    variable: sp.Basic,
    period: sp.Basic,
    index: sp.Basic,
    parity: int,
) -> sp.Basic | None:
    """`expression` with the variable moved up by `index` times `period`, for an `index`
    even or odd as `parity` is 1 or -1, or None where that isn't simply written."""
    if not expression.has(variable):
        return expression
    if expression == variable:
        return variable + index * period

    def turns(argument: sp.Basic) -> sp.Basic | None:
        slope = _slope(argument, variable)
        return None if slope is None else sp.cancel(slope * period)

    if isinstance(expression, _ROUNDING):
        turn = turns(expression.args[0])
        if turn is not None:
            if not turn.is_Integer:
                return None
            return expression + (0 if isinstance(expression, sp.frac) else turn * index)
    if isinstance(expression, _WAVES):
        turn = turns(expression.args[0])
        if turn is not None:
            halves = sp.cancel(turn / sp.pi)
            if not halves.is_Integer:
                return None
            if halves.is_even or isinstance(expression, _HALF_WAVES):
                return expression
            return parity * expression
    if isinstance(expression, sp.Pow) and expression.base == -1:
        moved = _shifted(expression.exp, variable, period, index, parity)
        if moved is None:
            return None
        step = sp.expand(moved - expression.exp).coeff(index)
        if not step.is_Integer or sp.expand(moved - expression.exp - step * index) != 0:
            return None
        return expression if step.is_even else parity * expression
    parts = [
        _shifted(part, variable, period, index, parity) for part in expression.args
    ]
    if None in parts:
        return None
    if not isinstance(expression, (sp.Add, sp.Mul, sp.Pow)):
        # What cancels in the argument, as in `x - FLOOR(x)`.
        parts = [sp.expand(part) if part.has(index) else part for part in parts]
        parts = [
            old
            if isinstance(new, sp.Expr) and old != new and sp.expand(new - old) == 0
            else new
            for old, new in zip(expression.args, parts)
        ]
    return expression.func(*parts)


def _by_the_mean(
    integrand: sp.Basic, variable: sp.Basic, start: sp.Basic
) -> _Value | None:
    """The infinite integral from `start` of `w(x)*g(x)`, with `g` periodic and the
    integral of `w` infinite, or None.

    With `M` the mean of `g`, it is `M` times the integral of `w` plus that of `w*(g -
    M)`. A `w` built from powers, exponentials and logarithms is monotone from some
    point on. The antiderivative of `g - M` is periodic, so the second integral
    converges by Dirichlet's test where `w` tends to 0, and where `w` tends to another
    number, it stays bounded. So the sum is infinite where `M` isn't 0:
    `INT(STEP(SIN(t))/t, t, 1, inf)`.
    """
    periodic, weight = [], []
    for factor in sp.Mul.make_args(integrand):
        if factor.has(*_WAVES, *_ROUNDING):
            periodic.append(factor)
        else:
            weight.append(factor)
    found = _period(sp.Mul(*periodic), variable)
    if found is None or len(found[1]) != 1:
        return None
    period, (function,) = found
    amplitude = sp.Mul(*weight)
    if any(
        call.has(variable) and not isinstance(call, (sp.exp, sp.log))
        for call in amplitude.atoms(sp.Function)
    ):
        return None
    stretch = Stretch(variable, start, sp.oo)
    if not (stretch.continuous(amplitude) and stretch.real(amplitude)):
        return None
    at_ends = [
        attempt(amplitude, lambda w: sp.limit(w, variable, end, side))
        for end, side in ((start, "+"), (sp.oo, "-"))
    ]
    if None in at_ends or any(end.is_finite is not True for end in at_ends):
        return None
    infinity = definite.end_verdict(amplitude, variable, sp.oo, -1)
    if infinity not in (sp.oo, -sp.oo):
        return None
    mean = indefinite.integral(sp.Integral(function, (variable, 0, period)))
    if mean.has(sp.Integral):
        return None
    if mean.is_positive and mean.is_finite:
        return infinity, sp.true
    if mean.is_negative and mean.is_finite:
        return -infinity, sp.true
    return None
