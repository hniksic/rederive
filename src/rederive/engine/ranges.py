"""The values an expression takes, by interval arithmetic.

`range_of` bounds the values of an expression where each of its variables takes the
values of a given interval, or those its assumptions allow: `x^2 - 1` lies in
`[-1, inf)` for real `x`, and in `(-1, 0)` for `x` in `(0, 1)`. The bound may be wider
than the true range but never narrower, so what it shows of the sign holds.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import sympy as sp

__all__ = ["WHOLE_LINE", "Range", "range_of", "true"]


@dataclass(frozen=True)
class Range:
    """An interval of the extended reals, each end open or closed.

    An infinite end is always open. An end is closed only if the value is known to be
    reached. Wrongly marking a reached end open could decide `ABS(x) < 1` over `[-1,
    1]`, while wrongly marking one closed merely leaves a strict question undecided.
    """

    low: sp.Basic
    high: sp.Basic
    low_open: bool = True
    high_open: bool = True

    @property
    def signs(self) -> frozenset[int]:
        """The signs, of -1, 0 and 1, that values in this interval may have."""
        signs = {-1, 0, 1}
        low, high = _side(self.low), _side(self.high)
        if low == 1 or (low == 0 and self.low_open):
            signs -= {-1, 0}
        elif low == 0:
            signs.discard(-1)
        if high == -1 or (high == 0 and self.high_open):
            signs -= {0, 1}
        elif high == 0:
            signs.discard(1)
        return frozenset(signs)


WHOLE_LINE = Range(sp.S.NegativeInfinity, sp.S.Infinity)


def true(relation: sp.Basic) -> bool:
    """Whether a comparison of two numbers came out true, rather than false or
    undecided."""
    return relation is sp.true


def _side(end: sp.Basic) -> int | None:
    """The sign of the end of an interval, a number or an infinity, where a comparison
    with zero decides it."""
    if end is sp.S.Infinity:
        return 1
    if end is sp.S.NegativeInfinity:
        return -1
    if end.is_Rational:
        return (end.p > 0) - (end.p < 0)
    if true(end > 0):
        return 1
    if true(end < 0):
        return -1
    return 0 if end == 0 else None


def _below(value: sp.Basic, bound: sp.Basic) -> bool | None:
    """Whether the number or infinity `value` is less than `bound`, where a comparison
    decides it."""
    if value == bound:
        return False
    if value is sp.S.NegativeInfinity or bound is sp.S.Infinity:
        return True
    if value is sp.S.Infinity or bound is sp.S.NegativeInfinity:
        return False
    if value.is_Rational and bound.is_Rational:
        return bool(value < bound)
    smaller = value < bound
    return True if smaller is sp.true else False if smaller is sp.false else None


def range_of(expression: sp.Basic, ranges: dict[sp.Symbol, Range]) -> Range | None:
    """The values `expression` takes where its variables take theirs, or None.

    Interval arithmetic over sums, products, powers and monotone functions. The result
    may be wider than the true range (`x - x` over `(0, 1)` gives `(-1, 1)`) but never
    narrower, so sign conclusions hold. Unsupported expressions and variables not
    known real have no range.
    """
    if expression.is_number:
        if expression in (sp.oo, -sp.oo):
            return Range(expression, expression)
        if expression.is_extended_real is not True or expression.is_finite is not True:
            return None
        return Range(expression, expression, False, False)
    if isinstance(expression, sp.Symbol):
        # A placeholder for a sealed kernel (see `sealing.Sealed`) takes its kernel's
        # values.
        kernel = getattr(expression, "kernel", None)
        if kernel is not None:
            return range_of(kernel, ranges)
        return ranges.get(expression) or _assumed(expression)
    if isinstance(expression, sp.Add):
        return _fold(expression.args, ranges, _sum)
    if isinstance(expression, sp.Mul):
        return _fold(expression.args, ranges, _product)
    if isinstance(expression, sp.Pow):
        return _power(expression, ranges)
    if isinstance(expression, (sp.sin, sp.cos)):
        inner = range_of(expression.args[0], ranges)
        if inner is None:
            return None
        return _wave(inner, isinstance(expression, sp.cos))
    if isinstance(expression, sp.cosh):
        # Even, and increasing in the size of its argument.
        inner = range_of(expression.args[0], ranges)
        size = None if inner is None else _magnitude(inner)
        return None if size is None else _image(size, sp.cosh, increasing=True)
    rule = _MONOTONE.get(type(expression))
    if rule is None or len(expression.args) != 1:
        return None
    inner = range_of(expression.args[0], ranges)
    return None if inner is None else rule(inner)


#: The most turning points of a sine counted over a range; past two, it covers [-1, 1].
_TURNS = 2


def _wave(reach: Range, cosine: bool) -> Range:
    """The values of the sine, or cosine, over a range of angles.

    The extremes are at the ends or at the turning points `pi/2 + k*pi` strictly
    between them, where the sine is `(-1)^k`. So `SIN(t)` over `(0, pi)` is in `(0, 1]`.
    The cosine is the sine a quarter turn on. An unbounded range, or one whose turning
    points can't be located, gives `[-1, 1]`.
    """
    whole = Range(sp.S.NegativeOne, sp.S.One, False, False)
    shift = sp.pi / 2 if cosine else sp.S.Zero
    low, high = reach.low + shift, reach.high + shift
    if not (low.is_finite and high.is_finite):
        return whole
    first = sp.ceiling((low - sp.pi / 2) / sp.pi)
    last = sp.floor((high - sp.pi / 2) / sp.pi)
    if not (first.is_Integer and last.is_Integer):
        return whole
    if last - first >= _TURNS:
        return whole
    candidates = [(sp.sin(low), not reach.low_open), (sp.sin(high), not reach.high_open)]
    for turn in range(int(first), int(last) + 1):
        point = sp.pi / 2 + turn * sp.pi
        if true(point > low) and true(point < high):
            candidates.append((sp.S.NegativeOne**turn, True))
        elif point != low and point != high:
            return whole
    return _hull(candidates) or whole


def _assumed(symbol: sp.Symbol) -> Range | None:
    """The range implied by an undeclared symbol's assumptions."""
    if symbol.is_extended_real is not True:
        return None
    if symbol.is_positive:
        return Range(sp.S.Zero, sp.S.Infinity)
    if symbol.is_nonnegative:
        return Range(sp.S.Zero, sp.S.Infinity, False)
    if symbol.is_negative:
        return Range(sp.S.NegativeInfinity, sp.S.Zero)
    if symbol.is_nonpositive:
        return Range(sp.S.NegativeInfinity, sp.S.Zero, True, False)
    return WHOLE_LINE


def _fold(
    args: tuple[sp.Basic, ...],
    ranges: dict[sp.Symbol, Range],
    combine: Callable[[Range, Range], Range | None],
) -> Range | None:
    total: Range | None = None
    for arg in args:
        reach = range_of(arg, ranges)
        if reach is None:
            return None
        total = reach if total is None else combine(total, reach)
        if total is None:
            return None
    return total


def _sum(a: Range, b: Range) -> Range | None:
    low, high = a.low + b.low, a.high + b.high
    if low is sp.nan or high is sp.nan:
        return None
    return Range(low, high, a.low_open or b.low_open, a.high_open or b.high_open)


def _product(a: Range, b: Range) -> Range | None:
    """The hull of the endpoint products. An end is reached if both factors' ends are,
    or one is a reached zero. Infinity times zero is taken as zero, the needed limit.

    Infinity times a number whose sign is not known has no place on the line, and there
    is then no range. Sympy leaves such a product standing, `oo*u` for `u = (-1 +
    SQRT(3)*#i)^(-3/2)`, which is -SQRT(2)/4, and takes it for positive all the same.
    """
    candidates = []
    for x, x_open in ((a.low, a.low_open), (a.high, a.high_open)):
        for y, y_open in ((b.low, b.low_open), (b.high, b.high_open)):
            value = sp.S.Zero if x.is_zero or y.is_zero else x * y
            if value is sp.nan or not (value.is_finite or value in (sp.oo, -sp.oo)):
                return None
            reached = (not x_open and not y_open) or (
                (x.is_zero and not x_open) or (y.is_zero and not y_open)
            )
            candidates.append((value, reached and value.is_finite))
    return _hull(candidates)


def _hull(candidates: list[tuple[sp.Basic, bool]]) -> Range | None:
    """The interval from the least to the greatest value, each end closed if some
    candidate at it is reached."""
    values = [value for value, _ in candidates]
    low = _extreme(values, least=True)
    high = _extreme(values, least=False)
    if low is None or high is None:
        return None
    return Range(
        low,
        high,
        not any(reached for value, reached in candidates if value == low),
        not any(reached for value, reached in candidates if value == high),
    )


def _extreme(values: list[sp.Basic], least: bool) -> sp.Basic | None:
    best = values[0]
    for value in values[1:]:
        smaller = _below(value, best)
        if smaller is None:
            return None
        if smaller == least and value != best:
            best = value
    return best


def _power(expression: sp.Pow, ranges: dict[sp.Symbol, Range]) -> Range | None:
    base, exponent = expression.args
    if exponent.is_number:
        reach = range_of(base, ranges)
        if reach is None:
            return None
        return _to_power(reach, exponent)
    # A positive base to a variable power: rewrite as an exponential.
    if base.is_number and base.is_positive:
        return range_of(sp.exp(exponent * sp.log(base), evaluate=False), ranges)
    return None


def _to_power(reach: Range, exponent: sp.Basic) -> Range | None:
    if exponent.is_zero:
        return Range(sp.S.One, sp.S.One, False, False)
    if exponent.is_Integer and exponent.is_positive:
        return _monotone_power(reach, exponent)
    if exponent.is_Integer and exponent.is_negative:
        raised = _monotone_power(reach, -exponent)
        return None if raised is None else _reciprocal(raised)
    if exponent.is_extended_real and true(reach.low >= 0):
        # Fractional powers only of a nonnegative base: increasing for a positive
        # exponent, decreasing for a negative one.
        if exponent.is_positive:
            return _image(reach, lambda v: v**exponent, increasing=True)
        if true(reach.low > 0) or reach.low_open:
            return _image(reach, lambda v: _inverse(v**-exponent), increasing=False)
    return None


def _monotone_power(reach: Range, n: sp.Integer) -> Range | None:
    def raised(v: sp.Basic) -> sp.Basic:
        return v**n

    if n.is_odd or true(reach.low >= 0):
        return _image(reach, raised, increasing=True)
    if true(reach.high <= 0):
        return _image(reach, raised, increasing=False)
    low, high = raised(reach.low), raised(reach.high)
    return _hull(
        [(sp.S.Zero, True), (low, not reach.low_open), (high, not reach.high_open)]
    )


def _reciprocal(reach: Range) -> Range | None:
    """`1/u` over a range on one side of zero; an open zero end goes to infinity."""
    if true(reach.low > 0) or (reach.low_open and true(reach.low >= 0)):
        return _image(reach, _inverse, increasing=False)
    if true(reach.high < 0) or (reach.high_open and true(reach.high <= 0)):
        return _image(reach, lambda v: -_inverse(-v), increasing=False)
    return None


def _inverse(value: sp.Basic) -> sp.Basic:
    """`1/v` for nonnegative `v`, with zero approached from above."""
    if value.is_zero:
        return sp.S.Infinity
    return sp.S.Zero if value.is_infinite else 1 / value


def _image(
    reach: Range, function: Callable[[sp.Basic], sp.Basic], increasing: bool
) -> Range | None:
    """The image of the range under a function monotone over it, mapping ends to ends.
    Infinite image ends are open."""
    low, high = function(reach.low), function(reach.high)
    if not (low.is_extended_real and high.is_extended_real):
        return None
    low_open = reach.low_open or not low.is_finite
    high_open = reach.high_open or not high.is_finite
    if increasing:
        return Range(low, high, low_open, high_open)
    return Range(high, low, high_open, low_open)


def _over(lowest: sp.Basic, function: Callable[[sp.Basic], sp.Basic]):
    """A `_MONOTONE` rule for an increasing function defined from `lowest` up."""

    def rule(reach: Range) -> Range | None:
        if not true(reach.low >= lowest):
            return None
        return _image(reach, function, increasing=True)

    return rule


def _within(low: sp.Basic, high: sp.Basic, function, increasing: bool):
    """A `_MONOTONE` rule for a monotone function defined between `low` and `high`."""

    def rule(reach: Range) -> Range | None:
        if not (true(reach.low >= low) and true(reach.high <= high)):
            return None
        return _image(reach, function, increasing)

    return rule


def _everywhere(function: Callable[[sp.Basic], sp.Basic]):
    """A `_MONOTONE` rule for an increasing function defined everywhere."""
    return lambda reach: _image(reach, function, increasing=True)


def _magnitude(reach: Range) -> Range | None:
    if true(reach.low >= 0):
        return reach
    if true(reach.high <= 0):
        return Range(-reach.high, -reach.low, reach.high_open, reach.low_open)
    return _hull(
        [
            (sp.S.Zero, True),
            (-reach.low, not reach.low_open),
            (reach.high, not reach.high_open),
        ]
    )


#: Functions whose range is computed from their argument's range, with their rules.
_MONOTONE: dict[type, Callable[[Range], Range | None]] = {
    sp.Abs: _magnitude,
    sp.exp: _everywhere(sp.exp),
    sp.log: _over(sp.S.Zero, lambda v: -sp.oo if v.is_zero else sp.log(v)),
    sp.atan: _everywhere(sp.atan),
    sp.sinh: _everywhere(sp.sinh),
    sp.tanh: _everywhere(sp.tanh),
    sp.asinh: _everywhere(sp.asinh),
    sp.asin: _within(sp.S.NegativeOne, sp.S.One, sp.asin, increasing=True),
    sp.acos: _within(sp.S.NegativeOne, sp.S.One, sp.acos, increasing=False),
}
