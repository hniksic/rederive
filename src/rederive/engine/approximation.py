"""Approximate numbers: a short rational for the value at the precision.

Derive's approximate arithmetic is exact arithmetic on approximate numbers, each a
*rational*, one representing the value to the requested precision. π to
six digits is 355/113, which `Notation := Rational` shows; an approximate answer is an
exact value, just different from the one it approximates.

Consequences:

* Numbers that need no digits get none. 5 stays 5 and two thirds stays `2/3`, shown to
  six digits as `0.666666` (truncated, not rounded to `0.666667`).
* A value keeps its displayed digits. `SQRT(3)` is `1.73205`, not the `1.73204` a
  slightly smaller, simpler rational would show.
* Every digit shown is correct. A number is computed as if exactly, with whatever
  working precision that takes, and only then rounded, rather than rounding the pieces
  and letting arithmetic carry their errors. The thousandth power of a root of 12
  written in radicals is 12, not `11.9994`, and `SQRT(10^200 + 1) - 10^100` is
  `5.00000*10^-101`, not 0. Here we deliberately deviate from Derive, which rounds the
  pieces and answers `12 - 0.000430980*#i` and 0.
* That holds within one step of a computation. Between steps (iterates, the running
  total of a sum, the value a defined function returns) values are rounded to
  working precision, as Derive's floating point does, so iterations stay numeric;
  see `carried`.

Deviation from the manual: 3.8 p.46 relies on the two fractions in `SQRT(3422357/2313
- 1140443/771)` being rounded before subtraction, so Approximate mode falls short of
the exact 2/3 that Mixed mode reaches. Both are ratios of integers, so neither is
rounded here and both modes give 2/3. Rounding every step doesn't reproduce the
manual's digits either; its 0.666622 reflects binary floating point. `test_manual`
documents this.

"To the requested precision" is a tolerance one digit tighter than the digits shown.
The looser reading (the simplest rational with the same displayed digits) allows an
error of a whole unit in the last digit and picks the coarsest such value, which is
the worst choice for further exact arithmetic. With it, `SQRT(1000003) -
SQRT(1000002)` would give 0: both roots display `1000.00`, the simplest rational
displaying that is 1000, and a difference of about 0.0005 vanishes. The guard digit
keeps substituted values close enough for cancellations to stay meaningful.

`approximated` applies this rule to every number in an expression that needs digits.
Each number is the largest numeric subexpression: in `x*SQRT(2) + pi` these are
`SQRT(2)` and `pi`, and in `x + SQRT(3) - SQRT(2)` the difference of the roots.

The rational is the first continued-fraction convergent of the value inside the
tolerance, except where a computed value's convergent would end its digits early (see
`simplest`). Convergents are the best approximations for their size: π gives 355/113
not because the tolerance is coarse but because 355/113 is an unusually good
approximation for its denominator.

Derive's answers can be seen as ratios: `VECTOR(APPROX(u, d), u, [...])` under
Rational notation prints them so. Derive 6.10 selects a convergent by counting
hexadecimal digits (see `_rounded_draw` in `to_sympy`, where seeded draws need that
exact choice). It stops at the first crossing of the size limit, so it can keep
583/4827 for 16171814/133895929 at six digits even though the next convergent,
676/5597, is closer and the same size. It can even show a digit the value doesn't
have, `3.141592652` for `APPROX(3.141592653, 10)`. Rederive's general approximation
uses the tolerance above, so the two can differ in their last digits. Derive's
irrationals add the error of its own evaluation: its SQRT(10001) at six digits is
180109/1801, though 20001/200 is a convergent about 21 times nearer.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterable, Iterator, Sequence, Set
from contextlib import contextmanager
from contextvars import ContextVar
from decimal import Decimal
from fractions import Fraction
from itertools import pairwise
from typing import ParamSpec, TypeVar

import mpmath
import sympy as sp
from sympy.core.relational import Relational
from sympy.functions.elementary.trigonometric import TrigonometricFunction

from rederive.engine import elementary  # noqa: F401 (replaces evaluations of sympy)
from rederive.engine.context import Context, Precision
from rederive.engine.notation import exponent
from rederive.engine.reach import manageable
from rederive.engine.vectors import Vector

__all__ = [
    "GUARD",
    "approximated",
    "approximation_digits",
    "carried",
    "carried_out",
    "is_approximation",
    "noting_approximations",
    "reapproximated",
    "rescaled",
    "simplest",
    "simplest_rational",
]

#: Extra digits used when evaluating an irrational, so the requested digits are
#: correct rather than rounded.
GUARD = 5

#: Maximum working precision when evaluating a number. Enough for any cancellation
#: short of an exact zero (`SQRT(10^200 + 1) - 10^100` needs about 250), and a hidden
#: zero exhausts it in milliseconds.
MAX_DIGITS = 1000

#: The magnitude, as a power of ten, from which a number is shown in scientific notation
#: rather than with all its integer digits.
_SHOWN_WHOLE = 4


def simplest(value: Fraction, digits: int, cut: bool = True) -> Fraction:
    """The rational representing `value` at `digits` of precision: the first of its
    convergents within the tolerance.

    The result must show the value's own digits, truncated as numbers are shown, or
    rounded. The tolerance alone would allow a simpler rational just below, so typing
    `3.14159` would show `3.14158`, a digit that is neither. So the search interval is
    the tolerance with its lower end raised to the value's truncation, which always
    contains the value. The upper end stays: the tolerance is below a tenth of the last
    digit, so it reaches the next digit only from a value that rounds up to it. There
    the first convergent inside decides: `4.99999` to two digits is 5, as in Derive
    (WUNDER1.MTH, DERIVE User Group Newsletter #22), and `APPROX(0.12399, 3)` is
    `0.124`, while π to twelve digits is 5419351/1725033, `3.14159265358`. Keeping
    below the next digit would make the first two `4.995` and `0.123989`, digits the
    value has at no precision. Derive 6.10 does give `0.123` for the second, from
    46/371; see the module docstring for why its choice isn't followed.

    With `cut` false the whole tolerance is searched, for values computed from
    approximate numbers whose digits aren't meaningful; see `reapproximated`.

    A rational whose digits end within those shown would pass for exact, while the
    value's digits are taken to go on: `simplest_rational` keeps an exact one whose
    digits end, and an evaluation's may end only because its precision does. So a
    convergent that ends early, as 10^-30 does for `SQRT(10^-60 + 10^-100)`, gives way
    to the simplest rational within the tolerance if that one doesn't end:
    1/(10^30 - 10^19 + 10^8), shown as `1.000000000*10^-30`, as in Derive 6.10. A
    short decimal that is itself the simplest stays: `SQRT(1/4 - 10^-40)` is 0.5, also
    as in Derive. Whether a short decimal is a convergent depends on the magnitude, as
    the tolerance is relative: 0.5 is one of every value near it, but 5*10^-16 isn't
    one of 499999999999/10^27, whose first convergent at ten digits is
    1/(2*10^15 + 4000), shown as `4.999999999*10^-16`. Derive 6.10 gives the same
    rational.
    """
    if not value:
        return Fraction(0)
    if value < 0:
        return -simplest(-value, digits, cut)
    # The convergent search only cross-multiplies the interval endpoints.
    # Leave them unreduced unless the search needs a second choice.
    scale = 10 ** (digits + 1)
    denominator = value.denominator * scale
    low = value.numerator * (scale - 1), denominator
    high = value.numerator * (scale + 1), denominator
    if cut:
        shown = _shown(value, digits)
        if shown[0] * denominator > low[0] * shown[1]:
            low = shown
    found = _first_convergent_between(value, low, high)
    ends = _ends_within(found, digits)
    if not ends and found.denominator > 1:
        # A convergent p/q with q > 1 already has the nearest numerator. It is
        # exact or |q*value - p| < 1/q_next < 1/2 for the next denominator q_next.
        return found
    low, high = Fraction(*low), Fraction(*high)
    if ends:
        other = _simplest_between(low, high)
        if not _ends_within(other, digits):
            found = other
    # For integers and substitutes for convergents, pick the nearest numerator
    # that the interval allows. At six digits the interval for 10^7*355/113
    # contains six integers, and 31415929 is the nearest.
    denominator = found.denominator
    nearest = Fraction(round(value * denominator), denominator)
    return nearest if low <= nearest <= high else found


def _last_place(value: Fraction, digits: int) -> int:
    """The power of ten of the last digit shown for a positive value."""
    first = exponent(value)
    last = first - digits + 1
    # Below 10^4 keep at least one digit after the point: 365.92 to three digits
    # shows as 365.9.
    return min(last, -1) if first < _SHOWN_WHOLE else last


def _shown(value: Fraction, digits: int) -> tuple[int, int]:
    """The positive `value` truncated to the digits it is shown with."""
    place = _last_place(value, digits)
    if place < 0:
        scale = 10 ** -place
        return value.numerator * scale // value.denominator, scale
    unit = 10**place
    return value.numerator // (value.denominator * unit) * unit, 1


def _ends_within(value: Fraction, digits: int) -> bool:
    """Whether truncation leaves the positive fraction unchanged."""
    if value.denominator > 1 and value.denominator % 2 and value.denominator % 5:
        return False
    place = _last_place(value, digits)
    if place < 0:
        # In lowest terms only the denominator needs to divide the scale.
        return 10 ** -place % value.denominator == 0
    return value.denominator == 1 and value.numerator % 10**place == 0


def _first_convergent_between(
    value: Fraction, low: tuple[int, int], high: tuple[int, int]
) -> Fraction:
    """The first continued-fraction convergent of the positive `value` between `low`
    and `high`, inclusive, an interval that must contain `value`.

    Convergents are the best approximations for their size, so the first one inside is
    the simplest of them. Derive's approximations are always convergents: in 228
    measured answers of Derive 6.10, none was a semiconvergent, which the simplest
    rational in the interval often is. π to one digit is 22/7 in Derive, while the
    simplest rational showing `3.1` is 19/6.

    The convergents are built from the integer steps of Euclid's algorithm on the
    value's numerator and denominator; the last one is the value itself, which is
    inside.
    """
    top, bottom = value.numerator, value.denominator
    low_top, low_bottom = low
    high_top, high_bottom = high
    previous_numerator, numerator = 0, 1
    previous_denominator, denominator = 1, 0
    while bottom:
        whole, rest = divmod(top, bottom)
        previous_numerator, numerator = numerator, whole * numerator + previous_numerator
        previous_denominator, denominator = (
            denominator,
            whole * denominator + previous_denominator,
        )
        if (
            low_top * denominator <= numerator * low_bottom
            and numerator * high_bottom <= high_top * denominator
        ):
            return Fraction(numerator, denominator)
        top, bottom = bottom, rest
    return value


def _simplest_between(low: Fraction, high: Fraction) -> Fraction:
    """The simplest rational between `low` and `high`, inclusive, which must be
    positive.

    While both ends share a whole part, any rational between them has it too, so it is
    recorded and the walk continues with the reciprocals of the remainders (swapping
    the ends). Once an integer falls between them, the smallest one is the simplest
    choice.

    The walk runs over the numerators and denominators as integers: each end stays in
    lowest terms, and the continued fraction is folded back at the end.
    """
    low_top, low_bottom = low.numerator, low.denominator
    high_top, high_bottom = high.numerator, high.denominator
    wholes = []
    while True:
        whole = low_top // low_bottom
        if low_bottom == 1:
            top, bottom = low_top, 1
            break
        above = (whole + 1) * high_bottom
        if above <= high_top:
            top, bottom = whole + 1, 1
            break
        if low_top == whole * low_bottom:
            # The remainder reaches zero, so its reciprocal is unbounded above; take
            # the smallest admissible integer above 1/(high - whole).
            bound_top, bound_bottom = high_bottom, high_top - whole * high_bottom
            floor = bound_top // bound_bottom
            if floor * bound_bottom < bound_top:
                floor += 1
            top, bottom = whole * floor + 1, floor
            break
        wholes.append(whole)
        low_top, low_bottom, high_top, high_bottom = (
            high_bottom,
            high_top - whole * high_bottom,
            low_bottom,
            low_top - whole * low_bottom,
        )
    for whole in reversed(wholes):
        top, bottom = whole * top + bottom, top
    return Fraction(top, bottom)


def approximated(expression: sp.Basic, context: Context) -> sp.Basic:
    """`expression` with the precision mode applied.

    The last step of every command's pipeline. Factor simplifies exactly, factors,
    and only then rounds, so radical factoring reaches `SQRT(2)` before it is shown as
    `1.41421`.

    Under Approximate it is also applied, at working precision, to each value carried
    from one step of a computation to the next; see `carried`.
    """
    digits = context.precision_digits
    match context.precision:
        case Precision.APPROXIMATE:
            return _at_precision(expression, digits)
        case Precision.MIXED:
            approximate = set()
            result = _approximated(expression, digits, approximate)
            # A complex approximation is noted by its parts, as the printer writes them.
            _note(
                (part for n in approximate for part in _atoms(n, sp.Rational)), digits
            )
            return result
    return expression


def _at_precision(expression: sp.Basic, digits: int) -> sp.Basic:
    """Approximate each number as a whole, then round the remaining rationals.

    The second pass skips what the first rounded. Rounding is not idempotent:
    the tolerance is measured from the new value and could reach a simpler
    rational a whole tolerance away.
    """
    if isinstance(expression, sp.Rational):
        result = _rounded(expression, digits)
        _note((result,), digits)
        return result
    if type(expression) is Vector and all(
        isinstance(e, sp.Rational) for e in expression.args
    ):
        # A vector of rationals contains no products to rescale and no compound
        # numbers to evaluate. Its entries are all the numbers to record.
        result = _rounded(expression, digits)
        _note(result.args, digits)
        return result
    approximate: set[sp.Rational] = set()
    expression = rescaled(expression, digits)
    result = _rounded(
        _approximated(expression, digits, approximate, rounding=True),
        digits,
        approximate,
    )
    _note(_atoms(result, sp.Rational), digits)
    return result


def carried(value: sp.Basic, context: Context) -> sp.Basic:
    """`value` as handed from one step of a computation to the next.

    Exact-first applies within a step, not across steps. Under Approximate, where
    Derive works in floating point, a value is rounded as it is carried on:

    * each iterate of `ITERATE` and `ITERATES`;
    * each running total of a `SUM` or `PRODUCT` written out term by term;
    * the value a defined function returns, which makes a recursion, and a function
      built from others (an AGM step, a Runge-Kutta stage, a Bessel recurrence),
      numeric step by step.

    The arithmetic inside one step (one function body, one summand, one update) is
    still exact and rounded only at its end, so `SQRT(10001) - 100` keeps every digit,
    and so does a defined function computing it. Left exact across steps, each one
    nests the previous one: an iterated mean builds a tower of radicals that doubles
    with every step and never reduces to the six digits it is printed with.

    Rounding is to working precision, `GUARD` digits past the requested ones, so the
    errors of many steps stay below the digits shown. Only numbers are rounded, and the
    numbers in a vector or matrix: a value with a variable in it stays exact, since it
    is still to be worked on symbolically. Nor is a number rounded whose exact form is
    no longer to write than its rounding: it can't grow into a tower, and a later step
    may need it exact, as a limit at `SQRT(2)`, a root of the denominator, does. Exact
    and Mixed modes carry every value exactly, however large it grows.
    """
    if context.precision is not Precision.APPROXIMATE:
        return value
    digits = context.precision_digits + GUARD
    if isinstance(value, sp.Integer) and abs(value.p) < 10**digits:
        # Its own rounding, and the commonest value a loop carries: a counter.
        return value
    return _numbers_carried(value, digits)


def carried_out(value: sp.Basic, context: Context) -> sp.Basic:
    """`value`, computed under `context`, as handed to a computation at another
    precision, as a function with a local `Precision` setting returns it: under
    Approximate, its numbers rounded to working precision (see `carried`), as the
    precision's last step, and as it is under any other precision.

    Guard digits keep errors from compounding. The manual's
    `ITERATES(#e^(-x/20), x, 1, 5)` shows `0.953441` at the fourth iterate.
    Rounding each step to six digits gives `0.953440`.
    """
    if context.precision is not Precision.APPROXIMATE:
        return value
    return _at_precision(value, context.precision_digits + GUARD)


def _numbers_carried(value: sp.Basic, digits: int) -> sp.Basic:
    contained = _elementwise(value, lambda e: _numbers_carried(e, digits))
    if contained is not None:
        return contained
    if isinstance(value, Vector):
        return _vector_carried(value, digits)
    if isinstance(value, sp.Rational):
        # What `approximated` makes of a rational, without walking it as an expression.
        result = simplest_rational(value, digits, exact=True)
        _note([result], digits)
        return result
    if not isinstance(value, sp.Expr) or not _numeric(value):
        return value
    token = _noted.set(None)
    try:
        rounded = _at_precision(value, digits)
    finally:
        _noted.reset(token)
    if _written_size(value) <= _written_size(rounded):
        return value
    _note(_atoms(rounded, sp.Rational), digits)
    return rounded


def _written_size(value: sp.Basic) -> int:
    """How long `value` is to write: a digit for each digit of its integers, and one
    for each other part."""
    size = 0
    for part in sp.preorder_traversal(value):
        if isinstance(part, sp.Rational):
            size += len(str(abs(part.p))) + (len(str(part.q)) if part.q != 1 else 0)
        else:
            size += 1
    return size


def _vector_carried(vector: Vector, digits: int) -> Vector:
    """`_numbers_carried` of a vector: each element carried.

    A program carries the vector it builds at every step, so a vector that carrying
    leaves as it is, or makes, remembers that, with the digits and the record of
    approximations it was carried for (see `noting_approximations`): carried again
    under them, it is returned at once. Its numbers were recorded when it was first
    carried. A made vector is marked too: carried again, its numbers would only be
    rounded a second time, each by up to its tolerance.
    """
    noted = _noted.get()
    state = vector.__dict__
    known = state.get(_CARRIED_AS)
    if known is not None and known[0] == digits and known[1] is noted:
        return vector
    base = state.get(_CARRIED_FROM)
    if base is not None and base[0][0] == digits and base[0][1] is noted:
        # Made by a list function from a vector carried so, with `added` new.
        if all(_unchanged(element, digits) for element in base[1]):
            state[_CARRIED_AS] = (digits, noted)
            return vector
    elements = [_numbers_carried(element, digits) for element in vector.args]
    if all(
        new is old or (type(new) is type(old) and new == old)
        for new, old in zip(elements, vector.args, strict=True)
    ):
        state[_CARRIED_AS] = (digits, noted)
        return vector
    made = Vector(*elements)
    made.__dict__[_CARRIED_AS] = (digits, noted)
    return made


def _unchanged(element: sp.Basic, digits: int) -> bool:
    """Whether carrying `element` leaves it as it is (see `_vector_carried`)."""
    new = _numbers_carried(element, digits)
    return new is element or (type(new) is type(element) and new == element)


#: The attribute under which a vector that carrying leaves as it is records the digits
#: and the record of approximations it was carried for (see `_vector_carried`).
_CARRIED_AS = "_carried_as"

#: The attribute under which a vector a list function made from another records what
#: that one was carried for, and the elements it added (see `carried_over`).
_CARRIED_FROM = "_carried_from"


def carried_over(made: Vector, source: Vector, added: Sequence[sp.Basic]) -> Vector:
    """`made`, the elements of `source` with `added` put among them, which carrying
    leaves as it is if it leaves `source` and `added` so: carrying it then looks only
    at `added`, so a program that builds or consumes a list element by element carries
    each element once."""
    known = source.__dict__.get(_CARRIED_AS)
    if known is not None:
        made.__dict__[_CARRIED_FROM] = (known, tuple(added))
    return made


def rescaled(expression: sp.Basic, digits: int) -> sp.Basic:
    """`expression` with each product written at the scale of its value, if it isn't.

    The normal form clears the denominators of a sum below the line and takes the
    content of a sum out (see `normal`), and Derive's display of an approximate answer
    is the same form: CURV_FIT.DOC's `3655.76/(9783*t - 11564)`. When the numbers are
    ratios of small integers, as there, that is what an approximate answer shows. When
    they are themselves approximations (a fit to `TAN` data, `PADE(TAN(x), x, 1, 2,
    2)`), each has a long denominator, and clearing them multiplies those together: the
    form is exact, but written to six digits it is `6.27810*10^-12*(-1.44677*10^42*x^2
    + ...)/(-5.83213*10^30*x^2 + ...)`, a scale that cancels between its parts and
    hides the coefficients.

    So a product is rescaled when at least two of its numeric coefficient, a sum above
    the line and a sum below have numbers longer than working precision (see `_long`),
    or a sum above the line does and there is a sum below. Rescaling is exact: each
    long sum above the line, and each sum below, is divided by the coefficient of its
    leading term (making a denominator monic), the coefficient takes the difference,
    and a lone sum above the line takes the coefficient in if either is long. A fit
    of `(a*x^2 + b*x + c)/(x + d)` comes out in that shape, with its four numbers.
    Short numbers keep the normal form, CURV_FIT's included, and so does a single long
    number: `1/(123456789012345*x + 1)` keeps its denominator. Only the form changes,
    so the numbers are still approximated from the exact value.
    """

    def rescale(product: sp.Mul) -> sp.Basic:
        coefficient, rest = product.as_coeff_Mul()
        if not coefficient.is_Rational:
            return product
        factors = list(sp.Mul.make_args(rest))
        above, below = [], []
        for index, factor in enumerate(factors):
            base, exponent = factor.as_base_exp()
            if base.is_Add and exponent.is_Integer:
                (above if exponent > 0 else below).append(index)
        long_above = [i for i in above if _long_sum(factors[i], digits)]
        long_below = [i for i in below if _long_sum(factors[i], digits)]
        longs = _long(coefficient, digits) + bool(long_above) + bool(long_below)
        if longs < 2 and not (long_above and below):
            return product
        for index in long_above + below:
            base, exponent = factors[index].as_base_exp()
            lead = base.as_ordered_terms(order="grlex")[0].as_coeff_Mul()[0]
            if not lead.is_Rational or not lead:
                continue
            factors[index] = sp.Add(*(term / lead for term in base.args)) ** exponent
            coefficient *= lead**exponent
        lone = len(above) == 1 and (long_above or _long(coefficient, digits))
        if coefficient != 1 and lone:
            base = factors[above[0]]
            if base.is_Add:
                factors[above[0]] = sp.Add(*(coefficient * term for term in base.args))
                coefficient = sp.S.One
        return sp.Mul(coefficient, *factors)

    try:
        return expression.replace(lambda part: isinstance(part, sp.Mul), rescale)
    except Exception:
        return expression


def _long(number: sp.Basic, digits: int) -> bool:
    """Whether `number` is a ratio of integers with more digits than working precision.

    Trailing zeros don't count, so a power of ten is short.
    """
    if not isinstance(number, sp.Rational):
        return False

    def length(integer: int) -> int:
        return len(str(abs(integer)).rstrip("0"))

    return length(number.p) + length(number.q) > digits + GUARD


def _long_sum(power: sp.Expr, digits: int) -> bool:
    """Whether the sum `power` raises has a long number as a term's coefficient."""
    total = power.as_base_exp()[0]
    return any(_long(term.as_coeff_Mul()[0], digits) for term in total.args)


def reapproximated(number: sp.Basic, context: Context) -> sp.Basic:
    """`number`, computed from approximate numbers, approximated in turn.

    Such a number is accurate only to the tolerance, and its displayed digits aren't
    meaningful: an approximate `180/pi` is 57.2957 truncated, and times `pi/180` it
    gives 0.9999999 instead of 1. So the whole tolerance is searched (`cut` false).
    """
    digits = context.precision_digits
    value = _evaluated(number, digits + GUARD)
    if value is None or value[1]:
        return approximated(number, context)
    result = simplest_rational(value[0], digits, cut=False)
    _note([result], digits)
    return result


P = ParamSpec("P")
R = TypeVar("R")

#: The approximate numbers produced by the running command, if any, each with the fewest
#: digits it was made to.
_noted: ContextVar[dict[tuple[int, int], int] | None] = ContextVar("noted", default=None)


def noting_approximations(command: Callable[P, R]) -> Callable[P, R]:
    """Decorate `command` to record which numbers in its answer are approximate.

    An approximate number is an ordinary rational, so nothing distinguishes an
    approximated `EXP(100)` (a 44-digit integer with 6 meaningful digits) from an
    exact integer. The notation writes them differently (see `is_approximation`), so
    approximations are recorded while the command runs, including printing. Nested
    commands record into the outermost one's set.
    """

    @functools.wraps(command)
    def noting(*args: P.args, **kwargs: P.kwargs) -> R:
        with _noting():
            return command(*args, **kwargs)

    return noting


@contextmanager
def _noting() -> Iterator[None]:
    if _noted.get() is not None:
        yield
        return
    token = _noted.set({})
    try:
        yield
    finally:
        _noted.reset(token)


def is_approximation(value: Fraction) -> bool:
    """Whether `value` is an approximation produced by the current command."""
    noted = _noted.get()
    return noted is not None and value.as_integer_ratio() in noted


def approximation_digits(value: Fraction) -> int | None:
    """The digits the approximation `value` was made to by the current command, the
    fewest if it was made more than once, or None if it is no approximation."""
    noted = _noted.get()
    return None if noted is None else noted.get(value.as_integer_ratio())


def _note(numbers: Iterable[sp.Rational], digits: int) -> None:
    """Record `numbers` as approximations the current command made to `digits`."""
    noted = _noted.get()
    if noted is None:
        return
    for number in numbers:
        value = number.p, number.q
        known = noted.get(value)
        if known is None or digits < known:
            noted[value] = digits


def _atoms(expression: sp.Basic, kind: type) -> set:
    try:
        return expression.atoms(kind)
    except Exception:
        return set()


def _evalf(expression: sp.Basic, digits: int) -> sp.Basic:
    try:
        return expression.evalf(digits, maxn=MAX_DIGITS)
    except Exception:
        return expression


def _rounded(
    expression: sp.Basic, digits: int, approximate: Set[sp.Rational] = frozenset()
) -> sp.Basic:
    """Every number in `expression` replaced by its rational at this precision (see
    `simplest`).

    So `2*y*3` gives `6*y` in every precision mode, and an approximate answer is an
    exact value that `Notation := Rational` can write in full.

    Numbers in `approximate` have already been rounded and are left alone.
    """
    contained = _elementwise(
        expression, lambda element: _rounded(element, digits, approximate)
    )
    if contained is not None:
        return contained

    def walk(part: sp.Basic) -> sp.Basic:
        if isinstance(part, sp.Rational | sp.Float):
            if part in approximate:
                return part
            return simplest_rational(part, digits, exact=isinstance(part, sp.Rational))
        if not isinstance(part, sp.Basic) or not part.args:
            return part
        args = tuple(walk(arg) for arg in part.args)
        if args == part.args:
            return part
        if isinstance(part, Relational):
            # Rebuilt unevaluated, or assumptions would decide it: `x = -0.900968 +
            # 0.433883*#i` for real `x` is a solution soLve found, not `false`.
            return part.func(*args, evaluate=False)
        return part.func(*args)

    try:
        return walk(expression)
    except Exception:
        return expression


def _elementwise(
    container: object, each: Callable[[sp.Basic], sp.Basic]
) -> sp.Basic | None:
    """`container` with `each` applied to its elements, or None if it isn't one.

    This is the one place that knows how containers are held. A sympy matrix, which
    appears only in linear algebra on the way to an answer, isn't a `sp.Basic` and has
    no `args` to walk, so its numbers are reached only from here; a `Vector`, which is
    how vectors and matrices are held otherwise, is an ordinary function head and needs
    no special case.
    """
    if isinstance(container, sp.MatrixBase):
        return container.applyfunc(each)
    return None


def simplest_rational(
    number: sp.Basic, digits: int, cut: bool = True, exact: bool = False
) -> sp.Rational:
    """`simplest` for a sympy rational, or a float produced by evaluation.

    A float is read as its decimal digits, not its stored binary fraction, which
    differs past the float's precision: `SQRT(10^200 + 1)` evaluates to a float
    showing `1.0000000000e+100` but stored as `10^100 - 1.73*10^87`. Both are within
    tolerance, and choosing the nearest candidate to the stored value would keep the
    binary error in a number later used exactly.

    An `exact` rational is the value approximated itself, not an evaluation of one. If
    its digits end within those shown, it is its own approximation, shown as it is,
    without zeros standing for digits it doesn't have: Derive 6.10 gives
    `1.23456789*10^5` for `APPROX(123456789/1000)`, while it gives `0.2941176470` for
    `APPROX(5/17)`, whose digits go on. A simpler rational within the tolerance would
    show digits of its own past the value's last one. An evaluation's digits may end
    only because its precision does, as `SQRT(10^200 + 1) - 10^100` evaluates to
    `5.0000...*10^-101`, so it gets no such exception.
    """
    if isinstance(number, sp.Float):
        value = Fraction(Decimal(str(number)))
        return sp.Rational(simplest(value, digits, cut))
    rational = number if isinstance(number, sp.Rational) else sp.Rational(number)
    numerator, denominator = int(rational.p), int(rational.q)
    if exact and denominator == 1 and abs(numerator) < 10**digits:
        return rational
    if exact and numerator:
        # A SymPy rational is already reduced. Passing its numerator and
        # denominator separately would compute a potentially huge gcd again.
        magnitude = abs(Fraction(rational))
        if _ends_within(magnitude, digits):
            return rational
    if numerator.bit_length() + denominator.bit_length() <= _REMEMBERED_BITS:
        p, q = _simplest_ratio(numerator, denominator, digits, cut)
        return sp.Rational.from_coprime_ints(p, q)
    value = _shortened(numerator, denominator, digits)
    return sp.Rational(simplest(value, digits, cut))


@functools.lru_cache(maxsize=1 << 16)
def _simplest_ratio(
    numerator: int, denominator: int, digits: int, cut: bool
) -> tuple[int, int]:
    """`simplest` of `numerator/denominator`, as a numerator and a denominator. A
    program carrying a vector rounds the same numbers at every step, so they are
    remembered."""
    found = simplest(_shortened(numerator, denominator, digits), digits, cut)
    return found.numerator, found.denominator


#: The longest rational, in bits of numerator and denominator, whose rounding is
#: remembered.
_REMEMBERED_BITS = 4096


#: Digits beyond the tolerance kept when shortening a long rational before
#: approximating it.
SHORTENED = 30


def _shortened(numerator: int, denominator: int, digits: int) -> Fraction:
    """`numerator/denominator`, or a nearby rational with fewer digits.

    A rational with hundreds of thousands of digits (`(1 + 10^-5)^10^5` computed
    exactly) makes each step of finding its convergents take seconds, though
    nearly all its digits are far below the tolerance. They are dropped, leaving a
    binary fraction within `10^-(digits + SHORTENED)` of the value (relatively, and
    absolutely for large values), indistinguishable at a tolerance of `10^-(digits +
    1)`. The whole part is kept exactly, so rounding a large value to an integer is
    unaffected.

    Only long denominators are shortened; short ones are cheap, and integers stay
    exact.
    """
    bits = int((digits + SHORTENED) * 3.33) + 64
    if denominator.bit_length() <= 2 * bits:
        return Fraction(numerator, denominator)
    magnitude = abs(numerator).bit_length() - denominator.bit_length()
    shift = bits + max(0, -magnitude)
    value = Fraction((abs(numerator) << shift) // denominator, 1 << shift)
    return value if numerator >= 0 else -value


def _approximated(
    expression: sp.Basic,
    digits: int,
    approximate: set[sp.Rational] | None = None,
    rounding: bool = False,
) -> sp.Basic:
    """Approximate each number in `expression` as a whole, outermost first.

    A number is computed as if exactly and only then rounded, so every digit is
    correct: `(12^(1/1000)*w)^1000`, with `w` a root of unity in radicals, is 12,
    whereas rounding the pieces first would multiply their error a thousandfold.

    Going outermost first approximates whole numbers rather than pieces, and the
    numeric terms of a partly numeric sum or product are combined first: `x +
    SQRT(1000003) - SQRT(1000002)` is `x + 0.000499999`, not two rounded roots
    subtracted.

    Each number is replaced by a rational. `approximate` collects them so the final
    rounding knows what is already rounded. With `rounding`, the final rounding will
    round every rational too (Approximate precision), so a number is approximated
    without first asking whether it is rational (see `_needs_digits`).
    """

    def approximation(part: sp.Basic) -> sp.Basic:
        value = _approximate(part, digits)
        if approximate is not None and value is not part:
            approximate.add(value)
        return value

    def walk(node: sp.Basic) -> sp.Basic:
        contained = _elementwise(node, walk)
        if contained is not None:
            return contained
        if _needs_digits(node, rounding):
            return approximation(node)
        if not isinstance(node, sp.Basic) or not node.args:
            return node
        if isinstance(node, sp.Add | sp.Mul):
            numeric = [arg for arg in node.args if _numeric(arg)]
            if 1 < len(numeric) < len(node.args):
                rest = [arg for arg in node.args if not _numeric(arg)]
                return node.func(walk(node.func(*numeric)), *map(walk, rest))
        args = tuple(map(walk, node.args))
        if args == node.args:
            return node
        if isinstance(node, Relational):
            # Keep the relation rather than letting assumptions decide it: `x =
            # 1.73205*#i` for real `x` is a solution soLve found, not `false`.
            return node.func(*args, evaluate=False)
        return node.func(*args)

    try:
        return walk(expression)
    except Exception:
        return expression


# SymPy issue, still in 1.15.0rc3: RootSum.is_number counts the bound variable
# as a symbol even when RootSum.free_symbols is empty. This also makes enclosing
# arithmetic nonnumeric, so it would be rounded term by term.
def _numeric(part: sp.Basic) -> bool:
    if part.is_number:
        return True
    if isinstance(part, sp.RootSum):
        return not part.free_symbols
    # Only repeat the default Expr test. A vector of numbers is still a vector.
    return (
        type(part).is_number is sp.Expr.is_number
        and part.has(sp.RootSum)
        and all(_numeric(arg) for arg in part.args)
    )


def _needs_digits(expression: sp.Basic, rounding: bool = False) -> bool:
    """Whether this number must be evaluated to be written down.

    Every number must, unless sympy proves it rational.

    Testing `is_rational is not True` rather than `is_irrational` matters: the latter
    is often unknown (a product of surds can be rational), so it would leave unproven
    cases exact, and a wholly numeric expression could keep radicals after
    approximation.

    Finiteness is tested the same way: only numbers known to be infinite are
    refused. `LN(0)` has no digits, but `SI(2)`, `EI(2)` and `ERFI(2)` are finite
    though sympy can't prove it. Unevaluated integrals and sums are the same case,
    and Derive approximates them numerically. This is safe because `_approximate`
    accepts only a float or rational result, so `nan` or a non-converging quadrature
    is left alone.

    With `rounding` (see `_approximated`) every number that isn't a rational or a
    decimal is evaluated, without asking whether it is rational or finite: the
    questions are answered by evaluating it, which on an exact radical expression may
    take far longer than the approximation itself, a rational number is rounded to the
    same digits either way, and an infinite one is left as it is by `_approximate`.
    """
    if rounding:
        return _numeric(expression) and not isinstance(
            expression, (sp.Rational, sp.Float)
        )
    return (
        _numeric(expression)
        and expression.is_rational is not True
        and expression.is_finite is not False
        and not isinstance(expression, sp.Float)
    )


def _approximate(part: sp.Basic, digits: int) -> sp.Basic:
    """The approximation of `part`, or `part` itself if it can't be evaluated.

    A non-real number such as `SQRT(-2)` or `(1 + #i)^10` is approximated as a
    rational real part plus `#i` times a rational imaginary part, as in Derive.
    """
    value = _evaluated(part, digits + GUARD)
    if value is None:
        return part
    real, imaginary = value
    if not imaginary:
        return simplest_rational(real, digits)
    return simplest_rational(real, digits) + simplest_rational(imaginary, digits) * sp.I


def _evaluated(part: sp.Basic, digits: int) -> tuple[sp.Basic, sp.Basic] | None:
    """The real and imaginary parts of `part`, each correct to `digits`.

    Sympy raises its working precision up to `MAX_DIGITS` until the digits are
    correct. A value still indistinguishable from zero comes back with no significant
    digits and is taken as zero.

    Sympy's precision is relative to the whole complex value, so a much smaller part
    may be noise. If it is below the precision it is taken as zero, making
    `(12^(1/1000)*w)^1000` 12 rather than `12 + 5.06*10^-17*#i`. Otherwise the value
    is re-evaluated with enough extra digits for that part to be correct as well.
    """
    part = _with_integrals_by_quadrature(part, digits)
    integrals = _atoms(part, sp.Integral)
    if any(map(_numeric_integral, integrals)) or any(
        map(_oscillating_without_end, integrals)
    ):
        return None
    if _unsummed(part, digits):
        return None
    value = _evalf(part, digits)
    if part.has(sp.Sum, sp.Product) and _without_digits(value, digits):
        return None
    parts = _parts(value)
    if parts is None:
        return None
    if (
        _unresolved_imaginary(value)
        and part.has(sp.I)
        and sp.count_ops(part) <= _TINY_SIZE
    ):
        parts = _imaginary_resolved(part, digits, parts)
    refine = _composed(part) or part.has(sp.RootSum)
    if refine:
        parts = _settled_parts(part, digits, parts)
        if parts is None:
            return None
    size = max(abs(parts[0]), abs(parts[1]))
    if not size:
        return parts
    smaller = min(abs(parts[0]), abs(parts[1]))
    if smaller and smaller < size * sp.Rational(1, 10**digits):
        parts = _resolved(part, digits, parts, size, smaller)
    elif smaller:
        extra = int(sp.ceiling(sp.log(size / smaller, 10)))
        if extra > 0:
            parts = _parts(_evalf(part, digits + extra)) or parts
            if refine:
                parts = _settled_parts(part, digits + extra, parts)
    return parts


def _unresolved_imaginary(value: sp.Basic) -> bool:
    """Whether `value`'s imaginary part came back with no significant digits: too small
    against the real part for the precision, whether or not it is zero."""
    try:
        imaginary = value.as_real_imag()[1]
    except Exception:
        return False
    return isinstance(imaginary, sp.Float) and imaginary._prec <= 1


#: How many digits beyond the precision an imaginary part may lie below the real part
#: and still be found.
_TINY_REACH = 60

#: The largest value, in operations, whose unresolved imaginary part is looked for on
#: its own: in a large one, such as a real value written with Cardano's radicals, the
#: search for a part that is zero costs seconds.
_TINY_SIZE = 80


def _imaginary_resolved(
    part: sp.Basic, digits: int, parts: tuple[sp.Basic, sp.Basic]
) -> tuple[sp.Basic, sp.Basic]:
    """The parts of `part` with its imaginary part evaluated on its own, to its own
    digits, where evaluating the whole value left it unresolved: `EXP(#i/10^30)` is `1
    + 10^(-30)*#i`, not 1. A part still unresolved is zero."""
    try:
        imaginary = sp.im(part).evalf(digits, maxn=digits + _TINY_REACH)
    except Exception:
        return parts
    if isinstance(imaginary, sp.Float) and imaginary._prec > 1 and imaginary != 0:
        return parts[0], imaginary
    return parts


def _resolved(
    part: sp.Basic,
    digits: int,
    parts: tuple[sp.Basic, sp.Basic],
    size: sp.Basic,
    smaller: sp.Basic,
) -> tuple[sp.Basic, sp.Basic]:
    """The parts of a value one of which is below the precision of the other: evaluated
    again with digits enough for the smaller one, which is kept if it comes out the
    same, as a part of the value does (`p(-0.846 - 6.2*10^(-53)*#i)` has an imaginary
    part of `-8.5*10^(-52)`), and taken as zero if it moves, as noise does."""
    extra = int(sp.ceiling(sp.log(size / smaller, 10))) + digits
    if extra <= digits + _TINY_REACH:
        again = _parts(_evalf(part, digits + extra))
        if again is not None:
            small = 0 if abs(parts[0]) < abs(parts[1]) else 1
            if again[small] and abs(again[small] - parts[small]) <= abs(
                again[small]
            ) * sp.Rational(1, 1000):
                return again
    return tuple(p if abs(p) == size else sp.Integer(0) for p in parts)


# SymPy issue, still in 1.15.0rc3: evalf evaluates an outer function only to the precision
# of its inner value, so `N(atan(tan(11 + 30*I)), 15)` is about `-0.785 + 32.36*I`, all
# digits claimed, where the value is `11 - 4*pi + 30*I`.
def _composed(part: sp.Basic) -> bool:
    """Whether `part` applies a function to a value of a function.

    Sympy tracks the error of arithmetic, but takes a function at a value only as
    precise as it was given: `ATAN(TAN(11 + 30*#i))` takes the arctangent next to its
    pole at `#i`, where the digits `TAN` gave are far too few.
    """
    return any(
        argument.has(sp.Function)
        for call in _atoms(part, sp.Function)
        for argument in call.args
    )


def _settled_parts(
    part: sp.Basic, digits: int, parts: tuple[sp.Basic, sp.Basic]
) -> tuple[sp.Basic, sp.Basic] | None:
    """The parts of `part`, evaluated again at more digits until two evaluations agree
    to `digits`. For a sum over approximate roots, cancellation can leave only noise.
    """
    # SymPy issue, still in 1.15.0rc3: RootSum.evalf rounds the roots before
    # summing and claims full precision even when all significant digits cancel.
    # For t^4+t+1, the sum of log(-t) is zero but evalf(15) gives -2.78*10^-17.
    roots = part.has(sp.RootSum)
    working = digits
    limit = max(MAX_DIGITS, digits + GUARD) if roots else MAX_DIGITS
    # A zero can repeat while the roots are still too imprecise to resolve
    # the summands, e.g. log(1+t/10^100) at the two roots of t^2-2.
    always_zero = not any(parts)
    while working < limit:
        working = min(2 * working + GUARD, limit)
        again = _parts(_evalf(part, working))
        if again is None:
            return None if roots else parts
        if (not roots or any(parts)) and _agree(parts, again, digits):
            return parts
        parts = again
        always_zero = always_zero and not any(parts)
    # Even a tiny residual can hide a nonzero sum below the working precision.
    return None if roots and not always_zero else parts


def _agree(
    one: tuple[sp.Basic, sp.Basic], other: tuple[sp.Basic, sp.Basic], digits: int
) -> bool:
    """Whether two evaluations of a complex number agree to `digits` significant
    digits of its magnitude."""
    size = max(abs(part) for part in (*one, *other))
    tolerance = size * sp.Rational(1, 10**digits)
    return all(abs(a - b) <= tolerance for a, b in zip(one, other))


# SymPy issue, still in 1.15.0rc3: evalf sums a series that isn't hypergeometric by the
# Euler-Maclaurin formula, with the integral in it from evalf, which gives a divergent one
# a value (see `_with_integrals_by_quadrature`): `N(Sum(1/(k + log(k)), (k, 1, oo)))` is
# `0.e+2`. It also ends a series at a term below the precision, ignoring the error that is
# given with the sum: `N(Sum(exp(-(k - 1000)**2), (k, 1, oo)))` is 0.
def _unsummed(part: sp.Basic, digits: int) -> bool:
    """Whether `part` has a numeric infinite series that sympy sums with the integral of
    its terms, and quadrature doesn't find that integral to `digits`, or one that sympy
    takes to be 0 for its first term. An infinite product is the exponential of the series
    of its logarithms."""
    for found in _atoms(part, sp.Sum) | _atoms(part, sp.Product):
        if not (
            found.is_number
            and len(found.limits) == 1
            and len(found.limits[0]) == 3
            and found.limits[0][1].is_Integer
            and found.limits[0][2] is sp.S.Infinity
        ):
            continue
        terms = found.function
        if isinstance(found, sp.Product):
            terms = sp.log(terms)
        index, low, high = found.limits[0]
        bits = mpmath.libmp.dps_to_prec(digits)
        try:
            if sp.hypersimp(terms.subs(index, index + low), index) is not None:
                continue
            # As sympy first tries it.
            value, error = sp.Sum(terms, (index, low, high)).euler_maclaurin(
                m=2 * bits, n=2 * bits, eps=sp.Float(2) ** -bits, eval_integral=False
            )
        except Exception:
            continue
        if not value and error:
            # A first term below the precision ends the sum.
            return True
        if _with_integrals_by_quadrature(value, digits).has(sp.Integral):
            return True
    return False


def _without_digits(value: sp.Basic, digits: int) -> bool:
    """Whether sympy found `value` to fewer digits than are shown, and can't tell it from
    0 to `digits` either."""
    try:
        parts = value.as_real_imag()
    except Exception:
        return False
    if not all(isinstance(part, sp.Float | sp.Rational) for part in parts):
        return False
    size = max(abs(part) for part in parts)
    error = max(
        abs(part) / 2**part._prec if isinstance(part, sp.Float) else sp.Integer(0)
        for part in parts
    )
    return bool(
        error > sp.Rational(1, 10**digits) and error > size / 10 ** (digits - GUARD)
    )


#: Below this, an exponent is taken to give 0 when integrating over an infinite range.
#: Far smaller than any digit an answer shows, and still cheap to compute: `#e^-x` for
#: `x` of `10^434` takes milliseconds, while `10^43429` takes minutes.
_VANISHING = -(10**6)


# SymPy issue, still in 1.15.0rc3: evalf of an integral isn't reliable, and isn't used.
# `N(Integral(log(t)/(1 - t), (t, 1, -1)))` is `oo`, though the integral is finite, about
# `2.467 - 2.178*I`: the quadrature samples the midpoint 0, where the integrand is
# infinite, and the evalf documentation says to split an integral at such a point. The
# quadrature's absolute error is taken for a relative one, so that the peak in
# `N(Integral(exp(-10**6*(t - 1/3)**2), (t, 0, 1)))` is missed and the value is about
# `1.7*10^-210`, all digits claimed. And where no precision up to `maxn` is enough, as for
# a divergent integral, the last value is returned, with a precision of one bit, the same
# as for a value of zero.
def _with_integrals_by_quadrature(part: sp.Basic, digits: int) -> sp.Basic:
    """`part` with each numeric definite integral replaced by its value by quadrature,
    or left as it is where quadrature doesn't find it to `digits`."""
    try:
        if not part.has(sp.Integral):
            return part
        return part.replace(
            _numeric_integral,
            lambda found: _quadrature(found, digits, persistent=True),
            simultaneous=False,
        )
    except Exception:
        return part


def _numeric_integral(found: sp.Basic) -> bool:
    """Whether `found` is a definite integral, over one variable, that is a number."""
    if not isinstance(found, sp.Integral) or len(found.limits) != 1:
        return False
    return len(found.limits[0]) == 3 and found.is_number


def by_quadrature(integral: sp.Integral, digits: int) -> sp.Basic:
    """The value of a numeric definite integral by quadrature, as a decimal of `digits`
    digits, or the integral itself if the error estimate is not within them. It is tried
    at one precision only, so a hard integral is returned as it is."""
    return _quadrature(integral, digits, persistent=False)


def _stretched_tail(integral: sp.Integral) -> sp.Integral:
    """Stretch a slowly decaying tail on (0, infinity) with x = u^q.

    A tail like x^(-p/q), p > q, becomes q*u^(-1-(p-q)). Tanh-sinh
    quadrature can then reach the required accuracy with far fewer digits.
    Only transform sums, products, powers and logs that stay positive on
    the open ray, so no interior singularity or cancellation is concealed.
    """
    x, low, high = integral.limits[0]
    if low != 0 or high != sp.oo:
        return integral
    f = integral.function
    orders = {
        power.exp.q for power in f.atoms(sp.Pow)
        if power.base == x and power.exp.is_Rational and not power.exp.is_Integer
    }
    if len(orders) != 1:
        return integral
    q = orders.pop()
    if q > 16:
        return integral

    u = sp.Dummy("u", positive=True)

    def positive(part: sp.Basic) -> bool:
        if part == x:
            return True
        if part.is_Rational:
            return part > 0
        if part.is_Add or part.is_Mul:
            return all(map(positive, part.args))
        if part.is_Pow and part.exp.is_Rational:
            return positive(part.base)
        if part.func == sp.log:
            arg = part.args[0]
            return positive(arg) and (arg.xreplace({x: u}) - 1).is_positive is True
        return False

    if not manageable(f, nodes=64, power=16) or not positive(f):
        return integral
    return sp.Integral(q * u**(q-1) * f.xreplace({x: u**q}), (u, 0, sp.oo))


def _quadrature(integral: sp.Integral, digits: int, persistent: bool) -> sp.Basic:
    """The value of a numeric definite integral by quadrature, as a decimal of `digits`
    digits, or the integral itself if it can't be found to them.

    Quadrature's precision is relative to the whole complex value, like sympy's (see
    `_evaluated`), so a part much smaller than the other may be noise: a real integrand
    that rounding takes below a branch cut, as `SIN(t)^(2/3)` near `t = pi`, gives
    `INT(SIN(t)^(2/3), t, 0, pi)` an imaginary part of about `10^-44`. A part below the
    precision is computed again with digits enough for it, and kept only if it comes
    out the same, as a part of the value does, and taken as zero if it moves, as noise
    does. Left in the decimal, the noise would be a number of `digits` digits like any
    other, and evaluating it at more digits could not tell it apart.
    """
    trial = _stretched_tail(integral) if persistent else integral
    value = _quadrature_value(trial, digits, persistent)
    if value is None and trial is not integral:
        value = _quadrature_value(integral, digits, persistent)
    if value is None:
        return integral
    real, imaginary = mpmath.re(value), mpmath.im(value)
    size, smaller = max(abs(real), abs(imaginary)), min(abs(real), abs(imaginary))
    if smaller and smaller < size * mpmath.mpf(10) ** -digits:
        real, imaginary = _quadrature_resolved(
            integral, digits, (real, imaginary), size, smaller, persistent
        )
    number = sp.Float(real, digits)
    return number + sp.Float(imaginary, digits) * sp.I if imaginary else number


def _quadrature_resolved(
    integral: sp.Integral,
    digits: int,
    parts: tuple[mpmath.mpf, mpmath.mpf],
    size: mpmath.mpf,
    smaller: mpmath.mpf,
    persistent: bool,
) -> tuple[mpmath.mpf, mpmath.mpf]:
    """The parts of an integral's value one of which is below the precision of the
    other, the way `_resolved` finds them for a value sympy evaluates."""
    extra = int(mpmath.ceil(mpmath.log10(size / smaller))) + digits
    if extra <= digits + _TINY_REACH:
        value = _quadrature_value(integral, digits + extra, persistent)
        if value is not None:
            again = (mpmath.re(value), mpmath.im(value))
            small = 0 if abs(parts[0]) < abs(parts[1]) else 1
            if again[small] and abs(again[small] - parts[small]) <= abs(
                again[small]
            ) / 1000:
                return again
    zero = mpmath.mpf(0)
    return tuple(part if abs(part) == size else zero for part in parts)


def _oscillating_without_end(integral: sp.Integral) -> bool:
    """Whether the range is infinite and the integrand has a trigonometric function of the
    variable. Tanh-sinh quadrature that doesn't settle on such an integral at working
    precision doesn't at a higher one either: only integration by periods may find it."""
    return any(
        (limit[1].is_infinite or limit[2].is_infinite)
        and any(
            call.has(limit[0])
            for call in integral.function.atoms(TrigonometricFunction)
        )
        for limit in integral.limits
        if len(limit) == 3
    )


#: The factor by which the precision may grow past the one first tried, in search of an
#: integral's digits: 16 takes the 20 digits tried for a ten-digit answer to 320.
_REFINEMENT = 16

#: The precision by which quadrature has sampled an integrand closely enough for the
#: digits it gained to say how many more precision can give.
_JUDGED = 80

#: The precision to which an integral whose value keeps vanishing is followed before it is
#: taken to be zero. A value other than 0 that is smaller still, against the terms that
#: cancel in it, is lost: `INT(COS(200*t)*#e^COS(t), t, 0, 2*pi)` is `4.96*10^(-435)`, but
#: following it to `MAX_DIGITS` takes 40 s where the value is 0.
_VANISHED = 300

#: The degree of tanh-sinh quadrature for a sharp peak or a fast oscillation: each degree
#: doubles the samples, and mpmath goes to 6 at 20 digits and to 12 at 1000.
_FINE_DEGREE = 13


def _quadrature_value(
    integral: sp.Integral, digits: int, persistent: bool
) -> mpmath.mpf | mpmath.mpc | None:
    """The value of a numeric definite integral by quadrature, correct to `digits`
    digits of its magnitude, or None if it can't be found to them (see `_Quadrature`).

    Over the whole line mpmath integrates `f(-t) + f(t)`, which gives a divergent
    integral its principal value. So the value is taken only if each half is found too,
    or is proved to converge toward its end and has no pole on the way. A pole shows in
    cuts of the half that disagree, while the far end of a slow tail is left out alike by
    each. Where the half oscillates, no cut settles, and poles are looked for only up to
    `_BEYOND`.
    """
    from rederive.engine.integration.definite import convergent_toward

    variable, *ends = integral.limits[0]
    enough = min(digits, 2 * GUARD)

    def found(half: sp.Integral) -> bool:
        return _quadrature_value(half, enough, persistent) is not None

    def converges(end: sp.Basic) -> bool:
        half = sp.Integral(integral.function, (variable, 0, end))
        if found(half):
            return True
        if not convergent_toward(integral.function, variable, end):
            return False
        if _oscillating_without_end(half):
            return found(half.func(half.function, (variable, 0, sp.sign(end) * _BEYOND)))
        return _Quadrature(half, enough).settled()

    try:
        whole = set(ends) == {-sp.oo, sp.oo}
        if whole:
            # Reflection proves the halves converge or diverge together.
            # Even for an odd integrand, check convergence before giving 0.
            f = integral.function
            reflected = f.subs(variable, -variable)
            if reflected == -f:
                return mpmath.mpf(0) if converges(sp.oo) else None
            if reflected == f:
                ends = [sp.oo]
        value = _Quadrature(integral, digits).value(persistent)
        if value is None or not whole:
            return value
        return value if all(map(converges, ends)) else None
    except Exception:
        return None


#: How far from 0 an integrand that oscillates without end is checked for poles.
_BEYOND = 10

#: How closely, against the size of the parts, cuts of a range must agree on the value.
#: Where both ends diverge by a logarithm with opposite signs, they differ by a few
#: thousandths.
_AGREEING = mpmath.mpf(10) ** -5


#: A value by quadrature, and the estimate of its error.
type _Estimate = tuple[mpmath.mpf | mpmath.mpc, mpmath.mpf]


class _Quadrature:
    """The search for the value of a numeric definite integral to `digits` digits of its
    magnitude, by tanh-sinh quadrature.

    The range is cut where the integrand may be singular (see `_breaks`). The integrand
    is compiled for mpmath, and sampled by sympy's evaluation where that isn't enough:
    far out, `1 - COS(1/t)` computed at a fixed precision is the noise of terms that
    cancel, while sympy raises the precision until a sample has its digits.

    Quadrature over an infinite range samples the integrand far out, and for
    BESSEL.MTH's `INT(#e^(-z*COSH(t))*COSH(n*t), t, 0, inf)` that means `#e^-x` for `x`
    so large that computing it (to a precision that grows with `x`) never ends, though
    the value is far below any digit shown. So an exponential gives 0 past
    `_VANISHING`.
    """

    def __init__(self, integral: sp.Integral, digits: int) -> None:
        self._integral = integral
        self._variable, self._low, self._high = integral.limits[0]
        self._digits = digits
        # Fewer digits leave the error estimate, and cuts of the range, too rough to tell
        # a divergent integral.
        self._working = max(digits, 3 * GUARD) + GUARD
        self._compiled = sp.lambdify(
            self._variable, integral.function, modules=[{"exp": self._exp}, "mpmath"]
        )
        self._integrand = self._compiled
        #: Whether an exponential sampled was below `_VANISHING`, and whether any sample
        #: wasn't 0.
        self._vanished = self._seen = False

    def value(self, persistent: bool) -> mpmath.mpf | mpmath.mpc | None:
        """The value, or None if it isn't found to the digits. One not found at working
        precision is integrated by periods, if it oscillates over an infinite range, and
        otherwise refined, if `persistent`."""
        try:
            found = self._first()
        except Exception:
            # A function mpmath doesn't have.
            self._integrand = self._by_sympy
            found = self._first()
        if self._accepts(*found):
            return self._confirmed(found[0], self._working, persistent=persistent)
        if persistent and self._integrand is self._compiled:
            self._integrand = self._by_sympy
            try:
                other = self._first()
            except Exception:
                other = found
            if self._accepts(*other):
                return self._confirmed(other[0], self._working)
            if other[1] < found[1] / 10:
                found = other
            else:
                self._integrand = self._compiled
        if _oscillating_without_end(self._integral):
            with mpmath.workdps(self._working):
                low, *inner, high = self._points()
                return _by_periods(
                    self._integral, self._integrand, [low, high], inner, self._digits
                )
        return self._refined(found[0]) if persistent else None

    def _exp(self, x: mpmath.mpf | mpmath.mpc) -> mpmath.mpf | mpmath.mpc:
        if mpmath.re(x) < _VANISHING:
            self._vanished = True
            return mpmath.mpf(0)
        return mpmath.exp(x)

    def _by_sympy(self, x: mpmath.mpf) -> mpmath.mpf | mpmath.mpc:
        """The integrand at a point by sympy's evaluation, unless computing it there
        could never end (see `_exp`)."""
        before, self._vanished = self._vanished, False
        try:
            value = self._compiled(x)
        except Exception:
            value = mpmath.nan
        if self._vanished:
            return value
        self._vanished = before
        value = self._integral.function.evalf(
            mpmath.mp.dps,
            subs={self._variable: sp.Float(x, precision=mpmath.mp.prec)},
            maxn=MAX_DIGITS,
        )
        return value._to_mpmath(mpmath.mp.prec)

    def _sample(self, x: mpmath.mpf) -> mpmath.mpf | mpmath.mpc:
        value = self._integrand(x)
        self._seen = self._seen or value != 0
        return value

    def _points(self) -> list[mpmath.mpf]:
        """The ends of the range, and the points between them where it is cut."""

        def end(value: sp.Basic) -> mpmath.mpf:
            if value.is_infinite:
                return mpmath.inf if value.is_extended_positive else -mpmath.inf
            return mpmath.mpf(str(value.evalf(mpmath.mp.dps + GUARD)))

        ends = [end(self._low), end(self._high)]
        inner = _breaks(self._integral.function, self._variable, *ends)
        if ends[0] > ends[1]:
            inner.reverse()
        return [ends[0], *inner, ends[1]]

    def _estimate(
        self, dps: int, scale: mpmath.mpf, degree: int | None = None
    ) -> _Estimate:
        """The value at a precision, with the estimate of its error, where it is about
        `scale`."""
        self._vanished = self._seen = False
        with mpmath.workdps(dps):
            value, error = _scaled_quadrature(
                self._sample, self._points(), scale, degree
            )
        if self._vanished and not self._seen:
            # Only exponentials below `_VANISHING` were sampled, which may be all that was
            # seen of a narrow peak.
            value = mpmath.nan
        return value, error

    def _first(self) -> _Estimate:
        found = self._estimate(self._working, mpmath.mpf(1))
        if 0 < abs(found[0]) < 0.1:
            found = self._estimate(self._working, abs(found[0]))
        return found

    def _accepts(self, value: mpmath.mpf | mpmath.mpc, error: mpmath.mpf) -> bool:
        return _within(value, error, self._digits)

    def _confirmed(
        self,
        value: mpmath.mpf | mpmath.mpc,
        dps: int,
        degree: int | None = None,
        persistent: bool = True,
    ) -> mpmath.mpf | mpmath.mpc | None:
        """`value`, if the range cut off its middle gives it too, at a precision that
        finds the digits `_AGREEING` takes, and None otherwise. The whole line is cut
        where the value is used (see `_quadrature_value`).

        The samples lie symmetrically about the middle of the range, where the two sides
        of a divergent integral may cancel: `INT(SIN(t)/(COS(t) - t^2), t, -2, 2)`, with a
        pole on either side, would be 0. The noise of terms that cancel can tell the cut
        apart too, so if `persistent`, the value is tried again with samples by sympy."""
        if self._low.is_infinite and self._high.is_infinite:
            return value
        with mpmath.workdps(dps):
            again, size = self._cut(mpmath.mpf(2) / 5, abs(value), degree)
            if abs(again - value) <= size * _AGREEING:
                return value
        if persistent and self._integrand is self._compiled:
            self._integrand = self._by_sympy
            value, error = self._estimate(dps, size, degree)
            if self._accepts(value, error):
                return self._confirmed(value, dps, degree)
        return None

    def settled(self) -> bool:
        """Whether two cuts of the range give the same value, right or not."""
        with mpmath.workdps(self._working):
            one, size = self._cut(mpmath.mpf(2) / 5)
            other, _ = self._cut(mpmath.mpf(3) / 10)
            return bool(abs(one - other) <= size * _AGREEING)

    def _cut(
        self, where: mpmath.mpf, scale: mpmath.mpf | int = 0, degree: int | None = None
    ) -> tuple[mpmath.mpf | mpmath.mpc, mpmath.mpf]:
        """The value with the range cut at `where` of the way between its ends, and the
        sum of the sizes of the parts. The value is about `scale`, if it isn't 0."""
        options = {} if degree is None else {"maxdegree": degree}
        scale = scale or mpmath.mpf(1)
        parts = [
            mpmath.quad(lambda x: self._sample(x) / scale, part, **options)
            for low, high in pairwise(self._points())
            for part in pairwise([low, _between(low, high, where), high])
        ]
        return mpmath.fsum(parts) * scale, mpmath.fsum(map(abs, parts)) * scale

    def _refined(
        self, last: mpmath.mpf | mpmath.mpc
    ) -> mpmath.mpf | mpmath.mpc | None:
        """The value of an integral that working precision doesn't give to the digits, or
        None if it can't be found to them. `last` is what working precision gave.

        An integrand that decreases slowly toward an infinite end, or grows toward a
        singular one, needs more precision: the samples stop where the variable can't be
        told from the end, and the rest of the range is left out, which the estimated
        error doesn't show. So the precision is doubled, which doubles the correct digits
        of such an integral, and the change from the last value, squared, is an estimate
        of the error too. Where the digits gained so far, growing at that rate, would
        still be too few at the highest precision, as for a divergent integral, or where
        the samples don't settle at all, the precision is raised no further.

        A value that each doubling takes down by the digits gained is noise around 0, and
        at `_VANISHED` digits is taken as 0.

        A narrow peak, or a fast oscillation, needs more samples instead. They are taken
        last, at working precision and again at twice that.
        """
        highest = min(_REFINEMENT * self._working, MAX_DIGITS)
        enough = mpmath.mpf(10) ** -self._digits

        def size(value: mpmath.mpf | mpmath.mpc) -> mpmath.mpf:
            return abs(value) if value and mpmath.isfinite(value) else mpmath.mpf(1)

        def change(value: mpmath.mpf | mpmath.mpc, last: mpmath.mpf | mpmath.mpc):
            """The change from the last value, relative to the value."""
            if not (value and mpmath.isfinite(value) and mpmath.isfinite(last)):
                return mpmath.inf
            return abs(value - last) / abs(value)

        scale = size(last)
        vanishing = False
        dps = self._working
        while dps < highest:
            before, dps = dps, min(2 * dps, highest)
            value, error = self._estimate(dps, scale)
            moved = change(value, last)
            if abs(value) <= abs(last) * _noise(dps):
                if vanishing and dps >= min(_VANISHED, highest):
                    return self._confirmed(mpmath.mpf(0), self._working)
                vanishing = True
                scale, last = mpmath.mpf(1), value
                continue
            if self._accepts(value, error) and moved**2 <= enough:
                # Half the digits are enough to confirm the value, if they are enough for
                # `_AGREEING`.
                return self._confirmed(value, before if self._digits > 14 else dps)
            if dps >= _JUDGED and not vanishing:
                unsettled = not error < abs(value) / 10
                if unsettled or moved ** (2 * highest / dps) > enough:
                    break
            vanishing = False
            scale, last = size(value), value
        value, error = self._estimate(self._working, size(last), _FINE_DEGREE)
        if not self._accepts(value, error):
            return None
        again, error = self._estimate(
            2 * self._working, size(value), _FINE_DEGREE + 1
        )
        if self._accepts(again, error) and change(again, value) ** 2 <= enough:
            return self._confirmed(again, self._working, _FINE_DEGREE)
        return None


def _between(low: mpmath.mpf, high: mpmath.mpf, where: mpmath.mpf) -> mpmath.mpf:
    """The point at `where`, from 0 to 1, of the way between the ends of a range, as
    quadrature samples it: half of the way to an infinite end is 1 from the other."""
    if mpmath.isinf(high):
        return low + mpmath.sign(high) * where / (1 - where)
    if mpmath.isinf(low):
        return high + mpmath.sign(low) * (1 - where) / where
    return low + (high - low) * where


# mpmath limitation, still in 1.3.0: quadrature estimates an absolute error, between the
# working precision and 1, and stops at the former, whatever the size of the values: the
# samples of an integrand with a value of `10^-30` agree at 20 digits after the first
# few, and `quad(sin, [0, inf])` is about `-6.6*10^23` with an error of 1, as good as 24
# digits.
def _scaled_quadrature(
    integrand: Callable, points: list[mpmath.mpf], scale: mpmath.mpf, degree: int | None
) -> _Estimate:
    """The integral of the integrand and the estimate of its error, computed for the
    integrand divided by `scale`, the size expected of the value, so that the estimate is
    relative to it. A much larger value is computed again divided by its own size. A much
    smaller one may be the noise of terms that cancel, whose estimate means nothing."""
    options = {} if degree is None else {"maxdegree": degree}

    def scaled(divisor: mpmath.mpf) -> _Estimate:
        value, error = mpmath.quad(
            lambda x: integrand(x) / divisor, points, error=True, **options
        )
        # An estimate of 1 only says that the values are far apart.
        return value * divisor, error * divisor if error < 1 else mpmath.inf

    value, error = scaled(scale)
    if mpmath.isfinite(value) and abs(value) > 10 * scale and error == mpmath.inf:
        value, error = scaled(abs(value))
    elif value and abs(value) <= scale * _noise(mpmath.mp.dps):
        error = mpmath.inf
    return value, error


def _noise(dps: int) -> mpmath.mpf:
    """How far below the size of its terms, at a precision, a value may be noise: by half
    the digits, which are those gained where the precision is doubled."""
    return mpmath.mpf(10) ** (GUARD - dps // 2)


def _within(value: mpmath.mpf, error: mpmath.mpf, digits: int) -> bool:
    """Whether a quadrature's value is finite and its error within `digits` of it."""
    return bool(mpmath.isfinite(value)) and error <= abs(value) * mpmath.mpf(10) ** (
        -digits
    )


def _by_periods(
    integral: sp.Integral,
    integrand: Callable,
    ends: list[mpmath.mpf],
    inner: list[mpmath.mpf],
    digits: int,
) -> mpmath.mpf | mpmath.mpc | None:
    """The value of an integral over an infinite range whose integrand oscillates, or
    None if it can't be found to `digits`.

    Tanh-sinh quadrature crowds the infinitely many oscillations of `INT(COS(x)/(x^5*
    LN(x)^2), x, #e, inf)` toward the infinite end, and its error estimate stays above
    the digits asked for. mpmath's `quadosc` instead integrates one half period at a
    time and extrapolates the sum of the pieces. Extrapolation also gives a finite value
    to a divergent integral (`INT(SIN(x), x, 0, inf)` comes out 1), so it is used only
    where the integral is proved to converge toward each infinite end (see
    `convergent_toward`), and only with a period, that of its sines and cosines (see
    `_period`). The finite stretch, up to a period past the last break, is integrated as
    usual. `quadosc` estimates no error, so the value is computed again at a higher
    precision, with the pieces shifted by a quarter period, and taken only if the two
    agree to `digits`.
    """
    from rederive.engine.integration.definite import convergent_toward

    variable, low, high = integral.limits[0]
    if not (low.is_infinite or high.is_infinite):
        return None
    period = _period(integral.function, variable)
    if period is None:
        return None
    for end in (low, high):
        if end.is_infinite and not convergent_toward(
            integral.function, variable, end
        ):
            return None
    bottom, top = sorted(ends)
    orientation = 1 if ends[0] <= ends[1] else -1
    working = mpmath.mp.dps

    def value(dps: int, shift: int) -> mpmath.mpf | mpmath.mpc | None:
        with mpmath.workdps(dps):
            step = mpmath.mpf(str(period.evalf(dps + GUARD)))
            beyond = step * (1 + mpmath.mpf(shift) / 4)
            finite = [point for point in (bottom, *inner, top) if mpmath.isfinite(point)]
            start = bottom if mpmath.isfinite(bottom) else min(finite, default=0) - beyond
            stop = top if mpmath.isfinite(top) else max(finite, default=0) + beyond
            total, error = mpmath.quad(integrand, [start, *inner, stop], error=True)
            if not _within(total, error, digits):
                return None
            if not mpmath.isfinite(top):
                total += mpmath.quadosc(
                    integrand, [stop, mpmath.inf], zeros=lambda n: stop + n * step / 2
                )
            if not mpmath.isfinite(bottom):
                total += mpmath.quadosc(
                    lambda t: integrand(-t),
                    [-start, mpmath.inf],
                    zeros=lambda n: -start + n * step / 2,
                )
            return orientation * total

    first = value(working, 0)
    if first is None:
        return None
    second = value(working + GUARD, 1)
    if second is None or not mpmath.isfinite(second):
        return None
    if abs(first - second) > abs(second) * mpmath.mpf(10) ** (-digits):
        return None
    return second


def _period(integrand: sp.Basic, variable: sp.Basic) -> sp.Basic | None:
    """A period of the integrand's trigonometric calls, or None if some call's argument
    isn't linear in the variable with a real slope, or the slopes aren't all rational
    multiples of one another, or there are none."""
    slopes = set()
    for call in integrand.atoms(TrigonometricFunction):
        if not call.has(variable):
            continue
        argument = sp.expand(call.args[0])
        slope = argument.coeff(variable)
        if (
            (argument - slope * variable).has(variable)
            or not slope.is_number
            or slope.is_extended_real is not True
            or slope.is_zero is not False
        ):
            return None
        slopes.add(abs(slope))
    if not slopes:
        return None
    base = next(iter(slopes))
    ratios = [slope / base for slope in slopes]
    if not all(ratio.is_Rational for ratio in ratios):
        return None
    return 2 * sp.pi / (base * sp.gcd_list(ratios))


def _breaks(
    integrand: sp.Basic, variable: sp.Basic, low: mpmath.mpf, high: mpmath.mpf
) -> list[mpmath.mpf]:
    """The points strictly between the ends, in increasing order, where the integrand
    may be singular: real roots of a polynomial argument of a logarithm or absolute
    value, or of a base with a fractional or negative exponent. Other singularities
    aren't looked for."""
    bottom, top = sorted((low, high))
    found = set()
    arguments = [call.args[0] for call in integrand.atoms(sp.log, sp.Abs)]
    arguments += [
        power.base
        for power in integrand.atoms(sp.Pow)
        if not (power.exp.is_Integer and power.exp > 0)
    ]
    for argument in arguments:
        if not argument.has(variable) or argument.is_polynomial(variable) is not True:
            continue
        try:
            roots = sp.Poly(argument, variable).real_roots()
        except Exception:
            continue
        for root in roots:
            point = mpmath.mpf(str(sp.N(root, mpmath.mp.dps + GUARD)))
            if bottom < point < top:
                found.add(point)
    return sorted(found)


def _parts(value: sp.Basic) -> tuple[sp.Basic, sp.Basic] | None:
    """`value`'s real and imaginary parts, if both are floats or rationals."""
    real, imaginary = value.as_real_imag()
    parts = []
    for number in (real, imaginary):
        if isinstance(number, sp.Float):
            # No significant digits: sympy couldn't distinguish the value from zero.
            parts.append(sp.Integer(0) if number._prec <= 1 else number)
        elif number.is_Rational:
            parts.append(number)
        else:
            return None
    return parts[0], parts[1]
