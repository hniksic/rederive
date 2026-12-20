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
Rational notation prints them so. All 228 it gave for exact rationals at 1 to 30
digits were convergents of the value, which is why convergents are used here, but which
convergent it picks isn't reproduced. Albert Rich (DERIVE Newsletter #54, p.7)
describes muLISP's rounding as the closest rational whose numerator and denominator
have at most 4*CEILING(5*digits + 6, 6) bits between them, integers and reciprocals
exempt. Derive's choices cluster around that size, but no budget reproduces them, nor
any tolerance: of two consecutive convergents of the same bit lengths it may keep the
farther one, 583/4827 for 16171814/133895929 at six digits, and it may show a digit
the value doesn't have, `3.141592652` for `APPROX(3.141592653, 10)`. So Rederive's
rational agrees with Derive's to the precision, not digit for digit. Derive's
irrationals add the error of its own evaluation: its SQRT(10001) at six digits is
180109/1801, though 20001/200 is a convergent two hundred times nearer. `test_manual`'s
`NOT_YET_HELD` records which manual pages this affects.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterable, Iterator, Sequence, Set
from contextlib import contextmanager
from contextvars import ContextVar
from decimal import Decimal
from fractions import Fraction
from typing import ParamSpec, TypeVar

import mpmath
import sympy as sp
from sympy.core.relational import Relational
from sympy.functions.elementary.trigonometric import TrigonometricFunction

from rederive.engine import elementary  # noqa: F401 (replaces evaluations of sympy)
from rederive.engine.context import Context, Precision
from rederive.engine.notation import exponent
from rederive.engine.vectors import Vector

__all__ = [
    "GUARD",
    "approximated",
    "approximation_digits",
    "carried",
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

_TEN = Fraction(10)


#: The magnitude, as a power of ten, from which a number is shown in scientific notation
#: rather than with all its integer digits.
_SHOWN_WHOLE = 4

_TENTH = Fraction(1, 10)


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
    sign = -1 if value < 0 else 1
    value = abs(value)
    tolerance = value * Fraction(1, 10 ** (digits + 1))
    shown = _shown(value, digits)
    low, high = value - tolerance, value + tolerance
    if cut:
        low = max(low, shown)
    found = _first_convergent_between(value, low, high)
    if _shown(found, digits) == found:
        other = _simplest_between(low, high)
        if _shown(other, digits) != other:
            found = other
    # The interval may hold several rationals over the same denominator; pick the
    # nearest. For an integer this is the value's rounding: `10^7*355/113` lies
    # between six integers, and 31415929 is the right one. A convergent with a larger
    # denominator is already the nearest over it; `inside` guards the rational that
    # stands in for one.
    denominator = found.denominator
    nearest = Fraction(round(value * denominator), denominator)
    inside = low <= nearest <= high
    return sign * (nearest if inside else found)


def _shown(value: Fraction, digits: int) -> Fraction:
    """The positive `value` truncated to the digits it is shown with."""
    unit = _TEN ** (exponent(value) - digits + 1)
    if exponent(value) < _SHOWN_WHOLE and unit > _TENTH:
        # A number below 10^4 is shown with all its integer digits and one after the
        # point, however few digits are asked for, so that digit must be its own:
        # 365.92... to three digits shows as 365.9.
        unit = _TENTH
    return value // unit * unit


def _first_convergent_between(value: Fraction, low: Fraction, high: Fraction) -> Fraction:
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
    previous_numerator, numerator = 0, 1
    previous_denominator, denominator = 1, 0
    while bottom:
        whole, rest = divmod(top, bottom)
        previous_numerator, numerator = numerator, whole * numerator + previous_numerator
        previous_denominator, denominator = (
            denominator,
            whole * denominator + previous_denominator,
        )
        convergent = Fraction(numerator, denominator)
        if low <= convergent <= high:
            return convergent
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
            # Approximate each number as a whole, then round any remaining rationals
            # (e.g. a coefficient multiplied into a rational).
            #
            # The second pass skips what the first rounded, since rounding is not
            # idempotent: the tolerance is measured from the new value, so it could
            # reach a simpler rational a whole tolerance away and lose a digit.
            approximate: set[sp.Rational] = set()
            expression = rescaled(expression, digits)
            result = _rounded(
                _approximated(expression, digits, approximate, rounding=True),
                digits,
                approximate,
            )
            _note(_atoms(result, sp.Rational), digits)
            return result
        case Precision.MIXED:
            approximate = set()
            result = _approximated(expression, digits, approximate)
            # A complex approximation is noted by its parts, as the printer writes them.
            _note(
                (part for n in approximate for part in _atoms(n, sp.Rational)), digits
            )
            return result
    return expression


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
    return _numbers_carried(value, _working(context))


def carried_out(value: sp.Basic, context: Context) -> sp.Basic:
    """`value`, computed under `context`, as handed to a computation at another
    precision, as a function with a local `Precision` setting returns it: under
    Approximate, its numbers rounded to working precision (see `carried`), as the
    precision's last step, and as it is under any other precision."""
    if context.precision is not Precision.APPROXIMATE:
        return value
    return approximated(value, _working(context))


def _working(context: Context) -> Context:
    """`context` at working precision, `GUARD` digits past its own."""
    return context.with_precision(
        Precision.APPROXIMATE, context.precision_digits + GUARD
    )


def _numbers_carried(value: sp.Basic, working: Context) -> sp.Basic:
    contained = _elementwise(value, lambda e: _numbers_carried(e, working))
    if contained is not None:
        return contained
    if isinstance(value, Vector):
        return _vector_carried(value, working)
    if isinstance(value, sp.Rational):
        # What `approximated` makes of a rational, without walking it as an expression.
        result = simplest_rational(value, working.precision_digits, exact=True)
        _note([result], working.precision_digits)
        return result
    if not isinstance(value, sp.Expr) or not value.is_number:
        return value
    token = _noted.set(None)
    try:
        rounded = approximated(value, working)
    finally:
        _noted.reset(token)
    if _written_size(value) <= _written_size(rounded):
        return value
    _note(_atoms(rounded, sp.Rational), working.precision_digits)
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


def _vector_carried(vector: Vector, working: Context) -> Vector:
    """`_numbers_carried` of a vector: each element carried.

    A program carries the vector it builds at every step, so a vector that carrying
    leaves as it is, or makes, remembers that, with the digits and the record of
    approximations it was carried for (see `noting_approximations`): carried again
    under them, it is returned at once. Its numbers were recorded when it was first
    carried. A made vector is marked too: carried again, its numbers would only be
    rounded a second time, each by up to its tolerance.
    """
    digits = working.precision_digits
    noted = _noted.get()
    state = vector.__dict__
    known = state.get(_CARRIED_AS)
    if known is not None and known[0] == digits and known[1] is noted:
        return vector
    base = state.get(_CARRIED_FROM)
    if base is not None and base[0][0] == digits and base[0][1] is noted:
        # Made by a list function from a vector carried so, with `added` new.
        if all(_unchanged(element, working) for element in base[1]):
            state[_CARRIED_AS] = (digits, noted)
            return vector
    elements = [_numbers_carried(element, working) for element in vector.args]
    if all(
        new is old or (type(new) is type(old) and new == old)
        for new, old in zip(elements, vector.args, strict=True)
    ):
        state[_CARRIED_AS] = (digits, noted)
        return vector
    made = Vector(*elements)
    made.__dict__[_CARRIED_AS] = (digits, noted)
    return made


def _unchanged(element: sp.Basic, working: Context) -> bool:
    """Whether carrying `element` leaves it as it is (see `_vector_carried`)."""
    new = _numbers_carried(element, working)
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
_noted: ContextVar[dict[Fraction, int] | None] = ContextVar("noted", default=None)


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
    return noted is not None and value in noted


def approximation_digits(value: Fraction) -> int | None:
    """The digits the approximation `value` was made to by the current command, the
    fewest if it was made more than once, or None if it is no approximation."""
    noted = _noted.get()
    return None if noted is None else noted.get(value)


def _note(numbers: Iterable[sp.Rational], digits: int) -> None:
    """Record `numbers` as approximations the current command made to `digits`."""
    noted = _noted.get()
    if noted is None:
        return
    for number in numbers:
        value = _fraction(number)
        known = noted.get(value)
        if known is None or digits < known:
            noted[value] = digits


def _atoms(expression: sp.Basic, kind: type) -> set:
    try:
        return expression.atoms(kind)
    except Exception:
        return set()


def _fraction(number: sp.Rational) -> Fraction:
    return Fraction(int(number.p), int(number.q))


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
    rational = sp.Rational(number)
    numerator, denominator = int(rational.p), int(rational.q)
    if exact and numerator:
        magnitude = Fraction(abs(numerator), denominator)
        if _shown(magnitude, digits) == magnitude:
            return rational
    if numerator.bit_length() + denominator.bit_length() <= _REMEMBERED_BITS:
        return sp.Rational(*_simplest_ratio(numerator, denominator, digits, cut))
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
            numeric = [arg for arg in node.args if arg.is_number]
            if 1 < len(numeric) < len(node.args):
                rest = [arg for arg in node.args if not arg.is_number]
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
        return expression.is_number and not isinstance(
            expression, (sp.Rational, sp.Float)
        )
    return (
        expression.is_number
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
    if _oscillating_without_end(part):
        return None
    value = _evalf(part, digits)
    parts = _parts(value)
    if parts is None:
        return None
    if (
        _unresolved_imaginary(value)
        and part.has(sp.I)
        and sp.count_ops(part) <= _TINY_SIZE
    ):
        parts = _imaginary_resolved(part, digits, parts)
    composed = _composed(part)
    if composed:
        parts = _settled_parts(part, digits, parts)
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
            if composed:
                parts = _settled_parts(part, digits + extra, parts)
    return parts


# SymPy limitation, in 1.14 (1.15.0rc3 not checked): evalf integrates over an infinite
# range by tanh-sinh quadrature at a rising precision, up to `maxn` digits, and on an
# oscillating integrand that never settles: `N(Integral(sin(x)*log(x), (x, 1, oo)), 15,
# maxn=1000)` runs for many minutes. Its quadrature for oscillation must be asked for
# (`quad="osc"`), and it estimates no error.
def _oscillating_without_end(part: sp.Basic) -> bool:
    """Whether `part` holds an integral over an infinite range of an integrand with a
    trigonometric function of the variable. Such an integral is left whole where
    `_with_integrals_by_quadrature` doesn't find its value, since sympy won't either."""
    for integral in _atoms(part, sp.Integral):
        for limit in integral.limits:
            if len(limit) != 3 or not (limit[1].is_infinite or limit[2].is_infinite):
                continue
            if any(
                call.has(limit[0])
                for call in integral.function.atoms(TrigonometricFunction)
            ):
                return True
    return False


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
) -> tuple[sp.Basic, sp.Basic]:
    """The parts of `part`, evaluated again at more digits until two evaluations agree
    to `digits`. At `MAX_DIGITS` the last evaluation is kept.
    """
    working = digits
    while working < MAX_DIGITS:
        working = min(2 * working + GUARD, MAX_DIGITS)
        again = _parts(_evalf(part, working))
        if again is None:
            return parts
        if _agree(parts, again, digits):
            return parts
        parts = again
    return parts


def _agree(
    one: tuple[sp.Basic, sp.Basic], other: tuple[sp.Basic, sp.Basic], digits: int
) -> bool:
    """Whether two evaluations of a complex number agree to `digits` significant
    digits of its magnitude."""
    size = max(abs(part) for part in (*one, *other))
    tolerance = size * sp.Rational(1, 10**digits)
    return all(abs(a - b) <= tolerance for a, b in zip(one, other))


#: Below this, an exponent is taken to give 0 when integrating over an infinite range.
#: Far smaller than any digit an answer shows, and still cheap to compute: `#e^-x` for
#: `x` of `10^434` takes milliseconds, while `10^43429` takes minutes.
_VANISHING = -(10**6)


# SymPy limitation, still in 1.15.0rc3: `N(Integral(log(t)/(1 - t), (t, 1, -1)))` is `oo`,
# though the integral is finite, about `2.467 - 2.178*I`: the quadrature samples the
# midpoint 0, where the integrand is infinite, and the evalf documentation says to split
# an integral at such a point.
def _with_integrals_by_quadrature(part: sp.Basic, digits: int) -> sp.Basic:
    """`part` with each numeric definite integral replaced by its value by quadrature.

    Sympy's own evaluation goes wrong through a singularity: ZETA.MTH's `DILOG(-1)`,
    `INT(LN(t)/(1 - t), t, 1, -1)`, passes the branch point of the logarithm at 0, and
    sympy answers `inf`, though the integral is finite. Here the range is cut where the
    integrand may be singular (see `_breaks`), and the quadrature is done once at
    working precision. An integral whose error estimate is not within the digits asked
    for is left to sympy.

    Quadrature over an infinite range samples the integrand far out, and for
    BESSEL.MTH's `INT(#e^(-z*COSH(t))*COSH(n*t), t, 0, inf)` that means `#e^-x` for `x`
    so large that computing it (to a precision that grows with `x`) never ends, though
    the value is far below any digit shown. So an exponential gives 0 past
    `_VANISHING`.
    """

    def numeric(found: sp.Basic) -> bool:
        if not isinstance(found, sp.Integral) or len(found.limits) != 1:
            return False
        return len(found.limits[0]) == 3 and found.is_number

    try:
        if not part.has(sp.Integral):
            return part
        return part.replace(
            numeric, lambda found: _quadrature(found, digits), simultaneous=False
        )
    except Exception:
        return part


def by_quadrature(integral: sp.Integral, digits: int) -> sp.Basic:
    """The value of a numeric definite integral by quadrature, as a decimal of `digits`
    digits, or the integral itself if the error estimate is not within them (see
    `_with_integrals_by_quadrature`)."""
    return _quadrature(integral, digits)


def _quadrature(integral: sp.Integral, digits: int) -> sp.Basic:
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
    value = _quadrature_value(integral, digits)
    if value is None:
        return integral
    real, imaginary = mpmath.re(value), mpmath.im(value)
    size, smaller = max(abs(real), abs(imaginary)), min(abs(real), abs(imaginary))
    if smaller and smaller < size * mpmath.mpf(10) ** -digits:
        real, imaginary = _quadrature_resolved(
            integral, digits, (real, imaginary), size, smaller
        )
    number = sp.Float(real, digits)
    return number + sp.Float(imaginary, digits) * sp.I if imaginary else number


def _quadrature_resolved(
    integral: sp.Integral,
    digits: int,
    parts: tuple[mpmath.mpf, mpmath.mpf],
    size: mpmath.mpf,
    smaller: mpmath.mpf,
) -> tuple[mpmath.mpf, mpmath.mpf]:
    """The parts of an integral's value one of which is below the precision of the
    other, the way `_resolved` finds them for a value sympy evaluates."""
    extra = int(mpmath.ceil(mpmath.log10(size / smaller))) + digits
    if extra <= digits + _TINY_REACH:
        value = _quadrature_value(integral, digits + extra)
        if value is not None:
            again = (mpmath.re(value), mpmath.im(value))
            small = 0 if abs(parts[0]) < abs(parts[1]) else 1
            if again[small] and abs(again[small] - parts[small]) <= abs(
                again[small]
            ) / 1000:
                return again
    zero = mpmath.mpf(0)
    return tuple(part if abs(part) == size else zero for part in parts)


# mpmath limitation, still in 1.3.0: quadrature's error estimate is at most 1, however
# far apart its successive approximations are, so `quad(sin, [0, inf])` is about
# `-6.6*10^23` with an error of 1, as good as 24 digits. An estimate of 1 says nothing,
# and the value is then taken only if Gauss-Legendre quadrature agrees with it.
def _quadrature_value(
    integral: sp.Integral, digits: int
) -> mpmath.mpf | mpmath.mpc | None:
    """The value of a numeric definite integral by quadrature, correct to `digits`
    digits of its magnitude, or None if it can't be found to them."""

    def end(value: sp.Basic) -> mpmath.mpf:
        if value.is_infinite:
            return mpmath.inf if value.is_extended_positive else -mpmath.inf
        return mpmath.mpf(str(value.evalf(digits + 2 * GUARD)))

    def exp(x):
        return mpmath.mpf(0) if mpmath.re(x) < _VANISHING else mpmath.exp(x)

    variable, low, high = integral.limits[0]
    try:
        integrand = sp.lambdify(
            variable, integral.function, modules=[{"exp": exp}, "mpmath"]
        )
        with mpmath.workdps(digits + GUARD):
            ends = [end(low), end(high)]
            inner = _breaks(integral.function, variable, *ends)
            if ends[0] > ends[1]:
                inner.reverse()
            points = [ends[0], *inner, ends[1]]
            value, error = mpmath.quad(integrand, points, error=True)
            if error >= 1 and _within(value, error, digits):
                again = mpmath.quad(integrand, points, method="gauss-legendre")
                error = max(error, abs(again - value))
            if not _within(value, error, digits):
                value = _by_periods(integral, integrand, ends, inner, digits)
            return value
    except Exception:
        return None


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
    second = value(working + GUARD, 1)
    if first is None or second is None or not mpmath.isfinite(second):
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
