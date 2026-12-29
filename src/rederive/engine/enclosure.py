"""Integer parts of numbers, proved.

`FLOOR(u)` of a number `u` is the integer `k` with `k <= u < k + 1`. Sympy finds it by
evaluating `u` in floating point, which goes wrong where the digits cancel: the
remainders of a continued fraction of `SQRT(2)` are differences of large multiples of
`SQRT(2)` and large integers, and sympy takes the floor of the quotient of two, which
is `SQRT(2) + 1`, to be 68719476735 where they have 73 digits. Here the integer part
is only ever an integer proved to be it.

The proof encloses `u` between two binary fractions by interval arithmetic: each
operation rounds its lower bound down and its upper bound up, so the true value lies
between them however the digits cancel. Sums, products, quotients, integer powers and
square roots are rounded exactly as directed, and the elementary functions as mpmath's
interval arithmetic rounds them. Where both bounds have the same floor, that floor is
`u`'s. Where they lie on either side of an integer `k`, `u` may be `k` exactly, as
`(SQRT(2) + 1)*(SQRT(2) - 1)` is 1, which no enclosure shows: `u - k` is then shown to be
zero by exact algebra, its expansion or its minimal polynomial. Otherwise the
enclosure is narrowed at a higher precision. It starts at twice the bits of the largest
integer in `u`, which is enough for such a difference of multiples, and stops at one
set by the size of all of them; an integer part not proved by then is left undecided.

The same enclosure bounds the constants of an equation that NSOLVE proves has no root
on part of an interval (see `bounds`).
"""

from __future__ import annotations

from collections.abc import Callable

import sympy as sp
from mpmath.libmp import (
    finf,
    fninf,
    fzero,
    from_int,
    from_rational,
    libmpi,
    mpf_floor,
    mpf_lt,
    mpf_sign,
    round_ceiling,
    round_floor,
    to_int,
)
from sympy.core.cache import cacheit

from rederive.engine import reach

__all__ = [
    "POWERS",
    "algebraic_zero",
    "bounds",
    "proved_ceiling",
    "proved_floor",
    "proved_sign",
]

#: An interval of binary fractions, the lower bound first, as mpmath's interval
#: arithmetic holds one.
Interval = tuple[tuple, tuple]

#: Heads that are the power of their first argument to their second, as `sp.Pow` is.
#: The module defining such a head adds it here.
POWERS: set[type] = {sp.Pow}

#: The interval holding 1 alone.
_ONE: Interval = (from_int(1), from_int(1))

#: The least working precision, in bits.
_LEAST = 64

#: The precision is multiplied by this much each time an enclosure is too wide.
_STEP = 4

#: The largest magnitude, in bits, of a number whose integer part is looked for. Past it
#: the integer itself would be too big to be worth writing.
_LARGEST = 1 << 20


def proved_floor(value: sp.Expr) -> sp.Basic | None:
    """The floor of the number `value`, a complex one's taken in each coordinate, or
    None where it isn't proved."""
    return _in_coordinates(value, _real_floor)


def proved_ceiling(value: sp.Expr) -> sp.Basic | None:
    """The ceiling of the number `value`, a complex one's taken in each coordinate, or
    None where it isn't proved."""

    def ceiling(part: sp.Expr) -> sp.Integer | None:
        below = _real_floor(-part)
        return None if below is None else -below

    return _in_coordinates(value, ceiling)


@cacheit
def proved_sign(value: sp.Expr) -> int | None:
    """1 or -1 for a real number `value` that an enclosure shows positive or negative,
    None where the enclosure holds zero or `value` holds something it doesn't bound.

    Sympy tells the sign of a number from its floating-point value, and where the
    digits cancel, as in a difference of large multiples of `SQRT(2)` and large
    integers, tries its minimal polynomial, which takes milliseconds that grow with the
    digits and then often decides nothing.
    """
    if value.is_Rational:
        return (value.p > 0) - (value.p < 0) or None
    if value.has(sp.I):
        return None
    sizes = _sizes(value)
    if sizes is None:
        return None
    try:
        low, high = _enclosure(value, 2 * sizes[0] + _LEAST)
    except _Unenclosed:
        return None
    if mpf_sign(low) > 0:
        return 1
    if mpf_sign(high) < 0:
        return -1
    return None


def _in_coordinates(
    value: sp.Expr, rounded: Callable[[sp.Expr], sp.Integer | None]
) -> sp.Basic | None:
    """`rounded` of a real `value`, or of each coordinate of a complex one; None if
    any is not proved.

    A value that the enclosure bounds is real, as the enclosure takes no root or
    logarithm of a negative number, so only one it can't bound is split into its
    coordinates.
    """
    if not value.has(sp.I):
        try:
            return rounded(value)
        except _Unenclosed:
            pass
    real, imaginary = value.as_real_imag()
    if real.has(sp.I, sp.re, sp.im) or imaginary.has(sp.I, sp.re, sp.im):
        return None
    try:
        whole = rounded(real)
        part = None if whole is None else rounded(imaginary)
    except _Unenclosed:
        return None
    if part is None:
        return None
    return whole if part == 0 else whole + sp.I * part


def _real_floor(value: sp.Expr) -> sp.Integer | None:
    """The floor of the real number `value`, or None where it isn't proved;
    `_Unenclosed` where `value` holds something the enclosure doesn't bound."""
    if value.is_Rational:
        return sp.Integer(value.p // value.q)
    sizes = _sizes(value)
    if sizes is None:
        raise _Unenclosed
    largest, total = sizes
    precision = 2 * largest + _LEAST
    limit = max(16 * _LEAST, _STEP * total)
    tried: set[int] = set()
    while precision <= limit:
        low, high = _enclosure(value, precision)
        if low in (finf, fninf) or high in (finf, fninf):
            return None
        needed = max(_magnitude(low), _magnitude(high)) + _LEAST
        if needed > _LARGEST:
            return None
        if needed > precision:
            # The enclosure carries too few bits for the integer part of a big number.
            precision = 2 * needed
            limit = max(limit, _STEP * precision)
            continue
        whole = to_int(mpf_floor(low))
        if mpf_lt(high, from_int(whole + 1)):
            return sp.Integer(whole)
        crossed = whole + 1
        if mpf_lt(high, from_int(crossed + 1)) and crossed not in tried:
            tried.add(crossed)
            if _equals(value, crossed):
                return sp.Integer(crossed)
        precision *= _STEP
    return None


def bounds(value: sp.Expr) -> tuple[Interval, Interval | None] | None:
    """Bounds on the number `value`: on its real part, and on its imaginary part or
    None for a real number; None if it holds something not bounded here. A complex
    power such as `SQRT(2)^#i` is split into its parts written with `#e`.

    The bounds hold `value` however its digits cancel. They are worked out at twice
    the bits of the largest integer in a part plus `2*_LEAST`, which tells a difference
    of large multiples of a root from zero.
    """
    if not value.has(sp.I):
        try:
            return _part_bounds(value), None
        except _Unenclosed:
            pass
    for written in (value, value.rewrite(sp.exp)):
        real, imaginary = written.as_real_imag()
        if not (real.has(sp.I, sp.re, sp.im) or imaginary.has(sp.I, sp.re, sp.im)):
            break
    else:
        return None
    try:
        return _part_bounds(real), None if imaginary == 0 else _part_bounds(imaginary)
    except _Unenclosed:
        return None


def _part_bounds(value: sp.Expr) -> Interval:
    """Bounds on the real number `value` (see `bounds`), or `_Unenclosed`."""
    sizes = _sizes(value)
    if sizes is None:
        raise _Unenclosed
    return _enclosure(value, 2 * (sizes[0] + _LEAST))


def _magnitude(bound: tuple) -> int:
    """The number of bits in the integer part of the binary fraction `bound`."""
    if bound == fzero:
        return 0
    _, mantissa, exponent, size = bound
    return max(0, exponent + size)


def _sizes(value: sp.Expr) -> tuple[int, int] | None:
    """The bit length of the largest numerator or denominator in `value` and the total
    of all of them, or None if `value` holds something other than numbers."""
    largest = total = 0
    for atom in value.atoms():
        if isinstance(atom, sp.Rational):
            for part in (atom.p, atom.q):
                size = abs(part).bit_length()
                largest = max(largest, size)
                total += size
        elif isinstance(atom, sp.Float):
            size = atom._prec
            largest = max(largest, size)
            total += size
        elif not isinstance(atom, sp.NumberSymbol):
            return None
    return largest, total


def _equals(value: sp.Expr, whole: int) -> bool:
    """Whether `value` is exactly the integer `whole`, shown by exact algebra: the
    expansion of the difference, or its minimal polynomial being the variable."""
    difference = value - whole
    if difference == 0:
        return True
    if not reach.manageable(difference):
        return False
    return sp.expand(difference) == 0 or algebraic_zero(difference) is True


def algebraic_zero(value: sp.Expr) -> bool | None:
    """Whether an algebraic number is zero by its minimal polynomial, if small.

    Composing the minimal polynomials of a sum or product can require factoring
    a polynomial of the product of their degrees, even if the answer is linear.
    Count a q-th root as a factor q and a cosine of p*pi/q as at most half the
    degree of the field of 2q-th roots of unity, by conjugate pairing.
    """
    if not reach.manageable(value, nodes=100, power=64, bits=1024):
        return None
    degree = 1
    pending = [value]
    while pending:
        part = pending.pop()
        if part.is_Rational:
            continue
        if part.is_Add or part.is_Mul:
            pending.extend(part.args)
        elif part.is_Pow and part.exp.is_Rational:
            degree *= part.exp.q
            pending.append(part.base)
        elif part is sp.I:
            degree *= 2
        elif part.func in (sp.sin, sp.cos):
            turn = part.args[0] / sp.pi
            if not turn.is_Rational:
                return None
            if part.func is sp.sin:
                turn = sp.S.Half - turn
            if turn.q > 128:
                return None
            degree *= max(1, int(sp.totient(2 * turn.q)) // 2)
        else:
            return None
        if degree > 64:
            return None
    unknown = sp.Dummy()
    try:
        return sp.minimal_polynomial(value, unknown) == unknown
    except Exception:
        return None


def _enclosure(value: sp.Expr, precision: int) -> Interval:
    """Bounds on the real number `value`, worked out at `precision` bits;
    `_Unenclosed` if it holds something not bounded here."""
    try:
        return _enclosed(value, precision)
    except (ArithmeticError, ValueError):
        raise _Unenclosed from None


class _Unenclosed(Exception):
    """The expression holds something `_enclosed` doesn't bound."""


def _enclosed(value: sp.Basic, precision: int) -> Interval:
    """Bounds on `value`, or `_Unenclosed`."""
    if isinstance(value, sp.Integer):
        number = from_int(int(value))
        return libmpi.mpi_pos((number, number), precision)
    if isinstance(value, sp.Rational):
        return (
            from_rational(value.p, value.q, precision, round_floor),
            from_rational(value.p, value.q, precision, round_ceiling),
        )
    if isinstance(value, sp.Float):
        return libmpi.mpi_pos((value._mpf_, value._mpf_), precision)
    if value is sp.pi:
        return libmpi.mpi_pi(precision)
    if value is sp.E:
        return libmpi.mpi_exp(_ONE, precision)
    if isinstance(value, sp.Add):
        terms = [_enclosed(term, precision) for term in value.args]
        total = terms[0]
        for term in terms[1:]:
            total = libmpi.mpi_add(total, term, precision)
        return total
    if isinstance(value, sp.Mul):
        factors = [_enclosed(factor, precision) for factor in value.args]
        product = factors[0]
        for factor in factors[1:]:
            product = libmpi.mpi_mul(product, factor, precision)
        return product
    if type(value) in POWERS:
        return _power(*value.args, precision)
    if isinstance(value, sp.exp):
        return libmpi.mpi_exp(_enclosed(value.args[0], precision), precision)
    function = _FUNCTIONS.get(type(value))
    if function is not None and len(value.args) == 1:
        inner = _enclosed(value.args[0], precision)
        return function(inner, precision)
    raise _Unenclosed


def _power(base: sp.Basic, exponent: sp.Basic, precision: int) -> Interval:
    """Bounds on `base^exponent`: an integer power of any base, or a positive base's
    power."""
    inner = _enclosed(base, precision)
    if isinstance(exponent, sp.Integer):
        if exponent < 0 and not _positive(inner) and not _negative(inner):
            raise _Unenclosed
        return libmpi.mpi_pow_int(inner, int(exponent), precision)
    if not _positive(inner):
        raise _Unenclosed
    if exponent == sp.S.Half:
        return libmpi.mpi_sqrt(inner, precision)
    if exponent == -sp.S.Half:
        return libmpi.mpi_div(_ONE, libmpi.mpi_sqrt(inner, precision), precision)
    power = _enclosed(exponent, precision)
    return libmpi.mpi_pow(inner, power, precision)


def _positive(bounds: Interval) -> bool:
    """Whether every value between `bounds` is positive."""
    return mpf_sign(bounds[0]) > 0


def _negative(bounds: Interval) -> bool:
    """Whether every value between `bounds` is negative."""
    return mpf_sign(bounds[1]) < 0


def _logarithm(bounds: Interval, precision: int) -> Interval:
    """Bounds on the logarithm, of a positive number only."""
    if not _positive(bounds):
        raise _Unenclosed
    return libmpi.mpi_log(bounds, precision)


def _hyperbolic(which: int) -> Callable[[Interval, int], Interval]:
    """Bounds on the hyperbolic cosine (`which` 0) or sine (1)."""

    def bounded(bounds: Interval, precision: int) -> Interval:
        return libmpi.mpi_cosh_sinh(bounds, precision)[which]

    return bounded


def _arcsine(bounds: Interval, precision: int) -> Interval:
    """Bounds on the arcsine, of a number between -1 and 1 only.

    The arcsine is increasing, so its bounds are those at the ends, each worked out as
    `2*ATAN(u/(1 + SQRT(1 - u^2)))` in interval arithmetic.
    """
    low, high = bounds
    if mpf_lt(low, from_int(-1)) or mpf_lt(from_int(1), high):
        raise _Unenclosed

    def at(end: tuple) -> Interval:
        point = (end, end)
        rest = libmpi.mpi_sub(_ONE, libmpi.mpi_mul(point, point, precision), precision)
        denominator = libmpi.mpi_add(_ONE, libmpi.mpi_sqrt(rest, precision), precision)
        half = libmpi.mpi_atan(libmpi.mpi_div(point, denominator, precision), precision)
        return libmpi.mpi_add(half, half, precision)

    return at(low)[0], at(high)[1]


def _arccosine(bounds: Interval, precision: int) -> Interval:
    """Bounds on the arccosine, `pi/2 - ASIN(u)`, of a number between -1 and 1 only."""
    pi = libmpi.mpi_pi(precision)
    quarter_turn = libmpi.mpi_div(pi, (from_int(2), from_int(2)), precision)
    return libmpi.mpi_sub(quarter_turn, _arcsine(bounds, precision), precision)


#: The functions of one argument bounded here, by their bounds on an interval.
_FUNCTIONS: dict[type, Callable[[Interval, int], Interval]] = {
    sp.log: _logarithm,
    sp.sin: libmpi.mpi_sin,
    sp.cos: libmpi.mpi_cos,
    sp.tan: libmpi.mpi_tan,
    sp.atan: libmpi.mpi_atan,
    sp.asin: _arcsine,
    sp.acos: _arccosine,
    sp.Abs: libmpi.mpi_abs,
    sp.cosh: _hyperbolic(0),
    sp.sinh: _hyperbolic(1),
}
