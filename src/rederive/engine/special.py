"""The Bessel functions, Kummer's and Gauss's hypergeometric functions of the utility
library, with the exact values and closed forms sympy doesn't give by itself.

The Bessel functions are sympy's own. The hypergeometric functions `KUMMER(a, b, z)` and
`GAUSS(a, b, c, z)` are heads of their own, `Kummer` and `Gauss`. They aren't sympy's
`hyper` because sympy's `simplify` and `expand_func` run `hyperexpand` on every `hyper`,
which gives forms that hold on part of the plane only (`atanh(sqrt(z))/sqrt(z)`, with the
wrong sign of the imaginary part past the branch point once the inverse function is a
logarithm of a quotient), or in functions the notation has no name for.

Every closed form here holds wherever the function is defined, with each root and
logarithm on its principal branch, except at removable points such as `z = 0` in
`-LN(1 - z)/z`.
"""

from __future__ import annotations

import functools
import operator
from collections.abc import Callable
from typing import Any

import mpmath
import sympy as sp
from sympy.core.function import ArgumentIndexError

__all__ = ["Gauss", "Kummer", "bessel"]


# -- values in floating point ---------------------------------------------------------

#: The bits carried beyond those asked for and those known to be lost.
_GUARD = 20

#: The most bits carried to make up for those lost; a value that needs more has none.
_MOST_BITS = 10_000


def _size(value: sp.Basic) -> int:
    """The number of bits before the binary point of the number `value`, below 0 for a
    small one."""
    magnitude = mpmath.mag(value._to_mpmath(_GUARD))
    if not isinstance(magnitude, int):
        raise ValueError("no magnitude")
    return magnitude


# SymPy issue, still in 1.15.0rc3: a function is evaluated at arguments rounded to 5 bits
# more than are asked for, however sensitive it is to them. The sign of a number is read
# from a value of 2 bits, so `besselj(0, 10000001/3)`, whose argument loses its phase, is
# not negative to sympy, though it is about -0.00036, and the value of `hyper((1/3, 2/3),
# (1/2,), z)` at `z = 1 - 10**-7` is infinite.
def _numeric(
    function: Callable[..., Any],
    args: tuple[sp.Basic, ...],
    shifts: tuple[int, ...],
    prec: int,
    lost: int = 0,
) -> sp.Basic | None:
    """`function`, one of mpmath's, at the numbers `args`, right to `prec` bits, or None
    where it has no finite value there or needs more than `_MOST_BITS` bits to tell.

    Rounding the arguments to `w` bits changes the value `f` by about `2^-w` times its
    derivative and the size of the argument. The derivative is of the size of `function`
    at the arguments moved by `shifts`, a neighbor that is large next to `f` near a root
    and a singularity. So the arguments are taken to the bits asked for, those of their
    sizes and of the ratio of the neighbor to `f`, and `lost` more. A last argument `z`
    below 1 takes as many bits off the ratio as its size is below 0; what rounding a
    parameter `v` does to a power `z^v` grows with the logarithm of `z`, the digits of
    that size.
    """
    if not all(each.is_number for each in args):
        return None
    try:
        small = min(0, _size(args[-1])) if args[-1] != 0 else 0
        least = prec + _GUARD + lost + small.bit_length()
        least += sum(max(0, _size(x)) for x in args if x != 0)
        bits = least
        while bits <= prec + _MOST_BITS:
            values = [each._to_mpmath(bits) for each in args]
            # A neighbor may be 0 exactly, as at an extremum of a polynomial, which a sum
            # shows by canceling without end. One that cancels by more bits than mpmath
            # lets a value do, `1000*bits^(1/4) + 4*bits`, is no larger than the value.
            most = _MOST_BITS + 4 * bits
            try:
                with mpmath.workprec(bits):
                    value = function(*values)
                    moved = map(operator.add, values, shifts)
                    neighbor = function(*moved, zeroprec=most, maxprec=4 * most)
            except (ArithmeticError, ValueError, mpmath.libmp.NoConvergence):
                value = neighbor = mpmath.inf
            if value == 0 or not (mpmath.isfinite(value) and mpmath.isfinite(neighbor)):
                # A root or a singularity, or an argument rounded to one.
                bits *= 2
                continue
            ratio = mpmath.mag(neighbor) - mpmath.mag(value) if neighbor else 0
            needed = least + max(0, small + ratio)
            if bits >= needed:
                return sp.Expr._from_mpmath(value, prec)
            bits = needed
    except (TypeError, ValueError):
        pass
    return None


# -- the Bessel functions -------------------------------------------------------------

#: The size from which a Bessel function of half an odd integer stands by name: the closed
#: forms beyond are long and slow to simplify.
_HALF_INTEGER_BOUND = 12


def _half_integer_start(
    function: type[sp.Function], z: sp.Basic
) -> tuple[sp.Basic, sp.Basic, int, int]:
    """The values of `function` at the orders -1/2 and 1/2, and the signs `r` and `s` of
    its recurrence `f(v + 1) = r*2*v/z*f(v) + s*f(v - 1)` (see `_half_integer_bessel`)."""
    root = sp.sqrt(2 / sp.pi) / sp.sqrt(z)
    if function is sp.besselj:
        return root * sp.cos(z), root * sp.sin(z), 1, -1
    if function is sp.bessely:
        return root * sp.sin(z), -root * sp.cos(z), 1, -1
    if function is sp.besseli:
        return root * sp.cosh(z), root * sp.sinh(z), -1, 1
    decaying = sp.sqrt(sp.pi / 2) * sp.exp(-z) / sp.sqrt(z)
    return decaying, decaying, 1, 1


def _half_integer_bessel(
    function: type[sp.Function], value: sp.Basic, order: int
) -> sp.Basic:
    """The Bessel function `function` of the order `n + 1/2`, of an integer `n`, in closed
    form.

    The series of `BESSEL_J` gives `SQRT(2/pi)*SIN(z)/SQRT(z)` at order 1/2 and
    `SQRT(2/pi)*COS(z)/SQRT(z)` at order -1/2, and that of `BESSEL_I` the same with SINH
    and COSH. `BESSEL_Y(v, z)`, which is `(J(v)*COS(v*pi) - J(-v))/SIN(v*pi)`, is
    `-J(-1/2)` at order 1/2 and `J(1/2)` at order -1/2, and `BESSEL_K(±1/2, z)`, which is
    `pi/2*(BESSEL_I(-1/2, z) - BESSEL_I(1/2, z))`, is `SQRT(pi/2)*#e^(-z)/SQRT(z)`.
    These hold for every nonzero complex `z` with the principal square root, the negative
    reals included, where `SQRT(2/(pi*z))` would have the wrong sign. The recurrences
    `C(v + 1) + C(v - 1) = 2*v/z*C(v)` of J and Y, `I(v - 1) - I(v + 1) = 2*v/z*I(v)` and
    `K(v + 1) - K(v - 1) = 2*v/z*K(v)` reach the other orders (DLMF 10.6.1 and 10.29.1).
    """
    z = sp.Dummy("z")
    lower, upper, sign, back = _half_integer_start(function, z)
    # `lower` and `upper` are the orders `v - 1` and `v` as `v` moves from 1/2.
    for step in range(order):
        v = sp.Rational(2 * step + 1, 2)
        lower, upper = upper, sign * 2 * v / z * upper + back * lower
    for step in range(-order - 1):
        v = sp.Rational(-2 * step - 1, 2)
        lower, upper = back * (upper - sign * 2 * v / z * lower), lower
    result = upper if order >= 0 else lower
    result = sp.together(result).subs(z, value)
    return sp.factor_terms(result) if value.is_number else result


def _bessel_y_at_zero(order: sp.Basic) -> sp.Basic | None:
    """`BESSEL_Y(v, 0)`, the limit at 0, or None where the order doesn't decide it.

    `Y(n, z)` of a positive integer `n` grows as `-(n - 1)!/pi*(2/z)^n`, and `Y(-n, z)`
    is `(-1)^n*Y(n, z)`, so for an even order the limit is `-inf`, and for an odd one it
    changes sign with the side of 0, which is `±inf` as `1/0` is. A negative half of an
    odd integer gives 0, an order that is imaginary but not 0 no limit, and any other
    `±inf`.

    Derive gives -inf for every integer order. That departure is the maintainer's
    decision, made after reviewing Derive's answer; don't change it to follow Derive
    without asking.
    """
    if order.is_even:
        return -sp.oo
    if order.is_odd:
        return sp.zoo
    if order.is_integer is False:
        half = (order - sp.S.Half).is_integer
        real = sp.re(order).is_zero
        if half and order.is_negative:
            return sp.S.Zero
        if half and order.is_positive:
            return sp.zoo
        if real:
            return sp.nan
        if half is False and real is False:
            return sp.zoo
    return None


# SymPy evaluates a Bessel function also when `subs` or arithmetic rebuilds one, so only
# its own `eval` sees every value at 0.
_sympy_bessel_y = sp.bessely.eval.__func__
_sympy_bessel_y_leading = sp.bessely._eval_as_leading_term


# SymPy issue, still in 1.15.0rc3: `bessely(v, 0)` is `zoo` for every `v` with a nonzero
# real part, but `Y(-1/2, z)` is `J(1/2, z)`, which is 0 at 0, and so at every negative
# half of an odd integer, and for a nonzero even `v` the limit along the reals is `-oo`,
# as for `v = 0`.
def _bessel_y(cls: type[sp.Function], order: sp.Basic, value: sp.Basic) -> Any:
    """Sympy's `bessely.eval`, with the value at 0 by `_bessel_y_at_zero`."""
    if value.is_zero:
        return _bessel_y_at_zero(order)
    return _sympy_bessel_y(cls, order, value)


# SymPy issue, still in 1.15.0rc3: the leading term of `bessely(v, x)` at 0 is that of an
# integer order whatever `v` is, so `limit(bessely(-2/3, x), x, 0)` is `-oo`, where
# `Y(-2/3, x)` is `J(-2/3, x)/sqrt(3) + 2*J(2/3, x)/sqrt(3)`, which tends to `oo`.
def _bessel_y_leading(self: sp.Basic, x: sp.Basic, logx: Any, cdir: Any) -> sp.Basic:
    """Sympy's leading term of `bessely`, but that of its definition by `besselj` where
    the order is not an integer and the argument tends to 0."""
    order, value = self.args
    if order.is_integer is False and value.subs(x, 0).is_zero:
        return self.rewrite(sp.besselj).as_leading_term(x, logx=logx, cdir=cdir)
    return _sympy_bessel_y_leading(self, x, logx=logx, cdir=cdir)


# SymPy issue, still in 1.15.0rc3: `besselj(v, 0)` and `besseli(v, 0)` are `zoo` for a
# negative `v` not known to be an integer, but at a negative integer they are 0. And both
# rewrite `f(v, -x)` as `(-x)**v*x**(-v)*f(v, x)`, which at `x = 0` divides 0 by 0.
def _of_first_kind(function: type[sp.Function]) -> classmethod:
    """The `eval` of `function`, `besselj` or `besseli`, with its value at 0 undecided
    where it depends on whether the order is an integer, and with the sign of an argument
    that may be 0 taken out for an integer order only."""
    evaluated = function.eval.__func__

    def evaluate(cls: type[sp.Function], order: sp.Basic, value: sp.Basic) -> Any:
        if value.is_zero:
            if sp.re(order).is_negative and order.is_integer is None:
                return None
        elif (
            not order.is_integer
            and value.is_zero is None
            and value.could_extract_minus_sign()
            and not value.has(sp.exp_polar, sp.polar_lift)
        ):
            return None
        return evaluated(cls, order, value)

    return classmethod(evaluate)


def _bessel_numeric(self: sp.Basic, prec: int) -> sp.Basic | None:
    """The `_eval_evalf` of sympy's Bessel functions. The derivative by the argument is
    `v/z*f(v, z)` and, but for its sign, `f(v + 1, z)`."""
    return _numeric(getattr(mpmath, type(self).__name__), self.args, (1, 0), prec)


for _function in (sp.besselj, sp.bessely, sp.besseli, sp.besselk):
    _function._eval_evalf = _bessel_numeric

sp.besselj.eval = _of_first_kind(sp.besselj)
sp.besseli.eval = _of_first_kind(sp.besseli)
sp.bessely.eval = classmethod(_bessel_y)
sp.bessely._eval_as_leading_term = _bessel_y_leading


def bessel(function: type[sp.Function], order: sp.Basic, value: sp.Basic) -> sp.Basic:
    """`function`, one of sympy's `besselj`, `bessely`, `besseli` and `besselk`, of
    `order` at `value`, in closed form where the order is half an odd integer below
    `_HALF_INTEGER_BOUND` in size, otherwise as sympy has it.

    At `z = 0` and an infinite `z` this is the value there; for a `z` that may be 0, the
    closed form of an order above 0 is undefined there, a removable point, as `SIN(x)/x`
    is. SymPy's `expand_func` (1.14 and 1.15) reduces such orders only to 1/2 and -1/2,
    and leaves those unevaluated.
    """
    if (
        isinstance(order, sp.Rational)
        and order.q == 2
        and abs(order) < _HALF_INTEGER_BOUND
        and not value.is_zero
        and not value.is_infinite
    ):
        return _half_integer_bessel(function, value, int(order - sp.S.Half))
    return function(order, value)


# -- the hypergeometric functions -----------------------------------------------------

#: The most terms of a polynomial written out; a longer one stands by name.
_MOST_TERMS = 100

#: The size up to which integer and half-integer parameters give a closed form. Beyond,
#: the forms are long, and cancel near 0 as `z^(1 - c)`, `c` the lower parameter, so that
#: a plot of one is noise there: the form of `KUMMER(1, 6, z)` computed in doubles at
#: `z = 10^-4` is 433.7, where the function is 1.00002. And over larger half-integer
#: parameters of `GAUSS`, or a negative lower one, sympy takes from seconds to a minute.
_PARAMETER_BOUND = 3


def _natural_below(value: sp.Basic) -> int | None:
    """`m` if `value` is the integer `-m`, at most 0 and short enough to write a
    polynomial of, else None."""
    if isinstance(value, sp.Integer) and -_MOST_TERMS <= value <= 0:
        return -int(value)
    return None


def _polynomial(
    count: int, above: list[sp.Basic], below: sp.Basic, z: sp.Basic
) -> sp.Basic:
    """The terms up to `z^count` of the hypergeometric series with the parameters `above`
    and `below`."""
    term: sp.Basic = sp.S.One
    terms = [term]
    for k in range(count):
        for parameter in above:
            term *= parameter + k
        term *= z / ((below + k) * (k + 1))
        terms.append(term)
    return sp.Add(*terms)


def _terminating(above: list[sp.Basic], below: sp.Basic, z: sp.Basic) -> sp.Basic | None:
    """The hypergeometric polynomial where one of the parameters `above` is an integer of
    at most 0, else None.

    With a `below` that is such an integer too, `-n`, the series is defined if it ends
    before its term `n + 1`, which divides by 0: it is the limit as `below` tends to `-n`
    (DLMF 15.2.5).
    """
    counts = [m for each in above if (m := _natural_below(each)) is not None]
    if not counts:
        return None
    count = min(counts)
    if isinstance(below, sp.Integer) and below <= 0 and count > -below:
        return None
    return _polynomial(count, above, below, z)


def _is_pole(below: sp.Basic) -> bool:
    """Whether the lower parameter is an integer of at most 0, where the series divides
    by 0 unless it ends before."""
    return bool(below.is_integer and below.is_nonpositive)


def _no_pole(below: sp.Basic) -> bool:
    """Whether the lower parameter is known not to be an integer of at most 0."""
    return bool(below.is_integer is False or below.is_positive)


def _tabulated(*parameters: sp.Basic) -> bool:
    """Whether the parameters are integers and halves of them, none above
    `_PARAMETER_BOUND` in size."""
    return all(
        isinstance(each, sp.Rational) and each.q <= 2 and abs(each) <= _PARAMETER_BOUND
        for each in parameters
    )


def _bits_lost_at_a_pole(below: sp.Basic) -> int:
    """The bits a lower parameter loses to its nearness to an integer of at most 0."""
    near = sp.re(below)._to_mpmath(_GUARD + max(0, _size(below)))
    gap = below - min(0, int(mpmath.nint(near)))
    return 0 if gap.is_zero else max(0, -_size(gap))


class Kummer(sp.Function):
    """`KUMMER(a, b, z)`, Kummer's confluent hypergeometric function `1F1(a; b; z)`, the
    sum of `(a)_k/(b)_k*z^k/k!`, which is entire in `z`.

    With `b` an integer `-n` of at most 0 the series divides by 0, and the function is
    undefined, unless `a` ends the series before, or `a = b`, where it is `#e^z`, the
    limit along equal parameters (DLMF 13.2.3 and 13.6.1).
    """

    nargs = 3

    @classmethod
    def eval(cls, a: sp.Basic, b: sp.Basic, z: sp.Basic) -> sp.Basic | None:
        if any(each is sp.nan for each in (a, b, z)):
            return sp.nan
        if a.is_infinite or b.is_infinite:
            return None
        if z.is_zero:
            return sp.S.One
        if a == b:
            return sp.exp(z)
        if z.is_infinite:
            return _kummer_at_infinity(a, b, z)
        if a.is_zero:
            return sp.S.One
        polynomial = _terminating([a], b, z)
        if polynomial is not None:
            return polynomial
        if _is_pole(b):
            return sp.nan if _no_pole(a) and z.is_zero is False else None
        if _no_pole(b):
            # Kummer's transformation, DLMF 13.2.39.
            polynomial = _terminating([b - a], b, -z)
            if polynomial is not None:
                return sp.exp(z) * polynomial
        if _tabulated(a, b):
            negative = bool(z.could_extract_minus_sign())
            form = _kummer_form(a, b, negative)
            if form is not None:
                return form.xreplace({_Z: -z if negative else z})
        return None

    def fdiff(self, argindex: int = 1) -> sp.Basic:
        a, b, z = self.args
        if argindex != 3:
            raise ArgumentIndexError(self, argindex)
        return a / b * Kummer(a + 1, b + 1, z)

    def _eval_evalf(self, prec: int) -> sp.Basic | None:
        return _hypergeometric(mpmath.hyp1f1, self.args, prec)

    def _eval_is_extended_real(self) -> bool | None:
        a, b, z = self.args
        if a.is_real and b.is_real and z.is_real and _no_pole(b):
            return True
        return None


class Gauss(sp.Function):
    """`GAUSS(a, b, c, z)`, Gauss's hypergeometric function `2F1(a, b; c; z)`: the sum of
    `(a)_k*(b)_k/(c)_k*z^k/k!` for `|z| < 1`, continued to the plane cut from 1 to
    infinity. On the cut it is the limit from below, as `(1 - z)^(-a)` and `LN(1 - z)` on
    their principal branches are (DLMF 15.2(i)).

    With `c` an integer `-n` of at most 0 the series divides by 0, and the function is
    undefined, unless `a` or `b` ends the series before, or is equal to `c`, where it is a
    power of `1 - z`, the limit along equal parameters (DLMF 15.2.5 and 15.4.6).
    """

    nargs = 4

    @classmethod
    def eval(
        cls, a: sp.Basic, b: sp.Basic, c: sp.Basic, z: sp.Basic
    ) -> sp.Basic | None:
        if any(each is sp.nan for each in (a, b, c, z)):
            return sp.nan
        if any(each.is_infinite for each in (a, b, c)):
            return None
        if z.is_infinite:
            # The function goes as a sum of multiples of `(-z)^(-a)` and `(-z)^(-b)`, with
            # a factor `LN(-z)` where `a - b` is an integer (DLMF 15.8.2 and 15.8.8).
            vanishes = a.is_positive and b.is_positive and _no_pole(c)
            return sp.S.Zero if vanishes else None
        if z.is_zero:
            return sp.S.One
        if a == c or b == c:
            return (1 - z) ** -(b if a == c else a)
        if a.is_zero or b.is_zero:
            return sp.S.One
        polynomial = _terminating([a, b], c, z)
        if polynomial is not None:
            return polynomial
        if _is_pole(c):
            undefined = _no_pole(a) and _no_pole(b) and z.is_zero is False
            return sp.nan if undefined else None
        if z == 1:
            return _gauss_at_one(a, b, c)
        if _no_pole(c):
            # Euler's transformation, DLMF 15.8.1.
            polynomial = _terminating([c - a, c - b], c, z)
            if polynomial is not None:
                return (1 - z) ** (c - a - b) * polynomial
        if _tabulated(a, b, c) and c.is_positive:
            negative = bool((-z).is_nonnegative)
            form = _gauss_form(*sorted((a, b)), c, negative)
            if form is not None:
                return form.xreplace({_Z: -z if negative else z})
        return None

    def fdiff(self, argindex: int = 1) -> sp.Basic:
        a, b, c, z = self.args
        if argindex != 4:
            raise ArgumentIndexError(self, argindex)
        return a * b / c * Gauss(a + 1, b + 1, c + 1, z)

    def _eval_evalf(self, prec: int) -> sp.Basic | None:
        return _hypergeometric(mpmath.hyp2f1, self.args, prec)

    def _eval_is_extended_real(self) -> bool | None:
        a, b, c, z = self.args
        if all(each.is_real for each in self.args) and _no_pole(c):
            if (1 - z).is_positive:
                return True
        return None


def _hypergeometric(
    function: Callable[..., Any], args: tuple[sp.Basic, ...], prec: int
) -> sp.Basic | None:
    """The value of mpmath's hypergeometric `function` at `args`, whose derivative by the
    last is a multiple of the function with every parameter greater by 1."""
    *_, below, _ = args
    if not all(each.is_number for each in args):
        return None
    try:
        lost = _bits_lost_at_a_pole(below)
    except (TypeError, ValueError):
        return None
    return _numeric(function, args, (1,) * (len(args) - 1) + (0,), prec, lost)


def _kummer_at_infinity(a: sp.Basic, b: sp.Basic, z: sp.Basic) -> sp.Basic | None:
    """The limit of `KUMMER(a, b, z)` as `z` tends to `inf` or `-inf`, where `a` is not an
    integer of at most 0, or None where the parameters don't decide it.

    The function goes as `GAMMA(b)/GAMMA(a)*#e^z*z^(a - b)` to the right and, at worst, as
    a multiple of `(-z)^(-a)` to the left (DLMF 13.7.2).
    """
    if not (_no_pole(a) and _no_pole(b)):
        return None
    if z == sp.oo:
        factor = sp.gamma(b) / sp.gamma(a)
        if factor.is_positive:
            return sp.oo
        return -sp.oo if factor.is_negative else None
    if z == -sp.oo and a.is_positive:
        return sp.S.Zero
    return None


def _gauss_at_one(a: sp.Basic, b: sp.Basic, c: sp.Basic) -> sp.Basic | None:
    """`GAUSS(a, b, c, 1)`, where the series doesn't end and `c` is no pole, or None where
    it isn't known whether it converges.

    Where the real part of `s = c - a - b` is above 0 it is `GAMMA(c)*GAMMA(s)/(GAMMA(c -
    a)*GAMMA(c - b))`, Gauss's theorem (DLMF 15.4.20). Where `s` is 0 the function grows
    as `-GAMMA(c)/(GAMMA(a)*GAMMA(b))*LN(1 - z)`, to infinity of one sign for real
    parameters, and where its real part is below 0 as a constant times `(1 - z)^s`, whose
    limit has no sign (DLMF 15.4.21 and 15.4.23).
    """
    if not (_no_pole(c) and _no_pole(a) and _no_pole(b)):
        return None
    excess = sp.expand(c - a - b)
    real = sp.re(excess)
    if real.is_positive:
        quotient = sp.gamma(c - a) * sp.gamma(c - b)
        return sp.gamma(c) * sp.gamma(excess) / quotient
    if excess.is_zero:
        factor = sp.gamma(c) / (sp.gamma(a) * sp.gamma(b))
        if factor.is_positive:
            return sp.oo
        if factor.is_negative:
            return -sp.oo
        return sp.zoo
    if real.is_negative:
        return sp.zoo
    return None


# -- their closed forms ---------------------------------------------------------------

#: The variable a closed form is kept in.
_Z = sp.Dummy("z")


@functools.lru_cache(maxsize=1024)
def _kummer_form(a: sp.Basic, b: sp.Basic, negative: bool) -> sp.Basic | None:
    """`KUMMER(a, b, z)` in closed form, or `KUMMER(a, b, -z)` if `negative`; None where
    sympy finds none in exponentials, error functions and `BESSEL_I`.

    Sympy's form is accepted if it is meromorphic in `w = SQRT(z)` over the whole plane:
    built by arithmetic from `w`, exponentials and error functions of polynomials in it,
    and `BESSEL_I` of integer order. The function is entire in `w` too, and the two agree
    near 0, so they agree for every `w` but the poles, which are only at 0. So either root
    may be taken, and the form of `-z` is written with `SQRT(z)` where that of `z` has
    `SQRT(-z)`.
    """
    w = sp.Dummy("w", positive=True)
    form = sp.hyperexpand(sp.hyper((a,), (b,), w**2))
    if not _meromorphic(form, w):
        return None
    if negative:
        form = form.subs(w, sp.I * w)
    form = form.replace(
        lambda e: isinstance(e, sp.erf) and (e.args[0] / sp.I).is_extended_real,
        lambda e: sp.I * sp.erfi(e.args[0] / sp.I),
    )
    form = form.replace(
        lambda e: isinstance(e, sp.erfi) and (e.args[0] / sp.I).is_extended_real,
        lambda e: sp.I * sp.erf(e.args[0] / sp.I),
    )
    return sp.together(sp.expand(form)).subs(w, sp.sqrt(_Z))


def _meromorphic(form: sp.Basic, w: sp.Basic) -> bool:
    """Whether `form` is meromorphic in `w` by the way it is built."""
    if not form.has(w) or form == w:
        return True
    if isinstance(form, (sp.Add, sp.Mul)):
        return all(_meromorphic(each, w) for each in form.args)
    if isinstance(form, sp.exp):
        return bool(form.args[0].is_polynomial(w))
    if isinstance(form, sp.Pow):
        return form.exp.is_Integer and _meromorphic(form.base, w)
    if isinstance(form, (sp.erf, sp.erfi)):
        return bool(form.args[0].is_polynomial(w))
    if isinstance(form, sp.besseli):
        order, argument = form.args
        return order.is_Integer and bool(argument.is_polynomial(w))
    return False


@functools.lru_cache(maxsize=1024)
def _gauss_form(
    a: sp.Basic, b: sp.Basic, c: sp.Basic, negative: bool = False
) -> sp.Basic | None:
    """`GAUSS(a, b, c, z)` in closed form, or `GAUSS(a, b, c, -z)` for a nonnegative `z`
    if `negative`, or None where sympy finds none in roots, logarithms and arcsines whose
    branch cuts are the function's.

    Sympy's form is accepted if each root and logarithm in it is of one of the bases of
    `_bases`. None of those meets the negative reals while `z` is in the plane without
    the negative reals and without the reals from 1 up. So the form is analytic there, as
    the function is, and the two agree near 0, so they agree throughout. On a negative `z`
    both are continuous from above, where the principal roots take their values. On a `z`
    above 1, approached from below, `1 - z` and `1 - SQRT(z)` approach negative numbers
    from above, where the principal roots and logarithms are continuous again. `ASIN(w)`
    for `w` above 1 is its limit from below too (DLMF 4.23(ii)).
    """
    expanded = sp.hyperexpand(sp.hyper((a, b), (c,), _Z))
    # `ATANH(w)` is `(LN(1 + w) - LN(1 - w))/2` with its branch for `w > 1` taken from
    # below, where a logarithm of the quotient would take the other one.
    form = expanded.replace(sp.atanh, lambda w: (sp.log(1 + w) - sp.log(1 - w)) / 2)
    if not _on_the_cut_plane(form):
        return None
    if negative:
        # With `SQRT(-z)` as `#i*s`, for `s = SQRT(z)` at least 0, `ATANH(#i*s)` is
        # `#i*ATAN(s)` and `ASIN(#i*s)` is `#i*ASINH(s)`, which sympy gives itself.
        s = sp.Dummy("s", positive=True)
        form = expanded.subs(sp.sqrt(_Z), sp.I * s).subs(_Z, -(s**2))
        return sp.together(sp.expand(form)).subs(s, sp.sqrt(_Z))
    return sp.together(form)


def _bases() -> tuple[sp.Basic, ...]:
    """What a root or logarithm in a closed form of `GAUSS` may be of."""
    root = sp.sqrt(_Z)
    rest = 1 - _Z
    return (_Z, rest, 1 + root, 1 - root, 1 + sp.sqrt(rest))


def _on_the_cut_plane(form: sp.Basic) -> bool:
    """Whether the branch points and cuts in `form` are as `_gauss_form` requires."""
    if not form.has(_Z) or form == _Z:
        return True
    if isinstance(form, (sp.Add, sp.Mul)):
        return all(_on_the_cut_plane(each) for each in form.args)
    if isinstance(form, sp.Pow):
        if form.exp.is_Integer:
            return _on_the_cut_plane(form.base)
        return form.exp.is_Rational and form.base in _bases()
    if isinstance(form, sp.log):
        return form.args[0] in _bases()
    if isinstance(form, sp.asin):
        return form.args[0] == sp.sqrt(_Z)
    return False
