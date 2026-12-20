"""Values in floating point of the logarithm and the inverse trigonometric and
hyperbolic functions, right also next to the points where they lose digits.

Sympy's `evalf`, which every approximation, sign and comparison of numbers goes through,
evaluates a function at its argument rounded to a few bits more than are asked for. Next
to some points that is far too few. `LN(z)` vanishes at 1, and its real part everywhere
on the unit circle, so `LN(1 + 10^(-25))` at the rounded argument is 0; `ACOS(z)` and
`ACOSH(z)` vanish at 1 like a square root, and `ATANH(z)` is infinite there. The value
there depends on the offset of the argument from that point, so the offset is what is
evaluated here. `z - 1` is an exact subtraction for sympy's arithmetic, which raises the
precision until the digits that cancel are made up for, and folds constants first:
`10^(-25)` comes out with all its digits.

An offset that can't be told from 0 leaves a value that vanishes there with no correct
bits, as sympy's arithmetic leaves such a sum: it is approximated as 0, but its sign
stays undecided. A value that is infinite there isn't found at all.

Importing the module puts these in place of sympy's own.
"""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from typing import Any

import mpmath
import sympy as sp
from mpmath import libmp
from mpmath.libmp import fnone, fone, fzero, mpf_add, mpf_mul, mpf_shift
from sympy.core import evalf as sympy_evalf

__all__ = ["SENSITIVE"]

#: A floating-point number as `mpmath.libmp` holds it.
_Raw = tuple[int, int, int, int]

#: What sympy's `evalf` gives for a number: its real and imaginary parts, each None where
#: it is exactly 0, and the number of correct bits of each. A part with no correct bits
#: is one not told from 0, and so is one with a single bit, which sympy claims at times for
#: the noise of a sum that cancels.
_Evaluated = tuple[_Raw | None, _Raw | None, int | None, int | None]

_Evaluation = Callable[[sp.Expr, int, dict], _Evaluated | Any]

#: The bits carried beyond those asked for.
_GUARD = 20

#: An offset is small below `2^_SMALL`. A larger one costs fewer bits than the guard.
_SMALL = -10

#: The most bits an argument next to a point of loss is given to make up for the loss. A
#: value that needs more isn't found.
_MOST_BITS = 20_000


def _size(value: _Raw | None) -> Any:
    """The number of bits before the binary point of `value`, below 0 for a small one
    and minus infinity for 0."""
    return sympy_evalf.fastlog(value)


def _sum(one: _Raw | None, other: _Raw | None, bits: int) -> _Raw:
    return mpf_add(one or fzero, other or fzero, bits, "n")


def _parts(argument: sp.Expr, bits: int, options: dict) -> _Evaluated:
    """Sympy's value of `argument` to `bits` correct bits, or fewer where that many
    aren't found."""
    found = sympy_evalf.evalf(argument, bits, options)
    if found is sp.zoo:
        raise NotImplementedError
    # A zero `Float` evaluates to a floating-point 0.
    x, y = (None if part == fzero else part for part in found[:2])
    return x, y, *found[2:]


def _offset(
    argument: sp.Expr, center: tuple[int, int], bits: int, options: dict
) -> _Evaluated:
    """`argument - center` to `bits` correct bits, or fewer where that many aren't
    found, with `center` given by its parts."""
    real, imaginary = center
    return _parts(
        argument - (real + imaginary * sp.I), bits, {**options, "chop": False}
    )


def _error(value: _Raw | None, accuracy: int | None, bits: int) -> Any:
    """The size of the error of `value`, with `accuracy` correct bits of `bits`."""
    return _size(value) - min(accuracy or 0, bits) if value else sympy_evalf.MINUS_INF


def _known(value: _Evaluated, bits: int) -> int:
    """The number of correct bits of `value` as a whole, at most `bits`."""
    x, y, x_accuracy, y_accuracy = value
    if not (x or y):
        return bits
    error = max(_error(x, x_accuracy, bits), _error(y, y_accuracy, bits))
    return max(_size(x), _size(y)) - error


#: The values found while one of these functions is evaluated, each with the bits asked
#: for, and the most bits that cancel in a sum there.
_FOUND: ContextVar[tuple[int, dict[sp.Expr, tuple[int, Any]]] | None] = ContextVar(
    "found", default=None
)


def _remembered(evaluate: _Evaluation) -> _Evaluation:
    """`evaluate`, finding a value once where one evaluation asks for it repeatedly.

    An argument next to a point of loss is evaluated twice, once to find that out and
    once as an offset, so functions nested `n` deep would be evaluated `2^n` times.

    Within a sum sympy limits the precision by what the sum has reached so far. These
    functions may take at least as much as a number on its own, since they can't tell
    the sum that they need more."""

    def evaluated(expression: sp.Expr, prec: int, options: dict) -> _Evaluated | Any:
        outer = _FOUND.get()
        most, found = outer or (
            max(options.get("maxprec", 0), sympy_evalf.DEFAULT_MAXPREC), {}
        )
        options = {**options, "maxprec": most, "strict": False}
        if options.get("chop") or "subs" in options:
            return evaluate(expression, prec, options)
        bits, value = found.get(expression, (0, None))
        if bits >= prec:
            return value
        token = _FOUND.set((most, found))
        try:
            value = evaluate(expression, prec, options)
        finally:
            _FOUND.reset(token)
        found[expression] = (prec, value)
        return value

    return evaluated


# -- the logarithm --------------------------------------------------------------------


# SymPy issue, partly fixed in 1.15.0rc3: evalf takes `log(x)` for an `x` that rounds to 1
# to be 0, so `N(log(1 + Rational(1, 10**25)))` is 0, and `log(1 + Rational(1, 10**25)) >
# 0` is False. Still in 1.15.0rc3: past a hundred digits it is 0, or `-6.8e-21` for `log(1
# - Rational(1, 10**1000))`, all digits claimed, and within a sum that has a variable the
# argument is rounded, so that `N(y + log(1 + Rational(1, 10**25)))` is `y`.
def _log(expression: sp.log, prec: int, options: dict) -> _Evaluated | Any:
    """Sympy's `evalf_log`, with the real part next to the unit circle worked out from
    the offset of the argument from the circle."""
    if len(expression.args) > 1:
        return _sympy_log(expression, prec, options)
    (argument,) = expression.args
    found = _parts(argument, prec + _GUARD, options)
    if _known(found, prec + _GUARD) <= 1:
        # The argument may be 0, where the logarithm is infinite.
        raise NotImplementedError
    x, y = (part or fzero for part in found[:2])
    size = libmp.mpf_abs(x) if y == fzero else libmp.mpc_abs((x, y), prec + _GUARD)
    if not size[1] or _size(mpf_add(size, fnone)) > _SMALL:
        real = libmp.mpf_log(size, prec, "n")
        if y != fzero:
            return real, libmp.mpf_atan2(y, x, prec, "n"), prec, prec
        if libmp.mpf_lt(x, fzero):
            return real, libmp.mpf_pi(prec), prec, prec
        return real, None, prec, None
    if libmp.mpf_lt(libmp.mpf_abs(x), libmp.mpf_abs(y)):
        center = (0, libmp.mpf_sign(y))
    else:
        center = (libmp.mpf_sign(x), 0)
    return _log_near_circle(argument, center, prec, options)


_sympy_log = sympy_evalf.evalf_log


def _log_near_circle(
    argument: sp.Expr, center: tuple[int, int], prec: int, options: dict
) -> _Evaluated:
    """The logarithm of a number `z` next to the unit circle, to which `center` is the
    nearest of 1, -1, #i and -#i.

    The real part is `LN(1 + s)/2` with `s = |z|^2 - 1`. With `a` the offset of `z` from
    the center along the direction of the center, and `b` the one across it, `s` is `2*a +
    a^2 + b^2`. Away from the center that cancels, so the precision is raised until `s`
    has the bits asked for."""
    bits = prec + _GUARD
    while True:
        u, v, u_accuracy, v_accuracy = _offset(argument, center, bits, options)
        # A part of a product of complex numbers claims the bits of the whole.
        whole = max(_size(u), _size(v)) - bits if u and v else sympy_evalf.MINUS_INF
        u_error = max(_error(u, u_accuracy, bits), whole)
        v_error = max(_error(v, v_accuracy, bits), whole)
        along, along_error, across, across_error = (
            (u, u_error, v, v_error) if center[0] else (v, v_error, u, u_error)
        )
        s = mpf_shift(along or fzero, 1)
        if sum(center) < 0:
            s = libmp.mpf_neg(s)
        for part in (along, across):
            if part:
                s = mpf_add(s, mpf_mul(part, part), 2 * bits + _GUARD, "n")
        error = max(along_error + 2, _size(across) + across_error + 2)
        accuracy = _size(s) - error if s != fzero else 0
        if (
            # Nothing cancels, so an offset short of bits is so at any precision.
            not across
            or accuracy >= prec + 2
            or bits - prec > options["maxprec"]
        ):
            break
        bits = 2 * bits if accuracy <= 1 else bits + prec + 2 - accuracy
    if not (u or v):
        real, real_accuracy = None, None
    elif accuracy <= 1:
        real, real_accuracy = mpf_shift(fone, error), 0
    else:
        if _size(s) > -prec - _GUARD:
            s = libmp.mpf_log(mpf_add(fone, s, bits - _size(s), "n"), bits, "n")
        real = mpf_shift(libmp.mpf_pos(s, prec, "n"), -1)
        real_accuracy = min(accuracy, prec)
    if v or center[1]:
        x, y = (_sum(libmp.from_int(c), w, bits) for c, w in zip(center, (u, v)))
        imaginary = libmp.mpf_atan2(y, x, prec, "n")
        if center == (1, 0):
            return real, imaginary, real_accuracy, min(v_accuracy, prec)
        return real, imaginary, real_accuracy, prec
    if center == (-1, 0):
        return real, libmp.mpf_pi(prec), real_accuracy, prec
    return real, None, real_accuracy, None


# -- the inverse functions ------------------------------------------------------------


# SymPy issue, still in 1.15.0rc3: a function is evaluated at arguments rounded to 5 bits
# more than are asked for, however sensitive it is to them, so `N(acosh(1 + Rational(1,
# 10**25)))` is 0, and `acosh(1 + Rational(1, 10**25)) > 0` is False.
def _inverse(
    function: Callable[..., Any], centers: tuple[tuple[int, int], ...]
) -> _Evaluation:
    """The evaluation of `function`, one of mpmath's, that has its branch points at
    `centers`: next to one, at the point plus the offset of the argument from it, with as
    many bits more as the offset is small."""

    def value(x: _Raw, y: _Raw, bits: int) -> tuple[_Raw | None, _Raw | None]:
        with mpmath.workprec(bits):
            argument = mpmath.mpf(x) if y == fzero else mpmath.mpc(x, y)
            try:
                found = mpmath.mpc(function(argument))
            except ZeroDivisionError:
                found = mpmath.mpc(mpmath.inf)
        real, imaginary = found._mpc_
        return (
            None if real == fzero else real,
            None if imaginary == fzero else imaginary,
        )

    def evaluated(expression: sp.Expr, prec: int, options: dict) -> _Evaluated:
        (argument,) = expression.args
        bits = prec + _GUARD
        found = _parts(argument, bits, options)
        x, y = (part or fzero for part in found[:2])
        # Away from the branch points, the argument is its own offset from 0.
        point, offset = (fzero, fzero), found
        for center in centers:
            c, d = map(libmp.from_int, center)
            away = (mpf_add(x, libmp.mpf_neg(c)), mpf_add(y, libmp.mpf_neg(d)))
            if max(map(_size, away)) <= _SMALL:
                point, offset = (c, d), _offset(argument, center, bits, options)
                break
        size = max(map(_size, offset[:2]))
        accuracy = _known(offset, bits)
        if accuracy < prec:
            at_point = value(*point, bits)
            finite = all(part is None or part[1] for part in at_point)
            # A value that isn't 0 at the point differs from it there by no more than
            # about the square root of the offset.
            shared = max(0, -size // 2) if finite and any(at_point) else 0
            if accuracy <= 1:
                if not finite:
                    raise NotImplementedError
                if not any(at_point):
                    return mpf_shift(fone, size // 2), None, 0, None
                return *at_point, min(shared, prec), min(shared, prec)
            accuracy += shared
        accuracy = min(accuracy, prec)
        if any(part != fzero for part in point) and any(offset[:2]):
            bits -= size
        if bits > _MOST_BITS + prec:
            raise NotImplementedError
        x, y = (_sum(one, other, bits) for one, other in zip(point, offset[:2]))
        return *value(x, y, bits), accuracy, accuracy

    return evaluated


_REAL = ((1, 0), (-1, 0))
_IMAGINARY = ((0, 1), (0, -1))

#: The points next to which each inverse function loses the digits of its argument.
_BRANCH_POINTS = {
    sp.acos: _REAL,
    sp.asin: _REAL,
    sp.asec: _REAL,
    sp.acsc: _REAL,
    sp.acosh: _REAL,
    sp.asech: _REAL,
    sp.atanh: _REAL,
    sp.acoth: _REAL,
    sp.asinh: _IMAGINARY,
    sp.acsch: _IMAGINARY,
    sp.atan: _IMAGINARY,
    sp.acot: _IMAGINARY,
}


#: The functions evaluated here.
SENSITIVE: tuple[type[sp.Function], ...] = (sp.log, *_BRANCH_POINTS)


# -- where an inverse function of a rational number is rational ------------------------


# SymPy issue, still in 1.15.0rc3: `is_rational` of an inverse function of any rational
# number is False, though `acos(1)`, `asin(0)` and `atan(0)` are 0. An argument that is 1
# without sympy seeing it, as `1 + sqrt(2) + sqrt(3) - sqrt(5 + 2*sqrt(6))` is, so makes
# `acos` irrational, and with that nonzero and positive.
def _rational(
    sympys: Callable[[sp.Expr], bool | None], zero: int
) -> Callable[[sp.Expr], bool | None]:
    """Sympy's rule, `sympys`, of whether an inverse function that is 0 at `zero` is
    rational, undecided where the argument may be `zero`."""

    def rational(self: sp.Expr) -> bool | None:
        vanishes = (self.args[0] - zero).is_zero
        return sympys(self) if vanishes is False else vanishes

    return rational


# -- in place of sympy's ---------------------------------------------------------------


def _numeric(self: sp.Expr, prec: int) -> sp.Basic | None:
    """The `_eval_evalf` of these functions, which sympy calls by itself for a number
    that stands beside variables."""
    if not self.is_number:
        return None
    try:
        found = sympy_evalf.evalf_table[type(self)](self, prec, {})
    except (NotImplementedError, ValueError):
        return None
    if found is sp.zoo:
        return found
    if any(found[:2]) and _known(found, prec) <= 1:
        # Sympy would take a number of one bit for one with all its digits.
        return None
    real, imaginary = (
        sp.Float._new(part, max(min(prec, accuracy), 1)) if part else sp.S.Zero
        for part, accuracy in zip(found[:2], found[2:])
    )
    return real + imaginary * sp.I if imaginary else real


sympy_evalf.evalf_table[sp.log] = _remembered(_log)
for _function, _centers in _BRANCH_POINTS.items():
    sympy_evalf.evalf_table[_function] = _remembered(
        _inverse(getattr(mpmath, _function.__name__), _centers)
    )
for _function in SENSITIVE:
    _function._eval_evalf = _numeric
for _function, _zero in ((sp.acos, 1), (sp.asin, 0), (sp.atan, 0)):
    # Sympy binds the rules of a class when the class is made.
    _function._prop_handler["rational"] = _function._eval_is_rational = _rational(
        _function._eval_is_rational, _zero
    )
