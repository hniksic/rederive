"""Sympy expressions compiled to numpy and scipy, for evaluation in doubles over arrays.

Plots sample with these closures, and NSOLVE's scan uses them to pick where to look.
Neither decides anything about an expression: a plot only draws, and a root the scan
points at is proved exactly before it is given.

Sympy's `lambdify` translates special functions into scipy's ufuncs, which evaluate
them over a whole array at once. Several of its translations compute something else or
fail without raising, so they are replaced (`CORRECTED`); a replacement that can't
evaluate its arguments raises, which sends the caller to a slower exact evaluation.

Before it is compiled, an expression is rewritten to keep the digits that subtracting
1 loses near 0 (`_rewritten`): `EXP(x) - 1` is computed as `expm1(x)`, `LN(1 + x)` as
`log1p(x)`, `COS(x) - 1` as `cosm1(x)` and `x^y - 1` as `powm1(x, y)`, so a plot of
`EXP(x) - 1` zoomed in on 0 is a line and not rounding noise. A logarithm or an inverse
function of a constant is evaluated beforehand, since a double can't hold the argument of
`LN(1 + 10^(-25))`.

Numpy is imported here, so the app process must not import this module (see
`tests/test_packages.py`); the worker imports it only once it plots or scans.
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import sympy as sp

from rederive.engine.elementary import SENSITIVE

__all__ = ["CORRECTED", "MODULES", "lambdified"]


def _factorial(value: Any) -> Any:
    """`value!` as `GAMMA(value + 1)`.

    Sympy translates `factorial` to `scipy.special.factorial`, which refuses
    non-integers and is 0 for every negative number. Not fixed in sympy 1.15.
    """
    import scipy.special

    return scipy.special.gamma(value + 1)


def _loggamma(value: Any) -> Any:
    """Sympy's `loggamma`, the principal branch of the logarithm of the gamma function.

    Sympy translates it to `scipy.special.gammaln`, the logarithm of `|GAMMA(x)|`, which
    is real for negative x, where the logarithm of the gamma function is not. Not fixed
    in sympy 1.15.
    """
    import scipy.special

    return scipy.special.loggamma(value)


def _fresnel(value: Any) -> Any:
    """`scipy.special.fresnel` of a real argument, raising on a non-real one.

    Scipy's complex Fresnel integrals are wrong at modulus 4: `fresnel(4 + 0j)` gives
    1.416 for S, where `fresnel(4.0)` gives the right 0.4205 (scipy 1.18.1). Plotted
    variables are complex, so a real argument is passed as real, and a non-real one
    goes to the exact evaluators.
    """
    import scipy.special

    array = np.asarray(value)
    if np.iscomplexobj(array):
        if np.any(array.imag != 0):
            raise TypeError("scipy's complex Fresnel integrals are unreliable")
        array = array.real
    return scipy.special.fresnel(array)


def _reals(*arguments: Any) -> list[Any]:
    """The arguments as real arrays, raising if one is not real."""
    arrays = [np.asarray(argument) for argument in arguments]
    if any(np.iscomplexobj(array) and np.any(array.imag != 0) for array in arrays):
        raise TypeError("not real")
    return [np.real(array) for array in arrays]


def _kummer(*arguments: Any) -> Any:
    """Kummer's function of real arguments by scipy, raising on others.

    `scipy.special.hyp1f1` has an accurate algorithm for real arguments only.
    """
    import scipy.special

    return scipy.special.hyp1f1(*_reals(*arguments))


def _gauss(*arguments: Any) -> Any:
    """Gauss's hypergeometric function by scipy where it is real, raising elsewhere.

    On the branch cut, above 1, `scipy.special.hyp2f1` of a real argument is infinite,
    and of a complex one takes the limit from above where the engine, as mpmath, takes
    the one from below: `hyp2f1(1, 1, 2, 3 + 0j)` has the imaginary part 1.047 for
    -1.047 (scipy 1.18.1).
    """
    import scipy.special

    *parameters, point = _reals(*arguments)
    if np.any(point > 1):
        raise TypeError("on the branch cut")
    return scipy.special.hyp2f1(*parameters, point)


def _polylog(order: Any, value: Any) -> Any:
    """The real dilogarithm below and at the branch point."""
    import scipy.special

    order, x = _reals(order, value)
    if np.any(order != 2) or np.any(x > 1):
        raise TypeError("outside the real dilogarithm")
    result = scipy.special.spence(1.0 - x)
    small = np.abs(x) <= 0.01
    if np.any(small):
        # Subtracting x from 1 loses digits here. In sum(x**k / k**2) the tail
        # after eight terms is less than 2e-18 times the size of x.
        part = 0.0
        for k in range(8, 0, -1):
            part = x * (1 / (k * k) + part)
        result = np.where(small, part, result)
    return result


def _shi(value: Any) -> Any:
    """The hyperbolic sine integral for real arguments."""
    import scipy.special

    (x,) = _reals(value)
    result = scipy.special.shichi(x)[0]
    # At 711 shichi overflows even though the integral fits in a double.
    if np.any(np.isinf(result)):
        raise TypeError("shichi overflow")
    return result


def _zeta(*arguments: Any) -> Any:
    """Riemann zeta and the convergent series for real Hurwitz zeta.

    Below order 1 scipy returns NaN even where the continuation has a value.
    """
    import scipy.special

    if len(arguments) == 1:
        return scipy.special.zeta(arguments[0])
    order, shift = _reals(*arguments)
    if np.any(order <= 1) or np.any(shift <= 0):
        raise TypeError("outside the convergent positive Hurwitz series")
    return scipy.special.zeta(order, shift)


def _quadrature(*_arguments: Any, **_options: Any) -> Any:
    """Refuses an integral, which goes to the exact evaluators.

    Sympy translates an integral to `scipy.integrate.quad` or `nquad`, which take the
    real part of a complex integrand without a word, so a non-real integral would be
    drawn as real. Not fixed in sympy 1.15.
    """
    raise TypeError("scipy's quadrature is real only")


def _log1p(value: Any) -> Any:
    """`LN(1 + value)`, accurate for a small real value.

    Numpy's `log1p` of a complex number is no more accurate than `log(1 + z)`:
    `log1p(1e-10 + 0j)` gives 1.00000008e-10 (numpy 2.5.1). Plotted variables are
    complex, so a real value is passed as real.
    """
    array = np.asarray(value)
    if not np.iscomplexobj(array):
        return np.log1p(array)
    real = (array.imag == 0) & (array.real > -1)
    return np.where(real, np.log1p(array.real), np.log(1 + array))


def _cosm1(value: Any) -> Any:
    """`COS(value) - 1`, accurate for a small real value.

    `scipy.special.cosm1` takes only reals, so a non-real value is computed directly.
    """
    import scipy.special

    array = np.asarray(value)
    if not np.iscomplexobj(array):
        return scipy.special.cosm1(array)
    real = array.imag == 0
    return np.where(real, scipy.special.cosm1(array.real), np.cos(array) - 1)


def _powm1(base: Any, exponent: Any) -> Any:
    """`base^exponent - 1`, accurate where the power is near 1 and both are real.

    `scipy.special.powm1` takes only reals and is NaN where the power is not real, so
    there, and for a non-real base or exponent, the power is computed directly, on the
    principal branch.
    """
    import scipy.special

    base = np.asarray(base) * 1.0
    exponent = np.asarray(exponent) * 1.0
    direct = np.power(base, exponent) - 1
    real = np.imag(base) == 0
    real &= np.imag(exponent) == 0
    close = scipy.special.powm1(np.real(base), np.real(exponent))
    return np.where(real & np.isfinite(close), close, direct)


#: The most terms of a sum or product with a variable limit that are added up. One with
#: more has no value in a picture rather than keep it waiting: each is computed over all
#: the points of a sampling, at tens of microseconds a term.
MOST_TERMS = 100_000


def _ranged(
    term: Callable[[Any], Any],
    low: Any,
    high: Any,
    start: Any,
    joined: Callable[[Any, Any], Any],
) -> tuple[Any, bool]:
    """The terms of a sum or product from `low` to `high`, each `joined` to those before
    it from `start` on, and whether the range runs backward, when they are the ones
    between its ends, to be taken away again.

    The limits are one number each, whole or not, as Simplify takes them: from 1/2 to
    5/2 there are three terms. Raises for limits that differ from point to point, which
    are evaluated at each point then, and for an infinite one.

    The terms are never held together, since each may be an array over all the points.
    """
    ends = [complex(np.asarray(end).item()) for end in (low, high)]
    if not all(np.isfinite(end) for end in ends):
        raise ValueError("an infinite sum is no finite one")
    if any(end.imag for end in ends):
        return np.nan, False
    first, last = (end.real for end in ends)
    # A limit computed in floating point may fall short of the whole number it is.
    count = int(np.floor(last - first + 1e-9)) + 1
    if abs(count) > MOST_TERMS:
        return np.nan, False
    index: int | float = int(first) if first == int(first) else first
    total = start
    for step in range(count) if count >= 0 else range(count, 0):
        total = joined(total, term(index + step))
    return total, count < 0


def _summed(term: Callable[[Any], Any], low: Any, high: Any) -> Any:
    """The sum of `term(k)` for k from `low` to `high`."""
    total, backward = _ranged(term, low, high, 0, operator.add)
    return -total if backward else total


def _multiplied(term: Callable[[Any], Any], low: Any, high: Any) -> Any:
    """The product of `term(k)` for k from `low` to `high`."""
    total, backward = _ranged(term, low, high, 1, operator.mul)
    return 1 / total if backward else total


#: Replacements for sympy's translations into scipy, by the name the lambdified code
#: calls.
CORRECTED: dict[str, Callable[..., Any]] = {
    "factorial": _factorial,
    "loggamma": _loggamma,
    "fresnel": _fresnel,
    "Kummer": _kummer,
    "Gauss": _gauss,
    "polylog": _polylog,
    "Shi": _shi,
    "zeta": _zeta,
    "quad": _quadrature,
    "nquad": _quadrature,
    "log1p": _log1p,
    "cosm1": _cosm1,
    "powm1": _powm1,
    "summed": _summed,
    "multiplied": _multiplied,
}

#: The modules `lambdify` compiles with. Numpy has no special functions, which scipy
#: provides as ufuncs, so `x!` or `ERF(x)` is evaluated over the whole array at once.
MODULES = [CORRECTED, "scipy", "numpy"]


def lambdified(symbols: Sequence[sp.Symbol], expression: Any) -> Callable[..., Any]:
    """`expression`, or a list of expressions, as a function of `symbols` over arrays,
    raising as `lambdify` does for an expression it has no code for."""
    if isinstance(expression, list):
        expression = [_rewritten(part) for part in expression]
    else:
        expression = _rewritten(expression)
    return sp.lambdify(
        list(symbols), expression, modules=MODULES, printer=_printer()
    )


def _printer() -> Any:
    """The printer `lambdify` uses for `MODULES`, but for sums and products.

    Sympy writes a sum over `range(low, high + 1)`, which takes no limit that is a
    number in floating point, as a variable one is here, and has no code for a product.
    This is the same in sympy 1.15-dev.
    """
    from sympy.printing.numpy import SciPyPrinter

    class Printer(SciPyPrinter):
        def _print_Sum(self, expression: Any) -> str:
            return self._ranged("summed", expression)

        def _print_Product(self, expression: Any) -> str:
            return self._ranged("multiplied", expression)

        def _ranged(self, name: str, expression: Any) -> str:
            text = self._print(expression.function)
            for index, *limits in expression.limits:
                low, high = map(self._print, limits)
                text = f"{name}(lambda {self._print(index)}: {text}, {low}, {high})"
            return text

    return Printer(
        {
            "fully_qualified_modules": False,
            "inline": True,
            "allow_unknown_functions": True,
            "user_functions": {name: name for name in CORRECTED},
        }
    )


#: The digits of a constant in the compiled code, enough to give the nearest double.
_DOUBLE_DIGITS = 17


def _constant(part: sp.Basic) -> sp.Basic:
    """The number `part` in floating point, or itself where its digits aren't found."""
    value = part.evalf(_DOUBLE_DIGITS)
    parts = value.as_real_imag()
    found = all(each.is_Number and each._prec != 1 for each in parts)
    return value if found else part


def _rewritten(expression: Any) -> Any:
    """`expression` with `f(u) - 1` written as the function that computes it without
    cancellation, `LN(1 + u)` as `log1p(u)`, and a logarithm or an inverse function of a
    constant as its value (see the module).

    The sums are regrouped by the rules of sympy's `codegen.rewriting`, applied to each
    sum alone: calling them as optimizations would also try every sum factored, at the
    cost of factoring the whole expression, and its `log1p_opt` expands logarithms,
    splitting `LN(u*v)` where that doesn't hold for complex u and v. Where the
    rewriting fails, the expression is compiled as it is.
    """
    from sympy.codegen.cfunctions import log1p
    from sympy.codegen.rewriting import cosm1_opt, expm1_opt, powm1_opt

    if not isinstance(expression, sp.Basic):
        return expression
    try:
        rewritten = expression.replace(
            lambda part: (
                isinstance(part, SENSITIVE)
                and part.is_number
                and not part.has(sp.Integral, sp.Sum, sp.Product)
            ),
            _constant,
        )
        for rule in (expm1_opt, cosm1_opt, powm1_opt):
            rewritten = rewritten.replace(lambda part: part.is_Add, rule.replace_in_Add)
        return rewritten.replace(
            lambda part: (
                isinstance(part, sp.log)
                and part.args[0].is_Add
                and sp.S.One in part.args[0].args
            ),
            lambda part: log1p(part.args[0] - 1),
        )
    except Exception:
        return expression
