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
`EXP(x) - 1` zoomed in on 0 is a line and not rounding noise.

Numpy is imported here, so the app process must not import this module (see
`tests/test_packages.py`); the worker imports it only once it plots or scans.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import sympy as sp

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


def _zeta(*arguments: Any) -> Any:
    """The Riemann zeta function by scipy, raising on the Hurwitz zeta function.

    `scipy.special.zeta(s, a)` is NaN for every `s` below 1 rather than raising, which
    would leave those points out instead of sending them to the exact evaluators.
    """
    import scipy.special

    if len(arguments) != 1:
        raise TypeError("scipy's Hurwitz zeta function is NaN below order 1")
    return scipy.special.zeta(arguments[0])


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


#: Replacements for sympy's translations into scipy, by the name the lambdified code
#: calls.
CORRECTED: dict[str, Callable[..., Any]] = {
    "factorial": _factorial,
    "loggamma": _loggamma,
    "fresnel": _fresnel,
    "zeta": _zeta,
    "quad": _quadrature,
    "nquad": _quadrature,
    "log1p": _log1p,
    "cosm1": _cosm1,
    "powm1": _powm1,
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
    return sp.lambdify(list(symbols), expression, modules=MODULES)


def _rewritten(expression: Any) -> Any:
    """`expression` with `f(u) - 1` written as the function that computes it without
    cancellation, and `LN(1 + u)` as `log1p(u)` (see the module).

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
        rewritten = expression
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
