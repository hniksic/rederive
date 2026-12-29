"""Integration by trying each method in turn.

Every integral enters through `integral`. `_METHODS`, at the end of the module, lists
the methods in order, and `_accepted` decides whether a method's answer is taken.
Definite-integral fixes live in `definite`, and the printed form of answers in `form`.

Methods correct by construction come first: a power times a multiple of its base's
derivative, our own rational, trigonometric, radical and exponential integrators, then
textbook rules (substitution, products as sums, integration by parts, a positive
variable, substituting a square root). They write answers as the integral tables do,
without parameter splits. Sympy's general integrators come next, mainly for answers in
special functions; they are slower, split more and are sometimes wrong, so their
answers are taken only if proved to differentiate back and expressible in the
notation.

The manual rules alone and the integral over an unassumed variable are retries, tried
only after a sympy answer is refused, since where sympy found nothing they find nothing
either.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from typing import NamedTuple

import sympy as sp
from sympy.core.function import AppliedUndef
from sympy.functions.elementary.hyperbolic import HyperbolicFunction
from sympy.functions.elementary.trigonometric import TrigonometricFunction
from sympy.integrals import manualintegrate as sympy_manual
from sympy.integrals.risch import NonElementaryIntegral, risch_integrate

from rederive.engine import cubics
from rederive.engine.approximation import by_quadrature
from rederive.engine.branches import RealPower
from rederive.engine.fresh import forgotten
from rederive.engine.integration.definite import (
    CONVERGENT,
    UNDECIDED,
    VERDICTS,
    ParameterRanges,
    _reflecting,
    across_the_steps,
    at_the_singularities,
    between_the_ends,
    between_the_steps,
    beyond_convergence,
    breaks_endlessly,
    by_reflection,
    by_the_antiderivative,
    by_the_place_of_the_poles,
    by_the_sign_of_a_parameter,
    definite,
    ends,
    odd_about_the_middle,
    off_the_polar_plane,
    past_a_singular_end,
    real_where_real,
    unresolved,
    up_to_the_steps,
    waves_as_sums,
    with_moving_poles,
    with_steps_settled,
    within_each_case,
)
from rederive.engine.integration.form import (
    anywhere,
    antiderivative,
    continuous,
    defined_cases,
    on_the_principal_sheet,
    parametrised,
    single_case,
    somewhere_only,
    unwritable,
)
from rederive.engine.integration.periodic import over_the_periods
from rederive.engine.integration.proof import differentiates_back, holds, unbroken
from rederive.engine.integration.special import by_a_definite_rule
from rederive.engine.printer import is_written, shadowed_names
from rederive.engine.radical import radical_antiderivative
from rederive.engine.rational import rational_antiderivative
from rederive.engine.reach import manageable
from rederive.engine.rewriting import attempt, forced, rationalized
from rederive.engine.signs import folded_signs, real_where_defined
from rederive.engine.trigonometric import trigonometric_antiderivative

__all__ = [
    "by_a_positive_substitution",
    "cubic_antiderivative",
    "exponential_wave",
    "integral",
    "numerically",
    "within_reach",
]


#: A part of a definite integral has the same parameter declarations as
#: the whole, however many rules split or rewrite it on the way.
_parameter_ranges: ContextVar[ParameterRanges] = ContextVar(
    "parameter_ranges", default=()
)


def integral(head: sp.Basic, ranges: ParameterRanges | None = None) -> sp.Basic:
    """Evaluate an integral, correcting what sympy gets wrong about definite integrals.

    Definite integrals are first split at step-function jumps and examined at their
    singularities; an answer that depends on a parameter's sign is recomputed for each
    sign. One whose integrand breaks again and again is summed over its periods, or
    answered by the methods that prove their antiderivative unbroken. Results are
    cached, since an unevaluated integral is requested again by simplification and by
    later commands. The answers that can be written depend on the built-ins the user has
    redefined, so those are part of the key. So are the declared intervals
    of parameters, which can settle whether an answer is real.

    Products of exponentials are combined first, as Simplify combines them, and an
    integral left unevaluated is tried once more with its radicals resolved (see
    `_with_radicals_resolved`).

    Within `numerically`, heuristic Risch isn't run; see there.
    """
    if ranges is None:
        ranges = _parameter_ranges.get()
    with _parameter_ranges.set(ranges):
        return _integral(
            head,
            ranges,
            shadowed_names(),
            _numerically.get(),
            _unsearched.get(),
            _substituting.get(),
            _summing.get(),
            _parting.get(),
            _reflecting.get(),
        )


@lru_cache(maxsize=256)
def _integral(
    head: sp.Basic,
    ranges: ParameterRanges,
    shadowed: frozenset[str],
    numeric: bool,
    unsearched: bool,
    substituting: bool,
    summing: bool,
    parting: bool,
    reflecting: bool,
) -> sp.Basic:
    """Cache by the built-ins and methods available to this call. In particular
    a recursive call cannot reuse the method that led to it, and its failure
    tells us nothing about the same integral at top level.
    """
    if definite(head) and head.limits[0][1] == head.limits[0][2]:
        # Even with a pole there, as at `c = 0` in `INT(1/x, x, -c, c)`.
        return sp.S.Zero
    tidied = _with_integrand_tidied(head)
    if tidied is not None:
        found = integral(tidied)
        return head if found.has(sp.Integral) else found
    signed = _for_each_sign_of_a_parameter(head)
    if signed is not None:
        return signed
    combined = _with_exponentials_combined(head)
    if combined != head:
        return integral(combined)
    nested = _with_exponents_nested(head)
    if nested is not None:
        return integral(nested)
    over_one = _with_radicands_combined(head)
    if over_one is not None:
        found = integral(over_one)
        if not found.has(sp.Integral):
            return found
    hyperbolic = _with_hyperbolic_squares(head)
    if hyperbolic is not None:
        found = integral(hyperbolic)
        if not found.has(sp.Integral):
            return found
    stepped = between_the_steps(head)
    if stepped is not None:
        return stepped
    poles = _between_poles(head)
    if poles is not None:
        return poles
    across = across_the_steps(head)
    if across is not None:
        return across
    up_to = up_to_the_steps(head)
    if up_to is not None:
        return up_to
    endless = breaks_endlessly(head)
    if endless and definite(head):
        settled = with_steps_settled(head)
        if settled is not None:
            return integral(settled)
        constant, rest = head.function.as_independent(head.limits[0][0], as_Add=False)
        if constant != 1:
            varying = head.func(rest, *head.limits)
            found = integral(varying)
            # An infinite integral has the sign of the constant.
            if constant.is_number or not found.has(sp.oo, -sp.oo, sp.nan):
                if not isinstance(found, sp.Piecewise):
                    return constant * found
                cases = [
                    (head if case == varying else constant * case, condition)
                    for case, condition in found.args
                ]
                return sp.Piecewise(*cases)
        # Shifting by k periods expands powers before the degree in k is known.
        # Each coefficient requires another definite integral over one period.
        if manageable(head.function, nodes=160, power=32):
            with _unsearched.set(True):
                summed = over_the_periods(head)
            if summed is not None:
                return summed
    value = _integral_through(head, _PROVED_METHODS if endless else _METHODS)
    moving = with_moving_poles(head, value)
    checked = real_where_real(head, value if moving is None else moving, ranges)
    value = within_each_case(checked)
    placed = by_the_place_of_the_poles(head, value)
    if placed is not None:
        return within_each_case(placed)
    if value.has(sp.Integral):
        resolved = _with_radicals_resolved(head)
        if resolved is not None:
            again = integral(resolved)
            if not again.has(sp.Integral):
                return again
    return value


#: How much smaller a tidied integrand must be, in operations, to replace the integrand,
#: and the largest integrand that is tidied.
_TIDIER = sp.Rational(2, 3)
_TIDIED_SIZE = 300


# SymPy limitation, fixed in part in 1.15.0rc3: integrate searches for more than a minute
# on `LAGRANGE_B`'s quotient `DIF(g, d)/(d + g)`, whose denominator is a sum with a square
# root, and on its cancelled form, while with the denominator rationalized it takes under
# 3 seconds; 1.15.0rc3 answers in about 35 seconds.
def _with_integrand_tidied(head: sp.Basic) -> sp.Basic | None:
    """`head` with its integrand much smaller over one denominator, cancelled, or with
    the square roots of its denominator sums moved to the numerator, or None.

    An integrand as evaluated may be a quotient of quotients that Derive would have
    simplified first, and on such a form sympy's manual rules can search for half a
    minute and fail, where the smaller form integrates at once. ODE.MTH's `LAGRANGE_B`
    integrates `DIF(g, d)/(d + g)` for `g = (SQRT(d^2 + 1) - 1)/(-d - SQRT(d^2 +
    1))`, which is `(-d^2 + d*SQRT(d^2 + 1) - 1)/((d^2 + 1)*SQRT(d^2 + 1))`, and its
    `CANONIC_8` divides by an unsimplified Wronskian. Only the smaller form is tried.
    """
    if len(head.limits) != 1 or len(head.limits[0]) != 1:
        return None
    variable, integrand = head.limits[0][0], head.function
    try:
        size = sp.count_ops(integrand)
        if size > _TIDIED_SIZE or not integrand.has(sp.Pow):
            return None
        candidates = [sp.cancel(integrand)]
        denominator = sp.fraction(sp.together(integrand))[1]
        if any(
            isinstance(part, sp.Add)
            and any(_is_square_root(power, variable) for power in part.atoms(sp.Pow))
            for part in sp.Mul.make_args(denominator)
        ):
            top, bottom = sp.fraction(rationalized(sp.together(integrand)))
            candidates.append(sp.cancel(sp.expand(top) / sp.expand(bottom)))
        best = min(candidates, key=sp.count_ops)
        if sp.count_ops(best) > _TIDIER * size:
            return None
    except Exception:
        return None
    return head.func(best, *head.limits)


def _is_square_root(power: sp.Pow, variable: sp.Basic) -> bool:
    return (
        power.exp.is_Rational
        and power.exp.q == 2
        and power.base.has(variable)
        and bool(power.base.is_polynomial(variable))
    )


#: Whether the integral being computed is a number that is going to be approximated.
_numerically: ContextVar[bool] = ContextVar("_numerically", default=False)


#: Whether the integral being computed is one over a period, in an attempt to sum those
#: over every period. Heuristic Risch isn't run there on a function of a function of the
#: variable, which rarely has an elementary integral: on `INT(#e^(-t - SIN(t)), t, 0, pi)`
#: it takes 20 seconds to fail.
_unsearched: ContextVar[bool] = ContextVar("_unsearched", default=False)


def _composed(head: sp.Basic) -> bool:
    """Whether the integrand has a function of the variable within another."""
    variable = head.limits[0][0]
    return any(
        inner.has(variable)
        for call in head.function.atoms(sp.Function)
        for inner in sp.Tuple(*call.args).atoms(sp.Function)
    )


def _by_quadrature(head: sp.Basic) -> bool:
    """Whether to leave a numeric integral to quadrature after our own methods.
    See `numerically`."""
    if not _numerically.get():
        return False
    if not definite(head):
        return True
    variable, low, high = head.limits[0]
    if low.is_finite and high.is_finite:
        return True
    # A decreasing exponential of a polynomial also suits quadrature on
    # the positive half-line. There is no peak to miss and the tail dies
    # quickly. This includes Laplace transforms such as exp(-t^3 - 2*t).
    if (low, high) != (0, sp.oo) or not isinstance(head.function, sp.exp):
        return False
    exponent = head.function.args[0]
    if not exponent.is_polynomial(variable):
        return False
    polynomial = sp.Poly(exponent, variable)
    return polynomial.degree() > 2 and all(
        coefficient.is_nonpositive for (k,), coefficient in polynomial.terms() if k
    )


# SymPy limitation, still in 1.15.0rc3: heurisch takes about a minute to give up on
# `exp(13*cos(t)/10)*cos(t)` over `(t, 0, pi)`, which has no elementary antiderivative.
# SymPy issue, fixed in 1.15.0rc3 (the first case still needs this): definite integration
# takes minutes on `t**2*(exp(2*t)*(1 - t)**(-5/2) - 1)` over `(t, 0, 1/2)`, though
# seconds on its two terms apart; 1.15.0rc3 does it in about 3 seconds.
@contextmanager
def numerically() -> Iterator[None]:
    """Compute integrals that are going to be approximated: without heuristic Risch.

    Under Approximate, a definite integral with numeric limits and no parameters is
    computed exactly first and approximated after, but where no closed form comes
    quickly, quadrature gives the digits at once, as it does in Derive. Heuristic Risch
    is the search that doesn't come quickly: on `INT(#e^(1.3*COS(t))*COS(t), t, 0, pi)`
    it takes a minute to fail, and BESSEL.MTH's BESSEL_I is that integral.

    Sympy's own definite integration is the other: over a finite interval it searches
    for minutes on HYPERGEO.MTH's `KUMMER` integrand `t^2*(#e^(2*t)*(1 - t)^(-5/2) -
    1)` from 0 to 1/2, where quadrature, which a finite interval suits, gives the
    digits at once. So there sympy's general methods are not run on the definite
    integral, nor on the antiderivatives taken for it (see `_by_quadrature`), and its
    value comes from our own methods. The examination of singularities still runs, so
    that `INT(1/x^2, x, -1, 1)` is still `inf` rather than a number.
    """
    token = _numerically.set(True)
    try:
        yield
    finally:
        _numerically.reset(token)


def _with_exponentials_combined(head: sp.Basic) -> sp.Basic:
    """The integral with each product of exponentials in its integrand written as one
    exponential, as `#e^(-a*t)*#e^(-s*t)` is `#e^(-a*t - s*t)`. LAPLACE in INT_APPS.MTH
    multiplies its integrand by such a factor."""

    def several(e: sp.Basic) -> bool:
        return e.is_Mul and sum(isinstance(f, sp.exp) for f in e.args) > 1

    def combined(product: sp.Basic) -> sp.Basic:
        exponents = [f.args[0] for f in product.args if isinstance(f, sp.exp)]
        rest = [f for f in product.args if not isinstance(f, sp.exp)]
        return sp.Mul(*rest) * sp.exp(sp.Add(*exponents))

    if not head.function.has(sp.exp):
        return head
    function = attempt(head.function, lambda f: f.replace(several, combined))
    if function is None or function == head.function:
        return head
    return head.func(function, *head.limits)


# SymPy issue, still in 1.15.0rc3: with `meijerg=False`,
# `integrate(exp(-s*t - 3*t), (t, 0, oo))` is `1/(s + 3)` for every `s`, taking `exp` at
# `oo` as 0, though for `s < -3` the integral diverges.
def _with_exponents_nested(head: sp.Basic) -> sp.Basic | None:
    """A definite integral to an infinite end with each exponent of `#e` that is a
    polynomial in the variable written in nested form, or None if none changes.

    Sympy evaluates an antiderivative at an infinite end by substituting it where that
    gives no infinity, and `#e^(-inf*s - inf)` comes out as `0*#e^(-inf*s)`, which is
    0 even though it is infinite for `s < -1`. So `INT(#e^(-s*t - 3*t), t, 0, inf)` was
    `1/(s + 3)` for every `s /= -3`. Written as `#e^(-t*(s + 3))`, and `#e^(-t*(s*t +
    1))` for a higher degree, the variable is in a single term at each level, so a
    substituted infinity multiplies a sum whose sign isn't known and stays unevaluated,
    and the value is found where its sign is.
    """
    if not definite(head) or not head.function.has(sp.exp):
        return None
    variable, low, high = head.limits[0]
    if low.is_finite is not False and high.is_finite is not False:
        return None

    def nested(power: sp.Basic) -> sp.Basic:
        exponent = power.args[0]
        varying = [term for term in sp.Add.make_args(exponent) if term.has(variable)]
        if len(varying) < 2 or not exponent.is_polynomial(variable):
            return power
        written = sp.horner(sp.expand(exponent), wrt=variable)
        return power if written == exponent else sp.exp(written)

    function = attempt(
        head.function,
        lambda f: f.replace(
            lambda e: isinstance(e, sp.exp) and e.has(variable), nested
        ),
    )
    if function is None or function == head.function:
        return None
    return head.func(function, *head.limits)


# SymPy limitation, still in 1.15.0rc3: integrate takes about 11 seconds to leave
# `sqrt(x**2/(1 - x**2 - y**2) + y**2/(1 - x**2 - y**2) + 1)` unevaluated, and leaves
# `sqrt(1/(1 - x**2 - y**2))` unevaluated too, while it does `1/sqrt(1 - x**2 - y**2)` in
# half a second.
def _with_radicands_combined(head: sp.Basic) -> sp.Basic | None:
    """The integral with each radicand that is a sum of quotients and comes to a
    nonnegative constant over a function of the variables written as that quotient,
    with the numerator taken out of the root, or None if there is none.

    The surface of a sphere, SURFACE_AREA in INT_APPS.MTH, integrates `SQRT(x^2/(1 -
    x^2 - y^2) + y^2/(1 - x^2 - y^2) + 1)`, which is `1/SQRT(1 - x^2 - y^2)`; as
    written, the full methods search for seconds before giving up. Taking the
    numerator out changes the root only where the denominator is negative and the
    integrand isn't real, as in `_with_radicals_resolved`. The integral is used only
    if this form answers it.

    A square root over a square `E^2` is instead written as `SQRT(N)/ABS(E)`, which
    holds for all real `N` and `E`: `1/SQRT(c - 1/y^2)` is `ABS(y)/SQRT(c*y^2 - 1)`.
    """
    variables = [limit[0] for limit in head.limits]

    def compound(e: sp.Basic) -> bool:
        return (
            e.is_Pow
            and e.exp.is_Rational
            and not e.exp.is_Integer
            and e.base.is_Add
            and any(sp.denom(term).has(*variables) for term in e.base.args)
        )

    def combined(power: sp.Basic) -> sp.Basic:
        base, exponent = power.args
        numerator, denominator = sp.fraction(sp.cancel(sp.together(base)))
        root = _square_root(denominator)
        if (
            exponent.q == 2
            and root is not None
            and root.has(*variables)
            and numerator.is_extended_real
            and root.is_extended_real
        ):
            return numerator**exponent / sp.Abs(root) ** (2 * exponent)
        if numerator.is_negative:
            numerator, denominator = -numerator, sp.expand(-denominator)
        if numerator.has(*variables) or numerator.is_nonnegative is not True:
            return power
        if not denominator.has(*variables):
            return power
        return numerator**exponent / denominator**exponent

    if not head.function.has(*variables):
        return None
    function = attempt(head.function, lambda f: f.replace(compound, combined))
    if function is None or function == head.function:
        return None
    return head.func(function, *head.limits)


def _square_root(expression: sp.Basic) -> sp.Basic | None:
    """A polynomial whose square is the expression, or None if its factors aren't all
    squares or its constant factor isn't positive."""
    try:
        coefficient, factors = sp.factor_list(expression)
    except Exception:
        return None
    if not coefficient.is_positive or any(m % 2 for _, m in factors):
        return None
    return sp.sqrt(coefficient) * sp.Mul(*(f ** (m // 2) for f, m in factors))


# SymPy limitation, still in 1.15.0rc3: integrate doesn't see that for real `x`, `sqrt(1 +
# sinh(x)**2)` is `cosh(x)`, and leaves it unevaluated. Reported as
# https://github.com/sympy/sympy/issues/4941.
def _with_hyperbolic_squares(head: sp.Basic) -> sp.Basic | None:
    """The integral with each square root of a multiple of a squared hyperbolic sine or
    cosine taken, or None if there is none.

    For real `x`, `SQRT(1 + SINH(x)^2)` is `COSH(x)` and `SQRT(COSH(x)^2 - 1)` is
    `ABS(SINH(x))`. Sympy sees neither: for INT_APPS.MTH's `ARC_LENGTH(COSH(x), x, 0,
    1)`, which integrates the first, the methods take seconds and leave it spelled in
    exponentials, as `INT(#e^x, x, 0, 1)/2 + INT(#e^(-x), x, 0, 1)/2`. The integral is
    used only if this form answers it.
    """
    variables = [limit[0] for limit in head.limits]
    if not all(variable.is_real for variable in variables):
        return None

    def radical(e: sp.Basic) -> bool:
        return (
            e.is_Pow
            and e.exp.is_Rational
            and e.exp.q == 2
            and e.base.has(*variables)
            and e.base.has(sp.sinh, sp.cosh)
        )

    def resolved(power: sp.Basic) -> sp.Basic:
        square = _hyperbolic_square(power.base)
        return power if square is None else square**power.exp

    function = attempt(head.function, lambda f: f.replace(radical, resolved))
    if function is None or function == head.function:
        return None
    return head.func(function, *head.limits)


def _hyperbolic_square(base: sp.Basic) -> sp.Basic | None:
    """`base` as `c*COSH(u)^2` or `c*SINH(u)^2` with a positive `c` and a real `u`, by
    `COSH(u)^2 - SINH(u)^2 = 1`, or None."""
    arguments = {call.args[0] for call in base.atoms(sp.sinh, sp.cosh)}
    if len(arguments) != 1:
        return None
    (argument,) = arguments
    if argument.is_extended_real is not True:
        return None
    expanded = sp.expand(base)
    sine, cosine = sp.sinh(argument), sp.cosh(argument)
    for square, other, swapped in (
        (cosine**2, sine, cosine**2 - 1),
        (sine**2, cosine, sine**2 + 1),
    ):
        written = expanded.replace(
            lambda e: e.is_Pow and e.base == other and e.exp.is_even and e.exp > 0,
            lambda e: swapped ** (e.exp // 2),
        )
        if written.has(other):
            continue
        factor = attempt(written, lambda w: sp.cancel(sp.expand(w) / square))
        if factor is None or factor.has(*argument.free_symbols, sine, cosine):
            continue
        if factor.is_positive:
            return factor * square
    return None


def _with_radicals_resolved(head: sp.Basic) -> sp.Basic | None:
    """The integral with radicals the integrators don't see through rewritten, or None
    if it has none.

    - A root of a reciprocal is the reciprocal of the root: `SQRT(1/(1 - y^2))` is
      `1/SQRT(1 - y^2)`, which differs only where the radicand is negative and the
      integrand isn't real, so `INT(SQRT(1/(1 - y^2)), y)` is `ASIN(y)`.
    - Over a real variable, `a*(1 + COS(u))` is `2*a*COS(u/2)^2` and `a*(1 - COS(u))`
      is `2*a*SIN(u/2)^2`, so for a positive `a` a root of one is a power of an
      absolute value: `SQRT(1 + COS(x))` is `SQRT(2)*ABS(COS(x/2))`, which
      integrates between jumps.
    """
    variables = [limit[0] for limit in head.limits]

    def radical(e: sp.Basic) -> bool:
        return (
            e.is_Pow
            and e.exp.is_Rational
            and not e.exp.is_Integer
            and e.base.has(*variables)
        )

    def resolved(power: sp.Basic) -> sp.Basic:
        base, exponent = power.args
        if base.is_Pow and base.exp.is_Integer and base.exp < 0:
            return base.base ** (base.exp * exponent)
        if not exponent.is_Rational or exponent.q != 2:
            return power
        if not all(variable.is_real for variable in variables):
            return power
        half = _half_angle_square(base)
        return power if half is None else half**exponent

    function = attempt(head.function, lambda f: f.replace(radical, resolved))
    if function is None or function == head.function:
        return None
    return head.func(function, *head.limits)


def _half_angle_square(base: sp.Basic) -> sp.Basic | None:
    """`base` as `c*COS(u/2)^2` or `c*SIN(u/2)^2` with a positive `c`, where it is
    `a + b*COS(u)` with `b` equal to `a` or `-a`, or None."""
    expanded = sp.expand(base)
    cosines = [c for c in expanded.atoms(sp.cos) if c.free_symbols]
    if len(cosines) != 1:
        return None
    (cosine,) = cosines
    b = expanded.coeff(cosine)
    a = sp.expand(expanded - b * cosine)
    if a.has(cosine) or b.has(cosine) or a.free_symbols & cosine.free_symbols:
        return None
    if b.free_symbols & cosine.free_symbols or not (2 * a).is_positive:
        return None
    half = cosine.args[0] / 2
    if sp.expand(a - b) == 0:
        return 2 * a * sp.cos(half) ** 2
    if sp.expand(a + b) == 0:
        return 2 * a * sp.sin(half) ** 2
    return None


def _integral_through(head: sp.Basic, methods: tuple[Method, ...]) -> sp.Basic:
    """An integral evaluated by the methods given, after step functions are handled; see
    `integral`.

    A definite integral's answer is checked against the verdicts of `definite`. Only
    then is an unevaluated integral split by `_by_linearity`, so that one that diverges
    or depends on a sign is answered as a whole first.
    """
    verdict = at_the_singularities(head)
    if verdict is not None and verdict not in VERDICTS:
        return verdict
    if verdict is UNDECIDED:
        value = head
    elif verdict is CONVERGENT and odd_about_the_middle(head):
        return sp.S.Zero
    else:
        ruled = by_a_definite_rule(head) if definite(head) else None
        if ruled is not None:
            return ruled
        reflected = by_reflection(head, verdict is CONVERGENT)
        if reflected is not None:
            return reflected
        value = _answered(head, methods)
        if value is None:
            value = head
        if isinstance(value, sp.Integral) and definite(head):
            # Over an infinite range with endless breaks, no antiderivative is found
            # that `unbroken` proves continuous, and the search can be long.
            _, low, high = head.limits[0]
            if methods is _METHODS or not (low.is_infinite or high.is_infinite):
                value = by_the_antiderivative(head) or value
        infinite = value.has(sp.nan, sp.zoo) or value.is_finite is False
        # SymPy issue, still in 1.15.0rc3: integrate goes through a singularity inside
        # the interval, as described at `at_the_singularities`.
        if verdict is not None and infinite:
            value = head
    value = off_the_polar_plane(head, value)
    past = past_a_singular_end(head, value)
    if past is not None:
        return past
    beyond = beyond_convergence(head, value)
    if beyond is not None:
        return beyond
    if value != head or verdict is UNDECIDED:
        signed = by_the_sign_of_a_parameter(head, value)
        if signed is not None:
            return signed
    if definite(head) and value.has(sp.zoo) and value is not sp.zoo:
        return head
    if value != head:
        return value
    split = _by_linearity(head)
    if methods is _PROVED_METHODS and split.has(sp.Integral):
        # A sum with an integral of endless steps in it takes long to print: sympy
        # approximates each term to order them.
        return head
    return split


class Candidate(NamedTuple):
    """A method's answer, with flags for `_accepted` and the methods to retry if it is
    refused."""

    value: sp.Basic
    #: Correct by construction, so not proved.
    trusted: bool = False
    #: Already in the integral tables' form, or produced by the manual rules, so the
    #: manual rules aren't tried for a shorter one.
    tabled: bool = False
    #: Built from already accepted and formatted answers, so taken as is.
    formed: bool = False
    #: Methods to retry, in order, if this answer is refused. They're only worth trying
    #: when sympy answered wrongly, not when it found nothing.
    retries: tuple[Method, ...] = ()


#: A method takes a head and returns a candidate answer or None.
Method = Callable[[sp.Basic], Candidate | None]


def _answered(head: sp.Basic, methods: tuple[Method, ...]) -> sp.Basic | None:
    """The first answer `_accepted` takes, in printed form, or None.

    When an answer is refused, its `retries` are tried through the same check. Each
    retry runs at most once, since it works from the head and would repeat the same
    slow search.
    """
    retried: set[Method] = set()
    for method in methods:
        candidate = method(head)
        if candidate is None:
            continue
        value = _accepted(head, candidate)
        if value is None:
            for retry in candidate.retries:
                if retry in retried:
                    continue
                retried.add(retry)
                fallback = retry(head)
                if fallback is None:
                    continue
                value = _accepted(head, fallback)
                if value is not None:
                    candidate = fallback
                    break
        if value is None:
            continue
        if candidate.formed:
            return value
        return antiderivative(head, value, tabled=candidate.tabled)
    return None


def _accepted(head: sp.Basic, candidate: Candidate) -> sp.Basic | None:
    """The method's answer as accepted, or None if it is refused.

    A sympy answer is accepted only if `differentiates_back` proves it, or after
    `single_case` narrows it to a proved case; an unevaluated integral is better than
    an unproved antiderivative. `trusted` answers skip the proof, which can take longer
    than the integration did.

    An answer in a function the notation can't express is refused first, trusted or
    not, since proving it can take seconds to minutes. Before that, the answer is moved
    to the principal sheet, and one undefined for some values of the variable is
    narrowed to a case valid everywhere. Answers with no antiderivative to prove
    (definite, multiple, unevaluated, or `formed`) are taken as is.
    """
    value = defined_cases(candidate.value, head.function, head.limits[0][0])
    if definite(head) and not candidate.trusted and _refuted(head, value):
        return None
    if (
        candidate.formed
        or len(head.limits) != 1
        or len(head.limits[0]) != 1
        or value.has(sp.Integral)
    ):
        return value
    variable, integrand = head.limits[0][0], head.function
    value = on_the_principal_sheet(value, integrand, variable)
    if somewhere_only(value):
        value = anywhere(value, integrand, variable)
        if value is None:
            return None
    if unwritable(value, variable):
        return None
    if candidate.trusted or differentiates_back(value, integrand, variable):
        return value
    narrowed = single_case(value, integrand, variable)
    if narrowed == value or unwritable(narrowed, variable):
        return None
    return narrowed


#: The digits to which quadrature must agree with a definite integral's value.
_CHECKED_DIGITS = 15


# SymPy issue, still in 1.15.0rc3: definite integration can take the endpoint difference
# across a branch cut: `integrate(t**(3/2)*(1 - t)**(7/2), (t, 0, -3/2))` gives about
# `-9.87*I`, where the integral is about `15.49*I`. The same cause, a Meijer G case in
# `acosh` that holds only on one side, is https://github.com/sympy/sympy/issues/23566.
def _refuted(head: sp.Basic, value: sp.Basic) -> bool:
    """Whether quadrature refutes the value of a definite integral of numbers.

    Sympy evaluates a definite integral as the difference of an antiderivative at the
    ends without asking whether the antiderivative is continuous between them, so where
    it jumps (a case of a piecewise antiderivative ending inside the interval, a branch
    cut crossed) the value is wrong: `INT(t^(3/2)*(1 - t)^(7/2), t, 0, -3/2)` came out
    as `-9.87*#i` against the true `15.49*#i`. Such a value is refused, and the integral
    is left to the methods that prove their antiderivative unbroken on the interval
    (see `by_the_antiderivative`). Quadrature only refutes: a value it agrees with is
    still taken on the method's own grounds, and one it can't compute to its error
    estimate is not refuted."""
    if not (value.is_number and head.is_number) or value.has(sp.Integral):
        return False
    _, low, high = head.limits[0]
    if not (low.is_finite and high.is_finite):
        # Quadrature over an infinite range is slow where it oscillates.
        return False
    numeric = by_quadrature(head, _CHECKED_DIGITS)
    if not numeric.is_number or numeric.has(sp.Integral):
        return False
    try:
        exact = complex(sp.N(value, _CHECKED_DIGITS + 5))
        estimate = complex(numeric)
    except (TypeError, ValueError):
        return False
    tolerance = 10.0 ** (5 - _CHECKED_DIGITS) * (1 + abs(estimate))
    return abs(exact - estimate) > tolerance


def _of_a_binomial_power(head: sp.Basic) -> Candidate | None:
    """An antiderivative of `c*x^m*(a*x^p + b*x^q)^n` as a power of the binomial, where
    the power of `x` outside is a multiple of the derivative of the binomial's inside,
    or None.

    With `k = q - p`, the integrand is `c*x^(m + n*p)*(a + b*x^k)^n` (Rubi's rule 1607).
    If `m + n*p = k - 1`, its antiderivative is `c*(a + b*x^k)^(n + 1)/(b*k*(n + 1))`
    (rule 267), so `INT((3*x^2 + 10*x^27)^12, x)` is `(10*x^25 + 3)^13/3250`, where
    sympy and the rational integrator expand thirteen terms. More generally, if `m + n*p
    = k*j - 1` for an integer `j` up to `_SPAN`, it is the binomial to the `n + 1` times
    a polynomial of degree `j - 1` in `x^k`, as `INT(x^5*(a + b*x^3)^7, x)` is `(8*b*x^3
    - a)*(b*x^3 + a)^8/(216*b^2)`. Either term of the binomial may be the one factored
    out, unless one is constant: factoring `x` out of `a + b*x` would give `1/a` in the
    answer where the integrand has no pole at `a = 0`.

    `n` must be a number other than -1, 0 and 1, and an integer unless `p = 0`, since
    otherwise `x^(n*p)` can't be factored out. A symbolic `n` is left to
    `_by_derivative_divides`, which makes the split at `n = -1` continuous, and a
    logarithm, where `n + i + 1 = 0` for some `i < j`, to the other methods. For `j >
    1`, a positive integer `n` must be at least `2*j - 1`, else the expanded polynomial
    is shorter, and a negative integer `n` is left to the rational integrator, whose
    numerator vanishes at zero, as in `x^2/(2*(x + 1)^2)`.

    `a`, `b` and the exponents of `x` may be symbolic, and are taken as generic, as the
    tables take them. The answer is `formed`: choosing the constant so that it is
    continuous at `b = 0` or `k = 0`, as `antiderivative` would, gives back the expanded
    polynomial for an integer `n`.
    """
    if len(head.limits) != 1 or len(head.limits[0]) != 1:
        return None
    variable, integrand = head.limits[0][0], head.function
    coefficient, rest = integrand.as_independent(variable, as_Add=False)
    outside, binomial = sp.S.Zero, None
    for factor in sp.Mul.make_args(rest):
        base, exponent = factor.as_base_exp()
        if exponent.has(variable):
            return None
        if base == variable:
            outside += exponent
        elif binomial is None and isinstance(base, sp.Add) and len(base.args) == 2:
            binomial = base, exponent
        else:
            return None
    if binomial is None:
        return None
    base, n = binomial
    if not n.is_Rational or n in (-1, 0, 1):
        return None
    monomials = []
    for term in base.args:
        scale, power = term.as_independent(variable, as_Add=False)
        if power == 1:
            monomials.append((scale, sp.S.Zero))
            continue
        bare, exponent = power.as_base_exp()
        if bare != variable or exponent.has(variable):
            return None
        monomials.append((scale, exponent))
    constant = any(exponent == 0 for _, exponent in monomials)
    for (a, p), (b, q) in (monomials, monomials[::-1]):
        k = q - p
        if (p != 0 and (constant or not n.is_Integer)) or k == 0:
            continue
        # `x^(m + n*p)` is `x^(k*j - 1)`, which is `u^(j - 1)*x^(k - 1)` for `u = x^k`.
        j = attempt(outside + n * p + 1, lambda e: sp.cancel(e / k))
        if j is None or not j.is_Integer or not 1 <= j <= _SPAN:
            continue
        if j > 1 and n.is_Integer and (n < 0 or 2 * j > n + 1):
            continue
        if any(n + i == 0 for i in range(1, j + 1)):
            continue
        inner = a + b * variable**k
        # `INT(v^n*(v - a)^(j - 1), v)/v^(n + 1)`, at `v = a + b*u`.
        v = sp.Dummy("v")
        factor = sum(
            (
                sp.binomial(j - 1, i) * (-a) ** (j - 1 - i) * v**i / (n + i + 1)
                for i in range(j)
            ),
            sp.S.Zero,
        )
        factor = sp.together(sp.expand(factor.subs(v, inner)))
        value = coefficient * inner ** (n + 1) * factor / (k * b**j)
        return Candidate(value, formed=True)
    return None


#: The largest `j = (m + n*p + 1)/k` for which `_of_a_binomial_power` writes the
#: antiderivative as a power of the binomial times a polynomial of degree `j - 1`.
_SPAN = 4


def _of_a_power_times_its_derivative(head: sp.Basic) -> Candidate | None:
    """An antiderivative of `c*g(x)*f(x)^n` as `k*f(x)^(n + 1)/(n + 1)`, where `g/f'` is
    a constant `k`, or None.

    `INT((2*x + 1)*(x^2 + x + 1)^12, x)` is `(x^2 + x + 1)^13/13`, and
    `INT(COS(x)*(SIN(x) + 2)^12, x)` is `(SIN(x) + 2)^13/13`, where sympy and the
    rational and trigonometric integrators expand the power or take minutes. Candidates
    for `f` are the bases of factors that are powers with a rational exponent `n` other
    than -1, so an integrand without one is rejected without work, and each costs one
    cancellation of `g/f'`. A principal power of the variable itself is left to the other
    methods, as is a logarithm, and a base whose derivative vanishes, such as
    `SIN(x)^2 + COS(x)^2`, is a constant in disguise.

    A parameter in the denominator of `k` makes `f'` vanish for some value of it, where
    the answer is undefined. For `n > -1` it is taken as generic, as the tables and
    `_of_a_binomial_power` take it, since an answer continuous there is the expanded
    power for an integer `n`. A negative `n` is left to the other integrators, which
    write such answers as short and continuous, as `(1/COS(a*x) - 1)/a` for
    `INT(SIN(a*x)/COS(a*x)^2, x)`. The answer is `formed`, since `antiderivative` would
    expand it for continuity.
    """
    if len(head.limits) != 1 or len(head.limits[0]) != 1:
        return None
    variable, integrand = head.limits[0][0], head.function
    coefficient, rest = integrand.as_independent(variable, as_Add=False)
    factors = sp.Mul.make_args(rest)
    for index, factor in enumerate(factors):
        # Both signed and principal powers obey the integer shift
        # law. A signed power must keep its constructor across that
        # shift, even when its exponent will be specialized later.
        if isinstance(factor, RealPower):
            if factor.exp.has(variable) or not real_where_defined(factor.base):
                continue
        elif not factor.is_Pow or factor.base == variable or not factor.exp.is_Rational:
            continue
        f, n = factor.args
        if n == -1 or not f.has(variable):
            continue
        outside = sp.Mul(*factors[:index], *factors[index + 1 :])
        derivative = attempt(sp.diff(f, variable), sp.cancel)
        if derivative is None or derivative == 0:
            continue
        k = attempt(outside / derivative, sp.cancel)
        if k is None or k.has(variable, sp.zoo, sp.nan):
            continue
        if not n.is_nonnegative and sp.denom(k).free_symbols:
            continue
        value = factor.func(f, n + 1) / (n + 1)
        if not n.is_Rational:
            value = sp.Piecewise((sp.log(f), sp.Eq(n, -1)), (value, True))
        return Candidate(coefficient * k * value, formed=True)
    return None


def _between_the_ends_by_a_rule(head: sp.Basic) -> Candidate | None:
    """A definite integral as the endpoint difference of the antiderivative
    `_of_a_binomial_power`, `_of_a_power_times_its_derivative`,
    `_by_parts_over_a_polynomial` or `_term_by_term` finds, or None. The last two are used
    only without parameters, where sympy's answer is better written.

    `INT(COS(x)*(SIN(x) + 2)^12, x, 0, pi/2)` is `1586131/13` at once, where the other
    methods run for more than five minutes, and `INT(ASIN(2*x/(x^2 + 1)), x, 0,
    SQRT(3))` is `pi*SQRT(3)/3`, where they search for half a minute in vain.
    `between_the_ends` checks that the antiderivative is continuous on the interval, or
    between its jumps, and the checks in `_integral_through` still apply to the value.
    """
    if not definite(head):
        return None
    variable = head.limits[0][0]
    indefinite = sp.Integral(head.function, variable)
    methods = [_of_a_binomial_power, _of_a_power_times_its_derivative]
    if not head.free_symbols:
        methods += [_by_parts_over_a_polynomial, _term_by_term]
    for method in methods:
        candidate = method(indefinite)
        if candidate is not None:
            value = between_the_ends(head, candidate.value)
            return None if value is None else Candidate(value, formed=True)
    return None


def _of_a_rational_function(head: sp.Basic) -> Candidate | None:
    """An integral of a rational function of its variable, done here, or None.

    Sympy's rational integrator loses terms (see `engine.rational`), so that module
    supplies the antiderivative. A definite integral is the difference of its limits at
    the ends, as Derive does (7.4, p.199). If that fails, sympy is tried, except for an
    integral with no parameters: sympy would give 0 for `INT(1/(x^8 + 1), x, 0, 1)` or
    spend minutes on `1/(x^5 + x + 1)`, so it is left unevaluated.

    Only integrands rational as a whole qualify; a rational term in a larger sum goes
    to sympy with the rest.
    """
    if len(head.limits) != 1 or len(head.limits[0]) not in (1, 3):
        return None
    variable, integrand = head.limits[0][0], head.function
    if integrand.is_rational_function(variable) is not True:
        return None
    if len(head.limits[0]) == 1:
        primitive = rational_antiderivative(integrand, variable)
        if primitive is None:
            return None
        return Candidate(primitive, trusted=True)
    _, low, high = head.limits[0]
    if low.has(variable) or high.has(variable):
        # `INT(1/x, x, 1, x)` is the antiderivative from 1 to `x`; rename the
        # integration variable so it differs from the one in the limit.
        bound = sp.Dummy(variable.name, **variable.assumptions0)
        return _of_a_rational_function(
            sp.Integral(integrand.xreplace({variable: bound}), (bound, low, high))
        )
    primitive = integral(sp.Integral(integrand, variable))
    if primitive.has(sp.Integral):
        return None
    at_ends = ends(
        primitive,
        variable,
        low,
        high,
        lambda point: _toward_an_end(primitive, integrand, variable, point),
    )
    value = None if at_ends is None else at_ends[0] - at_ends[1]
    if value is None or value.has(sp.nan):
        if head.free_symbols or integrand.free_symbols - {variable}:
            return None
        # SymPy issue, partly fixed in 1.15.0rc3: `integrate(1/(x**5 + x + 1), (x, 0, 1))`
        # doesn't finish in a minute, still in 1.15.0rc3, and 1.14 gives 0 for
        # `integrate(1/(x**8 + 1), (x, 0, 1))`. The first is item H6 of
        # https://github.com/sympy/sympy/issues/31287; the second was fixed by PR 28189.
        return Candidate(head, formed=True)
    return Candidate(_on_the_side_of(value, low, high), formed=True)


def _on_the_side_of(value: sp.Basic, low: sp.Basic, high: sp.Basic) -> sp.Basic:
    """A definite integral from a number `low` to a variable `high`, with each logarithm
    of an argument negative at `low` written as the logarithm of its negation, if that
    makes it real.

    The integral is the antiderivative's difference while `high` stays on the side of
    `low` of every pole: `INT(1/t, t, -3, x)` comes out as `LN(x) - LN(3) - pi*#i`,
    which for negative `x` is `LN(-x) - LN(3)`.
    """
    if not (value.has(sp.I) and low.is_number and high.is_Symbol):
        return value
    flipped = {}
    for logarithm in value.atoms(sp.log):
        argument = logarithm.args[0]
        if argument.has(high) and argument.subs(high, low).is_negative:
            flipped[logarithm] = sp.log(-argument) + sp.I * sp.pi
    if not flipped:
        return value
    written = attempt(value, lambda v: sp.expand(v.xreplace(flipped)))
    return value if written is None or written.has(sp.I) else written


# SymPy limitation, gone in 1.15.0rc3: limit can't take the antiderivative of `1/(x**7 +
# 1)`, a RootSum in 1.14, to `oo`, and raises NotImplementedError, as in
# https://github.com/sympy/sympy/issues/23688.
# SymPy issue, new in 1.15.0rc3: there the antiderivative is a sum of logarithms and
# arctangents, and its limit at `oo` is `oo`, though it is finite: the coefficients of the
# logarithms sum to a zero that limit doesn't recognize. Not reported.
def _toward_an_end(
    primitive: sp.Basic, integrand: sp.Basic, variable: sp.Basic, end: sp.Basic
) -> sp.Basic:
    """The antiderivative of a rational function, rewritten so its limit at an end can be
    taken.

    Sympy can't take limits of a `RootSum` of `c(a)*LN(h(a, x))`. If each `h` is monic and
    linear in `x`, the sum is continuous and is evaluated at a finite end, and tends to
    zero at `inf`; at `-inf` it is left alone.

    At an infinite end where the integrand decays like `1/x^2` or faster, each `LN(p)`
    is rewritten as `LN(p/x^d)`; the dropped `d*LN(x)` terms must cancel since the
    integral converges. Sympy can't always see that: for `INT(1/(x^7 + 1), x)` the
    cancellation needs identities of cosines of multiples of `pi/7`, and it gets `inf`
    at `inf`.
    """
    sums = [rs for rs in primitive.atoms(sp.RootSum) if rs.has(variable)]
    if not all(_of_monic_linear_logarithms(rs, variable) for rs in sums):
        return primitive
    if not end.is_infinite:
        return primitive.xreplace({rs: rs.subs(variable, end) for rs in sums})
    numerator, denominator = sp.fraction(sp.cancel(integrand))
    if sp.degree(denominator, variable) - sp.degree(numerator, variable) < 2:
        return primitive
    if sums and end is not sp.oo:
        return primitive
    # Only logarithms outside the sums; those inside are over the sums' own variables.
    outside = primitive.xreplace({rs: sp.S.Zero for rs in sums})
    logarithms = [log for log in outside.atoms(sp.log) if log.has(variable)]
    if not all(log.args[0].is_polynomial(variable) for log in logarithms):
        return primitive
    toward = variable if end is sp.oo else -variable
    return primitive.xreplace(
        {
            **{rs: sp.S.Zero for rs in sums},
            **{
                log: sp.log(
                    sp.expand(log.args[0] / toward ** sp.degree(log.args[0], variable))
                )
                for log in logarithms
            },
        }
    )


def _of_monic_linear_logarithms(rs: sp.RootSum, variable: sp.Basic) -> bool:
    """Whether the `RootSum` is of `c(a)*LN(h(a, x))`, with each `h` linear and monic in
    the variable."""
    (t,), body = rs.fun.args
    coefficient, logarithm = body.as_independent(variable, as_Add=False)
    if not isinstance(logarithm, sp.log) or not coefficient.is_rational_function(t):
        return False
    if not logarithm.args[0].is_polynomial(variable):
        return False
    argument = sp.Poly(logarithm.args[0], variable)
    return argument.degree() == 1 and argument.LC() == 1


def cubic_antiderivative(value: sp.Expr) -> sp.Expr:
    """Write a cubic integral in logs and, for a conjugate pair, an arctangent.

    Only for the answer to an indefinite INT. Keep the RootSum for computation:
    it differentiates back exactly and can be evaluated at the endpoints without
    taking limits of nested radicals. Its derivative recovers the proper fraction
    with the original denominator, even where the sum runs over the residues.
    """
    if len(value.free_symbols) != 1:
        return value
    (x,) = value.free_symbols
    # Long division may also have contributed a polynomial.
    plain, summed = value.as_independent(sp.RootSum, as_Add=True)
    coefficient, total = summed.as_coeff_Mul()
    if not (
        isinstance(total, sp.RootSum)
        and total.poly.degree() == 3
        and total.poly.domain in (sp.ZZ, sp.QQ)
        and _of_monic_linear_logarithms(total, x)
        and plain.is_polynomial(x)
    ):
        return value
    numerator, denominator = total.diff(x).as_numer_denom()
    split = cubics.fractions(sp.Poly(numerator, x), sp.Poly(denominator, x))
    if split is None:
        return value
    parts, width = split
    result = sp.S.Zero
    if width is not None:
        # m*x + n = m/2 * Q' + n - b*m/2 for Q = x^2 + b*x + c.
        top, base = parts.pop()
        b = base.coeff(x)
        m = top.coeff(x)
        n = top.subs(x, 0)
        result += m / 2 * sp.log(base)
        result += (2 * n - b * m) / width * sp.atan((2 * x + b) / width)
    result += sum(top * sp.log(base) for top, base in parts)
    return plain + coefficient * result if is_written(result) else value


def _of_a_trigonometric_function(head: sp.Basic) -> Candidate | None:
    """An antiderivative of a rational function of the sine and cosine of one linear
    argument, by `engine.trigonometric`, or None. Sympy can spend minutes on these with
    parametric coefficients, and splits over parameter values.
    """
    if len(head.limits) != 1 or len(head.limits[0]) != 1:
        return None
    variable = head.limits[0][0]
    primitive = trigonometric_antiderivative(head.function, variable)
    if primitive is None:
        return None
    return Candidate(primitive, trusted=True, tabled=True)


def _of_a_radical(head: sp.Basic) -> Candidate | None:
    """An antiderivative of a rational function of the variable and roots of linear or
    quadratic polynomials, by `engine.radical`, or None.

    Sympy can spend minutes on these with parametric coefficients. Remaining integrals
    in the answer are evaluated separately; if one fails or is the head itself, this
    returns None.
    """
    if len(head.limits) != 1 or len(head.limits[0]) != 1:
        return None
    variable = head.limits[0][0]
    primitive = radical_antiderivative(head.function, variable)
    if primitive is None:
        return None
    for left in primitive.atoms(sp.Integral):
        if sp.cancel(left.function - head.function) == 0:
            return None
        done = integral(left)
        if done.has(sp.Integral):
            return None
        primitive = primitive.xreplace({left: done})
    return Candidate(primitive, trusted=True, tabled=True)


# SymPy limitation, still in 1.15.0rc3: Risch picks its exponential generator by set
# order, so its antiderivative of `coth(a*x)**2` written in exponentials, while correct,
# depends on the string hash seed.
def _over_an_exponential(head: sp.Basic) -> Candidate | None:
    """An antiderivative of a rational function of exponentials of multiples of one linear
    argument, by the substitution `u = #e^(g*x)`, or None.

    Risch leaves such integrals as a `ROOT_SUM` when it can't tell real roots from
    complex ones, where the substitution gives the table's `ATAN` form. Risch is also
    nondeterministic here, its generator depending on the string hash seed.

    `g` is the largest value of which every exponent's slope is an integer multiple.
    Returns None if anything else depends on the variable, or if the rational function
    of `u` has an irreducible denominator factor above degree 2, whose roots would give
    pages of nested radicals.
    """
    if len(head.limits) != 1 or len(head.limits[0]) != 1:
        return None
    variable, integrand = head.limits[0][0], head.function
    exponentials = [e for e in integrand.atoms(sp.exp) if e.has(variable)]
    if not exponentials:
        return None
    linear = []
    for exponential in exponentials:
        exponent = sp.expand(exponential.args[0])
        slope = exponent.coeff(variable)
        offset = sp.expand(exponent - slope * variable)
        if slope == 0 or slope.has(variable) or offset.has(variable):
            return None
        linear.append((exponential, slope, offset))
    _, first, _ = min(linear, key=lambda entry: sp.default_sort_key(entry[1]))
    ratios = [sp.cancel(slope / first) for _, slope, _ in linear]
    if not all(ratio.is_Rational for ratio in ratios):
        return None
    unit = sp.gcd([sp.Rational(ratio) for ratio in ratios])
    numeric, _ = first.as_coeff_Mul()
    if numeric < 0:
        unit = -unit
    rate = first * unit
    u = sp.Dummy("u", positive=True)
    written = integrand.xreplace(
        {
            exponential: sp.exp(offset) * u ** (ratio / unit)
            for (exponential, _, offset), ratio in zip(linear, ratios)
        }
    )
    if written.has(variable):
        return None
    rational = sp.cancel(written / (rate * u))
    try:
        _, factors = sp.factor_list(sp.denom(rational), u)
    except Exception:
        return None
    if any(sp.degree(factor, u) > 2 for factor, _ in factors):
        return None
    found = rational_antiderivative(rational, u, binomials=True, formal=True)
    if found is None or found.has(sp.RootSum, sp.I):
        return None
    found = found.xreplace({u: sp.exp(rate * variable)})
    return Candidate(found, trusted=True, tabled=True)


def _of_a_polynomial_times_a_wave(head: sp.Basic) -> Candidate | None:
    """Integrate P(x) sin(a*x+b) or P(x) cos(a*x+b) by parts.

    Each step differentiates P and integrates the wave. The remainder
    vanishes once the polynomial has been differentiated past its degree.
    """
    if len(head.limits) != 1 or len(head.limits[0]) != 1 or not head.function.is_Mul:
        return None
    variable = head.limits[0][0]
    waves = [
        factor for factor in head.function.args
        if isinstance(factor, (sp.sin, sp.cos)) and factor.has(variable)
    ]
    if len(waves) != 1:
        return None
    wave = waves[0]
    angle = wave.args[0]
    factor = head.function / wave
    if not factor.has(variable) or not manageable(factor, nodes=64, power=16):
        return None
    if not factor.is_polynomial(variable):
        return None
    slope = angle.coeff(variable)
    if not slope.is_Rational or not slope or (angle - slope * variable).has(variable):
        return None
    polynomial = sp.Poly(factor, variable)
    if polynomial.degree() > 16:
        return None
    answer, scale = sp.S.Zero, sp.S.One
    while not polynomial.is_zero:
        if wave.func == sp.sin:
            wave, scale = sp.cos(angle), -scale / slope
        else:
            wave, scale = sp.sin(angle), scale / slope
        answer += scale * polynomial.as_expr() * wave
        polynomial, scale = polynomial.diff(), -scale
    return Candidate(answer, trusted=True, tabled=True)


def _of_an_exponential_times_a_wave(head: sp.Basic) -> Candidate | None:
    """An antiderivative of `c*#e^(k*x + d)*COS(b*x + e)` or the same with a sine, by
    the integral tables, or None.

    The tables give `#e^(k*x + d)*(k*COS(b*x + e) + b*SIN(b*x + e))/(k^2 + b^2)`, and
    `#e^(k*x + d)*(k*SIN(b*x + e) - b*COS(b*x + e))/(k^2 + b^2)` for the sine. Sympy
    finds these for rational slopes but not for `INT(COS(x)*#e^((1 - SQRT(13))*x/2),
    x)`, so only numeric slopes are taken here, real and nonzero; symbolic ones are
    left to sympy, which splits off `k^2 + b^2 = 0`.
    """
    if len(head.limits) != 1 or len(head.limits[0]) != 1:
        return None
    variable, integrand = head.limits[0][0], head.function
    coefficient, rest = integrand.as_independent(variable, as_Add=False)
    exponent, wave = sp.S.Zero, None
    for factor in sp.Mul.make_args(rest):
        if isinstance(factor, sp.exp):
            exponent += factor.args[0]
        elif wave is None and isinstance(factor, (sp.sin, sp.cos)):
            wave = factor
        else:
            return None
    if wave is None or exponent == 0:
        return None
    slopes = []
    for argument in (exponent, wave.args[0]):
        polynomial = attempt(argument, lambda a: sp.Poly(a, variable))
        if polynomial is None or polynomial.degree() != 1:
            return None
        slope = polynomial.LC()
        if not slope.is_number or not slope.is_extended_real or slope == 0:
            return None
        slopes.append(slope)
    k, b = slopes
    value = coefficient * sp.exp(exponent) * exponential_wave(wave, k, b)
    return Candidate(value, trusted=True, tabled=True)


def exponential_wave(wave: sp.Basic, k: sp.Basic, b: sp.Basic) -> sp.Basic:
    """The factor beside the exponential in the primitive above, where the slopes
    k and b are real and at least one is nonzero."""
    argument = wave.args[0]
    if isinstance(wave, sp.cos):
        shape = k * sp.cos(argument) + b * sp.sin(argument)
    else:
        shape = k * sp.sin(argument) - b * sp.cos(argument)
    scale = 1 / (k**2 + b**2)
    if scale.is_number:
        scale = forced(scale, sp.radsimp)
    return scale * shape


def _on_each_side_of_a_kink(head: sp.Basic) -> Candidate | None:
    """An antiderivative of an integrand with `ABS(u)` or `SIGN(u)`, where `u = a*x + b`
    with a numeric `a`, or None.

    Where the integrand is `A + B*SIGN(u)`, with an antiderivative of `B` finite at `u =
    0`, it is integrated as Derive does (see `_by_the_sign_at_the_zero`). Otherwise, on
    each side of `u = 0` the integrand is an ordinary function, `ABS(u)` being `u` or
    `-u` and `SIGN(u)` being 1 or -1. Each side is integrated over the positive `t =
    ABS(u)`, giving `P(t)` for `u > 0` and `M(t)` for `u < 0`, so the antiderivative is
    `(P + M)/2 + SIGN(u)*(P - M)/2` everywhere: `(#e^ABS(x) - 1)*SIGN(x)` for
    `#e^ABS(x)`, and `SIGN(x)*LN(ABS(x))` for `1/ABS(x)`. `M` is first shifted by a
    constant so the two meet where both have a finite limit at `u = 0`, which keeps the
    antiderivative continuous. Steps of other arguments are left to the integrals on
    each side, except in a sum, whose terms are integrated apart, each with the jumps of
    its own steps.
    """
    if len(head.limits) != 1 or len(head.limits[0]) != 1:
        return None
    variable, integrand = head.limits[0][0], head.function
    if variable.is_real is not True:
        return None
    arguments = sorted(
        {
            step.args[0]
            for step in integrand.atoms(sp.Abs, sp.sign)
            if step.has(variable)
        },
        key=sp.default_sort_key,
    )
    if len(arguments) > 1 and isinstance(integrand, sp.Add):
        # Terms with the steps of fewer arguments are shorter integrated apart.
        parts = [integral(sp.Integral(term, variable)) for term in integrand.args]
        if any(part.has(sp.Integral) for part in parts):
            return None
        return Candidate(sp.Add(*parts), formed=True)
    for argument in arguments:
        polynomial = attempt(argument, lambda a: sp.Poly(a, variable))
        if polynomial is None or polynomial.degree() != 1:
            continue
        slope, offset = polynomial.all_coeffs()
        if not slope.is_Rational:
            continue
        found = _by_the_sign_at_the_zero(integrand, variable, argument, slope, offset)
        if found is None:
            found = _either_side(integrand, variable, argument, slope, offset)
        if found is not None:
            return Candidate(found, trusted=True, tabled=True)
    if len(arguments) == 1:
        return _of_constant_sign(integrand, variable, arguments[0])
    return None


def _between_the_ends_of_a_kink(head: sp.Basic) -> Candidate | None:
    """A definite integral with parameters of an integrand with a step in its variable,
    as the endpoint difference of its antiderivative, or None.

    Sympy integrates a step between symbolic limits by splitting at the jump, which it
    places with `MAX` and `MIN` of the limits, and the answer comes out in nested
    absolute values, split on the order of the limits. An antiderivative that
    `between_the_ends` proves continuous gives the integral at once, for limits in
    either order: `INT(ABS(x), x, a, b)` is `b*ABS(b)/2 - a*ABS(a)/2`.

    An antiderivative is often written with `SIGN(u)` times a multiple of `u`, as
    `-(x - a)^2*SIGN(a - x)/2` for `ABS(x - a)`, which the proof can't take across `u
    = 0`. For a polynomial `u` in the variable, `SIGN(u)*c` is `ABS(u)*(c/u)` wherever
    `u` is nonzero, so where `c/u` cancels to a form continuous across the zeros, the
    two differ at finitely many points, and the continuous one is the antiderivative
    whose endpoint difference is the integral.

    Integrands are taken only if they are polynomials in the variable and steps of
    polynomials, whose antiderivatives come at once and are polynomials of the same
    kind. With another function of the variable, as in `ABS(x)*COS(x)`, the
    antiderivative takes longer and its sign doesn't cancel.
    """
    if not definite(head):
        return None
    variable, low, high = head.limits[0]
    if not head.free_symbols or variable.is_real is not True:
        return None
    if not (low.is_finite and high.is_finite):
        return None
    # The midpoint plus or minus half the distance, as `MAX` and `MIN` are answered.
    integrand = attempt(
        head.function,
        lambda f: f.replace(
            lambda e: isinstance(e, (sp.Max, sp.Min)), lambda e: e.rewrite(sp.Abs)
        ),
    )
    if integrand is None:
        return None
    steps = [
        step
        for step in sp.ordered(integrand.atoms(sp.Abs, sp.sign))
        if step.has(variable)
    ]
    if not steps or not all(step.args[0].is_polynomial(variable) for step in steps):
        return None
    held = {step: sp.Dummy() for step in steps}
    if not integrand.xreplace(held).is_polynomial(variable):
        return None
    found = integral(sp.Integral(integrand, variable))
    if found.has(sp.Integral):
        return None
    for written in (found, _with_signs_as_absolute_values(found, variable)):
        if written is None:
            continue
        value = between_the_ends(head, written, anywhere=True)
        if value is not None:
            return Candidate(value, formed=True)
    return None


def _with_signs_as_absolute_values(
    expression: sp.Basic, variable: sp.Basic
) -> sp.Basic | None:
    """The expression with each `SIGN(u)` of a polynomial `u` in the variable, and its
    coefficient `c`, written as `ABS(u)*(c/u)` with `c/u` cancelled, or None if there is
    none; see `_between_the_ends_of_a_kink`."""
    signs = [
        step
        for step in expression.atoms(sp.sign)
        if step.has(variable) and step.args[0].is_polynomial(variable)
    ]
    if not signs:
        return None
    try:
        parts = sp.collect(sp.expand(expression), signs, evaluate=False)
    except Exception:
        return None
    total = sp.S.Zero
    for factor, coefficient in parts.items():
        if factor in signs:
            argument = factor.args[0]
            quotient = attempt(coefficient / argument, sp.cancel)
            if quotient is None:
                return None
            total += quotient * sp.Abs(argument)
        else:
            total += factor * coefficient
    return total


def _for_each_sign_of_a_parameter(head: sp.Basic) -> sp.Basic | None:
    """An indefinite integral whose integrand has `ABS(p)` or `SIGN(p)` of a real
    parameter `p` that also occurs outside them, integrated for each sign of `p`, or
    None.

    `ABS(p)` is `p` or `-p`, so on each side the parameter may cancel: ODE.MTH's
    homogeneous method integrates `(-x - SQRT(y)*ABS(x))/(x*y)` over `y`, which is `-(1
    + SQRT(y))/y` for positive `x`. Integrated as it stands, the answer is in
    `LN(x*(2*y - 1) - SQRT(y)*ABS(x))`, with a constant `LN(x)` hidden in it, which the
    method carries into its solution as a factor. The answers `P` for `p > 0` and `M`
    for `p < 0` are joined as `(P + M)/2 + SIGN(p)*(P - M)/2`.
    """
    if len(head.limits) != 1 or len(head.limits[0]) != 1:
        return None
    variable, integrand = head.limits[0][0], head.function
    steps = {
        step
        for step in integrand.atoms(sp.Abs, sp.sign)
        if not step.has(variable) and step.args[0].free_symbols
    }
    parameters = {step.args[0] for step in steps}
    if len(parameters) != 1:
        return None
    (parameter,) = parameters
    if parameter.is_real is not True:
        return None
    held = {step: sp.Dummy() for step in sp.ordered(steps)}
    if not integrand.xreplace(held).has(*parameter.free_symbols):
        return None
    sides = []
    for side in (1, -1):
        written = {
            step: side * parameter if isinstance(step, sp.Abs) else sp.Integer(side)
            for step in steps
        }
        part = attempt(integrand.xreplace(written), sp.cancel)
        if part is None:
            return None
        found = integral(sp.Integral(part, variable))
        if found.has(sp.Integral):
            return None
        sides.append(found)
    plus, minus = sides
    if attempt(plus - minus, sp.simplify) == 0:
        return plus
    return folded_signs((plus + minus) / 2 + sp.sign(parameter) * (plus - minus) / 2)


def _linear(expression: sp.Basic, variable: sp.Basic) -> bool:
    """Whether `expression` is a polynomial of degree 1 in `variable`."""
    try:
        return sp.Poly(expression, variable).degree() == 1
    except Exception:
        return False


def _between_poles(head: sp.Basic) -> sp.Basic | None:
    """An antiderivative of `h/ABS(u)^n` for an odd `n` by `_of_constant_sign`, or None.

    It goes before `across_the_steps`: the zeros of `u` are outside the integrand's
    domain, so there is no jump to make the antiderivative continuous across.
    """
    if len(head.limits) != 1 or len(head.limits[0]) != 1:
        return None
    variable, integrand = head.limits[0][0], head.function
    if variable.is_real is not True:
        return None
    steps = [step for step in integrand.atoms(sp.Abs, sp.sign) if step.has(variable)]
    if len(steps) != 1 or not isinstance(steps[0], sp.Abs):
        return None
    _, power = integrand.as_independent(steps[0], as_Add=False)
    if not (power.is_Pow and power.exp.is_negative):
        return None
    found = _of_constant_sign(integrand, variable, steps[0].args[0])
    return None if found is None else found.value


def _of_constant_sign(
    integrand: sp.Basic, variable: sp.Basic, argument: sp.Basic
) -> Candidate | None:
    """An antiderivative of `h*ABS(u)^n` for an odd `n`, as `SIGN(u)*G` with `G` one of
    `h*u^n`, or None.

    Between consecutive zeros of `u` the sign is constant, so `SIGN(u)*G` is an
    antiderivative there. Where `n` is negative the zeros are outside the integrand's
    domain, as for `1/x`: `INT(COT(x)/ABS(SIN(x)), x)` is `-SIGN(SIN(x))/SIN(x)`. Where
    it is positive, the integrand is continuous across a zero, and so must the
    antiderivative be: `G` must be a function of `u` vanishing with it, as `-COS(y)^2/2`
    for `SIN(y)*ABS(COS(y))`, which gives `-COS(y)*ABS(COS(y))/2`.
    """
    steps = [step for step in integrand.atoms(sp.Abs, sp.sign) if step.has(variable)]
    if steps != [sp.Abs(argument)]:
        return None
    if _linear(argument, variable):
        # `_either_side` writes these in real terms: `SIGN(x)*LN(ABS(x))`.
        return None
    rest, power = integrand.as_independent(sp.Abs(argument), as_Add=False)
    base, exponent = power.as_base_exp()
    if base != sp.Abs(argument) or not (exponent.is_integer and exponent.is_odd):
        return None
    if rest.has(sp.Abs(argument)):
        return None
    found = integral(sp.Integral(rest * argument**exponent, variable))
    if found.has(sp.Integral):
        return None
    if exponent > 0:
        size = sp.Dummy("u")
        inside = attempt(found, lambda g: sp.cancel(g.subs(argument, size)))
        if inside is None or inside.has(variable):
            return None
        at_zero = attempt(inside, lambda g: sp.limit(g, size, 0))
        if at_zero is None or at_zero.is_zero is not True:
            return None
    return Candidate(folded_signs(sp.sign(argument) * found), trusted=True, formed=True)


def _by_the_sign_at_the_zero(
    integrand: sp.Basic,
    variable: sp.Basic,
    argument: sp.Basic,
    slope: sp.Basic,
    offset: sp.Basic,
) -> sp.Basic | None:
    """The antiderivative `_on_each_side_of_a_kink` builds at the zero `x0` of `argument`
    when the integrand is `A + B*SIGN(u)`, or None.

    `ABS(u)` is `u*SIGN(u)`, so where the steps of `u` (and of its multiples) enter
    the integrand rationally, it is `A + B*SIGN(u)` away from `x0`, with `A` and `B`
    free of them. If `G`, an antiderivative of `B`, has a finite limit `L` at `x0`,
    `SIGN(u)*(G - L)` has the derivative `B*SIGN(u)` on each side and is continuous
    across `x0`, as Derive integrates: `INT(COS(x)*SIGN(x - 5), x)` is `SIGN(x -
    5)*(SIN(x) - SIN(5))`. Steps of other arguments are left to the integrals of `A`
    and `B`, which is how a product of steps of several arguments is integrated.
    """
    sign = sp.Dummy("s")
    held = {}
    for step in integrand.atoms(sp.Abs, sp.sign):
        ratio = attempt(step.args[0], lambda a: sp.cancel(a / argument))
        if ratio is None or not ratio.is_Rational or ratio == 0:
            continue
        if isinstance(step, sp.Abs):
            held[step] = abs(ratio) * argument * sign
        else:
            held[step] = sp.sign(ratio) * sign
    written = integrand.xreplace(held)
    if not written.has(sign) or written.is_rational_function(sign) is not True:
        return None
    sides = [attempt(written, lambda w: w.subs(sign, side)) for side in (1, -1)]
    if any(side is None or side.has(sp.nan, sp.zoo) for side in sides):
        return None
    plus, minus = sides
    found = [
        integral(sp.Integral(part, variable)) if part != 0 else sp.S.Zero
        for part in ((plus + minus) / 2, (plus - minus) / 2)
    ]
    if any(part.has(sp.Integral) for part in found):
        return None
    even, odd = found
    zero = -offset / slope
    size = sp.Dummy("t", positive=True)
    near = [
        attempt(
            odd, lambda g: sp.limit(g.subs(variable, zero + side * size), size, 0, "+")
        )
        for side in (1, -1)
    ]
    if any(
        value is None or value.has(sp.nan, sp.Limit, sp.oo, -sp.oo, sp.zoo)
        for value in near
    ):
        return None
    if near[0] != near[1] and attempt(near[0] - near[1], sp.simplify) != 0:
        return None
    odd -= near[0]
    # `SIGN(u)*(G - L)` is `ABS(u)*(G - L)/u` where the quotient cancels, as for a
    # polynomial `G`; that spelling is preferred where it is no longer.
    spellings = []
    quotient = attempt(odd / argument, sp.cancel)
    if quotient is not None and not sp.denom(quotient).has(variable):
        spellings.append(
            attempt(quotient, lambda q: even + sp.Abs(argument) * sp.factor(q))
        )
    spellings += [
        attempt(odd, lambda g: folded_signs(even + sp.sign(argument) * spell(g)))
        for spell in (lambda g: g, sp.factor, sp.expand)
    ]
    return min(
        (spelling for spelling in spellings if spelling is not None),
        key=sp.count_ops,
        default=None,
    )


def _either_side(
    integrand: sp.Basic,
    variable: sp.Basic,
    argument: sp.Basic,
    slope: sp.Basic,
    offset: sp.Basic,
) -> sp.Basic | None:
    """The antiderivative `_on_each_side_of_a_kink` builds at the zero of `argument`, or
    None."""
    size = sp.Dummy("t", positive=True)
    sides = []
    for side in (1, -1):
        # A step of a multiple `k*u` of the argument is `ABS(k)*t` or `SIGN(k)*side`
        # on this side, where `t = side*u` is positive and `x = (side*t - b)/a`.
        held = {}
        for step in integrand.atoms(sp.Abs, sp.sign):
            ratio = attempt(step.args[0], lambda a: sp.cancel(a / argument))
            if ratio is None or not ratio.is_Rational or ratio == 0:
                continue
            if isinstance(step, sp.Abs):
                held[step] = abs(ratio) * size
            else:
                held[step] = sp.sign(ratio) * side
        written = attempt(
            integrand.xreplace(held),
            lambda f: f.subs(variable, (side * size - offset) / slope) * side / slope,
        )
        if written is None or written.has(variable):
            return None
        piece = integral(sp.Integral(written, size))
        if piece.has(sp.Integral):
            return None
        sides.append(piece)
    plus, minus = sides
    near = [attempt(value, lambda v: sp.limit(v, size, 0, "+")) for value in sides]
    if any(value is None or value.has(sp.nan, sp.Limit) for value in near):
        return None
    # A parameter is taken as generic, as in `c/a`, which is finite.
    if not any(value.has(sp.oo, -sp.oo, sp.zoo) for value in near):
        minus += near[0] - near[1]
    spellings = []
    for above in _side_sizes(plus, size, argument):
        for below in _side_sizes(minus, size, -argument):
            upper, lower = plus.subs(size, above), minus.subs(size, below)
            total, difference = (upper + lower) / 2, (upper - lower) / 2
            constant = attempt(
                total + difference * sp.sign(argument),
                lambda v: sp.expand(v).as_independent(variable, as_Add=True)[0],
            )
            if constant is None:
                continue
            total -= constant
            for spell in (sp.factor, sp.expand):
                spellings.append(
                    attempt(
                        spell,
                        lambda s: folded_signs(
                            s(s(total) + s(difference) * sp.sign(argument))
                        ),
                    )
                )
    return min(
        (spelling for spelling in spellings if spelling is not None),
        key=sp.count_ops,
        default=None,
    )


def _side_sizes(piece: sp.Basic, size: sp.Basic, argument: sp.Basic) -> list[sp.Basic]:
    """What `t` may be written as in an antiderivative over `t` from `_either_side`, on
    the side where `argument` is positive: `ABS(argument)`, as in `LN(ABS(x))`, and
    `argument` itself where the antiderivative is a polynomial in `t` and in steps of
    `t`, so it is real on the other side too."""
    sizes = [sp.Abs(argument)]
    steps = {
        step: sp.Dummy()
        for step in sp.ordered(piece.atoms(sp.Abs, sp.sign))
        if step.has(size)
    }
    if piece.xreplace(steps).is_polynomial(size):
        sizes.append(argument)
    return sizes


def _across_the_zeros_of_a_polynomial(head: sp.Basic) -> Candidate | None:
    """An antiderivative of an integrand with `ABS(p)` or `SIGN(p)`, where `p` is a
    polynomial of degree 2 or more in the variable whose real zeros can be written, or
    None.

    Wherever `p` is nonzero, `SIGN(p)` is `s`, the product of the signs of its factors
    of odd multiplicity that have real zeros, times a constant sign, and `ABS(p)` is
    `p*s`. So the integrand is `A + s*B` with `A` and `B` free of steps, and for an
    antiderivative `G` of `B`, `s*G` is one of `s*B` between the zeros. At a zero `r`
    of odd multiplicity, `s` changes from `-s_r` to `s_r`, so where `G` is continuous
    `s*G` jumps by `2*s_r*G(r)`, and `s*G - s_r*G(r)*SIGN(x - r)` doesn't. `G` is
    shifted to vanish at one zero, which drops its term: `INT(ABS(x^2 + 5*x + 6), x)`
    is `SIGN(x + 3)*((2*x^3 + 15*x^2 + 36*x + 28)*SIGN(x + 2) + 1)/6`, as Derive has it.

    Zeros that move with a parameter may meet, and where they do, their terms vanish.
    Where they meet at the zero `G` vanishes at, `s*G` is continuous, but elsewhere a
    jump is left. So where a zero moves, at most two real zeros are taken, both simple,
    and a moving one only of a linear factor with a numeric slope, which is real and
    finite for every value.
    """
    if len(head.limits) != 1 or len(head.limits[0]) != 1:
        return None
    variable, integrand = head.limits[0][0], head.function
    if variable.is_real is not True:
        return None
    steps = {step for step in integrand.atoms(sp.Abs, sp.sign) if step.has(variable)}
    arguments = {step.args[0] for step in steps}
    if len(arguments) != 1:
        return None
    (argument,) = arguments
    degree = attempt(argument, lambda a: sp.Integer(sp.Poly(a, variable).degree()))
    if degree is None or degree < 2:
        return None
    found = _real_zeros(argument, variable)
    if found is None:
        return None
    sign, zeros = found
    # `ABS(p)^n` and `SIGN(p)^n` are `p^n*s^n` and `s^n`, and `s^2` is 1.
    held = sp.Dummy("s")
    written = integrand.xreplace(
        {sp.Abs(argument): argument * held, sp.sign(argument): held}
    )
    written = written.replace(
        lambda e: e.is_Pow and e.base == held and e.exp.is_integer,
        lambda e: held ** (e.exp % 2),
    )
    signed = sp.diff(written, held)
    if signed.has(held) or signed == 0:
        return None
    unsigned = written.subs(held, 0)
    base = integral(sp.Integral(signed, variable))
    if base.has(sp.Integral):
        return None
    rest = sp.S.Zero
    if unsigned != 0:
        rest = integral(sp.Integral(unsigned, variable))
        if rest.has(sp.Integral):
            return None
    at = []
    polynomial = base.is_polynomial(variable)
    for zero, factor, _, _ in zeros:
        if not unbroken(base, variable, zero - 1, zero + 1):
            return None
        # A polynomial is first reduced by the factor, which shortens its value at an
        # irrational zero.
        reduced = base
        if polynomial:
            reduced = attempt(base, lambda b: sp.rem(b, factor, variable))
        if reduced is None:
            return None
        value = attempt(
            reduced, lambda b: rationalized(sp.expand(b.subs(variable, zero)))
        )
        # Past a zero where the antiderivative isn't real the integrand isn't either,
        # and the jump there would add an imaginary constant on the real side.
        if value is None or value.is_extended_real is not True:
            return None
        at.append(value)
    spellings = []
    for shift in at:
        jumps = [
            side * (value - shift) * sp.sign(kink)
            for (_, _, kink, side), value in zip(zeros, at)
        ]
        shifted = base - shift
        for spell in (sp.factor, sp.expand):
            spellings.append(
                attempt(
                    shifted,
                    lambda s: folded_signs(
                        sign * spell(s) - sp.Add(*[spell(j) for j in jumps])
                    ),
                )
            )
    value = min(
        (spelling for spelling in spellings if spelling is not None),
        key=sp.count_ops,
        default=None,
    )
    if value is None:
        return None
    return Candidate(value + rest, trusted=True, tabled=True)


def _real_zeros(
    polynomial: sp.Basic, variable: sp.Basic
) -> tuple[sp.Basic, list[tuple[sp.Basic, sp.Basic, sp.Basic, sp.Basic]]] | None:
    """`(s, zeros)` for `_across_the_zeros_of_a_polynomial`, or None if the real zeros
    can't all be written, or may meet.

    `s` is the sign of the polynomial away from its zeros, as a constant sign times the
    signs of the factors of odd multiplicity that have real zeros. For each real zero
    `r` of such a factor `f`, `zeros` has `(r, f, k, c)`: `k` is a linear polynomial
    zero at `r`, `f` itself if it is linear, and `c` is the sign `s` takes just right of
    `r` times the sign of `k`'s slope, so that `c*SIGN(k)` is `s_r*SIGN(x - r)`.
    """
    try:
        constant, factors = sp.factor_list(polynomial, variable)
    except Exception:
        return None
    # The sign of the constant factor and of the factors without real zeros.
    fixed = sp.sign(constant)
    # Factors of odd multiplicity with real zeros, each with its zeros.
    kinks: list[tuple[sp.Basic, list[tuple[sp.Basic, sp.Basic]]]] = []
    # The number of real zeros with multiplicity, whether any moves with a parameter,
    # and whether all are simple.
    count, moving, simple = 0, False, True
    for factor, multiplicity in factors:
        poly = sp.Poly(factor, variable)
        if poly.degree() == 0:
            fixed *= sp.sign(factor) ** multiplicity
            continue
        if poly.degree() == 1:
            slope, offset = poly.all_coeffs()
            if not (slope.is_number and slope.is_zero is False):
                return None
            roots = [(-offset / slope, factor)]
        elif factor.free_symbols - {variable}:
            return None
        else:
            try:
                real = poly.count_roots()
                if real == 0:
                    solved = {}
                else:
                    solved = sp.roots(poly, trig=True)
            except Exception:
                return None
            if real == 0:
                if multiplicity % 2:
                    fixed *= sp.sign(poly.LC())
                continue
            roots = [(root, variable - root) for root in solved if root.is_real]
            if len(roots) != real:
                return None
        count += len(roots) * multiplicity
        moving = moving or any(root.free_symbols for root, _ in roots)
        simple = simple and multiplicity == 1
        if multiplicity % 2:
            kinks.append((factor, roots))
    if moving and (count > 2 or not simple):
        return None
    zeros = []
    for factor, roots in kinks:
        for root, kink in roots:
            # Just right of `r`, `SIGN(f)` is the sign of `f'(r)` and the others are
            # their values.
            right = fixed * sp.diff(factor, variable).subs(variable, root)
            for other, _ in kinks:
                if other != factor:
                    right *= other.subs(variable, root)
            side = attempt(right, lambda r: sp.sign(rationalized(sp.expand(r))))
            if side is None:
                return None
            if side.is_number and side not in (1, -1):
                return None
            slope = sp.Poly(kink, variable).LC()
            zeros.append((root, factor, kink, side * sp.sign(slope)))
    if not zeros:
        return None
    return fixed * sp.Mul(*[sp.sign(factor) for factor, _ in kinks]), zeros


def _by_derivative_divides(head: sp.Basic) -> Candidate | None:
    """An antiderivative by `u = g(x)`, where the integrand is `h(g(x))*g'(x)` and
    contains a power with a symbolic exponent or an unevaluated integral, or None.

    Sympy misses `u = x^n` in `1/(x*SQRT(x^n + a^2))` and `u = TAN(a*x)` in
    `TAN(a*x)^n/COS(a*x)^2`. Candidates for `g` are such powers with a numeric part of
    the exponent removed, and their bases if they are functions. If the integrand over
    `g'` is free of `x` after substitution, `INT(h(u), u)` is integrated separately.

    A parameter split in the result is made continuous; a pole without a split is left,
    since its principal part may be imaginary. Only one level of substitution is done,
    and the result is correct by construction.
    """
    if _substituting.get() or len(head.limits) != 1 or len(head.limits[0]) != 1:
        return None
    variable, integrand = head.limits[0][0], head.function
    powers = [
        power
        for power in integrand.atoms(sp.Pow)
        if power.base.has(variable)
        and not power.exp.has(variable)
        and power.exp.free_symbols
    ]
    candidates = []
    for power in powers:
        base = power.base
        if isinstance(base, sp.Function) and len(base.args) == 1:
            candidates.extend((base, slope) for slope in _derivatives(base, variable))
        _, exponent = sp.Add(*power.exp.as_coeff_add()[1]).as_coeff_Mul()
        core = base**exponent
        candidates.append((core, exponent * core * sp.diff(base, variable) / base))
    candidates.extend(_sine_and_cosine(integrand, variable))
    # An unevaluated antiderivative is its own `u`, with its integrand for `u'`: ODE.MTH's
    # reductions give `INT(F(x)*#e^INT(F(x), x), x)`, which is `#e^INT(F(x), x)`.
    candidates.extend(
        (inner, inner.function)
        for inner in integrand.atoms(sp.Integral)
        if inner.limits == ((variable,),)
    )
    nested = _sine_and_cosine(integrand, variable, nested=True)
    candidates = list(dict.fromkeys(candidates + nested))
    u = sp.Dummy("u", real=True)
    token = _substituting.set(True)
    try:
        for inner, slope in candidates:
            substituted = attempt(
                integrand / slope,
                lambda q: _squares_as_complements(
                    sp.cancel(q).subs(inner, u), inner, u
                ),
            )
            if substituted is None or substituted.has(variable, sp.zoo, sp.nan):
                continue
            if isinstance(inner, (sp.sin, sp.cos)) and substituted.atoms(sp.Function):
                if (inner, slope) not in nested or not all(
                    call.has(u) for call in substituted.atoms(sp.Function)
                ):
                    continue
            done = integral(sp.Integral(substituted, u))
            if done.has(sp.Integral):
                continue
            answer = done.subs(u, inner)
            if answer.has(sp.Piecewise):
                answer = continuous(answer, variable)
            return Candidate(answer, formed=True)
    finally:
        _substituting.reset(token)
    return None


def _sine_and_cosine(
    integrand: sp.Basic, variable: sp.Basic, nested: bool = False
) -> list[tuple]:
    """Candidates for `u` in `_by_derivative_divides` from a sine or cosine of a linear
    argument under a radical, as `u = COS(x)` for `SIN(x)/SQRT(1 - q^2*SIN(x)^2)`, or,
    if `nested`, inside another function, as `u = COS(t)` for
    `SIN(t)^3*COS(2*COS(t))`. Rational functions of the two are left to
    `engine.trigonometric`.
    """
    calls = integrand.atoms(sp.sin, sp.cos)
    if nested:
        inside = [
            outer
            for outer in integrand.atoms(sp.Function)
            if outer.args and any(argument.has(*calls) for argument in outer.args)
        ]
    else:
        inside = [
            power
            for power in integrand.atoms(sp.Pow)
            if power.exp.is_Rational
            and not power.exp.is_integer
            and power.base.has(*calls)
        ]
    if not calls or not inside:
        return []
    candidates = []
    for call in calls:
        (argument,) = call.args
        slope = sp.diff(argument, variable)
        if slope == 0 or slope.has(variable):
            continue
        sine, cosine = sp.sin(argument), sp.cos(argument)
        candidates += [(cosine, -slope * sine), (sine, slope * cosine)]
    return candidates


def _squares_as_complements(
    expression: sp.Basic, inner: sp.Basic, u: sp.Basic
) -> sp.Basic:
    """The expression with even powers of the sine written in terms of `u`, where `u`
    stands for the cosine of the same argument, or vice versa."""
    if not isinstance(inner, (sp.sin, sp.cos)):
        return expression
    other = (sp.cos if isinstance(inner, sp.sin) else sp.sin)(*inner.args)
    return expression.replace(
        lambda e: e.is_Pow and e.base == other and e.exp.is_even,
        lambda e: (1 - u**2) ** (e.exp / 2),
    )


#: Whether `_by_derivative_divides` is already integrating its substituted integral.
_substituting: ContextVar[bool] = ContextVar("_substituting", default=False)


def _as_logarithms(head: sp.Basic) -> Candidate | None:
    """An antiderivative of a quotient in functions with no definition, as a sum of
    constant multiples of the logarithms of its denominator's factors, or None.

    `INT((F'(x)*G(x) - F(x)*G'(x))/(F(x)^2 - G(x)^2), x)` is `LN(F(x) - G(x))/2 -
    LN(F(x) + G(x))/2`: the multiples are found by matching the derivative to the
    integrand term by term, the functions and their derivatives taken as unknowns.
    Sympy's integrators search such integrands for a long time in vain.
    """
    if len(head.limits) != 1 or len(head.limits[0]) != 1:
        return None
    variable, integrand = head.limits[0][0], head.function
    if not integrand.atoms(AppliedUndef):
        return None
    try:
        denominator = sp.fraction(sp.together(integrand))[1]
        _, factors = sp.factor_list(denominator)
    except Exception:
        return None
    parts = [factor for factor, _ in factors if factor.has(variable)]
    if any(m != 1 for factor, m in factors if factor.has(variable)):
        return None
    if not parts:
        return None
    weights = [sp.Dummy(f"c{i}") for i in range(len(parts))]
    value = sp.Add(*(w * sp.log(part) for w, part in zip(weights, parts)))
    mismatch = attempt(
        sp.diff(value, variable) - integrand,
        lambda e: sp.fraction(sp.together(e))[0],
    )
    if mismatch is None:
        return None
    unknowns = {
        call: sp.Dummy("u")
        for call in mismatch.atoms(AppliedUndef, sp.Derivative)
        if call.has(variable)
    }
    written = sp.expand(mismatch.xreplace(unknowns))
    if written.has(*unknowns):
        return None
    try:
        terms = sp.Poly(written, *unknowns.values(), variable).coeffs()
        found = sp.solve(terms, weights, dict=True)
    except Exception:
        return None
    if len(found) != 1 or set(found[0]) != set(weights):
        return None
    return Candidate(value.xreplace(found[0]), trusted=True)


def _by_products_as_sums(head: sp.Basic) -> Candidate | None:
    """An antiderivative of the integrand with products of sines and cosines rewritten as
    sums, or None.

    Sympy leaves `INT(SIN(a*x)*COS(a*x)/x, x)` unevaluated but answers the equivalent
    `INT(SIN(2*a*x)/x, x)`. Rational functions of sines and cosines alone are skipped,
    since sympy's power rules give the table's form there.
    """
    if _summing.get() or len(head.limits) != 1 or len(head.limits[0]) != 1:
        return None
    variable, integrand = head.limits[0][0], head.function
    if _of_sines_and_cosines(integrand, variable):
        return None
    written = waves_as_sums(integrand, variable)
    if written is None or written == integrand:
        return None
    token = _summing.set(True)
    try:
        done = integral(sp.Integral(written, variable))
    finally:
        _summing.reset(token)
    return None if done.has(sp.Integral) else Candidate(done, formed=True)


def _of_sines_and_cosines(integrand: sp.Basic, variable: sp.Basic) -> bool:
    """Whether the integrand is a rational function of sines and cosines, with the
    variable appearing nowhere else."""
    calls = [call for call in integrand.atoms(sp.sin, sp.cos) if call.has(variable)]
    stand_ins = [sp.Dummy() for _ in calls]
    written = integrand.xreplace(dict(zip(calls, stand_ins)))
    return not written.has(variable) and written.is_rational_function(*stand_ins)


#: Whether `_by_products_as_sums` is already integrating the rewritten sums.
_summing: ContextVar[bool] = ContextVar("_summing", default=False)


#: The functions integrated by parts. Their derivatives are algebraic, and so is what
#: is left to integrate.
_PARTED = (sp.asin, sp.acos, sp.atan, sp.acot, sp.log)

#: Special functions with elementary derivatives, integrated by parts against any
#: factor with an antiderivative; see `_by_parts`.
_SPECIAL = (sp.Ci, sp.Si, sp.Chi, sp.Shi, sp.Ei, sp.erf, sp.erfc, sp.erfi)


def _by_parts_over_a_polynomial(head: sp.Basic) -> Candidate | None:
    """An antiderivative by parts, as in `_by_parts`, where `P` is a polynomial and the
    answer has no `#i`, `ABS` or `SIGN`, or None.

    Sympy answers `INT(x*ATAN(x/a), x)` with `ABS` terms where parts gives
    `a^2*ATAN(x/a)/2`. For quotients, and where the remaining integral involves `#i` or
    a sign, sympy does better, so those are left to it. A sign is taken where the
    derivative of the function has one, as `ASIN(2*x/(x^2 + 1))` has `2*SIGN(1 -
    x^2)/(x^2 + 1)`: sympy searches for seconds and finds nothing.
    """
    return _by_parts_with(head, over_a_polynomial=True)


def _by_parts(head: sp.Basic) -> Candidate | None:
    """An antiderivative of `P(x)*f(x) + Q(x)` by parts, where `f` is an inverse
    trigonometric function or a logarithm, `P` and `Q` are rational, and `P` has a
    rational antiderivative `V`, or None.

    The answer is `V*f - INT(V*f') + INT(Q)`, with `f'` algebraic; sympy leaves
    `INT(ASIN(x/a)/x^2, x)` unevaluated. Only one level deep. It runs after sympy, but
    before the retries only if sympy answered, since on `INT(LN(x + SQRT(x^2 + 1))/x^2,
    x)` the retries would search for seconds in vain.

    The logarithm may be of an `ABS`, whose derivative is that of the logarithm of
    its argument: `INT(LN(ABS(x^2 - 1)), x)`. And `f` may be a special function with an
    elementary derivative, such as `CI` or `ERF`, when `P` is anything with an
    antiderivative `V` and `V*f'` has one too: `INT(COS(5*x)*CI(2*x), x)` is
    `SIN(5*x)*CI(2*x)/5 - SI(3*x)/10 - SI(7*x)/10`.
    """
    return _by_parts_with(head, over_a_polynomial=False)


def _by_parts_with(head: sp.Basic, over_a_polynomial: bool) -> Candidate | None:
    """An antiderivative by parts, as in `_by_parts`, requiring `P` to be a polynomial
    if `over_a_polynomial` is set, or None."""
    if _parting.get() or len(head.limits) != 1 or len(head.limits[0]) != 1:
        return None
    variable, integrand = head.limits[0][0], head.function
    kernels = {
        call
        for call in integrand.atoms(*_PARTED, *_SPECIAL)
        if call.has(variable)
    }
    if len(kernels) != 1:
        return None
    (kernel,) = kernels
    special = isinstance(kernel, _SPECIAL)
    if special and over_a_polynomial:
        return None
    marker = sp.Dummy("f")
    written = attempt(integrand, lambda f: sp.expand(f.xreplace({kernel: marker})))
    if written is None or written.has(kernel):
        return None
    factor, rest = sp.diff(written, marker), written.subs(marker, 0)
    if (
        factor == 0
        or factor.has(marker)
        or (not special and factor.is_rational_function(variable) is not True)
        or (not special and rest.is_rational_function(variable) is not True)
        or (over_a_polynomial and factor.is_polynomial(variable) is not True)
    ):
        return None
    inside = kernel.args[0]
    if isinstance(kernel, sp.log) and isinstance(inside, sp.Abs):
        # `LN(ABS(u))` has the derivative `u'/u` wherever it is defined.
        inside = inside.args[0]
        slope = attempt(inside, lambda u: sp.cancel(sp.diff(u, variable) / u))
    else:
        slope = attempt(kernel, lambda f: sp.cancel(sp.together(sp.diff(f, variable))))
    if slope is not None and variable.is_real:
        slope = attempt(slope, lambda s: _with_square_factors_out(s, variable))
    if slope is None:
        return None
    if special:
        if slope.has(*_SPECIAL):
            return None
        token = _parting.set(True)
        try:
            primitive = integral(sp.Integral(factor, variable))
        finally:
            _parting.reset(token)
        if primitive.has(sp.Integral):
            return None
    else:

        def algebraic(slope: sp.Basic) -> bool:
            return not any(
                call.has(variable) and not isinstance(call, sp.Abs)
                for call in slope.atoms(sp.Function)
            )

        if not algebraic(slope) and not over_a_polynomial:
            # The derivative of `ATAN(SIN(x)/(COS(x) + 1))` is 1/2.
            slope = attempt(slope, sp.simplify)
        if slope is None or not algebraic(slope):
            return None
        primitive = rational_antiderivative(factor, variable)
        if primitive is None or primitive.is_rational_function(variable) is not True:
            return None
    token = _parting.set(True)
    try:
        product = primitive * slope
        if not special:
            product = forced(product, sp.cancel)
        left = [sp.Integral(product, variable)]
        if rest != 0:
            left.append(sp.Integral(rest, variable))
        done = [integral(leftover) for leftover in left]
    finally:
        _parting.reset(token)
    if any(value.has(sp.Integral) for value in done):
        return None
    answer = primitive * kernel - done[0] + sum(done[1:], sp.S.Zero)
    signed = any(call.has(variable) for call in slope.atoms(sp.Abs))
    if over_a_polynomial and (
        answer.has(sp.I) or answer.has(sp.Abs, sp.sign) and not signed
    ):
        return None
    return Candidate(answer, trusted=True, tabled=True)


def _with_square_factors_out(expression: sp.Basic, variable: sp.Basic) -> sp.Basic:
    """`expression` with each square root of a polynomial in the real `variable` that
    has a square factor in the variable factored, so that the factor comes out as an
    absolute value.

    The derivative of `ASIN(2*x/(x^2 + 1))` has `SQRT(x^4 - 2*x^2 + 1)` in its
    denominator, which is `ABS(x - 1)*ABS(x + 1)`; so factored, the integral left by
    parts is of a rational function times signs, which the methods integrate.
    """

    def radical(e: sp.Basic) -> bool:
        return (
            e.is_Pow
            and e.exp.is_Rational
            and e.exp.q == 2
            and e.base.is_polynomial(variable)
            and e.base.has(variable)
        )

    def factored(power: sp.Basic) -> sp.Basic:
        written = sp.factor(power.base) ** power.exp
        if any(call.has(variable) for call in written.atoms(sp.Abs)):
            return written
        return power

    return expression.replace(radical, factored)


#: Whether `_by_parts` is already integrating its remaining integrals.
_parting: ContextVar[bool] = ContextVar("_parting", default=False)


#: Inverse trigonometric functions `f` for which `f(b*x)/x` has no elementary
#: antiderivative; see `_an_arc_over_its_variable`.
_ARCS_OVER_THE_VARIABLE = (sp.asin, sp.acos, sp.atan, sp.acot)


# SymPy issue, fixed in 1.15.0rc3, so drop this with 1.15: `integrate(atan(b*x)/x, x)`
# takes about 30 seconds to come back unevaluated (1.3 seconds in 1.15.0rc3).
def _an_arc_over_its_variable(head: sp.Basic) -> bool:
    """Whether the head is an indefinite integral of `c*f(b*x)/x` with `f` an inverse
    trigonometric function, whose antiderivative is non-elementary and on which sympy
    spends twenty seconds.
    """
    if len(head.limits) != 1 or len(head.limits[0]) != 1:
        return False
    variable, integrand = head.limits[0][0], head.function
    arcs = [
        factor
        for factor in sp.Mul.make_args(integrand)
        if isinstance(factor, _ARCS_OVER_THE_VARIABLE) and factor.has(variable)
    ]
    if len(arcs) != 1:
        return False
    (arc,) = arcs
    scale = sp.cancel(arc.args[0] / variable)
    return (
        not scale.has(variable)
        and scale.is_zero is not True
        and not (integrand * variable / arc).has(variable)
    )


def _derivatives(function: sp.Basic, variable: sp.Basic) -> list[sp.Basic]:
    """The derivative of a function of the variable as sympy writes it, plus, for
    tangent, cotangent and their hyperbolic forms, the tables' form over a square:
    `a/COS(a*x)^2` besides `a*(TAN(a*x)^2 + 1)`."""
    (argument,) = function.args
    inner = sp.diff(argument, variable)
    squares = {
        sp.tan: inner / sp.cos(argument) ** 2,
        sp.cot: -inner / sp.sin(argument) ** 2,
        sp.tanh: inner / sp.cosh(argument) ** 2,
        sp.coth: -inner / sp.sinh(argument) ** 2,
    }
    written = [squares[function.func]] if function.func in squares else []
    return [*written, sp.diff(function, variable)]


# SymPy issue, still in 1.15.0rc3: integrate leaves `exp(k*x)*cos(x)` unevaluated for `k =
# (1 - sqrt(13))/2`, though it integrates it for a symbolic `k`, and so gives up, after
# about 3 seconds, on `(2*x**2 - cos(x))*exp(k*x)`.
def _term_by_term(head: sp.Basic) -> Candidate | None:
    """An antiderivative of a product of a transcendental factor and a sum, as the sum
    of the antiderivatives of the distributed terms, or None unless each term is
    integrated.

    `INT(x^2*#e^(k*x), x)` and `INT(COS(x)*#e^(k*x), x)` are each found at once for an
    irrational `k`, while sympy searches `INT((2*x^2 - COS(x))*#e^(k*x), x)` for
    seconds and gives up. Only a factor that is an exponential, a sine or a cosine
    (circular or hyperbolic) or a logarithm counts as transcendental; products of
    algebraic factors are left to the integrators of rational functions and radicals.
    """
    if len(head.limits) != 1 or len(head.limits[0]) != 1:
        return None
    variable, integrand = head.limits[0][0], head.function
    if not isinstance(integrand, sp.Mul):
        return None
    factors = [factor for factor in integrand.args if factor.has(variable)]
    if not any(isinstance(factor, sp.Add) for factor in factors) or not any(
        isinstance(factor.as_base_exp()[0], (sp.exp, sp.log, *_PERIODIC))
        or isinstance(factor, sp.exp)
        for factor in factors
    ):
        return None
    expanded = attempt(integrand, sp.expand_mul)
    if expanded is None or not isinstance(expanded, sp.Add):
        return None
    terms = expanded.args
    total = sp.S.Zero
    for term in terms:
        value = integral(sp.Integral(term, variable))
        if value.has(sp.Integral):
            return None
        total += value
    return Candidate(total, formed=True)


def _by_linearity(head: sp.Basic) -> sp.Basic:
    """An integral sympy left unevaluated, as a sum of integrals where its integrand is a
    sum or a disguised one, each evaluated where it can be.

    Sympy integrates a literal sum term by term, but one non-integrable term sinks a
    quotient like `(x*G(x) + F(x))/G(x)`, which Derive splits. So a quotient with a sum
    numerator becomes one integral per term. A denominator polynomial in one sine or
    cosine is split into partial fractions over it, but only for indefinite integrals.
    Between limits one non-integrable term sinks a literal sum too, so there a sum is
    split as well.

    The split is kept only if some piece is evaluated, so an integral that no method
    answers stays whole.

    The pieces of a convergent definite integral need not converge: `INT((x^t -
    x^s)/LN(x), x, 0, 1)` converges, while its two pieces don't. So only the pieces
    with a finite value are taken out of a definite integral, and the others, infinite
    or left unevaluated and so not known to converge, stay one integral: `INT((x^2 +
    F(x) - F(0))/x, x, 0, 1)` is `1/2` plus the integral of `(F(x) - F(0))/x`, which
    converges for a differentiable `F` though the integrals of `F(x)/x` and of `F(0)/x`
    diverge. The pieces taken out being finite, that integral converges where the whole
    one does. It is integrated again as one, and may split in turn. A single infinite
    piece beside finite ones leaves the integral whole, for the verdicts on its ends
    to answer.
    """
    integrand = head.function
    denominator = sp.S.One
    if isinstance(integrand, sp.Add):
        if not definite(head):
            return head
        terms = list(integrand.args)
    else:
        numerator, denominator = integrand.as_numer_denom()
        if isinstance(numerator, sp.Add):
            terms = [term / denominator for term in numerator.args]
        else:
            terms = _partial_fractions(head, denominator)
            denominator = sp.S.One
    if len(terms) < 2:
        return head
    values = [integral(head.func(term, *head.limits)) for term in terms]
    standing = [value.has(sp.Integral) for value in values]
    if all(standing):
        return head
    if not definite(head):
        return sp.Add(*values)
    left = [
        unevaluated or value.has(sp.oo, -sp.oo, sp.zoo, sp.nan)
        for unevaluated, value in zip(standing, values)
    ]
    if all(left) or (left.count(True) == 1 and not any(standing)):
        return head
    if left.count(True) < 2:
        return sp.Add(*values)
    finite = [value for value, stays in zip(values, left) if not stays]
    rest = [term * denominator for term, stays in zip(terms, left) if stays]
    return sp.Add(*finite, integral(head.func(sp.Add(*rest) / denominator, *head.limits)))


def _partial_fractions(head: sp.Basic, denominator: sp.Basic) -> list[sp.Basic]:
    """The integrand of an antiderivative as partial fractions over the single periodic
    function its denominator is a polynomial in, or [] if there is none."""
    if any(len(limit) != 1 for limit in head.limits):
        return []
    variables = [limit[0] for limit in head.limits]
    generator = in_one_periodic(denominator, variables)
    if generator is None:
        return []
    stand_in = sp.Dummy()
    written = head.function.subs(generator, stand_in)
    split = attempt(written, lambda w: sp.apart(w, stand_in))
    if split is None:
        return []
    return [term.subs(stand_in, generator) for term in sp.Add.make_args(split)]


def _by_a_radical(head: sp.Basic) -> Candidate | None:
    """The integral by substituting a square root of a polynomial that it contains, or
    None.

    `INT(SQRT(x^2 - 1)/x, x)` becomes `u - ATAN(u)` with `u = SQRT(x^2 - 1)`, valid on
    both sides of the interval where the root isn't real, where sympy's own methods
    split. The result must pass `holds`.
    """
    if len(head.limits) != 1 or len(head.limits[0]) != 1:
        return None
    variable, integrand = head.limits[0][0], head.function
    roots = {
        sp.sqrt(power.base)
        for power in integrand.atoms(sp.Pow)
        if power.exp.is_Rational
        and power.exp.q == 2
        and power.base.has(variable)
        and power.base.is_polynomial(variable)
    }
    for root in sorted(roots, key=sp.default_sort_key):
        substitute = sp.Dummy("u", positive=True)
        transformed = attempt(
            sp.Integral(integrand, variable), lambda h: h.transform(root, substitute)
        )
        if transformed is None:
            continue
        if _numerically.get() and _non_elementary(transformed):
            continue
        found = attempt(transformed, lambda h: h.doit(deep=False, **BOUNDED))
        if found is None or found.has(sp.Integral, sp.Piecewise):
            continue
        value = found.subs(substitute, root)
        if holds(value, integrand, variable):
            return Candidate(value, trusted=True)
    return None


# SymPy issue, still in 1.15.0rc3: when Risch proves a part non-elementary,
# `Integral._eval_integral` integrates it again by
# `NonElementaryIntegral(f, x).doit(risch=False)`, dropping the caller's hints, so
# heurisch runs even with `heurisch=False`.
def _non_elementary(head: sp.Basic) -> bool:
    """Whether Risch proves part of an indefinite integral non-elementary.

    Sympy then integrates that part again without the caller's hints, so heuristic
    Risch runs even under `BOUNDED`: on `_by_a_radical`'s substituted form of
    HYPERGEO.MTH's `INT(t^2*(#e^(2*t)*(1 - t)^(-5/2) - 1), t)` for most of a minute.
    """
    (variable,) = head.limits[0]
    try:
        _, nonelementary = risch_integrate(
            head.function, variable, separate_integral=True
        )
    except Exception:
        return False
    return nonelementary != 0


def _by_the_bounded_methods(head: sp.Basic) -> Candidate | None:
    """An integral by sympy's bounded-cost methods, `BOUNDED`, or None.

    An answer still containing an unevaluated integral is offered only if the full
    methods are unaffordable. For a definite integral left unevaluated or depending on
    an unknown sign, the Meijer G route is also tried.
    """
    if (
        _an_arc_over_its_variable(head)
        or _beside_a_composition(head)
        or _by_quadrature(head)
    ):
        return None
    hints = within_reach(head)
    found = _standing(
        head, attempt(head, lambda h: h.doit(deep=False, **BOUNDED, **hints))
    )
    if found == head:
        found = None
    standing = found is None or found.has(sp.Integral)
    if standing and not _unaffordable(head):
        return None
    if definite(head) and (standing or unresolved(head, found)):
        tabled = _by_meijer_g(head)
        if tabled is not None:
            return Candidate(tabled, retries=_RETRIES)
    if found is None or (isinstance(found, sp.Integral) and not definite(head)):
        # An antiderivative left whole, only rewritten, leaves the later methods to try.
        return None
    return Candidate(found, retries=_RETRIES)


def _by_meijer_g(head: sp.Basic) -> sp.Basic | None:
    """A definite integral with at most one parameter of unknown sign, by Meijer G
    functions, or None.

    This answers integrals like `INT(COS(a*x)*#e^(-x^2), x, -inf, inf)` that the
    bounded methods leave, and `INT(t^(p - 1)*#e^(-s*t), t, 0, inf)` for positive `p`
    and `s`, where they take the antiderivative's value at 0 as a product of powers of
    zero. With more parameters of unknown sign the search splits on each and grows too
    much. An answer that still depends on an unknown sign gives None.
    """
    variables = {limit[0] for limit in head.limits}
    unsigned = [
        symbol
        for symbol in head.function.free_symbols - variables
        if not (symbol.is_positive or symbol.is_negative)
    ]
    if len(unsigned) > 1:
        return None
    hints = {"heurisch": False, **within_reach(head)}
    tabled = _standing(head, attempt(head, lambda h: h.doit(deep=False, **hints)))
    if tabled is None or tabled == head:
        return None
    if not tabled.has(sp.Integral) and unresolved(head, tabled):
        return None
    return tabled


def _by_the_full_methods(head: sp.Basic) -> Candidate | None:
    """An integral by all of sympy's methods, including heuristic Risch, or None.

    Heuristic Risch builds an ansatz over all generators, and with parameters its cost
    explodes: an integral from the Kummer function in Derive's utility library takes
    most of a minute and gigabytes of memory before giving up. So for a parametrized
    integrand it runs only if `affordable` says so.
    """
    if (
        _an_arc_over_its_variable(head)
        or _beside_a_composition(head)
        or _unaffordable(head)
        or _elliptic(head)
        or _by_quadrature(head)
        or (_unsearched.get() and _composed(head))
    ):
        return None
    hints = within_reach(head)
    if _numerically.get():
        hints = {**hints, "heurisch": False}
    found = _standing(head, attempt(head, lambda h: h.doit(deep=False, **hints)))
    if found is None or found == head:
        return None
    return Candidate(found, retries=_RETRIES)


# SymPy limitation, still in 1.15.0rc3: `Integral.doit` gives each term its other methods
# leave to the manual rules, whatever its hints, so each `doit` on an integral searches
# them again: for `integrate(log(x + sqrt(x**2 + 1))/x**2, x)` three seconds each time,
# in vain. A definite integral between limits of one sign it searches over a dummy it
# makes for that call, still in 1.15.0rc3.
def _by_the_manual_rules_once(integrand: sp.Basic, variable: sp.Symbol) -> sp.Basic:
    """Sympy's `manualintegrate`, which stands in for it: an integrand it has integrated
    over the same variable during this command is answered from memory.

    The bounded methods, the full methods, the retries and the search for a shorter
    form each have sympy integrate the head, and sympy runs its manual rules each
    time. What the rules give depends only on the integrand and the variable, with its
    assumptions, once `_SEARCHING` is empty, so they run once for each.

    The variable sympy makes for a definite integral is a new dummy at each call, and
    so is the plain one `within_reach` asks over. Which dummy it is can't matter to an
    answer: a dummy differs from another of its name and assumptions only by its
    index, which counts the dummies the process has made, from a number drawn at
    random as it starts. So the first dummy of each name and assumptions that a
    command integrates over stands in for the later ones, whose integrands are
    searched, and remembered, as written over it. A dummy sympy names by its count is
    of one name with the others it names so.
    """
    stand_in = _stand_in(integrand, variable)
    if stand_in is not variable:
        over_it = integrand.xreplace({variable: stand_in})
        return _by_the_manual_rules_once(over_it, stand_in).xreplace({stand_in: variable})
    key = (integrand, variable)
    if key in _MANUAL:
        return _MANUAL[key]
    for record in _SEARCHING:
        record.clear()
    found = _sympy_manualintegrate(integrand, variable)
    if len(_MANUAL) >= _MANUAL_KEPT:
        _MANUAL.clear()
    _MANUAL[key] = found
    return found


def _stand_in(integrand: sp.Basic, variable: sp.Symbol) -> sp.Symbol:
    """The dummy the manual rules integrate over in place of the dummy `variable` (see
    `_by_the_manual_rules_once`), or `variable` itself if it is no dummy, or is the
    stand-in, or the integrand has the stand-in already, as a variable of its own."""
    if not isinstance(variable, sp.Dummy):
        return variable
    name = "" if _COUNTED.fullmatch(variable.name) else variable.name
    kind = (name, frozenset(variable.assumptions0.items()))
    stand_in = _STAND_INS.setdefault(kind, variable)
    if stand_in in integrand.atoms(sp.Dummy):
        return variable
    return stand_in


#: The name sympy gives a dummy made without one: its count among the dummies made.
_COUNTED = re.compile(r"Dummy_\d+")

#: What the manual rules gave for each integrand and variable during this command.
_MANUAL: dict[tuple[sp.Basic, sp.Symbol], sp.Basic] = {}
forgotten(_MANUAL.clear)

#: The dummy that stands in for each dummy variable of its name and assumptions during
#: this command (see `_stand_in`).
_STAND_INS: dict[tuple[str, frozenset], sp.Dummy] = {}
forgotten(_STAND_INS.clear)

#: The most results `_MANUAL` keeps.
_MANUAL_KEPT = 1000

# SymPy issue in 1.14, gone in 1.15.0rc3, whose manual rules keep no such records: a
# search that raises, or is interrupted, leaves them as they were, and the next search
# takes what they hold for its own, giving up on an integrand it finds there.
#: Sympy's records of the search its manual rules are making: the integrands being
#: integrated, which it gives up on when it meets them again, and how often each was
#: taken apart by parts. It empties them as a search ends; they are emptied before each,
#: so that what a search gives doesn't depend on how the one before it ended. Read here,
#: so that a sympy without them fails as the engine is loaded.
_SEARCHING = (sympy_manual._integral_cache, sympy_manual._parts_u_cache)

_sympy_manualintegrate = sympy_manual.manualintegrate
sympy_manual.manualintegrate = _by_the_manual_rules_once


# SymPy limitation, still in 1.15.0rc3: `integrate(1/(sin(1/y) + y**3), y)` searches for
# more than a minute under some string hash seeds (`PYTHONHASHSEED=0`), and gives up
# within a second under others.
def _beside_a_composition(head: sp.Basic) -> bool:
    """Whether the integrand's denominator holds a sum in which a transcendental call of
    a non-polynomial argument stands beside a term that varies without it, as in
    `1/(SIN(1/y) + y^3)`, while the numerator holds no such call.

    Such an integral has no elementary antiderivative, since the derivative of the
    denominator, which a logarithm or a power of it would need, brings in the
    derivative of the call; sympy's methods search for most of a minute before giving
    up. With such a call in the numerator, `(3*y^2 - COS(1/y)/y^2)/(SIN(1/y) + y^3)`
    is `LN(SIN(1/y) + y^3)`, and the methods run. Only indefinite integrals of one
    variable are considered.
    """
    if len(head.limits) != 1 or len(head.limits[0]) != 1:
        return False
    variable = head.limits[0][0]
    try:
        numerator, denominator = head.function.as_numer_denom()
    except Exception:
        return False

    def composed(term: sp.Basic) -> bool:
        return any(
            call.args[0].has(variable)
            and call.args[0].is_polynomial(variable) is False
            for call in term.atoms(TrigonometricFunction, HyperbolicFunction, sp.exp)
        )

    if composed(numerator):
        return False
    for factor in sp.Mul.make_args(denominator):
        base = factor.as_base_exp()[0]
        if not base.is_Add:
            continue
        terms = sp.Add.make_args(base)
        if any(map(composed, terms)) and any(
            term.has(variable) and not composed(term) for term in terms
        ):
            return True
    return False


# SymPy limitation, still in 1.15.0rc3: `integrate(1/((1 - 3*sin(t)**2/10)*sqrt(1 -
# sin(t)**2/2)), (t, 0, 1))` doesn't finish in a minute.
def _elliptic(head: sp.Basic) -> bool:
    """Whether the integrand is a rational function of `w = SIN(u)^2` times an odd power
    of the square root of `a + b*w`, for a linear `u` and with neither `a`, `b` nor `a +
    b` zero, so that the integral is elliptic and has no elementary antiderivative.

    ELLIPTIC.MTH defines its integrals this way, and on `INT(1/((1 - 3*SIN(t)^2/10)*
    SQRT(1 - SIN(t)^2/2)), t, 0, 1)` heuristic Risch searches for minutes.
    """
    variables = [limit[0] for limit in head.limits]
    if len(variables) != 1:
        return False
    (variable,) = variables
    integrand = head.function
    calls = {call for call in integrand.atoms(sp.sin, sp.cos) if call.has(variable)}
    arguments = {call.args[0] for call in calls}
    if len(arguments) != 1:
        return False
    (argument,) = arguments
    polynomial = attempt(argument, lambda a: sp.Poly(a, variable))
    if polynomial is None or polynomial.degree() != 1:
        return False
    w = sp.Dummy("w", positive=True)

    def squared(e: sp.Basic) -> bool:
        return e.is_Pow and e.base in calls and e.exp.is_even

    def in_w(e: sp.Basic) -> sp.Basic:
        square = w if isinstance(e.base, sp.sin) else 1 - w
        return square ** (e.exp / 2)

    written = attempt(integrand, lambda f: f.replace(squared, in_w))
    if written is None or written.has(variable):
        return False
    radicands = {
        power.base
        for power in written.atoms(sp.Pow)
        if power.base.has(w) and power.exp.is_Rational and power.exp.q == 2
    }
    if len(radicands) != 1:
        return False
    (radicand,) = radicands
    linear = attempt(radicand, lambda r: sp.Poly(r, w))
    if linear is None or linear.degree() != 1:
        return False
    b, a = linear.all_coeffs()
    if a == 0 or sp.expand(a + b) == 0:
        return False
    rooted = sp.Dummy("r", positive=True)
    rest = written.replace(
        lambda e: e.is_Pow and e.base == radicand and e.exp.is_Rational,
        lambda e: rooted ** (2 * e.exp),
    )
    exponents = {
        power.exp
        for power in rest.atoms(sp.Pow)
        if power.base == rooted and power.exp.is_Integer
    }
    return bool(exponents) and all(e.is_odd for e in exponents) and (
        rest.is_rational_function(w, rooted) is True
    )


def _unaffordable(head: sp.Basic) -> bool:
    """Whether the integrand has too many parameters for the full methods to afford."""
    return parametrised(head) and not affordable(head)


# SymPy behavior, as documented: `meijerg=True` uses that method alone, which answers
# `integrate(exp(x)*cos(x), x)` correctly, but with besseli and besselj of `exp_polar`
# arguments.
#: Hints for the bounded-cost methods: sympy's tables, the trigonometric rules, Risch,
#: and the manual rules. Excludes `meijerg`, which on its own answers
#: `INT(#e^x*COS(x), x)` with a page of Bessel functions, and `heurisch`, whose cost
#: is the problem described below.
BOUNDED = {"meijerg": False, "heurisch": False}


# SymPy limitation, still in 1.15.0rc3: heurisch is slow on three bases with symbolic
# exponents: `integrate(x**(a - 1)*(1 - x)**(c - a - 1)*(1 - x*z)**(-b), x)` gives up
# after about 25 seconds.
#: The maximum number of bases with symbolic exponents before the ansatz is too big.
#: With two, `INT(x^(a-1)*(1-x)^(b-1), x)`, sympy answers in under a second; with a
#: third, `INT(x^(a-1)*(1-x)^(c-a-1)*(1-x*z)^(-b), x)`, it gives up after about 25
#: seconds. Measured over every parametrized integral in Derive's utility library:
#: under this rule each either answers within a second or is refused, and no refusal
#: loses an answer.
_ANSATZ = 2


def affordable(head: sp.Basic) -> bool:
    """Whether the heuristic method can be run on a parametrized integrand.

    It is cheap for products of powers of polynomials, where each base is one
    generator. Compositions like `#e^(z*COS(t))` don't finish, nor do three powers with
    symbolic exponents, so their count is bounded by `_ANSATZ`. A symbolic exponent is
    allowed only on a base with at most two terms; on a full quadratic the search takes
    minutes and fails.

    For indefinite integrals, an exponential, sine or cosine of a linear argument, a
    logarithm of a power of the variable, or a polynomial in one sine or cosine counts
    as one more generator against the same bound; a logarithm is allowed only alongside
    powers. For definite integrals these are excluded, since the cases sympy splits off
    would each have to be computed.
    """
    variables = [limit[0] for limit in head.limits]
    indefinite = all(len(limit) == 1 for limit in head.limits)
    symbolic = logarithms = 0
    for factor in sp.Mul.make_args(head.function):
        base, exponent = factor.as_base_exp()
        if indefinite and (
            _linear_generator(factor, variables)
            or (_linear_generator(base, variables) and exponent.is_Integer)
            or (in_one_periodic(base, variables) is not None and exponent.is_Integer)
        ):
            symbolic += 1
            logarithms += isinstance(base, sp.log)
            continue
        if exponent.has(*variables) or base.is_polynomial(*variables) is not True:
            return False
        if exponent.free_symbols:
            if len(sp.Poly(base, *variables).terms()) > 2:
                return False
            symbolic += 1
    transcendental = [
        factor
        for factor in sp.Mul.make_args(head.function)
        if factor.has(sp.exp, *_PERIODIC)
    ]
    if logarithms and transcendental:
        return False
    return symbolic <= _ANSATZ


#: Functions of a linear argument that the heuristic method can afford as generators.
_PERIODIC = (sp.sin, sp.cos, sp.sinh, sp.cosh)


def _linear_generator(factor: sp.Basic, variables: list) -> bool:
    """Whether the factor is an exponential, sine or cosine of an argument linear in the
    variable, or a logarithm of a power of the variable."""
    if isinstance(factor, sp.log):
        argument = factor.args[0]
        _, rest = argument.as_independent(*variables, as_Add=False)
        return len(variables) == 1 and rest.as_base_exp()[0] == variables[0]
    if not isinstance(factor, (sp.exp, *_PERIODIC)):
        return False
    argument = factor.args[0]
    try:
        return sp.Poly(argument, *variables).total_degree() == 1
    except sp.PolynomialError:
        return False


def in_one_periodic(base: sp.Basic, variables: list) -> sp.Basic | None:
    """The single sine or cosine (circular or hyperbolic) of a linear argument that `base`
    is a polynomial in, with the variable appearing nowhere else, or None.
    """
    generators = {
        atom for atom in base.atoms(*_PERIODIC) if _linear_generator(atom, variables)
    }
    if len(generators) != 1:
        return None
    (generator,) = generators
    stand_in = sp.Dummy()
    written = base.subs(generator, stand_in)
    if written.has(*variables) or written.is_polynomial(stand_in) is not True:
        return None
    return generator


# SymPy issue, still in 1.15.0rc3: `integrate(log(1 + x)/(x**2 + 1), (x, 1, 2))` doesn't
# finish in a minute: manualintegrate gives up on the integrand at once over a plain `x`
# but not over a positive one, which definite integration between nonnegative limits makes
# of it.
@lru_cache(maxsize=256)
def within_reach(head: sp.Basic) -> dict[str, bool]:
    """Sympy hints for a definite integral: Risch and the manual rules disabled if they
    can't find an antiderivative, otherwise no hints.

    Over a positive variable the manual rules can search for minutes (`INT(LN(1 +
    x)/(x^2 + 1), x, 1, 2)`), while over an unassumed variable they give up at once, so
    that is checked first. Risch is disabled too, since sympy passes its non-elementary
    part to the manual rules. Rational functions are skipped, as Risch would use the
    slow `ratint`.
    """
    if not definite(head):
        return {}
    if head.function.is_rational_function(head.limits[0][0]) is True:
        return {}
    plain = sp.Dummy("x")
    integrand = head.function.subs(head.limits[0][0], plain)
    try:
        elementary, nonelementary = risch_integrate(
            integrand, plain, separate_integral=True
        )
    except Exception:
        return {}
    if elementary != 0 or nonelementary == 0:
        return {}
    manual = attempt(integrand, lambda f: _by_the_manual_rules_once(f, plain))
    if manual is None or manual.has(sp.Integral):
        return {"risch": False, "manual": False}
    return {}


# SymPy issue, still in 1.15.0rc3: where `integrate` finds no antiderivative of some terms
# of an integrand, it takes the integral of each such term between the limits, though
# the integrals of two terms can diverge where that of their sum converges:
# `integrate((exp(exp(x)) - exp(exp(2*x)))/x + cos(x), (x, 0, 1))` is `sin(1)` less the
# integrals of `-exp(exp(x))/x` and of `exp(exp(2*x))/x`, both infinite.
def _standing(head: sp.Basic, value: sp.Basic | None) -> sp.Basic | None:
    """`value`, or the head itself if `value` is the same integral in another guise.

    Sympy returns a proved non-elementary integral as a `NonElementaryIntegral`, or an
    integral over a merely factored integrand, with a root of a product possibly split
    into roots of the factors: `(1 - a^2)^(1/6)` as `(1 - a)^(1/6)*(a + 1)^(1/6)`.
    Neither compares equal to the head, so it would be mistaken for an answer, and
    integrated again. The roots are joined to compare, which at worst takes a different
    integral for the head, and leaves it unevaluated.

    Between limits, the integrals sympy left of single terms are joined into one (see
    `_joined`).
    """
    if not isinstance(value, sp.Integral):
        return _joined(head, value) if value is not None and definite(head) else value
    if value.args == head.args or isinstance(value, NonElementaryIntegral):
        return head
    if value.limits == head.limits:
        if value.function == forced(head.function, sp.factor):
            return head
        joined = [
            forced(function, lambda f: sp.factor(sp.powsimp(f, force=True)))
            for function in (value.function, head.function)
        ]
        if joined[0] == joined[1]:
            return head
    return value


def _joined(head: sp.Basic, value: sp.Basic) -> sp.Basic:
    """Sympy's answer to a definite integral, with the integrals between the head's
    limits that it holds joined into one integral of the sum of their integrands.

    Sympy integrates a sum term by term, and takes a term it found no antiderivative of
    as its own integral between the limits. Such integrals needn't converge where the
    head does: the head's integrand may be finite where two of its terms cancel each
    other's poles. Their sum is what remains of the head once the evaluated terms, which
    are finite where the answer is, are taken from it, so as one integral it converges
    where the head does.

    Where nothing else is in the answer, that one integral is the head: sympy also
    takes a sign or a number out of an integral it didn't evaluate, and multiplies out
    what it leaves inside, so that `INT((F(x) - F(0))/x, x, 0, 1)` comes back as minus
    the integral of `F(0)/x - F(x)/x`. The head then stands as written, with the
    factors free of the variable that its integrand shows outside it. A factor that
    sympy took out of a sum stays where sympy put it.
    """
    variable = head.limits[0][0]
    outside, inside, evaluated = [], [], []
    for term in sp.Add.make_args(value):
        constant, integral_ = term.as_independent(sp.Integral, as_Add=False)
        if (
            isinstance(integral_, sp.Integral)
            and integral_.limits == head.limits
            and variable not in constant.free_symbols
        ):
            outside.append(constant)
            inside.append(integral_.function)
        else:
            evaluated.append(term)
    if not inside or (evaluated and len(inside) == 1):
        return value
    rest = sp.Add(*(c * function for c, function in zip(outside, inside)))
    if evaluated:
        return sp.Add(*evaluated, head.func(rest, *head.limits))
    if attempt(rest - head.function, lambda d: sp.expand(sp.powsimp(d))) != 0:
        return value if len(inside) == 1 else head.func(rest, *head.limits)
    if len(inside) > 1:
        return head
    constant, dependent = head.function.as_independent(variable, as_Add=False)
    if not (outside[0] / constant).is_Number:
        return value
    return head if constant is sp.S.One else constant * head.func(dependent, *head.limits)


def _over_a_positive_variable(head: sp.Basic) -> Candidate | None:
    """An antiderivative by `by_a_positive_substitution`, or None. An `_elliptic`
    integrand is skipped, since sympy's search for it doesn't end, and so is one
    `_by_quadrature`, since for an even integrand that runs sympy's general methods."""
    if len(head.limits) != 1 or len(head.limits[0]) != 1 or _elliptic(head):
        return None
    if _by_quadrature(head):
        return None
    value = by_a_positive_substitution(head.function, head.limits[0][0])
    return None if value is None else Candidate(value, trusted=True, tabled=True)


# SymPy issue, still in 1.15.0rc3: `integrate(1/(x*sqrt(x**2 + a**2)), x)` is
# `-asinh(a/x)/a`, or for real `x` and `a`, `-Abs(x)*asinh(Abs(a)/Abs(x))/(x*Abs(a))`:
# both are odd in `x`, like the integrand, where an antiderivative is even, so they are
# wrong for `x < 0`. The same Meijer G route as
# https://github.com/sympy/sympy/issues/30236.
def by_a_positive_substitution(
    integrand: sp.Basic, variable: sp.Basic
) -> sp.Basic | None:
    """The integral over a new variable that is positive wherever the integrand is real,
    or None.

    Sympy pulls a real variable out of a square root as if it were positive, so
    `INT(1/(x*SQRT(x^2 + a^2)), x)` comes back valid only for positive `x`. A variable
    positive by construction avoids this:

    - if every root is of one linear `a*x + b`, the root `t = (a*x + b)^(1/q)` itself;
    - if the integrand is odd, `u = x^2`, then a root of a linear function of `u` as
      above;
    - if it is even, `x` assumed positive, keeping the result if proved odd, so it
      holds for negative `x` too.

    If the result is split over parameters, the last case is used alone if it is
    proved.
    """
    value = _positive_antiderivative(integrand, variable)
    if value is None or value.has(sp.Integral):
        return None
    folded = attempt(value, sp.piecewise_fold)
    if isinstance(folded, sp.Piecewise) and folded.args[-1].cond is sp.true:
        if holds(folded.args[-1].expr, integrand, variable):
            return folded.args[-1].expr
    return value


def _positive_antiderivative(
    integrand: sp.Basic, variable: sp.Basic
) -> sp.Basic | None:
    """An unchecked antiderivative by the substitutions in `by_a_positive_substitution`,
    or None if none applies."""
    radicands = {
        power.base
        for power in integrand.atoms(sp.Pow)
        if power.base.has(variable)
        and power.exp.is_Rational
        and not power.exp.is_Integer
    }
    if not radicands:
        return None
    substitute = sp.Dummy("u", positive=True)
    if len(radicands) == 1:
        (radicand,) = radicands
        polynomial = attempt(radicand, lambda r: sp.Poly(r, variable))
        if polynomial is not None and polynomial.degree() == 1:
            return _by_a_linear_root(integrand, variable, radicand, polynomial)
    mirrored = integrand.subs(variable, -variable)
    if attempt(mirrored + integrand, sp.cancel) == 0:
        halved = (integrand / variable).subs(variable, sp.sqrt(substitute)) / 2
        halved = forced(halved, sp.powsimp)
        if halved.has(variable):
            return None
        found = _positive_antiderivative(halved, substitute)
        return None if found is None else found.subs(substitute, variable**2)
    if attempt(mirrored - integrand, sp.cancel) == 0:
        positive = sp.Integral(integrand.subs(variable, substitute), substitute)
        if _unaffordable(positive):
            return None
        found = attempt(positive, lambda h: h.doit(deep=False))
        # An integral left standing is no answer, whatever its parity.
        if found is None or found.has(sp.Integral) or not _odd(found, substitute):
            return None
        if not differentiates_back(found, positive.function, substitute):
            return None
        return found.subs(substitute, variable)
    return None


def _odd(expression: sp.Basic, variable: sp.Basic) -> bool:
    """Whether `f(x) + f(-x)` simplifies to something free of the variable."""
    balance = attempt(
        expression, lambda e: sp.simplify(e + e.subs(variable, -variable))
    )
    return balance is not None and not balance.has(variable)


def _by_a_linear_root(
    integrand: sp.Basic, variable: sp.Basic, radicand: sp.Basic, polynomial: sp.Poly
) -> sp.Basic | None:
    """The integral over `t = radicand^(1/q)`, where the radicand is linear in the
    variable and `q` is the common denominator of its exponents, or None."""
    order = sp.ilcm(
        1,
        *(
            power.exp.q
            for power in integrand.atoms(sp.Pow)
            if power.base == radicand and power.exp.is_Rational
        ),
    )
    root = sp.Dummy("t", positive=True)
    slope, offset = polynomial.all_coeffs()
    # radicand^(k/order) is root^k for the principal root, for any radicand.
    rooted = attempt(
        integrand,
        lambda f: f.replace(
            lambda e: e.is_Pow and e.base == radicand and e.exp.is_Rational,
            lambda e: root ** (e.exp * order),
        ),
    )
    transformed = attempt(
        rooted,
        lambda f: f.subs(variable, (root**order - offset) / slope)
        * order
        * root ** (order - 1)
        / slope,
    )
    if transformed is None or transformed.has(variable):
        return None
    found = rational_antiderivative(transformed, root)
    if found is None:
        return None
    return found.subs(root, radicand ** sp.Rational(1, order))


def _by_the_manual_rules(head: sp.Basic) -> Candidate | None:
    """An antiderivative by sympy's manual rules alone, or None. It avoids the algorithm
    the wrong answers come from; one of `_RETRIES`.
    """
    if len(head.limits) != 1 or len(head.limits[0]) != 1:
        return None
    manual = attempt(head, lambda h: h.doit(deep=False, manual=True))
    if manual is None or manual.has(sp.Integral):
        return None
    return Candidate(manual, tabled=True)


# SymPy issue, still in 1.15.0rc3: for real `x`, the Meijer G route's
# `integrate(sin(x)/x**2, x)` is wrong for `x < 0`, while over a symbol without
# assumptions it is right.
def _over_any_variable(head: sp.Basic) -> Candidate | None:
    """The integral redone over a variable with no assumptions, or None.

    For real `x`, sympy's Meijer G route gets `INT(SIN(x)/x^2, x)` wrong for negative
    `x`, but over a plain symbol it is right. One of `_RETRIES`, skipped when the full
    methods are unaffordable.
    """
    if len(head.limits) != 1 or len(head.limits[0]) != 1:
        return None
    if _unaffordable(head):
        return None
    variable, integrand = head.limits[0][0], head.function
    plain = sp.Dummy("x")
    again = attempt(
        sp.Integral(integrand.subs(variable, plain), plain),
        lambda h: h.doit(deep=False),
    )
    if again is None or again.has(sp.Integral):
        return None
    return Candidate(again.subs(plain, variable), tabled=True)


#: Methods tried, in order, after an answer from sympy's general integrators is
#: refused.
_RETRIES: tuple[Method, ...] = (_by_the_manual_rules, _over_any_variable)

#: The integration methods, in the order tried. Each takes the head and returns a
#: `Candidate` or None, and sets its `trusted`, `formed` and `retries` fields.
_METHODS: tuple[Method, ...] = (
    _between_the_ends_by_a_rule,
    _of_a_binomial_power,
    _of_a_power_times_its_derivative,
    _of_a_rational_function,
    _of_a_trigonometric_function,
    _of_a_radical,
    _over_an_exponential,
    _of_a_polynomial_times_a_wave,
    _of_an_exponential_times_a_wave,
    _between_the_ends_of_a_kink,
    _on_each_side_of_a_kink,
    _across_the_zeros_of_a_polynomial,
    _by_derivative_divides,
    _as_logarithms,
    _by_products_as_sums,
    _by_parts_over_a_polynomial,
    _term_by_term,
    _over_a_positive_variable,
    _by_a_radical,
    _by_the_bounded_methods,
    _by_the_full_methods,
    _by_parts,
)

#: The methods for a definite integral of an integrand that breaks again and again: those
#: that prove their antiderivative unbroken between the ends.
_PROVED_METHODS: tuple[Method, ...] = (_between_the_ends_by_a_rule,)
