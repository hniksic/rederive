"""The Laplace transform and its inverse, `LAPLACE(y, t, s)` and `INVERSE_LAPLACE(y, s,
t)`.

Both are computed with sympy's `laplace_transform` and `inverse_laplace_transform`. Those
work from tables of rules, some of which are wrong, and drop the conditions others need,
so no answer of theirs is taken unproved. A transform is proved by the integral that
defines it, an inverse by transforming it back: a function of `t >= 0` is determined by
its transform (Lerch's theorem).

The transform is the function of `s` that the integral defines where it converges, which
is to the right of some real number, so it is computed for a large real `s`. The inverse
is the function of `t >= 0`, and what its formula gives for a negative `t` means nothing.
"""

from __future__ import annotations

from collections.abc import Callable

import sympy as sp
from sympy.core.function import AppliedUndef
from sympy.core.relational import Relational

from rederive.engine import positivity, trigonometry
from rederive.engine.boundary import Amount
from rederive.engine.context import Context
from rederive.engine.factoring import factored_expression
from rederive.engine.integration import proved_zero
from rederive.engine.integration.proof import unbroken
from rederive.engine.intervals import bounded_above, decided
from rederive.engine.printer import is_written
from rederive.engine.reach import expanded_terms, manageable
from rederive.engine.rewriting import attempt
from rederive.engine.transforms import InverseLaplace, Laplace, Transform
from rederive.engine.vocabulary import in_vocabulary

__all__ = ["inverse_transform", "transform"]

#: What evaluates an unevaluated integral, or gives it back.
Integrate = Callable[[sp.Basic], sp.Basic]

_WAVES = (sp.sin, sp.cos, sp.sinh, sp.cosh)
_RATES = 128


def _transformable(function: sp.Basic, *, rates: int = _RATES) -> bool:
    """Bound the table lookup and the independent proof from the integral.

    A shift splits a descending step into two terms. Each wave introduces
    two exponentials, and its nth power can introduce n+1 distinct rates.
    Each rate can require a separate integral.
    """
    if not manageable(function, nodes=160, power=128):
        return False
    terms = 0
    for term in sp.Add.make_args(function):
        size = expanded_terms(term)
        for part in sp.postorder_traversal(term):
            if isinstance(part, (*_WAVES, sp.Heaviside)):
                size *= 2
            elif part.is_Pow and part.exp.is_Integer:
                n = abs(int(part.exp))
                if isinstance(part.base, _WAVES):
                    # Replace the two rates counted for the base. One large
                    # power alone can make combining denominators prohibitive.
                    if n > 64:
                        return False
                    size = size // 2 * (n + 1)
                elif part.base.has(*_WAVES, sp.Heaviside):
                    size *= n
        terms += size
    return terms <= rates


def _by_powers(
    head: Transform, integrate: Integrate, context: Context | None = None
) -> sp.Basic | None:
    """Apply the power formula before a general transform builds a dense polynomial.

    Only plain powers of the variable get the higher degree limit. A shift
    or a wave multiplying one still has to fit the expansion limits.
    """
    function, variable, point = head.args
    if not manageable(function, nodes=160) or expanded_terms(function) > 128:
        return None
    if function.is_Mul and function.has(sp.Add):
        function = sp.expand_mul(function, deep=False)
        if not manageable(function, nodes=160):
            return None
    inverse = isinstance(head, InverseLaplace)
    powers, rest = [], []
    for term in sp.Add.make_args(function):
        constant, varying = term.as_independent(variable, as_Add=False)
        base, power = varying.as_base_exp()
        if inverse:
            if base == variable and power.is_Integer and power < 0:
                n = -power - 1
                powers.append(constant * point**n / sp.factorial(n))
            else:
                rest.append(term)
        elif varying == 1 or base == variable and power.is_Integer and power > 0:
            powers.append(term)
        else:
            rest.append(term)
    if not powers:
        return None
    if inverse:
        total = sp.Add(*powers)
    else:
        # Splitting off a polynomial is valid only where its integral converges.
        if (point.is_number or bounded_above(point, context)) and not _beyond(
            point, sp.S.Zero, context
        ):
            return None if rest else _at_a_bounded_point(head, integrate, context)
        total = sp.Add(*(_power_term(term, variable, point) for term in powers))
    if not rest:
        return total
    left = head.func(sp.Add(*rest), variable, point)
    if inverse:
        image = inverse_transform(left, integrate)
    else:
        image = transform(left, integrate, context)
    return None if image == left else total + image


# -- the transform --------------------------------------------------------------------


def _double_angles(term: sp.Basic) -> sp.Basic:
    """Pair sines and cosines before expanding a product into exponentials."""
    if not term.is_Mul:
        return term
    powers = term.as_powers_dict()
    for sine, n in powers.items():
        if not isinstance(sine, (sp.sin, sp.sinh)) or not n.is_Integer or n <= 0:
            continue
        angle = sine.args[0]
        cosine = sp.cos(angle) if sine.func == sp.sin else sp.cosh(angle)
        m = powers.get(cosine)
        if m is None or not m.is_Integer or m <= 0:
            continue
        pairs = min(n, m)
        term /= (sine * cosine)**pairs
        term *= (sine.func(2 * angle) / 2)**pairs
    return term


def _sine_power(head: Laplace, context: Context | None) -> sp.Basic | None:
    """Transform a power of SIN(a*t) or SINH(a*t) over its paired poles.

    For f_n = SINH(a*t)^n, f_n'' - (n*a)^2*f_n = n*(n-1)*a^2*f_(n-2).
    For sine the minus becomes a plus. Both initial values vanish for n >= 2,
    so each step adds one quadratic factor, ending at 1 or the first power.
    """
    function, variable, point = head.args
    constant, varying = function.as_independent(variable, as_Add=False)
    wave, n = varying.as_base_exp()
    if not isinstance(wave, (sp.sin, sp.sinh)) or not n.is_Integer or n < 2:
        return None
    angle = wave.args[0]
    rate = angle.coeff(variable)
    if angle != rate * variable or rate.has(variable) or not rate.is_real:
        return None
    hyperbolic = wave.func == sp.sinh
    if context is not None:
        growth = n * abs(rate) if hyperbolic else sp.S.Zero
        if not _beyond(point, growth, context):
            if hyperbolic and point.is_real and positivity.nonpositive(point - growth):
                leading = constant * rate**n
                if positivity.positive(leading):
                    return sp.oo
                if positivity.negative(leading):
                    return -sp.oo
            return None
    sign = -1 if hyperbolic else 1
    denominator = sp.prod(point**2 + sign * (k * rate)**2 for k in range(n, 0, -2))
    if n.is_even:
        denominator *= point
    return constant * sp.factorial(n) * rate**n / denominator


def _wave_product(head: Laplace, context: Context | None) -> sp.Basic | None:
    """Count distinct rates when harmonics share terms in their expansions.

    With integer powers of linear waves, collecting the exponentials costs
    only a bounded multiplication of binomials. Keep the usual limit on
    the number of fractions to combine and skip the general table search.
    """
    function, variable, point = head.args
    constant, varying = function.as_independent(variable, as_Add=False)
    if not varying.is_Mul or not _transformable(varying, rates=1024):
        return None
    for factor in varying.args:
        wave, n = factor.as_base_exp()
        if not isinstance(wave, _WAVES) or not n.is_Integer or n <= 0:
            return None
        angle = wave.args[0]
        rate = angle.coeff(variable)
        if rate.has(variable) or angle != rate * variable:
            return None
    written = _in_exponentials(varying, variable)
    if len(sp.Add.make_args(written)) > _RATES:
        return None
    value = _by_rates_alone(Laplace(written, variable, point), context)
    return None if value is None else constant * value


def transform(head: Laplace, integrate: Integrate, context: Context) -> sp.Basic:
    """The transform `head`, or `head` itself if none is found.

    The Laplace transform is defined on the half-plane of `s` where its integral
    converges. Its value there is the answer for an `s` of unknown sign too:
    `LAPLACE(SIN(t), t, s)` is `1/(s^2 + 1)`, which the integral is for `s > 0`, rather
    than the conditional the integral alone gives. At a number, or an `s` declared to
    stay below one, it is the value of the integral, `inf` for `LAPLACE(1, t, -1)`. A
    condition on another variable stays: `LAPLACE(t^n, t, s)` needs `n > -1`.

    Derive 6.10 gives `INT(#e^(-s*t)*SIN(t), t, 0, inf)` for `LAPLACE(SIN(t), t, s)`: its
    utility only writes out the integral. Rederive gives `1/(s^2 + 1)`, the transform as
    it is used, valid where it converges. This departure is the maintainer's decision,
    made after reviewing Derive's answer; don't change it to follow Derive without asking.
    """
    function, variable, point = head.args
    if _unknown(function, variable):
        return head
    bounded = point.is_number or bounded_above(point, context)
    check = context if bounded else None
    if function.is_Pow and function.base == variable and function.exp.is_Integer:
        if 0 < function.exp <= 2048 and not bounded:
            return sp.factorial(function.exp) / point ** (function.exp + 1)
    if not _transformable(function):
        powers = _by_powers(head, integrate, context)
        if powers is not None:
            return powers
        if not manageable(function, nodes=160):
            return head
        # A product of waves can have far fewer rates in its reduced form.
        function = sp.Add(*map(_double_angles, sp.Add.make_args(function)))
        if function.has(sp.sin, sp.cos) and not _transformable(function):
            function = trigonometry.region(function, context)
        head = Laplace(function, variable, point)
        if not _transformable(function):
            value = _power_product(head, check)
            if value is None and function.has(*_WAVES):
                value = _wave_product(head, check)
            return head if value is None else value
    if function.has(sp.sin, sp.sinh):
        value = _sine_power(head, check)
        if value is not None:
            return value
    if bounded:
        return _at_a_bounded_point(head, integrate, context)
    t = sp.Dummy("t", positive=True)
    s = sp.Dummy("s", positive=True)
    given = function.xreplace({variable: t})
    if _faster_than_exponential(given, t):
        return head
    # A descending step cuts the integral off at a finite endpoint. Integrate
    # it whole before expanding the step into two terms that may each diverge.
    value = found = None
    if any(
        isinstance(factor, sp.Heaviside) and _step(factor, t).is_Add
        for factor in sp.Mul.make_args(given)
    ):
        value = _integrated(given, t, s, sp.S.Zero, integrate)
    if value is None:
        found, bound = _by_the_table(given, t, s)
        value = _defined(given, t, s, bound, integrate)
    if value is not None and found is not None:
        # Both hold, and sympy's is usually the shorter.
        if _agrees(found, value):
            value = found
    if value is None:
        return head
    if not function.has(sp.I):
        value = _with_conjugates_joined(value)
    if isinstance(value, sp.Piecewise):
        # The parts of the parameter's line where the integral isn't known.
        cases = [(head if c.has(sp.Integral) else c, test) for c, test in value.args]
        value = sp.Piecewise(*cases)
    return _with_roots_split(value, s).subs(s, point)


def _faster_than_exponential(function: sp.Basic, t: sp.Basic) -> bool:
    """Whether the logarithm of the magnitude of this function outgrows every s*t.

    For exp(P(t)) this takes a real polynomial of degree at least two
    with positive leading coefficient. For t^P(t), LN(t) supplies the
    extra factor even for a linear P.
    """
    constant, varying = function.as_independent(t, as_Add=False)
    if not (constant.is_finite and constant.is_zero is False):
        return False
    base, exponent = varying.as_base_exp()
    if base not in (sp.E, t):
        return False
    # Read the leading term without expanding a power of a sum.
    degree, leading = 0, sp.S.Zero
    for term in sp.Add.make_args(exponent):
        coefficient, power = term.as_independent(t, as_Add=False)
        if not coefficient.is_real:
            return False
        if power == 1:
            continue
        variable, n = power.as_base_exp()
        if variable != t or not n.is_Integer or n <= 0:
            return False
        if n > degree:
            degree, leading = n, coefficient
        elif n == degree:
            leading += coefficient
    return degree >= (2 if base == sp.E else 1) and leading.is_positive is True


def _power_product(head: Laplace, context: Context | None) -> sp.Basic | None:
    """A high power times a few exponential rates, without table lookup."""
    function, variable, _ = head.args
    if not function.is_Mul:
        return None
    n = function.as_powers_dict().get(variable, sp.S.Zero)
    if not n.is_Integer or not 128 < n <= 2048:
        return None
    factor = function / variable**n
    # Each rate contributes a factor of degree n + 1 to the denominator.
    if not _transformable(factor, rates=2049 // (int(n) + 1)):
        return None
    # A shift expands (t + a)^n. Bound its size before taking the step.
    if factor.has(sp.Heaviside) and (n + 1) * expanded_terms(factor) > 256:
        return None
    return _by_rates_alone(head, context)


def _beyond(point: sp.Basic, rate: sp.Basic, context: Context) -> bool:
    """Whether exponential decay at the point dominates the given growth rate."""
    distance = sp.re(point - rate)
    if _sign(distance) == 1:
        return True
    return decided(sp.Gt(distance, 0, evaluate=False), context) is True


def _at_a_bounded_point(
    head: Laplace, integrate: Integrate, context: Context
) -> sp.Basic:
    """The transform `head` at a number, or a point below one: by the formula for terms
    such as `t^k*#e^(l*t)`, which is known to hold beyond every `l`, and otherwise the
    value of the integral. The formula of any other transform is found for a large `s` and
    may go on where its integral diverges, so the integral stands where it has no value.
    At a complex number `head` stands instead, as integrals with complex exponents can run
    for minutes."""
    value = _by_rates_alone(head, context)
    if value is not None:
        return value
    return _as_the_integral(head, integrate) if head.args[2].is_extended_real else head


def _by_rates_alone(head: Laplace, context: Context | None) -> sp.Basic | None:
    """Transform known terms, checking convergence for a bounded point."""
    function, variable, point = head.args
    t = sp.Dummy("t", positive=True)
    s = sp.Dummy("s", positive=True)
    known, rates, rest = _taken_apart(function.xreplace({variable: t}), t, s)

    if rest:
        return None
    if context is not None and not all(_beyond(point, rate, context) for rate in rates):
        return None
    value = sp.Add(*known)
    if not function.has(sp.I):
        value = _with_conjugates_joined(value)
    return value.subs(s, point)


def _as_the_integral(head: Laplace, integrate: Integrate) -> sp.Basic:
    """The value of the integral that defines `head`, or the integral where its value
    isn't found or has no name in the notation."""
    integral = head.integral()
    value = in_vocabulary(integrate(integral))
    return value if is_written(value) else integral


def _with_roots_split(value: sp.Basic, s: sp.Basic) -> sp.Basic:
    """`value` with `(s^2 + 1)^(1/4)/SQRT(s)` for each root such as `(1 + 1/s^2)^(1/4)`:
    the root of the positive `s` here would be one of `ABS(s)` for a real one."""
    return value.replace(
        lambda e: isinstance(e, sp.Pow) and e.exp.is_Integer is False and e.base.has(s),
        lambda e: sp.together(e.base) ** e.exp,
    )


def _with_conjugates_joined(value: sp.Basic) -> sp.Basic:
    """`value` over a real denominator, `(s^2 + 4)^2` for `(s + 2*#i)^2*(s - 2*#i)^2`, if
    that leaves it real."""

    def joined(value: sp.Basic) -> sp.Basic | None:
        together = sp.together(value)
        if not manageable(together):
            return None
        real = sp.cancel(together)
        return None if real.has(sp.I) else sp.factor(real)

    if not value.has(sp.I) or not manageable(value):
        return value
    real = attempt(value, joined)
    return value if real is None else real


def _sign(value: sp.Basic) -> int | None:
    """1 if `value` is proved positive, -1 if it is proved not to be, None where neither
    is proved (see `positivity`)."""
    if positivity.positive(value):
        return 1
    if positivity.nonpositive(value):
        return -1
    return None


def _unknown(function: sp.Basic, variable: sp.Basic) -> bool:
    """Whether `function` calls an unknown function of `variable`. A conditional that
    stands is a call too, but the integral looks into it."""
    return any(
        call.has(variable)
        and not any(kind.__name__ == "Suspended" for kind in type(call).__mro__)
        for call in function.atoms(AppliedUndef, Transform)
    )


# SymPy issue, still in 1.15.0rc3: the transforms of `1/(t + 1)`, `log(2*t + 3)`,
# `t*exp(-t**2)` and `bessely(0, -2*t)` are wrong, as are the inverse ones of `sqrt(s)`,
# `1/(sqrt(s) + 2)**2`, `1/(sqrt(s) + 1)**4`, `gamma(s)` and `s/sqrt(s**2 + 1)`, whose
# impulse is left out.
def _by_the_table(
    function: sp.Basic, t: sp.Basic, s: sp.Basic
) -> tuple[sp.Basic | None, sp.Basic]:
    """Sympy's transform of `function`, unproved, or None, and the real number it says the
    integral converges to the right of, or 0 if it gives none. That may be too low, and is
    only where to start looking for the transform."""
    found = attempt(function, lambda f: sp.Tuple(*sp.laplace_transform(f, t, s)[:2]))
    if found is None:
        return None, sp.S.Zero
    value, bound = found
    if value.has(sp.LaplaceTransform, sp.Integral, sp.nan, sp.zoo, sp.oo):
        return None, sp.S.Zero
    if bound.has(s, t) or not bound.is_finite or not bound.is_extended_real:
        bound = sp.S.Zero
    return value, bound


def _defined(
    function: sp.Basic, t: sp.Basic, s: sp.Basic, bound: sp.Basic, integrate: Integrate
) -> sp.Basic | None:
    """The transform of `function` at a large `s` from the definition, or None."""
    value = _image(function, t, s, bound, integrate)
    if value is None:
        value = _by_the_derivative(function, t, s, bound, integrate)
    return value


def _agrees(found: sp.Basic, value: sp.Basic) -> bool:
    """Whether `found` is proved equal to the `value` of the integral, in each case of one
    that tells the signs of a parameter apart."""
    if not isinstance(value, sp.Piecewise):
        return _equal(found, value)
    left = {1, -1, 0}
    variable = None
    for case, test in value.args:
        if test is sp.true:
            signs = left
        else:
            above = isinstance(test, sp.StrictGreaterThan)
            if not (above or isinstance(test, sp.StrictLessThan)) or test.rhs != 0:
                return False
            if type(test.lhs) is not sp.Symbol or variable not in (None, test.lhs):
                return False
            variable, signs = test.lhs, {1 if above else -1}
        for sign in signs & left:
            at = {variable: sign * sp.Dummy("a", positive=True)}
            if not _equal(found.subs(at), case.subs(at)):
                return False
        left -= signs
    return variable is not None and not left


def _image(
    function: sp.Basic,
    t: sp.Basic,
    s: sp.Basic,
    bound: sp.Basic,
    integrate: Integrate,
) -> sp.Basic | None:
    """The transform of `function` at a large `s` from the definition, or None: that of
    each term as `_taken_apart` finds it, and the integral of the rest, `STEP(t - a)*g(t)`
    giving `#e^(-a*s)` times the transform of `g(t + a)`. The terms may diverge apart, as
    in `(1 - COS(t))/t`, or `STEP(1 - t)/(t - 2)^2` written as `1/(t - 2)^2 - STEP(t -
    1)/(t - 2)^2`, and then `function` is integrated whole."""
    total, _, rest = _taken_apart(function, t, s)
    if not total and list(rest) == [0]:
        return _remainder(function, rest[sp.S.Zero], t, s, bound, integrate)
    for shift, terms in rest.items():
        value = _remainder(sp.Add(*terms), terms, t, s, bound, integrate)
        if value is None or value.has(sp.oo, sp.Piecewise):
            return _integrated(function, t, s, bound, integrate)
        total.append(sp.exp(-shift * s) * value)
    return sp.Add(*total)


def _taken_apart(
    function: sp.Basic, t: sp.Basic, s: sp.Basic
) -> tuple[list[sp.Basic], list[sp.Basic], dict[sp.Basic, list[sp.Basic]]]:
    """The terms of `function`, those integrated by a formula and the rest.

    The terms that are powers of `t` times exponentials, as polynomials, sines and
    hyperbolic functions and their products are made of, have the transform
    `INT(t^k*#e^(l*t - s*t), t, 0, inf) = k!/(s - l)^(k + 1)`, where the real part of `s`
    is above that of `l`. These transforms come first, then each `l`, then the other
    terms: for a `STEP(t - a)*g(t)` with a positive `a`, `g(t + a)` under `a`, and any
    other under 0."""
    total: list[sp.Basic] = []
    rates: list[sp.Basic] = []
    rest: dict[sp.Basic, list[sp.Basic]] = {}
    for term in sp.Add.make_args(_multiplied_out(function, t)):
        shift, term = _shift(term, t)
        parts = []
        for part in sp.Add.make_args(_in_exponentials(term, t)):
            rate, factor = _rate(part, t)
            parts.append((rate, _power_term(factor, t, s - rate)))
        if any(transformed is None for _, transformed in parts):
            rest.setdefault(shift, []).append(term)
            continue
        for rate, transformed in parts:
            total.append(sp.exp(-shift * s) * transformed)
            rates.append(rate)
    return total, rates, rest


def _remainder(
    function: sp.Basic,
    terms: list[sp.Basic],
    t: sp.Basic,
    s: sp.Basic,
    bound: sp.Basic,
    integrate: Integrate,
) -> sp.Basic | None:
    """The transform of `function`, the sum of `terms`, by the integral, or None."""
    value = _by_rates(terms, t, s, bound, integrate)
    if value is None:
        written = list(sp.Add.make_args(_in_exponentials(function, t)))
        if set(written) != set(terms):
            value = _by_rates(written, t, s, bound, integrate)
    if value is None:
        value = _integrated(function, t, s, bound, integrate)
    if value is None:
        value = _multiple(function, t, s, bound, integrate)
    return value


def _by_rates(
    terms: list[sp.Basic],
    t: sp.Basic,
    s: sp.Basic,
    bound: sp.Basic,
    integrate: Integrate,
) -> sp.Basic | None:
    """The transform of the sum of `terms`, those with the same exponential `#e^(l*t)`
    integrated together without it, at `s - l`. None where this is the whole integral, or
    where one of the integrals isn't found, or diverges."""
    groups: dict[sp.Basic, list[sp.Basic]] = {}
    for term in terms:
        rate, factor = _rate(term, t)
        groups.setdefault(rate, []).append(factor)
    if set(groups) == {sp.S.Zero}:
        return None
    total = []
    for rate, factors in groups.items():
        if not rate.is_extended_real:
            return None
        beyond = bound - rate
        if not (beyond.is_Rational and beyond > 0):
            beyond = sp.S.Zero
        point = sp.Dummy("s", positive=True)
        value = _integrated(sp.Add(*factors), t, point, beyond, integrate)
        if value is None or value.has(sp.Piecewise, sp.oo):
            return None
        total.append(_with_roots_split(value, point).subs(point, s - rate))
    return sp.Add(*total)


def _multiple(
    function: sp.Basic, t: sp.Basic, s: sp.Basic, bound: sp.Basic, integrate: Integrate
) -> sp.Basic | None:
    """The transform of a `function` with a constant factor, such as `n!*t^n`, as that
    multiple of the transform of the rest; None where it has none, or that isn't found.
    Where the transform of the rest has a condition, the integral stands without it."""
    constant, rest = function.as_independent(t, as_Add=False)
    if constant == 1:
        return None
    value = _integrated(rest, t, s, bound, integrate)
    if isinstance(value, sp.Piecewise):
        case, condition = value.args[0]
        integral = sp.Integral(function * sp.exp(-s * t), (t, 0, sp.oo))
        return sp.Piecewise((constant * case, condition), (integral, True))
    return None if value is None or value.is_infinite else constant * value


def _in_exponentials(function: sp.Basic, t: sp.Basic) -> sp.Basic:
    """`function` multiplied out, its sines, hyperbolic functions and powers of constants
    in `t` written as exponentials."""

    def exponential(part: sp.Basic) -> bool:
        if isinstance(part, _WAVES):
            return part.args[0].is_polynomial(t) and part.has(t)
        return (
            isinstance(part, sp.Pow) and part.exp.has(t) and bool(part.base.is_positive)
        )

    def written(part: sp.Basic) -> sp.Basic:
        if isinstance(part, sp.Pow):
            return sp.exp(part.exp * sp.log(part.base))
        return part.rewrite(sp.exp)

    return _multiplied_out(function.replace(exponential, written), t)


def _multiplied_out(function: sp.Basic, t: sp.Basic) -> sp.Basic:
    """`function` multiplied out, its steps at a known place as `STEP(t - a)`."""
    function = function.replace(
        lambda part: isinstance(part, sp.Heaviside), lambda part: _step(part, t)
    )
    # Sympy multiplies `#e^(-t)/(a - b)` out as `1/(a*#e^t - b*#e^t)`.
    held: dict[sp.Basic, sp.Basic] = {}

    def constant(part: sp.Basic) -> bool:
        return isinstance(part, sp.Pow) and not part.has(t) and bool(part.free_symbols)

    function = function.replace(
        constant, lambda power: held.setdefault(power, sp.Dummy()), simultaneous=False
    )
    function = sp.expand(function)
    for power, dummy in reversed(held.items()):
        function = function.xreplace({dummy: power})
    return function


def _step(step: sp.Basic, t: sp.Basic) -> sp.Basic:
    """`STEP(c*t + d)` as `STEP(t - a)`, or 1 less it for a negative `c`, where `a` is
    known to be positive, and as the number it is for every `t > 0` where `a` is not."""
    argument = sp.expand(step.args[0])
    slope = argument.coeff(t)
    start = argument - slope * t
    if slope.has(t) or start.has(t) or not (slope.is_positive or slope.is_negative):
        return step
    place = -start / slope
    side = _sign(place)
    if side is None:
        return step
    moved = sp.S.One if side == -1 else sp.Heaviside(t - place, sp.S.Half)
    return moved if slope.is_positive else 1 - moved


def _shift(term: sp.Basic, t: sp.Basic) -> tuple[sp.Basic, sp.Basic]:
    """`a` and `g(t + a)` for a `term` that is `STEP(t - a)*g(t)`, the last of its steps
    the only one that counts; 0 and the `term` where it has no such steps."""
    steps, others = [], []
    for factor in sp.Mul.make_args(term):
        base, power = factor.as_base_exp()
        step = isinstance(base, sp.Heaviside) and power.is_positive
        if step and _sign(t - base.args[0]) == 1 and not (t - base.args[0]).has(t):
            steps.append(t - base.args[0])
        else:
            others.append(factor)
    if not steps:
        return sp.S.Zero, term
    last = steps[0]
    for place in steps[1:]:
        side = _sign(place - last) if place != last else -1
        if side is None:
            return sp.S.Zero, term
        last = place if side == 1 else last
    return last, sp.Mul(*others).subs(t, t + last)


def _rate(term: sp.Basic, t: sp.Basic) -> tuple[sp.Basic, sp.Basic]:
    """`l` and `g(t)` for a `term` that is `#e^(l*t)*g(t)`, with `l` as large as its
    exponentials of linear functions of `t` make it."""
    rate, others = sp.S.Zero, []
    for factor in sp.Mul.make_args(term):
        if isinstance(factor, sp.exp):
            exponent = sp.expand(factor.args[0])
            slope = exponent.coeff(t)
            start = sp.expand(exponent - slope * t)
            if not slope.has(t) and not start.has(t):
                rate += sp.cancel(slope)
                others.append(sp.exp(start))
                continue
        others.append(factor)
    return rate, sp.Mul(*others)


def _power_term(term: sp.Basic, t: sp.Basic, s: sp.Basic) -> sp.Basic | None:
    """The transform of a constant times `t^k`, with `k` a nonnegative integer; None for
    any other `term`."""
    constant, varying = term.as_independent(t, as_Add=False)
    base, power = varying.as_base_exp()
    if varying == 1:
        power = sp.S.Zero
    elif base != t or not power.is_Integer or power < 0:
        return None
    return constant * sp.factorial(power) / s ** (power + 1)


def _integrated(
    function: sp.Basic, t: sp.Basic, s: sp.Basic, bound: sp.Basic, integrate: Integrate
) -> sp.Basic | None:
    """The transform of `function` as the integral gives it, or None.

    The integral is taken for a positive `s`, in which it is written most simply. The
    answers of some, such as of `BESSEL_I(0, t)`, are conditionals in `s` that `s > bound`
    decides, or only `s > bound + 1`. The transform is analytic above `bound`, so a
    formula found for `s > bound + 1` holds for `s > bound` if it is analytic there too.
    Where that fails, the integral is taken with `s = bound + p` for a positive `p`, for
    which it converges.
    """
    beyond = sp.Dummy("p", positive=True)
    if bound.is_Rational and bound >= 0:
        value = _integral_at(function, t, s, integrate)
        if value is not None:
            found = _settled(value.subs(s, bound + beyond), beyond)
            if found is not None:
                return found.subs(beyond, s - bound)
            found = _settled(value.subs(s, bound + 1 + beyond), beyond)
            if found is not None and not found.has(sp.Abs, sp.sign, sp.Piecewise, sp.oo):
                point = sp.Dummy("s", real=True)
                found = found.subs(beyond, point - bound - 1)
                if unbroken(found, point, bound, sp.oo):
                    return found.subs(point, s)
        if bound == 0:
            return None
    value = _integral_at(function, t, bound + beyond, integrate)
    found = None if value is None else _settled(value, beyond)
    return None if found is None else found.subs(beyond, s - bound)


def _integral_at(
    function: sp.Basic, t: sp.Basic, s: sp.Basic, integrate: Integrate
) -> sp.Basic | None:
    """The integral of `#e^(-s*t)*function`, or None where it isn't found."""
    inner = sp.Dummy("t", real=True)
    integral = sp.Integral(
        function.xreplace({t: inner}) * sp.exp(-s * inner), (inner, 0, sp.oo)
    )
    value = attempt(integral, integrate)
    if value is None or isinstance(value, sp.Integral):
        return None
    return in_vocabulary(value)


def _settled(value: sp.Basic, beyond: sp.Basic) -> sp.Basic | None:
    """The `value` of an integral as a formula for every positive `beyond`, perhaps by the
    cases of another variable, the integral left standing in some; or None."""
    value = _where_it_converges(_decided(value), beyond)
    if value in (sp.oo, -sp.oo):
        return value
    if not is_written(value):
        # The functions without a name may cancel.
        value = sp.expand(value)
    if value.has(sp.nan, sp.zoo) or not is_written(value):
        return None
    cases = [value]
    if isinstance(value, sp.Piecewise):
        cases = [case for case, _ in value.args]
        if cases[0].has(sp.Integral) or any(test.has(beyond) for _, test in value.args):
            return None
        cases = [case for case in cases if not case.has(sp.Integral)]
    if any(
        case.has(sp.Piecewise, sp.Integral)
        or (case.has(sp.oo, -sp.oo) and not case.is_infinite)
        for case in cases
    ):
        return None
    return value


def _decided(value: sp.Basic) -> sp.Basic:
    """`value` with the tests of its conditionals that hold, or fail, for every value of
    their variables decided: `(p + 1)^2 > 1` holds for a positive `p`."""

    def decision(test: sp.Basic) -> sp.Basic:
        difference = attempt(test, lambda r: sp.factor(r.lhs - r.rhs))
        if difference is None or not difference.is_extended_real:
            return test
        verdict = test.func(difference, 0)
        return verdict if verdict in (sp.true, sp.false) else test

    if not value.has(sp.Piecewise):
        return value
    decided = attempt(
        value,
        lambda v: v.replace(lambda e: isinstance(e, Relational), decision),
    )
    return value if decided is None else decided


def _where_it_converges(value: sp.Basic, variable: sp.Basic) -> sp.Basic:
    """An integral's `value` for a large `variable`, where it is a conditional that tells
    a half-line of it from the rest."""
    if not isinstance(value, sp.Piecewise) or len(value.args) != 2:
        return value
    (transformed, condition), (_, otherwise) = value.args
    if otherwise is not sp.true or not _beyond_a_bound(condition, variable):
        return value
    return transformed


def _beyond_a_bound(condition: sp.Basic, variable: sp.Symbol) -> bool:
    """Whether `condition` says that `variable` exceeds a real bound free of it."""
    if isinstance(condition, (sp.StrictGreaterThan, sp.GreaterThan)):
        above, below = condition.args
    elif isinstance(condition, (sp.StrictLessThan, sp.LessThan)):
        below, above = condition.args
    else:
        return False
    return (
        above == variable
        and not below.has(variable)
        and below.is_extended_real is True
    )


def _by_the_derivative(
    function: sp.Basic, t: sp.Basic, s: sp.Basic, bound: sp.Basic, integrate: Integrate
) -> sp.Basic | None:
    """The transform of `function` by that of its derivative, which is `s` times it less
    `function(0)` for a `function` continuous from 0 on; or None. It is tried where the
    derivative calls fewer functions, as those of a logarithm and an arctangent do."""
    if not unbroken(function, t, sp.S.Zero, sp.oo):
        return None
    start = attempt(function, lambda f: sp.limit(f, t, 0, "+"))
    if start is None or not start.is_finite or start.has(sp.Limit, t):
        return None
    slope = attempt(function, lambda f: sp.diff(f, t))
    if slope is None or _calls(slope) >= _calls(function) or not _transformable(slope):
        return None
    image = _image(slope, t, s, bound, integrate)
    if image is None or image.has(sp.Piecewise, sp.oo):
        return None
    return (image + start) / s


def _calls(function: sp.Basic) -> int:
    """How many different function calls `function` holds."""
    return len(function.atoms(sp.Function))


def _equal(one: sp.Basic, other: sp.Basic) -> bool:
    """Whether the two are proved equal."""
    difference = (one - other).replace(sp.factorial, lambda n: sp.gamma(n + 1))
    if not manageable(difference):
        return False
    numerator = attempt(difference, lambda d: sp.fraction(sp.together(sp.expand(d)))[0])
    if numerator is None or not manageable(numerator):
        return False
    return attempt(numerator, sp.expand) == 0 or proved_zero(difference)


# -- the inverse ----------------------------------------------------------------------


def inverse_transform(head: InverseLaplace, integrate: Integrate) -> sp.Basic:
    """The inverse transform `head`, or `head` itself where none is found or none exists:
    that of 1, or of any function of `s` that doesn't tend to 0 as `s` grows, would be an
    impulse, which is no function.

    A delay, as `#e^(-a*s)` with a positive `a`, gives a `STEP(t - a)`, which has its
    usual value at the jump. The `STEP(t)` that sympy multiplies by is left out, as
    Derive's LaplaceTransforms utility leaves it out.
    """
    function, variable, point = head.args
    if _unknown(function, variable):
        return head
    if not _transformable(function):
        powers = _by_powers(head, integrate)
        return head if powers is None else powers
    t = sp.Dummy("t", positive=True)
    s = sp.Dummy("s", positive=True)
    constant, given = function.xreplace({variable: s}).as_independent(s, as_Add=False)
    if constant == 0:
        return constant
    parts = _in_parts(given, s)
    if parts is None or not manageable(parts):
        return head
    found = attempt(parts, lambda f: _by_the_rules(f, s, t))
    if found is None or not _transformable(found) or not is_written(in_vocabulary(found)):
        return head
    for candidate in dict.fromkeys((_without_absolutes(found), found)):
        condition = _transforms_back(candidate, given, t, s, integrate)
        if condition is sp.false:
            continue
        answer = constant * candidate.subs(t, point)
        if condition is sp.true:
            return answer
        return sp.Piecewise((answer, condition), (head, True))
    return head


def _transforms_back(
    candidate: sp.Basic,
    given: sp.Basic,
    t: sp.Basic,
    s: sp.Basic,
    integrate: Integrate,
) -> sp.Basic:
    """Whether `given` is proved the transform of `candidate`: true or false, or the
    condition on a parameter under which it is."""
    _, bound = _by_the_table(candidate, t, s)
    image = _image(in_vocabulary(candidate), t, s, bound, integrate)
    if image is None or image in (sp.oo, -sp.oo):
        return sp.false
    if _agrees(given, image):
        return sp.true
    if isinstance(image, sp.Piecewise):
        case, condition = image.args[0]
        if not condition.has(s) and _equal(given, case):
            return condition
    return sp.false


def _by_the_rules(function: sp.Basic, s: sp.Basic, t: sp.Basic) -> sp.Basic | None:
    """Sympy's inverse transform of `function`, unproved, or None."""
    # SymPy issue, still in 1.15.0rc3: `-s` is substituted for `s` and back, which takes
    # `exp(-sqrt(s))` of a positive `s` to `exp(sqrt(s))`.
    plain = sp.Dummy("s", real=True)
    found = sp.inverse_laplace_transform(function.xreplace({s: plain}), plain, t)
    if found.has(sp.InverseLaplaceTransform, sp.DiracDelta, sp.Integral, plain):
        return None
    if found.has(sp.nan, sp.zoo, sp.oo):
        return None
    # Sympy leaves exponents such as `t*(a*b - b^2)/(a - b)`.
    return found.replace(sp.exp, lambda exponent: sp.exp(_cancelled(exponent)))


def _cancelled(exponent: sp.Basic) -> sp.Basic:
    cancelled = attempt(exponent, sp.cancel)
    return exponent if cancelled is None else cancelled


def _without_absolutes(function: sp.Basic) -> sp.Basic:
    """`function` with `x` for each `ABS(x)`: sympy takes the root of `a^2` in the
    transform `1/(s^2 + a^2)`, and the inverse is even in `a`, so it is `SIN(a*t)/a` as
    well as `SIN(ABS(a)*t)/ABS(a)`."""
    return function.replace(sp.Abs, lambda value: value)


#: The largest degree of a factor of a denominator that is split into quadratics.
_SPLIT_DEGREE = 4


# SymPy limitation, still in 1.15.0rc3: the inverse transform takes a rational function
# apart over the rationals only. A part with an irreducible denominator of degree 3 or
# more goes to the integral of the inverse Mellin transform, which answers `1/(s**4 + 1)`
# with a sum of products of gamma functions of irrational numbers.
def _in_parts(function: sp.Basic, s: sp.Basic) -> sp.Basic | None:
    """A rational `function` of `s`, or one times delays `#e^(-a*s)`, as partial fractions
    over linear and quadratic denominators, with square roots and other radicals in them
    where the denominator splits into them, or None where it doesn't. Any other function
    as it is."""
    parts = []
    for term in sp.Add.make_args(sp.expand(function, deep=False)):
        delays = [f for f in sp.Mul.make_args(term) if isinstance(f, sp.exp)]
        rational = sp.Mul(*(f for f in sp.Mul.make_args(term) if f not in delays))
        if not rational.is_rational_function(s):
            return function
        apart = _partial_fractions(rational, s)
        if apart is None:
            return None
        parts.extend(
            part * sp.Mul(*delays) for part in sp.Add.make_args(apart)
        )
    return sp.Add(*parts)


def _partial_fractions(function: sp.Basic, s: sp.Basic) -> sp.Basic | None:
    """The rational `function` in partial fractions over linear and quadratic
    denominators, or None."""
    _, denominator = sp.fraction(sp.cancel(sp.together(function)))
    factors = [factor for factor, _ in sp.factor_list(denominator, s)[1]]
    if all(sp.degree(factor, s) <= 2 for factor in factors):
        return function
    if any(
        sp.degree(factor, s) > _SPLIT_DEGREE or len(factor.free_symbols) > 1
        for factor in factors
    ):
        return None
    split = factored_expression(sp.Mul(*factors), Amount.RADICAL)
    if any(
        sp.degree(power.as_base_exp()[0], s) > 2
        for power in sp.Mul.make_args(split)
    ):
        return None
    surds = [power for power in split.atoms(sp.Pow) if power.is_number]
    return sp.apart(function, s, extension=surds)
