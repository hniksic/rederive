"""Definite integrals by rule.

Each rule recognizes an integrand and an interval, proves the conditions under which its
formula holds, and gives the value; otherwise it gives None and the integral goes on to
the general methods. `by_a_definite_rule` tries them in turn.
"""

from __future__ import annotations

import sympy as sp

# Import the module rather than its names, since `indefinite` imports from this one.
from rederive.engine.integration import indefinite
from rederive.engine.integration.proof import positive_where_defined
from rederive.engine.printer import is_written
from rederive.engine.reach import expands_within_reach
from rederive.engine.rewriting import attempt
from rederive.engine.signs import real_where_defined

__all__ = ["by_a_definite_rule"]


def by_a_definite_rule(head: sp.Basic) -> sp.Basic | None:
    """The value of a definite integral by one of the rules of this module, or None."""
    if len(head.limits) != 1 or len(head.limits[0]) != 3:
        return None
    variable, low, high = head.limits[0]
    if not head.function.has(variable):
        return None
    for rule in (
        _two_waves,
        _damped_wave,
        _log_moment,
        _entire_exponential,
        _gaussian,
        _bose,
        _reciprocal_binomial,
        _log_sine,
        _by_scaling,
        _beta,
        _frullani,
        _exponential_over_a_power,
        _bessel,
    ):
        value = rule(head.function, variable, low, high)
        if value is not None and is_written(value):
            return value
    return None


#: Bound the growth in the answer from expanding a recurrence or a gamma factor.
_MAX_ORDER = 32


def _frequency(wave: sp.Basic, x: sp.Basic) -> sp.Basic | None:
    """The real b of SIN(b*x) or COS(b*x), or None."""
    if wave.func not in (sp.sin, sp.cos):
        return None
    angle = wave.args[0]
    b = angle.coeff(x)
    return b if not b.has(x) and b.is_real and angle == b * x else None


def _two_waves(
    integrand: sp.Basic, x: sp.Basic, low: sp.Basic, high: sp.Basic
) -> sp.Basic | None:
    """The integral of two sines or two cosines of integer frequencies.

    On [0, k*pi] the cosine of an integer multiple of x integrates to
    zero unless the multiple is zero. In the product-to-sum formula
    both frequencies vanish when the original ones are both zero.
    """
    if low != 0 or not integrand.has(sp.sin, sp.cos):
        return None
    if integrand.is_Pow and integrand.exp == 2:
        left = right = integrand.base
    elif integrand.is_Mul and len(integrand.args) == 2:
        left, right = integrand.args
    else:
        return None
    if left.func != right.func or not (high / sp.pi).is_integer:
        return None
    m, n = _frequency(left, x), _frequency(right, x)
    if m is None or n is None or not (m.is_integer and n.is_integer):
        return None
    sine = left.func == sp.sin
    at_zero = 0 if sine else high
    if m == n:
        return sp.Piecewise((high / 2, sp.Ne(m, 0)), (at_zero, True))
    return sp.Piecewise(
        (at_zero, sp.Eq(m, 0) & sp.Eq(n, 0)),
        (high / 2, sp.Eq(m, n)),
        (-high / 2 if sine else high / 2, sp.Eq(m, -n)),
        (0, True),
    )


def _damped_wave(
    integrand: sp.Basic, x: sp.Basic, low: sp.Basic, high: sp.Basic
) -> sp.Basic | None:
    """Integrate waves times exp(-s*x) over a finite interval or the positive half-line.

    On a finite interval the rules for steps turn a product of waves
    into a sum of them. Each term has a continuous primitive for s != 0.

    On the half-line with s > 0 the integrals of SIN(b*x) and COS(b*x)
    times exp(-s*x) are the imaginary and real parts of 1/(s - i*b).
    Integrating the cosine formula in b from 0 gives the sine divided
    by x, by domination by exp(-s*x). For s <= 0 a nonconstant wave
    alone or growing exponentially has no convergent integral.
    """
    if not integrand.has(sp.exp) or not integrand.has(sp.sin, sp.cos):
        return None
    outside, exponent = _exponential_split(integrand, x)
    s = -exponent.coeff(x)
    if s.has(x) or not s.is_real or exponent != -s * x:
        return None
    if low.is_real and high.is_real and s.is_nonzero:
        terms = []
        for term in sp.Add.make_args(outside):
            scale, wave = term.as_independent(x, as_Add=False)
            if wave == 1:
                terms.append(-scale / s)
                continue
            b = _frequency(wave, x)
            if b is None:
                return None
            terms.append(scale * indefinite.exponential_wave(wave, -s, b))
        primitive = sp.exp(exponent) * sp.Add(*terms)
        return primitive.subs(x, high) - primitive.subs(x, low)
    if (low, high) != (0, sp.oo) or s.is_nonpositive:
        return None
    wave, denominator = sp.fraction(outside)
    b = _frequency(wave, x)
    if b is None:
        return None
    if denominator == x and wave.func == sp.sin and s.is_positive:
        return sp.atan(b / s)
    if denominator != 1:
        return None
    value = (b if wave.func == sp.sin else s) / (s**2 + b**2)
    return sp.Piecewise((value, s > 0), (sp.Integral(integrand, (x, low, high)), True))


def _log_moment(
    integrand: sp.Basic, x: sp.Basic, low: sp.Basic, high: sp.Basic
) -> sp.Basic | None:
    """Integrate x^a LN(x)^k on [0, 1].

    With x = exp(-t) this is (-1)^k times the integral of
    t^k exp(-(a + 1)t) on the positive half-line.
    """
    if (low, high) != (0, 1) or not integrand.has(sp.log):
        return None
    powers = integrand.as_powers_dict()
    k = powers.pop(sp.log(x), sp.S.Zero)
    a = powers.pop(x, sp.S.Zero)
    if powers or not k.is_Integer or not 1 <= k <= _MAX_ORDER:
        return None
    if a.has(x) or not a.is_real:
        return None
    value = sp.factorial(k) / (a + 1)**(k + 1)
    sign = (-1)**k
    return sp.Piecewise((sign * value, a > -1), (sign * sp.oo, True))


def _entire_exponential(
    integrand: sp.Basic, x: sp.Basic, low: sp.Basic, high: sp.Basic
) -> sp.Basic | None:
    """Integrate C*(1 - exp(a*x))/x + B + D*exp(a*x) from zero.

    For real nonzero w, Ei(w) - LN(|w|) - Euler's constant is the
    entire series sum of w^k/(k k!) for k >= 1. Its value at 0 is 0.
    Keep the terms that cancel the pole together, even when the
    numerator is a product such as (1 + x)*(1 - exp(a*x)).
    """
    if low != 0 or not high.is_real or not integrand.has(sp.exp):
        return None
    scale, body = integrand.as_independent(x, as_Add=False)
    numerator, denominator = sp.fraction(body)
    if denominator != x or not scale.is_finite:
        return None
    powers = [power for power in numerator.atoms(sp.exp) if power.has(x)]
    if len(powers) != 1:
        return None
    (power,) = powers
    exponent = power.args[0]
    a = exponent.coeff(x)
    if a.has(x) or not a.is_real or exponent != a * x:
        return None
    # Read off the four coefficients before dividing by x.
    if not expands_within_reach(numerator):
        return None
    terms = sp.expand_mul(numerator, deep=False).as_coefficients_dict(x)
    if terms.keys() - {1, x, power, x * power}:
        return None
    c = terms.get(1, sp.S.Zero)
    b = terms.get(x, sp.S.Zero)
    d = terms.get(x * power, sp.S.Zero)
    if c == 0 or terms.get(power) != -c or not all(k.is_finite for k in (b, c, d)):
        return None
    z = -a * high
    at_zero = scale * (b + d) * high
    if z.is_zero:
        return at_zero
    rest = c * (sp.EulerGamma - sp.Ei(-z)) + b * high + d * (sp.exp(-z) - 1) / a
    return sp.Piecewise(
        (scale * (c * sp.log(-z) + rest), z < 0),
        (at_zero, sp.Eq(z, 0)),
        (scale * (c * sp.log(z) + rest), True),
    )


def _bessel(
    integrand: sp.Basic, x: sp.Basic, low: sp.Basic, high: sp.Basic
) -> sp.Basic | None:
    """Poisson's integral for J of order p + 1/2.

    Expand COS(z*x) on [0, 1]. Each x^(2*k) times (1 - x^2)^p integrates
    to B(k + 1/2, p + 1)/2 by substituting x^2, giving the series for J.
    Leave polynomial weights to the elementary rules.
    """
    if (low, high) != (0, 1) or not integrand.has(sp.cos):
        return None
    weight, wave = integrand.as_independent(sp.cos, as_Add=False)
    if not isinstance(wave, sp.cos) or not weight.is_Pow or weight.base != 1 - x**2:
        return None
    p = weight.exp
    if not p.is_Rational or p.is_Integer or not -1 < p < _MAX_ORDER:
        return None
    argument = wave.args[0]
    z = argument.coeff(x)
    if z.has(x) or not z.is_positive or argument != z * x:
        return None
    order = p + sp.S.Half
    return sp.sqrt(sp.pi) * sp.gamma(p + 1) * (2 / z)**order * sp.besselj(order, z) / 2


def _exponential_over_a_power(
    integrand: sp.Basic, x: sp.Basic, low: sp.Basic, high: sp.Basic
) -> sp.Basic | None:
    """Integrate exp(a*x + b)/(x - c)^n on a finite interval clear of c.

    EI(a*(x - c)) gives the case n = 1. Differentiating the integrand
    itself gives the recurrence for the next n. A step may cut the
    interval short of the pole, as in LAPLACE(STEP(1 - t)/(t - 2)^2, t, s).
    """
    if not (low.is_real and high.is_real and integrand.is_Mul):
        return None
    if not integrand.has(sp.exp):
        return None
    outside, exponent = _exponential_split(integrand, x)
    if not outside.is_Pow or not outside.exp.is_Integer:
        return None
    n = -outside.exp
    if not 1 <= n <= _MAX_ORDER:
        return None
    c = x - outside.base
    if c.has(x) or not c.is_real or not ((low - c) * (high - c)).is_positive:
        return None
    a = exponent.coeff(x)
    b = exponent - a * x
    if not a.is_real or not a.is_nonzero or b.has(x) or a.has(x):
        return None
    value = sp.exp(a * c + b) * (sp.Ei(a * (high - c)) - sp.Ei(a * (low - c)))
    upper, lower = sp.exp(a * high + b), sp.exp(a * low + b)
    for k in range(1, int(n)):
        change = upper / (high - c)**k - lower / (low - c)**k
        value = (a * value - change) / k
    return value


def _frullani(
    integrand: sp.Basic, x: sp.Basic, low: sp.Basic, high: sp.Basic
) -> sp.Basic | None:
    """Integrate (x^t - 1)/LN(x) on [0, 1] without separating divergent terms.

    The quotient is the integral of x^u from u = 0 to t. By positivity we
    can integrate first over x, getting 1/(u + 1) for u > -1. Its integral
    down to -1 diverges, and going further only decreases the answer.
    """
    if (low, high) != (0, 1) or not integrand.has(sp.log):
        return None
    numerator, denominator = sp.fraction(integrand)
    if denominator != sp.log(x):
        return None
    power = numerator + 1
    if not power.is_Pow or power.base != x:
        return None
    t = power.exp
    if t.has(x) or not t.is_real:
        return None
    return sp.Piecewise((sp.log(t + 1), t > -1), (-sp.oo, True))


def _beta(
    integrand: sp.Basic, t: sp.Basic, low: sp.Basic, x: sp.Basic
) -> sp.Basic | None:
    """Incomplete beta integrals with positive half-integer parameters.

    Start with B_x(1/2, 1/2) = 2 ASIN(SQRT(x)). This primitive is continuous
    along the real line, including at 0 and 1, with derivative
    1/(SQRT(x) SQRT(1-x)) on all three open intervals on the principal
    branches. Integrating the derivative of x^a (1-x)^b gives the two
    recurrences below. Keep the roots separate even outside [0, 1].

    The library subtracts the two endpoint powers inside the integral
    and adds their integrals back outside. They are separately integrable
    here. Recognize both spellings without expanding an arbitrary product.
    """
    if low != 0 or not (integrand.is_Add or integrand.is_Mul):
        return None
    other = 1 - t
    powers = {
        power.base: power.exp
        for power in integrand.atoms(sp.Pow)
        if power.base in (t, other) and power.exp.is_Rational and power.exp.q == 2
    }
    if len(powers) != 2:
        return None
    a, b = powers[t] + 1, powers[other] + 1
    # The answer grows by one term at every step.
    if min(a, b) <= 0 or a + b > _MAX_ORDER:
        return None
    left, right = t**(a - 1), other**(b - 1)
    subtracted = integrand == left * (right - 1) - right
    if not subtracted and integrand != left * right:
        return None
    if x.is_infinite or not real_where_defined(x):
        return None
    i = j = sp.S.Half
    # For a negative half-integer the double angle removes the fraction
    # under the root: 2 ASIN(i r) = i ACOSH(1 + 2 r^2) for r >= 0.
    if x.is_Rational and x < 0 and x.q == 2:
        value = sp.I * sp.acosh(1 - 2 * x)
    else:
        value = 2 * sp.asin(sp.sqrt(x))
    while i < a:
        value = (i * value - x**i * (1 - x)**j) / (i + j)
        i += 1
    while j < b:
        value = (j * value + x**i * (1 - x)**j) / (i + j)
        j += 1
    if subtracted:
        value -= x**a / a + (1 - (1 - x)**b) / b
    return value


def _exponential_split(
    integrand: sp.Basic, variable: sp.Basic
) -> tuple[sp.Basic, sp.Basic]:
    """`integrand` as `P*#e^Q`: the factor outside the exponentials and the sum of their
    exponents."""
    outside, exponent = [], sp.S.Zero
    for factor in sp.Mul.make_args(integrand):
        if isinstance(factor, sp.exp):
            exponent += factor.args[0]
        elif factor.is_Pow and factor.base is sp.E:
            exponent += factor.exp
        else:
            outside.append(factor)
    return sp.Mul(*outside), exponent


def _gaussian(
    integrand: sp.Basic, variable: sp.Basic, low: sp.Basic, high: sp.Basic
) -> sp.Basic | None:
    """`INT(p(x)*#e^(-a*x^2 + b*x + c), x, -inf, inf)` for a polynomial `p` and `a`
    positive: with `x = y + b/(2*a)` the exponential is even in `y`, and its moments are
    `GAMMA((k + 1)/2)/a^((k + 1)/2)` for even `k`, 0 for odd."""
    if (low, high) != (-sp.oo, sp.oo):
        return None
    outside, exponent = _exponential_split(integrand, variable)
    try:
        quadratic = sp.Poly(sp.expand(exponent), variable)
        polynomial = sp.Poly(sp.expand(outside), variable)
    except sp.PolynomialError:
        return None
    if quadratic.degree() != 2:
        return None
    a, b, c = [-quadratic.coeff_monomial(variable**2)] + [
        quadratic.coeff_monomial(m) for m in (variable, 1)
    ]
    if not positive_where_defined(a, integrand):
        return None
    shift = b / (2 * a)
    total = sp.S.Zero
    for (power,), coefficient in polynomial.terms():
        for k in range(0, power + 1, 2):
            moment = sp.gamma(sp.Rational(k + 1, 2)) / a ** sp.Rational(k + 1, 2)
            total += coefficient * sp.binomial(power, k) * shift ** (power - k) * moment
    return sp.exp(c + b**2 / (4 * a)) * total


def _bose(
    integrand: sp.Basic, variable: sp.Basic, low: sp.Basic, high: sp.Basic
) -> sp.Basic | None:
    """`INT(x^p/(c*#e^(a*x) - c), x, 0, inf)` = `p!*ZETA(p + 1)/(a^(p + 1)*c)` for
    `a > 0` and `p > 0`, from the geometric series of `1/(#e^(a*x) - 1)`."""
    if (low, high) != (0, sp.oo):
        return None
    together = attempt(integrand, sp.together)
    if together is None:
        return None
    numerator, denominator = sp.fraction(together)
    terms = sp.Add.make_args(sp.expand(denominator))
    if len(terms) != 2:
        return None
    constant = [term for term in terms if not term.has(variable)]
    if len(constant) != 1:
        return None
    scale = -constant[0]
    (rest,) = [term for term in terms if term.has(variable)]
    exponential = attempt(rest, lambda r: sp.powsimp(r / scale))
    if exponential is None:
        return None
    if exponential.is_Pow and exponential.base is sp.E:
        rate = exponential.exp / variable
    elif isinstance(exponential, sp.exp):
        rate = exponential.args[0] / variable
    else:
        return None
    rate = sp.cancel(rate)
    if rate.has(variable) or rate.is_positive is not True:
        return None
    factor, power = sp.S.One, sp.S.Zero
    for part in sp.Mul.make_args(numerator):
        if part == variable:
            power += 1
        elif part.is_Pow and part.base == variable and not part.exp.has(variable):
            power += part.exp
        elif not part.has(variable):
            factor *= part
        else:
            return None
    if power.is_positive is not True:
        return None
    moment = sp.gamma(power + 1) * sp.zeta(power + 1)
    return factor * moment / (rate ** (power + 1) * scale)


def _reciprocal_binomial(
    integrand: sp.Basic, variable: sp.Basic, low: sp.Basic, high: sp.Basic
) -> sp.Basic | None:
    """`INT(x^m/(a*x^n + b), x, 0, inf)` =
    `pi*(b/a)^((m + 1)/n)/(n*b*SIN((m + 1)*pi/n))` for `a` and `b` of one sign and
    `-1 < m < n - 1`, by the beta integral."""
    if (low, high) != (0, sp.oo):
        return None
    together = attempt(integrand, sp.together)
    if together is None:
        return None
    top, denominator = sp.fraction(together)
    numerator, raised = sp.S.One, sp.S.Zero
    for part in sp.Mul.make_args(top):
        if part == variable:
            raised += 1
        elif part.is_Pow and part.base == variable and part.exp.is_Rational:
            raised += part.exp
        elif not part.has(variable):
            numerator *= part
        else:
            return None
    terms = sp.Add.make_args(sp.expand(denominator))
    if len(terms) != 2:
        return None
    constant = [term for term in terms if not term.has(variable)]
    if len(constant) != 1:
        return None
    b = constant[0]
    (rest,) = [term for term in terms if term.has(variable)]
    a, power = sp.S.One, None
    for part in sp.Mul.make_args(rest):
        if part.is_Pow and part.base == variable and part.exp.is_number:
            power = part.exp
        elif not part.has(variable):
            a *= part
        else:
            return None
    if power is None or not power.is_rational or not -1 < raised < power - 1:
        return None
    if a.is_negative and b.is_negative:
        a, b, numerator = -a, -b, -numerator
    if not (a.is_positive and b.is_positive):
        return None
    share = (raised + 1) / power
    return numerator * sp.pi * (b / a) ** share / (power * b * sp.sin(sp.pi * share))


def _log_sine(
    integrand: sp.Basic, variable: sp.Basic, low: sp.Basic, high: sp.Basic
) -> sp.Basic | None:
    """The log-sine integrals: `INT(LN(SIN(x)), x, 0, pi/2)` and the same of `COS(x)` are
    `-pi*LN(2)/2`, and `INT(LN(SIN(x)), x, 0, pi)` is `-pi*LN(2)`."""
    if low != 0 or not isinstance(integrand, sp.log):
        return None
    inner = integrand.args[0]
    if inner == sp.sin(variable) and high in (sp.pi / 2, sp.pi):
        return -high * sp.log(2)
    if inner == sp.cos(variable) and high == sp.pi / 2:
        return -high * sp.log(2)
    return None


def _by_scaling(
    integrand: sp.Basic, variable: sp.Basic, low: sp.Basic, high: sp.Basic
) -> sp.Basic | None:
    """An integral between multiples of a parameter `r`, by `x = r*u`, if that makes
    the integrand a power of `r` times a function of `u` alone.

    `INT(x*SQRT((r - x)/r)/SQRT((x + r)/r), x, 0, r)` is `r^2` times the same integral
    of `u*SQRT(1 - u)/SQRT(u + 1)` from 0 to 1, whatever the sign of `r`. The radicands
    are cancelled, which holds wherever the integrand is defined.
    """
    ends = [end for end in (low, high) if end != 0]
    if not ends:
        return None
    scale = None
    for end in ends:
        multiple, rest = end.as_coeff_Mul()
        if not (multiple.is_Rational and rest.is_Symbol and rest != variable):
            return None
        if scale is not None and rest != scale:
            return None
        scale = rest
    if not (integrand.free_symbols <= {variable, scale}) or scale not in (
        integrand.free_symbols
    ):
        return None
    unit = sp.Dummy("u", real=True)
    written = attempt(integrand, lambda f: f.subs(variable, scale * unit) * scale)
    if written is None:
        return None
    written = attempt(
        written,
        lambda w: w.replace(
            lambda e: e.is_Pow and e.base.has(scale) and e.base.has(unit),
            lambda e: sp.cancel(e.base) ** e.exp,
        ),
    )
    if written is None:
        return None
    shape = attempt(written, lambda w: w.subs(scale, 1))
    if shape is None or shape == 0 or shape.has(sp.zoo, sp.nan):
        return None
    ratio = attempt(written, lambda w: sp.cancel(sp.together(w / shape)))
    if ratio is None or ratio.has(unit):
        return None
    inner = indefinite.integral(sp.Integral(shape, (unit, low / scale, high / scale)))
    if inner.has(sp.Integral) or inner.is_finite is not True:
        return None
    return ratio * inner
