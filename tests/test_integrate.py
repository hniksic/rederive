"""Tests of integration.

Sections follow the structure of the integration package: the methods, the check an
answer must pass to be accepted, the printed form of the antiderivative, and handling
specific to definite integrals. For example, `INT(SIN(x)/x^2, x)` is
`CI(x) - SIN(x)/x` because sympy's first answer is wrong for negative `x` and fails the
check, and `INT(1/x^2, x, -1, 1)` is `inf`, not `-2`, because the singularity inside the
interval is found before the limits are substituted.

As in `test_simplify.py`, cases are written inline as input and expected output, so a
failure shows the mathematics. A selection from Bronstein & Semendyayev's tables
appears in `test_integrate_bronstein.py`. Entries appear here when they illustrate a
rule.
"""

from __future__ import annotations

import math
import re

import mpmath
import numpy as np
import pytest
import sympy as sp
import sympy.integrals.manualintegrate as sympy_manual
from simplifying import declared, declaring, parse, simp

from rederive.engine import pipeline, rational
from rederive.engine.computing import Context, approx, simplify, to_sympy
from rederive.engine.integration import definite, form, indefinite, special
from rederive.engine.integration.definite import between_the_ends
from rederive.engine.integration.indefinite import by_a_positive_substitution
from rederive.engine.integration.proof import proved_zero, unbroken
from rederive.engine.integration.waves import zeros_between, zeros_in_a_period
from rederive.model.expr import Kind
from rederive.syntax import ParseState, parse_expression


# -- the methods -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        # Completing the square gives one arctangent over `4*a - 1`, whatever its sign,
        # instead of a sum over the roots.
        ("INT(1/(x^2 + x + a), x)", "2*ATAN((2*x + 1)/SQRT(4*a - 1))/SQRT(4*a - 1)"),
        (
            "INT(1/((x^2 + 1)*(x^2 + x + a)), x)",
            "(2*(a - 1)*ATAN(x) + LN((x^2 + x + a)/(x^2 + 1)))/(2*(a^2 - 2*a + 2)) "
            "- (2*a - 3)*ATAN((2*x + 1)/SQRT(4*a - 1))/(SQRT(4*a - 1)*(a^2 - 2*a + 2))",
        ),
        # Two logarithms with the same coefficient are combined.
        ("INT(x^2/(a^3 + x^3), x)", "LN(x^3 + a^3)/3"),
        (
            "INT(1/(x^2 + x + a), x, 0, 1)",
            "IF(a = 0, inf, IF(a = -2, -inf, IF(-2 < a < 0, ?, 2*(ATAN(3/SQRT(4*a - 1)) "
            "- ATAN(1/SQRT(4*a - 1)))/SQRT(4*a - 1))))",
        ),
    ],
)
def test_a_quadratic_with_parametric_coefficients_is_integrated_by_its_square(
    text, expected
):
    assert simp(text) == expected


def test_a_rational_function_of_a_parametric_sine_is_integrated():
    assert simp("INT(1/((SIN(a*x) + 1)*SIN(a*x)), x)") == (
        "(LN(TAN(a*x/2)) + COT(a*x/2 + pi/4))/a"
    )


@pytest.mark.parametrize(
    "text, expected",
    [
        # Odd in the sine: t = COS(x).
        ("INT(SIN(x)/(2 + COS(x))^2, x)", "1/(COS(x) + 2)"),
        # An even reciprocal power of the cosine above the square keeps its cosine.
        ("INT(SIN(x)/COS(x)^5, x)", "1/(4*COS(x)^4)"),
        # The half-angle substitution, with the logarithms rewritten in the whole angle.
        (
            "INT(1/(3 + 5*COS(x)), x)",
            "LN(3*COS(x) + 4*SIN(x) + 5)/8 - LN(3*COS(x) - 4*SIN(x) + 5)/8",
        ),
        ("INT(TAN(x)/(1 + TAN(x)), x)", "x/2 - LN(COS(x) + SIN(x))/2"),
        # A logarithm negative at zero is written over its negation.
        ("INT(TAN(x)/(TAN(x) - 1), x)", "LN(COS(x) - SIN(x))/2 + x/2"),
        # Over a linear form in both: one logarithm, real wherever the integrand is
        # finite.
        (
            "INT(3/(2*SIN(x) - 5*COS(x)), x)",
            "-3*SQRT(29)*LN((2*COS(x) + 5*SIN(x) + SQRT(29))/(5*COS(x) - 2*SIN(x)))/29",
        ),
        # Multiples of one angle are written in its functions.
        (
            "INT(1/(SIN(2*x) + COS(x)), x)",
            "2*LN(2*SIN(x) + 1)/3 - LN((1 - SIN(x))*(SIN(x) + 1)^3)/6",
        ),
    ],
)
def test_a_rational_function_of_a_sine_and_cosine_by_the_tables_substitution(
    text, expected
):
    assert simp(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        # Over the root of a linear function, the root is substituted.
        ("INT(1/((x + 2)*SQRT(x + 1)), x)", "2*ATAN(SQRT(x + 1))"),
        # Over the root of a quadratic: a multiple of the root plus one of `INT(1/root)`.
        ("INT(SQRT(x^2 + 1)/x^2, x)", "LN(SQRT(x^2 + 1) + x) - SQRT(x^2 + 1)/x"),
        (
            "INT(x/SQRT(x^2 + x + 1), x)",
            "SQRT(x^2 + x + 1) - LN(2*SQRT(x^2 + x + 1) + 2*x + 1)/2",
        ),
        # An arcsine when the leading coefficient is negative, or the equivalent
        # arctangent when the arcsine would need an absolute value.
        ("INT(1/SQRT(1 + x - x^2), x)", "-ASIN(SQRT(5)*(1 - 2*x)/5)"),
        ("INT(1/SQRT(c - a^2*x^2), x)", "ATAN(a*x/SQRT(c - a^2*x^2))/a"),
        (
            "INT(SQRT(1 - x^2)^3/x^4, x)",
            "ASIN(x) + (2*x + 1)*(2*x - 1)*SQRT(1 - x^2)/(3*x^3)",
        ),
        # Over a linear factor: a logarithm, or an arctangent when the quadratic is
        # negative at the factor's root.
        (
            "INT(1/((x - 1)*SQRT(x^2 + 1)), x)",
            "SQRT(2)*LN((SQRT(2)*SQRT(x^2 + 1) - x - 1)/(x - 1))/2",
        ),
        (
            "INT(1/((x + 2)*SQRT(1 - x^2)), x)",
            "SQRT(3)*ATAN(SQRT(3)*(2*x + 1)/(3*SQRT(1 - x^2)))/3",
        ),
        ("INT(1/(x*SQRT(x^2 - 1)), x)", "ATAN(SQRT(x^2 - 1))"),
        # Over a quadratic factor, the root of a quadratic with no linear term is
        # substituted.
        (
            "INT(1/((x^2 + 1)*SQRT(x^2 + 4)), x)",
            "SQRT(3)*ATAN(SQRT(3)*x/SQRT(x^2 + 4))/3",
        ),
        (
            "INT(x/((x^2 + 2)*SQRT(x^2 - 1)), x)",
            "SQRT(3)*ATAN(SQRT(3)*SQRT(x^2 - 1)/3)/3",
        ),
    ],
)
def test_a_root_of_a_linear_or_quadratic_function_is_integrated_by_the_tables(
    text, expected
):
    assert simp(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        # The root of a quotient of linear polynomials, or two roots of linear
        # polynomials, are substituted. The root of a quotient isn't split apart.
        (
            "INT(SQRT((x + 1)/(x - 1)), x)",
            "-LN(SQRT((x + 1)/(x - 1)) - 1) + LN(SQRT((x + 1)/(x - 1)) + 1) + "
            "x*SQRT((x + 1)/(x - 1)) - SQRT((x + 1)/(x - 1))",
        ),
        (
            "INT(1/(SQRT(x + 1)*SQRT(x - 1)), x)",
            "LN(SQRT((x - 1)/(x + 1)) + 1) - LN(SQRT((x - 1)/(x + 1)) - 1)",
        ),
        ("SQRT((x + 1)/(x - 1)) + x", "SQRT((x + 1)/(x - 1)) + x"),
    ],
)
def test_roots_of_linear_quotients_are_integrated_by_substitution(text, expected):
    assert simp(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        (
            "INT(1/(b*#e^(a*x) + c*#e^(-a*x)), x)",
            "(ATAN(SQRT(b)*#e^(a*x)/SQRT(c)) - ATAN(SQRT(b)/SQRT(c)))/"
            "(a*SQRT(b)*SQRT(c))",
        ),
        ("INT(COTH(a*x)^2, x)", "x - 2/(a*(#e^(2*a*x) - 1))"),
    ],
)
def test_a_rational_function_of_exponentials_is_integrated_over_one(text, expected):
    """The result is not a sum over the roots of a quadratic with parametric
    coefficients, and doesn't depend on the order in which exponentials are processed."""
    assert simp(text) == expected


def test_a_variable_exponential_slope_is_not_a_change_of_variable():
    x = sp.Symbol("x", real=True)
    head = sp.Integral(sp.exp(-x * sp.atan(x)), x)
    assert indefinite._over_an_exponential(head) is None


@pytest.mark.parametrize(
    "text, expected",
    [
        ("INT(x^(n - 1)/(1 + x^(2*n)), x)", "ATAN(x^n)/n"),
        ("INT(x^(2*n - 1)*#e^(x^n), x)", "#e^(x^n)*(x^n - 1)/n"),
        (
            "INT(TANH(a*x)^n/COSH(a*x)^2, x)",
            "(((#e^(2*a*x) - 1)/(#e^(2*a*x) + 1))^(n + 1) - 1)/(a*(n + 1))",
        ),
    ],
)
def test_a_symbolic_power_is_integrated_where_its_derivative_divides(text, expected):
    assert simp(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        # The power of `x` common to both terms is factored out, leaving the
        # derivative of the inside.
        ("INT((3*x^2 + 10*x^27)^12, x)", "(10*x^25 + 3)^13/3250"),
        ("INT(x^24*(3 + 10*x^25)^12, x)", "(10*x^25 + 3)^13/3250"),
        ("INT((a*x^2 + b*x^27)^12, x)", "(b*x^25 + a)^13/(325*b)"),
        ("INT((2*x + 3)^7, x)", "(2*x + 3)^8/16"),
        ("INT(x^(n - 1)*(a + b*x^n)^3, x)", "(b*x^n + a)^4/(4*b*n)"),
        ("INT(x^(1 - 3*n)*(x^n + 2*x^(n + 2))^3, x)", "(2*x^2 + 1)^4/16"),
        # Negative and fractional powers.
        ("INT(x^24/(3 + 10*x^25)^5, x)", "-1/(1000*(10*x^25 + 3)^4)"),
        ("INT(x^4*SQRT(3 + 10*x^5), x)", "(10*x^5 + 3)^(3/2)/75"),
        # A multiple of the derivative times a power of the inside leaves a short
        # polynomial factor.
        ("INT(x^49*(3 + 10*x^25)^12, x)", "(130*x^25 - 3)*(10*x^25 + 3)^13/455000"),
        ("INT(x^5*(a + b*x^3)^7, x)", "(8*b*x^3 - a)*(b*x^3 + a)^8/(216*b^2)"),
        ("INT(x^5/SQRT(1 + x^3), x)", "2*SQRT(x + 1)*SQRT(x^2 - x + 1)*(x^3 - 2)/9"),
        # A logarithm is left to the rational integrator, as is a quotient whose
        # numerator can vanish at zero.
        ("INT(x^5/(1 + x^3)^3, x)", "x^6/(6*(x^3 + 1)^2)"),
        ("INT(x^24/(3 + 10*x^25), x)", "LN(10*x^25 + 3)/250"),
        # Exponents that don't line up are expanded, as is a binomial to a power lower
        # than the polynomial factor's degree would be.
        ("INT(x*(x^2 + x^4)^3, x)", "x^14/14 + x^12/4 + 3*x^10/10 + x^8/8"),
        ("INT((x^2 + x^5)^3, x)", "x^16/16 + 3*x^13/13 + 3*x^10/10 + x^7/7"),
        ("INT(x^5*(1 + x^3), x)", "x^9/9 + x^6/6"),
        # A symbolic power is made continuous at -1.
        (
            "INT(x^(n - 1)*(a + b*x^n)^p, x)",
            "((b*x^n + a)^(p + 1) - (a + b)^(p + 1))/(b*n*(p + 1))",
        ),
    ],
)
def test_a_power_of_a_binomial_is_integrated_as_a_power_of_the_binomial(text, expected):
    assert simp(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("INT((3*x + a + 2)^12, x)", "(3*x + a + 2)^13/39"),
        ("INT((2*x + 1)*(x^2 + x + 1)^12, x)", "(x^2 + x + 1)^13/13"),
        ("INT((x + 1)*(x^2 + 2*x + 5)^(1/3), x)", "3*(x^2 + 2*x + 5)^(4/3)/8"),
        ("INT(COS(x)*(SIN(x) + 2)^12, x)", "(SIN(x) + 2)^13/13"),
        ("INT(#e^x*(#e^x + 1)^12, x)", "(#e^x + 1)^13/13"),
        ("INT((LN(x) + 1)^3/x, x)", "(LN(x) + 1)^4/4"),
        ("INT(ATAN(x)^2/(1 + x^2), x)", "ATAN(x)^3/3"),
        # Negative powers.
        ("INT(COS(x)/SIN(x)^3, x)", "-1/(2*SIN(x)^2)"),
        ("INT((2*x + 1)/(x^2 + x + 1)^3, x)", "-1/(2*(x^2 + x + 1)^2)"),
        ("INT(#e^x/(#e^x + 1)^3, x)", "-1/(2*(#e^x + 1)^2)"),
        ("INT((2*x + 1)/(x^2 + x + 1)^(3/2), x)", "-2/SQRT(x^2 + x + 1)"),
        ("INT(SIN(x)/SQRT(COS(x) + 2), x)", "-2*SQRT(COS(x) + 2)"),
        # A parameter that makes the derivative vanish is taken as generic, except
        # under a negative power, whose answer is written continuous in it.
        ("INT(COS(a*x)*(SIN(a*x) + 2)^3, x)", "(SIN(a*x) + 2)^4/(4*a)"),
        ("INT((x + 1)*(a*x^2 + 2*a*x + c)^3, x)", "(a*x^2 + 2*a*x + c)^4/(8*a)"),
        ("INT(SIN(a*x)/COS(a*x)^4, x)", "1/(3*a*COS(a*x)^3) - 1/(3*a)"),
        # A logarithm is left to the other methods.
        ("INT((2*x + 1)/(x^2 + x + 1), x)", "LN(x^2 + x + 1)"),
    ],
)
def test_a_power_times_its_bases_derivative_is_integrated_as_a_power(text, expected):
    assert simp(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        # Other factors, a missing derivative, or a ratio to the derivative that
        # depends on the variable.
        (
            "INT(x*(x^2 + 1)^3*SIN(x), x)",
            "-x^7*COS(x) + 39*x^5*COS(x) - 783*x^3*COS(x) + 4697*x*COS(x) "
            "+ 7*x^6*SIN(x) - 195*x^4*SIN(x) + 2349*x^2*SIN(x) - 4697*SIN(x)",
        ),
        (
            "INT((x^2 + x + 1)^3, x)",
            "x^7/7 + x^6/2 + 6*x^5/5 + 7*x^4/4 + 2*x^3 + 3*x^2/2 + x",
        ),
        (
            "INT(x*(x^2 + x + 1)^3, x)",
            "x^8/8 + 3*x^7/7 + x^6 + 7*x^5/5 + 3*x^4/2 + x^3 + x^2/2",
        ),
    ],
)
def test_a_power_without_its_bases_derivative_is_not_integrated_as_a_power(
    text, expected
):
    assert simp(text) == expected


def test_polynomial_times_a_wave_by_parts_requires_a_nonzero_constant_slope():
    x, a = sp.symbols("x a", real=True)
    rule = indefinite._of_a_polynomial_times_a_wave
    for wave in (sp.sin, sp.cos):
        f = (x**2 + a) * wave(2*x + 1)
        assert sp.expand(rule(sp.Integral(f, x)).value.diff(x) - f) == 0
    assert rule(sp.Integral(x * sp.cos(a*x), x)) is None
    assert rule(sp.Integral(x * sp.cos(2*x + x**2), x)) is None


@pytest.mark.parametrize(
    "text, expected",
    [
        ("INT(ASIN(2*x + 1)/x^2, x)", "(2*SQRT(-x^2 - x) - ASIN(2*x + 1))/x"),
        ("INT(LN(x)/x^2, x)", "-(LN(x) + 1)/x"),
        (
            "INT(ACOSH(x), x)",
            "x*(2*LN(SQRT(x - 1) + SQRT(x + 1)) - LN(2)) - SQRT(x + 1)*SQRT(x - 1)",
        ),
        # An arc function of a multiple of `x`, divided by `x`, has no elementary
        # antiderivative, and the integral is returned immediately.
        ("INT(ATAN(x/a)/x, x)", "INT(ATAN(x/a)/x, x)"),
    ],
)
def test_an_arc_or_logarithm_times_a_rational_function_is_integrated_by_parts(
    text, expected
):
    assert simp(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        (
            "INT(LN(ABS(x^2 - a^2)), x)",
            "x*LN(ABS(a^2 - x^2)) - a*LN(x - a) + a*LN(x + a) - 2*x",
        ),
        ("INT(CI(x), x)", "x*CI(x) - SIN(x)"),
        (
            "INT(COS(5*x)*CI(2*x), x)",
            "CI(2*x)*SIN(5*x)/5 - SI(3*x)/10 - SI(7*x)/10",
        ),
    ],
)
def test_a_logarithm_of_an_abs_or_a_special_function_is_integrated_by_parts(
    text, expected
):
    """The derivative of `LN(ABS(u))` is `u'/u`, and that of `CI(2*x)` is `COS(2*x)/x`,
    so the integral left by parts is elementary or in `SI`."""
    assert simp(text) == expected


def test_a_nested_integral_cannot_disable_parts_for_the_next_command():
    x, a = sp.symbols("x a", real=True)
    head = sp.Integral(sp.asin(x/a)/x**2, x)
    indefinite._integral.cache_clear()
    with indefinite._parting.set(True):
        assert indefinite.integral(head) == head
    assert not indefinite.integral(head).has(sp.Integral)


def test_a_nested_integral_cannot_disable_reflection_for_the_next_command():
    x, n = sp.symbols("x n", real=True)
    f = sp.sin(x)**n / (sp.sin(x)**n + sp.cos(x)**n)
    head = sp.Integral(f, (x, 0, sp.pi/2))
    indefinite._integral.cache_clear()
    with definite._reflecting.set(True):
        indefinite.integral(head)
    assert indefinite.integral(head) == sp.pi/4


def test_an_arc_whose_derivative_has_a_sign_is_integrated_by_parts():
    """The derivative of `ASIN(2*x/(x^2 + 1))` is `2*SIGN(1 - x^2)/(x^2 + 1)`, its
    radicand being a square, so the integral left by parts is of a sign times a rational
    function. The answer is continuous: its sign multiplies `LN((x^2 + 1)/2)`, which
    vanishes where the sign jumps."""
    answer = simp("INT(ASIN(2*x/(x^2 + 1)), x)")
    assert answer == (
        "(LN(x^2 + 1) - LN(2))*SIGN(x - 1)*SIGN(x + 1)"
        " + x*ASIN(2*x/(x^2 + 1))"
    )
    assert simp(answer) == answer
    for point in (-1, 1):
        assert simp(f"SUBST({answer}, x, {point})") == "pi/2"


def test_a_quotient_of_undefined_functions_integrates_to_logarithms():
    state = declaring("F", "G")
    text = "INT((DIF(F(x), x)*G(x) - F(x)*DIF(G(x), x))/(F(x)^2 - G(x)^2), x)"
    assert simp(text, state=state) == "LN(F(x) - G(x))/2 - LN(F(x) + G(x))/2"


def test_an_even_integrand_over_a_positive_variable_is_kept_where_proved_odd():
    """An antiderivative of an even integrand found for positive `x` also holds for
    negative `x` if it's odd.

    `3*x^(5/3)/5` for `(x^2)^(1/3)` isn't odd: it isn't even real left of zero, where
    the integrand is. An antiderivative is also rejected if it isn't proved to
    differentiate back for positive `x`, like sympy's hypergeometric series for
    `1/SQRT(1 - x^4)`."""
    x = sp.Symbol("x", real=True)
    found = by_a_positive_substitution(x**2 / sp.sqrt(x**2 + 1), x)
    assert found is not None
    assert sp.simplify(found + found.subs(x, -x)) == 0
    assert by_a_positive_substitution((x**2) ** sp.Rational(1, 3), x) is None
    assert by_a_positive_substitution(1 / sp.sqrt(1 - x**4), x) is None


def test_an_integrand_much_smaller_over_one_denominator_is_integrated_so():
    # ODE.MTH's LAGRANGE_B integrates `DIF(g, d)/(d + g)` as evaluated, on which the
    # manual rules search for half a minute and fail. The antiderivative
    # `LN(d^2 + 1)/2 - LN(SQRT(d^2 + 1) + d)` has two logarithms of positive arguments,
    # joined over the coefficient of the first, the conjugate's reciprocal written as
    # its partner.
    g = "(SQRT(d^2 + 1) - 1)/(-d - SQRT(d^2 + 1))"
    text = f"INT(DIF({g}, d)/(d + {g}), d)"
    assert simp(text) == "LN((SQRT(d^2 + 1) - d)^2*(d^2 + 1))/2"


def test_an_integral_a_rewrite_leaves_behind_is_evaluated_too():
    # Cancelling splits the integrand in two, and the `INT(x, x)` part must be
    # evaluated too.
    state = declaring("F", "G")
    assert simp("INT((x*G(x) + F(x))/G(x), x)", state=state) == (
        "INT(F(x)/G(x), x) + x^2/2"
    )


def test_partial_fractions_over_a_sine_leave_only_the_nonelementary_part_standing():
    # The unevaluated integral is a separate term. The pole at a = 0
    # in the other term is only in the constant, so it needs no case.
    assert simp("INT(x/((SIN(a*x) + 1)*SIN(a*x)), x)") == (
        "INT(x/SIN(a*x), x) - (2*LN(TAN(a*x/2) + 1) - LN(TAN(a*x/2)^2 + 1)"
        " - a*x*COT(a*x/2 + pi/4))/a^2"
    )


@pytest.mark.parametrize(
    "text, expected",
    [
        # A base whose derivative vanishes is a constant, not a power to raise.
        ("INT(SQRT(SIN(x)^2 + COS(x)^2), x)", "x"),
        # Simplify writes the integrand as `ABS(COS(t))`, which integrates.
        ("INT(SQRT(1 - SIN(t)^2), t, 0, pi/2)", "1"),
        # The arc length of a helix, a manual exercise for INT_APPS.MTH.
        (
            "INT(SQRT(r^2*SIN(x)^2 + r^2*COS(x)^2 + h^2), x, -pi, pi)",
            "2*pi*SQRT(h^2 + r^2)",
        ),
        # The integrand is integrated in normal form, `SQRT(1/(1 - x^2 - y^2))`.
        (
            "INT(SQRT(x^2/(1 - x^2 - y^2) + y^2/(1 - x^2 - y^2) + 1), y,"
            " -SQRT(1 - x^2), SQRT(1 - x^2))",
            "IF(-1 < x < 1, pi, #i*(LN(1 - x^2) - 2*LN(-SQRT(1 - x^2)))/2)",
        ),
    ],
)
def test_an_integral_is_tried_again_once_its_integrand_simplifies(text, expected):
    assert simp(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        # The tables' rule for an exponential times a wave, with irrational slopes.
        (
            "INT(COS(x)*#e^((1 - SQRT(13))*x/2), x)",
            "(SQRT(13) + 9)*#e^((1 - SQRT(13))*x/2)*((1 - SQRT(13))*COS(x)"
            " + 2*SIN(x))/68",
        ),
        # A transcendental factor times a sum is integrated term by term.
        (
            "INT((2*x^2 - COS(x))*#e^((1 - SQRT(13))*x/2), x)",
            "#e^((1 - SQRT(13))*x/2)*(54*(2*SQRT(13) + 1)*COS(x) - 27*(SQRT(13)"
            " + 9)*SIN(x) - 306*(SQRT(13) + 1)*x^2 - 204*(SQRT(13) + 7)*x"
            " - 272*SQRT(13) - 680)/918",
        ),
        # A root of a reciprocal is the reciprocal of the root where it is real.
        ("INT(SQRT(1/(1 - y^2)), y)", "ASIN(y)"),
        # A root over a square is the root over the absolute value, for every real
        # value; the antiderivative is continuous across zero, where it isn't real.
        ("INT(1/SQRT(c - 1/y^2), y)", "(SQRT(c*y^2 - 1) - #i)*SIGN(y)/c"),
        # `1 + COS(x)` is `2*COS(x/2)^2`, so the root is an absolute value.
        ("INT(SQRT(1 + COS(x)), x, 0, 2*pi)", "4*SQRT(2)"),
        ("INT(SQRT(1 - COS(x)), x, -pi, pi)", "4*SQRT(2)"),
        # `1 + SINH(x)^2` is `COSH(x)^2`, and `COSH(x)^2 - 1` is `SINH(x)^2`. The first
        # is INT_APPS.MTH's `ARC_LENGTH(COSH(x), x, 0, 1)`, which otherwise takes a
        # minute.
        ("INT(SQRT(1 + SINH(x)^2), x, 0, 1)", "(#e^2 - 1)*#e^(-1)/2"),
        ("INT(SQRT(1 + SINH(x)^2), x)", "#e^x/2 - #e^(-x)/2"),
        (
            "INT(SQRT(COSH(x)^2 - 1), x, -1, 2)",
            "(#e^4 + #e^3 + #e - 4*#e^2 + 1)*#e^(-2)/2",
        ),
        # `u = COS(t)`, with the cosine inside another function. Half-integer BESSEL_J
        # in BESSEL.MTH needs this one.
        ("INT(SIN(t)^3*COS(2*COS(t)), t, 0, pi)", "SIN(2)/2 - COS(2)"),
        # Integration by parts over a repeated pole only outside the interval.
        ("INT(#e^(-x)/(x + 1)^3, x, 0, 1)", "#e*(EI(-2) - EI(-1))/2 + #e^(-1)/8"),
        ("INT(#e^x/(x - 1)^2, x, 0, 2)", "inf"),
        ("INT(#e^(-x)/x, x, 1, a)", "IF(a < 0, ?, EI(-a) - EI(-1))"),
        ("INT(#e^(-x)/x, x, 1, 0)", "-inf"),
        # Each case of a split is simplified for the sign its condition gives.
        (
            "INT(1/SQRT(a - y^2), y, -SQRT(a), SQRT(a))",
            "IF(a > 0, pi, #i*(LN(a) - 2*LN(-SQRT(a)))/2)",
        ),
    ],
)
def test_an_integrand_is_rewritten_into_one_the_methods_can_do(text, expected):
    assert simp(text) == expected


def test_an_integral_sympy_returns_with_its_root_split_stands():
    """On FUN.MTH's JN(2/3, 2), sympy returns the same integral with
    its root split. Retrying that form used to take minutes."""
    a = sp.Symbol("a", real=True)
    power = sp.Rational(1, 6)
    head = sp.Integral((1 - a**2)**power * sp.cos(2 * a), (a, 0, 1))
    split = sp.Integral((1 - a)**power * (1 + a)**power * sp.cos(2 * a), (a, 0, 1))
    assert indefinite._standing(head, split) == head


def test_a_cosine_with_a_binomial_weight_gives_a_bessel_function():
    assert simp("INT((1 - a^2)^(1/6)*COS(2*a), a, 0, 1)") == (
        "SQRT(pi)*BESSEL_J(2/3, 2)*(1/6)!/2"
    )
    assert simp("INT(SQRT(1 - t^2)*COS(3*t), t, 0, 1)") == "pi*BESSEL_J(1, 3)/6"


def test_an_elliptic_integral_is_left_without_a_search():
    """ELLIPTIC.MTH's third kind has no elementary antiderivative, and heuristic Risch
    and the positive substitution search for it for minutes."""
    text = "INT(1/((1 - 3*SIN(t)^2/10)*SQRT(1 - SIN(t)^2/2)), t, 0, 1)"
    head = to_sympy(parse(text), Context())
    assert indefinite._elliptic(head)
    indefinite_head = sp.Integral(head.function, head.variables[0])
    assert indefinite._over_a_positive_variable(indefinite_head) is None
    assert indefinite._by_the_full_methods(indefinite_head) is None


@pytest.mark.parametrize(
    "text, expected",
    [
        # The surface of the unit hemisphere, SURFACE_AREA in INT_APPS.MTH: the
        # radicand comes to `1/(1 - x^2 - y^2)`, which integrates without a search.
        (
            "INT(LIM(INT(SQRT(1 + DIF(SQRT(1 - x^2 - y^2), x)^2 + DIF(SQRT(1 - x^2 -"
            " y^2), y)^2), y, -SQRT(1 - u^2), SQRT(1 - u^2)), u, x), x, -1, 1)",
            "2*pi",
        ),
        # For a radius `r`, the limits run backwards when `r` is negative.
        (
            "INT(LIM(INT(SQRT(1 + DIF(SQRT(r^2 - x^2 - y^2), x)^2 + DIF(SQRT(r^2 - x^2 -"
            " y^2), y)^2), y, -SQRT(r^2 - u^2), SQRT(r^2 - u^2)), u, x), x, -r, r)",
            "2*pi*r*ABS(r)",
        ),
    ],
)
def test_a_radicand_over_one_denominator_is_taken_apart(text, expected):
    assert simp(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("INT(IF(x < 0, -x, x), x)", "x*ABS(x)/2"),
        ("INT(IF(x < 0, -x, x), x, -1, 2)", "5/2"),
        ("INT(IF(1 <= t <= 2, COS(t), 0), t, 0, 3)", "SIN(2) - SIN(1)"),
        # Below 0 both sines are of `u`, so the else case is the 0 of the first.
        (
            "INT(IF(1 <= t AND t <= 2, 1, 0)*COS(t), t, 0, u)",
            "SIN(-ABS(u - 2)/2 + u/2 + 1) - SIN(-ABS(u - 1)/2 + u/2 + 1/2)",
        ),
    ],
)
def test_a_function_defined_by_cases_is_integrated_over_its_steps(text, expected):
    """A test is an indicator written in signs, as `CHI` is, which differs from the
    conditional only on the test's boundary."""
    assert simp(text) == expected


def test_a_hemisphere_of_positive_radius():
    text = (
        "INT(LIM(INT(SQRT(1 + DIF(SQRT(r^2 - x^2 - y^2), x)^2 + DIF(SQRT(r^2 - x^2 -"
        " y^2), y)^2), y, -SQRT(r^2 - u^2), SQRT(r^2 - u^2)), u, x), x, -r, r)"
    )
    assert simp(text, declared("r :epsilon Real (0, inf)")) == "2*pi*r^2"


@pytest.mark.parametrize(
    "text, expected",
    [
        # ELLIPTIC.MTH's `ELLIPTIC_E(phi, 1)`, valid across every jump of the sign and
        # at the jumps too, where `SIGN(COS(phi))` would be `+-1`.
        (
            "INT(ABS(COS(t)), t, 0, phi)",
            "2*FLOOR(phi/pi + 1/2) + (-1)^FLOOR(phi/pi + 1/2)*SIN(phi)",
        ),
        # At a jump the steps are read on either side of the end.
        (
            "INT(ABS(SIN(t)), t, 0, b)",
            "2*FLOOR(b/pi) - (-1)^FLOOR(b/pi)*COS(b) + 1",
        ),
        # `ELLIPTIC_F(phi, 1)` diverges past `pi/2`, and the steps can't be crossed.
        ("INT(1/ABS(COS(t)), t, 0, phi)", "INT(1/ABS(COS(t)), t, 0, phi)"),
    ],
)
def test_a_step_function_is_integrated_up_to_a_symbolic_limit(text, expected):
    assert simp(text) == expected


@pytest.mark.parametrize(("end", "expected"), [("pi/2", "1"), ("3*pi/2", "3")])
def test_a_step_integral_to_a_symbolic_limit_is_one_value_at_a_jump(end, expected):
    """The integral is continuous in its limit, so at a jump it has the value both sides
    tend to, not a `+-1` from a sign of zero."""
    value = simp("INT(ABS(COS(t)), t, 0, phi)")
    assert simp(re.sub(r"\bphi\b", f"({end})", value)) == expected


# -- the gate ----------------------------------------------------------------------------


def test_an_antiderivative_that_does_not_differentiate_back_is_not_taken():
    """Sympy's Risch implementation answers some integrals wrongly.

    For real `a`, it gives zero for `INT(1/(x^2 + a), x)` and `x` for
    `INT(x^2/(x^2 + a), x)`. An answer proved not to differentiate back is rejected,
    and the integral is retried with textbook rules, which avoid that algorithm. The
    first two lines check that those answers differentiate back.

    Only answers proved wrong are rejected, so those that can't be checked either way
    are kept. Sympy's answer for `1/SQRT(1 - x^4)` is a hypergeometric series the
    notation can't express, so the integral stays, as in Derive.
    """
    assert simp("DIF(ATAN(x/SQRT(a))/SQRT(a), x)") == "1/(x^2 + a)"
    assert simp("DIF(x - SQRT(a)*ATAN(x/SQRT(a)), x)") == "x^2/(x^2 + a)"
    assert simp("INT(1/SQRT(1 - x^4), x)") == "INT(1/SQRT(1 - x^4), x)"


@pytest.mark.parametrize(
    "text",
    [
        # A hypergeometric function in sympy.
        "INT(1/SQRT(1 - x^4), x)",
        # Incomplete gamma functions.
        "INT(x^a*#e^(-x), x)",
        # The harmonic number.
        "SUM(1/k, k, 1, n)",
    ],
    ids=str,
)
def test_an_operation_sympy_answers_only_in_a_function_without_a_name_stands(text):
    """When sympy's answer uses a function the notation can't express, the call stays
    as written, as Derive leaves what it can't do."""
    assert simp(text) == text


@pytest.mark.parametrize(
    "text, expected",
    [
        ("INT(1/(x*(a*x + b)^n), x)", "INT((a*x + b)^(-n)/x, x)"),
        ("INT(1/(a*x^2 + b*x + c)^n, x)", "INT((a*x^2 + b*x + c)^(-n), x)"),
        (
            "INT(1/(x^m*(a*x^2 + b*x + c)^n), x)",
            "INT(x^(-m)*(a*x^2 + b*x + c)^(-n), x)",
        ),
    ],
)
def test_a_symbolic_power_with_no_elementary_antiderivative_stands(text, expected):
    """The tables give reduction formulas for these, with no elementary antiderivative
    for a symbolic exponent. Sympy answers the first with a Lerch function the
    notation can't express, and searches for over a minute on the last two without
    result. Each must come back unevaluated within a few seconds."""
    assert simp(text) == expected


def test_an_integral_that_will_not_evaluate_survives_as_itself():
    # Derive leaves the INT unevaluated, and so must we: an error would lose the
    # user's entry.
    assert simp("INT(SIN(x)/LN(x), x)") == "INT(SIN(x)/LN(x), x)"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("INT(SIN(x)/x^2, x)", "CI(x) - SIN(x)/x"),
    ],
)
def test_an_antiderivative_wrong_for_negative_arguments_is_done_again(text, expected):
    """Not in Derive, which has neither `CI` nor `COSH_INT`.

    For a real variable, sympy's answer here (and for `SINH(x)/x^2`) has `SIGN(x)`
    terms that are wrong for negative `x`. For an unrestricted variable the answer is
    correct, plus `LN(x^2)/2 - LN(x)`, a constant of integration that isn't printed.
    """
    assert simp(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        # Sympy's substitution answers these only for `-1 < x < 1`, where the
        # integrand isn't real. Substituting the root gives an antiderivative valid on
        # both sides.
        ("INT(SQRT(x^2 - 1)/x, x)", "SQRT(x^2 - 1) - ATAN(SQRT(x^2 - 1))"),
        ("INT(1/(x*SQRT(x^2 - 1)), x)", "ATAN(SQRT(x^2 - 1))"),
        ("INT(1/(x*SQRT(x^2 - a^2)), x)", "ATAN(SQRT(x^2 - a^2)/a)/a"),
        # Sympy's answer is right, apart from its condition.
        ("INT(1/(x^2*SQRT(x^2 - 1)), x)", "SQRT(x^2 - 1)/x"),
        ("INT(SQRT(x^2 - 1)/x, x, -2, -1)", "pi/3 - SQRT(3)"),
    ],
)
def test_an_antiderivative_holds_wherever_the_integrand_is_real(text, expected):
    """A conditional antiderivative with no case for other values of the variable is
    undefined there, so it's not an answer."""
    assert simp(text) == expected


# -- the form ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        # The rational part's denominator is written over the integrand's factors.
        ("INT(1/(1 + x)^3, x)", "-1/(2*(x + 1)^2)"),
        ("INT(1/(x^2 + 2*x + 1)^2, x)", "-1/(3*(x + 1)^3)"),
        ("INT(x/(x^2 + 1)^2, x)", "-1/(2*(x^2 + 1))"),
        ("INT(1/(x^2 + 1)^2, x)", "ATAN(x)/2 + x/(2*(x^2 + 1))"),
        ("INT(1/(1 + x)^2, x)", "-1/(x + 1)"),
        (
            "INT(x^4/(a + b*x)^6, x)",
            "-(5*b^4*x^4 + 10*a*b^3*x^3 + 10*a^2*b^2*x^2 + 5*a^3*b*x + "
            "a^4)/(5*b^5*(b*x + a)^5)",
        ),
        # Over the irreducible factors, keeping the variable and binomials whole,
        # however the denominator is written.
        (
            "INT(1/((x + 1)^2*(x + 2)^2), x)",
            "-2*LN(x + 1) + 2*LN(x + 2) - (2*x + 3)/((x + 1)*(x + 2))",
        ),
        (
            "INT(1/(x^2 + 3*x + 2)^2, x)",
            "-2*LN(x + 1) + 2*LN(x + 2) - (2*x + 3)/((x + 1)*(x + 2))",
        ),
        (
            "INT(1/(x^4 + 3*x^2 + 2)^2, x)",
            "9*SQRT(2)*ATAN(SQRT(2)*x/2)/8 - 3*ATAN(x)/2 + x*(3*x^2 + 5)/(4*(x^2 + "
            "1)*(x^2 + 2))",
        ),
        (
            "INT(1/(x^3 + 1)^2, x)",
            "2*SQRT(3)*ATAN(SQRT(3)*(2*x - 1)/3)/9 - LN(x^2 - x + 1)/9 + 2*LN(x + 1)/9"
            " + x/(3*(x^3 + 1))",
        ),
        ("INT(x^2/(x^3 + 1)^2, x)", "-1/(3*(x^3 + 1))"),
        ("INT(x^2/(x^3 + 1)^3, x)", "-1/(6*(x^3 + 1)^2)"),
        ("INT(1/(x^2 - 1)^2, x)", "-LN(x - 1)/4 + LN(x + 1)/4 - x/(2*(x^2 - 1))"),
        (
            "INT(1/((x - 1)^2*(x + 1)^2), x)",
            "-LN(x - 1)/4 + LN(x + 1)/4 - x/(2*(x^2 - 1))",
        ),
        (
            "INT(1/(x^4 - 1)^2, x)",
            "3*ATAN(x)/8 - 3*LN(x - 1)/16 + 3*LN(x + 1)/16 - x/(4*(x^4 - 1))",
        ),
        (
            "INT(1/(x^3 - x)^2, x)",
            "-3*LN(x - 1)/4 + 3*LN(x + 1)/4 + (2 - 3*x^2)/(2*x*(x^2 - 1))",
        ),
        # A numeric denominator stays beside the factors, so the numerator keeps integer
        # coefficients.
        ("INT(x^2/(1 + x)^3, x)", "LN(x + 1) + (4*x + 3)/(2*(x + 1)^2)"),
        (
            "INT(x^5/(1 + x)^6, x)",
            "LN(x + 1) + (300*x^4 + 900*x^3 + 1100*x^2 + 625*x + 137)/(60*(x + 1)^5)",
        ),
        # A number times a single factor is multiplied out, which is how it reads back.
        (
            "INT((2*x^2 + 2*x + 13)/((x - 2)*(x^2 + 1)^2), x)",
            "-4*ATAN(x) - LN(x^2 + 1)/2 + LN(x - 2) + (3 - 4*x)/(2*(x^2 + 1))",
        ),
        # The constant is chosen to make the rational part vanish at zero, when that
        # shortens its numerator.
        ("INT(x^4/(1 + x)^6, x)", "x^5/(5*(x + 1)^5)"),
        ("INT(x^2/(1 + x)^4, x)", "x^3/(3*(x + 1)^3)"),
        ("INT(x/(1 + x)^3, x)", "x^2/(2*(x + 1)^2)"),
        ("INT(x^3/(1 + x^2)^3, x)", "x^4/(4*(x^2 + 1)^2)"),
        ("INT(x^5/(2 + 3*x^2)^4, x)", "x^6/(12*(3*x^2 + 2)^3)"),
        ("INT(x^4/(2*x + 2)^6, x)", "x^5/(320*(x + 1)^5)"),
        ("INT(x^3/(1 + x)^6, x)", "x^4*(x + 5)/(20*(x + 1)^5)"),
        ("INT(x^4/(1 + b*x)^6, x)", "x^5/(5*(b*x + 1)^5)"),
        # The result depends on the function, not on how it's written.
        (
            "INT(x^4/(x^6 + 6*x^5 + 15*x^4 + 20*x^3 + 15*x^2 + 6*x + 1), x)",
            "x^5/(5*(x + 1)^5)",
        ),
        ("INT(3*x^4*(x + 2)/((x + 2)*(x + 1)^6), x)", "3*x^5/(5*(x + 1)^5)"),
        # The constant of integration doesn't affect definite integrals.
        ("INT(x^4/(1 + x)^6, x, 0, t)", "IF(t <= -1, -inf, t^5/(5*(t + 1)^5))"),
        ("INT(x^4/(1 + x)^6, x, 0, 1)", "1/160"),
        ("INT(x^4/(1 + x)^6, x, 0, inf)", "1/5"),
        ("INT(x^4/(1 + x)^6, x, -2, 1)", "inf"),
        ("INT(x^4/(1 + x)^6, x, -1, 0)", "inf"),
        ("INT(x^3/(1 + x^2)^3, x, 0, inf)", "1/4"),
        ("INT(x^4/(1 + b*x)^6, x, 0, 1)", "IF(b <= -1, inf, 1/(5*(b + 1)^5))"),
    ],
)
def test_the_rational_part_is_over_factors_and_vanishes_at_zero_where_shorter(
    text, expected
):
    """The rational part of a rational antiderivative is written over powers of the
    denominator's factors, with the constant that makes it zero at zero when that
    shortens its numerator.

    This isn't done when the denominator may vanish at zero for some parameter value,
    as `a + b*x` does at `a = 0`, since the constant would add a pole there."""
    assert simp(text) == expected


@pytest.mark.parametrize(
    "text, rational, longest",
    [
        ("INT(1/(x^6 + 16)^2, x)", " + x/(96*(x^6 + 16))", 270),
        (
            "INT(1/(x^6 + 16)^3, x)",
            " + x*(11*x^6 + 272)/(18432*(x^6 + 16)^2)",
            314,
        ),
        ("INT(1/(x^6 + 2)^2, x)", " + x/(12*(x^6 + 2))", 229),
    ],
)
def test_a_factored_rational_part_does_not_put_the_answer_over_one_denominator(
    text, rational, longest
):
    """The rational part stands beside the logarithms and arctangents as a term of its own:
    over one denominator with them, the answer would be twice as long."""
    answer = simp(text)
    assert answer.endswith(rational)
    assert len(answer) <= longest


def test_an_antiderivative_is_written_with_no_constant_added():
    """Derive prints the antiderivative with no constant added.

    For the root of the quadratic formula integrated over its middle coefficient,
    Derive answers

        b*(SQRT(b^2 - 4*a*c) - b)/(4*a) - c*LN(SQRT(b^2 - 4*a*c) + b)

    while sympy's answer has `LN(2*b + 2*SQRT(b^2 - 4*a*c))`, differing by the
    constant `c*LN(2)`. We match Derive exactly.
    """
    answer = simp("INT((SQRT(b^2 - 4*a*c) - b)/(2*a), b)")
    assert answer == "b*(SQRT(b^2 - 4*a*c) - b)/(4*a) - c*LN(SQRT(b^2 - 4*a*c) + b)"


def test_no_constant_is_left_by_hyperbolics_written_as_exponentials():
    """Sympy's answers have `#e^(-x)*SINH(x)` or `-#e^(-x)*COSH(x)`, depending on the
    hash seed, each a constant away from what the exponentials print."""
    assert simp("INT(#e^(-x)*COSH(x)/2, x)") == "x/4 - #e^(-2*x)/8"
    assert simp("INT(#e^x*SINH(x), x)") == "#e^(2*x)/4 - x/2"


def test_a_case_split_over_one_antiderivative_is_no_split():
    """Sympy splits cases where its table has two forms of one function.

    Both come back as an `ATAN` for positive parameter and a pair of logarithms
    otherwise. The cases differ only by a constant, so the split is pointless, and
    Derive prints the `ATAN` for every parameter.
    """
    assert simp("INT(1/(x^2 + a), x)") == "ATAN(x/SQRT(a))/SQRT(a)"
    assert simp("INT(x^2/(x^2 + a), x)") == "x - SQRT(a)*ATAN(x/SQRT(a))"


def test_an_inverse_hyperbolic_does_not_win_a_split_by_being_shorter():
    """Derive prints no inverse hyperbolics in an antiderivative.

    It writes them as logarithms, e.g. `ASINH(x)` simplifies to
    `LN(SQRT(x^2 + 1) + x)`. Sympy's cases here are an `ASINH` for nonzero `a` and the
    logarithm otherwise. The `ASINH` is shorter, but we answer with the logarithm, as
    Derive does.
    """
    assert simp("INT(SQRT(x^2 + a^2), x)") == (
        "a^2*LN(SQRT(x^2 + a^2) + x)/2 + x*SQRT(x^2 + a^2)/2"
    )


@pytest.mark.parametrize(
    "text, expected",
    [
        ("INT(x^n, x)", "(x^(n + 1) - 1)/(n + 1)"),
        ("INT(x^n, x, 1, 2)", "(2^(n + 1) - 1)/(n + 1)"),
    ],
)
def test_an_antiderivative_is_continuous_in_its_parameters(text, expected):
    """Sympy splits `INT(x^n, x)` into `x^(n + 1)/(n + 1)` and `LN(x)` at `n = -1`.

    Derive prints `(x^(n + 1) - 1)/(n + 1)`, choosing the constant so that the limit
    at `n = -1` is `LN(x)`, which makes it valid for every `n`. The integrand is
    analytic in `n`, so the integral from a fixed point is too; the pole in sympy's
    formula was only in the constant. The answers match Derive exactly.
    """
    assert simp(text) == expected


@pytest.mark.parametrize(
    "declaration, text, expected",
    [
        # Glynn, "Exploring Math from Algebra to Calculus with Derive", p. 114: "If we
        # declare n to be positive ... we get the usual answer".
        ("n :epsilon Real (0, inf)", "INT(x^n, x)", "x^(n + 1)/(n + 1)"),
        ("n :epsilon Integer [0, inf)", "INT(x^n, x)", "x^(n + 1)/(n + 1)"),
        ("a :epsilon Real (0, inf)", "INT(a^x, x)", "(a^x - 1)/LN(a)"),
        (
            "a :epsilon Real (0, inf)",
            "INT(x^2*COS(a*x^3 + b), x)",
            "SIN(a*x^3 + b)/(3*a)",
        ),
    ],
)
def test_no_constant_is_added_for_a_pole_the_domain_excludes(
    declaration, text, expected
):
    """The constant that makes `INT(x^n, x)` continuous at `n = -1` is only needed
    where `n` can be -1. `INT(a^x, x)` keeps its constant, since a positive `a` can
    still be 1."""
    assert simp(text, declared(declaration)) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("INT(1/(1 - a*z), a)", "-LN(1 - a*z)/z"),
        ("INT(1/(z^2*x^4 - 1), z)", "(LN(1/x^2 - z) - LN(1/x^2 + z))/(2*x^2)"),
        ("INT(1/COS(a*x), x)", "LN((SIN(a*x) + 1)/(1 - SIN(a*x)))/(2*a)"),
    ],
)
def test_a_logarithm_is_made_continuous_without_an_imaginary_constant(text, expected):
    """Sympy's `-LN(a*z - 1)/z` is `LN(-1)/z` at `z = 0`, so made continuous there as
    written it carries a `#i*pi/z` term. Over the negated argument, real where the
    integrand is, no constant is needed."""
    assert simp(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("INT(x^2*COS(a*x^3 + b), x)", "(SIN(a*x^3 + b) - SIN(b))/(3*a)"),
    ],
)
def test_the_constant_is_chosen_for_every_parameter_not_only_the_exponential(
    text, expected
):
    """Derive chooses such a constant only where its tables happen to.

    Its `INT(SINH(a*x), x)` has the `-1/a` because it goes through `#e^(a*x)`, but
    its `INT(SIN(a*x), x)` is `-COS(a*x)/a`, needlessly undefined at `a = 0`. We apply
    the rule to every parameter, so our answers differ from Derive's by a constant and
    also hold where Derive's don't: `(1 - COS(a*x))/a` is `0` at `a = 0`, the integral
    of `SIN(0)`.
    """
    assert simp(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        # Continuous at `n = -1`, where the limit is `LN(x)^2/2`; the pole at
        # `(n + 1)^2` is only in the constant.
        (
            "INT(x^n*LN(x), x)",
            "x^(n + 1)*LN(x)/(n + 1) - x^(n + 1)/(n^2 + 2*n + 1) + 1/(n + 1)^2",
        ),
        # An incomplete gamma function, which the notation can't express.
        ("INT(x^n*#e^x, x)", "INT(x^n*#e^x, x)"),
    ],
)
def test_a_parametric_antiderivative_is_the_generic_case(text, expected):
    """Sympy splits these on parameter values where the generic formula fails, such
    as `a^2 + b^2 = 0`, `a = b`, or `n = -1`. Those are measure-zero cases, so we
    print the generic case, made continuous by the choice of constant where possible."""
    assert simp(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        # The integrand itself is singular at `a = 0`.
        ("INT(1/(a*x), x)", "LN(x)/a"),
        # A branch point rather than a pole, with no Laurent series.
        ("INT(1/(x^2 + a^2), x)", "ATAN(x/a)/a"),
        ("INT(x/(a^2 + b^2*x^4), x)", "ATAN(b*x^2/a)/(2*a*b)"),
    ],
)
def test_a_pole_the_integrand_owns_is_left_in_the_antiderivative(text, expected):
    """Only a constant of integration may be removed.

    The principal part of `LN(x)/a` at `a = 0` is `LN(x)/a` itself, which isn't a
    constant, and `ATAN(x/a)` has no Laurent expansion, so both answers are unchanged.
    """
    assert simp(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("INT(SIN(a*x)^2/x, x)", "LN(2*a*x)/2 - CI(2*a*x)/2"),
        ("INT((COS(a*x) - COS(b*x))/x, x)", "-LN(a*x) + LN(b*x) + CI(a*x) - CI(b*x)"),
        ("INT((#e^(a*x) - 1)/x, x)", "EI(a*x) - LN(ABS(a*x))"),
    ],
)
def test_an_antiderivative_is_continuous_where_the_integrand_is_regular(text, expected):
    """For negative `a`, `LN(x)` and `CI(2*a*x)` pick up their imaginary parts on
    opposite sides of zero, so `LN(x)/2 - CI(2*a*x)/2` jumps there. Taking the
    logarithm of the `CI`'s argument keeps them on the same side."""
    assert simp(text) == expected


@pytest.mark.parametrize(
    "text, values",
    [
        ("INT(1/(2 + SIN(x)), x)", {}),
        ("INT(1/(b + c*COS(x)), x)", {"b": 2, "c": 1}),
        ("INT(1/(b + c*COS(x)), x)", {"b": -2, "c": 1}),
        ("INT(1/(b + c*SIN(x))^2, x)", {"b": -3, "c": 2}),
        ("INT(1/(b^2 - c^2*COS(x)^2), x)", {"b": 2, "c": 1}),
        ("INT(1/(SIN(x)^4 + COS(x)^4), x)", {}),
    ],
)
def test_a_trigonometric_antiderivative_is_continuous_where_the_tangent_jumps(
    text, values
):
    # TAN(x/2) jumps at pi and TAN(x) at pi/2, where these integrands are regular.
    answer = to_sympy(parse_expression(simp(text), ParseState()).node)
    symbols = {symbol.name: symbol for symbol in answer.free_symbols}
    answer = answer.subs({symbols[name]: value for name, value in values.items()})
    x = symbols["x"]
    for point in (sp.pi / 2, sp.pi, 3 * sp.pi):
        below = complex(answer.subs(x, point - sp.Rational(1, 10**6)).evalf(30))
        above = complex(answer.subs(x, point + sp.Rational(1, 10**6)).evalf(30))
        assert abs(above - below) < 1e-4


def test_an_antiderivative_is_written_in_radicals_where_the_roots_are_known():
    """The sum over the roots is written out whenever the roots can be found.

    Each conjugate pair gives a logarithm and an arctangent, and each real root a
    logarithm, as Derive writes all three. Sympy 1.14 silently drops the two pairs
    with cube roots in their coordinates from its real-form conversion, returning
    only the arctangent in `2^(1/3)*x/2`, a third of the answer, for `1/(x^6 + 16)`.
    `engine.rational` produces the full answer, and also finds the quintic's roots,
    which sympy left as a `ROOT_SUM`. The last answer is written in cosines and sines
    of `pi/7`, the seventh roots of unity.
    """
    assert simp("INT(1/(x^6 + 16), x)") == (
        "2^(2/3)*ATAN(2^(1/3)*x/2)/48 + 2^(2/3)*ATAN(2^(1/3)*x - SQRT(3))/96"
        " + 2^(2/3)*ATAN(2^(1/3)*x + SQRT(3))/96 - SQRT(3)*2^(2/3)*LN(x^2"
        " - SQRT(3)*2^(2/3)*x + 2*2^(1/3))/192 + SQRT(3)*2^(2/3)*LN(x^2"
        " + SQRT(3)*2^(2/3)*x + 2*2^(1/3))/192"
    )
    assert simp("INT(1/(x^5 + 16), x)") == (
        "SQRT(5 - SQRT(5))*2^(3/10)*ATAN(SQRT(SQRT(5) + 5)*400000^(1/10)*x/10"
        " - SQRT(5)*SQRT(2*SQRT(5) + 5)/5)/80 + SQRT(SQRT(5)"
        " + 5)*2^(3/10)*ATAN(SQRT(5 - SQRT(5))*400000^(1/10)*x/10 + SQRT(5)*SQRT(5"
        " - 2*SQRT(5))/5)/80 + 2^(4/5)*(SQRT(5) - 1)*LN(2*x^2"
        " + 2^(4/5)*(SQRT(5) - 1)*x + 4*2^(3/5))/320 - 2^(4/5)*(SQRT(5) + 1)"
        "*LN(2*x^2 - 2^(4/5)*(SQRT(5) + 1)*x + 4*2^(3/5))/320"
        " + 2^(4/5)*(2*LN(x + 2^(4/5)) + LN(2))/160"
    )
    assert simp("INT(1/(x^7 + 1), x)") == (
        # 2*SIN(pi/7)*COS(pi/7) is COS(3*pi/14).
        "2*COS(3*pi/14)*ATAN((x + SIN(3*pi/14))/COS(3*pi/14))/7 "
        "+ 2*COS(pi/14)*ATAN((x - SIN(pi/14))/COS(pi/14))/7 "
        "+ 2*SIN(pi/7)*ATAN((x - COS(pi/7))/SIN(pi/7))/7 "
        "- COS(pi/7)*LN(x^2 - 2*COS(pi/7)*x + 1)/7 "
        "+ SIN(3*pi/14)*LN(x^2 + 2*SIN(3*pi/14)*x + 1)/7 "
        "- SIN(pi/14)*LN(x^2 - 2*SIN(pi/14)*x + 1)/7 + LN(x + 1)/7"
    )


def test_a_root_is_paired_only_with_a_lone_conjugate_by_value():
    t = sp.Symbol("t")
    found = list(sp.roots(sp.Poly(16777216 * t**8 + 1, t)))
    root, others = found[0], found[1:]
    mate = rational._conjugate_by_value(root, others)
    assert mate in others
    assert abs(complex(sp.N(mate - sp.conjugate(root), 30))) < 1e-25
    # Two roots within the tolerance of the conjugate: neither is taken.
    near = mate + sp.Rational(1, 10**25)
    assert rational._conjugate_by_value(root, [*others, near]) is None
    # A real root has no conjugate to pair with.
    assert rational._conjugate_by_value(sp.sqrt(2), [-sp.sqrt(2)]) is None


def test_logarithms_are_proved_to_vary_by_their_derivative_at_a_point():
    """The logarithms of an antiderivative are kept unless they sum to a constant. That
    they don't is proved by a value of their derivative that an enclosure shows nonzero,
    at numbers the symbols may take; a derivative it shows nothing of is undecided."""
    x, a = sp.symbols("x a", real=True)
    n = sp.Symbol("n", integer=True)
    assert form._nonzero_somewhere(sp.diff(sp.log(x + a) - sp.log(x - a), x))
    assert form._nonzero_somewhere(sp.cos(sp.pi / 9) / (x**2 + 1) - 1 / (x + a))
    # A constant sum: the derivative is zero everywhere.
    assert not form._nonzero_somewhere(sp.diff(sp.log(x**2) / 2 - sp.log(x), x))
    # Zero at every integer, though not at the fractions between them.
    assert form._nonzero_somewhere(sp.sin(sp.pi * a / 2) * sp.cos(sp.pi * a / 2))
    assert not form._nonzero_somewhere(sp.sin(sp.pi * n / 2) * sp.cos(sp.pi * n / 2))
    # A pole at the point tried, and a value that isn't real.
    assert not form._nonzero_somewhere(sp.diff(sp.log(7 * x - 3) + sp.log(x), x))
    assert not form._nonzero_somewhere(1 / (x + sp.I))


def test_plain_logarithms_beside_a_rational_part_are_not_searched_for_a_shorter_form(
    monkeypatch,
):
    """Sympy's manual rules take seconds over a rational integrand whose answer has
    plain logarithms beside a rational part, and only take it apart into partial
    fractions, so such an answer isn't offered to them. An answer that is logarithms
    alone is: they join them into one."""
    offered = []
    rules = form._by_the_manual_rules

    def recorded(head, *rest):
        offered.append(head)
        return rules(head, *rest)

    monkeypatch.setattr(form, "_by_the_manual_rules", recorded)
    indefinite._integral.cache_clear()
    assert simp("INT(1/(x*(a^2 - x^2)^2), x)") == (
        "-LN(x^2 - a^2)/(2*a^4) + LN(x)/a^4 - 1/(2*a^2*(x^2 - a^2))"
    )
    assert not offered
    assert simp("INT(1/(x*(a^2 - x^2)), x)") == "-LN(1 - a^2/x^2)/(2*a^2)"
    assert len(offered) == 1


def test_an_answer_the_manual_rules_can_shorten_is_offered_to_them():
    """An answer is kept from the manual rules only where its logarithms are of plain
    polynomials and the rest of it is rational. They shorten one with an arc tangent,
    as that of `INT(1/((x^2 + 1)^2*(x + a)), x)`, one whose logarithms the rational
    integrator wrote over a quotient of parameters, and one of an integrand with a
    factor in the parameters, which they leave in front."""
    x, a, b = sp.symbols("x a b", real=True)
    log, atan = sp.log, sp.atan
    plain = log(x) / a**4 - log(x**2 - a**2) / (2 * a**4)
    assert form._plainly_rational(
        plain - 1 / (2 * a**2 * (x**2 - a**2)), 1 / (x * (a**2 - x**2) ** 2), x
    )
    assert not form._plainly_rational(
        log(x) / a**2 - log(x**2 - a**2) / (2 * a**2), 1 / (x * (a**2 - x**2)), x
    )
    assert not form._plainly_rational(
        a * (a**2 + 3) * atan(x) / (2 * (a**2 + 1) ** 2)
        + (2 * log(x + a) - log(x**2 + 1)) / (2 * (a**2 + 1) ** 2)
        + (a * x + 1) / (2 * (a**2 + 1) * (x**2 + 1)),
        1 / ((x**2 + 1) ** 2 * (x + a)),
        x,
    )
    assert not form._plainly_rational(
        1 / (a * b * x + b**2) + (log(x) - log(x + b / a)) / b**2,
        1 / (x * (a * x + b) ** 2),
        x,
    )
    assert not form._plainly_rational(
        (2 * a + 2) * (log(x + 1) - log(x)) - (a + 1) * (2 * x + 1) / (x * (x + 1)),
        (a + 1) / (x**2 * (x + 1) ** 2),
        x,
    )


def test_the_manual_rules_search_an_integrand_once_in_a_command(monkeypatch):
    """Sympy runs its manual rules on what its other methods leave each time it is asked
    for an integral, and it is asked by the bounded methods and again by the full ones.
    The rules' answer is remembered, so they search an integrand once."""
    searched = []
    rules = indefinite._sympy_manualintegrate

    def recorded(integrand, variable):
        searched.append((integrand, variable))
        return rules(integrand, variable)

    monkeypatch.setattr(indefinite, "_sympy_manualintegrate", recorded)
    indefinite._integral.cache_clear()
    assert simp("INT(x^n*#e^x, x)") == "INT(x^n*#e^x, x)"
    assert searched
    assert len(searched) == len(set(searched))


def test_the_manual_rules_start_each_search_afresh():
    """Sympy's manual rules give up on an integrand they meet while integrating it, and
    on one taken apart by parts too often, by records they empty only as a search ends.
    A search that raised or was interrupted leaves them, and the next would give up on
    what they hold; each search starts with them empty."""
    x = sp.Symbol("x", real=True)
    integrand = sp.exp(x) * sp.sin(x)
    being_integrated, _ = indefinite._SEARCHING
    being_integrated[integrand.xreplace({x: sympy_manual._cache_dummy})] = None
    assert indefinite._sympy_manualintegrate(integrand, x) == sp.Integral(integrand, x)
    indefinite._MANUAL.clear()
    assert sympy_manual.manualintegrate(integrand, x) == (
        sp.exp(x) * sp.sin(x) / 2 - sp.exp(x) * sp.cos(x) / 2
    )
    assert not any(indefinite._SEARCHING)


def test_the_manual_rules_search_an_integrand_once_whichever_dummy_it_is_over(
    monkeypatch,
):
    """Sympy integrates a definite integral over a dummy it makes anew at each call, so
    the bounded methods and the Meijer G route search one integrand over two. The first
    dummy of its assumptions stands in for the later ones, and the answer is written
    back over the dummy asked for."""
    searched = []
    rules = indefinite._sympy_manualintegrate

    def recorded(integrand, variable):
        searched.append((integrand, variable))
        return rules(integrand, variable)

    monkeypatch.setattr(indefinite, "_sympy_manualintegrate", recorded)
    assert simp("0") == "0"  # A command starts, with nothing remembered.
    first, second = sp.Dummy(positive=True), sp.Dummy(positive=True)
    answer = indefinite._by_the_manual_rules_once(first * sp.exp(first), first)
    again = indefinite._by_the_manual_rules_once(second * sp.exp(second), second)
    assert searched == [(first * sp.exp(first), first)]
    assert answer == first * sp.exp(first) - sp.exp(first)
    assert again == second * sp.exp(second) - sp.exp(second)
    # A dummy of other assumptions, or of a name, is searched over on its own.
    plain, named = sp.Dummy(), sp.Dummy("x", positive=True)
    for variable in (plain, named):
        integrand = variable * sp.exp(variable)
        found = indefinite._by_the_manual_rules_once(integrand, variable)
        assert found == integrand - sp.exp(variable)
    assert [variable for _, variable in searched] == [first, plain, named]
    # So is one whose integrand holds the stand-in as a parameter.
    assert indefinite._by_the_manual_rules_once(first * second, second) == (
        first * second**2 / 2
    )
    assert searched[-1] == (first * second, second)
    # Another command has no stand-in yet.
    assert simp("0") == "0"
    indefinite._by_the_manual_rules_once(second * sp.exp(second), second)
    assert searched[-1] == (second * sp.exp(second), second)


def test_a_command_searches_no_integrand_again_over_another_dummy(monkeypatch):
    """`INT(#e^(-x^2)/x, x, 1, a)` is asked whether the manual rules reach it for each
    integral it is split into, over a dummy made for the question: they search once."""
    searched = []
    rules = indefinite._sympy_manualintegrate

    def recorded(integrand, variable):
        if isinstance(variable, sp.Dummy):
            kind = (variable.name, tuple(sorted(variable.assumptions0.items())))
            searched.append((integrand.xreplace({variable: sp.Symbol("v")}), kind))
        return rules(integrand, variable)

    monkeypatch.setattr(indefinite, "_sympy_manualintegrate", recorded)
    indefinite._integral.cache_clear()
    indefinite.within_reach.cache_clear()
    assert simp("INT(#e^(-x^2)/x, x, 1, a)") == (
        "IF(a < 0, ?, IF(a = 0, -inf, INT(#e^(-x^2)/x, x, 1, a)))"
    )
    assert searched
    assert len(searched) == len(set(searched))


def test_a_split_asked_again_at_one_threshold_writes_its_sides_as_before(monkeypatch):
    """An integral split at a threshold of a parameter, and then again with the sides
    that have no answer left standing, asks for the same integrals both times: the
    distance from the threshold is one dummy, so the second split is answered from
    memory."""
    x, n = sp.Symbol("x", real=True), sp.Symbol("n", real=True)
    head = sp.Integral(x**n, (x, 0, 1))
    asked = []
    integral = indefinite.integral

    def recorded(side):
        asked.append(side)
        return integral(side)

    monkeypatch.setattr(indefinite, "integral", recorded)
    whole = definite._on_each_side(head, n, n + 1)
    first = list(asked)
    assert len(first) == 3
    assert definite._on_each_side(head, n, n + 1, True) == whole
    assert asked[3:] == first
    # Another threshold, and another command, has a dummy of its own. (The third side
    # is at the threshold, and has none.)
    definite._on_each_side(head, n, n)
    assert not set(asked[6:]) & set(first)
    assert simp("0") == "0"
    definite._on_each_side(head, n, n + 1)
    assert not set(asked[-3:-1]) & set(first)


def test_a_partial_split_can_answer_only_at_the_threshold(monkeypatch):
    x, n = sp.symbols("x n", real=True)
    head = sp.Integral(sp.exp(n * x**3), (x, 0, 1))

    def constant_only(integral):
        return sp.S.One if integral.function == 1 else integral

    monkeypatch.setattr(indefinite, "integral", constant_only)
    assert definite._on_each_side(head, n, n, partial=True) == sp.Piecewise(
        (head, sp.Ne(n, 0)), (1, True)
    )


def test_an_integral_left_standing_over_a_positive_variable_is_not_asked_its_parity(
    monkeypatch,
):
    """Where sympy finds nothing for an even integrand over a positive variable, the
    integral it returns is no answer, and whether it is odd (a simplification that can
    take as long as the search) is not asked."""
    x = sp.Symbol("x", real=True)
    integrand = sp.sqrt(x**2 + 1) * sp.cos(x) ** 2

    def odd(expression, variable):
        raise AssertionError(f"asked the parity of {expression}")

    monkeypatch.setattr(indefinite, "_odd", odd)
    monkeypatch.setattr(sp.Integral, "doit", lambda self, **hints: self)
    assert by_a_positive_substitution(integrand, x) is None


@pytest.mark.parametrize(
    "text, expected",
    [
        (
            "INT(1/(x*(a*x + b)*(c*x + d)), x)",
            "LN(x)/(b*d) - a*LN(a*x + b)/(b*(a*d - b*c)) "
            "+ c*LN(c*x + d)/(d*(a*d - b*c))",
        ),
        (
            "INT(1/(x^2*(x - 1)*(x - a)), x)",
            "(a + 1)*LN(x)/a^2 - 1/(a*x) + LN(x - a)/(a^2*(a - 1)) - LN(x - 1)/(a - 1)",
        ),
        (
            "INT(1/(x*(x^2 + a^2)*(x + b)), x)",
            "LN(x)/(a^2*b) - ATAN(x/ABS(a))/((a^2 + b^2)*ABS(a)) "
            "- b*LN(x^2 + a^2)/(2*a^2*(a^2 + b^2)) - LN(x + b)/(b*(a^2 + b^2))",
        ),
        # A quadratic of real roots has a logarithm for each, as it has by itself.
        (
            "INT(1/((x - a)*(x^2 - 2)), x)",
            "-(2*LN(x^2 - 2) + SQRT(2)*a*LN(x - SQRT(2)) - SQRT(2)*a*LN(x + SQRT(2)) "
            "- 4*LN(x - a))/(4*(a^2 - 2))",
        ),
    ],
)
def test_a_denominator_of_several_parametric_factors_is_integrated_factor_by_factor(
    text, expected
):
    """Factors with parameters, other than two simple linear ones, are integrated
    as partial fractions, each a logarithm, or a logarithm and an arctangent, as
    the tables write them. Sympy's logarithmic part finds the residues as the roots of
    one polynomial in the parameters, which can take minutes. The exact derivative
    check below covers three independent linear factors."""
    assert simp(text) == expected


def test_a_quadratic_of_real_roots_beside_a_parametric_factor_is_written_by_them():
    """A quadratic factor whose roots are proved real has a logarithm for each beside
    a factor with a parameter, as its integral has by itself, whether its discriminant
    is a rational, another number, or positive by a declared domain. A parameter under
    a root in the denominator is no factor to count."""
    assert simp("INT(1/((x - a)*(x^2 - pi)), x)") == (
        "-(SQRT(pi)*LN(x^2 - pi) + a*LN(x - SQRT(pi)) - a*LN(x + SQRT(pi)) "
        "- 2*SQRT(pi)*LN(x - a))/(2*SQRT(pi)*(a^2 - pi))"
    )
    positive = declared("a :epsilon Real (0, inf)")
    assert simp("INT(1/(x^2 - a), x)", positive) == (
        "(LN(x - SQRT(a)) - LN(x + SQRT(a)))/(2*SQRT(a))"
    )
    assert simp("INT(1/((x - b)*(x^2 - a)), x)", positive) == (
        "(SQRT(a)*LN(x^2 - a) - 2*SQRT(a)*LN(x - b) + b*LN(x - SQRT(a)) "
        "- b*LN(x + SQRT(a)))/(2*SQRT(a)*(a - b^2))"
    )
    # `SQRT(a)` beside `x^2 - a` is no second factor: the quadratic is the whole
    # denominator, and is integrated as it is by itself, without `SQRT(-a)`.
    assert simp("INT(1/((x - SQRT(a))*(x^2 - a)), x)") == (
        "(LN(x + SQRT(a)) - LN(x - SQRT(a)))/(4*a) - 1/(2*SQRT(a)*(x - SQRT(a)))"
    )


def test_partial_fractions_over_parametric_factors_need_no_resultant(monkeypatch):
    """The factor-by-factor integral differentiates back to the integrand exactly, and
    is found without `ratint_logpart`. That is asked only for a quadratic of real
    numeric roots, by itself, and for the whole of a denominator of two simple linear
    factors, of factors without parameters, or with a factor beyond a quadratic."""
    x, a, b, c = sp.symbols("x a b c", real=True)
    asked = []
    logpart = rational.ratint_logpart

    def refused(numerator, denominator, *rest):
        raise AssertionError(f"asked the logarithmic part over {denominator}")

    def recorded(numerator, denominator, *rest):
        asked.append(denominator.as_expr())
        return logpart(numerator, denominator, *rest)

    def proved(integrand):
        found = rational._antiderivative(integrand, x)
        assert not found.has(sp.RootSum)
        assert sp.radsimp(sp.cancel(sp.diff(found, x) - integrand)) == 0

    monkeypatch.setattr(rational, "ratint_logpart", refused)
    proved((x**2 + 1) / ((b + c * x) * (a**2 - x**2)))
    proved(1 / ((b + c * x) * (a**2 + x**2)))
    proved(1 / ((x - a) * (x - b) * (x - c)))
    proved(1 / ((x - a) * (x - b) * (x**2 + 1)))
    proved(1 / (x**2 * (x - 1) ** 2 * (x - a)))
    proved(1 / (x**3 * (a * x + b)**3))
    monkeypatch.setattr(rational, "ratint_logpart", recorded)
    wholes = [(x - a) * (x - b), (x - 1) * (x - 2) * (x - 3)]
    for whole in wholes:
        proved(1 / whole)
    # A quadratic proved to have real roots, by itself: by its numbers, by an
    # enclosure of them, or by what is known of its parameters.
    positive = sp.Symbol("p", positive=True)
    for quadratic in (x**2 - 2, x**2 - sp.pi, x**2 - positive):
        proved(1 / ((x - a) * quadratic))
        wholes.append(quadratic)
    assert [sp.expand(over) for over in asked] == [sp.expand(over) for over in wholes]
    one, beyond = sp.Poly(1, x), sp.Poly((x - a) * (x**3 + 2), x)
    assert rational._over_each_factor(one, beyond, x) is None


def test_an_antiderivative_pairs_roots_whose_radicals_are_written_apart():
    """The roots of `16777216*t^8 + 1` each come back in a different radical form, so
    no root's conjugate is written as the conjugate of its expression. Pairs are found
    by numeric value, and each is written using the shorter of its two roots. Left as
    a `ROOT_SUM`, the definite integral would fall to sympy, which loses roots and
    answers 0 from 0 to 1.
    """
    assert simp("INT(1/(x^8 + 1), x)") == (
        "-SQRT(2 - SQRT(2))*ATAN(-SQRT(2)*SQRT(SQRT(2) + 2)*x + SQRT(2) + 1)/8"
        " + SQRT(2 - SQRT(2))*ATAN(SQRT(2)*SQRT(SQRT(2) + 2)*x + SQRT(2) + 1)/8"
        " + SQRT(SQRT(2) + 2)*ATAN(SQRT(2)*SQRT(2 - SQRT(2))*x + SQRT(2) - 1)/8"
        " + SQRT(SQRT(2) + 2)*ATAN(SQRT(2)*SQRT(2 - SQRT(2))*x - SQRT(2) + 1)/8"
        " - SQRT(2 - SQRT(2))*LN(x^2 - SQRT(2 - SQRT(2))*x + 1)/16 + SQRT(2"
        " - SQRT(2))*LN(x^2 + SQRT(2 - SQRT(2))*x + 1)/16 - SQRT(SQRT(2)"
        " + 2)*LN(x^2 - SQRT(SQRT(2) + 2)*x + 1)/16 + SQRT(SQRT(2) + 2)*LN(x^2"
        " + SQRT(SQRT(2) + 2)*x + 1)/16"
    )
    between = to_sympy(parse_expression(simp("INT(1/(x^8 + 1), x, 0, 1)"), ParseState()).node)
    assert abs(float(between.evalf(30)) - 0.924651705775538) < 1e-12
    # Over the tenth roots of unity, sympy kept only the pair on the imaginary axis and
    # answered `pi/10`.
    assert simp("INT(1/(x^10 + 1), x, 0, inf)") == "pi*(SQRT(5) + 1)/10"


def test_a_rational_function_with_square_roots_in_its_coefficients_is_integrated():
    """Over the field `SQRT(2)` generates, the numerator cancels a quadratic factor of
    `t^4 + 8*t^3 + 2*t^2 - 8*t + 1`, and the logarithms are over the roots of the other.
    Computed with `SQRT(2)` as an unknown, the coefficients swell to thousands of digits
    and sympy doesn't finish in ten minutes."""
    integrand = (
        "-16*t*((SQRT(2) + 1)*t^4 + 2*SQRT(2)*t^3 - 2*SQRT(2)*t^2 - 2*SQRT(2)*t"
        " + SQRT(2) - 1)/((t^2 + 1)^2*(t^4 + 8*t^3 + 2*t^2 - 8*t + 1))"
    )
    assert simp(f"INT({integrand}, t)") == (
        "-2*ATAN(t) - SQRT(3)*LN(t + SQRT(6) + SQRT(3) + SQRT(2) + 2)/3"
        " + SQRT(3)*LN(t + SQRT(2) - SQRT(3) - SQRT(6) + 2)/3"
        " + 2*SQRT(2)*(t + 1)/(t^2 + 1)"
    )
    answer = simp(f"INT({integrand}, t, 1 - SQRT(2), 0)")
    value = to_sympy(parse_expression(answer, ParseState()).node)
    assert not value.has(sp.Integral, sp.I)
    assert abs(float(value.evalf(30)) - 0.347220376366135) < 1e-12


@pytest.mark.parametrize("n", [7, 9])
def test_an_integral_of_a_rational_function_converging_at_infinity_is_finite(n):
    """The logarithms in the antiderivative of `1/(x^n + 1)` grow as `LN(x)` with
    coefficients that sum to zero only via identities of cosines of multiples of
    `pi/n`, so the naive limit at `inf` is `inf`. From 0 the integral is the beta
    integral `pi/(n*SIN(pi/n))`; from 1 it is the antiderivative's limit."""
    assert simp(f"INT(1/(x^{n} + 1), x, 0, inf)") == f"pi/({n}*SIN(pi/{n}))"
    answer = simp(f"INT(1/(x^{n} + 1), x, 1, inf)")
    value = to_sympy(parse_expression(answer, ParseState()).node)
    expected = mpmath.quad(lambda x: 1 / (x**n + 1), [1, mpmath.inf])
    assert abs(float(value.evalf(30)) - float(expected)) < 1e-12


@pytest.mark.parametrize(
    "text, expected",
    [
        ("INT(x/(x^7 + 1), x, 0, inf)", "pi/(7*COS(3*pi/14))"),
        ("INT(x^2/(2*x^4 + 8), x, 0, inf)", "pi/8"),
        ("INT(1/(-x^3 - 8), x, 0, inf)", "-SQRT(3)*pi/18"),
        # Divergent at infinity, so not by the rule.
        ("INT(x^6/(x^7 + 1), x, 0, inf)", "inf"),
    ],
)
def test_a_power_over_a_binomial_from_zero_to_infinity_is_a_beta_integral(
    text, expected
):
    """`INT(x^m/(a*x^n + b), x, 0, inf)` is
    `pi*(b/a)^((m + 1)/n)/(n*b*SIN((m + 1)*pi/n))` for `a` and `b` of one sign and
    `-1 < m < n - 1`."""
    assert simp(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("INT(1/x, x, 1, x)", "LN(x)"),
        ("INT(1/(y^2 + 1), y, 0, y/x)", "ATAN(y/x)"),
        # With another variable it is a definite integral, which doesn't exist across
        # the pole.
        ("INT(1/t, t, 1, x)", "IF(x < 0, ?, LN(x))"),
    ],
)
def test_an_integral_of_a_rational_function_up_to_its_own_variable_is_valued(
    text, expected
):
    """A limit containing the integration variable evaluates the antiderivative there,
    as Derive's utility files use it; the bound variable is distinct from the one in the
    limit."""
    assert simp(text) == expected


@pytest.mark.parametrize(
    "text, expected, value",
    [
        (
            "INT(1/(x^5 + x + 1), x, 0, 1)",
            (
                "ROOT_SUM(t^3 - t^2 + 1, t, LN(-t)/(-5*t^2 + 5*t + 4)) + 5*SQRT(3)*pi/126 "
                "- ROOT_SUM(t^3 - t^2 + 1, t, LN(1 - t)/(-5*t^2 + 5*t + 4)) - LN(3)/14"
            ),
            "0.6538920078155",
        ),
        (
            "INT(1/(x^4 + x + 1), x, 0, inf)",
            "-ROOT_SUM(t^4 + t + 1, t, LN(-t)/(4*t^3 + 1))",
            "0.8358775918431",
        ),
        # At `-inf` each logarithm tends to `LN(-1)` from one side of the cut or the
        # other, so the integral stays.
        ("INT(1/(x^4 + x + 1), x, -inf, inf)", "INT(1/(x^4 + x + 1), x, -inf, inf)", None),
    ],
)
def test_an_integral_of_a_rational_function_over_a_root_sum_is_taken_at_its_ends(
    text, expected, value
):
    """When not all roots are found, the antiderivative is a `ROOT_SUM`, which sympy
    can't take limits of. It's continuous, so at a finite limit it's simply evaluated,
    and at `inf` each logarithm (of the variable minus a root) tends to `LN(1)`. Sympy
    isn't used instead because it searched for minutes for the real roots of the
    resolvent of `1/(x^5 + x + 1)`."""
    answer = simp(text)
    assert answer == expected
    if value is not None:
        assert approx(parse(answer), Context(), 13).text == value


def test_an_antiderivative_over_a_denominator_that_does_not_factor_keeps_its_sum():
    """The logarithmic part is a sum over the roots of a polynomial, `ROOT_SUM(p, t, u)`.

    The answer must never drop it and keep only the rest: `1/(x*(x^4 + x + 1))`
    doesn't integrate to `LN(x)`, and a silently incomplete answer is worse than an
    unreadable one.

    Only the quartic's roots remain in the sum. At these roots the derivative
    of the full denominator, `5*t^4 + 2*t + 1`, reduces to `-3*t - 4`.
    """
    answer = simp("INT(1/(x*(x^4 + x + 1)), x)")
    assert answer == "LN(x) - ROOT_SUM(t^4 + t + 1, t, LN(x - t)/(3*t + 4))"
    assert simp(f"DIF({answer}, x)") == "1/(x*(x^4 + x + 1))"


def test_a_cubic_integral_keeps_its_root_sum_during_calculation():
    """Only expand the displayed antiderivative. Forcing Cardano radicals
    through the general logarithm algorithm used to take minutes. Keep the
    compact sum for differentiation, endpoint limits and larger denominators."""
    assert simp("DIF(INT(1/(x^3 - x^2 + 1), x), x)") == "1/(x^3 - x^2 + 1)"
    assert simp("INT(1/(x^5 + x + 1), x)") == (
        "5*SQRT(3)*ATAN(SQRT(3)*(2*x + 1)/3)/21 - LN(x^2 + x + 1)/14"
        " + ROOT_SUM(t^3 - t^2 + 1, t, LN(x - t)/(5*t^2 - 5*t - 4))"
    )


def test_a_sum_over_the_roots_of_a_polynomial_is_an_expression_and_not_a_string():
    """`ROOT_SUM` is a real expression that can be differentiated and simplified.

    A quartic that doesn't factor has an antiderivative that is just such a sum.
    Differentiating it back to the integrand shows it's a genuine expression; a
    `Kind.STRING` would print the same but couldn't be computed with.
    """
    answer = simplify(parse("INT(1/(x^4 + x + 1), x)"), Context())
    assert answer.node.kind is not Kind.STRING
    assert answer.text == "ROOT_SUM(t^4 + t + 1, t, LN(x - t)/(4*t^3 + 1))"
    assert simp(f"DIF({answer.text}, x)") == "1/(x^4 + x + 1)"
    # It's also a fixed point of simplification.
    assert simp(answer.text) == answer.text


@pytest.mark.parametrize(
    "fraction, variable, expected",
    [
        (
            "(x + 2)/(2*x^4 + x + 1)",
            "x",
            "ROOT_SUM(2*t^4 + t + 1, t, (t + 2)*LN(x - t)/(8*t^3 + 1))",
        ),
        ("1/(t^4 + t + 1)", "t", "ROOT_SUM(t_^4 + t_ + 1, t_, LN(t - t_)/(4*t_^3 + 1))"),
        (
            "(x^5 + 1)/(x^4 + x + 1)",
            "x",
            "x^2/2 - ROOT_SUM(t^4 + t + 1, t, (t^2 + t - 1)*LN(x - t)/(4*t^3 + 1))",
        ),
        (
            "1/((x^4 + x + 1)*(x^4 + x + 2))",
            "x",
            (
                "ROOT_SUM(t^4 + t + 1, t, LN(x - t)/(4*t^3 + 1))"
                " - ROOT_SUM(t^4 + t + 2, t, LN(x - t)/(4*t^3 + 1))"
            ),
        ),
    ],
)
def test_logarithms_over_the_roots_of_the_denominator(fraction, variable, expected):
    answer = simp(f"INT({fraction}, {variable})")
    assert answer == expected
    assert simp(answer) == answer
    assert simp(f"DIF({answer}, {variable})") == fraction


def test_each_root_sum_uses_its_own_partial_fraction():
    # The other denominator is nonconstant modulo each factor. Leaving it
    # in the weight made differentiating the written answer take minutes.
    left, right = "1/(x^4 + x + 1)", "1/(x^5 - x - 1)"
    answer = simp(f"INT({left} + {right}, x)")
    assert answer == (
        "ROOT_SUM(t^4 + t + 1, t, LN(x - t)/(4*t^3 + 1))"
        " + ROOT_SUM(t^5 - t - 1, t, LN(x - t)/(5*t^4 - 1))"
    )
    assert simp(answer) == answer
    assert simp(f"DIF({answer}, x)") == simp(f"{left} + {right}")


def test_checking_a_phase_primitive_needs_only_the_numerator(monkeypatch):
    x, y, a = sp.symbols("x y a", real=True)
    phase = sp.exp(x + sp.I*y)
    literal = sp.exp(x)*(sp.cos(y) + sp.I*sp.sin(y))
    cancel = sp.cancel

    def checked(value, *args, **kwargs):
        if value.has(sp.I) and sp.fraction(value)[1].has(a):
            pytest.fail("unnecessary Gaussian gcd with the common denominator")
        return cancel(value, *args, **kwargs)

    monkeypatch.setattr(sp, "cancel", checked)
    derivative = sp.diff(-1/(3*(a + phase)**3), x)
    assert proved_zero(derivative - literal/(a + literal)**4)


def test_a_septic_root_sum_differentiates_back_to_its_fraction():
    # Expanding the symmetric function of seven roots is prohibitive.
    fraction = "(x^3 + 2)/(x^7 + x + 1)"
    assert simp(f"DIF(INT({fraction}, x), x)") == fraction


def test_the_rational_content_of_a_weight_is_outside_the_root_sum():
    fraction = "1/(x^3 + 3*x + 1)^2"
    answer = simp(f"INT({fraction}, x)")
    assert "2*ROOT_SUM(t^3 + 3*t + 1, t, (t - 1)*LN(x - t)/(t^2 + 1))/45" in answer
    assert simp(f"DIF({answer}, x)") == fraction


def test_a_repeated_factor_is_reduced_before_summing_over_its_roots():
    fraction = "1/(x^4 + x + 1)^2"
    answer = simp(f"INT({fraction}, x)")
    assert "ROOT_SUM(t^4 + t + 1, t," in answer
    assert simp(f"DIF({answer}, x)") == fraction


def test_poles_with_a_shared_residue_keep_their_common_logarithm():
    fraction = "2*x/(x^8 + x^2 + 1)"
    answer = simp(f"INT({fraction}, x)")
    assert "t*LN(x^2 +" in answer
    assert simp(f"DIF({answer}, x)") == fraction


@pytest.mark.parametrize(
    "text, expected",
    [
        # `LN(SIN(x) - 1)` is complex for every real `x`; `LN(1 - SIN(x))` differs by a
        # constant and is real wherever the integral is.
        ("INT(SEC(x), x)", "LN((SIN(x) + 1)/(1 - SIN(x)))/2"),
        ("INT(CSC(x), x)", "LN((1 - COS(x))/(COS(x) + 1))/2"),
        (
            "INT(SEC(x)^3, x)",
            "LN((SIN(x) + 1)/(1 - SIN(x)))/4 + SIN(x)/(2*COS(x)^2)",
        ),
        ("INT(SEC(2*x), x)", "LN((SIN(2*x) + 1)/(1 - SIN(2*x)))/4"),
    ],
)
def test_an_antiderivative_takes_no_logarithm_of_a_negative_quantity(text, expected):
    assert simp(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("INT(EXP(x^2), x)", "SQRT(pi)*ERFI(x)/2"),
        ("DIF(erfi(x), x)", "2*#e^(x^2)/SQRT(pi)"),
        # `GAMMA(x)` is written as the factorial `(x - 1)!`.
        ("DIF(GAMMA(x), x)", "(x - 1)!*DIGAMMA(x)"),
        ("DIF(LAMBERTW(x), x)", "LAMBERTW(x)/(x*(LAMBERTW(x) + 1))"),
        ("INT(SIN(x)/x, x)", "SI(x)"),
        # The product is rewritten as the sine of the double angle.
        ("INT(SIN(a*x)*COS(a*x)/x, x)", "SI(2*a*x)/2"),
        ("INT(EXP(x)/x, x)", "EI(x)"),
        # Sympy's answer is on another branch, a full turn around the origin; the
        # principal polylogarithm is also an antiderivative.
        ("INT(LN(1 - x)/x, x)", "-POLYLOG(2, x)"),
        ("DIF(-POLYLOG(2, x), x)", "LN(1 - x)/x"),
    ],
    ids=str,
)
def test_a_special_function_an_elementary_operation_produces_reads_back(text, expected):
    """The special functions we support beyond Derive's are those our operations
    produce from elementary input, and each answer is a fixed point."""
    assert simp(text) == expected
    assert simp(expected) == expected


def test_an_integral_answered_by_a_special_function_reads_back_as_that_function():
    """An answer must be printed under a name that reads back as the same function.

    A name that means something else would silently read back as a different
    function, which simplifying the answer again catches. `CHI` is Derive's
    chi-square distribution, not the cosh-integral, and sympy's logarithmic integral
    for `1/LN(x)` has no name of its own, so it's written as `EI(LN(x))`.
    """
    for text, answer in (
        ("INT(1/LN(x), x)", "EI(LN(x))"),
        ("INT(COSH(x)/x, x)", "COSH_INT(x)"),
        ("INT(SINH(x)/x, x)", "SINH_INT(x)"),
    ):
        assert simp(text) == answer
        assert simp(answer) == answer
    assert simp("DIF(EI(LN(x)), x)") == "1/LN(x)"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("INT(COSH(x^2), x)", "SQRT(pi)*(ERF(x) + ERFI(x))/4"),
        ("INT(SINH(x^2), x)", "SQRT(pi)*(ERFI(x) - ERF(x))/4"),
        # A Fresnel integral of a real argument has a name, the utility library's, and
        # is real as written; as error functions it would be written with `#i`.
        ("INT(SIN(x^2), x)", "SQRT(2)*SQRT(pi)*FRESNEL_SIN(SQRT(2)*x/SQRT(pi))/2"),
        ("INT(SIN(pi*t^2/2), t, 0, z)", "FRESNEL_SIN(z)"),
    ],
    ids=str,
)
def test_a_sympy_head_without_a_name_is_written_in_functions_that_have_one(
    text, expected
):
    """Sympy's Fresnel integrals are written as error functions of complex
    arguments."""
    assert simp(text) == expected


def test_an_answer_written_over_the_error_functions_differentiates_back():
    """The Fresnel integral written with `ERF` is still an antiderivative.

    Simplify doesn't turn the derivative's complex exponentials back into a sine, so
    the derivative is compared with the integrand numerically at a point.
    """
    derivative = to_sympy(parse(simp(f"DIF({simp('INT(SIN(x^2), x)')}, x)")))
    x = next(iter(derivative.free_symbols))
    assert abs(complex(derivative.subs(x, 0.7).evalf()) - math.sin(0.49)) < 1e-12


@pytest.mark.parametrize(
    "text, expected",
    [
        # `x*LN(a)` is a term of the antiderivative, not a constant.
        ("INT(LN(a*x), x)", "x*LN(a*x) - x"),
        ("INT(LN(a*x^2), x)", "x*LN(a*x^2) - 2*x"),
        ("INT(LN(x/a), x)", "x*LN(x/a) - x"),
        ("INT(x*LN(a*x), x)", "x^2*LN(a*x)/2 - x^2/4"),
        ("INT(LN(2*x), x)", "x*LN(2*x) - x"),
        # A standalone logarithm term still drops its constant factor.
        ("INT(1/(2*x + 2), x)", "LN(x + 1)/2"),
    ],
)
def test_a_constant_inside_a_logarithm_is_shed_only_by_a_term(text, expected):
    assert simp(text) == expected


# -- definite integrals ------------------------------------------------------------------

SINGULAR_INTEGRALS = [
    # An integrand of one sign that blows up at least as fast as 1/distance diverges to
    # that sign's infinity, wherever the singularity is. Naively evaluating the
    # antiderivative across it would give a finite number.
    ("INT(1/x^2, x, -1, 1)", "inf"),
    ("INT(1/x^4, x, -1, 1)", "inf"),
    ("INT(1/ABS(x), x, -1, 1)", "inf"),
    ("INT(1/x^2, x, -1, 2)", "inf"),
    ("INT(1/(x - 1)^2, x, 0, 2)", "inf"),
    ("INT(SEC(x)^2, x, 0, pi)", "inf"),
    ("INT(#e^(1/x), x, -1, 1)", "inf"),
    ("INT(1/x^2, x, -inf, inf)", "inf"),
    ("INT(1/x^2, x, 1, -1)", "-inf"),
    # Likewise at an endpoint, without the logarithm's imaginary part.
    ("INT(1/x, x, -1, 0)", "-inf"),
    ("INT(LN(x)/x, x, 0, 1)", "-inf"),
    # Diverging to both infinities gives `inf - inf`, which has no value. The principal
    # value isn't used.
    ("INT(1/x, x, -1, 1)", "?"),
    ("INT(1/x, x, -1, 2)", "?"),
    ("INT(1/x^3, x, -1, 2)", "?"),
    ("INT(TAN(x), x, 0, pi)", "?"),
    ("INT(1/SIN(x), x, -1, 1)", "?"),
    ("INT(1/(x^2 - 1), x, 0, 2)", "?"),
    ("INT(x/(x^2 - 1)^2, x, -2, 2)", "?"),
    # Integrable singularities keep their values.
    ("INT(1/SQRT(ABS(x)), x, -1, 1)", "4"),
    ("INT(LN(ABS(x)), x, -1, 1)", "-2"),
    ("INT(1/SQRT(ABS(x - 1)), x, 0, 2)", "4"),
    ("INT(1/(x - 1)^(2/3), x, 0, 2)", "3/2 - 3*SQRT(3)*#i/2"),
    ("INT(LN(x), x, 0, 1)", "-1"),
    ("INT(SIN(x)/x, x, -1, 1)", "2*SI(1)"),
    # Integrated separately on each side of the singularity, where the antiderivative
    # jumps.
    ("INT(#e^(-1/x^2)/x^2, x, -1, 1)", "SQRT(pi) - SQRT(pi)*ERF(1)"),
    # A divergence of unknown sign is split on the parameter's sign.
    ("INT(a/x^2, x, -1, 1)", "IF(a > 0, inf, IF(a < 0, -inf, 0))"),
    ("INT(a/x, x, -1, 1)", "IF(a /= 0, ?, 0)"),
    # Undecided at zero, where the antiderivative's limit isn't the integral's.
    ("INT(1/(x*LN(x)), x, 0, 1/2)", "INT(1/(x*LN(x)), x, 0, 1/2)"),
    # Ends that move with the singularity: whatever `a` is, the pole at `a` is between
    # `a - 1` and `a + 1`, or outside `a + 1` to `a + 2`.
    ("INT(1/(x - a)^2, x, a - 1, a + 1)", "inf"),
    ("INT(1/(x - a)^2, x, a + 1, a - 1)", "-inf"),
    ("INT(1/(x - a), x, a - 1, a + 1)", "?"),
    ("INT(1/(x - a)^3, x, a - 1, a + 2)", "?"),
    ("INT(#e^(1/(x - a)), x, a - 1, a + 1)", "inf"),
    ("INT(1/(x - 2*a)^2, x, 2*a - b^2 - 1, 2*a + 1)", "inf"),
    ("INT(1/SQRT(ABS(x - a)), x, a - 1, a + 1)", "4"),
    ("INT(1/(x - a)^2, x, a + 1, a + 2)", "1/2"),
    # Ends whose place relative to the pole isn't known: the integral is split on a
    # parameter at the values that put the pole on an end.
    ("INT(1/x^2, x, -c, c)", "IF(c < 0, -inf, IF(c = 0, 0, inf))"),
    ("INT(1/x, x, -c, c)", "IF(c = 0, 0, ?)"),
    ("INT(1/(x - 1)^2, x, 0, b)", "IF(b < 1, 1/(1 - b) - 1, inf)"),
    ("INT(1/(x - a)^2, x, a - 1, b)", "IF(a <= b, inf, -1/(b - a) - 1)"),
    ("INT(1/x^2, x, c, c + 1)", "IF(-1 <= c <= 0, inf, 1/(c*(c + 1)))"),
    ("INT(#e^(1/x), x, c, 1)", "IF(c <= 0, inf, -c*#e^(1/c) + EI(1/c) + #e - EI(1))"),
    (
        "INT(1/x^2, x, a, b)",
        "IF(a < 0, IF(b < 0, 1/a - 1/b, inf), IF(a = 0, IF(b < 0, -inf, IF(b = 0, 0, "
        "inf)), IF(b <= 0, -inf, 1/a - 1/b)))",
    ),
    # Numeric ends, with a pole that moves: inside for `0 <= a < 2`, and integrable
    # from the left at `a = 2`.
    (
        "INT(#e^(1/(x - a)), x, 0, 2)",
        "IF(0 <= a < 2, inf, IF(a = 2, 2*#e^(-1/2) + EI(-1/2), #e^(1/(2 - a))*(2 - a)"
        " + a*#e^(-1/a) + EI(-1/a) - EI(1/(2 - a))))",
    ),
    # An integrable pole keeps a finite value across, and an answer that holds on every
    # side stands.
    ("INT(1/SQRT(ABS(x)), x, -c, c)", "IF(c > 0, 4*SQRT(c), -4*SQRT(-c))"),
    ("INT(SIN(x)/x, x, 0, t)", "SI(t)"),
]


@pytest.mark.parametrize(("text", "expected"), SINGULAR_INTEGRALS, ids=str)
def test_an_integral_is_decided_at_its_singularities(text, expected):
    assert simp(text) == expected


def test_a_pole_is_placed_within_the_declared_domain():
    """A parameter is cut only inside its domain: for a positive `n` the pole at `n` is
    between -1 and 2 for `n <= 2`, so the stretch below is `0 < n < 2`."""
    context = declared("n :epsilon Real (0, inf)")
    assert simp("INT(1/(x - n)^2, x, -1, 2)", context) == (
        "IF(n <= 2, inf, 3/((n + 1)*(n - 2)))"
    )


def test_an_integral_up_to_its_own_variable_is_the_antiderivative_there():
    """Derive's utility files write `INT(f, y, y0, y)` for the antiderivative that
    vanishes at `y0` (ODE1.MTH's `SEPARABLE`), so it isn't split on where the pole is,
    while the same integral up to another variable is."""
    assert simp("INT(1/y^2, y, 1, y)") == "1 - 1/y"
    assert simp("INT(1/t^2, t, 1, y)") == "IF(y <= 0, -inf, 1 - 1/y)"


PARAMETRIC_INTEGRALS = [
    # The sign of an infinity in the antiderivative depends on the parameter.
    ("INT(1/(x^2 + a^2), x, 0, inf)", "pi/(2*ABS(a))"),
    ("INT(a/(x^2 + a^2), x, 0, inf)", "pi*SIGN(a)/2"),
    ("INT(1/(x^2 + a), x, 0, inf)", "IF(a > 0, pi/(2*SQRT(a)), IF(a < 0, ?, inf))"),
    # A pole that moves with the parameter lies in the interval for some values, where
    # the integral diverges; the antiderivative's difference holds only elsewhere.
    ("INT(1/(x - a)^2, x, 0, 2)", "IF(0 <= a <= 2, inf, -2/(a*(2 - a)))"),
    ("INT(1/(x + a)^2, x, 0, inf)", "IF(a <= 0, inf, 1/a)"),
    ("INT(1/(x^2 - a^2), x, 0, inf)", "IF(a = 0, inf, ?)"),
    # The poles are real only where `SIN(a)` is zero, where the answer is undefined too.
    ("INT(1/(x^2 + 2*x*COS(a) + 1), x, -inf, inf)", "pi/ABS(SIN(a))"),
    (
        "INT(1/(x - a), x, 0, 1)",
        "IF(a = 0, inf, IF(a = 1, -inf, IF(0 < a < 1, ?, LN(1 - a) - LN(-a))))",
    ),
    # Each case is real where it applies: `F21(1, 1, 2, z)` in FUN.MTH.
    ("INT(1/(1 - a*z), a, 0, 1)", "IF(z = 1, inf, IF(z > 1, ?, -LN(1 - z)/z))"),
    # Where the pole cancels, the integral is a number.
    (
        "INT(x/(x - a), x, 0, 1)",
        "IF(a = 0, 1, IF(a = 1, -inf, IF(0 < a < 1, ?, -a*LN(-a) + a*LN(1 - a) + 1)))",
    ),
    # Diverging at the singular end to the same infinity whichever side the other end
    # is on gives that infinity, except where the ends meet.
    ("INT(COS(a*x)/x, x, 0, alpha)", "IF(alpha = 0, 0, inf)"),
    ("INT(1/x^3, x, alpha, 0)", "IF(alpha = 0, 0, -inf)"),
    ("INT(1/x^2, x, 0, alpha)", "IF(alpha < 0, -inf, IF(alpha = 0, 0, inf))"),
    # A power of zero, which is 0 or infinite depending on the exponent's sign.
    ("INT(x^n, x, 0, 1)", "IF(n > -1, 1/(n + 1), inf)"),
    ("INT(1/x^n, x, 0, 1)", "IF(n < 1, 1/(1 - n), inf)"),
    # Convergent for one sign of the parameter, divergent to one infinity otherwise.
    ("INT(#e^(-a*x), x, 0, inf)", "IF(a > 0, 1/a, inf)"),
    ("INT(#e^(a*x), x, 0, inf)", "IF(a < 0, -1/a, inf)"),
    ("INT(#e^(-a*x^2), x, -inf, inf)", "IF(a > 0, SQRT(pi)/SQRT(a), inf)"),
    ("INT(x^n*LN(x), x, 0, 1)", "IF(n > -1, -1/(n + 1)^2, -inf)"),
    ("INT(x^n*LN(x)^2, x, 0, 1)", "IF(n > -1, 2/(n + 1)^3, inf)"),
    # With a second parameter, each side of the first's split splits on the second:
    # for `b <= -1` the integral diverges as the sign of `n` says, and is 0 for `n = 0`
    # (Glynn, p. 128).
    ("INT(n*x^b, x, 0, 1)", "IF(b > -1, n/(b + 1), IF(n > 0, inf, IF(n < 0, -inf, 0)))"),
    # Where the other sides depend on more than a sign, they stay unevaluated (Freese
    # and Stegenga, "Calculus Concepts Using Derive for Windows", ch. 9).
    (
        "INT(t^(n+1)/(1-x), t, 0, x)",
        "IF(n > -2, x^(n + 2)/((n + 2)*(1 - x)), INT(t^(n + 1)/(1 - x), t, 0, x))",
    ),
    ("INT(#e^(-x)*x^n, x, 0, inf)", "IF(n > -1, n!, inf)"),
    # An exponent with several terms in the variable is not taken to vanish at
    # infinity for every value of the parameter: `#e^(-s*t - 3*t)` grows for `s < -3`.
    ("INT(#e^(-s*t - 3*t), t, 0, inf)", "IF(s > -3, 1/(s + 3), inf)"),
    ("INT(#e^(s*t - 3*t), t, 0, inf)", "IF(s < 3, 1/(3 - s), inf)"),
    ("INT(#e^(-s*t - 3*t), t, 1, inf)", "IF(s > -3, #e^(-s - 3)/(s + 3), inf)"),
    ("INT(t*#e^(-s*t - 3*t), t, 0, inf)", "IF(s > -3, 1/(s + 3)^2, inf)"),
    ("INT(t*#e^(-s*t^2 - t^2), t, 0, inf)", "IF(s > -1, 1/(2*(s + 1)), inf)"),
    ("INT((2*s*t + 1)*#e^(-s*t^2 - t), t, 0, inf)", "IF(s < 0, -inf, 1)"),
    # One expression covering every sign.
    ("INT(SIN(a*x)/x, x, 0, inf)", "pi*SIGN(a)/2"),
    ("INT(COS(a*x)*#e^(-x^2), x, -inf, inf)", "SQRT(pi)*#e^(-a^2/4)"),
    # For nonpositive `a` it diverges by oscillation and stays unevaluated.
    (
        "INT(#e^(-a*x)*SIN(x), x, 0, inf)",
        "IF(a > 0, 1/(a^2 + 1), INT(#e^(-a*x)*SIN(x), x, 0, inf))",
    ),
    # The frequency can vanish. The formula still holds wherever s > 0.
    (
        "INT(#e^(-s*x)*SIN(b*x), x, 0, inf)",
        "IF(s > 0, b/(b^2 + s^2), INT(#e^(-s*x)*SIN(b*x), x, 0, inf))",
    ),
]


@pytest.mark.parametrize(("text", "expected"), PARAMETRIC_INTEGRALS, ids=str)
def test_a_parametric_integral_is_worked_out_on_each_side_of_a_sign(text, expected):
    assert simp(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        # INT_APPS.MTH's `LAPLACE(t^n, t, s)`: sympy's answer is unconditional, though
        # the integral diverges at 0 for `n <= -1`.
        ("INT(t^n*#e^(-s*t), t, 0, inf)", "IF(n > -1, s^(-n - 1)*n!, inf)"),
        ("INT(t^(p - 1)*#e^(-s*t), t, 0, inf)", "s^(-p)*(p - 1)!"),
        # Nor where the exponent is known to stay above -1.
        ("INT(t^(m + 1), t, 0, x)", "x^(m + 2)/(m + 2)"),
        # With two parameters of unknown sign there is no split, and no answer.
        ("INT(t^n*#e^(-a*t), t, 0, inf)", "INT(t^n*#e^(-a*t), t, 0, inf)"),
    ],
)
def test_a_parameter_of_known_sign_leaves_the_split_to_the_other(text, expected):
    context = declared(
        "s :epsilon Real (0, inf)",
        "p :epsilon Real (0, inf)",
        "m :epsilon Integer [0, inf)",
    )
    assert simp(text, context) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        # Sympy's condition is `ABS(PHASE(1 - a) + pi) < pi/2`, on a polar argument of
        # `1 - a`, which on the principal branch is never true.
        ("INT(#e^(t*(1 - a)), t, 0, inf)", "IF(a > 1, 1/(a - 1), inf)"),
        ("INT(#e^(-t*(b - 2)), t, 0, inf)", "IF(b > 2, 1/(b - 2), inf)"),
    ],
)
def test_a_condition_on_a_polar_argument_is_one_on_the_real_part(text, expected):
    assert simp(text) == expected


@pytest.mark.parametrize(
    "declaration, text, expected",
    [
        ("s :epsilon Real (1, inf)", "INT(#e^(t*(1 - s)), t, 0, inf)", "-1/(1 - s)"),
        (
            "s :epsilon Real (1, inf)",
            "INT(#e^(t*(1 - s))*SIN(t), t, 0, inf)",
            "1/(s^2 - 2*s + 2)",
        ),
        # Divergent throughout the declared interval.
        ("w :epsilon Real (-2, -1)", "INT(t^w*#e^(-t), t, 0, inf)", "inf"),
    ],
)
def test_a_convergence_condition_is_settled_by_the_declared_interval(
    declaration, text, expected
):
    assert simp(text, declared(declaration)) == expected


def test_a_fruitless_search_for_an_antiderivative_disables_the_manual_rules():
    # With a positive variable the manual rules spend minutes on this integral.
    # Check the hints themselves so a regression fails before the search starts.
    head = to_sympy(parse("INT(LN(1 + x)/(x^2 + 1), x, 1, 2)"), Context())
    assert indefinite.within_reach(head) == {"risch": False, "manual": False}
    assert simp("INT(LN(1 + x)/x, x, 0, 1)") == "pi^2/12"


def test_a_partial_answer_with_one_unevaluated_term_stands():
    x = sp.Symbol("x", real=True)
    term = sp.log(x) * sp.log(1 - x)
    whole = sp.Integral(1 + term, (x, 0, 1))
    partial = 1 + sp.Integral(term, (x, 0, 1))
    assert indefinite._standing(whole, partial) == partial


def test_expanding_keeps_an_integral_between_limits_whole():
    """Sympy's `expand` makes one integral of each term of an integrand between finite
    limits, though each may diverge where the integral of their sum converges, and
    `factor`, `cancel` and `combsimp` expand what they are given. An integrand is still
    multiplied out, and an antiderivative taken term by term."""
    x, a = sp.Symbol("x", real=True), sp.Symbol("a", real=True)
    whole = sp.Integral(1 / sp.sin(x) - 1 / x, (x, 0, 1))
    assert sp.expand(whole) == whole
    assert sp.expand(whole, force=True) == whole
    for spread in (
        sp.expand((a + 1) * whole),
        sp.factor(a * whole + whole),
        sp.cancel(whole / a),
        sp.combsimp(whole / sp.gamma(a)),
    ):
        assert spread.atoms(sp.Integral) == {whole}
    product = sp.Integral(x * (sp.sin(x) + 1), (x, 0, 1))
    assert sp.expand(product) == sp.Integral(x * sp.sin(x) + x, (x, 0, 1))
    antiderivative = sp.Integral(1 / sp.sin(x) - 1 / x, x)
    assert sp.expand(antiderivative) == sp.Integral(1 / sp.sin(x), x) + sp.Integral(
        -1 / x, x
    )


def test_a_convergent_integral_is_not_split_into_divergent_ones():
    """The numerator vanishes at zero. Splitting the quotient would produce
    opposite infinities and make the derivative vanish. Exercise factoring,
    differentiation and factorial cancellation on the same integral."""
    integral = "INT((SIN(x)^x - 1)/x, x, 0, 1)"
    factored = "INT(a*(SIN(x)^x - 1)/x, x, 0, 1)"
    assert simp(factored) == f"{integral}*a"
    assert simp(f"DIF({factored}, a)") == integral
    assert simp(f"n!*{integral}/(n - 1)!") == f"{integral}*n"


def test_the_integral_of_a_sum_leaves_the_singular_terms_together():
    assert simp("INT((#e^(#e^x) - #e^(#e^(2*x)))/x + COS(x), x, 0, 1)") == (
        "SIN(1) + INT(#e^#e^x/x - #e^#e^(2*x)/x, x, 0, 1)"
    )


@pytest.mark.parametrize(
    "text, expected",
    [
        (
            "INT((#e^(#e^x) - #e^(#e^(2*x)))/x, x, 0, 1)",
            "INT((#e^#e^x - #e^#e^(2*x))/x, x, 0, 1)",
        ),
        (
            "INT((#e^(#e^(-x)) - #e^(#e^(-2*x)))/x, x, 0, inf)",
            "INT((#e^#e^(-x) - #e^#e^(-2*x))/x, x, 0, inf)",
        ),
        (
            "INT(x^(s - 1) + (F(x) - F(0))/x, x, 0, 1)",
            "INT((F(x) - F(0))/x + x^(s - 1), x, 0, 1)",
        ),
        (
            "INT(x^(s - 1) + x + (F(x) - F(0))/x, x, 0, 1)",
            "INT((F(x) - F(0))/x + x^(s - 1), x, 0, 1) + 1/2",
        ),
    ],
)
def test_an_integral_sympy_leaves_stands_as_written(text, expected):
    """Sympy gives an integral it doesn't evaluate as minus the integral of the negated
    integrand, multiplied out, or as one integral per term; the integral stands as
    written, less the pieces with a finite value."""
    assert simp(text, state=declaring("F")) == expected


def test_opposite_infinities_are_left_under_one_integral(monkeypatch):
    x = sp.Symbol("x", real=True)
    limits = (x, 0, 1)
    f = sp.sin(x)**x
    head = sp.Integral((x**2 + f - 1) / x, limits)
    rest = sp.Integral((f - 1) / x, limits)
    # Give the splitter the values of the individual integrals. It must regroup
    # the divergent terms before integrating the remainder.
    values = {
        sp.Integral(x, limits): sp.S.Half,
        sp.Integral(f / x, limits): sp.oo,
        sp.Integral(-1 / x, limits): -sp.oo,
        rest: rest,
    }
    monkeypatch.setattr(indefinite, "integral", values.__getitem__)
    assert indefinite._by_linearity(head) == sp.S.Half + rest


@pytest.mark.parametrize(
    "text, expected",
    [
        # The pieces left unevaluated may each diverge, so they stay one integral.
        (
            "INT((x*SIN(x) + F(x) - F(0))/SIN(x), x, 0, 1)",
            "INT((F(x) - F(0))/SIN(x), x, 0, 1) + 1/2",
        ),
        # The integral of what is left splits in turn, where a piece of it is finite.
        (
            "INT((x + F(x) - F(0))/x^2, x, 1, 2)",
            "LN(2) - F(0)/2 + INT(F(x)/x^2, x, 1, 2)",
        ),
        # A sum is split as a quotient with a sum above the bar is.
        ("INT(x + x^x, x, 0, 1)", "INT(x^x, x, 0, 1) + 1/2"),
        ("INT(a*F(x) + b*x^3, x, 0, 1)", "INT(F(x), x, 0, 1)*a + b/4"),
        # One infinite piece beside finite ones is the whole integral's verdict.
        ("INT(x + F(x) + 1/x, x, 0, 1)", "INT(F(x) + 1/x, x, 0, 1) + 1/2"),
        ("INT((x^3 + x - 1)/x^2, x, 0, 1)", "-inf"),
    ],
)
def test_only_finite_pieces_are_taken_out_of_a_definite_integral(text, expected):
    """With `F` differentiable, `(F(x) - F(0))/x` is finite at 0 and its integral
    converges, while the integrals of `F(x)/x` and of `F(0)/x` diverge there unless
    `F(0)` is 0. The pieces taken out are finite, so the integral of the rest converges
    where the whole one does."""
    assert simp(text, state=declaring("F")) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("INT(COS(x)*(SIN(x) + 2)^12, x, 0, pi)", "0"),
        ("INT(COS(x)*(SIN(x) + 2)^12, x, 0, pi/2)", "1586131/13"),
        ("INT((2*x + 1)*(x^2 + x + 1)^12, x, 0, 1)", "1594322/13"),
        ("INT(#e^x*(#e^x + 1)^12, x, 0, 1)", "(#e + 1)^13/13 - 8192/13"),
        ("INT(#e^(-x)*(#e^(-x) + 1)^12, x, 0, inf)", "8191/13"),
        ("INT((3*x^2 + 10*x^27)^12, x, 0, 1)", "30287510499793/325"),
        # Limits of unknown order, with an antiderivative continuous everywhere.
        (
            "INT(COS(x)*(SIN(x) + 2)^12, x, 0, a)",
            "SIN(a)^13/13 + 2*SIN(a)^12 + 24*SIN(a)^11 + 176*SIN(a)^10 + 880*SIN(a)^9 "
            "+ 3168*SIN(a)^8 + 8448*SIN(a)^7 + 16896*SIN(a)^6 + 25344*SIN(a)^5 "
            "+ 28160*SIN(a)^4 + 22528*SIN(a)^3 + 12288*SIN(a)^2 + 4096*SIN(a)",
        ),
        ("INT(COS(x)/(SIN(x) + 2)^2, x, 0, a)", "SIN(a)/(2*(SIN(a) + 2))"),
        # A singularity inside the interval is still found first.
        ("INT(2*x/(x^2 - 1)^2, x, 0, 2)", "inf"),
    ],
)
def test_a_definite_integral_of_a_power_uses_its_antiderivative(text, expected):
    """The antiderivative `_of_a_binomial_power` or `_of_a_power_times_its_derivative`
    finds is evaluated between the ends, where the other methods take minutes."""
    assert simp(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        # Sympy's antiderivative is piecewise, its cases parted at -1: the difference
        # at the ends was -9.87*#i. The integral is 15.49*#i. The logarithms of
        # `1 +- SQRT(15)/5`, whose product is 2/5, are one of `SQRT(15) + 4`.
        (
            "INT(t^(3/2)*(1 - t)^(7/2), t, 0, -3/2)",
            "#i*(4092*SQRT(15) + 7*LN(SQRT(15) + 4))/1024",
        ),
        (
            "INT(t^(3/2)*((1 - t)^(7/2) - 1) - (1 - t)^(7/2), t, 0, -3/2)",
            "625*SQRT(10)/144 - 2/9 + #i*(20460*SQRT(15) + 35*LN(SQRT(15) + 4)"
            " - 2304*SQRT(6))/5120",
        ),
        ("INT(1/(SQRT(t)*SQRT(1 - t)), t, 0, 2)", "pi - 2*#i*LN(SQRT(2) + 1)"),
        ("INT(SQRT(t)/SQRT(1 - t), t, 0, x)", "ASIN(SQRT(x)) - SQRT(x - x^2)"),
        # Integrals over a stretch where the integrand is imaginary or crosses a cut.
        (
            "INT(t^(1/2)*(1 - t)^(1/2), t, 0, -2)",
            "#i*(LN(SQRT(3) + SQRT(2)) - 5*SQRT(6))/4",
        ),
        ("INT(LN(t), t, -1, 2)", "2*LN(2) - 3 + #i*pi"),
        ("INT(t^(1/3), t, -1, 1)", "9/8 + 3*SQRT(3)*#i/8"),
        ("INT(t*LN(t), t, -1, 0)", "1/4 - #i*pi/2"),
        ("INT(LN(1 - t^2), t, 0, 2)", "3*LN(3) - 4 + #i*pi"),
    ],
)
def test_a_definite_integral_across_a_branch_cut_is_the_integral(text, expected):
    """The primitive must be continuous between the ends, imaginary arguments
    of the inverse functions included. The incomplete beta rule gives such a
    primitive even where sympy returns a discontinuous one."""
    assert simp(text) == expected


_T, _A = sp.symbols("t a", real=True)


@pytest.mark.parametrize(
    ("expression", "low", "high", "proved"),
    [
        (sp.log(_T**2 + _A**2 + 1), 0, 1, True),
        (sp.log(_T - _A), 0, 1, False),
        (1 / (_T - _A), 0, 1, False),
        (sp.atan(_T / _A), -1, 1, True),
        (sp.atan(1 / _T), -1, 1, False),
        (sp.atan(1 / _T), 0, 1, True),
        (sp.sqrt(_T**2 - 1), 0, 2, True),
        (1 / sp.sqrt(_T**2 - 1), 0, 2, False),
        (sp.log(_T + sp.sqrt(_T**2 - 1)), 1, 2, True),
        (sp.log(_A * sp.cos(_T) + sp.sqrt(_A**2 * sp.cos(_T) ** 2 + 1)), 0, sp.pi, True),
        (sp.log(sp.tan(_T)) + sp.log(sp.cot(_T)), 0, sp.pi / 2, True),
        (sp.log(sp.tan(_T)), 0, sp.pi, False),
        (sp.log(sp.cos(_T)), 0, 1, True),
        (sp.log(sp.cos(_T)), 0, 2, False),
        (sp.log(_T), -sp.oo, 0, True),
        (sp.log(_T), -1, 1, False),
        (sp.asin(_T / 2), 0, 1, True),
        (sp.asin(_A * sp.sin(_T)), 0, sp.pi / 2, False),
        (sp.log(_T) * sp.log(_T + 1) + sp.polylog(2, -_T), 0, 1, True),
        (sp.I * sp.pi * sp.log(_T + 1) - sp.polylog(2, _T + 1), 0, 1, False),
        (sp.Ei((_A + 1) * sp.log(_T)) - sp.Ei(sp.log(_T)), 0, 1, False),
        (sp.exp(_T) * sp.sin(_A * _T), -sp.oo, sp.oo, True),
    ],
    ids=str,
)
def test_an_antiderivative_is_proved_continuous_on_an_interval(
    expression, low, high, proved
):
    """A logarithm whose argument may be zero, a pole, an arctangent of something that
    blows up, and a polylogarithm on its cut are not proved continuous. An argument
    whose sign is fixed for every parameter value is."""
    assert unbroken(expression, _T, sp.S(low), sp.S(high)) is proved


def test_an_antiderivative_that_jumps_is_taken_between_its_jumps():
    """`SIGN(x - 1)*SIGN(x + 1)*LN(x^2 + 1) + x*ASIN(2*x/(x^2 + 1))` is an antiderivative
    of `ASIN(2*x/(x^2 + 1))` away from `x = 1` and `x = -1`, where it jumps by `2*LN(2)`.
    From 0 to `SQRT(3)` it is taken up to 1 and on from 1, which gives the integral; the
    endpoint difference alone would be `2*LN(2)` too small."""
    arc = sp.asin(2 * _T / (_T**2 + 1))
    jumping = _T * arc + sp.sign(_T - 1) * sp.sign(_T + 1) * sp.log(_T**2 + 1)
    value = sp.sqrt(3) * sp.pi / 3
    upward = between_the_ends(sp.Integral(arc, (_T, 0, sp.sqrt(3))), jumping)
    assert sp.simplify(upward - value) == 0
    downward = between_the_ends(sp.Integral(arc, (_T, sp.sqrt(3), 0)), jumping)
    assert sp.simplify(downward + value) == 0
    assert simp("INT(ASIN(2*x/(x^2 + 1)), x, 0, SQRT(3))") == "SQRT(3)*pi/3"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("INT(x*SQRT((s + x)/s)/SQRT((s - x)/s), x, 0, -s)", "(4 - pi)*s^2/4"),
        ("INT(x*SQRT(1 - x)/SQRT(1 + x), x, 1, -1)", "pi/2"),
        ("INT(x^2*SQRT(1 - x)/SQRT(1 + x), x, 1/2, -1)", "-SQRT(3)/4 - pi/3"),
    ],
)
def test_limits_in_decreasing_order_are_approached_from_inside(text, expected):
    """With the upper limit below the lower, each end is approached from the side of the
    other. From outside, where the square roots are imaginary, the antiderivative of
    `x*SQRT(1 + x)/SQRT(1 - x)` tends to `pi/2` at `-1`, not to `-pi/2`."""
    assert simp(text, declared("s :epsilon Real (0, inf)")) == expected


STEP_INTEGRALS = [
    # Split at the jumps, integrating each piece with the step held constant.
    ("INT(FLOOR(x), x, 0, 3)", "3"),
    ("INT(FLOOR(x)^2, x, 0, 3)", "5"),
    ("INT(x*FLOOR(x), x, 0, 2)", "3/2"),
    ("INT(FLOOR(x), x, 3, 0)", "-3"),
    ("INT(FLOOR(x), x, -1/2, 2)", "1/2"),
    ("INT(FLOOR(x/2), x, 0, 5)", "4"),
    ("INT(FLOOR(x^2), x, 0, 2)", "-SQRT(2) - SQRT(3) + 5"),
    ("INT(MOD(x, 1), x, 0, 3)", "3/2"),
    ("INT(MOD(x, 2)*x, x, 0, 3)", "4"),
    ("INT(FLOOR(x)*SIGN(x - 3/2), x, 0, 3)", "2"),
    ("INT(FLOOR(x)/x, x, 1, 3)", "LN(9/2)"),
    ("INT(a*FLOOR(x), x, 0, 3)", "3*a"),
    # A sign of a non-polynomial, whose antiderivative holds only near the origin.
    ("INT(ABS(SIN(x)), x, 0, 10*pi)", "20"),
    ("INT(ABS(SIN(x)), x, -10, 10)", "2*COS(10) + 14"),
    ("INT(SIGN(SIN(x)), x, 0, 3*pi)", "pi"),
    ("INT(SIGN(COS(x)), x, 0, 5)", "5 - 2*pi"),
    ("INT(SIGN(SIN(t) + SIN(5*t)), t, 0, 1)", "pi/2 - 1"),
    ("INT(SIGN(COS(t) + COS(5*t)), t, 0, 1)", "1 - pi/6"),
    ("INT(ABS(LN(x)), x, 1/2, 2)", "3*LN(2)/2 - 1/2"),
    # With a symbolic limit, the antiderivative across all the jumps is evaluated.
    ("INT(FLOOR(x), x, 0, a)", "-FLOOR(a)^2/2 + a*FLOOR(a) - FLOOR(a)/2"),
]


@pytest.mark.parametrize(("text", "expected"), STEP_INTEGRALS, ids=str)
def test_a_step_function_is_integrated_between_its_jumps(text, expected):
    assert simp(text) == expected


PERIODIC_INTEGRALS = [
    ("INT(#e^(-t/10)*STEP(SIN(t)), t, 0, inf)", "10/(#e^(-pi/10) + 1)"),
    ("INT(#e^(-s*t)*SIGN(SIN(t)), t, 0, inf)", "(#e^(pi*s) - 1)/(s*(#e^(pi*s) + 1))"),
    ("INT(#e^(-t)*(t - FLOOR(t)), t, 0, inf)", "(#e - 2)/(#e - 1)"),
    # With a parameter of unknown sign, where it is positive.
    (
        "INT(#e^(-a*t)*SIGN(SIN(t)), t, 0, inf)",
        "IF(a > 0, (#e^(pi*a) - 1)/(a*(#e^(pi*a) + 1)), INT(#e^(-a*t)*SIGN(SIN(t)), t, "
        "0, inf))",
    ),
    (
        "INT(#e^(-a*t)*CEILING(t), t, 0, inf)",
        "IF(a > 0, -#e^a/(a*(1 - #e^a)), INT(-#e^(-a*t)*FLOOR(-t), t, 0, inf))",
    ),
    # A power of -1 has twice the period of the floor in its exponent.
    ("INT(#e^(-t)*(-1)^FLOOR(t), t, 0, inf)", "(#e - 1)/(#e + 1)"),
    # Odd, and with the mean 1/2 of the step on both sides.
    ("INT(#e^(-ABS(t))*SIGN(SIN(t)), t, -inf, inf)", "0"),
    ("INT(#e^(-ABS(t))*STEP(SIN(t)), t, -inf, inf)", "1"),
    # The mean isn't 0 and the integral of the rest diverges.
    ("INT(STEP(SIN(t))/t, t, 1, inf)", "inf"),
    ("INT(ABS(SIN(t)), t, 0, inf)", "inf"),
]


@pytest.mark.parametrize(("text", "expected"), PERIODIC_INTEGRALS, ids=str)
def test_an_integrand_that_breaks_in_every_period_is_summed_over_them(text, expected):
    """Sympy's antiderivative of a step of a wave, or of a floor, is right only near the
    origin, so taken between the ends it would count the jumps of one period."""
    assert simp(text, declared("s :epsilon Real (0, inf)")) == expected


@pytest.mark.parametrize(
    ("integrand", "low", "high"),
    [
        ("#e^(-t/4)*ATAN(TAN(t))", "0", "inf"),
        ("#e^t*STEP(COS(t))", "-inf", "0"),
        ("#e^(-t)*STEP(SIN(t))", "inf", "0"),
        ("#e^(-t/4)*MAX(SIN(t), 0)", "0", "inf"),
        ("#e^(-t)*FLOOR(t)", "0", "inf"),
        ("t*#e^(-t)*MOD(t, 2)", "1/2", "inf"),
        ("#e^(-t)*SIGN(SIN(2*t))*ABS(COS(3*t))", "0", "inf"),
        ("#e^(-t)*ATAN(SIN(t), COS(t))", "0", "inf"),
        ("2*ATAN(SIN(t), COS(t))", "7", "20"),
        ("ATAN(COS(t), SIN(t))", "0", "10"),
        ("#e^(-t)*ABS(SIN(t))*ABS(t^2 - 2)", "0", "inf"),
        # Steps of sums and products of waves.
        ("#e^(-t)*(FLOOR(t) + ABS(SIN(t) + COS(2*t)))", "0", "inf"),
        ("#e^(7 - t)*(FLOOR(t) + ABS(SIN(t) + COS(t)))", "7", "inf"),
        ("#e^(-t)*ABS(SIN(t))*ABS(SIN(t/3))", "0", "inf"),
        ("ABS(2*SIN(t/2) + SIN(2*t)/3)", "2", "9"),
        # A step that jumps once is cut at its jump.
        ("#e^(-t)*(ABS(SIN(t)) + SIGN(t - 1))", "0", "inf"),
        # Finitely many jumps, at irrational points, with and without a parameter.
        ("#e^(-t)*ATAN(TAN(t))", "0", "5"),
        ("SIGN(TAN(t))", "1", "3"),
    ],
)
def test_the_sum_over_the_periods_is_the_integral(integrand, low, high):
    """The value agrees with one summed numerically over stretches much shorter than the
    distance between the jumps."""
    answer = simp(f"INT({integrand}, t, {low}, {high})")
    assert "INT" not in answer and "inf" not in answer
    shape = to_sympy(parse(integrand), Context())
    function = sp.lambdify(*shape.free_symbols, shape, "numpy")
    far = {"inf": 60.0, "-inf": -60.0}
    start, stop = (far[e] if e in far else float(sp.S(e)) for e in (low, high))
    count = 10**6
    width = (stop - start) / count
    total = width * np.sum(function(start + (np.arange(count) + 0.5) * width))
    value = to_sympy(parse(answer), Context())
    assert float(value) == pytest.approx(total, abs=1e-3)


@pytest.mark.parametrize(
    "text",
    [
        # The jumps accumulate at 0.
        "INT(SIGN(SIN(1/t)), t, 0, 1)",
        "INT(ATAN(TAN(1/t)), t, 0, 1)",
        # No exponential to sum a series with, and the mean of the sign is 0.
        "INT(STEP(SIN(t))/(t^2 + 1), t, 0, inf)",
        "INT(SIGN(SIN(t)), t, 0, inf)",
        "INT(SIGN(SIN(t))/t, t, 1, inf)",
        # No closed form for a period, or the jumps of a floor of a wave aren't found.
        "INT(#e^(-t)*ATAN(SIN(t), 2*COS(t)), t, 0, inf)",
        "INT(FLOOR(SIN(t)/2), t, 7, 20)",
        "INT(FLOOR(SIN(t) + 3/2), t, 7, 20)",
        "INT(#e^(7 - t)*FLOOR(SIN(t)/2), t, 7, inf)",
        # The cosine is `COSH(SQRT(t))` toward infinity, where the integral is infinite,
        # as it is with the other sign toward 0.
        "INT(ABS(COS(SQRT(-t)))*(t - 1)/t^3, t, 0, inf)",
        # The jumps aren't periodic.
        "INT(#e^(-t)*ABS(SIN(t^2)), t, 0, inf)",
    ],
)
def test_an_integral_over_endless_jumps_stands_where_it_is_not_summed(text):
    assert "INT(" in simp(text)


def test_a_floor_toward_its_endless_jumps_diverges_as_its_argument():
    """Toward 0, `FLOOR(1/t)` lies between `1/t - 1` and `1/t`. Past 1 it is 0."""
    assert simp("INT(FLOOR(1/t), t, 0, 1)") == "inf"
    assert simp("INT(FLOOR(1/t), t, 1, inf)") == "0"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # The arctangent tends to `pi/2` at the end from inside, and to `-pi/2` beyond.
        ("INT(a*ATAN(TAN(x)), x, 0, pi/2)", "pi^2*a/8"),
        ("INT(a*ATAN(SIN(x)/(COS(x) + 1)), x, 0, pi)", "pi^2*a/4"),
        ("INT(a*ATAN(SIN(x)/(COS(x) + 1)), x, 0, 3*pi/2)", "pi^2*a/16"),
        # The sign changes at the pole too.
        ("INT(SIGN(1/(x - 1)), x, 0, 3)", "1"),
    ],
)
def test_a_step_is_followed_to_a_pole_of_its_argument(text, expected):
    assert simp(text) == expected


def test_an_arctangent_of_an_angle_that_may_be_constant_stays():
    """`u - 2*pi*FLOOR(u/(2*pi) + 1/2)` is `-pi` at `u = pi`, where the arctangent of
    `SIN(u)` and `COS(u)` is `pi`, and an angle without the variable, or with it times a
    parameter that may be 0, can be `pi` throughout."""
    answer = simp("INT(#e^(-t)*FLOOR(t)*ATAN(SIN(a), COS(a)), t, 0, inf)")
    assert answer == "-ATAN(SIN(a), COS(a))/(1 - #e)"
    for angle in ("a*t", "a + b*t"):
        text = f"INT(#e^(-t)*ATAN(SIN({angle}), COS({angle})), t, 0, inf)"
        assert simp(text) == text


def test_the_sum_over_the_periods_does_not_search_a_composition(monkeypatch):
    """Heuristic Risch takes 20 seconds to fail on `#e^(-t - SIN(t))`."""
    searched = []
    monkeypatch.setattr(
        "sympy.integrals.heurisch.heurisch",
        lambda f, *args, **kwargs: searched.append(f),
    )
    indefinite._integral.cache_clear()
    text = "INT(#e^(-(ABS(SIN(t)) + t)), t, 0, inf)"
    assert simp(text) == "INT(#e^(-ABS(SIN(t)) - t), t, 0, inf)"
    assert not searched


def test_a_bounded_step_toward_infinity_leaves_a_divergence_at_zero():
    """Toward infinity `ABS(COS(SQRT(t)))` is bounded, and toward 0 it is nearly 1."""
    assert simp("INT(ABS(COS(SQRT(t)))/t^2, t, 0, inf)") == "inf"


@pytest.mark.parametrize(
    ("wave", "count"),
    [
        (sp.sin(_T) - sp.cos(_T), 2),
        (sp.sin(_T) + sp.cos(2 * _T), 3),
        (sp.sin(_T) - sp.sqrt(3) * sp.cos(_T), 2),
        (sp.sin(_T) - sp.sin(1), 2),
        (sp.cos(_T) + 1, 1),
        (sp.sin(_T) + 2, 0),
        (sp.sin(_T) + sp.cos(_T) + 2, 0),
        (sp.tan(_T) - 1, 2),
        # `solveset` misses the zero at `2*pi`.
        (2 * sp.sin(_T / 2) + sp.sin(2 * _T) / 3, 2),
        (sp.sin(_T) + sp.sin(3 * _T), 4),
        # Both turning points of cosine count exactly once.
        (sp.cos(_T) - sp.cos(5 * _T), 8),
        # A degree-eight half-angle polynomial, with no reduction in sin(t).
        (3 * sp.sin(_T) + sp.sin(4 * _T) - sp.Rational(1, 3), 2),
    ],
    ids=str,
)
def test_every_zero_of_a_wave_is_found(wave, count):
    """An integral split at some of the jumps of a step alone would be wrong."""
    period, zeros = zeros_in_a_period(wave, _T)
    assert len(zeros) == count
    assert all(abs(sp.N(wave.subs(_T, zero))) < 1e-12 for zero in zeros)
    later = zeros_between(wave, _T, 3 * period - 1, 5 * period - 1)
    assert len(later) == 2 * count


def test_a_power_is_bounded_before_listing_the_individual_waves():
    assert definite.waves_as_sums(sp.sin(_T)**100 * sp.cos(_T), _T) is None


def test_mixed_harmonics_reduce_to_a_quartic_in_the_sine():
    period, zeros = zeros_in_a_period(
        3 * sp.sin(_T) + sp.cos(4 * _T) - sp.Rational(1, 3), _T
    )
    y = sp.Symbol("y")
    polynomial = 24*y**4 - 24*y**2 + 9*y + 2
    level = sp.CRootOf(polynomial, 1)
    assert period == 2*sp.pi
    assert zeros == [sp.pi - sp.asin(level), 2*sp.pi + sp.asin(level)]


def test_quadratic_factors_of_the_half_angle_polynomial_give_exact_angles():
    wave = sp.sin(_T) + sp.sin(2 * _T) + sp.sin(3 * _T)
    # The sum is SIN(2*t)*(1 + 2*COS(t)).
    assert zeros_in_a_period(wave, _T) == (
        2 * sp.pi, [k * sp.pi / 6 for k in (0, 3, 4, 6, 8, 9)]
    )


def test_a_root_close_to_zero_is_placed_on_the_right_sine_arc():
    # The small root of 2*y^2 - 2^191*y - 1 is negative, but cancellation
    # in the quadratic formula can hide its sign.
    wave = sp.sin(_T) * (2**191 * sp.sin(_T) + sp.cos(2*_T))
    period, zeros = zeros_in_a_period(wave, _T)
    assert period == 2*sp.pi
    assert len(zeros) == 4 and zeros[:2] == [0, sp.pi]


def test_the_zeros_of_waves_are_all_found_or_none():
    assert zeros_in_a_period(sp.sin(_T) + sp.cos(10**9 * _T), _T) is None
    assert zeros_in_a_period(sp.sin(_T) + sp.sin(sp.sqrt(2) * _T), _T) is None


def test_a_bounded_step_with_endless_jumps_is_integrable_where_it_is_odd():
    assert simp("INT(SIGN(SIN(1/t)), t, -1, 1)") == "0"


def test_an_integral_of_a_floor_that_stands_is_approximated_to_order_a_sum():
    """Sympy approximates the terms of a sum without variables to order them, and fails on
    a floor in an integral, with its variable given as an mpmath number."""
    # Keep the jump at the boundary so quadrature needn't resolve it.
    integral = sp.Integral(sp.floor(_T) * sp.exp(-_T), (_T, 1, 2))
    terms = [integral, sp.sqrt(2)]
    forward = sp.Add(*terms, evaluate=False)
    backward = sp.Add(*reversed(terms), evaluate=False)
    assert forward.as_ordered_terms() == backward.as_ordered_terms()
    value = math.exp(-1) - math.exp(-2)
    assert float(integral.evalf(5)) == pytest.approx(value, abs=1e-5)


def test_the_jumps_of_a_step_over_many_periods_are_counted_with_a_parameter():
    """No quadrature can refute the value of an integral with a parameter, so one with
    the jumps of the first periods alone, `(COS(1000) + 3)*a`, would be taken."""
    assert simp("INT(a*ABS(SIN(t)), t, 0, 1000)") == "(637 - COS(1000))*a"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("LAPLACE(STEP(SIN(t)), t, s)", "#e^(pi*s)/(s*(#e^(pi*s) + 1))"),
        (
            "LAPLACE(ATAN(TAN(t)), t, s)",
            "-(#e^(pi*s) - pi*s*#e^(pi*s/2) - 1)/(s^2*(1 - #e^(pi*s)))",
        ),
    ],
)
def test_a_laplace_transform_of_a_periodic_step_counts_every_period(text, expected):
    """The transform is proved against the integral that defines it."""
    assert simp(text) == expected


STEP_ANTIDERIVATIVES = [
    # A sign of a periodic function jumps forever, so the antiderivative counts jumps
    # with a floor: each arch of `ABS(SIN(x))` adds 2.
    ("INT(ABS(SIN(x)), x)", "2*FLOOR(x/pi) - SIGN(SIN(x))*COS(x)"),
    ("INT(ABS(COS(x)), x)", "SIGN(COS(x))*SIN(x) + 2*FLOOR(x/pi + 1/2)"),
    ("INT(SIGN(SIN(x)), x)", "(2*MOD(x, pi) - pi)*SIGN(SIN(x))/2"),
    ("INT(ABS(SIN(2*x)), x)", "FLOOR(2*x/pi) - SIGN(SIN(2*x))*COS(2*x)/2"),
    (
        "INT(STEP(COS(x)), x)",
        "(x - pi*FLOOR(x/pi + 1/2))*SIGN(COS(x))/2 + x/2",
    ),
    (
        "INT(ABS(SIN(x))^3, x)",
        "(COS(x)^3 - 3*COS(x))*SIGN(SIN(x))/3 + 4*FLOOR(x/pi)/3",
    ),
    # Each arch's contribution grows polynomially with the arch's number.
    (
        "INT(x*ABS(SIN(x)), x)",
        "pi*FLOOR(x/pi)^2 + (SIN(x) - x*COS(x))*SIGN(SIN(x)) + pi*FLOOR(x/pi)",
    ),
    # A floor is constant between integers, and the constants add up.
    ("INT(FLOOR(x), x)", "-FLOOR(x)^2/2 + x*FLOOR(x) - FLOOR(x)/2"),
    ("INT(MOD(x, 1), x)", "FLOOR(x)^2/2 - x*FLOOR(x) + FLOOR(x)/2 + x^2/2"),
    ("INT(FLOOR(-x), x)", "FLOOR(-x)^2/2 + x*FLOOR(-x) + FLOOR(-x)/2"),
    (
        "INT(x*FLOOR(x), x)",
        "-FLOOR(x)^3/6 - FLOOR(x)^2/4 + x^2*FLOOR(x)/2 - FLOOR(x)/12",
    ),
    # Unequally spaced jumps, non-periodic jumps, and geometrically growing arches get
    # no answer, since a split near the origin would be wrong away from it.
    ("INT(ABS(SIN(x) - 1/2), x)", "INT(ABS(SIN(x) - 1/2), x)"),
    ("INT(ABS(SIN(x^2)), x)", "INT(ABS(SIN(x^2)), x)"),
    ("INT(#e^x*ABS(SIN(x)), x)", "INT(#e^x*ABS(SIN(x)), x)"),
    ("INT(ABS(SIN(a*x)), x)", "INT(ABS(SIN(a*x)), x)"),
]


@pytest.mark.parametrize(("text", "expected"), STEP_ANTIDERIVATIVES, ids=str)
def test_a_step_function_is_integrated_across_all_its_jumps(text, expected):
    assert simp(text) == expected


KINKED_ANTIDERIVATIVES = [
    # A sign of a linear argument jumps once: each side is integrated alone, and the
    # two antiderivatives are joined continuously at the jump.
    ("INT(ABS(x), x)", "x*ABS(x)/2"),
    ("INT(SIGN(x)*x^2, x)", "x^2*ABS(x)/3"),
    ("INT(SIGN(x)*#e^ABS(x), x)", "#e^ABS(x)"),
    ("INT(#e^ABS(x), x)", "(#e^ABS(x) - 1)*SIGN(x)"),
    ("INT(2*x*#e^ABS(x)/ABS(x), x)", "2*#e^ABS(x)"),
    ("INT(x*ABS(2*x - 3), x)", "(2*x - 3)*(4*x + 3)*ABS(2*x - 3)/24"),
    ("INT(ABS(x - a), x)", "(x - a)*ABS(a - x)/2"),
    # `F(x)*SIGN(u)` is `SIGN(u)*(G(x) - G(x0))`, for `G` an antiderivative of `F` and
    # `x0` the zero of `u`, as Derive integrates it; other steps are constants at `x0`.
    ("INT(COS(x)*SIGN(x - 5), x)", "(SIN(x) - SIN(5))*SIGN(x - 5)"),
    ("INT(COS(x)*SIGN(x - a), x)", "(SIN(x) - SIN(a))*SIGN(x - a)"),
    (
        "INT(SIN(x)*CHI(5, x, inf), x)",
        "(COS(5) - COS(x))*SIGN(x - 5)/2 - COS(x)/2",
    ),
    ("INT(ABS(x)*#e^(-x^2), x)", "(1 - #e^(-x^2))*SIGN(x)/2"),
    ("INT(SIGN(x)/(x^2 + 1), x)", "ATAN(ABS(x))"),
    (
        "INT(SIGN(x)*SIGN(x - 2)*COS(x), x)",
        "((SIN(x) - SIN(2))*SIGN(x - 2) - SIN(2))*SIGN(x)",
    ),
    # Each side's antiderivative is written over the argument's absolute value, so
    # that it is real on its own side.
    ("INT(1/ABS(x), x)", "SIGN(x)*LN(ABS(x))"),
    ("INT(SIGN(x)/SQRT(ABS(x)), x)", "2*SQRT(ABS(x))"),
    # Terms with different jumps are integrated apart.
    (
        "INT(ABS(x - 1) + ABS(x + 1), x)",
        "(x - 1)*ABS(x - 1)/2 + (x + 1)*ABS(x + 1)/2",
    ),
]


@pytest.mark.parametrize(("text", "expected"), KINKED_ANTIDERIVATIVES, ids=str)
def test_a_sign_of_a_linear_argument_is_integrated_on_each_side(text, expected):
    assert simp(text) == expected


def _agrees_with_the_integral(integrand, antiderivative, low, high):
    """Whether the difference of `antiderivative` between `low` and `high` equals the
    definite integral of `integrand`, which is computed piece by piece between the
    jumps."""
    at = {end: re.sub(r"\bx\b", f"({end})", antiderivative) for end in (low, high)}
    integral = f"INT({integrand}, x, {low}, {high})"
    return simp(f"{at[high]} - ({at[low]}) - {integral}") == "0"


def test_a_function_in_pieces_is_integrated_with_its_own_arguments():
    """Each step's coefficient is integrated over `x` itself, so no `ABS(x - 5)` ends up
    inside a sine or a cosine, and the antiderivative agrees with the integral across
    each of the jumps, at 0, 2 and 5 (see
    `test_a_step_antiderivative_agrees_with_the_integral_far_from_the_origin`). The
    antiderivative takes seconds, so all of it is asked of the one computed here."""
    # From a comparison of Derive with the TI-Nspire.
    integrand = (
        "(-CHI(-inf, x, 0) + x*CHI(0, x, 2) + (2 - x)*CHI(2, x, 5)"
        " + SIN(x)*CHI(5, x, inf))"
    )
    answer = simp(f"INT({integrand}, x)")
    assert "INT" not in answer
    assert not re.search(r"(SIN|COS)\([^()]*ABS", answer)
    assert simp(answer) == answer
    for low, high in (("-1", "1"), ("1", "3"), ("3", "6")):
        assert _agrees_with_the_integral(integrand, answer, low, high), (low, high)


POLYNOMIAL_KINKS = [
    # Each zero of odd multiplicity is a kink, where the antiderivative of the integrand
    # with the sign taken out is joined continuously.
    ("INT(ABS(x^2 + 5*x + 6), x)", "((2*x^2 + 11*x + 14)*ABS(x + 2) + 1)*SIGN(x + 3)/6"),
    ("INT(ABS(x^2 - 1), x)", "((x^2 + x - 2)*ABS(x - 1) + 4)*SIGN(x + 1)/3"),
    (
        "INT(ABS(x^2 - 2), x)",
        "(x^3 - 6*x - 4*SQRT(2))*SIGN(x^2 - 2)/3 + 8*SQRT(2)*SIGN(x - SQRT(2))/3",
    ),
    ("INT(SIGN(x^2 - 1), x)", "(ABS(x - 1) - 2)*SIGN(x + 1)"),
    ("INT(x*ABS(x^2 - 1), x)", "(x + 1)*(x - 1)*ABS(x - 1)*ABS(x + 1)/4"),
    # The zeros meet at `a = 0`, where `x^2` has no kink.
    (
        "INT(ABS(x^2 - a^2), x)",
        "((x - a)*(x + 2*a)*ABS(a - x) + 4*a^3*SIGN(a))*SIGN(x + a)/3",
    ),
    # The zeros can't be written exactly.
    ("INT(ABS(x^5 - x - 1), x)", "INT(ABS(-x^5 + x + 1), x)"),
    # `x = a` meets `x = 1` at `a = 1`, away from `x = -1`, where the antiderivative of
    # `(x - a)*(x^2 - 1)` would vanish, and that leaves a jump.
    ("INT(ABS((x - a)*(x^2 - 1)), x)", "INT(ABS((a - x)*(x^2 - 1)), x)"),
]


@pytest.mark.parametrize(("text", "expected"), POLYNOMIAL_KINKS, ids=str)
def test_an_absolute_value_of_a_polynomial_is_integrated_across_its_zeros(
    text, expected
):
    assert simp(text) == expected


@pytest.mark.parametrize(
    ("integrand", "low", "high"),
    [
        ("#e^ABS(x)", "-2", "3"),
        ("x^2*SIGN(3 - x)", "-1", "5"),
        ("ABS(x)*ABS(x - 1)", "-2", "3"),
        ("ABS(COS(x))", "31/3", "113/3"),
        ("SIGN(SIN(x))", "-41/3", "-1/7"),
        ("x*ABS(SIN(x))", "-13", "17"),
        ("COS(x)*ABS(x - 1)*SIGN(x + 1)", "-2", "3"),
        ("ABS(x^2 - 2)", "-3", "5/2"),
        ("ABS(x^4 - 5*x^2 + 4)", "-3", "3"),
        ("ABS(x^2 - 1)^3", "-2", "3/2"),
        ("COS(x)*ABS(x^2 - 1)", "-2", "3"),
        ("x*FLOOR(x)", "-5/2", "100/3"),
    ],
)
def test_a_step_antiderivative_agrees_with_the_integral_far_from_the_origin(
    integrand, low, high
):
    """The antiderivative's difference equals the definite integral, which is computed
    piece by piece between the jumps."""
    antiderivative = simp(f"INT({integrand}, x)")
    assert _agrees_with_the_integral(integrand, antiderivative, low, high)


_X = sp.Symbol("x", real=True)


@pytest.mark.parametrize(
    "cases",
    [
        sp.Piecewise((1, _X < 1), (2, (_X > 0) & (_X < 4)), (3, True)),
        sp.Piecewise((1, (_X < -1) | (_X >= 2)), (2, ~(_X <= 0)), (3, True)),
        sp.Piecewise((_X, 2 * _X + 1 > 3 - _X / 2), (4, 0 >= -_X), (0, True)),
        sp.Piecewise((1, (_X > 0) & (_X > 2) & (_X < 2)), (2, _X > 5), (0, True)),
        # Conditions left to sympy: not linear, not rational, or not an inequality.
        sp.Piecewise((1, _X**2 < 2), (2, _X <= 5), (3, True)),
        sp.Piecewise((1, _X < sp.pi), (2, sp.sqrt(2) * _X < 5), (3, True)),
        sp.Piecewise((1, sp.Eq(_X, 1)), (2, sp.Ne(_X, 3) & (_X < 4)), (0, True)),
    ],
    ids=str,
)
@pytest.mark.parametrize(
    "span",
    [sp.Interval(0, 3), sp.Interval(-2, sp.Rational(9, 2)), sp.Interval(-sp.oo, sp.oo)],
    ids=str,
)
def test_the_cases_of_a_conditional_are_set_out_as_sympy_sets_them_out(cases, span):
    """An integral of a function defined by cases is taken over the part of the interval
    each case applies on. The parts are those sympy's `as_expr_set_pairs` gives, which
    turns a comparison of the variable with a number into a ray by solving it; here
    the ray is written down."""
    assert pipeline._cases_by_region(cases, span) == cases.as_expr_set_pairs(span)


@pytest.mark.parametrize(
    "cases",
    [
        sp.Piecewise((1, sp.sin(_X) > 0), (0, True)),
        # Conditions on more than one variable.
        sp.Piecewise((1, _X < 1), (2, sp.Symbol("y", real=True) < 2), (3, True)),
    ],
    ids=str,
)
def test_conditions_sympy_sets_out_no_cases_for_have_none(cases):
    span = sp.Interval(0, 3)
    with pytest.raises(NotImplementedError):
        cases.as_expr_set_pairs(span)
    with pytest.raises(NotImplementedError):
        pipeline._cases_by_region(cases, span)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("INT(ABS(x), x, a, b)", "b*ABS(b)/2 - a*ABS(a)/2"),
        ("INT(SIGN(x - a), x, 0, 1)", "ABS(a - 1) - ABS(a)"),
        ("INT(ABS(x - a), x, 0, b)", "(b - a)*ABS(a - b)/2 + a*ABS(a)/2"),
        ("INT(MAX(x, -x), x, a, b)", "b*ABS(b)/2 - a*ABS(a)/2"),
    ],
    ids=str,
)
def test_a_continuous_antiderivative_of_a_kink_is_taken_between_the_ends(
    text, expected
):
    """An antiderivative continuous on the whole line gives the integral for limits in
    either order, with no split at the jump and none on the order of the limits. A
    `SIGN(u)` times a multiple of `u` is written as an absolute value for the proof."""
    assert simp(text) == expected


def test_an_unevaluated_antiderivative_is_a_substitution():
    """`u = INT(F(x), x)` has `F(x)` for its derivative, as ODE.MTH's reductions use."""
    state = declaring("F")
    assert simp("INT(F(x)*#e^INT(F(x), x), x)", state=state) == "#e^INT(F(x), x)"


def test_a_reciprocal_absolute_value_is_integrated_between_its_zeros():
    """The zeros of `SIN(x)` are outside the domain, so the antiderivative needn't be
    continuous across them: on each stretch the sign is constant."""
    assert simp("INT(COT(x)/ABS(SIN(x)), x)") == "-1/ABS(SIN(x))"
    assert "INT" not in simp("INT((TAN(x) + 1)/ABS(TAN(x)), x)")


def test_an_absolute_value_of_a_parameter_is_integrated_for_each_sign():
    """For each sign of `x` the integrand is free of it. Integrated as it stands, the
    answer hides a constant `LN(x)` in `LN(x*(2*y - 1) - SQRT(y)*ABS(x))`, which ODE.MTH's
    homogeneous method turns into a wrong factor of its solution."""
    answer = simp("INT(1/(y*(-2-(-x-SQRT(y)*ABS(x))/(x*y))), y)")
    assert "INT" not in answer
    assert "x" not in answer.replace("SIGN(x)", "")


def test_a_real_integral_over_a_positive_parameter_is_real():
    """With `t` declared positive, the convergence condition drops out."""
    text = "INT((x^t - 1)/LN(x), x, 0, 1)"
    assert simp(text, declared("t :epsilon Real (0, inf)")) == "LN(t + 1)"


def test_logarithms_of_negative_arguments_cancel_on_the_declared_interval():
    context = declared("a :epsilon Real (-inf, -3)")
    text = "INT(COS(x)/(a + SIN(x)), x, 0, pi/2)"
    assert simp(text, context) == "LN(a + 1) - LN(a)"
    # Both a + 1 and a + COSH(1) stay negative up to the upper bound.
    context = declared("a :epsilon Real (-10, -3)")
    text = "INT(SINH(x)/(a + COSH(x)), x, 0, 1)"
    assert simp(text, context) == "LN(2*a + #e + #e^(-1)) - LN(2*a + 2)"


def test_both_halves_of_an_integral_use_all_the_parameter_bounds():
    # ABS splits the integral at pi. On both halves a^2*b - 1 is
    # strictly positive if at least one lower bound excludes 1.
    text = "INT(ABS(SIN(x))/(a^2*b + COS(x)), x, 0, 2*pi)"
    context = declared("a :epsilon Real [1, inf)", "b :epsilon Real (1, inf)")
    assert simp(text, context) == "-2*LN((a^2*b - 1)/(a^2*b + 1))"
    context = declared("a :epsilon Real [1, inf)", "b :epsilon Real [1, inf)")
    assert simp(text, context) == "INT(ABS(SIN(x))/(COS(x) + a^2*b), x, 0, 2*pi)"


def test_a_logarithmic_answer_depends_on_more_than_the_sign_of_the_parameter():
    text = "INT(SIN(x)/(a + COS(x)), x, 0, pi)"
    assert simp(text, declared("a :epsilon Real (1, inf)")) == "-LN((a - 1)/(a + 1))"
    # Both declarations give sympy the same positive symbol. The first
    # answer mustn't be reused where the denominator can vanish.
    assert simp(text, declared("a :epsilon Real (0, inf)")) == (
        "INT(SIN(x)/(COS(x) + a), x, 0, pi)"
    )


def test_a_parameter_dividing_the_integrand_makes_no_case():
    """At `c = 0` the integrand `x*#e^x/c` is undefined, so sympy's case for it is
    dropped. ODENTH.MTH's DSOLVE3 integrates such quotients of its constant `c3`."""
    assert simp("INT(x*#e^x/c, x)") == "#e^x*(x - 1)/c"
    assert simp("INT(x*#e^(-x)/c, x, 0, 1)") == "(#e - 2)*#e^(-1)/c"


def test_a_composition_in_the_denominator_needs_its_derivative():
    """A call of a non-polynomial argument beside other terms of a denominator has no
    elementary integral unless the numerator brings its derivative."""
    text = "INT((1+y+y^2)/(SIN(1/y)*(1+y+y^2)-y^2-y^3),y)"
    assert indefinite._beside_a_composition(to_sympy(parse(text), Context()))
    # The second integrand is the derivative of LN(SIN(1/y) + y^3).
    text = "INT((3*y^2-COS(1/y)/y^2)/(SIN(1/y)+y^3),y)"
    assert not indefinite._beside_a_composition(to_sympy(parse(text), Context()))


def test_a_real_integral_with_an_exponential_is_real_for_both_signs_of_its_rate():
    assert simp("INT((1 - #e^(a*x))/x, x, 0, 1)") == (
        "IF(a > 0, LN(a) - EI(a) + euler_gamma, IF(a = 0, 0, LN(-a) - EI(a) + "
        "euler_gamma))"
    )
    assert simp("INT((#e^(a*x) - 1)/x, x, 0, 1)") == (
        "IF(a > 0, -LN(a) + EI(a) - euler_gamma, IF(a = 0, 0, -LN(-a) + EI(a) - "
        "euler_gamma))"
    )
    assert simp("INT((1 - #e^(a*b*x) + x)/x, x, 0, 1)") == (
        "IF(a*b > 0, LN(a*b) - EI(a*b) + euler_gamma + 1, IF(a*b = 0, 1, "
        "LN(-a*b) - EI(a*b) + euler_gamma + 1))"
    )


def test_a_constant_denominator_factor_still_allows_the_exponential_rule():
    a, x = sp.symbols("a x", real=True)
    head = sp.Integral((sp.exp(a * x) - 1) / (2 * x), (x, 0, -1))
    value = special.by_a_definite_rule(head)
    assert value is not None
    assert value.subs(a, 1) == (sp.Ei(-1) - sp.EulerGamma) / 2
    assert value.subs(a, 0) == 0


def test_a_logarithm_can_hide_an_imaginary_part_in_a_definite_integral():
    # Give the general check sympy's answer directly. The rule for this
    # integrand normally answers before sympy gets to it.
    # The IF in one summand doesn't protect the logarithm in another.
    a, x = sp.symbols("a x", real=True)
    rate = a - 1
    head = sp.Integral((1 - sp.exp(rate * x)) * (1 + x) / x, (x, 0, 1))
    regular = sp.Piecewise((-1, sp.Eq(rate, 0)), ((1 - sp.exp(rate)) / rate, True))
    given = sp.log(rate) - sp.Ei(rate) + sp.EulerGamma + 1 + regular
    checked = definite.real_where_real(head, given)
    assert checked.subs(a, 0) == sp.EulerGamma - sp.Ei(-1) + sp.exp(-1)
    assert checked.subs(a, 1) == 0


def test_an_unproved_logarithm_of_several_parameters_is_rejected():
    a, b, x = sp.symbols("a b x", real=True)
    head = sp.Integral((1 - sp.exp(a * b * x)) / x, (x, 0, 1))
    given = sp.log(a * b) - sp.Ei(a * b) + sp.EulerGamma
    assert definite.real_where_real(head, given) == head


def test_a_real_integral_to_a_symbolic_limit_is_real():
    """With the limit's sign unknown, the integrand is real on the whole line, so an
    answer with `#i` must be proved real. Sympy's is right only for positive `z`, so
    the integral is worked out for each sign of `z`."""
    assert simp("INT((1 - #e^(-u))/u, u, 0, z)") == (
        "IF(z < 0, LN(-z) - EI(-z) + euler_gamma, IF(z = 0, 0, LN(z) - EI(-z) + "
        "euler_gamma))"
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # The integrand averaged with its reflection about the middle of the interval
        # is constant, or simpler, or zero.
        ("INT(SIN(x)^n/(SIN(x)^n + COS(x)^n), x, 0, pi/2)", "pi/4"),
        ("INT(LN(x)/LN(x*(1 - x)), x, 0, 1)", "1/2"),
        ("INT(1/(1 + TAN(x)^r), x, 0, pi/2)", "pi/4"),
        ("INT((1 + x)^3*COS(x)/(1 + 3*x^2), x, -1, 1)", "2*SIN(1)"),
        # Odd about the middle, whatever the sign of `c`.
        ("INT(x^3*COS(x)*SQRT(1 - x^2), x, -c, c)", "0"),
        ("INT(x^5*#e^(x^2)*COS(x), x, -1, 1)", "0"),
        # Odd too, but not integrable.
        ("INT(1/x^3, x, -1, 1)", "?"),
        ("INT(1/x - 1/(1 - x), x, 0, 1)", "?"),
    ],
)
def test_a_definite_integral_is_taken_of_the_integrand_and_its_reflection(
    text, expected
):
    assert simp(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # A polynomial times a Gaussian over the line; `s` can't be 0 where the
        # integrand is defined.
        (
            "INT(#e^(m*x/s^2 - x^2/(2*s^2)), x, -inf, inf)",
            "SQRT(2)*SQRT(pi)*#e^(m^2/(2*s^2))*ABS(s)",
        ),
        ("INT(x*#e^(-(x - m)^2/2), x, -inf, inf)", "SQRT(2)*SQRT(pi)*m"),
        ("INT(x^2*#e^(-x^2), x, -inf, inf)", "SQRT(pi)/2"),
        # Bose-Einstein integrals, by the geometric series of the denominator.
        ("INT(x^3/(#e^x - 1), x, 0, inf)", "pi^4/15"),
        ("INT(x/(#e^(2*x) - 1), x, 0, inf)", "pi^2/24"),
        ("INT(SQRT(x)/(#e^x - 1), x, 0, inf)", "SQRT(pi)*ZETA(3/2)/2"),
        ("INT(1/(#e^x - 1), x, 0, inf)", "inf"),
        # The log-sine integrals.
        ("INT(LN(SIN(x)), x, 0, pi/2)", "-pi*LN(2)/2"),
        ("INT(LN(COS(x)), x, 0, pi/2)", "-pi*LN(2)/2"),
        ("INT(LN(SIN(x)), x, 0, pi)", "-pi*LN(2)"),
        # `x = r*u` takes the parameter out, for either sign of `r`.
        ("INT(x*SQRT((r - x)/r)/SQRT((x + r)/r), x, 0, r)", "(4 - pi)*r^2/4"),
        ("INT(x*SQRT((r - x)/r)/SQRT((x + r)/r), x, -r, 0)", "-(pi + 4)*r^2/4"),
        ("INT(1/SQRT(a^2 - x^2), x, 0, a)", "pi*SIGN(a)/2"),
    ],
)
def test_a_definite_integral_without_an_antiderivative_is_found_by_rule(
    text, expected
):
    assert simp(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # A `?` picked only at the points between the cases doesn't count; one picked
        # on a stretch of the interval does.
        (
            "INT(IF(0 < x < 0.8, 23*x/8 - 5/2, IF(0.8 < x < 6, -0.2, "
            "IF(6 < x < 10, -SQRT(621*x - 3710)/20, ?))), x, 0, 10)",
            "-17873/2025",
        ),
        ("INT(IF(6 < x < 10, -SQRT(621*x - 3710)/20, ?)^2, x, 6, 10)", "629/50"),
        ("INT(IF(0 < x < 1, x, IF(1 < x < 2, 1, ?)), x, 0, 3)", "?"),
        # Up to a variable, the `?` may or may not be reached, so the integral stands.
        (
            "INT(IF(0 < x < 1, x, IF(1 < x < 2, 1, ?)), x, 0, t)",
            "INT(IF(0 < x < 1, x, IF(1 < x < 2, 1, ?)), x, 0, t)",
        ),
        ("INT(IF(x < 1, -x, x), x, -2, 5)", "27/2"),
        ("INT(-x*CHI(-inf, x, 1) + x*CHI(1, x, inf), x, -2, 5)", "27/2"),
        # Infinite intervals.
        ("INT(IF(x < 1, #e^(-1), #e^(1 - 2*x)), x, 0, inf)", "3*#e^(-1)/2"),
        ("INT(#e^(-ABS(x - 1)), x, 0, inf)", "(2*#e - 1)*#e^(-1)"),
        ("INT(#e^(-ABS(x - 1) - x), x, 0, inf)", "3*#e^(-1)/2"),
        ("INT(#e^(-ABS(x - 1) - x), x, 0, 2)", "(3*#e^2 - 1)*#e^(-3)/2"),
        ("INT(#e^(-ABS(x)), x, -inf, inf)", "2"),
        ("INT(SIGN(x)*#e^(-ABS(x)), x, -inf, inf)", "0"),
        ("INT(#e^(-MAX(x, 0)), x, -inf, 0)", "inf"),
        ("INT(ABS(SIN(t) + SIN(2*t - pi/2)), t, 0, 2*pi)", "3*SQRT(3)"),
        ("INT(ABS(SIN(x))*COS(2*x), x, -pi, pi)", "-4/3"),
        # Tests not on the variable are kept, each case integrated.
        ("INT(IF(p > 0, x, x^2), x)", "IF(p > 0, x^2/2, x^3/3)"),
        ("INT(IF(p > 0, x, x^2), x, 0, 1)", "IF(p > 0, 1/2, 1/3)"),
    ],
)
def test_a_function_defined_by_cases_is_integrated_case_by_case(text, expected):
    assert simp(text) == expected


def test_a_function_defined_by_cases_is_integrated_up_to_a_variable_past_its_tests():
    context = declared("a :epsilon Real (2, inf)")
    assert simp("INT(IF(x < 1, x, 1), x, 0, a)", context) == "a - 1/2"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Up to its own variable, from the side of the lower end, and up to another,
        # past the pole.
        ("INT(1/x, x, -3, x)", "LN(-x/3)"),
        ("INT(1/(t - 1), t, -3, x)", "IF(x <= 1, LN(1 - x) - 2*LN(2), ?)"),
        # Sympy's answer is on the polar plane, `-POLYLOG(2, (x - 1)*EXP_POLAR(pi*#i))`.
        ("INT(LN(x)/(x - 1), x)", "-POLYLOG(2, 1 - x)"),
    ],
)
def test_an_integral_with_logarithms_is_written_where_it_is_real(text, expected):
    assert simp(text) == expected
