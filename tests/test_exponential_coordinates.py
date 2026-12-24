"""Exponential arithmetic uses the same names at every nesting depth."""

import pytest
import sympy as sp
from simplifying import declared, simp

from rederive.engine.context import Context, Direction
from rederive.engine.exponentials import (
    exponential_generators, primitive_power,
)
from rederive.engine.normal import normal_form
from rederive.engine.printer import author_text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a + (#e^x - 1)/(#e^(x/2) + 1)", "#e^(x/2) + a - 1"),
        ("SIN((#e^x - 1)/(#e^(x/2) + 1))", "SIN(#e^(x/2) - 1)"),
        ("(#e^(x + y) - #e^x)/(#e^y - 1)", "#e^x"),
        ("(#e^(x*(y + 1)) - 1)/(#e^((x*y + x)/2) + 1)", "#e^(x*(y + 1)/2) - 1"),
        (
            "(#e^(2*(a + 1)*(t + 1)) - 1)/(#e^((a + 1)*(t + 1)) + 1)",
            "#e^((a + 1)*(t + 1)) - 1",
        ),
        ("1/(4^(-x) + 1)", "2^(2*x)/(2^(2*x) + 1)"),
        ("2^(n + 1)*n - 2^(n + 1)", "2^(n + 1)*(n - 1)"),
    ],
)
def test_exponential_coordinates_survive_readback(text, expected):
    assert simp(text) == expected
    assert simp(expected) == expected


@pytest.mark.parametrize("direction", list(Direction))
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("4^n", "2^(2*n)"),
        ("8^x", "2^(3*x)"),
        ("36^x", "6^(2*x)"),
        ("(1/8)^x", "2^(-3*x)"),
        ("(4/9)^x", "(2/3)^(2*x)"),
        ("2^x/4^x", "2^(-x)"),
        ("SIN(4^x)", "SIN(2^(2*x))"),
        ("LN(4^x)", "2*LN(2)*x"),
    ],
)
def test_positive_rational_bases_have_one_spelling(text, expected, direction):
    context = Context(exponential=direction)
    assert simp(text, context) == expected
    assert simp(expected, context) == expected


def test_perfect_power_search_is_bounded():
    x = sp.Symbol("x", real=True)
    large = sp.Integer(2)**1000
    assert primitive_power(large**x) == (large, x)
    assert primitive_power((9 / large)**x) == (9 / large, x)
    assert simp("2^(1000*x)*3^x") == "2^(1000*x)*3^x"
    assert simp("2^(1000*x)*3^(1000*x)") == "6^(1000*x)"


def test_quotients_cancel_in_the_arithmetic_itself():
    x = sp.Symbol("x", real=True)
    assert normal_form(4**x) == 2 ** (2 * x)
    assert normal_form((4**x - 1) / (2**x + 1)) == 2**x - 1
    assert normal_form(4**x - 2 ** (2 * x)) == 0
    quotient = (sp.exp(-x) - 1) / (sp.exp(-x / 2) + 1)
    assert normal_form(quotient) == sp.exp(-x / 2) - 1


def test_positivity_is_local_to_the_declaration():
    expression = "(a^x - 1)/(a^(x/2) + 1)"
    assert simp(expression, declared("a :epsilon Real (0, inf)")) == "a^(x/2) - 1"
    assert simp(expression) == expression


@pytest.mark.parametrize("degree", [23, 24, 25, 10**30])
def test_lattice_degree_is_bounded_before_the_gcd(degree):
    x = sp.Symbol("x", real=True)
    a, b = sp.Dummy(), sp.Dummy()
    names = {a: sp.exp(degree * x), b: sp.exp(x)}
    top, bottom, back = exponential_generators([a - 1], [b - 1], names)
    if degree > 24:
        assert (top, bottom, back) == ([a - 1], [b - 1], names)
    else:
        t = bottom[0] + 1
        assert t.is_Dummy and back[t] == sp.exp(x)
        assert top == [t**degree - 1]


def test_worksheet_grouping_uses_the_supplied_factors():
    x = sp.Symbol("x", real=True)
    value = x * sp.exp(x) + sp.exp(x) + sp.exp(2 * x)
    from rederive.engine.pipeline import _constructed
    selected = _constructed(value, Context())
    assert sp.expand_mul(selected) == value
    assert author_text(selected) == "#e^(2*x) + #e^x*(x + 1)"
    assert author_text(_constructed(sp.sin(value), Context())) == "SIN(#e^(2*x) + #e^x*(x + 1))"


@pytest.mark.parametrize(("source", "expected"), [
    ("COSH(x)^2/SINH(x)-COSH(x)", "(#e^x + #e^(-x))/(#e^(2*x) - 1)"),
    ("COSH(x)^2/SINH(x)-SINH(x)", "2*#e^x/(#e^(2*x) - 1)"),
    ("SINH(x)^2/COSH(x)-COSH(x)", "-2*#e^x/(#e^(2*x) + 1)"),
    ("SINH(x)^2/COSH(x)-SINH(x)", "(#e^(-x) - #e^x)/(#e^(2*x) + 1)"),
    ("COSH(x/2)^2/SINH(x/2)-COSH(x/2)", "(#e^(x/2) + #e^(-x/2))/(#e^x - 1)"),
    (
        "COSH(x+y)^2/SINH(x+y)-COSH(x+y)",
        "(#e^(-x - y) + #e^(x + y))/(#e^(2*x + 2*y) - 1)",
    ),
    (
        "COSH(x)^2/((a+1)*SINH(x)-a*SINH(x))-((a+1)*COSH(x)-a*COSH(x))",
        "(#e^x + #e^(-x))/(#e^(2*x) - 1)",
    ),
    (
        "SIN(COSH(x)^2/SINH(x)-COSH(x))",
        "SIN((#e^x + #e^(-x))/(#e^(2*x) - 1))",
    ),
    (
        "x + COSH(x)^2/SINH(x)-COSH(x)",
        "x + (#e^x + #e^(-x))/(#e^(2*x) - 1)",
    ),
    (
        "x*COSH(x)^2/SINH(x)-x*COSH(x)",
        "x*(#e^x + #e^(-x))/(#e^(2*x) - 1)",
    ),
    ("#e^x+1/(#e^(2*x)+1)", "#e^x + 1/(#e^(2*x) + 1)"),
])
def test_one_exponential_fraction_in_a_sum(source, expected):
    assert simp(source) == expected
    assert simp(expected) == expected


def test_reduced_laurent_numerator_is_constructed_before_printing():
    x = sp.Symbol("x", real=True)
    for base in (sp.E, sp.Integer(2)):
        t = base**x
        c, s = t + 1/t, t - 1/t
        result = normal_form(c**2/(2*s) - c/2)
        assert result == c/(base**(2*x) - 1)
        # Clear the original denominator and check the identity with
        # the two inverse monomials interpreted in the same ring.
        z = sp.Symbol("z")
        observed = result.xreplace({t: z, base**(-x): 1/z, base**(2*x): z**2})
        top, bottom = z + 1/z, z - 1/z
        assert sp.cancel(2*bottom*observed - (top**2 - top*bottom)) == 0


def test_an_unavailable_axis_never_opens_the_fraction_field(monkeypatch):
    from rederive.engine.exponentials import exponential_rows

    def unexpected(*args):
        pytest.fail("unbounded or unrelated exponentials entered QQ(t)")

    monkeypatch.setattr(sp, "field", unexpected)
    x, y = sp.symbols("x y", real=True)
    a = sp.Symbol("a")
    for value in (
        sp.exp(x) + 1/(sp.exp(10**30*x) + 1),
        sp.exp(x) + 1/(sp.exp(2*x) + 1)**(10**30),
        sp.exp(x) + 1/(sp.exp(y) + 1),
        a**x + 1/(a**(2*x) + 1),
    ):
        assert exponential_rows(value, unexpected) == value


def test_integral_offsets_stay_in_the_scale_during_polynomial_division():
    # The factor 2 in 2^(n+1) must cancel the 2 in LN(x^2).
    # Folding it into the exponent too early hides the common divisor.
    a, b = "LN(x^2)", "2^(n+1)"
    for source, expected in (
        (f"({a}^2-({b})^2)/({a}+{b})", "2*LN(ABS(x)) - 2^(n + 1)"),
        (f"({b}+{a})^2/(({b})^2-{a}^2)", "(LN(ABS(x)) + 2^n)/(2^n - LN(ABS(x)))"),
    ):
        assert simp(source) == expected
        assert simp(expected) == expected
