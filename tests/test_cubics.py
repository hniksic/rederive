"""One real root and three, through Factor, Expand and integration.

Derive 6.10 splits both of Michel Beaudin's examples over real factors, and
integrates the first with two logarithms and an arctangent, the second with
three logarithms. Check the expressions as read back from the worksheet.
"""

import pytest
import sympy as sp
from simplifying import parse, simp

from rederive.engine.computing import to_sympy


@pytest.mark.parametrize(
    "denominator, numerator, degrees",
    [
        ("x^3 + 3*x + 1", "1", [1, 2]),
        ("x^3 - 3*x + 1", "1", [1, 1, 1]),
        ("x^3 - x^2 + 1", "1", [1, 2]),
        ("2*x^3 + 3*x^2 + 5*x + 1", "2*x^2 + 3*x + 1", [1, 2]),
        ("2*x^3 + 3*x^2 - 5*x + 1", "x^2 + 2*x + 3", [1, 1, 1]),
    ],
)
def test_real_cubic_factors_fractions_and_antiderivatives(denominator, numerator, degrees):
    fraction = f"({numerator})/({denominator})"
    # Each denominator is irreducible over the rationals.
    assert simp(f"EXPAND(1/({denominator}), Rational, x)") == f"1/({denominator})"
    factored = simp(f"FACTOR({denominator}, Radical, x)")
    expanded = simp(f"EXPAND({fraction}, Radical, x)")
    integral = simp(f"INT({fraction}, x)")
    for text in (factored, expanded, integral):
        assert "#i" not in text and "ROOT_SUM" not in text
    assert integral.count("LN(") == len(degrees)
    assert integral.count("ATAN(") == int(2 in degrees)

    p = to_sympy(parse(denominator))
    (x,) = p.free_symbols
    product, terms, primitive = (to_sympy(parse(t)) for t in (factored, expanded, integral))
    assert sorted(sp.degree(f, x) for f in sp.Mul.make_args(product) if f.has(x)) == degrees
    assert terms.is_Add
    assert {sp.degree(sp.denom(t), x) for t in terms.args} == set(degrees)

    # Check all three results independently of the simplifier's ability to
    # reduce the trigonometric identities or the products of cube roots.
    original = to_sympy(parse(fraction))
    for difference in (product - p, terms - original, primitive.diff(x) - original):
        for point in (-2, 0, 3):
            assert abs(difference.subs(x, point).evalf(40)) < 1e-30


@pytest.mark.parametrize("polynomial", ["x^3 + 3*x + 1", "x^3 - 3*x + 1"])
def test_cubic_integral_is_compact_as_an_operand(polynomial):
    fraction = f"1/({polynomial})"
    assert simp(f"DIF(INT({fraction}, x), x)") == fraction


def test_cardano_radicals_are_consistent_in_products_squares_and_arctangents():
    for text in (
        "FACTOR(x^3 + 3*x + 1, Radical, x)",
        "EXPAND(1/(x^3 + 3*x + 1), Radical, x)",
        "INT(1/(x^3 + 3*x + 1), x)",
    ):
        answer = simp(text)
        for sign in ("+", "-"):
            assert f"(4*SQRT(5) {sign} 4)^(1/3)" in answer
            assert f"(SQRT(5) {sign} 1)^(1/3)" not in answer


def test_long_division_before_the_cubic_partial_fractions():
    fraction = "(x^4 + 1)/(x^3 - 3*x + 1)"
    original = to_sympy(parse(fraction))
    (x,) = original.free_symbols
    expanded = to_sympy(parse(simp(f"EXPAND({fraction}, Radical, x)")))
    integral = simp(f"INT({fraction}, x)")
    assert integral.count("LN(") == 3
    assert expanded.is_Add and x in expanded.args
    for result in (expanded, to_sympy(parse(integral)).diff(x)):
        assert abs((result - original).subs(x, 2).evalf(40)) < 1e-30
