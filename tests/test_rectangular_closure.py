"""A rectangular value uses the same quotient rules however its factors arise."""

import pytest
from simplifying import simp


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        ("((x+#i)*ABS(x)+(x+#i))/(y+1)", "(ABS(x) + 1)*(x + #i)/(y + 1)"),
        ("2^(n+1)*(x-#i)+2^(n+1)/x", "2^(n + 1)*(x^2 + 1 - #i*x)/x"),
        ("x*(1/2+#i*(1/x+1))", "x/2 + #i*(x + 1)"),
        ("2*(x+1)*(y+#i)", "2*(x + 1)*(y + #i)"),
        (
            "(1+#e)/(x+1)+(1+#e)*(x-#i)",
            "(#e + 1)*(x^2 + x + 1 - #i*(x + 1))/(x + 1)",
        ),
    ],
)
def test_the_remaining_real_factor_decides_the_rectangular_quotient(text, answer):
    assert simp(text) == answer
    assert simp(answer) == answer


def test_many_products_can_contribute_to_one_rectangular_coefficient():
    # 64 products of terms, but just four powers in the norm.
    a = "(x^3+x^2+x+1)"
    b = "(x^3-x^2+x-1)"
    assert simp(f"({a}+#i*{b})*({a}-#i*{b})") == "2*x^6 + 6*x^4 + 6*x^2 + 2"


@pytest.mark.parametrize("coefficient", ["SQRT(x)", "LN(5*x)"])
def test_formal_collection_allows_coefficients_that_can_be_complex(coefficient):
    a, b = "(x-#i)", coefficient
    result = simp(f"({a}-{b})^2 + 4*{a}*{b}")
    assert result.count("#i") == 1
    assert simp(result) == result


def test_an_inverse_in_a_sum_needs_more_than_the_polynomial_relation():
    # At x = -1 the denominator is 2*#i and the conjugate vanishes.
    expression = "1/(SQRT(x) + #i) + #i*x"
    assert simp(expression) == expression


@pytest.mark.parametrize(("source", "expected"), [
    ("x + x*SIGN(a) + #i*y*SIGN(a)", "(x + #i*y)*SIGN(a) + x"),
    ("x + SIGN(a)/x + (x+#i*y)*SIGN(a)", "(x^2 + 1 + #i*x*y)*SIGN(a)/x + x"),
    ("y + ABS(x)*(x+#i*y) + SIGN(x)/x", "(x^3 + 1 + #i*x^2*y)*SIGN(x)/x + y"),
])
def test_one_sign_applies_to_the_complete_rectangular_coefficient(source, expected):
    assert simp(source) == expected
    assert simp(expected) == expected
