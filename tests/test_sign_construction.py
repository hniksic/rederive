"""Signs shared by several heads, before their definitions are expanded."""

import pytest
from simplifying import declared, simp


def test_a_sign_consumes_the_entire_chain_of_increasing_odd_functions():
    inner = "ATAN(" * 12 + "SINH(x)" + ")" * 12
    assert simp(f"SIGN(({inner})^(-3))") == "SIGN(x)"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("SIGN(ATAN(1 - #e^SINH(x)))", "-SIGN(x)"),
        ("SIGN(ATAN(SINH((x^2-1)/(x-1)))^(-3))", "SIGN(x + 1)"),
        ("ABS(x)*ABS(SINH(x))", "x*(#e^x - #e^(-x))/2"),
        ("ABS(x*SINH((x^3-x)/(x^2-1)))", "x*(#e^x - #e^(-x))/2"),
        ("SIGN((x^3-x)/(x^2-1))*SINH(x)", "#e^ABS(x)/2 - #e^(-ABS(x))/2"),
        ("SIGN(1 - #e^x)*SIN(x)", "-SIN(ABS(x))"),
    ],
)
def test_signs_survive_finishing_an_inner_argument(text, expected):
    assert simp(text) == expected
    assert simp(expected) == expected


def test_only_the_provably_real_factors_pair():
    context = declared("z :epsilon Complex")
    assert simp("ABS(x*ATAN(x)*z)", context) == "x*ATAN(x)*ABS(z)"
    assert simp("SIGN(ATAN(z)^3)", context) == "SIGN(ATAN(z)^3)"
    assert simp("SIGN(z)*SIN(z)", context) == "SIGN(z)*SIN(z)"


def test_a_computed_complex_number_has_the_same_sign_as_a_literal():
    result = simp("SIGN(ACOS(-2)/3)")
    z = "(pi - #i*LN(SQRT(3) + 2))"
    assert result == simp(f"{z}/ABS({z})")
    assert simp(result) == result


@pytest.mark.parametrize("zero", ["SIN(x)^2 + COS(x)^2 - 1", "(x^2-1)/(x-1) - x - 1"])
def test_a_computed_zero_has_the_same_indeterminate_sign_as_a_literal(zero):
    assert simp(f"SIGN({zero})") == "±1"
    assert simp(f"STEP({zero})") == "±1/2 + 1/2"


def test_two_independent_zero_signs_do_not_make_a_square():
    assert simp("SUBST(SIGN(x)*SIGN(y),[x,y],[0,0])") == "±1"
    assert simp("SIGN(SIN(x)^2+COS(x)^2-1)*SIGN((y^2-1)/(y-1)-y-1)") == "±1"


def test_substitution_uses_the_same_sign_at_zero():
    assert simp("SUBST(SIGN(x), x, 0)") == "±1"
    assert simp("SUBST(STEP(x), x, 0)") == "±1/2 + 1/2"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ABS(x) + SIGN(x)", "ABS(x) + SIGN(x)"),
        ("x*SIGN(x) + ABS(x)", "ABS(x) + x*SIGN(x)"),
        ("ABS(x) + SIGN(x) + ABS(y) + SIGN(y)", "ABS(x) + SIGN(x) + (y + 1)*SIGN(y)"),
    ],
)
def test_only_real_arguments_let_sign_and_absolute_value_share_a_row(text, expected):
    context = declared("x :epsilon Complex")
    assert simp(text, context) == expected
    assert simp(expected, context) == expected


def test_collecting_signs_preserves_the_arguments_of_other_calls():
    assert simp("ABS(x)*SIGN(ABS(x)-2) + SIGN(ABS(x)-2)*SIGN(x)") == (
        "(x + 1)*SIGN(x)*SIGN(ABS(x) - 2)"
    )


def test_cancellation_brings_a_sign_and_its_argument_together():
    assert simp("(x^2-1)/(x-1)*SIGN(x+1)") == "ABS(x + 1)"


@pytest.mark.parametrize("domain", ["Real [-1, 1]", "Complex"])
def test_a_common_sign_keeps_a_nonpolynomial_coefficient_together(domain):
    context = declared(f"x :epsilon {domain}")
    text = "x*SIGN(x + 1) - 3*FLOOR(x/3)*SIGN(x + 1)"
    assert simp(text, context) == "SIGN(x + 1)*MOD(x, 3)"


@pytest.mark.parametrize(("source", "expected"), [
    ("x*(SIGN(a)+1)+SIGN(a)*y", "(x + y)*SIGN(a) + x"),
    ("(SIGN(x)+1)^2+(SIGN(x)+1)", "3*SIGN(x) + 3"),
    ("(x*SIGN(y)+SIGN(x))*SIGN(x)+x*SIGN(y)", "(ABS(x) + x)*SIGN(y) + 1"),
    (
        "SIGN(a)*(x+#i*y)*ABS(x)+ABS(a)*SIGN(x)+y",
        "(x^2 + a + #i*x*y)*SIGN(a)*SIGN(x) + y",
    ),
])
def test_a_sign_coefficient_is_constructed_on_the_remaining_axes(source, expected):
    assert simp(source) == expected
    assert simp(expected) == expected
