"""Power constructors see one head or the factors of one product."""

import pytest
import sympy as sp
from simplifying import declared, simp

from rederive.engine import powers
from rederive.engine.context import Branch, Context, Direction
from rederive.engine.pipeline import _solver_scalar


def test_logarithms_select_a_finished_base():
    x, y, a = sp.symbols("x y a")
    base = sp.sin((x + 1) * (y + 1))
    power = sp.exp(a * (sp.log(base) + sp.log(y)))
    assert powers.power(power, Context()) == base**a * y**a


def test_solver_power_collection_stops_at_other_calls():
    x, y, a = sp.symbols("x y a")
    call = sp.cos(y**a / y)
    assert _solver_scalar(x**a * call / x, Context()) == x ** (a - 1) * call


def test_same_base_powers_meet_before_the_sum_clears_denominators():
    assert simp("(x^n/x + y)^2") == "(x^(n - 1) + y)^2"
    assert simp("x^n/x - x^(n - 1)") == "0"


@pytest.mark.parametrize("direction", list(Direction))
def test_rational_bases_agree_even_with_repeated_logarithms(direction):
    expression = "SIN(3^(LN(2)^2)) - SIN(#e^(LN(2)^2*LN(3)))"
    assert simp(expression, Context(exponential=direction)) == "0"


def test_only_any_branch_combines_unspecified_bases():
    expression = "x^(2*k)*y^(2*k)"
    assert simp(expression) == expression
    any_branch = Context(branch=Branch.ANY)
    assert simp(expression, any_branch) == "(x*y)^(2*k)"
    assert simp("(x*y)^(2*k)", any_branch) == "(x*y)^(2*k)"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("RE((-8)^(1/3))", "-2"),
        ("(-8)^(1/3)/SQRT(-1)", "2*#i"),
        ("RE((-8)^(-2/3))", "1/4"),
        ("(-x^2 - 1)^(1/3)", "-(x^2 + 1)^(1/3)"),
        ("2*#e^(#i*pi/7)", "2*#e^(#i*pi/7)"),
        ("(-1)^(1/6)*(-1)^(1/6)", "1/2 + SQRT(3)*#i/2"),
        ("(-1)^(1/2)*(-1)^(-1/6)", "1/2 + SQRT(3)*#i/2"),
        ("(-1)^(1/14)*(-1)^(1/14)", "#e^(#i*pi/7)"),
    ],
)
def test_real_odd_roots_and_complex_exponentials_keep_their_branches(text, expected):
    real = Context(branch=Branch.REAL)
    assert simp(text, real) == expected
    assert simp(expected, real) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("x^(1/6)", "x^(1/6)"),
        ("x^(-5/12)", "1/x^(5/12)"),
        ("INT(x^(1/6), x)", "6*x^(7/6)/7"),
        ("SQRT(x)^(1/3)", "x^(1/6)"),
        ("(x^(1/6))^3", "SQRT(x)"),
        ("x^(1/6)*x^(5/6)", "x"),
        ("SQRT(x^(1/3))", "SQRT(x^(1/3))"),
        ("SQRT(x^(1/3))^2 - x^(1/3)", "0"),
        ("(x^(1/3))^(1/4) < 2", "0 <= x < 4096"),
        ("SQRT(x^(2/3))", "ABS(x)^(1/3)"),
        ("(x-1)/(SQRT(x)-1) + y^(1/3)", "SQRT(x) + y^(1/3) + 1"),
    ],
)
def test_real_keeps_a_power_until_its_branch_would_change(text, expected):
    context = Context(branch=Branch.REAL)
    assert simp(text, context) == expected
    assert simp(expected, context) == expected


@pytest.mark.parametrize(
    ("text", "at_minus_one"),
    [
        ("(x^(1/6)+1)^2 - 2*x^(1/6) - 1 - x^(1/3)", "3/2 + SQRT(3)*#i/2"),
        ("x^(1/6) . x^(1/6)", "1/2 + SQRT(3)*#i/2"),
        ("x^(1/6)*{x^(1/6)}", "{1/2 + SQRT(3)*#i/2}"),
        ("PROG(t := x^(1/6), t :* t, t)", "1/2 + SQRT(3)*#i/2"),
        ("PROG(t := SQRT(x), t :/ x^(1/6), t)", "1/2 + SQRT(3)*#i/2"),
        ("[x^(1/6)]*[x^(1/6)]", "1/2 + SQRT(3)*#i/2"),
        ("[x^(1/6)] DOTPRODUCT [x^(1/6)]", "1"),
        ("[x^(1/6),0] CROSSPRODUCT [0,x^(1/6)]", "1/2 + SQRT(3)*#i/2"),
        ("[[x^(1/6)]]^2", "[[1/2 + SQRT(3)*#i/2]]"),
        ("[[x^(1/6)]]*[[x^(1/6)]]", "[[1/2 + SQRT(3)*#i/2]]"),
        ("DET([[x^(1/6),0],[0,x^(1/6)]])", "1/2 + SQRT(3)*#i/2"),
        ("PRODUCT([x^(1/6),x^(1/6)])", "1/2 + SQRT(3)*#i/2"),
        ("PRODUCT(x^(1/6),k,1,2)", "1/2 + SQRT(3)*#i/2"),
        ("(1+x^(1/3))*x^(1/6)+2", "2"),
        ("(1+x^(1/3))*SQRT(x)+2", "2"),
        ("x^(1/6)*x^(1/3)/x^(1/6)", "-1"),
        ("(x^(1/6)+LN(2)+LN(3)-LN(6))^2", "1/2 + SQRT(3)*#i/2"),
        ("(x^(1/6)+LN(2)+LN(3)-LN(6))*x^(1/6)", "1/2 + SQRT(3)*#i/2"),
        (
            "((y+1)*x^(1/6)-y*x^(1/6))*x^(1/6)*SIN(x)",
            "-(1 + SQRT(3)*#i)*SIN(1)/2",
        ),
        (
            "((x^(1/6)+1)^2 - 2*x^(1/6) - 1 - x^(1/3))*COS(pi*(x+1))",
            "3/2 + SQRT(3)*#i/2",
        ),
    ],
)
def test_real_products_exposed_by_arithmetic_keep_their_branches(text, at_minus_one):
    context = Context(branch=Branch.REAL)
    answer = simp(text, context)
    assert simp(answer, context) == answer
    assert simp(f"SUBST({answer}, x, -1)", context) == at_minus_one


@pytest.mark.parametrize(
    ("text", "point", "expected"),
    [
        ("SQRT((SQRT(x)-1)^(1/3))", "0", "#i"),
        ("SQRT(LN(x)^(1/3))", "1/#e", "#i"),
        ("SQRT(LN(x)^(2/3))", "1/#e", "1"),
        ("(LN(x)^(1/6))^2", "1/#e", "1/2 + SQRT(3)*#i/2"),
        ("(1 + LN(x)^(1/3))*LN(x)^(1/6) + 2", "1/#e", "2"),
    ],
)
def test_real_roots_of_bases_that_can_also_be_complex(text, point, expected):
    context = Context(branch=Branch.REAL)
    answer = simp(text, context)
    assert simp(answer, context) == answer
    assert simp(f"SUBST({answer}, x, {point})", context) == expected


@pytest.mark.parametrize("direction", list(Direction))
def test_an_explicit_logarithm_denotes_a_principal_root(direction):
    context = Context(branch=Branch.REAL, exponential=direction)
    for text in ("#e^(LN(x)/3)", "EXP(LN(x)/3)", "SUBST(#e^(a*LN(x)),a,1/3)"):
        answer = simp(text, context)
        assert answer == "#e^(LN(x)/3)"
        assert simp(f"SUBST({answer}, x, -8)", context) == "1 + SQRT(3)*#i"
        assert simp(f"SUBST({answer}, x, 8)", context) == "2"
    assert simp("DIF(#e^(LN(x)/3),x)", context) == "1/(3*#e^(2*LN(x)/3))"


@pytest.mark.parametrize("direction", list(Direction))
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("(-1)^pi*(-1)^(1/3 - pi)", "1/2 + SQRT(3)*#i/2"),
        ("(-1)^(a + #i)*(-1)^(1/3 - a - #i)", "1/2 + SQRT(3)*#i/2"),
        ("(-8)^pi*(-8)^(1/3 - pi)", "1 + SQRT(3)*#i"),
        ("(-1)^pi*(-1)^(1/7 - pi)", "#e^(#i*pi/7)"),
    ],
)
def test_adding_principal_phases_does_not_take_a_real_root(text, expected, direction):
    real = Context(branch=Branch.REAL, exponential=direction)
    assert simp(text, real) == expected
    assert simp(expected, real) == expected


@pytest.mark.parametrize(
    ("product", "real", "imaginary"),
    [
        ("x^(1/6)*x^(1/6)", "1/2", "SQRT(3)/2"),
        ("(x^(1/6))^2", "1/2", "SQRT(3)/2"),
        ("SQRT(x)/x^(1/6)", "1/2", "SQRT(3)/2"),
        ("SQRT(x)^(2/3)", "1/2", "SQRT(3)/2"),
        ("SQRT(x^(1/3))", "0", "1"),
        ("x^(1/6)*x^(1/3)", "-SQRT(3)/2", "-1/2"),
        ("x^(1/3)*SQRT(x)", "0", "-1"),
        ("x^(1/3)/SQRT(x)", "0", "1"),
    ],
)
def test_projection_and_substitution_agree_on_the_branch(product, real, imaginary):
    context = Context(branch=Branch.REAL)
    assert simp(f"SUBST(RE({product}), x, -1)", context) == real
    assert simp(f"SUBST(IM({product}), x, -1)", context) == imaginary


def test_additive_exponents_require_a_compatible_branch():
    real = Context(branch=Branch.REAL)
    assert simp("(-1)^a*(-1)^(1/3 - a)", real) == "(-1)^a*(-1)^(1/3 - a)"
    assert simp("x^n/x", real) == "x^(n - 1)"


def test_substitution_chooses_the_branch_before_the_parent_evaluates():
    real = Context(branch=Branch.REAL)
    assert simp("SUBST(x^(1/3), x, -8)", real) == "-2"
    assert simp("SUBST(COS(x^(1/3)), x, -8)", real) == "COS(2)"
    assert simp("SUBST(RE(x^(1/3)), x, -8)", real) == "-2"
    assert simp("RE(SIN(x^(1/3)))", real) == "SIN(x^(1/3))"
    assert simp("IM(#i*x^(2/3))", real) == "x^(2/3)"
    assert simp("SUBST(RE(x^(1/3)), x, -8)") == "1"


@pytest.mark.parametrize(
    ("domain", "point", "phase"), [("[-2, 0]", -1, "#i"), ("[0, 2]", 1, "-#i")]
)
def test_opposite_bases_have_different_phases(domain, point, phase):
    context = declared(f"x :epsilon Real {domain}")
    answer = simp("x^a/(-x)^a", context)
    assert simp(f"SUBST({answer}, [x, a], [{point}, 1/2])", context) == phase


@pytest.mark.parametrize("direction", [Direction.AUTO, Direction.COLLECT])
@pytest.mark.parametrize(
    "expression",
    [
        "2^a*x^a - (2*x)^a",
        "2^(-a)*x^a - (x/2)^a",
        "(x^2 + 1)^a*2^a - (2*x^2 + 2)^a",
    ],
)
def test_positive_scaling_preserves_the_branch(expression, direction):
    assert simp(expression, Context(exponential=direction)) == "0"


@pytest.mark.parametrize("direction", [Direction.AUTO, Direction.COLLECT])
def test_collecting_powers_does_not_reverse_root_extraction(direction):
    context = Context(branch=Branch.ANY, exponential=direction)
    x, y = sp.symbols("x y", real=True)
    for product in (
        12**y * x ** (2 * y),
        x ** sp.Rational(2, 3) * y ** sp.Rational(1, 3),
        x ** sp.Rational(2, 3) * y ** sp.Rational(5, 3),
    ):
        assert powers.product(product, context) == product


def test_an_evaluated_phase_stays_outside_a_symbolic_power():
    expected = "#i*SQRT(pi)*(-1)^b"
    assert simp("(-1)^(b - 3/2)*SQRT(pi)") == expected
    assert simp(expected) == expected
    assert simp("(-1)^(n+1) + (-1)^n") == "0"
    assert simp("#i^(n+1) + #i^(n-1)") == "0"


@pytest.mark.parametrize(("text", "a", "at_minus_one"), [
    ("(x^(1/6))^a", "2", "1/2 + SQRT(3)*#i/2"),
    ("SQRT(x)^a", "2/3", "1/2 + SQRT(3)*#i/2"),
    ("(x^a)^2", "1/6", "1/2 + SQRT(3)*#i/2"),
    ("DIF((x^a)^2,x)", "1/6", "-1/6 - SQRT(3)*#i/6"),
    ("x^a*x^a", "1/6", "1/2 + SQRT(3)*#i/2"),
    ("x^a*x^(2*a)", "1/6", "-SQRT(3)/2 - #i/2"),
    ("x^a*x^(2*a)/x^(3*a)", "1/6", "-1/2 + SQRT(3)*#i/2"),
])
def test_real_power_composition_waits_for_the_exponent(text, a, at_minus_one):
    context = Context(branch=Branch.REAL)
    answer = simp(text, context)
    assert simp(answer, context) == answer
    for value in (answer, text):
        assert simp(f"SUBST({value}, [x,a], [-1,{a}])", context) == at_minus_one


@pytest.mark.parametrize("direction", list(Direction))
def test_reciprocals_and_integer_shifts_preserve_either_sheet(direction):
    real = Context(branch=Branch.REAL, exponential=direction)
    assert simp("x^n*x^(-n)", real) == "1"
    assert simp("x^n*x^(1/3)*x^(2/3)", real) == "x^(n + 1)"


@pytest.mark.parametrize(("text", "expected"), [
    ("LN(x^(1/6))+x^(1/6)-LN(x)/6", "x^(1/6)"),
    ("LN(x^(1/6))+x^(1/6)*(SIN(t)^2+COS(t)^2-1)", "LN(x)/6"),
    ("(x-1)/(SQRT(x)-1)+x^(1/3)*(SIN(t)^2+COS(t)^2-1)", "SQRT(x) + 1"),
    ("(x-1)/(x^(1/3)-1)+SQRT(x)*(SIN(t)^2+COS(t)^2-1)", "x^(2/3) + x^(1/3) + 1"),
])
def test_a_branch_name_preserves_its_algebra_and_stops_at_calls(text, expected):
    context = Context(branch=Branch.REAL)
    assert simp(text, context) == expected
    assert simp(expected, context) == expected


def test_differentiating_a_nested_power_keeps_the_origin():
    context = Context(branch=Branch.REAL)
    assert simp("SUBST(DIF((x^a)^2,x),[a,x],[1,0])", context) == "0"


@pytest.mark.parametrize(("text", "answer", "value"), [
    ("PRODUCT(k*x^(1/6),k,1,n)", "#e^(n*LN(x)/6)*n!", "1 + SQRT(3)*#i"),
    ("PRODUCT((k*x)^(1/6),k,1,n)", "PRODUCT((k*x)^(1/6), k, 1, n)",
     "2^(1/6)*(1 + SQRT(3)*#i)/2"),
    ("PRODUCT(x^(k/6),k,1,n)", "PRODUCT(x^(k/6), k, 1, n)", "-SQRT(3)/2 - #i/2"),
    ("[x^(1/6)]^n", "[x^(1/6)]^n", "1/2 + SQRT(3)*#i/2"),
    ("[[x^(1/6),1],[0,y]]^n", "[[x^(1/6), 1], [0, y]]^n",
     "[[1/2 + SQRT(3)*#i/2, y + SQRT(3)/2 + #i/2], [0, y^2]]"),
])
def test_symbolic_products_keep_the_branch_until_the_count_is_known(text, answer, value):
    context = Context(branch=Branch.REAL)
    assert simp(text, context) == answer
    assert simp(answer, context) == answer
    assert simp(f"SUBST({answer}, [x,n], [-1,2])", context) == value


@pytest.mark.parametrize("p,q", [(1, 3), (2, 3), (-1, 3), (1, 5), (2, 5), (4, 5)])
@pytest.mark.parametrize("center", [-1, -8, -32])
def test_signed_taylor_matches_the_binomial_polynomial(p, q, center):
    from simplifying import parse

    from rederive.engine.pipeline import simplified

    real = Context(branch=Branch.REAL)
    r = sp.Rational(p, q)
    for degree in range(3):
        polynomial = simp(f"TAYLOR(x^({p}/{q}), x, {center}, {degree})", real)
        value = simplified(parse(polynomial), real)
        x = next(iter(value.free_symbols), sp.Symbol("x", real=True))
        expected = sp.S.NegativeOne**p * sp.Integer(-center)**r * sum(
            sp.binomial(r, k) * ((x - center) / center)**k for k in range(degree + 1)
        )
        assert (value - expected).expand() == 0


@pytest.mark.parametrize(("expression", "expected"), [
    ("x^(1/3)*x^(2/3)", "x"),
    ("x^(1/3)*x^(-1/3)", "1"),
    ("(x^3)^(1/3)", "x"),
    ("DIF(x^(1/3), x)", "1/(3*x^(2/3))"),
    ("x^(-1/3)", "1/x^(1/3)"),
    ("DIF(x^(1/3), x)*x^(2/3)", "1/3"),
    ("LIM((x^(1/3)+1)/(x+1), x, -1)", "1/3"),
    ("INT(x^(1/3), x)", "3*x^(4/3)/4"),
    ("INT(x^(1/3), x, -1, 1)", "0"),
    ("INT(x^(2/3), x, -1, 1)", "6/5"),
    ("INT(x^(-1/3), x, -1, 1)", "0"),
    ("INT(x^a, x)", "IF(a = -1, LN(x), x^(a + 1)/(a + 1))"),
    ("SOLVE((x^(1/6))^2 = -2, x)", "false"),
    ("SOLVE(x^(1/3) = -2, x)", "x = -8"),
])
def test_real_odd_powers_in_arithmetic_and_calculus(expression, expected):
    real = Context(branch=Branch.REAL)
    assert simp(expression, real) == expected
    assert simp(expected, real) == expected


def test_a_generated_principal_power_retains_its_sheet_under_a_real_root():
    real = Context(branch=Branch.REAL)
    # At -1 the inner principal power has phase pi/3, hence the
    # outer cube root has phase pi/9. Multiplying exponents loses this.
    expr = "((x^(7/6))^2)^(1/3)"
    for text in (expr, simp(expr, real)):
        assert simp(f"SUBST({text}, x, -1)", real) == "#e^(#i*pi/9)"


@pytest.mark.parametrize("branch", [Branch.PRINCIPAL, Branch.REAL])
def test_indexed_principal_roots_cannot_move_across_a_product(branch):
    context = Context(branch=branch)
    product = simp("PRODUCT(SQRT(-k), k, 1, n)", context)
    assert simp(f"SUBST({product}, n, 2)", context) == "-SQRT(2)"


@pytest.mark.parametrize(("expression", "expected"), [
    ("(x - 1)^(1/3) = 2", "x = 9"),
    ("x^(1/3) < 0", "x < 0"),
    ("x^(-2/3) >= 0", "x < 0 OR x > 0"),
    ("x^(-1/3) = 0", "false"),
    ("ABS(x)^(2/3) = 4", "x = -8 OR x = 8"),
    ("(x^2)^(1/3) < 4", "-8 < x < 8"),
    ("(x^(1/6))^2 < 2", "0 <= x < 8"),
])
def test_solve_and_simplify_use_the_same_real_preimages(expression, expected):
    real = Context(branch=Branch.REAL)
    assert simp(f"SOLVE({expression}, x, Real)", real) == expected
    assert simp(f"[{expression}]", real) == f"[{expected}]"


def test_identical_cubes_do_not_imply_identical_roots():
    real = Context(branch=Branch.REAL)
    equation = "(x^(1/6))^2 = x^(1/3)"
    result = simp(f"SOLVE({equation}, x, Real)", real)
    assert simp(f"SUBST({result}, x, -1)", real) == "3/2 + SQRT(3)*#i/2 = 0"
    assert simp(f"[SUBST({result}, x, 1)]", real) == "[true]"


def test_a_variable_exponent_can_change_sheets_arbitrarily_close_to_a_point():
    real = Context(branch=Branch.REAL)
    for expression in ("LIM((-1)^x, x, 0)", "LIM(x^x, x, -1)", "TAYLOR((-1)^x, x, 0, 1)"):
        assert simp(expression, real) == expression
    assert simp("LIM(x^x, x, 1)", real) == "1"
    assert simp("TAYLOR(x^x, x, 1, 1)", real) == "x"
    assert simp("LIM(x^x, x, 0, 1)", real) == "1"


def test_an_odd_root_approaching_the_cut_cannot_substitute_a_negative_value():
    real = Context(branch=Branch.REAL)
    # The value at x = 0 is -1. On either side the logarithm has
    # limiting phase +/-pi, so neither limit is the value at zero.
    expression = "(-1 + #i*x)^(1/3)"
    for text in (f"LIM({expression}, x, 0)", f"TAYLOR({expression}, x, 0, 1)"):
        assert simp(text, real) == text
    # Away from the cut the root is analytic. At x = 1 the argument
    # has phase 3*pi/4 and the root has phase pi/4.
    for text in (f"LIM({expression}, x, 1)", f"TAYLOR({expression}, x, 1, 0)"):
        assert simp(text, real) == "2^(2/3)/2 + 2^(2/3)*#i/2"


@pytest.mark.parametrize("branch", [Branch.PRINCIPAL, Branch.REAL])
@pytest.mark.parametrize("expression", [
    "((-1 + #i*x)^(1/6))^2", "#e^(LN(-1 + #i*x)/3)", "SQRT(-1 + #i*x)",
])
def test_the_principal_argument_jumps_across_the_same_cut(expression, branch):
    context = Context(branch=branch)
    # Substitution gives phase +pi for the base. From below the
    # limiting phase is -pi, so continuation through zero is unsound.
    written = simp(expression, context)
    for template in ("LIM({}, x, 0)", "LIM({}, x, 0, -1)", "TAYLOR({}, x, 0, 1)"):
        assert simp(template.format(expression), context) == template.format(written)


@pytest.mark.parametrize("branch", [Branch.PRINCIPAL, Branch.REAL])
def test_limits_follow_the_phase_but_no_single_taylor_series_crosses_the_cut(branch):
    context = Context(branch=branch)
    for value in ("LN(-1 + #i*x)", "LN(x^2 + 1)/2 + #i*ATAN(x, -1)"):
        assert simp(f"LIM({value}, x, 0)", context) == "±#i*pi"
        assert simp(f"LIM({value}, x, 0, -1)", context) == "-#i*pi"
        assert simp(f"LIM({value}, x, 0, 1)", context) == "#i*pi"
        assert simp(f"TAYLOR({value}, x, 0, 1)", context) == (
            "TAYLOR(LN(x^2 + 1)/2 + #i*ATAN(x, -1), x, 0, 1)"
        )


@pytest.mark.parametrize(("text", "expected"), [
    ("LIM(2*LN(-1 + #i*x), x, 0)", "±2*#i*pi"),
    ("LIM(LN(-1 + #i*x)^2, x, 0)", "-pi^2"),
    ("LIM(LN(-1 + #i*x) + LN(-1 - #i*x), x, 0)", "0"),
    ("LIM((LN(-1 + #i*x) - #i*pi)/x, x, 0, 1)", "-#i"),
    ("LIM(LN(-a^2 - 1 + #i*x), x, 0, -1)", "LN(a^2 + 1) - #i*pi"),
    ("LIM(x + LN(-1 + #i*SINH(x)), x, 0)", "±#i*pi"),
    ("LIM(LN(-1 + #i*TAN(x)), x, 0)", "±#i*pi"),
    ("LIM(LN(-1 + #i*TANH(x)), x, 0)", "±#i*pi"),
    ("LIM(LN(LN(-1 + #i*x)), x, 0, -1)", "LN(pi) - #i*pi/2"),
    ("LIM(SIN(LN(-1 + #i*x)), x, 0)", "±#i*(#e^(-pi) - #e^pi)/2"),
    (
        "LIM(TAN(LN(-1 + #i*x)), x, 0)",
        "±#i*(1 - #e^(2*pi))/(#e^(2*pi) + 1)",
    ),
])
def test_limits_keep_the_phase_in_the_whole_expression(text, expected):
    assert simp(text) == expected
    assert simp(expected) == expected


def test_touching_the_cut_from_one_side_gives_a_single_limit():
    assert simp("LIM(LN(-1 + #i*x^2), x, 0)") == "#i*pi"
    assert simp("LIM(LN(-1 - #i*x^2), x, 0)") == "-#i*pi"
    assert simp("TAYLOR(LN(-1 + #i*x^2), x, 0, 2)") == "#i*(pi - x^2)"


def test_an_entire_argument_can_reach_either_side_of_the_cut():
    assert simp("LIM(LN(1 + #i*SIN(x)), x, 0)") == "0"
    assert simp("TAYLOR(SQRT(1 + #i*SIN(x)), x, 0, 1)") == "1 + #i*x/2"
    crossing = "LIM(LN(-1 + #i*SIN(x)), x, 0)"
    assert simp(crossing) == "±#i*pi"


@pytest.mark.parametrize(("expression", "expected"), [
    ("[[-8,0],[0,1]]^(1/3)", "[[-2, 0], [0, 1]]"),
    ("(-8)^[1/3,1/2]", "[-2, 2*SQRT(2)*#i]"),
    ("SUBST(x^a,a,[1/3,1/2])", "[x^(1/3), SQRT(x)]"),
    ("SUBST(x^(1/3),x,[[-8,0],[0,1]])", "[[-2, 0], [0, 1]]"),
    ("#e^((1/0)*x)", "?"),
])
def test_shape_and_undefined_values_are_resolved_before_scalar_powers(expression, expected):
    real = Context(branch=Branch.REAL)
    assert simp(expression, real) == expected
    assert simp(expected, real) == expected
