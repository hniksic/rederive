"""What Expand must produce.

Like the Factor and Simplify cases, these go from author text to author text, since the
worksheet text is what the command promises.

Almost every case comes from running the original, not from the manual. Where the
engine's form differs (term order, an equivalent spelling), the engine's form is
recorded and the case says so; nothing is weakened to make a test pass.
"""

from __future__ import annotations

import pytest
import sympy as sp
from simplifying import COMPLEX_X

from rederive.engine.computing import (
    Amount,
    Context,
    Definition,
    expand,
    expansion_needs_amount,
    simplify,
    to_sympy,
)
from rederive.engine.context import Precision
from rederive.engine import expanding
from rederive.engine.expanding import held_about
from rederive.syntax import FunctionDeclaration, ParseState, parse_expression

TRIVIAL = Amount.TRIVIAL
SQUAREFREE = Amount.SQUAREFREE
RATIONAL = Amount.RATIONAL
RADICAL = Amount.RADICAL

APPROXIMATE = Context().with_precision(Precision.APPROXIMATE)


def parse(text, state=None):
    return parse_expression(text, state or ParseState()).node


def exp(text, amount=RATIONAL, variables=(), context=None):
    """Expand `text` and return it as the worksheet would show it."""
    return expand(parse(text), context or Context(), amount, variables).text


# -- polynomial expansion -----------------------------------------------------

POLYNOMIALS = [
    ("2*x*(x - 3)^2", "2*x^3 - 12*x^2 + 18*x"),
    ("x*(x + 1)*(x + 2)", "x^3 + 3*x^2 + 2*x"),
    ("(x + 1)^3", "x^3 + 3*x^2 + 3*x + 1"),
    ("(a + b + c)^2", "a^2 + 2*a*b + 2*a*c + b^2 + 2*b*c + c^2"),
    ("SQRT(x)*(SQRT(x) + 1)", "x + SQRT(x)"),
    ("(x + 1)*(#e^x + 1)", "x*#e^x + #e^x + x + 1"),
    ("x^2*2^x + x^2", "x^2*2^x + x^2"),
    # Not polynomials; left alone rather than refused.
    ("SIN(x + y)", "SIN(x + y)"),
    ("#e^(x + y)", "#e^(x + y)"),
    ("(x + 1)^(1/2)", "SQRT(x + 1)"),
    # Arguments are expanded even when the call isn't: Expand does no trigonometric
    # expansion, but `(x + 1)^2` is still a square.
    ("SIN((x + 1)^2)", "SIN(x^2 + 2*x + 1)"),
    # Expand doesn't reach into exponents.
    ("2^(x + 1)", "2^(x + 1)"),
    ("#e^((x + 1)^2)", "#e^((x + 1)^2)"),
]


@pytest.mark.parametrize(("text", "expected"), POLYNOMIALS, ids=str)
def test_a_polynomial_is_multiplied_out(text, expected):
    assert exp(text) == expected


def test_a_variable_the_expression_has_not_got_expands_nothing():
    assert exp("(x + 1)^2", variables=["y"]) == "(x + 1)^2"


# -- what the expansion variables change --------------------------------------
#
# The manual's worked example, which shows clearly that anything free of the expansion
# variables is treated as an opaque quantity.

CUBE = "(x + 2*y + 1)^3"


def test_one_variable_leaves_the_others_as_they_stand():
    assert exp(CUBE, variables=["x"]) == (
        "x^3 + 3*x^2*(2*y + 1) + 3*x*(2*y + 1)^2 + (2*y + 1)^3"
    )
    assert exp(CUBE, variables=["y"]) == (
        "8*y^3 + 12*y^2*(x + 1) + 6*y*(x + 1)^2 + (x + 1)^3"
    )


def test_every_variable_leaves_nothing_unexpanded():
    """The same terms the original prints, in the same order."""
    assert exp(CUBE) == (
        "x^3 + 6*x^2*y + 3*x^2 + 12*x*y^2 + 12*x*y + 3*x + 8*y^3 + 12*y^2 + 6*y + 1"
    )


def test_terms_of_equal_degree_are_collected():
    """The manual's example: `(b + 1)^2` is not multiplied out, because `b` is not an
    expansion variable."""
    text = "3*a^2*x^2*y^3 + 7*(b + 1)^2*x^2*y^3"
    assert exp(text, variables=["x", "y"]) == "x^2*y^3*(3*a^2 + 7*(b + 1)^2)"


def test_a_collected_coefficient_keeps_its_common_factor_outside():
    # Simplify first factors out the common `(x + 1)^2`, so `(a + b)*(x + 1)^2` is
    # expanded, and collecting keeps the middle coefficient's `2` outside the bracket.
    text = "a*(x + 1)^2 + b*(x + 1)^2"
    assert exp(text, variables=["x"]) == "x^2*(a + b) + 2*x*(a + b) + a + b"


def test_only_terms_with_the_same_exponential_are_collected():
    assert exp("a*x*#e^x + b*x*#e^x + c*x", variables=["x"]) == (
        "x*#e^x*(a + b) + c*x"
    )
    assert exp("x*#e^y + x", variables=["x"]) == "x*(#e^y + 1)"


def test_a_factor_free_of_the_variables_is_not_reached_into():
    text = "(x + 1)^2*(y + 1)^2"
    assert exp(text, variables=["x"]) == "x^2*(y + 1)^2 + 2*x*(y + 1)^2 + (y + 1)^2"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Collecting these would be factoring, and Expand does not factor.
        ("2*SIN(x) + 2*COS(x)", "2*COS(x) + 2*SIN(x)"),
        # And here it would factor inside the logarithm, which is worse.
        ("LN(x^2 - x) - LN(x)", "LN(x^2 - x) - LN(x)"),
    ],
    ids=str,
)
def test_nothing_is_collected_out_of_the_degree_zero_group(text, expected):
    """When no term contains an expansion variable, the whole expression is the degree
    zero group, and its terms aren't collected into a coefficient."""
    assert exp(text) == expected


def test_a_head_that_binds_a_variable_comes_through_as_itself():
    """Not every argument of a binding head is an operand: a derivative carries its
    variable and order, a substitution its bound variables and their values. Rewriting
    those would change the meaning, so Expand returns such a head as Simplify does."""
    state = ParseState()
    state.declare(FunctionDeclaration("G", ("y", "z")))
    text = "DIF(LIM(G(y, z), y, 2*x - y), y)"
    answer = expand(parse(text, state), Context(), RATIONAL, ()).text
    assert answer == simplify(parse(text, state), Context(), state).text
    assert "SUBS(DIF(G(x_, z), x_), [x_], [2*x - y])" in answer


def test_an_integrand_stays_inside_its_integral():
    """The integration variable `t` is bound by the integral and means nothing outside it,
    so pulling factors of the integrand out, as in `t^(a - 1)*(...)*INT(1, t, 0, 1/2)`,
    would give a different expression."""
    text = "INT(t^(a-1)*((1-t)^(b-a-1)*#e^(t*z) - 1), t, 0, 1/2)"
    assert exp(text, variables=["z"]) == (
        "INT(t^(a - 1)*(#e^(t*z)*(1 - t)^(-a + b - 1) - 1), t, 0, 1/2)"
    )


# -- partial fraction expansion -----------------------------------------------

FRACTIONS = [
    ("1/(x^2 - 1)", RATIONAL, "1/(2*(x - 1)) - 1/(2*(x + 1))"),
    # Trivial factors nothing out of the denominator, so the ratio is unchanged.
    ("1/(x^2 - 1)", TRIVIAL, "1/(x^2 - 1)"),
    ("1/(x^2 - 1)", SQUAREFREE, "1/(x^2 - 1)"),
    # raDical factors a denominator that Rational can't.
    ("1/(x^2 - 2)", RATIONAL, "1/(x^2 - 2)"),
    (
        "1/(x^2 - 2)",
        RADICAL,
        "SQRT(2)/(4*(x - SQRT(2))) - SQRT(2)/(4*(x + SQRT(2)))",
    ),
    # Keep the rational scale outside each factor, including the quadratic.
    (
        "1/(x^3 - 1)",
        RADICAL,
        "-x/(3*(x^2 + x + 1)) - 2/(3*(x^2 + x + 1)) + 1/(3*(x - 1))",
    ),
    # Real quadratics can give much simpler coefficients than the individual roots.
    (
        "1/(x^4 + 3*x^2 + 1)",
        RADICAL,
        "SQRT(5)/(5*(x^2 - SQRT(5)/2 + 3/2)) - SQRT(5)/(5*(x^2 + SQRT(5)/2 + 3/2))",
    ),
    (
        "1/(x^4 + 1)",
        RADICAL,
        "SQRT(2)*x/(4*(x^2 + SQRT(2)*x + 1)) - SQRT(2)*x/(4*(x^2 - SQRT(2)*x + 1))"
        " + 1/(2*(x^2 + SQRT(2)*x + 1)) + 1/(2*(x^2 - SQRT(2)*x + 1))",
    ),
    # A repeated factor gets one term per power up to its multiplicity.
    ("1/(x*(x + 1)^2)", RATIONAL, "1/x - 1/(x + 1) - 1/(x + 1)^2"),
]


@pytest.mark.parametrize(("text", "amount", "expected"), FRACTIONS, ids=str)
def test_the_amount_says_how_far_the_denominator_is_factored(text, amount, expected):
    assert exp(text, amount) == expected


def test_an_improper_ratio_is_divided_out_first():
    """The quotient is expanded and the proper part decomposed; the printer decides the
    term order."""
    assert exp("(x^4 + 1)/(x^2 - 1)", variables=["x"]) == (
        "x^2 - 1/(x + 1) + 1/(x - 1) + 1"
    )


def test_the_manual_s_worked_partial_fraction():
    """Section 4.7's example, term for term. `81*(a + 1)` is kept as is: `a` is not an
    expansion variable, and the term isn't split because its numerator contains no
    expansion variable."""
    text = "(25*x^4 + 81*a*x^2 + 324*a*x + 324*a)/(x^3 + x^2 - 8*x - 12)"
    assert exp(text, variables=["x"]) == (
        "25*x + 81*(a + 1)/(x - 3) + 144/(x + 2) - 80/(x + 2)^2 - 25"
    )


def test_a_numerator_holding_an_expansion_variable_is_split():
    assert exp("(x + 1)/(x^2 + 1)", variables=["x"]) == "x/(x^2 + 1) + 1/(x^2 + 1)"
    assert exp("(x^2 + x + 1)/(x^3 + 1)", variables=["x"]) == (
        "2*x/(3*(x^2 - x + 1)) + 2/(3*(x^2 - x + 1)) + 1/(3*(x + 1))"
    )


def test_the_primary_variable_is_the_first_one_the_denominator_holds():
    """With only `x`, the denominator has no expansion variable, so this is a polynomial
    expansion; with both variables, it splits over `a`."""
    assert exp("x/(a^2 - 1)", variables=["x"]) == "x/(a^2 - 1)"
    assert exp("x/(a^2 - 1)") == "x/(2*(a - 1)) - x/(2*(a + 1))"


def test_a_denominator_free_of_the_variables_is_distributed():
    assert exp("(x + 1)^2/(a^2 - 1)", variables=["x"]) == (
        "x^2/(a^2 - 1) + 2*x/(a^2 - 1) + 1/(a^2 - 1)"
    )
    assert exp("(x + 1)^2/a", variables=["x"]) == "x^2/a + 2*x/a + 1/a"


def test_a_sum_of_a_ratio_and_a_polynomial_is_left_alone():
    """It isn't a ratio, so there is nothing to decompose, and nothing to multiply out."""
    assert exp("x + 1/(x + 1)") == "x + 1/(x + 1)"


def test_an_improper_ratio_in_a_sum_is_divided_out():
    """By a coefficient that may be zero too, which Simplify doesn't."""
    assert exp("x^2/(a*x + b) + y", variables=["x"]) == (
        "x/a + y - b/a^2 + b^2/(a^2*(a*x + b))"
    )


def test_a_multivariate_denominator_splits_over_the_primary_variable():
    assert exp("1/(x^2 - y^2)") == "1/(2*y*(x - y)) - 1/(2*y*(x + y))"


def test_an_unsolved_factor_never_needs_summing_back(monkeypatch):
    # Reconstructing the fraction from its poles takes minutes at degree 16.
    # A quintic already exercises that path. Keep a solvable factor beside it.
    def expensive(poly, fun):
        pytest.fail("reconstructing a rational function from a root sum")

    monkeypatch.setattr(sp.RootSum, "_rational_case", staticmethod(expensive))
    fraction = "1/((x^5 + 3*x + 1)*(x^2 + 1))"
    answer = to_sympy(parse(exp(fraction, Amount.COMPLEX)))
    (x,) = answer.free_symbols
    degrees = sorted(sp.degree(sp.denom(term), x) for term in sp.Add.make_args(answer))
    assert degrees == [1, 1, 5]
    assert sp.cancel(answer - to_sympy(parse(fraction))) == 0


def test_a_symbolic_numerator_over_a_quartic_needing_explicit_roots():
    # Pair conjugate roots in t without conjugating the parameter x.
    fraction = "(x*t + 1)/(t^4 + t + 1)"
    answer = to_sympy(parse(exp(fraction, RADICAL, ["t"], COMPLEX_X)), COMPLEX_X)
    original = to_sympy(parse(fraction), COMPLEX_X)
    t, x = sorted(original.free_symbols, key=str)
    assert not answer.has(sp.I)
    assert all(sp.degree(sp.denom(term), t) == 2 for term in sp.Add.make_args(answer))
    for values in ({x: 2, t: -1}, {x: 1 + sp.I, t: 1}):
        assert abs(answer.subs(values).evalf(40) - original.subs(values)) < 1e-30


def test_complex_partial_fractions_include_every_pole_order():
    assert exp("1/(x^2 + 1)^2", Amount.COMPLEX) == (
        "#i/(4*(x + #i)) - #i/(4*(x - #i)) - 1/(4*(x + #i)^2) - 1/(4*(x - #i)^2)"
    )


def test_complex_collects_each_pole_order_and_keeps_linear_factors():
    # Both powers of x^2 + 1 in the rational split contribute simple poles.
    fraction = "1/((x - 1)*(x^2 + 1)^2)"
    text = exp(fraction, Amount.COMPLEX)
    assert "1/(4*(x - 1))" in text
    answer = to_sympy(parse(text))
    assert len(sp.Add.make_args(answer)) == 5
    assert sp.cancel(answer - to_sympy(parse(fraction))) == 0


def test_complex_distributes_a_parameter_over_just_the_poles_it_weights():
    fraction = "(x^2 + a*x + 1)/(x^2 + 1)^2"
    answer = to_sympy(parse(exp(fraction, Amount.COMPLEX, ["x"])))
    assert len(sp.Add.make_args(answer)) == 4
    assert sp.cancel(answer - to_sympy(parse(fraction))) == 0


def test_radical_verifies_factors_independently(monkeypatch):
    # The cubic needs residues. Checking the product of all the radicals
    # would lose the simple quadratics and scale poorly with more factors.
    factor = expanding.factored_expression

    def checked(expression, amount, variables):
        if amount is RADICAL and sp.degree(expression) > 4:
            pytest.fail("introducing radicals across unrelated factors")
        return factor(expression, amount, variables)

    monkeypatch.setattr(expanding, "factored_expression", checked)
    answer = exp("1/((x - 1)^2*(x^3 + x + 1)*(x^4 + 1))", RADICAL)
    assert "x^2 + SQRT(2)*x + 1" in answer
    assert "x^2 - SQRT(2)*x + 1" in answer
    assert "x^3" not in answer


def test_complex_partial_fractions_after_separating_real_and_imaginary_parts():
    fraction = "1/(x^2 + #i)"
    answer = to_sympy(parse(exp(fraction, Amount.COMPLEX)))
    (x,) = answer.free_symbols
    assert answer.is_Add and len(answer.args) == 2
    assert all(sp.degree(sp.denom(term), x) == 1 for term in answer.args)
    assert sp.cancel(answer - 1 / (x**2 + sp.I)) == 0


@pytest.mark.parametrize("amount", [RADICAL, Amount.COMPLEX])
def test_expand_splits_both_factors_of_the_reducible_quintic(amount):
    fraction = "1/(x^5 + x + 1)"
    answer = to_sympy(parse(exp(fraction, amount)))
    (x,) = answer.free_symbols
    degrees = {sp.degree(sp.denom(term), x) for term in sp.Add.make_args(answer)}
    assert degrees == ({1, 2} if amount is RADICAL else {1})
    assert answer.has(sp.I) == (amount is Amount.COMPLEX)
    original = to_sympy(parse(fraction))
    for point in (-1, 0, 1):
        value = answer.subs(x, point).evalf(40)
        assert abs(value - original.subs(x, point)) < 1e-30


# -- explicit sums over roots -------------------------------------------------


def test_expanding_a_logarithmic_sum_keeps_the_constant_of_integration():
    # At zero the two terms are both -pi/4. Matching the derivative alone
    # would let the answer ATAN(x) pass.
    total = "ROOT_SUM(t^2 + 1, t, LN(x - t)/(2*t))"
    assert "ROOT_SUM" in exp(total)
    assert exp(total, RADICAL) == "ATAN(x) - pi/2"
    logs = exp(total, Amount.COMPLEX)
    assert logs == "-#i*LN(x - #i)/2 + #i*LN(x + #i)/2"
    assert exp(logs, Amount.COMPLEX) == "ATAN(x) - pi/2"
    assert "ROOT_SUM" in exp(total, RADICAL, context=COMPLEX_X)


@pytest.mark.parametrize("amount", [RADICAL, Amount.COMPLEX])
def test_expanding_beaudins_quartic(amount):
    fraction = "1/(x^4 + x + 1)"
    total = simplify(parse(f"INT({fraction}, x)"), Context()).text
    assert "ROOT_SUM" in total
    answer = simplify(parse(f"EXPAND({total}, {amount}, x)"), Context()).text
    assert "ROOT_SUM" not in answer
    assert answer.count("LN(") == (2 if amount is RADICAL else 4)
    assert ("#i" in answer) == (amount is Amount.COMPLEX)
    primitive = to_sympy(parse(answer))
    original = to_sympy(parse(total))
    (x,) = original.free_symbols
    for point in (-1, 1):
        value = primitive.subs(x, point).evalf(40)
        assert abs(value - original.subs(x, point).evalf(40)) < 1e-30


def test_a_shifted_biquadratic_with_complex_squared_roots():
    total = "ROOT_SUM((t - 1)^4 + 1, t, LN(x - t))"
    assert exp(total, RADICAL) == (
        "LN((x - SQRT(2)/2 - 1)^2 + 1/2) + LN((x + SQRT(2)/2 - 1)^2 + 1/2)"
    )


def test_a_biquadratic_with_two_negative_squared_roots_pairs_both():
    total = "ROOT_SUM(t^4 + 3*t^2 + 1, t, LN(x - t))"
    assert exp(total, RADICAL) == (
        "LN(x^2 - SQRT(5)/2 + 3/2) + LN(x^2 + SQRT(5)/2 + 3/2)"
    )


@pytest.mark.parametrize("amount", [RADICAL, Amount.COMPLEX])
def test_a_cubic_sum_beside_the_integrated_quadratic(amount):
    total = simplify(parse("INT(1/(x^5 + x + 1), x)"), Context()).text
    expanded = exp(total, amount)
    assert "ROOT_SUM" not in expanded
    assert expanded.count("LN(") == (3 if amount is RADICAL else 4)
    assert expanded.count("ATAN(") == (2 if amount is RADICAL else 1)
    original = to_sympy(parse(total))
    (x,) = original.free_symbols
    primitive = to_sympy(parse(expanded))
    # A reciprocal of a sum of Cardano radicals makes even approX expensive.
    for log in primitive.atoms(sp.log):
        assert primitive.coeff(log).as_numer_denom()[1].is_Integer
    # The real pole lies between -1 and 0. Check the logarithm on both sides.
    for point in (-1, 0):
        value = primitive.subs(x, point).evalf(40)
        assert abs(value - original.subs(x, point).evalf(40)) < 1e-30


def test_real_roots_allow_any_summand():
    assert exp("ROOT_SUM(t^2 - 2, t, SIN(x + t))", RADICAL) == (
        "SIN(x - SQRT(2)) + SIN(x + SQRT(2))"
    )


def test_expand_only_replaces_solvable_sums_in_the_chosen_variable():
    hard = "ROOT_SUM(t^5 + 3*t + 1, t, LN(x - t))"
    other = "ROOT_SUM(t^2 + 1, t, LN(y - t))"
    total = f"{hard} + {other} + ROOT_SUM(t^2 + 1, t, LN(x - t))"
    answer = exp(total, Amount.COMPLEX, ["x"])
    assert hard in answer and other in answer
    assert "LN(x - #i)" in answer and "LN(x + #i)" in answer


def test_logarithms_under_a_binding_can_have_nonreal_arguments():
    total = "ROOT_SUM(t^2 + a, t, LN(x - t + #i))"
    assert not expansion_needs_amount(parse(total))
    result = exp(total, Amount.COMPLEX)
    assert result == "ROOT_SUM(a + t^2, t, LN(x - t + #i))"
    # At x = -1 the two arguments lie on opposite sides of the cut. Treating t
    # as real before substituting the roots shifts their combined phase by 2*pi.
    fixed = simplify(parse(f"SUBST({result}, [a, x], [4, -1])"), Context()).text
    assert to_sympy(parse(fixed)).doit() == to_sympy(parse("LN(-1 - #i) + LN(-1 + 3*#i)"))


def test_a_mapping_can_supply_nonreal_values():
    assert exp("MAP(LN(t + #i), t, v)", Amount.COMPLEX) == "MAP(LN(t + #i), t, v)"


def test_a_root_and_a_free_variable_can_share_a_name():
    total = "ROOT_SUM(t^2 + a, t, LN(x - t + #i))"
    assert not expanding._generators(to_sympy(parse(total)), ["t"], ())
    answer = exp(f"LN(t + #i) + {total}", Amount.COMPLEX, ["t"])
    assert "LN(t^2 + 1)/2" in answer


def test_complex_logarithms_in_exponents_stay_intact():
    assert exp("#e^(LN(x + #i)^2)", Amount.COMPLEX) == "#e^(LN(x + #i)^2)"


def test_complex_expands_only_the_logarithms_in_the_chosen_variable():
    text = "[LN(x + #i*y), LN(y + #i), LN(x), LN(2 + #i)]"
    assert exp(text, Amount.COMPLEX, ["x"]) == (
        "[LN(x^2 + y^2)/2 + #i*ATAN(y, x), LN(y + #i), LN(x), LN(2 + #i)]"
    )
    assert exp("LN(2 + #i)", Amount.COMPLEX) == "LN(5)/2 + #i*ATAN(1/2)"
    assert exp("LN(x + #i*y)", RADICAL) == "LN(x + #i*y)"


def test_complex_logarithms_on_and_beside_the_imaginary_axis():
    assert exp("LN(#i*y)", Amount.COMPLEX) == "LN(ABS(y)) + #i*pi*SIGN(y)/2"
    assert exp("LN(x - #i*(y^2 + 1))", Amount.COMPLEX) == (
        "LN(x^2 + y^4 + 2*y^2 + 1)/2 + #i*ATAN(x/(y^2 + 1)) - #i*pi/2"
    )
    assert simplify(parse("IM(LN(x - #i*(y^2 + 1)))"), Context()).text == (
        "ATAN(x/(y^2 + 1)) - pi/2"
    )


@pytest.mark.parametrize(("argument", "answer"), [
    ("1/(x + #i)", "-LN(x^2 + 1)/2 + #i*ATAN(x) - #i*pi/2"),
    ("(x + #i)^2", "LN(x^2 + 1) + #i*ATAN(2*x, x^2 - 1)"),
])
def test_log_modulus_reduces_before_multiplying_out(argument, answer):
    assert exp(f"LN({argument})", Amount.COMPLEX) == answer


def test_conjugate_logs_only_cancel_their_phases_off_the_cut():
    assert exp("LN(x - #i) + LN(x + #i)", Amount.COMPLEX) == "LN(x^2 + 1)"
    answer = exp("LN(x - #i*y) + LN(x + #i*y)", Amount.COMPLEX)
    assert answer.count("ATAN(") == 2
    assert simplify(parse(f"SUBST({answer}, [x, y], [-1, 0])"), Context()).text == "2*#i*pi"
    assert exp(answer, Amount.COMPLEX) == answer


def test_a_complex_coordinate_is_not_assumed_real():
    assert exp("LN(x)", Amount.COMPLEX, context=COMPLEX_X) == (
        "LN(IM(x)^2 + RE(x)^2)/2 + #i*ATAN(IM(x), RE(x))"
    )
    assert exp("LN(x + #i*SQRT(y))", Amount.COMPLEX) == "LN(x + #i*SQRT(y))"


@pytest.mark.parametrize(("text", "answer"), [
    ("LN(2*x)", "LN(ABS(x)) + LN(2) + #i*PHASE(x)"),
    ("LN(x*y)", "LN(ABS(x)*ABS(y)) + #i*PHASE(x*y)"),
    ("LN(x*(y + 1))", "LN(ABS(x)*ABS(y + 1)) + #i*PHASE(x*(y + 1))"),
    ("LN((x + 1)^2)", "2*LN(ABS(x + 1)) + #i*PHASE(x^2 + 2*x + 1)"),
    ("LN(x^2)", "2*LN(ABS(x)) + #i*PHASE(x^2)"),
    ("LN(1/x)", "-LN(ABS(x)) + #i*PHASE(1/x)"),
    ("(x + 1)^2*LN(x)", "x^2*LN(x) + 2*x*LN(x) + LN(x)"),
    ("LN(x)/(x^2 + 1)", "LN(x)/(x^2 + 1)"),
])
def test_a_complex_declaration_splits_only_a_selected_logarithm(text, answer):
    assert exp(text, Amount.COMPLEX, context=COMPLEX_X) == answer


# -- Simplify runs first ------------------------------------------------------


def test_expand_is_simplify_and_then_expanding():
    """Per the manual, Expand does what Simplify does and more, so an answer may come from
    Simplify alone."""
    assert exp("SIN(x)^2 + COS(x)^2") == "1"
    assert exp("2/x + 1/x") == "3/x"
    assert exp("(2 + 3)^2") == "25"


def test_an_expanded_number_is_the_number():
    assert exp("12") == "12"
    assert exp("7/12") == "7/12"


def test_rounding_happens_after_expanding_not_before():
    """The radical decomposition must find `SQRT(2)` before rounding; rounding first
    would leave a float with nothing to factor.

    The form is the engine's own. The original writes rational approximations of the
    radicals here (though not under Factor); the engine rounds to decimals as it does
    everywhere in Approximate mode.
    """
    assert exp("1/(x^2 - 2)", RADICAL, context=APPROXIMATE) == (
        "0.3535533905/(x - 1.414213562) - 0.3535533905/(x + 1.414213562)"
    )


# -- shapes -------------------------------------------------------------------


def test_a_vector_is_expanded_element_by_element():
    assert exp("[(x + 1)^2, (x + 2)^2]") == "[x^2 + 2*x + 1, x^2 + 4*x + 4]"


def test_a_relation_is_expanded_side_by_side():
    assert exp("(x + 1)^2 = (y + 1)^2") == "x^2 + 2*x + 1 = y^2 + 2*y + 1"


def test_a_subtree_is_expanded_on_its_own():
    """Expand works on any subtree, so the session can expand a highlighted part."""
    node = parse("(x + 1)^2 + SIN(z)")
    part = node.children[0]
    assert expand(part, Context(), RATIONAL).text == "x^2 + 2*x + 1"


# -- what the command asks about ----------------------------------------------

RATIOS = [
    ("1/(x^2 - 1)", True),
    ("7/12", True),
    ("1 + ROOT_SUM(t^2 + 1, t, LN(x - t))", True),
    ("LN(x + #i*y)", True),
    ("LN(x - #i) + LN(x + #i)", True),
    ("LN(x + SQRT(-2))", True),
    ("LN(x + (-2)^(1/2))", True),
    ("LN(x + SQRT(2))", False),
    ("2^LN(x + #i)", False),
    ("EXP(LN(x + #i)^2)", False),
    ("MAP(LN(t + #i), t, v)", False),
    ("ROOT_SUM(t^2 + a, t, ROOT_SUM(u^2 + 1, u, LN(x - t - u)))", True),
    ("#i*LN(x)", False),
    ("x^2/x", True),
    ("SIN(x)/2", True),
    # Written as a power, not a quotient.
    ("x^-1", False),
    # Contains a quotient, but isn't one.
    ("-1/x", False),
    ("2*(1/x)", False),
    ("2/x + 1/x", False),
    ("(x + 1)^3", False),
]


@pytest.mark.parametrize(("text", "expected"), RATIOS, ids=str)
def test_when_expand_asks_for_an_amount(text, expected):
    assert expansion_needs_amount(parse(text)) is expected


# -- the promises -------------------------------------------------------------

# Every kind of node the parser produces. None may raise; the result doesn't matter.
TOTAL = [
    "x",
    "?",
    "1/0",
    "INT(#e^(x^2), x)",
    "DIF(F(x)^3, x)",
    "LIM(SIN(x)/x, x, 0)",
    "SUM(k^2, k, 1, n)",
    "SOLVE(x^2 = 2, x)",
    "IF(x > 0, x, -x)",
    "x :epsilon Real [0, inf)",
    "F(y) := y^2 - 1",
    "[[1, 2], [3, 4]]",
    "x > 1 AND x < 3",
    "#e^(#i*pi)",
    "(x^2 - 1)^(1/3)",
    "RANDOM(5)",
    "x^2 - 1 = y^2 - 1",
    "1/(x^2 - 1)",
]


@pytest.mark.parametrize("text", TOTAL, ids=str)
@pytest.mark.parametrize("amount", list(Amount), ids=str)
def test_expanding_never_raises(text, amount):
    expand(parse(text), Context(), amount)


@pytest.mark.parametrize(("text", "expected"), POLYNOMIALS, ids=str)
def test_expanding_an_answer_again_changes_nothing(text, expected):
    once = expand(parse(text), Context())
    assert expand(once.node, Context()).text == once.text


@pytest.mark.parametrize(("text", "amount", "expected"), FRACTIONS, ids=str)
def test_expanding_a_decomposition_again_changes_nothing(text, amount, expected):
    once = expand(parse(text), Context(), amount)
    assert expand(once.node, Context(), amount).text == once.text


# -- EXPAND as an authored function -------------------------------------------

# `EXPAND(u, amount, x, y, ...)` is the command written as a function, which Simplify
# evaluates. Complex extends the amounts offered by the original.
HEADS = [
    ("EXPAND((x + 1)^3)", "x^3 + 3*x^2 + 3*x + 1"),
    (
        "EXPAND((x + 2*y + 1)^3, x)",
        "x^3 + 3*x^2*(2*y + 1) + 3*x*(2*y + 1)^2 + (2*y + 1)^3",
    ),
    ("EXPAND(1/(x^2 - 1), Trivial)", "1/(x^2 - 1)"),
    # A string in arithmetic is a variable.
    ('EXPAND("x2"*("w"*"x3" - 2*"x3"), Trivial)', '"w"*"x2"*"x3" - 2*"x2"*"x3"'),
    (
        "EXPAND(1/(x^2 - 2), raDical, x)",
        "SQRT(2)/(4*(x - SQRT(2))) - SQRT(2)/(4*(x + SQRT(2)))",
    ),
    ("EXPAND([(x + 1)^2, (x + 2)^2])", "[x^2 + 2*x + 1, x^2 + 4*x + 4]"),
    # Terms whose other factors involve the variable are independent, so they are not
    # collected over a power of it: LaplaceTransforms transforms these two apart.
    ("EXPAND(t^2*(SIGN(t - 2) + 1)/2, t)", "t^2*SIGN(t - 2)/2 + t^2/2"),
    ("EXPAND(a*x*SIN(x) + b*x*SIN(x) + c*x, x)", "x*(a + b)*SIN(x) + c*x"),
    ("EXPAND(1/(x^2 + 1), Complex, x)", "#i/(2*(x + #i)) - #i/(2*(x - #i))"),
    ("EXPAND(LN(x + #i*y), Complex)", "LN(x^2 + y^2)/2 + #i*ATAN(y, x)"),
]


@pytest.mark.parametrize(("text", "expected"), HEADS, ids=str)
def test_simplify_evaluates_an_expand_head(text, expected):
    assert simplify(parse(text), Context()).text == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # A logical expression expands to its disjunctive normal form.
        ("EXPAND(p AND (q OR r))", "p AND q OR p AND r"),
        (
            "EXPAND((x = -1772148577 OR x = 1772148577) AND (y = -159789256 OR y = "
            "159789256))",
            "x = -1772148577 AND y = -159789256 OR x = -1772148577 AND y = "
            "159789256 OR x = 1772148577 AND y = -159789256 OR x = 1772148577 AND "
            "y = 159789256",
        ),
        ("TERMS(p AND (q OR r))", "[p AND q, p AND r]"),
        # The terms in a variable are its powers, the zeroth too: those free of it are
        # one term, as a program matching coefficients counts them.
        ("TERMS(1 - a + b*x + c*x, x)", "[x*(b + c), 1 - a]"),
        ("TERMS(EXPAND(1 - a + b*x, x))", "[b*x, 1 - a]"),
        ("TERMS(x*(a + b)^2 + c, Trivial)", "[a^2*x, 2*a*b*x, b^2*x, c]"),
        # A relation has its sides expanded, then is decided where its sides decide it.
        ("EXPAND(x + 1 = (8 - x)^3)", "x + 1 = -x^3 + 24*x^2 - 192*x + 512"),
        ("EXPAND((x + 1)^2 = x^2 + 2*x + 1)", "true"),
        (
            "EXPAND(1/(x^2 - 2), Radical, x)",
            "SQRT(2)/(4*(x - SQRT(2))) - SQRT(2)/(4*(x + SQRT(2)))",
        ),
    ],
    ids=str,
)
def test_expand_takes_formulas_and_relations(text, expected):
    assert simplify(parse(text), Context()).text == expected


def test_a_definition_expands_what_its_calls_give_it():
    context = Context(functions={"G": Definition(("u",), parse("EXPAND(u)"))})
    state = ParseState()
    state.declare(FunctionDeclaration("G"))
    shown = simplify(parse("G(u) := EXPAND(u)", state), context, state).text
    assert shown == "G(u) := EXPAND(u)"
    assert simplify(parse("G((x + 1)^2)", state), context, state).text == (
        "x^2 + 2*x + 1"
    )


def test_the_amount_argument_may_be_left_out():
    assert simplify(parse("EXPAND(1/(x^2 - 1))"), Context()).text == (
        simplify(parse("EXPAND(1/(x^2 - 1), Rational)"), Context()).text
    )


def test_an_expand_head_is_expanded_where_it_stands():
    """An EXPAND head can be part of a larger expression.

    The original writes `2*(x^2 + 2*x + 1)`; the engine distributes the 2. That is not
    Expand's doing: sympy's automatic evaluation distributes a numeric coefficient over
    a sum during conversion, before any command runs (simplifying `2*(x^2 - 1)` does the
    same), and the pipeline relies on that evaluation. The same trade-off is noted on
    the `INT(x^2, x, a, b)` case in `test_simplify`.

    So the engine can't produce the grouped form at all. Derive keeps whichever form
    was written, so there is no normal form to aim for, and both are the same
    expression.
    """
    assert simplify(parse("2*EXPAND((x + 1)^2)"), Context()).text == (
        "2*x^2 + 4*x + 2"
    )


def test_a_word_that_names_no_amount_is_not_an_amount():
    simplify(parse("EXPAND(w, Turing)"), Context())


def test_only_expand_is_evaluated():
    # A user function whose name starts with EXPAND is its own function once declared.
    state = ParseState()
    state.declare(FunctionDeclaration("EXPANDS", ("u",)))
    assert simplify(parse("EXPANDS((x + 1)^2)", state), Context(), state).text == (
        "EXPANDS((x + 1)^2)"
    )


def test_either_head_may_be_written_inside_the_other():
    assert simplify(parse("EXPAND(FACTOR(x^2 - 1))"), Context()).text == "x^2 - 1"
    assert simplify(parse("FACTOR(EXPAND((x + 1)^2))"), Context()).text == "(x + 1)^2"


# -- what freezing keeps ------------------------------------------------------


def test_holding_a_sum_about_a_variable_keeps_every_term():
    """Freezing must not lose any term.

    A head not replaced whole is rebuilt from its rewritten arguments, which fails for
    heads whose arguments aren't all operands: a `RootSum` holds a polynomial and a
    dummy shared with its summand, and rebuilding it from the parts separately yields
    nothing. A lost term gives a confidently wrong answer, so the sum is checked term
    by term.
    """
    x, t = sp.Symbol("x", real=True), sp.Dummy("t")
    root_sum = sp.RootSum(sp.Poly(t**3 + t + 1, t), sp.Lambda(t, t * sp.log(x - t)))
    frozen, held = held_about(sp.log(x + 1) / 7 + root_sum, x)
    assert frozen.xreplace(held) == sp.log(x + 1) / 7 + root_sum


def test_a_head_that_will_not_survive_freezing_is_held_whole(monkeypatch):
    """A head missing from `_BOUND` costs only tidiness, not correctness.

    `_BOUND` lists heads that must be replaced whole. Freezing is verified by undoing
    it, and if that doesn't reproduce the original, the whole expression is replaced
    instead. The normal form then can't take it apart, which gives worse output but not
    a wrong answer. Removing `RootSum` from `_BOUND` reproduces a real case.
    """
    x, t = sp.Symbol("x", real=True), sp.Dummy("t")
    root_sum = sp.RootSum(sp.Poly(t**3 + t + 1, t), sp.Lambda(t, t * sp.log(x - t)))
    total = sp.log(x + 1) / 7 + root_sum
    monkeypatch.setattr(
        expanding, "_BOUND", tuple(h for h in expanding._BOUND if h is not sp.RootSum)
    )
    frozen, held = held_about(total, x)
    assert frozen.xreplace(held) == total
    # Replaced whole, rather than written about `x` with a term missing.
    assert frozen.is_Symbol


def test_an_approximate_spline_segment_expands_to_its_monomials():
    """SPLINE.DOC's #37 is the Expand of PARA under Approximate: `0.642857 t^3 -
    0.642857 t` for the segment PARA leaves as `t*(9*t^2 - 9)/14`."""
    assert exp("t*(9*t^2 - 9)/14", context=APPROXIMATE) == (
        "0.6428571428*t^3 - 0.6428571428*t"
    )
    assert (
        exp("-t*(27*t^2 - 81*t + 54)/28", context=APPROXIMATE)
        == "-0.9642857142*t^3 + 2.892857142*t^2 - 1.928571428*t"
    )
