"""The solver receives its own value and the domain of the equation as written."""

import pytest
import sympy as sp

from rederive.engine.computing import Context, simplify, solve
from rederive.engine.evaluate import Commanded
from rederive.engine.pipeline import _solver_scalar, for_solving
from rederive.engine.solve import solved
from rederive.syntax import ParseState, parse_expression


def parse(text):
    return parse_expression(text, ParseState()).node


def test_rectangular_output_does_not_change_the_equation_or_its_divisors():
    assert simplify(parse("1/(x + #i)")).text == "x/(x^2 + 1) - #i/(x^2 + 1)"
    equation, divisors = for_solving(parse("1/((x - #i)/(x + #i)) = 0"), Context())
    (x,) = equation.free_symbols
    assert equation.lhs == (x + sp.I) / (x - sp.I)
    assert set(divisors) == {(x - sp.I) / (x + sp.I), x + sp.I}


def test_search_keeps_factors_and_the_zeros_of_a_cotangent():
    equation, _ = for_solving(parse("(x - 1)*(x + 1) + x = 0"), Context())
    (x,) = equation.free_symbols
    assert equation.lhs == (x - 1) * (x + 1) + x
    assert simplify(parse("SOLVE(COT(x) = 0, x)")).text == "x = pi*@n1 + pi/2"


def test_solver_definitions_respect_commands_binders_and_powers_past_reach():
    x = sp.Symbol("x", real=True)
    call = sp.sinh(x)
    assert _solver_scalar(call, Context()) == (sp.exp(x) - sp.exp(-x)) / 2
    assert _solver_scalar(Commanded(call), Context()) == call
    for held in (sp.Integral(call, x), (1 + call) ** (10**400)):
        assert _solver_scalar(held, Context()) == held


@pytest.mark.parametrize(
    "text",
    [
        "COS(ABS(x)) = 2",
        "COSH(ABS(x)) = 0",
        "SEC(ABS(x)) = 1/2",
        "SEC(x) = 0",
        "CSC(x) = 0",
        "COT(x)^2 + 1 = 0",
        "TAN(x)^2 + 1 = 0",
        "COT(x) = #i",
        "COT(x) = -#i",
        "SEC(x)*COS(x)^2 = 0",
        "CSC(x)*SIN(x)^2 = 0",
        "TAN(x)*COS(x) = 1",
    ],
)
def test_poles_and_undefined_inverse_values_are_not_solutions(text):
    assert solve(parse(text)) == ()
    assert simplify(parse(f"SOLVE({text}, x)")).text == "false"
    assert simplify(parse(f"SOLUTIONS({text}, x)")).text == "[]"


def test_a_family_contains_only_defined_roots():
    text = "COT(x)*SIN(x)^2 = 0"
    assert [entry.text for entry in solve(parse(text))] == ["x = pi*@n1 + pi/2"]
    assert simplify(parse(f"SOLUTIONS({text}, x)")).text == "[pi*@n1 + pi/2]"
    assert simplify(parse("SOLUTIONS((x - 1)*(COT(x)^2 + 1) = 0, x)")).text == "[1]"


@pytest.mark.parametrize(
    ("text", "condition"),
    [
        ("LN(x^2) = 2*LN(x)", "LN(x^2) - 2*LN(x) = 0"),
        ("LN((x-1)^3) = 3*LN(x-1)", "LN((x - 1)^3) - 3*LN(x - 1) = 0"),
        ("LN(x) + LN(1/x) = 0", "LN(1/x) + LN(x) = 0"),
    ],
)
def test_exponentiating_does_not_prove_a_log_identity(text, condition):
    # Each equation fails at -1, even though its exponential holds there.
    assert [entry.text for entry in solve(parse(text))] == [condition]
    for domain in ("", ", Real"):
        assert simplify(parse(f"SOLVE({text}, x{domain})")).text == condition
        assert simplify(parse(f"SOLUTIONS({text}, x{domain})")).text == "[]"


def test_a_positive_log_factor_does_give_an_identity():
    assert simplify(parse("SOLVE(LN(2*x) = LN(x) + LN(2), x)")).text == "true"


@pytest.mark.parametrize(
    ("text", "roots"),
    [
        ("1/(x + #i) = -#i/2", ["#i"]),
        ("1/(x + #i)^2 = -1/4", ["#i", "-3*#i"]),
        ("[1/(x + #i)] = [-#i*(SIN(y)^2 + COS(y)^2)/2]", ["#i"]),
        ("1/(x + (-1)^(1/4)) = 1/(2*(-1)^(1/4))", ["SQRT(2)/2 + SQRT(2)*#i/2"]),
        ("1/(x + #i) - 1/(x + 3*#i) = -#i/4", ["#i", "-5*#i"]),
        ("1/(x + SQRT(3)*#i) = 2", ["1/2 - SQRT(3)*#i"]),
        # Evaluation cancels a factor or inverts a quotient. Its pole still counts.
        ("(x - #i)/(x - #i)/(x + #i) = -#i/2", []),
        ("1/((x - #i)/(x + #i)) = 0", []),
    ],
)
def test_complex_equations_keep_the_original_poles(text, roots):
    entries = [f"x = {root}" for root in roots]
    assert [entry.text for entry in solve(parse(text), variables=("x",))] == entries
    assert simplify(parse(f"SOLVE({text}, x)")).text == (" OR ".join(entries) or "false")
    assert simplify(parse(f"SOLUTIONS({text}, x)")).text == f"[{', '.join(roots)}]"


def test_eighth_roots_are_the_eight_rotations_of_the_principal_root():
    # 1 + #i has modulus SQRT(2) and argument pi/4. The eight solutions
    # need only one angle, without expanding it by repeated half angles.
    principal = 2 ** sp.Rational(1, 16) * (sp.cos(sp.pi / 32) + sp.I * sp.sin(sp.pi / 32))
    turn = (1 + sp.I) / sp.sqrt(2)
    answers = solved(parse("x^8 = 1 + #i"))
    assert len(answers) == 8
    assert {sp.expand(answer.rhs) for answer in answers} == {
        sp.expand(principal * turn**k) for k in range(8)
    }


def test_equations_and_bounds_use_the_arithmetic_of_point_solutions():
    coefficient = "(t+1)*(LN(2)+LN(3))-t*LN(6)+LN(5)"
    for formula, expected in [
        (f"SOLVE(x={coefficient}, x)", "x = LN(30)"),
        (f"SOLVE(x<{coefficient}, x)", "x < LN(30)"),
        (f"SOLVE(x+y={coefficient}, [x,y])", "x + y = LN(30)"),
        (f"SOLUTIONS([x+y={coefficient}, y=1], [x,y])", "[[LN(30) - 1, 1]]"),
    ]:
        assert simplify(parse(formula)).text == expected


@pytest.mark.parametrize("equation", [
    "x^2+b*x+c=0", "a*x^2+b*x+c=0", "3*x+2*a+1=0", "x^2-x-1=0",
])
def test_solution_scalars_use_the_ordinary_worksheet_form(equation):
    entries = solve(parse(equation), variables=("x",))
    roots = [entry.text.removeprefix("x = ") for entry in entries]
    assert roots
    for root in roots:
        assert simplify(parse(root)).text == root
    formulas = simplify(parse(f"SOLVE({equation}, x)"))
    values = simplify(parse(f"SOLUTIONS({equation}, x)"))
    assert formulas.text == " OR ".join(entry.text for entry in entries)
    assert values.text == f"[{', '.join(roots)}]"
    for result in (formulas, values):
        assert simplify(result.exact).exact == result.exact
