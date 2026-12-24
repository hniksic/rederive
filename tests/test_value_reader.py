"""Operations whose meaning must be settled before field arithmetic."""

import pytest
import sympy as sp
from simplifying import declared, parse, simp

from rederive.engine import normal, pipeline
from rederive.engine.context import Branch, Context
from rederive.engine.evaluate import Environment, _native
from rederive.engine.value_syntax import ValueReader


@pytest.mark.parametrize("zero", [
    "(x+1)*(x-1)-x^2+1",
    "(x^2-1)/(x-1)-x-1",
    "LN(2)+LN(3)-LN(6)",
    "x*SIGN(x)-ABS(x)",
    "SIN(x)^2+COS(x)^2-1",
    "SIN(2*x)-2*SIN(x)*COS(x)",
    "x*COS(x)^2+x*SIN(x)^2-x",
    "SIN(x)^2+COS(x)^2-SIN(y)^2-COS(y)^2",
    "SIN(x)^2+COS(x)^2-1+LN(2)+LN(3)-LN(6)",
    "COSH(x)^2-SINH(x)^2-1",
    "EXP(#i*x)-COS(x)-#i*SIN(x)",
    "2^(2*x)-4^x",
    "x^a/x^b-x^(a-b)",
    "SIGN(x)*SIN(x)-SIN(ABS(x))",
    "1/(1+SQRT(2))-(SQRT(2)-1)",
    "ATAN(1/2)+ATAN(1/3)-pi/4",
    "SIN((x+1)^2)-SIN(x^2+2*x+1)",
    "SIN(SIN(x)^2+COS(x)^2-1)",
])
def test_zero_is_recognized_before_taking_a_reciprocal(zero):
    context = Context()
    builder = pipeline._Builder(context)
    reader = ValueReader(Environment(context), builder.zero, builder.build)
    assert reader.convert(parse(f"1/({zero})")) is sp.zoo
    assert reader.convert(parse(f"({zero})/({zero})")) is sp.nan
    assert reader.convert(parse(f"({zero})^(-1)")) is sp.zoo
    assert simp(f"[0,1]/({zero})") == "[?, ±inf]"


@pytest.mark.parametrize(("expression", "expected"), [
    ("1/d + 1/d", "?"),
    ("1/(1/d)", "0"),
    ("1/(x*d)", "±inf"),
    ("1/d^2", "±inf"),
    ("1/(d=1)", "±inf = 1"),
    ("(1=0)/d", "±inf = ?"),
    ("SIGN(d)+SIGN(d)", "?"),
    ("SIGN(d)*SIGN(d)", "±1"),
    ("SIGN(d)/SIGN(d)", "±1"),
    ("SIGN(d)^2", "1"),
    ("STEP(d)+STEP(d)", "?"),
])
def test_a_zero_in_mixed_arithmetic_has_the_literal_semantics(expression, expected):
    assert simp(expression.replace("d", "(SIN(x)^2+COS(x)^2-1)")) == expected


def test_possible_zeros_still_allow_formal_cancellation():
    assert simp("SIN(x)/SIN(x)") == "1"
    assert simp("(SIN(x)^2+COS(y)^2-1)/(SIN(x)^2+COS(y)^2-1)") == "1"
    assert simp("(±2*x)/(±3*x)") == "±2/3"


def test_a_declaration_can_make_a_single_call_zero():
    context = declared("x :epsilon Real (0,1)")
    assert simp("FLOOR(x)/FLOOR(x)", context) == "?"
    assert simp("[0,1]/CEILING(-x)", context) == "[?, ±inf]"


def test_repeated_divisors_share_one_decision_inside_a_reader():
    context = Context()
    calls = []

    def probe(value):
        calls.append(value)
        return False

    reader = ValueReader(Environment(context), probe, pipeline._Builder(context).build)
    node = parse("x/(x+y)+y/(x+y)")
    _native(node)  # A previous command may have compiled the same tree.
    reader.convert(node)
    assert calls == [sum(sp.symbols("x y", real=True))]


def test_a_geometric_quotient_keeps_one_collection(monkeypatch):
    entries = []
    finished = normal._Writer.finished

    def record(writer, value):
        entries.append(value)
        return finished(writer, value)

    monkeypatch.setattr(normal._Writer, "finished", record)
    assert simp("(x^4-1)/(x-1)") == "x^3 + x^2 + x + 1"
    assert len(entries) == 1


@pytest.mark.parametrize(("expression", "expected"), [
    ("SIN^(1/3)(-pi/2)", "-1"),
    ("SIN^(1/3) x", "SIN(x)^(1/3)"),
    ("SIN^2([pi/2,pi/2])", "2"),
    ("SIN^2(x=pi/2)", "SIN(x)^2 = 1"),
])
def test_function_powers_use_worksheet_exponentiation(expression, expected):
    context = Context(branch=Branch.REAL)
    assert simp(expression, context) == expected
    assert simp(expected, context) == expected


@pytest.mark.parametrize("argument", ["x", "x-1", "SIN(x)"])
@pytest.mark.parametrize(("m", "n"), [(1, 1), (2, 1), (1, 2), (3, 5), (256, 257)])
def test_a_product_of_nonzero_piecewise_functions_can_vanish_identically(argument, m, n):
    d = f"(ABS({argument})-({argument}))^{m}*(ABS({argument})+({argument}))^{n}"
    assert simp(f"({d})/({d})") == "?"
    assert simp(f"0/({d})") == "?"


def test_the_support_of_a_product_preserves_nonreal_and_negative_powers():
    context = declared("x :epsilon Complex")
    d = "(ABS(x)-x)^2*(ABS(x)+x)"
    assert simp(f"({d})/({d})", context) == "1"
    assert simp("1/((ABS(x)+x)^(-2)*(ABS(x)+x+1))") == "(ABS(x) + x)^2/(ABS(x) + x + 1)"


@pytest.mark.parametrize("factor", ["SIGN(x)-1", "ABS(x)-x"])
def test_the_two_branches_can_vanish_in_different_factors(factor):
    d = f"({factor})^2*(SIGN(x)+1)"
    assert simp(d) == "0"
    assert simp(f"({d})/({d})") == "?"


@pytest.mark.parametrize("function", ["COT", "CSC", "TAN", "SEC"])
def test_a_pole_is_known_before_a_meromorphic_call_enters_a_product(function):
    zero = "(SIN(x)^2+COS(x)^2-1)"
    angle = zero if function in ("COT", "CSC") else f"pi/2+{zero}"
    pole = f"{function}({angle})"
    assert simp(f"0*{pole}") == "?"
    assert simp(f"{pole}/{pole}") == "?"


def test_a_reciprocal_pair_cannot_cancel_its_own_pole():
    zero = "(SIN(x)^2+COS(x)^2-1)"
    assert simp(f"TAN({zero})*COT({zero})") == "?"
