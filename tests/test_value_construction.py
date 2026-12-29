"""Construction and elimination laws at the exact worksheet boundary."""

from itertools import product

import pytest
import sympy as sp

from rederive.engine import factored as f, pipeline, to_sympy
from rederive.engine.context import Context, Definition, Notation
from rederive.engine.value_syntax import value_syntax
from simplifying import declaring, parse, simp


def test_only_completed_rows_survive_and_products_have_a_single_scale():
    x, y, z = sp.symbols("x y z")
    read, product_of = f.read, f.product
    a = read(x + y)
    b = read(z)
    scaled = lambda n: product_of(((read(sp.Integer(n)), 1), (a, 1)))
    assert f.total(((scaled(3), 1), (scaled(2), -1), (b, 1))) == read(x+y+z)
    assert f.total(((a, 1), (a, -1), (b, 1))) == b
    assert f.total(((a, 1), (a, -1))) == f.ZERO
    assert product_of(((scaled(2), 1), (scaled(3), -1))) == read(sp.Rational(2, 3))
    assert product_of(((a, -1), (b, 1), (a, 1))) == b


def test_the_layout_tree_is_an_inverse_on_generated_factored_values():
    x, y = sp.symbols("x y", real=True)
    leaves = [f.read(v) for v in (sp.Rational(2, 3), x, y, sp.sin(x), x+y, 2*x-2*y)]
    terms = [f.product(((u, 1), (v, n))) for u, v, n in product(leaves, leaves, (-2, -1, 1, 3))]
    values = terms + [f.total(((a, 1), (b, -1))) for a, b in product(terms, leaves)]
    for v in values:
        assert f.read(f.expression(v, inert=True)) == v
        assert f.read(f.layout(v)) == v
        if isinstance(v, f.Sum):
            assert len(v.terms) >= 2
            assert len({t.powers for t in v.terms}) == len(v.terms)
            assert all(t.coefficient for t in v.terms)


def test_powers_beyond_reach_remain_generators():
    x = sp.Symbol("x")
    power = sp.Pow(2*x, 10**400, evaluate=False)
    assert f.expression(f.read(power), inert=True) == power


def test_an_outer_operation_uses_the_surviving_kind_of_its_operands():
    assert simp("(SIN(x)^2+COS(x)^2)/SIGN(x)") == "SIGN(x)"
    assert simp("(x+1)*SIN(x)^2-x*SIN(x)^2+COS(x)^2") == "1"
    assert simp("SIGN(x)*SIN(x)+(y^2-1)/(y-1)-y-1") == "SIN(ABS(x))"


@pytest.mark.parametrize(("source", "expected"), [
    ("(x*SIGN(x)>0) AND (x>0)", "x > 0"),
    ("(x=0) XOR (SIN(x)=1)", "x = 0 OR SIN(x) = 1"),
    ("(x<y) IFF (x>0)", "y <= x <= 0 OR 0 < x < y"),
    ("a<=b AND b<=c OR a>=b AND b>=c", "a <= b <= c OR c <= b <= a"),
    ("x > y AND y > x", "y < x < y"),
    ("x^2 /= 4", "x /= -2 AND x /= 2"),
])
def test_reconstructed_statements(source, expected):
    assert simp(source) == expected
    assert simp(expected) == expected


def test_publication_reads_the_exact_tree_even_when_the_display_loses_information():
    context = Context(notation=Notation.DECIMAL)
    first = pipeline.simplify(parse("SIN(x)^2/3 + COS(x)^2/3"), context)
    assert first.value is not None
    again = pipeline.simplify(first.value, context)
    assert (again.text, again.value) == (first.text, first.value)


def test_values_and_operations_use_distinct_readers():
    context = Context(
        assignments={'"a"': parse("PROG(1,2)"), "y": parse("RANDOM(5)")},
        functions={"F": Definition(("z",), None)},
    )
    state = declaring("F", "LAPLACE")
    for value in ("SIN x", "SIN^2 x", "SIN(x)", "F(x)", "[x,2,...,5]", "x AND x"):
        assert value_syntax(parse(value, state), context), value
    for command in (
        'SIN("a")', "y", "F()", "FACTOR(12)", "PROG(1,2)", "LAPLACE(1,t,s)",
        "SUM(k,k,1,2)", "1+RANDOM(3)", "EI(x,4)", "'(2+3)", "x:=2",
    ):
        assert not value_syntax(parse(command, state), context), command
    assert simp("LAPLACE(1,t,s)", state=state) == "1/s"
    assert simp("FACTOR(12)") == "2^2*3"
    assert simp("2^2*3") == "12"


def test_repeated_elements_are_constructed_once_without_running_commands(monkeypatch):
    x = sp.Symbol("x", real=True)
    visits = []
    transform = pipeline._transform

    def counted(value, *args, **kwargs):
        if value == sp.sin(x):
            visits.append(value)
        return transform(value, *args, **kwargs)

    def unexpected(*args, **kwargs):
        pytest.fail("the value reader entered the command pipeline")

    monkeypatch.setattr(pipeline, "_transform", counted)
    monkeypatch.setattr(pipeline, "simplified", unexpected)
    monkeypatch.setattr(pipeline, "_commanded", unexpected)
    monkeypatch.setattr(pipeline, "_evaluate", unexpected)
    assert simp("[SIN(x), SIN(x), SIN(y)^2+COS(y)^2]") == "[SIN(x), SIN(x), 1]"
    assert visits == [sp.sin(x)]


def test_declining_a_large_expansion_keeps_all_the_arithmetic():
    source = "2 + (x+y+z)^20001 + (x+y+z)^20001"
    answer = simp(source)
    assert answer == simp(answer)
    assert answer == simp("2*(x+y+z)^20001 + 2")


@pytest.mark.parametrize("calculation", [
    "GCD(6,4)=2", "DIF(x^2,x)=2*x", "INT(1,x,0,2)=2", "p=2", "IF(1=1,2,3)=2",
])
def test_computed_values_are_published_without_repeating_the_calculation(calculation, monkeypatch):
    context = Context(assignments={"p": parse("2")})
    node = parse("(a<=b AND b<=c OR a>=b AND b>=c) AND " + calculation)
    evaluate = pipeline.evaluate
    executions = []

    def counted(tree, env):
        if env.running:
            executions.append(tree)
        return evaluate(tree, env)

    monkeypatch.setattr(pipeline, "evaluate", counted)
    answer = pipeline.simplify(node, context)
    assert answer.text == "a <= b <= c OR c <= b <= a"
    assert pipeline.simplify(answer.exact, context).text == answer.text
    assert executions == [node]


def test_pending_argument_results_cannot_escape_into_an_independent_request():
    context = Context()
    a, b = sp.symbols("a b")
    visits = []

    def cyclic(value, settings):
        visits.append(value)
        other = b if value == a else a
        return pipeline._remembered(other, settings, cyclic)

    with pipeline._computing(context):
        assert pipeline._remembered(a, context, cyclic) == a
        assert pipeline._remembered(b, context, cyclic) == b
    assert visits == [a, b, b, a]


def test_an_interrupted_command_cannot_publish_half_an_answer_or_replay_effects(monkeypatch):
    x = sp.Symbol("x", real=True)
    wave = 2*sp.sin(x)*sp.cos(x)
    transform = pipeline._transform
    executed = []
    evaluate = pipeline.evaluate

    def counted(node, environment):
        executed.append(node)
        return evaluate(node, environment)

    def interrupt(value, *args, **kwargs):
        if value == wave:
            raise pipeline.StepLimitExceeded("program stopped")
        return transform(value, *args, **kwargs)

    monkeypatch.setattr(pipeline, "_transform", interrupt)
    monkeypatch.setattr(pipeline, "evaluate", counted)
    with pytest.raises(pipeline.StepLimitExceeded, match="program stopped"):
        simp("[GCD(4,2), 2*SIN(x)*COS(x)]")
    assert len(executed) == 1


def test_brackets_are_primitive_before_factors_or_rows_are_indexed():
    x, y = sp.symbols("x y")
    for a, b in product((2, 3, -6, sp.Rational(3, 5)), repeat=2):
        for v in (
            (a*x + a)*(b*x + b) + a*b,
            (a*x + a)*(b*y + b) + (b*x + b)*(a*y + a) + a*b,
        ):
            value = f.read(1/v)
            assert sp.cancel(f.expression(value) - 1/v) == 0
            assert f.read(f.expression(value, inert=True)) == value
    for source, expected in (
        ("1/((2*x+2)*(x+1)+2)", "1/(2*(x^2 + 2*x + 2))"),
        ("1/((2*x+2)*(3*x+3)+6)", "1/(6*(x^2 + 2*x + 2))"),
        ("1/((2*x+2)*(y+1)+(x+1)*(2*y+2)+2)", "1/(2*(2*x*(y + 1) + 2*y + 3))"),
    ):
        assert simp(source) == expected
        assert simp(expected) == expected


def test_presentation_coordinates_have_a_structural_inverse():
    x, n = sp.symbols("x n", real=True)
    for expression in (
        1/sp.tan(x), (3/sp.tan(x) - 7)/sp.tan(x)**2,
        1/sp.tan(x) - sp.cot(x) + 1 + sp.exp(-1),
        sp.exp(-1) + 1, 1/(sp.exp(-1) - 1),
        sp.exp(-2) + sp.exp(3) - 2, 2**(n+2)*x, 2**(n-2) / (x + 1),
        (sp.exp(-2) + 2*sp.exp(-1) + 1) / (sp.exp(-1) - 1),
    ):
        value = f.read(expression)
        representative = f.presentation(value)
        assert f.presentation(representative) == representative
        assert f.read(f.layout(value)) == representative
        assert sp.cancel((f.expression(representative) - expression).rewrite(sp.tan)) == 0


@pytest.mark.parametrize("source", [
    "((1+SIN(x))-ABS(1-x))^2+4*(1+SIN(x))*ABS(1-x)",
    "(TAN(x)-ABS(1-x))^2+4*TAN(x)*ABS(1-x)",
    "((#e^(-x)-1)-ABS(x))^2+4*(#e^(-x)-1)*ABS(x)",
    "((y+1)-SINH(x))^2+4*(y+1)*SINH(x)",
    "(x^n+(y+1))/(x^n*(y+1))",
    "((#e^x+1)-x^n)^2+4*(#e^x+1)*x^n",
    "(x^n+(#e^(-x)-1))/(x^n*(#e^(-x)-1))",
    "((2^(n+1))^2-SINH(x)^2)/(2^(n+1)+SINH(x))",
    "(1-COS(2*x))/#e^(2*#i*x)",
])
def test_collection_of_an_axis_survives_changes_in_its_visible_generators(source):
    answer = pipeline.simplify(parse(source))
    assert pipeline.simplify(answer.exact).exact == answer.exact
    assert simp(answer.text) == answer.text


def test_a_sign_has_one_coefficient_at_its_discontinuity():
    source = "(#e^(-a*s)*SIGN(a)-SIGN(a)+#e^(-a*s)+1)/(2*s)"
    result = simp(source)
    assert result.count("SIGN(a)") == 1
    assert simp(f"SUBST({result},a,0)") == "1/s"


@pytest.mark.parametrize(("wave", "inverse"), [
    ("TAN(x)", "COT(x)"),
    ("TAN(2*x)", "COT(2*x)"),
    ("TAN(x)*TAN(y)", "COT(x)*COT(y)"),
])
def test_constructed_and_typed_reciprocals_have_the_same_generator(wave, inverse):
    expected = f"2*LN(ABS({inverse}))"
    assert simp(f"LN(1/({wave})^2)") == expected
    assert simp(f"LN(({inverse})^2)") == expected
    assert simp(expected) == expected


def test_displaying_reduced_row_fractions_preserves_the_primitive_product_key():
    x, y, z = sp.symbols("x y z", real=True)
    value = f.read(z*(x/101 + y/103 + 1))
    assert f.read(f.layout(value)) == value
    assert f.expression(value, inert=True).as_coeff_Mul()[0] == sp.Rational(1, 10403)
    expected = "z*(x/101 + y/103 + 1)"
    for source in (expected, "z*(103*x+101*y+10403)/10403"):
        assert simp(source) == expected
    assert simp("z*(x/2+y/3+1)") == "z*(3*x + 2*y + 6)/6"


def test_row_denominators_must_be_recoverable_within_arithmetic_reach():
    x, y, z = sp.symbols("x y z")
    a, b = 10**55, 10**55 + 1
    value = f.read(z*(b*x + a*y + a*b)/(a*b))
    assert f.read(f.layout(value)) == value


def test_an_integral_can_display_its_small_coefficients_without_losing_its_common_factor():
    answer = simp("INT(x^4*#e^x*SIN(x)*COS(2*x), x)")
    assert answer.startswith("#e^x*(x^4*COS(x)/4 - 3*x^4*COS(3*x)/20 - x^3*COS(x)")
    assert simp(answer) == answer


def test_a_symbolic_power_can_supply_the_factor_for_a_factorial_shift():
    # The two probability formulas in hank_probs.dfw.
    f = "(x-1)*n!/((n+1-x)!*n^x)"
    g = "(n-1)!*(x-1)/((n+1-x)!*n^(x-1))"
    assert simp(f"{f} - {g}") == "0"
    assert simp("n^(2-x)*(n-1)! - n^(1-x)*n!") == "0"


def test_large_powers_leave_unrelated_factorial_identities_intact():
    assert simp("u^2049 + (n+1)! - n*n!") == "n! + u^2049"
    assert simp("u^2049*x!*(-x)!*SIN(pi*x)") == "pi*u^2049*x"


def test_a_binomial_remains_defined_at_the_integers_used_for_sampling():
    assert simp("VECTOR(SUBST(COMB(5,x),x,k),k,0,5)") == "[1, 5, 10, 10, 5, 1]"
    # The hypergeometric probability mass in Random_distributions.dfw, scaled down.
    mass = "COMB(6,x)*COMB(6,6-x)/COMB(12,6)"
    assert simp(f"SUM(SUBST({mass}, x, k), k, 0, 6)") == "1"


def test_complementary_factorials_still_allow_shifts_on_either_side():
    assert simp("x!*(-x)! - x*(x-1)!*(-x)!") == "0"
    assert simp("COMB(5,x)*(x+1)!/x!") == "120*(x + 1)/(x!*(5 - x)!)"
    assert simp("COMB(5,x)*(6-x)!/(5-x)!") == "120*(6 - x)/(x!*(5 - x)!)"
    assert simp("SUBST(COMB(5,SIN(x))*(SIN(x)+1)!/SIN(x)!,x,pi/2)") == "10"
    assert simp("VECTOR(SUBST(COMB(5,x)*(x+1)!/x!,x,k),k,0,5)") == "[1, 10, 30, 40, 25, 6]"
    assert simp("SUBST(GAMMA(1+x)*GAMMA(1-x),x,0)") == "1"
    assert simp("GAMMA(x)*GAMMA(1-x)") == "pi/SIN(pi*x)"


def test_reflection_reconciles_forms_without_introducing_a_pole_at_zero():
    assert simp("1/(x!*(-x)!) - SIN(pi*x)/(pi*x)") == "0"
    assert simp("x!*(-x)! - pi*x/SIN(pi*x)") == "0"
    assert simp("(x-1)!*(-x)! + x!*(-x)!") == "pi*(x + 1)/SIN(pi*x)"
    assert simp("x!*(-x)!*SIN(pi*x)") == "pi*x"
    assert simp("x!*(-x)!*y!*(-y)!*SIN(pi*x)*SIN(pi*y)") == "pi^2*x*y"
    assert simp("SUBST(SIN(pi*x) + x!*(-x)!, x, 0)") == "1"
    assert simp("SUBST(SIN(pi*x)/(x!*(-x)!), x, 0)") == "0"


def test_an_unrelated_overflow_is_not_a_computation_limit():
    with pytest.raises(OverflowError, match="unrelated"), pipeline._computing(Context()):
        raise OverflowError("unrelated")


def test_the_components_of_a_rotated_point_keep_its_provably_real_radius():
    # Magda_1.dfw writes the ellipse in complex coordinates.
    point = "#e^(#i*t)*SQRT(4-3*COS(t)^2)"
    assert simp(f"RE({point})") == "SQRT(4 - 3*COS(t)^2)*COS(t)"
    assert simp(f"IM({point})") == "SQRT(4 - 3*COS(t)^2)*SIN(t)"
    assert simp("IM(SQRT(-1-COS(t)^2))") == "SQRT(COS(t)^2 + 1)"


def test_an_overflow_in_an_optional_sign_query_leaves_the_sign_unknown(monkeypatch):
    def overflow(expr, positive):
        raise OverflowError

    monkeypatch.setattr(to_sympy, "_sympy_positive_negative", overflow)
    assert sp.Dummy(real=True).is_positive is None


def test_an_exact_tower_can_be_printed_even_when_sorting_it_would_overflow():
    for step in ("EXP(1+x)", "x*EXP(1+x)"):
        answer = simp(f"ITERATE({step}, x, 6, 5)")
        assert "#e^7" in answer
        parse(answer)
