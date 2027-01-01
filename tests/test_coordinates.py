"""Laws of the arithmetic shared by calls, sums and their consumers."""

import pytest
import sympy as sp
from simplifying import simp

from rederive.engine import coordinates as c
from rederive.engine import normal, pipeline, trigonometry
from rederive.engine.context import Context, Direction
from rederive.engine.generators import monic_reduced, rational_content
from rederive.engine.normal import normal_form


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        ("SIGN(SINH(2^((x^2-1)/(x-1))))", "1"),
        ("SIGN(SINH(SIN((x^2-1)/(x-1))))", "SIGN(SIN(x + 1))"),
        ("ASIN((x^2-1)/(x-1))+ACOS(x+1)", "pi/2"),
        ("SIN(LN((x^2-1)/(x-1)))^2+COS(LN(x+1))^2", "1"),
        ("SIN((x+1)*LN(2)-x*LN(2)+LN(3))^2+COS(LN(6))^2", "1"),
        ("SIN((x+1)*(y+1))^2+COS(x*y+x+y+1)^2", "1"),
        ("(x+1)^2-x^2-2*x+1/(SIN(x)+x)", "1/(SIN(x) + x) + 1"),
        ("(x+1)*(LN(2)+LN(3))-x*LN(6)+LN(5)+1/SIN(x)", "1/SIN(x) + LN(30)"),
        ("x/(a*x+1)+x", "x + x/(a*x + 1)"),
        ("x/pi+1/pi+y", "(x + 1)/pi + y"),
        ("x/LN(2)+1/LN(2)+y", "(x + 1)/LN(2) + y"),
        ("x/2+y/2", "x/2 + y/2"),
        ("SOLVE(#e^x = SIN(a),x,Real)", "x = IF(SIN(a) > 0, LN(SIN(a)))"),
    ],
)
def test_finished_operands_in_fresh_commands(text, answer):
    assert simp(text) == answer
    assert simp(answer) == answer


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        ("(a+1)*ATAN(1/2)-a*ATAN(1/2)+ATAN(1/3)", "pi/4"),
        ("((a+1)*x^n-a*x^n)/x", "x^(n - 1)"),
        ("((a+1)*SIGN(x)-a*SIGN(x))*SIN(x)", "SIN(ABS(x))"),
        ("((a+1)*SIGN(x)-a*SIGN(x))*SINH(x)-SINH(ABS(x))", "0"),
        ("(SIGN(x)+LN(2)+LN(3)-LN(6))*SINH(x)-SINH(ABS(x))", "0"),
        ("(SIGN(x)+SIN(x)^2+COS(x)^2-1)*SINH(x)-SINH(ABS(x))", "0"),
        ("((a^2-1)*SIGN(x)/(a-1)-a*SIGN(x))*SINH(x)-SINH(ABS(x))", "0"),
        ("SIGN(x)*((a+1)*SINH(x)-a*SINH(x))-SINH(ABS(x))", "0"),
        ("SIN(x)*(STEP(SIN(y)^2+COS(y)^2-1)+a)", "(2*a + (±1) + 1)*SIN(x)/2"),
        ("SIN(x)*(SIGN((y^2-1)/(y-1)-y-1)+a)", "(a + (±1))*SIN(x)"),
        (
            "COS((a^2+1)*(t^2-4))*SQRT(1+#i)+COS((a^2+1)*(t^2-4))*SQRT(1-#i)",
            "SQRT(2)*SQRT(SQRT(2) + 1)*COS((a^2 + 1)*(t^2 - 4))",
        ),
        ("((a+1)*SIGN(x)-a*SIGN(x))*ATAN(x)+ATAN(1/ABS(x))", "pi/2"),
        ("((a+1)*SIN(x)-a*SIN(x))^2+COS(x)^2", "1"),
        ("1/(COS(x)+#i*SIN(x))", "COS(x) - #i*SIN(x)"),
        ("SIGN((x^2-1)/(x-1)-x-1)", "±1"),
        ("SIGN(SIN(x)^2+COS(x)^2-1)+SIGN(0)", "?"),
    ],
)
def test_a_collected_operand_obeys_the_same_laws_as_a_literal(text, answer):
    assert simp(text) == answer
    assert simp(answer) == answer


@pytest.mark.parametrize(("extra", "result"), [
    ("", "SIN(LN(30)) + COS(LN(30))"),
    ("+SIN(t)^2+COS(t)^2", "SIN(LN(30)) + COS(LN(30)) + 1"),
    ("+LN(2)+LN(3)", "LN(6) + SIN(LN(30)) + COS(LN(30))"),
])
def test_one_collection_for_a_shared_argument_and_one_for_its_parent(monkeypatch, extra, result):
    collected = []
    collect = pipeline.scalar_form

    def counted(value, *args, **kwargs):
        collected.append(value)
        return collect(value, *args, **kwargs)

    monkeypatch.setattr(pipeline, "scalar_form", counted)
    arg = "(x+1)*(LN(2)+LN(3))-x*LN(6)+LN(5)"
    assert simp(f"SIN({arg})+COS({arg}){extra}") == result
    argument, parent = collected
    assert argument.has(sp.log) and argument.free_symbols
    assert parent.has(sp.sin(sp.log(30))) and parent.has(sp.cos(sp.log(30)))


def test_root_splitting_and_polynomial_collection_do_not_undo_each_other(monkeypatch):
    # The answer alone would also pass if the recursion guard broke a cycle.
    build = pipeline._Builder.build
    active, repeated = set(), []

    def checked(builder, node):
        key = builder, node
        if key in active:
            repeated.append(node)
            return build(builder, node)
        active.add(key)
        try:
            return build(builder, node)
        finally:
            active.remove(key)

    monkeypatch.setattr(pipeline._Builder, "build", checked)
    answer = simp("SQRT((2*d-m+r)*(m+r))")
    assert answer == "SQRT(2*d*(m + r) - m^2 + r^2)"
    assert simp(answer) == answer
    assert not repeated


def test_a_free_coefficient_cannot_change_the_angle_basis():
    expected = simp("SINH(x)^2+COS(x)^2")
    for one in ("(a+1)", "(a^2-1)/(a-1)"):
        text = f"({one}*SINH(x)-a*SINH(x))^2+COS(x)^2"
        assert simp(text) == expected
    assert simp(expected) == expected


def test_comparison_does_not_choose_a_neighbors_spelling():
    for order in (("x", "y"), ("y", "x")):
        context = Context(order=order)
        a = "SIN((x+1)*(y+1))"
        b = "COS(x*y+x+y+1)"
        together = simp(f"{a}+{b}", context)
        assert all(simp(term, context) in together for term in (a, b))
        assert simp(f"{a}^2+{b}^2", context) == "1"


@pytest.mark.parametrize("degree", [2, 3, 5])
@pytest.mark.parametrize("shift", [0, 1, 2])
def test_one_column_of_principal_powers(degree, shift):
    """The exponents differ by an integer, even across a zero exponent."""
    d = "(1-x^2)"
    power = f"({degree*shift+1}/{degree})"
    expression = f"x^2/{d}^{power}+{d}^(1-{power})"
    for template in ("{}", "{}+1", "x+{}", "a+{}", "SIN({})"):
        answer = simp(template.format(f"1/{d}^{power}"))
        assert simp(template.format(expression)) == answer
        assert simp(answer) == answer


def test_fractional_column_cancels_the_pole_before_display():
    # (x+2)^6 - 1 is divisible by x+1. A compact input coefficient and
    # its expanded polynomial must permit the same exact division.
    for top in ("(x+2)^6", "x^6+12*x^5+60*x^4+160*x^3+240*x^2+192*x+64"):
        text = f"({top})/(x+1)^(3/2)-1/(x+1)^(3/2)+1/SQRT(x+1)"
        answer = "(x^5 + 11*x^4 + 49*x^3 + 111*x^2 + 129*x + 64)/SQRT(x + 1)"
        assert simp(text) == answer
        assert simp(answer) == answer


@pytest.mark.parametrize("power", [121, 10001])
def test_distant_fractional_powers_stay_sparse(power):
    text = f"a/SQRT(x + 1) + b/(x + 1)^({power}/2)"
    assert simp(text) == text


def test_laurent_support_is_independent_of_coefficient_and_denominator_spelling():
    a, b, s, t = sp.symbols("a b s t")
    # Even cancellation across a sum is ordinary rational arithmetic.
    # The denominator shifts exponents without adding a column.
    forms = [
        a/s + b/t,
        (a*t + b*s)/(s*t),
        (a*t + b*s)**2/(s*t*(a*t + b*s)),
        (a*t + b*s)*(s + 1)/(s**2*t + s*t),
    ]
    for form in forms:
        assert c.support(form, {s, t}) == ({((s, -1),), ((t, -1),)}, {()})
    # The formal ring knows no circle identity.
    assert c.support(1 - s**2, {s, t}) != c.support(t**2, {s, t})
    assert c.support((1 + s)**(10**9), {s}) is None


def test_rational_content_uses_only_exact_top_level_coefficients():
    a, b, x = sp.symbols("a b x")
    total = sp.Rational(4, 9)*x*(a + b) + sp.Rational(2, 3)*sp.sin(2*x + 2)
    assert rational_content(total) == (sp.Rational(2, 9), 2*x*(a + b) + 3*sp.sin(2*x + 2))
    approximate = sp.Float("2.5")*x + sp.Rational(2, 3)*a
    assert rational_content(approximate) == (1, approximate)


def test_powers_created_during_collection_are_reduced_in_the_same_ring():
    x, t = sp.symbols("x t", real=True)
    for degree in (2, 3, 5):
        d = x + 1
        for n in range(degree, degree + 4):
            value = (x + t)**n + x
            reduced = monic_reduced(value.expand(), [(t, degree, d)])
            assert reduced == sp.rem(value, t**degree - d, t).expand()
            text = f"(x+(x+1)^(1/{degree}))^{n}+x"
            answer = simp(text)
            assert simp(answer) == answer


def test_polynomial_adapter_has_no_access_to_user_operands(monkeypatch):
    x, y = sp.symbols("x y", real=True)
    u = (x + 1)*(y + 1)
    original = c._polynomial
    seen = []

    def checked(value, ring):
        assert ring.domain == sp.QQ
        assert set(value.free_symbols) <= set(ring.symbols)
        assert all(type(symbol) is sp.Symbol for symbol in ring.symbols)
        sp.Poly(value, *ring.symbols, domain=sp.QQ)
        seen.append(value)
        return original(value, ring)

    monkeypatch.setattr(c, "_polynomial", checked)
    for a in (sp.sin(u), sp.Abs(x + 1), sp.sqrt(x + 1), sp.exp(u), sp.pi):
        source = (x + a)**3 + x
        before = len(seen)
        answer = normal_form(source)
        assert len(seen) > before
        assert (answer - source).expand() == 0


def test_division_is_bounded_before_building_the_quotient(monkeypatch):
    ring = c._ring(1)
    x, = ring.gens
    monkeypatch.setattr(c, "_DIVISION", 5)
    for n in (3, 4):
        q, r = c._divide(x**n, x + 1)
        assert q*(x + 1) + r == x**n
        assert c._divide(q*(x + 1) + r, x + 1) == (q, r)
    with pytest.raises(c.OutsideRing):
        c._divide(x**5, x + 1)


def test_division_counts_new_parameter_monomials():
    text = "x^40/(x^3+a*x^2+b*x+c)+x"
    answer = simp(text)
    assert answer == "x + x^40/(x^3 + a*x^2 + b*x + c)"
    assert simp(answer) == answer


def test_division_by_a_monomial_can_still_enlarge_coefficients(monkeypatch):
    ring = c._ring(1)
    x, = ring.gens
    small = x / 1024
    monkeypatch.setattr(c, "POWER_BITS", 16)
    with pytest.raises(c.OutsideRing):
        c._divide(1024 * x**2, small)


@pytest.mark.parametrize("extension", [(), (sp.I,), (sp.sqrt(2),)])
def test_gcd_actually_receives_the_bounded_box(monkeypatch, extension):
    x, y, z = sp.symbols("x y z")
    a = x**30*y**10*(z + 1)
    b = x**29*y**21*(z + 1)
    original = c.PolyElement.cofactors
    boxes = []

    def checked(left, right):
        boxes.append((left.degrees(), right.degrees()))
        return original(left, right)

    monkeypatch.setattr(c.PolyElement, "cofactors", checked)
    monkeypatch.setattr(c, "_DIVISION", 2)
    common, p, q = c.cofactors(a, b, extension)
    assert boxes[0] == ((0, 0, 1), (0, 0, 1))
    assert (p, q) == (x, y**11)
    assert (common * p - a).expand() == (common * q - b).expand() == 0


def test_real_denominator_cancels_the_factor_in_both_components(monkeypatch):
    x, y = sp.symbols("x y")
    original = c.PolyElement.cofactors

    def checked(left, right):
        assert left.ring.domain == sp.QQ
        return original(left, right)

    monkeypatch.setattr(c.PolyElement, "cofactors", checked)
    # Cancelling x+i*y as well would introduce i in a real denominator.
    top = (x + sp.I*y)*(x - 1)
    bottom = (x**2 + y**2)*(x - 1)
    assert c.cofactors(top, bottom, (sp.I,)) == (x - 1, x + sp.I*y, x**2 + y**2)


def test_limits_on_the_polynomial_view(monkeypatch):
    x = sp.Symbol("x")
    monkeypatch.setattr(c, "_DEGREE", 8)
    monkeypatch.setattr(c, "POWER_BITS", 16)
    for n in (7, 8, 9):
        assert c.bounded_polynomial(x**n) == (n <= 8)
        assert c.bounded_polynomial(sp.Integer(2**(n+7))) == (n <= 8)
        names = sp.symbols(f"x:{c._RANK+n-8}")
        rank = sp.Mul(*names)
        # Isolate the rank bound from degree and coefficient growth.
        with monkeypatch.context() as bounds:
            bounds.setattr(c, "_DEGREE", 100)
            bounds.setattr(c, "POWER_BITS", 100)
            assert c.bounded_polynomial((x + 1)**(n-1), terms=8) == (n <= 8)
            assert c.bounded_polynomial(rank) == (n <= 8)


def test_gcd_caps_apply_to_both_implicit_cofactors(monkeypatch):
    x = sp.Symbol("x")
    monkeypatch.setattr(c, "_DIVISION", 5)
    for n in (4, 5):
        a = x**n - 2**(n-1)*x
        q, b = c.factors_reduced(a, x - 2)
        assert b == 1
        assert (q*(x - 2)).expand() == a
        assert c.factors_reduced(q*(x - 2), x - 2) == (q, b)

    # SymPy's gcd computes both answers internally. A guard on a
    # subsequent exquo would be too late.
    def forbidden(*args):
        pytest.fail("the coefficient box was too large for gcd")

    monkeypatch.setattr(c.PolyElement, "cofactors", forbidden)
    assert c.factors_reduced(x**6 - 32*x, x - 2) is None
    terms = [x**9/(x - 2), -256*x/(x - 2)]
    assert c.collect(terms, x, 1, lambda t: t) is None


def test_product_and_sum_use_the_same_rational_adapter(monkeypatch):
    x = sp.Symbol("x")
    a = sp.sin((x + 1)**2)
    original = c._polynomial
    seen = []

    def checked(value, ring):
        assert not value.has(x, sp.sin)
        assert value.free_symbols <= set(ring.symbols)
        assert ring.domain == sp.QQ
        seen.append(value)
        return original(value, ring)

    monkeypatch.setattr(c, "_polynomial", checked)
    assert c.factors_reduced(x**2 - a**2, x - a) == (x + a, 1)
    assert len(seen) == 2
    assert c.factors_reduced(x**2 - 2, x - sp.sqrt(2), (sp.sqrt(2),)) == (
        x + sp.sqrt(2), 1
    )


@pytest.mark.parametrize("expression", [
    "SIN(LN(x^2))^2+COS(2*LN(ABS(x)))^2",
    "COS(LN(x^2))^2+SIN(2*LN(ABS(x)))^2",
    "SIN(LN(4*x^2))^2+COS(LN(4)+LN(x^2))^2",
])
def test_complementary_calls_compare_finished_operands(expression):
    assert simp(expression) == "1"


@pytest.mark.parametrize("f", ["ABS(y)", "SIN(y)", "2^y", "SQRT(y)", "LN(y)"])
def test_a_call_inside_an_argument_is_a_polynomial_generator(f):
    assert simp(f"SIN((x+1)*({f}+1))^2+COS(x*{f}+x+{f}+1)^2") == "1"


def test_a_reciprocal_can_be_a_coefficient_of_a_common_factor():
    x, y, z = sp.symbols("x y z")
    a = x - y + (x - y)/(z + 1)
    assert c.cofactors(a, x - y) == (x - y, 1 + 1/(z + 1), 1)
    assert c.exact_quotient(a, x - y) == 1 + 1/(z + 1)
    assert c.exact_quotient(a, x + y) is None


def test_complex_reciprocal_clears_and_cancels_the_same_factors():
    # The lcm is y*z. The common x must come out before taking the norm.
    answer = "y*z*(z - #i*y)/(x*(y^2 + z^2))"
    assert simp("1/(x/y+#i*x/z)") == answer
    assert simp(answer) == answer


@pytest.mark.parametrize("direction", list(Direction))
def test_a_denominator_shared_only_within_one_coefficient(direction):
    context = Context(logarithm=direction)
    expand = direction is Direction.EXPAND
    cases = [
        ("LN(2/(x+1))/a", "(LN(1/(x + 1)) + LN(2))" if expand else "LN(2/(x + 1))"),
        ("LN(6*x)/a", "(LN(x) + LN(6))" if expand else "LN(6*x)"),
        ("LN(x)/a + LN(y)/a", "(LN(x) + LN(y))"),
    ]
    for text, coefficient in cases:
        answer = f"{coefficient}/a + x"
        assert simp(f"x + {text}", context) == answer
        assert simp(answer, context) == answer
    # Two distinct rows really do share the denominator.
    assert simp("x + LN(x)/a + y/a", context) == "(LN(x) + a*x + y)/a"


def test_factorization_uses_only_declared_names_and_bounds_dense_space(monkeypatch):
    x, y = sp.symbols("x y")
    u = sp.exp(sp.sin(x + y))
    original = c.PolyElement.factor_list
    calls = []

    def checked(poly):
        assert poly.ring.domain == sp.QQ
        assert not poly.as_expr().has(x, y, sp.exp, sp.sin)
        calls.append(poly)
        return original(poly)

    monkeypatch.setattr(c.PolyElement, "factor_list", checked)
    scale, factors = c.factorization(1 - 1/(u + 1))
    assert scale == 1
    assert dict(factors) == {u: 1, u + 1: -1}
    assert calls
    monkeypatch.setattr(c, "_DIVISION", 9)
    assert c.factorization(x**2 + y**2) is not None
    calls.clear()
    assert c.factorization(x**2 + y**3) is None
    assert not calls


def test_one_frequency_choice_for_the_region(monkeypatch):
    visits = []
    writes = []
    basis = trigonometry.region
    write = normal._Writer.finished

    def choose(value, context, *, calls):
        visits.append((value, calls))
        return basis(value, context, calls=calls)

    def record(writer, value):
        if value.has(c.Coordinate):
            writes.append((writer, value))
        return write(writer, value)

    monkeypatch.setattr(trigonometry, "region", choose)
    monkeypatch.setattr(normal._Writer, "finished", record)
    # An explicit unit phase raised to a power already has its
    # multiple angle at construction. Use the expanded coordinates
    # to exercise a change of basis inside the arithmetic region.
    assert simp("LN(2)*(COS(x)^2-SIN(x)^2+2*#i*SIN(x)*COS(x))+LN(3)*COS(2*x)") == (
        "LN(6)*COS(2*x) + #i*LN(2)*SIN(2*x)"
    )
    [(collected, calls)] = visits
    (first, original), (second, changed) = writes
    assert collected != original
    for value in (collected, original):
        assert value.has(c.Coordinate) and not value.has(sp.log)
    assert first is second
    assert first.calls is calls
    assert changed != original and changed != collected


def test_conditional_substitution_uses_worksheet_constructors_and_respects_binders():
    answer = simp("SUM(x^k*SIGN(x-1)^2,k,0,n)")
    assert simp(f"SUBST({answer}, x, 1)") == "n + 1"
    assert simp(answer) == answer
    x, y = sp.symbols("x y", real=True)
    value = x + sp.Integral(y, (x, 0, 1))
    assert pipeline._with_fact(value, sp.Eq(y, x), pipeline.Converter(Context())) == value


def test_memoizing_a_computation_does_not_decide_another_input(monkeypatch):
    # Simulate a bounded simplifier that leaves a reducible result. Even
    # if every example currently known has a fixed point, caching has no
    # license to change the value of a fresh request in the same command.
    x = sp.Symbol("x", real=True)
    first, second = sp.sin(2*x), 2*sp.sin(x)*sp.cos(x)
    seen = []

    def reduce(expression, context):
        seen.append(expression)
        return {first: second, second: sp.sin(2*x)}[expression]

    monkeypatch.setattr(pipeline, "_simplified_expression", reduce)
    context = Context()
    for a, b in ((first, second), (second, first)):
        with pipeline._computing(context):
            seen.clear()
            assert [pipeline._expression(v, context) for v in (a, b, a)] == [b, a, b]
            assert seen == [a, b]


def test_results_in_siblings_are_independent_of_memoization(monkeypatch):
    p = "(COS(x)+#i*SIN(x))^2-#e^(2*#i*x)"
    q = "-#e^(2*#i*x)+COS(2*x)+#i*SIN(2*x)"
    for a, b in ((p, q), (q, p)):
        expression = f"[{a},{b},SIN({a}),COS({b})]"
        assert simp(expression) == "[0, 0, 0, 1]"
        with monkeypatch.context() as m:
            m.setattr(pipeline, "_expression", pipeline._simplified_expression)
            assert simp(expression) == "[0, 0, 0, 1]"


@pytest.mark.parametrize("scale", [sp.Rational(3, 10), sp.Rational(-7, 3), sp.Integer(6)])
@pytest.mark.parametrize("power", [1, 2, 3])
def test_one_rational_scale_across_both_sides_of_a_quotient(scale, power):
    x, y = sp.symbols("x y")
    tops = [scale, (x / 2 + y / 3)**power, 6*x + 12*y]
    for bottoms in ([sp.Integer(15)], [sp.Rational(2, 5), (-x / 5 - y / 2)**power]):
        expected = sp.Mul(*tops) / sp.Mul(*bottoms)
        assert sp.cancel(normal._quotient(tops, bottoms) - expected) == 0


def test_a_symbolic_denominator_shifts_every_exponent_by_the_same_amount():
    x = sp.Symbol("x", positive=True)
    n = sp.Symbol("n", integer=True, positive=True)
    assert normal._symbolic_quotient([x**n + 1], [x**n]) == ([1 + x**-n], [])
    assert normal._symbolic_quotient(
        [x**(n+1) + x**(n+2)], [x**(n+3)]
    ) == ([1 + x], [x**2])
