"""Trigonometric arithmetic sees the outer waves of finished operands."""

import pytest
import sympy as sp
from simplifying import declaring, simp
from sympy.polys.rings import PolyElement

from rederive.engine.context import Context, Direction, TrigPower
from rederive.engine.reach import expands_within_reach
from rederive.engine.trigonometry import (
    _circles, _harmonics, _projection, _projective, call, region,
)


def test_expansion_stops_at_coefficients_and_at_the_terms_of_an_angle():
    x, y, t = sp.symbols("x y t", real=True)
    angle = sp.sin(x + y)
    coefficient = sp.log(sp.cos(x + y))
    value = coefficient * sp.sin(angle + t)
    expanded = region(value, Context(trigonometry=Direction.EXPAND))
    assert expanded == coefficient * (
        sp.sin(angle) * sp.cos(t) + sp.cos(angle) * sp.sin(t)
    )


def test_eulers_formula_and_trigonometry_share_angle_names():
    x, y = sp.symbols("x y", real=True)
    angle = sp.sin(x + y)
    value = sp.exp(-sp.I * angle) + sp.I * sp.sin(angle)
    assert region(value, Context()) == sp.cos(angle)


def test_equivalent_angle_names_cancel_during_construction():
    x, y = sp.symbols("x y")
    u = (x + 1) * (y + 1)
    assert region(sp.sin(u) - sp.sin(sp.expand(u)), Context()) == 0


def test_generated_roots_of_unity_use_the_same_octant_as_typed_angles():
    assert call(sp.sin(2 * sp.pi / 7), Context()) == sp.cos(3 * sp.pi / 14)


def test_auto_chooses_a_spelling_of_the_reduced_one_angle_expression():
    for text, expected in (
        ("TAN(a*x/2)^2 + 1", "TAN(a*x/2)^2 + 1"),
        ("(TAN(a*x/2) - 1)/(TAN(a*x/2) + 1)", "-COT(a*x/2 + pi/4)"),
        ("4*SIN(v)^2 + 4*SIN(v)*COS(v) + COS(v)^2 + 9",
         "-3*COS(2*v)/2 + 2*SIN(2*v) + 23/2"),
    ):
        assert simp(text) == expected
        assert simp(expected) == expected


def test_the_frequency_bound_is_relative_to_the_common_angle():
    # A projection can leave a common polynomial factor for the writer.
    # Check the completed quotient in a fresh command.
    for angle in ("x/2", "(x+y)/3", "SIN(x+y)", "10^6*x"):
        value = f"(COS(3*({angle})) + COS({angle}))/COS(2*({angle}))"
        assert simp(value) == simp(f"2*COS({angle})")


def test_harmonic_division_agrees_with_chebyshev_polynomials():
    x = sp.Symbol("x")
    for n in range(2, 13):
        waves = _harmonics(sp.sin(n * x) / sp.sin(x))
        assert sp.expand_trig(waves).expand() == sp.chebyshevu(n - 1, sp.cos(x))


def test_complex_harmonic_division_agrees_on_the_unit_circle():
    x, a, s, c = sp.symbols("x a s c", real=True)
    for n in range(1, 5):
        top = a - sp.I*sp.sin(x)
        bottom = a + sp.I + sp.cos(n*x) + sp.I*sp.sin(n*x)
        p, q = sp.fraction(_harmonics(top / bottom))
        assert not q.has(sp.I)
        difference = sp.expand_trig(p*bottom - q*top)
        cleared = difference.xreplace({sp.sin(x): s, sp.cos(x): c})
        assert sp.rem(cleared.expand(), s**2 + c**2 - 1, s) == 0


def test_harmonic_division_limits_coefficient_growth(monkeypatch):
    x = sp.Symbol("x")
    coefficient = sp.prod(y + 1 for y in sp.symbols("y:20"))

    def rejected(*args, **kwargs):
        raise AssertionError("unbounded polynomial reached cancellation")

    monkeypatch.setattr(PolyElement, "cancel", rejected)
    assert _harmonics(coefficient * sp.sin(2*x) / sp.sin(x)) is None
    # Few terms, but a dense gcd could need 3 * 2^12 coefficients.
    sparse = (1 + sp.cos(x)) / (1 + sp.sin(x) + sum(sp.symbols("a:12")))
    assert _harmonics(sparse) is None


def test_collect_decides_phases_after_combining_coefficient_columns():
    collect = Context(trigonometry=Direction.COLLECT)
    for text in (
        "(a+1)*SIN(x)-a*SIN(x)+2*COS(x)",
        "(a+1)^2*SIN(x)-(a^2+2*a)*SIN(x)+2*COS(x)",
        "(a+1)*(SIN(x)+COS(x))-a*SIN(x)+(1-a)*COS(x)",
    ):
        result = simp(text, collect)
        assert result == "SQRT(5)*SIN(x + ATAN(2))"
        assert simp(result, collect) == result


def test_phase_collection_requires_a_nonzero_real_vector():
    a, b, t = sp.symbols("a b t", real=True)
    collect = Context(trigonometry=Direction.COLLECT)
    for coefficient in (b, sp.I):
        value = a * sp.sin(t) + coefficient * sp.cos(t)
        assert region(value, collect) == value
    for text, answer in (
        ("x*SIN(t) + COS(t)", "SQRT(x^2 + 1)*COS(t - ATAN(x))"),
        ("x*SIN(t) - COS(t)", "-SQRT(x^2 + 1)*COS(ATAN(x) + t)"),
    ):
        assert simp(text, collect) == answer
        assert simp(answer, collect) == answer


def test_a_polynomial_linear_in_one_tangent_needs_no_shifted_angles():
    answer = "(SQRT(2) - 2)*TAN(x)/2 - SQRT(2)/2"
    assert simp("-SIN(x)/COS(x) - COS(x + pi/4)/COS(x)") == answer
    assert simp(answer) == answer


def test_an_arc_multiple_expands_only_the_outer_wave():
    assert simp("SIN(2*ATAN(COS(9*x)))") == "2*COS(9*x)/(COS(9*x)^2 + 1)"


def test_a_triangle_limits_the_expansion_of_the_square_of_each_leg(monkeypatch):
    x = sp.Symbol("x", real=True)
    leg = sp.prod(t + 1 for t in sp.symbols("t:12", real=True))
    arcs = (sp.atan2(leg, sp.sqrt(1 - x**2)), sp.asin(leg / sp.sqrt(1 + x**2)))
    oversized = []
    expand = sp.expand

    def checked(value, **kwargs):
        if not expands_within_reach(value):
            oversized.append(value)
            return value
        return expand(value, **kwargs)

    monkeypatch.setattr(sp, "expand", checked)
    for arc in arcs:
        assert call(arc, Context()) == arc
    assert not oversized


@pytest.mark.parametrize("direction", [Direction.AUTO, Direction.COLLECT])
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("(COS(x)+#i*SIN(x))^2", "COS(2*x) + #i*SIN(2*x)"),
        ("(COS(x)-#i*SIN(x))^3+1", "COS(3*x) + 1 - #i*SIN(3*x)"),
        ("(COS(x)+#i*SIN(x))^(-5)", "COS(5*x) - #i*SIN(5*x)"),
        ("(COS(x)+#i*SIN(x))^10+SIN(y)", "COS(10*x) + SIN(y) + #i*SIN(10*x)"),
        ("(COS(x)+#i*SIN(x))^2+COS(20*x)", "COS(2*x) + COS(20*x) + #i*SIN(2*x)"),
        ("(COS(x)+#i*SIN(x))^5+TAN(y)", "COS(5*x) + TAN(y) + #i*SIN(5*x)"),
        ("LN(2)*(COS(x)+#i*SIN(x))^2+LN(3)*COS(2*x)",
         "LN(6)*COS(2*x) + #i*LN(2)*SIN(2*x)"),
        ("1/(COS(x)+SIN(x))^2", "1/(SIN(2*x) + 1)"),
        ("1/(1+(COS(x)+#i*SIN(x))^3)", "1/2 - #i*TAN(3*x/2)/2"),
        ("1/(1+(COS(x)+#i*SIN(x))^4)", "1/2 - #i*TAN(2*x)/2"),
        ("y/(LN(3)+COS(x)+#i*SIN(x))",
         "y*(COS(x) + LN(3) - #i*SIN(x))/(2*LN(3)*COS(x) + LN(3)^2 + 1)"),
    ],
)
def test_fourier_coordinates_at_top_level_and_in_an_argument(direction, text, expected):
    context = Context(trigonometry=direction)
    state = declaring("f")
    for value, answer in ((text, expected), (f"f({text})", f"f({expected})")):
        assert simp(value, context, state) == answer
        assert simp(answer, context, state) == answer


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("(1 - COS(2*x))/2", "SIN(x)^2"),
        ("(1 + COS(2*x))/2", "COS(x)^2"),
        ("SIN(x)^2*COS(x)^2", "SIN(2*x)^2/4"),
    ],
)
def test_half_step_in_the_fourier_basis(text, expected):
    assert simp(text) == expected
    assert simp(expected) == expected


def test_expand_compares_both_polynomials_with_the_direct_expansion():
    context = Context(trigonometry=Direction.EXPAND)
    for text, answer in (
        ("x*((1+COS(2*x))/2)+a", "x*COS(x)^2 + a"),
        ("x*(COS(2*x)+COS(4*x)/4)+a", "2*x*COS(x)^4 - 3*x/4 + a"),
        ("(COS(x)+#i*SIN(x)+SQRT(x))^2+4^x",
         "2*COS(x)^2 + 2^(2*x) + 2*SQRT(x)*COS(x) + x - 1"
         " + 2*#i*(SIN(x)*COS(x) + SQRT(x)*SIN(x))"),
    ):
        assert simp(text, context) == answer
        assert simp(answer, context) == answer


def test_projection_polynomials_agree_on_the_unit_circle():
    x, s, c = sp.symbols("x s c")
    for n in range(2, 13):
        value = sp.cos(x) + 2*sp.sin(x) + 3*sp.cos(n*x) - 5*sp.sin(n*x)
        polynomial = _projection(value)
        assert polynomial is not None
        for projected in (polynomial, *_circles(polynomial)):
            difference = sp.expand_trig(projected - value)
            residual = difference.xreplace({sp.sin(x): s, sp.cos(x): c})
            assert sp.rem(residual, s**2 + c**2 - 1, s) == 0


def test_centering_a_denominator_does_not_create_poles():
    x = sp.Symbol("x", real=True)
    z = sp.cos(x) + sp.I*sp.sin(x)
    for n in range(1, 7):
        # The denominator equals 2*exp(i*n*x/2)*cos(n*x/2).
        # Its zeros are exactly the poles of the resulting tangent.
        value = _harmonics(1/(1 + z**n))
        assert value == (1 - sp.I*sp.tan(n*x/2))/2
    assert _harmonics(1/(sp.sin(x)**2 + sp.cos(x)**2 - 1)) is None


def test_a_rotation_moves_the_tangent_pole_by_the_same_angle():
    x = sp.Symbol("x", real=True)
    z = sp.cos(x) + sp.I*sp.sin(x)
    for phase in (sp.pi/4, -sp.pi/2, sp.pi/3):
        wave = (sp.cos(phase) + sp.I*sp.sin(phase))*z**3
        # (2*w + 4)/(w + 1) = 3 - (w - 1)/(w + 1).
        assert _harmonics((2*wave + 4)/(wave + 1)) == 3 - sp.I*sp.tan((3*x + phase)/2)
    # A nonunit coefficient puts the pole off the circle.
    assert not _harmonics(1/(z + 2)).has(sp.tan, sp.cot)


def test_division_preserves_both_sides_of_a_rotated_laurent_series():
    x, y, a, b = sp.symbols("x y a b", real=True)
    for angle in (x, 2*x - y, 2*x - y + sp.pi/3):
        v = sp.cos(angle) + sp.I*sp.sin(angle)
        # A prescribed finite part a*v² + b/v and (2*v + 4)/(v + 1)
        # let us check division without asking Simplify to prove itself.
        top = sp.expand_mul((a*v**2 + b*v.conjugate())*(v + 1)) + 2*v + 4
        answer = _harmonics(top/(v + 1))
        finite = a*(sp.cos(2*angle) + sp.I*sp.sin(2*angle)) + b*v.conjugate()
        assert sp.expand_mul(answer - finite - 3 + sp.I*sp.tan(angle/2)) == 0


def test_auto_can_keep_independent_factors_in_different_angle_bases():
    answer = "(COS(2*x) + #i*SIN(2*x))*COS(y)"
    assert simp("(COS(x)+#i*SIN(x))^2*COS(y)") == answer
    assert simp(answer) == answer


def test_expanding_a_tangent_does_not_create_poles_at_its_summands():
    x, y = sp.symbols("x y", real=True)
    expand = Context(trigonometry=Direction.EXPAND)
    assert region(sp.tan(2*x), expand).subs(x, sp.pi/2) == 0
    assert region(sp.tan(x + y), expand).subs({x: sp.pi/2, y: sp.pi/4}) == -1


def test_large_angles_and_mixed_euler_terms_are_bounded_before_expansion(monkeypatch):
    x = sp.Symbol("x", real=True)
    coefficient = sp.prod(t + 1 for t in sp.symbols("t:20"))
    mixed = coefficient * sp.exp(sp.I*x) - sp.I*sp.sin(x)
    expanded = []
    expand_mul = sp.expand_mul

    def checked(value, **kwargs):
        if not expands_within_reach(value):
            expanded.append(value)
            return value
        return expand_mul(value, **kwargs)

    monkeypatch.setattr(sp, "expand_mul", checked)
    monkeypatch.setattr(sp, "expand_trig", lambda value: expanded.append(value))
    assert region(mixed, Context()) == mixed
    huge = 10**9
    for value, direction in (
        (sp.cos(huge*x), Direction.EXPAND),
        (sp.sin(x)**huge, Direction.COLLECT),
    ):
        assert region(value, Context(trigonometry=direction)) == value
    assert not expanded


def test_known_rotations_are_coefficients_of_the_original_frequency():
    value = "2*SIN(x) + 3*SQRT(2)*COS(x+pi/4)/2 - COS(x) - SQRT(2)*SIN(x+pi/4)/2"
    assert simp(value) == "0"


def test_a_shared_pole_can_stay_in_the_common_denominator():
    answer = "(x - COS(t))/SIN(t)"
    assert simp("x/SIN(t)-COS(t)/SIN(t)") == answer
    assert simp(answer) == answer


def test_a_nested_fraction_does_not_make_a_larger_partial_fraction_win():
    value = "2*SIN(x)/COS(x)^2 - 4/SIN(x)"
    assert simp(value) == value


def test_projective_coordinates_on_each_chart_of_the_unit_circle():
    x, s, c, a = sp.symbols("x s c a")
    pair = {sp.sin: s, sp.cos: c}
    for u, v, t in ((s, c, sp.tan(x)), (c, s, sp.cot(x))):
        for d in range(1, 9):
            top = sum((a+i)*u**i*v**j for i in range(d + 1)
                      for j in range(d - i, -1, -2))
            result = _projective(top, 2*v**d, pair, x)
            cleared = sp.expand(2*v**d*result.xreplace({t: u/v}) - top)
            assert sp.rem(cleared, s**2 + c**2 - 1, s) == 0
            # A residual factor remains in the denominator whether or
            # not the power of v was supplied as a separate factor.
            bottom = sp.expand(2*v**d*(1 + a*v))
            projected = _projective(top, bottom, pair, x)
            assert sp.cancel(projected*(1 + a*v) - result) == 0
        # A pole at one of u, v cannot be inferred from a sum.
        assert _projective(u, u + v, pair, x) is None
        assert _projective(1, v, pair, x) is None


def test_the_constant_column_of_a_tangent_polynomial():
    # A genuine cancellation leaves a monomial. If a symbolic constant
    # remains in both bases, their supports tie and we keep the input.
    assert simp("1/COS(x)^2 - 1") == "TAN(x)^2"
    for text in (
        "(2*LN(COS(x)) + 1/COS(x)^2)/(2*a) - 1/(2*a)",
        "(TAN(x)^2 + 2*LN(COS(x)))/(2*a)",
    ):
        assert simp(text) == text


def test_auto_leaves_factoring_to_arithmetic_and_phase_to_collect():
    for text, answer in (
        ("c*COS(x)+2*c*SIN(x)", "c*COS(x) + 2*c*SIN(x)"),
        ("2*COS(x)+2*SIN(x)", "2*COS(x) + 2*SIN(x)"),
        ("y*SIN(x)+y*COS(x)", "y*COS(x) + y*SIN(x)"),
        ("x*(COS(x)+SIN(x))", "x*(COS(x) + SIN(x))"),
        ("#e^x*SIN(x)+#e^x*COS(x)", "#e^x*(COS(x) + SIN(x))"),
    ):
        assert simp(text) == answer
        assert simp(answer) == answer


@pytest.mark.parametrize("direction", list(Direction))
@pytest.mark.parametrize(("n", "sign"), [(2, "+"), (3, "-")])
def test_a_phase_is_the_same_monomial_in_a_sum_or_product(direction, n, sign):
    context = Context(trigonometry=direction)
    z = f"(COS(x){sign}#i*SIN(x))^{n}"
    phase = f"#e^({sign}{n}*#i*x)"
    for text, answer in (
        (f"{z}-{phase}", "0"),
        (f"{z}/{phase}", "1"),
        (f"{z}*#e^(-({sign}{n})*#i*x)", "1"),
        (f"LN(2)*({z}-{phase})+y", "y"),
        (f"SIN({z}-{phase})", "0"),
        (f"(1+{z})/(1+{phase})", "1"),
    ):
        assert simp(text, context) == answer


@pytest.mark.parametrize(("direction", "text", "phase", "rectangular"), [
    (Direction.AUTO, "1/(2+@)", "EXP(#i*x)", "COS(x)+#i*SIN(x)"),
    (Direction.EXPAND, "(2+@)^(-3)", "EXP(-2*#i*x)", "COS(2*x)-#i*SIN(2*x)"),
    (Direction.AUTO, "@/(a+@)", "EXP(x+#i*y)", "#e^x*(COS(y)+#i*SIN(y))"),
    (Direction.EXPAND, "(a+@)*(b+@)", "EXP(x+#i*y)", "#e^x*(COS(y)+#i*SIN(y))"),
    (Direction.COLLECT, "1/(x+@)+1/(x-@)", "EXP(#i*x)", "COS(x)+#i*SIN(x)"),
    (Direction.EXPAND, "(1-@)/(1+@)", "EXP(-2*#i*x)", "COS(2*x)-#i*SIN(2*x)"),
    (Direction.AUTO, "1/(2+@)", "EXP(1+#i)", "#e*(COS(1)+#i*SIN(1))"),
    (Direction.AUTO, "(2+@)^(-3)", "EXP(#i)", "COS(1)+#i*SIN(1)"),
    (Direction.EXPAND, "@*SIN(x)/(1+@)", "EXP(-2*#i*x)", "COS(2*x)-#i*SIN(2*x)"),
    (Direction.EXPAND, "@*SIN(x)/(1+@)", "EXP(1+#i)", "#e*(COS(1)+#i*SIN(1))"),
    (Direction.EXPAND, "(a+@)*(b+@)", "EXP(1+#i)", "#e*(COS(1)+#i*SIN(1))"),
])
def test_phase_arithmetic_matches_rectangular_input(direction, text, phase, rectangular):
    context = Context(trigonometry=direction)
    direct = text.replace("@", phase)
    literal = text.replace("@", f"({rectangular})")
    answer = simp(direct, context)
    assert answer == simp(literal, context)
    assert simp(answer, context) == answer
    assert simp(f"({direct}) - ({literal})", context) == "0"


def test_an_angle_sum_keeps_its_circle_relation_through_denominator_clearing():
    context = Context(trigonometry=Direction.EXPAND)
    answer = simp("(2+EXP(#i*(x+y)))^(-3)", context)
    for angle in ("x", "y"):
        assert f"COS({angle})^2 + SIN({angle})^2" not in answer
    assert simp(answer, context) == answer


def test_a_product_of_phases_collects_the_generated_angle():
    text = "EXP(#i*x)*EXP(#i*(x+y))"
    assert simp(text) == simp("EXP(#i*(2*x+y))")


def test_a_circle_relation_survives_projection_onto_the_real_axis():
    context = Context(trigonometry=Direction.EXPAND)
    assert simp("RE(EXP(1+2*#i)) - #e*(COS(1)^2-SIN(1)^2)", context) == "0"


def test_phase_powers_agree_before_clearing_a_polynomial_denominator():
    template = "1/(1+@+@^2)"
    phase = template.replace("@", "EXP(x+#i*y)")
    literal = template.replace("@", "(#e^x*(COS(y)+#i*SIN(y)))")
    assert simp(f"{phase} - {literal}") == "0"


@pytest.mark.parametrize(("phase", "quotient", "reduced", "direction"), [
    ("EXP(x+#i*y)", "(@^2+1)/(@+#i)", "@-#i", Direction.AUTO),
    ("(#e^x*(COS(y)+#i*SIN(y)))", "(1-@^3)/(1-@)", "@^2+@+1", Direction.AUTO),
    ("EXP(x/2-#i*y/3)", "(@^3-@)/(@-1)", "@^2+@", Direction.EXPAND),
    ("EXP(x+#i*y)", "@/(1+@)-@^2/(1+@)^2", "@/(1+@)^2", Direction.AUTO),
    ("EXP(x+#i*y)", "DIF(@/(1+@),x)", "@/(1+@)^2", Direction.AUTO),
])
def test_cancel_before_rationalizing_a_phase_quotient(phase, quotient, reduced, direction):
    context = Context(trigonometry=direction)
    answer = simp(quotient.replace("@", phase), context)
    assert answer == simp(reduced.replace("@", phase), context)
    assert simp(answer, context) == answer


def test_repeated_phase_pole_keeps_the_power_of_the_norm(monkeypatch):
    original = PolyElement.cofactors

    def checked(left, right):
        if left.ring.domain == sp.QQ_I and all(not c.y for c in right.values()):
            pytest.fail("Gaussian gcd with a real phase norm")
        return original(left, right)

    monkeypatch.setattr(PolyElement, "cofactors", checked)
    p = "EXP(x+#i*y)"
    answer = simp(f"{p}*EXP(x+#i*z)/(1+{p})^3")
    assert answer.endswith("/(#e^(2*x) + 2*#e^x*COS(y) + 1)^3")
    assert "COS(2*y - z)" in answer
    assert simp(answer) == answer


def test_expanded_phase_denominator_recovers_the_repeated_pole():
    p = "EXP(x+#i*y)"
    answer = simp(f"1/(1+2*{p}+EXP(2*x+2*#i*y))")
    assert answer == simp(f"1/(1+{p})^2")
    assert answer.endswith("/(#e^(2*x) + 2*#e^x*COS(y) + 1)^2")


def test_expand_shifts_the_frequencies_before_opening_a_phase_offset():
    context = Context(trigonometry=Direction.EXPAND)
    phase = "EXP(2*x+#i*(y+1))"
    answer = simp(f"DIF(1/(1+{phase})^3,x)", context)
    assert answer == simp(f"-6*{phase}/(1+{phase})^4", context)
    assert simp(answer, context) == answer


def test_numeric_waves_share_an_axis_with_offsets_in_symbolic_angles():
    context = Context(trigonometry=Direction.EXPAND)
    product = "(COS(1)+#i*SIN(1))*(COS(z+1)-#i*SIN(z+1))"
    assert simp(f"{product}-COS(z)+#i*SIN(z)", context) == "0"
    answer = simp("EXP(#i*(z+1/2))/(1+EXP(#i/2))", context)
    assert simp(answer, context) == answer


def test_related_offsets_share_a_step_before_expansion_produces_numeric_waves():
    context = Context(trigonometry=Direction.EXPAND)
    answer = simp("EXP(x+#i*(y+1)) + EXP(2*x+#i*(2*y+2))", context)
    assert simp(answer, context) == answer


@pytest.mark.parametrize(("function", "argument", "point", "direction"), [
    ("SIN", "x+#i", "1", Direction.AUTO),
    ("TAN", "x+#i", "1", Direction.AUTO),
    ("TANH", "x+#i*x", "1", Direction.EXPAND),
    ("CSC", "x+#i", "1", Direction.COLLECT),
    ("SECH", "x+#i*x", "1", Direction.AUTO),
    ("LN", "x+#i*SQRT(2)", "1", Direction.AUTO),
    ("LN", "pi*x+#i", "1/3", Direction.AUTO),
    ("SECH", "pi*x+#i", "1/3", Direction.AUTO),
    ("TAN", "x+2*#i", "1/2", Direction.EXPAND),
    ("SEC", "x+#i*SQRT(2)", "3", Direction.EXPAND),
])
def test_complex_call_commutes_with_substitution(function, argument, point, direction):
    context = Context(trigonometry=direction)
    symbolic = f"{function}({argument})"
    direct = symbolic.replace("x", f"({point})")
    substituted = f"SUBST({symbolic}, x, {point})"
    assert simp(f"{direct} - {substituted}", context) == "0"
    for text in (direct, substituted):
        answer = simp(text, context)
        assert simp(answer, context) == answer


def test_collect_reduces_each_circle_in_a_shared_denominator():
    context = Context(trigonometry=Direction.COLLECT)
    answer = simp("1/(2+EXP(#i*x)+EXP(#i*y))", context)
    assert "^2" not in answer
    assert simp(answer, context) == answer


def test_a_complex_quotient_can_have_a_numeric_coordinate():
    assert simp("TAN(x+#i) - SIN(x+#i)/COS(x+#i)") == "0"
    assert simp("COTH(x+#i)") == simp("COSH(x+#i)/SINH(x+#i)")


def test_collect_orients_the_reciprocal_after_harmonic_division():
    context = Context(trigonometry=Direction.COLLECT)
    answer = simp("CSC(x+#i*y)", context)
    assert answer == simp("1/SIN(x+#i*y)", context)
    assert simp(answer, context) == answer


def test_a_factored_angle_and_an_expanded_multiple_share_one_axis():
    z = "(COS((x+1)*(y+1))+#i*SIN((x+1)*(y+1)))^2"
    assert simp(f"({z}-#e^(2*#i*(x*y+x+y+1)))/(1+{z})") == "0"


def test_reduced_support_determines_the_output_coordinates():
    zero = "COS(x)+#i*SIN(x)-#e^(#i*x)"
    collect = Context(trigonometry=Direction.COLLECT)
    for quotient in ("COS(y)/(1+SIN(y))", "(1-SIN(y))/COS(y)"):
        for context in (Context(), collect):
            answer = simp(f"{zero}+{quotient}", context)
            assert answer == simp(quotient, context) == "COT(y/2 + pi/4)"
            assert simp(answer, context) == answer
    total = f"{zero}+y*(COS(x)+SIN(x))"
    assert simp(total) == simp("y*(COS(x)+SIN(x))")
    assert simp(total, collect) == "SQRT(2)*y*SIN(x + pi/4)"
    assert simp("1-COS(4*x)") == "2*SIN(2*x)^2"


def test_wave_cancellation_keeps_logarithm_coefficients_until_they_can_join():
    answer = simp("LN(3)*(COS(x)+#i*SIN(x))^2+LN(2)*#e^(2*#i*x)")
    assert answer == "LN(6)*(COS(2*x) + #i*SIN(2*x))"
    assert simp(answer) == answer


def test_a_complex_angle_is_a_formal_phase_without_a_conjugation_assumption():
    x = sp.Symbol("x", complex=True)
    z = sp.cos(x) + sp.I*sp.sin(x)
    assert region(z**3 * sp.exp(-3*sp.I*x), Context()) == 1
    collect = Context(trigonometry=Direction.COLLECT)
    assert region(1/(1 + sp.exp(2*sp.I*x)), collect) == (1 - sp.I*sp.tan(x))/2


def test_a_real_amplitude_is_a_coefficient_in_the_same_wave_calculation():
    x = sp.Symbol("x", real=True)
    y = sp.Symbol("y", complex=True)
    pair = sp.exp(-x + sp.I*y) + sp.exp(-x - sp.I*y)
    assert region(pair - 2*sp.exp(-x)*sp.cos(y), Context()) == 0
    assert region(sp.exp(-x + sp.I*y), Context()) == sp.exp(-x + sp.I*y)


@pytest.mark.parametrize("basis", [TrigPower.SINES, TrigPower.COSINES])
def test_multiple_angles_have_the_same_content_on_either_axis(basis):
    context = Context(trigonometry=Direction.EXPAND, trigpower=basis)
    x = sp.Symbol("x")
    s, c = sp.sin(x), sp.cos(x)
    axis = s if basis is TrigPower.SINES else c
    expected = 2*(16*axis**4 - 16*axis**2 + 3)*s*c
    # Compare as independent indeterminates. Ordinary variable order
    # determines which factors are displayed outside the polynomial.
    assert region(sp.sin(6*x), context).expand() == expected.expand()
    answer = simp("SIN(6*x)", context)
    assert simp(answer, context) == answer
