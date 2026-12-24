"""Relations between worksheet answers across the boundary of wave arithmetic."""

import pytest
import sympy as sp
from simplifying import declaring, parse, simp

from rederive.engine.context import Context, Direction
from rederive.engine.from_sympy import from_sympy
from rederive.engine.to_sympy import Converter
from rederive.engine.trigonometry import _wave_spelling
from rederive.engine.wave_values import WaveRatio


def _value(text, state=None):
    """Read back without running Simplify. This ignores term order but keeps factors."""
    return Converter(Context()).convert(parse(text, state))


def _ratio(value):
    angles = {w: w.args[0] for w in value.atoms(sp.sin, sp.cos, sp.tan, sp.cot)}
    return WaveRatio.read(value, angles, set())


def _circle_check(source, result, x):
    """An independent check in Q(i)[s,c]/(s²+c²-1), without exponentials."""
    s, c = sp.symbols("s c")
    difference = (source - result).replace(sp.tan, lambda a: sp.sin(a)/sp.cos(a))
    difference = difference.replace(sp.cot, lambda a: sp.cos(a)/sp.sin(a))
    polynomial, denominator = sp.fraction(sp.together(sp.expand_trig(difference)))
    names = {sp.sin(x): s, sp.cos(x): c}
    assert sp.rem(denominator.xreplace(names), s**2 + c**2 - 1, s) != 0
    assert sp.rem(polynomial.xreplace(names), s**2 + c**2 - 1, s) == 0


def test_reduced_wave_value_forgets_the_original_frequency_lattice():
    x = sp.Symbol("x", real=True)
    for t in (x, x/3, 5*x, x + 1):
        half = _ratio(sp.sin(t)**2)
        assert half is not None and half.angle == 2*t
        assert half == _ratio((1 - sp.cos(2*t))/2)
        assert half == _ratio(4*sp.sin(t/2)**2*sp.cos(t/2)**2)
        # A rotated pole is still defined over the Gaussian rationals.
        pole = _ratio(sp.cos(t)/(1 + sp.sin(t)))
        assert pole is not None
        assert pole == _ratio(sp.cot(t/2 + sp.pi/4))
        assert _ratio(sp.cos(t)**2 + sp.sin(t)**2).angle is None


@pytest.mark.parametrize("degree", [2, 3, 4, 5, 6, 7, 8, 10, 12])
def test_geometric_quotients_emit_a_completed_wave_value(degree, monkeypatch):
    from rederive.engine import trigonometry
    x = sp.Symbol("x", real=True)
    u = sp.cos(2*x)
    quotient = (u**degree - 1)/(u - 1)
    ratio = _ratio(quotient)
    assert ratio is not None and ratio.bottom.LC() == 1
    assert ratio == _ratio(sum(u**k for k in range(degree)))
    spelling = _wave_spelling(ratio)
    assert _ratio(_value(from_sympy(spelling).text)) == ratio
    _circle_check(quotient, spelling, x)

    visits = []

    def once(value, layout):
        visits.append(value)
        return _wave_spelling(value, layout)

    monkeypatch.setattr(trigonometry, "_wave_spelling", once)
    result = simp(f"(COS(2*x)^{degree}-1)/(COS(2*x)-1)")
    assert len(visits) == 1
    assert _ratio(_value(result)) == ratio
    if degree == 4:
        assert result == "(COS(4*x) + 3)*COS(x)^2"
    assert simp(result) == result


@pytest.mark.parametrize("factor", [
    "a+COS(y)", "a+COS(y)+SIN(z)", "a+#e^(b+#i*y)", "a+SIN(y)*COS(z)",
    "1/(SIN(y)^2*COS(z)^2*SIN(t)^2)",
])
@pytest.mark.parametrize("degree", [4, 6])
def test_independent_frequency_groups_choose_their_own_chart(factor, degree):
    quotient = f"(COS(2*x)^{degree}-1)/(COS(2*x)-1)"
    answer = simp(f"({factor})*({quotient})")
    # Compare as polynomials in independent letters. Trigonometric
    # identities would disguise a different chart of either factor.
    expected = _value(simp(factor)) * _value(simp(quotient))
    assert (_value(answer) - expected).expand() == 0
    assert simp(answer) == answer


@pytest.mark.parametrize("factor", ["a+COS(x)", "COS(x)+COS(y)"])
@pytest.mark.parametrize("operation", ["*", "/"])
def test_a_mixed_factor_can_share_the_quotients_frequency(factor, operation):
    source = f"((COS(2*x)^4-1)/(COS(2*x)-1)){operation}({factor})"
    expected = f"((COS(4*x)+3)*COS(x)^2){operation}({factor})"
    answer = simp(source)
    assert _value(answer) == _value(expected)
    assert simp(answer) == answer


def test_quotient_charts_decode_without_calling_the_wave_chooser():
    x = sp.Symbol("x", real=True)
    s, c = sp.sin(x), sp.cos(x)
    for u, v in ((s, c), (c, s)):
        for n in range(1, 5):
            for d in range(1, 4):
                source = u**n/(v**n * (2*v**d + 1))
                ratio = _ratio(source)
                assert ratio is not None
                assert ratio == _ratio(u**n/(2*v**(n+d) + v**n))
                emitted = _wave_spelling(ratio)
                assert emitted is not None
                assert _ratio(_value(from_sympy(emitted).text)) == ratio
                _circle_check(source, emitted, x)


@pytest.mark.parametrize("text", [
    "G(a)^3 + G(a)^2 + G(a)",
    "G(a)^3 + 2*G(a)^2 + 4*G(a)",
    "G(a)*(G(a)^2 + 2*G(a) + 4)",
    "(G(a)+2)^3/3 - 8/3",
    "G(a*x)/a^2 - x*F(a*x)/a",
    "2*x*F(a*x)/a^2 + x^2*G(a*x)/a - 2*G(a*x)/a^3",
    "(2*a*x*F(a*x) + a^2*x^2*G(a*x) - 2*G(a*x))/a^3",
    "((a-b)*F(t) + (a+b)*G(t))/4",
    "#e^(-t)*F(t) - #e^t*F(t) + #e^t*G(t) + #e^(-t)*G(t)",
    "F(t) + G(t) + H(t^2)*F(t) + K(t^2)*G(t)",
])
def test_ordinary_factoring_and_denominators_follow_the_same_rules_for_waves(text):
    # These require no circle identity. Use independent calls with the
    # same variable dependence as the waves to obtain the arithmetic form.
    def waves(expression):
        return expression.replace("F(", "COS(").replace("G(", "SIN(")

    state = declaring("F", "G", "H", "K")
    ordinary = simp(text, state=state)
    answer = simp(waves(text), state=state)
    assert _value(answer, state) == _value(waves(ordinary), state)
    assert simp(answer, state=state) == answer


@pytest.mark.parametrize("text", ["1-COS(x)", "1+COS(x)", "1-COS(4*x)", "SIN(x)^4-COS(x)^4"])
def test_a_common_scale_cannot_choose_the_angle_basis(text):
    # Expand only ordinary arithmetic. SIN(x/2) and COS(x) must still be
    # independent here or an unwanted change of basis would go unnoticed.
    original = _value(simp(text))
    for scale in ("-1", "2", "3/5", "a", "a/3", "1/a"):
        answer = simp(f"({scale})*({text})")
        assert (_value(answer) - _value(scale)*original).expand() == 0, (scale, answer)
        assert simp(answer) == answer


def test_half_steps_in_a_polynomial_root_and_quotient():
    assert simp("(1-COS(x))/2") == "1/2 - COS(x)/2"
    assert simp("SQRT(1-COS(x))") == "SQRT(2)*ABS(SIN(x/2))"
    assert simp("SIN(x)/(1+COS(x))") == "TAN(x/2)"


@pytest.mark.parametrize(("top", "bottom", "pole"), [
    ("SIN(x)", "1+COS(x)", "TAN(x/2)"),
    ("COS(x)", "1+SIN(x)", "COT(x/2 + pi/4)"),
])
@pytest.mark.parametrize("finite", ["COS(x)", "SIN(x)", "COS(2*x)", "COS(x)+y"])
def test_only_the_pole_needs_a_half_step(top, bottom, pole, finite):
    # Clearing a denominator before the wave calculation must not change
    # the frequencies of the finite part.
    expected = _value(f"{pole} + {finite}")
    for text in (f"{top}/({bottom}) + {finite}",
                 f"({top} + ({finite})*({bottom}))/({bottom})"):
        answer = simp(text)
        assert _value(answer) == expected
        assert simp(answer) == answer


@pytest.mark.parametrize(("quotient", "wave"), [
    ("(TAN(x)+TAN(y))/(1-TAN(x)*TAN(y))", "TAN(x + y)"),
    ("(TAN(2*x)-TAN(3*y))/(1+TAN(2*x)*TAN(3*y))", "TAN(2*x - 3*y)"),
    ("(COT(x)*COT(y)-1)/(COT(x)+COT(y))", "COT(x + y)"),
    ("(SIN(x)+SIN(y))/(COS(x)+COS(y))", "TAN(x/2 + y/2)"),
])
def test_a_single_pole_can_span_several_frequency_axes(quotient, wave):
    assert simp(quotient) == wave
    assert simp(f"{wave} - {quotient}") == "0"
    assert simp(wave) == wave


def test_distinct_poles_do_not_refine_the_polynomial_lattice():
    for other in ("TAN(x)", "SIN(2*x)/(2+COS(x))"):
        answer = simp(f"SIN(x)/(1+COS(x)) + {other}")
        assert not _value(answer).has(_value("SIN(x/2)"), _value("COS(x/2)"))
        assert simp(answer) == answer


def test_a_pole_exposed_by_projection_is_available_before_factoring():
    for text in (
        "SIN(x)/(2*COS(x)^3 - COS(x))",
        "SIN(x)/(COS(x)*(2*COS(x)^2 - 1))",
    ):
        answer = simp(text)
        assert answer == "TAN(x)/COS(2*x)"
        assert simp(answer) == answer


@pytest.mark.parametrize("factor", ["SIN(x)", "COS(x)", "1/SIN(x)", "1/COS(x)"])
def test_a_common_wave_exposes_the_same_group_on_either_side_of_collection(factor):
    factored = simp(f"{factor}*(1 + COS(2*y))")
    assert _value(factored) == _value(f"2*{factor}*COS(y)^2")
    assert simp(f"{factor} + {factor}*COS(2*y)") == factored
    assert simp(factored) == factored


@pytest.mark.parametrize("text", [
    "TAN(2*x) - TAN(x)",
    "TAN(2*x) + TAN(x)",
    "TAN(x)*(TAN(x)-TAN(2*x))",
    "TAN(2*x)*(TAN(x)-TAN(2*x))",
    "(TAN(x)-TAN(2*x))/COS(x)",
    "(COS(x)+COS(3*x))/SIN(x)",
    "(SIN(x)+TAN(2*x)*COS(x))/COS(x)",
])
def test_changing_a_pole_coordinate_cannot_defer_a_reduction(text):
    answer = simp(text)
    assert simp(answer) == answer


def test_one_angle_in_the_denominator_can_still_have_multiple_poles():
    assert simp("SIN(x)/(1+COS(x)) + TAN(2*x)") == "TAN(x/2) + TAN(2*x)"


@pytest.mark.parametrize("angle", ["x", "2*pi*x/3", "x + y"])
def test_a_constant_divisor_preserves_the_shifted_wave(angle):
    a, b = f"{angle} + pi/3", f"{angle} + pi/6"
    # This dot product is COS(pi/6). Its reduction shouldn't expand
    # the phase of a separate factor on the same axis.
    divisor = f"SIN({a})*SIN({b}) + COS({a})*COS({b})"
    answer = simp(f"COS({a})/({divisor})")
    assert answer == simp(f"2*SQRT(3)*COS({a})/3")
    assert simp(answer) == answer


@pytest.mark.parametrize("angle", ["x", "2*x", "x + y", "SIN(x)"])
def test_powers_in_one_monomial_share_their_frequency(angle):
    t = f"pi/4 + ({angle})/4"
    answer = simp(f"SIN({t})^2*COS({t})^2")
    assert answer == simp(f"(1 + COS({angle}))/8")
    assert simp(answer) == answer


@pytest.mark.parametrize(("text", "expected"), [
    ("(1-COS(x)^2)/(1-SIN(x)^2)", "TAN(x)^2"),
    ("(1-SIN(x)^2)/(1-COS(x)^2)", "COT(x)^2"),
    ("(SIN(x)+COS(x))^2*TAN(x)", "2*SIN(x)^2 + TAN(x)"),
    ("(SIN(x)+COS(x))^2/TAN(x)", "2*COS(x)^2 + COT(x)"),
    ("((#e^(#i*x)+#e^(-#i*x))/2)/SIN(2*x)", "1/(2*SIN(x))"),
    ("(#e^(#i*x)+#e^(-#i*x))/2-TAN(x)", "COS(x) - TAN(x)"),
    ("(1-COS(x)^2)*(1-SIN(y)^2)", "SIN(x)^2*COS(y)^2"),
    ("(1-COS(2*x))/(1-COS(2*y)^2)", "2*SIN(x)^2/SIN(2*y)^2"),
    ("SIN(2*x)/SIN(x)-2*COS(x)+TAN(y)+TAN(z)", "TAN(y) + TAN(z)"),
    ("(COS(x)+#i*SIN(x))^3/TAN(x)", "COT(x)*COS(3*x) + #i*COT(x)*SIN(3*x)"),
    ("COS(2*x) + 2*SIN(x)^2 + COS(20*x)", "2*COS(10*x)^2"),
    ("LN(2)+SIN(2*x)/SIN(x)-2*COS(x)+TAN(y)+TAN(z)", "TAN(y) + TAN(z) + LN(2)"),
    ("SIN(2*x)/SIN(x)+SIN(2*y)/SIN(y)-2*COS(x)-2*COS(y)", "0"),
])
def test_reductions_on_related_frequencies_and_separate_axes(text, expected):
    assert simp(text) == expected
    assert simp(expected) == expected


@pytest.mark.parametrize("direction", list(Direction))
@pytest.mark.parametrize(("left", "right", "total"), [
    ("2", "-1", "1"), ("a", "-1", "a-1"), ("LN(2)", "LN(3)", "LN(6)"),
])
def test_two_writings_of_the_same_wave_combine_in_one_command(direction, left, right, total):
    context = Context(trigonometry=direction)
    answer = simp(f"{left}*(1-COS(2*x)^2) + ({right})*SIN(2*x)^2", context)
    assert simp(answer, context) == answer
    # Verify the polynomial on the unit circle independently of the chosen axis.
    s, c = sp.symbols("s c")
    difference = _value(answer) - _value(total)*_value("SIN(2*x)")**2
    polynomial = sp.expand_trig(difference).xreplace({_value("SIN(x)"): s, _value("COS(x)"): c})
    assert sp.rem(polynomial.expand(), s**2 + c**2 - 1, s) == 0
