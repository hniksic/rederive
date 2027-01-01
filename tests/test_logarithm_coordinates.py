"""Logarithms as additive coordinates of one arithmetic region."""

import pytest
import sympy as sp
from simplifying import declared, simp

from rederive.engine import reach
from rederive.engine.context import Branch, Context, Direction
from rederive.engine.coordinates import Calls, Coordinate
from rederive.engine.logarithms import LogView
from rederive.engine.normal import normal_form_in
from rederive.engine.scalars import scalar_form


def _view(context):
    return LogView(context, Calls(), lambda v: scalar_form(v, context))


@pytest.mark.parametrize("direction", list(Direction))
def test_one_arithmetic_operation_in_shared_logarithm_coordinates(direction):
    """The x coefficient cancels in the formal ring, before any join."""
    x = sp.Symbol("x", real=True)
    context = Context(logarithm=direction)
    initial = (x + 1) * (sp.log(2) + sp.log(3)) - x * sp.log(6) + sp.log(5)
    view = _view(context)
    region = view.lower(initial)
    names = region.free_symbols - {x}
    assert len(names) == 3
    assert all(isinstance(s, Coordinate) for s in names)
    assert not region.has(sp.log)
    assert sp.Poly(region, x, *names, domain=sp.QQ).as_expr() == sp.Add(*names)
    assert view.write(normal_form_in(region, context)) == sp.log(30)


@pytest.mark.parametrize("direction", list(Direction))
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("(x+1)*(LN(2)+LN(3))-x*LN(6)+LN(5)", "LN(30)"),
        ("(x+1)*(LN(2)+LN(3))-x*LN(3)+LN(5)", "LN(2)*x + LN(30)"),
        ("(x+1)*LN(3/2)-x*LN(3)+x*LN(2)+LN(5)", "LN(15/2)"),
        ("(x+1)*LN(6)", "LN(6)*(x + 1)"),
        ("SQRT(2)*LN(2)+SQRT(2)*LN(3)", "SQRT(2)*LN(6)"),
        ("(x+1)*LN(2)-x*LN(2)+LN(3)+LN(5)^2", "LN(5)^2 + LN(6)"),
        ("SIN((x+1)*(LN(2)+LN(3))-x*LN(6)+LN(5))", "SIN(LN(30))"),
        ("LN(2)+SIN(LN(2)+LN(3))", "SIN(LN(6)) + LN(2)"),
    ],
)
def test_logarithms_join_on_the_completed_coefficients(text, expected, direction):
    context = Context(logarithm=direction)
    assert simp(text, context) == expected
    assert simp(expected, context) == expected


@pytest.mark.parametrize(
    ("direction", "expected"),
    [
        (Direction.AUTO, "LN(3*t) + LN(u)"),
        (Direction.COLLECT, "LN(3*t) + LN(u)"),
        (Direction.EXPAND, "LN(t) + LN(u) + LN(3)"),
    ],
)
def test_unknown_phases_stay_separate_in_the_constant_term(direction, expected):
    text = "(x+1)*(LN(t)+LN(3))-x*LN(3*t)+LN(u)"
    assert simp(text, Context(logarithm=direction)) == expected


@pytest.mark.parametrize("direction", [Direction.AUTO, Direction.COLLECT])
@pytest.mark.parametrize(
    ("extra", "answer"),
    [
        ("", "LN(-(COS(x) - SIN(x) + 1)/2)"),
        ("+LN(2)", "LN(-COS(x) + SIN(x) - 1)"),
        ("+LN(6)", "LN(3*(-COS(x) + SIN(x) - 1))"),
    ],
)
def test_a_join_exposes_content_before_the_row_places_its_rationals(direction, extra, answer):
    context = Context(logarithm=direction)
    text = "LN(TAN(x/2)-1) - LN(TAN(x/2)^2+1)" + extra
    assert simp(text, context) == answer
    assert simp(answer, context) == answer


@pytest.mark.parametrize("direction", list(Direction))
@pytest.mark.parametrize(
    ("apart", "together"),
    [
        ("1/x^2 + 1", "(x^2 + 1)/x^2"),
        ("1/(x+1) + 1/(y+1)", "(x+y+2)/((x+1)*(y+1))"),
    ],
)
def test_the_same_rational_argument_uses_the_same_logarithm(apart, together, direction):
    context = Context(logarithm=direction)
    assert simp(f"LN({apart}) - LN({together})", context) == "0"


@pytest.mark.parametrize(
    ("quotient", "answer"),
    [
        ("(a*x+b)/a", "LN(x + b/a)"),
        ("(x-a)*(x+a)/x^2", "LN(1 - a^2/x^2)"),
        ("(1-x^2*z)/x^2", "LN(1/x^2 - z)"),
        ("(x+1)/a", "LN((x + 1)/a)"),
        ("(x+2)/(x+1)", "LN((x + 2)/(x + 1))"),
    ],
)
def test_logarithms_read_monomial_denominators_as_negative_powers(quotient, answer):
    assert simp(f"LN({quotient})") == answer
    assert simp(answer) == answer


def test_closed_logarithms_respect_the_expansion_bound(monkeypatch):
    # The twelfth power of a four-term sum has 455 terms before collection.
    monkeypatch.setattr(reach, "EXPANSION", 300)
    product = 3 * (sp.pi + sp.E + sp.sqrt(2) + 1)**12
    expand = sp.expand

    def checked(value, *args, **kwargs):
        assert value != product
        return expand(value, *args, **kwargs)

    monkeypatch.setattr(sp, "expand", checked)
    text = "12*LN(pi + #e + SQRT(2) + 1) + LN(3)"
    assert simp(text) == text


def test_a_large_common_weight_stays_outside_a_small_rational_logarithm():
    k = sp.Integer(12345678901)
    value = k * sp.log(2) + k * sp.log(3)
    for direction in Direction:
        context = Context(logarithm=direction)
        assert scalar_form(value, context) == k * sp.log(6)


@pytest.mark.parametrize(
    ("direction", "expected"),
    [
        (Direction.AUTO, "x*LN(6*x)"),
        (Direction.COLLECT, "x*LN(6*x)"),
        (Direction.EXPAND, "x*(LN(x) + LN(6))"),
    ],
)
def test_a_row_may_include_a_log_depending_on_its_generator(direction, expected):
    context = Context(logarithm=direction)
    assert simp("x*LN(x)+x*(LN(2)+LN(3))", context) == expected
    assert simp(expected, context) == expected


def test_equal_polynomial_arguments_share_a_logarithm_coordinate():
    y, t = sp.symbols("y t", real=True)
    argument = (t + 1) * (y + 1)
    initial = sp.log(argument) - sp.log(argument.expand())
    assert _view(Context()).lower(initial) == 0


@pytest.mark.parametrize("factor", [sp.Integer(2), sp.Symbol("p", positive=True)])
def test_shared_factors_cancel_in_the_same_polynomial_as_the_ordinary_part(factor):
    x = sp.Symbol("x", real=True)
    total = x * sp.log(factor * x) - x * sp.log(x) - x * sp.log(factor) + x
    region = _view(Context()).lower(total)
    assert not region.has(sp.log)
    names = region.free_symbols - {x}
    assert len(names) == 2
    # The two log columns already have zero coefficients.
    assert sp.Poly(region, x, *names, domain=sp.QQ).as_expr() == x


@pytest.mark.parametrize("direction", list(Direction))
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("x*LN(2*x)-x*LN(x)-x*LN(2)+x", "x"),
        ("x*LN(2*x)-x*LN(x)-x*LN(2)+x+SIN(y)", "SIN(y) + x"),
        ("SIN(x*LN(2*x)-x*LN(x)-x*LN(2)+x)", "SIN(x)"),
        ("x*y*LN(x*(y^2+1))-x*y*LN(x)-x*y*LN(y^2+1)+x*y", "x*y"),
        ("x*LN(p*x)-x*LN(x)-x*LN(p)+x*(y+1)+LN(5)", "x*(y + 1) + LN(5)"),
    ],
)
def test_a_mixed_row_includes_every_log_and_the_free_part(text, expected, direction):
    context = declared("p :epsilon Real (0, inf)", logarithm=direction)
    assert simp(text, context) == expected
    assert simp(expected, context) == expected


def test_a_factor_in_a_mixed_coefficient_can_join_a_symbolic_log():
    assert simp("x*LN(x)+x*(LN(2)+y+1)") == "x*LN(2*x) + x*(y + 1)"
    positive = declared("p :epsilon Real (0, inf)")
    assert simp("x*LN(x)+x*(1+LN(p))", positive) == "x*LN(p*x) + x"


def test_a_monomial_can_span_several_coefficient_levels():
    # The arithmetic writer collects the last two logs under x, while the
    # first log itself depends on x. All three have coefficient x*y.
    text = "x*y*LN(x)+x*(y*LN(y^2+1)+y*LN(5)+1)"
    expected = "x*y*LN(5*x*(y^2 + 1)) + x"
    assert simp(text) == expected
    assert simp(expected) == expected


def test_a_join_can_create_a_shared_denominator_of_the_coefficient():
    text = "x*(LN(y)+LN(t))/2+x*LN(2)"
    expected = "x*(LN(y) + LN(4*t))/2"
    assert simp(text) == expected
    assert simp(expected) == expected


def test_two_unknown_phases_in_a_mixed_row_must_not_cancel():
    x, y = sp.symbols("x y", real=True)
    total = x * (sp.log(x * y) - sp.log(x) - sp.log(y) + 1)
    result = scalar_form(total, Context())
    assert result.subs({x: -1, y: -1}) == 2 * sp.pi * sp.I - 1


@pytest.mark.parametrize(
    "context", [Context(), declared("y :epsilon Real (0, inf)")], ids=["real", "positive"]
)
def test_joining_does_not_change_the_common_factor_on_readback(context):
    text = "y*LN(x)+y*LN(y^2+1)+y"
    answer = simp(text, context)
    assert simp(answer, context) == answer


def test_one_logarithmic_row_needs_one_collection(monkeypatch):
    seen = []
    original = LogView.lower

    def counted(self, expression, *args, **kwargs):
        seen.append(expression.atoms(sp.log))
        return original(self, expression, *args, **kwargs)

    monkeypatch.setattr(LogView, "lower", counted)
    assert simp("(x+1)*(LN(2)+LN(3))-x*LN(6)+LN(5)") == "LN(30)"
    assert seen == [{sp.log(n) for n in (2, 3, 5, 6)}]


@pytest.mark.parametrize("factor", [
    "SIN(LN(x))", "SQRT(LN(x))", "x^LN(x)", "1/LN(x)", "(x+1)^LN(2)", "LN(x)^2",
])
def test_an_opaque_coefficient_can_have_its_own_logarithms(factor):
    expression = f"({factor}+1)*(LN(2)+LN(3))-({factor})*LN(6)+LN(5)"
    assert simp(expression) == "LN(30)"


@pytest.mark.parametrize("factor", ["SQRT(LN(x))", "1/LN(x)", "LN(x)^2"])
def test_a_seal_inside_a_power_cannot_capture_an_outer_coordinate(factor):
    # The same LN(x) occurs in two roles. Only the linear occurrence
    # belongs to the outer coefficient table.
    text = f"({factor}+1)*(LN(2)+LN(x))-({factor})*LN(2*x)+LN(5)"
    assert simp(text) == "LN(10*x)"
    assert simp("LN(10*x)") == "LN(10*x)"


@pytest.mark.parametrize("factor", ["pi", "SQRT(7)", "SIN(LN(3)+LN(5))"])
def test_constant_coefficients_require_no_worksheet_variable(factor):
    text = f"({factor}+1)*(LN(2)+LN(3))-({factor})*LN(6)+LN(5)"
    assert simp(text) == "LN(30)"


@pytest.mark.parametrize("factor", ["LN(x)", "LN(2)", "LN(2*x)", "LN(6)"])
def test_products_participate_in_arithmetic_before_the_linear_join(factor):
    text = f"({factor}+1)*(LN(2)+LN(3))-({factor})*LN(6)+LN(5)"
    assert simp(text) == "LN(30)"
    assert simp(f"({factor})*LN(6)") == simp(f"({factor})*(LN(2)+LN(3))")


def test_expansion_in_auxiliary_coordinates_must_pay_for_itself():
    text = "LN(6)^15 + LN(3)"
    assert simp(text) == text
    assert simp("LN(6)^2-LN(2)^2-2*LN(2)*LN(3)-LN(3)^2") == "0"


@pytest.mark.parametrize("u", ["x", "x*y", "SIN(x)"])
def test_a_positive_quotient_contributes_the_exponent_before_collection(u):
    expression = f"LN(1-1/(1+#e^({u})))+LN(1+#e^({u}))"
    assert simp(expression) == u


@pytest.mark.parametrize("direction", list(Direction))
def test_wave_coefficients_join_after_the_change_of_basis(direction):
    context = Context(trigonometry=direction)
    assert simp("LN(2)*SIN(t)^2+LN(2)*COS(t)^2+LN(3)", context) == "LN(6)"
    text = "LN(2)*(COS(x)+#i*SIN(x))^2+LN(3)*COS(2*x)"
    answer = (
        "LN(6)*(2*COS(x)^2 - 1) + 2*#i*LN(2)*SIN(x)*COS(x)"
        if direction is Direction.EXPAND
        else "LN(6)*COS(2*x) + #i*LN(2)*SIN(2*x)"
    )
    assert simp(text, context) == answer
    assert simp(answer, context) == answer


@pytest.mark.parametrize(("text", "answer"), [
    ("LN(((1-COS(2*x))/2)^2)", "4*LN(ABS(SIN(x)))"),
    ("LN((x/2+3/2)^2)", "2*LN(ABS(x + 3)/2)"),
    ("LN(SQRT(x/2+3/2))", "LN((x + 3)/2)/2"),
])
def test_a_power_exposes_the_content_of_its_base(text, answer):
    assert simp(text) == answer
    assert simp(answer) == answer


def test_a_collected_harmonic_has_its_own_logarithmic_content():
    context = Context(trigonometry=Direction.COLLECT)
    answer = "LN(-(4*COS(2*x) - COS(4*x) - 3)/8)"
    assert simp("LN(SIN(x)^4)", context) == answer
    assert simp(answer, context) == answer


@pytest.mark.parametrize("direction", list(Direction))
def test_a_real_odd_root_and_a_fraction_of_a_log_have_different_phases(direction):
    context = Context(branch=Branch.REAL, logarithm=direction)
    for k, expected in ((1, "2*#i*pi/3"), (2, "-2*#i*pi/3")):
        text = f"LN(x^({k}/3))-{k}*LN(x)/3"
        answer = simp(text, context)
        assert simp(answer, context) == answer
        assert simp(f"SUBST({answer}, x, -1)", context) == expected
        assert simp(f"SUBST({text}, x, -1)", context) == expected


@pytest.mark.parametrize(("text", "answer"), [
    ("(1-n)*LN(x)", "(1 - n)*LN(x)"),
    ("(1-a)*LN(2*x)+(a-1)*LN(y)", "-(1 - a)*(LN(y) - LN(2*x))"),
    ("(b-a)*LN(x)", "(b - a)*LN(x)"),
    ("(1-n)*LN(2*x)+(n-1)*LN(x)", "LN(2)*(1 - n)"),
    ("(1-n)*LN(x)+(n-1)*LN(y)", "(1 - n)*LN(x) + (n - 1)*LN(y)"),
])
def test_row_orientation_preserves_the_coefficient_at_its_destination(text, answer):
    assert simp(text) == answer
    assert simp(answer) == answer


def test_a_denominator_belongs_to_the_same_logarithmic_region():
    value = (sp.log(30) - sp.log(2)) / sp.log(15)
    assert _view(Context()).lower(value) == 1
    assert simp("(LN(30)-LN(2))/LN(15)") == "1"


@pytest.mark.parametrize("scale", ["1", "35", "3/5"])
@pytest.mark.parametrize(("row", "count"), [
    ("LN(SQRT(10)+SQRT(6))-LN(2)", 2),
    ("LN(2*SQRT(3)+3)-LN(3)/2", 1),
])
def test_the_common_rational_scale_cannot_decide_a_constant_join(row, scale, count):
    answer = simp(f"({scale})*({row})")
    assert answer.count("LN(") == count
    assert simp(answer) == answer


@pytest.mark.parametrize("direction", list(Direction))
def test_nonnegative_factors_do_not_change_assumptions_in_other_positions(direction):
    context = declared("x :epsilon Real [0, inf)", "y :epsilon Real [0, inf)", logarithm=direction)
    assert simp("LN((x+y)*z)-LN(z)", context) == "LN(x + y)"
    assert simp("LN(x^2-x)-LN(x)", context) == "LN(x - 1)"
    # The base could be zero and the exponent could vanish. Promoting x
    # to a positive symbol would incorrectly permit the second spelling.
    assert simp("LN(x^z)", context) == "LN(x^z)"
    assert simp("LN(0^0)") == "0"
    assert simp("0*LN(0)") == "?"


def test_decomposition_for_cancellation_preserves_a_reassembled_polynomial():
    # The quadratic is (x - a/2)^2 + 3*a^2/4. It is positive wherever
    # either logarithm exists. Losing the other column changes the argument.
    assert simp("LN(x^3+a^3)") == "LN(x^3 + a^3)"
    assert simp("LN(x^3+a^3) - LN(x^2-a*x+a^2)") == "LN(x + a)"
    assert simp("LN(x^3+a^3) - LN(x+a)") == "LN(x^2 - a*x + a^2)"
    assert simp("LN(x^4-a^4)") == "LN(x^4 - a^4)"


@pytest.mark.parametrize("direction", list(Direction))
def test_valuation_roundtrip_recovers_every_column_without_factoring_residuals(direction):
    # The first two primes lie inside the division table. The other
    # two have no recoverable factorization if multiplied together.
    context = Context(logarithm=direction)
    initial = sp.Add(*(sp.log(n) for n in (257, 263, 1031, 1033)))
    view = _view(context)
    value = view.lower(initial)
    assert len(value.free_symbols) == 4
    written = view.write(value)
    assert written == sp.log(67591) + sp.log(1031) + sp.log(1033)
    # No name or choice of spelling can survive this step.
    fresh = _view(context)
    reread = fresh.lower(written)
    assert {v.kernel for v in reread.free_symbols} == {v.kernel for v in value.free_symbols}
    assert fresh.write(reread) == written


@pytest.mark.parametrize("direction", list(Direction))
def test_opaque_rational_powers_remain_independent_at_every_weight(direction):
    context = Context(logarithm=direction)
    for k in (sp.Rational(3, 5), sp.Integer(11), sp.Integer(10**7)):
        value = k * (sp.log(1031) - sp.log(1033))
        view = _view(context)
        assert view.write(view.lower(value)) == value


@pytest.mark.parametrize("direction", list(Direction))
def test_exponents_supply_their_whole_coefficient_before_collection(direction):
    context = Context(logarithm=direction)
    assert simp("LN(3^(LN(2)+LN(5)))-LN(3)*LN(10)", context) == "0"
    assert simp("LN(2^x)-x*LN(2)", context) == "0"
    assert simp("LN(2^(2-x))+x*LN(2)", context) == (
        "LN(4)" if direction is Direction.COLLECT else "2*LN(2)"
    )


@pytest.mark.parametrize("direction", [Direction.AUTO, Direction.COLLECT])
@pytest.mark.parametrize(("text", "answer"), [
    ("LN(1+SQRT(3))-LN(3+SQRT(3))", "-LN(3)/2"),
    ("LN(2*SQRT(3)+3)-LN(3)/2", "LN(4*SQRT(3) + 7)/2"),
    ("LN((3-SQRT(5))/2)", "LN(2) - LN(SQRT(5) + 3)"),
])
def test_numeric_join_is_a_primitive_sum_or_rational_valuations(direction, text, answer):
    context = Context(logarithm=direction)
    assert simp(text, context) == answer
    assert simp(answer, context) == answer


@pytest.mark.parametrize("direction", list(Direction))
def test_integer_scale_of_a_nonnegative_sum_stays_factored(direction):
    context = Context(logarithm=direction)
    separate = "LN(x^2 + 1)/2 + LN(3)"
    combined = "LN(9*(x^2 + 1))/2"
    expected = separate if direction is Direction.EXPAND else combined
    for text in (separate, combined, "LN(9*x^2 + 9)/2"):
        assert simp(text, context) == expected


def test_the_scale_of_a_sum_is_independent_of_its_sign():
    positive = declared("x :epsilon Real (0, inf)")
    for context in (Context(), positive, declared("x :epsilon Complex")):
        assert simp("LN(2*x+2)", context) == "LN(2*(x + 1))"
        assert simp("LN(x^2+1)/2-LN(3)", context) == "LN((x^2 + 1)/9)/2"


def test_a_scale_inside_a_magnitude_joins_like_one_outside():
    for text in ("LN(ABS(x/2+1/2))", "LN(ABS(x+1))-LN(2)", "LN(ABS(x + 1)/2)"):
        assert simp(text) == "LN(ABS(x + 1)/2)"


def test_a_reassembled_polynomial_does_not_depend_on_the_input_spelling():
    context = Context(logarithm=Direction.COLLECT)
    answer = "2*LN(SQRT(2)*(x^3 + 1))"
    for text in ("LN(2)+2*LN(1+x^3)", "LN(2)+2*LN(x+1)+2*LN(x^2-x+1)", answer):
        assert simp(text, context) == answer


def test_unit_conjugates_get_their_sign_before_coefficient_collection():
    text = "(x+1)*(-LN(SQRT(2)-1)-LN(7-4*SQRT(3)))-x*LN(3)"
    answer = simp(text)
    assert answer == simp("(x+1)*(LN(SQRT(2)+1)+LN(7+4*SQRT(3)))-x*LN(3)")
    assert simp(answer) == answer


@pytest.mark.parametrize("direction", list(Direction))
def test_positive_norm_is_a_coordinate_relation_before_arithmetic(direction):
    view = _view(Context(logarithm=direction))
    x = sp.Symbol("x", real=True)
    for a, b in ((sp.Integer(3), sp.sqrt(5)), (sp.sqrt(x**2 + 2), sp.S.One)):
        # p and q are positive, with p*q = a²-b². The same relation
        # must hold in the named generators even in separate requests.
        left = view.lower(sp.log(a - b))
        right = view.lower(sp.log(a + b))
        assert left + right == view.lower(sp.log(a**2 - b**2))


@pytest.mark.parametrize("direction", list(Direction))
def test_conjugate_logs_share_their_norm_in_nonlinear_coefficients(direction):
    context = Context(logarithm=direction)
    initial = "LN(2)^2-LN(2)*(LN(3-SQRT(5))+LN(3+SQRT(5))+1)"
    answer = "-LN(2)^2 - LN(2)"
    assert simp(initial, context) == answer
    assert simp(answer, context) == answer
    # The normalized bases multiply to one. In particular P²/Q-P
    # reduces to 2Q even if arithmetic has to expose the denominator.
    p, q = "LN((3-SQRT(5))/2)", "LN((3+SQRT(5))/2)"
    initial = f"{p}^2/((1+t)*{q}-t*{q})-((1+t)*{p}-t*{p})"
    answer = simp(f"2*{q}", context)
    assert simp(initial, context) == answer
    assert simp(answer, context) == answer


@pytest.mark.parametrize("direction", list(Direction))
def test_opaque_ratios_keep_their_own_denominators(direction):
    # A close ratio must reach numeric evaluation as a whole. Separate
    # large logarithms can cancel all its significant digits.
    context = Context(logarithm=direction)
    ratios = [sp.Rational(10**n + 1, 10**n) for n in (25, 26, 1000)]
    initial = sp.Add(*(sp.log(r) for r in ratios))
    view = _view(context)
    lowered = view.lower(initial)
    assert {v.kernel for v in lowered.free_symbols} == set(initial.args)
    assert view.write(lowered) == initial
    for phase in ("-1", "#i"):
        result = simp(f"LN(({phase})*(1+10^(-25)))", context)
        assert f"LN({10**25 + 1}/{10**25})" in result
        assert simp(result, context) == result


@pytest.mark.parametrize("direction", list(Direction))
def test_higher_roots_of_numbers_can_cancel_even_in_expand(direction):
    # (r-1)(r²+r+1) = r³-1, which has no radical left.
    context = Context(logarithm=direction)
    text = "LN(2^(1/3)-1)+LN(2^(2/3)+2^(1/3)+1)"
    assert simp(text, context) == "0"


@pytest.mark.parametrize("direction", list(Direction))
def test_opaque_ratios_share_a_column_with_their_reciprocals(direction):
    context = Context(logarithm=direction)
    direct, inverse = "LN(127549/375393)", "LN(375393/127549)"
    assert simp(f"-{direct}/2", context) == f"{inverse}/2"
    assert simp(f"{inverse}/2", context) == f"{inverse}/2"
    assert simp(f"(x+1)*{direct}+x*{inverse}", context) == direct


@pytest.mark.parametrize("direction", list(Direction))
def test_positive_polynomials_share_a_factor_basis_before_multiplicities_are_known(direction):
    context = Context(logarithm=direction)
    x = sp.Symbol("x", real=True)
    a = x**4 + x**2 + 1
    b = x**4 - x**2 + 1
    # The quartic occurs both on its own and through its two factors.
    # Require cancellation in the columns, before any choice of spelling.
    view = _view(context)
    difference = sp.log((a*b).expand()) - sp.log(b) - sp.log(x**2-x+1) - sp.log(x**2+x+1)
    assert view.lower(difference) == 0
    source = "LN(x^12-1) + LN(x^8+x^4+1) - LN(x^6+1)"
    expanded = "LN(x^14+x^10-x^8+x^6-x^4-1)"
    result = simp(source, context)
    assert result == simp(expanded, context)
    assert simp(result, context) == result
    if direction is not Direction.EXPAND:
        assert result == "LN((x + 1)*(x - 1)*(x^2 + x + 1)^2*(x^2 - x + 1)^2*(x^4 - x^2 + 1))"
        assert simp("LN(x^6+1)", context) == "LN(x^6 + 1)"
    # The two factors of unknown sign cannot be separate log columns.
    assert simp("LN(x^2-1)-LN(x-1)-LN(x+1)", context) != "0"
