"""The quadratic calculation and its boundaries in the simplifier."""

import sympy as sp
from simplifying import simp

from rederive.engine import trigonometry
from rederive.engine.conjugates import conjugates
from rederive.engine.context import Context
from rederive.engine.generators import Quadratic, powers_of, square_of, squares_reduced
from rederive.engine.normal import _Writer, normal_form_in


def test_quadratic_coordinates_agree_with_polynomial_arithmetic():
    a, b, x, t = sp.symbols("a b x t", real=True)
    value = Quadratic(a, b)
    for square in (sp.S.NegativeOne, sp.S.One, x, 1 - x**2, x**2):
        assert value.times(value.conjugate(), square) == (value.norm(square), 0)
        for n in range(6):
            power = value.raised(n, square, 100)
            expected = sp.rem((a + b*t)**n, t**2 - square, t)
            assert power.at(t).expand() == expected.expand()
            assert Quadratic.reduced(powers_of(expected.expand(), {t: 1}), square, 100) == (
                power.constant.expand(), power.linear.expand()
            )


def test_a_square_relation_gives_no_inverse():
    x = sp.Symbol("x", real=True)
    assert square_of(sp.Abs(x)) == x**2
    assert square_of(sp.Abs(sp.Symbol("z"))) is None
    assert Quadratic(x, sp.S.One).norm(x**2) == 0
    assert simp("1/(SQRT(x) + #i)") == "1/(SQRT(x) + #i)"
    assert simp("1/(SQRT(q^2 + 4) - q)") == "SQRT(q^2 + 4)/4 + q/4"


def test_root_coefficients_do_not_divide_by_a_vanishing_root():
    x, y = sp.symbols("x y", real=True)
    total = x**sp.Rational(3, 2) + y*sp.sqrt(x) + 1
    ((other, norm),) = conjugates(total)
    assert (total*other - norm).expand() == 0
    assert other.subs(x, 0) * total.subs(x, 0) == norm.subs(x, 0)


def test_quadratic_budget_counts_the_terms_of_the_square():
    x, t = sp.symbols("x t")
    rules = [(t, 1 - x**2)]
    for n in (3, 4):
        answer = squares_reduced(t**(2*n), rules, limit=5)
        assert answer == ((1 - x**2)**n).expand()
        assert squares_reduced(answer, rules, limit=5) == answer
    assert squares_reduced(t**10, rules, limit=5) is None
    assert Quadratic(x, sp.S.One).raised(5, sp.S.NegativeOne, 5) is None


def test_trig_arithmetic_only_sees_names(monkeypatch):
    x, y = sp.symbols("x y", real=True)
    u = (x + 1)*(y + 1)
    coefficient = sp.log(u) + sp.sqrt(u) + 2**u + sp.pi
    reduce = trigonometry.squares_reduced
    seen = []

    def checked(polynomial, rules, limit):
        symbols = list(polynomial.free_symbols) or [sp.Dummy()]
        assert x not in symbols and y not in symbols
        sp.Poly(polynomial, *symbols, domain=sp.QQ)
        seen.append(polynomial)
        return reduce(polynomial, rules, limit)

    monkeypatch.setattr(trigonometry, "squares_reduced", checked)
    value = coefficient*(sp.sin(u)**2 + sp.cos(u)**2)
    assert trigonometry.pythagorean(value) == coefficient
    assert seen


def test_rectangular_arithmetic_stops_at_calls():
    x = sp.Symbol("x", real=True)
    inner = (x + sp.I)**2
    call = sp.sin(inner)
    assert normal_form_in(call, Context(), finish=lambda arg: arg) == call
    assert normal_form_in(inner, Context()) == x**2 - 1 + 2*sp.I*x


def test_the_same_norm_stands_under_both_rectangular_coefficients():
    cases = [
        ("a + 1/(1/2 - #i*LN(2))", "a + 2/(4*LN(2)^2 + 1) + 4*#i*LN(2)/(4*LN(2)^2 + 1)"),
        ("1/(x/3 + #i*y/6)", "12*x/(4*x^2 + y^2) - 6*#i*y/(4*x^2 + y^2)"),
        (
            "a - 2/ASIN(3)",
            "a - 4*pi/(4*LN(2*SQRT(2) + 3)^2 + pi^2)"
            " - 8*#i*LN(2*SQRT(2) + 3)/(4*LN(2*SQRT(2) + 3)^2 + pi^2)",
        ),
    ]
    for text, expected in cases:
        assert simp(text) == expected
        assert simp(expected) == expected


def test_the_imaginary_coefficient_keeps_its_orientation():
    answer = "x + #i*(z - y)"
    assert simp("x - #i*(y - z)") == answer
    assert simp(answer) == answer
    series = "-x^6/720 + x^4/24 - x^2/2 + 1 + #i*(x^5 - 20*x^3 + 120*x)/120"
    assert simp("TAYLOR(#e^(#i*x), x, 6)") == series
    assert simp(series) == series


def test_a_denominator_collects_powers_of_an_exposed_root():
    text = "1/(a^2*SQRT(a^2 - b^2) - b^2*SQRT(a^2 - b^2))"
    answer = "1/(a^2 - b^2)^(3/2)"
    assert simp(text) == answer
    assert simp(answer) == answer


def test_shared_denominators_retain_proven_powers_and_decline_a_large_division():
    cases = [
        (
            "x/(a^4+2*a^2*b^2+b^4)+y/(a^4+2*a^2*b^2+b^4)+z/(a^2+b^2)",
            "(x + y + z*(a^2 + b^2))/(a^2 + b^2)^2",
        ),
        ("x/(a+1)^20+y/(a+1)^20+z/(a+1)", "(x + y + z*(a + 1)^19)/(a + 1)^20"),
        (
            "x/(a^2048-1)+y/(a^2048-1)+z/(a-1)",
            "(x + y)/(a^2048 - 1) + z/(a - 1)",
        ),
        ("x/2 + LN(2/(x+1))/a", "LN(2/(x + 1))/a + x/2"),
    ]
    for text, answer in cases:
        assert simp(text) == answer
        assert simp(answer) == answer


def test_a_declined_cofactor_does_not_disable_rectangular_arithmetic():
    x, y, z, w, a, b, c, d = sp.symbols("x y z w a b c d", real=True)
    f = 1/(x + y + z + w)**7 + sp.I/(a + b + c + d)**7
    product = f * (1 + sp.I)
    writer = _Writer(Context().order)
    assert writer.separated(product) is None
    assert writer.rectangular(product + sp.I*x*(1 + sp.I*y)) == product - x*y + sp.I*x
