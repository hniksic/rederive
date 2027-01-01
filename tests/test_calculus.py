"""Simplification of calculus heads other than integrals.

Covers derivatives, Taylor polynomials, sums and products, and limits. Cases are written
inline as input and expected output, as in `test_simplify.py`, so a failure shows the
mathematics. Integrals are tested in `test_integrate.py`.
"""

from __future__ import annotations

import pytest
import sympy as sp
from simplifying import COMPLEX_X, declared, declaring, parse, simp

from rederive.engine.computing import Context, Definition, simplify
from rederive.model.expr import Kind


# -- the calculus heads -------------------------------------------------------

CALCULUS = [
    ("DIF(SIN(a*x^2), x)", "2*a*x*COS(a*x^2)"),
    ("DIF(x^2, x, 2)", "2"),
    # A high derivative of a product of polynomials is taken of the expanded product.
    ("DIF((x + 1)^3*(x - 2)^2, x, 2)", "20*x^3 - 12*x^2 - 30*x + 2"),
    ("SUBST(DIF(PRODUCT(1 + x^i, i, 1, 10), x, 10), x, 0)", "36288000"),
    ("SUBST(DIF(PRODUCT(1 + x^i, i, 1, 10), x, 10), x, 1)", "1795652415251251200"),
    # Powers of reciprocal constants cancel under a limit; command answers in it are
    # their values.
    (
        "LIM((SQRT(2) - 1)^(4*n + 4)*(SQRT(2) + 1)^(4*n)*n/(n + 1), n, inf)",
        "17 - 12*SQRT(2)",
    ),
    (
        "LIM(EXPAND((SQRT(2) + 1)^(4*n)*(3 + (SQRT(2) - 1)^(4*n)))/"
        "EXPAND((SQRT(2) + 1)^(4*n)*(1 + (SQRT(2) - 1)^(4*n))), n, inf)",
        "3",
    ),
    # A geometric term with ratio below 1 in absolute value vanishes, whatever its
    # coefficient; one whose ratio is not proved to be stays.
    ("LIM(b*(-3/4)^n, n, inf)", "0"),
    ("LIM(a + b*(-3/4)^n + c*2^(-n), n, inf)", "a"),
    ("LIM(b*r^n, n, inf)", "LIM(b*r^n, n, inf)"),
    # An error function tends to 1 along any ray within pi/4 of the positive axis.
    ("LIM(ERF((1 + #i)*z), z, inf)", "1"),
    ("LIM(3*ERF((1 + #i)*z) + ERF((2 - #i)*z), z, inf)", "4"),
    ("LIM(ERF((1 + #i)*z), z, -inf)", "-1"),
    ("LIM(ERF((1 + 2*#i)*z), z, inf)", "LIM(ERF((1 + 2*#i)*z), z, inf)"),
    ("INT(x*SIN(x), x)", "SIN(x) - x*COS(x)"),
    ("INT(1/x, x, 1, 2)", "LN(2)"),
    ("INT(1/x^2, x, 1, inf)", "1"),
    # Sympy leaves the divergent case unevaluated; Derive takes the antiderivative to
    # its limit and prints the infinity it diverges to.
    ("INT(x^n, x, 1, inf)", "IF(n < -1, -1/(n + 1), inf)"),
    ("INT(1/x^n, x, 1, inf)", "IF(n > 1, 1/(n - 1), inf)"),
    # The halves either side of 1 cancel, which `x -> 1/x` shows.
    ("INT(LN(x)/(1 + x^2), x, 0, inf)", "0"),
    # The imaginary error function writes this without an imaginary unit.
    ("INT(#e^(x^2), x, 0, 1)", "SQRT(pi)*ERFI(1)/2"),
    # Sympy gives a spurious imaginary part for these real integrals. The
    # last has a real answer by integrating first over x, then the exponent.
    ("INT(LN(x)/(x + 1), x, 0, 1)", "INT(LN(x)/(x + 1), x, 0, 1)"),
    ("INT((x^t - 1)/LN(x), x, 0, 1)", "IF(t > -1, LN(t + 1), -inf)"),
    ("INT((x^(-1) - 1)/LN(x), x, 0, 1)", "-inf"),
    # Sympy gives `-EI(EXP_POLAR(#i*pi))`, i.e. `-EI(-1) - pi*#i`. Our own
    # antiderivative `EI(-x)` is continuous on the interval, so it gives the integral.
    ("INT(#e^(-x)/x, x, 1, inf)", "-EI(-1)"),
    # LN is not real left of zero, so the imaginary part is genuine.
    ("INT(LN(x), x, -1, 1)", "-2 + #i*pi"),
    # Sympy has no antiderivative here. Ours is continuous for every `q` (the argument
    # of its logarithm times its conjugate is -1, so never zero), so it gives the
    # integral. Its logarithms are of conjugates whose product is 1, so the difference
    # of the two is twice one.
    (
        "INT(SIN(x)/SQRT(1 + q^2*COS(x)^2), x, 0, pi)",
        "2*LN(SQRT(q^2 + 1) + q)/q",
    ),
    # For `q` > 1 the root in the antiderivative is imaginary on part of the interval
    # and its arctangent isn't proved continuous, so the integral stays.
    (
        "INT(COS(x)/SQRT(1 - q^2*SIN(x)^2), x, -1, 2)",
        "INT(COS(x)/SQRT(1 - q^2*SIN(x)^2), x, -1, 2)",
    ),
    # The integrand changes sign when reflected about the interval's midpoint. This is
    # proved by its sum with the reflection having zero derivative, being continuous,
    # and being zero at the midpoint.
    ("INT(LN(SIN(x)) - LN(COS(x)), x, 0, pi/2)", "0"),
    ("SUM(1/k^2, k, 1, 5)", "5269/3600"),
    ("SUM(k^2, k, 1, m)", "m*(m + 1)*(2*m + 1)/6"),
    ("PRODUCT(n^2, n, 1, m)", "m!^2"),
    # A vector as the third argument lists the index values instead of a range.
    ("SUM(k^2, k, [2, 3, 5, 7, 11])", "208"),
    ("PRODUCT(k^2, k, [2, 3, 5, 7, 11])", "5336100"),
    # A non-vector third argument is the upper end of a range from 1. VECTOR.MTH's
    # EXACT_EIGENVECTOR sums over `n_` up to `DIMENSION(a)` this way.
    ("SUM(k, k, 3)", "6"),
    ("SUM(k, k, 3.5)", "6"),
    ("PRODUCT(k, k, 4)", "24"),
    ("SUM([a, b, c] SUB k, k, DIMENSION([a, b, c]))", "a + b + c"),
    ("SUM(k^2, k, m)", "m*(m + 1)*(2*m + 1)/6"),
    ("PRODUCT(n^2, n, m)", "m!^2"),
    # A vector as one end of a range gives one answer per element, as a vector of
    # points does for LIM. Vectors at both ends aren't paired up.
    ("INT(x^2, x, 0, [1, 2])", "[1/3, 8/3]"),
    ("INT(x, x, [0, 1], 3)", "[9/2, 4]"),
    ("SUM(k, k, [1, 2], 3)", "[6, 5]"),
    ("PRODUCT(k, k, 1, [2, 3])", "[2, 6]"),
    ("SUM(k, k, [1, 2], [3, 4])", "SUM(k, k, [1, 2], [3, 4])"),
    # A vector is not a valid variable.
    ("INT(x, [x, y])", "INT(x, [x, y])"),
    ("DIF(x, [x, y])", "DIF(x, [x, y])"),
    ("SUM(k, [k, j], 1, 2)", "SUM(k, [k, j], 1, 2)"),
    # Vectors and matrices are handled element by element, and keep their shape even
    # when all elements are zero.
    ("DIF([1, 1], x)", "[0, 0]"),
    ("INT([0, 0], x)", "[0, 0]"),
    ("INT([[0, 0], [0, 0]], x, 0, 1)", "[[0, 0], [0, 0]]"),
    ("INT([x, x^2], x)", "[x^2/2, x^3/3]"),
    # So is an indefinite sum, as ODE2.MTH's LIN2_CCF takes one; the antidifference
    # of zero is zero.
    ("SUM([1, 2], x)", "[x, 2*x]"),
    ("SUM(0, x)", "0"),
    ("DIF([x^2, x], x, 2)", "[2, 0]"),
    # A definite integral of an equation integrates both sides. Indefinite integrals
    # stay, since each side's antiderivative has its own arbitrary constant.
    ("INT(y = x, x, 0, 1)", "y = 1/2"),
    ("INT(y = x, x)", "INT(y = x, x)"),
    ("DIF(y = x, x, -1)", "DIF(y = x, x, -1)"),
    # A derivative of an equation differentiates both sides.
    ("DIF(y = x^2, x)", "0 = 2*x"),
    ("LIM(SIN(x)/x, x, 0)", "1"),
    # An omitted point is zero, for every variable of a vector.
    ("LIM(SIN(x)/x, x)", "1"),
    ("LIM(x + 1, x)", "1"),
    ("LIM(SIN(x)/x + y + 2, [x, y])", "3"),
    ("LIM(SIGN(x), x, 0, 1)", "1"),
    ("LIM(SIGN(x), x, 0, -1)", "-1"),
    # Toward `-inf`, an exponential with base above one vanishes, below one it grows.
    ("LIM(2^x, x, -inf)", "0"),
    ("LIM((1/2)^x, x, -inf)", "inf"),
    ("LIM(x^3, x, -inf)", "-inf"),
    # A vector of variables and points takes the limits one after another, which plain
    # substitution of `x = 0` can't do.
    ("LIM(x^2 + y^2, [x, y], [2, 3])", "13"),
    ("LIM(SIN(x)/x + y, [x, y], [0, 1])", "2"),
    # A matrix limit is taken element by element; SOLVE.MTH relies on this to write an
    # iterate into a whole augmented matrix.
    ("LIM([[SIN(x)/x, x + y], [x^2, 3]], x, 0)", "[[1, y], [0, 3]]"),
    ("LIM([[x*y, x + y], [x^2, y]], [x, y], [1, 2])", "[[2, 3], [1, 2]]"),
    # The order is the maximum degree, so derivatives that vanish at the expansion point
    # drop terms: this one has no even powers.
    ("TAYLOR(c*SIN(x), x, 0, 6)", "c*x^5/120 - c*x^3/6 + c*x"),
    ("TAYLOR(1/(1 - x), x, 0, 3)", "x^3 + x^2 + x + 1"),
]



def test_an_integral_or_limit_at_an_undefined_point_is_undefined():
    # As a sum to `?` is.
    assert simp("INT(x, x, ?, 1)") == "?"
    assert simp("LIM(x, x, ?)") == "?"


@pytest.mark.parametrize(("text", "expected"), CALCULUS, ids=str)
def test_a_calculus_head_is_evaluated(text, expected):
    assert simp(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # A one-element vector is its element; a longer one is no variable.
        ("DIF(x^2*y^3, [x])", "2*x*y^3"),
        ("DIF(x^2*y^3, [x, y])", "DIF(x^2*y^3, [x, y])"),
        ("DIF(x^2, 2)", "DIF(x^2, 2)"),
        ("DIF({x^2, x^3}, x)", "{2*x, 3*x^2}"),
        # A third argument of an antiderivative is its constant, added to each element
        # of a vector or set and to the right side of an equation.
        ("INT(x^2, x, c)", "x^3/3 + c"),
        ("INT(COS(x), x, 5)", "SIN(x) + 5"),
        ("INT(x^2, x, c) - INT(x^2, x, d)", "c - d"),
        ("INT(1/SQRT(1 - x^4), x, c)", "INT(1/SQRT(1 - x^4), x) + c"),
        ("INT([1, x], x, c)", "[x + c, x^2/2 + c]"),
        ("INT({1, x}, x, c)", "{x + c, x^2/2 + c}"),
        ("INT(y = x, x, c)", "x*y = x^2/2 + c"),
        ("INT(x^2)", "INT(x^2)"),
        ("INT(x^2, 2)", "INT(x^2, 2)"),
        ("INT(x^2, x, 0, 1, 2)", "INT(x^2, x, 0, 1, 2)"),
        # Three arguments of a Taylor polynomial are about 0; an equation is expanded
        # side by side, a set element by element.
        ("TAYLOR(1/(1 + 2*x), x, 4)", "16*x^4 - 8*x^3 + 4*x^2 - 2*x + 1"),
        (
            "TAYLOR(COS(x), x, 10)",
            "-x^10/3628800 + x^8/40320 - x^6/720 + x^4/24 - x^2/2 + 1",
        ),
        ("TAYLOR(SIN(x) = COS(x), x, 0, 3)", "x^3 - 6*x = 3*x^2 - 6"),
        ("TAYLOR({SIN(x), COS(x)}, x, 0, 3)", "{1 - x^2/2, x - x^3/6}"),
        ("TAYLOR(SIN(x), x)", "TAYLOR(SIN(x), x)"),
        ("TAYLOR(x < 1, x, 0, 3)", "TAYLOR(x < 1, x, 0, 3)"),
    ],
)
def test_the_calculus_heads_take_their_argument_forms(text, expected):
    assert simp(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("SUBST_DIFF(-SQRT(1 - a*x)/a, x, 0, 1)", "1/(SQRT(1 - a) + 1)"),
        ("SUBST_DIFF(x^2, x, 1, 3)", "8"),
        ("SUBST_DIFF(x^2, x, a, b)", "b^2 - a^2"),
        ("SUBST_DIFF([x, x^2], x, 0, 2)", "[2, 4]"),
        ("SUBST_DIFF(0, i, 0, n + 1)", "0"),
        # An infinite end, or one where substituting is undefined, is a limit from the
        # side of the other end; with the side unknown, the call stands.
        ("SUBST_DIFF(-1/x, x, 1, inf)", "1"),
        ("SUBST_DIFF(SIN(x)/x, x, 0, pi)", "-1"),
        ("SUBST_DIFF(1/x, x, 0, b)", "SUBST_DIFF(1/x, x, 0, b)"),
        ("SUBST_DIFF(x^2, 2, 0, 1)", "SUBST_DIFF(x^2, 2, 0, 1)"),
        ("SUBST_DIFF(INT(#e^(-ABS(x - 1) - x), x), x, 0, 2)", "(3*#e^2 - 1)*#e^(-3)/2"),
    ],
)
def test_a_difference_of_values_at_two_ends_is_taken_as_a_definite_integral_is(
    text, expected
):
    assert simp(text) == expected


def test_the_derivative_of_a_rounded_value_is_the_derivative_rounded():
    # In a definition's body, APPROX of an expression in a parameter stays a call.
    assert simp("F(a) := DIF(APPROX(SIN(a*x)), x)") == "F(a) := a*APPROX(COS(a*x))"
    assert simp("DIF(APPROX(x^2/3), x)") == "2*x/3"


def test_subst_diff_of_a_declared_function_is_the_difference_of_its_calls():
    context = Context(functions={"F": Definition(("x",), None)})
    assert simp("SUBST_DIFF(F(x), x, a, b)", context) == "F(b) - F(a)"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # The index runs over the elements of a set, and a set adds up as a vector does.
        ("SUM(k^2, k, {2, 3, 5})", "38"),
        ("SUM(x^k, k, {1, 2, 3})", "x^3 + x^2 + x"),
        ("PRODUCT(x - k, k, {1, 2})", "(x - 1)*(x - 2)"),
        ("SUM({1, 2, 3})", "6"),
        ("PRODUCT({2, 3})", "6"),
        ("SUM([])", "0"),
        ("PRODUCT([])", "1"),
        # A fifth argument is a step, the index range of VECTOR. A range running the
        # wrong way counts back from the lower end by the step, as the four-argument
        # form does by 1, and gives the negated sum or the reciprocal product of those
        # terms; a range ending within one step of its start is empty.
        ("SUM(k, k, 1, 10, 2)", "25"),
        ("SUM(k, k, 10, 1, -3)", "22"),
        ("PRODUCT(k, k, 1, 10, 3)", "280"),
        ("SUM(k, k, 5, 3, 1)", "-4"),
        ("PRODUCT(k, k, 5, 3, 1)", "1/4"),
        ("SUM(k, k, 5, 3)", "-4"),
        ("PRODUCT(k, k, 5, 3)", "1/4"),
        ("SUM(k, k, 7, 3, 2)", "-5"),
        ("SUM(k, k, 3, 5, -1)", "-4"),
        ("PRODUCT(k, k, 7, 3, 2)", "1/5"),
        ("SUM(k^2, k, 9, 3, 3)", "-36"),
        ("SUM(k, k, 5, 3, -1)", "12"),
        ("SUM(k, k, 5, 3, 2)", "0"),
        ("PRODUCT(k, k, 5, 3, 2)", "1"),
        ("PRODUCT(k*x, k, 7, 1, 2)", "1/(15*x^2)"),
        ("SUM(k, k, 7, 3, 2/3)", "-25"),
        ("SUM(k, k, 5, 2, 2)", "-3"),
        ("SUM(k, k, 1, 2, 1/2)", "9/2"),
        ("SUM(x^i, i, 0, 6, 2)", "x^6 + x^4 + x^2 + 1"),
        # A step of 0 never passes the upper end; Derive 6.10 gives 0 (see `_stepped`).
        ("SUM(k, k, 1, 3, 0)", "SUM(k, k, 1, 3, 0)"),
        ("SUM(k, k, 1, 3, s)", "SUM(k, k, 1, 3, s)"),
        # With a symbolic end, a step of 1 is the four-argument form, and another step
        # counts the terms.
        ("SUM(k^2, k, 1, n, 1)", "n*(n + 1)*(2*n + 1)/6"),
        ("SUM(k, k, 0, n, 2)", "FLOOR(n/2)^2 + FLOOR(n/2)"),
        # Every term is computed, however many.
        ("GCD(10^100 + 9, PRODUCT(n^IF(PRIME?(n)), n, 2, 1000, 1))", "1"),
    ],
)
def test_a_sum_runs_over_a_set_or_in_steps(text, expected):
    assert simp(text) == expected


def test_a_product_with_a_step_of_one_computes_each_term():
    context = Context(
        functions={"prim": Definition(("n",), parse("IF(NEXT_PRIME(n - 1) = n, n, 1)"))}
    )
    state = declaring("prim")
    assert simp("PRODUCT(prim(k), k, 2, 100, 1)", context, state) == (
        "2305567963945518424753102147331756070"
    )


@pytest.mark.parametrize(
    ("text", "context", "expected"),
    [
        # The series is `EI(x) - LN(x) - euler_gamma` for positive `x` only; for
        # negative `x` its logarithm is of `-x`, and at 0, or for a complex `x`, it
        # stands.
        ("SUM(x^k/(k*k!), k, 1, inf)", None, "SUM(x^k/(k*k!), k, 1, inf)"),
        ("SUM((-1)^k/(k*k!), k, 1, inf)", None, "EI(-1) - euler_gamma"),
        (
            "SUM(x^k/(k*k!), k, 1, inf)",
            "x :epsilon Real (0, inf)",
            "-LN(x) + EI(x) - euler_gamma",
        ),
        (
            "SUM(x^k/(k*k!), k, 1, inf)",
            "x :epsilon Real (-inf, 0)",
            "-LN(-x) + EI(x) - euler_gamma",
        ),
        ("EI(x, inf)", None, "LN(x) + SUM(x^n/(n*n!), n, 1, inf) + euler_gamma"),
        ("EI(x, inf)", "x :epsilon Real (-inf, 0)", "EI(x) + #i*pi"),
    ],
)
def test_the_exponential_integrals_series_is_summed_for_every_value(
    text, context, expected
):
    assert simp(text, declared(context) if context else None) == expected


def test_a_declared_exponent_decides_where_hurwitzs_zeta_is_the_sum():
    context = declared("z :epsilon Real (1, inf)")
    assert simp("SUM(1/(q + k)^z, k, 0, inf)", context) == "ZETA(z, q)"
    # With the index's coefficient negative, the terms before `k = q` are on another
    # branch of the power.
    assert simp("SUM(1/(q - k)^z, k, 0, inf)", context) == (
        "SUM((q - k)^(-z), k, 0, inf)"
    )


def test_a_positive_coefficient_of_the_index_comes_out_of_hurwitzs_zeta():
    context = declared("a :epsilon Real (0, inf)")
    assert simp("SUM(1/(a*k + 1)^(3/2), k, 0, inf)", context) == "ZETA(3/2, 1/a)/a^(3/2)"


def test_a_binomial_with_a_top_one_below_the_bottom_is_not_zero():
    """`COMB(n - 1, n)` is 0 for most `n` but 1 at `n = 0`, so it stays."""
    assert simp("COMB(n - 1, n)") == "COMB(n - 1, n)"


def test_a_power_of_a_wave_touching_zero_has_no_limit():
    """The power is 0 at each zero of the wave, and close to 1 elsewhere."""
    assert simp("LIM((SIN(x)^2)^(1/x), x, inf)") == "INTERVAL(0, 1)"
    assert simp("LIM(ABS(COS(2*x))^(1/x), x, inf)") == "INTERVAL(0, 1)"


def test_a_function_without_a_body_is_differentiated_symbolically():
    # `F(x) :=` gives `F` no body, so the chain rule stops at `F'`, and its gradient is
    # written as unevaluated derivatives.
    state = declaring("F")
    assert simp("DIF(F(x)^3, x)", state=state) == "3*F(x)^2*F'(x)"
    assert simp("GRAD(F(x, y, z))", state=state) == (
        "[DIF(F(x, y, z), x), DIF(F(x, y, z), y), DIF(F(x, y, z), z)]"
    )


SUMMATION_FORMULAS = [
    ("SUM(k, k, 0, n)", "n*(n + 1)/2"),
    ("SUM(k^2, k, 1, n)", "n*(n + 1)*(2*n + 1)/6"),
    ("SUM(k^3, k, 0, n)", "n^2*(n + 1)^2/4"),
    ("SUM(k(k + 1), k, 1, n)", "n*(n + 1)*(n + 2)/3"),
    ("SUM(a k + b, k, 0, n)", "(a*n + 2*b)*(n + 1)/2"),
    # Factored even though that's longer than expanded, to keep the formula's shape.
    # Derive prints `n*(n + 1)*(6*n^3 + 9*n^2 + n - 1)/30`, the same product with one
    # factor fewer.
    ("SUM(k^4, k, 1, n)", "n*(n + 1)*(2*n + 1)*(3*n^2 + 3*n - 1)/30"),
    # A vector is summed element by element, each giving a formula.
    ("SUM([k, k^2], k, 0, n)", "[n*(n + 1)/2, n*(n + 1)*(2*n + 1)/6]"),
    # A polynomial times a power of the index, with the power taken out of its terms.
    ("SUM(k*2^k, k, 1, n)", "2^(n + 1)*(n - 1) + 2"),
    ("SUM(k*3^k, k, 1, n)", "3^(n + 1)*(2*n - 1)/4 + 3/4"),
    ("SUM(k*(3/4)^k, k, 1, n)", "12 - 3*(3/4)^n*(n + 4)"),
    (
        "SUM(k*a^k, k, 1, n)",
        "IF(a = 1, n^2/2 + n/2, -a*(a^n*(n + 1) - a^(n + 1)*n - 1)/(a - 1)^2)",
    ),
]


#: Sums to infinity, answered only where they converge.
INFINITE_SUMS = [
    # A geometric series and its derivative converge only inside the unit circle.
    ("SUM(x^k, k, 0, inf)", "IF(ABS(x) < 1, 1/(1 - x), SUM(x^k, k, 0, inf))"),
    (
        "SUM(k*x^(k-1), k, 1, inf)",
        "IF(ABS(x) < 1, 1/(1 - x)^2, SUM(k*x^(k - 1), k, 1, inf))",
    ),
    # An oscillating sum has no value and stays unevaluated.
    ("SUM((-1)^k, k, 0, inf)", "SUM((-1)^k, k, 0, inf)"),
    # Leibniz's series.
    ("SUM((-1)^(k+1)/(2*k-1), k, 1, inf)", "pi/4"),
    # `k^2 = k*(k - 1) + k`, and each part sums to `#e`.
    ("SUM(k^2/k!, k, 0, inf)", "2*#e"),
    # The series of `LN(1 + x)`, in the plain condition of its interval and with the
    # sum as asked where it diverges (Freese and Stegenga, ch. 9).
    (
        "SUM((-1)^(k+1)*x^k/k, k, 1, inf)",
        "IF(-1 < x <= 1, LN(x + 1), SUM(x^k*(-1)^(k + 1)/k, k, 1, inf))",
    ),
    (
        "SUM(x^k/k, k, 1, inf)",
        "IF(-1 <= x < 1, -LN(1 - x), SUM(x^k/k, k, 1, inf))",
    ),
    # Zeta where the series converges, the sum where it may not.
    ("SUM(1/k^p, k, 1, inf)", "IF(p > 1, ZETA(p), SUM(k^(-p), k, 1, inf))"),
    # Hurwitz's zeta; where `q` is a nonpositive integer, both it and the sum are
    # undefined.
    (
        "SUM(1/(q + k)^z, k, 0, inf)",
        "IF(z > 1, ZETA(z, q), SUM((k + q)^(-z), k, 0, inf))",
    ),
    ("SUM(1/(q + k)^(3/2), k, 0, inf)", "ZETA(3/2, q)"),
    ("SUM(1/k^2, k, 1, inf)", "pi^2/6"),
    # Where the index's coefficient is negative, a power with an exponent that isn't an
    # integer is on another branch for the terms with a positive base: the first term of
    # `SUM(1/(1/2 - k)^(3/2), k, 0, inf)` is `2*SQRT(2)`, the rest `#i*(k - 1/2)^(-3/2)`.
    ("SUM(1/(1/2 - k)^(3/2), k, 0, inf)", "2*SQRT(2) + #i*(2*SQRT(2) - 1)*ZETA(3/2)"),
    (
        "SUM(1/(5/2 - k)^(3/2), k, 0, inf)",
        "2*SQRT(2) + 2*SQRT(6)/9 + 2*SQRT(10)/25 + #i*(2*SQRT(2) - 1)*ZETA(3/2)",
    ),
    ("SUM(1/(1/2 - k)^(3/2), k, 2, inf)", "#i*ZETA(3/2, 3/2)"),
    # Every base negative, each power is `#i` times that of its negation.
    ("SUM(1/(-k - 1/2)^(3/2), k, 0, inf)", "#i*(2*SQRT(2) - 1)*ZETA(3/2)"),
    # Where the terms with a positive base aren't known, the sum stands.
    ("SUM(1/(q - k)^(3/2), k, 0, inf)", "SUM(1/(q - k)^(3/2), k, 0, inf)"),
    ("SUM(1/(a*k + 1)^(3/2), k, 0, inf)", "SUM(1/(a*k + 1)^(3/2), k, 0, inf)"),
    # Every `k + 1` is positive, so `a^(3/2)` comes out whatever the sign of `a`.
    ("SUM(1/(a*k + a)^(3/2), k, 0, inf)", "ZETA(3/2)/a^(3/2)"),
    # An integer power of a product is the product of the powers.
    ("SUM(1/(1 - 2*k)^2, k, 1, inf)", "pi^2/8"),
    # A rational function with simple rational poles, by the digamma function; a pole
    # among the terms leaves the sum undefined.
    ("SUM(1/((3*k + 1)*(3*k + 2)*(3*k + 3)), k, 0, inf)", "SQRT(3)*pi/12 - LN(3)/4"),
    ("SUM(1/(k*(2*k + 1)), k, 1, inf)", "2 - 2*LN(2)"),
    ("SUM(1/(k^2 - 1), k, 0, inf)", "?"),
]


#: A factor taken into the cases of a closed form where that makes them agree, so that
#: the conditional is its else case: Hawaii 9.2 multiplies the geometric sum by `1 - x`
#: to get `1 - x^(n + 1)`.
FACTORS_INTO_CASES = [
    ("SUM(x^k, k, 0, n)", "IF(x = 1, n + 1, (1 - x^(n + 1))/(1 - x))"),
    ("(1 - x)*SUM(x^k, k, 0, n)", "1 - x^(n + 1)"),
    ("EXPAND((1 - x)*SUM(x^k, k, 0, n))", "1 - x^(n + 1)"),
    ("(x - 1)*SUM(x^k, k, 1, n)", "x^(n + 1) - x"),
    ("(1 - x)^2*SUM(x^k, k, 0, n)", "(1 - x^(n + 1))*(1 - x)"),
    ("x*SUM(x^k, k, 0, n)", "x*IF(x = 1, n + 1, (1 - x^(n + 1))/(1 - x))"),
    # The else case is undefined at 1, so the cases don't agree there.
    (
        "(1 - x)*SUM(k*x^k, k, 0, n)",
        "(1 - x)*IF(x = 1, n^2/2 + n/2, -x*(x^n*(n + 1) - n*x^(n + 1) - 1)/(x - 1)^2)",
    ),
]


@pytest.mark.parametrize(("text", "expected"), FACTORS_INTO_CASES, ids=str)
def test_a_factor_that_makes_the_cases_agree_leaves_the_conditional(text, expected):
    assert simp(text) == expected


@pytest.mark.parametrize(("text", "expected"), INFINITE_SUMS, ids=str)
def test_an_infinite_sum_is_answered_where_it_converges(text, expected):
    assert simp(text) == expected


@pytest.mark.parametrize(("text", "expected"), SUMMATION_FORMULAS, ids=str)
def test_a_summation_formula_keeps_the_shape_it_comes_in(text, expected):
    """Closed forms for sums are factored, as Derive writes them.

    Sympy returns Faulhaber's polynomial expanded. This isn't a general factoring rule:
    the same polynomial typed by hand is left as written (see
    `test_a_polynomial_is_not_factored_for_having_a_common_factor`).
    """
    assert simp(text) == expected


#: Sums whose closed form divides by zero at more than one value of a parameter.
SUMS_WITH_POLES = [
    (
        "SUM(k*x^(2*k), k, 1, n)",
        "IF(x = -1 OR x = 1, n*(n + 1)/2, -x^2*(x^(2*n)*(n + 1) - n*x^(2*n + 2)"
        " - 1)/((x + 1)^2*(x - 1)^2))",
    ),
    ("SUBST(SUM(k*x^(2*k), k, 1, n), x, 1)", "n*(n + 1)/2"),
    # The terms are undefined at 0, so the sum stands there.
    (
        "SUM(k*a^k, k, -2, n)",
        "IF(a = 0, SUM(k*0^k, k, -2, n), IF(a = 1, (n - 2)*(n + 3)/2, (3*a - a^(n"
        " + 3)*(n + 1) + a^(n + 4)*n - 2)/(a^2*(a - 1)^2)))",
    ),
    # From 1/2 on the index isn't an integer, so `(-1)^(2*k)` isn't 1.
    (
        "SUBST(SUM(k*x^(2*k), k, 1/2, n), x, -1)",
        "n^2*(-1)^(2*n)/2 + n*(-1)^(2*n)/2 - 1/8",
    ),
    # A divisor that the terms share, and one that is zero at one of the poles.
    ("SUBST(SUM(k*x^(2*k)/a, k, 1, n), x, 1)", "n*(n + 1)/(2*a)"),
    ("SUBST(SUM(k*x^(2*k)/(x - a), k, 1, n), x, -1)", "-n*(n + 1)/(2*(a + 1))"),
    ("SUBST(SUM(k*x^(2*k)/(x - 1), k, 1, n), x, 1)", "?"),
    # A term that stands in one of its cases, and one that needs a rule of its own.
    (
        "SUBST(SUM(k*x^(2*k) + k*a^k, k, -2, n), [x, a], [1, 1])",
        "(n - 2)*(n + 3)",
    ),
    ("SUBST(SUM(k*x^(2*k) + COMB(n, k), k, 0, n), x, 1)", "2^n + n^2/2 + n/2"),
    # The denominator has the factor `ABS(x)^(2*n)`.
    ("SUBST(SUM(k*(1/x^2)^k, k, 1, n), x, 1)", "n*(n + 1)/2"),
    # The product of the bases is 1.
    (
        "SUBST(SUM(k*(x - 1)^(2*k)*x^(2*k), k, 1, n), x, SQRT(5)/2 + 1/2)",
        "n*(n + 1)/2",
    ),
]


@pytest.mark.parametrize(("text", "expected"), SUMS_WITH_POLES, ids=str)
def test_a_sum_has_a_case_for_each_pole_of_its_closed_form(text, expected):
    assert simp(text) == expected
    assert simp(expected) == expected


@pytest.mark.parametrize(
    ("summand", "low", "points"),
    [
        ("k*x^(2*k)", 1, ["1", "-1", "2"]),
        ("k^2*x^(2*k)", 0, ["1", "-1", "2"]),
        ("k*x^(-2*k)", 1, ["1", "-1", "2"]),
        ("k*x^k", -2, ["1", "-1"]),
        ("k*(x^2 - 2)^k", 1, ["SQRT(3)", "-SQRT(3)", "2"]),
        ("k*(x^2 + x)^k", 1, ["SQRT(5)/2 - 1/2", "-SQRT(5)/2 - 1/2", "1"]),
        ("k*x^(2*k)/(x - 2)", 1, ["1", "-1", "3"]),
        # Several closed forms, each with its cases.
        ("(k + 1)^2*x^(2*k)", 1, ["1", "-1", "2"]),
        ("k*x^(2*k) + k", 1, ["1", "-1", "2"]),
    ],
)
def test_a_sum_at_a_pole_of_its_closed_form_is_what_its_terms_add_up_to(
    summand, low, points
):
    closed = simp(f"SUM({summand}, k, {low}, n)")
    for point in points:
        at = simp(f"SUBST({closed}, x, {point})")
        # Check both parities at each pole and off it.
        for high in (2, 5):
            added = simp(f"SUBST(SUM({summand}, k, {low}, {high}), x, {point})")
            assert simp(f"SUBST({at}, n, {high}) - ({added})") == "0"


def test_real_poles_written_with_complex_cube_roots_get_no_more_cases():
    assert " OR " not in simp("SUM(k*(x^3 - 3*x)^k, k, 1, n)")


def test_complex_poles_do_not_keep_the_real_ones_from_a_case():
    # `x^3 + x - 1` and `x^3 + x + 1` have a real root each.
    closed = simp("SUM(k*(x^3 + x)^(2*k), k, 1, n)")
    root = (
        "(SQRT(93) - 9)^(1/3)*(12^(1/3) - (SQRT(93) + 9)^(2/3))/6"
    )
    assert f"x = {root}" in closed
    assert closed.count("x = ") == 2 and "#i" not in closed


def test_a_complex_parameter_has_cases_for_complex_poles():
    closed = simp("SUM(k*x^(4*k), k, 1, n)", COMPLEX_X)
    for point in ("1", "-1", "#i", "-#i"):
        at = simp(f"SUBST({closed}, x, {point})", COMPLEX_X)
        assert simp(f"SUBST({at}, n, 3)", COMPLEX_X) == "6"


@pytest.mark.parametrize(
    "summand",
    [
        "k*2^k",
        "k^2*2^k",
        "k^3*3^k",
        "k*2^(k + 1)",
        "k*2^k*3^k",
        "k*2^k/3^k",
        "k*(1/2)^k",
        "(3*k + 1)*SQRT(2)^k",
        "k*(-2)^k",
        "k*pi^k",
    ],
)
@pytest.mark.parametrize("low", [-2, 1])
def test_a_polynomial_times_a_power_sums_to_what_its_terms_add_up_to(summand, low):
    closed = simp(f"SUM({summand}, k, {low}, n)")
    assert "SUM" not in closed
    for high in range(low, low + 4):
        added = f"SUM({summand}, k, {low}, {high})"
        assert simp(f"EXPAND(SUBST({closed}, n, {high}) - {added})") == "0"


def test_a_variable_with_a_value_is_differentiated_in_then_given_its_value():
    context = Context(assignments={"x": parse("z*SQRT(t)")})
    assert simp("DIF(x^2, x)", context) == "2*SQRT(t)*z"


def test_a_sum_over_the_elements_of_a_sequence_is_split_by_term():
    # `y SUB i` is a different term at each `i`, so it isn't a constant of the sum.
    assert simp("SUM(x SUB i, i, 1, n)") == "SUM(x SUB i, i, 1, n)"
    answer = simp("SUM((y SUB i - b)^2, i, 1, n)")
    assert answer.count("SUM(") == 2 and "b^2*n" in answer


def test_a_sum_summed_in_reverse_where_that_has_a_closed_form():
    # Only the last term, COMB(-1, 0), is not zero. Over `k = n - i` sympy sums it; the
    # range must be known not to be empty for the closed form to hold.
    context = declared("n :epsilon Integer [0, inf)")
    assert simp("SUM(COMB(n - i - 1, n - i), i, 0, n)", context) == "1"
    assert simp("SUM(COMB(n - i - 1, n - i), i, 0, n)") == (
        "SUM(COMB(-i + n - 1, n - i), i, 0, n)"
    )


def test_a_range_that_stops_between_two_terms_is_written_out():
    """The index runs up as long as it doesn't pass the end, as in Derive.

    Sympy plugs a non-integer end straight into Faulhaber's polynomial, giving a
    polynomial in the bound instead of a sum of terms. NUMBER.MTH's `PARTS` bounds
    Rademacher's series this way, with `SQRT(n)/LOG(n, 11)` (3.459 for `n` = 4).
    """
    assert simp("SUM(k, k, 1, 3.5)") == "6"
    assert simp("SUM(k^2, k, 1, LN(11)/LN(2))") == "14"
    assert simp("PRODUCT(k, k, 1, 3.5)") == "6"
    # An end just below the start is an empty range.
    assert simp("SUM(k, k, 1, 1/2)") == "0"
    # An end further below gives the negated sum of the terms stepped over, as Derive
    # does.
    assert simp("SUM(k, k, 5, 3.5)") == "-4"
    assert simp("SUM(k, k, 5.5, 3)") == "-8"
    assert simp("PRODUCT(k, k, 5, 3.5)") == "1/4"
    # An infinite range is answered by the closed form.
    assert simp("SUM(2^-k, k, 0, inf)") == "2"


def test_an_antidifference_of_waves_is_the_definite_sum_without_its_constant():
    """Gosper's algorithm can't sum sines and cosines, but the definite sum from 0 to
    `x - 1` can, and is an antidifference. RECUREQN.MTH's `LIN2_CCF` needs these."""
    assert simp("SUM(COS(2*pi*x/3), x)") == "-SQRT(3)*COS(2*pi*x/3 + pi/6)/3"
    assert simp("SUM(SIN(pi*x/2), x)") == "-SQRT(2)*SIN(pi*x/2 + pi/4)/2"
    assert simp("SUM(3*COS(2*x + 1) + x, x)") == "3*SIN(2*x)/(2*SIN(1)) + x^2/2 - x/2"
    assert simp("SUM(COS(2*pi*x), x)") == "x"
    # The summand is in normal form before it is summed.
    assert simp("SUM(COS(x)/(SIN(x)^2 + COS(x)^2) - 2^x, x)") == (
        "SIN(x - 1/2)/(2*SIN(1/2)) - 2^x"
    )
    # Undefined at 0 and not hypergeometric: no closed form is tried.
    assert simp("SUM(1/x, x)") == "SUM(1/x, x)"


def test_a_long_range_is_written_out_if_sympy_cannot_see_into_its_summand():
    """A long range is left to sympy's closed forms, but a summand that only evaluates
    for a numeric index is written out, as NUMBER.MTH's `PRIMEPI` needs: it adds 1667
    values of `PRIME` and then counts the `true`s."""
    assert simp("SUM(PRIME(n), n, 1, 1001)") == "833*false + 168*true"
    assert simp("SUM(IF(n > 500, true, false), n, 1, 1001)") == "500*false + 501*true"
    assert simp("SUM(IF(n > 500, 1, 0), n, 1, 1001)") == "501"
    assert simp("LIM(SUM(PRIME(6*n + 1), n, 0, 3333/2), [true, false], [1, 0])") == "611"
    assert simp("SUM(k^2, k, 1, 10^9)") == "333333333833333333500000000"


def test_a_polynomial_is_not_factored_for_having_a_common_factor():
    # Factoring is the Factor command's job. Summation formulas keep their shape, but
    # Simplify doesn't factor other polynomials.
    assert simp("n^2/2 + n/2") == "n^2/2 + n/2"
    assert simp("n^2 + n") == "n^2 + n"


def test_a_closed_form_inside_a_larger_answer_is_the_larger_answer_s_to_shape():
    # The formula keeps its shape only as a whole answer; as part of a larger
    # expression it is simplified normally.
    assert simp("SIN(SUM(k, k, 0, n))") == "SIN(n*(n + 1)/2)"
    assert simp("SUM(k, k, 0, n)/n") == "n/2 + 1/2"
    assert simp("SUM(k, k, 0, n) - n^2/2") == "n/2"


def test_logarithms_over_fixed_poles_follow_horizontal_lines():
    total = "ROOT_SUM(t^5 - t + 1, t, LN(x - t)/(5*t^4 - 1))"
    constant = "ROOT_SUM(t^5 - t + 1, t, LN(-t)/(5*t^4 - 1))"
    assert simp(f"LIM({total}, x, 0)") == constant
    assert simp(f"TAYLOR({total}, x, 0, 2)") == f"x^2/2 + x + {constant}"


def test_a_root_sum_can_hit_a_pole_or_cross_the_logarithm_cut():
    # For t = SQRT(2), moving along the cut is safe until x reaches the root.
    assert simp("LIM(ROOT_SUM(t^2 - 2, t, LN(x - t)), x, 0)") == (
        "ROOT_SUM(t^2 - 2, t, LN(-t))"
    )
    pole = "LIM(ROOT_SUM(t^2 - 2, t, LN(x - t)), x, SQRT(2))"
    crossing = "LIM(ROOT_SUM(t^2 - 2, t, LN(-t + #i*x)), x, 0)"
    assert simp(pole) == pole
    assert simp(crossing) == crossing


def test_a_taylor_polynomial_that_does_not_exist_is_undefined():
    """No derivatives at the point means no polynomial.

    The derivatives of `SQRT(x)` at zero aren't finite, so the answer is `?`, as in
    Derive. Sympy's series `SQRT(x)` is not a polynomial.
    """
    assert simp("TAYLOR(SQRT(x), x, 0, 1)") == "?"
    assert simp("TAYLOR(LN(x), x, 0, 2)") == "?"
    # Order zero needs no derivatives: the manual's `TAYLOR(SQRT(x), x, 0, 0)` is 0.
    assert simp("TAYLOR(SQRT(x), x, 0, 0)") == "0"
    # A symbolic order leaves the call unevaluated.
    assert simp("TAYLOR(SIN(x), x, 0, n)") == "TAYLOR(SIN(x), x, 0, n)"
    # Likewise for other singularities at the point.
    assert simp("TAYLOR(SQRT(x), x, 0, 3)") == "?"
    assert simp("TAYLOR(LN(x), x, 0, 3)") == "?"
    assert simp("TAYLOR(1/x, x, 0, 3)") == "?"


def test_a_taylor_polynomial_sympy_cannot_expand_is_built_from_derivatives():
    """An integral with a variable limit has a known derivative, though sympy's series
    expansion fails on it."""
    answer = simp("TAYLOR(INT(F(y), y, 0, x) + G(x), x, d, 1)", state=declaring("F", "G"))
    assert "TAYLOR" not in answer
    assert "INT(F(y), y, 0, d)" in answer and "x*(G'(d) + F(d))" in answer
    # There are no derivatives at infinity, so a call sympy can't expand there stands.
    assert simp("TAYLOR(COMB(2*n, n)/4^n, n, inf, 1)").startswith("TAYLOR(")


TAYLOR_AT_A_KINK_OR_A_JUMP = [
    # The one-sided expansions differ, and a Taylor polynomial needs derivatives at the
    # point itself.
    ("TAYLOR(ABS(x), x, 0, 2)", "TAYLOR(ABS(x), x, 0, 2)"),
    ("TAYLOR(SQRT(x^2), x, 0, 2)", "TAYLOR(ABS(x), x, 0, 2)"),
    ("TAYLOR(SIGN(x), x, 0, 2)", "TAYLOR(SIGN(x), x, 0, 2)"),
    ("TAYLOR(x*ABS(x), x, 0, 3)", "TAYLOR(x*ABS(x), x, 0, 3)"),
    ("TAYLOR(ABS(SIN(x)), x, 0, 3)", "TAYLOR(ABS(SIN(x)), x, 0, 3)"),
    ("TAYLOR(FLOOR(x), x, 0, 2)", "TAYLOR(FLOOR(x), x, 0, 2)"),
    ("TAYLOR(STEP(x), x, 0, 2)", "TAYLOR(SIGN(x)/2 + 1/2, x, 0, 2)"),
    ("TAYLOR(MAX(x, 0), x, 0, 2)", "TAYLOR(ABS(x)/2 + x/2, x, 0, 2)"),
    # Differentiable as often as the order requires, so the polynomial exists:
    # `x*ABS(x)` once and `ABS(x)^3` twice, both 0.
    ("TAYLOR(x*ABS(x), x, 0, 1)", "0"),
    ("TAYLOR(ABS(x)^3, x, 0, 2)", "0"),
    # Away from the kink or jump, the function is analytic.
    ("TAYLOR(ABS(x - 1), x, 0, 3)", "1 - x"),
    ("TAYLOR(ABS(x), x, 1, 2)", "x"),
    ("TAYLOR(ABS(x), x, -1, 2)", "-x"),
    ("TAYLOR(ABS(SIN(x)), x, pi/2, 3)", "-x^2/2 + pi*x/2 - pi^2/8 + 1"),
    ("TAYLOR(FLOOR(x), x, 1/2, 2)", "0"),
    ("TAYLOR(MOD(x, 1), x, 1/2, 2)", "x"),
    # Smooth but not analytic, with every derivative 0 from both sides.
    ("TAYLOR(#e^(-1/x^2), x, 0, 4)", "0"),
]


@pytest.mark.parametrize(("text", "expected"), TAYLOR_AT_A_KINK_OR_A_JUMP, ids=str)
def test_a_taylor_polynomial_at_a_kink_or_a_jump_stands(text, expected):
    """A function not differentiable at the point has no Taylor polynomial there, so
    the call stays instead of using a one-sided expansion."""
    assert simp(text) == expected


DERIVATIVES_OF_STEPS = [
    # A step function is constant between jumps and not differentiable at them, so its
    # derivative is 0 wherever it exists.
    ("DIF(FLOOR(x), x)", "0"),
    ("DIF(SIGN(x), x)", "0"),
    ("DIF(STEP(x), x)", "0"),
    ("DIF(FLOOR(x), x, 3)", "0"),
    ("DIF(SIGN(SIN(x)), x)", "0"),
    ("DIF(FLOOR(x, 2), x)", "0"),
    ("DIF(FLOOR(x)^2, x)", "0"),
    ("DIF(MOD(x, 1), x)", "1"),
    ("DIF(MOD(x^2, 3), x)", "2*x"),
    # A step times a smooth function is differentiated as if the step were constant.
    ("DIF(SIGN(x)*x, x)", "SIGN(x)"),
    ("DIF(STEP(x)*x^2, x)", "x*(SIGN(x) + 1)"),
    ("DIF(FLOOR(x)*x, x)", "FLOOR(x)"),
    ("DIF(FLOOR(x^2)*SIN(x), x)", "COS(x)*FLOOR(x^2)"),
    ("DIF(SIGN(x^2 - 1)*x^3, x)", "3*x^2*SIGN(x^2 - 1)"),
    # The derivative of an absolute value is a sign, whose derivative is 0.
    ("DIF(ABS(x), x)", "SIGN(x)"),
    ("DIF(ABS(x), x, 2)", "0"),
    ("DIF(x*ABS(x), x, 2)", "2*SIGN(x)"),
    ("DIF(ABS(x^2 - 1), x, 2)", "2*SIGN(x^2 - 1)"),
    ("DIF(ABS(SIN(x)), x, 2)", "-ABS(SIN(x))"),
    ("DIF(MAX(x^2, 1), x, 2)", "SIGN(x^2 - 1) + 1"),
    ("DIF(x*STEP(x), x, 2)", "0"),
    # The antiderivatives of steps differentiate back to them.
    ("DIF(INT(FLOOR(x), x), x)", "FLOOR(x)"),
    ("DIF(INT(SIGN(SIN(x)), x), x)", "SIGN(SIN(x))"),
    ("DIF(INT(MOD(x, 1), x), x)", "MOD(x)"),
]


@pytest.mark.parametrize(("text", "expected"), DERIVATIVES_OF_STEPS, ids=str)
def test_a_step_function_has_derivative_zero_between_its_jumps(text, expected):
    """Sympy gives a `DiracDelta` at jumps, which the notation can't express, and
    nothing for floor. The answer is 0, the derivative wherever it exists."""
    assert simp(text) == expected


def test_a_derivative_of_a_derivative_differentiates_it_over_one_denominator():
    """FUN.MTH's `F21` at half-integer parameters nests derivatives like these. Each is
    put over one denominator before it is differentiated again, or the sums of
    fractions multiply out with every order and this takes minutes. For a negative `z`
    the value is imaginary: at -2 it is about `-3.9869*#i`."""
    text = (
        "DIF(z^(5/2)*DIF(z^2*(1 - z)^5*DIF(ATAN(SQRT(-z))/SQRT(-z), z, 5), z, 2), z, 3)"
    )
    answer = simp(text)
    assert answer == (
        "-945*#i*(225*z^2*ATAN(SQRT(-z)) - 1050*z*ATAN(SQRT(-z)) + 945*ATAN(SQRT(-z))"
        " - 64*(-z)^(5/2) - 735*(-z)^(3/2) - 945*SQRT(-z))*SIGN(z)/(32*z^6)"
    )
    assert simp(f"APPROX(SUBST({answer}, z, -2), 5)") == "-3.9868*#i"


def test_a_derivative_a_substitution_binds_is_not_evaluated():
    """A derivative held under `SUBS` is not evaluated.

    Differentiating an unknown function of a non-variable argument gives the slope of
    `F` there, written as a derivative in a bound variable with a substitution. That
    derivative looks like one of a constant but isn't, so nothing inside the
    substitution is evaluated, and a second pass gives the same answer.

    The argument is written as `LIM(F(y), y, 2*x - y)`, so the chain rule contributes
    the minus. A one-argument function prints as a prime, a two-argument one as the
    explicit substitution; both are stable.
    """
    state = declaring("F", "G")
    once = simplify(parse("DIF(LIM(F(y), y, 2*x - y), y)", state), Context(), state)
    assert once.text == "-F'(2*x - y)"
    assert simplify(once.node, Context(), state).text == once.text
    two = simplify(parse("DIF(LIM(G(y, z), y, 2*x - y), y)", state), Context(), state)
    assert two.text == "-SUBS(DIF(G(x_, z), x_), [x_], [2*x - y])"
    assert simplify(two.node, Context(), state).text == two.text


def test_the_derivative_of_an_undefined_function_is_written_with_primes():
    """`BB'(r)`, as Derive prints and reads it.

    `DIF(BB(r), r)` is twice as long, which makes e.g. a 4x4 matrix of Ricci
    components unreadable. There's one mark per order, on the function rather than
    the call, so the point is whatever the chain rule left there.
    """
    state = declaring("BB")
    assert simp("DIF(BB(r), r)", state=state) == "BB'(r)"
    assert simp("DIF(BB(r), r, 3)", state=state) == "BB'''(r)"
    assert simp("DIF(BB(r)^2, r)", state=state) == "2*BB'(r)*BB(r)"
    assert simp("DIF(BB(r^2), r)", state=state) == "2*r*BB'(r^2)"
    # Primes are read back, in either direction.
    assert simp("BB''(r)", state=state) == "BB''(r)"
    assert simp("DIF(BB'(r), r)", state=state) == "BB''(r)"
    assert simp("INT(BB'(r), r)", state=state) == "BB(r)"


def test_a_prime_at_a_moving_point_is_differentiated_again():
    """`DIF(BB'(r^2), r)` is `2*r*BB''(r^2)`: one more mark, at the same point.

    A prime at a non-variable point is a derivative held there, deliberately opaque.
    Differentiating it doesn't need to look inside: the chain rule raises the order,
    keeps the point, and multiplies by the point's derivative. This matches Derive at
    every order; how higher-order terms are gathered is our own choice.
    """
    state = declaring("BB", "G")
    assert simp("DIF(BB'(r^2), r)", state=state) == "2*r*BB''(r^2)"
    assert simp("DIF(BB''(r^2), r)", state=state) == "2*r*BB'''(r^2)"
    assert simp("DIF(BB'(SIN(r)), r)", state=state) == "BB''(SIN(r))*COS(r)"
    assert simp("DIF(BB'(x*y), x)", state=state) == "y*BB''(x*y)"
    assert simp("DIF(BB'(r^2), r, 2)", state=state) == "4*r^2*BB'''(r^2) + 2*BB''(r^2)"
    assert simp("DIF(BB'(r^2), r, 3)", state=state) == (
        "4*r*(2*r^2*BB''''(r^2) + 3*BB'''(r^2))"
    )
    assert simp("DIF(r*BB'(r^2), r)", state=state) == "2*r^2*BB''(r^2) + BB'(r^2)"
    # Related cases: the same for a plain call, and simpler prime cases.
    assert simp("DIF(BB(r^2), r)", state=state) == "2*r*BB'(r^2)"
    assert simp("DIF(BB(r^2), r, 2)", state=state) == "4*r^2*BB''(r^2) + 2*BB'(r^2)"
    assert simp("DIF(BB'(r), r)", state=state) == "BB''(r)"
    assert simp("DIF(BB'(r)^2, r)", state=state) == "2*BB'(r)*BB''(r)"
    assert simp("DIF(BB'(r^2), r, 0)", state=state) == "BB'(r^2)"
    # A slope at a number is a constant.
    assert simp("DIF(BB'(2), r)", state=state) == "0"
    # A two-argument function can't use primes, so the answer is a `DIF` or a
    # substitution, as Derive writes it.
    assert simp("DIF(G'(x, y), x)", state=state) == "DIF(G(x, y), x, 2)"
    assert simp("DIF(G'(x^2, y), x)", state=state) == (
        "2*x*SUBS(DIF(G(x_, y), x_, 2), [x_], [x^2])"
    )


def test_a_substitution_binding_no_derivative_is_carried_out():
    """`SUBS` is carried out unless it holds a derivative.

    Only the slope of an unknown function at a point must stay opaque, since
    evaluating it would wrongly give the zero slope of a constant. Any other `SUBS` is
    just a pending substitution and gets performed.
    """
    state = declaring("BB")
    assert simp("SUBS(x^2, [x], [3])", state=state) == "9"
    assert simp("SUBS(x^2 + y, [x, y], [3, 4])", state=state) == "13"
    assert simp("SUBS(BB(u), [u], [r^2])", state=state) == "BB(r^2)"
    assert simp("DIF(SUBS(BB(u), [u], [r^2]), r)", state=state) == "2*r*BB'(r^2)"
    # One that holds a derivative keeps it at its point, even when differentiated
    # again.
    assert simp("SUBS(DIF(BB(u), u), [u], [r^2])", state=state) == "BB'(r^2)"
    assert simp("DIF(SUBS(DIF(BB(u), u), [u], [r^2]), r)", state=state) == (
        "2*r*BB''(r^2)"
    )


def test_a_function_of_several_arguments_keeps_the_derivative_it_is_written_as():
    """A prime gives the order but not the argument.

    Like Derive, we print `DIF(G(x, y), x)`, since `G'(x, y)` wouldn't say which
    argument it differentiates by. `G'(x, y)` is still accepted as input, meaning the
    slope in the first argument, which becomes a substitution when that argument isn't
    a plain variable.
    """
    state = declaring("G")
    assert simp("DIF(G(x, y), x)", state=state) == "DIF(G(x, y), x)"
    assert simp("G'(x, y)", state=state) == "DIF(G(x, y), x)"
    assert simp("G'(x, x)", state=state) == "SUBS(DIF(G(x_, x), x_), [x_], [x])"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("DIF(SUM(F(k, x), k), x)", "SUM(DIF(F(k, x), x), k)"),
        ("DIF(SUM(F(k, x), k), x, 2)", "SUM(DIF(F(k, x), x, 2), k)"),
        ("DIF(SUM(F(k), k), x)", "0"),
        # The sum of the derivative may have a closed form where the sum has none.
        ("DIF(SUM(x^k/k, k), x)", "x^(k - 1)/(x - 1)"),
        (
            "DIF(SUM(SIN(k*x)/k, k), x)",
            "IF(SIN(x/2) = 0, k, SIN(x*(2*k - 1)/2)/(2*SIN(x/2)))",
        ),
        (
            "DIF(SUM(GAMMA(k*x + 1/3), k), x)",
            "SUM(k*(k*x - 2/3)!*DIGAMMA(k*x + 1/3), k)",
        ),
        ("IMP_DIF(SUM(x^k/k, k) + y^2, x, y)", "-x^(k - 1)/(2*y*(x - 1))"),
        (
            "LIM(DIF(SUM(F(k, x), k), x), x, 2)",
            "SUM(SUBS(DIF(F(k, x), x), [x], [2]), k)",
        ),
        # A product's is the product times its logarithmic derivative.
        (
            "DIF(PRODUCT(F(k, x), k), x)",
            "SUM(DIF(F(k_, x), x)/F(k_, x), k_, 1, k - 1)*PRODUCT(F(k, x), k)",
        ),
        # By the index the derivative stands, and the others are taken first.
        ("DIF(SUM(F(k), k), k)", "DIF(SUM(F(k), k), k)"),
        ("DIF(SUM(1/k^2, k), k, 2)", "DIF(SUM(1/k^2, k), k, 2)"),
        ("DIF(PRODUCT(k^2 + 1, k), k)", "DIF(PRODUCT(k^2 + 1, k), k)"),
        ("DIF(DIF(SUM(F(k, x), k), x), k)", "DIF(SUM(DIF(F(k, x), x), k), k)"),
        ("DIF(DIF(SUM(F(k, x), k), k), x)", "DIF(SUM(DIF(F(k, x), x), k), k)"),
        ("DIF(DIF(SUM(x^k/k, k), k), x)", "x^(k - 1)*LN(x)/(x - 1)"),
    ],
    ids=str,
)
def test_an_indefinite_sum_or_product_is_differentiated_term_by_term(text, expected):
    state = declaring("F")
    assert simp(text, state=state) == expected
    assert simp(expected, state=state) == expected


@pytest.mark.parametrize("term", ["x*k", "x^k", "#e^(x*k^2)*k", "x^2/(k + 1)"])
def test_the_derivative_of_an_unknown_indefinite_product_is_that_of_its_closed_form(term):
    """The product's derivative holds for the antiquotient the closed forms are, the
    product of the factors from 1, when its factor becomes known: that of `PRODUCT(x*k,
    k)` is `(k - 1)/x` times it, not `k/x` times it."""
    unknown = simp("DIF(PRODUCT(F(k, x), k), x)", state=declaring("F"))
    context = Context(functions={"F": Definition(("k", "x"), parse(term))})
    assert simp(f"{unknown} - DIF(PRODUCT({term}, k), x)", context) == "0"


def test_a_function_defined_by_an_indefinite_sum_has_a_derivative():
    state = declaring("F", "S")
    body = parse("SUM(F(k, x), k)", state)
    context = Context(functions={"S": Definition(("x",), body)})
    assert simp("S'(x)", context, state) == "SUM(DIF(F(k, x), x), k)"
    assert simp("S''(x)", context, state) == "SUM(DIF(F(k, x), x, 2), k)"
    assert simp("S'(2)", context, state) == "SUM(SUBS(DIF(F(k, x), x), [x], [2]), k)"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # A variable the call binds isn't one to differentiate by outside it.
        ("DIF(VECTOR(F(k, x), k, 1, n), x)", "VECTOR(DIF(F(k, x), x), k, 1, n)"),
        ("DIF(VECTOR(F(k, x), k, 1, n), k)", "0"),
        ("DIF(VECTOR(F(k), k, 1, n), n)", "DIF(VECTOR(F(k), k, 1, n), n)"),
        ("DIF(SUM(F(k*x), k, 1, n, s), x)", "SUM(k*F'(k*x), k, 1, n, s)"),
        ("DIF(ITERATE(F(k, x), k, 1, n), x)", "DIF(ITERATE(F(k, x), k, 1, n), x)"),
        ("DIF(VECTOR(VECTOR(F(j, k), j, 1, m), k, 1, n), j)", "0"),
        ("DIF(ELEMENT(VECTOR(F(k, x), k, 1, n), 2), k)", "0"),
        # A Taylor polynomial of unknown degree may not exist, as this one doesn't.
        (
            "DIF(TAYLOR(x^2 + SQRT(k), k, 0, n), x)",
            "DIF(TAYLOR(x^2 + SQRT(k), k, 0, n), x)",
        ),
        ("DIF(LIM(INT(F(k, x), k), k, k^2), k)", "2*k*F(k^2, x)"),
        (
            "DIF(LIM(INT(F(k, x), k), k, k^2), x)",
            "LIM(INT(DIF(F(k, x), x), k), k, k^2)",
        ),
        # Nor is a vector or a set a number.
        ("DIF(F([x, 1]), x)", "DIF(F([x, 1]), x)"),
        ("DIF([x, x^2, 3] SUB k, x)", "[1, 2*x, 0] SUB k"),
        ("DIF([x, 1] . [x, 2, 3], x)", "[1, 0] . [x, 2, 3] + [x, 1] . [1, 0, 0]"),
        ("DIF([x, 1] + [x^2, 2, 3], x)", "[1, 0] + [2*x, 0, 0]"),
        ("DIF({x, x^2} UNION s, x)", "DIF({x, x^2} UNION s, x)"),
        ("DIF({x, 2}^n, x)", "DIF({2, x}^n, x)"),
        ("DIF(SIN(VECTOR(x^k, k, 1, n)), x)", "DIF(SIN(VECTOR(x^k, k, 1, n)), x)"),
        ("DIF(VECTOR(x^k, k, 1, n)^3, x)", "DIF(VECTOR(x^k, k, 1, n)^3, x)"),
        ("DIF(1/VECTOR(x^k, k, 1, n), x)", "DIF(1/VECTOR(x^k, k, 1, n), x)"),
        # Each branch of a conditional is a vector to do arithmetic with.
        ("DIF(IF(a > 0, [x, 1], [1, x^2])^2, x)", "IF(a > 0, 2*x, 4*x^3)"),
        (
            "DIF(IF(a > 0, [x, 1], [1, x^2])^3, x)",
            "IF(a > 0, [3*x^2 + 1, 2*x], [4*x^3, 6*x^5 + 2*x])",
        ),
        (
            "DIF(SIN(IF(a > 0, [x, 1], [1, x^2])), x)",
            "DIF(SIN(IF(a > 0, [x, 1], [1, x^2])), x)",
        ),
        # An element of a vector of numbers is a number, as one of a matrix is with two
        # indices; a row isn't.
        (
            "DIF(LN(ELEMENT([x, x^2; 1, x], k, j)), x)",
            "ELEMENT([[1, 2*x], [0, 1]], k, j)/ELEMENT([[x, x^2], [1, x]], k, j)",
        ),
        (
            "DIF(ELEMENT([x, x^2; 1, x], k)^2, x)",
            "DIF([[x, x^2], [1, x]] SUB k^2, x)",
        ),
        ("DIF(SIN(x*ELEMENT(v, 2)), x)", "ELEMENT(v, 2)*COS(x*ELEMENT(v, 2))"),
        # A step next to a standing call is still constant between its jumps.
        ("DIF(x*SIGN(x) + ELEMENT(v, k), x)", "SIGN(x)"),
        ("DIF(x*SIGN(x)*ELEMENT(v, 2), x)", "ELEMENT(v, 2)*SIGN(x)"),
        # The variable with a derivative is taken first.
        (
            "DIF(DIF(VECTOR(F(k, x), k, 1, n), n), x)",
            "DIF(VECTOR(DIF(F(k, x), x), k, 1, n), n)",
        ),
        (
            "DIF(DIF(SUM(F(k, x), k, 1, n), n), x)",
            "DIF(SUM(DIF(F(k, x), x), k, 1, n), n)",
        ),
        (
            "DIF([x, 1; 0, x]^n . [1, 2; 3, 4], x)",
            "DIF([[x, 1], [0, x]]^n, x) . [[1, 2], [3, 4]]",
        ),
        ("DIF((a + x) SUB k, x)", "DIF((x + a) SUB k, x)"),
        # An unknown sign is a constant factor.
        ("DIF(±(a*x^2), x)", "±2*a*x"),
        # A power too big to build is a power.
        ("DIF((2*x)^10^20, x)", f"{2 * 10**20}*(2*x)^{10**20 - 1}"),
    ],
    ids=str,
)
def test_a_standing_call_is_differentiated_by_its_meaning_or_not_at_all(text, expected):
    state = declaring("F")
    assert simp(text, state=state) == expected
    assert simp(expected, state=state) == expected


def test_a_taylor_polynomial_of_a_power_too_big_to_build_is_not_built():
    power, less = 10**20, 10**20 - 1
    assert simp("TAYLOR((2*x)^10^20, x, 1, 1)") == (
        f"{2 * power}*2^{less}*x + 2^{power} - {2 * power}*2^{less}"
    )


def test_a_prime_differentiates_a_function_that_has_a_body():
    """`F(r) := r^2` makes `F'` the doubling function, at any point.

    The function is differentiated first and then evaluated at the point, so
    `F'(r^2)` is `2*r^2`. Substituting first would wrongly give `2*r`.
    """
    context = Context(functions={"F": Definition(("r",), parse("r^2"))})
    assert simp("F'(r)", context) == "2*r"
    assert simp("F'(r^2)", context) == "2*r^2"
    assert simp("F''(r)", context) == "2"
    # So is a built-in function.
    assert simp("SIN'(x)") == "COS(x)"


@pytest.mark.parametrize(
    "text",
    [
        "SUM(SIN(k)*COS(2*k) - SIN(3*k)*COS(5*k), k, 1, n)",
        "SUM(SIN(a*k)*COS(k*x) - SIN(b*k)*COS(k*x), k, 1, n)",
        "SUM(SIN(k)*COS(2*k) - SIN(3*k)*COS(5*k) + k, k, 1, n)",
        "SUM(SIN(k)/COS(k) - SIN(3*k)/COS(5*k), k, 1, n)",
        "SUM(SIN(k)^25 - COS(k)^25, k, 1, n)",
    ],
)
def test_trigonometric_terms_are_not_searched_for_a_telescope(text):
    """Sympy checks whether a two-term summand telescopes by solving for the shift,
    which is slow or never returns for trigonometric functions.

    Keep the summand intact if a finite Fourier series would be longer
    or is unavailable. Writing the first sum as four sines would make
    its next simplification return a new geometric sum for each sine.
    """
    assert simp(text) == text


def test_a_long_upper_bound_does_not_prevent_summing_two_geometric_series():
    # The upper bound and the exponential form of COSH together exceed
    # 200 nodes. The same two geometric sums work for any upper bound.
    end = "(" + "+".join(f"n^{i}" for i in range(1, 65)) + ")"
    assert simp(f"SUM(COSH(k), k, 1, {end})") == simp(
        f"(#e-#e^({end}+1))/(2*(1-#e)) + (#e^(-1)-#e^(-{end}-1))/(2*(1-#e^(-1)))"
    )


def test_a_shifted_index_is_not_searched_for_a_telescope():
    """Shifting the index of `k*w(k + 1)` gives `(k - 1)*w(k)`, which sympy splits in
    two and searches for a telescope like a two-term summand. The summand, before its
    denominator is seen to be the constant `COS(pi/6)`, is the one `LIN2_CCF(1, 1, n,
    n, a, b)` sums; it ran for minutes. The sum is tried again in normal form."""
    assert simp(
        "SUM(k*COS(pi*(2*k/3 + 2/3))/(SIN(pi*(2*k/3 + 2/3))*SIN(2*pi*(k + 1)/3 + pi/6)"
        " + COS(pi*(2*k/3 + 2/3))*COS(2*pi*(k + 1)/3 + pi/6)), k)"
    ) == "SUM(2*SQRT(3)*k*COS(pi*(2*k/3 + 2/3))/3, k)"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("SUM(SIN(k + 1)*COS(k + 1) - SIN(k)*COS(k), k, 1, n)", "SIN(2*n + 2)/2 - SIN(2)/2"),
        ("SUM(SIN(k + 1) - SIN(k) + k, k, 1, n)", "SIN(n + 1) + n^2/2 + n/2 - SIN(1)"),
    ],
)
def test_a_shifted_pair_of_trigonometric_terms_still_telescopes(text, expected):
    """A pair recognized by pattern matching still telescopes, without the solve."""
    assert simp(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("SUM(SIN(k), k, 1, n)", "SIN(n/2)*SIN(n/2 + 1/2)/SIN(1/2)"),
        ("SUM(COS(k), k, 0, n)", "(SIN(n + 1/2) + SIN(1/2))/(2*SIN(1/2))"),
        # If the step is a multiple of `2*pi`, every term is the same and the formula's
        # denominator is zero.
        (
            "SUM(SIN(k*x), k, 1, n)",
            "IF(SIN(x/2) = 0, 0, SIN(n*x/2)*SIN(x*(n + 1)/2)/SIN(x/2))",
        ),
        (
            "SUM(COS(k*x), k, 0, n)",
            "IF(SIN(x/2) = 0, n + 1, SIN(x*(n + 1)/2)*COS(n*x/2)/SIN(x/2))",
        ),
        (
            "SUM(COS(k*x + 1), k, 2, n + 3)",
            "IF(SIN(x/2) = 0, COS(1)*(n + 2), "
            "SIN(x*(n + 2)/2)*COS(x*(n + 5)/2 + 1)/SIN(x/2))",
        ),
        # A step known to be such a multiple is decided.
        ("SUM(COS(2*pi*k), k, 1, n)", "n"),
        ("SUM(SIN(k*pi/2), k, 1, n)", "SQRT(2)*SIN(pi*n/4)*SIN(pi*(n/4 + 1/4))"),
        # Each wave is summed separately, and non-wave terms by sympy.
        (
            "SUM(SIN(2*k + 1) + 3*COS(k), k, 1, n)",
            "3*SIN(n/2)*COS(n/2 + 1/2)/SIN(1/2) + SIN(n)*SIN(n + 2)/SIN(1)",
        ),
        ("SUM(SIN(k) + k, k, 1, n)", "SIN(n/2)*SIN(n/2 + 1/2)/SIN(1/2) + n^2/2 + n/2"),
        # The shape of a Fourier series after integrating its coefficients; the
        # telescope search took ninety seconds. Waves with the same step are gathered.
        (
            "SUM(a*SIN(k*x) - a*SIN(k*y) - b*SIN(k*x) + b*SIN(k*y), k, 1, n)",
            "(a - b)*IF(SIN(x/2) = 0, 0, SIN(n*x/2)*SIN(x*(n + 1)/2)/SIN(x/2)) + "
            "(b - a)*IF(SIN(y/2) = 0, 0, SIN(n*y/2)*SIN(y*(n + 1)/2)/SIN(y/2))",
        ),
        # A wave whose amplitude depends on the index isn't covered.
        ("SUM(k*SIN(k), k, 1, n)", "SUM(k*SIN(k), k, 1, n)"),
    ],
)
def test_a_sum_of_waves_has_a_closed_form(text, expected):
    """`SIN(a*k + b)` summed over `N` terms is the imaginary part of a geometric sum:
    `SIN(N*a/2)/SIN(a/2)` times the wave at the middle of the range.

    The cosine sum is often written `SIN((n + 1/2)*x)/(2*SIN(x/2)) + 1/2`, the same
    function. When the step `x` is a multiple of `2*pi`, both forms divide by zero and
    the sum is `N` times the single term, just as `SUM(x^k, k, 0, n)` is `n + 1` at
    `x = 1`.
    """
    assert simp(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("SUM(SIN(k)^2 + COS(k)^2, k, 1, n)", "n"),
        ("SUM(SIN(k)*COS(k), k, 1, n)", "SIN(n)*SIN(n + 1)/(2*SIN(1))"),
        (
            "SUM(SIN(2*k)*COS(k) - SIN(k)*COS(2*k), k, 1, n)",
            "SIN(n/2)*SIN(n/2 + 1/2)/SIN(1/2)",
        ),
        (
            "SUM(SIN(k*x)*COS(k*x), k, 1, n)",
            "IF(SIN(x) = 0, 0, SIN(n*x)*SIN(x*(n + 1))/SIN(x))/2",
        ),
        ("SUM(k*SIN(k)*COS(k), k, 1, n)", "SUM(k*SIN(k)*COS(k), k, 1, n)"),
    ],
)
def test_a_short_series_of_waves_is_summed_at_the_binder(text, expected):
    assert simp(text) == expected
    assert simp(expected) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("PRODUCT(#e^k, k, 1, n)", "#e^(n*(n + 1)/2)"),
        ("PRODUCT(#e^(k*x), k, 0, n)", "#e^(n*x*(n + 1)/2)"),
        ("PRODUCT(3^(k^2), k, 1, n)", "3^(n*(n + 1)*(2*n + 1)/6)"),
        ("PRODUCT(#e^(1/k^2), k, 1, inf)", "#e^(pi^2/6)"),
        # The exponential is continuous, so its limits follow the exponent's.
        ("PRODUCT(#e^k, k, 1, inf)", "inf"),
        ("PRODUCT(#e^(-k), k, 1, inf)", "0"),
        # The exponent sums to a harmonic number, which the notation can't express.
        ("PRODUCT(#e^(1/k), k, 1, n)", "PRODUCT(#e^(1/k), k, 1, n)"),
    ],
)
def test_a_product_of_exponentials_is_the_exponential_of_the_sum(text, expected):
    assert simp(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("SUM(LN(k), k, 1, n)", "LN(n!)"),
        ("SUM(LN(k^2), k, 1, n)", "LN(n!^2)"),
        # The product telescopes.
        ("SUM(LN(1 + 1/k), k, 1, n)", "LN(n + 1)"),
        ("SUM(LN((k + 1)/k), k, 1, n)", "LN(n + 1)"),
        ("SUM(LN(1 - 1/k^2), k, 2, inf)", "-LN(2)"),
        # Not sums of logarithms of positive numbers: `LN(0)` is a term, and `x` may be
        # negative.
        ("SUM(LN(k), k, 0, n)", "SUM(LN(k), k, 0, n)"),
        ("SUM(LN(x*k), k, 1, n)", "SUM(LN(k*x), k, 1, n)"),
    ],
)
def test_a_sum_of_logarithms_is_the_logarithm_of_the_product(text, expected):
    assert simp(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("SUM(COMB(n, k), k, 0, n)", "2^n"),
        ("SUM(COMB(n, k), k, 1, n)", "2^n - 1"),
        ("SUM(k*COMB(n, k), k, 0, n)", "n*2^(n - 1)"),
        ("SUM(k^2*COMB(n, k), k, 0, n)", "n*2^(n - 2)*(n + 1)"),
        ("SUM(COMB(2*n, k), k, 0, 2*n)", "2^(2*n)"),
        # Sympy adds a condition on `ABS(x)`, but the binomial theorem needs none.
        ("SUM(COMB(n, k)*x^k, k, 0, n)", "(x + 1)^n"),
        ("SUM(COMB(n, k)*COMB(m, k), k, 0, n)", "(m + n)!/(m!*n!)"),
        # Sympy answers 0, which is wrong at `n = 0`.
        ("SUM((-1)^k*COMB(n, k), k, 0, n)", "0^n"),
        # Sympy answers 0 here too, wrong at `n = 1`, and nothing else it has holds at
        # `n = 0`.
        ("SUM((-1)^k*k*COMB(n, k), k, 0, n)", "SUM(k*(-1)^k*COMB(n, k), k, 0, n)"),
    ],
)
def test_a_sum_up_to_its_own_parameter_holds_for_every_count(text, expected):
    """A sum to `n` whose terms involve `n` only makes sense for integer `n`, so
    sympy's convergence condition for the infinite series is irrelevant.

    Instead, the closed form is checked against the explicit sums for the first few
    values of `n`, and is valid for ranges of at least one term.
    """
    assert simp(text) == expected


INFINITE_PRODUCTS = [
    # The manual's own example, and Wallis'.
    ("PRODUCT(1 - 1/k^2, k, 2, inf)", "1/2"),
    ("PRODUCT(4*k^2/(4*k^2 - 1), k, 1, inf)", "pi/2"),
    # A divergent product can still have a value.
    ("PRODUCT((k + 1)/k, k, 1, inf)", "inf"),
    # A variable lower end also telescopes.
    ("PRODUCT(1 - 1/k^2, k, m, inf)", "(m - 1)/m"),
    # The product stays when either step fails: the first has no closed form, and the
    # second's limit depends on the unknown sign of `x`.
    ("PRODUCT(COS(pi/2^k), k, 1, inf)", "PRODUCT(COS(pi*2^(-k)), k, 1, inf)"),
    ("PRODUCT(1 - x/k, k, 1, inf)", "PRODUCT(1 - x/k, k, 1, inf)"),
    # An oscillating product has no value (`nan` isn't one) and stays, like the
    # corresponding sum.
    ("PRODUCT(-1, k, 1, inf)", "PRODUCT(-1, k, 1, inf)"),
    ("SUM((-1)^k, k, 1, inf)", "SUM((-1)^k, k, 1, inf)"),
]


@pytest.mark.parametrize(("text", "expected"), INFINITE_PRODUCTS, ids=str)
def test_an_infinite_product_is_the_limit_of_its_partial_products(text, expected):
    """Sympy can't do infinite products, so we use the definition.

    For a hypergeometric body, sympy finds a closed form for the product up to `n`
    and then its limit, which gives the answer Derive prints.
    """
    assert simp(text) == expected


def test_a_function_defined_by_cases_is_differentiated_and_limited_case_by_case():
    # Each side of a point takes the case holding along it, and a case holding only at
    # the point plays no part.
    cases = "IF(x < 1, 2*x + 1, IF(x <= 2, x^2, 4))"
    assert simp(f"DIF({cases}, x)") == "IF(x < 1, 2, IF(x <= 2, 2*x, 0))"
    assert simp(f"LIM({cases}, x, 1, 1)") == "1"
    assert simp(f"LIM({cases}, x, 1, -1)") == "3"
    assert simp(f"LIM({cases}, x, 1)") == "?"
    assert simp("LIM(IF(x = 0, 5, x*SIN(1/x)), x, 0)") == "0"


def test_a_two_sided_limit_whose_sides_disagree_is_plus_or_minus():
    assert simp("LIM(SIGN(x), x, 0)") == "±1"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("LIM(PHASE(-1 + #i*y), y, 0, 1)", "pi"),
        ("LIM(PHASE(-1 + #i*y), y, 0, -1)", "-pi"),
        ("LIM(ATAN(y, -1), y, 0)", "±pi"),
        ("LIM(IM(LN(-1 - #i*y^2)), y, 0)", "-pi"),
        ("LIM(ATAN(SIN(y), -1), y, pi, 1)", "-pi"),
        ("LIM(PHASE(x + #i*y), y, 0, -1)", "-IF(x > 0, 0, IF(x < 0, pi, pi/2))"),
        ("LIM(ATAN(y, x^2), y, 0, -1)", "-IF(x^2 > 0, 0, pi/2)"),
        ("LIM((ATAN(y, -1) + pi)/y, y, 0, -1)", "-1"),
        ("LIM(ATAN(a*y, -1), y, 0, -1)", "LIM(ATAN(a*y, -1), y, 0, -1)"),
    ],
    ids=str,
)
def test_phase_at_the_branch_cut(text, expected):
    """The phase on the negative axis is pi, but a path below it approaches -pi,
    even when it touches the axis without crossing it."""
    assert simp(text) == expected


def test_logarithm_approaching_the_real_axis():
    angle = "IF(x > 0, 0, IF(x < 0, pi, pi/2))"
    assert simp("LIM(LN(x+#i*y), y, 0, 1)") == f"LN(ABS(x)) + #i*{angle}"
    assert simp("LIM(2*LN(x+#i*y)+z+SIN(y), y, 0, -1)") == (
        f"2*LN(ABS(x)) + z - 2*#i*{angle}"
    )
    assert simp("SUBST(LIM(PHASE(x+#i*y), y, 0, -1), x, 0)") == "-pi/2"
    # The existence of a two-sided limit depends on x unless the jumps cancel.
    assert simp("LIM(LN(x+#i*y), y, 0)") == (
        "LIM(LN(x^2 + y^2)/2 + #i*ATAN(y, x), y, 0)"
    )
    assert simp("LIM(LN(x+#i*y)+LN(x-#i*y), y, 0)") == "2*LN(ABS(x))"


def test_a_bounded_limit_that_never_settles_is_the_range_it_keeps_to():
    """The answer is `INTERVAL(a, b)` when there's no single value.

    None of these limits exists, as the functions oscillate forever, but each stays in
    a known range. Answering `?` would lose that.

    The last case puts the interval inside a product, to check it isn't only
    printable on its own. None may come back as `Kind.STRING`, which is how an answer
    the notation can't express looks.
    """
    for text, answer in (
        ("LIM(SIN(1/x), x, 0)", "INTERVAL(-1, 1)"),
        ("LIM(COS(1/x), x, 0)", "INTERVAL(-1, 1)"),
        ("LIM(SIN(x), x, inf)", "INTERVAL(-1, 1)"),
        ("y*LIM(SIN(x), x, inf)", "INTERVAL(-1, 1)*y"),
    ):
        answered = simplify(parse(text), Context())
        assert answered.text == answer
        assert answered.node.kind is not Kind.STRING


UNBOUNDED_OSCILLATION = [
    # Unbounded oscillation reaches every value.
    ("LIM(x*SIN(x), x, inf)", "INTERVAL(-inf, inf)"),
    ("LIM(x*COS(x), x, inf)", "INTERVAL(-inf, inf)"),
    ("LIM(x^2*SIN(x), x, inf)", "INTERVAL(-inf, inf)"),
    ("LIM(#e^x*SIN(x), x, inf)", "INTERVAL(-inf, inf)"),
    ("LIM(x*SIN(x), x, -inf)", "INTERVAL(-inf, inf)"),
    ("LIM(SIN(1/x)/x, x, 0)", "INTERVAL(-inf, inf)"),
    # Growth times an oscillation of one sign reaches only that half of the line, and
    # if the oscillation stays away from zero, there's no oscillation in the limit.
    ("LIM(x*(SIN(x) + 1), x, inf)", "INTERVAL(0, inf)"),
    ("LIM(-x*SIN(x)^2, x, inf)", "INTERVAL(-inf, 0)"),
    ("LIM(#e^x*(SIN(x) - 1), x, inf)", "INTERVAL(-inf, 0)"),
    ("LIM(x*(SIN(x) + 2), x, inf)", "inf"),
    # The tangent too, though it never was a product with the sign of a range.
    ("LIM(TAN(x), x, inf)", "INTERVAL(-inf, inf)"),
    # The sign and absolute value of a range are ranges.
    ("LIM(SIGN(SIN(x)), x, inf)", "INTERVAL(-1, 1)"),
    ("LIM(ABS(SIN(x)), x, inf)", "INTERVAL(0, 1)"),
    ("SIGN(INTERVAL(1, 2))", "1"),
    ("ABS(INTERVAL(-2, 1))", "INTERVAL(0, 2)"),
    ("ABS(INTERVAL(-3, -1))", "INTERVAL(1, 3)"),
]


@pytest.mark.parametrize(("text", "expected"), UNBOUNDED_OSCILLATION, ids=str)
def test_an_unbounded_limit_that_never_settles_is_the_range_it_reaches(text, expected):
    """`INTERVAL(-inf, inf)` or one of its halves, instead of sympy's unreadable
    infinity times the sign of a range.

    This matches the bounded case, and the interval can be computed with, whereas `?`
    would lose which half of the line is reached.
    """
    assert simp(text) == expected


LIMITS_OVER_A_PARAMETER_S_SIGN = [
    # The arc tangent tends to a right angle with the parameter's sign, for every
    # nonzero parameter (zero gives a different function).
    ("LIM(ATAN(x/a), x, inf)", "pi*SIGN(a)/2"),
    ("LIM(ATAN(a*x), x, inf)", "pi*SIGN(a)/2"),
    ("LIM(ATAN(a*x), x, -inf)", "-pi*SIGN(a)/2"),
    ("LIM(TANH(a*x), x, inf)", "SIGN(a)"),
    # No single expression covers both 0 and inf, so the limit is a conditional, with
    # the parameter's value at zero its own case (Freese and Stegenga, "Calculus
    # Concepts Using Derive for Windows", 7.2).
    ("LIM(#e^(a*x), x, inf)", "IF(a > 0, inf, IF(a < 0, 0, 1))"),
    ("LIM(#e^(-k*t), t, inf)", "IF(k > 0, 0, IF(k < 0, inf, 1))"),
    ("LIM(x^a, x, inf)", "IF(a > 0, inf, IF(a < 0, 0, 1))"),
    # A limit depending on whether the parameter is above or below one becomes a
    # conditional. Elsewhere (one, or a base with a non-real logarithm) the limit
    # stays.
    ("LIM(a^x, x, inf)", "IF(a > 1, inf, IF(0 < a < 1, 0, LIM(a^x, x, inf)))"),
    ("LIM(a^x, x, -inf)", "IF(a > 1, 0, IF(0 < a < 1, inf, LIM(a^x, x, -inf)))"),
    (
        "LIM(x*LN(a), x, inf)",
        "IF(a > 1, inf, IF(0 < a < 1, -inf, LIM(x*LN(a), x, inf)))",
    ),
    # Infinity with the parameter's sign.
    ("LIM(x^2/a, x, inf)", "inf*SIGN(a)"),
    ("LIM(x/ABS(a), x, inf)", "inf"),
]


@pytest.mark.parametrize(("text", "expected"), LIMITS_OVER_A_PARAMETER_S_SIGN, ids=str)
def test_a_limit_that_turns_on_a_parameter_s_sign_is_written_with_it(text, expected):
    """The limits for positive and negative parameters, combined, instead of a
    meaningless unsigned infinity inside an expression like `ATAN(±inf/a)`."""
    assert simp(text) == expected


@pytest.mark.parametrize(
    ("text", "context", "expected"),
    [
        # A base declared inside (-1, 1) vanishes, whatever its sign, as `(-1/2)^n`
        # does, and a power of `n` beside it doesn't change that.
        ("LIM((-q)^n, n, inf)", "q :epsilon Real (0, 1/2)", "0"),
        ("LIM(q^n, n, inf)", "q :epsilon Real (-1, 0)", "0"),
        ("LIM((-q)^n*n^3, n, inf)", "q :epsilon Real (0, 1/2)", "0"),
        ("LIM(3 - q^n, n, inf)", "q :epsilon Real (0, 1)", "3"),
        ("LIM((-q)^(2*n), n, inf)", "q :epsilon Real (0, 1/2)", "0"),
        # A base declared below -1 swings ever wider, as `(-2)^n` does.
        ("LIM((-q)^n, n, inf)", "q :epsilon Real (1, 2)", "±inf"),
        ("LIM((-q)^n*n^3, n, inf)", "q :epsilon Real (1, 2)", "±inf"),
        ("LIM((-q)^(2*n), n, inf)", "q :epsilon Real (1, 2)", "inf"),
        # At -inf the base is inverted.
        ("LIM((-q)^n, n, -inf)", "q :epsilon Real (1, 2)", "0"),
        ("LIM((-q)^n, n, -inf)", "q :epsilon Real (0, 1/2)", "±inf"),
        ("LIM(q^n, n, -inf)", "q :epsilon Real (-1, 0)", "±inf"),
        # Where the declaration doesn't settle the size of a base that may be
        # negative, the limit stays.
        ("LIM((-q)^n, n, inf)", "q :epsilon Real (0, inf)", "LIM((-q)^n, n, inf)"),
        ("LIM((-q)^n, n, -inf)", "q :epsilon Real (0, inf)", "LIM((-q)^n, n, -inf)"),
        ("LIM(a*b^n, n, inf)", None, "LIM(a*b^n, n, inf)"),
    ],
)
def test_a_limit_of_a_power_is_decided_by_the_declared_base(text, context, expected):
    """The limit of `r^n` turns on how `ABS(r)` compares with 1 and on the sign of `r`,
    which the declared interval of a parameter may settle; sympy's
    `#e^(inf*SIGN(LN(r)))` means something only for a positive `r`."""
    assert simp(text, declared(context) if context else None) == expected


LIMITS_OF_SUMS_AND_PRODUCTS = [
    # The closed forms are generalized harmonic numbers, which can't be expressed, but
    # their limits can.
    ("LIM(SUM(1/k^2, k, 1, n), n, inf)", "pi^2/6"),
    ("LIM(SUM(1/k^3, k, 1, n), n, inf)", "ZETA(3)"),
    ("LIM(SUM(1/k, k, 1, n) - LN(n), n, inf)", "euler_gamma"),
    ("LIM(SUM(1/k, k, 1, n) - LN(n + 1), n, inf)", "euler_gamma"),
    ("LIM(SUM(1/k, k, 1, n)/LN(n), n, inf)", "1"),
    ("LIM(SUM(1/k, k, 1, n), n, inf)", "inf"),
    # An index displaced by an integer is shifted to stand alone: these are `H(b)` and
    # `H(n + 3) - 3/2`.
    ("LIM(SUM(1/(k + 1), k, 0, b - 1) - LN(b), b, inf)", "euler_gamma"),
    ("LIM(SUM(1/(k + 3), k, 0, n) - LN(n), n, inf)", "euler_gamma - 3/2"),
    # A side given for an infinite point changes nothing.
    ("LIM(SUM(1/k^2, k, 1, n), n, inf, -1)", "pi^2/6"),
    # The partial products are ratios of factorials of complex arguments, and their
    # limit is `SINH(pi)/pi`.
    ("LIM(PRODUCT(1 + 1/k^2, k, 1, n), n, inf)", "(#e^pi - #e^(-pi))/(2*pi)"),
    # `INT` and `LIM` write this constant the same way.
    ("INT(#e^(-x)*LN(x), x, 0, inf)", "-euler_gamma"),
    # An unevaluated limit is written as given; the side sympy records for an infinite
    # point doesn't make it one-sided.
    ("LIM(SUM((-1)^k/k, k, 1, n), n, inf)", "LIM(SUM((-1)^k/k, k, 1, n), n, inf)"),
    ("LIM(ZETA(s) - 1/(s - 1), s, 1)", "LIM(ZETA(s) - 1/(s - 1), s, 1)"),
]


@pytest.mark.parametrize(("text", "expected"), LIMITS_OF_SUMS_AND_PRODUCTS, ids=str)
def test_a_limit_of_a_sum_is_taken_of_its_closed_form(text, expected):
    """Only the final answer must be expressible in the notation, not the intermediate
    closed form."""
    assert simp(text) == expected


def test_a_limit_that_settles_or_runs_away_is_no_interval():
    """Only bounded oscillation gives an interval.

    An existing limit is its value. Unbounded growth is `±inf`, a single value with
    both signs rather than a range. Sides that disagree give `?`, e.g. floor at 1 is 0
    from the left and 1 from the right.
    """
    assert simp("LIM(SIN(x)/x, x, 0)") == "1"
    assert simp("LIM(1/x, x, 0)") == "±inf"
    assert simp("LIM(FLOOR(x), x, 1)") == "?"
    assert simp("LIM(SIN(x)/ABS(x), x, 0)") == "±1"
    assert simp("LIM(ZETA(s), s, 1)") == "±inf"
    assert simp("LIM(LN(x), x, 0)") == "-inf"


def test_a_quotient_defined_nowhere_has_no_limit():
    # The denominator vanishes identically, as does the numerator.
    text = "(TAN(x)^2 + 1 - SEC(x)^2)/(SIN(x)^2 + COS(x)^2 - 1)"
    assert simp(f"LIM({text}, x, 0)") == "?"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("LIM(false, y, inf)", "false"),
        ("LIM(true, y, inf)", "true"),
        ("LIM(true, y, -inf)", "true"),
        ("LIM(true, y, +-inf)", "true"),
        ("LIM(false, y, inf, 1)", "false"),
        ("LIM(a AND b, y, inf)", "a AND b"),
        ("LIM(\"abc\", y, inf)", '"abc"'),
    ],
    ids=str,
)
def test_a_limit_of_a_value_free_of_the_variable_is_the_value(text, expected):
    assert simp(text) == expected


def test_a_limit_infinite_on_a_real_side_and_an_imaginary_one_is_unknown():
    """At a branch point one side of the limit is imaginary, which `±inf` doesn't say.

    ODE_APPR.MTH's `TAYLOR_ODE1(y^2 + SQRT(x), x, y, 0, 1, 2)` takes such a limit, and
    the manual says it is `?`.
    """
    assert simp("LIM(1/SQRT(x), x, 0)") == "?"
    assert simp("LIM(1/x^2, x, 0)") == "inf"
    body = parse(
        "ELEMENT(ITERATE([v_ SUB 1+1,DIF(v_ SUB 2,x)+r*DIF(v_ SUB 2,y),v_ SUB 3+(x-a)^v_"
        " SUB 1*LIM(v_ SUB 2,[x,y],[a,b])/v_ SUB 1!],v_,[1,r,b],n),3)"
    )
    context = Context(
        functions={"T": Definition(("r", "x", "y", "a", "b", "n", "v_"), body)}
    )
    assert simp("T(y^2 + SQRT(x), x, y, 0, 1, 1)", context) == "x + 1"
    assert simp("T(y^2 + SQRT(x), x, y, 0, 1, 2)", context) == "?"


def test_a_limit_towards_a_moving_point_is_the_substitution_it_means():
    """A limit toward a point that depends on the variable is a substitution.

    In `LIM(u, x, a)` where `a` mentions `x`, every `x` is replaced at once, so
    `LIM((x*v - y)^2, y, x*v - y)` is `y^2`. `ODE1.MTH` relies on this (`CLAIRAUT`
    changes variables with it twice in one line). A side argument is ignored.
    """
    assert simp("LIM((x*v - y)^2, y, x*v - y)") == "y^2"
    assert simp("LIM(x^2, x, x + 1)") == "(x + 1)^2"
    assert simp("LIM(x^2, x, x + 1, 1)") == "(x + 1)^2"
    # The body is simplified before substituting, so a derivative is taken before the
    # point is inserted.
    assert simp("LIM(DIF(LIM((x*v - y)^2, y, x*v - y), y), y, x*v - y)") == (
        "2*v*x - 2*y"
    )


LIMITS_BY_SUBSTITUTION = [
    # Where the expression is continuous at the point, the limit is the expression
    # there, with everything in it evaluated again: utility files use LIM to
    # substitute (D).
    ("LIM(VECTOR(k, k, n), n, 3)", "[1, 2, 3]"),
    ("LIM(IF(a > 0, a, 0), a, 2)", "2"),
    ("LIM(INT(#e^(-a*t), t, 1, inf), a, 2)", "#e^(-2)/2"),
    ("LIM(x SUB 2, x, [3, 4])", "4"),
    ("LIM(2*true + false, [true, false], [1, 0])", "2"),
    ("LIM(COS(3*ACOS(t)/2), t, j)", "COS(3*ACOS(j)/2)"),
    ("LIM(y + (1 + x^2/y^2)/(-x^2/y^3 - 1/y), y, 1)", "0"),
    (
        "LIM(DIF((z^2 - 1)^2*LN((z + 1)/(1 - z)), z, 2), z, COS(1/5))",
        "4*(1 - 3*COS(1/5)^2)*LN((1 - COS(1/5))/(COS(1/5) + 1)) - 12*COS(1/5)",
    ),
    # At a jump, or where the value is undefined, the limit is taken.
    ("LIM(SIGN(x), x, 0)", "±1"),
    ("LIM(FLOOR(x), x, 1, -1)", "0"),
    ("LIM(DIF(ABS(x), x), x, 0)", "±1"),
    ("LIM(x/x^3, x, 0)", "inf"),
    # A relation is substituted into on both sides, as in Derive 3.14 (D), whatever
    # the point (Derive 4.11 gives false at a numeric one). The equation computed is
    # then rearranged, as Derive 6.10 gives `y = 3` for the first.
    ("LIM(x + 1 = y, x, 2)", "y = 3"),
    ("LIM(x + 1 = y, x, a)", "a = y - 1"),
    ("LIM(x + 1 = y, x, 2*x)", "x = y/2 - 1/2"),
    ("LIM(y^2/2 = LN(x) + c, y, y/x)", "y^2/x^2 = 2*LN(x) + 2*c"),
    ("LIM(x^2 = c, x, 3)", "c = 9"),
    # An ordering is rearranged as any is: its number goes to the right.
    ("LIM(x < y, x, 2)", "y > 2"),
    # An equation between numbers is decided as any other is.
    ("LIM([x = 1, x + 1], x, 2)", "[false, 3]"),
    # Where a side isn't continuous at the point, its limit is taken.
    ("LIM(SIN(x)/x = c, x, 0)", "c = 1"),
    ("LIM(SIGN(x) = c, x, 0)", "c = ±1"),
    # The variables of a vector are substituted one after another (D).
    ("LIM(x^2*(y^2 + 1)/2 = c, [y, x], [j, y])", "y^2*(j^2 + 1) = 2*c"),
    ("LIM(x + y, [x, y], [y, 2])", "4"),
    ("LIM(x + 2*y, [x, y], [x*y, x])", "x^2 + 2*x"),
    ("LIM([x, y], [x, y], [y, x])", "[x, x]"),
    ("LIM(x/y, [y, x], [a*(x - 1), 1])", "±inf"),
    # An indefinite sum is evaluated at the point once summed; unsolved, it has no value
    # there, and the point never goes into its index.
    ("LIM(SUM(x, x), x, 3)", "3"),
    ("LIM(SUM(1/x^2, x), x, 0)", "LIM(SUM(1/x^2, x), x, 0)"),
]


@pytest.mark.parametrize(("text", "expected"), LIMITS_BY_SUBSTITUTION, ids=str)
def test_a_limit_where_the_expression_is_continuous_is_its_value_there(text, expected):
    assert simp(text) == expected


def test_a_limit_of_an_undefined_function_is_its_value_at_the_point():
    assert simp("LIM(F(t), t, c)", state=declaring("F")) == "F(c)"
    # Its derivative is a value at a point too, the chain rule's argument included.
    assert simp("LIM(DIF(F(a*t), t), t, c)", state=declaring("F")) == "a*F'(a*c)"


def test_the_derivative_of_an_expanded_or_assigned_value_is_that_of_the_value():
    assert simp("DIF(EXPAND((x + 1)^2)/2, x)") == "x + 1"
    assert simp("DIF([v := x^2, w := x^3]/2, x)") == "[x, 3*x^2/2]"


def test_a_limit_substitutes_into_the_value_where_a_call_binds_its_variable():
    # FUN.MTH's Qmu takes the limit of a function that differentiates in the parameter
    # the limit's variable is supplied for. Written as a number, that parameter is no
    # variable, so the point goes into the derivative's value.
    body = parse("DIF((z^2-1)^2*LN((z+1)/(1-z)),z,2)")
    context = Context(functions={"G": Definition(("z",), body)})
    assert simp("LIM(G(k), k, COS(1/5))", context) == (
        "4*(1 - 3*COS(1/5)^2)*LN((1 - COS(1/5))/(COS(1/5) + 1)) - 12*COS(1/5)"
    )


def test_the_utility_files_limit_of_a_generated_tensor():
    # TENSOR.MTH's EPS is a LIM of vectors generated over a symbolic dimension.
    body = parse("LIM(VECTOR(VECTOR(j-i,j,1,m),i,1,m),m,n)")
    context = Context(functions={"S": Definition(("n",), body)})
    assert simp("S(3)", context) == "[[0, 1, 2], [-1, 0, 1], [-2, -1, 0]]"


def test_a_limit_substitutes_into_a_vector_of_conditionals_on_its_index():
    # TENSOR.MTH's GDELTA. Sympy makes a case split between truth values of the
    # comparison, which must read back as a conditional.
    text = "LIM(VECTOR(IF(DIMENSION(IF(k = 1, f*[1], f*[])) < 1, 0, 5), k, n), n, 2)"
    assert simp(text) == "[5, 0]"


def test_a_calculus_head_waits_for_the_body_of_the_call_under_it():
    """A call whose definition isn't expanded yet is not a constant.

    Each pass expands one level of recursion, so `F(1)` is still unresolved while
    `F(2)` is being unfolded. It mentions no `x`, but differentiating it as a constant
    would wrongly give zero for what is a derivative of `x^2`.
    """
    body = parse("IF(n = 0, x^2, DIF(F(n - 1), x))", declaring("F"))
    context = Context(functions={"F": Definition(("n",), body)})
    assert simp("F(0)", context) == "x^2"
    assert simp("F(1)", context) == "2*x"
    assert simp("F(2)", context) == "2"


def test_a_limit_infinite_with_a_parameters_sign_is_plus_or_minus_infinity():
    """Derive's `±inf` takes in a factor of unknown sign, so a pole times a parameter is
    `±inf`. ODE_APPR.MTH's LIM2 writes `@1` for such a factor, so that SEG draws a
    vertical segment at a pole of the slope."""
    assert simp("LIM(1/(a*x), x, 0)") == "±inf"
    assert simp("LIM(1/(@1*x), x, 0)") == "±inf"
    assert simp("LIM(a/x, x, 0)") == "±inf"
    lim2 = parse("LIM(u,[y,x],[q+@1*(x-p),p])")
    seg = parse(
        "IF(d<ABS(r)*e,[[x-d/r,y-d],[x+d/r,y+d]],[[x-e,y-r*e],[x+e,y+r*e]],?)"
    )
    context = Context(
        functions={
            "L": Definition(("u", "x", "y", "p", "q"), lim2),
            "S": Definition(("r", "x", "y", "e", "d"), seg),
        }
    )
    assert simp("S(L(x/y, x, y, 1, 0), 1, 0, 1/4, 1/4)", context) == (
        "[[1, -1/4], [1, 1/4]]"
    )
    assert simp("S(L(x/y, x, y, 0, 0), 0, 0, 1/4, 1/4)", context) == "?"


def test_a_limit_at_infinity_combines_symbolic_powers_of_its_variable_first():
    # ODE.MTH's KUMMER takes this limit of a canonic term; sympy, comparing factor by
    # factor, found it infinite.
    context = declared("k :epsilon Real (0, inf)")
    text = (
        "LIM(x^(-2*k - 2)*(-4*a*x^(k + 2)*z - x^2*(b*x^k - z)^2 + 2*x^(k + 2)*(k + 2)*"
        "(b*x^k - z) - 2*x^(k + 2)*(b*k*x^k + b*x^k - z)), x, inf)"
    )
    assert simp(text, context) == "2*b - b^2"


def test_a_limit_toward_a_symbolic_multiple_and_then_another_variable():
    # ODE.MTH's MISSING_Y substitutes `SQRT(t)*y` into an integral in `y` and then, one
    # variable after another, `[y, x]` by `[y1, y]`. The symbolic factor is taken to be
    # nonzero, and the inner substitution binds its variable: the later points go into
    # its point, not its operand.
    state = declaring("F")
    assert simp("LIM(INT(F(y), y), y, SQRT(t)*y)", state=state) == (
        "SQRT(t)*INT(F(SQRT(t)*y), y)"
    )
    assert simp("LIM(LIM(INT(F(y), y), y, x*y), [y, x], [w, y])", state=state) == (
        "y*INT(F(w*y), w)"
    )
    assert simp("LIM(INT(1/(y*(1/2 - y^2)), y), y, SQRT(t)*y)") == (
        "2*LN(SQRT(t)*y) - LN(2*t*y^2 - 1)"
    )


def test_a_limit_toward_another_variable_renames_an_integrals_variable():
    # ODE.MTH's MISSING_Y_1 takes the integral in `u` at `y1`; taken as a limit, it
    # runs away.
    state = declaring("F")
    assert simp("LIM(t + INT(1/(u^2 - u - F(u)), u), u, w)", state=state) == (
        "INT(1/(-F(w) + w^2 - w), w) + t"
    )
    assert simp("LIM(INT(u^2, u), u, 3)") == "9"


def test_a_point_in_an_integrals_variable_goes_in_only_as_a_constant():
    """`y` is a constant of `INT(y*F(x), x)`, which is `y` times an antiderivative of
    `F`; putting `G(x)` for it inside would integrate `G(x)*F(x)` instead. ODE.MTH's
    reduction of `y1^2 - PHI(x)*y*y1 - ...` integrates in its unknown and then puts
    `F(x)` for it. Where the constant can't be taken out, the limit stands."""
    state = declaring("F", "G")
    assert simp("LIM(INT(y*F(x), x), y, G(x))", state=state) == "INT(F(x), x)*G(x)"
    assert simp("LIM(INT(y*#e^(x^3), x), y, x^2)") == "x^2*INT(#e^(x^3), x)"
    assert simp("LIM(INT(y^2 + F(x), x), y, x)", state=state) == "INT(F(x), x) + x^3"
    assert simp("LIM(INT(#e^(y*x^3), x), y, x^2)") == (
        "LIM(INT(#e^(x^3*y), x), y, x^2)"
    )


LIMITS_OF_SUBSTITUTIONS = [
    # The point goes into that of a substitution waiting around an antiderivative.
    ("LIM(SUBST(INT(F(a, t), t), a, t), t, 5)", "SUBS(INT(F(5, t_), t_), [t_], [5])"),
    ("LIM(SUBST(INT(F(a, t), t), a, t), t, x)", "SUBS(INT(F(x, t_), t_), [t_], [x])"),
    ("LIM(SUBS(INT(F(u), u), [u], [t^2]), t, 5)", "SUBS(INT(F(u), u), [u], [25])"),
    ("LIM(SUBS(INT(F(t), t), [t], [3]) + t, t, 4)", "SUBS(INT(F(t), t), [t], [3]) + 4"),
    # So it does beside a factor with a limit of its own, which must be finite.
    ("LIM(F'(t^2)*SIN(t)/t, t, 0)", "F'(0)"),
    (
        "LIM(SUBS(INT(F(u), u), [u], [t^2])/t, t, 0)",
        "LIM(SUBS(INT(F(u), u), [u], [t^2])/t, t, 0)",
    ),
    # An antiderivative of its own variable has no value at a point.
    ("LIM(INT(F(u), u), u, 3)", "LIM(INT(F(u), u), u, 3)"),
    ("LIM(INT(DIF(F(a, t), a), t), a, t)", "LIM(INT(DIF(F(a, t), a), t), a, t)"),
    # Another variable only renames it, and a multiple of itself rescales it.
    ("LIM(SUM(F(k), k), k, m)", "SUM(F(m), m)"),
    ("LIM(INT(F(t), t), t, 2*t)", "2*INT(F(2*t), t)"),
    # A derivative of symbolic order is no obstacle.
    ("LIM(DIF(F(x), x, n) + a, a, x)", "DIF(F(x), x, n) + x"),
]


@pytest.mark.parametrize(("text", "expected"), LIMITS_OF_SUBSTITUTIONS, ids=str)
def test_a_limit_of_a_substitution_goes_into_its_point(text, expected):
    state = declaring("F")
    assert simp(text, state=state) == expected
    assert simp(expected, state=state) == expected


def test_sympys_substitution_tells_a_dummy_from_a_variable_of_its_name():
    a, t = sp.symbols("a t", real=True)
    function, dummy = sp.Function("F"), sp.Dummy("t", real=True)
    integral = sp.Integral(function(a * dummy, t), (dummy, 0, 1))
    assert integral.subs(a, t) == sp.Integral(function(t * dummy, t), (dummy, 0, 1))


def test_a_point_is_not_captured_by_a_bound_variable():
    state = declaring("F")
    assert simp("LIM(INT(F(a*t), t, 0, 1), a, t)", state=state) == (
        "INT(F(t*t_), t_, 0, 1)"
    )
    assert simp("LIM(INT(F(y*t), t, 0, 1), y, y*t)", state=state) == (
        "INT(F(t*t_*y), t_, 0, 1)"
    )
    # An indefinite sum is a function of its variable, as an integral is.
    assert simp("LIM(SUM(F(a, k), k), a, k)", state=state) == "LIM(SUM(F(a, k), k), a, k)"
    # A derivative at the point of another variable it mentions is a limit that is taken.
    assert simp("LIM(DIF(F(x, y), x), x, y)", state=state) == (
        "SUBS(DIF(F(x, y), x), [x], [y])"
    )
    assert simp("LIM(DIF(F(a, t), t), a, t)", state=state) == (
        "SUBS(DIF(F(t, t_), t_), [t_], [t])"
    )
    # Each term of a sum takes a value of its index.
    assert simp("SUM(INT(F(j, k), k, 1, m), j, k, k + 1)", state=state) == (
        "INT(F(k, k_), k_, 1, m) + INT(F(k + 1, k_), k_, 1, m)"
    )


def test_a_limit_toward_a_multiple_of_its_variable_changes_an_integrals_variable():
    """An indefinite integral `G(y)` of `F(y)` at `c*y` is the integral of `c*F(c*y)`,
    as Derive writes it; ODE1.MTH's HOMOGENEOUS_GEN substitutes `y/x` into one. Any
    other moving point leaves the limit standing."""
    assert simp("LIM(INT(1/(SIN(1/y)+y^3),y),y,y/x)") == (
        "x^2*INT(1/(x^3*SIN(x/y) + y^3), y)"
    )
    assert simp("LIM(INT(1/(SIN(1/y)+y^3),y),y,y^2)") == (
        "LIM(INT(1/(SIN(1/y) + y^3), y), y, y^2)"
    )


# -- limits, sums and integrals at the edge of their definitions -------------------


EDGES = [
    # The quotient is 0/0 at the root, so its limit is taken, not its value.
    (
        "LIM((s + 1/20 - SQRT(3599)*#i/20)/(10*s^2 + s + 90), s, "
        "-1/20 + SQRT(3599)*#i/20)",
        "-SQRT(3599)*#i/3599",
    ),
    # Infinity of either sign: the limit both ways, where they agree.
    ("LIM(-c*(y - b)/b, b, ±inf)", "c"),
    ("LIM(1/x, x, ±inf)", "0"),
    ("LIM(ATAN(x), x, ±inf)", "LIM(ATAN(x), x, ±inf)"),
    # A chain is the conjunction of its links, each taken to the limit.
    ("LIM(c = c = SIN(x)/x, x, 0)", "c = 1"),
    # A geometric series whose powers have different bases.
    (
        "SUM((3/4)^x*#e^(x*t)/4, x, 0, inf)",
        "IF(#e^t < 4/3, 1/(4 - 3*#e^t), SUM((3/4)^x*#e^(t*x)/4, x, 0, inf))",
    ),
    ("SUM(2^k*3^(-k), k, 1, inf)", "2"),
    # Over an interval of no width an integral is 0, whatever the integrand there is.
    ("INT(x/0*0, x, 4, 4)", "0"),
    ("INT(1/(x - 4), x, 4, 4)", "0"),
]


@pytest.mark.parametrize(("text", "expected"), EDGES, ids=str)
def test_a_calculus_head_at_the_edge_of_its_definition(text, expected):
    assert simp(text) == expected
